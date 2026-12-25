#!/usr/bin/env python3
"""Audit real UCLM labels and decoded video without extracting archive members.

IDs are local to each label.json. `position` is publisher-documented xywh.
Frame IDs are associated by JSON video order; timestamp agreement is checked,
not assumed. Boxes are drawn unchanged on decoded pixels (no invented labels).
No subject identity, distance, temperature, or acquisition-session inference.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import time
import zipfile


def inspect_labels(obj):
    issues=Counter(); examples=[]
    def issue(kind, **detail):
        issues[kind]+=1
        if len(examples)<50:examples.append({'issue':kind,**detail})
    if not isinstance(obj,dict) or not all(isinstance(obj.get(k),list) for k in ('video','annotations','categories')):
        raise ValueError('schema: expected UCLM lists: video, annotations, categories')
    def valid_id(value):
        return (isinstance(value,int) and not isinstance(value,bool)) or (isinstance(value,str) and bool(value.strip()))
    for collection,required in (('video',('id',)),('categories',('id',)),('annotations',('id','image_id','category_id'))):
        for i,record in enumerate(obj[collection]):
            if not isinstance(record,dict):raise ValueError(f'schema: {collection}[{i}] must be an object')
            for field in required:
                if not valid_id(record.get(field)):raise ValueError(f'schema: {collection}[{i}] invalid/missing {field}')
            if collection=='video':
                for field in ('width','height'):
                    value=record.get(field)
                    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
                        raise ValueError(f'schema: video[{i}] invalid/missing {field}')
            if collection=='categories' and (not isinstance(record.get('name'),str) or not record['name'].strip()):
                raise ValueError(f'schema: categories[{i}] invalid/missing name')
    categories={};frames={};annids=set();seen=set();perframe=Counter();classes=Counter();positive=set()
    for c in obj['categories']:
        if c['id'] in categories:issue('duplicate_category_id',id=c['id'])
        categories[c['id']]=c['name']
    last=-math.inf
    for f in obj['video']:
        if f['id'] in frames:issue('duplicate_frame_id',id=f['id'])
        frames[f['id']]=f
        t=f.get('time_stamp')
        if isinstance(t,bool) or not isinstance(t,(int,float)) or not math.isfinite(t) or t<0 or t<=last:
            issue('invalid_or_nonincreasing_timestamp',id=f['id'])
        if isinstance(t,(int,float)):last=t
    for a in obj['annotations']:
        aid=a.get('id');fid=a.get('image_id');cat=a.get('category_id');box=a.get('position')
        if aid in annids:issue('duplicate_annotation_id',id=aid)
        annids.add(aid)
        key=(fid,cat,json.dumps(box,sort_keys=True))
        if key in seen:issue('duplicate_annotation',id=aid)
        seen.add(key)
        if fid not in frames:issue('orphan_image_id',id=aid,image_id=fid)
        else:perframe[fid]+=1
        if cat not in categories:issue('unknown_category_id',id=aid,category_id=cat)
        else:
            classes[categories[cat]]+=1
            if categories[cat].lower()=='handgun' and fid in frames:positive.add(fid)
        valid=(isinstance(box,list) and len(box)==4 and all(not isinstance(v,bool) and isinstance(v,(int,float)) and math.isfinite(v) for v in box)
               and box[2]>0 and box[3]>0)
        if not valid:issue('invalid_box',id=aid);continue
        x,y,w,h=box
        if fid in frames and (x<0 or y<0 or x+w>frames[fid]['width'] or y+h>frames[fid]['height']):
            issue('out_of_bounds_box',id=aid,position=box)
    return {'annotation_frames':len(obj['video']),'annotation_instances':len(obj['annotations']),
            'categories':categories,'class_instances':dict(classes),
            'empty_annotation_frames':sum(fid not in perframe for fid in frames),
            'frames_with_handgun':len(positive),'max_boxes_per_frame':max(perframe.values(),default=0),
            'issue_counts':dict(issues),'issue_examples':examples}


def dhash(image):
    small=image.convert('L').resize((9,8))
    pixels=list(small.getdata());value=0
    for y in range(8):
        for x in range(8):value=(value<<1)|int(pixels[y*9+x]>pixels[y*9+x+1])
    return value


def write_csv(path,rows,columns=None):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=columns or list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    import av
    import numpy as np
    from PIL import Image,ImageDraw
    try:from .archive_safety import validate_archive
    except ImportError:from archive_safety import validate_archive
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path);p.add_argument('--out',type=Path,default=Path('results/uclm_audit'))
    p.add_argument('--samples',type=Path,default=Path('results/uclm_samples'))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);a.samples.mkdir(parents=True,exist_ok=True)
    start=time.monotonic();quality=[];recordings=[];hashes=[];framehashes=[];sampled=[];sample_files=[]
    allclasses=Counter();issues=Counter();saved=set();overlay_images=[];empty_previews=[];empty_provenance=[]
    with zipfile.ZipFile(a.archive) as z:
        validate_archive(z)
        for info in z.infolist():
            if not info.is_dir():hashes.append({'member':info.filename,'bytes':info.file_size,'sha256':hashlib.sha256(z.read(info)).hexdigest()})
        for name in sorted(n for n in z.namelist() if n.endswith('/label.json')):
            parent=Path(name).parent;rid=str(parent);video=str(parent/'video.mp4')
            obj=json.loads(z.read(name))
            try:q=inspect_labels(obj)
            except ValueError as exc:p.error(f'{name}: {exc}')
            q['recording_id']=rid
            allclasses.update(q['class_instances']);issues.update(q['issue_counts'])
            frames=obj['video'];cat={c['id']:c['name'] for c in obj['categories']};byframe=defaultdict(list)
            for item in obj['annotations']:byframe[item['image_id']].append(item)
            empty_indices=[i for i,f in enumerate(frames) if not byframe[f['id']]]
            empty_pick=min(empty_indices,key=lambda i:abs(i-len(frames)//2)) if empty_indices else None
            category_folder=parent.parent.name.lower();n=len(frames);target_idxs=set(np.linspace(0,max(n-1,0),min(12,n),dtype=int).tolist())
            count=0;timestamps=[];dimension_mismatches=0;timestamp_deltas=[];signed_deltas=[]
            with av.open(io.BytesIO(z.read(video))) as container:
                s=container.streams.video[0]
                meta={'width':s.width,'height':s.height,'codec':s.codec_context.name,'pixel_format':s.pix_fmt,
                      'average_rate':str(s.average_rate),'container_frame_count':s.frames,
                      'duration_s':float(s.duration*s.time_base) if s.duration is not None else None}
                for idx,frame in enumerate(container.decode(video=0)):
                    count+=1;t=float(frame.pts*frame.time_base) if frame.pts is not None else None
                    timestamps.append(t)
                    if idx<n:
                        f=frames[idx];dimension_mismatches+=int((f['width'],f['height'])!=(frame.width,frame.height))
                        if t is not None and not isinstance(f.get('time_stamp'),bool) and isinstance(f.get('time_stamp'),(int,float)) and math.isfinite(f['time_stamp']):
                            signed_deltas.append(f['time_stamp']-t)
                            timestamp_deltas.append(abs(t-f['time_stamp']))
                    # All decoded frames: exact RGB hash; sampled frames: bounded near-duplicate screen.
                    im=frame.to_image();h=hashlib.sha256(im.tobytes()).hexdigest()
                    framehashes.append({'recording_id':rid,'decode_index':idx,'annotation_frame_id':frames[idx]['id'] if idx<n else '',
                                        'pts_seconds':t,'decoded_rgb_sha256':h})
                    if idx==empty_pick and len(empty_previews)<4:
                        empty_im=im.copy();empty_im.thumbnail((225,300));empty_draw=ImageDraw.Draw(empty_im)
                        empty_draw.rectangle((0,0,225,27),fill='black');empty_draw.text((3,3),f'No boxes: index {idx}',fill='white')
                        empty_draw.text((3,14),'UCLM, CC BY-NC 3.0',fill='white');empty_previews.append(empty_im)
                        empty_provenance.append({'source_video':video,'decode_index':idx,'annotation_frame_id':frames[idx]['id'],
                                                 'selection':'empty annotation frame nearest recording midpoint'})
                    if idx in target_idxs:
                        sampled.append({'recording_id':rid,'decode_index':idx,'dhash':dhash(im),
                                        'thumbnail':np.asarray(im.convert('L').resize((32,32)),dtype=np.int16)})
                    if idx==n//2 and idx<n:
                        present={cat.get(b['category_id'],'UNKNOWN') for b in byframe[frames[idx]['id']]}
                        sample_class=next((c for c in ('Handgun','Smartphone','Keys','Person') if c in present and c not in saved),None)
                        if sample_class:
                            saved.add(sample_class);draw=ImageDraw.Draw(im)
                            for b in byframe[frames[idx]['id']]:
                                box=b.get('position')
                                if not (isinstance(box,list) and len(box)==4 and all(not isinstance(v,bool) and isinstance(v,(int,float)) and math.isfinite(v) for v in box) and box[2]>0 and box[3]>0):continue
                                x,y,w,h=box;label=cat.get(b['category_id'],'UNKNOWN')
                                color='lime' if label=='Person' else 'cyan'
                                draw.rectangle((x,y,x+w,y+h),outline=color,width=3)
                                draw.text((max(0,x),max(0,y-12)),label,fill=color)
                            draw.rectangle((0,0,im.width,42),fill='black')
                            draw.text((8,5),f'UCLM {sample_class}: decode index {idx}; boxes unchanged',fill='white')
                            draw.text((8,22),'Munoz et al. | CC BY-NC 3.0 | annotation audit, no model output',fill='white')
                            out=a.samples/f'{sample_class.lower()}_annotation_overlay.png';im.save(out)
                            sample_files.append({'path':str(out),'source_video':video,'decode_index':idx,
                                                 'annotation_frame_id':frames[idx]['id'],'transform':'RGB decode and unchanged publisher xywh overlay; audit banner'})
                            preview=im.copy();preview.thumbnail((300,400));overlay_images.append(preview)
            q.update(decoded_frames=count,frame_count_matches=(count==n),dimension_mismatches=dimension_mismatches,
                     timestamp_max_abs_difference_s=max(timestamp_deltas,default=None),
                     timestamp_min_signed_annotation_minus_decode_s=min(signed_deltas,default=None),
                     timestamp_max_signed_annotation_minus_decode_s=max(signed_deltas,default=None))
            if count!=n:issues['video_annotation_count_mismatch']+=1
            if dimension_mismatches:issues['video_annotation_dimensions_mismatch']+=dimension_mismatches
            quality.append(q)
            export_dates=sorted({str(f.get('date_captured','')) for f in frames})
            recordings.append({'row_id':rid,'recording_id':rid,'label':int(category_folder=='handgun'),
                'video_path':video,'annotation_path':name,'subject_id':'','session_id':'','site_id':'',
                'scenario_name_literal':parent.name,'annotation_export_dates':'|'.join(export_dates),
                'annotation_frames':n,'decoded_frames':count,'handgun_frames':q['frames_with_handgun'],
                'class_instances_json':json.dumps(q['class_instances'],sort_keys=True),**meta})
            print(f'audited {len(recordings)}/60 {parent.name}: {count} frames',flush=True)
    if not recordings:p.error('No supported label.json recordings; inspect source schema manually')
    byhash=defaultdict(list)
    for row in framehashes:byhash[row['decoded_rgb_sha256']].append((row['recording_id'],row['decode_index']))
    exact_cross=[{'sha256':h,'occurrences':items} for h,items in byhash.items() if len({r for r,i in items})>1]
    best={};near=[]
    for i,x in enumerate(sampled):
        for y in sampled[i+1:]:
            if x['recording_id']==y['recording_id']:continue
            distance=(x['dhash']^y['dhash']).bit_count();pair=(x['recording_id'],y['recording_id'])
            if pair not in best or distance<best[pair]['hamming_distance']:
                best[pair]={'recording_a':pair[0],'recording_b':pair[1],'index_a':x['decode_index'],'index_b':y['decode_index'],'hamming_distance':distance}
            if distance<=4:
                mae=float(np.abs(x['thumbnail']-y['thumbnail']).mean())
                if mae<=3:near.append({'recording_a':pair[0],'recording_b':pair[1],'index_a':x['decode_index'],
                                      'index_b':y['decode_index'],'hamming_distance':distance,'gray32_mae':mae})
    duplicate_report={'all_decoded_frame_hash_count':len(framehashes),
        'within_recording_repeated_rgb_hashes':sum(len(items)-len({r for r,i in items}) for items in byhash.values()),
        'cross_recording_exact_rgb_groups':len(exact_cross),'exact_cross_recording_examples':exact_cross[:50],
        'near_duplicate_sample_count':len(sampled),'sampling':'12 evenly spaced decode indices per video (or all if fewer)',
        'candidate_definition':'64bit dHash hamming <=4 AND mean absolute 32x32 grayscale difference <=3/255',
        'near_duplicate_cross_recording_candidates':len(near),'candidate_examples':near[:100],
        'limitations':'Screening heuristic; similar thermal subjects/background can match. Candidate absence does not establish independent subjects/sessions or eliminate unsampled near duplicates.'}
    if overlay_images:
        sheet=Image.new('RGB',(300*len(overlay_images),400),'#202020')
        for i,im in enumerate(overlay_images):sheet.paste(im,(i*300,0))
        sheet.save(a.samples/'annotation_contact_sheet.png')
    if empty_previews:
        sheet=Image.new('RGB',(225*len(empty_previews),300),'black')
        for i,im in enumerate(empty_previews):sheet.paste(im,(225*i,0))
        sheet.save(a.samples/'empty_annotation_contact_sheet.png')
    (a.out/'empty_frame_sample_provenance.json').write_text(json.dumps(empty_provenance,indent=2))
    source_sha=hashlib.sha256(a.archive.read_bytes()).hexdigest()
    summary={'status':'real_dataset_audited','archive':str(a.archive),'archive_bytes':a.archive.stat().st_size,
        'archive_sha256':source_sha,'recordings':len(recordings),'recording_class_counts':dict(Counter(r['label'] for r in recordings)),
        'decoded_frames':len(framehashes),'annotation_frames':sum(q['annotation_frames'] for q in quality),
        'annotated_instances':sum(q['annotation_instances'] for q in quality),'class_instance_counts':dict(allclasses),
        'handgun_annotated_frames':sum(q['frames_with_handgun'] for q in quality),
        'empty_annotation_frames':sum(q['empty_annotation_frames'] for q in quality),
        'quality_issue_counts':dict(issues),'video_metadata_variants':[dict(zip(('width','height','codec','pixel_format'),v)) for v in sorted({(r['width'],r['height'],r['codec'],r['pixel_format']) for r in recordings})],
        'frame_alignment_status':{'count_matching_recordings':sum(q['frame_count_matches'] for q in quality),
            'max_timestamp_difference_s':max((q['timestamp_max_abs_difference_s'] for q in quality if q['timestamp_max_abs_difference_s'] is not None),default=None),
            'association':'JSON video order matched to decode order; equal counts and plausible overlays do not prove annotation temporal accuracy',
            'timestamp_offset_recordings':[{"recording_id":q['recording_id'],"max_abs_difference_s":q['timestamp_max_abs_difference_s']} for q in quality if q['timestamp_max_abs_difference_s'] is not None and q['timestamp_max_abs_difference_s']>1e-6]},
        'subject_ids':'not supplied; not inferred from filename I1 token','sessions':'unknown; date_captured values are annotation-export-like timestamps, not verified acquisition sessions',
        'coordinate_contract':'publisher xywh; stored values checked on exported video; MATLAB 1-based versus 0-based origin not explicitly defined, potential one-pixel convention uncertainty',
        'data_type':'colorized encoded thermal video; no radiometric temperature calibration established',
        'task_semantics':'publisher object-region and Person annotations; visual overlay checks needed; does not establish concealed weapon identity under arbitrary clothing',
        'audit_seconds':time.monotonic()-start,'software':{'av':av.__version__,'numpy':np.__version__},
        'duplicate_screen':{k:v for k,v in duplicate_report.items() if k not in ('candidate_examples','exact_cross_recording_examples')}}
    for path,obj in [('dataset_summary.json',summary),('annotation_quality.json',{'schema':'uclm_position_xywh','aggregate_issues':dict(issues),'recordings':quality}),('duplicate_screen.json',duplicate_report),('sample_provenance.json',sample_files)]:
        (a.out/path).write_text(json.dumps(obj,indent=2,allow_nan=False))
    write_csv(a.out/'recording_manifest.csv',recordings)
    write_csv(a.out/'archive_member_hashes.csv',hashes)
    write_csv(a.out/'decoded_frame_hashes.csv',framehashes)
    write_csv(a.out/'recording_nearest_dhash.csv',list(best.values()))
    print(json.dumps(summary,indent=2,allow_nan=False))

if __name__=='__main__':main()
