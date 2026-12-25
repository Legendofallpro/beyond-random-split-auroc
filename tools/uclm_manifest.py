#!/usr/bin/env python3
"""Build a video/session-level UCLM inventory without guessing subject IDs or boxes.

This output is NOT a frame-level detection training dataset. Directory layout
comes from the publisher. Unrecognized files/scenarios are reported not silently
converted. Unknown subject/scene IDs must remain unknown.
"""
import argparse
import csv
import json
import zipfile
from collections import Counter,defaultdict
from pathlib import Path
try:
    from .archive_safety import validate_archive
except ImportError:
    from archive_safety import validate_archive


def from_zip(path):
    with zipfile.ZipFile(path) as z:
        validate_archive(z)
        files = [x for x in z.namelist() if not x.endswith('/')]
        scenarios=defaultdict(dict)
        for name in files:
            p=Path(name)
            # Identifies a recording only when nested under a supported class folder.
            if p.name.lower() not in ('video.mp4','label.json'):
                continue
            comps=p.parts
            candidate=[i for i,v in enumerate(comps) if v.lower() in ('handgun','no_gun')]
            if not candidate:continue
            i=candidate[-1]
            if len(comps)!=i+3:continue
            cls=comps[i].lower(); scenario=comps[i+1]
            key='/'.join(comps[:i+2])
            if p.name.lower() in scenarios[key]:
                raise ValueError(f'duplicate UCLM scenario member: {name}')
            scenarios[key][p.name.lower()] = name
            scenarios[key]['category_folder']=cls
            scenarios[key]['scenario_folder']=scenario
        rows=[]
        for key,d in sorted(scenarios.items()):
            video=d.get('video.mp4','');annotation=d.get('label.json','')
            ann_type='missing';ann_keys='';json_bytes=0
            if annotation:
                json_bytes=z.getinfo(annotation).file_size
                if json_bytes>30_000_000:
                    ann_type='oversized'
                else:
                    try:
                        obj=json.loads(z.read(annotation))
                        ann_type=type(obj).__name__
                        ann_keys='|'.join(sorted(obj.keys())) if isinstance(obj,dict) else ''
                    except (UnicodeError,ValueError):ann_type='INVALID'
            rows.append({'event_id':key, 'recording_id':key, 'published_label':1 if d['category_folder']=='handgun' else 0,
                        'class_folder':d['category_folder'],'scenario_folder':d['scenario_folder'],
                        'video_path':video,'annotation_path':annotation,
                        'video_bytes':z.getinfo(video).file_size if video else 0,
                        'annotation_bytes':json_bytes,'annotation_schema_type':ann_type,'annotation_top_keys':ann_keys,
                        'subject_id':'','site_id':'','split':'',
                        'review_required':'yes' if not video or not annotation or ann_type in ('INVALID','oversized') else 'no'})
    return rows


def report(rows):
    return {'recordings':len(rows),'publisher_directory_labels':dict(Counter(r['class_folder'] for r in rows)),
            'missing_videos':sum(not r['video_path'] for r in rows),
            'missing_annotations':sum(not r['annotation_path'] for r in rows),
            'invalid_or_oversize_annotations':sum(r['annotation_schema_type'] in ('INVALID','oversized') for r in rows),
            'subject_id_status':'UNKNOWN: not inferred from filenames',
            'ground_truth_warning':'Folder membership is video-level label, not verification of frame-level boxes; inspect label.json and frames before training.',
            'split_warning':'Cannot claim subject-independent results from recording-only IDs. Do not auto-split if subjects overlap.'}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('archive',type=Path)
    ap.add_argument('--out',type=Path,default=Path('results/uclm'))
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rows=from_zip(a.archive)
    if not rows:ap.error('No Handgun/No_Gun scenarios found; inspect dataset layout manually')
    path=a.out/'recording_manifest.csv'
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result=report(rows)
    (a.out/'recording_report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
