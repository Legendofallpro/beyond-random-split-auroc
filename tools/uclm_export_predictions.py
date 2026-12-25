#!/usr/bin/env python3
"""Export per-frame predictions of the frozen exploratory checkpoint (no retraining).

Writes one row per decoded frame with recording, frame index, ground truth, Person
presence, score, split and the validation-selected threshold, plus scaled annotation
boxes for diagnostics. Normalisation is recomputed from train frames exactly as in
uclm_baseline.py.
"""
import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

try:
    from .uclm_baseline import W, H, build_cnn, load_frames, threshold_at_fpr
except ImportError:
    from uclm_baseline import W, H, build_cnn, load_frames, threshold_at_fpr


def frame_boxes(zip_path,recordings):
    """Per recording, list (in video order) of {'Handgun':[...], 'Person':[...]} boxes scaled to W x H."""
    out={}
    with zipfile.ZipFile(zip_path) as z:
        for rid in recordings:
            obj=json.loads(z.read(rid+'/label.json'))
            cats={c['id']:c['name'] for c in obj['categories']};by={}
            for a in obj['annotations']:
                x,y,w,h=a['position'];v=obj['video'][0]
                sx,sy=W/v['width'],H/v['height']
                by.setdefault(a['image_id'],{}).setdefault(cats[a['category_id']],[]).append([x*sx,y*sy,w*sx,h*sy])
            out[rid]=[by.get(f['id'],{}) for f in obj['video']]
    return out


def load_model(checkpoint,dev):
    import torch
    m=build_cnn(torch);m.load_state_dict(torch.load(checkpoint,map_location='cpu'));return m.to(dev).eval()


def scores(model,x_norm,dev,batch=256):
    import torch
    out=[]
    with torch.no_grad():
        for i in range(0,len(x_norm),batch):
            xb=torch.tensor(np.ascontiguousarray(x_norm[i:i+batch].transpose(0,3,1,2)))
            out.append(torch.sigmoid(model(xb.to(dev))).cpu().squeeze(1).numpy())
    return np.concatenate(out)


def normalised(x,split):
    xf=x.astype(np.float32)/255;tr=split=='train'
    return (xf-xf[tr].mean((0,1,2)))/xf[tr].std((0,1,2)),xf[tr].mean((0,1,2))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--zip',default='data/UCLM_Thermal_Imaging_Dataset.zip')
    ap.add_argument('--split',default='results/benchmark/heldout_split.csv')
    ap.add_argument('--cache',default='cache/uclm_frames_96x128.npz')
    ap.add_argument('--checkpoint',default='checkpoints/uclm_exploratory_cnn.pt')
    ap.add_argument('--out',default='results/review')
    a=ap.parse_args()
    import torch
    dev='mps' if torch.backends.mps.is_available() else 'cpu'
    x,y,rec,sp=load_frames(a.zip,a.split,a.cache)
    xn,_=normalised(x,sp);s=scores(load_model(a.checkpoint,dev),xn,dev)
    thr=threshold_at_fpr(s[sp=='val'],y[sp=='val'],0.05)
    boxes=frame_boxes(a.zip,sorted(set(rec)))
    Path(a.out).mkdir(parents=True,exist_ok=True)
    idx=np.zeros(len(rec),int)
    for r in set(rec):m=np.flatnonzero(rec==r);idx[m]=np.arange(len(m))
    with open(Path(a.out)/'predictions.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['recording_id','frame_index','frames_in_recording','ground_truth_handgun','person_annotated','score','split','threshold'])
        for i in range(len(rec)):
            n=int((rec==rec[i]).sum())
            w.writerow([rec[i],idx[i],n,int(y[i]),int('Person' in boxes[rec[i]][idx[i]]),f'{s[i]:.8f}',sp[i],f'{thr:.8f}'])
    json.dump(boxes,open(Path(a.out)/'frame_boxes_96x128.json','w'))
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    print(json.dumps({'device':dev,'threshold':thr,'checkpoint_sha256':sha(a.checkpoint),'split_sha256':sha(a.split),
                      'predictions_sha256':sha(Path(a.out)/'predictions.csv')},indent=1))

if __name__=='__main__':main()
