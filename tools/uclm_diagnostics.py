#!/usr/bin/env python3
"""Preregistered (v2 Part A) shortcut diagnostics on the frozen v1 checkpoint.

DIAGNOSTIC ONLY: masks use ground-truth boxes at inference and produce
out-of-distribution images. Nothing here is deployable performance.
"""
import argparse
import json
from pathlib import Path

import numpy as np

try:
    from .uclm_baseline import W, H, auroc, load_frames, logreg, threshold_at_fpr
    from .uclm_export_predictions import load_model, normalised, scores
except ImportError:
    from uclm_baseline import W, H, auroc, load_frames, logreg, threshold_at_fpr
    from uclm_export_predictions import load_model, normalised, scores


def expand(box,frac):
    x,y,w,h=box;return [x-w*frac/2,y-h*frac/2,w*(1+frac),h*(1+frac)]


def box_mask(boxes,frac=0.0,shape=(H,W)):
    """Boolean HxW mask, True inside any (expanded) box, clipped to the image."""
    m=np.zeros(shape,bool)
    for b in boxes:
        x,y,w,h=expand(b,frac);x0,y0=max(int(np.floor(x)),0),max(int(np.floor(y)),0)
        x1,y1=min(int(np.ceil(x+w)),shape[1]),min(int(np.ceil(y+h)),shape[0])
        if x1>x0 and y1>y0:m[y0:y1,x0:x1]=True
    return m


def control_box(gun,person,rng,tries=200):
    """Same-size box inside the person box that does not overlap the gun box; None if impossible."""
    gx,gy,gw,gh=gun;px,py,pw,ph=person
    if gw>pw or gh>ph:return None
    for _ in range(tries):
        x=rng.uniform(px,px+pw-gw);y=rng.uniform(py,py+ph-gh)
        if x+gw<=gx or gx+gw<=x or y+gh<=gy or gy+gh<=y:return [x,y,gw,gh]
    return None


def masked(xn,keep=None,fill=None):
    out=xn.copy()
    if fill is not None:out[fill]=0.0
    if keep is not None:out[~keep]=0.0
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--zip',default='data/UCLM_Thermal_Imaging_Dataset.zip')
    ap.add_argument('--split',default='results/benchmark/heldout_split.csv')
    ap.add_argument('--cache',default='cache/uclm_frames_96x128.npz')
    ap.add_argument('--checkpoint',default='checkpoints/uclm_exploratory_cnn.pt')
    ap.add_argument('--boxes',default='results/review/frame_boxes_96x128.json')
    ap.add_argument('--out',default='results/review/diagnostics.json')
    a=ap.parse_args()
    import torch
    dev='mps' if torch.backends.mps.is_available() else 'cpu'
    x,y,rec,sp=load_frames(a.zip,a.split,a.cache);xn,_=normalised(x,sp);model=load_model(a.checkpoint,dev)
    allb=json.load(open(a.boxes));idx=np.zeros(len(rec),int)
    for r in set(rec):m=np.flatnonzero(rec==r);idx[m]=np.arange(len(m))
    bx=[allb[rec[i]][idx[i]] for i in range(len(rec))]
    base=scores(model,xn,dev);thr=threshold_at_fpr(base[sp=='val'],y[sp=='val'],0.05)
    person=np.array(['Person' in b for b in bx]);rng=np.random.default_rng(2026)
    res={'status':'DIAGNOSTIC_ONLY_GROUND_TRUTH_BOXES_AT_INFERENCE','threshold':thr}
    def biggest(bs):return max(bs,key=lambda b:b[2]*b[3])
    for split in ('test','val'):
        S=np.flatnonzero(sp==split);ys=y[S];r={}
        r['D0_auroc']=auroc(base[S],ys)
        pm=lambda i,f:box_mask(bx[i].get('Person',[]),f)
        d1=np.stack([masked(xn[i],fill=pm(i,0.1)) for i in S]);d2=np.stack([masked(xn[i],keep=pm(i,0.0)) if person[i] else np.zeros_like(xn[i]) for i in S])
        s1,s2=scores(model,d1,dev),scores(model,d2,dev)
        r['D1_background_only']=dict(auroc=auroc(s1,ys),sensitivity=float((s1>=thr)[ys==1].mean()),fpr=float((s1>=thr)[ys==0].mean()))
        r['D2_person_only']=dict(auroc=auroc(s2,ys),sensitivity=float((s2>=thr)[ys==1].mean()),fpr=float((s2>=thr)[ys==0].mean()))
        G=[i for i in S if y[i]==1 and 'Handgun' in bx[i]];d3,d3c,d4,used=[],[],[],[]
        for i in G:
            gun=expand(biggest(bx[i]['Handgun']),0.2);ctrl=control_box(gun,biggest(bx[i]['Person']),rng) if 'Person' in bx[i] else None
            if ctrl is None:continue
            used.append(i);d3.append(masked(xn[i],fill=box_mask([gun])));d3c.append(masked(xn[i],fill=box_mask([ctrl])));d4.append(masked(xn[i],keep=box_mask([gun])))
        b0=base[used];s3,s3c,s4=(scores(model,np.stack(v),dev) for v in (d3,d3c,d4))
        sens=lambda s:float((s>=thr).mean())
        r['D3_gun_masking']=dict(gun_frames_used=len(used),gun_frames_skipped_no_control=len(G)-len(used),
            sensitivity_unmasked=sens(b0),sensitivity_gun_masked=sens(s3),sensitivity_control_masked=sens(s3c),sensitivity_gun_only=sens(s4),
            median_score_unmasked=float(np.median(b0)),median_score_gun_masked=float(np.median(s3)),median_score_control_masked=float(np.median(s3c)),median_score_gun_only=float(np.median(s4)),
            excess_sensitivity_drop_pp=100*((sens(b0)-sens(s3))-(sens(b0)-sens(s3c))))
        per={}
        for rid in sorted({rec[i] for i in used}):
            k=[j for j,i in enumerate(used) if rec[i]==rid]
            per[rid.split('/',1)[1]]=dict(frames=len(k),unmasked=sens(b0[k]),gun_masked=sens(s3[k]),control_masked=sens(s3c[k]),gun_only=sens(s4[k]))
        r['D3_per_recording']=per
        pos=np.array([idx[i]/max((rec==rec[i]).sum()-1,1) for i in S])
        r['D5_frame_position_auroc']=auroc(pos,ys)
        tr=np.flatnonzero(sp=='train')
        col=lambda I:np.concatenate([x[I].reshape(len(I),-1,3).mean(1),x[I].reshape(len(I),-1,3).std(1)],1).astype(float)
        r['D6_colour_stats_logreg_auroc']=auroc(logreg(col(tr),y[tr],col(S)),ys)
        def geo(I):
            out=[]
            for i in I:
                ps=bx[i].get('Person',[]);b=biggest(ps) if ps else [0,0,0,0];out.append([len(ps),*b])
            return np.array(out,float)
        r['D7_person_geometry_logreg_auroc']=auroc(logreg(geo(tr),y[tr],geo(S)),ys)
        d8={}
        for rid in sorted(set(rec[S])):
            k=np.flatnonzero((rec==rid)&person);yy=y[k]
            if len(set(yy))==2:d8[rid.split('/',1)[1]]=dict(person_frames=len(k),no_gun_person_frames=int((yy==0).sum()),
                auroc=auroc(base[k],yy),fp_at_threshold=int(((base[k]>=thr)&(yy==0)).sum()))
        r['D8_within_recording_person_present']=d8
        res[split]=r
    t=res['test'];d3=t['D3_gun_masking']
    res['decision_rules_test']=dict(
        object_linked_signal_supported=bool(d3['excess_sensitivity_drop_pp']>=30 and d3['median_score_gun_only']>=thr),
        shortcut_suspected=bool(t['D1_background_only']['auroc']>=0.8 or max(t['D5_frame_position_auroc'],t['D6_colour_stats_logreg_auroc'],t['D7_person_geometry_logreg_auroc'])>=0.9),
        within_handgun_auroc_supports_object=bool(all(v['auroc']>=0.8 for v in t['D8_within_recording_person_present'].values()) and d3['excess_sensitivity_drop_pp']>=30))
    Path(a.out).parent.mkdir(parents=True,exist_ok=True);json.dump(res,open(a.out,'w'),indent=1)
    print(json.dumps(res,indent=1))

if __name__=='__main__':main()
