#!/usr/bin/env python3
"""Recompute benchmark metrics from an exported predictions CSV only (numpy + stdlib).

Frames within a recording are correlated: they are not independent screening encounters.
Alarm episodes are contiguous runs of above-threshold negative frames, reported for
operational context only.
"""
import argparse
import csv
import json

import numpy as np

try:
    from .uclm_baseline import auroc, bootstrap_auroc
except ImportError:
    from uclm_baseline import auroc, bootstrap_auroc


def read(path):
    rows=list(csv.DictReader(open(path,newline='')))
    col=lambda k,t=str:np.array([t(r[k]) for r in rows])
    return dict(rec=col('recording_id'),idx=col('frame_index',int),y=col('ground_truth_handgun',int),
                person=col('person_annotated',int),s=col('score',float),split=col('split'),thr=float(rows[0]['threshold']))


def episodes(flags):
    """Number of contiguous True runs."""
    flags=np.asarray(flags,bool);return int(flags[0])+int((flags[1:]&~flags[:-1]).sum()) if len(flags) else 0


def confusion(y,p):
    return dict(tp=int((p&(y==1)).sum()),fn=int((~p&(y==1)).sum()),fp=int((p&(y==0)).sum()),tn=int((~p&(y==0)).sum()))


def rates(c):
    pos=c['tp']+c['fn'];neg=c['fp']+c['tn']
    return dict(sensitivity=c['tp']/pos if pos else None,specificity=c['tn']/neg if neg else None,fpr=c['fp']/neg if neg else None)


def summarise(d,split,thr=None):
    thr=d['thr'] if thr is None else thr
    m=d['split']==split;y,s,rec,idx,person=d['y'][m],d['s'][m],d['rec'][m],d['idx'][m],d['person'][m];p=s>=thr
    c=confusion(y,p);out=dict(frames=int(m.sum()),recordings=len(set(rec)),auroc=auroc(s,y),
        auroc_95ci_recording_bootstrap=bootstrap_auroc(s,y,rec),confusion=c,**rates(c))
    pm=person==1
    out['person_present_frames_only']=dict(frames=int(pm.sum()),auroc=auroc(s[pm],y[pm]),**rates(confusion(y[pm],p[pm])))
    out['no_person_frames']=dict(frames=int((~pm).sum()),gun_frames=int(y[~pm].sum()),alarms=int(p[~pm].sum()))
    per=[]
    for r in sorted(set(rec)):
        k=rec==r;o=np.argsort(idx[k]);yy,pp,pe=y[k][o],p[k][o],person[k][o]
        cc=confusion(yy,pp);neg=yy==0
        per.append(dict(recording_id=r,frames=int(k.sum()),**cc,**rates(cc),
            negative_frames_with_person=int((neg&(pe==1)).sum()),negative_frames_without_person=int((neg&(pe==0)).sum()),
            fp_with_person=int((pp&neg&(pe==1)).sum()),fp_without_person=int((pp&neg&(pe==0)).sum()),
            false_alarm_episodes=episodes(pp&neg),
            within_recording_auroc=auroc(s[k],y[k])))
    out['per_recording']=per
    ng=[q for q in per if q['tp']+q['fn']==0]
    out['no_gun_recordings']=dict(count=len(ng),with_any_alarm=sum(q['fp']>0 for q in ng),
        note='Each No_Gun recording is one walk/pose sequence by the same single subject; not an independent screening encounter population.')
    return out


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--predictions',default='results/review/predictions.csv')
    ap.add_argument('--out',default='results/review/reproduced_metrics.json');a=ap.parse_args()
    d=read(a.predictions);res={'threshold':d['thr'],**{s:summarise(d,s) for s in ('val','test')}}
    json.dump(res,open(a.out,'w'),indent=1)
    t=res['test'];print(json.dumps({k:v for k,v in t.items() if k!='per_recording'},indent=1))
    for q in t['per_recording']:print(q['recording_id'].split('/',1)[1],{k:q[k] for k in ('tp','fn','fp','tn','fp_with_person','fp_without_person','false_alarm_episodes','within_recording_auroc')})

if __name__=='__main__':main()
