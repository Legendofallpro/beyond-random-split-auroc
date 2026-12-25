#!/usr/bin/env python3
"""Count deduplicated alerts per negative monitoring hour in continuous scenes.

Windows CSV: window_id,split,site_id,start_s,end_s,label (0/1)
Alarms CSV: alarm_id,window_id,time_s

Windows must be independent non-overlapping monitored intervals per site,
including across splits. Each site's intervals use one consistent time axis.
Alarms are already produced by a FROZEN inference threshold, and time_s
uses the same session time axis as start_s/end_s. This is not a model trainer.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def rate(windows,alarms,cooldown_s=5):
    if cooldown_s < 0 or not math.isfinite(cooldown_s):raise ValueError('invalid cooldown_s')
    groups=defaultdict(list);wdict={}; alarms_by_window=defaultdict(list)
    for w in windows:
        for k in ('window_id','site_id','split','start_s','end_s','label'):
            if not str(w.get(k,'')).strip():raise ValueError(f'missing window field {k}')
        if w['window_id'] in wdict:raise ValueError('duplicate window_id')
        if w['split'] not in ('val','test'):raise ValueError('split must be val or test')
        if w['label'] not in ('0','1'):raise ValueError('label must be 0/1')
        start=float(w['start_s']);end=float(w['end_s'])
        if not all(map(math.isfinite,[start,end])) or end<=start:raise ValueError('invalid window time interval')
        wd={**w,'start_s':start,'end_s':end}
        wdict[w['window_id']]=wd
        groups[str(w['site_id']).strip()].append(wd)
    for key, ws in groups.items():
        ws.sort(key=lambda w:w['start_s'])
        for a,b in zip(ws,ws[1:]):
            if b['start_s']<a['end_s']:raise ValueError(f'overlapping windows at {key}; monitoring time would be double counted')
    ids=set()
    for a in alarms:
        if a.get('alarm_id','') in ids:raise ValueError('duplicate alarm_id')
        if not str(a.get('alarm_id','')).strip():raise ValueError('missing alarm_id')
        ids.add(a['alarm_id'])
        wid=a.get('window_id')
        if wid not in wdict:raise ValueError(f'alarm references unknown window {wid}')
        t=float(a['time_s']);w=wdict[wid]
        if not math.isfinite(t) or not w['start_s']<=t<w['end_s']:
            raise ValueError('alarm time outside referenced window')
        alarms_by_window[wid].append(t)
    report={}
    for split in ('val','test'):
        ws=[w for w in wdict.values() if w['split']==split]
        if not ws:continue
        n_hours=sum((w['end_s']-w['start_s'])/3600 for w in ws if w['label']=='0')
        if n_hours<=0:raise ValueError(f'{split}: no negative monitoring time')
        false_alarms=0;positive_detected=0;positive_total=0;actual_alarm_counts=0
        for w in ws:
            ts=sorted(alarms_by_window.get(w['window_id'],[]));accepted=[]
            for t in ts:
                if not accepted or t-accepted[-1]>cooldown_s:accepted.append(t)
            actual_alarm_counts+=len(accepted)
            if w['label']=='0':false_alarms+=len(accepted)
            else:
                positive_total+=1;positive_detected+=bool(accepted)
        report[split]={'negative_monitoring_hours':n_hours,'deduplicated_false_alarms':false_alarms,
                       'false_alarms_per_negative_hour':false_alarms/n_hours,
                       'positive_windows':positive_total,'positive_windows_with_alarm':positive_detected,
                       'positive_window_sensitivity':(positive_detected/positive_total if positive_total else None),
                       'total_deduplicated_alarms':actual_alarm_counts}
    return {'cooldown_s':cooldown_s,'splits':report,
            'notes':['Use a threshold selected on independent validation data before logging test alarms.',
                     'Negative monitoring exposure is exclusive, validated non-overlapping intervals by site across splits on one time axis.',
                     'This estimates alarms per negative monitoring hour, NOT false-alarm probability per person.',
                     'Cooldown is defined relative to last accepted alert within each window; do not tune on test.']}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('windows',type=Path);p.add_argument('alarms',type=Path)
    p.add_argument('--cooldown-seconds',type=float,default=5)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    with a.windows.open(newline='',encoding='utf-8') as f:w=list(csv.DictReader(f))
    with a.alarms.open(newline='',encoding='utf-8') as f:ev=list(csv.DictReader(f))
    try:r=rate(w,ev,a.cooldown_seconds)
    except ValueError as e:p.error(str(e))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(r,indent=2),encoding='utf-8')
    print(json.dumps(r,indent=2))

if __name__=='__main__':main()
