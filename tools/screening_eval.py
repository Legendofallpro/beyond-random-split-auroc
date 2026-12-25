#!/usr/bin/env python3
"""Evaluate three screening modes *separately* using per-encounter scores.

CSV fields: encounter_id, mode, split, label, score. Optional: subject_id,
session_id, source_video_id. Each score must be *already aggregated* per encounter
using a predeclared pipeline. No raw-frame predictions are invented.

Do not interpret false positive encounters as false alarms/hour. For time rates,
we need deduplicated alerts and actual negative monitoring intervals.
"""
import argparse
import csv
import json
import math
from collections import Counter,defaultdict
from pathlib import Path
try:
    from .event_metrics import evaluate  # imported as package by tests
except ImportError:
    from event_metrics import evaluate  # executed as a standalone CLI

MODES=('portable_targeted','fixed_walkthrough','fixed_standoff')

def audit_and_evaluate(rows, max_validation_fpr=0.05):
    if not rows:raise ValueError('No rows')
    if not (0<=max_validation_fpr<=1):raise ValueError('max_validation_fpr outside [0,1]')
    seen=set();by_mode=defaultdict(list)
    for r in rows:
        for key in ('encounter_id','mode','split','label','score'):
            if key not in r or not str(r[key]).strip():raise ValueError(f'Missing {key}')
        if r['mode'] not in MODES:raise ValueError(f'Unsupported mode: {r["mode"]}')
        if r['split'] not in ('val','test'):raise ValueError('split must be val/test')
        if r['label'] not in ('0','1'):raise ValueError('label must be 0 or 1')
        try:score=float(r['score'])
        except ValueError:raise ValueError('Non-numeric score')
        if not math.isfinite(score) or not (0<=score<=1):raise ValueError('score must be finite within [0,1]')
        key=(r['mode'],str(r['encounter_id']).strip())
        if key in seen:raise ValueError(f'Duplicate encounter within mode: {key}')
        seen.add(key)
        by_mode[r['mode']].append(r)

    outputs={}; notes=[]
    for mode, subset in sorted(by_mode.items()):
        for split in ('val','test'):
            labels={r['label'] for r in subset if r['split']==split}
            if labels!={'0','1'}:raise ValueError(f'{mode}/{split} requires both positive and negative encounters (found {sorted(labels)})')
        # Explicit disjointness checks whenever identifiers are present.
        checked=[];unknown=[]
        for col in ('subject_id','session_id','source_video_id'):
            known=[(r,'' if r.get(col) is None else str(r[col]).strip()) for r in subset]
            val={identity for r,identity in known if identity and r['split']=='val'}
            test={identity for r,identity in known if identity and r['split']=='test'}
            overlap=val&test
            if overlap:raise ValueError(f'{mode}: {col} overlaps val/test: {sorted(overlap)[:5]}')
            if any(not identity for _,identity in known):unknown.append(col)
            else:checked.append(col)
        # Delegate threshold setting to validation-only implementation.
        adapted=[{'event_id':r['encounter_id'],'split':r['split'],'label':r['label'],'score':r['score']} for r in subset]
        result=evaluate(adapted,max_validation_fpr)
        outputs[mode]={**result,'counts':{split:{'positive':sum(r['split']==split and r['label']=='1' for r in subset),
                                                   'negative':sum(r['split']==split and r['label']=='0' for r in subset)}
                                         for split in ('val','test')},
                       'disjointness_checked':checked,'disjointness_unknown':unknown}
        if unknown:notes.append(f'{mode}: no independence claim for missing IDs: {", ".join(unknown)}')
    return {'evaluation_unit':'One independently defined screening encounter/person, not frame',
            'modes':outputs,'notes':notes,
            'limitations':['Scores and events are input records; this tool does NOT process sensing data or run a weapon detector.',
                            'No claim of false alarms/hour without a continuous monitored-time alert log.',
                            'Validation/test IDs checked, but train partition and near-duplicate content need separate audit.',
                            'Threshold estimates are noisy with few independent negative encounters.']}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('events',type=Path)
    p.add_argument('--max-val-fpr',type=float,default=0.05)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    with a.events.open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
    try:r=audit_and_evaluate(rows,a.max_val_fpr)
    except ValueError as e:p.error(str(e))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(r,indent=2),encoding='utf-8')
    print(json.dumps(r,indent=2))

if __name__=='__main__':main()
