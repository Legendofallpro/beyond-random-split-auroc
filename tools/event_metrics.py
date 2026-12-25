#!/usr/bin/env python3
"""Evaluation of EVENT-level binary scores with validation-selected threshold.

Required columns: event_id, split (val/test), label (0/1), score (0..1).
Do NOT train/tune on test. This tool has no deployed-alert or frame-level claims.
"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path


def confusion(rows,t):
    tp=fp=tn=fn=0
    for r in rows:
        predicted=int(float(r['score'])>=t); label=int(r['label'])
        if predicted and label:tp+=1
        elif predicted:fp+=1
        elif label:fn+=1
        else:tn+=1
    return {'tp':tp,'fp':fp,'tn':tn,'fn':fn}


def summary(c):
    tp,fp,tn,fn=(c[k] for k in ('tp','fp','tn','fn'))
    div=lambda a,b: a/b if b else None
    return {**c,'sensitivity':div(tp,tp+fn),'specificity':div(tn,tn+fp),
            'precision':div(tp,tp+fp),'fpr':div(fp,fp+tn)}


def select_threshold(validation,max_fpr):
    max_fpr=validate_max_fpr(max_fpr)
    if not any(int(r['label'])==0 for r in validation):
        raise ValueError('Validation split needs negative events to set false positive rate')
    if not any(int(r['label'])==1 for r in validation):
        raise ValueError('Validation split needs positive events to optimize sensitivity')
    # Include a no-alert option above maximum observed score.
    thresholds=sorted({float(r['score']) for r in validation}|{math.nextafter(1.0,math.inf)})
    eligible=[t for t in thresholds if summary(confusion(validation,t))['fpr']<=max_fpr]
    if not eligible: raise ValueError('No eligible threshold')
    # Choose maximum validation sensitivity at constrained FPR; tie => higher threshold.
    return max(eligible,key=lambda t:(summary(confusion(validation,t))['sensitivity'] or 0,t))


def validate_max_fpr(max_fpr):
    try:
        value=float(max_fpr)
    except (TypeError,ValueError):
        raise ValueError('max_fpr must be finite within [0,1]') from None
    if not math.isfinite(value) or not 0<=value<=1:
        raise ValueError('max_fpr must be finite within [0,1]')
    return value


def evaluate(rows,max_fpr):
    max_fpr=validate_max_fpr(max_fpr)
    seen=set()
    for row in rows:
        for key in ('event_id','split','label','score'):
            if key not in row or row[key] is None or not str(row[key]).strip():raise ValueError(f'Missing {key}')
        event_id=str(row['event_id']).strip()
        if event_id in seen:raise ValueError('Duplicate event_id, aggregate frames before evaluation')
        seen.add(event_id)
        if row['label'] not in ('0','1'):raise ValueError('label must be 0 or 1')
        if row['split'] not in ('val','test'):raise ValueError('Only val/test rows supported')
        if not (0<=float(row['score'])<=1):raise ValueError('Score must be within [0,1]')
    validation=[r for r in rows if r['split']=='val']
    test=[r for r in rows if r['split']=='test']
    if not validation or not test:raise ValueError('Both val and test required')
    threshold=select_threshold(validation,max_fpr)
    return {'threshold_selected_from_validation':threshold,'validation':summary(confusion(validation,threshold)),
            'test':summary(confusion(test,threshold)),'maximum_validation_fpr':max_fpr,
            'limitations':['No uncertainty intervals computed: resample independent acquisitions/groups.',
                           'False alarms/hour requires elapsed monitored time and an alert deduplication rule.',
                           'Scores are not calibrated probabilities unless separately verified.']}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('scores',type=Path)
    p.add_argument('--max-val-fpr',type=float,default=0.05);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if not 0<=args.max_val_fpr<=1:p.error('max-val-fpr outside [0,1]')
    with args.scores.open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
    result=evaluate(rows,args.max_val_fpr)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
