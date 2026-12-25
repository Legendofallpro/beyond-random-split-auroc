#!/usr/bin/env python3
"""Exploratory within-subject, recording-held-out UCLM split.

Near-duplicate recording pairs are merged into one cluster so they always land in the
same split. Clusters are assigned per label toward 70/15/15 recording counts. This split
does NOT establish subject or environment independence (UCLM is one person, one room).
"""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

SPLITS=('train','val','test')
RATIOS=(0.70,0.15,0.15)


def clusters(ids,pairs):
    parent={i:i for i in ids}
    def find(x):
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    for a,b in pairs:
        for x in (a,b):
            if x not in parent:raise ValueError(f'unknown recording in pair: {x}')
        parent[find(a)]=find(b)
    groups={}
    for i in ids:groups.setdefault(find(i),[]).append(i)
    return [sorted(g) for g in groups.values()]


def assign(labels,pairs,seed):
    out={}
    for c in clusters(sorted(labels),pairs):
        if len({labels[r] for r in c})>1:raise ValueError(f'cluster has mixed labels: {c}')
    rng=random.Random(seed)
    for label in sorted(set(labels.values())):
        group=sorted((c for c in clusters(sorted(labels),pairs) if labels[c[0]]==label),key=lambda c:c[0])
        rng.shuffle(group)
        total=sum(map(len,group));target={s:r*total for s,r in zip(SPLITS,RATIOS)};have=dict.fromkeys(SPLITS,0)
        # Seed val/test with one cluster each so every split contains both labels.
        for split in ('val','test'):
            if group:
                c=min(group,key=len);group.remove(c)
                for r in c:out[r]=split
                have[split]+=len(c)
        for c in group:
            split=max(SPLITS,key=lambda s:target[s]-have[s])
            for r in c:out[r]=split
            have[split]+=len(c)
    return out


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest',default='results/uclm_audit/recording_manifest.csv')
    ap.add_argument('--duplicates',default='results/uclm_audit/duplicate_screen.json')
    ap.add_argument('--seed',type=int,default=2026)
    ap.add_argument('--out',default='results/benchmark/heldout_split.csv')
    a=ap.parse_args()
    rows=list(csv.DictReader(open(a.manifest,newline='')))
    labels={r['recording_id']:r['label'] for r in rows}
    pairs=sorted({(e['recording_a'],e['recording_b']) for e in json.load(open(a.duplicates))['candidate_examples']})
    split=assign(labels,pairs,a.seed)
    cl={r:i for i,c in enumerate(clusters(sorted(labels),pairs)) for r in c}
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    with open(a.out,'w',newline='') as f:
        w=csv.writer(f);w.writerow(['recording_id','label','cluster','split'])
        for r in sorted(labels):w.writerow([r,labels[r],cl[r],split[r]])
    summary={s:{l:sum(1 for r in split if split[r]==s and labels[r]==l) for l in ('0','1')} for s in SPLITS}
    print(json.dumps({'seed':a.seed,'pairs_merged':len(pairs),'counts':summary,'split_sha256':sha(a.out),
                      'manifest_sha256':sha(a.manifest)},indent=1))

if __name__=='__main__':main()
