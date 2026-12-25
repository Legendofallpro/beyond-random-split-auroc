#!/usr/bin/env python3
"""Leakage-resistant split of examples based on connected subject/session/scene IDs.

Input CSV must have row_id and label plus each requested --group-cols. Any rows
sharing ANY group identifier stay in one partition, including transitive links.
Refuse to split if fewer than 3 independent connected components exist.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

class UnionFind:
    def __init__(self,n): self.parent=list(range(n))
    def find(self,x):
        while self.parent[x]!=x:
            self.parent[x]=self.parent[self.parent[x]]; x=self.parent[x]
        return x
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a!=b:self.parent[b]=a


def assign(rows,cols,seed=2026,ratios=(.7,.15,.15)):
    if not cols or any(not isinstance(c,str) or not c.strip() for c in cols):
        raise ValueError('group columns must be nonempty and unique')
    cols=[c.strip() for c in cols]
    if len(set(cols))!=len(cols):
        raise ValueError('group columns must be nonempty and unique')
    try:
        ratios=tuple(float(x) for x in ratios)
    except (TypeError,ValueError):
        raise ValueError('Ratios must contain exactly 3 finite values >0 and sum to 1') from None
    if len(ratios)!=3 or any(not math.isfinite(x) or x<=0 for x in ratios) or abs(sum(ratios)-1)>1e-8:
        raise ValueError('Ratios must contain exactly 3 finite values >0 and sum to 1')
    for i,r in enumerate(rows):
        for c in ['row_id','label',*cols]:
            if c not in r or r[c] is None or not str(r[c]).strip():
                raise ValueError(f'row {i}: missing {c}; do not invent missing groups')
    if len({str(r['row_id']).strip() for r in rows})!=len(rows):
        raise ValueError('row_id must be unique after whitespace normalization')
    uf=UnionFind(len(rows)); identifiers={}
    for i,r in enumerate(rows):
        for col in cols:
            k=(col,str(r[col]).strip())
            if k in identifiers: uf.union(i,identifiers[k])
            else: identifiers[k]=i
    groups=defaultdict(list)
    for i in range(len(rows)): groups[uf.find(i)].append(i)
    if len(groups)<3:
        raise ValueError(f'Only {len(groups)} independent components; cannot make 3 disjoint splits. Collect more groups or revise protocol.')
    # Largest groups first; deterministic hashed tie-breaking. Greedy approximate split,
    # never claiming optimal stratification. Reserve one component per split.
    ordered=sorted(groups.values(),key=lambda g:(-len(g),hashlib.sha256((str(seed)+';'+','.join(sorted(str(rows[i]['row_id']).strip() for i in g))).encode()).hexdigest()))
    total=len(rows); target=[r*total for r in ratios]
    global_labels=Counter(x['label'] for x in rows)
    desired=[{k:v*ratios[j] for k,v in global_labels.items()} for j in range(3)]
    counts=[0,0,0]; labelcounts=[Counter(),Counter(),Counter()]; partitions={}
    for t,g in enumerate(ordered):
        group_labels=Counter(rows[i]['label'] for i in g)
        candidates=range(3) if t>=3 else [t]
        def score(j):
            new_count=counts[j]+len(g)
            count_error=(new_count-target[j])**2/max(target[j],1)
            label_error=sum((labelcounts[j][k]+group_labels[k]-desired[j][k])**2/max(desired[j][k],1) for k in global_labels)
            over=max(0,new_count-target[j])**2/max(target[j],1)
            return 2*over + .4*count_error + .25*label_error
        split=min(candidates,key=lambda j:(score(j),j))
        counts[split]+=len(g); labelcounts[split].update(group_labels)
        for i in g: partitions[rows[i]['row_id']]=['train','val','test'][split]
    return partitions, {'rows':len(rows),'independent_groups':len(groups),'split_rows':dict(zip(['train','val','test'],counts)),
                       'split_labels':{s:dict(labelcounts[i]) for i,s in enumerate(['train','val','test'])},
                       'group_columns':cols,'seed':seed,'warning':'Approximate balance only; inspect small-class representation and reject invalid splits.'}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('manifest',type=Path)
    ap.add_argument('--group-cols',nargs='+',required=True)
    ap.add_argument('--seed',type=int,default=2026)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    with a.manifest.open(newline='',encoding='utf-8') as f:
        reader=csv.DictReader(f)
        columns=reader.fieldnames or []
        normalized=[c.strip() for c in columns]
        if len(set(normalized))!=len(normalized):ap.error('manifest has duplicate column headers')
        if 'split' in normalized:ap.error('manifest already has a split column; refusing to overwrite it')
        rows=list(reader)
    if not rows: ap.error('manifest has no rows')
    try: assignments,report=assign(rows,a.group_cols,a.seed)
    except ValueError as e: ap.error(str(e))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])+['split']);w.writeheader()
        for r in rows: w.writerow({**r,'split':assignments[r['row_id']]})
    a.output.with_suffix('.report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
