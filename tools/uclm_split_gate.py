#!/usr/bin/env python3
"""Record whether audited UCLM metadata permits a screening split.

This preflight never silently freezes a partition. An empty split column is a
blocked/unassigned recording, not a test-set negative or a usable train split.
Published cohort linkage is source evidence, never a guessed subject identity.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
try:from .group_split import assign
except ImportError:from group_split import assign


def assess(rows, policy):
    if not rows:raise ValueError('empty recording manifest')
    cols=policy.get('required_group_columns')
    if not isinstance(cols,list) or not cols or not all(isinstance(c,str) and c.strip() for c in cols):
        raise ValueError('policy requires explicit nonempty group columns')
    missing={c:sum(not str(r.get(c,'') or '').strip() for r in rows) for c in cols}
    reasons=[f'{c} missing for {n}/{len(rows)} recordings' for c,n in missing.items() if n]
    result={'rows':len(rows),'required_group_columns':cols,'missing_group_rows':missing,
            'frozen_assignments':0,'known_train_val_test_overlap':'not applicable: no partitions assigned',
            'near_duplicate_clearance':'not cleared: heuristic candidates require review',
            'subject_disjoint_claim':False,'session_disjoint_claim':False,'recording_disjoint_experiment_run':False}
    if policy.get('reported_single_cohort'):
        # This grouping expresses the paper's single-cohort assertion. It is not
        # populated into subject_id or inferred from filenames/pixels.
        linked=[{**r,'published_cohort_link':'source_reported_single_cohort'} for r in rows]
        try:assign(linked,['published_cohort_link'])
        except ValueError as e:result['reported_cohort_splitter_rejection']=str(e)
        result['reported_cohort_components']=1
        reasons.append('Published UCLM study reports the same individual and room; no independent-subject holdout established')
    result['status']='blocked' if reasons else 'requires_manual_protocol_and_duplicate_review'
    result['blockers']=reasons
    result['allowed_future_scope']='A separately preregistered within-subject recording-held-out exploratory study is possible; it does not establish independent-person screening'
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest',type=Path)
    p.add_argument('--policy',type=Path,default=Path('configs/uclm_split_policy.json'))
    p.add_argument('--out',type=Path,default=Path('results/splits_manifest.csv'))
    a=p.parse_args()
    with a.manifest.open(newline='') as f:rows=list(csv.DictReader(f))
    policy=json.loads(a.policy.read_text())
    try:result=assess(rows,policy)
    except ValueError as e:p.error(str(e))
    result.update(source_manifest=str(a.manifest),source_manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
                  policy=str(a.policy),policy_sha256=hashlib.sha256(a.policy.read_bytes()).hexdigest(),
                  cohort_evidence_url=policy.get('cohort_evidence_url'),cohort_evidence_locator=policy.get('cohort_evidence_locator'))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    fields=[k for k in rows[0] if k not in ('split','assignment_status')]+['split','assignment_status']
    with a.out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:w.writerow({**r,'split':'','assignment_status':result['status']})
    result['output_manifest_sha256']=hashlib.sha256(a.out.read_bytes()).hexdigest()
    a.out.with_suffix('.audit.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':main()
