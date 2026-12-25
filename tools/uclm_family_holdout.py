#!/usr/bin/env python3
"""Preregistered (v2 Part B) leave-one-scenario-family-out experiment. EXPLORATORY.

Family = filename tokens 3-4 (M/NM, C/NC); semantics undocumented by the publisher.
Same CNN/hyperparameters as v1; selection = lowest validation loss (ties -> earliest);
threshold = validation FPR <= 5%. One person, one room: not screening performance.
"""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np

try:
    from .uclm_baseline import auroc, bootstrap_auroc, build_cnn, load_frames, threshold_at_fpr
    from .uclm_heldout_split import clusters
except ImportError:
    from uclm_baseline import auroc, bootstrap_auroc, build_cnn, load_frames, threshold_at_fpr
    from uclm_heldout_split import clusters


def family(rid):
    t=rid.split('/')[-1].split('_');return f'{t[2]}_{t[3]}'


def gun_position(rid):
    if '/Handgun/' not in rid:return 'none'
    return next(t for t in rid.split('/')[-1].split('_') if t in ('AP','BDP','DP'))


def fold_split(labels,pairs,heldout,seed=2026,val_frac=0.2):
    """Held-out family -> test; others split per label into train/val by cluster."""
    out={r:'test' for r in labels if family(r)==heldout}
    rest={r:l for r,l in labels.items() if r not in out}
    rest_pairs=[p for p in pairs if p[0] in rest and p[1] in rest]
    if any((p[0] in out)!=(p[1] in out) for p in pairs):raise ValueError('near-duplicate pair crosses families')
    rng=random.Random(seed)
    for label in sorted(set(rest.values())):
        cl=sorted((c for c in clusters(sorted(rest),rest_pairs) if rest[c[0]]==label),key=lambda c:c[0]);rng.shuffle(cl)
        n=sum(map(len,cl));have=0
        for c in cl:
            split='val' if have<max(1,round(val_frac*n)) else 'train'
            if split=='val':have+=len(c)
            for r in c:out[r]=split
    return out


def train_fold(x,y,split,epochs,dev,torch):
    tr,va=split=='train',split=='val'
    xf=x.astype(np.float32)/255;mean=xf[tr].mean((0,1,2));std=xf[tr].std((0,1,2))
    X=torch.tensor(np.ascontiguousarray(((xf-mean)/std).transpose(0,3,1,2)));Y=torch.tensor(y,dtype=torch.float32)
    torch.manual_seed(2026);model=build_cnn(torch).to(dev)
    opt=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-4)
    pw=torch.tensor(float((y[tr]==0).sum()/(y[tr]==1).sum()),dtype=torch.float32,device=dev)
    lossf=torch.nn.BCEWithLogitsLoss(pos_weight=pw);evalf=torch.nn.BCEWithLogitsLoss(pos_weight=pw,reduction='sum')
    def predict(mask):
        model.eval();out=[];loss=0.0;ii=np.flatnonzero(mask)
        with torch.no_grad():
            for i in range(0,len(ii),256):
                lo=model(X[ii[i:i+256]].to(dev)).squeeze(1);loss+=evalf(lo,Y[ii[i:i+256]].to(dev)).item();out.append(torch.sigmoid(lo).cpu())
        return torch.cat(out).numpy(),loss/len(ii)
    tri=np.flatnonzero(tr);best=(float('inf'),None,0);hist=[]
    for ep in range(epochs):
        model.train();g=torch.Generator().manual_seed(2026+ep);perm=tri[torch.randperm(len(tri),generator=g).numpy()]
        for i in range(0,len(perm),64):
            b=perm[i:i+64];xb=X[b].clone();flip=torch.rand(len(b),generator=g)<0.5;xb[flip]=xb[flip].flip(3)
            loss=lossf(model(xb.to(dev)).squeeze(1),Y[b].to(dev));opt.zero_grad();loss.backward();opt.step()
        sv,vl=predict(va);hist.append(dict(epoch=ep+1,val_loss=vl,val_auroc=auroc(sv,y[va])))
        if vl<best[0]:best=(vl,{k:t.detach().cpu().clone() for k,t in model.state_dict().items()},ep+1)
    model.load_state_dict(best[1]);sv,_=predict(va);thr=threshold_at_fpr(sv,y[va],0.05)
    st,_=predict(split=='test')
    return dict(selected_epoch=best[2],history=hist,threshold=thr,state=best[1]),st


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--zip',default='data/UCLM_Thermal_Imaging_Dataset.zip')
    ap.add_argument('--split',default='results/benchmark/heldout_split.csv')
    ap.add_argument('--cache',default='cache/uclm_frames_96x128.npz')
    ap.add_argument('--duplicates',default='results/uclm_audit/duplicate_screen.json')
    ap.add_argument('--out',default='results/family_holdout')
    ap.add_argument('--epochs',type=int,default=15)
    a=ap.parse_args()
    import torch
    dev='mps' if torch.backends.mps.is_available() else 'cpu'
    x,y,rec,_=load_frames(a.zip,a.split,a.cache)
    labels={r['recording_id']:r['label'] for r in csv.DictReader(open(a.split,newline=''))}
    pairs=sorted({(e['recording_a'],e['recording_b']) for e in json.load(open(a.duplicates))['candidate_examples']})
    Path(a.out).mkdir(parents=True,exist_ok=True);Path('checkpoints').mkdir(exist_ok=True);summary={}
    rows=[]
    for fam in ('M_NC','NM_C','NM_NC'):
        fs=fold_split(labels,pairs,fam);split=np.array([fs[r] for r in rec])
        info,st=train_fold(x,y,split,a.epochs,dev,torch);thr=info['threshold']
        ckpt=Path('checkpoints')/f'uclm_family_{fam}.pt';torch.save(info['state'],ckpt)
        te=split=='test';yt,rt=y[te],rec[te];p=st>=thr
        per=[]
        for r in sorted(set(rt)):
            k=rt==r;per.append(dict(recording_id=r,gun_position=gun_position(r),frames=int(k.sum()),gun_frames=int(yt[k].sum()),flagged_fraction=float(p[k].mean())))
        pos={}
        for gp in sorted({q['gun_position'] for q in per}):
            k=np.array([gun_position(r)==gp for r in rt]);pos[gp]=dict(recordings=len({r for r in rt[k]}),frames=int(k.sum()),flagged_fraction=float(p[k].mean()))
        boxes=json.load(open('results/review/frame_boxes_96x128.json'))
        idx=np.zeros(len(rec),int)
        for r in set(rec):m=np.flatnonzero(rec==r);idx[m]=np.arange(len(m))
        person=np.array(['Person' in boxes[rec[i]][idx[i]] for i in np.flatnonzero(te)])
        summary[fam]=dict(heldout_family=fam,counts={s:{l:sum(1 for r in fs if fs[r]==s and labels[r]==l) for l in ('0','1')} for s in ('train','val','test')},
            frames={s:int((split==s).sum()) for s in ('train','val','test')},selected_epoch=info['selected_epoch'],threshold=thr,
            test_auroc=auroc(st,yt),test_auroc_95ci_recording_bootstrap=bootstrap_auroc(st,yt,rt),
            sensitivity=float(p[yt==1].mean()),fpr=float(p[yt==0].mean()) if (yt==0).any() else None,
            tp=int((p&(yt==1)).sum()),pos=int((yt==1).sum()),fp=int((p&(yt==0)).sum()),neg=int((yt==0).sum()),
            person_present_auroc=auroc(st[person],yt[person]),by_gun_position=pos,per_recording=per,history=info['history'],
            checkpoint=str(ckpt))
        for i,r in enumerate(rt):rows.append([fam,r,int(idx[np.flatnonzero(te)[i]]),int(yt[i]),f'{st[i]:.8f}',f'{thr:.8f}'])
        print(fam,{k:v for k,v in summary[fam].items() if k not in('per_recording','history')},flush=True)
    with open(Path(a.out)/'predictions.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['heldout_family','recording_id','frame_index','ground_truth_handgun','score','threshold']);w.writerows(rows)
    json.dump(summary,open(Path(a.out)/'results.json','w'),indent=1)

if __name__=='__main__':main()
