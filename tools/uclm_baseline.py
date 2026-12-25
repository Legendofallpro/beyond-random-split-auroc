#!/usr/bin/env python3
"""EXPLORATORY frame-level handgun-annotation baseline on UCLM (one person, one room).

Implements research/preregistration_uclm_exploratory_v1.md. Results do not estimate
screening performance on other people or places.
"""
import argparse
import csv
import io
import json
from pathlib import Path
import time
import zipfile

import numpy as np

W,H=96,128


def auroc(scores,labels):
    labels=np.asarray(labels).astype(bool);scores=np.asarray(scores,dtype=float)
    npos=labels.sum();nneg=(~labels).sum()
    if npos==0 or nneg==0:return float('nan')
    order=np.argsort(scores,kind='mergesort');ranks=np.empty(len(scores))
    sorted_s=scores[order];i=0
    while i<len(scores):
        j=i
        while j+1<len(scores) and sorted_s[j+1]==sorted_s[i]:j+=1
        ranks[order[i:j+1]]=(i+j)/2+1;i=j+1
    return float((ranks[labels].sum()-npos*(npos+1)/2)/(npos*nneg))


def threshold_at_fpr(scores,labels,max_fpr):
    """Lowest observed score threshold whose FPR (score >= t) is <= max_fpr."""
    neg=np.sort(np.asarray(scores)[np.asarray(labels)==0])
    for t in np.unique(scores):
        if (neg>=t).mean()<=max_fpr:return float(t)
    return float('inf')


def bootstrap_auroc(scores,labels,groups,n=2000,seed=2026):
    rng=np.random.default_rng(seed);ug=np.unique(groups);idx={g:np.flatnonzero(groups==g) for g in ug};vals=[]
    for _ in range(n):
        take=np.concatenate([idx[g] for g in rng.choice(ug,len(ug))])
        v=auroc(scores[take],labels[take])
        if not np.isnan(v):vals.append(v)
    return float(np.percentile(vals,2.5)),float(np.percentile(vals,97.5))


def load_frames(zip_path,split_csv,cache):
    if Path(cache).exists():
        d=np.load(cache,allow_pickle=False);return d['x'],d['y'],d['rec'],d['split']
    import av
    from PIL import Image
    try:from .archive_safety import validate_archive
    except ImportError:from archive_safety import validate_archive
    split={r['recording_id']:r['split'] for r in csv.DictReader(open(split_csv,newline=''))}
    xs,ys,recs,sp=[],[],[],[]
    with zipfile.ZipFile(zip_path) as z:
        validate_archive(z)
        for rid in sorted(split):
            obj=json.loads(z.read(rid+'/label.json'))
            cats={c['id']:c['name'].lower() for c in obj['categories']}
            gun={a['image_id'] for a in obj['annotations'] if cats.get(a['category_id'])=='handgun'}
            frames=obj['video']
            with av.open(io.BytesIO(z.read(rid+'/video.mp4'))) as c:
                for i,f in enumerate(c.decode(video=0)):
                    if i>=len(frames):break
                    xs.append(np.asarray(f.to_image().resize((W,H),Image.BILINEAR),dtype=np.uint8))
                    ys.append(int(frames[i]['id'] in gun));recs.append(rid);sp.append(split[rid])
    x,y,rec,s=np.stack(xs),np.array(ys,np.int8),np.array(recs),np.array(sp)
    Path(cache).parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(cache,x=x,y=y,rec=rec,split=s)
    return x,y,rec,s


def build_cnn(torch):
    nn=torch.nn;layers=[];c=3
    for o in (16,32,64,128):layers+=[nn.Conv2d(c,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU(),nn.MaxPool2d(2)];c=o
    return nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(c,1))


def logreg(xtr,ytr,xev,epochs=300,lr=0.1,l2=1e-3):
    mu,sd=xtr.mean(0),xtr.std(0)+1e-6;a=(xtr-mu)/sd;b=(xev-mu)/sd
    w=np.zeros(a.shape[1]);bias=0.0;pw=(ytr==0).sum()/max((ytr==1).sum(),1);sw=np.where(ytr==1,pw,1.0)
    for _ in range(epochs):
        p=1/(1+np.exp(-(a@w+bias)));g=sw*(p-ytr)
        w-=lr*(a.T@g/len(a)+l2*w);bias-=lr*g.mean()
    return 1/(1+np.exp(-(b@w+bias)))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--zip',default='data/UCLM_Thermal_Imaging_Dataset.zip')
    ap.add_argument('--split',default='results/benchmark/heldout_split.csv')
    ap.add_argument('--cache',default='cache/uclm_frames_96x128.npz')
    ap.add_argument('--out',default='results/benchmark')
    ap.add_argument('--checkpoint',default='checkpoints/uclm_exploratory_cnn.pt')
    ap.add_argument('--epochs',type=int,default=15)
    a=ap.parse_args()
    import torch
    torch.manual_seed(2026);np.random.seed(2026)
    dev='mps' if torch.backends.mps.is_available() else 'cpu'
    x,y,rec,sp=load_frames(a.zip,a.split,a.cache)
    tr,va,te=(sp=='train'),(sp=='val'),(sp=='test')
    xf=x.astype(np.float32)/255;mean=xf[tr].mean((0,1,2));std=xf[tr].std((0,1,2))
    X=torch.tensor(np.ascontiguousarray(((xf-mean)/std).transpose(0,3,1,2)));Y=torch.tensor(y,dtype=torch.float32)
    model=build_cnn(torch).to(dev)
    opt=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-4)
    lossf=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((y[tr]==0).sum()/(y[tr]==1).sum()),dtype=torch.float32,device=dev))
    def predict(mask):
        model.eval();out=[]
        with torch.no_grad():
            for i in range(0,mask.sum(),256):out.append(torch.sigmoid(model(X[mask][i:i+256].to(dev))).cpu())
        return torch.cat(out).squeeze(1).numpy()
    tri=np.flatnonzero(tr);history=[];best=(-1,None);t0=time.time()
    for ep in range(a.epochs):
        model.train();g=torch.Generator().manual_seed(2026+ep);perm=tri[torch.randperm(len(tri),generator=g).numpy()];tot=0
        for i in range(0,len(perm),64):
            b=perm[i:i+64];xb=X[b].clone();flip=torch.rand(len(b),generator=g)<0.5;xb[flip]=xb[flip].flip(3)
            loss=lossf(model(xb.to(dev)).squeeze(1),Y[b].to(dev));opt.zero_grad();loss.backward();opt.step();tot+=loss.item()*len(b)
        v=auroc(predict(va),y[va]);history.append({'epoch':ep+1,'train_loss':tot/len(perm),'val_auroc':v})
        print(history[-1],flush=True)
        if v>best[0]:best=(v,{k:t.detach().cpu().clone() for k,t in model.state_dict().items()},ep+1)
    model.load_state_dict(best[1]);Path(a.checkpoint).parent.mkdir(parents=True,exist_ok=True);torch.save(best[1],a.checkpoint)
    sv=predict(va);thr=threshold_at_fpr(sv,y[va],0.05)
    # Test evaluated once, after selection is frozen.
    st=predict(te);yt=y[te];rt=rec[te]
    gray=lambda m:np.asarray([np.asarray(f[::4,::4].mean(2)) for f in xf[m]]).reshape(m.sum(),-1)
    lr_val=logreg(gray(tr),y[tr],gray(va));lr_test=logreg(gray(tr),y[tr],gray(te))
    lr_thr=threshold_at_fpr(lr_val,y[va],0.05)
    hg=np.array(['/Handgun/' in r for r in rt])
    def rates(s,t):
        p=s>=t;return {'sensitivity':float(p[yt==1].mean()),'fpr':float(p[yt==0].mean()),
                       'tp':int((p&(yt==1)).sum()),'pos':int((yt==1).sum()),'fp':int((p&(yt==0)).sum()),'neg':int((yt==0).sum())}
    ci=bootstrap_auroc(st,yt,rt)
    per_rec=[{'recording_id':r,'label':'Handgun' if '/Handgun/' in r else 'No_Gun','frames':int((rt==r).sum()),
              'gun_frames':int(yt[rt==r].sum()),'frac_over_threshold':float((st[rt==r]>=thr).mean())} for r in np.unique(rt)]
    res={'status':'EXPLORATORY_SAME_PERSON_SAME_ROOM','preregistration':'research/preregistration_uclm_exploratory_v1.md',
         'device':dev,'torch':torch.__version__,'train_seconds':round(time.time()-t0,1),
         'frames':{s:int((sp==s).sum()) for s in ('train','val','test')},
         'positive_frames':{s:int(y[sp==s].sum()) for s in ('train','val','test')},
         'selected_epoch':best[2],'val_auroc':best[0],'threshold_val_fpr_le_0.05':thr,
         'cnn_test':{'auroc':auroc(st,yt),'auroc_95ci_recording_bootstrap':ci,**rates(st,thr),
                     'shortcut_check_auroc_within_handgun_recordings':auroc(st[hg],yt[hg])},
         'logreg_test':{'auroc':auroc(lr_test,yt),'auroc_95ci_recording_bootstrap':bootstrap_auroc(lr_test,yt,rt),
                        'threshold':lr_thr,'sensitivity':float((lr_test>=lr_thr)[yt==1].mean()),'fpr':float((lr_test>=lr_thr)[yt==0].mean()),
                        'shortcut_check_auroc_within_handgun_recordings':auroc(lr_test[hg],yt[hg])},
         'majority_test':{'auroc':0.5,'accuracy':float(max(yt.mean(),1-yt.mean()))},
         'history':history,'per_test_recording':per_rec}
    Path(a.out).mkdir(parents=True,exist_ok=True)
    json.dump(res,open(Path(a.out)/'exploratory_results.json','w'),indent=1)
    print(json.dumps({k:v for k,v in res.items() if k not in ('history','per_test_recording')},indent=1))

if __name__=='__main__':main()
