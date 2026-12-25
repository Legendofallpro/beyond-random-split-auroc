#!/usr/bin/env python3
"""POST-HOC (not preregistered) margin sweep of the D3 gun-masking diagnostic.

Checks whether a gun heat footprint larger than the publisher box explains the null
D3 result. Diagnostic only; same frozen v1 checkpoint, test gun frames with a person box.
"""
import json

import numpy as np

try:
    from .uclm_baseline import load_frames, threshold_at_fpr
    from .uclm_export_predictions import load_model, normalised, scores
    from .uclm_diagnostics import box_mask, control_box, expand, masked
except ImportError:
    from uclm_baseline import load_frames, threshold_at_fpr
    from uclm_export_predictions import load_model, normalised, scores
    from uclm_diagnostics import box_mask, control_box, expand, masked


def main():
    import torch
    dev='mps' if torch.backends.mps.is_available() else 'cpu'
    x,y,rec,sp=load_frames('data/UCLM_Thermal_Imaging_Dataset.zip','results/benchmark/heldout_split.csv','cache/uclm_frames_96x128.npz')
    xn,_=normalised(x,sp);model=load_model('checkpoints/uclm_exploratory_cnn.pt',dev)
    allb=json.load(open('results/review/frame_boxes_96x128.json'));idx=np.zeros(len(rec),int)
    for r in set(rec):m=np.flatnonzero(rec==r);idx[m]=np.arange(len(m))
    base=scores(model,xn,dev);thr=threshold_at_fpr(base[sp=='val'],y[sp=='val'],0.05)
    big=lambda bs:max(bs,key=lambda b:b[2]*b[3]);out={'status':'POST_HOC_DIAGNOSTIC_ONLY','threshold':thr,'rows':[]}
    G=[i for i in np.flatnonzero(sp=='test') if y[i]==1 and 'Handgun' in allb[rec[i]][idx[i]] and 'Person' in allb[rec[i]][idx[i]]]
    for margin in (0.2,0.5,1.0,2.0,3.0):
        rng=np.random.default_rng(2026);g,c,used=[],[],[]
        for i in G:
            b=allb[rec[i]][idx[i]];gun=expand(big(b['Handgun']),margin);ctrl=control_box(gun,big(b['Person']),rng)
            if ctrl is None:continue
            used.append(i);g.append(masked(xn[i],fill=box_mask([gun])));c.append(masked(xn[i],fill=box_mask([ctrl])))
        if not used:out['rows'].append(dict(margin=margin,frames=0));continue
        sg,sc=scores(model,np.stack(g),dev),scores(model,np.stack(c),dev);b0=base[used]
        out['rows'].append(dict(margin=margin,frames=len(used),sens_unmasked=float((b0>=thr).mean()),sens_gun_masked=float((sg>=thr).mean()),
            sens_control_masked=float((sc>=thr).mean()),median_unmasked=float(np.median(b0)),median_gun_masked=float(np.median(sg)),median_control_masked=float(np.median(sc))))
    json.dump(out,open('results/review/posthoc_margin_sweep.json','w'),indent=1);print(json.dumps(out['rows'],indent=0))

if __name__=='__main__':main()
