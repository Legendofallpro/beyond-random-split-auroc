#!/usr/bin/env python3
"""POST-HOC (not preregistered): power-bank confounder for the imaging configurations rated promising.

Adds a 14 x 7 cm metal-cased power bank, 2.5 cm proud of the skin (as thick as the pistol stands
off), as a fifth class. Two questions:
  (i)  out-of-distribution: the preregistered models (trained without power banks) - how often do they
       score a power bank above the gun-detection threshold that gives 90% sensitivity on test guns?
  (ii) retrained: gun vs {phone, keys, none, power bank} with power banks in training.
"""
import json
import sys
from pathlib import Path

import numpy as np

try:
    from . import physics_model as m
    from .physics_configs import all_runs, config, image_snr_db
    from .physics_evaluate import boot_ci, features, fit_cnn, fit_logreg, logmag
    from .physics_simulate import N_TEST, N_TRAIN, seed_for
    from .uclm_baseline import auroc
except ImportError:
    import physics_model as m
    from physics_configs import all_runs, config, image_snr_db
    from physics_evaluate import boot_ci, features, fit_cnn, fit_logreg, logmag
    from physics_simulate import N_TEST, N_TRAIN, seed_for
    from uclm_baseline import auroc


def main(run):
    sid, r = run.split("@"); r = float(r[:-1])
    idx = [i for i, x in enumerate(all_runs()) if x == (sid, r) or (x[0] == sid and abs(x[1] - r) < 1e-9)][0]
    cfg = config(sid, r); snr = image_snr_db(sid, r)
    pool = m.noise_pool_auto(cfg, 64, seed=idx)
    pb = {"train": [], "test": []}
    for split, n in (("train", N_TRAIN), ("test", N_TEST)):
        for i in range(n):
            img, _, _ = m.simulate("powerbank", cfg, seed_for(idx, 4, i, split), snr, pool)
            pb[split].append(img.astype(np.complex64))
    d = np.load(f"cache/physics/{run}.npz")
    lab, sp = d["labels"], d["splits"]
    L = logmag(d["images"]); Lpb = {k: logmag(np.stack(v)) for k, v in pb.items()}
    tr, te = sp == "train", sp == "test"
    out = {"run": run, "status": "POST_HOC"}
    # (i) preregistered-style models, trained without power banks
    ytr = (lab[tr] == 1).astype(int)
    lr = fit_logreg(features(L[tr]), ytr); cnn = fit_cnn(L[tr], ytr)
    for name, f in (("logreg", lambda X: lr(features(X))), ("cnn", cnn)):
        s_gun = f(L[te][lab[te] == 1]); s_pb = f(Lpb["test"])
        thr = np.quantile(s_gun, 0.10)                     # 90% sensitivity on test guns
        out[f"ood_{name}"] = {"gun_vs_powerbank_auroc": auroc(np.r_[s_gun, s_pb], np.r_[np.ones(len(s_gun)), np.zeros(len(s_pb))]),
                              "powerbank_false_alarm_at_90pct_sensitivity": float((s_pb >= thr).mean())}
    # (ii) retrained with power banks as benign
    Ltr = np.concatenate([L[tr], Lpb["train"]]); ytr2 = np.r_[ytr, np.zeros(len(Lpb["train"]), int)]
    Lte = np.concatenate([L[te], Lpb["test"]]); lte = np.r_[lab[te], np.full(len(Lpb["test"]), 4)]
    yte2 = (lte == 1).astype(int)
    lr2 = fit_logreg(features(Ltr), ytr2); cnn2 = fit_cnn(Ltr, ytr2)
    for name, s in (("logreg", lr2(features(Lte))), ("cnn", cnn2(Lte))):
        out[f"retrained_{name}"] = {"auroc": auroc(s, yte2), "ci95": boot_ci(s, yte2),
                                    "pairwise": {c: auroc(np.r_[s[lte == 1], s[lte == k]], np.r_[np.ones((lte == 1).sum()), np.zeros((lte == k).sum())])
                                                 for k, c in ((0, "vs_none"), (2, "vs_phone"), (3, "vs_keys"), (4, "vs_powerbank"))}}
    Path("results/physics/posthoc_powerbank_imaging").mkdir(parents=True, exist_ok=True)
    Path(f"results/physics/posthoc_powerbank_imaging/{run}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
