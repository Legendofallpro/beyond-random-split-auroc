#!/usr/bin/env python3
"""POST-HOC diagnostic for runs flagged by the leakage control (masked AUROC > 0.6).

Hypothesis: residual signal outside the 1-PSF mask is PSF sidelobe energy from the (bright, specular)
object itself, not a simulator shortcut. Test: re-run the control with the mask dilated by 2x and 3x
the original dilation; if the masked AUROC falls to ~0.5, the leak is object-originated sidelobes.
"""
import json
import sys
from pathlib import Path

import numpy as np

try:
    from .physics_evaluate import TASKS, features, fit_logreg, fit_cnn, logmag
    from .uclm_baseline import auroc
except ImportError:
    from physics_evaluate import TASKS, features, fit_logreg, fit_cnn, logmag
    from uclm_baseline import auroc


def dilate(mask, r):
    out = mask.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy * dy + dx * dx <= r * r:
                out |= np.roll(np.roll(mask, dy, axis=-2), dx, axis=-1)
    return out


def main(run):
    d = np.load(f"cache/physics/{run}.npz")
    meta = json.loads(str(d["meta"]))
    lab, sp = d["labels"], d["splits"]
    tr, te = sp == "train", sp == "test"
    L = logmag(d["images"])
    px = 0.2 / 39
    base_r = int(np.ceil(meta["mask_dilation_m"] / px))
    out = {"run": run, "status": "POST_HOC_DIAGNOSTIC", "base_dilation_px": base_r}
    for task, fy in TASKS.items():
        ytr, yte = fy(lab[tr]), fy(lab[te])
        lr = fit_logreg(features(L[tr]), ytr)
        cnn = fit_cnn(L[tr], ytr)
        rows = {}
        for mult in (1, 2, 3):
            m = d["masks"][te] if mult == 1 else dilate(d["masks"][te], base_r * (mult - 1))
            Lm = logmag(np.where(m, d["matched_empty"][te], d["images"][te]))
            rows[f"x{mult}"] = {"logreg": auroc(lr(features(Lm)), yte), "cnn": auroc(cnn(Lm), yte),
                                "mean_mask_fraction": float(m.mean())}
        out[task] = rows
    Path("results/physics/leak_diagnostics").mkdir(parents=True, exist_ok=True)
    Path(f"results/physics/leak_diagnostics/{run}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
