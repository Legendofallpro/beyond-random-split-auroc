"""POST-HOC diagnostic (not preregistered) for study 4 Part A: is the drop vs study 3 (same 0.8 m panel) caused by the
new school lookalikes, or by something in the Part A simulation? Re-evaluates the cached Part A images with study 4's own
Part A evaluator (3-seed CNN) on the subset of classes study 3 also had (none, keys, phone_case + the 3 weapons).
Read-only on caches; writes results/physics/study4/partA_diag_oldclasses.json.
    .venv/bin/python -I tools/physics_study4_partA_diag.py
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import physics_study4 as s4

d = s4.load_a(ROOT / "cache/physics_study4", "B1-ap0.8", s4.N_TRAIN, s4.N_TEST)
names = np.array(s4.CLASSES_A)[d["labels"]]
keep_names = {"none", "keys", "phone_case", "pistol3d", "knife_metal", "knife_ceramic"}
keep = np.array([n in keep_names for n in names])
test_rows = d["splits"] == "test"
keep_te = keep[test_rows]
sub = {k: (v[keep] if len(v) == len(keep) else v[keep_te]) for k, v in d.items()}
res = s4.evaluate_images_a(sub, s4.N_TRAIN)
out = {"note": "post hoc; Part A images, classes restricted to those shared with study 3", "classes": sorted(keep_names)}
for t in res:
    b = res[t]["image_bound"]
    out[t] = {k: b[k] for k in ("learner", "auroc", "leakage_masked_auroc", "test_sensitivity_at_val_threshold", "false_alarm_by_class", "mean_benign_false_alarm")}
    print(t, b["learner"], round(b["auroc"], 3), {k: round(v, 2) for k, v in b["false_alarm_by_class"].items()})
(ROOT / "results/physics/study4/partA_diag_oldclasses.json").write_text(json.dumps(out, indent=1, default=float))
