"""Post-hoc diagnostic for study-4 gate G0b (addendum 2): is the +5.2 pp mean-benign-FA difference a backend effect or
learner (CNN seed) variation? Read-only on all caches.

1. Relative L2 difference, Metal (precise kernel) vs stored study-2 B1@1m images, per image (same seeds, same order check).
2. T1 with study 3's evaluate_images on both image sets, CNN seeds 2026 (preregistered), 2027, 2028.

    .venv/bin/python tools/physics_study4_gate0b_diag.py
"""
import functools, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import physics_study3 as s3, physics_study2 as s2, physics_objects3d as o3, physics_evaluate as ev

d = np.load(s2.CACHE / "B1@1m.npz")
Q = [np.load(ROOT / "cache/physics_study4/gate0b" / f"{k}.npz") for k in o3.CLASSES2]
cat = lambda key: np.concatenate([q[key] for q in Q])
metal = dict(images=cat("images"), matched_empty=cat("matched_empty"), masks=cat("masks"), labels=cat("labels"), splits=cat("splits"))
assert (metal["labels"] == d["labels"]).all() and (metal["splits"] == d["splits"]).all(), "order mismatch"
a, b = metal["images"].reshape(len(metal["images"]), -1), d["images"].reshape(len(d["images"]), -1)
rel = np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)
out = {"image_rel_l2": {"median": float(np.median(rel)), "p99": float(np.quantile(rel, 0.99)), "max": float(rel.max())}, "runs": []}
print(out["image_rel_l2"], flush=True)
n_train = int(s3.counts(1.0)[0])
for seed in (2026, 2027, 2028):
    s3.fit_cnn = functools.partial(ev.fit_cnn, seed=seed)
    for name, src in (("stored_study2", d), ("metal_precise", metal)):
        t = time.time()
        r = s3.evaluate_images(src["images"], src["matched_empty"], src["masks"], src["labels"], src["splits"], n_train)["T1_weapon_vs_nonweapon"]
        row = {"cnn_seed": seed, "images": name, "learner": r["image_bound"]["learner"], "auroc": r["image_bound"]["auroc"],
               "mean_benign_FA": r["image_bound"]["mean_benign_false_alarm"], "max_benign_FA": r["image_bound"]["max_benign_false_alarm"],
               "L2_auroc": r["image_L2"]["auroc"], "L2_mean_FA": r["image_L2"]["mean_benign_false_alarm"], "seconds": time.time() - t}
        out["runs"].append(row); print(row, flush=True)
dst = ROOT / "results/physics/study4/gate0b_diagnostic.json"
dst.write_text(json.dumps(out, indent=1))
print("wrote", dst)
