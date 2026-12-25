"""POST-HOC (not preregistered) seed sensitivity for study 3 Part B, motivated by study 4 addendum 2: re-evaluate the
cached study-3 images (and study 2's B1@1m cache for B1-ref) with CNN seeds 2027 and 2028, everything else exactly as
study 3. Read-only on all caches; writes results/physics/study3_posthoc/seed_sensitivity.json.

    .venv/bin/python -I tools/physics_study3_seed_sensitivity.py
"""
import functools, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import physics_study3 as s3, physics_evaluate as ev

cache = s3.dirs_for(1.0)["cache"]
keys = ("learner", "auroc", "leakage_masked_auroc", "test_sensitivity_at_val_threshold", "false_alarm_by_class",
        "mean_benign_false_alarm", "max_benign_false_alarm", "screening_ready")
out = {"note": "post hoc; seed 2026 = the preregistered results in results/physics/study3/*.json", "runs": []}
for seed in (2027, 2028):
    s3.fit_cnn = functools.partial(ev.fit_cnn, seed=seed)
    for cid in ("B1-ref", "B1-look3", "B1-ap0.6", "B1-ap0.8"):
        t = time.time()
        r = s3.evaluate_part_b(cid, cache, 1.0)
        row = {"cnn_seed": seed, "config": cid}
        for task in ("T1_weapon_vs_nonweapon", "T2_pistol_vs_nonweapon", "T3_knives_vs_nonweapon"):
            row[task] = {"image_bound": {k: r[task]["image_bound"][k] for k in keys},
                         "image_L2": {k: r[task]["image_L2"][k] for k in keys[1:]}}
        row["seconds"] = time.time() - t
        out["runs"].append(row)
        b = row["T1_weapon_vs_nonweapon"]["image_bound"]
        print(seed, cid, b["learner"], round(b["auroc"], 4), round(b["mean_benign_false_alarm"], 3), round(b["max_benign_false_alarm"], 3), flush=True)
dst = ROOT / "results/physics/study3_posthoc/seed_sensitivity.json"
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
print("wrote", dst)
