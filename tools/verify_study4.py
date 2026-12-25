"""Independent score-only verifier for study 4 Part B (long gun on approach, active 78 GHz).

Recomputes every Part B number in results/physics/study4/partB.json from the SAVED SCORE FILES alone
(results/physics/study4/eval_cache/scores_B_D{1,2}_R{25,15,8}_{T1,T0}_ens3.npz). It does not import the study code.
Rebuilt here from the preregistration and the stored metadata only:
  - labels: class-major order; validation = training draws 240..299 of each class (60 per class), test = 100 per class;
  - T1 = long gun (rifle, shotgun) vs every other class; T0 = any object vs none;
  - carry mode per test draw: seeded permutation of [0,1,2,...] % 3 with SeedSequence([2028, 4, class, 1, 7]) (prereg);
  - learner chosen per stage by validation AUROC (L2 only if strictly higher); threshold = 10th percentile of validation
    positives (90% sensitivity); fusion = mean of chosen learners' logits over {25}, {25,15}, {25,15,8};
  - detectable = AUROC >= 0.90, worst benign FA <= 0.20, test sensitivity >= 0.85, masked AUROC < 0.60.
AUROC is computed by explicit pairwise comparison (Mann-Whitney), a different implementation from the study's rank formula.
Bootstrap CIs are not re-checked.

    .venv/bin/python -I tools/verify_study4.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/physics/study4"
CLASSES = ("none", "rifle", "shotgun", "umbrella", "crutch", "tripod", "laptop", "water_bottle")
MODES = ("front_vertical", "front_diagonal", "side_leg")
LONG = {"rifle", "shotgun"}
RANGES = (25, 15, 8)
STAGES = ((0,), (0, 1), (0, 1, 2))
N_VAL, N_TEST, SEED_ROOT = 60, 100, 2028
TOL = 1e-9


def auc_pairs(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    p, n = s[y == 1], s[y == 0]
    d = p[:, None] - n[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def band(a, leak):
    if leak > 0.6:
        return "FLAGGED_LEAKAGE"
    return "physically_promising" if a >= 0.90 else "uncertain" if a >= 0.70 else "not_supported"


def stage(sv, st, sm, yv, yte, nte, mte, rifle_pairs):
    thr = float(np.quantile(sv[yv == 1], 0.10))
    far = {c: float((st[nte == c] >= thr).mean()) for c in np.unique(nte[yte == 0])}
    sens = float((st[yte == 1] >= thr).mean())
    r = {"val_auroc": auc_pairs(sv, yv), "auroc": auc_pairs(st, yte), "leakage_masked_auroc": auc_pairs(sm, yte),
         "val_threshold": thr, "test_sensitivity_at_val_threshold": sens, "false_alarm_by_class": far,
         "mean_benign_false_alarm": float(np.mean(list(far.values()))), "max_benign_false_alarm": float(max(far.values()))}
    r["detectable"] = bool(r["auroc"] >= 0.90 and r["max_benign_false_alarm"] <= 0.20 and sens >= 0.85
                           and r["leakage_masked_auroc"] < 0.60)
    r["band"] = band(r["auroc"], r["leakage_masked_auroc"])
    bm = {}
    for mi, mn in enumerate(MODES):
        sel = mte == mi
        ss, ys, ns = st[sel], yte[sel], nte[sel]
        bm[mn] = {"n": int(sel.sum()), "auroc": auc_pairs(ss, ys), "sensitivity": float((ss[ys == 1] >= thr).mean()),
                  "false_alarm_by_class": {c: float((ss[ns == c] >= thr).mean()) for c in np.unique(ns[ys == 0])}}
    r["by_mode"] = bm
    if rifle_pairs:
        r["pairwise_auroc_rifle_vs"] = {c: auc_pairs(np.r_[st[nte == "rifle"], st[nte == c]],
                                                     np.r_[np.ones(N_TEST), np.zeros(N_TEST)]) for c in ("umbrella", "crutch", "tripod")}
    return r


def compare(saved, mine, path, issues, counter):
    if isinstance(mine, dict):
        for k, v in mine.items():
            if k not in saved:
                issues.append(f"{path}.{k}: missing in saved")
                continue
            compare(saved[k], v, f"{path}.{k}", issues, counter)
    elif isinstance(mine, (bool, str)) or mine is None:
        counter[0] += 1
        if saved != mine:
            issues.append(f"{path}: saved {saved!r} vs recomputed {mine!r}")
    else:
        counter[0] += 1
        if saved is None or abs(float(saved) - float(mine)) > TOL:
            issues.append(f"{path}: saved {saved!r} vs recomputed {mine!r}")


def main():
    saved = json.loads((OUT / "partB.json").read_text())
    names_v = np.repeat(np.array(CLASSES), N_VAL)
    names_t = np.repeat(np.array(CLASSES), N_TEST)
    modes_t = np.concatenate([np.random.default_rng(np.random.SeedSequence([SEED_ROOT, 4, ci, 1, 7])).permutation(np.arange(N_TEST) % 3)
                              for ci in range(len(CLASSES))])
    tasks = {"T1": lambda c: c in LONG, "T0": lambda c: c != "none"}
    issues, counter, decisions = [], [0], {}
    for D in (1, 2):
        a = saved[f"aperture_{D}"]
        for task, pos in tasks.items():
            yv = np.array([pos(c) for c in names_v]).astype(int)
            yt = np.array([pos(c) for c in names_t]).astype(int)
            chosen = {}
            for il, R in enumerate(RANGES):
                z = dict(np.load(OUT / "eval_cache" / f"scores_B_D{D}_R{R}_{task}_ens3.npz"))
                sc = {k: (z[f"{k}_val"], z[f"{k}_te"], z[f"{k}_tem"]) for k in ("image_L1", "image_L2")}
                if len(sc["image_L1"][0]) != len(yv) or len(sc["image_L1"][1]) != len(yt):
                    issues.append(f"D{D} R{R} {task}: score length mismatch")
                    continue
                va1, va2 = auc_pairs(sc["image_L1"][0], yv), auc_pairs(sc["image_L2"][0], yv)
                lrn = "image_L2" if va2 > va1 else "image_L1"
                chosen[il] = sc[lrn]
                r = stage(*sc[lrn], yv, yt, names_t, modes_t, task == "T1")
                r.update(learner=lrn, val_auroc_L1=va1, val_auroc_L2=va2)
                compare(a["single_look"][str(R)][task], r, f"D{D}.single.{R}.{task}", issues, counter)
                decisions[f"D{D} single {R} m {task}"] = (r["auroc"], r["max_benign_false_alarm"], r["detectable"])
            for stg in STAGES:
                fused = tuple(np.mean([chosen[il][j] for il in stg], axis=0) for j in range(3))
                r = stage(*fused, yv, yt, names_t, modes_t, task == "T1")
                key = "+".join(str(RANGES[il]) for il in stg)
                compare(a["cumulative"][key][task], r, f"D{D}.cumulative.{key}.{task}", issues, counter)
                decisions[f"D{D} cumulative {key} {task}"] = (r["auroc"], r["max_benign_false_alarm"], r["detectable"])
        for kind in ("single_look", "cumulative"):
            det = [st for st, v in a[kind].items() if v["T1"]["detectable"]]
            want = det[0] if det else "not detectable by 8 m"
            counter[0] += 1
            if a["answer"][kind]["farthest_detectable_stage"] != want:
                issues.append(f"D{D}.answer.{kind}: saved {a['answer'][kind]['farthest_detectable_stage']!r} vs {want!r}")
    for kind in ("single_look", "cumulative"):
        for st in saved["aperture_1"][kind]:
            r1, r2 = saved["aperture_1"][kind][st]["T1"], saved["aperture_2"][kind][st]["T1"]
            e = saved["aperture_effect"][f"{kind}:{st}"]
            for k, v in (("d_auroc_2m_minus_1m", r2["auroc"] - r1["auroc"]),
                         ("d_max_FA_2m_minus_1m", r2["max_benign_false_alarm"] - r1["max_benign_false_alarm"])):
                counter[0] += 1
                if abs(e[k] - v) > TOL:
                    issues.append(f"aperture_effect.{kind}:{st}.{k}")
    for k, (au, fa, det) in decisions.items():
        if k.endswith("T1"):
            print(f"  {k:28s} AUROC {au:.3f}  worst benign FA {fa:.2f}  detectable {det}")
    print(f"compared {counter[0]} fields")
    if issues:
        print(f"ISSUES ({len(issues)}):")
        for i in issues[:40]:
            print("  " + i)
        sys.exit(1)
    print("VERIFIED (study 4 Part B, 0 issues)")


if __name__ == "__main__":
    main()
