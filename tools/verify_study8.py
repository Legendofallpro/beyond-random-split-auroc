#!/usr/bin/env python3
"""Independent score-only verification of study 8 (physics/PREREGISTRATION_STUDY8.md).

Recomputes from the SAVED SCORE FILES alone (results/physics/study8/eval_cache/scores_*.npz): learner choice by validation AUROC
(ties to L1), the validation 90%-sensitivity threshold, test AUROC, sensitivity, per-class false alarms, the masked-control AUROC, the
learnable-empty-control AUROC, cumulative mean-logit fusion, the two-sided [0.40, 0.60] control window, the detectable rule, and the
primary answer (lowest a_coat). Labels, splits and carry modes are rebuilt here from the fixed layout (class order, 300 train with
validation = indices 240-299, 100 test per class, study-4 seed root 2028); they are cross-checked against names/modes stored in the score files.

It does NOT import physics_study8 (nor any evaluation function from the study modules): numpy and the standard library only.

  python tools/verify_study8.py [--out results/physics/study8] [--root DIR]    # --root: smoke/scratch layout (DIR/results)
Exit status 0 iff every recomputed number agrees with the saved JSON (tolerance 1e-9) and all decisions agree.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

CLASSES = ("none", "rifle", "shotgun", "umbrella", "crutch", "tripod", "laptop", "water_bottle")
GUNS = ("rifle", "shotgun")
RANGES = (25.0, 15.0, 8.0)
STAGES = ((0,), (0, 1), (0, 1, 2))
SEED_ROOT = 2028
COATS = (0.9, 0.7, 0.5)
AUROC_MIN, FA_MAX, SENS_MIN, SENS_TARGET = 0.90, 0.20, 0.85, 0.90
LO, HI = 0.40, 0.60
TOL = 1e-9


def auc(score, y):
    """Mann-Whitney AUROC with average ranks for ties."""
    score, y = np.asarray(score, dtype=np.float64), np.asarray(y)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = 0.5 * (i + j) + 1.0
        i = j + 1
    r = np.empty(len(s))
    r[order] = ranks
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def layout(n_train=300, n_test=100):
    names_val, names_te, modes_te = [], [], []
    for ci, c in enumerate(CLASSES):
        names_val += [c] * (n_train - 240)
        names_te += [c] * n_test
        rng = np.random.default_rng(np.random.SeedSequence([SEED_ROOT, 4, ci, 1, 7]))
        modes_te += list(rng.permutation(np.arange(n_test) % 3))
    return np.array(names_val), np.array(names_te), np.array(modes_te)


def y_t1(names):
    return np.array([c in GUNS for c in names]).astype(int)


def y_t0(names):
    return np.array([c != "none" for c in names]).astype(int)


def stage_numbers(sv, st, sm, yv, yte, nte, ctrl):
    thr = float(np.quantile(sv[yv == 1], 1 - SENS_TARGET))
    far = {c: float((st[nte == c] >= thr).mean()) for c in np.unique(nte[yte == 0])}
    out = dict(auroc=auc(st, yte), val_auroc=auc(sv, yv), val_threshold=thr, test_sensitivity_at_val_threshold=float((st[yte == 1] >= thr).mean()),
               max_benign_false_alarm=max(far.values()), false_alarm_by_class=far, leakage_masked_auroc=auc(sm, yte))
    if ctrl is not None:
        out["empty_control_auroc"] = auc(ctrl, yte)
    core = out["auroc"] >= AUROC_MIN and out["max_benign_false_alarm"] <= FA_MAX and out["test_sensitivity_at_val_threshold"] >= SENS_MIN
    out["masked_in_window"] = LO <= out["leakage_masked_auroc"] <= HI
    out["ctrl_in_window"] = None if ctrl is None else bool(LO <= out["empty_control_auroc"] <= HI)
    out["detectable"] = bool(core and out["masked_in_window"] and out["ctrl_in_window"])
    return out


def recompute_config(cache_dir, cid, netd, tasks=("T1", "T0")):
    nv, nte, mte = layout()
    res = {}
    for task in tasks:
        yv, yte = (y_t1(nv), y_t1(nte)) if task == "T1" else (y_t0(nv), y_t0(nte))
        chosen, chosen_c, singles = {}, {}, {}
        for il, R in enumerate(RANGES):
            z = np.load(Path(cache_dir) / f"scores_{cid}_dT{netd:g}_R{R:g}_{task}_ens3.npz")
            if "names_te" in z.files:
                assert [str(x) for x in z["names_te"]] == [str(x) for x in nte], "stored test names disagree with layout"
                assert [int(x) for x in z["modes_te"]] == [int(x) for x in mte], "stored carry modes disagree with layout"
            va1, va2 = auc(z["image_L1_val"], yv), auc(z["image_L2_val"], yv)
            lrn = "image_L2" if va2 > va1 else "image_L1"
            chosen[il] = tuple(z[f"{lrn}_{k}"] for k in ("val", "te", "tem"))
            ck = f"ctrl_{lrn}_te"
            chosen_c[il] = z[ck] if ck in z.files else None
            singles[f"{R:g}"] = dict(stage_numbers(*chosen[il], yv, yte, nte, chosen_c[il]), learner=lrn)
        cums = {}
        for st in STAGES:
            fused = tuple(np.mean([chosen[i][j] for i in st], axis=0) for j in range(3))
            fc = None if chosen_c[st[0]] is None else np.mean([chosen_c[i] for i in st], axis=0)
            cums["+".join(f"{RANGES[i]:g}" for i in st)] = stage_numbers(*fused, yv, yte, nte, fc)
        res[task] = {"single_look": singles, "cumulative": cums}
    return res


def compare(saved_stage, mine, path, issues):
    for k in ("auroc", "val_auroc", "val_threshold", "test_sensitivity_at_val_threshold", "max_benign_false_alarm", "leakage_masked_auroc"):
        if abs(saved_stage[k] - mine[k]) > TOL:
            issues.append(f"{path}.{k}: saved {saved_stage[k]!r} vs recomputed {mine[k]!r}")
    for c, v in mine["false_alarm_by_class"].items():
        if abs(saved_stage["false_alarm_by_class"][c] - v) > TOL:
            issues.append(f"{path}.false_alarm[{c}]: saved {saved_stage['false_alarm_by_class'][c]!r} vs {v!r}")
    if "empty_control_auroc" in mine and saved_stage.get("empty_control_auroc") is not None:
        if abs(saved_stage["empty_control_auroc"] - mine["empty_control_auroc"]) > TOL:
            issues.append(f"{path}.empty_control_auroc mismatch")
    if bool(saved_stage["detectable"]) != mine["detectable"]:
        issues.append(f"{path}.detectable: saved {saved_stage['detectable']} vs recomputed {mine['detectable']}")


def primary_answer(per_cfg):
    sets = {"ge15_literal": (("single_look", "15"), ("cumulative", "25+15")),
            "ge15_incl_single25": (("single_look", "15"), ("cumulative", "25+15"), ("single_look", "25")),
            "ge8_any_stage": (("single_look", "25"), ("single_look", "15"), ("single_look", "8"), ("cumulative", "25+15"), ("cumulative", "25+15+8"))}
    out = {}
    for name, stg in sets.items():
        ok = [a for a in sorted(COATS) if f"94G_D1_outdoor_a{a:g}" in per_cfg
              and any(per_cfg[f"94G_D1_outdoor_a{a:g}"]["T1"][k][s]["detectable"] for k, s in stg)]
        out[name] = min(ok) if ok else None
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/physics/study8")
    ap.add_argument("--root", help="scratch layout: DIR/results")
    a = ap.parse_args(argv)
    out = Path(a.root) / "results" if a.root else Path(a.out)
    cache = out / "eval_cache"
    issues, report, per_cfg = [], {"configs": {}}, {}
    files = sorted(out.glob("*_dT1.json"))
    if not files:
        print(f"no *_dT1.json under {out}")
        return 2
    for f in files:
        saved = json.loads(f.read_text())
        cid = saved["config"]
        mine = recompute_config(cache, cid, 1.0)
        per_cfg[cid] = {t: {k: mine[t][k] for k in ("single_look", "cumulative")} for t in mine}
        for task in mine:
            for kind in ("single_look", "cumulative"):
                for st, mm in mine[task][kind].items():
                    compare(saved[kind][st][task], mm, f"{cid}.{kind}.{st}.{task}", issues)
        t1 = mine["T1"]
        invalid = [f"{k}:{s}" for k in ("single_look", "cumulative") for s, v in t1[k].items() if v["ctrl_in_window"] is False or not v["masked_in_window"]]
        if bool(saved.get("config_flagged_invalid")) != bool(invalid):
            issues.append(f"{cid}: config_flagged_invalid saved {saved.get('config_flagged_invalid')} vs recomputed {bool(invalid)}")
        report["configs"][cid] = {"detectable_stages": [f"{k}:{s}" for k in ("single_look", "cumulative") for s, v in t1[k].items() if v["detectable"]],
                                  "invalid_stages": invalid,
                                  "T1_auroc": {f"{k}:{s}": round(v["auroc"], 4) for k in ("single_look", "cumulative") for s, v in t1[k].items()}}
    report["primary_answer_recomputed_lowest_a_coat"] = primary_answer(per_cfg)
    summ = out / "study8.json"
    if summ.exists():
        sj = json.loads(summ.read_text())
        pa = sj.get("primary_answer")
        if pa and per_cfg:
            mapping = {"ge15_literal": "ge15_literal_single15_or_cum25+15", "ge15_incl_single25": "ge15_incl_single25", "ge8_any_stage": "ge8_any_stage"}
            for k, kk in mapping.items():
                if pa["sets"][kk]["lowest_a_coat_passing"] != report["primary_answer_recomputed_lowest_a_coat"][k]:
                    issues.append(f"primary answer {k}: saved {pa['sets'][kk]['lowest_a_coat_passing']} vs recomputed {report['primary_answer_recomputed_lowest_a_coat'][k]}")
    report["issues"] = issues
    report["status"] = "VERIFIED" if not issues else "MISMATCH"
    (out / "verification.json").write_text(json.dumps(report, indent=1, default=str))
    print(report["status"], f"({len(files)} configs, {len(issues)} issues)")
    for i in issues[:50]:
        print(" -", i)
    return 0 if not issues else 1


if __name__ == "__main__":
    sys.exit(main())
