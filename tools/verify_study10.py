#!/usr/bin/env python3
"""Independent score-only verifier for Desk Study 10 (physics/PREREGISTRATION_STUDY10.md).

Pure numpy + stdlib; does NOT import physics_study10 or physics_study9.
Recomputes every metric, threshold, control flag, and decision across Part A and Part B (10- & 12-class).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

CLASSES_8 = ("none", "rifle", "shotgun", "umbrella", "crutch", "tripod", "laptop", "water_bottle")
CLASSES_10 = CLASSES_8 + ("guitar_case", "hockey_stick")
CLASSES_12 = CLASSES_10 + ("walking_stick", "golf_club")
GUNS = ("rifle", "shotgun")
RANGES = (25.0, 15.0, 8.0)
STAGES = ((0,), (0, 1), (0, 1, 2))
SEED_ROOT = 2028
AUROC_MIN, FA_MAX, SENS_MIN, SENS_TARGET = 0.90, 0.20, 0.85, 0.90
LO, HI = 0.40, 0.60
TOL = 1e-9
LEARNERS = ("L1_signed", "L2_deep")


def auc(score, y):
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


def layout(classes, n_train=300, n_test=100):
    nv, nte, mte = [], [], []
    for ci, c in enumerate(classes):
        nv += [c] * (n_train - 240)
        nte += [c] * n_test
        rng = np.random.default_rng(np.random.SeedSequence([SEED_ROOT, 4, ci, 1, 7]))
        mte += list(rng.permutation(np.arange(n_test) % 3))
    return np.array(nv), np.array(nte), np.array(mte)


def stage_numbers(sv, st, sm1, sw, s_ctrl, yv, yte, nte):
    thr = float(np.quantile(sv[yv == 1], 1.0 - SENS_TARGET))
    far = {str(c): float((st[nte == c] >= thr).mean()) for c in np.unique(nte[yte == 0])}
    out = dict(
        auroc=auc(st, yte),
        val_auroc=auc(sv, yv),
        val_threshold=thr,
        test_sensitivity_at_val_threshold=float((st[yte == 1] >= thr).mean()),
        max_benign_false_alarm=max(far.values()),
        false_alarm_by_class=far,
        masked_1x_auroc=auc(sm1, yte),
        whole_empty_auroc=auc(sw, yte),
        learnable_empty_auroc=auc(s_ctrl, yte),
    )
    core = out["auroc"] >= AUROC_MIN and out["max_benign_false_alarm"] <= FA_MAX and out["test_sensitivity_at_val_threshold"] >= SENS_MIN
    out["exact_controls_ok"] = bool((LO <= out["whole_empty_auroc"] <= HI) and (LO <= out["learnable_empty_auroc"] <= HI))
    out["detectable"] = bool(core and out["exact_controls_ok"])
    return out


def recompute_block(cache_dir, tag_prefix, classes, task):
    nv, nte, mte = layout(classes)
    yv = np.array([(c in GUNS) if task == "T1" else (c != "none") for c in nv], dtype=int)
    yte = np.array([(c in GUNS) if task == "T1" else (c != "none") for c in nte], dtype=int)
    sc_by_il, ct_by_il = {}, {}
    for il, R in enumerate(RANGES):
        z = np.load(Path(cache_dir) / f"scores_{tag_prefix}_R{R:g}_{task}.npz")
        assert [str(x) for x in z["names_te"]] == [str(x) for x in nte]
        assert [int(x) for x in z["modes_te"]] == [int(x) for x in mte]
        sc_by_il[il] = {lrn: tuple(z[f"{lrn}_{k}"] for k in ("val", "te", "tem", "we")) for lrn in LEARNERS}
        ct_by_il[il] = {lrn: z[f"ctrl_{lrn}_te"] for lrn in LEARNERS}

    out = {"by_learner": {}, "chosen_passive": {"single_look": {}, "cumulative": {}}}
    for lrn in LEARNERS:
        lr = {"single_look": {}, "cumulative": {}}
        for il, R in enumerate(RANGES):
            lr["single_look"][f"{R:g}"] = stage_numbers(*sc_by_il[il][lrn], ct_by_il[il][lrn], yv, yte, nte)
        for st in STAGES:
            fused = tuple(np.mean([sc_by_il[i][lrn][j] for i in st], axis=0) for j in range(4))
            fc = np.mean([ct_by_il[i][lrn] for i in st], axis=0)
            lr["cumulative"]["+".join(f"{RANGES[i]:g}" for i in st)] = stage_numbers(*fused, fc, yv, yte, nte)
        out["by_learner"][lrn] = lr

    ch_sc, ch_ct = {}, {}
    for il, R in enumerate(RANGES):
        pick = "L2_deep" if auc(sc_by_il[il]["L2_deep"][0], yv) > auc(sc_by_il[il]["L1_signed"][0], yv) else "L1_signed"
        ch_sc[il], ch_ct[il] = sc_by_il[il][pick], ct_by_il[il][pick]
        r = stage_numbers(*ch_sc[il], ch_ct[il], yv, yte, nte)
        r["learner"] = pick
        out["chosen_passive"]["single_look"][f"{R:g}"] = r
    for st in STAGES:
        fused = tuple(np.mean([ch_sc[i][j] for i in st], axis=0) for j in range(4))
        fc = np.mean([ch_ct[i] for i in st], axis=0)
        out["chosen_passive"]["cumulative"]["+".join(f"{RANGES[i]:g}" for i in st)] = stage_numbers(*fused, fc, yv, yte, nte)
    return out


def compare_block(saved_blk, mine_blk, prefix, issues):
    def cmp_st(saved, mine, p):
        for k in ("auroc", "val_auroc", "val_threshold", "test_sensitivity_at_val_threshold",
                  "max_benign_false_alarm", "masked_1x_auroc", "whole_empty_auroc", "learnable_empty_auroc"):
            if abs(saved[k] - mine[k]) > TOL:
                issues.append(f"{p}.{k}: {saved[k]!r} vs {mine[k]!r}")
        for c, v in mine["false_alarm_by_class"].items():
            if abs(saved["false_alarm_by_class"][c] - v) > TOL:
                issues.append(f"{p}.FA[{c}] mismatch")
        if bool(saved["detectable"]) != mine["detectable"] or bool(saved["exact_controls_ok"]) != mine["exact_controls_ok"]:
            issues.append(f"{p} flags mismatch")

    for lrn in LEARNERS:
        for k in ("single_look", "cumulative"):
            for st, mm in mine_blk["by_learner"][lrn][k].items():
                cmp_st(saved_blk["by_learner"][lrn][k][st], mm, f"{prefix}.{lrn}.{k}.{st}")
    for k in ("single_look", "cumulative"):
        for st, mm in mine_blk["chosen_passive"][k].items():
            cmp_st(saved_blk["chosen_passive"][k][st], mm, f"{prefix}.chosen.{k}.{st}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/physics/study10")
    a = ap.parse_args(argv)
    out = Path(a.out)
    cd = out / "eval_cache"
    issues = []
    checked = 0

    pa_f = out / "partA_netd.json"
    if pa_f.exists():
        pa = json.loads(pa_f.read_text())
        for sz_key, cls in (("8class", CLASSES_8), ("10class", CLASSES_10)):
            pfx = "partA8" if sz_key == "8class" else "partA10"
            for cid, d_netd in pa[sz_key].items():
                for dk, blk in d_netd.items():
                    netd_tag = dk.replace("dT_", "dT").rstrip("K")
                    compare_block(blk, recompute_block(cd, f"{pfx}_{cid}_{netd_tag}", cls, "T1"),
                                  f"partA.{sz_key}.{cid}.{dk}", issues)
                    checked += 1

    for fn, cls, pfx in (("partB_10class.json", CLASSES_10, "partB10"), ("partB_12class.json", CLASSES_12, "partB12")):
        fp = out / fn
        if fp.exists():
            d = json.loads(fp.read_text())
            for cid, blk in d["configs"].items():
                compare_block(blk, recompute_block(cd, f"{pfx}_{cid}", cls, "T1"), f"{pfx}.{cid}", issues)
                checked += 1
            if d.get("T0_realism_all"):
                compare_block(d["T0_realism_all"], recompute_block(cd, "partB12_S10_D1_realism_all_T0", cls, "T0"),
                              f"{pfx}.T0_realism_all", issues)
                checked += 1

    if checked == 0:
        print(f"ERROR: no Study 10 results found in {out}")
        return 2
    status = "VERIFIED" if not issues else "MISMATCH"
    (out / "verification.json").write_text(json.dumps({"status": status, "blocks_checked": checked, "n_issues": len(issues), "issues": issues}, indent=1))
    print(f"{status} ({checked} blocks checked, {len(issues)} issues)")
    for x in issues[:30]:
        print(" -", x)
    return 0 if not issues else 1


if __name__ == "__main__":
    sys.exit(main())
