#!/usr/bin/env python3
"""Independent score-only verification of Study 9 (physics/PREREGISTRATION_STUDY9.md).

Pure numpy + stdlib; does NOT import physics_study9 or any study evaluation code.
Recomputes every stage of Part A (main configs, polarity ablation, T0 audit), Part B (8-class and 10-class),
and Part C (2x2 ablation) from saved score files under results/physics/study9/eval_cache/.
Exits 0 iff all numbers match within 1e-9 and all detectable/control flags agree.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

CLASSES_8 = ("none", "rifle", "shotgun", "umbrella", "crutch", "tripod", "laptop", "water_bottle")
CLASSES_10 = CLASSES_8 + ("guitar_case", "hockey_stick")
GUNS = ("rifle", "shotgun")
RANGES = (25.0, 15.0, 8.0)
STAGES = ((0,), (0, 1), (0, 1, 2))
SEED_ROOT = 2028
AUROC_MIN, FA_MAX, SENS_MIN, SENS_TARGET = 0.90, 0.20, 0.85, 0.90
LO, HI = 0.40, 0.60
TOL = 1e-9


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
        learnable_empty_auroc=auc(s_ctrl, yte) if s_ctrl is not None else None,
    )
    core = out["auroc"] >= AUROC_MIN and out["max_benign_false_alarm"] <= FA_MAX and out["test_sensitivity_at_val_threshold"] >= SENS_MIN
    w_ok = LO <= out["whole_empty_auroc"] <= HI
    c_ok = (s_ctrl is not None) and (LO <= out["learnable_empty_auroc"] <= HI)
    out["exact_controls_ok"] = bool(w_ok and c_ok)
    out["detectable"] = bool(core and out["exact_controls_ok"])
    return out


def recompute_block(cache_dir, tag_prefix, classes, task, learners):
    nv, nte, mte = layout(classes)
    yv = np.array([(c in GUNS) if task == "T1" else (c != "none") for c in nv], dtype=int)
    yte = np.array([(c in GUNS) if task == "T1" else (c != "none") for c in nte], dtype=int)

    sc_by_il, ct_by_il = {}, {}
    for il, R in enumerate(RANGES):
        z = np.load(Path(cache_dir) / f"scores_{tag_prefix}_R{R:g}_{task}.npz")
        assert [str(x) for x in z["names_te"]] == [str(x) for x in nte], f"names_te mismatch in {tag_prefix}"
        assert [int(x) for x in z["modes_te"]] == [int(x) for x in mte], f"modes_te mismatch in {tag_prefix}"
        sc_by_il[il] = {lrn: tuple(z[f"{lrn}_{k}"] for k in ("val", "te", "tem", "we")) for lrn in learners}
        ct_by_il[il] = {lrn: z[f"ctrl_{lrn}_te"] for lrn in learners}

    out = {"by_learner": {}, "chosen_passive": {"single_look": {}, "cumulative": {}}}
    for lrn in learners:
        lr = {"single_look": {}, "cumulative": {}}
        for il, R in enumerate(RANGES):
            lr["single_look"][f"{R:g}"] = stage_numbers(*sc_by_il[il][lrn], ct_by_il[il][lrn], yv, yte, nte)
        for st in STAGES:
            fused = tuple(np.mean([sc_by_il[i][lrn][j] for i in st], axis=0) for j in range(4))
            fc = np.mean([ct_by_il[i][lrn] for i in st], axis=0)
            lr["cumulative"]["+".join(f"{RANGES[i]:g}" for i in st)] = stage_numbers(*fused, fc, yv, yte, nte)
        out["by_learner"][lrn] = lr

    passive = [k for k in ("L1_signed", "L2_deep") if k in learners]
    if passive:
        ch_sc, ch_ct = {}, {}
        for il, R in enumerate(RANGES):
            if "L1_signed" in passive and "L2_deep" in passive:
                pick = "L2_deep" if auc(sc_by_il[il]["L2_deep"][0], yv) > auc(sc_by_il[il]["L1_signed"][0], yv) else "L1_signed"
            else:
                pick = passive[0]
            ch_sc[il] = sc_by_il[il][pick]
            ch_ct[il] = ct_by_il[il][pick]
            r = stage_numbers(*ch_sc[il], ch_ct[il], yv, yte, nte)
            r["learner"] = pick
            out["chosen_passive"]["single_look"][f"{R:g}"] = r
        for st in STAGES:
            fused = tuple(np.mean([ch_sc[i][j] for i in st], axis=0) for j in range(4))
            fc = np.mean([ch_ct[i] for i in st], axis=0)
            out["chosen_passive"]["cumulative"]["+".join(f"{RANGES[i]:g}" for i in st)] = stage_numbers(*fused, fc, yv, yte, nte)
    return out


def compare_stage(saved, mine, path, issues):
    for k in ("auroc", "val_auroc", "val_threshold", "test_sensitivity_at_val_threshold",
              "max_benign_false_alarm", "masked_1x_auroc", "whole_empty_auroc", "learnable_empty_auroc"):
        if abs(saved[k] - mine[k]) > TOL:
            issues.append(f"{path}.{k}: saved {saved[k]!r} vs {mine[k]!r}")
    for c, v in mine["false_alarm_by_class"].items():
        if abs(saved["false_alarm_by_class"][c] - v) > TOL:
            issues.append(f"{path}.FA[{c}]: saved {saved['false_alarm_by_class'][c]!r} vs {v!r}")
    if bool(saved["detectable"]) != mine["detectable"]:
        issues.append(f"{path}.detectable: saved {saved['detectable']} vs {mine['detectable']}")
    if bool(saved["exact_controls_ok"]) != mine["exact_controls_ok"]:
        issues.append(f"{path}.exact_controls_ok mismatch")
    if "learner" in mine and saved.get("learner") != mine["learner"]:
        issues.append(f"{path}.learner: saved {saved.get('learner')} vs {mine['learner']}")


def compare_block(saved_blk, mine_blk, prefix, issues):
    for lrn, lr in mine_blk["by_learner"].items():
        for kind in ("single_look", "cumulative"):
            for st, mm in lr[kind].items():
                compare_stage(saved_blk["by_learner"][lrn][kind][st], mm, f"{prefix}.{lrn}.{kind}.{st}", issues)
    for kind in ("single_look", "cumulative"):
        for st, mm in mine_blk["chosen_passive"][kind].items():
            compare_stage(saved_blk["chosen_passive"][kind][st], mm, f"{prefix}.chosen.{kind}.{st}", issues)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/physics/study9")
    a = ap.parse_args(argv)
    out = Path(a.out)
    cd = out / "eval_cache"
    issues = []
    checked = 0

    pa_f = out / "partA.json"
    if pa_f.exists():
        pa = json.loads(pa_f.read_text())
        for cid, blk in pa["configs"].items():
            mine = recompute_block(cd, f"partA_{cid}", CLASSES_8, "T1", ("L1_legacy", "L1_signed", "L2_deep"))
            compare_block(blk, mine, f"partA.{cid}", issues)
            checked += 1
        for pname, blk in pa.get("polarity_ablation_a0.9", {}).items():
            mine = recompute_block(cd, f"partA_94G_D1_outdoor_a0.9_{pname}", CLASSES_8, "T1", ("L1_signed", "L2_deep"))
            compare_block(blk, mine, f"partA.pol.{pname}", issues)
            checked += 1
        t0_blk = pa.get("t0_and_mask_dilation_audit_a0.9", {}).get("T0_learners")
        if t0_blk:
            mine = recompute_block(cd, "partA_94G_D1_outdoor_a0.9_T0audit", CLASSES_8, "T0", ("L1_legacy", "L1_signed", "L2_deep"))
            compare_block(t0_blk, mine, "partA.T0", issues)
            checked += 1

    pb8_f = out / "partB_8class.json"
    if pb8_f.exists():
        pb8 = json.loads(pb8_f.read_text())
        for cid, blk in pb8["configs"].items():
            mine = recompute_block(cd, f"partB8_{cid}", CLASSES_8, "T1", ("L1_legacy", "L1_signed", "L2_deep"))
            compare_block(blk, mine, f"partB8.{cid}", issues)
            checked += 1

    pb10_f = out / "partB_10class.json"
    if pb10_f.exists():
        pb10 = json.loads(pb10_f.read_text())
        for cid, blk in pb10["configs"].items():
            mine = recompute_block(cd, f"partB10_{cid}", CLASSES_10, "T1", ("L1_legacy", "L1_signed", "L2_deep"))
            compare_block(blk, mine, f"partB10.{cid}", issues)
            checked += 1

    pc_f = out / "partC_ablation.json"
    if pc_f.exists():
        pc = json.loads(pc_f.read_text())
        for cid, blk in pc["cells"].items():
            mine = recompute_block(cd, f"partC_{cid}", CLASSES_8, "T1", ("L1_legacy", "L1_signed", "L2_deep"))
            compare_block(blk, mine, f"partC.{cid}", issues)
            checked += 1

    if checked == 0:
        print(f"ERROR: no Study 9 JSON files found under {out}")
        return 2

    rep = {"status": "VERIFIED" if not issues else "MISMATCH", "blocks_checked": checked, "n_issues": len(issues), "issues": issues}
    (out / "verification.json").write_text(json.dumps(rep, indent=1))
    print(f"{rep['status']} ({checked} blocks checked, {len(issues)} issues)")
    for x in issues[:30]:
        print(" -", x)
    return 0 if not issues else 1


if __name__ == "__main__":
    sys.exit(main())
