#!/usr/bin/env python3
"""Rescue controls & external thermal transfer (research/preregistration_rescue_controls_v1.md):
  Part 1: THz Liang v4 front/back self-calibration on frozen v4_image_scores.jsonl.
  Part 2: TSA HD-AIT v1 within-scan & contralateral calibration on numeric test_scores_v1.npz.
  Part 3: UCLM v4 Ironbow forensics, polarity-robust/GroupDRO rescue (D_abs, D_signflip, D_groupdro),
          and zero-shot transfer to Veranyurt & Sakar (2022) CC BY 4.0 thermal pistols.

Privacy: TSA part operates strictly on numeric score arrays in test_scores_v1.npz (never scan data/images).
"""
import argparse
import collections
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import tsa_benchmark as tsa  # noqa: E402
from tools import uclm_v3_detector as uv3  # noqa: E402
from tools.thz_benchmark import FOLDS as THZ_FOLDS, cluster_boot, load_records  # noqa: E402
from tools.thz_v4_ensemble import acquisition_table  # noqa: E402
from tools.uclm_baseline import auroc, bootstrap_auroc  # noqa: E402
from tools.uclm_family_holdout import family as uclm_family, fold_split as uclm_fold_split  # noqa: E402

OUT_DIR = ROOT / "results/rescue_controls"
CKPT_DIR = ROOT / "checkpoints"
PART3_CACHE_DIR = ROOT / "cache/rescue_uclm_parts"
VERANYURT_ROOT = ROOT / "data/veranyurt_thermal/extracted/Concealed Pistol Detection Dataset"

# Unique bilateral mirror involution (0-based) on the 17-zone TSA adjacency graph ADJ in tools/tsa_audit.py.
BILATERAL_MIRROR = (2, 3, 0, 1, 4, 6, 5, 9, 8, 7, 11, 10, 13, 12, 15, 14, 16)
MIDLINE_ZONES = (4, 8, 16)
BILATERAL_ZONES = tuple(i for i in range(17) if i not in MIDLINE_ZONES)
TSA_ADJ_1BASED = [
    (1, 2), (1, 5), (1, 6), (1, 17), (3, 4), (3, 5), (3, 7), (3, 17), (2, 6), (4, 7),
    (5, 6), (5, 7), (5, 17), (6, 7), (6, 8), (6, 9), (7, 9), (7, 10), (8, 9), (9, 10),
    (8, 11), (9, 11), (9, 12), (10, 12), (11, 12), (11, 13), (12, 14), (13, 14), (13, 15),
    (14, 16), (15, 16), (6, 17), (7, 17),
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def logit_clip(p, eps=1e-6):
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def build_tsa_adj0():
    adj = {i: set() for i in range(17)}
    for a, b in TSA_ADJ_1BASED:
        adj[a - 1].add(b - 1)
        adj[b - 1].add(a - 1)
    return {k: sorted(v) for k, v in adj.items()}


TSA_ADJ_0 = build_tsa_adj0()


# ======================================================================================================
# Part 1: THz Liang et al. v4 front/back self-calibration (frozen scores, zero retraining)
# ======================================================================================================
def thz_person_fold_map():
    return {p: fi for fi, group in enumerate(THZ_FOLDS) for p in group}


def eval_thz_acq_rule(scores, y, persons, folds):
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    persons = np.asarray(persons)
    folds = np.asarray(folds, dtype=int)

    auc = auroc(scores, y)
    try:
        ci95 = cluster_boot(scores, y, persons)
    except Exception:
        ci95 = [float("nan"), float("nan")]

    t_oracle = float(np.quantile(scores[y == 1], 0.10)) if (y == 1).any() else float("nan")
    al_or = scores >= t_oracle
    oof_al = np.zeros(len(scores), dtype=bool)
    oof_ths = {}
    for fi in range(5):
        vf = (fi + 1) % 5
        vp = scores[(folds == vf) & (y == 1)]
        th = float(np.quantile(vp, 0.10)) if len(vp) else float("nan")
        oof_ths[str(fi)] = th
        m = folds == fi
        oof_al[m] = scores[m] >= th

    per_person = {}
    for p in sorted(set(persons)):
        m = persons == p
        yp, sp = y[m], scores[m]
        if (yp == 1).any() and (yp == 0).any():
            tp = float(np.quantile(sp[yp == 1], 0.10))
            per_person[p] = {
                "auroc": auroc(sp, yp),
                "person_oracle_fa90": float((sp[yp == 0] >= tp).mean()),
                "n_pos": int((yp == 1).sum()),
                "n_neg": int((yp == 0).sum()),
            }
    m_vals = [v for k, v in per_person.items() if k.startswith("M")]
    f_vals = [v for k, v in per_person.items() if k.startswith("F")]
    return {
        "n": int(len(scores)),
        "n_pos": int((y == 1).sum()),
        "n_neg": int((y == 0).sum()),
        "pooled_auroc": auc,
        "cluster_ci95_by_person": ci95,
        "pooled_oracle_threshold_90sens": t_oracle,
        "pooled_oracle_sens": float(al_or[y == 1].mean()),
        "pooled_oracle_fa": float(al_or[y == 0].mean()),
        "oof_val_transferred_sens": float(oof_al[y == 1].mean()),
        "oof_val_transferred_fa": float(oof_al[y == 0].mean()),
        "oof_fold_thresholds": oof_ths,
        "M_median_auroc": float(np.median([v["auroc"] for v in m_vals])) if m_vals else None,
        "F_median_auroc": float(np.median([v["auroc"] for v in f_vals])) if f_vals else None,
        "M_median_person_oracle_fa90": float(np.median([v["person_oracle_fa90"] for v in m_vals])) if m_vals else None,
        "F_median_person_oracle_fa90": float(np.median([v["person_oracle_fa90"] for v in f_vals])) if f_vals else None,
        "per_person": per_person,
    }


def run_part1_thz_selfcal(
    scores_jsonl=ROOT / "results/thz_benchmark/v4_image_scores.jsonl",
    v4_json=ROOT / "results/thz_benchmark/results_v4_ensemble.json",
    out_dir=OUT_DIR,
):
    log("Part 1: THz v4 front/back self-calibration")
    recs, _, _ = load_records()
    acqs = acquisition_table(recs)
    p2f = thz_person_fold_map()
    v4 = json.loads(Path(v4_json).read_text())

    by_stem = {}
    with open(scores_jsonl) as fh:
        for line in fh:
            row = json.loads(line)
            by_stem[row["stem"]] = row

    tasks = [("A1_presence", 0), ("A2_threat", 1), ("A3_gun", 2)]
    all_out = {"source_jsonl": str(scores_jsonl.relative_to(ROOT)), "tasks": {}}
    npz_dump = {}

    for tname, col in tasks:
        # Build acquisition-level records consistent with v4
        all_s, all_y, all_p, all_f, all_id = [], [], [], [], []
        pair_pf, pair_pb, pair_y, pair_p, pair_f, pair_id = [], [], [], [], [], []
        n_paired_total, n_unpaired_total = 0, 0

        for aid, info in acqs.items():
            # Label definition: A3_gun matches acquisition_table directly;
            # A1_presence: P&any vs N-empty; A2_threat: threat acq vs benign-only P or N-empty.
            ks = info["views"]
            views = {recs[k]["view"]: by_stem[recs[k]["stem"]] for k in ks if recs[k]["stem"] in by_stem}
            if not views:
                continue
            r0 = recs[ks[0]]
            lbl = None
            if tname == "A3_gun":
                lbl = info["label"]
            elif tname == "A1_presence":
                if r0["exists_flag"] == "P" and any(by_stem[recs[k]["stem"]]["labels"]["A1_presence"] == 1 for k in ks):
                    lbl = 1
                elif info["set"] == "none":
                    lbl = 0
            elif tname == "A2_threat":
                if r0["exists_flag"] == "P" and any(by_stem[recs[k]["stem"]]["labels"]["A2_threat"] == 1 for k in ks):
                    lbl = 1
                elif info["label"] == 0:
                    lbl = 0
            if lbl is None:
                continue

            vscores = [float(v["scores"]["ensemble"][col]) for v in views.values()]
            all_s.append(max(vscores))
            all_y.append(int(lbl))
            all_p.append(info["model"])
            all_f.append(p2f[info["model"]])
            all_id.append(aid)

            if "front" in views and "back" in views:
                n_paired_total += 1
                pair_pf.append(float(views["front"]["scores"]["ensemble"][col]))
                pair_pb.append(float(views["back"]["scores"]["ensemble"][col]))
                pair_y.append(int(lbl))
                pair_p.append(info["model"])
                pair_f.append(p2f[info["model"]])
                pair_id.append(aid)
            else:
                n_unpaired_total += 1

        all_s = np.asarray(all_s, dtype=np.float64)
        all_y = np.asarray(all_y, dtype=int)
        all_p = np.asarray(all_p)
        all_f = np.asarray(all_f, dtype=int)

        pair_pf = np.asarray(pair_pf, dtype=np.float64)
        pair_pb = np.asarray(pair_pb, dtype=np.float64)
        pair_y = np.asarray(pair_y, dtype=int)
        pair_p = np.asarray(pair_p)
        pair_f = np.asarray(pair_f, dtype=int)

        s_max_pair = np.maximum(pair_pf, pair_pb)
        s_diff_prob = np.abs(pair_pf - pair_pb)
        s_diff_logit = np.abs(logit_clip(pair_pf) - logit_clip(pair_pb))

        # Non-deployable per-person oracle normalization on paired max(front, back)
        s_or_mean = s_max_pair.copy()
        s_or_med = s_max_pair.copy()
        for p in set(pair_p):
            m = pair_p == p
            s_or_mean[m] = s_max_pair[m] - s_max_pair[m].mean()
            s_or_med[m] = s_max_pair[m] - np.median(s_max_pair[m])

        rules = {
            "max_all": {**eval_thz_acq_rule(all_s, all_y, all_p, all_f), "non_deployable_oracle": False},
            "max_pair": {**eval_thz_acq_rule(s_max_pair, pair_y, pair_p, pair_f), "non_deployable_oracle": False},
            "diff_prob": {**eval_thz_acq_rule(s_diff_prob, pair_y, pair_p, pair_f), "non_deployable_oracle": False},
            "diff_logit": {**eval_thz_acq_rule(s_diff_logit, pair_y, pair_p, pair_f), "non_deployable_oracle": False},
            "oracle_person_mean": {**eval_thz_acq_rule(s_or_mean, pair_y, pair_p, pair_f), "non_deployable_oracle": True},
            "oracle_person_median": {**eval_thz_acq_rule(s_or_med, pair_y, pair_p, pair_f), "non_deployable_oracle": True},
        }
        t_out = {
            "n_total_valid": int(len(all_s)),
            "n_paired": int(n_paired_total),
            "n_unpaired": int(n_unpaired_total),
            "rules": rules,
        }
        if tname == "A3_gun":
            v4_auc = float(v4["models"]["ensemble"]["Q3_acquisition_gun"]["pooled_auroc"])
            t_out["v4_Q3_reference_auroc"] = v4_auc
            t_out["max_all_minus_v4_ref"] = float(rules["max_all"]["pooled_auroc"] - v4_auc)

        all_out["tasks"][tname] = t_out
        npz_dump[f"{tname}_pair_y"] = pair_y
        npz_dump[f"{tname}_pair_fold"] = pair_f
        npz_dump[f"{tname}_pair_max"] = s_max_pair
        npz_dump[f"{tname}_pair_diff_prob"] = s_diff_prob
        npz_dump[f"{tname}_pair_diff_logit"] = s_diff_logit
        log(
            f"  {tname}: max_all={rules['max_all']['pooled_auroc']:.4f} "
            f"max_pair={rules['max_pair']['pooled_auroc']:.4f} "
            f"diff_prob={rules['diff_prob']['pooled_auroc']:.4f} (FA_oof={rules['diff_prob']['oof_val_transferred_fa']:.3f}) "
            f"diff_logit={rules['diff_logit']['pooled_auroc']:.4f} (FA_oof={rules['diff_logit']['oof_val_transferred_fa']:.3f}) "
            f"oracle_mean={rules['oracle_person_mean']['pooled_auroc']:.4f}"
        )

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(out_dir) / "thz_selfcal_scores.npz", **npz_dump)
    return all_out


# ======================================================================================================
# Part 2: TSA HD-AIT v1 within-scan & contralateral zone calibration (numeric scores only)
# ======================================================================================================
def tsa_transform_scores(prob_arr, kind):
    """Apply calibration transform in logit space (except 'raw' which returns raw probabilities)."""
    if kind == "raw":
        return np.asarray(prob_arr, dtype=np.float64)
    L = logit_clip(prob_arr)
    if kind == "scan_centered":
        return L - L.mean(axis=1, keepdims=True)
    if kind == "scan_zscored":
        mu = L.mean(axis=1, keepdims=True)
        sd = L.std(axis=1, keepdims=True)
        return (L - mu) / (sd + 1e-6)
    if kind == "contralateral":
        out = np.empty_like(L)
        for z in range(17):
            if z in MIDLINE_ZONES:
                out[:, z] = L[:, z] - L[:, TSA_ADJ_0[z]].mean(axis=1)
            else:
                out[:, z] = L[:, z] - L[:, BILATERAL_MIRROR[z]]
        return out
    raise ValueError(f"Unknown TSA calibration kind: {kind}")


def eval_tsa_matrix(S, Y, G, F, zones_mask=None):
    if zones_mask is not None:
        S = S[:, zones_mask]
        Y = Y[:, zones_mask]
    m_p = tsa.p_set(Y)
    p_auc = auroc(S[m_p].ravel(), Y[m_p].ravel())
    a_auc = auroc(S.ravel(), Y.ravel())
    per_zone = [auroc(S[m_p, z], Y[m_p, z]) for z in range(S.shape[1])]

    # Pooled oracle FA at 90% sensitivity on threat-present scans
    pos_scores = S[m_p][Y[m_p] == 1]
    thr_or = tsa.threshold_at_sensitivity(pos_scores, 0.90)
    or_sens = float((pos_scores >= thr_or).mean())
    or_fa = float((S[m_p][Y[m_p] == 0] >= thr_or).mean())

    # Out-of-fold validation-transferred threshold (fold (k+1)%5 -> test fold k)
    hits, n_pos, fas, n_neg = 0, 0, 0, 0
    for k in range(5):
        va_m = (F == (k + 1) % 5) & m_p
        te_m = (F == k) & m_p
        th_k = tsa.threshold_at_sensitivity(S[va_m][Y[va_m] == 1], 0.90)
        al = S[te_m] >= th_k
        yp = Y[te_m] == 1
        yn = Y[te_m] == 0
        hits += int((al & yp).sum())
        n_pos += int(yp.sum())
        fas += int((al & yn).sum())
        n_neg += int(yn.sum())

    return {
        "P_auroc": p_auc,
        "A_auroc": a_auc,
        "A_minus_P": float(a_auc - p_auc),
        "per_zone_P_auroc": per_zone,
        "pooled_oracle_sens90": or_sens,
        "pooled_oracle_fa90": or_fa,
        "oof_val_transferred_sens90": float(hits / n_pos) if n_pos else float("nan"),
        "oof_val_transferred_fa90": float(fas / n_neg) if n_neg else float("nan"),
    }


def run_part2_tsa_cal(
    scores_npz=ROOT / "results/tsa_benchmark/test_scores_v1.npz",
    v1_json=ROOT / "results/tsa_benchmark/results_v1.json",
    out_dir=OUT_DIR,
):
    log("Part 2: TSA v1 within-scan & contralateral calibration (numeric scores only)")
    d = np.load(scores_npz, allow_pickle=False)
    v1 = json.loads(Path(v1_json).read_text())
    Y = d["labels"].astype(int)
    G = d["group_ids"].astype(int)

    bilat_mask = np.zeros(17, dtype=bool)
    bilat_mask[list(BILATERAL_ZONES)] = True

    out = {"source_npz": str(scores_npz.relative_to(ROOT)), "models": {}}
    npz_dump = {"labels": Y, "group_ids": G}

    for m in ("M1", "Cbg", "Cstd", "Crand"):
        P_raw = d[f"{m}_scores"].astype(np.float64)
        F = d[f"{m}_test_fold"].astype(int)
        ref = v1["models"][m]["pooled"]
        m_out = {"v1_ref_P": float(ref["P"]), "v1_ref_A": float(ref["A"]), "transforms": {}}
        for kind in ("raw", "scan_centered", "scan_zscored", "contralateral"):
            S_tr = tsa_transform_scores(P_raw, kind)
            npz_dump[f"{m}_{kind}"] = S_tr.astype(np.float32)
            all17 = eval_tsa_matrix(S_tr, Y, G, F, zones_mask=None)
            bil14 = eval_tsa_matrix(S_tr, Y, G, F, zones_mask=bilat_mask)
            m_out["transforms"][kind] = {"all_17_zones": all17, "bilateral_14_zones": bil14}
            if kind == "raw":
                m_out["raw_P_diff_from_v1"] = abs(all17["P_auroc"] - float(ref["P"]))
                m_out["raw_A_diff_from_v1"] = abs(all17["A_auroc"] - float(ref["A"]))
        raw_p = m_out["transforms"]["raw"]["all_17_zones"]["P_auroc"]
        con_p = m_out["transforms"]["contralateral"]["all_17_zones"]["P_auroc"]
        bil_p = m_out["transforms"]["contralateral"]["bilateral_14_zones"]["P_auroc"]
        log(f"  TSA {m}: raw P={raw_p:.4f} scan_ctr P={m_out['transforms']['scan_centered']['all_17_zones']['P_auroc']:.4f} "
            f"zsc P={m_out['transforms']['scan_zscored']['all_17_zones']['P_auroc']:.4f} "
            f"contra(17) P={con_p:.4f} contra(14) P={bil_p:.4f}")
        out["models"][m] = m_out

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(out_dir) / "tsa_cal_scores.npz", **npz_dump)
    return out


# ======================================================================================================
# Part 3: UCLM Ironbow Forensics, Polarity-Robust Rescue & Veranyurt External Transfer
# ======================================================================================================
def rgb_to_lum(x_rgb_u8):
    """uint8 RGB (..., 3) -> float32 luminance Y in [0, 1]."""
    xf = x_rgb_u8.astype(np.float32) / 255.0
    return (0.299 * xf[..., 0] + 0.587 * xf[..., 1] + 0.114 * xf[..., 2]).astype(np.float32)


def run_ironbow_forensics(x, y, rec, pbox, gbox):
    log("Part 3a: UCLM Ironbow polarity forensics")
    fams = np.array([uclm_family(r) for r in rec])
    xf = x.astype(np.float32) / 255.0
    Y = 0.299 * xf[..., 0] + 0.587 * xf[..., 1] + 0.114 * xf[..., 2]
    RmB = xf[..., 0] - xf[..., 2]

    out = {"by_family": {}}
    for fam in ("M_NC", "NM_C", "NM_NC", "ALL"):
        idx = np.flatnonzero((y == 1) if fam == "ALL" else ((y == 1) & (fams == fam)))
        if len(idx) == 0:
            continue
        box_rgb, ring_rgb = [], []
        box_y, ring_y = [], []
        box_rb, ring_rb = [], []
        for i in idx:
            gx0, gy0, gx1, gy1 = uv3.expand_box(gbox[i], frac=0.0)
            rx0, ry0, rx1, ry1 = uv3.expand_box(gbox[i], frac=0.50)
            gmask = np.zeros((uv3.H, uv3.W), dtype=bool)
            gmask[gy0:gy1, gx0:gx1] = True
            rmask = np.zeros((uv3.H, uv3.W), dtype=bool)
            pb = pbox[i]
            if pb[0] >= 0:
                px0, py0, px1, py1 = max(0, int(pb[0])), max(0, int(pb[1])), min(uv3.W, int(pb[2])), min(uv3.H, int(pb[3]))
                rmask[max(ry0, py0):min(ry1, py1), max(rx0, px0):min(rx1, px1)] = True
            else:
                rmask[ry0:ry1, rx0:rx1] = True
            rmask &= ~gmask
            if not (gmask.any() and rmask.any()):
                continue
            box_rgb.append(xf[i][gmask].mean(axis=0))
            ring_rgb.append(xf[i][rmask].mean(axis=0))
            box_y.append(float(Y[i][gmask].mean()))
            ring_y.append(float(Y[i][rmask].mean()))
            box_rb.append(float(RmB[i][gmask].mean()))
            ring_rb.append(float(RmB[i][rmask].mean()))
        box_rgb = np.array(box_rgb)
        ring_rgb = np.array(ring_rgb)
        dy = np.array(box_y) - np.array(ring_y)
        drb = np.array(box_rb) - np.array(ring_rb)
        out["by_family"][fam] = {
            "n_gun_frames": int(len(dy)),
            "box_mean_RGB": [float(v) for v in box_rgb.mean(0)],
            "ring_mean_RGB": [float(v) for v in ring_rgb.mean(0)],
            "box_mean_Y": float(np.mean(box_y)),
            "ring_mean_Y": float(np.mean(ring_y)),
            "delta_Y_mean": float(dy.mean()),
            "delta_Y_std": float(dy.std()),
            "frac_delta_Y_positive": float((dy > 0).mean()),
            "box_mean_R_minus_B": float(np.mean(box_rb)),
            "ring_mean_R_minus_B": float(np.mean(ring_rb)),
            "delta_R_minus_B_mean": float(drb.mean()),
            "delta_R_minus_B_std": float(drb.std()),
            "frac_delta_R_minus_B_positive": float((drb > 0).mean()),
        }
        log(f"  Forensics {fam} (n={len(dy)}): delta_Y={dy.mean():+.4f} (pos frac={(dy > 0).mean():.2f}), "
            f"delta_(R-B)={drb.mean():+.4f} (pos frac={(drb > 0).mean():.2f})")
    return out


def make_patch_net_1ch(torch):
    nn = torch.nn

    def block(i, o):
        return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]

    return nn.Sequential(
        *block(1, 16), *block(16, 32), *block(32, 64), *block(64, 128),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(128, len(uv3.LABELS)),
    )


def normalize_lum_patch_tensor(t, mode, tr_mu, tr_sd):
    """t: torch float tensor (N, 1, P, P) in [0, 1]. Applies polarity-robust transform."""
    centered = t - t.mean(dim=(2, 3), keepdim=True)
    if mode == "abs":
        return (centered.abs() - tr_mu) / tr_sd
    return centered / tr_sd


def compute_lum_patch_stats(x_lum_tr, mode, stride=16):
    """Compute scalar training mean/std over all 64x64 patches of training luminance frames."""
    import torch
    F = torch.nn.functional
    t = torch.from_numpy(x_lum_tr[:, None, :, :])
    # Compute in chunks to keep RAM modest
    sums, sqs, n_tot = 0.0, 0.0, 0
    for s in range(0, len(t), 128):
        cols = F.unfold(t[s:s + 128], uv3.P, stride=stride).transpose(1, 2).reshape(-1, uv3.P * uv3.P)
        c = cols - cols.mean(dim=1, keepdim=True)
        vals = c.abs() if mode == "abs" else c
        sums += float(vals.sum(dtype=torch.float64).item())
        sqs += float((vals.to(torch.float64) ** 2).sum().item())
        n_tot += vals.numel()
    mu = sums / n_tot if mode == "abs" else 0.0
    var = max(sqs / n_tot - mu * mu, 1e-12)
    return float(mu), float(math.sqrt(var) + 1e-6)


def preextract_window_patches_1ch(torch, x_lum_sub, stride):
    """Pre-extract raw 64x64 window patches on CPU for fast batched MPS evaluation."""
    F = torch.nn.functional
    t = torch.from_numpy(np.ascontiguousarray(x_lum_sub[:, None, :, :]))
    cols = F.unfold(t, uv3.P, stride=stride)  # (N, P*P, n_win)
    n_img, _, n_win = cols.shape
    patches = cols.transpose(1, 2).reshape(n_img * n_win, 1, uv3.P, uv3.P).contiguous()
    return patches, n_img, n_win


def score_patches_1ch_mps(net, torch, patches, n_img, n_win, mode, tr_mu, tr_sd, dev, bs=4096):
    """Score pre-extracted 1ch patches on MPS -> P(Handgun) array of shape (n_img, n_win)."""
    net.eval()
    probs = []
    with torch.no_grad():
        for s in range(0, len(patches), bs):
            tb = normalize_lum_patch_tensor(patches[s:s + bs].to(dev), mode, tr_mu, tr_sd)
            pr = torch.softmax(net(tb), dim=1)[:, 1].cpu().numpy().astype(np.float32)
            probs.append(pr)
    all_p = np.concatenate(probs) if probs else np.zeros(0, dtype=np.float32)
    return all_p.reshape(n_img, n_win)


def score_frames_1ch(net, torch, x_lum_sub, mode, tr_mu, tr_sd, stride, dev, frame_batch=32, bs=4096):
    if len(x_lum_sub) == 0:
        return np.zeros((0, 1), dtype=np.float32)
    chunks = []
    for s in range(0, len(x_lum_sub), frame_batch):
        patches, n_img, n_win = preextract_window_patches_1ch(torch, x_lum_sub[s:s + frame_batch], stride)
        chunks.append(score_patches_1ch_mps(net, torch, patches, n_img, n_win, mode, tr_mu, tr_sd, dev, bs=bs))
    return np.concatenate(chunks, axis=0)


def train_rescue_seed(
    x_lum, y, rec, tr_idx, va_idx, person_box, obj_boxes,
    model_kind, seed, epochs=uv3.EPOCHS,
):
    """Train 1 seed of D_abs, D_signflip, or D_groupdro on 1-channel luminance patches."""
    import torch
    dev = "mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    if model_kind == "D_abs":
        norm_mode, signflip, use_dro = "abs", False, False
    elif model_kind == "D_signflip":
        norm_mode, signflip, use_dro = "centered", True, False
    elif model_kind == "D_groupdro":
        norm_mode, signflip, use_dro = "centered", True, True
    else:
        raise ValueError(f"Unknown model_kind: {model_kind}")

    tr_mu, tr_sd = compute_lum_patch_stats(x_lum[tr_idx], norm_mode, stride=16)

    pos, bg = uv3.collect_training_items(tr_idx, person_box, obj_boxes, rng)
    counts = np.bincount([p[3] for p in pos], minlength=len(uv3.LABELS)).astype(np.float32)
    n_pos_draws = 2 * len(pos)
    n_bg_draws = max(len(bg), 2 * n_pos_draws)
    counts[0] = float(n_bg_draws)
    weights = counts.sum() / np.maximum(counts, 1.0) / len(uv3.LABELS)
    w_t = torch.tensor(weights, dtype=torch.float32, device=dev)

    # GroupDRO metadata by frame index -> family integer id
    fam_names = sorted({uclm_family(rec[k]) for k in tr_idx})
    fam_to_id = {f: i for i, f in enumerate(fam_names)}
    frame_fam = np.array([fam_to_id.get(uclm_family(r), -1) for r in rec], dtype=np.int64)
    q = torch.ones(len(fam_names), dtype=torch.float32, device=dev) / max(len(fam_names), 1)
    dro_eta = 0.1

    net = make_patch_net_1ch(torch).to(dev)
    lossf = torch.nn.CrossEntropyLoss(weight=w_t, reduction="none" if use_dro else "mean")
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    x_va_lum = x_lum[va_idx]
    y_va = y[va_idx]
    best = (-1.0, None, 0)

    for ep in range(epochs):
        net.train()
        items = [(k, cy + rng.uniform(-uv3.JITTER, uv3.JITTER), cx + rng.uniform(-uv3.JITTER, uv3.JITTER), c)
                 for _ in range(2) for k, cy, cx, c in pos]
        bi = rng.choice(len(bg), size=min(len(bg), max(2 * len(items), 1)), replace=len(bg) < 2 * len(items))
        items += [(bg[i][0], bg[i][1], bg[i][2], 0) for i in bi]
        order = rng.permutation(len(items))

        for s in range(0, len(order), uv3.BATCH):
            batch = [items[j] for j in order[s:s + uv3.BATCH]]
            xb = np.stack([uv3.crop_patch(x_lum[k], cy, cx) for k, cy, cx, _ in batch]).astype(np.float32)
            if rng.random() < 0.5:
                xb = xb[:, :, ::-1]
            t = torch.from_numpy(np.ascontiguousarray(xb[:, None, :, :])).to(dev)
            t = normalize_lum_patch_tensor(t, norm_mode, tr_mu, tr_sd)
            if signflip:
                flips = (torch.rand((len(t), 1, 1, 1), device=dev) < 0.5).to(t.dtype) * -2.0 + 1.0
                t = t * flips
            yb = torch.tensor([c for *_, c in batch], dtype=torch.long, device=dev)

            logits = net(t)
            if not use_dro:
                loss = lossf(logits, yb)
            else:
                per_sample = lossf(logits, yb)
                gb = torch.tensor([frame_fam[k] for k, *_ in batch], dtype=torch.long, device=dev)
                g_losses = []
                g_ids = []
                for gid in range(len(fam_names)):
                    mg = gb == gid
                    if mg.any():
                        g_losses.append(per_sample[mg].mean())
                        g_ids.append(gid)
                if len(g_losses) == 0:
                    loss = per_sample.mean()
                else:
                    gl_stack = torch.stack(g_losses)
                    with torch.no_grad():
                        for idx_g, gid in enumerate(g_ids):
                            q[gid] = q[gid] * torch.exp(dro_eta * gl_stack[idx_g].detach().clamp(max=20.0))
                        q = q / q.sum()
                    q_sel = q[torch.tensor(g_ids, dtype=torch.long, device=dev)]
                    q_sel = q_sel / q_sel.sum()
                    loss = (q_sel * gl_stack).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        sv = score_frames_1ch(net, torch, x_va_lum, norm_mode, tr_mu, tr_sd, uv3.STRIDE_VAL, dev, frame_batch=64).max(axis=1)
        v = auroc(sv, y_va) if 0 < y_va.sum() < len(y_va) else 0.5
        if v > best[0]:
            best = (v, {k: v_.detach().cpu().clone() for k, v_ in net.state_dict().items()}, ep + 1)

    if best[1] is not None:
        net.load_state_dict({k: v_.to(dev) for k, v_ in best[1].items()})
    net.eval()
    return net, torch, dev, norm_mode, tr_mu, tr_sd, best[2], best[0], best[1]


def run_uclm_regime(name, model_kind, x_rgb, x_lum, y, rec, pbox, gbox, obj_boxes, sp, epochs=uv3.EPOCHS, cluster_ci=True, save_ckpt_prefix=None):
    import torch
    ckpt_json = PART3_CACHE_DIR / f"{name}.json"
    if ckpt_json.exists() and epochs == uv3.EPOCHS:
        need_ckpts = save_ckpt_prefix is not None
        ckpts_ok = (not need_ckpts) or all((CKPT_DIR / f"{save_ckpt_prefix}_seed{sd}.pt").exists() for sd in uv3.SEEDS)
        if ckpts_ok:
            summ = json.loads(ckpt_json.read_text())
            ensemble_meta = []
            if need_ckpts:
                for sd in uv3.SEEDS:
                    ck = torch.load(CKPT_DIR / f"{save_ckpt_prefix}_seed{sd}.pt", map_location="cpu", weights_only=True)
                    ensemble_meta.append((ck["state_dict"], ck["norm_mode"], float(ck["tr_mu"]), float(ck["tr_sd"])))
            log(f"  {name}: loaded checkpointed AUROC={summ['auroc']:.3f} pers={summ['person_present_auroc']:.3f}")
            return summ, ensemble_meta

    tr_idx = np.flatnonzero(sp == "train")
    va_idx = np.flatnonzero(sp == "val")
    te_idx = np.flatnonzero(sp == "test")

    gun_idx, x_d3_rgb, x_d3c_rgb, x_d4_rgb, _ = uv3.make_masked_controls(
        x_rgb[te_idx], y[te_idx], pbox[te_idx], gbox[te_idx], seed=2026
    )
    x_d3 = rgb_to_lum(x_d3_rgb)
    x_d3c = rgb_to_lum(x_d3c_rgb)
    x_d4 = rgb_to_lum(x_d4_rgb)
    x_va_lum = x_lum[va_idx]
    x_te_lum = x_lum[te_idx]

    val_maps, te_maps, d3_maps, d3c_maps, d4_maps = [], [], [], [], []
    seed_logs = []
    ensemble_meta = []
    t0 = time.time()

    for sd in uv3.SEEDS:
        net, torch_m, dev, norm_mode, tr_mu, tr_sd, best_ep, best_v, best_sd = train_rescue_seed(
            x_lum, y, rec, tr_idx, va_idx, pbox, obj_boxes, model_kind, sd, epochs=epochs
        )
        val_maps.append(score_frames_1ch(net, torch_m, x_va_lum, norm_mode, tr_mu, tr_sd, uv3.STRIDE_TEST, dev, frame_batch=32))
        te_maps.append(score_frames_1ch(net, torch_m, x_te_lum, norm_mode, tr_mu, tr_sd, uv3.STRIDE_TEST, dev, frame_batch=32))
        d3_maps.append(score_frames_1ch(net, torch_m, x_d3, norm_mode, tr_mu, tr_sd, uv3.STRIDE_TEST, dev, frame_batch=32))
        d3c_maps.append(score_frames_1ch(net, torch_m, x_d3c, norm_mode, tr_mu, tr_sd, uv3.STRIDE_TEST, dev, frame_batch=32))
        d4_maps.append(score_frames_1ch(net, torch_m, x_d4, norm_mode, tr_mu, tr_sd, uv3.STRIDE_TEST, dev, frame_batch=32))
        seed_logs.append({"seed": sd, "best_epoch": best_ep, "val_auroc_stride16": float(best_v), "tr_mu": tr_mu, "tr_sd": tr_sd})
        if save_ckpt_prefix is not None:
            CKPT_DIR.mkdir(parents=True, exist_ok=True)
            ckpt_path = CKPT_DIR / f"{save_ckpt_prefix}_seed{sd}.pt"
            torch_m.save({"state_dict": best_sd, "norm_mode": norm_mode, "tr_mu": tr_mu, "tr_sd": tr_sd, "seed": sd}, ckpt_path)
            ensemble_meta.append((best_sd, norm_mode, tr_mu, tr_sd))
        del net
        if dev == "mps":
            torch_m.mps.empty_cache()

    m_va = np.mean(val_maps, axis=0)
    m_te = np.mean(te_maps, axis=0)
    m_d3 = np.mean(d3_maps, axis=0)
    m_d3c = np.mean(d3c_maps, axis=0)
    m_d4 = np.mean(d4_maps, axis=0)

    summ = uv3.summarize_regime(
        m_va.max(axis=1).astype(np.float64),
        m_te.max(axis=1).astype(np.float64),
        m_te.argmax(axis=1).astype(np.int32),
        m_d3.max(axis=1).astype(np.float64),
        m_d3c.max(axis=1).astype(np.float64),
        m_d4.max(axis=1).astype(np.float64),
        gun_idx, y[va_idx], y[te_idx], rec[te_idx], pbox[te_idx], gbox[te_idx], cluster_ci=cluster_ci,
    )
    summ["seeds"] = seed_logs
    summ["seconds"] = round(time.time() - t0, 1)
    if epochs == uv3.EPOCHS:
        PART3_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        ckpt_json.write_text(json.dumps(summ, indent=1))
    log(
        f"  {name}: AUROC={summ['auroc']:.3f} pers={summ['person_present_auroc']:.3f} "
        f"sens90={summ['test_sens_at_val90']:.2f} fpr90={summ['test_fpr_at_val90']:.2f} "
        f"loc={summ['bbox_loc_hit_rate']:.2f} D3-D3c={summ['D3_minus_D3c_drop_pp']:+.1f}pp ({summ['seconds']}s)"
    )
    return summ, ensemble_meta


# ======================================================================================================
# Part 3c: Veranyurt & Sakar (2022) confound audit & zero-shot external transfer
# ======================================================================================================
def fit_predict_logreg_cv(X, y, n_folds=5, seed=2026, reg=1e-2):
    """5-fold stratified L2-regularized logistic regression in pure NumPy (for metadata confound audit)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    rng = np.random.default_rng(seed)
    folds = np.zeros(len(y), dtype=int)
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        for rank, ii in enumerate(idx):
            folds[ii] = rank % n_folds
    preds = np.zeros(len(y), dtype=np.float64)
    for fi in range(n_folds):
        tr = folds != fi
        te = folds == fi
        mu = X[tr].mean(0)
        sd = X[tr].std(0) + 1e-6
        Xtr = np.column_stack([np.ones(tr.sum()), (X[tr] - mu) / sd])
        Xte = np.column_stack([np.ones(te.sum()), (X[te] - mu) / sd])
        ytr = y[tr]
        w = np.zeros(Xtr.shape[1], dtype=np.float64)
        for _ in range(40):
            z = np.clip(Xtr @ w, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            W = p * (1.0 - p) + 1e-6
            grad = Xtr.T @ (p - ytr) + reg * np.r_[0.0, w[1:]]
            H = (Xtr * W[:, None]).T @ Xtr + reg * np.diag([0.0] + [1.0] * (Xtr.shape[1] - 1))
            step = np.linalg.solve(H, grad)
            w -= step
            if np.max(np.abs(step)) < 1e-6:
                break
        preds[te] = 1.0 / (1.0 + np.exp(-np.clip(Xte @ w, -30.0, 30.0)))
    return auroc(preds, y.astype(int)), preds


def resize_veranyurt_lum(pil_img, mode="direct", target_h=uv3.H, target_w=uv3.W):
    """Convert PIL image to float32 luminance [0, 1] resized to (target_h, target_w) == (256, 192)."""
    rgb = pil_img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    lum = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).astype(np.float32)
    if mode == "direct":
        im_l = Image.fromarray(np.clip(np.rint(lum * 255.0), 0, 255).astype(np.uint8), mode="L")
        out = np.asarray(im_l.resize((target_w, target_h), Image.BILINEAR), dtype=np.float32) / 255.0
        return out
    if mode == "letterbox":
        ih, iw = lum.shape
        scale = min(target_w / iw, target_h / ih)
        nw = max(1, int(round(iw * scale)))
        nh = max(1, int(round(ih * scale)))
        im_l = Image.fromarray(np.clip(np.rint(lum * 255.0), 0, 255).astype(np.uint8), mode="L")
        rsz = np.asarray(im_l.resize((nw, nh), Image.BILINEAR), dtype=np.float32) / 255.0
        med = float(np.median(lum))
        canvas = np.full((target_h, target_w), med, dtype=np.float32)
        y0 = (target_h - nh) // 2
        x0 = (target_w - nw) // 2
        canvas[y0:y0 + nh, x0:x0 + nw] = rsz
        return canvas
    raise ValueError(f"Unknown resize mode: {mode}")


def load_veranyurt_dataset(vroot=VERANYURT_ROOT):
    """Load all Veranyurt & Sakar (2022) images and audit metadata."""
    meta = []
    imgs_direct = []
    imgs_letterbox = []
    px_hashes = []
    for cls_name, lbl in (("with gun", 1), ("without gun", 0)):
        cdir = Path(vroot) / cls_name
        for p in sorted(cdir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            with Image.open(p) as im:
                im.load()
                w, h = im.size
                pmode = im.mode
                arr = np.asarray(im)
                if arr.ndim == 3 and arr.shape[2] >= 3:
                    mean_rb = float(np.mean(np.abs(arr[..., 0].astype(np.float32) - arr[..., 2].astype(np.float32))))
                else:
                    mean_rb = 0.0
                px_hashes.append(hashlib.sha256(arr.tobytes()).hexdigest())
                imgs_direct.append(resize_veranyurt_lum(im, "direct"))
                imgs_letterbox.append(resize_veranyurt_lum(im, "letterbox"))
                meta.append({
                    "filename": p.name,
                    "label": lbl,
                    "width": int(w),
                    "height": int(h),
                    "pil_mode": pmode,
                    "is_flir": bool(p.name.lower().startswith("flir_")),
                    "is_1080x1440": bool(w == 1080 and h == 1440),
                    "mean_abs_r_minus_b": mean_rb,
                })
    # Summarize audit
    pos = [m for m in meta if m["label"] == 1]
    neg = [m for m in meta if m["label"] == 0]
    seen_pos, seen_neg = set(), set()
    dup_total = len(px_hashes) - len(set(px_hashes))
    for m, hh in zip(meta, px_hashes):
        (seen_pos if m["label"] == 1 else seen_neg).add(hh)
    cross_dups = len(seen_pos & seen_neg)

    X_meta_lin = np.array([[m["width"], m["height"], 1.0 if m["pil_mode"] == "L" else 0.0] for m in meta], dtype=np.float64)
    w_arr, h_arr, g_arr = X_meta_lin[:, 0], X_meta_lin[:, 1], X_meta_lin[:, 2]
    X_meta_quad = np.column_stack([w_arr, h_arr, w_arr ** 2, h_arr ** 2, w_arr * h_arr, g_arr])
    y_all = np.array([m["label"] for m in meta], dtype=int)
    meta_lin_auc, _ = fit_predict_logreg_cv(X_meta_lin, y_all, n_folds=5, seed=2026)
    meta_quad_auc, _ = fit_predict_logreg_cv(X_meta_quad, y_all, n_folds=5, seed=2026)

    audit = {
        "n_total": len(meta),
        "n_pos": len(pos),
        "n_neg": len(neg),
        "pos_flir_count": sum(m["is_flir"] for m in pos),
        "neg_flir_count": sum(m["is_flir"] for m in neg),
        "pos_res_counts": dict(collections.Counter(f"{m['width']}x{m['height']}" for m in pos)),
        "neg_res_counts": dict(collections.Counter(f"{m['width']}x{m['height']}" for m in neg)),
        "pos_mode_counts": dict(collections.Counter(m["pil_mode"] for m in pos)),
        "neg_mode_counts": dict(collections.Counter(m["pil_mode"] for m in neg)),
        "n_matched_1080x1440_flir": int(sum(m["is_1080x1440"] and m["is_flir"] for m in meta)),
        "n_matched_1080x1440_pos": int(sum(m["is_1080x1440"] and m["is_flir"] for m in pos)),
        "n_matched_1080x1440_neg": int(sum(m["is_1080x1440"] and m["is_flir"] for m in neg)),
        "max_mean_abs_r_minus_b": float(max(m["mean_abs_r_minus_b"] for m in meta)),
        "exact_pixel_dups": int(dup_total),
        "cross_class_pixel_dups": int(cross_dups),
        "metadata_only_logreg_5fold_auroc": float(meta_lin_auc),
        "metadata_only_quad_logreg_5fold_auroc": float(meta_quad_auc),
    }
    matched_mask = np.array([m["is_1080x1440"] and m["is_flir"] for m in meta], dtype=bool)
    return audit, y_all, matched_mask, np.stack(imgs_direct), np.stack(imgs_letterbox)


def eval_veranyurt_transfer(model_ensembles, audit, y_all, matched_mask, x_direct, x_letterbox):
    import torch
    dev = "mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu"
    out = {"audit": audit, "models": {}}

    for mname, meta_list in model_ensembles.items():
        m_out = {}
        for resize_mode, x_base in (("direct", x_direct), ("letterbox", x_letterbox)):
            r_out = {}
            for pol_name, x_in in (("polarity_Y", x_base), ("polarity_1mY", (1.0 - x_base).astype(np.float32))):
                seed_maps = []
                for best_sd, norm_mode, tr_mu, tr_sd in meta_list:
                    net = make_patch_net_1ch(torch).to(dev)
                    net.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
                    seed_maps.append(score_frames_1ch(net, torch, x_in, norm_mode, tr_mu, tr_sd, uv3.STRIDE_TEST, dev, frame_batch=32))
                    del net
                ens_s = np.mean(seed_maps, axis=0).max(axis=1).astype(np.float64)
                r_out[pol_name] = {
                    "all_358_auroc": auroc(ens_s, y_all),
                    "matched_1080x1440_82_auroc": auroc(ens_s[matched_mask], y_all[matched_mask]),
                }
            m_out[resize_mode] = r_out
        if dev == "mps":
            torch.mps.empty_cache()
        log(
            f"  Veranyurt {mname}: direct[all Y={m_out['direct']['polarity_Y']['all_358_auroc']:.3f}, "
            f"1-Y={m_out['direct']['polarity_1mY']['all_358_auroc']:.3f}; "
            f"matched Y={m_out['direct']['polarity_Y']['matched_1080x1440_82_auroc']:.3f}, "
            f"1-Y={m_out['direct']['polarity_1mY']['matched_1080x1440_82_auroc']:.3f}]"
        )
        out["models"][mname] = m_out
    return out


def run_part3_uclm(epochs=uv3.EPOCHS, out_dir=OUT_DIR):
    log("Part 3: UCLM v4 Ironbow forensics, rescue models & Veranyurt external transfer")
    x_rgb, y, rec, fidx, sp_v1, pbox, gbox, obj_boxes = uv3.load_dataset()
    x_lum = rgb_to_lum(x_rgb)

    labels_rec = {r["recording_id"]: r["label"] for r in csv.DictReader(open(uv3.SPLIT_CSV, newline=""))}
    pairs = sorted({(e["recording_a"], e["recording_b"]) for e in json.load(open(uv3.DUP_JSON))["candidate_examples"]})
    sp_munoz = uv3.make_munoz_random_split(y, fidx, seed=2026)

    forensics = run_ironbow_forensics(x_rgb, y, rec, pbox, gbox)

    models_out = {}
    r2_ensembles = {}
    for mname in ("D_abs", "D_signflip", "D_groupdro"):
        log(f"=== UCLM Rescue Model: {mname} ===")
        mres = {}
        r1_sum, _ = run_uclm_regime(
            f"{mname}_R1_munoz_random", mname, x_rgb, x_lum, y, rec, pbox, gbox, obj_boxes,
            sp_munoz, epochs=epochs, cluster_ci=False,
        )
        r2_sum, r2_meta = run_uclm_regime(
            f"{mname}_R2_recording_disjoint", mname, x_rgb, x_lum, y, rec, pbox, gbox, obj_boxes,
            sp_v1, epochs=epochs, cluster_ci=True, save_ckpt_prefix=f"rescue_uclm_r2_{mname}",
        )
        mres["R1_munoz_random"] = r1_sum
        mres["R2_recording_disjoint"] = r2_sum
        r2_ensembles[mname] = r2_meta

        fams = {}
        for fam in ("M_NC", "NM_C", "NM_NC"):
            fs = uclm_fold_split(labels_rec, pairs, fam)
            sp_f = np.array([fs[r] for r in rec])
            fams[fam], _ = run_uclm_regime(
                f"{mname}_R3_{fam}", mname, x_rgb, x_lum, y, rec, pbox, gbox, obj_boxes,
                sp_f, epochs=epochs, cluster_ci=True,
            )
        mean_auc = float(np.mean([fams[f]["auroc"] for f in ("M_NC", "NM_C", "NM_NC")]))
        mean_pers = float(np.mean([fams[f]["person_present_auroc"] for f in ("M_NC", "NM_C", "NM_NC")]))
        mres["R3_family_holdout"] = {
            "folds": fams,
            "mean_auroc": mean_auc,
            "mean_person_present_auroc": mean_pers,
            "mean_loc_hit_rate": float(np.mean([fams[f]["bbox_loc_hit_rate"] for f in ("M_NC", "NM_C", "NM_NC")])),
            "mean_D3_minus_D3c_drop_pp": float(np.mean([fams[f]["D3_minus_D3c_drop_pp"] for f in ("M_NC", "NM_C", "NM_NC")])),
        }
        mres["inflation"] = {
            "R1_minus_R2_auroc": r1_sum["auroc"] - r2_sum["auroc"],
            "R1_minus_R3_mean_auroc": r1_sum["auroc"] - mean_auc,
            "R1_minus_R3_mean_person_auroc": r1_sum["person_present_auroc"] - mean_pers,
        }
        models_out[mname] = mres

    audit, y_ver, matched_ver, x_ver_dir, x_ver_lb = load_veranyurt_dataset()
    veranyurt_out = eval_veranyurt_transfer(r2_ensembles, audit, y_ver, matched_ver, x_ver_dir, x_ver_lb)
    return {"forensics": forensics, "uclm_models": models_out, "veranyurt_external": veranyurt_out}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", choices=("all", "1", "2", "3"), default="all")
    ap.add_argument("--epochs", type=int, default=uv3.EPOCHS)
    ap.add_argument("--out", default=str(OUT_DIR))
    a = ap.parse_args(argv)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    res = {"preregistration": "research/preregistration_rescue_controls_v1.md"}
    out_json = out_dir / "results_rescue_v1.json"
    if out_json.exists() and a.part != "all":
        try:
            res.update(json.loads(out_json.read_text()))
        except Exception:
            pass

    if a.part in ("all", "1"):
        res["part1_thz_selfcal"] = run_part1_thz_selfcal(out_dir=out_dir)
    if a.part in ("all", "2"):
        res["part2_tsa_cal"] = run_part2_tsa_cal(out_dir=out_dir)
    if a.part in ("all", "3"):
        res["part3_uclm_and_veranyurt"] = run_part3_uclm(epochs=a.epochs, out_dir=out_dir)

    res["wall_seconds"] = round(time.time() - t0, 1)
    out_json.write_text(json.dumps(res, indent=1))
    log(f"DONE rescue_controls in {res['wall_seconds']}s -> {out_json}")


if __name__ == "__main__":
    main()
