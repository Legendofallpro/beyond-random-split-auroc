#!/usr/bin/env python3
"""Oviedo 60 GHz v2 completeness controls (research/preregistration_oviedo_v2.md):
  Check 1: 5-fold stratified random-frame split (M0, M1_magnitude, Cshuf_magnitude) vs v1 LOCO.
  Check 2: Leave-one-threat-class-out (LOTO) on unseen clothing block 0 (M0, M1_magnitude, Cshuf_magnitude).
  Check 3: 3-seed stability + ensemble for M1_magnitude across all 5 v1 LOCO folds.

Reads cache/oviedo/{unique_frames.npy, unique_frames_index.npz, m0_features.npy} read-only.
Never modifies results_v1.json or cache/oviedo/parts/e10/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import oviedo_benchmark as ov  # noqa: E402

OUT = ROOT / "results/oviedo_benchmark"
SCORES_DIR = OUT / "v2_scores"
SEED_BASES = (2026, 3026, 4026)
EPOCHS = 10


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_stratified_random_folds(y_cls, seed=2026, n_folds=5):
    rng = np.random.default_rng(seed)
    folds = np.empty(len(y_cls), dtype=np.int8)
    for c in range(len(ov.CLASSES)):
        idx = np.flatnonzero(y_cls == c)
        perm = rng.permutation(idx)
        for rank, i in enumerate(perm):
            folds[i] = rank % n_folds
    return folds


def fit_m0_binary(Xtr, ytr_bin, Xev_list, l2=ov.M0_L2):
    Xtr_t = torch.from_numpy(Xtr).double()
    mu, sd = Xtr_t.mean(0), Xtr_t.std(0, unbiased=False).clamp_min(1e-8)
    A = (Xtr_t - mu) / sd
    y = torch.from_numpy(ytr_bin.astype(np.int64))
    Wt = torch.zeros(A.shape[1], 2, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([Wt, b], lr=1.0, max_iter=500, tolerance_grad=1e-7, tolerance_change=1e-10,
                            history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(A @ Wt + b, y) + 0.5 * l2 * (Wt ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return [torch.softmax(((torch.from_numpy(X).double() - mu) / sd) @ Wt + b, 1)[:, 1].numpy().astype(np.float64)
                for X in Xev_list]


def train_cnn_binary(raw_dev, y_bin, tr, va, te, control, seed, epochs, dev):
    torch.manual_seed(seed)
    net = ov.build_net(1).to(dev)
    net[-1] = torch.nn.Linear(64, 2).to(dev)
    opt = torch.optim.Adam(net.parameters(), ov.LR)
    g = torch.Generator().manual_seed(seed)
    y_dev = torch.from_numpy(y_bin.astype(np.int64)).to(dev)
    yv = y_bin[va].astype(bool)
    best = (-1.0, None, 0, None)
    tr_t = torch.from_numpy(tr)

    def _pred(idx):
        net.eval()
        gp = torch.Generator().manual_seed(ov.SEED0) if control == "shuf" else None
        outs = []
        with torch.no_grad():
            for i in range(0, len(idx), 1024):
                x = ov.to_input(raw_dev[idx[i:i + 1024]], "magnitude")
                if control == "shuf":
                    x = ov.shuffle_pixels(x, ov.make_perms(len(x), gp))
                outs.append(torch.softmax(net(x), 1)[:, 1].cpu())
        return torch.cat(outs).numpy().astype(np.float64)

    for ep in range(1, epochs + 1):
        net.train()
        perm = tr_t[torch.randperm(len(tr_t), generator=g)]
        for i in range(0, len(perm), ov.BATCH):
            bi = perm[i:i + ov.BATCH]
            x = ov.to_input(raw_dev[bi.to(dev)], "magnitude")
            hflip = (torch.rand(len(bi), generator=g) < 0.5).to(dev).view(-1, 1, 1, 1)
            vflip = (torch.rand(len(bi), generator=g) < 0.5).to(dev).view(-1, 1, 1, 1)
            x = torch.where(hflip, x.flip(3), x)
            x = torch.where(vflip, x.flip(2), x)
            if control == "shuf":
                x = ov.shuffle_pixels(x, ov.make_perms(len(bi), g))
            loss = torch.nn.functional.cross_entropy(net(x), y_dev[bi.to(dev)])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sv = _pred(va)
        vauc = ov.auroc(sv, yv)
        if vauc > best[0]:
            best = (vauc, {k: v.detach().clone() for k, v in net.state_dict().items()}, ep, sv)

    net.load_state_dict(best[1])
    st = _pred(te)
    return best[3], st, best[2]


def summarise_multiclass_folds(probs_by_fold, val_by_fold, y_cls, idx_by_fold, val_idx_by_fold):
    per_fold = {}
    for k in range(5):
        ct, cv = y_cls[idx_by_fold[k]], y_cls[val_idx_by_fold[k]]
        pt, pv = probs_by_fold[k], val_by_fold[k]
        F = {}
        for t in ov.TASKS:
            _, yy, ss = ov.task_eval(pt, ct, t)
            F[f"auroc_{t}"] = ov.auroc(ss, yy)
        _, yv, sv = ov.task_eval(pv, cv, "T1")
        thr = ov.threshold_at_sensitivity(sv, yv)
        s_t1 = ov.t1_score(pt)
        al = s_t1 >= thr
        F["acc_T4_frame"] = float((pt.argmax(1) == ct).mean())
        F["op_threshold"] = thr
        F["op_test_sensitivity"] = float(al[np.isin(ct, ov.THREAT)].mean())
        F["op_far_flour"] = float(al[ct == ov.FLOUR].mean())
        F["op_far_noobject"] = float(al[ct == ov.NOOBJ].mean())
        per_fold[str(k)] = F
    mf = {key: float(np.mean([per_fold[str(k)][key] for k in range(5)]))
          for key in ("auroc_T1", "auroc_T2", "auroc_T3", "acc_T4_frame", "op_test_sensitivity", "op_far_flour", "op_far_noobject")}
    return {"folds": per_fold, "mean_fold": mf}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    a = ap.parse_args(argv)
    t_all = time.time()
    dev = "mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu"
    log(f"Oviedo v2 controls: epochs={a.epochs} device={dev}")

    frames, meta = ov.load_data()
    m0feat = ov.get_m0_features(frames)
    y_cls = meta["u_class"].astype(np.int64)
    blk = meta["u_block"].astype(np.int64)
    raw_dev = torch.from_numpy(frames).to(dev)
    SCORES_DIR.mkdir(parents=True, exist_ok=True)

    # ---- Check 1: 5-fold stratified random-frame split -------------------------------------------
    log("=== Check 1: 5-fold stratified random-frame split ===")
    rfolds = make_stratified_random_folds(y_cls, seed=2026, n_folds=5)
    c1_res = {}
    for mname in ("M0", "M1_magnitude", "Cshuf_magnitude"):
        pt_map, pv_map, te_map, va_map = {}, {}, {}, {}
        for k in range(5):
            vf = (k + 1) % 5
            te = np.flatnonzero(rfolds == k)
            va = np.flatnonzero(rfolds == vf)
            tr = np.flatnonzero((rfolds != k) & (rfolds != vf))
            te_map[k], va_map[k] = te, va
            pf = SCORES_DIR / f"c1_rand_{mname}_f{k}.npz"
            if pf.exists():
                z = np.load(pf)
                pv, pt = z["val_probs"], z["test_probs"]
            else:
                if mname == "M0":
                    pv, pt = ov.fit_m0(m0feat[tr], y_cls[tr], [m0feat[va], m0feat[te]])
                else:
                    ctrl = "shuf" if mname == "Cshuf_magnitude" else "none"
                    pv, pt, _, _ = ov.train_cnn(raw_dev, y_cls, tr, va, te, "magnitude", ctrl, 2026 + k, a.epochs, dev)
                np.savez(pf, val_idx=va, test_idx=te, val_probs=pv.astype(np.float32), test_probs=pt.astype(np.float32))
            pv_map[k], pt_map[k] = pv, pt
        c1_res[mname] = summarise_multiclass_folds(pt_map, pv_map, y_cls, te_map, va_map)
        mf = c1_res[mname]["mean_fold"]
        log(f"  Check 1 {mname}: T1={mf['auroc_T1']:.4f} T2={mf['auroc_T2']:.4f} T3={mf['auroc_T3']:.4f} T4_acc={mf['acc_T4_frame']:.4f}")

    # Compare vs v1 LOCO
    v1 = json.loads((OUT / "results_v1.json").read_text())
    c1_inflation = {}
    for mname in ("M0", "M1_magnitude", "Cshuf_magnitude"):
        c1_inflation[mname] = {
            key: c1_res[mname]["mean_fold"][key] - v1["models"][mname]["mean_fold"][key]
            for key in ("auroc_T1", "auroc_T2", "auroc_T3", "acc_T4_frame")
        }

    # ---- Check 2: Leave-one-threat-class-out (LOTO) on unseen clothing block 0 -------------------
    log("=== Check 2: Leave-one-threat-class-out (LOTO) on unseen clothing block 0 ===")
    c2_res = {}
    y_bin_all = np.isin(y_cls, ov.THREAT).astype(np.int64)
    benign_ids = (ov.FLOUR, ov.NOOBJ)
    for tc in ov.THREAT:
        cname = ov.CLASSES[tc]
        seen_threats = [c for c in ov.THREAT if c != tc]
        tr = np.flatnonzero(np.isin(blk, (2, 3, 4)) & np.isin(y_cls, seen_threats + list(benign_ids)))
        va = np.flatnonzero((blk == 1) & np.isin(y_cls, seen_threats + list(benign_ids)))
        te = np.flatnonzero((blk == 0) & np.isin(y_cls, [tc] + list(benign_ids)))
        c2_res[cname] = {}
        for mname in ("M0", "M1_magnitude", "Cshuf_magnitude"):
            pf = SCORES_DIR / f"c2_loto_{cname}_{mname}.npz"
            if pf.exists():
                z = np.load(pf)
                sv, st = z["sv"], z["st"]
            else:
                if mname == "M0":
                    sv, st = fit_m0_binary(m0feat[tr], y_bin_all[tr], [m0feat[va], m0feat[te]])
                else:
                    ctrl = "shuf" if mname == "Cshuf_magnitude" else "none"
                    sv, st, _ = train_cnn_binary(raw_dev, y_bin_all, tr, va, te, ctrl, 2026 + tc, a.epochs, dev)
                np.savez(pf, val_idx=va, test_idx=te, sv=sv.astype(np.float64), st=st.astype(np.float64))
            yv = y_bin_all[va].astype(bool)
            yt = (y_cls[te] == tc)
            thr = ov.threshold_at_sensitivity(sv, yv)
            al = st >= thr
            c2_res[cname][mname] = {
                "auroc_unseen_threat_vs_benign": ov.auroc(st, yt),
                "auroc_vs_flour": ov.auroc(st[(y_cls[te] == tc) | (y_cls[te] == ov.FLOUR)], (y_cls[te][(y_cls[te] == tc) | (y_cls[te] == ov.FLOUR)] == tc)),
                "auroc_vs_noobject": ov.auroc(st[(y_cls[te] == tc) | (y_cls[te] == ov.NOOBJ)], (y_cls[te][(y_cls[te] == tc) | (y_cls[te] == ov.NOOBJ)] == tc)),
                "val_threshold": thr,
                "unseen_threat_recall": float(al[yt].mean()),
                "far_flour": float(al[y_cls[te] == ov.FLOUR].mean()),
                "far_noobject": float(al[y_cls[te] == ov.NOOBJ].mean()),
            }
        log(f"  Check 2 held-out {cname}: M0={c2_res[cname]['M0']['auroc_unseen_threat_vs_benign']:.3f} "
            f"M1={c2_res[cname]['M1_magnitude']['auroc_unseen_threat_vs_benign']:.3f} "
            f"Cshuf={c2_res[cname]['Cshuf_magnitude']['auroc_unseen_threat_vs_benign']:.3f}")

    # ---- Check 3: 3-seed stability + ensemble for M1_magnitude on exact v1 LOCO folds ------------
    log("=== Check 3: 3-seed M1_magnitude on exact v1 LOCO folds ===")
    seed_probs_te = {si: {} for si in range(len(SEED_BASES))}
    seed_probs_va = {si: {} for si in range(len(SEED_BASES))}
    te_loco, va_loco = {}, {}
    for k in range(5):
        tr, va, te = ov.fold_indices(meta, k)
        te_loco[k], va_loco[k] = te, va
        for si, sb in enumerate(SEED_BASES):
            pf = SCORES_DIR / f"c3_loco_M1mag_f{k}_s{si}.npz"
            if pf.exists():
                z = np.load(pf)
                pv, pt = z["val_probs"], z["test_probs"]
            else:
                pv, pt, _, _ = ov.train_cnn(raw_dev, y_cls, tr, va, te, "magnitude", "none", sb + k, a.epochs, dev)
                np.savez(pf, val_idx=va, test_idx=te, val_probs=pv.astype(np.float32), test_probs=pt.astype(np.float32))
            seed_probs_va[si][k], seed_probs_te[si][k] = pv, pt

    per_seed = {f"seed_{si+1}": summarise_multiclass_folds(seed_probs_te[si], seed_probs_va[si], y_cls, te_loco, va_loco)
                for si in range(len(SEED_BASES))}
    ens_te = {k: np.mean([seed_probs_te[si][k] for si in range(len(SEED_BASES))], axis=0) for k in range(5)}
    ens_va = {k: np.mean([seed_probs_va[si][k] for si in range(len(SEED_BASES))], axis=0) for k in range(5)}
    ens_res = summarise_multiclass_folds(ens_te, ens_va, y_cls, te_loco, va_loco)
    seed_sd = {key: float(np.std([per_seed[f"seed_{si+1}"]["mean_fold"][key] for si in range(len(SEED_BASES))]))
               for key in ("auroc_T1", "auroc_T2", "auroc_T3", "acc_T4_frame", "op_far_flour", "op_far_noobject")}
    log(f"  Check 3 M1_mag 3-seed ens: T1={ens_res['mean_fold']['auroc_T1']:.4f} (seed sd {seed_sd['auroc_T1']:.4f}) "
        f"T4={ens_res['mean_fold']['acc_T4_frame']:.4f} FA_flour={ens_res['mean_fold']['op_far_flour']:.1%} FA_noobj={ens_res['mean_fold']['op_far_noobject']:.1%}")

    out = {
        "preregistration": "research/preregistration_oviedo_v2.md",
        "epochs": a.epochs,
        "device": dev,
        "check1_random_frame_split": {"models": c1_res, "random_minus_loco_v1": c1_inflation},
        "check2_leave_one_threat_out_block0": c2_res,
        "check3_loco_M1_magnitude_3seed": {"per_seed": per_seed, "seed_sd": seed_sd, "ensemble": ens_res},
        "wall_seconds": round(time.time() - t_all, 1),
    }
    (OUT / "results_v2_controls.json").write_text(json.dumps(out, indent=1))
    log(f"DONE Oviedo v2 in {out['wall_seconds']}s")


if __name__ == "__main__":
    main()
