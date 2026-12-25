#!/usr/bin/env python
"""Content audit of the Oviedo handheld mmW dataset (DataSetHandHeld1).

Usage (from project root):
    .venv/bin/python -I tools/oviedo_audit_content.py <DataSetHandHeld1 root> [--figdir DIR] [--out results/oviedo_audit/content.json]

Read-only on the data. Only numpy / PIL / torch are available in the venv
(no scipy / sklearn), so AUROC, Spearman, logistic regression and the small
MLP are implemented here.

Sampling (all seeded, seed=0):
  * SAMPLE : 20 random frames per (class, case) for all 250 cases x 6 classes = 30,000 images
             (used for Q2/Q3 gram statistics, Q4 baselines, Q5 drift).
  * DENSE  : all 200 frames of 20 hand-picked cases x 6 classes = 24,000 images
             (used for Q1 half/temporal analysis, static-map analysis, Q6).
"""
import sys, os, re, json, time, argparse, collections
import numpy as np
from PIL import Image
from multiprocessing import Pool

CLASSES = ['Ceramic_Knife', 'Flour', 'Gun', 'Metal_Knife', 'NoObject', 'Synthetic_Bomb']
THREAT = {'Ceramic_Knife', 'Gun', 'Metal_Knife', 'Synthetic_Bomb'}
CID = {c: i for i, c in enumerate(CLASSES)}
BIN_Y = np.array([1 if c in THREAT else 0 for c in CLASSES])
H, W = 162, 81
DENSE_TRAIN = [51, 52, 53, 60, 61, 62, 75, 100, 101, 126, 150, 151, 152, 175, 200, 201, 225, 250]
DENSE_TEST = [1, 2, 3, 25, 50]


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def load_png(p):
    return np.asarray(Image.open(p).convert('L'), dtype=np.uint8)


def block_of(case):
    """recording block: train 51-100,101-150,151-200,201-250 -> 0..3 ; test 1-50 -> 4"""
    return 4 if case <= 50 else (case - 51) // 50


# ----------------------------------------------------------------------------- stats helpers
def rank_avg(x):
    u, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    cs = np.cumsum(cnt)
    return ((cs - cnt + 1 + cs) / 2.0)[inv]


def auc_bin(y, s):
    y = np.asarray(y).astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float('nan')
    r = rank_avg(np.asarray(s, dtype=np.float64))
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def macro_auc(y, P):
    return float(np.nanmean([auc_bin(y == k, P[:, k]) for k in range(P.shape[1]) if (y == k).any()]))


def pearson(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float('nan')


def spearman(a, b):
    return pearson(rank_avg(np.asarray(a, float)), rank_avg(np.asarray(b, float)))


def skew(x):
    x = x.astype(np.float64).ravel(); x = x - x.mean(); return float((x ** 3).mean() / x.std() ** 3)


def kurt(x):
    x = x.astype(np.float64).ravel(); x = x - x.mean(); return float((x ** 4).mean() / x.std() ** 4)


def half_center_norm(a):
    """a: (n,162,81) -> float32 (n,13122), each half mean-removed, then unit L2 norm per image."""
    a = a.astype(np.float32)
    n = a.shape[0]
    a = a.copy()
    a[:, :81] -= a[:, :81].mean(axis=(1, 2), keepdims=True)
    a[:, 81:] -= a[:, 81:].mean(axis=(1, 2), keepdims=True)
    a = a.reshape(n, -1)
    a /= (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    return a


def corr_rows(a, b):
    """mean Pearson corr over rows of a,b (n,k)"""
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)


# ----------------------------------------------------------------------------- data loading
def list_files(root):
    out = {}
    for split in ['Train', 'Test']:
        d = os.path.join(root, split)
        recs = []
        bad = 0
        for f in os.listdir(d):
            m = re.match(r'^CV_(.+)_(\d+)_(\d+)\.png$', f)
            if not m or m.group(1) not in CID:
                bad += 1
                continue
            recs.append((m.group(1), int(m.group(2)), int(m.group(3)), os.path.join(d, f)))
        out[split] = (recs, bad)
    return out


def load_many(paths, pool):
    arr = np.empty((len(paths), H, W), np.uint8)
    for i, a in enumerate(pool.imap(load_png, paths, chunksize=64)):
        arr[i] = a
    return arr


# ----------------------------------------------------------------------------- classifiers
def feat_vec(a):
    """a: (n,162,81) uint8 -> dict of feature blocks. All trivial global stats."""
    n = a.shape[0]
    f = a.reshape(n, -1)
    out = {}
    af = f.astype(np.float32)
    mean = af.mean(1); std = af.std(1)
    pct = np.concatenate([np.percentile(af[i:i + 2000], [1, 5, 25, 50, 75, 95, 99], axis=1).T
                          for i in range(0, n, 2000)], 0)
    hist = np.stack([np.bincount((f[i] >> 4), minlength=16) for i in range(n)]).astype(np.float32) / f.shape[1]
    top = a[:, :81].reshape(n, -1).astype(np.float32); bot = a[:, 81:].reshape(n, -1).astype(np.float32)
    out['mean'] = mean[:, None]; out['std'] = std[:, None]; out['pct'] = pct; out['hist16'] = hist
    out['half_means'] = np.stack([top.mean(1), bot.mean(1)], 1)
    out['half_stds'] = np.stack([top.std(1), bot.std(1)], 1)
    return out


FEATSETS = {
    'all(mean,std,pct,hist16,half_means)': ['mean', 'std', 'pct', 'hist16', 'half_means'],
    'mean+std': ['mean', 'std'],
    'half_means_only': ['half_means'],
    'hist16_only': ['hist16'],
}


def build_X(F, names):
    return np.concatenate([F[n] for n in names], 1).astype(np.float32)


def fit_predict(kind, Xtr, ytr, Xte, C, seed=0):
    import torch, torch.nn as nn, torch.nn.functional as Fn
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr = torch.tensor((Xtr - mu) / sd); Xte = torch.tensor((Xte - mu) / sd)
    ytr_t = torch.tensor(ytr, dtype=torch.long)
    d = Xtr.shape[1]
    if kind == 'LR':
        Wt = torch.zeros(d, C, requires_grad=True); bt = torch.zeros(C, requires_grad=True)
        opt = torch.optim.LBFGS([Wt, bt], max_iter=300, line_search_fn='strong_wolfe')

        def clo():
            opt.zero_grad()
            l = Fn.cross_entropy(Xtr @ Wt + bt, ytr_t) + 1e-3 * (Wt ** 2).sum()
            l.backward(); return l
        opt.step(clo)
        with torch.no_grad():
            return torch.softmax(Xte @ Wt + bt, 1).numpy()
    else:  # small MLP as the non-linear learner (no sklearn/lightgbm in venv)
        net = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, C))
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
        n = Xtr.shape[0]
        g = torch.Generator().manual_seed(seed)
        for ep in range(25):
            perm = torch.randperm(n, generator=g)
            for i in range(0, n, 512):
                idx = perm[i:i + 512]
                opt.zero_grad(); Fn.cross_entropy(net(Xtr[idx]), ytr_t[idx]).backward(); opt.step()
        with torch.no_grad():
            return torch.softmax(net(Xte), 1).numpy()


def run_scheme(folds, X, y, C, kind):
    """folds: list of (train_idx, test_idx). Returns pooled-OOF metrics + per-fold acc."""
    P = np.zeros((len(y), C), np.float32); seen = np.zeros(len(y), bool); accs = []
    for tr, te in folds:
        p = fit_predict(kind, X[tr], y[tr], X[te], C)
        P[te] = p; seen[te] = True
        accs.append(float((p.argmax(1) == y[te]).mean()))
    yy, PP = y[seen], P[seen]
    pred = PP.argmax(1)
    res = dict(acc=float((pred == yy).mean()), fold_acc_min=min(accs), fold_acc_max=max(accs), n_eval=int(seen.sum()))
    if C == 2:
        res['auroc'] = auc_bin(yy == 1, PP[:, 1])
        res['balanced_acc'] = float(np.mean([(pred[yy == k] == k).mean() for k in range(2)]))
        res['majority_baseline_acc'] = float(max((yy == 0).mean(), (yy == 1).mean()))
    else:
        res['macro_auroc_ovr'] = macro_auc(yy, PP)
        res['balanced_acc'] = float(np.mean([(pred[yy == k] == k).mean() for k in range(C)]))
        res['chance_acc'] = 1.0 / C
        cm = np.zeros((C, C), int)
        for a_, b_ in zip(yy, pred):
            cm[a_, b_] += 1
        res['confusion_rows_true_cols_pred'] = cm.tolist()
    return res


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('--figdir', default=None)
    ap.add_argument('--out', default='results/oviedo_audit/content.json')
    ap.add_argument('--per_case', type=int, default=20)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    t0 = time.time()
    R = {'sampling': {}, 'q1': {}, 'q2': {}, 'q3': {}, 'q4': {}, 'q5': {}, 'q6': {}}
    rng = np.random.default_rng(0)

    # ---------------- inventory / index structure
    log('listing files')
    inv = list_files(args.root)
    allrecs = [('Train',) + r for r in inv['Train'][0]] + [('Test',) + r for r in inv['Test'][0]]
    R['inventory'] = {'train_files': len(inv['Train'][0]), 'test_files': len(inv['Test'][0]),
                      'unparsed_files': inv['Train'][1] + inv['Test'][1]}
    tc = np.load(os.path.join(args.root, 'Train_Cases.npy'), allow_pickle=False)
    te_c = np.load(os.path.join(args.root, 'Test_Cases.npy'), allow_pickle=False)
    byk = collections.defaultdict(list)
    for sp, c, case, idx, p in allrecs:
        byk[(c, case)].append((idx, p))
    for k in byk:
        byk[k].sort()
    conform = 0; total = 0
    for (c, case), v in byk.items():
        idxs = [i for i, _ in v]
        off = (case - 1) if case <= 50 else ((case - 51) % 50)
        total += 1
        conform += int(idxs == list(range(off * 200 + 1, off * 200 + 201)))
    R['inventory'].update({
        'n_class_case_groups': len(byk),
        'frames_per_group_all_200': all(len(v) == 200 for v in byk.values()),
        'train_cases_match_npy': sorted({k[1] for k in byk if k[1] > 50}) == sorted(tc.tolist()),
        'test_cases_match_npy': sorted({k[1] for k in byk if k[1] <= 50}) == sorted(te_c.tolist()),
        'index_layout_rule': 'index = ((case-1) if case<=50 else (case-51)%50)*200 + k, k=1..200 -> '
                             'index runs 1..10000 and RESTARTS every 50 cases (blocks 1-50 test; 51-100,101-150,151-200,201-250 train)',
        'groups_conforming_to_rule': f'{conform}/{total}',
        'cases_with_all_6_classes': sum(all((c, k) in byk for c in CLASSES) for k in {kk[1] for kk in byk}),
    })
    log(R['inventory'])

    # ---------------- build sample and dense lists
    cases_all = sorted({k[1] for k in byk})
    samp_meta, samp_paths = [], []
    for c in CLASSES:
        for case in cases_all:
            v = byk[(c, case)]
            sel = rng.choice(200, args.per_case, replace=False); sel.sort()
            for s in sel:
                samp_meta.append((CID[c], case, v[s][0], s)); samp_paths.append(v[s][1])
    sm = np.array(samp_meta)
    s_cls, s_case, s_idx, s_pos = sm.T
    s_block = np.array([block_of(c) for c in s_case])
    dense_cases = DENSE_TRAIN + DENSE_TEST
    dense_keys = [(c, case) for c in CLASSES for case in dense_cases]
    dense_paths = [p for k in dense_keys for _, p in byk[k]]
    R['sampling'] = {'sample': f'{args.per_case} random frames per (class,case): {len(samp_paths)} images over {len(cases_all)} cases x 6 classes (seed 0)',
                     'dense': f'all 200 frames of cases {dense_cases} x 6 classes = {len(dense_paths)} images',
                     'blocks': 'block0=51-100, block1=101-150, block2=151-200, block3=201-250 (train); block4=1-50 (test)'}

    log('loading', len(samp_paths), 'sample +', len(dense_paths), 'dense images')
    with Pool(args.workers) as pool:
        S = load_many(samp_paths, pool)
        Dn = load_many(dense_paths, pool)
    Dn = Dn.reshape(len(dense_keys), 200, H, W)
    log('loaded in', round(time.time() - t0), 's')
    dkey = {k: i for i, k in enumerate(dense_keys)}

    # ================================================================= Q1: structure of one image
    log('Q1')
    q1 = {'value_range': {}, 'halves': {}, 'seam': {}, 'temporal': {}, 'index_meaning': {}}
    for ci, c in enumerate(CLASSES):
        arrs = np.concatenate([Dn[dkey[(c, k)]] for k in dense_cases])  # (4000,162,81)
        t = arrs[:, :81].astype(np.float32); b = arrs[:, 81:].astype(np.float32)
        q1['value_range'][c] = dict(min=int(arrs.min()), max=int(arrs.max()), frac_0_or_255=float(((arrs == 0) | (arrs == 255)).mean()),
                                    n_unique=int(len(np.unique(arrs))))
        ct, cb = float(np.median(t)), float(np.median(b))
        tt, bb = t - ct, b - cb
        sub = slice(0, None, 8)
        n = tt.shape[0]
        rho_tb = float(np.mean(corr_rows(t[sub].reshape(-1, 6561), b[sub].reshape(-1, 6561))))
        rho_tb_ud = float(np.mean(corr_rows(t[sub].reshape(-1, 6561), b[sub][:, ::-1].reshape(-1, 6561))))
        rho_tb_lr = float(np.mean(corr_rows(t[sub].reshape(-1, 6561), b[sub][:, :, ::-1].reshape(-1, 6561))))
        env = float(np.mean(corr_rows(np.abs(tt[sub]).reshape(-1, 6561), np.abs(bb[sub]).reshape(-1, 6561))))
        ph = np.arctan2(bb, tt)
        phh = (np.histogram(ph, bins=8, range=(-np.pi, np.pi))[0] / ph.size)
        r2 = tt ** 2 + bb ** 2
        lagc = float(np.mean(corr_rows(t[sub][:, :, :-1].reshape(-1, 81 * 80), t[sub][:, :, 1:].reshape(-1, 81 * 80))))
        lagr = float(np.mean(corr_rows(t[sub][:, :-1].reshape(-1, 80 * 81), t[sub][:, 1:].reshape(-1, 80 * 81))))
        q1['halves'][c] = dict(
            median_top=ct, median_bottom=cb, mean_top=float(t.mean()), mean_bottom=float(b.mean()),
            std_top=float(t.std()), std_bottom=float(b.std()),
            skew_top=skew(t), skew_bottom=skew(b), kurtosis_top=kurt(t), kurtosis_bottom=kurt(b),
            pixelwise_corr_top_vs_bottom=rho_tb, corr_top_vs_flipud_bottom=rho_tb_ud, corr_top_vs_fliplr_bottom=rho_tb_lr,
            envelope_corr_abs_top_vs_abs_bottom=env,
            phase_atan2_8bin_fractions=[round(float(x), 4) for x in phh],
            r2_cv_std_over_mean=float(r2.std() / r2.mean()), r2_note='complex-Gaussian speckle => CV(|z|^2)=1',
            spatial_lag1_corr_horizontal_top=lagc, spatial_lag1_corr_vertical_top=lagr)
        q1['halves'][c]['spatial_lag1_corr_horizontal_of_t2'] = float(np.mean(corr_rows((tt[sub] ** 2)[:, :, :-1].reshape(-1, 81 * 80), (tt[sub] ** 2)[:, :, 1:].reshape(-1, 81 * 80))))
        q1['halves'][c]['spatial_lag1_corr_horizontal_of_r2'] = float(np.mean(corr_rows(r2[sub][:, :, :-1].reshape(-1, 81 * 80), r2[sub][:, :, 1:].reshape(-1, 81 * 80))))
        # seam: pixelwise corr between adjacent rows, across the whole 162-row axis (pooled)
        a = arrs[::8].astype(np.float32)
        rc = []
        for r in range(H - 1):
            x, y_ = a[:, r], a[:, r + 1]
            rc.append(float(np.mean(corr_rows(x, y_))))
        rc = np.array(rc)
        q1['seam'][c] = dict(adjacent_row_corr_seam_80_81=float(rc[80]), median_within_top=float(np.median(rc[:80])),
                             median_within_bottom=float(np.median(rc[81:])), min_within_top=float(rc[:80].min()),
                             rowpair_corr_values_77_to_84=[round(float(x), 3) for x in rc[77:84]])
    q1['interpretation_hypotheses'] = 'see content.md'

    # ---- temporal structure: correlation vs frame gap inside a case; case boundaries
    gaps = [1, 2, 3, 5, 10, 20, 50, 100, 199]
    for c in CLASSES:
        accum = {g: [] for g in gaps}
        within_all = []
        for k in dense_cases:
            Z = half_center_norm(Dn[dkey[(c, k)]])
            G = Z @ Z.T
            for g in gaps:
                accum[g].append(float(np.mean(np.diag(G, g))))
            m = ~np.eye(200, dtype=bool)
            within_all.append(float(G[m].mean()))
        q1['temporal'][c] = dict(corr_by_gap={str(g): float(np.mean(accum[g])) for g in gaps},
                                 mean_all_pairs_within_case=float(np.mean(within_all)))
    # boundary continuity: last 3 frames of case k vs first 3 frames of case k+1
    pairs = [(51, 52), (52, 53), (151, 152), (1, 2), (2, 3)]          # adjacent, same block
    xpairs = [(100, 101), (150, 151), (200, 201)]                       # adjacent numbers, different block
    for c in CLASSES:
        def bcorr(pl):
            v = []
            for a_, b_ in pl:
                A = half_center_norm(Dn[dkey[(c, a_)]][-3:]); B = half_center_norm(Dn[dkey[(c, b_)]][:3])
                v.append(float((A @ B.T).mean()))
            return float(np.mean(v))
        # random non-adjacent same-block pairs as reference
        ref = []
        for a_, b_ in [(51, 53), (52, 75), (75, 100), (101, 126), (126, 150), (151, 175), (175, 200), (201, 225), (225, 250), (1, 25), (25, 50)]:
            A = half_center_norm(Dn[dkey[(c, a_)]][-3:]); B = half_center_norm(Dn[dkey[(c, b_)]][:3])
            ref.append(float((A @ B.T).mean()))
        q1['index_meaning'][c] = dict(end_of_case_k_vs_start_of_k_plus_1_same_block=bcorr(pairs),
                                      end_vs_start_adjacent_numbers_different_block=bcorr(xpairs),
                                      nonadjacent_same_block_reference=float(np.mean(ref)),
                                      gap1_within_case=q1['temporal'][c]['corr_by_gap']['1'],
                                      gap199_within_case=q1['temporal'][c]['corr_by_gap']['199'])
    # ---- frame-position alignment of case-mean content between neighbouring cases (10 windows x 20 frames)
    def wmeans(c, k):
        a = Dn[dkey[(c, k)]].astype(np.float32)
        a[:, :81] -= a[:, :81].mean(axis=(1, 2), keepdims=True); a[:, 81:] -= a[:, 81:].mean(axis=(1, 2), keepdims=True)
        w = a.reshape(10, 20, -1).mean(1)
        w -= w.mean(1, keepdims=True); w /= (np.linalg.norm(w, axis=1, keepdims=True) + 1e-8)
        return w
    adj_pairs = [(51, 52), (52, 53), (60, 61), (61, 62), (151, 152), (1, 2), (2, 3)]
    non_pairs = [(52, 75), (75, 100), (101, 126), (126, 150), (151, 175), (175, 200), (201, 225), (225, 250), (1, 25), (25, 50)]
    q1['window_alignment'] = {}
    for c in CLASSES:
        out = {}
        for name, pl in [('adjacent_cases_same_block', adj_pairs), ('nonadjacent_cases_same_block', non_pairs)]:
            dg, off = [], []
            for a_, b_ in pl:
                Cm = wmeans(c, a_) @ wmeans(c, b_).T
                dg.append(np.mean(np.diag(Cm))); off.append((Cm.sum() - np.trace(Cm)) / 90.0)
            out[name] = dict(aligned_window_corr=float(np.mean(dg)), misaligned_window_corr=float(np.mean(off)))
        lagc = collections.defaultdict(list)
        for k in dense_cases:
            Cm = wmeans(c, k) @ wmeans(c, k).T
            for d_ in range(1, 10):
                lagc[d_].append(np.mean(np.diag(Cm, d_)))
        out['within_case_window_corr_by_window_lag(20 frames each)'] = {str(d_): float(np.mean(v)) for d_, v in lagc.items() if d_ in (1, 2, 4, 9)}
        q1['window_alignment'][c] = out
    R['q1'] = q1

    # ---- static (case-mean) map fraction and map correlations (feeds Q2, Q3, Q6)
    log('static maps')
    maps = np.zeros((len(dense_keys), H * W), np.float32)
    static_frac = {}
    for i, (c, k) in enumerate(dense_keys):
        a = Dn[i].astype(np.float32)
        a[:, :81] -= a[:, :81].mean(axis=(1, 2), keepdims=True); a[:, 81:] -= a[:, 81:].mean(axis=(1, 2), keepdims=True)
        M = a.mean(0)
        noise = a.var(0, ddof=1).mean() / 200.0
        sf = max(0.0, (M.var() - noise)) / a.var()
        static_frac.setdefault(c, []).append(float(sf))
        maps[i] = M.ravel()
    maps_n = maps - maps.mean(1, keepdims=True)
    maps_n /= (np.linalg.norm(maps_n, axis=1, keepdims=True) + 1e-8)
    MG = maps_n @ maps_n.T
    dk_cls = np.array([CID[c] for c, _ in dense_keys]); dk_case = np.array([k for _, k in dense_keys])
    dk_blk = np.array([block_of(k) for k in dk_case])
    ordered = {c: sorted(dense_cases) for c in CLASSES}
    rel = collections.defaultdict(list)
    for i in range(len(dense_keys)):
        for j in range(i + 1, len(dense_keys)):
            sc = dk_cls[i] == dk_cls[j]; same_case = dk_case[i] == dk_case[j]; sb = dk_blk[i] == dk_blk[j]
            adj = abs(dk_case[i] - dk_case[j]) == 1 and sb
            if sc:
                key = 'sameclass_adjacent_case_sameblock' if adj else ('sameclass_nonadjacent_sameblock' if sb else 'sameclass_different_block')
            else:
                key = 'crossclass_same_case' if same_case else ('crossclass_diffcase_sameblock' if sb else 'crossclass_different_block')
            rel[key].append(float(MG[i, j]))
    q6_static = {}
    q1['_case_mean_map_corr_by_relation'] = {k: dict(mean=float(np.mean(v)), n=len(v)) for k, v in rel.items()}
    # per-class version for the same-class relations
    per_class_rel = {}
    for c in CLASSES:
        ci = CID[c]
        d = collections.defaultdict(list)
        for i in range(len(dense_keys)):
            for j in range(i + 1, len(dense_keys)):
                if dk_cls[i] == ci and dk_cls[j] == ci:
                    sb = dk_blk[i] == dk_blk[j]
                    adj = abs(dk_case[i] - dk_case[j]) == 1 and sb
                    d['adjacent_same_block' if adj else ('same_block' if sb else 'different_block')].append(float(MG[i, j]))
        per_class_rel[c] = {k: float(np.mean(v)) for k, v in d.items()}
    q1['_case_mean_map_corr_by_class'] = per_class_rel
    R['q2']['static_variance_fraction_of_frame_variance_per_class'] = {c: float(np.mean(v)) for c, v in static_frac.items()}
    R['q2']['static_fraction_note'] = '(var of 200-frame case-mean image - noise/200)/total frame variance, halves mean-centred; fraction of image variance that is identical across the 200 frames of a case'

    # ---- same-frame-index cross-class correlation (synchronous artefacts?)
    cc = {'same_case_same_frame_index': [], 'same_case_other_frame_index': []}
    for k in dense_cases:
        for c1 in range(6):
            for c2 in range(c1 + 1, 6):
                A = half_center_norm(Dn[dkey[(CLASSES[c1], k)]]); B = half_center_norm(Dn[dkey[(CLASSES[c2], k)]])
                cc['same_case_same_frame_index'].append(float(np.mean(np.sum(A * B, 1))))
                cc['same_case_other_frame_index'].append(float(np.mean(np.sum(A * np.roll(B, 37, axis=0), 1))))
    R['q3']['synchronous_frame_test'] = {k: float(np.mean(v)) for k, v in cc.items()}

    # ================================================================= Q2 / Q3: gram statistics on sample
    log('gram statistics on sample')
    import torch
    torch.set_num_threads(10)
    Xs = torch.tensor(half_center_norm(S))                      # (N,13122), unit norm
    N = Xs.shape[0]
    cl_t = torch.tensor(s_cls); case_t = torch.tensor(s_case); blk_t = torch.tensor(s_block)
    onehot = torch.nn.functional.one_hot(cl_t, 6).float()       # N x 6
    NREL = 6
    SUM = torch.zeros(NREL, 6, 6, dtype=torch.float64); CNT = torch.zeros(NREL, 6, 6, dtype=torch.float64)
    SQ = torch.zeros(NREL, 6, 6, dtype=torch.float64)
    nn_hits = {k: 0 for k in ['any_except_self', 'excl_same_class_case', 'excl_same_case_number_all_classes', 'excl_same_block']}
    nn_hits_threat = dict(nn_hits)
    thr_t = torch.tensor(BIN_Y)[cl_t]
    CH = 1000
    for i0 in range(0, N, CH):
        i1 = min(N, i0 + CH)
        G = Xs[i0:i1] @ Xs.T                                    # (n,N)
        ci = cl_t[i0:i1, None]; ca = case_t[i0:i1, None]; bl = blk_t[i0:i1, None]
        same_c = ci == cl_t[None]; same_case = ca == case_t[None]; same_b = bl == blk_t[None]
        notself = torch.ones_like(G, dtype=torch.bool)
        notself[torch.arange(i1 - i0), torch.arange(i0, i1)] = False
        relm = torch.full(G.shape, -1, dtype=torch.int8)
        relm[same_c & same_case] = 0
        relm[same_c & ~same_case & same_b] = 1
        relm[same_c & ~same_b] = 2
        relm[~same_c & same_case] = 3
        relm[~same_c & ~same_case & same_b] = 4
        relm[~same_c & ~same_b] = 5
        relm[~notself] = -1
        oh_i = onehot[i0:i1].double()
        G64 = G.double()
        for r in range(NREL):
            m = (relm == r).double()
            SUM[r] += oh_i.T @ (G64 * m) @ onehot.double()
            SQ[r] += oh_i.T @ (G64 * G64 * m) @ onehot.double()
            CNT[r] += oh_i.T @ m @ onehot.double()
        # nearest neighbour probes
        pairs_ = {'any_except_self': notself,
                  'excl_same_class_case': notself & ~(same_c & same_case),
                  'excl_same_case_number_all_classes': notself & ~same_case,
                  'excl_same_block': notself & ~same_b}
        for name, mask in pairs_.items():
            Gm = G.masked_fill(~mask, -9.0)
            nn = Gm.argmax(1)
            nn_hits[name] += int((cl_t[nn] == cl_t[i0:i1]).sum())
            nn_hits_threat[name] += int((thr_t[nn] == thr_t[i0:i1]).sum())
    del Xs
    relnames = ['sameclass_samecase', 'sameclass_diffcase_sameblock', 'sameclass_diffblock',
                'crossclass_samecasenumber', 'crossclass_diffcase_sameblock', 'crossclass_diffblock']
    SUMn, CNTn = SUM.numpy(), CNT.numpy()
    q2 = R['q2']; q3 = R['q3']
    q2['pairwise_pixel_corr_sample'] = {}
    for r in (0, 1, 2):
        q2['pairwise_pixel_corr_sample'][relnames[r]] = {
            CLASSES[c]: float(SUMn[r, c, c] / CNTn[r, c, c]) for c in range(6)}
    # std of within-case pair correlations (for context)
    q2['within_case_corr_std'] = {CLASSES[c]: float(np.sqrt(max(0, SQ[0, c, c].item() / CNT[0, c, c].item() - (SUM[0, c, c].item() / CNT[0, c, c].item()) ** 2))) for c in range(6)}
    m_in = 20  # frames per case in the sample
    q2['effective_sample_size_note'] = 'pixel-level design effect deff=1+(m-1)*rho_within (m=200 frames/case in the full data), n_eff=N/deff; computed below from rho_within(sample) per class'
    neff = {}
    for c in range(6):
        rho_w = SUMn[0, c, c] / CNTn[0, c, c]; rho_b = SUMn[1, c, c] / CNTn[1, c, c]
        # intraclass-type ratio: excess within-case correlation over between-case (same block) baseline
        rho_ex = max(rho_w - rho_b, 0.0)
        neff[CLASSES[c]] = dict(rho_within=float(rho_w), rho_between_sameblock=float(rho_b), rho_between_diffblock=float(SUMn[2, c, c] / CNTn[2, c, c]),
                                rho_excess_within=float(rho_ex), deff_m200=float(1 + 199 * rho_ex),
                                n_eff_from_40000_train_imgs=float(40000 / (1 + 199 * rho_ex)))
    q2['effective_sample_size'] = neff
    # cross-class
    cc_means = {}
    for r in (3, 4, 5):
        tot = SUMn[r].sum() - np.trace(SUMn[r]); cnt = CNTn[r].sum() - np.trace(CNTn[r])
        cc_means[relnames[r]] = float(tot / cnt)
    q3['pairwise_pixel_corr_sample_crossclass_offdiag_mean'] = cc_means
    pair_tab = {}
    for r in (3, 4, 5):
        pair_tab[relnames[r]] = {f'{CLASSES[a]}|{CLASSES[b]}': float(SUMn[r, a, b] / CNTn[r, a, b]) for a in range(6) for b in range(a + 1, 6)}
    q3['crossclass_by_pair'] = pair_tab
    q3['same_case_number_minus_diffcase_sameblock'] = cc_means['crossclass_samecasenumber'] - cc_means['crossclass_diffcase_sameblock']
    q3['same_class_same_case_vs_cross_class_same_case'] = dict(sameclass_samecase=float(np.mean([SUMn[0, c, c] / CNTn[0, c, c] for c in range(6)])),
                                                              crossclass_samecasenumber=cc_means['crossclass_samecasenumber'])
    q3['dense_case_mean_map_corr_by_relation'] = q1['_case_mean_map_corr_by_relation']
    q3['note'] = 'rel "samecasenumber" = same case id, different class. If it exceeds diffcase_sameblock, the case id links scene/background across classes; if both exceed diffblock, the block (session) is the linking factor.'
    q2['nn_raw_pixel_1nn_class_acc'] = {k: nn_hits[k] / N for k in nn_hits}
    q2['nn_raw_pixel_1nn_threat_vs_nonthreat_acc'] = {k: nn_hits_threat[k] / N for k in nn_hits_threat}
    q2['nn_note'] = '1-NN on mean-centred, unit-norm raw pixels of the 30k-image sample (chance 6-class 1/6; binary majority 0.667). "excl_same_block" removes all frames from the same 50-case recording block.'

    # ================================================================= Q4: shortcut baselines on trivial features
    log('Q4 features')
    F = feat_vec(S)
    y6 = s_cls.astype(np.int64); y2 = BIN_Y[y6].astype(np.int64)
    is_train = s_case > 50
    tr_idx = np.where(is_train)[0]; te_idx = np.where(~is_train)[0]
    rs = np.random.default_rng(1)
    # folds
    folds = {}
    folds['official_train51-250_to_test1-50'] = [(tr_idx, te_idx)]
    tcases = np.array(sorted(set(s_case[is_train].tolist())))
    perm = rs.permutation(tcases); fold_of = {c: i % 5 for i, c in enumerate(perm)}
    f_cg = np.array([fold_of.get(c, -1) for c in s_case])
    folds['case_grouped_5fold_within_train'] = [(np.where(is_train & (f_cg != f))[0], np.where(is_train & (f_cg == f))[0]) for f in range(5)]
    folds['block_held_out_4fold_within_train'] = [(np.where(is_train & (s_block != b))[0], np.where(is_train & (s_block == b))[0]) for b in range(4)]
    folds['block_held_out_5fold_all_blocks'] = [(np.where(s_block != b)[0], np.where(s_block == b)[0]) for b in range(5)]
    pr = rs.permutation(len(tr_idx)); chunks = np.array_split(tr_idx[pr], 5)
    folds['IMAGE_LEVEL_random_5fold_within_train(leaky)'] = [(np.concatenate([chunks[j] for j in range(5) if j != f]), chunks[f]) for f in range(5)]
    pr2 = rs.permutation(len(y6)); ch2 = np.array_split(pr2, 5)
    folds['IMAGE_LEVEL_random_5fold_all_cases(leaky)'] = [(np.concatenate([ch2[j] for j in range(5) if j != f]), ch2[f]) for f in range(5)]
    q4 = {'n_images': int(len(y6)), 'features': 'mean,std,7 percentiles (1,5,25,50,75,95,99),16-bin hist,top/bottom half means (27 dims)',
          'results': {}}
    runs = [('all(mean,std,pct,hist16,half_means)', 'LR'), ('all(mean,std,pct,hist16,half_means)', 'MLP'),
            ('mean+std', 'LR'), ('half_means_only', 'LR'), ('hist16_only', 'LR')]
    for fs, kind in runs:
        X = build_X(F, FEATSETS[fs])
        for task, y, C in [('6class', y6, 6), ('threat_vs_nonthreat', y2, 2)]:
            for sname, fl in folds.items():
                if kind == 'MLP' and ('all_blocks' in sname or 'all_cases' in sname):
                    pass
                key = f'{fs}|{kind}|{task}|{sname}'
                q4['results'][key] = run_scheme(fl, X, y, C, kind)
        log('  done', fs, kind)
    # extra: half-std features (not requested, extra leak probe) with LR
    X = build_X(F, ['mean', 'std', 'pct', 'hist16', 'half_means', 'half_stds'])
    for task, y, C in [('6class', y6, 6), ('threat_vs_nonthreat', y2, 2)]:
        for sname in ['official_train51-250_to_test1-50', 'block_held_out_5fold_all_blocks', 'IMAGE_LEVEL_random_5fold_within_train(leaky)']:
            q4['results'][f'EXTRA +half_stds|LR|{task}|{sname}'] = run_scheme(folds[sname], X, y, C, 'LR')
    R['q4'] = q4

    # ================================================================= Q5: case id / session drift
    log('Q5')
    q5 = {'per_case_feature_vs_case_id': {}, 'block_eta2': {}, 'block_means': {}}
    fnames = {'mean': F['mean'][:, 0], 'std': F['std'][:, 0], 'mean_top': F['half_means'][:, 0], 'mean_bottom': F['half_means'][:, 1],
              'std_top': F['half_stds'][:, 0], 'std_bottom': F['half_stds'][:, 1], 'p99_minus_p1': F['pct'][:, 6] - F['pct'][:, 0]}
    for fn, v in fnames.items():
        q5['per_case_feature_vs_case_id'][fn] = {}
        q5['block_eta2'][fn] = {}
        q5['block_means'][fn] = {}
        for ci, c in enumerate(CLASSES):
            cs = np.array(sorted(set(s_case[s_cls == ci].tolist())))
            pm = np.array([v[(s_cls == ci) & (s_case == k)].mean() for k in cs])
            trm = cs > 50
            pos_in_block = np.where(cs > 50, (cs - 51) % 50, cs - 1)
            bl = np.array([block_of(k) for k in cs])
            # within-block trend: demean per block then correlate with position in block
            pm_dm = pm - np.array([pm[bl == b].mean() for b in bl])
            gm = pm.mean()
            eta2 = float(sum((bl == b).sum() * (pm[bl == b].mean() - gm) ** 2 for b in range(5)) / ((pm - gm) ** 2).sum())
            q5['per_case_feature_vs_case_id'][fn][c] = dict(
                pearson_train_cases=pearson(cs[trm], pm[trm]), spearman_train_cases=spearman(cs[trm], pm[trm]),
                pearson_all_250=pearson(cs, pm), within_block_trend_pearson=pearson(pos_in_block, pm_dm),
                between_case_sd=float(pm.std()), n_cases=int(len(cs)))
            q5['block_eta2'][fn][c] = eta2
            q5['block_means'][fn][c] = [round(float(pm[bl == b].mean()), 3) for b in range(5)]
    q5['note'] = ('per-case mean of the 20 sampled frames; eta2 = share of between-case variance of the per-case mean explained by the 5 recording blocks '
                  '(random expectation ~ 4/249 = 0.016). NB: n=20 frames/case adds sampling noise to every per-case mean.')
    R['q5'] = q5

    # ================================================================= Q6: body present?
    log('Q6')
    q6 = {}
    yy_, xx_ = np.mgrid[0:81, 0:81]
    rad = np.hypot(yy_ - 40, xx_ - 40)
    for c in CLASSES:
        arrs = np.concatenate([Dn[dkey[(c, k)]] for k in dense_cases]).astype(np.float32)
        t = arrs[:, :81] - np.median(arrs[:, :81]); b = arrs[:, 81:] - np.median(arrs[:, 81:])
        r = np.sqrt(t ** 2 + b ** 2)
        meanR = r.mean(0)                                   # (81,81)
        radial = [float(meanR[(rad >= lo) & (rad < lo + 10)].mean()) for lo in range(0, 50, 10)]
        # low-frequency power share of top half (fraction of power at |f|<=4 cycles/FOV, DC removed) vs white-noise expectation
        Fq = np.abs(np.fft.fftshift(np.fft.fft2(t[::10] - t[::10].mean((1, 2), keepdims=True)), axes=(1, 2))) ** 2
        fr = np.hypot(yy_ - 40, xx_ - 40)
        low = float(Fq[:, fr <= 4].sum() / Fq.sum()); white = float((fr <= 4).mean())
        # fraction of total pixel variance which is spatially smooth: lag-1 corr already in Q1
        q6[c] = dict(mean_amplitude_r=float(r.mean()), radial_profile_of_mean_amplitude_r_10px_rings=[round(x, 2) for x in radial],
                     center_over_edge_amplitude=float(meanR[30:51, 30:51].mean() / (np.concatenate([meanR[:10].ravel(), meanR[-10:].ravel()]).mean())),
                     low_freq_power_share_f_le_4=low, white_noise_expected_share=white,
                     static_fraction=R['q2']['static_variance_fraction_of_frame_variance_per_class'][c],
                     r2_cv=q1['halves'][c]['r2_cv_std_over_mean'], kurtosis_top=q1['halves'][c]['kurtosis_top'])
    R['q6'] = q6

    # ---------------- figures (scratchpad only)
    if args.figdir:
        os.makedirs(args.figdir, exist_ok=True)

        def to_img(a, lo=None, hi=None):
            a = a.astype(np.float32)
            lo = a.min() if lo is None else lo; hi = a.max() if hi is None else hi
            return np.clip((a - lo) / (hi - lo + 1e-8) * 255, 0, 255).astype(np.uint8)
        rows = []
        for c in CLASSES:
            fr_ = [to_img(Dn[dkey[(c, 100)]][i], 0, 255) for i in (0, 1, 2, 100, 199)]
            rows.append(np.concatenate([np.pad(f, ((0, 0), (0, 4)), constant_values=255) for f in fr_], 1))
        Image.fromarray(np.concatenate(rows, 0)).resize((rows[0].shape[1] * 2, sum(r.shape[0] for r in rows) * 2), Image.NEAREST).save(os.path.join(args.figdir, 'frames_case100_by_class.png'))
        rows = []
        for c in CLASSES:
            row = []
            for k in (100, 101, 175, 50):
                M = maps[dkey[(c, k)]].reshape(H, W)
                row.append(np.pad(to_img(M, -12, 12), ((0, 0), (0, 4)), constant_values=255))
            rows.append(np.concatenate(row, 1))
        Image.fromarray(np.concatenate(rows, 0)).resize((rows[0].shape[1] * 2, sum(r.shape[0] for r in rows) * 2), Image.NEAREST).save(os.path.join(args.figdir, 'casemean_maps_cases100_101_175_50.png'))
        log('figures written to', args.figdir)

    for k in list(R['q1'].keys()):
        pass
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    def conv(o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, np.ndarray): return o.tolist()
        raise TypeError(type(o))
    with open(args.out, 'w') as f:
        json.dump(R, f, indent=1, default=conv)
    log('wrote', args.out, 'total', round(time.time() - t0), 's')


if __name__ == '__main__':
    main()
