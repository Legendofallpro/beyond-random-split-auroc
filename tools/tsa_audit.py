#!/usr/bin/env python3
"""Read-only audit of the DHS/TSA Passenger Screening Algorithm Challenge MMW data.

Usage (from the project root):
    .venv/bin/python -I tools/tsa_audit.py --data data/tsa_hdait --out results/tsa_audit \
        [--cache /path/to/features_cache.npz] [--stage extract|analyze|all]

Stages
  extract  one streaming pass over stage1_aps.tar.gz (never extracts to disk): header bytes,
           tar-member metadata, hashes of decoded arrays and COMPACT 1-D silhouette / intensity
           profiles per angle.  No image, thumbnail or per-pixel array is ever written.
  analyze  header decoding, volunteer grouping, label structure, leakage, sample formats ->
           summary.json, AUDIT.md, person_groups.csv

Privacy: only 1-D row profiles (silhouette widths / edges / mean log-intensity per image row)
and scalar statistics are cached.  Needs numpy only.
"""
import argparse
import csv
import hashlib
import json
import os
import struct
import sys
import tarfile
import time
from collections import Counter, OrderedDict, defaultdict

import numpy as np

NA, NY, NX = 16, 660, 512          # angles, vertical, horizontal (AYX order)
HDR = 512
DATA_BYTES = NA * NY * NX * 2
BLK = 4                              # block size for the coarse (4x4-mean) image
NR, NC = NY // BLK, NX // BLK        # 165 x 128 coarse image

# ----------------------------------------------------------------------------------------
# Header layout (little-endian), reconstructed and verified against the 512-byte total and
# against known values (512/660/16 points, 25000 MHz centre, 3e8 m/s, 30 GHz bandwidth ...)
# ----------------------------------------------------------------------------------------
HEADER_FIELDS = [
    ('filename', '20s'), ('parent_filename', '20s'), ('comments1', '80s'), ('comments2', '80s'),
    ('energy_type', 'h'), ('config_type', 'h'), ('file_type', 'h'), ('trans_type', 'h'),
    ('scan_type', 'h'), ('data_type', 'h'),
    ('date_modified', '16s'),          # 16 ASCII chars (blank in these files)
    ('frequency', 'f'), ('mat_velocity', 'f'), ('num_pts', 'i'),
    ('num_polarization_channels', 'h'), ('spare00', 'h'),
    ('adc_min_voltage', 'f'), ('adc_max_voltage', 'f'), ('band_width', 'f'),
    ('spare01', '5h'), ('polarization_type', '4h'),
    ('record_header_size', 'h'), ('word_type', 'h'), ('word_precision', 'h'),
    ('min_data_value', 'f'), ('max_data_value', 'f'), ('avg_data_value', 'f'),
    ('data_scale_factor', 'f'),
    ('data_units', 'h'), ('surf_removal', 'H'), ('edge_weighting', 'H'),
    ('x_units', 'H'), ('y_units', 'H'), ('z_units', 'H'), ('t_units', 'H'), ('spare02', 'h'),
    ('x_return_speed', 'f'), ('y_return_speed', 'f'), ('z_return_speed', 'f'),
    ('scan_orientation', 'h'), ('scan_direction', 'h'), ('data_storage_order', 'h'),
    ('scanner_type', 'h'),
    ('x_inc', 'f'), ('y_inc', 'f'), ('z_inc', 'f'), ('t_inc', 'f'),
    ('num_x_pts', 'i'), ('num_y_pts', 'i'), ('num_z_pts', 'i'), ('num_t_pts', 'i'),
    ('x_speed', 'f'), ('y_speed', 'f'), ('z_speed', 'f'),
    ('x_acc', 'f'), ('y_acc', 'f'), ('z_acc', 'f'),
    ('x_motor_res', 'f'), ('y_motor_res', 'f'), ('z_motor_res', 'f'),
    ('x_encoder_res', 'f'), ('y_encoder_res', 'f'), ('z_encoder_res', 'f'),
    ('date_processed', '8s'), ('time_processed', '8s'),
    ('depth_recon', 'f'), ('x_max_travel', 'f'), ('y_max_travel', 'f'),
    ('elevation_offset_angle', 'f'), ('roll_offset_angle', 'f'), ('z_max_travel', 'f'),
    ('azimuth_offset_angle', 'f'),
    ('adc_type', 'h'), ('spare06', 'h'), ('scanner_radius', 'f'),
    ('x_offset', 'f'), ('y_offset', 'f'), ('z_offset', 'f'), ('t_delay', 'f'),
    ('range_gate_start', 'f'), ('range_gate_end', 'f'), ('ahis_software_version', 'f'),
    ('spare_end', '5f'),
]


def header_layout():
    off, out = 0, []
    for name, fmt in HEADER_FIELDS:
        sz = struct.calcsize('<' + fmt)
        out.append((name, fmt, off, sz))
        off += sz
    return out, off


LAYOUT, LAYOUT_BYTES = header_layout()
assert LAYOUT_BYTES == HDR, LAYOUT_BYTES


def parse_header(b):
    d = OrderedDict()
    for name, fmt, off, sz in LAYOUT:
        v = struct.unpack_from('<' + fmt, b, off)
        if fmt.endswith('s'):
            d[name] = v[0].decode('latin1')
        else:
            d[name] = [x for x in v] if len(v) > 1 else v[0]
    return d


def field_of_offset(o):
    for name, fmt, off, sz in LAYOUT:
        if off <= o < off + sz:
            return name
    return '?'


# ----------------------------------------------------------------------------------------
# Extraction pass
# ----------------------------------------------------------------------------------------
def otsu(v, nb=128):
    h, e = np.histogram(v, bins=nb)
    p = h / h.sum()
    w = np.cumsum(p)
    mu = np.cumsum(p * (e[:-1] + e[1:]) / 2)
    mt = mu[-1]
    sb = (mt * w - mu) ** 2 / (w * (1 - w) + 1e-12)
    k = int(np.argmax(sb))
    return (e[k] + e[k + 1]) / 2


THR_MULT = (0.6, 1.0, 1.5)       # multipliers on the per-angle Otsu threshold (stability test)
PCTS = (1, 5, 25, 50, 75, 95, 99)


def scan_features(a):
    """a: uint16 array (16,660,512). Returns dict of compact 1-D / scalar features."""
    cnt = np.zeros((3, NA, NR), np.int16)
    left = np.full((NA, NR), -1, np.int16)
    right = np.full((NA, NR), -1, np.int16)
    rowlog = np.zeros((NA, NR), np.float16)
    thr = np.zeros(NA, np.float32)
    bg = np.zeros(NA, np.float32)
    pct = np.zeros((NA, len(PCTS)), np.float32)
    mfrac = np.zeros(NA, np.float32)
    inmask = np.zeros((NA, 3), np.float32)    # mean log-intensity inside mask, p25, p75
    colj = np.arange(NC)
    for k in range(NA):
        x = a[k].astype(np.float32)
        bm = x.reshape(NR, BLK, NC, BLK).mean((1, 3))
        lg = np.log(bm + 1.0)
        t = otsu(lg.ravel())
        thr[k] = np.exp(t)
        mk = lg > t
        for j, mlt in enumerate(THR_MULT):
            cnt[j, k] = (lg > (t + np.log(mlt))).sum(1)
        has = mk.any(1)
        first = np.argmax(mk, 1)
        last = NC - 1 - np.argmax(mk[:, ::-1], 1)
        left[k] = np.where(has, first, -1)
        right[k] = np.where(has, last, -1)
        rowlog[k] = lg.mean(1)
        bg[k] = np.exp(np.median(lg[~mk])) if (~mk).any() else 0
        mfrac[k] = mk.mean()
        pct[k] = np.percentile(bm, PCTS)
        if mk.any():
            vv = lg[mk]
            inmask[k] = (vv.mean(), np.percentile(vv, 25), np.percentile(vv, 75))
    return dict(cnt=cnt, left=left, right=right, rowlog=rowlog, thr=thr, bg=bg, pct=pct,
                mfrac=mfrac, inmask=inmask)


def run_extract(data_dir, cache_path):
    path = os.path.join(data_dir, 'stage1_aps.tar.gz')
    ids, mt, uid, hdrs, sha, asha, st = [], [], [], [], [], [], []
    feats = defaultdict(list)
    t0 = time.time()
    with tarfile.open(path, 'r|*') as t:
        for m in t:
            if not m.isfile():
                continue
            b = t.extractfile(m).read()
            nm = os.path.basename(m.name)
            if not nm.endswith('.aps'):
                continue
            ids.append(nm[:-4])
            mt.append(m.mtime)
            uid.append((m.uid, m.gid, m.mode, m.size))
            hdrs.append(np.frombuffer(b[:HDR], np.uint8).copy())
            if len(b) != HDR + DATA_BYTES:
                raise RuntimeError('unexpected size %s %d' % (nm, len(b)))
            body = memoryview(b)[HDR:]
            sha.append(hashlib.sha1(body).hexdigest())
            a = np.frombuffer(b, '<u2', offset=HDR).reshape(NA, NY, NX)
            asha.append([hashlib.sha1(a[k].tobytes()).hexdigest()[:16] for k in range(NA)])
            st.append([a.min(), a.max(), a.mean(dtype=np.float64), (a == 0).mean()])
            f = scan_features(a)
            for k, v in f.items():
                feats[k].append(v)
            if len(ids) % 100 == 0:
                print('extract %d scans, %.0fs' % (len(ids), time.time() - t0), file=sys.stderr)
    out = dict(ids=np.array(ids), mtime=np.array(mt, np.int64), tarmeta=np.array(uid, np.int64),
               hdr=np.stack(hdrs), sha=np.array(sha), asha=np.array(asha),
               stats=np.array(st, np.float64))
    for k, v in feats.items():
        out[k] = np.stack(v)
    np.savez_compressed(cache_path, **out)
    print('extract done: %d scans in %.0fs -> %s' % (len(ids), time.time() - t0, cache_path),
          file=sys.stderr)




# ----------------------------------------------------------------------------------------
# Generic helpers (numpy only)
# ----------------------------------------------------------------------------------------
def smooth(x, k=3):
    p = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(k // 2, k // 2)], mode='edge')
    return sum(p[..., i:i + x.shape[-1]] for i in range(k)) / k


def pdist(X):
    X = X.astype(np.float64)
    g = X @ X.T
    s = (X ** 2).sum(1)
    d = s[:, None] + s[None] - 2 * g
    np.fill_diagonal(d, 0)
    return np.sqrt(np.maximum(d, 0))


def med_pair(D):
    return float(np.median(D[np.triu_indices(len(D), 1)]))


def avg_linkage(D):
    """Average-linkage agglomerative clustering on a dense distance matrix.
    Returns merge list [(id_a, id_b, height, size)] with scipy-like numbering."""
    n = len(D)
    D = D.astype(np.float64).copy()
    np.fill_diagonal(D, np.inf)
    size = np.ones(n)
    active = np.ones(n, bool)
    ids = np.arange(n)
    nxt = n
    Z = []
    rowmin = D.min(1)
    rowarg = D.argmin(1)
    for _ in range(n - 1):
        i = int(np.argmin(rowmin))
        j = int(rowarg[i])
        h = D[i, j]
        if i > j:
            i, j = j, i
        Z.append((ids[i], ids[j], h, size[i] + size[j]))
        new = (D[i] * size[i] + D[j] * size[j]) / (size[i] + size[j])
        D[i, :] = new
        D[:, i] = new
        D[i, i] = np.inf
        D[j, :] = np.inf
        D[:, j] = np.inf
        active[j] = False
        size[i] += size[j]
        ids[i] = nxt
        nxt += 1
        rowmin[j] = np.inf
        rowmin[i] = D[i].min()
        rowarg[i] = D[i].argmin()
        need = np.where(active & ((rowarg == i) | (rowarg == j)))[0]
        for r in need:
            if r != i:
                rowmin[r] = D[r].min()
                rowarg[r] = D[r].argmin()
        better = active & (D[:, i] < rowmin)
        better[i] = False
        rowmin[better] = D[better, i]
        rowarg[better] = i
    return np.array(Z)


def cut_tree(Z, n, K=None, h=None):
    parent = list(range(2 * n - 1))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    ncl = n
    for t, (a, b, hh, s) in enumerate(Z):
        if (K is not None and ncl <= K) or (h is not None and hh > h):
            break
        parent[int(a)] = n + t
        parent[int(b)] = n + t
        ncl -= 1
    roots = np.array([find(i) for i in range(n)])
    return np.unique(roots, return_inverse=True)[1]


def ari(a, b):
    a = np.unique(a, return_inverse=True)[1]
    b = np.unique(b, return_inverse=True)[1]
    n = len(a)
    c = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(c, (a, b), 1)
    comb = lambda x: x * (x - 1) / 2
    sc, sa, sb = comb(c).sum(), comb(c.sum(1)).sum(), comb(c.sum(0)).sum()
    e = sa * sb / comb(n)
    m = (sa + sb) / 2
    return float((sc - e) / (m - e)) if m != e else 1.0


def rankdata(x):
    u, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    cs = np.cumsum(cnt)
    avg = cs - (cnt - 1) / 2.0
    return avg[inv]


def silhouette(D, lab):
    n = len(lab)
    K = lab.max() + 1
    M = np.zeros((n, K))
    sz = np.bincount(lab, minlength=K).astype(float)
    for k in range(K):
        M[:, k] = D[:, lab == k].sum(1)
    own = M[np.arange(n), lab]
    a = np.where(sz[lab] > 1, own / np.maximum(sz[lab] - 1, 1), 0.0)
    Mo = M / sz[None]
    Mo[np.arange(n), lab] = np.inf
    b = Mo.min(1)
    s = (b - a) / np.maximum(np.maximum(a, b), 1e-12)
    s[sz[lab] == 1] = 0.0
    return s


def f4(x):
    return None if x is None else float(np.round(x, 4))


# ----------------------------------------------------------------------------------------
# Task 1: header analysis
# ----------------------------------------------------------------------------------------
def analyze_headers(Z):
    ids = Z['ids']
    H = Z['hdr']
    mt = Z['mtime']
    var_off = np.where((H != H[0]).any(0))[0]
    varying = OrderedDict()
    for o in var_off:
        varying.setdefault(field_of_offset(int(o)), []).append(int(o))
    P = [parse_header(bytes(h)) for h in H]
    const = OrderedDict()
    for name, fmt, off, sz in LAYOUT:
        if name in varying:
            continue
        v = P[0][name]
        if isinstance(v, str):
            v = v.replace('\x00', '\\0')
            v = v if v.strip() else '<blank>'
        const[name] = v
    sf = np.array([p['data_scale_factor'] for p in P])
    avg = np.array([p['avg_data_value'] for p in P])
    mx = np.array([p['max_data_value'] for p in P])
    S = Z['stats']
    out = dict(
        n_scans=int(len(ids)), n_unique_ids=int(len(set(ids))),
        unique_header_blobs=int(len(set(map(bytes, H)))),
        varying_fields={k: dict(byte_offsets=v) for k, v in varying.items()},
        constant_fields=const,
        data_scale_factor=dict(min=float(sf.min()), max=float(sf.max()), median=float(np.median(sf)),
                               cv=float(sf.std() / sf.mean())),
        avg_data_value=dict(min=float(avg.min()), max=float(avg.max())),
        max_data_value_values=dict(Counter([float(np.round(x, 3)) for x in mx]).most_common(5)
                                   and {str(k): v for k, v in Counter([float(np.round(x, 3)) for x in mx]).most_common(5)}),
        header_avg_over_actual_mean=dict(min=float((avg / S[:, 2]).min()), max=float((avg / S[:, 2]).max()),
                                         corr=float(np.corrcoef(avg, S[:, 2])[0, 1])),
        actual_raw_max=dict(min=float(S[:, 1].min()), max=float(S[:, 1].max())),
        scale_times_65535=dict(min=float((sf * 65535).min()), max=float((sf * 65535).max())),
        zero_fraction=dict(median=float(np.median(S[:, 3])), n_scans_above_1col=int((S[:, 3] > 1.5 / 512).sum()),
                           max=float(S[:, 3].max()), expected_one_zero_column=1 / 512),
        tar=dict(mtime_min=int(mt.min()), mtime_max=int(mt.max()),
                 mtime_span_hours=float((mt.max() - mt.min()) / 3600),
                 mtime_distinct=int(len(set(mt.tolist()))),
                 mtime_multiplicity=dict(Counter(Counter(mt.tolist()).values())),
                 uid_gid_mode_size=[list(map(int, k)) for k in set(map(tuple, Z['tarmeta']))]),
    )
    # is tar order / mtime / id informative about image-derived nuisance variables?
    bg = np.log(Z['bg'].mean(1))
    thr = np.log(Z['thr'].mean(1))
    mf = Z['mfrac'].mean(1)
    tarpos = np.arange(len(mt))

    def ac(x, order, lag=1):
        x = np.asarray(x, float)[order]
        x = (x - x.mean()) / x.std()
        return float((x[:-lag] * x[lag:]).mean())
    o_t = np.argsort(mt, kind='stable')
    o_id = np.argsort(ids)
    out['order_autocorr_lag1'] = {
        nm: dict(by_mtime=f4(ac(x, o_t)), by_tar_order=f4(ac(x, tarpos)), by_id=f4(ac(x, o_id)))
        for nm, x in [('log_scale_factor', np.log(sf)), ('log_avg', np.log(avg)), ('log_bg', bg),
                      ('log_thr', thr), ('mask_frac', mf)]}
    out['order_autocorr_null_sd'] = f4(1 / np.sqrt(len(mt)))
    out['corr_mtime_vs_id_rank'] = f4(np.corrcoef(mt, np.argsort(o_id))[0, 1])
    d = np.diff(mt[o_t])
    out['tar']['mtime_sorted_gap_pctl_s'] = {str(q): float(np.percentile(d, q)) for q in (10, 50, 90, 99)}
    out['tar']['tar_order_monotone_in_mtime_frac'] = f4((np.diff(mt) > 0).mean())
    return out, P


# ----------------------------------------------------------------------------------------
# Task 2: volunteer grouping
# ----------------------------------------------------------------------------------------
def build_families(Z, rows):
    RL = Z['rowlog'].astype(np.float32)
    cnt = Z['cnt'].astype(np.float32)
    L = Z['left'].astype(np.float32)
    R = Z['right'].astype(np.float32)
    x = smooth(RL)[:, :, :rows]
    c = smooth(cnt[:, 1])[:, :, :rows]
    e = smooth(np.where(L >= 0, R - L + 1, 0))[:, :, :rows]
    return {'rowlog': x - x.mean(2, keepdims=True),
            'count': c / (c.mean(2, keepdims=True) + 1e-6),
            'extent': e / (e.mean(2, keepdims=True) + 1e-6)}


def embed(X, k=30, white=0.5):
    N = len(X)
    Y = X.reshape(N, -1).astype(np.float64)
    Y = Y - Y.mean(0)
    Y = Y / (Y.std() + 1e-9)
    U, S, Vt = np.linalg.svd(Y, full_matrices=False)
    k = min(k, len(S))
    return U[:, :k] * S[:k] ** (1 - white)


def ndist(Y):
    d = pdist(Y)
    return d / med_pair(d)


KGRID = (10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 100, 130, 160, 200)


def volunteer_grouping(Z, log=print):
    N = len(Z['ids'])
    rng = np.random.default_rng(0)
    splits = []
    for _ in range(4):
        p = rng.permutation(16)
        splits.append((sorted(p[:8].tolist()), sorted(p[8:].tolist())))
    splits.append(([0, 1, 2, 3, 8, 9, 10, 11], [4, 5, 6, 7, 12, 13, 14, 15]))   # front/back vs side-ish
    row_opts = (100, 130, 165)
    fams_by_rows = {r: build_families(Z, r) for r in row_opts}
    score = defaultdict(list)       # (view-type, family, rows) -> list over splits of arrays over K
    coassoc = np.zeros((N, N), np.float32)
    n_part = 0
    t0 = time.time()
    K_for_coassoc = None
    stash = []                       # keep partitions for later co-association at K*
    for r in row_opts:
        for fam, X in fams_by_rows[r].items():
            # angle-split views
            for si, (a, b) in enumerate(splits):
                Za = avg_linkage(ndist(embed(X[:, a])))
                Zb = avg_linkage(ndist(embed(X[:, b])))
                score[('angle_split', fam, r)].append([ari(cut_tree(Za, N, K=K), cut_tree(Zb, N, K=K)) for K in KGRID])
                if r == 130:
                    stash.append(Za)
                    stash.append(Zb)
            # row-split views (lower vs upper body)
            h = r // 2
            Za = avg_linkage(ndist(embed(X[:, :, :h])))
            Zb = avg_linkage(ndist(embed(X[:, :, h:])))
            score[('row_split', fam, r)].append([ari(cut_tree(Za, N, K=K), cut_tree(Zb, N, K=K)) for K in KGRID])
            log('  views done rows<%d %s (%.0fs)' % (r, fam, time.time() - t0))
    curves = {'|'.join(map(str, k)): np.mean(v, 0) for k, v in score.items()}
    ang = np.mean([np.mean(v, 0) for k, v in score.items() if k[0] == 'angle_split'], 0)
    rowc = np.mean([np.mean(v, 0) for k, v in score.items() if k[0] == 'row_split'], 0)
    both = (ang + rowc) / 2
    kbest = int(KGRID[int(np.argmax(both))])
    plateau = [int(k) for k, s in zip(KGRID, both) if s >= both.max() - 0.02]
    per_variant_best = {k: int(KGRID[int(np.argmax(v))]) for k, v in curves.items()}
    # --- final distance: mean of normalised distances over families x row ranges (100,130)
    Dparts, Eparts = [], []
    for r in (100, 130):
        for fam, X in fams_by_rows[r].items():
            E = embed(X)
            d = pdist(E)
            m = med_pair(d)
            Dparts.append(d / m)
            Eparts.append(E / m)
    D = np.mean(Dparts, 0)
    E = np.hstack(Eparts)
    Zf = avg_linkage(D)
    lab = cut_tree(Zf, N, K=kbest)
    # relabel by descending size
    order = np.argsort(-np.bincount(lab))
    remap = np.empty(len(order), int)
    remap[order] = np.arange(len(order))
    lab = remap[lab]
    K_fine = int(round(2.5 * kbest))
    lab_fine = cut_tree(Zf, N, K=K_fine)
    # co-association from half-view partitions at kbest
    for Zp in stash:
        l = cut_tree(Zp, N, K=kbest)
        coassoc += (l[:, None] == l[None]).astype(np.float32)
        n_part += 1
    coassoc /= n_part
    conf = np.zeros(N)
    for g in range(lab.max() + 1):
        m = np.where(lab == g)[0]
        if len(m) > 1:
            sub = coassoc[np.ix_(m, m)]
            conf[m] = (sub.sum(1) - 1) / (len(m) - 1)
        else:
            conf[m] = 0.0
    cen = np.stack([E[lab == g].mean(0) for g in range(lab.max() + 1)])
    dcent = np.sqrt(((E - cen[lab]) ** 2).sum(1))
    sil = silhouette(D, lab)
    # stability of the final partition against single-view / single-family partitions
    stab = {}
    for (r, fam), d in zip([(r, f) for r in (100, 130) for f in fams_by_rows[r]], Dparts):
        stab['%s_rows%d' % (fam, r)] = f4(ari(lab, cut_tree(avg_linkage(d), N, K=kbest)))
    # robustness to the cut level
    stab_K = {str(K): f4(ari(lab, cut_tree(Zf, N, K=K))) for K in (kbest - 10, kbest - 5, kbest + 5, kbest + 10, kbest + 20)
              if K > 1}
    # random 12-of-16 angle subsets
    rr = np.random.default_rng(1)
    sub_ari = []
    for _ in range(6):
        keep = np.sort(rr.permutation(16)[:12])
        ds = [ndist(embed(fams_by_rows[130][f][:, keep])) for f in ('rowlog', 'count', 'extent')]
        sub_ari.append(ari(lab, cut_tree(avg_linkage(np.mean(ds, 0)), N, K=kbest)))
    # pair distance distribution (normalised by median pair distance)
    iu = np.triu_indices(N, 1)
    dp = D[iu] / med_pair(D)
    hist, edges = np.histogram(dp, bins=np.arange(0, 1.62, 0.025))
    hs = smooth(hist.astype(float), 3)
    # first mode and following valley
    m1 = int(np.argmax(hs[:int(0.6 / 0.025)]))
    seg = hs[m1:int(0.9 / 0.025)]
    valley = m1 + int(np.argmin(seg))
    below = int(hist[:valley].sum())
    sizes = np.bincount(lab)
    within_pairs = int((sizes * (sizes - 1) // 2).sum())
    Dm = D.copy()
    np.fill_diagonal(Dm, np.inf)
    nn = Dm.min(1)
    nn_n = nn / np.median(nn)
    nnh, _ = np.histogram(np.log2(nn / med_pair(D)), bins=14)
    # within-group vs between-group distance
    same = lab[:, None] == lab[None]
    np.fill_diagonal(same, False)
    out = dict(
        K_best=kbest, K_plateau_within_0p02_of_max=plateau, K_fine=K_fine,
        cross_view_ari_curve=dict(K=list(KGRID), angle_split=[f4(x) for x in ang], row_split=[f4(x) for x in rowc],
                                  mean=[f4(x) for x in both]),
        per_variant_best_K=per_variant_best,
        per_variant_ari_at_K={k: {str(K): f4(v[i]) for i, K in enumerate(KGRID) if K in (25, 35, 45, 60, 100)}
                              for k, v in curves.items()},
        final_group_sizes=sorted(sizes.tolist(), reverse=True),
        n_groups_lt5=int((sizes < 5).sum()), n_scans_in_groups_lt5=int(sizes[sizes < 5].sum()),
        stability_ari_final_vs_single=stab, stability_ari_final_vs_other_K=stab_K,
        stability_ari_final_vs_12of16_angles=dict(mean=f4(np.mean(sub_ari)), min=f4(np.min(sub_ari)), n=len(sub_ari)),
        coassoc_confidence=dict(mean=f4(conf.mean()), pctl={str(q): f4(np.percentile(conf, q)) for q in (5, 10, 25, 50, 75)},
                                n_scans_below_0p5=int((conf < 0.5).sum()), n_half_view_partitions=n_part),
        silhouette=dict(mean=f4(sil.mean()), median=f4(np.median(sil)), frac_negative=f4((sil < 0).mean())),
        pair_distance_hist=dict(bin_lo=[f4(x) for x in edges[:-1]], counts=hist.tolist(),
                                first_mode=f4(edges[m1] + 0.0125), valley=f4(edges[valley] + 0.0125),
                                pairs_below_valley=below, total_pairs=int(len(dp)),
                                within_group_pairs_final=within_pairs),
        nn_distance=dict(median_over_median_pair=f4(np.median(nn) / med_pair(D)),
                         log2_hist=nnh.tolist(), pctl_ratio_to_median_nn={str(q): f4(np.percentile(nn_n, q)) for q in (1, 5, 50, 95, 99)},
                         note='NN-distance distribution is unimodal; the group signal is the low-distance mode of ALL pair distances'),
        within_vs_between_distance=dict(within_mean=f4(D[same].mean()), between_mean=f4(D[~same & ~np.eye(N, dtype=bool)].mean()),
                                        median_pair=f4(med_pair(D))),
        descriptor=dict(
            families=['rowlog: row-wise mean log-intensity (per angle, level-centred)',
                      'count: row-wise count of above-threshold 4x4 blocks (per angle, mean-normalised)',
                      'extent: row-wise left-to-right extent of above-threshold blocks (per angle, mean-normalised)'],
            n_angles=16, rows='coarse rows 0-99 and 0-129 of 165 (4 px blocks)', embedding='PCA 30 comps, scaled by sqrt(singular values)',
            distance='mean over 6 (3 families x 2 row ranges) of median-normalised Euclidean distances',
            clustering='average-linkage agglomerative, cut at K where mean cross-view ARI peaks'),
    )
    return out, lab, lab_fine, dcent, conf, sil, D, coassoc, Zf


def extra_grouping_checks(Z, lab, Zf, K):
    N = len(lab)
    fams = build_families(Z, 130)
    names = list(fams)
    parts = {f: cut_tree(avg_linkage(ndist(embed(fams[f]))), N, K=K) for f in names}
    fam_pairs = {'%s~%s' % (a, b): f4(ari(parts[a], parts[b])) for i, a in enumerate(names) for b in names[i + 1:]}
    lu = {}
    for f in names:
        X = fams[f]
        la = cut_tree(avg_linkage(ndist(embed(X[:, :, :65]))), N, K=K)
        lb = cut_tree(avg_linkage(ndist(embed(X[:, :, 65:]))), N, K=K)
        lu[f] = f4(ari(la, lb))
    out = dict(family_pair_ari_at_K_best=fam_pairs, lower_vs_upper_body_ari_at_K_best=lu)
    for lo in (25, 60):
        Ds = [ndist(embed(X[:, :, lo:])) for X in fams.values()]
        out['ari_final_vs_partition_without_bottom%d_rows' % lo] = f4(ari(lab, cut_tree(avg_linkage(np.mean(Ds, 0)), N, K=K)))
    # silhouette top row (highest coarse row with >=3 above-threshold blocks), mean over angles 0,4,8,12
    c1 = Z['cnt'][:, 1].astype(np.float32)
    tops = np.column_stack([[np.where(c1[n, a] >= 3)[0].max() if (c1[n, a] >= 3).any() else 0 for n in range(N)] for a in (0, 4, 8, 12)]).mean(1)

    def adj_r2(v):
        v = v - v.mean()
        tot = (v ** 2).sum()
        wss = sum(((v[lab == k] - v[lab == k].mean()) ** 2).sum() for k in range(lab.max() + 1))
        Kc = lab.max() + 1
        return 1 - (wss / tot) * (N - 1) / (N - Kc)
    out['silhouette_top_row_adj_r2'] = f4(adj_r2(tops))
    out['top_row_overall_sd'] = f4(tops.std())
    out['top_row_within_group_sd_median'] = f4(np.median([tops[lab == k].std() for k in range(lab.max() + 1) if (lab == k).sum() > 5]))
    out['mtime_adj_r2'] = f4(adj_r2(Z['mtime'].astype(float)))
    return out


# ----------------------------------------------------------------------------------------
# Tasks 3-4: labels and leakage
# ----------------------------------------------------------------------------------------
ADJ = [(1, 2), (1, 5), (1, 6), (1, 17), (3, 4), (3, 5), (3, 7), (3, 17), (2, 6), (4, 7), (5, 6), (5, 7), (5, 17),
       (6, 7), (6, 8), (6, 9), (7, 9), (7, 10), (8, 9), (9, 10), (8, 11), (9, 11), (9, 12), (10, 12), (11, 12),
       (11, 13), (12, 14), (13, 14), (13, 15), (14, 16), (15, 16), (6, 17), (7, 17)]


def load_labels(path):
    d = {}
    for r in csv.DictReader(open(path)):
        s, z = r['Id'].split('_Zone')
        d.setdefault(s, np.full(17, -1, int))[int(z) - 1] = int(r['Probability'])
    return d


def analyze_labels(data_dir, ids, lab, Z, P, log=print):
    L = load_labels(os.path.join(data_dir, 'stage1_labels.csv'))
    Sol = load_labels(os.path.join(data_dir, 'stage1_solution.csv'))
    usage = Counter(r['Usage'] for r in csv.DictReader(open(os.path.join(data_dir, 'stage1_solution.csv'))))
    idl = list(ids)
    idx = {s: i for i, s in enumerate(idl)}
    in_l = np.array([s in L for s in idl])
    in_s = np.array([s in Sol for s in idl])
    N = len(idl)
    M = np.full((N, 17), -1, int)
    for s, v in L.items():
        M[idx[s]] = v
    for s, v in Sol.items():
        M[idx[s]] = v
    out = dict(n_labels=int(in_l.sum()), n_solution=int(in_s.sum()), overlap=int((in_l & in_s).sum()),
               scans_without_labels=int((~in_l & ~in_s).sum()), solution_usage=dict(usage),
               label_values=sorted(set(np.unique(M[in_l | in_s]).tolist())))
    ML = M[in_l]
    nthr = ML.sum(1)
    prev = ML.mean(0)
    out['zone_prevalence'] = {str(z + 1): f4(prev[z]) for z in range(17)}
    out['zone_positive_counts'] = {str(z + 1): int(ML[:, z].sum()) for z in range(17)}
    out['overall_prevalence'] = f4(ML.mean())
    out['threats_per_scan_hist'] = np.bincount(nthr, minlength=4).tolist()
    out['threats_per_scan_max'] = int(nthr.max())
    MS = M[in_s]
    out['solution_zone_prevalence'] = {str(z + 1): f4(MS.mean(0)[z]) for z in range(17)}
    out['solution_threats_per_scan_hist'] = np.bincount(MS.sum(1), minlength=4).tolist()
    # chi-square: zone prevalences equal?
    n = len(ML)
    pbar = prev.mean()
    chi = float((n * (prev - pbar) ** 2 / (pbar * (1 - pbar))).sum())
    out['zone_prevalence_homogeneity_chi2_16dof'] = f4(chi)
    # independent-Bernoulli null for threats-per-scan: Poisson-binomial
    # Poisson-binomial distribution of the number of positive zones under independence
    q = np.zeros(18)
    q[0] = 1
    for z in range(17):
        nq = q * (1 - prev[z])
        nq[1:] += q[:-1] * prev[z]
        q = nq
    out['threats_per_scan_independent_null'] = [f4(x) for x in q[:8]]
    out['threats_per_scan_null_P_ge_4'] = f4(q[4:].sum())
    out['threats_per_scan_observed_frac'] = [f4(x) for x in (np.bincount(nthr, minlength=4) / n)]
    # co-occurrence lifts
    co = (ML.T @ ML) / n
    exp = np.outer(prev, prev)
    lift = co / np.maximum(exp, 1e-9)
    np.fill_diagonal(lift, np.nan)
    iu = np.triu_indices(17, 1)
    ordr = np.argsort(-np.nan_to_num(lift[iu]))
    out['cooccurrence_lift_top5'] = [dict(zones=[int(iu[0][k]) + 1, int(iu[1][k]) + 1], lift=f4(lift[iu][k])) for k in ordr[:5]]
    out['cooccurrence_lift_bottom5'] = [dict(zones=[int(iu[0][k]) + 1, int(iu[1][k]) + 1], lift=f4(lift[iu][k])) for k in ordr[-5:]]
    out['cooccurrence_lift_mean'] = f4(np.nanmean(lift))
    # adjacency (from body_zones.png schematic) permutation test: do threat zones in a scan tend to be adjacent?
    A = np.zeros((17, 17), bool)
    for a, b in ADJ:
        A[a - 1, b - 1] = A[b - 1, a - 1] = True

    def adj_pairs(Mx):
        t = 0
        for row in Mx:
            z = np.where(row)[0]
            for i in range(len(z)):
                for j in range(i + 1, len(z)):
                    t += A[z[i], z[j]]
        return t
    obs_adj = adj_pairs(ML)
    rng = np.random.default_rng(0)
    nulls = []
    # null: shuffle each zone column independently across scans (keeps zone prevalence, breaks within-scan structure)
    for _ in range(200):
        Mp = np.stack([rng.permutation(ML[:, z]) for z in range(17)], 1)
        nulls.append(adj_pairs(Mp))
    out['adjacent_zone_pairs_within_scan'] = dict(observed=int(obs_adj), null_mean=f4(np.mean(nulls)), null_sd=f4(np.std(nulls)),
                                                  z=f4((obs_adj - np.mean(nulls)) / (np.std(nulls) + 1e-9)),
                                                  note='adjacency list hand-read from body_zones.png schematic')
    # --- scan-level metadata / statistics vs labels
    sf = np.array([p['data_scale_factor'] for p in P])
    avg = np.array([p['avg_data_value'] for p in P])
    pct = Z['pct']
    feat = OrderedDict([
        ('tar_index', np.arange(N, dtype=float)),
        ('tar_mtime', Z['mtime'].astype(float)),
        ('id_hex_value', np.array([int(s[:8], 16) for s in idl], float)),
        ('hdr_data_scale_factor', sf), ('hdr_avg_data_value', avg),
        ('zero_fraction', Z['stats'][:, 3]),
    ])
    stat_feat = OrderedDict([
        ('mean_bg_level', Z['bg'].mean(1)), ('mean_mask_fraction', Z['mfrac'].mean(1)),
        ('p99_over_p50', (pct[:, :, 6] / np.maximum(pct[:, :, 3], 1e-3)).mean(1)),
        ('p99_raw', pct[:, :, 6].mean(1)),
    ])
    allf = OrderedDict(list(feat.items()) + list(stat_feat.items()))
    Rk = np.stack([rankdata(allf[k][in_l]) for k in allf])          # (F,n)

    def aucs(Y):    # Y: (n, Z) 0/1
        n1 = Y.sum(0)
        n0 = len(Y) - n1
        return (Rk @ Y - (n1 * (n1 + 1) / 2)[None]) / np.maximum(n1 * n0, 1)[None]
    obs = aucs(ML)
    anyY = (nthr > 0).astype(float)[:, None]
    obs_any = aucs(anyY)[:, 0]
    rng = np.random.default_rng(2)
    maxnull = []
    maxnull_any = []
    for _ in range(300):
        pidx = rng.permutation(n)
        maxnull.append(np.abs(aucs(ML[pidx]) - 0.5).max(1))
        maxnull_any.append(np.abs(aucs(anyY[pidx])[:, 0] - 0.5))
    maxnull = np.array(maxnull)           # (perm, F)
    maxnull_any = np.array(maxnull_any)
    # Spearman with number of threats
    rn = rankdata(nthr.astype(float))
    spear = {k: f4(np.corrcoef(Rk[i], rn)[0, 1]) for i, k in enumerate(allf)}
    tab = OrderedDict()
    for i, k in enumerate(allf):
        dev = np.abs(obs[i] - 0.5)
        tab[k] = dict(spearman_with_n_threats=spear[k], auc_any_threat=f4(obs_any[i]),
                      auc_any_threat_perm_p=f4(((maxnull_any[:, i] >= abs(obs_any[i] - 0.5)).sum() + 1) / (len(maxnull_any) + 1)),
                      max_abs_auc_dev_over_zones=f4(dev.max()), worst_zone=int(dev.argmax()) + 1,
                      perm_p_for_worst_zone=f4(((maxnull[:, i] >= dev.max()).sum() + 1) / (len(maxnull) + 1)))
    out['metadata_vs_labels'] = tab
    out['metadata_vs_labels_note'] = ('first six rows are file/header metadata; last four are image-derived scan statistics. '
                                      'perm_p_for_worst_zone is a per-feature permutation p for the max over 17 zones.')
    # --- person-level structure of labels
    labs_l = lab[in_l]
    G = lab.max() + 1
    ng = np.bincount(labs_l, minlength=G)
    c_gz = np.zeros((G, 17))
    np.add.at(c_gz, labs_l, ML)

    def disp(Mx, lb):
        cg = np.zeros((G, 17))
        np.add.at(cg, lb, Mx)
        ngx = np.bincount(lb, minlength=G).astype(float)
        p = Mx.mean(0)
        m = ngx > 0
        e = ngx[m, None] * p[None]
        v = ngx[m, None] * p[None] * (1 - p[None])
        return float((((cg[m] - e) ** 2) / v).mean())
    d_obs = disp(ML, labs_l)
    nd = [disp(ML[rng.permutation(n)], labs_l) for _ in range(200)]
    out['group_zone_dispersion'] = dict(observed=f4(d_obs), perm_mean=f4(np.mean(nd)), perm_sd=f4(np.std(nd)),
                                        p_two_sided=f4(2 * min(((np.array(nd) >= d_obs).mean()), ((np.array(nd) <= d_obs).mean()))),
                                        note='~1 = labels independent of person group; >1 person-specific rates; <1 balanced-by-person design')

    def thr_between(nt, lb):
        m = np.bincount(lb, weights=nt, minlength=G) / np.maximum(np.bincount(lb, minlength=G), 1)
        ngx = np.bincount(lb, minlength=G)
        return float((ngx * (m - nt.mean()) ** 2).sum() / ((nt - nt.mean()) ** 2).sum())
    r_obs = thr_between(nthr.astype(float), labs_l)
    nr = [thr_between(nthr.astype(float)[rng.permutation(n)], labs_l) for _ in range(300)]
    out['threats_per_scan_explained_by_group'] = dict(eta2=f4(r_obs), perm_mean=f4(np.mean(nr)), p=f4(((np.array(nr) >= r_obs).sum() + 1) / 301))
    # leave-one-out group prior as a predictor
    aucz = []
    for z in range(17):
        y = ML[:, z]
        prior = np.where(ng[labs_l] > 1, (c_gz[labs_l, z] - y) / np.maximum(ng[labs_l] - 1, 1), prev[z])
        r = rankdata(prior)
        n1 = y.sum()
        aucz.append((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (n - n1)))
    out['loo_group_prior_auc_per_zone'] = dict(mean=f4(np.mean(aucz)), min=f4(np.min(aucz)), max=f4(np.max(aucz)))
    # --- leakage under random vs group splits
    rng = np.random.default_rng(3)
    fold = rng.permutation(n) % 5
    has_same, has_neg_for_pos, has_pos_for_pos, ex_pos = 0, 0, 0, 0
    per_zone_both = {}
    for f in range(5):
        te = np.where(fold == f)[0]
        tr = np.where(fold != f)[0]
        trg = np.zeros(G)
        np.add.at(trg, labs_l[tr], 1)
        has_same += (trg[labs_l[te]] > 0).sum()
        trp = np.zeros((G, 17))
        np.add.at(trp, labs_l[tr], ML[tr])
        trn = trg[:, None] - trp
        for z in range(17):
            pos = te[ML[te, z] == 1]
            ex_pos += len(pos)
            has_neg_for_pos += (trn[labs_l[pos], z] > 0).sum()
            has_pos_for_pos += (trp[labs_l[pos], z] > 0).sum()
    out['random_5fold_leakage'] = dict(
        frac_test_scans_with_same_group_in_train=f4(has_same / n),
        frac_test_positive_zone_cases_with_same_group_NEGATIVE_in_train=f4(has_neg_for_pos / ex_pos),
        frac_test_positive_zone_cases_with_same_group_POSITIVE_in_train=f4(has_pos_for_pos / ex_pos))
    both = []
    for z in range(17):
        pos_g = c_gz[:, z] > 0
        neg_g = (ng - c_gz[:, z]) > 0
        both.append(int((pos_g & neg_g).sum()))
    out['groups_with_both_pos_and_neg_per_zone'] = dict(n_groups=int((ng > 0).sum()), per_zone=both,
                                                         min=int(min(both)), max=int(max(both)))
    fr = []
    for z in range(17):
        pos_g = c_gz[:, z] > 0
        neg_g = (ng - c_gz[:, z]) > 0
        fr.append(float((ng[pos_g & neg_g].sum()) / ng.sum()))
    out['frac_labeled_scans_in_groups_with_both_pos_and_neg_per_zone'] = dict(min=f4(min(fr)), mean=f4(np.mean(fr)), max=f4(max(fr)))
    # group-fold assignment (greedy balanced) and per-fold positives
    gsz = np.bincount(lab, minlength=G)
    order = np.argsort(-gsz)
    gfold = np.zeros(G, int)
    load = np.zeros(5)
    pos_load = np.zeros(5)
    totpos = np.zeros(G)
    np.add.at(totpos, labs_l, ML.sum(1))
    for g in order:
        f = int(np.argmin(load + 0.0 * pos_load))
        gfold[g] = f
        load[f] += gsz[g]
    pos_f = np.zeros((5, 17))
    sc_f = np.zeros(5)
    for f in range(5):
        m = gfold[labs_l] == f
        pos_f[f] = ML[m].sum(0)
        sc_f[f] = m.sum()
    out['group_5fold_balanced_assignment'] = dict(scans_per_fold=sc_f.astype(int).tolist(),
                                                  min_positives_per_zone_per_fold=int(pos_f.min()),
                                                  max_positives_per_zone_per_fold=int(pos_f.max()),
                                                  median_positives_per_zone_per_fold=f4(np.median(pos_f)))
    # solution-set (100 scans) vs labelled set group overlap
    labelled_groups = set(lab[in_l].tolist())
    sol_groups = lab[in_s]
    out['solution_scans_whose_group_has_labelled_scans'] = f4(np.mean([g in labelled_groups for g in sol_groups]))
    out['solution_scans_n_labelled_groupmates_median'] = f4(np.median([ng[g] for g in sol_groups]))
    return out, in_l, in_s, M


# ----------------------------------------------------------------------------------------
# Protocol typology of groups and scan-level shortcut probes
# ----------------------------------------------------------------------------------------
def lda_cv_auc(X, y, idx, grp=None, nf=5, seed=0, reg=1e-2):
    """Cross-validated Fisher-LDA AUC.  grp given -> whole groups held out per fold; else random folds."""
    rng = np.random.default_rng(seed)
    if grp is None:
        f = rng.permutation(len(idx)) % nf
    else:
        ug = np.unique(grp[idx])
        gf = dict(zip(ug, rng.permutation(len(ug)) % nf))
        f = np.array([gf[g] for g in grp[idx]])
    Xi, yi = X[idx], y[idx]
    sc = np.zeros(len(idx))
    for k in range(nf):
        tr, te = f != k, f == k
        m1, m0 = Xi[tr & (yi == 1)].mean(0), Xi[tr & (yi == 0)].mean(0)
        S = np.cov(np.vstack([Xi[tr & (yi == 1)] - m1, Xi[tr & (yi == 0)] - m0]).T) + reg * np.eye(Xi.shape[1])
        sc[te] = Xi[te] @ np.linalg.solve(S, m1 - m0)
    r = rankdata(sc)
    n1 = yi.sum()
    return float((r[yi == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yi) - n1)))


def group_protocol_typology(lab, M, has, K, nmin=10, nperm=300):
    n = M.sum(1)
    out = {}
    G = lab.max() + 1
    z = []
    for g in range(G):
        m = np.where((lab == g) & has)[0]
        if len(m) >= nmin:
            z.append(((n[m] == 0).mean(), len(m), n[m].mean()))
    zf = np.array([a for a, _, _ in z])
    out['K'] = int(K)
    out['n_groups_with_ge_%d_labelled_scans' % nmin] = len(z)
    out['groups_never_threat(frac0=1)'] = dict(n=int((zf == 1).sum()), scans=int(sum(b for a, b, _ in z if a == 1)))
    out['groups_always_threat(frac0=0)'] = dict(n=int((zf == 0).sum()), scans=int(sum(b for a, b, _ in z if a == 0)))
    out['groups_mixed'] = dict(n=int(((zf > 0) & (zf < 1)).sum()), scans=int(sum(b for a, b, _ in z if 0 < a < 1)),
                               frac0_values=[f4(a) for a, _, _ in z if 0 < a < 1])
    out['mean_threats_per_scan_in_always_threat_groups'] = f4(np.mean([c for a, b, c in z if a == 0])) if (zf == 0).any() else None
    rng = np.random.default_rng(0)
    nh = n[has]
    lh = lab[has]
    cnt = []
    for _ in range(nperm):
        pn = rng.permutation(nh)
        c = 0
        for g in range(G):
            m = lh == g
            if m.sum() >= nmin and (pn[m] == 0).sum() == 0:
                c += 1
        cnt.append(c)
    out['expected_always_threat_groups_if_labels_independent_of_group'] = dict(mean=f4(np.mean(cnt)), max=int(np.max(cnt)))
    return out


def zone_placement_given_counts(ML, labs, G, nperm=300):
    """Do groups have preferred ZONES beyond their threat counts?  Null: permute whole zone-vectors among
    scans with the same number of threats (keeps each scan's count, hence each group's total)."""
    nt = ML.sum(1)
    w = ML.sum(0) / ML.sum()
    def stat(Mx):
        cg = np.zeros((G, 17))
        np.add.at(cg, labs, Mx)
        T_g = cg.sum(1, keepdims=True)
        E = T_g * w[None]
        ok = E > 0
        return float((((cg - E) ** 2)[ok] / E[ok]).sum() / ok.sum())
    obs = stat(ML)
    rng = np.random.default_rng(5)
    nulls = []
    for _ in range(nperm):
        Mp = ML.copy()
        for c in np.unique(nt):
            ii = np.where(nt == c)[0]
            Mp[ii] = ML[rng.permutation(ii)]
        nulls.append(stat(Mp))
    return dict(observed=f4(obs), perm_mean=f4(np.mean(nulls)), perm_sd=f4(np.std(nulls)),
                p_upper=f4(((np.array(nulls) >= obs).sum() + 1) / (nperm + 1)))


def shortcut_probes(Z, Zf, lab, M, has):
    N = len(lab)
    n = M.sum(1)
    y = (n > 0).astype(int)
    idx = np.where(has)[0]
    fams = build_families(Z, 130)
    lab15 = cut_tree(Zf, N, K=15)
    out = {}
    E = embed(fams['rowlog'])
    out['A_all_rows_rowlog_embedding_group_heldout_K15_auc_any_threat'] = f4(np.mean([lda_cv_auc(E, y, idx, lab15, seed=s) for s in range(4)]))
    Eall = np.hstack([embed(fams[f]) for f in fams])
    out['A2_three_families_group_heldout_K15_auc_any_threat'] = f4(np.mean([lda_cv_auc(Eall, y, idx, lab15, seed=s) for s in range(4)]))
    # bottom rows (floor/feet region), restrict to scans with no threat in leg/foot zones 11-16
    sub = np.where(has & (M[:, 10:16].sum(1) == 0))[0]
    Xb = embed(fams['rowlog'][:, :, :10], k=10)
    out['B_bottom10rows_only_no_leg_foot_threat_group_heldout_K15_auc_any_threat'] = dict(
        auc=f4(np.mean([lda_cv_auc(Xb, y, sub, lab15, seed=s) for s in range(4)])), n_scans=int(len(sub)), n_positive=int(y[sub].sum()))
    byang = []
    for a in range(16):
        Xa = embed(fams['rowlog'][:, [a], :20], k=6)
        byang.append(f4(np.mean([lda_cv_auc(Xa, y, sub, lab15, seed=s) for s in range(2)])))
    out['B2_rows0_19_single_angle_auc_by_angle'] = byang
    byband = []
    for lo, hi in ((0, 10), (10, 20), (20, 40), (40, 60), (60, 80), (80, 100), (100, 130)):
        Xr = embed(fams['rowlog'][:, :, lo:hi], k=10)
        byband.append(dict(rows=[lo, hi], auc=f4(np.mean([lda_cv_auc(Xr, y, idx, lab15, seed=s) for s in range(2)]))))
    out['B3_row_band_auc_group_heldout_K15_any_threat'] = byband
    # within-group (person-like) discrimination: groups with both labels, group-centred features, random folds
    G = lab.max() + 1
    gz = {g: (n[(lab == g) & has] == 0).mean() for g in range(G) if ((lab == g) & has).sum() >= 30}
    mixed = [g for g, v in gz.items() if 0.15 < v < 0.6]
    res = {}
    if mixed:
        mi = np.where(has & np.isin(lab, mixed))[0]
        for nm, X in (('bottom10rows', embed(fams['rowlog'][:, :, :10], k=10)),
                      ('rows40-129', embed(fams['rowlog'][:, :, 40:], k=10))):
            Y = X.copy()
            for g in mixed:
                m = lab == g
                Y[m] -= Y[m].mean(0)
            res[nm] = f4(np.mean([lda_cv_auc(Y, y, mi, None, seed=s, reg=1e-1) for s in range(4)]))
        res['n_mixed_groups'] = len(mixed)
        res['n_scans'] = int(len(mi))
        res['note'] = 'groups at K_best with 15-60% no-threat scans; features centred within group; random 5-fold; groups may still merge >1 person, so this is only an upper bound on within-person separability'
    out['C_within_mixed_group_auc_any_threat'] = res
    # background level (non-body pixels) as scalar cue
    bg = np.log(Z['bg'].mean(1))
    r = rankdata(bg[idx])
    n1 = y[idx].sum()
    auc_all = (r[y[idx] == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(idx) - n1))
    resid = bg.copy()
    for g in range(G):
        m = lab == g
        resid[m] -= bg[m].mean()
    r2 = rankdata(resid[idx])
    auc_w = (r2[y[idx] == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(idx) - n1))
    out['D_background_level_auc_any_threat'] = dict(pooled=f4(auc_all), within_group_demeaned=f4(auc_w),
                                                    note='AUC<0.5 means higher background level -> fewer threats')
    return out


# ----------------------------------------------------------------------------------------
# Duplicates
# ----------------------------------------------------------------------------------------
def analyze_duplicates(Z, D, lab):
    N = len(Z['ids'])
    nn_all = D + np.diag(np.full(N, np.inf))
    nn = nn_all.min(1)
    med = np.median(nn)
    mad = np.median(np.abs(nn - med)) * 1.4826
    z = (nn - med) / mad
    iu = np.triu_indices(N, 1)
    dd = D[iu]
    sha_dup = len(Z['sha']) - len(set(Z['sha'].tolist()))
    flat = Z['asha'].ravel()
    return dict(
        exact_duplicate_scans_sha1=int(sha_dup),
        exact_duplicate_angle_frames_sha1=int(len(flat) - len(set(flat.tolist()))),
        nn_distance_median=f4(med), nn_distance_min=f4(nn.min()),
        nn_distance_min_over_median=f4(nn.min() / med),
        n_scans_with_robust_z_below_minus3=int((z < -3).sum()),
        min_robust_z=f4(z.min()),
        pairs_with_distance_below_0p25x_median_nn=int((dd < 0.25 * med).sum()),
        verdict='no exact or near-duplicate scans' if (sha_dup == 0 and (z < -4).sum() == 0) else 'inspect flagged scans')


# ----------------------------------------------------------------------------------------
# Task 5: sample formats
# ----------------------------------------------------------------------------------------
def analyze_sample(data_dir, Z):
    path = os.path.join(data_dir, 'sample.tar.gz')
    out = dict(files={}, notes=[])
    heads, sizes, mtimes = {}, {}, {}
    ids_in = Z['ids'].tolist()
    with tarfile.open(path, 'r:*') as t:
        names = [m for m in t.getmembers() if m.isfile()]
        aps_data, a3daps_data = {}, {}
        for m in names:
            nm = os.path.basename(m.name)
            if nm.startswith('._'):
                out.setdefault('appledouble_sidecar_files', 0)
                out['appledouble_sidecar_files'] += 1
                continue
            f = t.extractfile(m)
            hd = f.read(HDR)
            heads[nm] = hd
            sizes[nm] = m.size
            mtimes[nm] = m.mtime
            if nm.endswith('.aps') or nm.endswith('.a3daps'):
                body = np.frombuffer(f.read(), '<u2')
                (aps_data if nm.endswith('.aps') else a3daps_data)[nm.split('.')[0]] = (body, hd)
        out['archive_is_gzip'] = False
        out['n_scans'] = len(set(n.split('.')[0] for n in heads))
        out['members'] = sorted(heads)
    for nm, hd in sorted(heads.items()):
        d = parse_header(hd)
        ext = nm.split('.', 1)[1]
        nx, ny, nz, nt = d['num_x_pts'], d['num_y_pts'], d['num_z_pts'], d['num_t_pts']
        bytes_per = 2 if d['word_type'] == 4 else (4 * d['num_pts'] if d['word_type'] == 7 else None)
        exp = HDR + nx * ny * nz * nt * bytes_per if bytes_per else None
        out['files'][nm] = dict(
            size=int(sizes[nm]), dims_x_y_z_t=[nx, ny, nz, nt], expected_size_from_header=int(exp) if exp else None,
            size_matches=bool(exp == sizes[nm]), file_type=d['file_type'], data_type=d['data_type'], word_type=d['word_type'],
            num_pts=d['num_pts'], data_storage_order=d['data_storage_order'],
            x_inc=d['x_inc'], y_inc=d['y_inc'], t_inc=d['t_inc'], x_units=d['x_units'], t_units=d['t_units'],
            frequency=d['frequency'], band_width=d['band_width'], x_offset=d['x_offset'], t_delay=d['t_delay'],
            depth_recon=d['depth_recon'], scanner_radius=d['scanner_radius'], range_gate=[d['range_gate_start'], d['range_gate_end']],
            data_scale_factor=d['data_scale_factor'], min_max_avg=[d['min_data_value'], d['max_data_value'], d['avg_data_value']],
            tar_mtime=int(mtimes[nm]))
    # consistency of the .aps in sample vs the same id in stage1
    cons = {}
    sidx = {s: i for i, s in enumerate(ids_in)}
    for nm, hd in heads.items():
        if not nm.endswith('.aps'):
            continue
        sid = nm.split('.')[0]
        if sid not in sidx:
            cons[sid] = dict(in_stage1=False)
            continue
        h1 = bytes(Z['hdr'][sidx[sid]])
        body = aps_data[sid][0]
        sha_s = hashlib.sha1(body.tobytes()).hexdigest()
        cons[sid] = dict(in_stage1=True, header_bytes_identical=bool(h1 == hd), data_sha1_identical=bool(sha_s == Z['sha'][sidx[sid]]),
                         stage1_tar_mtime=int(Z['mtime'][sidx[sid]]), sample_tar_mtime=int(mtimes[nm]))
    out['aps_consistency_with_stage1'] = cons
    # a3daps (64 angles) vs aps (16 angles): which a3daps angle matches each aps angle?
    mapping = {}
    for sid in aps_data:
        if sid not in a3daps_data:
            continue
        a = aps_data[sid][0].reshape(NA, NY, NX).astype(np.float32)
        b3 = a3daps_data[sid][0].reshape(-1, NY, NX)
        nb = b3.shape[0]
        A = np.log(a.reshape(NA, NR, BLK, NC, BLK).mean((2, 4)) + 1).reshape(NA, -1)
        B = np.log(b3.reshape(nb, NR, BLK, NC, BLK).astype(np.float32).mean((2, 4)) + 1).reshape(nb, -1)
        A = (A - A.mean(1, keepdims=True)) / A.std(1, keepdims=True)
        B = (B - B.mean(1, keepdims=True)) / B.std(1, keepdims=True)
        C = A @ B.T / A.shape[1]
        mapping[sid] = dict(best_a3daps_index_for_each_aps_angle=C.argmax(1).tolist(),
                            best_corr=[f4(x) for x in C.max(1)],
                            corr_aps_angle0_vs_a3daps_idx0_4_8=[f4(C[0, j]) for j in (0, 4, 8)])
    out['aps_vs_a3daps_angle_mapping'] = mapping
    # AHI physics-feasibility numbers (header only)
    for nm, hd in heads.items():
        if not nm.endswith('.ahi'):
            continue
        d = parse_header(hd)
        c0 = 2.99792458e8
        df = d['t_inc'] * 1e6
        nf = d['num_t_pts']
        f_start = d['frequency'] - d['band_width'] / 2
        out['ahi_geometry_' + nm.split('.')[0][:8]] = dict(
            n_freq=nf, df_MHz=d['t_inc'], f_start_MHz=f4(f_start), f_stop_MHz=f4(f_start + (nf - 1) * d['t_inc']),
            band_MHz=d['band_width'], centre_MHz=d['frequency'],
            range_resolution_mm=f4(1e3 * c0 / (2 * d['band_width'] * 1e6)), unambiguous_range_m=f4(c0 / (2 * df)),
            range_gate_m=[f4(d['range_gate_start']), f4(d['range_gate_end'])], scanner_radius_m=f4(d['scanner_radius']),
            x_points=d['num_x_pts'], x_inc=d['x_inc'], x_extent=f4(d['num_x_pts'] * d['x_inc']), x_offset=f4(d['x_offset']),
            y_points=d['num_y_pts'], y_inc_m=d['y_inc'], vertical_aperture_m=f4(d['num_y_pts'] * d['y_inc']),
            azimuth_arc_if_x_in_radians_deg=f4(np.degrees(d['num_x_pts'] * d['x_inc'])),
            azimuth_step_mm_at_radius_if_radians=f4(1e3 * d['x_inc'] * d['scanner_radius']),
            lambda_min_mm=f4(1e3 * c0 / ((f_start + (nf - 1) * d['t_inc']) * 1e6)), lambda_max_mm=f4(1e3 * c0 / (f_start * 1e6)),
            complex_float32_pairs=bool(d['word_type'] == 7 and d['num_pts'] == 2))
    return out


# ----------------------------------------------------------------------------------------
# Output writers
# ----------------------------------------------------------------------------------------
def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    return o


def run_analyze(data_dir, out_dir, cache_path, log=print):
    os.makedirs(out_dir, exist_ok=True)
    Zc = np.load(cache_path)
    Z = {k: Zc[k] for k in Zc.files}
    ids = Z['ids']
    N = len(ids)
    log('analyze: %d scans' % N)
    hdr_out, P = analyze_headers(Z)
    log('headers done')
    grp_out, lab, lab_fine, dcent, conf, sil, D, coassoc, Zlink = volunteer_grouping(Z, log)
    grp_out['extra_checks'] = extra_grouping_checks(Z, lab, Zlink, grp_out['K_best'])
    log('grouping done: K=%d' % grp_out['K_best'])
    lab_out, in_l, in_s, M = analyze_labels(data_dir, ids, lab, Z, P, log)
    log('labels done')
    has = in_l.copy()
    Mfull = np.where(M < 0, 0, M)
    lab_out['group_protocol_typology_K_best'] = group_protocol_typology(lab, Mfull, has, grp_out['K_best'])
    lab_out['group_protocol_typology_K_fine'] = group_protocol_typology(lab_fine, Mfull, has, grp_out['K_fine'])
    lab_out['zone_placement_beyond_threat_counts'] = zone_placement_given_counts(Mfull[has], lab[has], lab.max() + 1)
    lab_out['shortcut_probes'] = shortcut_probes(Z, Zlink, lab, Mfull, has)
    log('typology + shortcut probes done')
    dup_out = analyze_duplicates(Z, D, lab)
    smp_out = analyze_sample(data_dir, Z)
    log('sample done')
    summary = OrderedDict(header=hdr_out, grouping=grp_out, labels=lab_out, duplicates=dup_out, sample_formats=smp_out,
                          meta=dict(tool='tools/tsa_audit.py', numpy=np.__version__, n_scans=int(N)))
    with open(os.path.join(out_dir, 'summary.json'), 'w') as f:
        json.dump(jsonable(summary), f, indent=1)
    with open(os.path.join(out_dir, 'person_groups.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['scan_id', 'group_id', 'dist_to_centroid', 'group_confidence', 'silhouette', 'fine_group_id', 'split'])
        for i in np.argsort(ids):
            sp = 'labels' if in_l[i] else ('solution' if in_s[i] else 'none')
            w.writerow([ids[i], int(lab[i]), '%.4f' % dcent[i], '%.3f' % conf[i], '%.3f' % sil[i], int(lab_fine[i]), sp])
    write_audit_md(jsonable(summary), os.path.join(out_dir, 'AUDIT.md'))
    log('wrote summary.json, person_groups.csv, AUDIT.md')
    return summary


# ----------------------------------------------------------------------------------------
# AUDIT.md writer
# ----------------------------------------------------------------------------------------
def write_audit_md(S, path):
    H, G, Lb, Du, Sm = S['header'], S['grouping'], S['labels'], S['duplicates'], S['sample_formats']
    ph = G['pair_distance_hist']
    sp = Lb['shortcut_probes']
    ty = Lb['group_protocol_typology_K_best']
    tf = Lb['group_protocol_typology_K_fine']
    cv = G['cross_view_ari_curve']
    sizes = G['final_group_sizes']
    rl = Lb['random_5fold_leakage']
    mv = Lb['metadata_vs_labels']
    L = []
    w = L.append
    w('# TSA Passenger Screening Challenge (stage1 .aps) - data audit')
    w('')
    w('Read-only audit generated by `tools/tsa_audit.py` (numpy only; archives streamed, nothing extracted; no image, thumbnail or '
      'per-pixel array was written - only 1-D row profiles and scalars were cached).  All numbers below are produced by that script '
      '(see `summary.json`).')
    w('')
    w('## 0. Bottom line')
    w('')
    w('* **Scans CAN be grouped by body.**  %d scans fall into about **%d** stable person-like groups (plausible range %d-%d; sizes %d-%d, median %d). '
      'Independent views of each scan (disjoint sets of scan angles; lower vs upper body) agree on the partition with ARI %.2f (angle split) / %.2f (lower/upper body split).'
      % (H['n_scans'], G['K_best'], min(G['K_plateau_within_0p02_of_max']), max(G['K_plateau_within_0p02_of_max']), min(sizes), max(sizes), int(np.median(sizes)),
         cv['angle_split'][cv['K'].index(G['K_best'])], cv['row_split'][cv['K'].index(G['K_best'])]))
    w('* **No header/tar metadata identifies a person, session or date.**  Only 3 header fields vary and all three are per-scan data statistics.')
    w('* **Group identity is entangled with the labels** (threat-count protocol differs by group) and **scan-level "any threat" is predictable from non-anatomical, '
      'global cues** (bottom-of-image rows, background level) with held-out-group AUC ~%.2f.  This is a serious shortcut risk independent of person leakage.'
      % sp['A_all_rows_rowlog_embedding_group_heldout_K15_auc_any_threat'])
    w('* A random split leaks: %.1f%% of test scans have a same-group scan in train and %.1f%% of positive test (scan,zone) cases have a same-group NEGATIVE scan in train. '
      'Use group-held-out evaluation.' % (100 * rl['frac_test_scans_with_same_group_in_train'], 100 * rl['frac_test_positive_zone_cases_with_same_group_NEGATIVE_in_train']))
    w('')
    w('## 1. Header (512 bytes)')
    w('')
    w('Layout reconstructed from the public kernel and verified: field sizes sum to exactly 512 bytes and the decoded values are self-consistent '
      '(512x660 pixels, 16 angles at 22.5 deg, 25000 MHz centre, 30059 MHz bandwidth, c=3e8, scanner radius 0.63 m, range gate 0.13-1.13 m). '
      '`date_modified` is read here as a 16-byte ASCII field (blank/NUL); reading it as a 2-byte int misaligns every later field, while the 16-byte reading decodes all later fields to sensible values. '
      'Data order is AYX: uint16[16][660][512], value x `data_scale_factor`.')
    w('')
    w('**Fields that vary across the %d scans (byte offsets):**' % H['n_scans'])
    for k, v in H['varying_fields'].items():
        w('* `%s` (bytes %s)' % (k, ','.join(map(str, v['byte_offsets']))))
    w('')
    sf = H['data_scale_factor']
    w('* `data_scale_factor` %.3g-%.3g (CV %.2f); `scale x 65535` = %.2g-%.2g; every scan is max-normalised to 65535 (actual raw max %d-%d) so the scale factor is the '
      'per-scan peak amplitude, not a calibration constant.  `avg_data_value` is the mean of the raw array to within %.1f%%-%.1f%% (r=%.4f).'
      % (sf['min'], sf['max'], sf['cv'], H['scale_times_65535']['min'], H['scale_times_65535']['max'], H['actual_raw_max']['min'], H['actual_raw_max']['max'],
         100 * (H['header_avg_over_actual_mean']['min'] - 1), 100 * (H['header_avg_over_actual_mean']['max'] - 1), H['header_avg_over_actual_mean']['corr']))
    w('* **Constant (blank/identical in all scans):** filename, parent_filename, comments1/2, date_modified, date_processed, time_processed, all scanner geometry/config fields '
      '(scanner_type=31, scanner_radius=0.63, ahis_software_version=7.1, ...).  There is **no date, time, operator, subject or session information in the header**.')
    w('* `%d` scans have more than one all-zero image column (zero fraction up to %.3f vs the usual 1/512 = one dead column).' % (H['zero_fraction']['n_scans_above_1col'], H['zero_fraction']['max']))
    tar = H['tar']
    w('* Tar members: all uid/gid 0, mode 0644, size 10813952.  `mtime` spans %.2f h on 2017-06-15 with %d distinct values (median gap 6 s) - it looks like a file-conversion/copy '
      'timestamp.  It is **not** acquisition time: lag-1 autocorrelation of scale factor / background / mask fraction in mtime order is ~0 (|r|<0.02, null sd %.3f), tar order is not '
      'mtime order, and it is unrelated to the id hash (r=%.3f) and to body-shape descriptors.'
      % (tar['mtime_span_hours'], tar['mtime_distinct'], S['header']['order_autocorr_null_sd'], H['corr_mtime_vs_id_rank']))
    cons = Sm['aps_consistency_with_stage1']
    w('* The two `.aps` files in `sample.tar.gz` have byte-identical headers and identical decoded data to the same ids in stage1 (%s).'
      % ', '.join('%s: header %s, data %s' % (k[:8], v.get('header_bytes_identical'), v.get('data_sha1_identical')) for k, v in cons.items()))
    w('')
    w('## 2. Volunteer grouping')
    w('')
    w('**Descriptors (clothing/inert-object robust, no images stored).**  Per scan and per angle (all 16) three 1-D row profiles over 4x4-pixel blocks: mean log-intensity, '
      'count of above-Otsu-threshold blocks, and left-to-right extent of above-threshold blocks (the latter two give silhouette widths; widths at every height in the frontal, side and 14 intermediate views). '
      'Each is level-centred / mean-normalised per angle, smoothed, restricted to coarse rows 0-99 and 0-129 (above that is head/arm clutter), PCA-embedded (30 comps) and the six '
      'median-normalised distance matrices are averaged.  Raw scalar level (gain) is deliberately removed.')
    w('')
    w('**Evidence that real groups exist.**')
    w('* The histogram of all %d pairwise distances (units of the median pair distance) is clearly bimodal: a low mode at ~%.2f, a valley at ~%.2f, and the bulk at ~1.0. '
      'Pairs below the valley: %d; within-group pairs implied by the final %d-way partition: %d (agree to %.0f%%).'
      % (ph['total_pairs'], ph['first_mode'], ph['valley'], ph['pairs_below_valley'], G['K_best'], ph['within_group_pairs_final'],
         100 * abs(ph['pairs_below_valley'] - ph['within_group_pairs_final']) / ph['within_group_pairs_final']))
    w('* Nearest-neighbour distances are unimodal (median NN = %.2f x median pair distance) - expected, because every scan has ~%d same-group neighbours; the group signal lives in the pair-distance '
      'distribution, not in NN distances.  No NN distance is anomalously small (see section 5).' % (G['nn_distance']['median_over_median_pair'], int(np.median(sizes))))
    w('* Cross-view validation (principled K and threshold): cluster scans using only angle subset A and only subset B (5 disjoint splits, 3 families, 3 row ranges; also lower vs upper body) and measure '
      'the adjusted Rand index between the two partitions.  Mean ARI vs K: ' + ', '.join('K=%d: %.2f' % (k, v) for k, v in zip(cv['K'], cv['mean'])) +
      '.  The peak is at K=%d with a plateau (within 0.02) over K=%s; ARI falls steeply below K~25 and decays slowly above K~60.' % (G['K_best'], G['K_plateau_within_0p02_of_max']))
    w('* Stability of the final partition: ARI vs each single family/row-range partition %s; vs cuts at other K %s; vs random 12-of-16-angle subsets %.2f (min %.2f).  '
      'Co-association confidence (fraction of half-view partitions that put a scan with its group mates): median %.2f, 10th pct %.2f; %d scans below 0.5.  Mean silhouette %.2f, %.1f%% negative.'
      % ({k: v for k, v in G['stability_ari_final_vs_single'].items()}, G['stability_ari_final_vs_other_K'], G['stability_ari_final_vs_12of16_angles']['mean'],
         G['stability_ari_final_vs_12of16_angles']['min'], G['coassoc_confidence']['pctl']['50'], G['coassoc_confidence']['pctl']['10'],
         G['coassoc_confidence']['n_scans_below_0p5'], G['silhouette']['mean'], 100 * G['silhouette']['frac_negative']))
    X = G['extra_checks']
    w('* The groups do not depend on one descriptor family or body region: partitions built from different families agree pairwise at ARI %s (K=%d); partitions from the lower body (rows 0-64) and the upper body (rows 65-129) agree at ARI %s (per family); '
      'dropping the bottom 25 / 60 rows (floor and feet) leaves the partition at ARI %.2f / %.2f vs the final one.'
      % (X['family_pair_ari_at_K_best'], G['K_best'], X['lower_vs_upper_body_ari_at_K_best'], X['ari_final_vs_partition_without_bottom25_rows'], X['ari_final_vs_partition_without_bottom60_rows']))
    w('* Cluster sizes (K=%d): %s.  %d groups have <5 scans.' % (G['K_best'], sizes, G['n_groups_lt5']))
    w('* Other K criteria are not sharper: average-linkage merge heights rise smoothly (no gap) and a tied-spherical-Gaussian BIC (checked during development) is flat for K=50-130; the cross-view criterion is the one used.')
    w('')
    w('**Estimated number of volunteers: ~%d (range %d-%d), moderate confidence.**  Caveats that matter:' % (G['K_best'], min(G['K_plateau_within_0p02_of_max']), max(G['K_plateau_within_0p02_of_max'])))
    w('* A group is a *body-shape + scan-state* cluster.  It is a person, or a person within one acquisition session (same clothing/stance/day).  The same volunteer in two sessions could be two groups, '
      'so #volunteers <= #groups is the safe reading; two similar-build volunteers could also be merged.  Nothing in the data can separate these.')
    w('* Finer structure is also view-consistent (ARI %.2f at K=100, fine groups K=%d are in `person_groups.csv` as `fine_group_id`) - possibly sub-sessions.  For hold-out evaluation merging is safe, splitting leaks; use the coarse `group_id` (or coarser).'
      % (cv['mean'][cv['K'].index(100)], G['K_fine']))
    w('* Height-like check: the groups explain %.0f%% (adjusted R^2) of the variance of the silhouette top row (a quantity not used for clustering directly; within-group sd %.1f vs %.1f blocks overall), '
      'consistent with body-level rather than hardware-level grouping; the same groups explain only %.0f%% of the variance of tar mtime (nothing).' % (100 * X['silhouette_top_row_adj_r2'], X['top_row_within_group_sd_median'], X['top_row_overall_sd'], 100 * X['mtime_adj_r2']))
    w('* **Groups are probably person x acquisition-run.**  Groups differ in label protocol (section 3) and zone-placement pattern, and the any-threat cue (section 5) is present inside groups, so some groups may be partly defined by '
      'threat state/run rather than purely by identity.  Cross-view ARI has no secondary plateau below K~30 (merging groups is not supported), so there is no evidence that one person appears in several groups, but it also cannot be excluded.')
    w('* `group_id` is ordered by size; `dist_to_centroid` is in units of the median pair distance in the concatenated embedding; `group_confidence` is the co-association confidence; `silhouette` as defined above.')
    w('')
    w('## 3. Labels')
    w('')
    w('* %d labelled scans (17 zones, all 0/1, no missing) + %d solution scans (%s; no Private rows).  Overlap 0; every scan in the archive has labels.' % (Lb['n_labels'], Lb['n_solution'], Lb['solution_usage']))
    zp = Lb['zone_prevalence']
    w('* Zone prevalence %.1f%%-%.1f%% (overall %.1f%%); homogeneity chi2=%.1f on 16 dof (p~0.08) -> consistent with equal zone rates.  Solution set per-zone rates %.0f%%-%.0f%% (n=100, noisy).'
      % (100 * min(zp.values()), 100 * max(zp.values()), 100 * Lb['overall_prevalence'], Lb['zone_prevalence_homogeneity_chi2_16dof'],
         100 * min(Lb['solution_zone_prevalence'].values()), 100 * max(Lb['solution_zone_prevalence'].values())))
    w('* Threat-zones per scan: %s for 0/1/2/3 (**max = %d**; %s of scans).  Independent Bernoulli zones would give %s with P(>=4)=%.1f%%.  So the count is **capped at 3 and not independent across zones** - a designed protocol, not random placement.'
      % (Lb['threats_per_scan_hist'], Lb['threats_per_scan_max'], [round(x, 3) for x in Lb['threats_per_scan_observed_frac']],
         [round(x, 3) for x in Lb['threats_per_scan_independent_null'][:5]], 100 * Lb['threats_per_scan_null_P_ge_4']))
    a = Lb['adjacent_zone_pairs_within_scan']
    w('* Within a scan, threats avoid anatomically adjacent zones: %d adjacent positive pairs observed vs %.0f +- %.0f expected (z=%.1f; adjacency list read by hand from body_zones.png).  Top co-occurrence lifts %s; lowest %s.'
      % (a['observed'], a['null_mean'], a['null_sd'], a['z'], [(x['zones'], x['lift']) for x in Lb['cooccurrence_lift_top5'][:3]], [(x['zones'], x['lift']) for x in Lb['cooccurrence_lift_bottom5'][-3:]]))
    w('* **Protocol differs by person-group.**  At K=%d (groups with >=10 labelled scans, %d of them): **%d groups never carry a threat** (%d scans), **%d groups ALWAYS carry >=1 threat** (%d scans, mean %s threats/scan), '
      '%d mixed groups (%d scans, no-threat fraction %s).  If labels were independent of group only ~%.1f (max %d) always-threat groups would be expected.  At the finer K=%d: never %d, always %d, mixed %d.'
      % (ty['K'], ty['n_groups_with_ge_10_labelled_scans'], ty['groups_never_threat(frac0=1)']['n'], ty['groups_never_threat(frac0=1)']['scans'], ty['groups_always_threat(frac0=0)']['n'],
         ty['groups_always_threat(frac0=0)']['scans'], ty['mean_threats_per_scan_in_always_threat_groups'], ty['groups_mixed']['n'], ty['groups_mixed']['scans'], ty['groups_mixed']['frac0_values'],
         ty['expected_always_threat_groups_if_labels_independent_of_group']['mean'], ty['expected_always_threat_groups_if_labels_independent_of_group']['max'],
         tf['K'], tf['groups_never_threat(frac0=1)']['n'], tf['groups_always_threat(frac0=0)']['n'], tf['groups_mixed']['n']))
    d = Lb['group_zone_dispersion']
    e2 = Lb['threats_per_scan_explained_by_group']
    zp2 = Lb['zone_placement_beyond_threat_counts']
    w('* Group x zone dispersion %.2f vs permutation %.2f +- %.2f (p<0.01): labels depend strongly on group (circularity caveat: the descriptors defining groups may themselves respond to threat state).  Group explains eta^2=%.2f of threats-per-scan (null %.2f).  A leave-one-out per-group prior alone predicts zone labels at '
      'mean AUC %.2f (range %.2f-%.2f).  Given the threat counts, zone *placement* within groups is %s (dispersion %.2f vs %.2f +- %.2f, p=%.3f).'
      % (d['observed'], d['perm_mean'], d['perm_sd'], e2['eta2'], e2['perm_mean'], Lb['loo_group_prior_auc_per_zone']['mean'], Lb['loo_group_prior_auc_per_zone']['min'], Lb['loo_group_prior_auc_per_zone']['max'],
         'consistent with random' if zp2['p_upper'] > 0.05 else 'also person-structured', zp2['observed'], zp2['perm_mean'], zp2['perm_sd'], zp2['p_upper']))
    w('')
    w('## 4. Leakage')
    w('')
    w('* Random 5-fold split: %.1f%% of test scans have a same-group scan in train; for positive test (scan,zone) cases, %.1f%% have a same-group NEGATIVE scan in train (the model can learn the person baseline) '
      'and %.1f%% a same-group positive.' % (100 * rl['frac_test_scans_with_same_group_in_train'], 100 * rl['frac_test_positive_zone_cases_with_same_group_NEGATIVE_in_train'], 100 * rl['frac_test_positive_zone_cases_with_same_group_POSITIVE_in_train']))
    b = Lb['groups_with_both_pos_and_neg_per_zone']
    w('* Per zone, %d-%d of the %d groups contain both threat and non-threat scans; %.0f%%-%.0f%% of labelled scans sit in such groups (so group-held-out evaluation still has contrasts, but no within-person contrast is available to a held-out model).'
      % (b['min'], b['max'], b['n_groups'], 100 * Lb['frac_labeled_scans_in_groups_with_both_pos_and_neg_per_zone']['min'], 100 * Lb['frac_labeled_scans_in_groups_with_both_pos_and_neg_per_zone']['max']))
    w('* The 100 solution/leaderboard scans are not person-disjoint from training: %.0f%% of them share a group with labelled scans (median %d labelled group mates).'
      % (100 * Lb['solution_scans_whose_group_has_labelled_scans'], int(Lb['solution_scans_n_labelled_groupmates_median'])))
    g5 = Lb['group_5fold_balanced_assignment']
    w('* A greedy size-balanced group 5-fold split gives %s scans per fold; positives per zone per fold: min %d, median %.0f, max %d - workable but small for rare-zone evaluation.'
      % (g5['scans_per_fold'], g5['min_positives_per_zone_per_fold'], g5['median_positives_per_zone_per_fold'], g5['max_positives_per_zone_per_fold']))
    w('* Exact / near duplicates: sha1 of decoded arrays -> %d duplicate scans and %d duplicate angle frames; smallest NN descriptor distance = %.2f x the median NN distance (robust z %.1f); no pair below 0.25 x median NN; verdict: %s.'
      % (Du['exact_duplicate_scans_sha1'], Du['exact_duplicate_angle_frames_sha1'], Du['nn_distance_min_over_median'], Du['min_robust_z'], Du['verdict']))
    w('')
    w('## 5. Scan-level shortcut probes (label presence predictable without looking at the body)')
    w('')
    w('Metadata vs labels (rank AUC for any-threat; permutation p, 300 perms): ' + '; '.join('%s: AUC %.3f (p=%.3f)' % (k, v['auc_any_threat'], v['auc_any_threat_perm_p']) for k, v in mv.items()) + '.')
    w('File/header metadata (tar index, mtime, id hash, zero fraction) carry no label information.  Image-derived scalars do: **background level** (non-body pixels) has AUC %.2f overall and %.2f after removing group means.'
      % (sp['D_background_level_auc_any_threat']['pooled'], sp['D_background_level_auc_any_threat']['within_group_demeaned']))
    B = sp['B_bottom10rows_only_no_leg_foot_threat_group_heldout_K15_auc_any_threat']
    C = sp['C_within_mixed_group_auc_any_threat']
    w('')
    w('Held-out-group cross-validated Fisher-LDA on the same 1-D profiles (never the body zone itself):')
    w('* all rows, 3 families, whole groups (15-way partition) held out: AUC any-threat = %.3f (rowlog only: %.3f).' % (sp['A2_three_families_group_heldout_K15_auc_any_threat'], sp['A_all_rows_rowlog_embedding_group_heldout_K15_auc_any_threat']))
    w('* **only the bottom 10 coarse rows (floor/feet region, ~12 cm)**, restricted to scans with no threat in zones 11-16 (legs/feet; n=%d, %d positive): AUC = %.3f.  A torso/arm threat should not be visible in the floor/feet rows.' % (B['n_scans'], B['n_positive'], B['auc']))
    w('* by single view angle (rows 0-19), AUC for angles 0..15: %s - strongly angle-specific (angles 1-3 and 11-14).' % sp['B2_rows0_19_single_angle_auc_by_angle'])
    w('* by row band (0-9, 10-19, 20-39, 40-59, 60-79, 80-99, 100-129): %s.' % [x['auc'] for x in sp['B3_row_band_auc_group_heldout_K15_any_threat']])
    w('* within groups that contain both kinds of scans (%s groups, %s scans; features centred per group): bottom-10-row AUC = %s, rows 40-129 AUC = %s (K=35 groups may still merge more than one person, so this is an upper bound on within-person separability).' % (C.get('n_mixed_groups'), C.get('n_scans'), C.get('bottom10rows'), C.get('rows40-129')))
    w('Interpretation: whether a scan carries ANY threat can be read from global / floor-level cues that are not anatomical (acquisition-state drift, scan order within a session, platform reflections, stance, or protocol-linked '
      'conditions - the cause cannot be determined from the files).  Zone-level labels are far less predictable this way (single-zone AUCs 0.5-0.63), so the main danger is scan-level (any-threat / count) evaluation and any '
      'model that can see the floor/feet region or global intensity statistics.  Recommended negative controls: train on a bottom-rows-only or background-only crop and require chance performance; '
      'mask rows 0-20; evaluate zone-level metrics, not just scan-level.')
    w('')
    w('## 6. Sample formats (`sample.tar.gz`: plain tar despite the name, **2 scans, not 4**: %s)' % ', '.join(k[:8] for k in Sm['aps_consistency_with_stage1']))
    w('')
    w('Same 512-byte header layout in all four formats; every file size equals 512 + x*y*t*word bytes from its own header.  Also %d macOS `._*` AppleDouble sidecars (download-quarantine xattrs) - ignore them.' % Sm.get('appledouble_sidecar_files', 0))
    w('')
    w('| format | dims (x,y,t) | word | notes |')
    w('|---|---|---|---|')
    f0 = {k.split('.', 1)[1]: v for k, v in Sm['files'].items() if k.startswith('00360f79')}
    w('| .aps | %s | uint16 | 16 angles, t_inc %.1f deg; max-normalised, scale %.2e |' % (f0['aps']['dims_x_y_z_t'][::3][:1] + f0['aps']['dims_x_y_z_t'][1:2] + f0['aps']['dims_x_y_z_t'][3:], f0['aps']['t_inc'], f0['aps']['data_scale_factor']))
    w('| .a3daps | %s | uint16 | 64 angles, t_inc %.3f deg (4x finer); different normalisation (avg %.0f vs %.0f) |' % (f0['a3daps']['dims_x_y_z_t'][:2] + f0['a3daps']['dims_x_y_z_t'][3:], f0['a3daps']['t_inc'], f0['a3daps']['min_max_avg'][2], f0['aps']['min_max_avg'][2]))
    w('| .a3d | %s | uint16 | 512 depth bins (header: t_inc %.2f, t_units 2, depth_recon %.2f m, t_delay %.2f) |' % (f0['a3d']['dims_x_y_z_t'][:2] + f0['a3d']['dims_x_y_z_t'][3:], f0['a3d']['t_inc'], f0['a3d']['depth_recon'], f0['a3d']['t_delay']))
    w('| .ahi | %s | complex float32 (num_pts=2) | raw calibrated data, 2.43 GB; x=900, y=660, 512 frequency points |' % (f0['ahi']['dims_x_y_z_t'][:2] + f0['ahi']['dims_x_y_z_t'][3:]))
    mp = list(Sm['aps_vs_a3daps_angle_mapping'].values())[0]
    w('')
    w('aps angle k best matches a3daps index %s (log-intensity correlation %.2f-%.2f): aps is roughly every 4th a3daps view but not an exact subsample and not the same normalisation.'
      % (mp['best_a3daps_index_for_each_aps_angle'], min(mp['best_corr']), max(mp['best_corr'])))
    gk = [v for k, v in Sm.items() if k.startswith('ahi_geometry')][0]
    w('')
    w('**.ahi raw-physics feasibility (header only, nothing loaded):** %d frequency points, df=%.3f MHz, %.1f-%.1f MHz (10-40 GHz confirmed), range resolution %.2f mm, unambiguous range %.2f m vs range gate %.2f-%.2f m and scanner radius %.2f m; '
      'y: %d samples x %.3f mm = %.2f m aperture (%.2f lambda at 40 GHz - marginal for monostatic sampling); x: %d samples, x_inc %.6f over %.3f (x_units=4, offset %.4f) - if radians this is a %.1f deg arc at %.2f mm per step '
      '(lambda/4 at 40 GHz is %.2f mm, so azimuth is well sampled).  This is enough for a raw back-projection / frequency-resolved check of a ~72-degree sector (one .ahi is a single sweep, not the full 360 deg that the 16/64 aps/a3daps views span), '
      'but only 2 scans are available and each is 2.4 GB.  The x-unit interpretation (radians) is inferred, not documented.'
      % (gk['n_freq'], gk['df_MHz'], gk['f_start_MHz'], gk['f_stop_MHz'], gk['range_resolution_mm'], gk['unambiguous_range_m'], gk['range_gate_m'][0], gk['range_gate_m'][1], gk['scanner_radius_m'],
         gk['y_points'], 1e3 * gk['y_inc_m'], gk['vertical_aperture_m'], gk['y_inc_m'] * 1e3 / gk['lambda_min_mm'], gk['x_points'], gk['x_inc'], gk['x_extent'], gk['x_offset'], gk['azimuth_arc_if_x_in_radians_deg'],
         gk['azimuth_step_mm_at_radius_if_radians'], gk['lambda_min_mm'] / 4))
    w('')
    w('## 7. Red flags')
    w('')
    w('1. Few volunteers (~%d groups for %d scans): person-held-out evaluation means ~%d people per fold; any random split is person-leaky.' % (G['K_best'], H['n_scans'], round(G['K_best'] / 5)))
    w('2. Group identity predicts labels: at K=%d, %d groups (%.0f%% of labelled scans) never contain a no-threat scan (mean ~2 threats/scan), %d never contain a threat; only %d groups are mixed (%d at the finer K=%d; at K~200 none of the groups with >=10 scans is mixed, checked during development).'
      % (ty['K'], ty['groups_always_threat(frac0=0)']['n'], 100 * ty['groups_always_threat(frac0=0)']['scans'] / Lb['n_labels'], ty['groups_never_threat(frac0=1)']['n'], ty['groups_mixed']['n'], tf['groups_mixed']['n'], tf['K']))
    w('3. Any-threat is readable from floor-level rows and background level (AUC ~0.9+ on held-out groups): shortcut, source unknown.')
    w('4. The leaderboard (solution) scans are the same people as training; its score is person-leaky by construction.')
    w('5. Every scan is max-normalised: a bright specular object rescales the rest of the image (the scale factor is itself a scan statistic with weak label correlation, AUC %.2f).' % mv['hdr_data_scale_factor']['auc_any_threat'])
    w('6. 4 of 8 sample files requested were not provided (2 scans only); `sample.tar.gz` is not gzip.')
    w('7. Silhouette heights measured from the images (mask top up to ~2.0 m using y_inc x row) exceed typical body height - the vertical origin/scale or arm/hand pose is unclear; treat heights as relative.')
    w('')
    w('## 8. What evaluation this data can support')
    w('')
    w('* Supported: **group-held-out, zone-level** detection metrics with ~%d person-like groups (e.g. 5-fold GroupKFold on `group_id`, ~%d groups/fold; or leave-groups-out), reporting per-zone AUC/AP with bootstrap over groups; '
      'within-group (person-paired) contrasts for training are available because most groups contain both threat and non-threat scans per zone.' % (G['K_best'], round(G['K_best'] / 5)))
    w('* Not supported without caveat: scan-level any-threat/count claims (shortcut), tight confidence intervals (effective sample = groups, not scans), generalisation to new people beyond ~%d volunteers, claims on rare zones (<=130 positives per zone in total, ~7-41 per fold).' % G['K_best'])
    w('* Physics / raw-data work is possible only on the 2 sample scans (.ahi, one sector of ~72 deg).')
    w('')
    w('## 9. Reproduce')
    w('')
    w('`.venv/bin/python -I tools/tsa_audit.py --data data/tsa_hdait --out results/tsa_audit --cache <scratch>/features.npz` (extract pass ~3.5 min; analysis ~4 min; single process, CPU only).  '
      'Outputs: `summary.json`, `person_groups.csv` (scan_id, group_id, dist_to_centroid, group_confidence, silhouette, fine_group_id, split), this file.')
    with open(path, 'w') as f:
        f.write('\n'.join(L) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='data/tsa_hdait')
    ap.add_argument('--out', default='results/tsa_audit')
    ap.add_argument('--cache', default=os.path.join(os.environ.get('TMPDIR', '/tmp'), 'tsa_audit_features.npz'),
                    help='compact feature cache (1-D profiles + scalars only; no images)')
    ap.add_argument('--stage', default='all', choices=['extract', 'analyze', 'all'])
    a = ap.parse_args()
    if a.stage in ('extract', 'all'):
        run_extract(a.data, a.cache)
    if a.stage in ('analyze', 'all'):
        run_analyze(a.data, a.out, a.cache, log=lambda s: print(s, file=sys.stderr))


if __name__ == '__main__':
    main()
