#!/usr/bin/env python3
"""Read-only structural integrity audit of the Oviedo HR MMW concealed-weapons dataset.

Dataset root: data/oviedo_mmw/Dataset1-5_HR_MMW_CV_Data/ with five folders
DataSetHandHeld1..5, each holding Train/ and Test/ PNG folders plus
Train_Cases.npy and Test_Cases.npy.

Run from the project root with the project venv, isolated:

    .venv/bin/python -I tools/oviedo_audit_structure.py \
        "data/oviedo_mmw/Dataset1-5_HR_MMW_CV_Data" \
        [--out-dir results/oviedo_audit] [--workers 8] [--manifest /abs/path/manifest.tsv.gz]

What it answers (numbering follows the audit brief):
  1. Filename parsing CV_<Class>_<case>_<index>.png. The class may contain
     underscores, so case and index are taken as the last two tokens. Names that
     do not match are listed.
  2. Whether each file's case appears in the Cases.npy of its own split.
  3. Images per (dataset, split, class, case), the index range per case, and
     whether index equals a closed-form function of case.
  4. Whether the five DataSetHandHeld folders contain the same images. Keys are
     (class, case, index). Each key is compared by sha1 of file bytes and by sha1
     of decoded pixel data.
  5. Exact duplicate groups by pixel hash (and by byte hash) within DataSetHandHeld1
     Train+Test.
  6. Format: PIL mode, size, PNG format, decode failures, and per-class
     mean/std of image pixel means.
  7. Per-(dataset, split, case) image counts across classes (counts only).

Read-only guarantees: the data root is only read (os.listdir, open(..., "rb"),
np.load with allow_pickle=False). Nothing is written under the data root; the
script refuses an --out-dir or --manifest inside it. Only pixel hashes and
per-image statistics are kept in memory, never pixel arrays. Each worker reads
one file at a time, so memory stays bounded.

Outputs: <out-dir>/structure.json and <out-dir>/structure.md. The optional
--manifest writes one row per file (gzip TSV) to a path given by the caller.
"""

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import PIL
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS = [f"DataSetHandHeld{i}" for i in range(1, 6)]
SPLITS = ("Train", "Test")
SPLIT_CASES_FILE = {"Train": "Train_Cases.npy", "Test": "Test_Cases.npy"}
CLASSES = ("Ceramic_Knife", "Flour", "Gun", "Metal_Knife", "NoObject", "Synthetic_Bomb")
CLASS_INDEX = {c: i for i, c in enumerate(CLASSES)}
EXPECTED_W, EXPECTED_H = 81, 162
# CV_<Class>_<case>_<index>.png. Class is letters and underscores only, so the
# two trailing numeric tokens are unambiguous.
NAME_RE = re.compile(r"^CV_(?P<cls>[A-Za-z_]+)_(?P<case>0|[1-9][0-9]*)_(?P<index>0|[1-9][0-9]*)\.png$")
# Packing for composite integer keys. Index stays below 2**20 and case below 1024.
CASE_MUL = 1024
IDX_SHIFT = 20
BLOCK = 200      # images per (class, case)
N_BLOCKS = 50    # index block repeats every 50 cases (see Q3)


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def parse_name(name):
    """Return (class_id, case, index) or (None, reason)."""
    m = NAME_RE.match(name)
    if m is None:
        return None, "regex_mismatch"
    cls = m.group("cls")
    if cls not in CLASS_INDEX:
        return None, "unknown_class"
    return (CLASS_INDEX[cls], int(m.group("case")), int(m.group("index"))), None


def _hash_chunk(task):
    """Worker: read each file once, hash its bytes, decode it, hash its pixels.

    Returns numpy arrays aligned with `names`. Pixel arrays are not returned.
    """
    dir_path, names = task
    n = len(names)
    file_sha = np.zeros(n, dtype="S40")
    pix_sha = np.zeros(n, dtype="S40")
    pix_mean = np.full(n, np.nan)
    pix_std = np.full(n, np.nan)
    width = np.zeros(n, dtype=np.int32)
    height = np.zeros(n, dtype=np.int32)
    decoded = np.zeros(n, dtype=bool)
    modes, formats, errors = Counter(), Counter(), []
    for i, name in enumerate(names):
        try:
            with open(os.path.join(dir_path, name), "rb") as fh:
                raw = fh.read()
        except OSError as exc:
            errors.append((name, f"read {type(exc).__name__}: {exc}"[:200]))
            continue
        file_sha[i] = hashlib.sha1(raw).hexdigest()
        try:
            img = Image.open(io.BytesIO(raw))
            formats[str(img.format)] += 1
            img.load()
            modes[img.mode] += 1
            arr = np.asarray(img)
            h = hashlib.sha1()
            h.update(f"{img.mode}|{arr.shape}|{arr.dtype}".encode())
            h.update(np.ascontiguousarray(arr).tobytes())
            pix_sha[i] = h.hexdigest()
            a = arr.astype(np.float64)
            pix_mean[i] = a.mean()
            pix_std[i] = a.std()
            width[i], height[i] = img.size
            decoded[i] = True
        except Exception as exc:  # any decode failure is recorded, not fatal
            errors.append((name, f"decode {type(exc).__name__}: {exc}"[:200]))
    return {
        "file_sha": file_sha, "pix_sha": pix_sha, "pix_mean": pix_mean, "pix_std": pix_std,
        "width": width, "height": height, "decoded": decoded,
        "modes": modes, "formats": formats, "errors": errors,
    }


def hash_all(root, workers, chunk):
    """List and hash every file in all 10 split folders. Returns (names, arrays, meta)."""
    names_all = []
    ds_parts, split_parts = [], []
    tasks, task_meta = [], []
    for di, ds in enumerate(DATASETS):
        for si, split in enumerate(SPLITS):
            folder = root / ds / split
            names = sorted(os.listdir(folder))  # sorted for a deterministic order
            log(f"listed {ds}/{split}: {len(names)} entries")
            names_all.extend(names)
            ds_parts.append(np.full(len(names), di, np.uint8))
            split_parts.append(np.full(len(names), si, np.uint8))
            for start in range(0, len(names), chunk):
                tasks.append((str(folder), names[start:start + chunk]))
                task_meta.append((di, si))

    parts = defaultdict(list)
    modes, formats, errors = Counter(), Counter(), []
    done, t0 = 0, time.time()
    total = len(names_all)
    log(f"hashing {total} files in {len(tasks)} chunks with {workers} workers")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, res in enumerate(ex.map(_hash_chunk, tasks)):
            for key in ("file_sha", "pix_sha", "pix_mean", "pix_std", "width", "height", "decoded"):
                parts[key].append(res[key])
            modes.update(res["modes"])
            formats.update(res["formats"])
            di, si = task_meta[k]
            errors.extend((di, si, nm, msg) for nm, msg in res["errors"])
            done += len(res["file_sha"])
            if k % 25 == 0 or done == total:
                rate = done / max(time.time() - t0, 1e-9)
                log(f"  hashed {done}/{total} ({rate:,.0f} files/s, {time.time() - t0:,.0f}s)")
    arrays = {k: np.concatenate(v) for k, v in parts.items()}
    arrays["ds"] = np.concatenate(ds_parts)
    arrays["split"] = np.concatenate(split_parts)
    return names_all, arrays, {"modes": modes, "formats": formats, "errors": errors,
                               "hash_seconds": time.time() - t0}


def parse_all(names):
    """Parse every filename. Returns class/case/index columns (-1 where unparseable) and failures."""
    n = len(names)
    cls = np.full(n, -1, np.int16)
    case = np.full(n, -1, np.int32)
    idx = np.full(n, -1, np.int32)
    fails = []
    for i, nm in enumerate(names):
        key, reason = parse_name(nm)
        if reason is not None:
            fails.append((i, reason))
            continue
        cls[i], case[i], idx[i] = key
    return cls, case, idx, fails


def q1_parsing(A, names, fails, cases_present):
    parsed = A["cls"] >= 0
    per_split = {}
    for di, ds in enumerate(DATASETS):
        for si, split in enumerate(SPLITS):
            m = (A["ds"] == di) & (A["split"] == si)
            per_split[f"{ds}/{split}"] = {"files": int(m.sum()), "parsed": int((m & parsed).sum())}
    reasons = Counter(r for _, r in fails)
    examples = [{"dataset": DATASETS[int(A["ds"][i])], "split": SPLITS[int(A["split"][i])],
                 "name": names[i], "reason": r} for i, r in fails[:50]]
    class_counts = {c: int((parsed & (A["cls"] == ci)).sum()) for ci, c in enumerate(CLASSES)}
    return {
        "total_files": len(names),
        "parsed": int(parsed.sum()),
        "unparsed": len(fails),
        "unparsed_reasons": dict(reasons),
        "unparsed_examples": examples,
        "per_dataset_split": per_split,
        "class_counts_all_files": class_counts,
        "case_ranges": {f"{ds}/{sp}": cases_present[(di, si)] for di, ds in enumerate(DATASETS)
                        for si, sp in enumerate(SPLITS)},
    }


def q2_case_agreement(A, case_arrays):
    """Each file's case must be in its own split's Cases.npy."""
    parsed = A["cls"] >= 0
    rows = {}
    total_viol = 0
    for di, ds in enumerate(DATASETS):
        tr = np.asarray(case_arrays[ds]["Train"])
        te = np.asarray(case_arrays[ds]["Test"])
        union = np.union1d(tr, te)
        rows[ds] = {
            "Train_Cases_len": int(tr.size), "Test_Cases_len": int(te.size),
            "Train_Test_overlap": int(np.intersect1d(tr, te).size),
            "Train_Test_union_is_1_to_250": bool(np.array_equal(union, np.arange(1, 251))),
        }
        for si, split in enumerate(SPLITS):
            own = np.asarray(case_arrays[ds][split])
            other = np.asarray(case_arrays[ds][SPLITS[1 - si]])
            m = (A["ds"] == di) & (A["split"] == si) & parsed
            cs = A["case"][m]
            viol = int((~np.isin(cs, own)).sum())
            total_viol += viol
            rows[ds][split] = {
                "files_checked": int(cs.size),
                "violations_case_not_in_own_split_npy": viol,
                "files_whose_case_is_in_other_split_npy": int(np.isin(cs, other).sum()),
                "distinct_cases_in_files": int(np.unique(cs).size),
                "distinct_cases_equal_npy_set": bool(np.array_equal(np.unique(cs), np.unique(own))),
            }
    return {"total_violations": total_viol, "per_dataset": rows}


def q3_counts_and_index(A):
    """Images per (dataset, split, class, case), index range per case, and an index formula check."""
    p = np.nonzero(A["cls"] >= 0)[0]
    ds = A["ds"][p].astype(np.int64)
    sp = A["split"][p].astype(np.int64)
    cls = A["cls"][p].astype(np.int64)
    case = A["case"][p].astype(np.int64)
    ix = A["idx"][p].astype(np.int64)
    cell = ((ds * 2 + sp) * 6 + cls) * CASE_MUL + case
    order = np.lexsort((ix, cell))
    cell_s, ix_s = cell[order], ix[order]
    ucell, starts, counts = np.unique(cell_s, return_index=True, return_counts=True)
    mins = np.minimum.reduceat(ix_s, starts)
    maxs = np.maximum.reduceat(ix_s, starts)
    ccase = ucell % CASE_MUL
    lo_cell = BLOCK * ((ccase - 1) % N_BLOCKS) + 1
    pair = (cell << IDX_SHIFT) + ix
    dup_pairs = int(np.count_nonzero(np.unique(pair, return_counts=True)[1] > 1))
    exact_block = (mins == lo_cell) & (maxs == lo_cell + BLOCK - 1) & (counts == BLOCK)

    count_dist = Counter(int(c) for c in counts)
    # Per-cell count summary.
    per_cell = {"n_cells": int(ucell.size),
                "min": int(counts.min()), "median": float(np.median(counts)), "max": int(counts.max()),
                "count_value_histogram": {str(k): v for k, v in sorted(count_dist.items())}}

    # Formula check: index in [200*((case-1) % 50)+1, +200] for every parsed file.
    lo_row = BLOCK * ((case - 1) % N_BLOCKS) + 1
    formula_viol = int(np.count_nonzero(~((ix >= lo_row) & (ix <= lo_row + BLOCK - 1))))

    # Observed index range per case, pooled over all datasets and splits.
    per_case = {}
    for c in np.unique(case):
        m = case == c
        per_case[str(int(c))] = [int(ix[m].min()), int(ix[m].max())]
    distinct_block_starts_per_case_mod50 = {}
    for r in range(N_BLOCKS):
        cs = [c for c in per_case if (int(c) - 1) % N_BLOCKS == r]
        starts_set = {per_case[c][0] for c in cs}
        distinct_block_starts_per_case_mod50[str(r)] = sorted(starts_set)

    return {
        "images_per_cell": per_cell,
        "cells_with_exactly_200_unique_indices_forming_block": int(exact_block.sum()),
        "duplicate_(cell,index)_pairs": dup_pairs,
        "index_formula_tested": "index in [200*((case-1) mod 50)+1, 200*((case-1) mod 50)+200]",
        "index_formula_violations": formula_viol,
        "per_case_observed_index_range_pooled": per_case,
        "distinct_observed_block_start_by_case_mod50": distinct_block_starts_per_case_mod50,
    }


def q4_cross_dataset(A):
    """Compare the five DataSetHandHeld folders by (class, case, index) key."""
    parsed = A["cls"] >= 0
    key = ((A["cls"][parsed].astype(np.int64) * CASE_MUL + A["case"][parsed]) << IDX_SHIFT) \
        + A["idx"][parsed].astype(np.int64)
    dsv = A["ds"][parsed]
    fsha = A["file_sha"][parsed]
    psha = A["pix_sha"][parsed]
    per = []
    for di in range(len(DATASETS)):
        m = dsv == di
        k = key[m]
        uk, fi = np.unique(k, return_index=True)
        per.append({"uk": uk, "fs": fsha[m][fi], "ps": psha[m][fi],
                    "n_rows": int(k.size), "n_unique_keys": int(uk.size),
                    "dup_keys_within_dataset": int(k.size - uk.size)})

    _, presence = np.unique(np.concatenate([p["uk"] for p in per]), return_counts=True)
    presence_hist = {str(k): int(v) for k, v in sorted(Counter(presence.tolist()).items())}
    unique_keys_all = int(presence.size)

    pairs = {}
    for a in range(len(DATASETS)):
        for b in range(a + 1, len(DATASETS)):
            A_, B_ = per[a], per[b]
            common = np.intersect1d(A_["uk"], B_["uk"], assume_unique=True)
            ia = np.searchsorted(A_["uk"], common)
            ib = np.searchsorted(B_["uk"], common)
            pix_eq = A_["ps"][ia] == B_["ps"][ib]
            byte_eq = A_["fs"][ia] == B_["fs"][ib]
            pairs[f"DS{a + 1}-DS{b + 1}"] = {
                "common_keys": int(common.size),
                "identical_file_bytes": int(byte_eq.sum()),
                "identical_pixels": int(pix_eq.sum()),
                "identical_pixels_but_different_bytes": int((pix_eq & ~byte_eq).sum()),
                "different_pixels": int((~pix_eq).sum()),
            }

    common5 = per[0]["uk"]
    for p in per[1:]:
        common5 = np.intersect1d(common5, p["uk"], assume_unique=True)
    idxs = [np.searchsorted(p["uk"], common5) for p in per]
    all5_bytes = np.ones(common5.size, bool)
    all5_pix = np.ones(common5.size, bool)
    for p, ii in zip(per[1:], idxs[1:]):
        all5_bytes &= per[0]["fs"][idxs[0]] == p["fs"][ii]
        all5_pix &= per[0]["ps"][idxs[0]] == p["ps"][ii]

    return {
        "rows_parsed_per_dataset": {f"DS{i + 1}": p["n_rows"] for i, p in enumerate(per)},
        "unique_keys_per_dataset": {f"DS{i + 1}": p["n_unique_keys"] for i, p in enumerate(per)},
        "duplicate_keys_within_dataset": {f"DS{i + 1}": p["dup_keys_within_dataset"] for i, p in enumerate(per)},
        "unique_keys_across_all_datasets": unique_keys_all,
        "keys_present_in_k_datasets_histogram": presence_hist,
        "keys_present_in_all_5": int(common5.size),
        "keys_in_all_5_with_identical_bytes_across_all_5": int(all5_bytes.sum()),
        "keys_in_all_5_with_identical_pixels_across_all_5": int(all5_pix.sum()),
        "pairwise": pairs,
    }


def _dup_groups(hashes, m_rows, A, label, ds_name, n_examples=20, max_members=12):
    uniq, inv, counts = np.unique(hashes, return_inverse=True, return_counts=True)
    inv = np.asarray(inv).reshape(-1)
    dup_ids = np.nonzero(counts > 1)[0]
    order = np.argsort(inv, kind="stable")
    starts = np.concatenate([[0], np.cumsum(counts)])
    cross_class = cross_case = cross_split = within_case = 0
    group_records = []
    for g in dup_ids:
        mem = m_rows[order[starts[g]:starts[g + 1]]]
        cls = A["cls"][mem]
        cs = A["case"][mem]
        sp = A["split"][mem]
        ncls, ncase, nsp = len(set(cls.tolist())), len(set(cs.tolist())), len(set(sp.tolist()))
        cross_class += int(ncls > 1)
        cross_case += int(ncase > 1)
        cross_split += int(nsp > 1)
        within_case += int(ncase == 1 and ncls == 1)
        group_records.append((int(counts[g]), mem, ncls, ncase, nsp))
    group_records.sort(key=lambda r: (-r[0], int(r[1][0])))
    examples = []
    for size, mem, ncls, ncase, nsp in group_records[:n_examples]:
        members = []
        for r in mem[:max_members]:
            members.append({
                "dataset": ds_name,
                "split": SPLITS[int(A["split"][r])],
                "class": CLASSES[int(A["cls"][r])],
                "case": int(A["case"][r]),
                "index": int(A["idx"][r]),
            })
        examples.append({"group_size": size, "distinct_classes": ncls, "distinct_cases": ncase,
                         "distinct_splits": nsp, "members_shown": len(members), "members": members})
    return {
        "hash_type": label,
        "images_considered": int(m_rows.size),
        "duplicate_groups": int(dup_ids.size),
        "images_in_duplicate_groups": int(counts[dup_ids].sum()) if dup_ids.size else 0,
        "redundant_copies": int((counts[dup_ids] - 1).sum()) if dup_ids.size else 0,
        "largest_group": int(counts.max()) if counts.size else 0,
        "groups_spanning_multiple_classes": cross_class,
        "groups_spanning_multiple_cases": cross_case,
        "groups_spanning_multiple_splits": cross_split,
        "groups_within_one_class_and_one_case": within_case,
        "example_groups_sorted_by_size": examples,
    }


def q5_duplicates_ds1(A):
    """Exact duplicates within DataSetHandHeld1, Train plus Test."""
    m_rows = np.nonzero((A["ds"] == 0) & (A["cls"] >= 0) & A["decoded"])[0]
    return {
        "by_pixel_hash": _dup_groups(A["pix_sha"][m_rows], m_rows, A, "decoded pixels + mode/shape/dtype", "DataSetHandHeld1"),
        "by_file_bytes_hash": _dup_groups(A["file_sha"][m_rows], m_rows, A, "sha1 of file bytes", "DataSetHandHeld1"),
    }


def q6_format(A, meta):
    dec = A["decoded"]
    sizes = Counter()
    wh = A["width"][dec].astype(np.int64) * 100000 + A["height"][dec].astype(np.int64)
    for v, c in zip(*np.unique(wh, return_counts=True)):
        sizes[f"{int(v) // 100000}x{int(v) % 100000}"] = int(c)
    per_class = {}
    for ci, c in enumerate(CLASSES):
        m = dec & (A["cls"] == ci)
        pm, ps = A["pix_mean"][m], A["pix_std"][m]
        per_class[c] = {
            "n_decoded": int(m.sum()),
            "pixel_mean_of_image_means": float(np.mean(pm)) if pm.size else None,
            "std_of_image_means": float(np.std(pm)) if pm.size else None,
            "min_image_mean": float(np.min(pm)) if pm.size else None,
            "max_image_mean": float(np.max(pm)) if pm.size else None,
            "mean_of_image_stds": float(np.mean(ps)) if ps.size else None,
        }
    err_reasons = Counter(msg.split(":", 1)[0] for _, _, _, msg in meta["errors"])
    return {
        "files_total": int(dec.size),
        "decoded_ok": int(dec.sum()),
        "decode_or_read_failures": len(meta["errors"]),
        "failure_kinds": dict(err_reasons),
        "failure_examples": [{"dataset": DATASETS[di], "split": SPLITS[si], "name": nm, "error": msg}
                             for di, si, nm, msg in meta["errors"][:20]],
        "pil_modes": dict(meta["modes"]),
        "pil_formats": dict(meta["formats"]),
        "sizes_width_x_height": sizes,
        "expected_size_width_x_height": f"{EXPECTED_W}x{EXPECTED_H}",
        "files_with_expected_size": int(sizes.get(f"{EXPECTED_W}x{EXPECTED_H}", 0)),
        "per_class_pixel_means": per_class,
    }


def q7_counts_across_classes(A):
    """Per (dataset, split, case): is the image count the same for every class?"""
    p = np.nonzero(A["cls"] >= 0)[0]
    ds = A["ds"][p].astype(np.int64)
    sp = A["split"][p].astype(np.int64)
    cls = A["cls"][p].astype(np.int64)
    case = A["case"][p].astype(np.int64)
    key2 = (ds * 2 + sp) * CASE_MUL + case
    ukey2, inv2 = np.unique(key2, return_inverse=True)
    inv2 = np.asarray(inv2).reshape(-1)
    mat = np.zeros((ukey2.size, len(CLASSES)), np.int64)
    np.add.at(mat, (inv2, cls), 1)
    equal = mat.min(axis=1) == mat.max(axis=1)
    value_hist = Counter(int(v) for v in mat[equal, 0])
    return {
        "dataset_split_case_slices": int(ukey2.size),
        "slices_where_all_6_classes_have_same_count": int(equal.sum()),
        "slices_where_counts_differ_across_classes": int((~equal).sum()),
        "common_count_value_histogram_when_equal": {str(k): v for k, v in sorted(value_hist.items())},
    }


def write_manifest(path, names, A):
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("dataset\tsplit\tclass\tcase\tindex\tname\tfile_sha1\tpixel_sha1\twidth\theight\tdecoded\tpixel_mean\tpixel_std\n")
        for i, nm in enumerate(names):
            c = int(A["cls"][i])
            fh.write("\t".join([
                DATASETS[int(A["ds"][i])], SPLITS[int(A["split"][i])],
                CLASSES[c] if c >= 0 else "", str(int(A["case"][i])), str(int(A["idx"][i])), nm,
                A["file_sha"][i].decode(), A["pix_sha"][i].decode(),
                str(int(A["width"][i])), str(int(A["height"][i])), str(int(A["decoded"][i])),
                f"{A['pix_mean'][i]:.6f}", f"{A['pix_std'][i]:.6f}",
            ]) + "\n")


def render_md(S):
    q1, q2, q3, q4, q5, q6, q7 = (S[k] for k in (
        "q1_filename_parsing", "q2_case_agreement", "q3_counts_and_index", "q4_cross_dataset",
        "q5_duplicates_ds1", "q6_format", "q7_counts_across_classes"))
    lines = [
        "# Oviedo HR MMW structural audit (read-only)",
        "",
        f"Generated by `{S['meta']['script']}` on {S['meta']['generated_utc']}. "
        f"Runtime {S['meta']['runtime_seconds']:.0f}s with {S['meta']['workers']} workers. "
        "Full numbers are in `structure.json`.",
        "",
        "## 1. Filename parsing",
        f"- Files: {q1['total_files']:,}; parsed: {q1['parsed']:,}; unparsed: {q1['unparsed']}.",
        f"- Class counts (all files): " + ", ".join(f"{k} {v:,}" for k, v in q1["class_counts_all_files"].items()) + ".",
        "",
        "## 2. Case vs split Cases.npy",
        f"- Violations (case not in own split's npy): **{q2['total_violations']}**.",
    ]
    for ds in DATASETS:
        d = q2["per_dataset"][ds]
        lines.append(f"- {ds}: Train_Cases len {d['Train_Cases_len']}, Test_Cases len {d['Test_Cases_len']}, "
                     f"overlap {d['Train_Test_overlap']}, union = 1..250: {d['Train_Test_union_is_1_to_250']}; "
                     f"Train cases {d['Train']['distinct_cases_in_files']} / Test cases {d['Test']['distinct_cases_in_files']}.")
    pc = q3["images_per_cell"]
    lines += [
        "",
        "## 3. Images per (class, case) and index",
        f"- Cells (dataset, split, class, case): {pc['n_cells']:,}; images per cell min/median/max = "
        f"{pc['min']}/{pc['median']:g}/{pc['max']}.",
        f"- Cells that are exactly 200 unique indices forming the block: {q3['cells_with_exactly_200_unique_indices_forming_block']:,} of {pc['n_cells']:,}.",
        f"- Duplicate (cell, index) pairs: {q3['duplicate_(cell,index)_pairs']}.",
        f"- Index formula `{q3['index_formula_tested']}`: violations **{q3['index_formula_violations']}**.",
        "",
        "## 4. Cross-dataset comparison (DataSetHandHeld1..5)",
        f"- Unique (class, case, index) keys across all five: {q4['unique_keys_across_all_datasets']:,}.",
        f"- Presence histogram (datasets per key): {q4['keys_present_in_k_datasets_histogram']}.",
        f"- Keys in all five: {q4['keys_present_in_all_5']:,}; identical file bytes across all five: "
        f"{q4['keys_in_all_5_with_identical_bytes_across_all_5']:,}; identical pixels across all five: "
        f"{q4['keys_in_all_5_with_identical_pixels_across_all_5']:,}.",
        "",
        "| pair | common keys | identical bytes | identical pixels | pixels equal, bytes differ |",
        "|---|---|---|---|---|",
    ]
    for pair, v in q4["pairwise"].items():
        lines.append(f"| {pair} | {v['common_keys']:,} | {v['identical_file_bytes']:,} | "
                     f"{v['identical_pixels']:,} | {v['identical_pixels_but_different_bytes']:,} |")
    p5, b5 = q5["by_pixel_hash"], q5["by_file_bytes_hash"]
    lines += [
        "",
        "## 5. Exact duplicates within DataSetHandHeld1 (Train+Test)",
        f"- By pixel hash: {p5['duplicate_groups']:,} duplicate groups, {p5['images_in_duplicate_groups']:,} images in them, "
        f"{p5['redundant_copies']:,} redundant copies; largest group {p5['largest_group']}.",
        f"- Groups spanning >1 class: {p5['groups_spanning_multiple_classes']:,}; >1 case: "
        f"{p5['groups_spanning_multiple_cases']:,}; >1 split: {p5['groups_spanning_multiple_splits']:,}; "
        f"within one class and one case: {p5['groups_within_one_class_and_one_case']:,}.",
        f"- By file-bytes hash: {b5['duplicate_groups']:,} groups, {b5['redundant_copies']:,} redundant copies.",
        "",
        "## 6. Format",
        f"- Decoded OK: {q6['decoded_ok']:,} of {q6['files_total']:,}; failures: {q6['decode_or_read_failures']}.",
        f"- PIL modes: {q6['pil_modes']}; formats: {q6['pil_formats']}.",
        f"- Size (WxH) counts: {q6['sizes_width_x_height']}; files at 81x162: {q6['files_with_expected_size']:,}.",
        "- Per-class mean/std of image pixel means: " + "; ".join(
            f"{c} {v['pixel_mean_of_image_means']:.2f}/{v['std_of_image_means']:.2f}"
            for c, v in q6["per_class_pixel_means"].items()) + ".",
        "",
        "## 7. Per-case counts across classes",
        f"- Dataset/split/case slices: {q7['dataset_split_case_slices']:,}; all six classes have equal counts in "
        f"{q7['slices_where_all_6_classes_have_same_count']:,}; counts differ in {q7['slices_where_counts_differ_across_classes']:,}.",
        f"- Common count value when equal: {q7['common_count_value_histogram_when_equal']}.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Read-only structural audit of the Oviedo HR MMW dataset.")
    ap.add_argument("data_root", help="path to Dataset1-5_HR_MMW_CV_Data (read only)")
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT / "results" / "oviedo_audit"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=2000, help="files per worker task")
    ap.add_argument("--manifest", default=None,
                    help="optional gzip TSV with one row per file, written outside the data root")
    args = ap.parse_args(argv)

    root = Path(args.data_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    targets = [out_dir] + ([Path(args.manifest).resolve()] if args.manifest else [])
    for t in targets:
        if t == root or root in t.parents:
            sys.exit(f"refusing to write inside the data root: {t}")
    if not root.is_dir():
        sys.exit(f"data root not found: {root}")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    case_arrays = {ds: {sp: np.load(root / ds / SPLIT_CASES_FILE[sp], allow_pickle=False)
                        for sp in SPLITS} for ds in DATASETS}

    names, A, meta = hash_all(root, args.workers, args.chunk)
    cls, case, idx, fails = parse_all(names)
    A["cls"], A["case"], A["idx"] = cls, case, idx
    log(f"parsed {len(names)} names; {len(fails)} unparsed")

    cases_present = {}
    for di in range(len(DATASETS)):
        for si in range(len(SPLITS)):
            m = (A["ds"] == di) & (A["split"] == si) & (cls >= 0)
            u = np.unique(case[m])
            cases_present[(di, si)] = {"min": int(u.min()) if u.size else None,
                                       "max": int(u.max()) if u.size else None,
                                       "distinct": int(u.size)}

    S = {"meta": {
        "script": "tools/oviedo_audit_structure.py",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "data_root": "data/oviedo_mmw/Dataset1-5_HR_MMW_CV_Data",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "workers": args.workers,
        "hash_seconds": round(meta["hash_seconds"], 1),
        "runtime_seconds": round(time.time() - t_start, 1),
        "classes": list(CLASSES),
        "expected_size_WxH": [EXPECTED_W, EXPECTED_H],
    }}
    S["q1_filename_parsing"] = q1_parsing(A, names, fails, cases_present)
    log("Q1 done")
    S["q2_case_agreement"] = q2_case_agreement(A, case_arrays)
    log("Q2 done")
    S["q3_counts_and_index"] = q3_counts_and_index(A)
    log("Q3 done")
    S["q4_cross_dataset"] = q4_cross_dataset(A)
    log("Q4 done")
    S["q5_duplicates_ds1"] = q5_duplicates_ds1(A)
    log("Q5 done")
    S["q6_format"] = q6_format(A, meta)
    log("Q6 done")
    S["q7_counts_across_classes"] = q7_counts_across_classes(A)
    log("Q7 done")

    S["meta"]["runtime_seconds"] = round(time.time() - t_start, 1)
    json_path = out_dir / "structure.json"
    md_path = out_dir / "structure.md"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(S, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(render_md(S))
    log(f"wrote {json_path}")
    log(f"wrote {md_path}")

    if args.manifest:
        write_manifest(Path(args.manifest).resolve(), names, A)
        log(f"wrote manifest {args.manifest}")


if __name__ == "__main__":
    main()
