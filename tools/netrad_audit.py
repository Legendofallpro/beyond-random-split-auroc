"""Audit of the UCL Shenley 2016 NetRAD micro-Doppler release (Prof. M. Ritchie, received 2026-11-11).
Reads data/ucl_netrad/shenley_2016_spectrograms.h5 with tools/h5min.py (no h5py). Writes numbers only:
results/netrad_audit/summary.json and a float32 cache cache/netrad/spectrograms.npz (git-ignored).

    .venv/bin/python -I tools/netrad_audit.py
"""
import collections, csv, hashlib, io, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools.h5min import H5File

H5 = ROOT / "data/ucl_netrad/shenley_2016_spectrograms.h5"
f = H5File(H5)
man_txt = f.read("/manifest_csv").decode("utf-8")
rows = list(csv.DictReader(io.StringIO(man_txt, newline="")))
ext = ROOT.parent / "spectrogram_manifest_draft.csv"
S = {"n_rows": len(rows), "embedded_manifest_equals_standalone": ext.exists() and ext.read_text(encoding="utf-8", newline="") == man_txt}
ids = f.keys("/spectrograms")
S["n_spectrogram_datasets"] = len(ids)
S["ids_match_manifest"] = sorted(r["sample_id"] for r in rows) == ids

def cnt(*keys):
    c = collections.Counter(tuple(r[k] for k in keys) for r in rows)
    return {"|".join(k): v for k, v in sorted(c.items())}
S["by_node"] = cnt("node"); S["by_person"] = cnt("source_person_id"); S["by_class"] = cnt("carry_class")
S["by_group"] = cnt("condition_group", "carry_description")
S["by_person_group_node_min_max"] = [min(cnt("source_person_id", "condition_group", "node").values()), max(cnt("source_person_id", "condition_group", "node").values())]
S["short_groups"] = {k: v for k, v in cnt("source_person_id", "condition_group", "node").items() if v != 10}
S["label_basis"] = cnt("label_basis"); S["qc_flags"] = cnt("qc_flags"); S["subject_candidate"] = cnt("source_person_id", "workbook_subject_candidate")

# metadata
meta = {}
for node in f.keys("/metadata"):
    for p in f.keys(f"/metadata/{node}"):
        g = f"/metadata/{node}/{p}"
        m = {}
        for k in f.keys(g):
            a = np.asarray(f.read(f"{g}/{k}"), float).ravel()
            m[k] = {"n": int(a.size), "first": float(a[0]), "last": float(a[-1]), "step": float(np.median(np.diff(a))) if a.size > 1 else None} if a.size > 4 else a.tolist()
        meta[f"{node}/{p}"] = m
S["metadata"] = meta

# arrays
W = 647
X = np.zeros((len(rows), 121, W), np.float32); nt = np.zeros(len(rows), np.int32)
hashes, bad, stats = {}, [], []
for i, r in enumerate(rows):
    a = f.read("/spectrograms/" + r["sample_id"])
    if a.shape != (int(r["n_doppler_bins"]), int(r["n_time_bins"])) or a.dtype != np.float64:
        bad.append((r["sample_id"], a.shape))
    h = hashlib.sha256(a.tobytes()).hexdigest()
    hashes.setdefault(h, []).append(r["sample_id"])
    X[i, :, :a.shape[1]] = a; nt[i] = a.shape[1]
    stats.append((float(a.min()), float(a.max()), float(np.median(a)), bool(np.isfinite(a).all()),
                  float((a == a.min()).mean()), int(np.argmax(a.mean(1)))))
st = np.array([s[:3] for s in stats])
S["shape_or_dtype_mismatches"] = bad
S["duplicate_arrays"] = [v for v in hashes.values() if len(v) > 1]
S["all_finite"] = all(s[3] for s in stats)
S["value_min_range"] = [float(st[:, 0].min()), float(st[:, 0].max())]
S["value_max_range"] = [float(st[:, 1].min()), float(st[:, 1].max())]
S["median_range"] = [float(st[:, 2].min()), float(st[:, 2].max())]
S["n_time_bins"] = {str(k): int(v) for k, v in sorted(collections.Counter(nt.tolist()).items())}
S["frac_at_floor_mean"] = float(np.mean([s[4] for s in stats]))
S["peak_doppler_bin_hist"] = {str(k): v for k, v in sorted(collections.Counter(s[5] for s in stats).items())}
(ROOT / "results/netrad_audit/summary.json").write_text(json.dumps(S, indent=1))
np.savez_compressed(ROOT / "cache/netrad/spectrograms.npz", X=X, n_time=nt,
                    sample_id=np.array([r["sample_id"] for r in rows]), node=np.array([r["node"] for r in rows]),
                    person=np.array([r["source_person_id"] for r in rows]), group=np.array([r["condition_group"] for r in rows]),
                    cell=np.array([int(r["mat_cell_index_1based"]) for r in rows]),
                    rifle=np.array([int(r["fake_rifle"]) for r in rows]), rucksack=np.array([int(r["rucksack"]) for r in rows]))
for k in ("n_rows", "embedded_manifest_equals_standalone", "n_spectrogram_datasets", "ids_match_manifest", "by_node", "by_person", "by_class", "by_group",
          "short_groups", "label_basis", "qc_flags", "subject_candidate", "shape_or_dtype_mismatches", "all_finite", "value_min_range", "value_max_range",
          "median_range", "n_time_bins", "frac_at_floor_mean", "peak_doppler_bin_hist"):
    print(k, ":", S[k])
print("duplicates:", len(S["duplicate_arrays"]), S["duplicate_arrays"][:5])
for k in ("N1/P01", "N2/P01", "N3/P02"):
    print(k, json.dumps(meta[k])[:900])
