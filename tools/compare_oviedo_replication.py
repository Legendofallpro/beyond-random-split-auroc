"""Compare the Oviedo v1 replication (results/oviedo_replication/results_v1.json) with the original
(results/oviedo_benchmark/results_v1.json). Written before the replication finished.

MPS training is not bit-reproducible, so numbers are compared against the project's preregistered minimum
interpretable difference: 0.03 AUROC / accuracy, 5 pp for rates. Pass requires
  (1) every preregistered decision identical (Q1 bands, Q2 shape-adds and its three conditions, Q3 complex-adds), and
  (2) every mean-fold and pooled metric within tolerance.
Per-fold differences are reported (largest per model) but not used for pass/fail.
It also recomputes the decisions from the replication's own per-fold numbers, as a check on its decision block.

    .venv/bin/python -I tools/compare_oviedo_replication.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TOL_AUC, TOL_RATE = 0.03, 0.05
RATES = {"op_test_sensitivity", "op_far_flour", "op_far_noobject"}


def band(a):
    return "promising" if a >= 0.90 else "uncertain" if a >= 0.70 else "not supported"


def main():
    o = json.loads((ROOT / "results/oviedo_benchmark/results_v1.json").read_text())
    r = json.loads((ROOT / "results/oviedo_replication/results_v1.json").read_text())
    issues, rows = [], []
    if not r.get("full_run"):
        issues.append("replication is not a full run")
    for m in o["models"]:
        om, rm = o["models"][m], r["models"][m]
        for k, ov in om["mean_fold"].items():
            rv = rm["mean_fold"][k]
            tol = TOL_RATE if k in RATES else TOL_AUC
            rows.append((m, f"mean_fold.{k}", ov, rv))
            if abs(ov - rv) > tol:
                issues.append(f"{m} mean_fold.{k}: original {ov:.4f} vs replication {rv:.4f} (tol {tol})")
        for t in ("T1", "T2", "T3"):
            ov, rv = om["pooled"][t]["auroc"], rm["pooled"][t]["auroc"]
            rows.append((m, f"pooled.{t}", ov, rv))
            if abs(ov - rv) > TOL_AUC:
                issues.append(f"{m} pooled.{t}: {ov:.4f} vs {rv:.4f}")
            if om["band"][t] != rm["band"][t]:
                issues.append(f"{m} band {t}: {om['band'][t]} vs {rm['band'][t]}")
        pf = max(abs(om["folds"][k]["auroc_T1"] - rm["folds"][k]["auroc_T1"]) for k in om["folds"])
        print(f"{m:16s} T1 mean-fold {om['mean_fold']['auroc_T1']:.4f} -> {rm['mean_fold']['auroc_T1']:.4f}   largest per-fold T1 diff {pf:.4f}")

    od, rd = o["decisions"], r["decisions"]
    for q in ("q2_shape_adds", "q3_complex_adds"):
        for k, ov in od[q].items():
            if isinstance(ov, (bool, str)) and rd[q].get(k) != ov:
                issues.append(f"decision {q}.{k}: original {ov!r} vs replication {rd[q].get(k)!r}")
    for m, v in od["q1_bands_T1_mean_fold"].items():
        if rd["q1_bands_T1_mean_fold"][m]["band"] != v["band"]:
            issues.append(f"Q1 band {m}: {v['band']} vs {rd['q1_bands_T1_mean_fold'][m]['band']}")

    # recompute the replication's decisions from its own per-fold numbers
    M = r["models"]
    t1 = {m: np.mean([M[m]["folds"][k]["auroc_T1"] for k in M[m]["folds"]]) for m in M}
    val = {inp: M[f"M1_{inp}"]["mean_fold"]["val_auroc_T1"]
           for inp in ("magnitude", "complex")}
    best = "complex" if val["complex"] >= val["magnitude"] else "magnitude"     # same tie rule as the benchmark
    m1, cstd, cshuf = t1[f"M1_{best}"], t1[f"Cstd_{best}"], t1[f"Cshuf_{best}"]
    folds = list(M["M0"]["folds"])
    n_better = sum(M[f"M1_{best}"]["folds"][k]["auroc_T1"] > M["M0"]["folds"][k]["auroc_T1"] for k in folds)
    c1 = (m1 - t1["M0"]) >= 0.05 - 1e-12 and n_better >= 4      # prereg Q2: mean gain >= 0.05 and better in >= 4 of 5 folds
    c2 = abs(m1 - cstd) <= 0.05 + 1e-12
    c3 = (m1 - cshuf) >= 0.10 - 1e-12
    shape = bool(c1 and c2 and c3)
    comp = t1["M1_complex"] - t1["M1_magnitude"]
    nc = sum(M["M1_complex"]["folds"][k]["auroc_T1"] > M["M1_magnitude"]["folds"][k]["auroc_T1"] for k in folds)
    complex_adds = bool(comp >= 0.03 - 1e-12 and nc >= 4)
    print(f"recomputed: best input {best}; M1-M0 {m1 - t1['M0']:+.4f}, better in {n_better}/5; |M1-Cstd| {abs(m1 - cstd):.4f}; "
          f"M1-Cshuf {m1 - cshuf:+.4f} -> shape_adds {shape}; complex-magnitude {comp:+.4f} ({nc}/5) -> complex_adds {complex_adds}")
    if shape != rd["q2_shape_adds"]["shape_adds"]:
        issues.append(f"recomputed shape_adds {shape} vs replication's own {rd['q2_shape_adds']['shape_adds']}")
    if complex_adds != rd["q3_complex_adds"]["complex_adds"]:
        issues.append(f"recomputed complex_adds {complex_adds} vs replication's own {rd['q3_complex_adds']['complex_adds']}")
    if any(band(t1[m]) != rd["q1_bands_T1_mean_fold"][m]["band"] for m in t1):
        issues.append("recomputed Q1 bands disagree with the replication's own decision block")

    out = ROOT / "results/oviedo_replication/comparison.json"
    out.write_text(json.dumps({"tolerance": {"auroc_or_accuracy": TOL_AUC, "rates": TOL_RATE}, "passed": not issues,
                               "issues": issues, "rows": [dict(model=a, metric=b, original=c, replication=d) for a, b, c, d in rows]}, indent=1))
    print(f"compared {len(rows)} metrics; wrote {out.relative_to(ROOT)}")
    if issues:
        print("REPLICATION DIFFERS:")
        for i in issues:
            print("  " + i)
        sys.exit(1)
    print("REPLICATED (all decisions identical; all metrics within tolerance)")


if __name__ == "__main__":
    main()
