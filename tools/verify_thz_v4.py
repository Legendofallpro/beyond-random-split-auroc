"""Independent check of results/thz_benchmark/results_v4_ensemble.json.

Recomputes from the per-image scores (v4_image_scores.jsonl) and the dataset records, without importing
tools/thz_v4_ensemble.py:
  - per-fold image AUROC for each model and task, using tools.uclm_baseline.auroc (a different implementation);
  - acquisition-level gun AUROC (max over views), with labels rebuilt from the records' item lists;
  - fold integrity: each test image's person belongs to that fold's test people.
Prints the largest absolute difference from the stored values for each check.

    .venv/bin/python -I tools/verify_thz_v4.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools.thz_benchmark import BENIGN, FOLDS, load_records  # noqa: E402
from tools.uclm_baseline import auroc  # noqa: E402

OUT = ROOT / "results/thz_benchmark"
TASKS = {"A1_presence": 0, "A2_threat": 1, "A3_gun": 2}


def main():
    res = json.loads((OUT / "results_v4_ensemble.json").read_text())
    rows = [json.loads(l) for l in (OUT / "v4_image_scores.jsonl").read_text().splitlines()]
    models = list(rows[0]["scores"])
    print(f"{len(rows)} test images; models {models}")

    bad = [r["stem"] for r in rows if r["model"] not in FOLDS[r["fold"]]]
    print("fold integrity: images whose person is not in their fold's test people:", len(bad))

    print("\nper-fold image AUROC recomputed (uclm_baseline.auroc):")
    recomputed = {}
    for m in models:
        for t, col in TASKS.items():
            per = []
            for f in range(5):
                rr = [r for r in rows if r["fold"] == f and r["labels"][t] is not None]
                per.append(auroc(np.array([r["scores"][m][col] for r in rr]), np.array([r["labels"][t] for r in rr])))
            recomputed[(m, t)] = per
            print(f"  {m:9s} {t:12s} {[round(x, 3) for x in per]} mean {np.mean(per):.3f}")

    # acquisition level: labels from the records' item lists
    recs, _, _ = load_records()
    items = defaultdict(set); flag = {}
    for r in recs:
        a = f'{r["model"]}_{r["timestamp"]}'
        items[a] |= {i["item"] for i in r["items"]}; flag[a] = r["exists_flag"]
    by_acq = defaultdict(list)
    for r in rows:
        by_acq[r["acquisition"]].append(r)
    print("\nacquisition-level gun AUROC recomputed (max over views):")
    acq = {}
    for m in models:
        per = []
        for f in range(5):
            s, y = [], []
            for a, rr in by_acq.items():
                if rr[0]["fold"] != f:
                    continue
                it = items[a]
                if flag[a] == "P" and "GA" in it:
                    lab = 1
                elif flag[a] == "P" and it and it <= set(BENIGN):
                    lab = 0
                elif flag[a] == "N" and not any(r["classes"] for r in rr):
                    lab = 0
                else:
                    continue
                s.append(max(r["scores"][m][2] for r in rr)); y.append(lab)
            per.append(auroc(np.array(s), np.array(y)))
        acq[m] = per
        print(f"  {m:9s} {[round(x, 3) for x in per]} mean {np.mean(per):.3f}")

    print("\nstored vs recomputed (max |difference| over folds):")
    for m in models:
        blk = res["models"][m]
        for t in TASKS:
            st = blk["image_tasks"][t]["per_fold_auroc"]
            print(f"  {m:9s} {t:12s} {max(abs(a - b) for a, b in zip(st, recomputed[(m, t)])):.4f}")
        st = blk["Q3_acquisition_gun"]["per_fold_auroc"]
        print(f"  {m:9s} {'acquisition':12s} {max(abs(a - b) for a, b in zip(st, acq[m])):.4f}")

if __name__ == "__main__":
    main()
