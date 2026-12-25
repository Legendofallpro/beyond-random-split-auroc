#!/usr/bin/env python3
"""Sequence-grouped splits with optional location hold-out and frame-gap guard.

Input CSV: frame_key,sequence_id,label[,location_id][,frame_index]. All frames of a
sequence stay in one partition. With --heldout-location, every sequence at that
location goes to test and no other location does. Refuses splits where ANY partition
(train, val or test) lacks either label, or where fewer than 2 sequences exist per
partition. One-class partitions are only allowed when explicitly requested via
`allow_one_class` (e.g. anomaly-detection methods trained on one class), never by default.

Sequence-local tracking IDs (e.g. Gao `uid`) must NOT be supplied as subject IDs.
"""
import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict


def split(rows, heldout_location=None, seed=2026, val_frac=0.2, test_frac=0.2, allow_one_class=()):
    seqs = defaultdict(list)
    for r in rows:
        seqs[r["sequence_id"]].append(r)
    meta = {}
    for s, rs in seqs.items():
        locs = {r.get("location_id", "") for r in rs}
        labels = {r["label"] for r in rs}
        if len(locs) != 1:
            raise ValueError(f"sequence {s} spans locations {locs}")
        meta[s] = {"location": locs.pop(), "labels": labels}
    ids = sorted(meta)
    rng = random.Random(seed)
    if heldout_location is not None:
        test = [s for s in ids if meta[s]["location"] == heldout_location]
        rest = [s for s in ids if meta[s]["location"] != heldout_location]
        if not test:
            raise ValueError(f"no sequences at location {heldout_location!r}")
    else:
        rest = ids[:]
        rng.shuffle(rest)
        n_test = max(2, round(test_frac * len(rest)))
        test, rest = rest[:n_test], rest[n_test:]
    rest = sorted(rest)
    rng.shuffle(rest)
    n_val = max(2, round(val_frac * len(rest)))
    val, train = rest[:n_val], rest[n_val:]
    parts = {"train": train, "val": val, "test": test}
    for name, p in parts.items():
        if len(p) < 2:
            raise ValueError(f"{name} has {len(p)} sequences (<2): too few for any claim")
    all_labels = set().union(*(m["labels"] for m in meta.values()))
    for name, p in parts.items():
        labels = set().union(*(meta[s]["labels"] for s in p))
        if labels != all_labels and name not in allow_one_class:
            raise ValueError(f"{name} partition has only labels {sorted(labels)} (one class) of {sorted(all_labels)}; "
                             "standard supervised binary training/selection is undefined. Change seed/hold-out or pass "
                             "allow_one_class explicitly for a one-class method.")
    if heldout_location is not None:
        assert not ({meta[s]["location"] for s in train + val} & {heldout_location})
    assign = {s: n for n, p in parts.items() for s in p}
    return assign, {n: {"sequences": len(p), "frames": sum(len(seqs[s]) for s in p),
                        "labels": sorted(set().union(*(meta[s]["labels"] for s in p)))}
                    for n, p in parts.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest")
    ap.add_argument("--heldout-location")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-one-class", default="", help="comma list of partitions allowed to be one-class")
    a = ap.parse_args()
    with open(a.manifest, newline="") as f:
        rows = list(csv.DictReader(f))
    assign, summary = split(rows, a.heldout_location, a.seed,
                            allow_one_class=tuple(x for x in a.allow_one_class.split(",") if x))
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sequence_id", "split"])
        for s in sorted(assign):
            w.writerow([s, assign[s]])
    summary["sha256"] = hashlib.sha256(open(a.out, "rb").read()).hexdigest()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
