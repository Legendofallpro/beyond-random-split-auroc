#!/usr/bin/env python3
"""Audit Liang/Xue/Li active THz dataset (THZ_dataset_det_VOC) without training.

Filename grammar from upstream README (LingLIx/THz_Dataset, gh-pages):
  {S|D|T}_{P|N}_{model}_{(item_dir_pos)...}_{front|back}_{MMDDhhmmss}.jpg
`model` (M1..M6, F1..F4) is documented as "male/female size N"; whether each is ONE
distinct person is UNVERIFIED (paper: 4 male + 6 female; README: 6 male + 4 female).
front/back images sharing model+timestamp are one acquisition and must never be split.

Data was NOT downloaded at time of writing (no license stated; see DATA_RIGHTS.md).
Usage once cleared: python tools/thz_audit.py /path/THZ_dataset_det_VOC --out results/thz_audit
Writes only metadata (no pixels) to --out.
"""
import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

ITEMS = {"GA", "KK", "SS", "MD", "CK", "WB", "KC", "CP", "CL", "LW"}
# "UN" appears in the upstream class table ("Unknown", 289 boxes) but is NOT a filename item
# code and its meaning is undocumented: count it separately, never map it to a weapon class.
UNKNOWN = "UN"
DIRS = {"F", "V", "L", "R"}
POSITIONS = {"LA", "RA", "S", "C", "B", "W", "N", "LT", "RT", "LL", "RL"}
MODELS = {f"M{i}" for i in range(1, 7)} | {f"F{i}" for i in range(1, 5)}
COUNT = {"S": 1, "D": 2, "T": 3}


def parse_name(stem):
    t = stem.split("_")
    if len(t) < 5 or t[0] not in COUNT or t[1] not in {"P", "N"} or t[2] not in MODELS:
        raise ValueError(f"unparseable name {stem}")
    if t[-2] not in {"front", "back"} or not re.fullmatch(r"\d{10}", t[-1]):
        raise ValueError(f"bad view/timestamp in {stem}")
    body = t[3:-2]
    if len(body) % 3:
        raise ValueError(f"item triplets malformed in {stem}")
    items = []
    for i in range(0, len(body), 3):
        name, d, pos = body[i:i + 3]
        if name not in ITEMS or d not in DIRS or pos not in POSITIONS:
            raise ValueError(f"bad item triplet {body[i:i+3]} in {stem}")
        items.append({"item": name, "direction": d, "position": pos})
    # Real data contradicts the README here (e.g. "S" with two item triplets), so the count token is
    # kept as a raw field and mismatches are reported, not treated as parse errors.
    return {"stem": stem, "count": COUNT[t[0]], "count_token_matches": len(items) == COUNT[t[0]],
            "n_items_in_name": len(items), "exists_flag": t[1], "model": t[2],
            "gender_token": t[2][0], "items": items, "view": t[-2], "timestamp": t[-1],
            "acquisition_id": f"{t[2]}_{t[-1]}"}


def parse_voc(path):
    root = ET.parse(path).getroot()
    size = root.find("size")
    wh = (int(size.findtext("width")), int(size.findtext("height"))) if size is not None else None
    objs = []
    for o in root.iter("object"):
        b = o.find("bndbox")
        box = [float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
        objs.append({"name": o.findtext("name"), "box": box})
    return wh, objs


class Records(list):
    """Parsed records plus images that have no annotation file."""
    orphan_images = ()


def audit(root):
    root = Path(root)
    recs, errors = Records(), []
    xml_stems = {x.stem for x in (root / "Annotations").glob("*.xml")}
    recs.orphan_images = sorted(j.stem for j in (root / "JPEGImages").glob("*.jpg") if j.stem not in xml_stems)
    for xml in sorted((root / "Annotations").glob("*.xml")):
        try:
            r = parse_name(xml.stem)
            r["size"], r["objects"] = parse_voc(xml)
        except Exception as e:  # report, never silently drop
            errors.append(f"{xml.name}: {e}")
            continue
        img = root / "JPEGImages" / f"{xml.stem}.jpg"
        r["sha256"] = hashlib.sha256(img.read_bytes()).hexdigest() if img.exists() else None
        recs.append(r)
    return recs, errors


def box_problem(box, size):
    """None if valid, else 'non_finite', 'inverted_or_empty' or 'out_of_bounds' (VOC 1-based inclusive allowed)."""
    x0, y0, x1, y1 = box
    if not all(v == v and abs(v) != float("inf") for v in box):
        return "non_finite"
    if x1 <= x0 or y1 <= y0:
        return "inverted_or_empty"
    if size and (x0 < 0 or y0 < 0 or x1 > size[0] + 1 or y1 > size[1] + 1):
        return "out_of_bounds"
    return None


def summarize(recs, errors, orphan_images=None):
    if orphan_images is None:
        orphan_images = getattr(recs, "orphan_images", ())
    s = {"images": len(recs), "parse_errors": errors[:50], "n_parse_errors": len(errors)}
    s["orphan_images"] = list(orphan_images)
    names = Counter(o["name"] for r in recs for o in r["objects"])
    s["unknown_UN_boxes"] = names.get(UNKNOWN, 0)
    s["unrecognized_box_classes"] = {k: v for k, v in names.items() if k not in ITEMS and k != UNKNOWN}
    probs = Counter()
    examples = []
    for r in recs:
        for o in r["objects"]:
            pb = box_problem(o["box"], r["size"])
            if pb:
                probs[pb] += 1
                if len(examples) < 50:
                    examples.append({"stem": r["stem"], "name": o["name"], "box": o["box"], "problem": pb})
    s["invalid_boxes"] = {k: probs.get(k, 0) for k in ("non_finite", "inverted_or_empty", "out_of_bounds")}
    s["invalid_box_examples"] = examples
    s["box_class_not_in_filename"] = [r["stem"] for r in recs
                                      if {o["name"] for o in r["objects"]} - {i["item"] for i in r["items"]} - {UNKNOWN}][:50]
    s["per_model_images"] = dict(sorted(Counter(r["model"] for r in recs).items()))
    s["count_token_mismatches"] = dict(Counter(f'{r["stem"].split("_")[0]}:{r["n_items_in_name"]}'
                                               for r in recs if not r["count_token_matches"]))
    s["sizes"] = {str(k): v for k, v in Counter(tuple(r["size"]) if r["size"] else None for r in recs).items()}
    s["box_classes"] = dict(Counter(o["name"] for r in recs for o in r["objects"]).most_common())
    s["filename_item_classes"] = dict(Counter(i["item"] for r in recs for i in r["items"]).most_common())
    s["images_without_boxes"] = sum(not r["objects"] for r in recs)
    # filename says N (no item) but boxes present, or P with no boxes
    s["flag_box_disagreements"] = [r["stem"] for r in recs if (r["exists_flag"] == "N") == bool(r["objects"])][:50]
    acq = defaultdict(set)
    for r in recs:
        acq[r["acquisition_id"]].add(r["view"])
    s["acquisitions"] = len(acq)
    s["acquisitions_view_counts"] = dict(Counter(len(v) for v in acq.values()))
    h = defaultdict(list)
    for r in recs:
        if r["sha256"]:
            h[r["sha256"]].append(r["stem"])
    dups = [v for v in h.values() if len(v) > 1]
    s["exact_duplicate_groups"] = len(dups)
    s["cross_model_duplicate_groups"] = sum(len({parse_name(x)["model"] for x in v}) > 1 for v in dups)
    s["missing_images"] = sum(r["sha256"] is None for r in recs)
    return s


def identity_disjoint_split(recs, test_models, val_models):
    """Assign by model token; all views/acquisitions of a model share a partition."""
    if set(test_models) & set(val_models):
        raise ValueError("test and val models overlap")
    out = {}
    for r in recs:
        m = r["model"]
        out[r["stem"]] = "test" if m in test_models else "val" if m in val_models else "train"
    by_part = defaultdict(set)
    for r in recs:
        by_part[out[r["stem"]]].add(r["model"])
    assert not (by_part["train"] & by_part["test"]) and not (by_part["val"] & by_part["test"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    recs, errors = audit(a.root)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summarize(recs, errors), indent=2))
    (out / "records.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
    print(json.dumps(summarize(recs, errors), indent=2)[:4000])


if __name__ == "__main__":
    main()
