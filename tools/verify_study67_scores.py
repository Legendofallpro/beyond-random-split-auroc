#!/usr/bin/env python3
"""Independent, score-only audit of Studies 6/7. No simulator or learner imports.

On the pod after both evaluations: export-metadata. Then copy result directories
back and run verify locally. This reads only small NPZ metadata/score members;
it never simulates scenes, trains models, changes thresholds, or selects designs.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

CLASSES = ("none", "rifle", "shotgun", "umbrella", "crutch", "tripod", "laptop", "water_bottle")
MODES = ("front_vertical", "front_diagonal", "side_leg")
CONFIGS = tuple(f"{b}_D{d}_{sc}" for sc in ("outdoor", "indoor") for b in ("94G", "250G") for d in ("0.5", "1"))
RANGES = ("25", "15", "8")
LEARNERS = ("image_L1", "image_L2")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def auc(scores, labels):
    """Pairwise probability, including half credit for ties (not rank-sum code)."""
    s, y = np.asarray(scores), np.asarray(labels, dtype=bool)
    pos, neg = s[y], s[~y]
    if not len(pos) or not len(neg):
        raise ValueError("AUROC needs both classes")
    return float(((pos[:, None] > neg).sum() + 0.5 * (pos[:, None] == neg).sum()) / (len(pos) * len(neg)))


def target(names, task):
    return np.isin(names, ("rifle", "shotgun")) if task == "T1" else names != "none"


def metrics(scores, task, modes):
    sv, st, sm = scores
    nv, nt = np.repeat(CLASSES, 60), np.repeat(CLASSES, 100)
    yv, yt = target(nv, task), target(nt, task)
    # Explicit linear interpolation at the 10th percentile of validation positives.
    v = np.sort(sv[yv]); q = (len(v) - 1) * 0.1
    lo = int(np.floor(q)); frac = q - lo
    threshold = float(v[lo] + frac * (v[min(lo + 1, len(v) - 1)] - v[lo]))
    fa = {c: float(np.mean(st[nt == c] >= threshold)) for c in CLASSES if not target(np.array([c]), task)[0]}
    a, masked = auc(st, yt), auc(sm, yt)
    sensitivity = float(np.mean(st[yt] >= threshold))
    result = dict(val_auroc=auc(sv, yv), auroc=a, leakage_masked_auroc=masked,
                  val_threshold=threshold, test_sensitivity_at_val_threshold=sensitivity,
                  false_alarm_by_class=fa, mean_benign_false_alarm=float(np.mean(list(fa.values()))),
                  max_benign_false_alarm=max(fa.values()),
                  detectable=bool(a >= .90 and max(fa.values()) <= .20 and sensitivity >= .85 and masked < .60),
                  band="FLAGGED_LEAKAGE" if masked > .60 else "physically_promising" if a >= .90 else "uncertain" if a >= .70 else "not_supported")
    result["by_mode"] = {}
    for mi, name in enumerate(MODES):
        use = modes == mi
        yy, ss, nn = yt[use], st[use], nt[use]
        result["by_mode"][name] = dict(n=int(use.sum()), auroc=auc(ss, yy), sensitivity=float(np.mean(ss[yy] >= threshold)),
                                        false_alarm_by_class={c: float(np.mean(ss[nn == c] >= threshold)) for c in fa})
    if task == "T1":
        result["pairwise_auroc_rifle_vs"] = {}
        for c in ("umbrella", "crutch", "tripod"):
            use = np.isin(nt, ("rifle", c))
            result["pairwise_auroc_rifle_vs"][c] = auc(st[use], nt[use] == "rifle")
    return result


class Audit:
    def __init__(self):
        self.count = 0
        self.failures = []
        self.stages = {}

    def compare(self, expected, actual, where):
        """Compare a recomputed subset against the published object."""
        if isinstance(expected, dict):
            if not isinstance(actual, dict):
                self.failures.append(f"{where}: expected object")
                return
            for k, v in expected.items():
                if k not in actual:
                    self.failures.append(f"{where}.{k}: missing")
                else:
                    self.compare(v, actual[k], f"{where}.{k}")
            return
        self.count += 1
        if isinstance(expected, float):
            ok = isinstance(actual, (int, float)) and np.isfinite(actual) and abs(expected - actual) <= 1e-10
        else:
            ok = expected == actual
        if not ok:
            self.failures.append(f"{where}: recomputed {expected!r}, saved {actual!r}")

    def stage(self, scores, task, modes, saved, where):
        result = metrics(scores, task, modes)
        self.compare(result, saved, where)
        self.stages[where] = result
        return result


def load_scores(path, task, views):
    with np.load(path, allow_pickle=False) as z:
        scores = {}
        for learner in LEARNERS:
            arrays = [np.asarray(z[f"{learner}_{part}"], dtype=np.float64) for part in ("val", "te", "tem")]
            for x, n in zip(arrays, (480, 800, 800)):
                expected = (n,) if views is None else (views, n)
                if x.shape != expected or not np.isfinite(x).all():
                    raise ValueError(f"{path}: invalid score array {x.shape}, expected {expected}")
            scores[learner] = tuple(arrays if views is None else [x.mean(axis=0) for x in arrays])
    yv = target(np.repeat(CLASSES, 60), task)
    av = [auc(scores[k][0], yv) for k in LEARNERS]
    learner = LEARNERS[int(av[1] > av[0])]
    return learner, scores[learner], dict(learner=learner, val_auroc_L1=av[0], val_auroc_L2=av[1])


def export_metadata(root, selected="both"):
    """Bind actual part row order to score labels, retaining source file hashes."""
    for study, levers in ((6, ("angle", "path", "depth", "combo")), (7, (None,))):
        if selected not in (str(study), "both"):
            continue
        base = root / f"cache/physics_study{study}"
        manifests = {}
        for lever in levers:
            partdir = base / lever / "parts" if lever else base / "parts"
            if not partdir.exists():
                continue
            records = []
            for ci, name in enumerate(CLASSES):
                for split, starts in (("train", (0, 100, 200)), ("test", (0,))):
                    n = 300 if split == "train" else 100
                    rng = np.random.default_rng(np.random.SeedSequence([2028, 4, ci, 0 if split == "train" else 1, 7]))
                    expected_modes = rng.permutation(np.arange(n) % 3)
                    for start in starts:
                        filename = f"{name}__{split}{start:03d}.npz" if study == 6 else f"S7__{name}__{split}{start:03d}.npz"
                        path = partdir / filename
                        with np.load(path, allow_pickle=False) as z:
                            assert np.array_equal(z["index"], np.arange(start, start + 100)), path
                            assert str(z["split"]) == split, path
                            mode = z["mode"]
                            assert np.array_equal(mode, expected_modes[start:start + 100]), path
                            if study == 6:
                                assert str(z["kernel"]) == "cuda_exact", path
                            else:
                                assert tuple(map(str, z["configs"])) == CONFIGS, path
                        records.append(dict(path=str(path.relative_to(root)), sha256=digest(path), class_name=name,
                                            split=split, start=start, count=100, modes=mode.tolist()))
            manifests[lever or "passive"] = records
        if manifests:
            write_json(root / f"results/physics/study{study}/audit_inputs.json", dict(classes=CLASSES, n_train=300, n_test=100, parts=manifests))


def test_modes(directory, lever):
    meta = read_json(directory / "audit_inputs.json")
    assert tuple(meta["classes"]) == CLASSES and meta["n_train"] == 300 and meta["n_test"] == 100
    records = meta["parts"][lever]
    assert len(records) == 32
    rows = []
    for c in CLASSES:
        found = [r for r in records if r["class_name"] == c and r["split"] == "test"]
        assert len(found) == 1 and found[0]["count"] == 100 and found[0]["start"] == 0
        rows.extend(found[0]["modes"])
    modes = np.asarray(rows)
    assert modes.shape == (800,) and np.isin(modes, (0, 1, 2)).all()
    return modes


def delta(base, result):
    da = result["auroc"] - base["auroc"]
    df = result["max_benign_false_alarm"] - base["max_benign_false_alarm"]
    return dict(d_auroc=da, d_max_benign_false_alarm=df, auroc_interpreted=abs(da) >= .03,
                max_FA_interpreted=abs(df) >= .05, improved_beyond_seed_noise=bool(da >= .03 or df <= -.05),
                baseline_detectable=bool(base["detectable"]))


def verify6(root, audit, baseline):
    directory = root / "results/physics/study6"
    plan, summary = read_json(directory / "plan.json"), read_json(directory / "study6.json")
    computed = {}
    for lever in ("angle", "path", "depth", "combo"):
        status = next(p["status"] for p in plan["plan"] if p["lever"] == lever)
        if status != "run":
            assert lever == "combo" and status == "not run (no single lever helped)", status
            audit.compare(status, summary["run_status"][lever], f"s6.status.{lever}")
            continue
        modes = test_modes(directory, lever)
        saved = read_json(directory / f"{lever}.json")
        assert saved["n_train"] == 300 and saved["n_test"] == 100
        expected_groups = ("path",) if lever == "path" else ("R15", "R8")
        assert set(saved["groups"]) == set(expected_groups)
        audit.compare("evaluated", summary["run_status"][lever], f"s6.status.{lever}")
        for group in expected_groups:
            units = ("path",) if lever == "path" else tuple(f"{group}_a{i}" for i in range(3 if lever in ("angle", "combo") else 1))
            gs = saved["groups"][group]
            assert set(gs["units"]) == set(units)
            for task in ("T1", "T0"):
                chosen = []
                selections = {}
                for unit in units:
                    name, scores, selection = load_scores(directory / "eval_cache" / f"scores_{lever}_{unit}_{task}_ens3.npz", task, 7 if lever == "path" else 1)
                    where = f"s6.{lever}.{group}.{unit}.{task}"
                    audit.compare(selection, gs["units"][unit][task], where)
                    audit.stage(scores, task, modes, gs["units"][unit][task], where)
                    chosen.append(scores); selections[unit] = name
                fused = tuple(np.mean([x[j] for x in chosen], axis=0) for j in range(3))
                where = f"s6.{lever}.{group}.fused.{task}"
                result = audit.stage(fused, task, modes, gs["fused"][task], where)
                audit.compare(selections, gs["fused"][task]["learners"], where + ".learners")
                if task == "T1":
                    key = "15 -> 8 m approach" if lever == "path" else f"{lever} @ {group[1:]} m"
                    computed[key] = result
                    row = summary["table"][lever][key]
                    audit.compare({k: result[k] for k in ("auroc", "max_benign_false_alarm", "false_alarm_by_class", "test_sensitivity_at_val_threshold", "leakage_masked_auroc", "detectable", "pairwise_auroc_rifle_vs")}, row, where + ".headline")
                    if lever != "path":
                        bk = f"single_look_{group[1:]}"
                        base = baseline["aperture_2"]["single_look"][group[1:]]["T1"]
                        audit.compare(dict(baseline=bk, **delta(base, result)), row["vs_baseline"], where + ".delta")
                    else:
                        for bk, kind, stage in (("single_look_15", "single_look", "15"), ("single_look_8", "single_look", "8"), ("cumulative_25+15+8", "cumulative", "25+15+8")):
                            audit.compare(delta(baseline["aperture_2"][kind][stage]["T1"], result), row["vs_baseline"][bk], where + ".delta." + bk)
    gains = {f"{lv} @ {r} m": computed[f"{lv} @ {r} m"]["auroc"] - baseline["aperture_2"]["single_look"][r]["T1"]["auroc"] for lv in ("angle", "depth") for r in ("15", "8")}
    qualifying = [k for k, v in gains.items() if v >= .05]
    audit.compare(dict(run_combo=bool(qualifying), d_auroc_T1_vs_study4_same_range=gains, stages_meeting_condition=qualifying, threshold=.05), plan["combo_decision"], "s6.combo_condition")
    assert ("combo @ 15 m" in computed) == bool(qualifying), "combo execution disagrees with condition"
    audit.compare([k for k, v in computed.items() if v["detectable"]], summary["rescuing_stages"], "s6.rescuing_stages")


def verify7(root, audit, baseline):
    directory = root / "results/physics/study7"
    modes = test_modes(directory, "passive")
    summary = read_json(directory / "study7.json")
    assert tuple(summary["meta"]["configs"]) == CONFIGS
    assert summary["meta"]["n_train"] == 300 and summary["meta"]["n_test"] == 100
    detectable = []
    for config in CONFIGS:
        primary = summary["primary_dT1K"][config]
        standalone = read_json(directory / f"{config}_dT1.json")
        audit.compare(standalone, primary, f"s7.{config}.standalone")
        det = {k: [] for k in ("single_look", "cumulative")}
        for dt in ((1, .5, 2) if "_D1_" in config else (1,)):
            for task in (("T1", "T0") if dt == 1 else ("T1",)):
                chosen = []
                for ri, r in enumerate(RANGES):
                    path = directory / "eval_cache" / f"scores_{config}_dT{dt:g}_R{r}_{task}_ens3.npz"
                    _, scores, selection = load_scores(path, task, None)
                    chosen.append(scores)
                    stages = [("single_look", r, scores), ("cumulative", "+".join(RANGES[:ri + 1]), tuple(np.mean([x[j] for x in chosen], axis=0) for j in range(3)))]
                    for kind, stage, fused in stages:
                        where = f"s7.{config}.dT{dt:g}.{kind}.{stage}.{task}"
                        result = metrics(fused, task, modes)
                        audit.stages[where] = result
                        if dt == 1:
                            audit.compare(result, primary[kind][stage][task], where)
                            if kind == "single_look":
                                audit.compare(selection, primary[kind][stage][task], where + ".selection")
                            if task == "T1":
                                if result["detectable"]:
                                    det[kind].append(stage)
                                for ap in (1, 2):
                                    b = baseline[f"aperture_{ap}"][kind][stage]["T1"]
                                    d = delta(b, result)
                                    comparison = dict(passive_auroc=result["auroc"], active_auroc=b["auroc"], d_auroc=d["d_auroc"],
                                                      passive_max_FA=result["max_benign_false_alarm"], active_max_FA=b["max_benign_false_alarm"],
                                                      d_max_FA=d["d_max_benign_false_alarm"], auroc_interpreted=d["auroc_interpreted"],
                                                      max_FA_interpreted=d["max_FA_interpreted"], passive_detectable=result["detectable"])
                                    audit.compare(comparison, summary["vs_study4_active_radar"][config][f"vs_active_aperture_{ap}"][f"{kind}:{stage}"], where + f".baseline{ap}")
                        if "_D1_" in config and task == "T1" and (kind == "single_look" or ri == 2):
                            sk = f"single_{r}" if kind == "single_look" else "cumulative_25+15+8"
                            subset = {k: result[k] for k in ("auroc", "max_benign_false_alarm", "detectable", "leakage_masked_auroc")}
                            audit.compare(subset, summary["netd_sensitivity_sweep_D1m"][config][f"dT_{dt:g}K"][sk], where + ".sweep")
        if any(det.values()):
            detectable.append(dict(config=config, **det))
    audit.compare(detectable, summary["detectable_configurations"], "s7.detectable_configurations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("export-metadata", "verify"))
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--study", choices=("6", "7", "both"), default="both")
    args = parser.parse_args()
    if args.command == "export-metadata":
        export_metadata(args.root, args.study)
        return
    audit = Audit()
    baseline_path = args.root / "results/physics/study4/partB.json"
    baseline = read_json(baseline_path)
    for study, fn in (("6", verify6), ("7", verify7)):
        if args.study in (study, "both"):
            fn(args.root, audit, baseline)
    inputs = {str(p.relative_to(args.root)): digest(p) for n in (6, 7) if args.study in (str(n), "both")
              for p in (args.root / f"results/physics/study{n}").rglob("*") if p.is_file()}
    report = dict(passed=not audit.failures, numeric_tolerance=1e-10, compared_fields=audit.count, failures=audit.failures,
                  baseline_sha256=digest(baseline_path), inputs_sha256=inputs, recomputed_stages=audit.stages,
                  scope="Saved-score arithmetic, learner selection, validation thresholds, mean-logit fusion, masked AUROC, mode/class false alarms, rescue/combo decisions and baseline differences. Does not independently validate physical assumptions, training, image construction, or bootstrap confidence intervals.")
    out = args.root / f"results/physics/study{args.study}_independent_audit.json"
    write_json(out, report)
    print(json.dumps(dict(passed=report["passed"], compared_fields=audit.count, stages=len(audit.stages), report=str(out), failures=audit.failures[:10])))
    if audit.failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
