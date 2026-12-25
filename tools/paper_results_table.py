"""Unified results table for the paper, generated from the stored result files only (no data, no models).

For each real-data study: task, held-out unit, number of held-out units, per-unit AUROC (mean, SD, min, max), the
pooled AUROC and its clustered CI where one was recorded, the operating point, and the key control. Spread is over
held-out units (folds of people, groups, codes, clothing blocks or scenario families). With 3-5 units the SD is
descriptive only: folds share training data, so no confidence interval for the mean is claimed.
For physics studies the unit is synthetic draws (100 test draws per class); the bootstrap CI over draws is reported.

    .venv/bin/python -I tools/paper_results_table.py      # writes results/paper/unified_table.{csv,md}
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/paper"


def J(p):
    return json.loads((ROOT / p).read_text())


def spread(v):
    v = np.asarray(v, float)
    return dict(n_units=len(v), mean=v.mean(), sd=v.std(ddof=1) if len(v) > 1 else float("nan"), min=v.min(), max=v.max(),
                per_unit=" / ".join(f"{x:.2f}" for x in v))


def scalar_row(n_units="—"):
    return dict(n_units=n_units, mean=None, sd=float("nan"), min=None, max=None, per_unit="—")


def real_rows():
    rows = []
    t = J("results/tsa_benchmark/results_v1.json")
    for m, label in (("M1", "model (group split)"), ("Crand", "random-split control (ignores people)")):
        mm = t["models"][m]
        rows.append(dict(study="R1 TSA HD-AIT", row=label, task="zone has threat (within threat-bearing scans)",
                         unit="inferred body-shape group fold (35 groups)", **spread([f["P"] for f in mm["folds"]]),
                         pooled=mm["pooled"]["P"], pooled_ci=mm["pooled"]["P_ci95"], ci_unit="group",
                         operating=f"FA {mm['operating_pooled']['false_alarm_rate']:.0%} of threat-free zones at sens {mm['operating_pooled']['sensitivity']:.2f}"))
    rows[-1]["note"] = f"inflation over group split +{t['models']['Crand']['mean_over_folds']['P'] - t['models']['M1']['mean_over_folds']['P']:.3f}"

    rc = J("results/rescue_controls/results_rescue_v1.json")
    tsa_tr = rc["part2_tsa_cal"]["models"]["M1"]["transforms"]
    for key, label in (("scan_centered", "rescue: scan-centered (all 17 zones)"),
                       ("contralateral", "rescue: contralateral diff (all 17 zones)")):
        tr = tsa_tr[key]["all_17_zones"]
        rows.append(dict(study="R1 TSA HD-AIT", row=label, task="zone has threat (within-scan self-calibration)",
                         unit="35 groups (pooled OOF)", **scalar_row("35 groups"),
                         pooled=tr["P_auroc"], pooled_ci=None, ci_unit="group OOF",
                         operating=f"FA {tr['oof_val_transferred_fa90']:.1%} at OOF sens {tr['oof_val_transferred_sens90']:.3f}",
                         note=f"A-P gap {tr['A_minus_P']:+.3f}; baseline M1 pooled {t['models']['M1']['pooled']['P']:.3f}"))

    h = J("results/thz_benchmark/results_v4_ensemble.json")["models"]["ensemble"]
    g = h["image_tasks"]["A3_gun"]
    rows.append(dict(study="R2 THz Liang v4", row="3-seed ensemble, image level", task="image contains a gun",
                     unit="2 model codes per fold (10 codes)", **spread(g["per_fold_auroc"]),
                     pooled=g.get("pooled_auroc"), pooled_ci=g.get("pooled_ci95") or g.get("pooled_auroc_ci95"), ci_unit="acquisition",
                     operating="FA 33% of gun-free images at 90% val sensitivity (per fold 16-70%)"))
    q = h["Q3_acquisition_gun"]
    rows.append(dict(study="R2 THz Liang v4", row="3-seed ensemble, per pass (acquisition)", task="pass contains a gun (max over views)",
                     unit="2 model codes per fold (10 codes)", **spread(q["per_fold_auroc"]),
                     pooled=q.get("pooled_auroc"), pooled_ci=q.get("pooled_ci95") or q.get("pooled_auroc_ci95"), ci_unit="acquisition",
                     operating="50% of gun-free passes alarm"))

    thz6_all = J("results/thz_benchmark/results_v6_resnet_split.json")
    thz6 = thz6_all["acquisition_random"]["tasks"]
    thz6_infl_all = thz6_all["subject_leakage_inflation"]
    for tkey, label, op_fmt in (
        ("A3_gun", "v6 ResNet acquisition-random, image", "FA {fa:.1%} at sens {sens:.1%}"),
        ("B_gun_acquisition", "v6 ResNet acquisition-random, pass", "FA {fa:.1%} at sens {sens:.1%}"),
    ):
        tt = thz6[tkey]
        infl = thz6_infl_all[tkey]
        note = f"subject-leakage inflation +{infl['inflation_mean_fold']:.3f} mean / +{infl['inflation_pooled']:.3f} pooled"
        rows.append(dict(study="R2 THz Liang v6", row=label, task="image/pass contains a gun (acquisition split)",
                         unit="5 random acquisition folds", **spread(tt["per_fold_auroc"]),
                         pooled=tt["pooled_auroc"], pooled_ci=tt["pooled_ci95"], ci_unit="acquisition",
                         operating=op_fmt.format(fa=tt["pooled_fa_at_val90"], sens=tt["pooled_sens_at_val90"]),
                         note=note))

    thz_rules = rc["part1_thz_selfcal"]["tasks"]["A3_gun"]["rules"]
    for rkey, label, note in (
        ("max_pair", "rescue: within-pass max_pair", "deployable per-pass baseline"),
        ("diff_logit", "rescue: within-pass diff_logit", "no cross-pass oracle"),
        ("oracle_person_mean", "rescue: oracle_person_mean", "non-deployable upper bound (uses test person mean)"),
    ):
        rr = thz_rules[rkey]
        rows.append(dict(study="R2 THz Liang rescue", row=label, task="pass contains a gun (within-pass calibration)",
                         unit="10 people", **spread([v["auroc"] for v in rr["per_person"].values()]),
                         pooled=rr["pooled_auroc"], pooled_ci=rr["cluster_ci95_by_person"], ci_unit="person",
                         operating=f"FA {rr['oof_val_transferred_fa']:.1%} at OOF sens {rr['oof_val_transferred_sens']:.3f}",
                         note=note))

    o = J("results/oviedo_benchmark/results_v1.json")["models"]
    for m, label in (("M1_magnitude", "v1 CNN (magnitude)"), ("M0", "v1 global image statistics only")):
        f = o[m]["folds"]
        rows.append(dict(study="R3 Oviedo", row=label, task="threat vs non-threat (mannequin)", unit="clothing block (5)",
                         **spread([f[str(k)]["auroc_T1"] for k in range(5)]), pooled=o[m]["pooled"]["T1"]["auroc"],
                         pooled_ci=o[m]["pooled"]["T1"]["ci95_cluster_bootstrap"], ci_unit="recording (30)",
                         operating="FA 10.6% flour, 7.3% empty at sens 0.90" if m == "M1_magnitude" else ""))

    ov2 = J("results/oviedo_benchmark/results_v2_controls.json")
    ov2_ens = ov2["check3_loco_M1_magnitude_3seed"]["ensemble"]
    rows.append(dict(study="R3 Oviedo v2", row="M1_magnitude 3-seed LOCO ensemble", task="threat vs non-threat (mannequin)",
                     unit="clothing block (5)", **spread([ov2_ens["folds"][str(k)]["auroc_T1"] for k in range(5)]),
                     pooled=None, pooled_ci=None, ci_unit="",
                     operating=f"sens {ov2_ens['mean_fold']['op_test_sensitivity']:.3f}; FA {ov2_ens['mean_fold']['op_far_flour']:.1%} flour / {ov2_ens['mean_fold']['op_far_noobject']:.1%} empty",
                     note="leave-one-clothing-block-out mean over 5 blocks"))
    for thr, label in (("Synthetic_Bomb", "v2 LOTO unseen Synthetic_Bomb"),
                       ("Ceramic_Knife", "v2 LOTO unseen Ceramic_Knife")):
        lt = ov2["check2_leave_one_threat_out_block0"][thr]
        m1lt = lt["M1_magnitude"]
        rows.append(dict(study="R3 Oviedo v2", row=label, task="unseen threat vs benign (block 0)",
                         unit="held-out threat class", **scalar_row(1),
                         pooled=m1lt["auroc_unseen_threat_vs_benign"], pooled_ci=None, ci_unit="recording",
                         operating=f"unseen recall {m1lt['unseen_threat_recall']:.1%}; FA {m1lt['far_flour']:.1%} flour / {m1lt['far_noobject']:.1%} empty",
                         note=f"M0 {lt['M0']['auroc_unseen_threat_vs_benign']:.3f}; Cshuf {lt['Cshuf_magnitude']['auroc_unseen_threat_vs_benign']:.3f}"))

    u = J("results/family_holdout/results.json")
    fams = [k for k in u if isinstance(u[k], dict) and "test_auroc" in u[k]]
    rows.append(dict(study="R4 UCLM thermal v2", row="held-out scenario family", task="frame shows a handgun",
                     unit="scenario family (3); one person", **spread([u[k]["test_auroc"] for k in fams]), pooled=None, pooled_ci=None,
                     ci_unit="", operating=f"held-out FPR {min(u[k]['fpr'] for k in fams):.0%}-{max(u[k]['fpr'] for k in fams):.0%}",
                     note="same-scenario v1 test split: 0.951 (8 recordings)"))

    u3 = J("results/uclm_v3/results_v3.json")["models"]["D_box_centered"]
    rows.append(dict(study="R4 UCLM thermal v3", row="D_box_centered R1 random split", task="frame shows a handgun (masked-person)",
                     unit="Munoz random frame split", **scalar_row(1),
                     pooled=u3["R1_munoz_random"]["auroc"], pooled_ci=None, ci_unit="frame",
                     operating=f"loc hit {u3['R1_munoz_random']['bbox_loc_hit_rate']:.1%}; D3-D3c +{u3['R1_munoz_random']['D3_minus_D3c_drop_pp']:.1f} pp",
                     note=f"person-present AUROC {u3['R1_munoz_random']['person_present_auroc']:.3f}"))
    rows.append(dict(study="R4 UCLM thermal v3", row="D_box_centered R2 recording-disjoint", task="frame shows a handgun (masked-person)",
                     unit="recording-disjoint split", **scalar_row(1),
                     pooled=u3["R2_recording_disjoint"]["auroc"], pooled_ci=u3["R2_recording_disjoint"]["auroc_95ci_recording_bootstrap"],
                     ci_unit="recording",
                     operating=f"loc hit {u3['R2_recording_disjoint']['bbox_loc_hit_rate']:.1%}",
                     note=f"person-present AUROC {u3['R2_recording_disjoint']['person_present_auroc']:.3f}"))
    rows.append(dict(study="R4 UCLM thermal v3", row="D_box_centered R3 family holdout", task="frame shows a handgun (cross-family)",
                     unit="scenario family (3); one person",
                     **spread([u3["R3_family_holdout"]["folds"][k]["auroc"] for k in ("M_NC", "NM_C", "NM_NC")]),
                     pooled=None, pooled_ci=None, ci_unit="",
                     operating="genuine_localized_signal=False in all 3 folds",
                     note=f"mean person-present AUROC {u3['R3_family_holdout']['mean_person_present_auroc']:.3f}"))

    uclm4 = rc["part3_uclm_and_veranyurt"]["uclm_models"]
    for mkey, label in (("D_abs", "v4 D_abs R3 family holdout"),
                        ("D_groupdro", "v4 D_groupdro R3 family holdout")):
        r3f = uclm4[mkey]["R3_family_holdout"]["folds"]
        rows.append(dict(study="R4 UCLM thermal v4", row=label, task="frame shows a handgun (cross-family rescue)",
                         unit="scenario family (3); one person",
                         **spread([r3f[k]["auroc"] for k in ("M_NC", "NM_C", "NM_NC")]),
                         pooled=None, pooled_ci=None, ci_unit="",
                         operating=f"D3-D3c mean +{uclm4[mkey]['R3_family_holdout']['mean_D3_minus_D3c_drop_pp']:.1f} pp",
                         note=f"mean person-present {uclm4[mkey]['R3_family_holdout']['mean_person_present_auroc']:.3f}"))

    vy = rc["part3_uclm_and_veranyurt"]["veranyurt_external"]
    v_aud = vy["audit"]
    rows.append(dict(study="R4b Veranyurt external", row="metadata-only quadratic LogReg", task="threat classification from file header alone",
                     unit="5-fold CV (358 images)", **scalar_row(5),
                     pooled=v_aud["metadata_only_quad_logreg_5fold_auroc"], pooled_ci=None, ci_unit="image CV",
                     operating="zero pixels read (resolution + mode + FLIR header)",
                     note=f"linear LogReg {v_aud['metadata_only_logreg_5fold_auroc']:.3f}; all 171 pos are FLIR"))
    for mkey, label in (("D_abs", "zero-shot UCLM D_abs"), ("D_groupdro", "zero-shot UCLM D_groupdro")):
        dm = vy["models"][mkey]["direct"]
        rows.append(dict(study="R4b Veranyurt external", row=label, task="zero-shot UCLM -> Veranyurt (best polarity)",
                         unit="358 all / 82 res-matched FLIR", **scalar_row(1),
                         pooled=dm["polarity_1mY"]["matched_1080x1440_82_auroc"], pooled_ci=None, ci_unit="matched-82",
                         operating=f"all-358 {dm['polarity_1mY']['all_358_auroc']:.3f} (1-Y)",
                         note=f"native Y: all-358 {dm['polarity_Y']['all_358_auroc']:.3f}, matched-82 {dm['polarity_Y']['matched_1080x1440_82_auroc']:.3f}"))

    n = J("results/netrad_benchmark/results_v1.json")
    for task, label in (("T1", "rifle vs no rifle"), ("T2", "rifle only vs nothing"), ("T3a", "rifle only vs rucksack only"),
                        ("T3b", "rifle+rucksack vs rucksack")):
        r = n["tasks"][task]["N1"]["L1"]
        rows.append(dict(study="R5 NetRAD v1", row=f"{task} node N1, L1", task=label, unit="person, leave-one-out (4)",
                         **spread(list(r["auroc_per_fold"].values())), pooled=None, pooled_ci=None, ci_unit="",
                         operating="FA 75-79% per benign class at sens 0.86" if task == "T1" else ""))
    rows[-4]["note"] = f"random split {n['controls']['C_rand_T1_N1_L1']['auroc_mean_random_split']:.3f} (+{n['controls']['C_rand_T1_N1_L1']['inflation_over_person_split']:.3f}); noise-only control {n['decision']['C_noise_T1_N1']:.3f}"
    rows[-3]["note"] = "noise-only control 0.839: explained by recording level"

    n2 = J("results/netrad_benchmark/results_v2.json")
    r_svd = n2["tasks"]["T1"]["N1"]["L2_svd"]
    c_rand = n2["random_split_controls_T1_N1"]["L2_svd"]
    rows.append(dict(study="R5 NetRAD v2", row="T1 node N1, L2_svd (whitened)", task="rifle vs no rifle (subject-whitened Doppler)",
                     unit="person, leave-one-out (4)", **spread(list(r_svd["auroc_per_fold"].values())),
                     pooled=None, pooled_ci=None, ci_unit="",
                     operating=f"worst benign FA {r_svd['max_benign_false_alarm']:.1%} at sens {r_svd['test_sensitivity_pooled']:.3f}",
                     note=f"C_noise_pure T1 {n2['tasks']['T1']['N1']['C_noise_pure']['auroc_mean']:.3f}, T2 {n2['tasks']['T2']['N1']['C_noise_pure']['auroc_mean']:.3f}; random split {c_rand['random_split_auroc']:.3f} ({c_rand['inflation']:+.4f})"))
    return rows


def physics_rows():
    rows = []

    def add(study, row, r, task="long gun vs 6 benign classes", unit="synthetic draws, 100 test per class"):
        rows.append(dict(study=study, row=row, task=task, auroc=r["auroc"], ci95=r.get("ci95"), worst_fa=r["max_benign_false_alarm"],
                         sens=r["test_sensitivity_at_val_threshold"], masked=r["leakage_masked_auroc"], detectable=r["detectable"], unit=unit))
    s4 = J("results/physics/study4/partB.json")
    add("P4 study 4 active 78 GHz", "L1 linear: 2 m aperture, cum 25+15+8 m", s4["aperture_2"]["cumulative"]["25+15+8"]["T1"])
    s4d1 = J("results/physics/study4_cnn_check/results_active_D1_R8.json")["tasks"]
    s4d2 = J("results/physics/study4_d2_cnn_check/results_active_D2_R8.json")["tasks"]
    add("P4 study 4 active CNN", "L2_deep: 1 m aperture, 8 m (T1)", s4d1["T1"]["L2_deep"])
    add("P4 study 4 active CNN", "L2_deep: 1 m aperture, 8 m (T0 any obj vs empty)", s4d1["T0"]["L2_deep"], task="any carried object vs empty (T0)")
    add("P4 study 4 active CNN", "L2_deep: 2 m aperture, 8 m (T1)", s4d2["T1"]["L2_deep"])
    add("P4 study 4 active CNN", "L2_deep: 2 m aperture, 8 m (T0 any obj vs empty)", s4d2["T0"]["L2_deep"], task="any carried object vs empty (T0)")
    t6 = J("results/physics/study6/study6.json")["table"]
    best = max(((lv, st, r) for lv, d in t6.items() for st, r in d.items() if isinstance(r, dict) and "auroc" in r), key=lambda x: x[2]["auroc"])
    add("P6 study 6 active levers", f"best stage: {best[1]}", best[2])
    add("P7 study 7 passive (flawed garment model)", "94 GHz, 1 m, outdoor, cum 25+15+8 m",
        J("results/physics/study7/94G_D1_outdoor_dT1.json")["cumulative"]["25+15+8"]["T1"])
    s8 = J("results/physics/study8/study8.json")["primary_dT1K"]
    for a in ("0.9", "0.7", "0.5"):
        add("P8 study 8 passive (corrected)", f"94 GHz, 1 m, outdoor, coat {a}, cum 25+15+8 m",
            s8[f"94G_D1_outdoor_a{a}"]["cumulative"]["25+15+8"]["T1"])
    s9 = J("results/physics/study9/partB_10class.json")["configs"]
    for cid, label in (
        ("94G_D1_outdoor_a0.9", "94 GHz, 1 m, outdoor, coat 0.9, cum 25+15+8 m"),
        ("94G_D1_outdoor_a0.7", "94 GHz, 1 m, outdoor, coat 0.7, cum 25+15+8 m"),
        ("94G_D1_outdoor_a0.5", "94 GHz, 1 m, outdoor, coat 0.5, cum 25+15+8 m"),
        ("94G_D1_indoor_a0.9", "94 GHz, 1 m, indoor, coat 0.9, cum 25+15+8 m"),
    ):
        add("P9 study 9 passive 10-class", label, s9[cid]["chosen_passive"]["cumulative"]["25+15+8"],
            task="long gun vs 8 benign (10-class incl. laptop/tripod/water_bottle)")

    s10a = J("results/physics/study10/partA_netd.json")["10class"]["94G_D1_outdoor_a0.9"]
    for dt, label in (("dT_0.5K", "Part A: NETD 0.5 K, cum 25+15+8 m"),
                      ("dT_2K", "Part A: NETD 2.0 K, cum 25+15+8 m")):
        add("P10 study 10 realism", label, s10a[dt]["chosen_passive"]["cumulative"]["25+15+8"],
            task="10-class baseline under varying sensor noise")
    s10b = J("results/physics/study10/partB_10class.json")["configs"]
    for cid, label in (
        ("S10_D0.5_clear", "Part B: 0.5 m aperture clear"),
        ("S10_D1_overcast", "Part B: 1 m overcast"),
        ("S10_D1_canopy", "Part B: 1 m canopy"),
        ("S10_D1_gait_crowd", "Part B: 1 m gait + crowd"),
        ("S10_D1_thermal_wrinkle", "Part B: 1 m thermal + wrinkle"),
        ("S10_D1_realism_all", "Part B: 1 m combined realism_all"),
    ):
        add("P10 study 10 realism", label, s10b[cid]["chosen_passive"]["cumulative"]["25+15+8"],
            task="10-class under realistic outdoor perturbations (cum 25+15+8 m)")
    s10_12 = J("results/physics/study10/partB_12class.json")
    add("P10 study 10 12-class", "Part B: 1 m combined realism_all (T1 12-class)",
        s10_12["configs"]["S10_D1_realism_all"]["chosen_passive"]["cumulative"]["25+15+8"],
        task="12-class long gun vs 10 benign (+walking_stick, +golf_club)")
    add("P10 study 10 12-class", "Part B: 1 m combined realism_all (T0 any obj vs empty)",
        s10_12["T0_realism_all"]["chosen_passive"]["cumulative"]["25+15+8"],
        task="12-class any object vs empty (T0, cum 25+15+8 m)")
    return rows


def f3(x):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def ci(x):
    return "" if not x else f"[{x[0]:.3f}, {x[1]:.3f}]"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R, P = real_rows(), physics_rows()
    with open(OUT / "unified_table.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["section", "study", "row", "task", "held_out_unit", "n_units", "mean_auroc", "sd", "min", "max", "per_unit",
                    "pooled_auroc", "pooled_ci95", "ci_cluster_unit", "operating_point", "note"])
        for r in R:
            w.writerow(["real", r["study"], r["row"], r["task"], r["unit"], r["n_units"], f3(r["mean"]), f3(r["sd"]), f3(r["min"]),
                        f3(r["max"]), r["per_unit"], f3(r["pooled"]), ci(r["pooled_ci"]), r["ci_unit"], r["operating"], r.get("note", "")])
        for r in P:
            w.writerow(["physics", r["study"], r["row"], r["task"], r["unit"], "", f3(r["auroc"]), "", "", "", "",
                        "", ci(r["ci95"]), "synthetic draw", f"worst benign FA {r['worst_fa']:.0%} at sens {r['sens']:.2f}; masked {r['masked']:.3f}",
                        f"detectable={r['detectable']}"])
    md = ["# Unified results table (generated by `tools/paper_results_table.py`; do not edit by hand)", "",
          "Spread is over held-out units. With 3-5 units the SD is descriptive only (folds share training data); no confidence interval for the mean is claimed. Pooled CIs are the studies' own clustered bootstraps, with the cluster unit stated.", "",
          "## Real data", "",
          "| Study | Row | Task | Held-out unit | n | Mean AUROC | SD | Min-max | Per unit | Pooled [95% CI] (cluster) | Operating point | Note |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in R:
        pooled = f"{f3(r['pooled'])} {ci(r['pooled_ci'])} ({r['ci_unit']})" if r["pooled"] is not None else "—"
        minmax = f"{r['min']:.2f}-{r['max']:.2f}" if r["min"] is not None else "—"
        mean_s = f3(r["mean"]) or "—"
        sd_s = f3(r["sd"]) or "—"
        md.append(f"| {r['study']} | {r['row']} | {r['task']} | {r['unit']} | {r['n_units']} | {mean_s} | {sd_s} | "
                  f"{minmax} | {r['per_unit']} | {pooled} | {r['operating'] or '—'} | {r.get('note', '') or '—'} |")
    md += ["", "## Physics (simulation; long gun vs 6 / 8 / 10 benign classes)", "",
           "| Study | Stage | Task | AUROC [95% CI over draws] | Sensitivity | Worst benign FA | Masked AUROC | Detectable |", "|---|---|---|---|---|---|---|---|"]
    for r in P:
        md.append(f"| {r['study']} | {r['row']} | {r['task']} | {f3(r['auroc'])} {ci(r['ci95'])} | {r['sens']:.2f} | {r['worst_fa']:.0%} | {f3(r['masked'])} | {r['detectable']} |")
    (OUT / "unified_table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
