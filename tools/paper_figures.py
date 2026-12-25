"""Paper figures from stored results only (numbers; no images from any dataset).

Fig. 1: per-held-out-unit AUROC for each real-data study, with the conventional (identity-mixed or same-scenario)
        number marked where one was run.
Fig. 2: simulation stages, AUROC vs worst benign false-alarm rate, with the preregistered "detectable" region.
Fig. 3: passive 94 GHz radiative garment fix schematic and per-class false-alarm evolution (Studies 7 -> 10).
Fig. 4: entrance tandem queueing backlog and Bayesian false alarms per true threat vs primary FAR.

Palette: default categorical slots 1-4 (validated with the dataviz validator, light mode). Two slots are below 3:1
contrast on white, so every series also has its own marker shape and a direct label.

    .venv/bin/python -I tools/paper_figures.py      # writes paper/figures/fig{1,2,3,4}.{pdf,png}
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper/figures"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
PURPLE, CRIMSON = "#6f42c1", "#8b1e3f"
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e4e4e0"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})


def J(p):
    return json.loads((ROOT / p).read_text())


def fig1():
    rows = list(csv.DictReader(open(ROOT / "results/paper/unified_table.csv")))
    pick = [  # (label, study, row)
        ("TSA HD-AIT\nzone, 5 group folds", "R1 TSA HD-AIT", "model (group split)"),
        ("NetRAD v1 (L1)\nrifle vs no rifle, 4 people", "R5 NetRAD v1", "T1 node N1, L1"),
        ("NetRAD v2 (L2_svd)\nwhitened, 4 people", "R5 NetRAD v2", "T1 node N1, L2_svd (whitened)"),
        ("UCLM thermal v3\nR3 family holdout (3)", "R4 UCLM thermal v3", "D_box_centered R3 family holdout"),
        ("UCLM thermal v4\nR3 GroupDRO (3)", "R4 UCLM thermal v4", "v4 D_groupdro R3 family holdout"),
        ("Veranyurt external\nzero-shot matched-82", "R4b Veranyurt external", "zero-shot UCLM D_groupdro"),
        ("THz Liang v4\nper pass, 5 code folds", "R2 THz Liang v4", "3-seed ensemble, per pass (acquisition)"),
        ("THz Liang v4\nper image, 5 code folds", "R2 THz Liang v4", "3-seed ensemble, image level"),
        ("Oviedo (mannequin)\nv2 3-seed CNN, 5 blocks", "R3 Oviedo v2", "M1_magnitude 3-seed LOCO ensemble"),
    ]
    tsa_j = J("results/tsa_benchmark/results_v1.json")
    n1_j = J("results/netrad_benchmark/results_v1.json")
    n2_j = J("results/netrad_benchmark/results_v2.json")
    u3_j = J("results/uclm_v3/results_v3.json")
    rc_j = J("results/rescue_controls/results_rescue_v1.json")
    vy_j = rc_j["part3_uclm_and_veranyurt"]["veranyurt_external"]
    thz6_j = J("results/thz_benchmark/results_v6_resnet_split.json")
    ov1_j = J("results/oviedo_benchmark/results_v1.json")

    conv = {
        "R1 TSA HD-AIT": (tsa_j["models"]["Crand"]["mean_over_folds"]["P"], "random split", (6, 6), "left"),
        "R5 NetRAD v1": (n1_j["controls"]["C_rand_T1_N1_L1"]["auroc_mean_random_split"], "random split", (6, 6), "left"),
        "R5 NetRAD v2": (n2_j["random_split_controls_T1_N1"]["L2_svd"]["random_split_auroc"], "random (+0.00)", (6, 6), "left"),
        "R4 UCLM thermal v3": (u3_j["models"]["D_box_centered"]["R1_munoz_random"]["auroc"], "R1 random", (-6, 6), "right"),
        "R4b Veranyurt external": (vy_j["audit"]["metadata_only_quad_logreg_5fold_auroc"], "metadata quad (all-358)", (-6, 6), "right"),
        "R2 THz Liang v4::pass": (thz6_j["acquisition_random"]["tasks"]["B_gun_acquisition"]["mean_fold_auroc"], "acq-random", (6, 6), "left"),
        "R2 THz Liang v4::image": (thz6_j["acquisition_random"]["tasks"]["A3_gun"]["mean_fold_auroc"], "acq-random", (6, 6), "left"),
    }
    # (value, label, text_offset_pts, ha, y_offset) — small y_offset avoids hiding overlapping blue fold dots
    rescue_pt = {
        "R1 TSA HD-AIT": (rc_j["part2_tsa_cal"]["models"]["M1"]["transforms"]["scan_centered"]["all_17_zones"]["P_auroc"], "scan-cent.", (6, -6), "left", -0.18),
        "R4b Veranyurt external": (vy_j["models"]["D_abs"]["direct"]["polarity_1mY"]["matched_1080x1440_82_auroc"], "D_abs", (0, -10), "center", 0.0),
        "R2 THz Liang v4::pass": (rc_j["part1_thz_selfcal"]["tasks"]["A3_gun"]["rules"]["diff_logit"]["pooled_auroc"], "diff_logit", (0, -10), "center", -0.18),
        "R3 Oviedo v2": (ov1_j["models"]["M0"]["pooled"]["T1"]["auroc"], "M0 global stats", (0, -10), "center", 0.0),
    }

    fig, ax = plt.subplots(figsize=(7.0, 4.45))
    for v in (0.5, 0.7, 0.9):
        ax.axvline(v, color=GRID if v != 0.5 else MUTED, lw=1, ls="-" if v != 0.5 else ":", zorder=0)
    y = list(range(len(pick)))[::-1]
    for yi, (lab, st, rw) in zip(y, pick):
        r = next(x for x in rows if x["study"] == st and x["row"] == rw)
        if r["per_unit"] and r["per_unit"] != "—":
            vals = [float(v) for v in r["per_unit"].split(" / ")]
            ax.scatter(vals, [yi] * len(vals), s=32, color=BLUE, edgecolor="white", linewidth=1.1, zorder=3,
                       label="held-out unit" if yi == y[0] else None)
        else:
            vals = [float(r["pooled_auroc"])]
            ax.scatter(vals, [yi], s=38, color=BLUE, edgecolor="white", linewidth=1.1, zorder=3)
            if st == "R4b Veranyurt external":
                ax.annotate("D_groupdro", (vals[0], yi), xytext=(0, 8), textcoords="offset points",
                            fontsize=6.5, color=BLUE, ha="center")
        mean_v = float(r["mean_auroc"]) if r["mean_auroc"] else float(r["pooled_auroc"])
        ax.plot([mean_v] * 2, [yi - 0.26, yi + 0.26], color=INK, lw=2, zorder=4,
                label="mean / pooled" if yi == y[0] else None)

        conv_key = f"{st}::image" if (st == "R2 THz Liang v4" and "image" in rw) else (f"{st}::pass" if (st == "R2 THz Liang v4" and "per pass" in rw) else st)
        if conv_key in conv:
            cv, cl, cxy, cha = conv[conv_key]
            ax.scatter([cv], [yi], marker="D", s=34, color=ORANGE, edgecolor="white", linewidth=1.1, zorder=5,
                       label="leaky / metadata / acq-random" if st == "R1 TSA HD-AIT" else None)
            ax.annotate(cl, (cv, yi), xytext=cxy, textcoords="offset points",
                        fontsize=6.8, color=MUTED, ha=cha)

        if conv_key in rescue_pt:
            rv, rl, rxy, rha, dy = rescue_pt[conv_key]
            ax.scatter([rv], [yi + dy], marker="s", s=28, color=AQUA, edgecolor="white", linewidth=1.0, zorder=6,
                       label="rescue / baseline control" if st == "R1 TSA HD-AIT" else None)
            ax.annotate(rl, (rv, yi + dy), xytext=rxy, textcoords="offset points",
                        fontsize=6.5, color=AQUA, ha=rha)

    ax.set_yticks(y, [p[0] for p in pick])
    ax.set_xlim(0.15, 1.08)
    ax.set_ylim(-0.85, len(pick) - 0.35)
    ax.set_xlabel("AUROC on held-out data")
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, frameon=False, fontsize=7, handletextpad=0.3)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig1_per_unit_auroc.{ext}", dpi=300)
    plt.close(fig)


def stages(res_kind_dict):
    return [(k, v["T1"]) for k, v in res_kind_dict.items()]


def fig2():
    s4 = J("results/physics/study4/partB.json")
    s4_d1 = J("results/physics/study4_cnn_check/results_active_D1_R8.json")["tasks"]
    s4_d2 = J("results/physics/study4_d2_cnn_check/results_active_D2_R8.json")["tasks"]
    s6 = J("results/physics/study6/study6.json")["table"]
    s7 = J("results/physics/study7/94G_D1_outdoor_dT1.json")
    s8 = J("results/physics/study8/study8.json")["primary_dT1K"]
    s9 = J("results/physics/study9/partB_10class.json")["configs"]
    s10b = J("results/physics/study10/partB_10class.json")["configs"]
    s10_12 = J("results/physics/study10/partB_12class.json")

    series = []
    pts_s4 = [(r["max_benign_false_alarm"], r["auroc"]) for D in ("aperture_1", "aperture_2") for kind in ("single_look", "cumulative")
              for _, r in stages(s4[D][kind])]
    pts_s4 += [(s4_d1["T1"]["L2_deep"]["max_benign_false_alarm"], s4_d1["T1"]["L2_deep"]["auroc"]),
               (s4_d2["T1"]["L2_deep"]["max_benign_false_alarm"], s4_d2["T1"]["L2_deep"]["auroc"])]
    series.append(("Study 4, active 78 GHz T1 (L1 + L2_deep CNN)", BLUE, "o", pts_s4))
    pts = [(r["max_benign_false_alarm"], r["auroc"]) for d in s6.values() for r in d.values() if isinstance(r, dict) and "auroc" in r]
    series.append(("Study 6, active levers T1", AQUA, "s", pts))
    pts = [(r["max_benign_false_alarm"], r["auroc"]) for kind in ("single_look", "cumulative") for _, r in stages(s7[kind])]
    series.append(("Study 7, passive 94 GHz T1 (flawed coat, 8-cl)", YELLOW, "^", pts))
    pts = [(r["max_benign_false_alarm"], r["auroc"]) for a in ("0.9", "0.7", "0.5") for kind in ("single_look", "cumulative")
           for _, r in stages(s8[f"94G_D1_outdoor_a{a}"][kind])]
    series.append(("Study 8, passive 94 GHz T1 (corrected 8-cl)", ORANGE, "D", pts))
    pts_s9 = [(r["max_benign_false_alarm"], r["auroc"]) for cid in ("94G_D1_outdoor_a0.9", "94G_D1_outdoor_a0.7", "94G_D1_outdoor_a0.5", "94G_D1_indoor_a0.9")
              for kind in ("single_look", "cumulative") for r in s9[cid]["chosen_passive"][kind].values()]
    series.append(("Study 9, passive 10-cl CNN T1 (clear + indoor)", PURPLE, "P", pts_s9))
    pts_s10 = [(s10b[cid]["chosen_passive"][kind][st]["max_benign_false_alarm"], s10b[cid]["chosen_passive"][kind][st]["auroc"])
               for cid in s10b for kind, st in (("cumulative", "25+15+8"), ("single_look", "8"))]
    for kind, st in (("cumulative", "25+15+8"), ("single_look", "8")):
        r12 = s10_12["configs"]["S10_D1_realism_all"]["chosen_passive"][kind][st]
        pts_s10.append((r12["max_benign_false_alarm"], r12["auroc"]))
    series.append(("Study 10, 10/12-cl realism stressors T1", CRIMSON, "v", pts_s10))

    fig, ax = plt.subplots(figsize=(7.0, 4.15))
    ax.add_patch(plt.Rectangle((0, 0.90), 0.20, 0.10, facecolor="#f1f1ee", edgecolor=MUTED, lw=0.8, zorder=0))
    ax.text(0.01, 0.905, "detectable", fontsize=7, color=MUTED, va="bottom")
    ax.axhline(0.5, color=MUTED, lw=1, ls=":", zorder=0)
    for name, col, mk, p in series:
        ax.scatter([x for x, _ in p], [y for _, y in p], s=22, marker=mk, color=col, edgecolor="white", linewidth=0.7,
                   alpha=0.58, zorder=3, label=f"{name} (n={len(p)})")

    # Highlight T0 controls (any object vs empty) with distinct stars so they are never confused with T1 passes
    t0_d2 = s4_d2["T0"]["L2_deep"]
    t1_d2 = s4_d2["T1"]["L2_deep"]
    t0_s10 = s10_12["T0_realism_all"]["chosen_passive"]["cumulative"]["25+15+8"]
    ax.scatter([t0_d2["max_benign_false_alarm"]], [t0_d2["auroc"]], s=54, marker="*", color=BLUE, edgecolor=INK, lw=0.6, zorder=6)
    ax.scatter([t0_s10["max_benign_false_alarm"]], [t0_s10["auroc"]], s=54, marker="*", color=CRIMSON, edgecolor=INK, lw=0.6, zorder=6)
    ax.scatter([], [], s=50, marker="*", color="#dddddd", edgecolor=INK, lw=0.6, label="T0 control (any object vs empty, n=2)")

    ax.annotate("active CNN T0 (any obj vs empty)", (t0_d2["max_benign_false_alarm"], t0_d2["auroc"]),
                xytext=(0.08, 0.822), fontsize=6.4, color=BLUE,
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8))
    ax.annotate("S10 T0\n(any obj vs empty)", (t0_s10["max_benign_false_alarm"], t0_s10["auroc"]),
                xytext=(0.22, 0.862), fontsize=6.4, color=CRIMSON,
                arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.8))
    ax.annotate("active CNN T1 (2m, 8m)", (t1_d2["max_benign_false_alarm"], t1_d2["auroc"]),
                xytext=(0.56, 0.68), fontsize=6.5, color=BLUE,
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8))

    a7 = s7["cumulative"]["25+15+8"]["T1"]
    a8 = s8["94G_D1_outdoor_a0.9"]["cumulative"]["25+15+8"]["T1"]
    a9 = s9["94G_D1_outdoor_a0.9"]["chosen_passive"]["cumulative"]["25+15+8"]
    a10 = s10b["S10_D1_realism_all"]["chosen_passive"]["cumulative"]["25+15+8"]
    anchors = [
        (a7, YELLOW, "^", "(1)", (4, 3)),
        (a8, ORANGE, "D", "(2)", (7, -6)),
        (a9, PURPLE, "P", "(3)", (-12, 4)),
        (a10, CRIMSON, "v", "(4)", (7, 4)),
    ]
    for pt, col, mk, tag, off in anchors:
        ax.scatter([pt["max_benign_false_alarm"]], [pt["auroc"]], s=46, marker=mk, color=col, edgecolor=INK, lw=0.9, zorder=6)
        ax.annotate(tag, (pt["max_benign_false_alarm"], pt["auroc"]), xytext=off, textcoords="offset points",
                    fontsize=6.8, weight="bold", color=INK, zorder=7)
    for src, dst, col, rad in ((a7, a8, INK, -0.10), (a8, a9, PURPLE, 0.28), (a9, a10, CRIMSON, 0.16)):
        ax.annotate("", xy=(dst["max_benign_false_alarm"], dst["auroc"]),
                    xytext=(src["max_benign_false_alarm"], src["auroc"]),
                    arrowprops=dict(arrowstyle="->,head_width=0.22,head_length=0.3", color=col, lw=1.0, alpha=0.9,
                                    connectionstyle=f"arc3,rad={rad}"), zorder=5)
    ax.text(0.015, 1.075, "Chain (cum. 25+15+8 m, coat a=0.9): (1) S7 bug \u2192 (2) S8 2-path \u2192 (3) S9 CNN \u2192 (4) S10 OOD",
            fontsize=6.6, color=INK, ha="left", va="bottom")

    ax.set_xlim(0, 1.0)
    ax.set_ylim(0.4, 1.118)
    ax.set_xlabel("Worst benign-class false-alarm rate at validation operating threshold")
    ax.set_ylabel("AUROC (threat vs benign classes)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=False, fontsize=6.3, handletextpad=0.3)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig2_physics_auroc_vs_fa.{ext}", dpi=300)
    plt.close(fig)


def _schematic(ax, title, corrected):
    """One garment model: body | object | coat | sensor, with the illumination of the object."""
    ax.set_xlim(0, 10.8)
    ax.set_ylim(0, 6.8)
    ax.axis("off")
    ax.text(0.2, 6.7, title, ha="left", va="top", fontsize=7.5, color=INK, weight="bold")
    ax.add_patch(plt.Rectangle((0.3, 0.6), 1.4, 3.8, facecolor="#f3e3d3", edgecolor=MUTED, lw=0.6))
    ax.text(1.0, 0.45, "body", ha="center", va="top", fontsize=6.5, color=MUTED)
    ax.add_patch(plt.Rectangle((1.7, 1.6), 0.45, 1.8, facecolor="#555555", edgecolor="none"))
    ax.text(2.25, 1.55, "metal", ha="left", va="top", fontsize=6.5, color=MUTED)
    ax.add_patch(plt.Rectangle((3.6, 0.6), 0.5, 3.8, facecolor="none", edgecolor=MUTED, lw=0.8, hatch="////"))
    ax.text(3.85, 0.45, "coat", ha="center", va="top", fontsize=6.5, color=MUTED)
    ax.add_patch(plt.Rectangle((9.2, 2.0), 0.9, 1.0, facecolor="#dfe9f6", edgecolor=BLUE, lw=0.8))
    ax.text(9.65, 1.85, "sensor", ha="center", va="top", fontsize=6.5, color=MUTED)
    ax.text(10.35, 5.65, "cold sky  E", ha="right", va="center", fontsize=6.5, color=BLUE)
    arrow = dict(arrowstyle="-|>", lw=0.9, mutation_scale=7)
    ax.annotate("", xy=(9.15, 2.5), xytext=(2.2, 2.5), arrowprops=dict(arrow, color=INK))
    if not corrected:
        ax.text(6.65, 2.32, "out: coat applied (1\u00d7)", ha="center", va="top", fontsize=6.0, color=INK)
        ax.annotate("", xy=(2.2, 3.3), xytext=(8.0, 5.4), arrowprops=dict(arrow, color=BLUE))
        ax.text(4.5, 3.95, "in: sky E hits metal\n(coat omitted inbound)", ha="left", va="top", fontsize=5.9, color=BLUE)
    else:
        ax.text(6.65, 2.32, "out: coat applied again\n(contrast \u221d a\u00b2)", ha="center", va="top", fontsize=5.8, color=INK)
        ax.annotate("", xy=(4.15, 4.05), xytext=(8.0, 5.4), arrowprops=dict(arrow, color=BLUE))
        ax.annotate("", xy=(2.2, 3.35), xytext=(3.55, 3.8), arrowprops=dict(arrowstyle="-|>", lw=0.75, mutation_scale=6, color=BLUE))
        ax.annotate("", xy=(2.2, 2.95), xytext=(3.55, 3.25), arrowprops=dict(arrow, color=ORANGE))
        ax.text(4.5, 4.15, "in: a\u00b7E through coat", ha="left", va="top", fontsize=5.9, color=BLUE)
        ax.text(4.5, 3.45, "+ (1\u2212a)\u00b7F, warm coat", ha="left", va="top", fontsize=5.9, color=ORANGE)


def fig3():
    """Cautionary benchmark chain: (a) two-path radiative model, (b) per-class FAs from Study 7 -> 8 -> 9 -> 10."""
    s7 = J("results/physics/study7/94G_D1_outdoor_dT1.json")["cumulative"]["25+15+8"]["T1"]
    s8 = J("results/physics/study8/study8.json")["primary_dT1K"]["94G_D1_outdoor_a0.9"]["cumulative"]["25+15+8"]["T1"]
    s9 = J("results/physics/study9/partB_10class.json")["configs"]["94G_D1_outdoor_a0.9"]["chosen_passive"]["cumulative"]["25+15+8"]
    s10 = J("results/physics/study10/partB_10class.json")["configs"]["S10_D1_realism_all"]["chosen_passive"]["cumulative"]["25+15+8"]
    fig = plt.figure(figsize=(7.0, 3.85))
    gs = fig.add_gridspec(2, 2, width_ratios=[0.95, 1.15], hspace=0.1, wspace=0.34)
    _schematic(fig.add_subplot(gs[0, 0]), "(a) Study 7 model (outgoing path only)", False)
    _schematic(fig.add_subplot(gs[1, 0]), "Study 8\u201310 model (both paths)", True)
    ax = fig.add_subplot(gs[:, 1])
    classes = ["none", "umbrella", "crutch", "tripod", "laptop", "water_bottle", "guitar_case", "hockey_stick"]
    series = [
        ("Study 7 (flawed, 8-cl)", YELLOW, "^", s7["false_alarm_by_class"]),
        ("Study 8 (2-path fix, 8-cl)", ORANGE, "D", s8["false_alarm_by_class"]),
        ("Study 9 (spatial CNN, 10-cl)", PURPLE, "P", s9["false_alarm_by_class"]),
        ("Study 10 (OOD realism_all, 10-cl)", CRIMSON, "v", s10["false_alarm_by_class"]),
    ]
    ax.axvspan(0, 0.20, color="#f1f1ee", zorder=0)
    ax.text(0.01, len(classes) - 0.35, "usable (\u226420%)", fontsize=6.5, color=MUTED, va="bottom")
    for j, (name, col, mk, fa) in enumerate(series):
        pts_x, pts_y = [], []
        for i, c in enumerate(classes):
            if c in fa:
                pts_x.append(fa[c])
                pts_y.append(len(classes) - 1 - i + (j - 1.5) * 0.16)
        ax.scatter(pts_x, pts_y, s=26, marker=mk, color=col, edgecolor="white", linewidth=0.9, zorder=3, label=name)
    ax.set_title("(b) Per-class false alarms (94 GHz, 1 m, a=0.9)", loc="left", fontsize=7.5, color=INK, weight="bold", pad=5)
    ax.set_yticks(range(len(classes))[::-1], [c.replace("_", " ") for c in classes])
    ax.set_xlim(-0.025, 0.56)
    ax.set_ylim(-0.6, len(classes) - 0.05)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("False alarms at validation threshold\n(cumulative looks at 25+15+8 m)")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False, fontsize=6.2, handletextpad=0.3)
    fig.subplots_adjust(left=0.01, right=0.97, top=0.93, bottom=0.17)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig3_passive_correction.{ext}", dpi=300)
    plt.close(fig)


def fig4():
    """Systems consequence of false alarms: (a) entrance queue backlog, (b) false alarms per real threat & PPV."""
    ab = J("results/physics/analytical_bounds_2026-11-26.json")["screening_operations"]
    sc = ab["scenario"]
    n_ent = float(sc["n_entrants"])
    win_min = float(sc["window_min"])
    mu1 = float(sc["mu1_pax_per_min"])
    s_fix = float(sc["s_fixed_secondary"])

    fa_s10 = J("results/physics/study10/partB_10class.json")["configs"]["S10_D1_realism_all"]["chosen_passive"]["cumulative"]["25+15+8"]["max_benign_false_alarm"]
    fa_thz = J("results/thz_benchmark/results_v5_controls.json")["part1_frozen_v4_audit"]["acquisition_B_gun"]["val_transferred_fa"]
    fa_net = J("results/netrad_benchmark/results_v2.json")["tasks"]["T1"]["N1"]["L2_svd"]["max_benign_false_alarm"]

    marks = [
        (0.20, "20% gate", MUTED, 0),
        (fa_s10, f"S10 OOD ({fa_s10*100:.0f}%)", CRIMSON, 1),
        (fa_thz, f"THz pass ({fa_thz*100:.1f}%)", ORANGE, 0),
        (fa_net, f"NetRAD ({fa_net*100:.1f}%)", PURPLE, 1),
    ]

    p_grid = np.linspace(0.005, 0.78, 300)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.05))

    # Panel (a): Queue backlog after 20 min with s=2 secondary officers
    ax1.axvspan(0, 0.20, color="#f1f1ee", zorder=0)
    styles = [
        ("Tsec_30s", 30.0, r"$T_{\mathrm{sec}} = 30\,\mathrm{s}$", AQUA, "--"),
        ("Tsec_45s", 45.0, r"$T_{\mathrm{sec}} = 45\,\mathrm{s}$ (primary)", BLUE, "-"),
        ("Tsec_60s", 60.0, r"$T_{\mathrm{sec}} = 60\,\mathrm{s}$", ORANGE, ":"),
    ]
    for key, ts, lab, col, ls in styles:
        t_min = ts / 60.0
        q_curve = np.maximum(0.0, n_ent - np.minimum(n_ent, np.minimum(mu1, s_fix / (p_grid * t_min)) * win_min))
        ax1.plot(p_grid, q_curve, color=col, ls=ls, lw=1.6, label=lab, zorder=3)
        pts = ab["queueing"][key]
        ax1.scatter([r["far"] for r in pts], [r["decoupled_s2_queued_outside_after_20min"] for r in pts],
                    s=16, color=col, edgecolor="white", lw=0.6, zorder=4)

    for xv, txt, col, row in marks:
        ax1.axvline(xv, color=col, lw=0.85, ls="--", alpha=0.75, zorder=2)
        y_txt = 612 if row == 0 else 560
        ax1.text(xv, y_txt, txt, fontsize=5.7, color=col, ha="center", va="bottom",
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85))

    # Highlight primary 20% operating point (333 queued) in clean whitespace above curves
    ax1.scatter([0.20], [333.33], s=30, color=BLUE, edgecolor=INK, lw=0.8, zorder=5)
    ax1.annotate("333 queued\n@ 20% FAR", (0.20, 333.33), xytext=(0.015, 470), fontsize=5.9, color=INK,
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.88),
                 arrowprops=dict(arrowstyle="->", color=INK, lw=0.75))

    ax1.set_title("(a) Entrants still queued outside after 20 min (s=2)", loc="left", fontsize=7.4, color=INK, weight="bold", pad=14)
    ax1.set_xlabel("Primary false-alarm rate (FAR)")
    ax1.set_ylabel("People queued outside (of 600)")
    ax1.set_xlim(0.0, 0.80)
    ax1.set_ylim(-15, 655)
    ax1.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax1.grid(color=GRID, lw=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=6.1)

    # Panel (b): False alarms per real threat (log scale) + PPV callouts
    ax2.axvspan(0, 0.20, color="#f1f1ee", zorder=0)
    tpr = 0.90
    for pi, lab, col, ls in ((1e-4, "Prevalence \u03c0 = 10\u207b\u2074 (primary)", CRIMSON, "-"),
                             (1e-3, "Prevalence \u03c0 = 10\u207b\u00b3 (10\u00d7 higher)", MUTED, "--")):
        fa_per_t = (p_grid * (1.0 - pi)) / (pi * tpr)
        ax2.plot(p_grid, fa_per_t, color=col, ls=ls, lw=1.6, label=lab, zorder=3)
        pts = [r for r in ab["bayesian_ppv"] if abs(r["prevalence"] - pi) < 1e-12]
        ax2.scatter([r["far"] for r in pts], [r["false_alarms_per_true_threat"] for r in pts],
                    s=16, color=col, edgecolor="white", lw=0.6, zorder=4)

    marks_b_y = {0.20: 17500, fa_s10: 7600, fa_thz: 17500, fa_net: 10800}
    for xv, txt, col, _ in marks:
        ax2.axvline(xv, color=col, lw=0.85, ls="--", alpha=0.75, zorder=2)
        ax2.text(xv, marks_b_y[xv], txt, fontsize=5.6, color=col, ha="center", va="bottom",
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85))

    ax2.scatter([0.20, 0.50], [2222.0, 5555.0], s=28, color=CRIMSON, edgecolor=INK, lw=0.8, zorder=5)
    ax2.annotate("2,222 FA/threat\n(PPV 0.045%)", (0.20, 2222.0), xytext=(0.225, 620), fontsize=5.8, color=INK,
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85),
                 arrowprops=dict(arrowstyle="->", color=INK, lw=0.75))
    ax2.annotate("5,555 FA/threat\n(PPV 0.018%)", (0.50, 5555.0), xytext=(0.525, 1300), fontsize=5.8, color=INK,
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85),
                 arrowprops=dict(arrowstyle="->", color=INK, lw=0.75))

    ax2.set_yscale("log")
    ax2.set_title("(b) False alarms per true weapon (90% sensitivity)", loc="left", fontsize=7.4, color=INK, weight="bold", pad=14)
    ax2.set_xlabel("Primary false-alarm rate (FAR)")
    ax2.set_ylabel("False alarms per true threat (log)")
    ax2.set_xlim(0.0, 0.80)
    ax2.set_ylim(8, 35000)
    ax2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax2.grid(color=GRID, lw=0.6, which="major")
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=6.1)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig4_queueing_ppv.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig1()
    fig2()
    fig3()
    fig4()
    print("wrote", sorted(p.name for p in OUT.iterdir()))
