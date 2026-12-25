#!/usr/bin/env python3
"""Figures for the physics feasibility report: AUROC-vs-range SVG charts and example-image grids."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]          # reference palette slots 1-3 (validated all-pairs)
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#fcfcfb"


def line_chart(title, subtitle, series, x_ticks, path, x_label, y_min=0.4):
    """series: list of (label, [(x, auroc, lo, hi), ...]). Decision bands at 0.70 and 0.90."""
    W, H, L, R, T, B = 640, 360, 56, 150, 64, 48
    pw, ph = W - L - R, H - T - B
    xs = sorted({x for _, pts in series for x, *_ in pts} | set(x_ticks))
    xpos = {x: L + pw * i / max(len(xs) - 1, 1) for i, x in enumerate(xs)}
    ypos = lambda v: T + ph * (1 - (v - y_min) / (1 - y_min))
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="system-ui,sans-serif">',
         f'<rect width="{W}" height="{H}" fill="{SURF}"/>',
         f'<text x="{L}" y="24" font-size="15" font-weight="600" fill="{INK}">{title}</text>',
         f'<text x="{L}" y="42" font-size="12" fill="{INK2}">{subtitle}</text>']
    for v in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        y = ypos(v)
        o.append(f'<line x1="{L}" x2="{L+pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        o.append(f'<text x="{L-8}" y="{y+4:.1f}" font-size="11" fill="{MUTED}" text-anchor="end">{v:.1f}</text>')
    for v, lab in ((0.9, "promising ≥0.90"), (0.7, "not supported <0.70")):
        y = ypos(v)
        o.append(f'<line x1="{L}" x2="{L+pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="{INK2}" stroke-width="1" stroke-dasharray="4 3"/>')
        o.append(f'<text x="{L+4}" y="{y-4:.1f}" font-size="10" fill="{INK2}">{lab}</text>')
    for x in xs:
        o.append(f'<text x="{xpos[x]:.1f}" y="{T+ph+18}" font-size="11" fill="{MUTED}" text-anchor="middle">{x:g}</text>')
    o.append(f'<text x="{L+pw/2}" y="{H-8}" font-size="11" fill="{INK2}" text-anchor="middle">{x_label}</text>')
    o.append(f'<text x="14" y="{T+ph/2}" font-size="11" fill="{INK2}" transform="rotate(-90 14 {T+ph/2})" text-anchor="middle">test AUROC (bound)</text>')
    for i, (lab, pts) in enumerate(series):
        c = SERIES[i % 3]
        pts = sorted(pts)
        for x, v, lo, hi in pts:
            o.append(f'<line x1="{xpos[x]:.1f}" x2="{xpos[x]:.1f}" y1="{ypos(min(hi,1)):.1f}" y2="{ypos(max(lo,y_min)):.1f}" stroke="{c}" stroke-width="2" opacity="0.45"/>')
        o.append('<polyline fill="none" stroke="{}" stroke-width="2" points="{}"/>'.format(
            c, " ".join(f"{xpos[x]:.1f},{ypos(max(v,y_min)):.1f}" for x, v, *_ in pts)))
        for x, v, *_ in pts:
            o.append(f'<circle cx="{xpos[x]:.1f}" cy="{ypos(max(v,y_min)):.1f}" r="4.5" fill="{c}" stroke="{SURF}" stroke-width="2"><title>{lab} @ {x:g}: {v:.3f}</title></circle>')
        x, v = pts[-1][0], pts[-1][1]
        o.append(f'<text x="{xpos[x]+10:.1f}" y="{ypos(max(v,y_min))+4:.1f}" font-size="11" fill="{INK}">{lab}</text>')
    o.append("</svg>")
    Path(path).write_text("\n".join(o))


def image_grid(npz_paths, row_labels, path, cell=96):
    classes = ["none", "handgun", "phone", "keys"]
    W, H = 150 + cell * 4 + 8 * 4, 28 + (cell + 8) * len(npz_paths)
    im = Image.new("RGB", (W, H), SURF); dr = ImageDraw.Draw(im)
    for j, c in enumerate(classes):
        dr.text((150 + j * (cell + 8) + 4, 8), c, fill=INK)
    for i, (p, lab) in enumerate(zip(npz_paths, row_labels)):
        d = np.load(p); y0 = 28 + i * (cell + 8)
        dr.text((6, y0 + cell // 2 - 6), lab, fill=INK)
        for j in range(4):
            k = np.flatnonzero((d["labels"] == j) & (d["splits"] == "test"))[0]
            L = np.log10(np.abs(d["images"][k]) + 1e-30); L = L - np.median(L)
            g = np.clip((L + 0.5) / 2.0, 0, 1)
            tile = Image.fromarray((255 * (1 - g)).astype(np.uint8).T[::-1]).resize((cell, cell), Image.NEAREST)
            im.paste(tile, (150 + j * (cell + 8), y0))
    im.save(path)


def main():
    res = {json.loads(p.read_text())["run"]: json.loads(p.read_text()) for p in Path("results/physics/separability").glob("*.json")}
    out = Path("physics/figures"); out.mkdir(parents=True, exist_ok=True)
    for task, tname in (("a_anomaly", "Any metal object vs none"), ("b_weapon_vs_benign", "Handgun vs benign (phone, keys, none)")):
        port = []
        for sid, lab in (("A1", "A1 compact 1Tx/3Rx"), ("A2", "A2 3Tx/4Rx"), ("A3", "A3 77 GHz cascade")):
            pts = [(r["range_m"], r[task]["bound"]["auroc"], *r[task]["bound"]["ci95"]) for k, r in res.items() if r["system"] == sid]
            if pts: port.append((lab, pts))
        if port:
            line_chart(f"Portable front ends — {tname}", "Idealized physical-optics simulation, single static snapshot; bars = 95% CI",
                       port, [0.5, 1, 2, 3], out / f"portable_{task}.svg", "range (m)")
        for fq in (78, 140):
            st = []
            for D in (0.5, 1, 2):
                pts = [(r["range_m"], r[task]["bound"]["auroc"], *r[task]["bound"]["ci95"]) for k, r in res.items()
                       if r["system"] == f"C1_{fq}G_D{D:g}"]
                if pts: st.append((f"{D:g} m aperture", pts))
            if st:
                line_chart(f"Standoff {fq} GHz — {tname}", "Idealized simulation; aperture = square side; bars = 95% CI",
                           st, [5, 10, 15], out / f"standoff_{fq}G_{task}.svg", "range (m)")
    # Summary table across all runs (bound AUROC per task), for the report
    rows_md = ["| Run | Aperture (m) | Object vs none | Gun vs benign | Gun vs phone (best learner) | Leak check (b) | Decision (b) |",
               "|---|---|---|---|---|---|---|"]
    order = lambda k: (res[k]["system"], res[k]["range_m"])
    for k in sorted(res, key=order):
        a, b = res[k]["a_anomaly"]["bound"], res[k]["b_weapon_vs_benign"]
        bb = b["bound"]; pw = b[bb["learner"]]["pairwise"]["vs_phone"]
        rows_md.append(f"| {k} | {max(res[k]['aperture_m']):.3g} | {a['auroc']:.2f} ({a['decision'].replace('_',' ')}) | "
                       f"{bb['auroc']:.2f} [{bb['ci95'][0]:.2f}–{bb['ci95'][1]:.2f}] | {pw:.2f} | {bb['leakage_masked_auroc']:.2f} | {bb['decision'].replace('_',' ')} |")
    (out / "summary_table.md").write_text("\n".join(rows_md) + "\n")
    rows = [(f"cache/physics/{r}.npz", r) for r in ("A1@1m", "A2@1m", "A3@1m", "B1@1m", "C1_78G_D1@15m", "C1_140G_D2@15m")
            if Path(f"cache/physics/{r}.npz").exists()]
    if rows:
        image_grid([p for p, _ in rows], [l for _, l in rows], out / "example_images.png")


if __name__ == "__main__":
    main()
