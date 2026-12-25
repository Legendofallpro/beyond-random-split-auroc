# Desk study 2: richer threats and benign items, plus a metal-detector baseline (preregistered 2026-10-17)

Written **before** any study-2 simulation. It builds on study 1 (`physics/REPORT.md`). Everything is still idealized simulation, not measurement.

## Questions
- **S2-Q1.** With a more realistic 3-D, partly polymer pistol, metal and ceramic knives, and a realistic benign set, how well do the two viable imaging configurations separate threats from benign items?
  - **B1:** walk-through panel (0.4 × 0.4 m) at 1.0 m and 0.5 m.
  - **H1:** near-contact handheld imager at 0.2 m.
- **S2-Q2.** How well does a metal-detector (eddy-current induction) baseline do on the same classes, in walk-through (portal) and handheld-wand geometry?
- **S2-Q3.** Does fusing mmW image features with metal-detector features beat either alone?

## Classes (9; identical position/orientation distributions for every class, so placement cannot be a shortcut)
| Class | Group | mmW model (faces, perfect-conductor unless noted) | Metal-detector model |
|---|---|---|---|
| none | — | — | no target |
| keys | benign | as study 1 (3–5 plates, 6 × 2 cm, ±30°) | brass, 3–5 × (6 × 2 × 0.2 cm) |
| phone_case | benign | metal body 14.8 × 7.1 cm, 1.0 cm proud; polymer case face 15.5 × 7.8 at 1.4 cm (R = 0.07); polymer rim faces | aluminum/copper-laminate sheet, 14.8 × 7.1 cm, effective 0.05 cm |
| belt_buckle | benign | hollow steel frame 7 × 5 cm, 1.2 cm bars, 1.0 cm proud | steel frame, 0.4 cm thick |
| wallet_coins | benign | leather face 11 × 9 cm at 1.8 cm (R = 0.05); 4–8 coins (2.4 cm squares) at 1.2–1.6 cm, ±15° tilt, seen through leather | 4–8 coins, steel-core, 2.4 cm × 0.2 cm |
| powerbank_box | benign | aluminum box 14 × 7 × 2.5 cm: front face plus 4 side faces | aluminum case 14 × 7 cm, 0.1 cm, plus steel cell cans |
| pistol3d | weapon | steel slide (side face 18.5 × 2.8 at 3.0 cm, top face, muzzle face); polymer frame, trigger guard and raked grip (R = 0.07); steel magazine inside the grip, seen through the polymer; small steel trigger. 50% mirrored | steel slide (18.5 × 2.8 cm, 0.4 cm walls) plus magazine (12 × 3 cm, 0.1 cm) |
| knife_metal | weapon | steel blade 11 × 2.5 cm at 1.0 cm plus spine face; polymer handle 10 × 2.5 (R = 0.05) | martensitic stainless (ferromagnetic), 11 × 2.5 × 0.2 cm |
| knife_ceramic | weapon | zirconia blade 11 × 2.5 cm as a **lossless dielectric slab**, εr ~ U(20, 35) (ASSUMED; only a 0.5–5 GHz value of 32.2 found), thickness ~ U(1.5, 2.5) mm; slab reflectance from the Airy formula at the centre frequency; polymer handle | **no conductive mass** (zero response) |

**Partial transparency**
- Skin behind a dielectric face is attenuated by the two-way factor (1 − R), not removed.
- Metal faces fully shadow the skin behind them.
- Not modelled: occlusion between parts of the same object.

## Configurations
| ID | Description | f / bandwidth | Aperture | Range | Image patch |
|---|---|---|---|---|---|
| B1@1m, B1@0.5m | walk-through panel (as study 1) | 78 / 4 GHz | 0.4 × 0.4 m sparse surrogate | 1.0, 0.5 m | 20 × 20 cm |
| H1@0.2m | near-contact handheld imager (ECS2000-like band) | 65.15 / 9.5 GHz | 0.10 × 0.10 m at λ/2 (ASSUMED aperture) | 0.2 m | 13 × 13 cm; object centred ±3 cm, so long objects are only partly in view |

Run order: H1, B1@1m, then B1@0.5m (≈2.5 h).

## Metal-detector baseline (analytic surrogate, ASSUMED parameters)
- **Dipole coupling:** response amplitude A = Σ_pieces α_i · c_i(orientation) · G(r).
- **Polarizability:** α ∝ (projected area)^1.5, the thin-plate scaling, times a material factor (ferromagnetic steel 2×).
- **Orientation factor:** |cos θ| floored at 0.2.
- **Pulse-induction decay constant:** τ ∝ μ_r · σ · t · √A, from the piece with the largest α. σ in MS/m:
  - copper 58, aluminum 37, brass 15;
  - zinc alloy 17;
  - steel 6 (μ_eff 20), stainless ferritic 1.5 (μ_eff 20), cupronickel or steel-core coins 3 (μ_eff 5).
- **Geometry:**
  - **portal:** two side coils, W = 0.7 m, G = r⁻⁶ + (W − r)⁻⁶, r ~ U(0.15, 0.55) m;
  - **wand:** G = r⁻⁶, r ~ U(0.03, 0.10) m.
- **Measurement noise:** 1.5 dB on A and 10% on τ.
- **Features:** log A and log τ. Classifier: logistic regression (L1 pipeline).

## Tasks and metrics (per configuration; test AUROC, 95% bootstrap CI)
- **T0** any object vs none.
- **T1** weapon (pistol3d, knife_metal, knife_ceramic) vs non-weapon (the other 6).
- **T2** pistol vs non-weapon.
- **T3** knives (metal and ceramic) vs non-weapon.

Also reported:
- **Pairwise:** each weapon vs each benign class.
- **Operating point:** false-alarm rate per benign class at 90% weapon sensitivity, with the threshold set on the training set.

## Learners
- **Imaging:** as study 1, (L1) logistic regression on features and (L2) a small CNN; the bound is the better learner.
- **Metal detector:** logistic regression on (log A, log τ).
- **Fusion:** logistic regression on [image features, MD features], plus late fusion (mean of the CNN and MD probabilities). Fusion bound = the better of the two.

## Leakage control and decision rules
Unchanged from study 1: matched object-free draw inside footprint + 1 resolution cell; masked AUROC > 0.6 → flagged.

Verdict bands: ≥ 0.90 promising; 0.70–0.90 uncertain; < 0.70 not supported.

**Additional rule for T1:** a configuration is "screening-ready in simulation" only if, at 90% weapon sensitivity, **no single benign class has a false-alarm rate above 20%** (the NIJ 0601.02 innocuous-item ceiling, used here as a benchmark).

## Limits stated now
- The MD model is a scaling surrogate: no coil design, no real polarizability tensors, no fields from body or floor.
- No object self-occlusion; no polarization; no multipath.
- A single pistol design; zirconia permittivity is assumed.
- The handheld aperture is assumed: ECS2000 dimensions are not published in the sources found.
