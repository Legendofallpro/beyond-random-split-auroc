# Desk study 2: realistic threats and benign items, metal-detector baseline and fusion (2026-10-18)

**Status: idealized simulation, not measurement.**
- Plan: `physics/PREREGISTRATION_STUDY2.md` (commit 7a47a65), written before any run.
- Code: `tools/physics_objects3d.py`, `tools/physics_study2.py`.
- Results: `results/physics/study2/*.json`.
- Sample size: 300 train / 100 test draws per class per configuration, 9 classes.

**Classes**
- **Weapons:** 3-D partly polymer pistol, steel knife, zirconia ceramic knife.
- **Benign:** keys, phone in case, belt buckle, wallet with coins, metal power bank, nothing.

**Configurations**
- **H1:** near-contact handheld imager at 0.2 m, 13 cm field of view.
- **B1:** walk-through panel, 0.4 m, at 1 m and at 0.5 m.

**Metal-detector (MD) surrogate:** wand for H1, portal for B1.

## Results: test AUROC (95% CI); verdict by preregistered bands
| Task | H1 handheld 0.2 m: image / MD / fusion | B1 panel 1 m: image / MD / fusion | B1 panel 0.5 m: image / MD / fusion |
|---|---|---|---|
| T0 any object vs none | 0.97* / 0.95 / 0.99 | 0.97* / 0.93 / 0.99 | **0.97** / 0.94 / 0.99 |
| **T1 any weapon vs non-weapon** | 0.87 / 0.66 / 0.87 | 0.90 / 0.66 / 0.90 | **0.95** [0.94–0.97] / 0.66 / 0.95 |
| T2 pistol vs non-weapon | 0.79 / **0.94** / 0.96 | 0.91 / 0.94 / 0.98 | **0.99** / 0.93 / **1.00** |
| T3 knives vs non-weapon | 0.78 / 0.68 / 0.79 | 0.89 / 0.70 / 0.91 | **0.95** / 0.71 / 0.96 |

\*Image leakage control 0.62–0.63 (flagged), consistent with the object's PSF sidelobes seen in study 1. All other image-only controls are 0.47–0.54.

**Correction to the plan:** the leakage control is **not meaningful for fusion**. It masks only the image, while the metal detector still senses the object, so fusion's "flags" are an artifact of the control design and are not reported as leakage.

### Operating point, T1 (threshold at 90% weapon sensitivity on the training set)
False-alarm rate by benign class:

| | Belt buckle | Keys | Nothing | Phone in case | Power bank | Wallet + coins |
|---|---|---|---|---|---|---|
| H1 image | 49% | 66% | 42% | 15% | 13% | 67% |
| H1 metal detector | 100% | 65% | 88% | 48% | 64% | 55% |
| B1 1 m image | 37% | 41% | 51% | 4% | 13% | 42% |
| **B1 0.5 m image** | **10%** | **22%** | **1%** | **2%** | **10%** | **20%** |
| B1 0.5 m fusion | 24% | 12% | 31% | 2% | 5% | 10% |
| B1 metal detector (portal) | 100% | 61–64% | 78–88% | 41–48% | 62–67% | 65–70% |

**No configuration is "screening-ready" by the preregistered rule** (every benign class ≤ 20%). B1 at 0.5 m, image only, misses by one class: keys at 22%.

## What this adds to study 1
1. **The walk-through panel at about 0.5 m is the strongest configuration.**
   - Weapons vs everything else: 0.95. Pistol: 0.99.
   - False alarms at or below about 20% for every benign item except keys.
   - At 1 m it degrades to 0.90, with 37–51% false alarms, driven by the hard-to-see **ceramic knife**: to catch it, the threshold must sit low enough that plain body texture alarms.
2. **The realistic 3-D pistol is easier to separate from a power bank than the flat model was** (pistol vs power bank 0.95–0.97 vs 0.74–0.77 in study 1). Study 1's flat model was likely pessimistic; 3-D structure (slide top, muzzle face, polymer grip with a steel magazine inside) is distinctive. Still idealized.
3. **The metal detector is excellent for metal mass and blind to the ceramic knife.**
   - Pistol: 0.93–0.94, beating the handheld imager's 0.79, whose 13 cm window sees only part of the gun.
   - "Any object": 0.93–0.95.
   - Weapons including ceramic: 0.66. To catch 90% of weapons it must alarm on 78–88% of empty passes and 100% of belt buckles.
   - This matches how metal detectors are used in practice: people empty their pockets.
4. **Fusion helps for metal threats** (pistol up to 0.96–1.00) but **not for "all weapons"**, where the ceramic knife dominates. In B1 at 0.5 m it trades lower keys and wallet alarms for higher buckle and empty-pass alarms.
   - Design implication: **mmW imaging as the primary sensor; a metal channel as a corroborating signal for metal mass**, not a single fused score.
5. **The handheld imager needs scanning.** A 13 cm window sees part of a pistol; aggregating several looks over the body (as an operator would sweep) is the natural next model. It is not simulated here.

## Limits
- Idealized physical optics (no polarization, no multipath, no self-occlusion inside objects).
- One pistol design. **Added 2026-10-19 (study 3 calibration, `results/physics/study3/H1-cal.json`):** against real Oviedo 60 GHz data, the simulated pistol stands out from the empty torso about **2.0×** (peak-to-median ratio vs empty), where the real gun stands out **1.3×**. The knives match well: metal 1.39 vs 1.38, ceramic 1.20 vs 1.18. The pistol model is therefore likely too bright, and the pistol results here (T2, and the pistol's share of T1) are probably optimistic.
- Zirconia permittivity assumed (εr 20–35).
- The handheld aperture is assumed.
- The metal detector is a scaling surrogate, not a coil model.
- The training-set threshold for the CNN can be optimistic (overfit training scores); test sensitivity achieved was 0.85–0.90.
- Real data (Liang THz, `research/THZ_LIANG_REPORT.md`): gun detection on unseen people is 0.76 with a small from-scratch model and 0.92 with a pretrained full-resolution model. At 90% sensitivity, though, 32–52% of benign items still alarm, far from this simulation's ≤ 22%.
