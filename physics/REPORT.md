# Physics feasibility of concealed-weapon detection: portable, walk-through and standoff (2026-10-17)

> **Correction (2026-10-18):** the compact-radar configurations A2 and A3 were modelled with about 2× too large an aperture, so their results are optimistic upper bounds and their negative verdicts stand or strengthen. B1, C1 and study 2 are unaffected. See `physics/CORRECTION_2026-10-18_mimo_aperture.md`; corrected rerun: cascade weapon-vs-benign now not supported at any range (0.56–0.68).


**Status: simulation and analysis only.** Every number below is either a physical-optics simulation under idealized conditions or an analytic calculation from sourced parameters. **None is a measurement.**
- The simulation is idealized: perfect calibration, rigid scenes, simplified scattering, and a crude two-rectangle pistol model.
- Real hardware should therefore score **lower**. A *not supported* verdict is a strong negative; a *promising* verdict only means real measurement is justified.

The study plan was committed before any simulation ran:
- `physics/PREREGISTRATION.md` (commit 88ca711);
- the motion addendum `physics/PREREGISTRATION_ADDENDUM_MOTION.md` (14c55ba, amended before running).

Analyses marked **POST-HOC** were added after seeing results and are labelled as such.

---

## 1. Answer in one page

| Project goal | Physics verdict (idealized) | What it means |
|---|---|---|
| **Portable, 0.5–3 m, compact radar** (BGT60 / IWR6843 class) | **Not supported** for weapon identification (AUROC 0.54–0.63) or even reliable presence (0.55–0.67). Post-hoc, on native range and power signals: ≤ 0.80 within 1 m, and gun vs power bank 0.56–0.63. | A coin-sized radar puts the whole torso in about one resolution cell. At best it flags "a thick metal object protrudes". **The current System A specification is not physically achievable with compact radar.** |
| **Portable with a 17 cm cascade** (MMWCAS class) | Uncertain at 0.5 m (0.70); not supported beyond 1 m. | Elevation aperture is too small; images smear vertically. |
| **Walk-through panel, 0.4 × 0.4 m at 0.5–1 m** | **Promising:** gun vs {phone, keys, none} 0.94–0.96; presence 0.98–0.99. Post-hoc power-bank confounder: 0.92 at 0.5 m, 0.87–0.88 at 1 m (gun vs power bank 0.74–0.83). | **The most viable system.** Shape is resolved. A thick, flat benign metal object remains the hardest case, so real tests must include such confounders. |
| **Standoff, 5 m** | Presence promising with ≥ 1 m apertures (0.97–0.99). Weapon vs benign promising only with **2 m** apertures (0.95); post-hoc power-bank test 0.92. | A metre-scale instrument at 5 m behaves like a walk-through panel. |
| **Standoff, 10–15 m** | Presence feasible with 1–2 m apertures (0.88–0.98, several flagged; see §3.4). **Weapon vs benign not reached:** 0.62–0.85 even with 2 m apertures; **gun vs phone 0.31–0.71.** | **15 m weapon identification is not supported, even in idealized physics, with apertures up to 2 m at 78–140 GHz.** "Object present" at 10–15 m is plausible with metre-scale apertures. |
| **Person turning (multi-look)** | Helps: compact radar at 1 m 0.63 → 0.81 (±15°); 1 m aperture at 15 m 0.68 → 0.82 (±5°). Simple averaging matched or beat perfect coherent processing. | Angular diversity, not raw resolution, is the cheap lever. It is a candidate research direction. |
| **Passive mmW** | Indoors ΔT 2.3–4.6 K (≈ 0.8–1.5× NETD at 10 Hz); outdoors 11–60 K. | Viable outdoors or with long integration; weak indoors without added illumination. |
| **Thermal IR** | Clothing is opaque. The signal is a transient and object-agnostic 0.4–3 K surface offset. | Context only; it explains the UCLM shortcut. |

**Three decisive physical facts**
1. **Noise is never the limit** (Q1). Even the worst-case skin resolution cell is ≥ 21 dB above noise at 15 m.
2. **Resolution needs aperture.** Cross-range ≈ λR/(2D). A gun needs several resolution cells across it.
3. **Metal is a mirror.** A small aperture catches the specular return of a flat object in only 1–3% of orientations (Q2). Large apertures or person motion fix this by adding viewing angles.

---

## 2. Methods (summary)

**Scene**
- **Torso:** a cylinder (radius 12–20 cm) tiled with 1 cm physical-optics facets.
- **Skin:** reflectance per draw ~ N(0.615, 0.088), from Owda et al., *Sensors* 2020 (n = 50).
- **Clothing:** two-way loss U(0, 6) dB (Bjarnason et al., *APL* 2004: < 3 dB one-way ≤ 300 GHz), plus a weak reflecting layer.
- **Objects (perfect conductors):**
  - pistol (slide 18.5 × 3.5 cm plus raked grip 9 × 5.5 cm, 3 cm proud of the skin);
  - phone (15 × 7.2 cm);
  - keys (3–5 plates of 6 × 2 cm at ±30°);
  - post-hoc power bank (14 × 7 cm, 2.5 cm proud).
- **Nuisance:** position ±4 cm, rotation ±45°, tilt σ = 5°, range jitter ±3 cm, body radius, skin and clothing variation.

**Forward model:** a monostatic-equivalent stepped-frequency signal (16 frequencies over 4 GHz) summing each facet's PO plate pattern. Validated against closed-form results:
- plate RCS = 4πA²/λ²;
- tiled plates converge to the far-field result as 1/R;
- a 10° tilt cuts a 10 cm plate's return by more than 20 dB;
- point-spread width = 0.886·λR/(2D);
- the numpy, torch-CPU and Apple-GPU backends agree.
These are covered by `tests/test_physics_model.py` (11 tests).

**Imaging:** focused back-projection onto a 40 × 40-pixel, 20 × 20 cm plane at the object depth. Noise is set by the link budget.

**Learners and decision**
- (L1) logistic regression on rotation/translation-tolerant features; (L2) a small CNN.
- The **bound** is the better of the two on test (optimistic by design).
- 300 train and 100 test draws per class per configuration; 95% CI by bootstrap.
- Decision rule: ≥ 0.90 promising; 0.70–0.90 uncertain; < 0.70 not supported.

**Leakage control:** object pixels (footprint + 1 resolution cell) are replaced with the *same draw without the object*. AUROC must drop to about 0.5.

**Compute:** 32 configurations × 1,600 draws plus 300 matched controls, and 3 motion configurations. About 11 h on an Apple M4. Code: `tools/physics_*.py`. Images are in `cache/physics/` (not in git).

---

## 3. Results

### 3.1 Link budget and resolution (Q1)
See `results/physics/q1q2.json`. Skin-cell SNR, diffuse worst case: 47–74 dB at portable ranges, 22–53 dB at 5–15 m.

| | Cross-range resolution | Resolution cells on the pistol |
|---|---|---|
| A1 / A2 compact, 0.5–3 m | 6 cm – 1.5 m | 0.13 – 0.73 |
| A3 cascade, 0.5–3 m | 0.6 × 7 cm – 3.5 × 43 cm | 1.1 – 27 |
| B1 panel, 0.5–1 m | 2.4 – 4.8 mm | 495 – 1,980 |
| C1 2 m aperture, 15 m (78 / 140 GHz) | 1.4 / 0.8 cm | 55 / 177 |

### 3.2 Specular coverage (Q2)
Fraction of ±10°-tilted 15 cm plates whose mirror return reaches the aperture:

| | Fraction |
|---|---|
| Compact radars | 0.7 – 2.6% |
| A3 cascade | 3 – 47% |
| B1 panel | 60 – 95% |
| C1 1 m aperture, 15 m | 4.3% |
| C1 2 m aperture, 15 m | 12% |

### 3.3 Separability (Q3): all 32 preregistered runs
Full table: `physics/figures/summary_table.md` (bound AUROC, 95% CI, gun-vs-phone, leakage check, decision). Charts:
- `physics/figures/portable_*.svg`
- `physics/figures/standoff_78G_*.svg`
- `physics/figures/standoff_140G_*.svg`
- example images: `physics/figures/example_images.png`

Gun vs benign:

| Configuration | 0.5 m | 1 m | 2 m | 3 m | 5 m | 10 m | 15 m |
|---|---|---|---|---|---|---|---|
| A1 compact | 0.59 | 0.63 | 0.54 | 0.58 | | | |
| A2 compact | 0.63 | 0.63 | 0.62 | 0.54 | | | |
| A3 cascade | 0.70 | 0.66 | 0.63 | 0.53 | | | |
| **B1 panel** | **0.96** | **0.94** | | | | | |
| C1 78 GHz, 0.5 m aperture | | | | | 0.71 | 0.58 | 0.63 |
| C1 78 GHz, 1 m | | | | | 0.86 | 0.70 | 0.68 |
| C1 78 GHz, 2 m | | | | | **0.95** | 0.84 | 0.75 |
| C1 140 GHz, 0.5 m | | | | | 0.77 | 0.61 | 0.62 |
| C1 140 GHz, 1 m | | | | | 0.87 | 0.80 | 0.62 |
| C1 140 GHz, 2 m | | | | | **0.95** | 0.85 | 0.81 |

Notes:
- **Gun vs phone is the hardest pair.** It is 0.88–0.91 on the walk-through panel, and 0.31–0.71 at 10–15 m: the CNN systematically calls phones guns.
- **Object vs none** reaches ≥ 0.90 for B1 and for all ≥ 1 m apertures at 5 m. At 10–15 m it reaches 0.88–0.98 with 1–2 m apertures, but most of these runs are flagged (§3.4).

### 3.4 Leakage flags (preregistered rule: masked AUROC > 0.6 → flagged)
**What was flagged:**
- 14 of the 64 run-task combinations, almost all on the *object vs none* task with large standoff apertures.
- Two weapon-task runs: 78 GHz with a 1 m aperture at 5 m, and 140 GHz with a 0.5 m aperture at 5 m.

**What the post-hoc diagnostic showed** (`tools/physics_leak_diagnostic.py`, `results/physics/leak_diagnostics/`):
- Widening the mask to 2–3× drops the masked AUROC to 0.47–0.55 in most runs.
- The residual signal is therefore the object's own point-spread sidelobes extending past one resolution cell, not a simulator shortcut.
- Two 140 GHz runs at 5 m still read 0.56–0.60 at 3× (the mask then covers 75% of the image). Their anomaly scores should be read as possibly inflated.

The flags are kept, per the rule.

### 3.5 POST-HOC: thick benign metal (power bank) confounder
Purpose: check whether the promising imaging configurations rely on "a thick metal object".

| Configuration | Original model: power banks flagged at 90% gun sensitivity | Original model: gun vs power bank | Retrained with power banks: overall gun vs benign | Retrained: gun vs power bank |
|---|---|---|---|---|
| B1 panel, 1 m | 75–77% | 0.64–0.66 | 0.87–0.88 | 0.74–0.77 |
| C1 78 GHz, 2 m aperture, 5 m | 60–62% | 0.74–0.78 | 0.92 | 0.84 |
| B1 panel, 0.5 m | 74–77% | 0.69–0.70 | 0.92 | 0.81–0.83 |

Compact radars, using native features: gun vs power bank 0.56–0.63.

**Reading:**
- A detector trained without thick benign items mistakes most power banks for guns.
- With them in training, the best configurations stay in the 0.87–0.92 range: just below or at the bar.
- **Benign-confounder coverage, not resolution, becomes the limiting factor** once resolution is adequate.
- The pistol model is crude. Real guns have a trigger guard, a muzzle and 3-D structure, so they may be more distinctive than modelled. This is a test to run on real data, not a settled question.

### 3.6 Motion as aperture (addendum)
`results/physics/motion/`. Gun vs benign, with the bound and 95% CI:

| Configuration | Static | ±5° incoherent | ±5° coherent (exact) | ±5° coherent (1 mm jitter) | ±15° incoherent | ±15° coherent (exact) | ±15° coherent (1 mm jitter) |
|---|---|---|---|---|---|---|---|
| A2 at 1 m | 0.63 | 0.73 | 0.66 | 0.61 | **0.81** | **0.82** | 0.71 |
| C1 78 GHz 1 m aperture at 15 m | 0.68 | **0.82** | 0.76* | 0.73* | — | — | — |

\*Flagged by the leakage control.

**Reading:**
- Turning gives a consistent 0.1–0.2 gain, but no motion configuration reaches 0.90.
- **Incoherent averaging matched or beat coherent processing**, and 1 mm of unknown motion erodes the coherent gain.
- The benefit is therefore mostly *orientation diversity*: more looks catch the mirror reflection. It is not a sharper synthetic aperture.
- This is practically important: averaging needs no precise motion tracking.
- Limitation: for incoherent images the leakage mask uses the first look's footprint, so leakage control there is weaker.

### 3.7 Passive mmW and thermal (Q4, Q5)
See `results/physics/q4q5.json`.

**Passive mmW:**
- ΔT = τ·ε_skin·(T_skin − T_illum), with ε_skin = 0.385.
- Indoors: 2.3–4.6 K, vs NETD < 3 K at 10 Hz (Williams & Vaidya 2005).
- Outdoors (reflected sky illumination 150–250 K): 11–60 K.
- Resolution is one-way (λR/D). At 15 m: 94 GHz with a 2 m aperture gives 2.4 cm; 350 GHz with 1 m gives 1.3 cm.

**Thermal IR:**
- Fabric is opaque in the LWIR (Bjarnason 2004).
- An object warms toward skin temperature with a time constant of 1–33 min.
- A residual 0.4–3 K offset is set by contact and insulation, not object identity.

---

## 4. Implications for the project

**System A, portable (requirement change recommended).** The 0.5–3 m compact-radar concept cannot identify weapons; this is physics, not model quality. Viable reformulations, in order of evidence:
1. **Near-contact handheld imager** (wand at ≈ 15–25 cm, ≥ 10 cm aperture, 60–80 GHz): it behaves like the B1 panel scaled down. A commercial example exists (Vayyar ECS2000 in Mahdipour et al., *IEEE Access* 2025).
2. **Anomaly flag plus secondary search:** a compact radar (or a metal-detection wand) says "thick metal here". It needs an explicit benign-false-alarm budget.
3. **Larger handheld aperture swept by the operator** (synthetic aperture): research, with motion tracking needed.

Not yet compared: a **metal-detector / magnetometer baseline**, which is cheap and proven for metal presence. It is the next desk study.

**System B, walk-through (most viable; proceed).**
- A 0.4 m-class panel at ≤ 1 m resolves weapon shape.
- Person motion through the gate adds orientation diversity at no extra hardware cost.
- The open risk is benign look-alikes (power banks, phones in cases, belt buckles), so the evaluation must include them.

**System B, standoff.**
- At 5 m, metre-scale instruments are comparable to a portal.
- At 10–15 m, aim for "object present → divert to the walk-through or a manual check", **not** weapon identification. 15 m identification is not supported even in idealized physics with apertures up to 2 m. Larger apertures, sub-THz frequencies (as in NIST 350 GHz) or outdoor passive radiometry would be needed, all as specialist instruments.
- Keep 15 m as a research target, framed as presence detection.

**AI/model choice:** secondary. In every configuration, aperture, viewing angle and benign coverage moved the result far more than learner choice (logistic regression vs CNN differed by ≤ 0.05 AUROC in 52 of 64 comparisons; median 0.017, maximum 0.10).

## 5. Limitations
- Idealized physical optics: no polarization, no edge diffraction beyond PO, no multiple scattering, no antenna element patterns, no calibration errors.
- Single static snapshot except in the addendum. The motion model is rigid rotation; real bodies are non-rigid.
- Object library is crude and small: one pistol model, no knives in the main study, no ceramics.
- The benign set lacked thick items in the preregistered run; power banks are post-hoc.
- Antenna gains and integration times for the link budget are assumed. SNR margins are large enough that conclusions do not depend on them.
- Large-aperture configurations are sparse-sampled surrogates (grating lobes outside the scene); a real array's sidelobes and calibration would degrade images.
- The "bound" uses the better learner on test (optimistic by design).

## 6. Recommended next steps
1. **Desk study:** add a magnetometer / metal-detector baseline and a knife plus ceramic-knife class. Re-run B1 with a richer, 3-D pistol model and more benign items (phone in case, belt buckle, wallet with coins, power bank).
2. **Real data:**
   - **Liang THz portal dataset** (email pending): person-held-out test of walk-through imaging.
   - **Oviedo handheld dataset** (subscription): near-contact portable imager; test on its held-out clothing set.
3. **First hardware experiment**, once RF authorization and ethics are in place: test the anomaly hypothesis on a borrowed compact radar with power bank, phone, keys and wallet confounders (protocol P1).
4. **Research contribution candidate:** "orientation diversity" multi-look screening (incoherent averaging) for walk-through and standoff presence detection, evaluated with masking and confounder controls. Check prior art before claiming novelty.

## Reproduce
```
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python tools/physics_q1q2.py
.venv/bin/python tools/physics_passive_thermal.py
.venv/bin/python tools/physics_simulate.py          # ~11 h on an M4; writes cache/physics/
.venv/bin/python tools/physics_evaluate.py
.venv/bin/python tools/physics_motion.py && .venv/bin/python tools/physics_evaluate.py --cache cache/physics_motion --out results/physics/motion
.venv/bin/python tools/physics_figures.py
.venv/bin/python tools/physics_posthoc_rangeprofile.py [--powerbank]                     # POST-HOC
.venv/bin/python tools/physics_posthoc_powerbank_imaging.py "B1@1m"                      # POST-HOC
.venv/bin/python tools/physics_leak_diagnostic.py "<run>"                                # POST-HOC
```
