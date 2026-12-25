# Desk study 8: passive 94 GHz with corrected garment physics — how much coat can the long-gun signal survive? (preregistered 2026-11-03, before any study-8 simulation)

**Lead:** Claude (taking over from Cursor, 2026-11-03).
**Supersedes** `physics/DRAFT_PASSIVE_PILOT_PREREGISTRATION_2026-10-21.md`. Its open decisions are fixed below. The unknown coat property is handled as a **swept factor**, not a guess.

## Why
- **Study 7** (passive mmW) passed outdoors at 94 GHz: 1 m aperture, cumulative AUROC about 0.98 and worst benign FA 10%. Its model has two known flaws (`research/STUDY67_INVESTIGATION_SYNTHESIS_2026-10-21.md`):
  1. **Incoming path omitted.** A covered reflector was lit by the open environment (cold sky). In reality it sees the environment *through* the garment plus the garment's own warm emission, E_in = a·E + (1−a)·F. This exaggerates the cold-metal contrast.
  2. **Object-only coat.** The coat attenuated the object but not the surrounding skin, so an object scene carried an extra local garment that its matched empty scene did not: a possible label cue.
- **Prior exposure:** the 94 GHz outdoor focus and the 15 m / 8 m ranges were chosen after seeing study 7. This study is therefore a **fresh test of a selected hypothesis**, not a confirmation.

## Question
With the garment physics corrected, does outdoor passive 94 GHz imaging still tell long guns from long and metallic lookalikes on an approaching person? **Down to what coat transparency?** The output is a threshold: the lowest one-way coat power transmission at which the approach layer is detectable. That converts an unknown into one measurable property of real coats.

## Model (changes from study 7; everything else identical)
- **Garment layers, per draw, identical in object and empty scenes:**
  - **base layer** (shirt/trousers) on torso, arms and legs: one-way transmission a_base from study 7's base-loss draw;
  - **coat** over torso and arms, present in **every** draw: one-way power transmission a_coat, the swept factor.
  - Covered region of torso and arms: a = a_base·a_coat. Legs: a = a_base.
  - Garment emission temperature F = 301 K for both layers.
  - Garment reflection is neglected (the nonreflecting enclosing limit of the correction specification). The original r = 0.01 is dropped. This is a stated simplification.
- **Two-path transfer for every covered facet** (skin and under-coat objects), incoming and outgoing transmission equal (normal-incidence limit):
  - E_in = a·E(r̂) + (1−a)·F
  - T_out = a·[(1−R)·P + R·E_in] + (1−a)·F

  Here E(r̂) is study 7's environment brightness in the facet's specular direction (sky, horizon band, ground).
- **Object position:**
  - under-coat modes (front_vertical, front_diagonal): the object lies **between skin and coat**, so its facets use the covered-region a;
  - side_leg: the object is held **outside** all garments, so a = 1 (E_in = E), and the leg behind it uses a_base.
- **Unchanged from study 7:** skin reflectance draw (Owda 2020), temperatures, environment model, 94 GHz band, specular directions, pinhole-free z-buffer, diffraction PSF λR/D, NETD noise model, output grid, draws and seeds (study-4 root), classes and carry modes. Object physical temperature is 300 K under the coat and 295 K at the side.
- **Brightness convention:** Rayleigh–Jeans brightness temperature, as in study 7. At 94 GHz and about 300 K the approximation error is below 1% (hν/kT ≈ 0.015), noted and not corrected.

## Configurations
- **Coat one-way power transmission a_coat ∈ {0.9, 0.7, 0.5}**, i.e. about 0.5, 1.5 and 3.0 dB one-way.
  - These are ASSUMED to span light to heavy outerwear at 94 GHz. The measured values that would place real coats on this axis are what this study asks for next.
- **Primary:** outdoor, aperture D = 1 m, ranges 25 / 15 / 8 m, single looks plus cumulative {25+15, 25+15+8}.
- **Secondary:** outdoor D = 0.5 m, and indoor D = 1 m, both at all three coat levels.
- **NETD:** 1 K primary; 0.5 and 2 K reported as sensitivity.

That makes 3 coat levels × 3 scene/aperture settings = **9 simulated configurations**.

## Learners, tasks, metrics
- **As study 7:** L1 (features), L2 (3-seed CNN ensemble, `fit_cnn_fast` recipe), learner chosen by validation AUROC (ties to L1), cumulative fusion = mean logit.
- **Data and tasks:** 300 train (240–299 validation) / 100 test per class; T1 long gun vs 6 benign; T0 object vs none.
- **Reported per carry mode;** rifle and shotgun separately; pairwise rifle vs umbrella, crutch and tripod.

## Controls (strengthened)
1. **Matched-empty masked AUROC, two-sided:** must lie in **[0.40, 0.60]**. The old one-sided "< 0.60" could pass an inverted cue.
2. **Learnable empty control:** train and test the chosen learner recipe on **matched-empty** scenes labelled with their paired object's class (same splits). Its T1 AUROC must lie in [0.40, 0.60]. Above 0.60, or below 0.40, means a label cue survives without the object (body, garment, noise or mask state). The configuration is then **flagged invalid**, not reported as a pass.
3. **Garment invariance check (unit test):** for every draw, the empty scene's garment layers are bit-identical to the object scene's.

## Decision rules
- **Detectable stage:** study 4's definition: T1 AUROC ≥ 0.90; test sensitivity ≥ 0.85 at the validation 90%-sensitivity threshold; every benign class ≤ 20% false alarms. Here **plus** both controls inside [0.40, 0.60].
- **Primary answer:** for outdoor D = 1 m, the **lowest a_coat** at which a stage at **≥ 15 m** (single 15 m look or cumulative 25+15) is detectable. Also the same for "≥ 8 m". If none passes at a_coat = 0.9, the corrected passive approach layer is **not supported** for concealed carry in this model.
- **Interpretation guard:** even a pass is conditional on this idealized model (flat garments, no gaps or drape, no garment scattering, rigid snapshots) until real coat transmission and contrast are measured.
- **Seed noise:** differences < 0.03 AUROC or < 5 pp false alarms are not interpreted.

## Gates before the real run
- **G1 (unit tests):**
  - two-path formula vs the analytic limit (`results/physics/study67_parent_review_math_2026-10-21.json` example: 3.17625 K at a = b = 0.5, F = 301, E = 280, P = 307, R = 0.615) to 1e-9;
  - a = 1 reproduces study 7's uncovered formula exactly;
  - garment layers identical between object and empty scenes;
  - side_leg objects are uncovered;
  - the full suite passes.
- **G2 (smoke):** 2 draws per class, scratchpad only, no metrics read; prints a runtime projection.

## Resources and execution
- **Runtime:** CPU rendering (study 7 took about 17 min per 3,200 draws per configuration on a pod CPU), so 9 configurations is about 3–4 h, plus CNN fits.
- **Execution:** may run **on the Mac**. Study 7's pod-only execution was a study-7 addendum, not a project rule. If the projection exceeds 12 h, use a pod with the same code, stamped.
- **Storage:** cache `cache/physics_study8/` (≤ 10 GB); results `results/physics/study8/`. Disk is checked per class, stopping below 40 GB free.
- **Verification:** an independent score-only recompute script before the report.

## Limits fixed in advance
- Garments are flat, enclosing, nonreflecting and nonscattering layers, with no gaps, drape or air cavities. Real coats may be better or worse.
- One body model; ASSUMED object models; rigid snapshots, no walking-motion blur.
- Sky model as study 7; clear sky only. Rain or overcast raises sky temperature and lowers contrast; not tested.
- **The result is a threshold in a model, not a field detection rate.**
