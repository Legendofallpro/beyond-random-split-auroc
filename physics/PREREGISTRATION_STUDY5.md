# Desk study 5: realism stress test of the long-gun approach layer (preregistered 2026-10-19 night, BEFORE any study-4 result)

## Why
Study 4 Part B asks whether a long gun can be told from long and metallic lookalikes at 8–25 m in **idealized** physics. It assumes:
- one rigid person on a clutter-free background;
- no ground;
- no other people;
- six benign classes.

Every real dataset so far performed worse than its simulation. THz: about 50% of people falsely flagged. TSA: P 0.67 on new people vs about 0.9 simulated. Study 5 adds, one at a time and then together, the effects most likely to break a study-4 result. It answers whether a study-4 "detectable" survives them.

This plan is fixed **before** study 4 is evaluated. Which configurations it tests is set by a rule applied to study 4's output (below), not chosen after looking.

## Configurations tested (rule fixed now)
- **Per aperture (1 m, 2 m):** the **farthest detectable stage** from study 4 (single-look or cumulative, as reported in `partB.json` → `answer`).
- **If an aperture has no detectable stage:** use its **cumulative {25, 15, 8} stage**, the most favourable stage, so the degradation is still measured.
- **Unchanged from study 4 unless listed below:** learners (L1, 3-seed L2), thresholds, metrics, and the 3,200-draw design (300 train with 240–299 as validation, 100 test per class).
- **Seeds:** study 4's seed root, so the baseline draws are identical.

## Realism factors (each its own run, then all combined)
**F1, ground reflection.** A flat ground plane at the feet, modelled with the image method.
- The image of every facet below the ground is added with amplitude Γ for the single-bounce paths (array → ground → target → array and the reverse) and Γ² for the double-bounce path.
- Ground: dry concrete/asphalt at 78 GHz, εr U(4, 6) per draw; Fresnel Γ at the actual grazing angle, TE/TM averaged (ASSUMED, no polarimetric model).
- The array centre sits at 1.2 m height, so the grazing angle comes from range and height; it is no longer at mid-body.

**F2, walking (non-rigid).** Per look, a gait phase is drawn U(0, 1):
- upper legs swing ±20° about the hip;
- arms ±15° about the shoulder;
- torso vertical bob ±2 cm.
- **side_leg objects move with the hand,** rotating with the arm.
- Under-coat objects move with the torso, plus an extra ±5° sway.
- **Residual motion error:** a range error per look ~ N(0, 2 mm) applied as a per-element phase ramp across the aperture (ASSUMED tracking residual), plus white phase noise across elements ~ N(0, 10°).

**F3, a second person.** With probability 0.5 per draw, a second full body (study-4 body model, own seed) walks beside or behind:
- lateral offset U(0.3, 0.9) m;
- 0.5–2 m farther from the array;
- shadowing applied to whatever lies behind it.
- The second person carries nothing, so they add clutter and occlusion.

**F4, more lookalikes.** Benign classes are added to study 4's six (dimensions ASSUMED, ±10% jitter, same carry modes):
- **golf_club:** steel shaft r 0.6 cm, L 100 cm, with a metal head box 10 × 4 × 3 cm;
- **guitar_case:** dielectric shell 100 × 38 × 12 cm (R = polymer) holding 6 steel strings (r 0.05 cm, L 65 cm) and 4 metal latch boxes (3 × 2 × 1 cm);
- **walking_stick:** aluminium tube r 1.0 cm, L 90 cm, with a curved handle as 4 short cylinder chords;
- **hockey_stick:** composite, dielectric R 0.1, 150 cm, with a blade box 30 × 7 × 2 cm.
- That makes 10 benign classes and 12 classes in all. F4 uses its own new draws for the new classes only; the existing classes reuse study 4's draws.

**F-all:** F1 + F2 + F3 + F4 together.

## Primary metric and decision rules
**Metric:** T1, long gun vs all benign, at the configuration from the rule above.

**Per factor:**
- report ΔAUROC and Δmax-benign-false-alarm against study 4's identical-seed baseline;
- report which benign class becomes the worst.

**Factor importance:** a factor "breaks" the result if it moves a detectable stage to not detectable (study 4's definition: AUROC ≥ 0.90, every benign class ≤ 20% false alarms at 90% sensitivity from validation, test sensitivity ≥ 0.85, masked AUROC < 0.60). Otherwise it "degrades", if ΔAUROC ≤ −0.03 or Δmax false alarm ≥ +5 pp, or it is "negligible".

**Overall verdict:**
- **robust in simulation:** F-all is still detectable at the tested stage;
- **fragile:** detectable without the factors, not with F-all;
- **not detectable:** neither.

A "robust" verdict is the evidence needed before spending money on measurements. Even then it is simulation only.

**Seed noise:** differences under 0.03 AUROC or 5 pp false alarms are not interpreted (study 4 addendum 2).

## Gates
- **G1 (unit tests):**
  - ground image facets reproduce the analytic two-ray interference of a point scatterer over a plane within 0.5 dB;
  - gait poses are deterministic per seed;
  - with every factor off, scenes are bit-identical to study 4's `make_scene_b`;
  - each new object's facet area is within 1% of analytic;
  - the full suite passes.
- **G2 (smoke):** 2 draws per class, scratchpad only, no metrics read.
- **Backend:** the study-4 precise Metal kernel. No new backend.

## Resources and run order
- **Order:** after study 4's evaluation is complete and verified.
- **Cost:**
  - estimated 2–3× study 4 Part B per tested configuration, from ground image facets, the second person, and two extra benign classes per factor run;
  - if the projection exceeds 16 h, F-all is run first, then the single factors in the order F2, F1, F3, F4. Any not run is reported as not run.
- **Storage:** cache under `cache/physics_study5/` (max 10 GB); results in `results/physics/study5/`. Disk is checked per class; the run stops below 40 GB free.

## Limits fixed in advance
- Still physical optics: no polarimetry, no creeping waves, no multipath between person and walls.
- The ground is flat and smooth; real ground is rough and wet.
- The gait model is a coarse pose sampler, not biomechanics.
- The new object models are not measured.
- **A robust result in study 5 still needs real measurements** (`research/MEASUREMENT_PLAN_v0.md`, being drafted).
