# Desk study 6: can design levers rescue long-gun identification on approach? (preregistered 2026-10-20, before any study-6 simulation)

Replaces `physics/DRAFT_STUDY6_design_levers.md`. The user approved pursuing study 6 on 2026-10-20. **Study 5 is not run**: study 4 was near chance, so a realism stress test would only confirm a negative.

## Why (from `physics/REPORT_STUDY4.md`)
Study 4's frontal single array (1 or 2 m aperture, 8–25 m) failed for two reasons:
- **angle:** the aperture spans ±1–7°, so the gun's flat parts mirror away and a side-carried rifle looks like a crutch;
- **depth:** under a coat the gun sits 2–4 cm in front of the skin, and a 2-D focal-plane image merges the two (about 0 dB contrast).

## Common design (unchanged from study 4 unless stated)
- **Classes, draws, seeds and carry modes:** study 4's 8 Part B classes, carry modes, body, coat and noise model (class-independent reference), and draws: 300 train with 240–299 as validation, 100 test per class.
- **Draws are shared:** body, object and pose come from study 4's seeds, so the baseline is identical.
- **Backend:** precise Metal kernel.
- **Learners:** L1, plus L2 as the 3-seed CNN ensemble; selection by validation AUROC, ties to L1.
- **Configuration:** **2 m effective aperture only** (the better study-4 aperture). Ranges **15 m and 8 m** only; 25 m was hopeless in study 4 and is the most expensive to rescue.
- **Baseline for comparison:** study 4's single frontal look at the same range and draws (`partB.json`).

## Levers (each a separate configuration)
**L-angle: three arrays.** Arrays at azimuth 0°, +45° and −45° about the person's position, all at the same range, imaging the same scene.
- Each array has its own learners.
- Fused score = mean of the three arrays' logits.

**L-path: walking past obliquely.** One frontal array.
- The person's body aspect relative to the array line of sight takes **7 values evenly spaced from −40° to +40°**, plus a jitter of U(−5°, +5°), as from a walkway passing the array.
- Range is interpolated linearly from 15 m (first look) to 8 m (last look).
- One learner shared over all looks (look index not given); fused score = mean logit over the 7 looks.
- Reported once, labelled "15 → 8 m approach".

**L-depth: 3-D imaging.** Frontal single array; back-projection to **9 depth slices**, focus range −8 cm to +8 cm in 2 cm steps (range resolution 3.75 cm).
- L2 input: the 9 slices as channels (first conv layer 9 → 16; otherwise study 2's CNN).
- L1 input: study-2 features of the max-over-depth image plus the same features of the argmax-depth map.

**L-combo:** L-angle with L-depth at every array.

## Tasks, metrics, decision rules
- **Tasks:** T1 (long gun vs 6 benign), T0 (object vs none), and pairwise rifle vs umbrella, crutch and tripod. Metrics as in study 4, including per carry mode.
- **Detectable:** study 4's definition: AUROC ≥ 0.90, every benign class ≤ 20% false alarms at the validation 90%-sensitivity threshold, test sensitivity ≥ 0.85, masked AUROC < 0.60.
- **A lever "rescues" the approach layer** if it is detectable at 15 m or 8 m. L-path counts if its fused 15 → 8 m approach is detectable.
- **Improvement vs baseline:** ΔAUROC and Δmax false alarm; differences under 0.03 / 5 pp are not interpreted (seed noise).
- **If no lever is detectable:** long-gun identification by mmW imaging on approach is recorded as **not supported in idealized physics** for these designs. The approach layer becomes "long metal object present" plus camera fusion, and physics work on long-gun identification stops.
- **Interpretation guard:** a rescue in idealized physics is still subject to the realism factors of study 5 (which would then be run on the rescuing configuration) and to real measurements.

## Gates (before any classification run)
- **G1 (unit tests):**
  - the three-array geometry is correct (each array's boresight passes through the person);
  - L-path aspect angles and ranges are as specified;
  - the 3-D back-projection on a point target peaks at the right depth slice and matches the 2-D focal-plane image at slice 0 within 1e-3;
  - with levers off, the pipeline is identical to study 4;
  - the full test suite passes.
- **G2 (smoke):** 2 draws per class, scratchpad only, no metrics read.

## Resources
- **Cost (rough):** L-angle about 3× study 4 at 2 m, 15 + 8 m; L-path 7 looks; L-depth about 9× back-projection; L-combo about 27× back-projection.
- **Projection rule:** smoke projects the hours. If the total exceeds 20 h, run order is **L-angle, L-depth, L-path, L-combo**, stopping before a lever that would exceed 20 h; anything not run is reported as such.
- **Storage:** cache in `cache/physics_study6/` (max 15 GB); results in `results/physics/study6/`; disk is checked per class, stopping below 40 GB.

## Limits
- As study 4: idealized physical optics, simplified body, ASSUMED objects.
- Arrays at ±45° assume clear lines of sight and synchronised imaging.
- L-path assumes perfect tracking of position and aspect.
- Micro-Doppler or gait cues (`research/TTU_MICRODOPPLER_AUDIT.md`) are a separate track, not tested here.
