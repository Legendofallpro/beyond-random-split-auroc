# Desk study 3: what could bring false alarms down, and how far to trust the simulator (preregistered 2026-10-19, before any study-3 simulation)

## Context
**Study 2** (`physics/REPORT_STUDY2.md`):
- The walk-through panel B1 (0.4 m effective aperture) at **1 m** separates weapons from 6 benign classes at AUROC 0.90.
- But false alarms at 90% weapon sensitivity are 37–51% for several benign classes. Driver: the zirconia ceramic knife.
- At 0.5 m it is nearly screening-ready, failing only on keys at 22%.

**Real data:**
- THz, 10 people: 33% of benign images and 50% of people falsely flagged.
- Oviedo, mannequin: 0.98, but its only benign items are flour and nothing.

**Correction:** apertures here are **effective (monostatic-equivalent)** sizes; see `physics/CORRECTION_2026-10-18_mimo_aperture.md`.

## Questions
- **S3-A, calibration against real data.** Does the simulator reproduce the *real* Oviedo contrast between object classes and an empty torso? Which body reflectance makes it match, skin or a weaker reflector?
  - This tells us how far Oviedo's mannequin result (0.98) would transfer to people, and how optimistic the simulator is.
- **S3-B, levers at the walk-through panel at 1 m**, the realistic walk-through distance where study 2 failed:
  - **B-ap:** does a larger effective aperture, **0.6 m** or **0.8 m**, bring every benign class to ≤ 20% false alarms at 90% weapon sensitivity?
  - **B-look:** does **multi-look** with the 0.4 m panel achieve it? Model: 3 looks as the person passes or turns, at −10°, 0° and +10° about the vertical torso axis, combined incoherently by averaging image magnitudes, which needs no motion tracking.

## Part A: calibration (configuration H1-cal)
**Geometry:** as study 2's H1 (65.15 GHz, 9.5 GHz bandwidth, 0.2 m, 0.10 m effective aperture). This is the band and range of the Oviedo Vayyar scanner.

**Classes:** none, knife_metal, knife_ceramic, pistol3d. Study-2 object models are unchanged. These are the classes Oviedo shares with our models: no object, metal knife, ceramic knife, gun.

**Body reflectance R** (power reflectance of the torso surface; study 2 used skin 0.615 ± 0.088), as **three runs:**
- 0.615 (skin);
- 0.15;
- 0.04 (a weak reflector, e.g. plastic or fabric-covered mannequin; ASSUMED range, the mannequin material is undocumented).

**Draws:** 100 per class per R, test-style draws, no training needed.

**Metric:** peak-to-median ratio, PMR = (99th percentile of image magnitude) / (median magnitude).
- It is invariant to any per-image linear scaling, so it is comparable with Oviedo's 8-bit pseudo-images.
- **Real side:** the PMR of √(re² + im²) after removing the fixed offsets 128/122, from Oviedo unique frames: 2,000 random frames per class, 400 per clothing block, seed 2026.
- **Compared quantity:** the **ratio** PMR(class) / PMR(none), sim vs real.

**Decision rules:**
- **Ordering agrees** if the simulated rank order of the three weapon classes by PMR ratio matches the real order.
- **Best-matching R** = the R minimising the mean absolute log-ratio error over the three weapon classes.
- **If the best match is R = 0.04 or 0.15 rather than skin,** we conclude that Oviedo's objects stand out more than they would on a person. The size of that gap, at skin vs at the best R, is reported as a **transfer discount** on Oviedo's result.
- **If no R reproduces the ordering,** the simulator's object models are flagged as not calibrated for this sensor, and S3-B is interpreted with extra caution.

## Part B: levers at 1 m (configurations B1-ap0.6, B1-ap0.8, B1-look3)
**Inherited from study 2 (B1@1m), unchanged:**
- 9 classes;
- object and body models; skin R = 0.615;
- frequency 78 GHz and 4 GHz bandwidth;
- 20 × 20 cm image patch;
- 300 train / 100 test draws per class;
- features, learners (L1 logistic regression, L2 CNN) and leakage control;
- metal-detector features are not used.

**Seeds:**
- The 0.4 m single-look reference is **re-evaluated from study 2's cached B1@1m images** with the corrected threshold rule below, so all of Part B uses the same rule.
- The new configurations reuse study 2's scene seeds, so body and object draws match.

**Configurations:**
- **B1-ap0.6, B1-ap0.8:** 0.6 × 0.6 m and 0.8 × 0.8 m effective apertures, sparse-sampled by study 1's rule (grating lobes outside the scene).
- **B1-look3:** 0.4 m aperture, 3 looks at −10°, 0° and +10°.
  - Body and object rotate rigidly together about a vertical axis through the torso centre, 0.12 m behind the body surface (ASSUMED).
  - Each look is imaged separately on the same 2-D grid; the image is the mean of the 3 magnitudes.
  - The noise per look is independent, at the single-look SNR.

**Threshold rule (fixes study 2's acknowledged optimism):**
- 60 of the 300 training draws per class (fixed indices 240–299) are held out as validation.
- Learners train on the remaining 240.
- The weapon-sensitivity-90% threshold is set on the **validation** draws.

**Tasks:** T1 weapon vs non-weapon (primary), T2 pistol vs non-weapon, T3 knives vs non-weapon.

**Metrics:**
- test AUROC with 95% bootstrap CI;
- leakage-masked AUROC;
- test sensitivity at the validation threshold;
- false-alarm rate per benign class (none, keys, phone_case, belt_buckle, wallet_coins, powerbank_box).

**Decision rules (T1, best image learner by validation AUROC):**
- **Screening-ready** = every benign class ≤ 20% false alarms at the validation threshold, test sensitivity ≥ 0.85, and the leakage control not flagged (masked AUROC < 0.60).
- **Aperture answer:** the smallest effective aperture in {0.4, 0.6, 0.8} m that is screening-ready at 1 m, or "none up to 0.8 m".
- **Multi-look answer:** B1-look3 is "decisive" if it is screening-ready, and "helps" if mean benign false alarms fall ≥ 10 pp vs the 0.4 m reference.
- **AUROC bands as before:** ≥ 0.90 promising; 0.70–0.90 uncertain; < 0.70 not supported.

## Run order and resources
- **Order:** H1-cal (about 30 min), then B1-look3 (about 2.7 h), B1-ap0.6 (about 2 h), B1-ap0.8 (about 3.5 h). Longest last.
- Per-class checkpointing; detached run.
- About 0.5 GB of cache in `cache/physics_study3/`; results in `results/physics/study3/`.
- Study-2 caches and results are only read.

## Limits fixed in advance
- Idealized physical optics: no multipath, no polarization, no self-occlusion inside objects.
- One pistol design; zirconia permittivity assumed.
- Rigid-body multi-look is optimistic about real walking motion.
- Calibration rests on one scale-free contrast metric, and Oviedo images are max-over-depth projections, whereas ours are focal-plane images. A mismatch in absolute values is expected; ratios and ordering are what we compare.
- Not addressed: person-to-person threshold transfer (THz finding). The simulated body texture does not model real between-person variation credibly.
