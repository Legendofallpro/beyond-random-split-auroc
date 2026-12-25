# Preregistration — Study 4 Active 78 GHz `L2_deep` Learner Sanity Check (2026-11-26)

**Lead:** Antigravity (adaptive follow-up triggered by Study 9 Parts A & B).
**Status:** Written and committed BEFORE running the active 78 GHz `L2_deep` check. Study 4's original results (`results/physics/study4/partB.json`) remain untouched.

## Why this check is necessary (triggered by Study 9 findings)
- In Study 9, replacing the legacy Study 4/7/8 learners (`L1_legacy` + clipped 3-conv un-BatchNormed `L2`) with a 3-seed unclipped 5-block BatchNorm CNN (`L2_deep`, horizontal flip only) raised outdoor passive 94 GHz (`D = 1 m`) from `0.924 / 38% FA` (Study 8) to `0.991 / 7% FA` (Study 9 Part B, even with realistic dielectric-balanced benign objects and 10 classes).
- Study 4 Part B (active 78 GHz coherent radar, `D = 1 m` and `2 m`) also relied on the exact same legacy `L1` and 3-conv `L2` (where `L2` lost to `L1` on validation at `D = 2 m, R = 8 m`: `0.527 vs 0.567`).
- Before attributing the sharp divergence between active 78 GHz (`0.54–0.60 AUROC`) and passive 94 GHz (`0.98–0.99 AUROC`) to **coherent speckle + specular flat-plate miss vs. incoherent sky-illuminated radiometry**, we MUST verify that `L2_deep` does NOT also rescue active 78 GHz radar.

## Configuration & Protocol
- **Config tested:** Study 4 Part B `D = 1.0 m, R = 8.0 m` (`78 GHz / 4 GHz / 16 freq`, `9,801` elements, `157 × 157` back-projected pixels resampled to `128 × 128`, `SNR = 43.3 dB`, two-way cross-range resolution `1.54 cm` — **finer than passive 94 GHz `D = 1 m` at 8 m (`2.55 cm`) and 15 m (`4.79 cm`)**, and matching passive 94 GHz's `1 m` aperture).
- **Exact Study 4 Part B draws:** Exact `CLASSES_B` (8 classes), `300 train (240 fit / 60 val) / 100 test`, exact `SEED_ROOT = 2028`, exact `physics_metal_exact` Metal kernel, exact class-independent noise reference (`N_REF = 24`) and noise pool (`POOL_N = 64`), exact `to_log` images `L` (plus matched-empty `Le` for all rows so both `whole_empty` and `learnable_empty` controls are computed!).
- **Learners evaluated on `T1` (long gun vs. 6 benign) and `T0` (any object vs. none):**
  - `L1_legacy`: exact Study 4 `L1` (reproducing Study 4's `D = 1 m, R = 8 m` baseline `~0.54 AUROC / 89% FA`);
  - `L1_signed`: Study 9's 61-feature signed descriptor;
  - `L2_deep`: exact Study 9 3-seed unclipped 5-block BatchNorm CNN (`2026, 2027, 2028`, 30 epochs, horizontal flip only, `AdamW + CosineAnnealingLR`).
- **Controls:** `masked_1x`, `whole_empty (Le)`, and `learnable_empty` (`L2_deep` trained & tested on `Le`), all required in `[0.40, 0.60]`.

## Decision Rule & Verification
- Same Study 4/8/9 detectable bar: `T1 AUROC >= 0.90`, `test_sensitivity >= 0.85`, `max_benign_false_alarm <= 0.20`, and exact empty controls in `[0.40, 0.60]`.
- Also report carry-mode breakdown (`front_vertical`, `front_diagonal`, `side_leg`) to verify whether `L2_deep` gains any traction on exposed `side_leg` vs. under-coat carries.
- Independent numpy-only verifier (`tools/verify_study4_cnn_check.py`, `tol = 1e-9`) verifies every metric from saved scores before reporting.
