# Preregistration — Study 4 Active 78 GHz `D = 2.0 m, R = 8.0 m` `L2_deep` CNN Sanity Check

**Date:** 2026-11-26  
**Status:** Written and committed BEFORE simulating or evaluating `D = 2.0 m, R = 8.0 m`.

## Motivation

In `physics/REPORT_STUDY4_CNN_CHECK.md` (`D = 1.0 m, R = 8.0 m`, 1.54 cm resolution, `43.3 dB` SNR, `9,801` elements), replacing legacy Study 4/7/8 learners with `L2_deep` yielded `T1 AUROC = 0.684` (`89%` max benign FA; `learnable_empty = 0.453`), leaving active 78 GHz well below the `>= 0.90 / <= 20% FA` bar. However, Study 4 Part B's finest active configuration was **`D = 2.0 m, R = 8.0 m`** (`0.77 cm` two-way cross-range resolution, `38,809` elements, `37.2 dB` SNR), where Study 4's un-BatchNormed legacy `L2` scored `0.579` (behind `L1` at `0.625`). Before concluding that active 78 GHz radar fails `T1` across the entire Study 4 grid under modern CNNs, we test `L2_deep` directly at `D = 2.0 m, R = 8.0 m`.

## Fixed Protocol
- **Exact Study 4 Part B `D = 2.0 m, R = 8.0 m` setup:** `IA_D2 = 1`, `IL_R8 = 2`, `38,809` elements, `16` frequencies (`76–80 GHz`), `SNR = 37.2 dB`, class-independent torso-box noise reference (`N_REF = 24`), noise pool (`POOL_N = 64`, exact Study 4 pool seed `4000 + 10 * 1 + 2 = 4012`), exact `CLASSES_B` (8 classes, `300 train [240 fit / 60 val] / 100 test` per class), exact `SEED_ROOT = 2028`, exact `physics_metal_exact` Metal kernel, and exact `to_log` images `L` plus matched-empty `Le` for every row.
- **Learners on `T1` (long gun vs 6 benign) and `T0` (any object vs none):**
  - `L1_legacy`, `L1_signed`, and 3-seed `L2_deep` (`seeds = (2026, 2027, 2028)`, `30` epochs, horizontal flip only, `AdamW + CosineAnnealingLR`).
- **Controls:** `masked_1x`, `whole_empty (Le)`, and `learnable_empty` (`L2_deep` trained and tested on `Le`), all required in `[0.40, 0.60]`.

## Decision & Compute Gate
- **1-block compute benchmark first:** Run 1 block (`100` draws + matched empty) and measure wall time & disk/memory; continue full `all` only if `<= 8 min/block` and zero OOM, otherwise re-plan.
- **Detectable bar:** `T1 AUROC >= 0.90`, `test_sensitivity_at_val_threshold >= 0.85`, `max_benign_false_alarm <= 0.20`, and empty controls in `[0.40, 0.60]`.
- Verified independently by NumPy-only `tools/verify_study4_d2_cnn_check.py` (`tol = 1e-9`).
