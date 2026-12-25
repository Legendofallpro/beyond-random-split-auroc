# Study 4 Active 78 GHz `L2_deep` Sanity Check Report (`physics/PREREGISTRATION_STUDY4_CNN_CHECK.md`)

**Date:** 2026-11-26  
**Code / preregistration:** `tools/physics_study4_cnn_check.py` (plan, code, verifier, and unit test committed at `99e9f4b` prior to execution)  
**Outputs:** `results/physics/study4_cnn_check/{results_active_D1_R8.json,scores_active_D1_R8_T1.npz,scores_active_D1_R8_T0.npz}`  
**Independent verification:** `tools/verify_study4_cnn_check.py` → **`VERIFIED (0 issues)`** (`tol = 1e-9`)

---

## Motivation & Experimental Setup

Study 9 showed that upgrading the passive 94 GHz classifier from Study 8's `L1_legacy` learner (positive-only clipped stats + shallow CNN) to an unclipped 3-seed 5-block BatchNorm CNN (`L2_deep`, horizontal-flip only) flipped outdoor passive 94 GHz from FAIL to PASS on thin coats (`a_coat = 0.9` in 8- and 10-class; `a_coat = 0.7` in 8-class). This preregistered sanity check tests whether the **exact same `L2_deep` learner** rescues Study 4's active 78 GHz long-range imaging result, or whether active 78 GHz remains genuinely physics-limited.

- **Exact Study 4 Part B configuration:** `f_c = 78 GHz`, `D = 1.0 m`, `R = 8.0 m` (`1.54 cm` cross-range resolution, `43.3 dB` SNR, exact Metal physical-optics forward + backprojection kernel `tools/physics_metal_exact.py`, identical seeds/draws/carry modes, 300 train + 100 test draws per class across 8 classes = 3,200 scenes plus 2,800 matched-empty scenes; `195 MB` cache).
- **Learners:** `L1_legacy`, `L1_signed`, and 3-seed `L2_deep` (`epochs = 25`), each paired with exact `whole_empty` and `learnable_empty` controls on both `T1` (long gun vs 6 benign classes) and `T0` (any object vs `none`).

---

## Results

### Table 1 — `T1` (Long Gun vs 6 Benign Classes, Active 78 GHz `D = 1 m, R = 8 m`)

| Learner | AUROC [95% CI] | Test Sens | Mean Benign FA | Max Benign FA (Worst Class) | `front_vert` | `front_diag` | `side_leg` | Rifle vs `umb / cru / tri` | `masked_1x` | `whole_empty` | `learn_empty` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|:---:|
| `L1_legacy` | 0.536 `[0.491, 0.582]` | 84.5% | 79.8% | **89%** (`crutch`) | 0.506 | 0.509 | 0.601 | `0.543 / 0.486 / 0.489` | 0.488 | 0.476 | 0.505 | **FAIL** |
| `L1_signed` | 0.539 `[0.493, 0.585]` | 86.0% | 81.2% | **89%** (`crutch`) | 0.502 | 0.517 | 0.604 | `0.522 / 0.471 / 0.461` | 0.488 | 0.481 | 0.501 | **FAIL** |
| **`L2_deep` (3-seed)** | **0.609** `[0.560, 0.658]` | **81.5%** | **68.7%** | **76%** (`crutch`, `laptop`) | **0.591** | **0.610** | **0.637** | **`0.635 / 0.565 / 0.556`** | **0.581** | **0.523** | **0.522** | **FAIL** |

*Per-benign-class FA under `L2_deep` (`T1`):* `crutch 76%`, `laptop 76%`, `tripod 75%`, `water_bottle 73%`, `umbrella 64%`, `none 48%`.  
*By gun (`L2_deep` `T1`):* `rifle 0.618` (`sens 79%`), `shotgun 0.601` (`sens 84%`).

### Table 2 — `T0` (Any Object vs `none`, Active 78 GHz `D = 1 m, R = 8 m`)

| Learner | AUROC [95% CI] | Test Sens | `none` FA | `front_vert` | `front_diag` | `side_leg` | `masked_1x` | `whole_empty` | `learn_empty` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `L1_legacy` | 0.669 `[0.618, 0.720]` | 87.6% | 71% | 0.580 | 0.660 | 0.769 | 0.557 | 0.455 | 0.536 | **FAIL** |
| `L1_signed` | 0.683 `[0.630, 0.734]` | 89.0% | 71% | 0.612 | 0.704 | 0.736 | 0.583 | 0.451 | 0.540 | **FAIL** |
| **`L2_deep` (3-seed)** | **0.881** `[0.852, 0.910]` | **88.1%** | **37%** | **0.892** | **0.836** | **0.913** | **0.805** | **0.507** | **0.524** | **FAIL** |

---

## Key Conclusions & Contrast With Study 9 (Passive 94 GHz)

1. **Active 78 GHz `T1` IS genuinely physics-limited, NOT learner-limited.** Upgrading from `L1_legacy` to the exact same 3-seed `L2_deep` CNN that overturned Study 8's passive 94 GHz verdict improves active 78 GHz `T1` by only **+0.073 AUROC (`0.536 → 0.609`)**, leaving worst benign FA at **76%** (`crutch 76%`, `laptop 76%`, `tripod 75%`) and pairwise `rifle vs crutch / tripod` near chance (**`0.565 / 0.556`**). Even on unoccluded `side_leg` carry, `L2_deep` reaches only `0.637` (`crutch 88%`, `laptop 85%`, `tripod 82%` FA).
2. **`T0` confirms both object visibility and zero pose leakage.** `L2_deep` detects *presence of an object* (`T0`) at **0.881** (`none` FA `37%`), while exact matched-empty controls (`whole_empty = 0.507`, `learnable_empty = 0.524`) sit squarely at chance. Just as in Study 9, the elevated `T0` `masked_1x = 0.805` reflects coherent backprojection PSF sidelobes extending outside the `1×` mask rather than a body-pose shortcut. Thus active 78 GHz at 8 m sees strong specular glints when *something* is carried, yet cannot separate long guns from benign long metal/flat items (`T1 = 0.609 / 76% FA`).
3. **Clean physics contrast for Section V of the paper:** Under the identical `D = 1 m` aperture and identical 3-seed `L2_deep` classifier, **active 78 GHz fails outright (`T1 = 0.609`, `76%` FA)** because narrow-angle specular backscatter collapses flat/cylindrical gun returns into look-alike glints, whereas **outdoor passive 94 GHz under clear sky (Study 9 Part B)** passes at `a_coat = 0.9` (`0.987–0.992`, `7–9%` FA) and fails indoors (`0.75–0.76`, `86–88%` FA) or under heavy coats (`a_coat = 0.5`, `29–37%` FA in 10-class).
