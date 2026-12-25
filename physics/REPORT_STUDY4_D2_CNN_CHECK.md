# Study 4 Active 78 GHz `D = 2.0 m, R = 8.0 m` `L2_deep` Sanity Check Report

**Date:** 2026-11-29  
**Preregistration:** [PREREGISTRATION_STUDY4_D2_CNN_CHECK.md](file://<WORKSPACE_ROOT>)  
**Driver & Verifier:** [physics_study4_d2_cnn_check.py](file://<WORKSPACE_ROOT>), [verify_study4_d2_cnn_check.py](file://<WORKSPACE_ROOT>)  
**Outputs:** `results/physics/study4_d2_cnn_check/{results_active_D2_R8.json,scores_active_D2_R8_T1.npz,scores_active_D2_R8_T0.npz}`  
**Verification status:** **`VERIFIED (0 issues)`** (`tol = 1e-9`)

---

## 1. Experimental Setup

Tested Study 4 Part B's finest active 78 GHz configuration (`D = 2.0 m, R = 8.0 m`, `0.77 cm` two-way cross-range resolution, `38,809` array elements, `16` frequencies `76–80 GHz`, `37.2 dB` SNR, pool seed `4012`, `physics_metal_exact` Metal kernel, exact `CLASSES_B` `300 train [240 fit / 60 val] / 100 test` draws per class) under the exact same 3-seed unclipped 5-block BatchNorm CNN (`L2_deep`, `epochs = 30`, seeds `2026, 2027, 2028`) that overturned Study 8 passive 94 GHz.

---

## 2. Results

### Table 1 — `T1` (Long Gun vs. 6 Benign Classes, Active 78 GHz `D = 2.0 m, R = 8.0 m`)

| Learner | AUROC [95% CI] | Test Sens | Mean Benign FA | Max Benign FA (Worst Class) | `front_vert` | `front_diag` | `side_leg` | Rifle vs `umb / cru / tri` | `masked_1x` | `whole_empty` | `learn_empty` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|:---:|
| `L1_legacy` | 0.5945 `[0.5499, 0.6377]` | 90.0% | 82.8% | **91.0%** (`crutch`) | 0.6342 | 0.5396 | 0.6149 | `0.6095 / 0.5231 / 0.4967` | 0.5440 | 0.5155 | 0.5342 | **FAIL** |
| `L1_signed` | 0.5861 `[0.5383, 0.6293]` | 88.5% | 85.3% | **92.0%** (`tripod`) | 0.5993 | 0.5756 | 0.5921 | `0.5937 / 0.5812 / 0.4641` | 0.5432 | 0.5089 | 0.5360 | **FAIL** |
| **`L2_deep` (3-seed)** | **0.7092** `[0.6660, 0.7502]` | **85.0%** | **64.5%** | **84.0%** (`tripod`) | **0.6912** | **0.6782** | **0.7629** | **`0.7398 / 0.6945 / 0.5822`** | **0.5872** | **0.4981** | **0.5180** | **FAIL** |

*Per-benign-class FA under `L2_deep` (`T1`):* `tripod 84.0%`, `laptop 77.0%`, `crutch 69.0%`, `umbrella 65.0%`, `water_bottle 61.0%`, `none 31.0%`.  
*By gun (`L2_deep` `T1`):* `rifle 0.7031` (`sens 86.0%`), `shotgun 0.7153` (`sens 84.0%`).

### Table 2 — `T0` (Any Object vs. `none`, Active 78 GHz `D = 2.0 m, R = 8.0 m`)

| Learner | AUROC [95% CI] | Test Sens | `none` FA | `front_vert` | `front_diag` | `side_leg` | `masked_1x` | `whole_empty` | `learn_empty` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `L1_legacy` | 0.7117 `[0.6657, 0.7590]` | 88.4% | 73.0% | 0.7189 | 0.5985 | 0.8195 | 0.5930 | 0.4670 | 0.5048 |
| `L1_signed` | 0.7335 `[0.6883, 0.7789]` | 86.1% | 67.0% | 0.7488 | 0.6154 | 0.8431 | 0.6171 | 0.4709 | 0.5044 |
| **`L2_deep` (3-seed)** | **0.9623** `[0.9494, 0.9747]` | **89.0%** | **8.0%** | **0.9621** | **0.9318** | **0.9870** | **0.8760** | **0.5129** | **0.5004** |

---

## 3. Comparison With `D = 1.0 m` and Passive 94 GHz

1. **Resolution & CNN capacity help `T0` anomaly presence (`0.881 -> 0.9623`, `8% none FA`), yet still FAIL `T1` shape discrimination (`0.609 -> 0.7092`, `84.0%` max benign FA):** Even with a `2.0 m` (`38,809`-element) active coherent array delivering **`0.77 cm` cross-range resolution** at `R = 8 m` (**3.3× finer** than passive 94 GHz `D = 1 m` at 8 m, `2.55 cm`), `L2_deep` reaches only `0.7092` on `T1` (`tripod 84% FA`, `laptop 77% FA`, `crutch 69% FA`; `rifle vs tripod = 0.5822`), far below the `>= 0.90 / <= 20% FA` detection bar.
2. **Exact empty controls confirm zero shortcut (`[0.4670, 0.5360]`):** Every `whole_empty` and `learnable_empty` AUROC sits squarely inside `[0.40, 0.60]` (`L2_deep` `T1`: `0.4981 / 0.5180`; `T0`: `0.5129 / 0.5004`).
3. **Physics conclusion holds across the entire Study 4 active grid:** Coherent radar at 8–25 m detects carried anomalies strongly (`T0 = 0.9623` at `D = 2.0 m, R = 8.0 m`), but specular flat-plate drop-outs and coherent glint speckle defeat long-gun vs. benign metallic clutter discrimination even at sub-centimeter active diffraction resolution.
