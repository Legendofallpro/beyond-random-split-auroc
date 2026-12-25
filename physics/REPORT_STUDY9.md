# Desk study 9: passive 94 GHz learner, material-shortcut, control, and 2×2 mechanism audit — report (2026-11-26)

**Preregistration:** `physics/PREREGISTRATION_STUDY9.md` (committed at `0b8016e` before any Study-9 simulation or evaluation).
**Code:** `tools/physics_study9.py` (commit `0b8016e`).
**Simulations:** Part B (`cache/physics_study9_partB`, 10 classes × 400 draws × 4 configs, 483.8 s on 4 CPU workers, `3.4 GB`); Part C (`cache/physics_study9_partC`, 8 classes × 400 draws × 4 cells, 336.4 s on 4 CPU workers, `2.9 GB`). Bit-equality QA passed: `C11_2path_coatOnSkin == Study 8 94G_D1_outdoor_a0.7` (`max_diff = 0.0`) and `Part B rifle == Study 8 rifle` (`max_diff = 0.0`).
**Results:** `results/physics/study9/{study9,partA,partB_8class,partB_10class,partC_ablation}.json`, score caches under `results/physics/study9/eval_cache/`. Study 1–8 caches, score files, JSONs, and reports remain untouched.
**Verification:** `tools/verify_study9.py` (pure numpy, no imports from study modules) recomputed every stage of Parts A, B (8- and 10-class), and C from saved score files: **VERIFIED (19 blocks checked, 0 issues, tol `1e-9`)**.

---

## Executive summary (revises Study 8's unqualified negative conclusion)

Study 8 (`physics/REPORT_STUDY8.md`) concluded that corrected two-path passive 94 GHz radiometry is **"not supported even at `a_coat = 0.9`"** (`AUROC 0.924`, worst FA `38%`). Study 9 proves that Study 8's failure was driven by **reusing broken active-radar learners** (`L1_legacy`, blind to cold sky-reflecting pixels `L < -1`, and `L2`, a clipped 3-conv un-BatchNormed CNN with vertical flips that never beat `L1`), while also exposing and fixing a **warm-dielectric-stock material shortcut** in Part B's geometry:

1. **Part A (Exact Study 8 cache audit):** Replacing Study 8's learners with a standard unclipped 3-seed 5-block BatchNorm CNN (`L2_deep`, horizontal flip only) flips Study 8's cached `outdoor D = 1 m` images from FAIL everywhere to **PASS down to `a_coat = 0.5`** (`a=0.9`: **0.9970 / 3% FA**; `a=0.7`: **0.9955 / 3% FA**; `a=0.5`: **0.9852 / 8% FA**; all empty controls clean `0.48–0.54`). However, a polarity ablation on `a=0.9` exposes a severe material shortcut in Study 8's geometry: **`HOT_ONLY (L >= 0)`** (erasing all cold metal sky reflections) still passes at **0.9925 / 6% FA**, whereas **`COLD_ONLY (L <= 0)`** fails at **0.8754 / 59% FA** because only `rifle` and `shotgun` had large warm dielectric stocks while benign objects were modeled as bare metal.
2. **Part B (Primary scientific test — realistic dielectric-balanced benign objects, guns 100% bit-identical):** Giving everyday benign items realistic polymer/wood/composite/water components (polymer-shelled laptops, sleeved umbrellas, polymer-cuffed/wooden crutches, composite-legged/polymer-head tripods, polymer/water bottles) **eliminates the `a_coat = 0.5` false pass** and yields a sharp, physical, coat-limited threshold outdoors under clear sky (`D = 1 m, NETD = 1 K`, all empty controls clean `0.48–0.54`):
   - **8-class matched benchmark:** passes at `>= 15 m` down to **`a_coat = 0.7`** (`a=0.9`: `15 m` **0.9894 / 7% FA**, cum **0.9917 / 8% FA**; `a=0.7`: `15 m` **0.9760 / 15% FA**, cum **0.9840 / 13% FA**; `a=0.5`: fails at 15 m `0.9579 / 24% FA`, borderline passes at 8 m cum `0.9754 / 20% FA`).
   - **10-class extended benchmark (adding Study 5's `guitar_case` and `hockey_stick`):** passes at `>= 15 m` ONLY at **`a_coat = 0.9`** (`15 m` **0.9874 / 9% FA**, cum **0.9914 / 7% FA**), fails at `>= 15 m` for `a_coat = 0.7` (`15 m` `0.9679 / 21% FA`, cum `0.9795 / 21% FA`, `tripod` limiting at `21%`; single `8 m` passes at `0.9813`), and **fails everywhere at `a_coat = 0.5`** (`15 m` `0.9484 / 37% FA`, cum `0.9627 / 29% FA`, `tripod 29%`).
   - **Indoors (`indoor a_coat = 0.9`):** **still fails completely** (`0.748–0.763 AUROC / 86–88% FA`). Without cold clear-sky illumination, passive 94 GHz cannot detect concealed long guns even with `L2_deep`.
   - **Limiting confuser:** Once benign materials are realistic, **`tripod`** (a long compound metal+dielectric object) becomes the #1 false-alarm driver (`21%` at `a=0.7`, `29%` at `a=0.5` in 10-class), followed by `laptop` and `water_bottle`.
3. **Part C (Exact 2×2 Study 7 → Study 8 mechanism ablation at `a_coat = 0.7`):** Under Study 7/8's `L1_legacy` (cum `25+15+8`), `C00 (1-path, obj-only)` passes (**0.9842 / 7% FA**); adding 2-path alone (`C10`) drops AUROC by `−0.034` and raises FA to `31%`; adding coat-on-skin alone (`C01`) drops AUROC by `−0.018` and raises FA to `23%`; applying **both together** (`C11`, exact Study 8) produces a **super-additive interaction of `−0.058` AUROC** (total `−0.110`, to `0.8738 / 48% FA`), proving that Study 7 → Study 8's drop under `L1` was NOT caused by incoming sky path alone, but by the **interaction** of incoming-path warming (dimming cold metal) and coat-on-skin (shrinking warm-stock-vs-skin contrast).
4. **Clean `T0` & mask-dilation control audit (refutes Study 8's "pose leak" hypothesis):** On `a_coat = 0.9`, expanding the object mask from `1x` to `3x` reduces outside-mask residual `|T0 - T0_e|` from `6.0 / 14.5 / 55.1 K` down to `1.4 / 1.7 / 2.1 K` and moves `T0` masked AUROC from `0.834 / 0.777 / 0.369` toward chance (`0.561 / 0.620 / 0.507`). Replacing the entire image with matched-empty `Le` gives **`whole_empty` `T0 = 0.476 / 0.525 / 0.512`** (`T1 = 0.500 / 0.491 / 0.503`), and **`T0` `learnable_empty` (`L2_deep` trained & tested on `Le`) = `0.511 / 0.520 / 0.494`**. Carry mode does NOT change body pose; the Study 6–8 `T0` masked anomaly was finite-radius + `sinc²` PSF sidelobe leakage outside the 1-beamwidth centerline mask.

---

## Tables

### 1. Part A — Exact Study 8 Cache Audit (`cache/physics_study8`, Outdoor & Indoor `D = 1 m, NETD = 1 K`)

| Config | Learner | 15 m AUROC / max FA | Cum `25+15+8` AUROC / Sens / max FA | `whole_empty` / `learnable_empty` | Pass? |
|---|---|---:|---:|---:|---|
| `outdoor a=0.9` | `L1_legacy` | 0.9084 / 51% | 0.9237 / 0.88 / 38% | 0.497 / 0.520 | No |
| `outdoor a=0.9` | `L1_signed` | 0.9266 / 38% | 0.9383 / 0.88 / 36% | 0.501 / 0.518 | No |
| `outdoor a=0.9` | `L2_deep` (3-seed) | **0.9971 / 2%** | **0.9970 / 0.90 / 3%** | 0.527 / 0.489 | **Yes** |
| `outdoor a=0.7` | `L1_legacy` / `L2_deep` | 0.8399 (59%) / **0.9898 (4%)** | 0.8738 (48%) / **0.9955 (3%)** | 0.538 / 0.501 | No / **Yes** |
| `outdoor a=0.5` | `L1_legacy` / `L2_deep` | 0.7697 (80%) / **0.9743 (13%)** | 0.8575 (68%) / **0.9852 (8%)** | 0.534 / 0.489 | No / **Yes** |
| `indoor a=0.9` | `L1_legacy` / `L2_deep` | 0.5473 (85%) / 0.6903 (83%) | 0.5667 (93%) / 0.7247 (89%) | 0.484 / 0.503 | No / No |
| `a=0.9 HOT_ONLY (L>=0)` | `L2_deep` | **0.9889 / 9%** | **0.9925 / 0.86 / 6%** | — / 0.469 | **Yes (shortcut!)** |
| `a=0.9 COLD_ONLY (L<=0)` | `L2_deep` | 0.8341 / 64% | 0.8754 / 0.92 / 59% | — / 0.520 | No |

### 2. Part B — Realistic Dielectric-Balanced Benign Objects (`D = 1 m, NETD = 1 K`, chosen passive learner = `L2_deep`)

| Benchmark | Config | 15 m AUROC / Sens / max FA | Cum `25+15+8` AUROC / Sens / max FA (worst class) | `whole_empty` / `ctrl` | Pass `>=15 m` / `>=8 m` |
|---|---|---:|---:|---:|---|
| 8-class matched | `outdoor a=0.9` | **0.9894 / 0.92 / 7%** | **0.9917 / 0.93 / 8%** (laptop 8%, tripod 6%) | 0.524 / 0.489 | **Yes / Yes** |
| 8-class matched | `outdoor a=0.7` | **0.9760 / 0.90 / 15%** | **0.9840 / 0.93 / 13%** (laptop 13%, tripod 11%) | 0.522 / 0.501 | **Yes / Yes** |
| 8-class matched | `outdoor a=0.5` | 0.9579 / 0.91 / 24% | **0.9754 / 0.91 / 20%** (tripod 20%, laptop 14%) | 0.540 / 0.489 | No / **Yes (8 m)** |
| 8-class matched | `indoor a=0.9` | 0.7037 / 0.89 / 82% | 0.7634 / 0.90 / 86% (tripod 86%) | 0.510 / 0.503 | No / No |
| 10-class extended | `outdoor a=0.9` | **0.9874 / 0.92 / 9%** | **0.9914 / 0.94 / 7%** (tripod 7%, laptop 6%) | 0.534 / 0.496 | **Yes / Yes** |
| 10-class extended | `outdoor a=0.7` | 0.9679 / 0.90 / 21% | 0.9795 / 0.94 / 21% (tripod 21%, crutch/umb 13%) | 0.542 / 0.508 | No / **Yes (8 m single)** |
| 10-class extended | `outdoor a=0.5` | 0.9484 / 0.94 / 37% | 0.9627 / 0.93 / 29% (tripod 29%, bottle 20%, lap 18%) | 0.529 / 0.505 | No / No |
| 10-class extended | `indoor a=0.9` | 0.6967 / 0.92 / 93% | 0.7481 / 0.91 / 88% (tripod 88%) | 0.532 / 0.503 | No / No |

*Note on `L1_signed` in Part B:* Linear global features (`L1_signed`) still fail everywhere (`42–44%` FA at `a=0.9`, `36–45%` at `a=0.7`, `49–65%` at `a=0.5`). Spatial structure learned by `L2_deep` (juxtaposition of warm dielectric stock and cold metal barrel/receiver at `2.6–4.8 cm` speckle-free optical resolution) is what separates long guns from realistic benign lookalikes under thin coats.

### 3. Part C — Exact 2×2 Study 7 → Study 8 Mechanism Ablation (`outdoor D = 1 m, a_coat = 0.7`, cum `25+15+8`)

| Cell | Transfer | Skin coat | `L1_legacy` AUROC / max FA | `L1_signed` AUROC / max FA | `L2_deep` AUROC / max FA |
|---|---|---|---:|---:|---:|
| `C00` | 1-path | object-only | **0.9842 / 7%** | **0.9875 / 9%** | **0.9999 / 0%** |
| `C10` | 2-path | object-only | 0.9506 / 31% (`−0.034`) | 0.9538 / 34% (`−0.034`) | 0.9980 / 4% |
| `C01` | 1-path | coat-on-skin | 0.9657 / 23% (`−0.018`) | 0.9736 / 28% (`−0.014`) | 0.9997 / 1% |
| `C11` (= Study 8) | 2-path | coat-on-skin | 0.8738 / 48% (`−0.110`; **int. `−0.058`**) | 0.8909 / 43% (`−0.097`; **int. `−0.049`**) | 0.9955 / 3% |

### 4. Clean `T0` & Mask-Dilation Control Audit (`outdoor D = 1 m, a_coat = 0.9`)

| Range | `1x` mask residual / `T0` / `T1` | `2x` mask residual / `T0` / `T1` | `3x` mask residual / `T0` / `T1` | `whole_empty Le` `T0` / `T1` | `T0` `learnable_empty` (`L2_deep`) |
|---|---:|---:|---:|---:|---:|
| 25 m | `6.00 K` / `0.834` / `0.425` | `2.40 K` / `0.671` / `0.476` | `1.39 K` / `0.561` / `0.496` | **0.476 / 0.500** | **0.511** |
| 15 m | `14.54 K` / `0.777` / `0.437` | `2.80 K` / `0.694` / `0.456` | `1.66 K` / `0.620` / `0.472` | **0.525 / 0.491** | **0.520** |
| 8 m | `55.12 K` / `0.369` / `0.447` | `6.67 K` / `0.477` / `0.460` | `2.06 K` / `0.507` / `0.479` | **0.512 / 0.503** | **0.494** |

---

## Limits & Implications for Manuscript Section V-B and Figure 3

- **Do NOT claim corrected passive 94 GHz is "ruled out even at `a_coat = 0.9`".** Instead, report the complete scientific arc: Study 7's `0.982 / 10%` dropped to `0.924 / 38%` in Study 8 under `L1_legacy` via the super-additive interaction of two-path transfer and coat-on-skin (Part C), yet a proper unclipped passive CNN (`L2_deep`) passes Study 8's cache even at `a = 0.5` largely via a warm-dielectric-stock material shortcut (Part A). Once realistic mixed-material benign objects are modeled (Part B), idealized clear-sky outdoor passive 94 GHz (`D = 1 m`) **conditionally passes ONLY for thin coats (`a_coat >= 0.7–0.9`, i.e., `<= 0.5–1.5 dB` one-way loss)**, fails under heavier outerwear (`a_coat = 0.5`, 10-class `29–37%` FA driven by `tripod`), and fails completely indoors (`86–88%` FA).
- **Interpretation guard:** This conditional pass remains strictly an **idealized upper bound** (flat non-scattering garments, no drape/air gaps, rigid snapshots, clear overhead sky only, `1 m` optics, single body model). Measuring real coat transmission/scattering at 94 GHz and outdoor sky/overcast contrast remains required before any field claim.
- **Trigger for active 78 GHz check:** Because `L2_deep` overturned Study 8's negative verdict, `physics/PREREGISTRATION_STUDY4_CNN_CHECK.md` tests `L2_deep` on active 78 GHz (`D = 1 m, R = 8 m`) to confirm whether active radar remains negative under the exact same learner.
