# Desk study 9: passive 94 GHz learner, material-shortcut, control, and 2×2 mechanism audit (preregistered 2026-11-25, before any Study-9 run)

**Lead:** Antigravity (following up on Study 8, `physics/REPORT_STUDY8.md`).
**Status:** Preregistered BEFORE running Study-9 simulations or full evaluations. Nothing in Study 1–8 caches, score files, JSONs, or reports is modified or overwritten.

## Prior exposure (declared explicitly)
During a pre-manuscript audit of `cache/physics_study8`, read-only diagnostics revealed two confounding issues in Study 8 (`physics/REPORT_STUDY8.md`) and one misattributed control failure:
1. **Active-radar learners reused on passive images:** Study 8 reused Study 4's active-radar `L1` (which only histograms `[-1, +3]` and percentiles `[50..100]`, blind to cold sky-reflecting metal pixels `L < -1` down to `−16.2`) and `L2` (3-conv CNN, no BatchNorm, vertical flips, `np.clip(L, -2, 4)` clipping 4–11% of object pixels, which never beat `L1`). A single-seed unclipped 5-block BatchNorm CNN (`L2_deep`, horizontal flip only) trained on Study 8's cached `94G_D1_outdoor` images jumped from Study 8's `0.924 / 38% FA` to `~0.995 / 3% FA` at `a_coat = 0.9` (and `~0.959 / 18% FA` at `a_coat = 0.5`, 15 m) with clean learnable-empty controls (`~0.51`).
2. **Material shortcut in Part B benign geometry (`tools/physics_study4_geometry.py`):** Only `rifle` (`POLY_R = 0.07`, emissivity 0.93) and `shotgun` (`WOOD_R ≈ 0.029`, emissivity 0.97) have large warm opaque dielectric stocks, whereas Part B's `laptop`, `water_bottle`, `crutch`, and `tripod` are modeled as 100% bare metal (`R = 1.0`), and `umbrella` has bare exposed ribs with only a 12 cm polymer handle. A 1-seed polarity split on Study 8 `a_coat = 0.9` at 15 m showed `HOT_ONLY (L >= 0)` alone reached `0.977 AUROC / 13% FA`, whereas `COLD_ONLY (L <= 0)` dropped to `0.789 AUROC / 73% FA`.
3. **`T0` masked-control failure is PSF/footprint leakage, not pose leak:** `make_body_full` does not depend on carry mode or object class; whole matched-empty `Le` gives `T0` AUROC ~0.50, while `max |T0 - T0_e|` outside the 1-beamwidth centerline mask reaches 6–55 K due to cylinder radius and `sinc²` PSF sidelobes.

Because of this prior exposure, **Part A** is an audit/confirmation on Study 8's fixed cache, whereas **Part B** (fresh simulation with realistic dielectric-balanced benign objects) and **Part C** (exact 2×2 Study 7→8 mechanism ablation) are fresh tests of preregistered hypotheses.

## Questions
1. **Part A (Study 8 cache audit):** When evaluated with passive-appropriate learners (`L1_signed` + 3-seed `L2_deep`) and verified controls (`whole_empty` + `learnable_empty`), what is the true performance on Study 8's cached images, how much of it relies on `HOT_ONLY` vs. `COLD_ONLY`, and do wider masks (`2x`, `3x`) and whole-empty `Le` confirm zero pose leakage for `T0`?
2. **Part B (Primary scientific test — realistic benign materials):** Keeping `rifle` and `shotgun` **100% bit-identical** to Study 4/7/8, when everyday benign objects include realistic dielectric components (polymer-shelled laptops, sleeved umbrellas, polymer-cuffed/wooden crutches, composite-legged/polymer-head tripods, polymer/water-filled bottles — plus Study 5's `guitar_case` and `hockey_stick` in the extended 10-class set), does outdoor passive 94 GHz (`D = 1 m, NETD = 1 K`) with `L2_deep` still pass the detectable threshold, and down to what `a_coat ∈ {0.9, 0.7, 0.5}`?
3. **Part C (2×2 Study 7 → Study 8 mechanism ablation):** At outdoor `D = 1 m`, `a_coat = 0.7` (matching Study 7's median 1.5 dB one-way coat loss), how much of the Study 7 → Study 8 contrast/AUROC change comes from (i) 1-path → 2-path transfer vs. (ii) object-only coat → coat-on-skin vs. their interaction, under both `L1_legacy` and `L2_deep`?

## Model & Experiment Specification

### Learners (all evaluated per config × range; primary rule fixed in advance)
- **`L1_legacy`:** Exact Study 4/7/8 37-feature descriptor (`tools/physics_evaluate.py:features`) + L2 logistic regression (`fit_logreg_logit`). Baseline for exact reproduction.
- **`L1_signed`:** Passive-appropriate 61-feature signed descriptor:
  - 12-bin cold histogram over `[-16, -1]` + 16-bin mid/hot histogram over `[-1, +3]`;
  - 11 symmetric percentiles `[0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]`;
  - 8 radial log-PSD bands;
  - 4 cold tail area fractions `L < {-6.0, -3.0, -1.5, -0.5}` and 4 hot tail area fractions `L > {+0.3, +0.6, +1.0, +1.5}`;
  - 3 cold-tail inertia shape features (`clip(p10 - L, 0, None)`) and 3 hot-tail inertia shape features (`clip(L - p90, 0, None)`).
- **`L2_deep`:** Unclipped 5-block BatchNorm CNN:
  - `Conv2d(1→16, 3, pad=1) + BN + ReLU + MaxPool(2)` → `16→32` → `32→64` → `64→128` → `128→128` (without 5th pool) → `AdaptiveAvgPool2d(1) + Flatten + Dropout(0.2) + Linear(128, 1)`;
  - Raw unclipped input `L` (in units of 10 K);
  - Horizontal flip augmentation ONLY (`flip(3)` with `p = 0.5`; no vertical flip, preserving up/down sky-vs-ground geometry);
  - `AdamW(lr=1e-3, weight_decay=1e-4)` + `CosineAnnealingLR(T_max=30)`, batch size 64, `BCEWithLogitsLoss(pos_weight)`, 30 epochs, best checkpoint selected on inner 20% validation AUROC;
  - 3-seed ensemble (`2026, 2027, 2028`), mean logit output.
- **Primary learner choice:** Per `(config, range)`, choose between `{L1_signed, L2_deep}` by validation AUROC (ties to `L1_signed`), with cumulative mean-logit fusion across `{25}`, `{25+15}`, `{25+15+8}`. All three learners (`L1_legacy`, `L1_signed`, `L2_deep`) are also reported separately for transparency.

### Part A — Exact Study 8 Cache Audit (`cache/physics_study8`)
- Configs: `94G_D1_outdoor_a0.9`, `94G_D1_outdoor_a0.7`, `94G_D1_outdoor_a0.5`, `94G_D1_indoor_a0.9` at primary `NETD = 1.0 K`.
- Task `T1` (long gun vs 6 benign) with `L1_legacy`, `L1_signed`, `L2_deep`, plus `masked_1x`, `whole_empty` (`Le`), and `learnable_empty` (same learner trained & tested on `Le`).
- Polarity ablation on `94G_D1_outdoor_a0.9`: `HOT_ONLY = np.maximum(L, 0.0)` and `COLD_ONLY = np.minimum(L, 0.0)` with `L1_signed` and 3-seed `L2_deep` + matched `learnable_empty`.
- `T0` & mask-dilation audit on `94G_D1_outdoor_a0.9`: mask dilations `1x` (Study 8), `2x`, `3x`, `whole_empty (Le)`, and `learnable_empty (T0)` for `L1_legacy`, `L1_signed`, `L2_deep`, plus `max |T0 - T0_e|` outside each mask.

### Part B — Realistic Dielectric-Balanced Benign Objects (Fresh Simulation, `cache/physics_study9_partB`)
- Identical Study 8 two-path garment physics, seeds (`SEED_ROOT = 2028`), body draws, yaws, carry modes, noise pools, `NETD = 1.0 K`, 300 train (240 fit / 60 val) and 100 test draws per class.
- Configs (4): `94G_D1_outdoor_a0.9`, `94G_D1_outdoor_a0.7`, `94G_D1_outdoor_a0.5`, `94G_D1_indoor_a0.9`.
- **10 classes simulated (`CLASSES_S9`):**
  - **Core 8 (`CLASSES_B`, matched 1-to-1 with Study 8):** `none`, `rifle`, `shotgun`, `umbrella`, `crutch`, `tripod`, `laptop`, `water_bottle`.
    - `rifle`, `shotgun`: **100% bit-identical** to `physics_study4_geometry.long_object`.
    - Benign surface material draws use an independent deterministic stream `SeedSequence([obj_seed, 901])` AFTER `geo.long_object`, so body, pose, dimensions, yaw, clothing, and noise are **bit-identical** to Study 8 on classes `0..7`:
      - `umbrella`: 50% bare ribs (Study 8) / 50% folded polyester canopy sleeve (`r = 0.020 m`, `L = rib_L`, `POLY_R = 0.07`, metal tip/shaft & polymer handle exposed);
      - `crutch`: forearm cuff always polymer (`POLY_R = 0.07`); shaft 50% aluminum (`R = 1.0`) / 50% wood (`WOOD_R ≈ 0.029`);
      - `tripod`: 50% aluminum tubes (`R = 1.0`) + polymer head (`POLY_R`) / 50% composite tubes (`COMPOSITE_R = 0.10`) + metal head (`R = 1.0`);
      - `laptop`: 50% aluminum shell (`R = 1.0`) / 50% polymer shell (`POLY_R = 0.07`, matching Study 4 Part A `chromebook`);
      - `water_bottle`: 50% stainless steel (`R = 1.0`) / 25% polymer/insulated (`POLY_R = 0.07`) / 25% water-filled thin plastic (`WATER_R = 0.40`, 94 GHz liquid-water Fresnel reflectance).
  - **Extended +2 (from Study 5 `physics_study5_geometry.long_object_s5`, indices 8–9):** `guitar_case` (polymer shell `POLY_R` + metal latches) and `hockey_stick` (composite `COMPOSITE_R = 0.10`).
- **Two benchmark evaluations reported:**
  1. **Part B (8-class matched):** exact Study 8 class set (`CLASSES_B`), isolating the benign-material fix alone.
  2. **Part B (10-class extended):** `CLASSES_S9` (long guns vs. 8 benign classes including `guitar_case` and `hockey_stick`).

### Part C — Exact 2×2 Study 7 → Study 8 Mechanism Ablation (`cache/physics_study9_partC`)
- Outdoor `D = 1 m`, `a_coat = 0.7`, `NETD = 1.0 K`, original Study 4/8 8 classes (`CLASSES_B`), nonreflecting `F = 301 K`:
  - `C00_1path_objOnly`: 1-path transfer (`E_in = E`), coat only on under-coat objects (`a_skin = a_base`);
  - `C10_2path_objOnly`: 2-path transfer (`E_in = a E + (1-a) F`), coat only on under-coat objects (`a_skin = a_base`);
  - `C01_1path_coatOnSkin`: 1-path transfer (`E_in = E`), coat on torso+arms skin AND under-coat objects;
  - `C11_2path_coatOnSkin`: 2-path transfer, coat on torso+arms skin AND under-coat objects (**bit-identical to Study 8 `94G_D1_outdoor_a0.7`**).
- Evaluated with `L1_legacy`, `L1_signed`, and 3-seed `L2_deep` + `whole_empty` + `learnable_empty` controls.

## Controls and Decision Rules
- **Detectable stage (T1):**
  - `AUROC >= 0.90`;
  - `test_sensitivity_at_val_threshold >= 0.85` (at validation 90%-sensitivity threshold);
  - `max_benign_false_alarm <= 0.20` (every benign class including `none` `<= 20%`);
  - **Both exact empty controls inside `[0.40, 0.60]`:** `whole_empty_auroc ∈ [0.40, 0.60]` AND `learnable_empty_auroc ∈ [0.40, 0.60]`.
- `masked_1x` (and `masked_2x`, `masked_3x` in Part A) are also reported transparently; deviations of `masked_1x` when `whole_empty` and `learnable_empty` are in `[0.40, 0.60]` are diagnostic of finite-PSF/footprint leakage outside the 1-beamwidth centerline mask (tested directly in Part A).
- **Primary scientific verdict (Part B, outdoor `D = 1 m`, `NETD = 1 K`, chosen passive learner `{L1_signed, L2_deep}`):**
  - Report the lowest `a_coat ∈ {0.9, 0.7, 0.5}` passing at `>= 15 m` (`single 15` or `cum 25+15`) and at `>= 8 m` (any stage), for BOTH the **8-class matched** and **10-class extended** benchmarks.
  - If **neither** passes at `a_coat = 0.9`, the negative passive 94 GHz conclusion is confirmed even with a strong unclipped passive CNN and realistic benign materials.
  - If **8-class** or **10-class** passes at `a_coat = 0.9` (or lower) with clean controls, Study 8's unqualified negative verdict must be revised to a conditional pass/limit table specifying the exact `a_coat` threshold and limiting confuser classes (still conditional on flat nonscattering garments, clear sky, and rigid snapshots).
- **Verification:** Independent numpy-only score verifier (`tools/verify_study9.py`) must pass with 0 issues (`tol = 1e-9`) before writing `physics/REPORT_STUDY9.md`.

## Gates before real execution
- **G1 (unit tests, `tests/test_physics_study9.py`):**
  - `long_object_s9` is bit-identical to Study 8 for `rifle` and `shotgun`, and preserves bit-identical poses/dimensions for classes `0..7`;
  - `C11_2path_coatOnSkin` is bit-identical to Study 8 `94G_D1_outdoor_a0.7`;
  - `L1_signed` detects cold-only and hot-only signals cleanly and is finite;
  - `L2_deep` runs forward/backward cleanly with horizontal-only flip and no clipping;
  - Independent verifier `tools/verify_study9.py` agrees with `tools/physics_study9.py` to `1e-12` on synthetic scores;
  - Full `unittest discover -s tests` suite passes.
- **Storage & execution:** Check free disk `>= 40 GB` before simulation. Simulation runs sandboxed (`4` CPU workers); CNN evaluation may run with Apple MPS acceleration locally; independent verifier runs sandboxed.
