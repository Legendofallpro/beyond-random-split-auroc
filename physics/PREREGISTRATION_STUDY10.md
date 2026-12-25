# Preregistration: Desk Study 10 — Passive 94 GHz Deployment Envelope & Physical Realism Stress Test

**Date:** 2026-11-26  
**Parent studies:** `physics/PREREGISTRATION_STUDY9.md`, `physics/PREREGISTRATION_STUDY5.md`, `physics/PREREGISTRATION_STUDY8.md`  
**Driver:** `tools/physics_study10.py`  
**Independent verifier:** `tools/verify_study10.py` (`tol = 1e-9`)

---

## 1. Scientific Questions

Study 9 showed that with an unclipped 3-seed BatchNorm CNN (`L2_deep`) and dielectric-balanced benign objects (Part B), outdoor passive 94 GHz imaging at `D = 1.0 m, NETD = 1.0 K` passes the detectability rule (`AUROC >= 0.90`, `sens >= 0.85`, `max benign FA <= 20%`, empty controls in `[0.40, 0.60]`) under thin coats (`a_coat = 0.9`, 8- and 10-class; `a_coat = 0.7`, 8-class only) and clear dry sky (`tau_z = 0.22`), while failing indoors and under heavy coats (`a_coat = 0.5`). Study 10 maps the exact deployment and realism envelope around that thin-coat clear-sky operating point:

1. **Part A — Radiometer Sensitivity (NETD) Sweep on Study 9 Part B (`a_coat = 0.9, 0.7`, 8- and 10-class):**
   Does upgrading sensor sensitivity from `NETD = 1.0 K` to `0.5 K` rescue 10-class `a_coat = 0.7`, and how far does `NETD = 2.0 K` degrade `a_coat = 0.9`? (Evaluated on existing `cache/physics_study9_partB/` — zero new simulation.)
2. **Part B — Hardware, Atmosphere, Architecture, & Physical Realism Stress Test (`a_coat = 0.9, NETD = 1.0 K`, 10-class matched & 12-class extended adding Study 5's `walking_stick` and `golf_club`):**
   Seven preregistered configurations tested on identical seeds/draws/carry modes (`300 train + 100 test` per class, `R = 25, 15, 8 m`, `L1_signed` + 3-seed `L2_deep`, `epochs = 30`):
   - **`S10_D0.5_clear`**: Compact aperture `D = 0.5 m` (realistic portable tripod lens vs 1.0 m dish), clear sky `tau_z = 0.22`.
   - **`S10_D1_overcast`**: `D = 1.0 m`, overcast stratus cloud sky (`tau_z = 0.70`, zenith ~`144 K`, `30 deg` ~`215 K`).
   - **`S10_D1_heavycloud`**: `D = 1.0 m`, heavy overcast/rain (`tau_z = 1.20`, zenith ~`200 K`, `30 deg` ~`260 K`).
   - **`S10_D1_canopy`**: `D = 1.0 m`, clear sky `tau_z = 0.22`, school entrance overhang / urban canyon (`r_y > sin(50 deg)` roof at `295 K`; `0 < r_y <= sin(25 deg)` wall clutter ramping `285 K -> 290 K`; only `25-50 deg` sees sky).
   - **`S10_D1_gait_crowd`**: `D = 1.0 m`, clear sky `tau_z = 0.22`, Study 5 `F2` dynamic walking gait (`±15 deg` arm/side-object swing, `±20 deg` legs, `±2 cm` bob, `±5 deg` sway) + `F3` second bystander (`p = 0.5`, `dx ~ ±U(0.3, 0.9) m`, `dz ~ U(0.5, 2.0) m` behind primary subject).
   - **`S10_D1_thermal_wrinkle`**: `D = 1.0 m`, clear sky `tau_z = 0.22`, rigid pose + cool wind-equilibrated coat/stock temperatures (`F_garment ~ U(290, 298) K`, `T_obj_coat ~ U(288, 298) K`), nonzero garment reflection `rho_cloth = 0.03` via Kirchhoff-exact `planar_cavity` (`tools/passive_transfer_reference.py`), `10 deg` coat wrinkle normal jitter on covered facets, and smooth spatial doorway/wall background gradient `T_bg(x,y)` (`285 + bias ± 6 K`).
   - **`S10_D1_realism_all`**: `D = 1.0 m`, clear sky `tau_z = 0.22`, combining **both** `gait_crowd` and `thermal_wrinkle`.

## 2. Fixed Rules & Zero-Leakage Guarantee

- **Classes:**
  - `CLASSES_S9` (10-class matched): `("none", "rifle", "shotgun", "umbrella", "crutch", "tripod", "laptop", "water_bottle", "guitar_case", "hockey_stick")`
  - `CLASSES_S10` (12-class extended): `CLASSES_S9 + ("walking_stick", "golf_club")`
- **Zero-leakage invariant:** Every environmental, gait, bystander, garment temperature, wrinkle, and background-gradient draw is seeded strictly from `body_seed` (`SeedSequence([body_seed, 1001])`), never from `obj_seed` or class index. Matched-empty (`T0_e`) scenes receive bit-identical gait, bystander, garment temperatures, wrinkles, and background.
- **Decision rule:** Identical to Study 8/9: `AUROC >= 0.90`, `test_sensitivity_at_val_threshold >= 0.85` (val threshold at 90% sensitivity), `max_benign_false_alarm <= 0.20`, and BOTH `whole_empty_auroc` and `learnable_empty_auroc` strictly inside `[0.40, 0.60]`. Any config failing either empty control is flagged invalid.
- **Outputs (versioned, never overwriting Studies 1-9):**
  - Cache: `cache/physics_study10/parts/` (`T0 - 285.0` and `T0_e - 285.0` stored in `float16` compressed, `< 1.8 GB`).
  - Results: `results/physics/study10/{partA_netd.json,partB_10class.json,partB_12class.json,study10.json}` and `eval_cache/*.npz`.
