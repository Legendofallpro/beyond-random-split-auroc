# Desk Study 10 Report: Passive 94 GHz Deployment Envelope & Physical Realism Stress Test

**Date:** 2026-11-27  
**Preregistration:** [PREREGISTRATION_STUDY10.md](file://<WORKSPACE_ROOT>)  
**Driver & Verifier:** [physics_study10.py](file://<WORKSPACE_ROOT>), [verify_study10.py](file://<WORKSPACE_ROOT>)  
**Verification status:** `VERIFIED (27 blocks checked, 0 issues)` ([verification.json](file://<WORKSPACE_ROOT>)); across all 27 blocks and all learners (`L1_signed`, `L2_deep`), every `whole_empty_auroc` and `learnable_empty_auroc` falls in `[0.4567, 0.5645]` (0 violations of `[0.40, 0.60]`).

---

## 1. Part A: NETD Sensitivity Sweep (`{0.5, 1.0, 2.0} K`, Outdoor Clear Sky, `D = 1.0 m`)

Evaluated on the Study 9 Part B dielectric-balanced cache (`a_coat in {0.9, 0.7}`, `8-class` original benigns and `10-class` dielectric-matched benigns) for the primary target detection task **T1** (long gun vs. benign objects):

| Class Set | `a_coat` | NETD (K) | `R=25 m` AUROC | `R=15 m` AUROC | `R=8 m` AUROC | `R=8 m` Max FA | `25+15+8` Cum. AUROC | `25+15+8` Max FA | `R=8 m` / Cum. Detectable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 8-class | 0.9 | 0.5 | 0.9857 | 0.9944 | 0.9955 | 6.00% | 0.9956 | 6.00% | `True` / `True` |
| 8-class | 0.9 | 1.0 | 0.9669 | 0.9894 | 0.9904 | 5.00% | 0.9917 | 8.00% | `True` / `True` |
| 8-class | 0.9 | 2.0 | 0.8915 | 0.9610 | 0.9761 | 23.00% | 0.9755 | 23.00% | `False` / `False` |
| 8-class | 0.7 | 0.5 | 0.9764 | 0.9881 | 0.9913 | 6.00% | 0.9917 | 7.00% | `True` / `True` |
| 8-class | 0.7 | 1.0 | 0.9395 | 0.9760 | 0.9843 | 10.00% | 0.9840 | 13.00% | `True` / `True` |
| 8-class | 0.7 | 2.0 | 0.8573 | 0.9242 | 0.9590 | 21.00% | 0.9569 | 28.00% | `False` / `False` |
| 10-class | 0.9 | 0.5 | 0.9878 | 0.9936 | 0.9967 | 5.00% | 0.9961 | 5.00% | `True` / `True` |
| 10-class | 0.9 | 1.0 | 0.9647 | 0.9874 | 0.9902 | 12.00% | 0.9914 | 7.00% | `True` / `True` |
| 10-class | 0.9 | 2.0 | 0.8837 | 0.9452 | 0.9760 | 19.00% | 0.9700 | 22.00% | `True` / `False` |
| 10-class | 0.7 | 0.5 | 0.9742 | 0.9898 | 0.9925 | 14.00% | 0.9924 | 11.00% | `True` / `True` |
| 10-class | 0.7 | 1.0 | 0.9344 | 0.9679 | 0.9813 | 19.00% | 0.9795 | 21.00% | `True` / `False` |
| 10-class | 0.7 | 2.0 | 0.8510 | 0.9069 | 0.9480 | 33.00% | 0.9426 | 42.00% | `False` / `False` |

**Takeaway (Part A):** Receiver sensitivity (`NETD <= 1.0 K`) is a crisp physical threshold. Halving noise (`0.5 K`) enables `0.9742–0.9878` AUROC even at `R = 25 m` and keeps `R = 8 m` benign false alarms at `5%–14%` even under heavier `a_coat = 0.7` clothing attenuation; doubling noise to `2.0 K` pushes `max_benign_false_alarm` past the `20%` gate on nearly every configuration despite `0.95–0.98` short-range AUROC.

---

## 2. Part B: Physical Realism & Deployment Stress Tests (`a_coat = 0.9`, `NETD = 1.0 K`)

Evaluated across 7 physical stressors for both the **10-class matched** set (`CLASSES_S9`) and **12-class extended** set (+`walking_stick`, +`golf_club`). All rows below report `chosen_passive` (with `L2_deep` dominating `L1_signed`; e.g., in `S10_D1_realism_all` 10-class `R=8 m`, `L1_signed` drops to `0.6853 / 87.0% FA` vs `L2_deep` `0.9405 / 43.0% FA`).

### 10-Class Matched Benign Suite (`T1`)

| Config | `R=25 m` AUROC (FA) | `R=15 m` AUROC (FA) | `R=8 m` AUROC | `R=8 m` Sens | `R=8 m` Max FA | `25+15+8` Cum. AUROC (Max FA) | `8 m` Empty `(whole, learnable)` | `8 m` `masked_1x` | Detectable Stages |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| `S10_D0.5_clear` (`D=0.5 m`) | 0.9040 (41.0%) | 0.9643 (24.0%) | 0.9817 | 91.5% | 14.0% | 0.9772 (18.0%) | (0.508, 0.504) | 0.510 | `single:8`, `cum:25+15+8` |
| `S10_D1_overcast` (`tau_z=0.70`) | 0.9319 (54.0%) | 0.9623 (37.0%) | 0.9635 | 93.0% | 31.0% | 0.9718 (33.0%) | (0.497, 0.489) | 0.503 | none |
| `S10_D1_heavycloud` (`tau_z=1.20`) | 0.9116 (71.0%) | 0.9607 (40.0%) | 0.9637 | 88.0% | 23.0% | 0.9707 (30.0%) | (0.507, 0.479) | 0.509 | none |
| `S10_D1_canopy` | 0.9134 (67.0%) | 0.9481 (40.0%) | 0.9578 | 89.5% | 24.0% | 0.9655 (38.0%) | (0.514, 0.488) | 0.520 | none |
| `S10_D1_gait_crowd` | 0.9043 (67.0%) | 0.9416 (40.0%) | 0.9584 | 90.5% | 26.0% | 0.9792 (22.0%) | (0.511, 0.492) | 0.530 | none |
| `S10_D1_thermal_wrinkle` | 0.9172 (37.0%) | 0.9632 (20.0%) | 0.9706 | 88.0% | 16.0% | 0.9682 (22.0%) | (0.506, 0.487) | 0.514 | `single:15`, `single:8` |
| `S10_D1_realism_all` | 0.8827 (52.0%) | 0.9144 (51.0%) | 0.9405 | 92.5% | 43.0% | 0.9576 (34.0%) | (0.511, 0.489) | 0.529 | none |

### 12-Class Extended Benign Suite (`T1`, incl. `walking_stick` & `golf_club`) + `T0` on `realism_all`

| Config | `R=25 m` AUROC (FA) | `R=15 m` AUROC (FA) | `R=8 m` AUROC | `R=8 m` Sens | `R=8 m` Max FA | `25+15+8` Cum. AUROC (Max FA) | `8 m` Empty `(whole, learnable)` | `8 m` `masked_1x` | Detectable Stages |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| `S10_D0.5_clear` | 0.9143 (52.0%) | 0.9678 (29.0%) | 0.9821 | 92.5% | 12.0% | 0.9843 (14.0%) | (0.524, 0.506) | 0.524 | `single:8`, `cum:25+15+8` |
| `S10_D1_overcast` | 0.9315 (52.0%) | 0.9586 (37.0%) | 0.9720 | 89.0% | 23.0% | 0.9759 (32.0%) | (0.506, 0.477) | 0.511 | none |
| `S10_D1_heavycloud` | 0.9296 (60.0%) | 0.9574 (39.0%) | 0.9730 | 90.5% | 29.0% | 0.9745 (28.0%) | (0.491, 0.482) | 0.495 | none |
| `S10_D1_canopy` | 0.9169 (58.0%) | 0.9535 (44.0%) | 0.9598 | 85.5% | 28.0% | 0.9680 (36.0%) | (0.497, 0.484) | 0.504 | none |
| `S10_D1_gait_crowd` | 0.9189 (64.0%) | 0.9475 (36.0%) | 0.9651 | 90.5% | 34.0% | 0.9832 (27.0%) | (0.500, 0.527) | 0.517 | none |
| `S10_D1_thermal_wrinkle` | 0.9264 (31.0%) | 0.9631 (28.0%) | 0.9725 | 89.5% | 17.0% | 0.9737 (17.0%) | (0.524, 0.467) | 0.536 | `single:8`, `cum:25+15`, `cum:25+15+8` |
| `S10_D1_realism_all` | 0.8985 (43.0%) | 0.9201 (55.0%) | 0.9602 | 93.5% | 34.0% | 0.9696 (29.0%) | (0.511, 0.499) | 0.524 | none |
| **`T0` (`realism_all`, any obj vs empty)** | 0.7874 (61.0%) | 0.8493 (56.0%) | 0.9059 | — | 30.0% | **0.9251 (19.0%)** | — | — | `cum:25+15+8` |

---

## 3. Deployment-Envelope Interpretation

1. **Clear-sky horizon radiometric illumination is required:** Overcast (`tau_z = 0.70`), heavy cloud (`tau_z = 1.20`), and tree canopy/building enclosure cut front-vertical rifle contrast from `-1.12 K` (`D=0.5 clear`, clear sky) down to `-0.34 K` to `-0.54 K` at `8 m`. Although `L2_deep` still separates ranking reasonably (`0.9578–0.9730` AUROC at `8 m`), worst-class benign false alarms jump to `23%–38%`, failing the `<= 20%` screening bar.
2. **Gait + crowd clutter degrades tail operating points without collapsing AUROC:** Under `S10_D1_gait_crowd`, cumulative `25+15+8 m` AUROC stays `0.9792` (10-class) and `0.9832` (12-class), yet worst-class benign false alarms remain `22%` / `27%`.
3. **Thermal clothing-cavity + 10-degree garment wrinkle alone is tolerated at short range (`8 m`):** Even with coherent planar-cavity interference and random garment wrinkles (`-3.27 K` vs `-5.34 K` walking stick, `-3.23 K` golf club), `S10_D1_thermal_wrinkle` passes at `8 m` (`16%` / `17%` max FA).
4. **Combined realism (`S10_D1_realism_all`) fails T1 across all looks:** With gait, crowd clutter, thermal cavity transfer, and wrinkles active together, `T1` reaches `0.9405` (`43%` FA) at `8 m` (10-class) and `0.9602` (`34%` FA) (12-class), passing only the easier **`T0` (any-object vs. empty)** screening check at `25+15+8 m` (`0.9251` AUROC, `19%` FA).
5. **Half-meter aperture (`D = 0.5 m`) compresses usable range to `<= 8 m`:** At `D = 0.5 m` clear sky, both 10-class and 12-class pass at `8 m` (`0.9817–0.9821`, `12%–14%` FA) and cumulative `25+15+8`, but fall short at `15–25 m` (`24%–52%` FA).
