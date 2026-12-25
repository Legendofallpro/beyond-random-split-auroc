# Desk study 4 report: long guns on an approaching person, and the school entrance (2026-10-20)

**Plan and addenda:** `physics/PREREGISTRATION_STUDY4.md`, `_ADDENDUM_1.md` (precise Metal kernel; class-independent noise), `_ADDENDUM_2.md` (3-seed CNN).
**Results:** `results/physics/study4/partB.json`, `partA_B1-ap0.8.json`.
**Post-hoc diagnostics (labelled as such):** object contrast from the cached images (below), and `tools/physics_study4_partA_diag.py` → `partA_diag_oldclasses.json`.

## Answers
- **Part B, approach layer: negative.** In idealized physics, a 1 × 1 m or 2 × 2 m effective aperture at 78 GHz **cannot tell a long gun from an umbrella, crutch, tripod, laptop or bottle at 25, 15 or 8 m**, from one look or from all three combined.
  - T1 AUROC is 0.51–0.60 at every stage, against 0.90 needed; false alarms are 78–94% at 90% sensitivity.
  - The answer is **"not detectable by 8 m" for both apertures.**
  - Even "any object vs nothing" (T0) reaches only 0.63–0.76.
- **Part A, school entrance: negative, and worse than study 3.** The 0.8 m panel at 1 m gives weapon vs benign AUROC 0.84, with 37% mean false alarms. The ring binder's rings alarm 88%, the compact umbrella 61% and keys 59%.

## Part B detail (T1 = rifle or shotgun vs six benign classes)

| Aperture | Stage | AUROC | Max benign FA | T0 (object vs none) |
|---|---|---|---|---|
| 1 m | 25 / 15 / 8 m single | 0.51 / 0.54 / 0.54 | 94 / 90 / 89% | 0.63 / 0.68 / 0.67 |
| 1 m | 25+15+8 cumulative | 0.55 | 86% | 0.72 |
| 2 m | 25 / 15 / 8 m single | 0.53 / 0.54 / 0.60 | 92 / 93 / 91% | 0.70 / 0.73 / 0.71 |
| 2 m | 25+15+8 cumulative | 0.59 | 91% | 0.76 |

- Leakage-masked AUROC is 0.49–0.56 throughout, so there is no shortcut, and also nothing to find.
- **Best case,** 2 m aperture at 8 m, one look: rifle vs umbrella 0.61, vs crutch 0.52, vs tripod 0.50. Even when visible, the rifle is indistinguishable from a crutch or tripod.

## Why: how visible is the object? (post-hoc, from cached test images)
Mean change in image level inside the object footprint, object scene vs the identical scene without the object:

| Carry mode | Rifle at 25 / 15 / 8 m (2 m aperture) | Crutch | Tripod |
|---|---|---|---|
| Under coat, vertical | −0.2 / −0.2 / +0.7 dB | +0.9 / +1.4 / +3.0 | +1.7 / +2.3 / +2.0 |
| Under coat, diagonal | −0.7 / −0.2 / +0.2 dB | +1.2 / +2.3 / +3.7 | +1.4 / +1.4 / +3.6 |
| Held at the side | **+6.4 / +7.7 / +12.8 dB** | +5.6 / +9.7 / +17.0 | +7.8 / +10.7 / +17.2 |

**Reading:**
1. **Under a coat on the chest, a long gun is effectively invisible** to a small-angle frontal array (−0.7 to +0.7 dB).
   - At 8–25 m, a 1–2 m aperture spans only ±1–7°.
   - The rifle's flat parts (receiver, magazine, stock) reflect like mirrors and miss the aperture, unless facing it within a few degrees. Body yaw of ±20° makes that rare.
   - The thin barrel returns little more than the skin it hides; skin reflects about 60% of incident power.
   - Our assumptions make this slightly pessimistic: the coat loss is applied to the object but not to the skin, which costs about 3 dB. That does not change the conclusion: 3 dB would not make a near-zero-contrast object stand out against speckle.
2. **Held at the side, a long gun is visible** (+6 to +13 dB), **but looks like any long metal object.** Crutch, tripod and umbrella are equally bright or brighter.
   - What is seen is a bright cylinder line; the gun-specific shapes are flat and specular, so they are mostly not seen.
   - At this angular coverage, the physics leaves **"a long metal object is present"**, not **"it is a gun"**.
3. **Cumulative looks barely help** (+0.03–0.06 AUROC). Three looks spanning ±5° of yaw jitter add almost no new angles.

## Part A detail (0.8 m panel at 1 m, chosen by the preregistered rule)

| | AUROC T1 / T2 pistol / T3 knives | Mean benign FA | Per class FA |
|---|---|---|---|
| All 10 classes (preregistered) | **0.84 / 0.95 / 0.79** | 37% | binder rings 88, compact umbrella 61, keys 59, none 38, water bottle 16, Chromebook 0, phone case 0 |
| Post hoc: only classes shared with study 3 | 0.93 / 0.99 / 0.91 | — | keys 29, none 4, phone case 26 |

- **Reading:** the post-hoc subset reproduces study 3 on the same panel (0.93–0.95, none 4–6%), so the Part A simulation is consistent.
- **The drop comes from the new school items.** The binder's steel ring strip and the compact umbrella are thin, knife-length metal, and they make **knives** much harder (T3 0.94 → 0.79). The CNN, trained to accept knives at 90% sensitivity, then also alarms on empty scenes.
- **Chromebooks are not the problem** for an imaging panel (0% false alarms), unlike Evolv's sensing.
- **Pistols stay well separated** (0.95). The pistol model is known to be too bright (study 3 calibration).

## What this means for the project
1. **The approach layer as designed fails in physics.** A single frontal fixed array cannot identify a concealed long gun at 8–25 m, and an exposed long gun cannot be told from a crutch or tripod. This is the most important finding so far, and it came before any money was spent.
2. **Not ruled out:** a design with **much more angular diversity** or **depth**:
   - several arrays at different angles, or tracking the person through a turn so the flat parts face some array;
   - 3-D imaging, using range resolution (3.75 cm) to separate an object in front of the torso from the skin behind it. Our images are 2-D focal-plane images.
   - polarimetry, untested;
   - longer looks while the person walks past at an angle (ISAR-like).

   These are hypotheses, not results.
3. **What remains realistic for the approach layer now:**
   - **"long metal object present"** at 8–15 m, for exposed or side-carried objects;
   - **fused with cameras** (visible guns) and person tracking. That is an alert to look, not an identification.
4. **Entrance:** imaging panels separate pistols well, but knife detection collides with everyday thin metal (binders, compact umbrellas, keys). That supports the "integrate, don't build" decision. Any vendor evaluation should test exactly these items.

## Consequence for study 5
- Study 5's preregistered rule would test the cumulative 25+15+8 stage (no detectable stage exists), projected at 16–39 h.
- Its purpose was to see whether a positive result survives realism. With study 4 near chance, realism can only lower it further, so **running it would cost more than 16 GPU-hours to confirm a negative.**
- **Recommendation:** do not run study 5 as preregistered. Instead preregister a short study on the design levers in point 2 (angular diversity and depth), which can turn the answer around. This is a user decision; nothing has been started.

## Limits
- Idealized physical optics.
- Simplified body; ASSUMED object models and coat model.
- 2-D focal-plane imaging only.
- The pistol model is too bright.
- Single body model: no person-to-person variation.
- The post-hoc analyses (contrast table, Part A subset) are diagnostic and do not replace the preregistered results.
