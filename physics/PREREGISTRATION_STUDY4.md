# Desk study 4: long guns on an approaching person, and the school entrance (preregistered 2026-10-19, before any study-4 classification run)

## Context
**Goal (user, 2026-10-19).** A fixed device for schools. The most consequential layer is **early warning: a long gun (rifle, shotgun) carried by a person approaching the building**, flagged far enough out for lockdown protocols to start. The second layer is entrance screening.

**What earlier studies say:**
- **Study 1 (`physics/REPORT.md`, 78 GHz standoff):** a pistol or knife vs benign items is not reached at 10–15 m even with a 2 m aperture (0.75–0.84). It is promising at 5 m with 2 m (0.95). Presence is feasible at 10–15 m.
- **Why long guns may differ:**
  - **Size:** a 90 cm long gun spans 19–117 resolution cells at 8–25 m (spike §4), where a pistol spans a few.
  - **Shape:** a metal cylinder at broadside returns energy for any roll angle, unlike flat plates that mirror away from a small aperture.
  - These are reasons to test, not evidence.
- **Feasibility spike (`results/physics/study4_spike.md`, 105f6dd):**
  - The faceted cylinder matches the analytic physical-optics RCS within 0.1 dB at broadside, plus the tilt response and the near-field line integral.
  - With the stock GPU path, the full design costs about 250 h. The prototype fused Metal kernels (`tools/physics_metal.py`) bring it to about 5 h, at accuracy equal to the stock GPU path.
  - The current body model is only a 0.24–0.40 m-wide torso patch, with no arms or legs.
- **Study 3** is still running when this is written. Part A below uses a selection rule fixed here, before its last result (B1-ap0.8) is seen.

## Questions
- **Q4-B, primary (approach layer).** With a fixed wall array of effective aperture 1 × 1 m or 2 × 2 m at 78 GHz, at what range can a concealed or carried **long gun** be told apart from **long or metallic everyday items**, on a person walking toward the array?
  - Ranges: 25, 15 and 8 m.
  - Two answers: from one look, and from the looks accumulated so far during the approach.
- **Q4-A, secondary (school entrance).** With the walk-through panel chosen from study 3, do school-typical benign items (Chromebook, binder, metal water bottle, compact umbrella) stay at ≤ 20% false alarms against handguns and knives?

## Part B: approach layer (primary)

### Scene
**Body (new, `make_body_full`):**
- The existing torso model (cylinder patch, skin reflectance draw, facet tilt and depth roughness, clothing layer, all unchanged in parameters), plus:
  - two **upper legs** (vertical cylinder patches, radius U(7, 9) cm, hip to knee, gap 2–6 cm);
  - two **arms** at the sides (radius U(4, 5) cm, shoulder to wrist, 0–8 cm from the torso).
- Limbs use the same skin, roughness and clothing treatment as the torso, at the same facet step.
- The visible body then fills about 0.5 × 1.2 m (shoulders to knees).
- `make_scene` / `make_scene3d` are not changed; the new body is a separate function, and studies 1–3 stay bit-identical.

**Coat:**
- Every draw wears a coat layer over the torso and arms.
- Objects in under-coat carry modes get an extra two-way loss of U(1, 5) dB (ASSUMED; heavy winter fabric at 78 GHz).

**Approach:**
- The person faces the array, with a body yaw of U(−20°, +20°) per draw and an independent jitter of U(−5°, +5°) per look. The rotation is about the vertical torso axis; body and object rotate together.
- The array centre is at mid-body height. Elevation angle is ignored.
- The image region is a 1.2 × 1.2 m square in the plane of the body front, centred on the body (spike §3.1).

### Classes (8; dimensions ASSUMED from typical products, with per-draw jitter of ±10%)
**Weapons (2):**
- **rifle**, AR-15 style: steel barrel (r 0.95 cm, L 41 cm), aluminium handguard tube (r 2.0 cm, L 30 cm, concentric over the rear barrel), aluminium receiver box (20 × 3 × 8 cm), steel magazine box (18 × 2.5 × 7 cm, angled 10°), polymer stock box (25 × 4 × 10 cm, polymer reflectance). Overall about 85–90 cm.
- **shotgun**, pump style: steel barrel (r 1.1 cm, L 48 cm), steel magazine tube under the barrel (r 1.1 cm, L 45 cm), steel receiver box (22 × 3.5 × 7 cm), wooden stock (35 × 4 × 12 cm, wood reflectance, εr 2.0, lossless as an upper bound). Overall about 95–100 cm.

**Benign (6):**
- **none**;
- **umbrella**, full-size closed: steel shaft (r 0.4 cm, L 80 cm), 8 steel ribs (r 0.1 cm, L 55 cm) bundled within 1.5 cm of the shaft, polymer handle;
- **crutch**, aluminium forearm crutch: tube (r 1.1 cm, L 100 cm) and a cuff box (10 × 6 × 3 cm);
- **tripod**, folded: three aluminium tubes (r 1.2 cm, L 60 cm) bundled, plus a metal head box (6 × 6 × 8 cm);
- **laptop**: aluminium box 33 × 23 × 1.6 cm (in a bag; bag fabric ignored);
- **water_bottle**: stainless cylinder r 3.5 cm, L 25 cm.

Metal parts are perfect conductors; polymer and wood use `dielectric_reflectance`. Cylinders use `cylinder_facets`, and boxes use the existing box faceting.

**Why these benign items:** the umbrella, crutch and tripod are the long metal confusers; the laptop and bottle are the large or bright everyday metals.

### Carry modes
Each draw picks one mode uniformly from three, for **every class** including benign. Mode therefore carries no class information. Some combinations (a crutch under a coat) are unnatural; that is accepted to keep mode and class independent.
- **front_vertical:** under the coat on the front torso, long axis vertical ±15°, centre ±5 cm.
- **front_diagonal:** under the coat, long axis at 30–60° from vertical across the chest.
- **side_leg:** held in the hand at the side, outside the coat, long axis vertical ±15°, alongside the leg; no coat loss.

For the short items (laptop, bottle) the same poses apply, with "long axis" meaning their longest dimension. "none" draws a mode too, which has no effect.

**Known blind spot, not simulated:** an object fully behind the body (backpack, behind the back) is shadowed from a frontal array, because skin reflects or absorbs nearly everything at 78 GHz. This is a structural limit of a single frontal array, stated here so the result is not over-read.

### Sensor
**Arrays:**
- C1 at 78 GHz, 4 GHz bandwidth, 16 frequencies.
- Effective square apertures D = 1 m and 2 m, sparse-sampled by study 1's rule. Apertures are monostatic-equivalent (`physics/CORRECTION_2026-10-18_mimo_aperture.md`).

**Looks:** R = 25, 15, 8 m. Each look is a separate scene: the same person and object, the per-look yaw jitter, and independent noise.

**Noise:** the study-1 C1 link budget (`physics_configs` C1 link: AWR2243-class front end, 15 dBi, 64 Rx, 100 ms) evaluated at each look's range and aperture, through `image_snr_db`'s formula.

**Backend:** the fused Metal kernels, `forward_metal` / `backproject_metal`, for **all** study-4 scenes (Parts A and B) and their noise pools. Gate G0 below must pass first. No study-4 number is pooled with or differenced against a study 1–3 number computed on the old backend, except the gate itself.

**Body facet step:** 1 cm.

### Data
- **Draws:** 300 train (indices 240–299 held out as validation) and 100 test per class. That gives 3,200 draws, each with 3 looks × 2 apertures.
- **Seeds:** fixed per class and draw; body and object draws are shared across apertures and looks.
- **Matched-empty:** for test draws only, the identical scene with the object removed, for the leakage control.

### Learners and fusion
- **Image:** magnitude over the 1.2 × 1.2 m region, resampled bilinearly to 128 × 128 (0.94 cm per pixel).
- **Learners:**
  - **L1:** study 2's feature logistic regression, adapted to the larger image (same features computed over the whole region).
  - **L2:** study 2's small CNN, same architecture and training rule, on the 128 × 128 input.
  - One model per (aperture, range).
- **Best learner:** chosen by validation AUROC per (aperture, range); ties go to L1.
- **Cumulative fusion** ("looks so far"): the mean of the per-look logits of the chosen learners, over {25}, {25, 15} and {25, 15, 8}. No extra training.

### Tasks
- **T1, primary: long gun** (rifle, shotgun) vs all six benign classes including none.
- **T0: any object** vs none (presence).
- **T1-pair:** rifle vs each of umbrella, crutch and tripod, reported as false alarms per benign class within T1. No separate models.

### Metrics
For each (aperture, range) and for each cumulative fusion:
- test AUROC with 95% bootstrap CI;
- leakage-masked AUROC on matched-empty scenes;
- test sensitivity at the threshold set on **validation** for 90% long-gun sensitivity;
- false alarms per benign class at that threshold;
- a breakdown per carry mode (descriptive).

### Decision rules (T1)
- **Detectable at a stage** (one look or a cumulative set), all three required:
  - test AUROC ≥ 0.90;
  - every benign class ≤ 20% false alarms at the validation threshold, with test sensitivity ≥ 0.85;
  - masked AUROC < 0.60.
- **Answer per aperture:** the **farthest** stage that is detectable, both single-look and cumulative. Otherwise "not detectable by 8 m".
- **Bands as before:** ≥ 0.90 promising, 0.70–0.90 uncertain, < 0.70 not supported.
- **Aperture effect:** reported as the difference in AUROC and max false alarms, 2 m − 1 m, at each stage. Differences under 0.03 are not interpreted.
- **Weakest link:** the benign class with the highest false-alarm rate at the farthest detectable stage is reported. The pre-stated expectation is the crutch or the tripod; we report what happens.

## Part A: school entrance (secondary)

**Panel (rule fixed now):** from study 3's three levers {B1-look3 (0.4 m, 3 looks), B1-ap0.6, B1-ap0.8}, the one with the **lowest maximum benign false alarm** for T1 at 1 m, read from study 3's decision learner (best image learner by validation AUROC). Ties go to less hardware: look3, then 0.6, then 0.8. The range is 1 m, and the body is study 2's torso model.

**Classes:**
- Weapons: pistol3d, knife_metal, knife_ceramic (unchanged).
- Benign: none, keys, phone_case (unchanged); plus new, with dimensions ASSUMED:
  - **chromebook**: polymer shell box 29 × 20 × 1.8 cm, with an internal aluminium plate 25 × 17 × 0.1 cm and a battery box 20 × 6 × 0.6 cm (metal);
  - **binder_rings**: three steel ring arcs (wire r 0.15 cm, ring r 1.9 cm, 270° arc) on a steel plate 25 × 3 × 0.1 cm;
  - **water_bottle**: as in Part B;
  - **compact_umbrella**: steel shaft r 0.5 cm, L 25 cm, 8 ribs r 0.1 cm, L 22 cm bundled.

That is 10 classes. Placement, nuisance draws, draw counts (300/100, with validation indices 240–299), learners (L1, L2), tasks (T1, T2 pistol, T3 knives) and decision rules are the same as study 3's Part B. The backend is Metal.

**Answer:** screening-ready (study 3's definition) yes or no, plus false alarms per benign class.

**Note:** in a school, bags are screened differently from bodies; Part A covers on-body carry only.

## Gates (before any classification run)
- **G0, backend:**
  - **(a)** On 40 scenes (Part B, both apertures and all three ranges, plus Part A's panel), the Metal forward and back-projection relative L2 error vs the float64 CPU reference is ≤ 5e-3 and ≤ 2× the torch-MPS path's error on the same scenes.
  - **(b)** Re-simulate study 3's B1-ref (0.4 m, 1 m, single look) with the Metal backend and the same seeds, then evaluate T1 with the same code. Test AUROC must be within 0.02 of the stored `B1-ref.json` value, and mean benign false alarms within 5 pp.
  - **If G0 fails:** fall back to spike option A (stock backend: 1 × 1 m only, looks 25/15/10 m, 2 cm facets, back-face cull). This is recorded as a deviation.
- **G1, new geometry (unit tests):**
  - the new body is deterministic per seed and leaves `make_scene` / `make_scene3d` bit-identical;
  - every new object's facets have unit normals and the expected total area within 1%;
  - the rifle's barrel alone, simulated far-field, matches `cylinder_facets` validation (within 0.25 dB of 2πaL²/λ);
  - the full test suite passes.
- **G2, smoke:** 2 draws per class through the whole pipeline, results written to the scratchpad only. It checks shapes, timing and that no NaNs appear; no metric is looked at.

## Run order and resources
- **Order:** after the TSA v1 benchmark finishes (the GPU is shared). G0 and G1 may run while TSA runs, since they are short.
- **Then:** Part B (about 5 h on Metal, estimate from the spike, ±50%), then Part A (about 1 h).
- **Running:** detached, with per-class checkpointing.
- **Storage:**
  - cache in `cache/physics_study4/`, images stored as float16, at most 8 GB;
  - results in `results/physics/study4/`;
  - free disk checked before starting and at each class; stop if under 40 GB.

## Limits fixed in advance
- **Physical optics:** idealized, with no multipath, ground bounce, polarization, or shadowing between object parts.
- **Object models:** one rifle and one shotgun design; all dimensions and materials ASSUMED.
- **Snapshots:** each look is a snapshot. Walking motion during the 100 ms integration (about 14 cm at 1.4 m/s) is assumed compensated for rigid motion; limb swing is not modelled.
- **Hardware realism:** the 1 × 1 m and 2 × 2 m effective apertures at 8–25 m need large MIMO arrays (thousands of effective elements). Their cost and feasibility are not assessed here.
- **People:** one person per scene, frontal approach, no crowd or occlusion by other people, no background clutter.
- **Body:** the new body is still a simplified surface. Person-to-person variation is not modelled credibly, so the transfer of thresholds between people (the THz finding) is not addressed.
- **Status of a positive result:** it would say the physics allows it. It would not show that a deployed system works.
