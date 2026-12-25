# Study 4, addendum 1: backend, noise reference and implementation readings (2026-10-19, before gate G0b and before any study-4 classification result)

**What had been seen when this was written:**
- gate G0a (numerical error only);
- simulation timings and per-configuration noise-reference levels from smoke runs.

No AUROC, false-alarm rate or other classification output from study 4 had been looked at; smoke metric outputs were left unread.

## 1. Backend: the precise Metal kernel replaces the spike kernel
**G0a result (`results/physics/study4/gate0a.json`, 40 scenes):**
- **Spike kernel** (`tools/physics_metal.py`): forward max relative-L2 error 3.1e-3 (passes).
  - Back-projection max **5.04e-3**, which strictly fails the 5e-3 limit, on one scene (laptop, side_leg, 2 m aperture, 25 m).
  - The stock torch-MPS path is worse on that same scene (5.5e-3 to 6.9e-3).
  - **Cause:** float32 range phase at 8–25 m.
- **Precise kernel** (`tools/physics_metal_exact.py`; host-side shift of z by the focus range, d² − ref² formed exactly), `gate0a_exact.json`: forward max 2.6e-5, back-projection max 4.0e-5. Both criteria pass with about 100× margin.

**Decision:**
- All study-4 scenes and noise pools use the precise kernel; it is now the driver's default.
- The preregistered fallback (stock backend, option A) is **not** used, because it is less accurate than the kernel that failed.
- Timing: a smoke draw with the precise kernel takes 5–9 s (train) and 10–15 s (test, with matched-empty). Part B projects to about 6.5–7 h, inside the preregistered ±50% band around 5 h.
- G0b is run with the precise kernel.
- Checkpoints are stamped with the kernel, and a resume that would mix kernels aborts.

## 2. Part B noise reference: class-independent (correction found in code review)
**Prereg:** noise at the C1 link-budget SNR, as in studies 1–3. Those studies scale noise to each image's own median |image|.

**Problem 1, half-empty region:** study 4's 1.2 m region is about half background, so the whole-image median is not a skin level. The implementer used a central-torso box (|x| ≤ 0.08 m, 0.05 ≤ y ≤ 0.55 m) instead.

**Problem 2, found in review:** a per-image reference **includes the object**. Under-coat objects sit on that box; a laptop can cover most of it. Bright objects would then get more noise, which leaks class information into the noise level.

**Decision:**
- For each (aperture, range), the noise reference is a **constant**: the median, over 24 seeded body-only scenes (own seeds, yaw drawn as in Part B), of the torso-box median |image|.
- Every draw of that configuration gets the same absolute noise level. This is physically right, since thermal noise does not depend on what is carried.
- Per-image box and whole-image medians are stored as diagnostics only.
- Values are persisted in `cache/physics_study4/noise_ref.json`.

**Part A:** keeps study 3's per-image median rule unchanged, for comparability with study 3 and gate G0b. Its limitation, the same in studies 2–3, is noted in the report.

## 3. Implementation readings where the prereg was silent (accepted as implemented)
Listed so they are fixed before results:
- **Coat:**
  - the existing clothing layer covers torso, legs and arms;
  - under-coat objects get the extra U(1, 5) dB two-way loss;
  - skin does **not** get the extra coat loss;
  - hand-held (side_leg) objects keep the base clothing loss (0–6 dB) although they are outside the clothing.
  - Both choices make objects **dimmer** relative to skin than physics would. They are conservative for detection and applied identically to weapon and benign classes.
- **Body layout:**
  - torso: front ±80° of a cylinder, y from −0.15 to +0.60 m;
  - upper legs: −0.60 to −0.15 m;
  - arms: hang 0.60 m from +0.58 m, beside the torso.
- **Object pose:**
  - long axis per mode; side faces the sensor, with roll ±30° and a 50% flip, plus a 5° random tilt;
  - centre at chest height ±5 cm for under-coat modes, beside the arm for side_leg;
  - standoff 1.2–4 cm by class.
- **Dimension jitter:** ±10% independently per dimension.
- **Carry mode:** an exactly balanced seeded permutation per class and split, so it is independent of class.
- **Shadowing:**
  - metal parts remove the skin facets behind their projected footprint;
  - dielectric parts scale them by (1 − R);
  - no shadowing between object parts;
  - facets with n_z ≥ 0.3 are culled (validated in the spike).
- **Seeds:** study 4 uses its own seed root (2028); Part A therefore has new nuisance draws, not study 3's.
- **Learners:**
  - L1/L2 return logits (tested equal to study 2's fit functions), so fused means do not saturate;
  - T0 is trained on all eight classes with none as the negative;
  - the learner is chosen per (aperture, range, task), ties to L1;
  - "farthest stage" = the closest range in that stage's look set ({25, 15} counts as 15 m).
- **Storage:** log10 magnitude minus the per-image median, float16, with the median kept.
- **Part A:** new school items have no dimension jitter; binder rings are 16 straight wire chords per 270° arc.
