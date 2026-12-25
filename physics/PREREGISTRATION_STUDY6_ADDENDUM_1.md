# Study 6, addendum 1: budget, body coverage, readings (2026-10-20, before any study-6 run)

**What had been seen when this was written:** unit tests and smoke timings only. No study-6 metric existed.

1. **The budget rule is replaced.** The prereg's own cost factors give about 80 h; under "stop before a lever that would exceed 20 h", only L-angle would run. New rule:
   - run **L-angle, L-path, L-depth** in that order, about 35 h projected;
   - run **L-combo** (about 45 h) **only if** L-angle or L-depth alone improves T1 AUROC by ≥ 0.05 over the study-4 baseline at the same range. Otherwise it is reported as "not run (no single lever helped)".
   - L-path moves ahead of L-depth because it is cheaper and tests the cue study 4 pointed to (angle).
2. **Body coverage for oblique views.** Study 4's body covers only the front ±80° of each cylinder. Oblique views (±45° arrays, L-path aspects up to ±45°) would otherwise miss the body side that faces the array, which would understate body clutter and make the result optimistic.
   - For **non-zero azimuth or aspect only**, the body patches cover ±180°; back-facing facets are culled as before.
   - Frontal views keep study 4's ±80° body, so frontal baselines stay bit-identical to study 4.
3. **Readings accepted as implemented** (`tools/physics_study6*.py`):
   - "slice 0" = the dz = 0 slice (index 4 of 9), which equals the 2-D image;
   - azimuth is implemented as an extra scene yaw;
   - L-path aspect replaces the per-draw yaw, with its own jitter;
   - the frontal arrays reuse study-4 noise slots; other views use fresh slots;
   - 3-D noise is one realisation back-projected to all slices, scaled at dz = 0;
   - the 9-channel log images share the dz = 0 median;
   - L1 depth features come from the max-over-depth image plus the argmax-depth map;
   - L-path's learner is shared over looks, with the inner split by draw;
   - −40° at 15 m to +40° at 8 m.
4. **Caveat:** range resolution is 3.75 cm, about the gun-to-skin gap under a coat, so L-depth may be resolution-limited. That is part of what it tests.
