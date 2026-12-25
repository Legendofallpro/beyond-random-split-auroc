# DRAFT (not preregistered, not run): desk study 6, can design changes rescue the approach layer? (2026-10-20 night)

**Status:** a proposal for the user. It becomes a preregistration only after the user decides to pursue it. Study 5 (realism stress test) is recommended **not** to be run, because study 4 was near chance everywhere (`physics/REPORT_STUDY4.md`).

## Why
Study 4 found the frontal small-angle array fails for two physical reasons:
- **Angle:** a 1–2 m aperture at 8–25 m spans only ±1–7°. The flat gun parts (receiver, magazine, stock) are specular and rarely face it, so a rifle reduces to "a metal line", the same as a crutch or tripod.
- **Depth:** under a coat the gun sits 2–4 cm in front of the skin. A 2-D focal-plane image merges the two, giving about 0 dB contrast.

## Candidate levers (one config each, same study-4 classes, draws, learners and rules)
1. **L-angle: multiple viewpoints.**
   - Two or three arrays: the frontal one plus arrays at ±30° and ±60° to the walkway, e.g. on both sides of an entrance path.
   - Each person is imaged by every array at the same range.
   - Fusion: mean of logits across arrays.
2. **L-path: walking past at an angle.**
   - One array, but the walkway passes it obliquely, so looks span body aspect angles of −40° to +40° over the approach, from tracked position (7 looks).
   - Tests "use the person's own motion for angle diversity", with more, wider looks than study 4's 3 looks at ±5°.
3. **L-depth: 3-D imaging.**
   - Back-project into a 3-D voxel grid using the 4 GHz bandwidth (3.75 cm range cells, finer with super-resolution), then feed layered depth slices or a depth-max image to the learners.
   - Tests whether an object in front of the torso separates from the skin.
4. **L-combo:** L-angle + L-depth.

## Decision rule (to be fixed when preregistered)
Study 4's "detectable" definition applies. A lever "rescues" the approach layer at the farthest range where it is detectable. If none is detectable by 8 m, the approach layer is formally limited to **"long metal object present" plus camera fusion**, and further physics effort on long-gun identification stops.

## Cost (rough, from study-4 timings on the precise kernel)
- **L-angle:** about 2–3× study 4 Part B per added array, i.e. about 8–15 h for two extra arrays at 3 ranges. It can be cut to the 15 m and 8 m ranges.
- **L-path:** about 2.5× (7 looks instead of 3).
- **L-depth:** back-projection to a voxel grid of about 10 depth slices is about 10× per scene. Restrict it to the 2 m aperture at 8 and 15 m.

## Decision for the user
Pursue study 6 (it fits about 1–2 overnight runs), or accept the negative and refocus the approach layer on presence plus cameras. Either way, the measurement plan (`research/MEASUREMENT_PLAN_v0.md`) should wait: the go/no-go gate in §1 is currently **no-go** for long-gun identification.
