# Study 4 feasibility spike: long guns at standoff (2026-10-19)

**Status: engineering spike, not an experiment.** No classification, no class comparison, no separability number appears here. The spike answers two questions so a preregistration can be written before any result exists:
(a) is the new geometry primitive (a faceted cylinder) physically right? (b) what does one simulated scene cost, and what study size fits ~6-10 h?

Conventions: 78 GHz (lambda = 3.84 mm), 4 GHz bandwidth, 16 frequencies, apertures are **effective (monostatic-equivalent)** sizes (`physics/CORRECTION_2026-10-18_mimo_aperture.md`), cross-range resolution lambda R / (2 D). All timings are wall clock on an Apple GPU **shared with PID 86548** (study 3, still running; its CPU use was 0.8 % at the start of the main run and 164 % at its end, so contention varied). Treat timings as +/-40 % (per-pair cost varied 54-131 ns forward and 14-40 ns back-projection across rows).

## 1. Code changes (all backward compatible)

| File | Change |
|---|---|
| `tools/physics_objects3d.py` | New: `cylinder_facets()` (metal or low-reflectance cylinder as PO strips), `dielectric_reflectance()`, `concat_scenes()`, `_perp_frame()`. `make_scene3d` reads an optional `params["step"]` (default 0.01, as before). No new object class; `object_faces()` untouched. |
| `tools/physics_model.py` | `make_scene` accepts optional `params["step"]` (body facet pitch, default 0.01 = studies 1-3). Nothing else. |
| `tools/physics_metal.py` | **New prototype**, used by no study path: fused Metal kernels `forward_metal`, `backproject_metal` (section 5). |
| `tools/physics_study4_spike.py` | New benchmark driver (`python tools/physics_study4_spike.py`, `--metal`, `--extra`, `--model`). |
| `tests/test_physics_cylinder.py` (9 tests), `tests/test_physics_metal.py` (2, skipped without MPS) | New. |

Bit-identity check: a SHA-256 over every class of `make_scene3d` and `make_scene` (seeded) plus a full `simulate_image` with matched empty is identical before and after the changes (`b82c03a2...`). Suite: 227 tests before, **238 after, all pass** (`.venv/bin/python -m unittest discover -s tests`, 3 s).

### How the cylinder is faceted
Strips run along the axis. Number around the circumference N = ceil(2 pi a / (lambda/4)): 66 strips for a = 1 cm, 27 for a = 0.4 cm (width 0.95 mm and 0.93 mm). **Why lambda/4:** replacing the curved surface by a tangent flat strip of arc width w costs a round-trip phase error of k w^2 / (4a) = pi lambda / (32 a) at the strip edge, 0.10 rad for a = 4 mm; the strip's own sinc handles its extent exactly. Each strip is also cut along the axis into segments of 2 cm (default `seg_len`), because the PO sinc is a far-field-of-the-facet pattern: a 2 cm segment has a Fresnel phase of k seg^2/(4R) = 0.03 rad at 5 m. Sensor-facing strips only can be kept with `toward=` (halves the count; back strips contribute exactly zero anyway). Dielectric: `refl=` power reflectance (`dielectric_reflectance(eps_r)`, eps_r = 3 gives 0.072); it is the air/dielectric surface Fresnel loss only (no transmission through the shaft, no angle dependence).

## 2. Validation against analytic physical optics (`tests/test_physics_cylinder.py`)

Method: one monostatic element, 78 GHz, one frequency, `physics_model.forward`. A 10 x 10 cm flat plate (one facet, RCS 4 pi A^2 / lambda^2 = 19.3 dBsm) is simulated at the same range; sigma_cyl = sigma_plate x |s_cyl|^2 / |s_plate|^2 (ratio method, no absolute calibration). The far-field formulas need R >> 2 L^2 / lambda (83 m for L = 40 cm, 255 m for L = 70 cm), so the primary test range is **2 km**; the near field is tested separately (below).

**Broadside, sigma = 2 pi a L^2 / lambda** (target |error| <= 1.5 dB):

| Case | analytic | simulated (R = 2 km) | error |
|---|---|---|---|
| a = 1 cm, L = 40 cm (rifle barrel) | 2.62 m^2 (4.18 dBsm) | 4.12 dBsm | **-0.05 dB** |
| a = 0.4 cm, L = 70 cm (umbrella shaft) | 3.20 m^2 (5.06 dBsm) | 4.97 dBsm | **-0.09 dB** |

The residual is the finite-ka correction to the asymptotic formula (ka = 16 and 6.5), not a discretisation error.

**Tilt response**, axis rotated away from broadside by theta, reference sinc^2(k L sin theta) cos theta (Knott), 41 angles from 0 to 2 x first-null:

| Case | first null: theory / simulated | max error where reference > -20 dB | null depth | first sidelobe (theory -13.26 dB) |
|---|---|---|---|---|
| rifle barrel | 0.2753 deg / 0.2753 deg | 0.015 dB | -43.6 dB | -13.28 dB |
| umbrella shaft | 0.1573 deg / 0.1573 deg | 0.143 dB | -33.9 dB | -13.26 dB |

(theta0 = asin(lambda / 2L).) Both pass the 1.5 dB target with >10x margin.

**Near field (the study ranges are inside the Fraunhofer distance).** Against the far-field formula the error grows as the range shrinks, and that is physics, not a bug: a second, independent reference (direct numerical line integral of the same PO surface current with exact spherical-wave phase) agrees with the facets in **absolute** terms within 0.04-0.09 dB at every range from 8 m to 200 m:

| R (m) | 8 | 15 | 25 | 50 | 100 | 200 |
|---|---|---|---|---|---|---|
| barrel: simulated vs 2 pi a L^2 / lambda (dB) | -8.8 | -8.0 | -2.8 | -0.7 | -0.2 | -0.1 |
| shaft: simulated vs 2 pi a L^2 / lambda (dB) | -15.9 | -12.3 | -8.9 | -6.8 | -1.7 | -0.5 |

Consequence for planning: a single element sees only the Fresnel zone of a long thin cylinder, so the far-field RCS must **not** be used for link-budget numbers at 8-25 m (barrel -2.8 to -8.8 dB, umbrella shaft -8.9 to -15.9 dB lower). The focused array image recovers the full line length.

**Sensitivity (the test is not vacuous):** strip width sweep for the barrel at 2 km: lambda/4: -0.05 dB, lambda/2: -0.23, lambda: +1.23, 2 lambda: -5.7 dB; the shaft is at -0.97 dB by lambda/2. Strips of 2 lambda fail the 1.5 dB budget and the shaft is already at -1.0 dB by lambda/2, so lambda/4 leaves a margin of 2-4x in strip width.

**Other tests:** strip width <= lambda/4, summed facet area = lateral area 2 pi a L, facet centres on the surface; arbitrary axis directions give identical broadside RCS (< 0.05 dB); sensor-side culling leaves `forward` unchanged; dielectric power scales by exactly the reflectance (5 decimals); the `step` option leaves defaults identical and gives 4x fewer body facets at 2 cm.

**Not validated / not modelled (limits for the study):** end caps and edge diffraction; polarization (scalar PO: a real finite cylinder at ka ~ 6 differs by a few dB between polarizations); **cylinder-torso double bounce** (single scattering only, so a rifle lying on the body gets no dihedral enhancement and no shadowing beyond the existing facet shadowing); creeping waves; transmission through a dielectric shaft.

## 3. Compute cost

### 3.1 Scene and counts
Region of interest 0.7 m wide x 1.2 m tall. The code only supports **square** scenes and images (`scene_half`, `image_half`, `grid` shared by both axes, `reshape(n, n)` in the GPU path), so the production path runs the **minimal square cover 1.2 x 1.2 m** (`scene_half = image_half = 0.6`). "Rect" columns are what a rectangular implementation would cost; they were timed on equal-count proxies (same facet count, same pixel count, per-axis grating rule), since wall time depends only on those counts. Elements use the study-1 rule (`dmax = 0.8 R lambda / (2 (scene_half + image_half))`); the rect rule uses the extent per axis (0.7 and 1.2 m). Pixel pitch = resolution / 2 (square pixels at the finer axis for the 2 x 1 aperture in the square cover; per-axis in the rect case). Body facets include the clothing layer (x2):

| | 1 cm step | 2 cm step |
|---|---|---|
| square cover (1.2 x 1.2 m) | 28,800 (14,400 skin) | 7,200 |
| rectangle (0.7 x 1.2 m) | 16,800 | 4,200 |

| Aperture (Dx x Dy, m) | R (m) | cross-range res. x / y (cm) | elements: square rule / per-axis rule | pixels: square cover / rect |
|---|---|---|---|---|
| 1.0 x 1.0 | 25 | 4.80 / 4.80 | 1,089 / 660 | 2,500 (50^2) / 1,500 |
| 1.0 x 1.0 | 15 | 2.88 / 2.88 | 2,916 / 1,728 | 7,056 (84^2) / 4,116 |
| 1.0 x 1.0 | 8 | 1.54 / 1.54 | 9,801 / 5,742 | 24,649 (157^2) / 14,444 |
| 2.0 x 2.0 | 25 | 2.40 / 2.40 | 4,096 / 2,432 | 10,000 (100^2) / 5,900 |
| 2.0 x 2.0 | 15 | 1.44 / 1.44 | 11,236 / 6,572 | 27,889 (167^2) / 16,366 |
| 2.0 x 2.0 | 8 | 0.77 / 0.77 | 38,809 / 22,655 | 97,969 (313^2) / 57,279 |
| 2.0 x 1.0 | 25 | 2.40 / 4.80 | 2,112 / 1,254 | 10,000 / 2,950 |
| 2.0 x 1.0 | 15 | 1.44 / 2.88 | 5,724 / 3,348 | 27,889 / 8,232 |
| 2.0 x 1.0 | 8 | 0.77 / 1.54 | 19,503 / 11,385 | 97,969 / 28,731 |

Range resolution c / 2B = 3.75 cm (not an imaging axis here: the image is one focus plane). Element counts are samples of the *effective* aperture, not hardware channels: 38,809 effective elements would need e.g. ~200 Tx x 200 Rx or platform motion.

### 3.2 Wall time per body scene (forward + back-projection), seconds
Baseline = the existing `forward_gpu` / `backproject_gpu` (torch-MPS, float32). "Metal" = the prototype fused kernels (section 5). Object-free body scenes; the single-cylinder scenes (rifle barrel, 720 sensor-facing facets) cost the same back-projection plus 0.07-2.8 s forward and are in `cost.json`.

| Aperture | R (m) | sq 1 cm | sq 2 cm | rect 1 cm | rect 2 cm | Metal sq 1 cm | Metal sq 2 cm | Metal rect 1 cm |
|---|---|---|---|---|---|---|---|---|
| 1.0 x 1.0 | 25 | 2.56 | 0.66 | 0.83 | 0.31 | 0.44 | 0.13 | 0.30 |
| 1.0 x 1.0 | 15 | 11.6 | 2.59 | 3.55 | 1.01 | 0.40 | 0.11 | 0.30 |
| 1.0 x 1.0 | 10 | 18.4 | 5.68 | 5.72 | 2.43 | - | - | - |
| 1.0 x 1.0 | 8 | 26.4 | 10.7 | 10.5 | 3.87 | 0.46 | 0.19 | 0.36 |
| 2.0 x 1.0 | 25 | 6.72 | 2.01 | 2.19 | 0.62 | 0.41 | 0.13 | 0.36 |
| 2.0 x 1.0 | 15 | 18.3 | 6.97 | 6.39 | 1.91 | 0.55 | 0.18 | 0.36 |
| 2.0 x 1.0 | 10 | 43.9 | 23.6 | 12.3 | 5.20 | - | - | - |
| 2.0 x 1.0 | 8 | 93.3 | 58.8 | 24.2 | 7.21 | 1.37 | 0.79 | 0.61 |
| 2.0 x 2.0 | 25 | 10.7 | 3.46 | 3.63 | 1.23 | 0.43 | 0.13 | 0.29 |
| 2.0 x 2.0 | 15 | 36.0 | 13.6 | 12.8 | 4.92 | 0.80 | 0.30 | 0.31 |
| 2.0 x 2.0 | 10 | 88.6 | 49.5 | 29.3 | 16.3 | - | - | - |
| 2.0 x 2.0 | 8 | 180.1 | 100.7 | 61.2 | 40.9 | 2.36 | 1.67 | 1.08 |

Cost model (baseline, 16 frequencies): forward ~ 87 ns per (facet x element), back-projection ~ 25 ns per (pixel x element); Metal ~ 0.9 and ~ 0.35 ns. Back-projection grows as R^-4 (elements ~ R^-2, pixels ~ R^-2) and dominates close in: extrapolated to R = 5 m, a 2 x 2 m aperture has 98,596 elements and 250,000 pixels, ~14 min per scene on the baseline path, ~11 s on Metal.

Other cost findings:
- **`forward_auto`/`backproject_auto` send configs with < 3000 elements to the CPU torch path, which is 6-12x slower than the GPU even at 1,089 elements** (20.6 s vs 2.6 s for 1 x 1 m at 25 m; 95 s vs 10.7 s for 2 x 2 m at 25 m). A study driver should call the GPU functions directly.
- **Exact back-face cull** (drop facets with outward normal n_z >= 0.3; forward changes by 2e-7 relative): keeps 61 % of the square-cover body facets (the cylindrical torso patch wraps past 90 degrees), cutting baseline forward by 1.6-1.9x. Not applied in the table above. The fused Metal kernel skips them at ~zero cost.
- Noise pool (`noise_pool_auto`): n back-projections per config, e.g. 50 x 88 s = 73 min for 2 x 2 m at 8 m on the baseline path (1 min on Metal).
- Adding a rifle (~2,500 facets) adds forward cost of (body + 2,500)/body: +9 % at 1 cm, +35 % at 2 cm. Included in the study estimates below.
- **Body model caveat for planning:** the torso is a cylinder patch of radius 12-20 cm, so only ~0.24-0.40 m of the 0.7 m width is visible body; there are no shoulders, arms or legs. Facet counts above are an upper bound for the current body model, but a rifle study will need a body that actually fills 0.7 x 1.2 m (or must accept an image region mostly empty of body).

## 4. Resolution and resolution cells (lambda R / (2D), 78 GHz)

| Aperture | R (m) | res. x / y (cm) | 90 cm rifle: cells horizontal / vertical | 70 cm umbrella: cells horizontal / vertical | 2 cm barrel width (cells) |
|---|---|---|---|---|---|
| 1 x 1 | 25 | 4.80 / 4.80 | 19 / 19 | 15 / 15 | 0.42 |
| 1 x 1 | 15 | 2.88 / 2.88 | 31 / 31 | 24 / 24 | 0.69 |
| 1 x 1 | 8 | 1.54 / 1.54 | 59 / 59 | 46 / 46 | 1.3 |
| 2 x 2 | 25 | 2.40 / 2.40 | 37 / 37 | 29 / 29 | 0.83 |
| 2 x 2 | 15 | 1.44 / 1.44 | 62 / 62 | 49 / 49 | 1.4 |
| 2 x 2 | 8 | 0.77 / 0.77 | 117 / 117 | 91 / 91 | 2.6 |
| 2 x 1 (Dx x Dy) | 25 | 2.40 / 4.80 | 37 / 19 | 29 / 15 | 0.83 / 0.42 |
| 2 x 1 | 15 | 1.44 / 2.88 | 62 / 31 | 49 / 24 | 1.4 / 0.69 |
| 2 x 1 | 8 | 0.77 / 1.54 | 117 / 59 | 91 / 46 | 2.6 / 1.3 |

Angular: lambda / (2D) = 1.92 mrad (D = 1 m), 0.96 mrad (D = 2 m). A rifle or umbrella spans tens of cells in length at every planned range and aperture; its width is at or below one cell, so its image is a line. A diagonal carry lies between the horizontal and vertical columns.

## 5. Optional lever found during the spike: fused Metal kernels (prototype, not adopted)

`tools/physics_metal.py` implements the same float32 maths in one Metal kernel per call (`torch.mps.compile_shader`) with the stepped-frequency phase generated by recursion (2 sincos per pair instead of 2K). Speed-up on the same inputs: **forward 30x (2 x 2 m, 15 m) to 70-90x (8 m); back-projection 32x to 64-76x**; e.g. 2 x 2 m at 8 m, 1 cm facets: 180 s to 2.4 s per scene. Accuracy against a float64 CPU reference, relative L2: forward 1.3e-3 / 2.6e-3 (D = 1 m at 15 m / 25 m) vs 1.4e-3 / 3.0e-3 for the existing GPU path; back-projection 1.4e-3 / 2.7e-3 vs 1.7e-3 / 2.4e-3; end-to-end image 1.8e-3 / 3.5e-3 vs 2.1e-3 / 3.7e-3. The two backends differ from each other by 1e-3 to 2.4e-3, so **results from the two must not be mixed in one comparison**, and adopting it needs a regression run on one study-3 configuration before use. At small sizes the Metal time is a ~0.3 s per-scene floor of unidentified origin (host conversion, launch or GPU sharing). Exact back-face skipping is built in.

## 6. Study-size estimates and design options

Assumptions: 8 classes x (300 train + 100 test) = 3,200 draws; N looks = N separate scenes per draw (one per range); each scene = body + rifle (+2,500 facets) + 0.1 s host time; noise pool and matched-empty scenes excluded; train and test cost the same. Hours = 3,200 x sum over looks of seconds / 3600, from the measured rows above (`design_hours()` in `tools/physics_study4_spike.py`).

Selected totals (hours):

| Aperture(s), looks | facets, layout | baseline | baseline + back-face cull | Metal |
|---|---|---|---|---|
| 1 x 1, 25/15/8 | 1 cm, square | 39 | 27 | 1.5 |
| 1 x 1, 25/15/8 | 2 cm, square | 15.2 | 12.2 | 0.7 |
| 1 x 1, 25/15/10 | 2 cm, square | 10.1 | **7.9** | - |
| 1 x 1, 25/15/8 | 2 cm, rect | 6.5 | - | 0.8 |
| 2 x 1, 25/15/10 | 2 cm, rect | **9.3** | - | - |
| 2 x 1, 25/15/8 | 1 cm, square | 111 | 80 | 2.1 |
| 2 x 2, 25/15/8 | 1 cm, square | 212 | 157 | 3.6 |
| 2 x 2, 25/15/8 | 2 cm, rect | 48 | - | 1.2 |
| 1 x 1 + 2 x 2, 25/15/8 | 1 cm, square | 251 | - | **5.1** |
| 1 x 1 + 2 x 1 + 2 x 2, 25/15/8 | 1 cm, square | 362 | - | 7.6 |
| 1 x 1 + 2 x 2, 25/15/8 | 1 cm, rect | - | - | 3.2 |

So with the existing backend the full "2 apertures x 3 looks to 8 m at 1 cm" design costs about 250 h; only reduced designs fit.

**Option A: stock backend, no physics-code change (about 8 h).** 1 x 1 m aperture only; looks 25 / 15 / 10 m; **2 cm body facets**; square 1.2 m cover; call the GPU functions directly and apply the back-face cull in the driver (7.9 h; 10.1 h without the cull). Sacrifices: the 2 m aperture (the one that mattered at 15 m in study 1), the 8 m and closer looks, 1 cm facets (about 2-3 facets per resolution cell at 25 m, so skin speckle statistics change and must be checked against 1 cm on a few scenes), the full 1.2 m square cover is simulated although only 0.7 m width is needed. A 90 cm rifle spans 19 / 31 / 47 cells at 25 / 15 / 10 m.

**Option B: add rectangular scene/image support (about 9 h on the stock backend).** Per-axis `scene_half` / `image_half`, per-axis grating rule, non-square `reshape` in the GPU back-projection, rectangular body patch (tests). Then 2 x 1 m aperture (2 m horizontal), looks 25 / 15 / 10 m, 2 cm facets = 9.3 h; or 1 x 1 m, looks 25 / 15 / 8 m, 2 cm facets = 6.5 h. Sacrifices: 1 cm facets, vertical aperture 1 m (elevation resolution half of horizontal, matters for a vertically carried gun), a closer look than 8-10 m, and the code change itself (effort not estimated here; needs its own validation). Draws could instead be cut (e.g. 8 x (150 + 50) halves every number).

**Option C: adopt the fused Metal kernels (about 5 h, richest design).** 1 x 1 m **and** 2 x 2 m apertures, looks 25 / 15 / 8 m, **1 cm facets**, the existing square cover, no other code change: 5.1 h (7.6 h adding the 2 x 1 m aperture; 3.2 h / 4.8 h with the rectangular change; a look at 5 m adds ~11 s per scene for a 2 x 2 m aperture, ~10 h for 3,200 draws (extrapolated)). Sacrifices: the backend is a new, minimally tested kernel that differs from studies 1-3 at the 1e-3 level (needs a regression gate and a statement that old and new results are not pooled); Apple-GPU only (no CPU fallback of the same speed); about 0.3 s per-scene overhead floor.

Recommendation for planning only: C if the 2 m aperture and 1 cm facets matter for the hypotheses; otherwise A, because it needs no new code. Either way fix draws and looks in the preregistration before choosing, since cost is dominated by the closest look (R^-4).

## 7. Reproduce
```
.venv/bin/python -m unittest tests.test_physics_cylinder tests.test_physics_metal
.venv/bin/python tools/physics_study4_spike.py            # baseline grid -> results/physics/study4_spike/cost.json  (~25 min)
.venv/bin/python tools/physics_study4_spike.py --extra    # R = 10 m and culled forward -> cost_extra.json            (~25 min)
.venv/bin/python tools/physics_study4_spike.py --metal    # prototype kernels -> cost_metal.json                       (~1 min)
```
Logs: `results/logs/physics_study4_spike*.log`. Disk used: < 100 KB.
