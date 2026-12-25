# Physics feasibility study — preregistration (2026-10-17)

Written and committed **before** the simulator is run. The study informs hardware choices for both systems. Its results are **simulation upper bounds** under stated physics, not measured detection performance.

## Questions
- **Q1 (link budget):** For realistic front ends, is thermal noise or resolution / body clutter the limiting factor at 0.5–15 m?
- **Q2 (specular coverage):** Mostly-flat metal objects reflect specularly. What fraction of plausible object orientations returns energy to the aperture, for each aperture/range?
- **Q3 (separability, the core question):** Under an idealized physical-optics model of a torso with skin, clothing and an object, how well can an *ideal-ish* learner separate:
  - (a) **anomaly**: any metal object vs no object;
  - (b) **weapon vs benign**: handgun vs {phone, keys, no object}?
  Asked per front end and range.
- **Q4 (passive mmW):** What radiometric contrast does a metal object under clothing give indoors and outdoors, compared with published radiometer sensitivity?
- **Q5 (thermal IR):** Is LWIR thermal contrast a direct or an indirect, time-dependent cue? (Explains the UCLM shortcut finding physically.)

## Sourced parameters (`physics/parameters.py` holds the canonical values)
| Quantity | Value | Source |
|---|---|---|
| Skin power reflectance, 80–100 GHz | 0.615 ± 0.088 (n=50; individual 0.32–0.83) | Owda et al., *Sensors* 20(5):1480, 2020, doi:10.3390/s20051480 |
| Skin power reflectance, 60 GHz | ≈0.34–0.42 (model-dependent) | Wu, Rappaport, Collins, arXiv:1503.05944 |
| Clothing one-way loss, ≤300 GHz | <3 dB for 8 common fabrics | Bjarnason et al., *APL* 85:519, 2004, doi:10.1063/1.1771814 |
| Clothing in LWIR | Very opaque except rayon, nylon | Bjarnason et al. 2004 |
| IWR6843: Tx power / Rx NF | 12 dBm / 12 dB (60–64 GHz) | TI SWRS219F datasheet |
| AWR2243: Tx power / Rx NF | 13 dBm / 13 dB (76–81 GHz) | TI AWR2243 datasheet (ZHCSKT7D) |
| BGT60TR13C Tx power | 14.5 dBm (**distributor listing, unverified**) | Suntsu / Future Electronics |
| Passive 94 GHz camera NETD | <3 K at 10 Hz; <1 K at 1 Hz (64-ch MMIC FPA) | Williams & Vaidya, SPIE 5789, 2005 |

Assumptions without a primary source are labelled ASSUMED in code and swept where they matter:
- antenna element gain;
- skin surface temperature;
- facet tilt jitter;
- clothing surface reflectance;
- object dimensions (generic compact pistol, phone, keys).

## Front-end configurations (idealized geometries; not vendor-validated layouts)
| ID | Description | f / BW | Virtual aperture | Ranges |
|---|---|---|---|---|
| A1 | Compact 60 GHz 1Tx/3Rx (BGT60-class) | 60 / 4 GHz | 3 × 1 at λ/2 | 0.5, 1, 2, 3 m |
| A2 | 60 GHz 3Tx/4Rx (IWR6843-class) | 62 / 4 GHz | 8 × 2 at λ/2 | 0.5, 1, 2, 3 m |
| A3 | 77 GHz 12Tx/16Rx cascade (MMWCAS-class) | 78 / 4 GHz | 86 × 7 at λ/2 (16.6 × 1.2 cm) | 0.5, 1, 2, 3 m |
| B1 | Walk-through planar panel (stationary snapshot) | 78 / 4 GHz | 0.4 × 0.4 m (sparse-sampled, grating lobes outside patch) | 0.5, 1 m |
| C1 | Standoff aperture | 78 GHz and 140 GHz / 4 GHz | 0.5, 1, 2 m square | 5, 10, 15 m |

## Scene model (physical optics, facet sum)
- **Torso:** a cylinder (radius 0.12–0.20 m) with 1 cm facets over a 0.30 × 0.30 m patch facing the sensor.
- **Skin:** power reflectance drawn per subject from N(0.615, 0.088²), clipped to [0.32, 0.83]; Owda values used at all frequencies, with 60 GHz reported as optimistic for clutter.
- **Facet jitter:** normals jittered (ASSUMED σ = 3°); depth jitter (ASSUMED σ = 1 mm).
- **Clothing:** two-way loss U(0, 6) dB applied to everything behind it, plus a weak facet layer 1–2 cm in front (ASSUMED power reflectance 0.01).
- **Objects:** perfect conductors placed against the body:
  - compact pistol (slide 18.5 × 3.5 cm plus grip 9 × 5.5 cm, side face toward sensor, 3 cm proud of skin);
  - phone (15 × 7.2 cm, 0.8 cm proud);
  - keys (3–5 plates of 6 × 2 cm, tilts to ±30°).
- **Nuisance per sample:** object position ±4 cm, in-plane rotation ±45°, out-of-plane tilt ±10°, sensor range jitter ±3 cm (imaging focuses at nominal range), and noise at the link-budget-implied image SNR.
- **Not modelled (stated limits):** polarization, edge diffraction beyond PO, multipath between body and object, element patterns, and motion (stationary person only). Real-world separability is expected to be **lower** than this simulation.

## Separability protocol (Q3)
- **Data:** 400 samples per class per configuration (300 train / 100 test), independent random draws; fixed seeds.
- **Images:** focused back-projection at the object plane, 40 × 40 pixels over 0.20 × 0.20 m, with log-magnitude normalized by the per-image median (removes absolute power and skin-level scale).
- **Learners:**
  - (L1) logistic regression on rotation- and translation-tolerant features: image intensity histogram, radial power spectrum and peak statistics;
  - (L2) a small CNN.
  The **max** of the two is reported as the bound.
- **Metric:** test AUROC with 95% bootstrap CI.
- **Leakage control:** the same test images with the object footprint (+1 PSF width) replaced by body-only pixels from a matched draw. If AUROC stays > 0.6, the simulator is leaking and the configuration is flagged.

## Decision rules (fixed now)
For each configuration and task, using the bound AUROC:
- **≥ 0.90:** "physically promising"; measurement is justified.
- **0.70–0.90:** "uncertain"; measurement needed before any claim.
- **< 0.70:** "not supported", even in idealized physics. No identification claims for this configuration, at most presence/anomaly if task (a) passes.

The 15 m target is judged by C1 rows only. A compact-radar result never extrapolates to standoff.

## Q4/Q5 analysis (analytic)
- **Passive:** ΔT = τ_cloth · ε_skin · (T_skin − T_illum), with ε_skin = 1 − 0.615. Indoors T_illum ≈ ambient; outdoors T_illum is lower (sky).
- **Thermal:** lumped-capacitance warming of a metal object against skin.
- **Q4 rule:** contrast-to-NETD ratio below 3 at video rate → "insufficient for video-rate indoor use".
