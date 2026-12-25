# Draft next passive pilot — incomplete preregistration, 2026-10-21 IST

**NOT FROZEN / NOT READY TO RUN.** No simulation/training or paid compute is
authorized by this draft. The user authorized component work and data search;
the unknown physical inputs below remain unresolved. This document makes the
next experiment reviewable without pretending its design is complete.

## Question and prior exposure

After specifying and checking garment transfer and controls, does an outdoor
94 GHz configuration retain useful long-gun/benign discrimination under
credible physical and instrument conditions?

This question and a candidate 15 m primary / 8 m secondary range were selected
after viewing original Study 7 results. A new test must be genuinely fresh.
The original 25 m ambition and failed primary 25 m result remain visible.
No corrected AUROC is known. Original Study 7 is immutable historical evidence.

## Work fixed in principle

- Separate component/scene implementation and output namespace; no mixing old
  model caches or relabeling old scores as new evidence.
- Input units and coefficient semantics explicit. New transfer functions are
  scalar limits, not a complete three-dimensional garment solver.
- Preserve full matched-empty clothing/body/environment/sensor/noise state;
  export state and realized-noise provenance. Perform whole-empty/background
  and masked controls, including prospective learnable controls.
- Keep rifle, shotgun and every hard benign class/carry mode. Retain side-carry
  and rifle-specific reporting; do not drop difficult cases after results.
- Start with component contrast/noise and control diagnostics. L1 is the
  initial classification baseline. A fresh learner comparison, if included,
  must have fixed recipes/seeds and validation-only selection.
- Train fits parameters, validation chooses settings/thresholds, test is read
  only after the final analysis is frozen. All looks/repeats of an encounter
  share a partition. Real data needs actual grouped provenance; synthetic
  draws must not be described as people.
- Preserve negative outcomes, physical assumptions, departures and all stopped
  configurations. Independent saved-score verification remains required.

## Required decisions before this becomes executable

| Item | Missing input / decision |
| --- | --- |
| Garment geometry | Which incoming/outgoing rays cross which layers; coverage, drape, gaps, reflected/body paths and any scattering. Specify justified limits or a validated solver. |
| Material coefficients/temperatures | Measured or explicitly hypothetical transmission/reflection/absorption and opacity; temperatures/thermal histories; no guessed population distributions. Thin-swatches' attenuation does not calibrate a coat. |
| Environment | Directional illumination, occlusion and meteorological conditions; evidence-supported variation. |
| Instrument | Aperture/focus/PSF, bandwidth/polarization, scene-referred noise, integration/scan timing, drift/calibration, and motion regime. Original 1 K is not an instrument specification. |
| Sampling and independence | Primary unit; synthetic/real source; fixed counts/seeds/groups, novel object instances, and uncertainty/cluster scheme justified by the desired precision. |
| Controls | Fixed mask geometry/pitches, background/whole-empty construction, two-sided score and learned-control rules, learner protocol and numeric gates. |
| Numerical convergence | Independent grid/padding/PSF and precision checks with tolerances fixed before fresh results. |
| Classification decision | Primary endpoint, validation threshold rule, minimum sensitivity, per-class and encounter FA budget, secondary analyses and multiplicity. |
| Warning policy | Range/time at first alert, cumulative/early-stop behavior, treatment of earlier alerts and missing/multiple-person inputs. |
| Resources and stop rule | Explicit runtime/cost ceiling and permitted environment; no Study 7 simulation/training on laptop, no automatic paid restart. |

If measurements cannot constrain key inputs, a separately labeled bounded
sensitivity study can be proposed. It would establish conditional model
behavior, not measured feasibility. It still needs explicit scenarios,
unknowns, outputs, numeric controls and stop rules fixed in advance.

## Advancement and stopping

Component reference/metadata checks alone do not unlock classification. Review
physical geometry, independent image controls, parameter evidence and resource
scope first. If credible conditions remove discrimination, preserve that
negative outcome and reassess the sensing approach. Do not tune a sequence of
models against the new test until a favorable result appears.

Before any execution: resolve every applicable open row, write an addendum
describing what results were already seen, commit a final preregistration and
obtain any required resource authorization. No new numerical success bar or
sample count is invented in this draft.
