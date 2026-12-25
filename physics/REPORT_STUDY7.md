# Study 7: passive mmW radiometry — completed 2026-10-20

> **Post-run physics review, 2026-10-21:** the registered formula models fabric
> transfer on the outgoing sensor path but omits garment transfer/emission on
> incoming illumination of covered reflectors. An independently derived
> enclosing-cloth limit demonstrates that this can exaggerate brightness
> contrast. Other coat/material/control assumptions also need validation.
> Original metrics and registered decisions below remain unchanged; corrected
> performance is unknown. Treat the outdoor positives as conditional results
> of this model, with physical feasibility unresolved. See
> `research/STUDY67_INVESTIGATION_SYNTHESIS_2026-10-21.md` and the linked audits.

Outdoor 94 GHz configurations pass the fixed simulation criterion:

- **0.5 m aperture:** single look at 8 m and cumulative 25+15+8 m.
- **1 m aperture:** single looks at 15 and 8 m, and cumulative 25+15 and 25+15+8 m.

No primary configuration passes at 25 m; no indoor or 250 GHz primary configuration passes at any tested stage. These are conditional simulated results; no field effectiveness is established.

For the preregistered 1 m outdoor configuration, cumulative 25+15+8 m yields AUROC **0.981608** (reported bootstrap 95% CI **0.973008–0.988809**), sensitivity **91%**, worst benign-class FA **10%**, and masked AUROC **0.417508**. Relative to Study 4's 2 m active cumulative baseline, this is +0.394592 AUROC and −81 percentage points worst FA. The 15 m single-look result also passes: AUROC 0.971317, sensitivity 86.5%, worst FA 12%, masked AUROC 0.426967. The 10–13% worst-class false-alarm rates in passing cumulative results remain far above a practical rare-event alert budget.

Both studies completed on RTX 4090 pod `y6y7sguspyvboi`; Study 7 simulation/training ran only on the pod. The pod is **confirmed stopped**, with its workspace retained. The complete backup is `results/runpod_backups/20261020T151333Z_complete`. The archive and every member passed SHA-256 transfer verification, including all 102 score NPZ files, audit metadata, CUDA gate evidence, logs, source files and preregistrations. Large raw simulation caches remain on the retained pod workspace.

The independent score-only audit passed **9,789 fields across 188 stages**. It recomputed thresholds, validation learner selection, mean-logit fusion, class/mode false alarms, masked controls, combo/rescue decisions and baseline differences. It does **not** independently validate training, physical assumptions, image construction or bootstrap confidence intervals. CIs below are the original pipeline's reported intervals.

The fixed simulation criterion requires T1 AUROC ≥0.90, test sensitivity ≥0.85, every benign class FA ≤20%, and masked AUROC <0.60, all at the validation 90%-sensitivity threshold. This criterion is a desk-study gate, not an operational screening standard. All classes have 300 training draws (240 fit / 60 validation) and 100 test draws; these are synthetic draws, not real participants.

Complete numeric results for every audited stage, including T0, class false alarms and pairwise diagnostics, are in `results/physics/study67_verified_metrics.csv`; mode breakdowns and other recomputed results are in `results/physics/studyboth_independent_audit.json`. Original results remain under `results/physics/study6/` and `study7/`.

## All primary T1 stages, NETD 1 K

| Configuration | Fusion | Ranges (m) | AUROC | Sensitivity | Worst FA | Masked AUC | Pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 94G_D0.5_outdoor | single_look | 25 | 0.908 | 92.0% | 59.0% | 0.566 | no |
| 94G_D0.5_outdoor | single_look | 15 | 0.951 | 83.0% | 20.0% | 0.435 | no |
| 94G_D0.5_outdoor | single_look | 8 | 0.966 | 85.5% | 15.0% | 0.553 | yes |
| 94G_D0.5_outdoor | cumulative | 25 | 0.908 | 92.0% | 59.0% | 0.566 | no |
| 94G_D0.5_outdoor | cumulative | 25+15 | 0.951 | 86.0% | 31.0% | 0.458 | no |
| 94G_D0.5_outdoor | cumulative | 25+15+8 | 0.969 | 87.0% | 13.0% | 0.516 | yes |
| 94G_D1_outdoor | single_look | 25 | 0.965 | 91.0% | 28.0% | 0.406 | no |
| 94G_D1_outdoor | single_look | 15 | 0.971 | 86.5% | 12.0% | 0.427 | yes |
| 94G_D1_outdoor | single_look | 8 | 0.966 | 90.0% | 17.0% | 0.424 | yes |
| 94G_D1_outdoor | cumulative | 25 | 0.965 | 91.0% | 28.0% | 0.406 | no |
| 94G_D1_outdoor | cumulative | 25+15 | 0.977 | 90.5% | 13.0% | 0.417 | yes |
| 94G_D1_outdoor | cumulative | 25+15+8 | 0.982 | 91.0% | 10.0% | 0.418 | yes |
| 250G_D0.5_outdoor | single_look | 25 | 0.853 | 86.0% | 49.0% | 0.582 | no |
| 250G_D0.5_outdoor | single_look | 15 | 0.913 | 89.5% | 33.0% | 0.543 | no |
| 250G_D0.5_outdoor | single_look | 8 | 0.922 | 91.0% | 38.0% | 0.499 | no |
| 250G_D0.5_outdoor | cumulative | 25 | 0.853 | 86.0% | 49.0% | 0.582 | no |
| 250G_D0.5_outdoor | cumulative | 25+15 | 0.908 | 89.0% | 37.0% | 0.557 | no |
| 250G_D0.5_outdoor | cumulative | 25+15+8 | 0.926 | 87.5% | 29.0% | 0.556 | no |
| 250G_D1_outdoor | single_look | 25 | 0.921 | 95.0% | 45.0% | 0.479 | no |
| 250G_D1_outdoor | single_look | 15 | 0.925 | 91.5% | 32.0% | 0.528 | no |
| 250G_D1_outdoor | single_look | 8 | 0.926 | 89.5% | 30.0% | 0.484 | no |
| 250G_D1_outdoor | cumulative | 25 | 0.921 | 95.0% | 45.0% | 0.479 | no |
| 250G_D1_outdoor | cumulative | 25+15 | 0.933 | 93.0% | 33.0% | 0.495 | no |
| 250G_D1_outdoor | cumulative | 25+15+8 | 0.936 | 91.5% | 30.0% | 0.497 | no |
| 94G_D0.5_indoor | single_look | 25 | 0.515 | 83.0% | 88.0% | 0.505 | no |
| 94G_D0.5_indoor | single_look | 15 | 0.531 | 86.0% | 89.0% | 0.486 | no |
| 94G_D0.5_indoor | single_look | 8 | 0.567 | 88.0% | 93.0% | 0.499 | no |
| 94G_D0.5_indoor | cumulative | 25 | 0.515 | 83.0% | 88.0% | 0.505 | no |
| 94G_D0.5_indoor | cumulative | 25+15 | 0.531 | 86.0% | 89.0% | 0.486 | no |
| 94G_D0.5_indoor | cumulative | 25+15+8 | 0.556 | 86.5% | 91.0% | 0.486 | no |
| 94G_D1_indoor | single_look | 25 | 0.552 | 88.5% | 89.0% | 0.518 | no |
| 94G_D1_indoor | single_look | 15 | 0.552 | 89.0% | 86.0% | 0.462 | no |
| 94G_D1_indoor | single_look | 8 | 0.586 | 91.5% | 90.0% | 0.506 | no |
| 94G_D1_indoor | cumulative | 25 | 0.552 | 88.5% | 89.0% | 0.518 | no |
| 94G_D1_indoor | cumulative | 25+15 | 0.561 | 86.0% | 85.0% | 0.484 | no |
| 94G_D1_indoor | cumulative | 25+15+8 | 0.582 | 88.5% | 85.0% | 0.478 | no |
| 250G_D0.5_indoor | single_look | 25 | 0.540 | 90.5% | 92.0% | 0.548 | no |
| 250G_D0.5_indoor | single_look | 15 | 0.568 | 90.5% | 85.0% | 0.511 | no |
| 250G_D0.5_indoor | single_look | 8 | 0.544 | 91.0% | 93.0% | 0.467 | no |
| 250G_D0.5_indoor | cumulative | 25 | 0.540 | 90.5% | 92.0% | 0.548 | no |
| 250G_D0.5_indoor | cumulative | 25+15 | 0.563 | 94.5% | 95.0% | 0.531 | no |
| 250G_D0.5_indoor | cumulative | 25+15+8 | 0.567 | 93.5% | 90.0% | 0.505 | no |
| 250G_D1_indoor | single_look | 25 | 0.575 | 89.0% | 90.0% | 0.533 | no |
| 250G_D1_indoor | single_look | 15 | 0.554 | 87.5% | 89.0% | 0.472 | no |
| 250G_D1_indoor | single_look | 8 | 0.617 | 90.0% | 83.0% | 0.527 | no |
| 250G_D1_indoor | cumulative | 25 | 0.575 | 89.0% | 90.0% | 0.533 | no |
| 250G_D1_indoor | cumulative | 25+15 | 0.576 | 91.0% | 90.0% | 0.504 | no |
| 250G_D1_indoor | cumulative | 25+15+8 | 0.607 | 90.0% | 85.0% | 0.510 | no |

## Every benign-class FA after cumulative 25+15+8 m fusion

| Configuration | none | umbrella | crutch | tripod | laptop | water_bottle |
| --- | --- | --- | --- | --- | --- | --- |
| 94G_D0.5_outdoor | 0.0% | 4.0% | 11.0% | 7.0% | 13.0% | 2.0% |
| 94G_D1_outdoor | 0.0% | 2.0% | 9.0% | 6.0% | 10.0% | 0.0% |
| 250G_D0.5_outdoor | 9.0% | 13.0% | 29.0% | 25.0% | 27.0% | 16.0% |
| 250G_D1_outdoor | 7.0% | 14.0% | 30.0% | 22.0% | 28.0% | 17.0% |
| 94G_D0.5_indoor | 78.0% | 80.0% | 87.0% | 86.0% | 90.0% | 91.0% |
| 94G_D1_indoor | 77.0% | 79.0% | 84.0% | 79.0% | 85.0% | 78.0% |
| 250G_D0.5_indoor | 82.0% | 86.0% | 88.0% | 88.0% | 90.0% | 87.0% |
| 250G_D1_indoor | 79.0% | 81.0% | 85.0% | 80.0% | 83.0% | 85.0% |

## Differences from Study 4 active cumulative fusion

| Configuration | ΔAUC vs 1 m | Δworst FA vs 1 m | ΔAUC vs 2 m | Δworst FA vs 2 m |
| --- | --- | --- | --- | --- |
| 94G_D0.5_outdoor | +0.423 | -73.0 pp | +0.382 | -78.0 pp |
| 94G_D1_outdoor | +0.436 | -76.0 pp | +0.395 | -81.0 pp |
| 250G_D0.5_outdoor | +0.380 | -57.0 pp | +0.339 | -62.0 pp |
| 250G_D1_outdoor | +0.390 | -56.0 pp | +0.349 | -61.0 pp |
| 94G_D0.5_indoor | +0.010 | +5.0 pp | -0.031 | +0.0 pp |
| 94G_D1_indoor | +0.036 | -1.0 pp | -0.005 | -6.0 pp |
| 250G_D0.5_indoor | +0.021 | +4.0 pp | -0.020 | -1.0 pp |
| 250G_D1_indoor | +0.061 | -1.0 pp | +0.020 | -6.0 pp |

Positive ΔAUROC and negative ΔFA indicate improvement. The registered interpretation floors are 0.03 AUROC and 5 percentage points FA. All range-wise comparisons are retained in `study7.json` and independently checked.

## Secondary T0 after cumulative 25+15+8 m fusion

| Configuration | AUROC | Sensitivity | None FA | Masked AUC |
| --- | --- | --- | --- | --- |
| 94G_D0.5_outdoor | 0.906 | 89.9% | 45.0% | 0.855 |
| 94G_D1_outdoor | 0.934 | 91.4% | 26.0% | 0.731 |
| 250G_D0.5_outdoor | 0.844 | 91.7% | 61.0% | 0.542 |
| 250G_D1_outdoor | 0.873 | 91.4% | 59.0% | 0.338 |
| 94G_D0.5_indoor | 0.638 | 90.3% | 84.0% | 0.537 |
| 94G_D1_indoor | 0.685 | 90.4% | 80.0% | 0.590 |
| 250G_D0.5_indoor | 0.636 | 91.0% | 86.0% | 0.498 |
| 250G_D1_indoor | 0.607 | 92.6% | 89.0% | 0.418 |

## Registered D=1 m noise sensitivity sweep (T1)

| Configuration | NETD | Stage | AUROC | Worst FA | Masked AUC | Pass |
| --- | --- | --- | --- | --- | --- | --- |
| 94G_D1_outdoor | dT_0.5K | single_25 | 0.979 | 24.0% | 0.381 | no |
| 94G_D1_outdoor | dT_0.5K | single_15 | 0.980 | 12.0% | 0.403 | yes |
| 94G_D1_outdoor | dT_0.5K | single_8 | 0.970 | 17.0% | 0.383 | yes |
| 94G_D1_outdoor | dT_0.5K | cumulative_25+15+8 | 0.985 | 10.0% | 0.387 | yes |
| 94G_D1_outdoor | dT_1K | single_25 | 0.965 | 28.0% | 0.406 | no |
| 94G_D1_outdoor | dT_1K | single_15 | 0.971 | 12.0% | 0.427 | yes |
| 94G_D1_outdoor | dT_1K | single_8 | 0.966 | 17.0% | 0.424 | yes |
| 94G_D1_outdoor | dT_1K | cumulative_25+15+8 | 0.982 | 10.0% | 0.418 | yes |
| 94G_D1_outdoor | dT_2K | single_25 | 0.914 | 59.0% | 0.483 | no |
| 94G_D1_outdoor | dT_2K | single_15 | 0.935 | 43.0% | 0.465 | no |
| 94G_D1_outdoor | dT_2K | single_8 | 0.960 | 18.0% | 0.500 | yes |
| 94G_D1_outdoor | dT_2K | cumulative_25+15+8 | 0.966 | 30.0% | 0.468 | no |
| 250G_D1_outdoor | dT_0.5K | single_25 | 0.936 | 35.0% | 0.530 | no |
| 250G_D1_outdoor | dT_0.5K | single_15 | 0.936 | 26.0% | 0.478 | no |
| 250G_D1_outdoor | dT_0.5K | single_8 | 0.937 | 29.0% | 0.454 | no |
| 250G_D1_outdoor | dT_0.5K | cumulative_25+15+8 | 0.943 | 33.0% | 0.508 | no |
| 250G_D1_outdoor | dT_1K | single_25 | 0.921 | 45.0% | 0.479 | no |
| 250G_D1_outdoor | dT_1K | single_15 | 0.925 | 32.0% | 0.528 | no |
| 250G_D1_outdoor | dT_1K | single_8 | 0.926 | 30.0% | 0.484 | no |
| 250G_D1_outdoor | dT_1K | cumulative_25+15+8 | 0.936 | 30.0% | 0.497 | no |
| 250G_D1_outdoor | dT_2K | single_25 | 0.850 | 55.0% | 0.525 | no |
| 250G_D1_outdoor | dT_2K | single_15 | 0.865 | 44.0% | 0.530 | no |
| 250G_D1_outdoor | dT_2K | single_8 | 0.874 | 41.0% | 0.497 | no |
| 250G_D1_outdoor | dT_2K | cumulative_25+15+8 | 0.888 | 42.0% | 0.527 | no |
| 94G_D1_indoor | dT_0.5K | single_25 | 0.626 | 83.0% | 0.568 | no |
| 94G_D1_indoor | dT_0.5K | single_15 | 0.641 | 84.0% | 0.481 | no |
| 94G_D1_indoor | dT_0.5K | single_8 | 0.640 | 87.0% | 0.542 | no |
| 94G_D1_indoor | dT_0.5K | cumulative_25+15+8 | 0.673 | 77.0% | 0.531 | no |
| 94G_D1_indoor | dT_1K | single_25 | 0.552 | 89.0% | 0.518 | no |
| 94G_D1_indoor | dT_1K | single_15 | 0.552 | 86.0% | 0.462 | no |
| 94G_D1_indoor | dT_1K | single_8 | 0.586 | 90.0% | 0.506 | no |
| 94G_D1_indoor | dT_1K | cumulative_25+15+8 | 0.582 | 85.0% | 0.478 | no |
| 94G_D1_indoor | dT_2K | single_25 | 0.539 | 91.0% | 0.511 | no |
| 94G_D1_indoor | dT_2K | single_15 | 0.521 | 86.0% | 0.495 | no |
| 94G_D1_indoor | dT_2K | single_8 | 0.505 | 93.0% | 0.462 | no |
| 94G_D1_indoor | dT_2K | cumulative_25+15+8 | 0.527 | 88.0% | 0.469 | no |
| 250G_D1_indoor | dT_0.5K | single_25 | 0.643 | 84.0% | 0.533 | no |
| 250G_D1_indoor | dT_0.5K | single_15 | 0.619 | 89.0% | 0.475 | no |
| 250G_D1_indoor | dT_0.5K | single_8 | 0.660 | 88.0% | 0.507 | no |
| 250G_D1_indoor | dT_0.5K | cumulative_25+15+8 | 0.668 | 89.0% | 0.501 | no |
| 250G_D1_indoor | dT_1K | single_25 | 0.575 | 90.0% | 0.533 | no |
| 250G_D1_indoor | dT_1K | single_15 | 0.554 | 89.0% | 0.472 | no |
| 250G_D1_indoor | dT_1K | single_8 | 0.617 | 83.0% | 0.527 | no |
| 250G_D1_indoor | dT_1K | cumulative_25+15+8 | 0.607 | 85.0% | 0.510 | no |
| 250G_D1_indoor | dT_2K | single_25 | 0.518 | 92.0% | 0.514 | no |
| 250G_D1_indoor | dT_2K | single_15 | 0.503 | 95.0% | 0.450 | no |
| 250G_D1_indoor | dT_2K | single_8 | 0.522 | 91.0% | 0.488 | no |
| 250G_D1_indoor | dT_2K | cumulative_25+15+8 | 0.522 | 89.0% | 0.481 | no |

## Scope and next evidence

No cumulative primary T0 result passes the fixed criterion. In particular, cumulative outdoor 94 GHz T0 masked AUROC is 0.855 (0.5 m) / 0.731 (1 m), so its strong object-versus-none ranking fails the matched-empty control. Do not present those cumulative T0 results as clean anomaly detection. The 1 m outdoor 94 GHz **single look at 8 m** is the one primary T0 stage that passes; full values are in the CSV/audit. T1 uses its own task-specific classifier and control scores; its registered passing decisions remain unchanged. Low T1 masked AUROC supports only the specified control and is not proof against every shortcut. The named configurations are reported individually; these exploratory simulation comparisons do not establish multiplicity-adjusted or real-world performance.

**POST HOC control interpretation, without changing any registered decision:** that single-look T0 stage has masked AUROC 0.204529. Reversing the masked score would give AUROC 0.795471, so a one-sided `<0.60` rule can pass a control that still contains strong reversed-score structure. Likewise the 0.5 K noise-sweep outdoor 94 GHz cumulative T1 masked AUROC is 0.386867 (reversed: 0.613133). These are descriptive arithmetic observations on saved scores, not new learners or a replacement gate. The passing **primary 1 K T1** controls are 0.416758–0.552608; none falls below 0.40. Preserve the registered statuses, and scrutinize two-sided control behavior in a separately preregistered future validation. Do not infer absence of all shortcuts from the word “pass.”

The forward model is NumPy passive radiometry; CUDA was used for CNN evaluation only after Study 6 succeeded. Assumptions include simplified facets, bodies and clothing, specified clear-sky/horizon/indoor temperatures, assumed material temperatures and fabric losses, and the same sampled skin reflectance at 94 and 250 GHz. This reuse avoids an unsupported frequency shift; it is not a measured frequency-independence claim. A measured-data validation must retain person/session/site holdouts, matched gun and benign-object conditions, and realistic encounter-level false-alert budgets.

No additional simulation, parameter tuning, test-set selection, or after-results threshold change was performed. Real measurements are the next evidence gap. Good synthetic ranking alone is insufficient: the fixed false-alarm, sensitivity and masked-control requirements all apply. The score verifier does not establish physical fidelity or practical readiness.
