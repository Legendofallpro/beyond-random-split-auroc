# Study 6: active radar design levers — completed 2026-10-20

Registered rescuing stages: **none**. None of the tested active designs passes the registered long-gun-identification gate. This is a result for the specified simulated measurements, representations, learners and decisions; it does not prove universal radar impossibility. The registered stop rule applies to this active imaging identification line. The protocol's long-object/anomaly-plus-camera fallback remains a design proposal; this study does not validate an anomaly detector either.

Both studies completed on RTX 4090 pod `y6y7sguspyvboi`; Study 7 simulation/training ran only on the pod. The pod is **confirmed stopped**, with its workspace retained. The complete backup is `results/runpod_backups/20261020T151333Z_complete`. The archive and every member passed SHA-256 transfer verification, including all 102 score NPZ files, audit metadata, CUDA gate evidence, logs, source files and preregistrations. Large raw simulation caches remain on the retained pod workspace.

The independent score-only audit passed **9,789 fields across 188 stages**. It recomputed thresholds, validation learner selection, mean-logit fusion, class/mode false alarms, masked controls, combo/rescue decisions and baseline differences. It does **not** independently validate training, physical assumptions, image construction or bootstrap confidence intervals. CIs below are the original pipeline's reported intervals.

The fixed simulation criterion requires T1 AUROC ≥0.90, test sensitivity ≥0.85, every benign class FA ≤20%, and masked AUROC <0.60, all at the validation 90%-sensitivity threshold. This criterion is a desk-study gate, not an operational screening standard. All classes have 300 training draws (240 fit / 60 validation) and 100 test draws; these are synthetic draws, not real participants.

Complete numeric results for every audited stage, including T0, class false alarms and pairwise diagnostics, are in `results/physics/study67_verified_metrics.csv`; mode breakdowns and other recomputed results are in `results/physics/studyboth_independent_audit.json`. Original results remain under `results/physics/study6/` and `study7/`.

## T1 fused results

| Lever | Range | AUROC | Reported 95% CI | Sensitivity | Worst FA | Masked AUC | ΔAUC | Δworst FA | Pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| angle | 15 m | 0.483 | 0.435–0.530 | 92.0% | 98.0% | 0.482 | -0.053 | +5.0 pp | no |
| angle | 8 m | 0.591 | 0.547–0.636 | 90.5% | 92.0% | 0.546 | -0.003 | +1.0 pp | no |
| path | 15 → 8 m | 0.566 | 0.517–0.609 | 90.0% | 94.0% | 0.526 | -0.028 | +3.0 pp | no |
| depth | 15 m | 0.573 | 0.523–0.618 | 74.0% | 87.0% | 0.533 | +0.037 | -6.0 pp | no |
| depth | 8 m | 0.655 | 0.610–0.700 | 90.0% | 86.0% | 0.554 | +0.061 | -5.0 pp | no |
| combo | 15 m | 0.594 | 0.549–0.641 | 83.0% | 85.0% | 0.545 | +0.058 | -8.0 pp | no |
| combo | 8 m | 0.675 | 0.632–0.717 | 93.0% | 85.0% | 0.578 | +0.080 | -6.0 pp | no |

Differences use the Study 4 2 m active baseline at the same range. The path row uses the 8 m single-look baseline here; all three registered path comparisons are retained in `study6.json` and the independent audit. Differences below 0.03 AUROC or 5 percentage points FA are not interpreted. Tables round values; original full-precision interpretation flags remain in the saved results.

## Every benign-class false alarm at the fixed threshold

| Lever | Range | none | umbrella | crutch | tripod | laptop | water_bottle |
| --- | --- | --- | --- | --- | --- | --- | --- |
| angle | 15 m | 95.0% | 92.0% | 98.0% | 93.0% | 92.0% | 89.0% |
| angle | 8 m | 70.0% | 81.0% | 92.0% | 89.0% | 80.0% | 83.0% |
| path | 15 → 8 m | 77.0% | 85.0% | 90.0% | 86.0% | 94.0% | 84.0% |
| depth | 15 m | 56.0% | 72.0% | 80.0% | 79.0% | 87.0% | 69.0% |
| depth | 8 m | 64.0% | 72.0% | 85.0% | 83.0% | 83.0% | 86.0% |
| combo | 15 m | 60.0% | 70.0% | 81.0% | 79.0% | 85.0% | 70.0% |
| combo | 8 m | 62.0% | 71.0% | 82.0% | 83.0% | 85.0% | 82.0% |

## Secondary T0: any carried object versus none

| Lever | Range | AUROC | Sensitivity | None FA | Masked AUC |
| --- | --- | --- | --- | --- | --- |
| angle | 15 m | 0.708 | 90.9% | 75.0% | 0.595 |
| angle | 8 m | 0.720 | 90.9% | 78.0% | 0.600 |
| path | 15 → 8 m | 0.845 | 90.6% | 51.0% | 0.699 |
| depth | 15 m | 0.803 | 91.9% | 62.0% | 0.750 |
| depth | 8 m | 0.850 | 89.1% | 43.0% | 0.733 |
| combo | 15 m | 0.834 | 93.1% | 61.0% | 0.737 |
| combo | 8 m | 0.865 | 90.4% | 47.0% | 0.721 |

## Protocol and limits

Secondary T0 does not pass the fixed criterion. Its path/depth/combo masked AUROCs are 0.699–0.750, exceeding the control limit; even an apparently improved object-versus-none AUROC cannot be treated as clean anomaly evidence. These secondary control failures do not change the separately computed T1 results or the preregistered decisions.

The combo condition was met by depth at 8 m: ΔAUROC +0.0607083333 exceeded +0.05, so combo was run as preregistered. This trigger did not itself pass the detectability criterion. Angle, path, depth and combo each completed all 32 blocks. Source commit was `7748f488358aac9d683b47f2d2118a90ff880cb7`; the NVIDIA numerical gate authorized `cuda:cuda` / `cuda_exact` under addendum 2. Baseline comparisons are against saved precise-Metal Study 4 results; backend numerical agreement does not prove identical CNN optimization.

The model uses idealized physical optics, simplified bodies/objects/clothing, unobstructed synchronized arrays, and perfect path tracking. Path pools looks; it does not learn gait or micro-Doppler. A low masked AUC supports the specified matched-empty control, not every possible leakage test. No thresholds or learners were changed after results.
