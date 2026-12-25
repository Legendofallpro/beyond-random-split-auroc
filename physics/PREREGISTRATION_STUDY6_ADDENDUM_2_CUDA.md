# Study 6 addendum 2: verified CUDA backend (2026-10-20, pre-results)

**What has been seen:** unit-test outputs, the 12 fixed numerical gate scenes,
and the mini Study 4 numerical slice only. No full Study 6 simulation or
classification result exists. This addendum is committed before starting it.

## Backend and environment

Run every Study 6 lever and evaluation with `--backend cuda`, using the compiled
CUDA kernels (`cuda:cuda`, cache stamp `cuda_exact`). Never mix these caches
with the Mac's `exact` caches. The Mac CPU harness alone does not authorize a run.

User-created migration pod: `y6y7sguspyvboi` (`cwd-study6-migration`), one RTX
4090. Image: `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`. Python 3.12.3,
NumPy 2.3.3, PyTorch 2.8.0+cu128, CUDA toolkit 12.8.93, NVIDIA driver 595.91.07.
Source snapshot: `7748f488358aac9d683b47f2d2118a90ff880cb7`, restored in the
separate directory `/workspace/cwd_study6_7748f48`; migrated files are preserved.

## Gates actually passed on NVIDIA

The full suite ran 384 tests in 55.737 seconds: no failures, 13 platform skips.
Then `physics_cuda_gate.py verify --backend cuda` returned `gate_pass=true`,
`backend_tested="cuda:cuda"`, and `authorizes_study_use=true`.

Maximum relative L2 errors across the fixed scenes:

| Operation | Against saved Mac Metal | Against float64 CPU |
|---|---:|---:|
| Forward | 8.17448495e-7 | 2.56534568e-5 |
| Backprojection | 3.18806774e-6 | 2.68067093e-5 |
| Ground bounce | 8.25989332e-7 | 6.97602081e-5 |

All are below the unchanged 1e-4 limit. The mini Study 4 slice has relative L2
error 2.22207544e-6 for diagnostics and 3.68721004e-7 for medians; the maximum
absolute difference in stored float16 log images is 0.00048828125, below 0.002.

Evidence: `results/physics/cuda_gate/pod_gate_report.json` and
`results/logs/study6_runpod_preflight_2026-10-20.log`, copied back before this commit.

## Comparison with Study 4

Study 4's saved `partB.json` baselines were generated with precise Metal;
Study 6 will use the verified CUDA backend. This is therefore a cross-backend
comparison, qualified by the numerical gate above. The image/field agreement
does not itself prove identical CNN optimization or AUROC. Keep the existing
effect interpretation floors (0.03 AUROC and 5 percentage points false alarms)
and independently verify the eventual scores and reported baseline differences.

Reuse the saved Study 4 noise reference at 15 and 8 m with provenance, as in
the implemented driver. Intermediate path ranges use the existing seeded
reference recipe. No change to draws, seeds, learners, thresholds, mean-logit
fusion, decision rules, run order, or addendum 1's conditional combo rule.
Study 7 is outside this run and stays on the Mac.
