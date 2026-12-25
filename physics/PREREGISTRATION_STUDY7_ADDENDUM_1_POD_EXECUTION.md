# Study 7 addendum 1: pod execution and resource scheduling (2026-10-20)

Written before any full Study 7 simulation or classification results. The user
authorized running Study 7 on the existing Study 6 pod if concurrent execution
is a good use of its resources. No extra pod is provisioned.

## Unchanged scientific protocol

Use the corrected Study 7 model, all eight configurations, 300 training draws
(240 fit, 60 validation) and 100 test draws per class, the existing seeds,
noise sweep, learners, three-seed ensemble, mean-logit fusion, controls and
decision rules. Keep the corrected skin reflectance at both bands. No
physical parameter, threshold, learner or sample count is changed.

The implementation at source commit `7748f48` is already on migration pod
`y6y7sguspyvboi`, in `/workspace/cwd_study6_7748f48`. This changes execution
location from the Mac to Linux: Python 3.12.3, NumPy 2.3.3, PyTorch 2.8.0+cu128.
The full suite already passed there (384 tests, 13 skips, no failures), including
Study 7's tests. CPU-only Study 7 tests will additionally check the resource-
constrained execution path before a separate G2 simulation smoke.

## Resource and scheduling gates

1. Run Study 7 tests and a separate G2 smoke with GPUs hidden, native compute
   threads limited to one, affinity limited to two CPUs, low CPU priority and
   idle I/O priority. The smoke uses two training and two test draws per class
   across all eight configurations; check shapes and finite values, runtime
   and peak RSS only. Do not compute or inspect classification metrics.
2. Start the full CPU simulation concurrently only if the smoke passes, peak
   RSS is below 6 GiB and the projected full simulation is at most three hours.
   The smoke has a larger fraction of matched-empty test draws than the full
   simulation, making its simple per-draw projection conservative in that respect.
3. Use the same CPU/priority restrictions for full simulation. Use separate
   `cache/physics_study7`, `results/physics/study7` and Study 7 logs. Do not use
   the GPU for Study 7 while Study 6 is running or evaluating.
4. Queue Study 7's GPU evaluation only after both its simulation and the entire
   Study 6 run-and-evaluate chain have exited successfully. Allow four CPU
   threads/CPUs for that evaluation, with CUDA visible. If either prerequisite
   fails, do not start evaluation; preserve the logs and checkpoints.

GPU evaluation uses the existing `fit_cnn_fast` CUDA selection. This is not the
active physical-optics CUDA backend: the passive forward model remains NumPy.
There is no claim of bit-identical CNN training between Apple MPS and NVIDIA
CUDA. Retain the existing effect interpretation floors of 0.03 AUROC and five
percentage points false alarms, and independently verify final scores.

## Evidence and provenance

Save the CPU test log, smoke timing/RSS report, execution environment and
process identifiers. Commit this addendum before the smoke and full run.
Record smoke results and the scheduling decision before starting the full run.
Only code and simulation references are used; no licensed data or credentials
are uploaded. Results will be copied back for independent verification.
