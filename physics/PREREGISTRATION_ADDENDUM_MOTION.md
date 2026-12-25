# Addendum 1: person rotation as aperture (written before running, 2026-10-17)

**Why.** Q2 showed that limited angular coverage is the main physical barrier. A person turning about the vertical axis provides angular diversity ("motion as aperture", ISAR). Prior art exists:
- ISAR of a naturally walking person (2014);
- 24 GHz sparse MIMO with Kinect motion data (arXiv:1908.06619);
- depth-camera motion compensation in walk-through scanners (2024/25);
- NEC walk-through motion-blur suppression.
This addendum quantifies the effect for our configurations; it is not a novelty claim.

**Model.** Scene and classes are identical to the main study. The body and object rotate rigidly about the torso axis through angles evenly spanning ±Δ, with N = 31 looks. Three processing variants:
- **incoherent:** average image magnitude over looks (no motion knowledge needed);
- **coherent_known:** back-projection over all looks in the body frame, with rotation known exactly (an upper bound; real bodies are non-rigid);
- **coherent_jitter:** as coherent_known, but each look has an unknown range offset ~N(0, σ) with σ = 1 mm (residual tracking error).

**Runs.**
- A2@1m, Δ ∈ {5°, 15°}.
- C1_78G_D1@15m, Δ ∈ {5°, 15°}.
- Same sample sizes (300/100 per class), learners, leakage control and decision rules as the main study.

**Interpretation rule.** Motion is "physically decisive" for a configuration if coherent_jitter moves task (b) from "not_supported"/"uncertain" to ≥ 0.90. coherent_known alone is never sufficient evidence, because it assumes perfect rigid-motion knowledge.

## Amendment (before any motion run)
- **Look spacing.** N = 31 looks over ±15° (1° steps) violates coherent angular sampling. The requirement is ≤ λ/(2W) ≈ 0.37° for a W = 0.30 m scene at 78 GHz; coarser steps put grating lobes inside the scene. Looks are now spaced at 0.35°: 29 looks for ±5° and 87 for ±15°.
- **Compute.** C1_78G_D1@15m runs at ±5° only. ±15° there needs 87 × 144 virtual elements per sample (≈5 h). A2@1m runs at both ±5° and ±15°.
