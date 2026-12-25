# Addendum: corrected compact-radar rerun (written 2026-10-19, before running)

**Reason:** `physics/CORRECTION_2026-10-18_mimo_aperture.md`. A2 (IWR6843-class) and A3 (12Tx/16Rx cascade) were simulated as monostatic arrays at λ/2 spacing over the chip's *virtual* array length. That is 2× the true monostatic-equivalent aperture.

**Change (only this):** new configurations **A2c** and **A3c**, identical to A2 and A3 in everything except element spacing:
- **spacing:** λ/4 (the monostatic equivalent of a λ/2 virtual array);
- **element counts:** unchanged (8 × 2 and 86 × 7);
- **ranges:** unchanged (0.5, 1, 2, 3 m);
- **unchanged as well:** frequency, bandwidth, link budget, scene draws, train/test sizes, CNN/LR evaluation and decision bands.
- **Seeds:** the same run indices as the original A2/A3 runs, so object, pose and noise draws match. Differences reflect the aperture alone.

**Outputs, kept separate from the originals:**
- simulations: `cache/physics_corrected/`;
- evaluation: `results/physics/corrected_separability/`.
- Original files are not touched.

**Prediction (stated in advance):** every task's AUROC is ≤ the original A2/A3 value, within simulation noise, and no verdict improves. If any corrected AUROC exceeds the original by more than 0.03, that is reported as unexpected and investigated, not explained away.
