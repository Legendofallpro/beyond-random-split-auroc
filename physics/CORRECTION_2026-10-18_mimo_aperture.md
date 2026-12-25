# Correction: compact-radar apertures were modelled about 2× too large (2026-10-18)

**Found by:** the Gao 77 GHz data audit (`results/gao_audit/AUDIT.md`, §6). Confirmed by the orchestrator from the code (`tools/physics_configs.py`, `tools/physics_model.py`).

**Affects:**
- study 1 (`physics/REPORT.md`) configurations **A2** (IWR6843-class) and **A3** (12Tx/16Rx cascade);
- the A3 row of the resolution table.

**Does not affect:** A1, B1, C1 or study 2. See below.

## The error
- **How the simulator models arrays:** every element is a co-located transmitter and receiver (monostatic). For an element at x, the round-trip phase is 2k·x·sinθ.
- **What A2 and A3 assumed:** an array the size of the chip's **virtual array**, at λ/2 spacing:
  - A3: 86 × 7 elements, about 16.5 cm;
  - A2: 8 × 2 elements.
- **Why that is wrong:** a TDM-MIMO virtual element for a Tx at x_t and an Rx at x_r has phase k·(x_t + x_r)·sinθ. TI's virtual-array spacing of λ/2 is therefore a *one-way* λ/2 array.
  - Its monostatic equivalent sits at the midpoints (x_t + x_r)/2: spacing λ/4, aperture **half** the virtual length (about 8.3 cm for the cascade).
- **Consequence:** the simulated A2 and A3 had about **2× finer angular resolution** than the real boards.
  - Real cascade: λ/D ≈ 1.35°, the README value. It is reproduced on the real Gao data: measured −3 dB main lobe, median 1.7°.
  - Simulated: λ/(2D) ≈ 0.67°.
  - The A3 resolution table entry "0.6 × 7 cm – 3.5 × 43 cm" should read about **1.2 × 14 cm – 7 × 86 cm**.

## Effect on conclusions
- **A2 and A3 results were optimistic.** The real devices resolve less than simulated.
  - Study 1's verdicts for them ("not supported"; cascade "uncertain at 0.5 m (0.70), not supported beyond 1 m") **stand or become more negative**.
  - The statement "the current System A specification is not physically achievable with compact radar" is **strengthened**.
  - The A3 AUROC at 0.5 m (0.70) should be read as an upper bound.
- **A1** (BGT60, 3 × 1 elements) has the same modelling convention. With a 3-element array, the conclusion (no imaging) is unaffected.
- **B1** (walk-through panel), **C1** (standoff) and **study 2 H1** (handheld) were specified directly as **effective (monostatic-equivalent) apertures**: 0.4 m, 0.5–2 m and 0.10 m. Their results are unchanged.
  - Interpretation note: for the usual full-aperture multistatic panel layouts (Tx and Rx lines along the panel edges), the effective aperture is comparable to the physical panel size.
  - A TI-style clustered virtual array would need about **2×** the physical size to reach the same effective aperture.
  - "0.4 m panel" in the reports means a 0.4 m *effective* aperture.

## Corrected rerun (done 2026-10-19; plan `physics/PREREGISTRATION_ADDENDUM_CORRECTION.md`, commit c8084b4)
**Setup**
- A2c and A3c: λ/4 spacing; same seeds, scenes and evaluation as A2 and A3.
- Outputs: `results/physics/corrected_separability/`. Log: `results/logs/physics_correction_rerun.log`.
- The original files are untouched.

| Config | Range | Anomaly AUROC original → corrected | Weapon vs benign original → corrected | Verdict change |
|---|---|---|---|---|
| A2 | 0.5 m | 0.667 → 0.623 | 0.629 → 0.587 | none (not supported) |
| A2 | 1 m | 0.599 → 0.554 | 0.630 → 0.589 | none |
| A2 | 2 m | 0.574 → 0.557 | 0.616 → 0.607 | none |
| A2 | 3 m | 0.594 → 0.573 | 0.538 → **0.570 (+0.032, flagged)** | none |
| A3 | 0.5 m | 0.787 → 0.792 | **0.702 → 0.675** | weapon task: **uncertain → not supported** |
| A3 | 1 m | 0.723 → 0.700 | 0.661 → 0.650 | none |
| A3 | 2 m | 0.590 → 0.568 | 0.629 → 0.649 | none |
| A3 | 3 m | 0.572 → 0.593 | 0.533 → 0.562 | none |

**Against the prediction:**
- **No verdict improved.** The one change is a downgrade: the cascade at 0.5 m on weapon vs benign falls from uncertain to not supported.
- **Scores:** 11 of 16 fell, by up to 0.045.
- **Rises:** all five are at 2–3 m, where both values sit at 0.53–0.65, near chance.
- **One flagged rise:** A2 at 3 m on weapon vs benign rose by 0.032, just over the preregistered 0.03 flag. With 100 test draws per class, the AUROC sampling SE is about 0.03–0.04, so this is consistent with noise between two near-chance values. It is reported, not explained away.

**Updated statement for study 1:**
- **IWR6843-class** (corrected): AUROC 0.55–0.62, not supported at every range.
- **17 cm cascade** (corrected, 8.3 cm monostatic equivalent): anomaly 0.70–0.79 within 1 m (uncertain); **weapon vs benign not supported at any range (0.56–0.68).**
