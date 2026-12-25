# Study 4, addendum 2: gate G0b outcome, its diagnosis, and a 3-seed CNN (2026-10-19, before any study-4 classification result)

## G0b result: strictly failed
`results/physics/study4/gate0b.json`. Study 3's B1-ref was re-simulated with the precise Metal kernel and evaluated with study 3's code (CNN seed 2026), then compared with the stored `B1-ref.json`:

| Quantity | Metal | Stored | Difference | Limit | Result |
|---|---|---|---|---|---|
| T1 AUROC | 0.8835 | 0.8919 | −0.008 | 0.02 | pass |
| Mean benign false alarm | 41.7% | 36.5% | **+5.2 pp** | 5 pp | **fail** |

## Diagnostic (post hoc, `tools/physics_study4_gate0b_diag.py` → `results/physics/study4/gate0b_diagnostic.json`)
**Images:** Metal vs stored study-2 images, same seeds and order. Relative L2 difference: median 1.3e-4, 99th percentile 4.9e-4, max 6.1e-4.

**Evaluation repeated with CNN seeds 2026 (preregistered), 2027, 2028 on both image sets:**

| CNN seed | Stored AUROC | Metal AUROC | Stored mean FA | Metal mean FA | Paired FA difference |
|---|---|---|---|---|---|
| 2026 | 0.892 | 0.883 | 36.5% | 41.7% | +5.2 pp |
| 2027 | 0.880 | 0.875 | 45.3% | 45.7% | +0.3 pp |
| 2028 | 0.873 | 0.877 | 45.7% | 41.7% | −4.0 pp |
| Mean | 0.881 | 0.878 | 42.5% | 43.0% | **+0.5 pp** |

**Reading:**
- On **identical stored images**, the CNN seed alone moves mean benign false alarms by 9 pp (36.5–45.7%) and AUROC by 0.02.
- The backend effect, averaged over seeds, is +0.5 pp and −0.003 AUROC.
- G0b's 5 pp tolerance is smaller than the learner's own seed noise, so the gate could not discriminate. Its failure reflects CNN seed variation, not the backend.

**Decision:**
- The precise Metal kernel is accepted for study 4.
- The preregistered fallback (stock backend) is not used: it is numerically *less* accurate (G0a), and its G0b outcome would be subject to the same seed noise.
- This decision was taken after seeing G0b and the diagnostic, both of which are numerical and backend checks. No study-4 result had been seen.

## Change to study 4's learner: L2 is a 3-seed ensemble
- The diagnostic shows that one CNN seed can shift false-alarm rates by about 9 pp, which is the size of effects study 4 must resolve.
- **New rule:** L2 = the mean of three CNNs, seeds 2026, 2027 and 2028:
  - Part B: mean of logits (`fit_cnn_logit`);
  - Part A: mean of probabilities (`fit_cnn`).
- L1 is unchanged; learner selection by validation AUROC is unchanged.
- This replaces the single-seed L2 of the prereg for both parts. It is fixed now, before any study-4 evaluation.
- **Cost:** three CNN fits per (aperture, range, task), about 3 h of CPU evaluation for Part B instead of about 1 h.

## Consequence for study 3 (reported in its write-up, not a change to study 3)
- Study 3's preregistered numbers are single-seed (2026). The B1-ref value (36.5%) sits at the lucky end of a 36.5–45.7% seed range.
- Study 3's comparisons are reported as preregistered. The write-up adds a clearly labelled post-hoc seed-sensitivity table (seeds 2027 and 2028 on the same cached images), so differences between configurations can be judged against seed noise.
