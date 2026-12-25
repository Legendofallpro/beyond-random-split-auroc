# Prospective passive component control contract — 2026-10-21 IST

Companion to the component verification plan and transfer specification. This
does not introduce a new scientific performance gate or retroactively change
Study 7. No rendered images or learned controls have been produced here.

## Implemented metadata audit

`tools/passive_control_manifest.py:audit_rows` checks declared matched pairs
without reading pixels or fitting a model. One observation has exactly two
records, `object_present` and `matched_empty`, with unique sample IDs and a
common pair ID. Pair members must share:

- Fit/validation/test split and encounter, subject-group and session-group IDs.
- SHA-256 of serialized body, pose, garment, environment, sensor and
  preprocessing state, plus SHA-256 of the **realized noise**, not its seed.

Garment state must include coverage, layer/material/temperature assignments,
geometry and gaps applicable to the model, independently of the object class.
Materially changing that state when removing an object fails this matched
counterfactual contract. A separately specified study of physical garment
displacement would require its own counterfactual definition.

All looks of one encounter stay in one split. The same subject/session group
or exact realized-noise hash cannot cross splits. Sharing identical noise
within an object/empty pair is intentional. Keep group identities explicit;
synthetic body groups are not real human identities. Do not fabricate missing
identity information to make a dataset pass.

**Limit:** a declared matching hash can be false or incomplete. This audit
does not prove correct rendering, true identity, disjoint correlated noise,
object-family/site holdout, a passive transfer signal or absent label leakage.
Original Study 7 does not supply this new complete manifest; it has not been
claimed to pass it. Tests use tiny metadata fixtures, not simulated scenes.

## Checks required before a future rendering/classification pilot

| Control | Required construction / evidence |
| --- | --- |
| Whole matched-empty input | Preserve the sampled garment/body/environment/sensor and noise; remove only the specified object. Export full images and states for independent audit. |
| Background-only | Define a common physical region/operation without class-specific boundaries; evaluate the actual remaining information. |
| Masked counterfactual | Specify source pitch, output pitch, physical mask margin and blur order. Keep unmasked counterpart, whole-empty counterpart and mask itself. |
| Blur/normalization | Check PSF/padding/grid convergence independently. Record how substitution affects median centering, quantization and residual object energy outside the mask. |
| Frozen-model diagnostics | Report both ordinary and reversed masked-score ranking. Near/below chance is not proof that information cannot be learned. |
| Learnable controls | Fit a separate masked/empty/background learner with its own validation selection and disjoint test groups. Fix numerical decision rules in a fresh preregistration before results. |
| Nuisance independence | Export actual realization/group provenance; investigate correlations as well as exact duplicates. Keep all looks/repeats linked to their encounter and collection groups. |

Control thresholds, learner recipes, sample sizes and quantitative convergence
budgets are **not** selected from old Study 7 scores here. A future pilot must
freeze them explicitly. A metadata pass only advances metadata preparation;
it does not satisfy the image-based or physical checks above.
