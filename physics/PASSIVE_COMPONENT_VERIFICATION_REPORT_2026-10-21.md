# Passive component implementation and verification — 2026-10-21 IST

**First component stage completed; corrected full-scene performance unknown.**
The scope/tolerances were committed in `4d07222` before implementation and
checks. Original Study 7 source, tests, results and decisions are unchanged.
No scene rendering, simulation, training, paid resources or outreach occurred.

## Implemented

- `tools/passive_transfer_reference.py`: validated power-layer coefficients,
  explicit conditional-reflection mapping, opaque surface transfer,
  nonreflecting incoming/outgoing paths and a symmetric closed planar cavity
  reference. Singular internal state is reported explicitly; no denominator
  clamp. Exact Planck/RJ-equivalent brightness conversions keep units explicit.
- `tools/passive_control_manifest.py`: strict metadata checks for pair
  membership, matching body/pose/garment/environment/sensor/preprocessing/
  realized-noise declarations, unique sample IDs and cross-split encounter,
  subject-group, session-group and exact-noise reuse.
- New tests: 22 scalar transfer/unit checks and 11 metadata checks. These use
  deterministic algebra/metadata fixtures, not synthetic scenes or classifiers.

Transfer functions do not choose physical parameters, determine garment
intersections or implement a three-dimensional garment/body scene. The new
module is deliberately separate from the frozen historical renderer.
The metadata auditor checks declarations, not whether hashes correctly
describe physical identities, pixels or full nuisance independence.

## Verification

Command:

```
.venv/bin/python -m unittest discover -s tests -p 'test_passive_*' -v
```

**33 tests, zero failures/errors.** Ordinary brightness tolerance 1e-9 K and
weight-sum tolerance 1e-10 were preserved. Independent expectations include
exact rational arithmetic, high-precision Decimal Planck values, known
physical limits and an accumulated cavity-bounce series with bounded tail.
The full historical suite was not run because it contains Study 7 smoke
rendering/training; only the scoped new checks ran locally.

Evidence: `results/passive_components/verification_2026-10-21.json` and
`test_output_2026-10-21.txt`. JSON records source/test hashes, unit examples
and checks of **122 unchanged original Study 6/7 input/source files**.
Historical independent score audit remains the earlier 9,789-field check;
it was not relabeled as a new physical-model audit.

## Independent review and correction during implementation

The initial 20 transfer tests passed, but independent review found an
ill-conditioned near-perfect-reflection case they did not cover: subtracting
`1−R*rho` amplified accepted coefficient representation residuals and could
produce enormous nonphysical internal brightness. Even ordinary floating-point
complements could disturb an isothermal internal state.

The repair uses the energy-identity escape form
`(1−R)+R*(tau+alpha)` and normalized internal source weights. It treats the
allowed coefficient-sum residual as representation error, not extra physical
loss; stored coefficients are not silently clamped. The explicit pure-layer
checks and undefined isolated-cavity state remain. For exactly unit-summed
coefficients this is the same analytic cavity solution. Added regressions
check internal/external brightness and weights near the singular boundary.
The reviewer reran all 33 checks and found no further blocking issue within
this scope. No numerical tolerance was relaxed.

## Measurement search: concrete progress and boundary

Luna's targeted report is `research/PASSIVE_CALIBRATION_SEARCH_2026-10-21.md`.
Parent review independently checked:

- Gatesman et al. (2006), Table III: 94 GHz direct attenuation of thin cotton
  shirt **0.2/0.1 dB** and denim **0.7/0.7 dB**, two sample orientations.
  The author-uploaded primary text and institutional bibliography were readable;
  the parent's CiteSeerX fetch returned 403. A small factual transcription and
  own power-transmission conversion are in
  `results/data_search/cloth94_gatesman2006_review.json`.
- FA-UNet/PTI2000: primary paper describes 8-bit W-band images and data on
  request; it does not establish a public calibrated brightness archive.
- SAIR-U: full primary paper mirror names an image supplement; publisher
  article/supplement access remains blocked in the checked route. Archive
  contents, size and calibration were not established.
- UMass Lowell currently lists coauthor Thomas Goyette and his lab address.
  The old paper's Gatesman/Giles addresses were not assumed current.

The cotton/denim points constrain direct forward loss for those thin samples
near normal incidence. They do **not** determine absorption, reflected power,
thermal emission, draped multilayer paths or population distributions. They
have not changed any original Study 7 parameter or been used in a new run.
No complete calibrated matched 94 GHz person/garment package was established.

## Ready deliverables and next dependency

- Prospective control contract:
  `physics/PASSIVE_COMPONENT_CONTROL_CONTRACT_2026-10-21.md`.
- Ready-to-edit user-sent requests, including verified current UMass contact:
  `engineering_gate/PASSIVE_CALIBRATION_REQUEST_2026-10-21_UNSENT.md`.
- Incomplete, explicitly nonexecutable pilot draft:
  `physics/DRAFT_PASSIVE_PILOT_PREREGISTRATION_2026-10-21.md`.

Next work is a justified garment/path scene construction and its image-level
controls, with coefficient/calibration/instrument evidence. The draft lists
the decisions still needed. Scalar unit and metadata passes alone do not
permit a corrected feasibility claim or a full classification run. Keep
the retained pod stopped and all historical results intact.
