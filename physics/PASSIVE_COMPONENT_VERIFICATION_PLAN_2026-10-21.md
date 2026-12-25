# Passive transfer component verification plan — 2026-10-21 IST

Written before the new component checks. User authorized starting the current
action plan. Scope: isolated reference transfer functions, numerical unit
checks, prospective control/intake definitions and targeted data search.
This is component verification, not a new classification study, a measured
validation or a corrected Study 7 experiment.

Original Study 7 source, tests, results, thresholds and decisions stay frozen.
Do not import its renderer/learners or run its smoke/simulation/training on the
laptop. No pod restart or paid resource. Local standard-library algebra and
unit checks of the new isolated modules are permitted.

## Reference contract

Implement `tools/passive_transfer_reference.py` separately, following
`DRAFT_PASSIVE_TRANSFER_CONTROL_CORRECTION_2026-10-21.md`:

1. Explicit power coefficients tau/rho/alpha, nonnegative with unit sum;
   distinguish absolute reflectance from conditional nontransmitted share.
2. Opaque surface emission/reflection and nonreflecting two-path transfer,
   including unequal incoming/outgoing transmissions.
3. Symmetric closed planar incoherent cavity reference. Preserve its limited
   geometry; report undefined internal brightness in the lossless isolated
   cavity while retaining the determinate external brightness. No denominator
   clamp.
4. Exact Planck-to-Rayleigh–Jeans-equivalent brightness conversion and inverse,
   so callers cannot silently conflate physical and brightness temperatures.
   Transfer functions consume consistent brightness temperatures; they do not
   select material/garment parameters or trace paths.

## Checks fixed before execution

Use only deterministic component fixtures. No scene generation, Monte Carlo
sampling, image rendering, optimization or classification metrics.

- Transparent/uncovered and opaque-cloth limits; black surface; isothermal
  identity and nonisothermal cold/warm reflector cases.
- Nonreflecting reference equality; unequal paths; specified warm-horizon
  regression (metal 295.75 K, covered skin-minus-metal 3.17625 K).
- Reflective cavity against an independently accumulated bounce series for
  moderate return gain, with a bounded analytic tail.
- Exterior coefficients nonnegative and summing to one; convex brightness
  bounds; near-singular finite case and explicitly singular internal case.
- Invalid/nonfinite coefficients, reflectance, brightness and frequency are
  rejected. No coercing booleans into physical measurements.
- Brightness conversion versus an independent high-precision calculation at
  94/250 GHz and representative temperatures; zero-temperature limit and
  round trip. Conversion results do not predict a dataset-level metric shift.

Ordinary brightness comparisons: absolute tolerance **1e-9 K**. Weight sums:
absolute tolerance **1e-10**. Input coefficient unit-sum allowance: **1e-12**
for floating-point representation only, with exact pure-limit consistency.
Do not relax these tolerances after a failure; record and repair the cause.

## Prospective control/intake deliverables

Specify matched body/pose/garment/environment/sensor/noise state, whole-empty
and background controls, explicit physical mask pitches, nuisance support and
encounter grouping. Produce a metadata audit for declared matched states and
split reuse where feasible. Metadata equality cannot certify actual rendering
or calibrated measurements. Numerical two-sided/learnable-control decision
bars belong to a later fresh preregistration, not to this reference module.

Prepare a precise passive-calibration request for the user to send. Search
results must distinguish accessible numerical measurements, display images,
papers and unverified links. No author contact is performed.

## Evidence to retain

Save commands, check outcomes, new source/test hashes, original source/input
hash checks, limitations and next unresolved dependencies. Update the research
record with findings and scientific rationale. A component pass permits work
on the next component; it does not authorize full training, a paid run or a
physical-feasibility conclusion.
