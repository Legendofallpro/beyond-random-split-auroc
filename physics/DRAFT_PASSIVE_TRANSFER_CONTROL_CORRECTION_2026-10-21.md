# Draft passive transfer and control correction specification

**2026-10-21 IST — prospective component specification, not preregistration.**
Supports the current school-approach idea; original Study 7 remains unchanged.
No corrected images, classifiers, thresholds or performance estimates are
produced by this document. A fresh scientific run needs a separate frozen
plan. Parent and physics-review agent independently checked the equations
below; this review is algebra, not simulation or measurement.

## 1. Problem and acceptance boundary

Original `tools/physics_study7.py:157–164` and preregistration §3.1 treat a
covered reflector's incoming brightness as exterior environmental brightness,
then transfer its outgoing radiation through cloth. A correction must specify
**both actual paths** and garment emission/reflection. A cold sky seen through
cloth is not generally the unattenuated sky seen directly by the object.

The component goal is internally consistent transfer with explicit limits
and documented physical inputs. Passing analytic checks would establish
implementation consistency with those limits, not validate a draped coat,
the object models, field detection or a new AUROC.

## 2. Coefficient and geometry contract

Use **power** coefficients at stated frequency, angle and polarization:
transmission `tau`, reflection `rho`, absorption `alpha`, all nonnegative and
`tau + rho + alpha = 1` for the passive no-unmodeled-scattering limit. Emission
uses absorptivity for the applicable thermal-equilibrium mode. If scattering
is material, model its angular redistribution; lost transmitted power cannot
all silently become thermal emission.

The original `(1−tau)[(1−r)F+rE]` corresponds to
`rho=(1−tau)r`, `alpha=(1−tau)(1−r)`. Thus `r=.01` is a **conditional share
of nontransmitted power**, not necessarily an absolute .01 reflectance.
This is a possible energy-conserving parameterization. Clarify its physical
meaning before changing it; replacing it with fixed rho requires new alpha.

Represent incoming and outgoing layer intersections separately. Record gaps,
coverage, layer order, path angles, body/environment occlusion and whether a
ray returns to cloth/body/object. The incoming and outgoing transmissions
need not be equal. Object presence must not silently create a localized
extra garment absent in the corresponding empty scene.

Use consistent spectral brightness units. The analytic temperatures below
assume the Rayleigh–Jeans approximation; physical temperature is not generally
interchangeable with brightness temperature. Any implementation must state its
convention and assess approximation error at both bands before use.

## 3. Independent analytic reference limits

### A. Nonreflecting enclosing cloth, two paths

For opaque surface reflectance R, physical temperature P, exterior brightness
E, isothermal cloth temperature F, incoming transmission a and outgoing b:

```
E_in  = a E + (1−a) F
T_out = b [(1−R) P + R E_in] + (1−b) F
```

Assumptions: both relevant rays cross cloth, cloth is nonreflecting and
nonscattering, no cavity return, and the remaining object emission/reflection
is represented by the scalar mode. This is not a general three-dimensional
scene solution. Independent existing arithmetic is retained in
`results/physics/study67_parent_review_math_2026-10-21.json`.

Only the exterior reflection term has the factor `a*b`. It is incorrect to
square every term or every stored scene transmission. For a=b=tau:

```
T_out = tau(1−R)P + tau^2 R E + (1−tau)(1+tau R)F
```

### B. Reflecting planar cloth/object cavity

This independent reference uses a **closed incoherent ray family** between
parallel, sufficiently extended reflecting surfaces, or an explicitly defined
equivalent two-stream coupling. Symmetric cloth coefficients apply on both
sides for the selected angle/polarization. Reciprocity alone does not make
coefficients angle-independent. No coherent interference, openings, finite
edge escape, diffuse angular mixing or neighboring body paths are included.

Let J be object-leaving brightness toward the inner cloth, and E exterior
brightness incident on the relevant outer cloth mode:

```
I_object,in = tau E + alpha F + rho J
J = (1−R)P + R I_object,in
J = [(1−R)P + R tau E + R alpha F] / (1−R rho)
I_out = tau J + alpha F + rho E
```

The denominator sums repeated incoherent cavity reflections. When `R*rho<1`,
the exterior coefficients of P, E and F respectively are:

```
w_P = tau(1−R)/(1−R rho)
w_E = rho + tau^2 R/(1−R rho)
w_F = alpha + tau R alpha/(1−R rho)
```

For admissible passive coefficients these weights are nonnegative and sum to
one. They provide an independent energy/convexity check. With rho=0 this
recovers reference A with a=b=tau.

For the singular lossless isolated cavity `R=rho=1`, `tau=alpha=0`, internal J
has no unique steady value from these boundary conditions. Exterior brightness
is still E. Do not hide this distinction by clamping the denominator. A more
general angular/path solver must reduce to this reference only where its
geometry assumptions hold.

Transfer-law background: [NRAO](https://www.cv.nrao.edu/~sransom/web/Ch2.html).
The two-path/cavity applications are independent derivations here, not a
claim that the source solves this project's garment geometry.

## 4. Component checks before rendering or learning

These are proposed checks, not new classification gates or executed tests.
Freeze numerical tolerances with a reference implementation before observing
fresh classification results; document the independent calculation used.

| Check | Required reference behavior |
| --- | --- |
| No layer / tau=1, rho=alpha=0 | `(1−R)P+R E`. |
| Nonreflecting cloth | Reference A, including unequal incoming/outgoing paths where specified. |
| Opaque layer / tau=0 | Exterior `alpha F+rho E`, independent of hidden object. |
| Black object / R=0 | `tau P+alpha F+rho E`. |
| Isothermal P=F=E=T | Exterior T for all admissible coefficients; not sufficient alone to test missing incident transfer. |
| Nonisothermal perfect reflector | Cold and warm E, partial transmission, correct incident cloth emission. |
| Reflective cavity | Closed-form J/output and nonnegative weights summing to one; distinguish the singular internal state. |
| Path change / gap / coverage | Recover uncovered or covered limit from declared geometry, without changing unrelated clothing state. |
| Units/materials | Power versus amplitude/dB conventions explicit; opacity needs thickness/absorption evidence, not only low Fresnel reflection. |
| Numerical construction | Constant-field preservation; independent PSF/padding/grid/crop convergence; no object-specific display normalization. |

## 5. Matched controls and independence contract

Freeze body, garment, pose, environment, sensor and nuisance states **before**
placing an object. Include genuinely identical garment choices in benign,
weapon and empty scenes. Matched-empty removal preserves garment geometry and
thermal state unless an explicitly modeled physical displacement is under
study. Record real garment displacement as a mechanism to measure, not an
accidental label encoding.

Retain whole matched-empty inputs and background-only inputs in addition to
object-footprint substitutions. Define masking before/after blur separately;
specify source/output pixel pitches and physical margins. Diagnose residual
PSF wings, normalization effects, quantization and label-dependent boundaries.
Ground-truth masks are diagnostics, not available operational inputs.

Prospective controls should distinguish:

- a frozen classifier's response to a counterfactual;
- two-sided score structure, including reversed scores;
- information a separately trained control learner can recover from masked,
  empty or background inputs, with independent validation/test groups.

Do not set numerical control bars using old test scores and call the bars
preregistered. Retain the old one-sided decisions and label new diagnostics.
Use disjoint noise/nuisance support across fit/validation/test where the
generalization question requires it. Repeated looks stay in the same encounter
group. Synthetic seeds are not real subjects; measurements require actual
person/session/object/site IDs and clustered uncertainty.

## 6. Evidence dependencies and stage order

1. **Reference/geometry review:** decide which scalar limits apply; specify
   paths, coefficient semantics, temperature units and unsupported mechanisms.
2. **Physical input evidence:** obtain garment transmission/reflection/
   absorption and angular/thermal information, actual material opacity,
   environmental brightness/occlusion, sensor PSF/noise/scan timing. Unknown
   values remain unknown; do not invent population distributions from old
   favorable scores.
3. **Separate component implementation and tests:** preserve original code,
   provide versioned outputs, verify analytic limits and matched controls.
   Review blur/padding and nuisance independence before full classification.
4. **Small calibration package:** matched covered/exposed/no-object scenes
   with an existing authorized instrument, then walking only after static
   contrast and motion-compatible acquisition are credible.
5. **Fresh experiment:** preregister one bounded question, models/controls,
   sampling/uncertainty, difficult objects/modes, alert deadline/budget, group
   splits and stop rule. Only then produce new classification results.

Original Study 7 test results selected this investigation. They cannot serve
as a fresh confirmation of the replacement model. A new expensive run is not
authorized merely by completing this specification, and no corrected
performance is predicted here.
