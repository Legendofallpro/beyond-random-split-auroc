# Desk study 8: passive 94 GHz with corrected garment physics — report (2026-11-22)

**Preregistration:** `physics/PREREGISTRATION_STUDY8.md` + `_ADDENDUM_1.md` (fixed 2026-11-03, before any study-8 simulation).
**Code:** `tools/physics_study8.py` at commit 6d0c80d (simulation, 14 Nov) and 327ef9c (evaluation resumed 22 Nov; no code change in between, only documents).
**Run:** on the Mac. Simulation 548 s (4 workers); evaluation paused once on user request (14 Nov) and resumed from saved scores (22 Nov); evaluation total 5,265 s. CNN fits on Apple MPS throughout.
**Results:** `results/physics/study8/study8.json`, `94G_*_dT1.json`; score files in `results/physics/study8/eval_cache/`. Logs: `results/logs/study8_*.{log,stdout}`.
**Verification:** `tools/verify_study8.py` (numpy only, does not import the study code) recomputed every stage of all 9 configurations from the saved scores: **VERIFIED, 0 issues**, including the primary answer.

## Answer
**Nothing is detectable in any configuration, at any coat level, at any range.** The primary answer (lowest coat transmission at which a ≥ 15 m stage is detectable, outdoor D = 1 m) is **none, already at a_coat = 0.9**. By the preregistered rule: **the corrected passive approach layer is not supported for concealed long guns in this model.**

The failure is mainly false alarms, not ranking: with a thin coat (a_coat 0.9) the ranking is still around AUROC 0.91, but at 90% sensitivity 38–51% of people with a crutch or laptop alarm.

## Primary: outdoor, aperture 1 m, NETD 1 K, T1 (long gun vs 6 benign classes)

| Coat a_coat | Stage | AUROC | Sensitivity | Worst benign FA (class) | Masked | Empty control | Detectable |
|---|---|---|---|---|---|---|---|
| 0.9 | 15 m single | 0.908 | 0.89 | **51%** (laptop; crutch 40%) | 0.437 | 0.527 | no |
| 0.9 | 25+15 cumulative | 0.908 | 0.86 | **38%** (crutch, laptop) | 0.435 | 0.528 | no |
| 0.9 | 25+15+8 cumulative | 0.924 | 0.88 | **38%** (laptop; crutch 32%) | 0.444 | 0.520 | no |
| 0.7 | 25+15 cumulative | 0.850 | 0.89 | **56%** (crutch) | 0.448 | 0.536 | no |
| 0.7 | 25+15+8 cumulative | 0.874 | 0.86 | **48%** (crutch) | 0.457 | 0.525 | no |
| 0.5 | 25+15 cumulative | 0.781 | 0.93 | **77%** (laptop) | 0.512 | 0.542 | no |
| 0.5 | 25+15+8 cumulative | 0.857 | 0.95 | **68%** (laptop) | 0.518 | 0.520 | no |

- **Against study 7** (same learners, same draws, garment physics uncorrected): 1 m outdoor cumulative 25+15+8 was AUROC 0.982 with worst FA 10%. With the corrected physics and a coat that passes 90% of the power, it is 0.924 with worst FA 38%. **Most of study 7's pass came from the modelling flaws** (incoming path omitted, object-only coat).
- **Monotone in coat transparency:** heavier coats lower AUROC and raise false alarms at every stage. At a_coat 0.5, even people carrying **nothing** alarm 48% of the time at 25+15 m.
- **Controls are clean in every configuration** (masked and learnable-empty AUROC inside [0.40, 0.60]; no configuration flagged invalid). The negative result is not caused by a shortcut being removed partway, and the earlier positive was not hidden by one.
- **Where it fails, by carry mode (a_coat 0.9, 25+15+8):** front-vertical under the coat is the best case (AUROC 0.976, laptop FA 26%); the long-gun cue is weakest for diagonal and side carry.
- **Rifle vs shotgun:** rifle 0.87–0.89 vs benign, shotgun 0.94–0.96. **Hardest pair: rifle vs crutch, 0.79–0.83** (umbrella 0.89–0.91, tripod 0.89–0.90).
- **The chosen learner was L1 (features) at every stage** of every configuration; the 3-seed CNN never won on validation.

## Secondary configurations (cumulative 25+15+8, T1)

| Setting | a_coat 0.9 | 0.7 | 0.5 |
|---|---|---|---|
| Outdoor D = 0.5 m | 0.919 / FA 42% | 0.828 / 64% | 0.756 / 65% |
| Indoor D = 1 m | 0.567 / 93% | 0.580 / 88% | 0.572 / 83% |

- Halving the aperture costs little at 8 m but more at range; it never passes.
- **Indoor is at chance**, as in study 7: without the cold sky there is almost no contrast.

## NETD sensitivity (outdoor D = 1 m, T1)
- At **0.5 K** (a better radiometer), a_coat 0.9 AUROC rises to 0.93–0.94, but worst FA stays **38–48%**. Nothing passes.
- The masked AUROC at 0.5 K is 0.39–0.42, at or slightly below the window's lower edge. The sweep was run without the learnable control (as preregistered), so it is a sensitivity check only.
- **A better sensor does not fix it:** the limiting factor is benign objects that look like guns, not noise.

## T0 (any object vs none)
T0 also fails everywhere. Besides false alarms of 27–60% on people carrying nothing, its **masked AUROC is 0.69–0.85**: the matched-empty scenes of object-carrying draws are themselves separable from the no-object class. The likely reason is that carry mode changes the body pose, so the label leaks through the pose without the object. This is a hypothesis, not tested. **"Object present" is therefore not a clean fallback either** in this model.

## Contrast diagnostic (what the radiometer sees)
At a_coat 0.9, 15 m, the median object-minus-skin apparent temperature is: rifle front-vertical −1.2 K, umbrella −1.3 K, crutch −2.2 K, tripod −3.2 K; shotgun front-vertical +0.1 K. Under a coat the gun is a contrast of about one kelvin, the same size and sign as an umbrella's. The corrected incoming path (the object sees the warm garment, not the cold sky) is why.

## What this means for the project
1. **All three approach-layer sensing routes tested for identifying a long gun at 8–25 m are now negative:**
   - active mmW imaging (studies 4 and 6, idealised physics);
   - passive 94 GHz imaging (this study, corrected physics, even with a thin coat and a better radiometer);
   - radar gait / micro-Doppler on real data (`research/NETRAD_REPORT.md`: 0.65 on unseen people, open carry).
2. By the rule fixed in `physics/PREREGISTRATION_STUDY6.md`, **physics work on long-gun identification at range stops.** Measuring real coat transmission would not rescue the result, because even a 90%-transparent coat fails on false alarms.
3. **Interpretation guard:** these are idealised models (flat garments, rigid snapshots, ASSUMED objects). Real conditions add drape, motion and clutter, which make discrimination harder, not easier. A measurement could overturn a negative only if the models are pessimistic in some way not yet identified.

## Limits
One body model; ASSUMED object models; garments flat, enclosing, nonreflecting and nonscattering; rigid snapshots; clear sky only; one radiometer model per NETD level. **A threshold in a model, not a field detection rate.**
