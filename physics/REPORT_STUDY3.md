# Desk study 3 report: what brings walk-through false alarms down, and how far to trust the simulator (2026-10-19)

**Plan:** `physics/PREREGISTRATION_STUDY3.md` (1225b47). **Results:** `results/physics/study3/` (5318c3a).
**Post-hoc seed check (not preregistered):** `results/physics/study3_posthoc/seed_sensitivity.json`, from `tools/physics_study3_seed_sensitivity.py`.

## Answers in one paragraph
- **Preregistered answers:** the aperture answer is **"none up to 0.8 m"**, and the multi-look answer is **"helps"**: mean benign false alarms fall by 22 pp vs the 0.4 m reference.
- **Strongest single result:** three looks at ±10° with the existing 0.4 m panel cut false alarms as much as doubling the panel to 0.8 m.
  - Each brings mean benign false alarms from about 40% to about 13–15%.
  - Both are close to screening-ready, but neither is reliably there.
  - The items that keep alarming are the power bank, keys and the wallet with coins.
- **Calibration:** the simulator's knives match real Oviedo contrast well at skin reflectance, but its pistol is about 1.5× too bright, so pistol-related results are optimistic.

## Part A: calibration against real data (H1-cal)
Peak-to-median ratio (PMR) of class vs empty torso. Real: Oviedo 60 GHz, 2,000 frames per class. Simulated: 100 draws per class per R.

| Class | Real | Sim R = 0.615 (skin) | Sim R = 0.15 | Sim R = 0.04 |
|---|---|---|---|---|
| Metal knife | 1.38 | **1.39** | 1.76 | 2.06 |
| Ceramic knife | 1.18 | **1.20** | 1.42 | 1.63 |
| Pistol | 1.32 | 2.01 | 2.25 | 2.35 |
| Order | knife > pistol > ceramic | pistol > knife > ceramic | same | same |

- **Best-matching R = skin (0.615).** There is no evidence that Oviedo's mannequin is a weaker reflector than a person, so no "transfer discount" applies. This retracts my earlier guess; the correction is in `research/OVIEDO_REPORT.md`.
- **No R reproduces the class ordering**, so per the rule the object models are flagged **not calibrated**. The mismatch is the pistol alone: the knives are within 2% at skin.
  - The simulated pistol is about 1.5× too bright relative to the real gun.
  - The real gun's model and orientation are unknown, so this is one gun vs one gun.
  - The study 2 report carries a caveat added today.
- **Limit:** one scale-free metric, Oviedo max-over-depth images vs our focal-plane images, and one sensor (60 GHz handheld). This checks contrast, not detection.

## Part B: levers at 1 m (walk-through panel, 78 GHz)
T1 = weapon (pistol, metal knife, ceramic knife) vs 6 benign classes. Threshold at 90% weapon sensitivity on **validation**. The decision learner was the CNN (L2) everywhere. All leakage-masked AUROCs are 0.45–0.51, so none is flagged.

### Preregistered results (CNN seed 2026)
| Configuration | T1 AUROC [95% CI] | Test sens. | Mean benign FA | Max benign FA (class) | T2 pistol | T3 knives | Screening-ready |
|---|---|---|---|---|---|---|---|
| B1-ref: 0.4 m, 1 look | 0.892 [0.87–0.91] | 0.89 | 36.5% | 50% (keys) | 0.91 | 0.86 | no |
| B1-ap0.6: 0.6 m, 1 look | 0.923 [0.90–0.94] | 0.91 | 26.7% | 38% (keys) | 0.94 | 0.92 | no |
| B1-ap0.8: 0.8 m, 1 look | 0.950 [0.94–0.96] | 0.89 | 13.8% | 23% (power bank) | 0.97 | 0.95 | no |
| B1-look3: 0.4 m, 3 looks | **0.963** [0.95–0.97] | 0.94 | 14.8% | 33% (wallet) | 0.93 | 0.94 | no |

**Per-class false alarms (seed 2026):**

| Configuration | None | Keys | Phone case | Belt buckle | Wallet + coins | Power bank |
|---|---|---|---|---|---|---|
| 0.4 m, 1 look | 48 | 50 | 8 | 41 | 47 | 25 |
| 0.6 m | 20 | 38 | 10 | 29 | 36 | 27 |
| 0.8 m | 4 | 22 | 4 | 9 | 21 | 23 |
| 0.4 m, 3 looks | 0 | 20 | 4 | 5 | 33 | 27 |

### Post-hoc: how stable are these numbers? (CNN seeds 2026, 2027, 2028; same cached images)
This check was added after study 4's gate G0b showed that the CNN seed alone moves false alarms by about 9 pp (`physics/PREREGISTRATION_STUDY4_ADDENDUM_2.md`). It does not replace the preregistered results above.

| Configuration | AUROC (3 seeds) | Mean benign FA (3 seeds) | Max benign FA (3 seeds) | Ready |
|---|---|---|---|---|
| 0.4 m, 1 look | 0.892 / 0.880 / 0.873 | 36.5 / 45.3 / 45.7% | 50 / 60 / 65% | 0 of 3 |
| 0.6 m | 0.923 / 0.931 / 0.915 | 26.7 / 21.7 / 27.3% | 38 / 31 / 35% | 0 of 3 |
| 0.8 m | 0.950 / 0.952 / 0.932 | 13.8 / 11.8 / 19.7% | 23 / **20** / 32% | **1 of 3** |
| 0.4 m, 3 looks | 0.963 / 0.966 / 0.966 | 14.8 / 12.8 / 11.8% | 33 / 29 / 27% | 0 of 3 |

**Reading:**
1. **Multi-look is the most reliable lever.** It is the highest AUROC with the smallest seed spread (0.963–0.966), and its false-alarm drop vs the reference (22–34 pp) is far beyond seed noise. The "helps" verdict is robust.
2. **The 0.8 m panel is about as good on average** (mean false alarms 15% vs 13%) but less stable. One seed in three is screening-ready, so the 0.8 m answer is **borderline**, not "no". The preregistered verdict stands as "none up to 0.8 m"; we just shouldn't read it as a clear miss.
3. **0.6 m is a real but partial improvement** over 0.4 m (about 25% vs about 42% mean false alarms).
4. **The persistent problems are the power bank (11–32%), keys (16–22%) and wallet with coins (17–33%).** These are compact metal objects with gun- or blade-like edges. Even a person standing still with nothing gives 0–6% at 0.8 m or with 3 looks.
5. **Not tested:** 0.8 m and 3 looks **together**. Both levers cut false alarms through more angular diversity, so whether they add up is the natural next question. This is not claimed.

## What this means for the school device
- **Entrance layer:**
  - A walk-through panel of 0.4–0.8 m at 1 m is **near** screening-ready in idealized physics, when it gets several looks at a person as they pass.
  - Walking past the panel naturally provides looks over a range of angles, and averaging needs no motion tracking. This favours a **pass-through design** (two panels, or one panel plus several frames) over a single snapshot.
  - The remaining false alarms are dense everyday metal items: power banks, keys, coins. That matches what commercial systems report.
- **Caveats that make real performance worse than these numbers:**
  - rigid-body rotation is optimistic about real walking;
  - one body model, no between-person variation (the THz data showed thresholds transfer poorly between people);
  - the pistol model is too bright;
  - idealized optics.
- **Study 4 Part A** uses the 0.8 m panel, per the preregistered rule: lowest max benign false alarm at seed 2026 (23% vs 33% for 3 looks). Given the table above, 3 looks would have been a near-equal choice.

## Limits
- Simulation only. The object models are not calibrated: the pistol is too bright.
- Single-seed preregistered numbers carry about ±5 pp of learner noise on false-alarm rates.
- Rigid multi-look is an upper bound for real walking.
- Not addressed: threshold transfer between people.
