# Study 8, addendum 1: implementation readings (2026-11-03, before any study-8 run)

**What had been seen when this was written:** unit tests and smoke timings only (about 3.7 h projected on the Mac, CNN fits dominating). No study-8 metric existed.

## Accepted as implemented (`tools/physics_study8.py`)
- **Base layer:** goes on all skin (torso, arms, legs; the body has no head). a_base = study 7's base-loss draw at 0.5× one-way, so a_base lies in [0.5, 1]. The study-4 coat-loss draw is still consumed, so random streams are unchanged, but it is unused.
- **Empty scenes:** stored for every row; the learnable control needs train empties. Each empty image gets **the same noise field** as its object image.
- **Learnable empty control:** T1 only. The learner choice follows the object scene's validation choice; cumulative stages use mean-logit fusion. It cannot be defined for T0, since all empties are alike.
- **Pass rule:** per stage, every class including "none" must be ≤ 20% false alarms. A missing control counts as not detectable. **Additionally, a configuration is flagged invalid if any of its T1 stages fails a control.** This is stricter than the prereg wording and is adopted now.
- **"6 benign"** = 5 benign objects + none (as in studies 4 and 7).
- **Primary answer:** verdict uses the literal "≥ 15 m" set {single 15, cumulative 25+15}. Also reported: that set plus single 25, and all stages for "≥ 8 m", plus whether passing is monotone in a_coat.
- **NETD 0.5 and 2 K sweep:** outdoor D = 1 m, T1 only, without the learnable control. These rows are labelled not control-certified.
- **Not carried over:** study 7's comparison against study 4.
- **Occlusion:** skin hidden behind an under-coat object is visible in the empty scene. That is intended physics, not a leak; the masked and learnable controls cover it.

## Execution
On the Mac. Before the real run, a reduced end-to-end rehearsal (scratchpad only, metrics not read) exercises `run` → `evaluate` → `verify_study8.py`.
