# Beyond Random-Split AUROC: Auditing Leakage, Shortcuts, and Deployment Failure in Concealed-Weapon Detection

Code, causal physics simulation testbed, verified result summaries, figure generator, and 16 standalone NumPy score verifiers accompanying:

> **Beyond Random-Split AUROC: Auditing Leakage, Shortcuts, and Deployment Failure in Concealed-Weapon Detection**  
> Shripadh Harish (2026)

---

## Overview

Published non-X-ray concealed-weapon detection (CWD) benchmarks routinely report `0.95–1.00` AUROC or accuracy, yet operational screening trials suffer `20%–50%` false-alarm rates on everyday items (laptops, umbrellas, crutches, tripods, water bottles). This repository implements a pre-specified, independently verified audit across **six real-world multimodal datasets** (TSA HD-AIT, NetRAD, UCLM thermal, Veranyurt thermal, Oviedo 60 GHz, and THz Liang 140 GHz) and **ten controlled physics simulations** (active 78 GHz radar and passive 94 GHz radiometry).

### Key Artifacts Included
| Path | Description |
|---|---|
| `paper/figures/` | Figures 1–4 (`.pdf` and `.png`) + captions (`CAPTIONS.md`) |
| `tools/paper_figures.py` | Deterministic script regenerating Figures 1–4 from stored JSON/CSV results |
| `tools/verify_*.py` | 16 standalone NumPy score verifiers (zero training/simulator imports) |
| `tools/analytical_bounds.py` | Closed-form magnetic $R^{-6}$, interferometric NETD, entrance queueing, and Bayesian PPV calculations |
| `tools/resonance_envelope.py` | VHF/UHF first-pole resonance separability envelope (Table 9) |
| `physics/` | Pre-execution plans (`PREREGISTRATION*.md`) and study reports (Studies 1–10) |
| `results/` | Verified aggregate JSON/CSV results, pure-synthetic physics score caches, and CC-licensed UCLM v3 score files |
| `research/PREREGISTRATION_MANIFEST.md` | Full 36-plan timestamped commit ledger (`29/29` executed pairs verified `plan first`) |
| `tests/` | Unit test suite (`python -m unittest discover -s tests`) |

---

## Quick Reproduction

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Regenerate all four paper figures from stored verified results
python -I tools/paper_figures.py

# 2. Recompute analytical standoff physics, checkpoint queueing, and Bayesian PPV bounds
python tools/analytical_bounds.py --out-json /tmp/bounds.json --out-md /tmp/bounds.md
python tools/resonance_envelope.py

# 3. Run standalone score verifiers included with self-contained score caches
python tools/verify_uclm_v3.py
python tools/verify_study4.py
python tools/verify_study4_cnn_check.py
python tools/verify_study4_d2_cnn_check.py
python tools/verify_study67_scores.py verify --study both
python tools/verify_study8.py
python tools/verify_study9.py
python tools/verify_study10.py
```

---

## Data Licensing & Privacy Notice

No raw third-party dataset files, human body scans, or restricted per-scan score dumps are redistributed in this repository. To rerun the real-data experiments, obtain the third-party datasets directly from their respective custodians (see Table 10 in Appendix B of the paper):
- **Oviedo 60 GHz:** IEEE DataPort (`doi:10.21227/t0pa-t236`, CC BY 4.0)
- **Veranyurt & Şakar Thermal:** figshare (`doi:10.6084/m9.figshare.20105600.v1`, CC BY 4.0)
- **UCLM Thermal:** Mendeley Data (`doi:10.17632/b6rpgr6nrh.1`, CC BY-NC 3.0)
- **TSA HD-AIT:** DHS / Kaggle Passenger Screening Algorithm Challenge
- **THz Liang 140 GHz & NetRAD 2.4 GHz:** Available directly from the original dataset authors upon academic request.

---

## Citation

```bibtex
@misc{harish2026beyond,
  author       = {Harish, Shripadh},
  title        = {Beyond Random-Split {AUROC}: Auditing Leakage, Shortcuts, and Deployment Failure in Concealed-Weapon Detection},
  year         = {2026},
  howpublished = {arXiv preprint}
}
```
