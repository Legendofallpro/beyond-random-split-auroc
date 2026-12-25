"""Corrected compact-radar rerun (physics/PREREGISTRATION_ADDENDUM_CORRECTION.md).

Registers A2c / A3c = A2 / A3 with lambda/4 element spacing (monostatic equivalent of the chips' lambda/2
virtual arrays), then simulates them with the original runs' seeds into cache/physics_corrected/.
Evaluation afterwards:  .venv/bin/python tools/physics_evaluate.py --cache cache/physics_corrected \
                        --out results/physics/corrected_separability
Original configurations, caches and results are not modified.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

import physics_configs as pc  # noqa: E402
import physics_simulate as ps  # noqa: E402

QUARTER = lambda f: pc.C / f / 4
CORRECTED = {
    "A2c": ("A2", lambda f: (8, 2, QUARTER(f), QUARTER(f))),
    "A3c": ("A3", lambda f: (86, 7, QUARTER(f), QUARTER(f))),
}
OUT = ROOT / "cache/physics_corrected"


def register():
    for new, (old, ap) in CORRECTED.items():
        s = dict(pc.SYSTEMS[old])
        s["ap"] = ap
        s["desc"] = s["desc"] + " [corrected: lambda/4 monostatic-equivalent spacing]"
        pc.SYSTEMS[new] = s


def original_index(sid, r):
    runs = [(k, rr) for k, s in pc.SYSTEMS.items() if not k.endswith("c") for rr in s["ranges"]]
    return runs.index((sid, r))


def main():
    original = [(k, r) for k, s in pc.SYSTEMS.items() for r in s["ranges"]]  # before registering
    register()
    OUT.mkdir(parents=True, exist_ok=True)
    for new, (old, _) in CORRECTED.items():
        for r in pc.SYSTEMS[new]["ranges"]:
            idx = original.index((old, r))
            cfg_new, cfg_old = pc.config(new, r), pc.config(old, r)
            print(f"{new}@{r}m: seed index {idx}; aperture {cfg_new['aperture_m']} (was {cfg_old['aperture_m']})", flush=True)
            ps.simulate_run(new, r, idx, str(OUT))


if __name__ == "__main__":
    main()
