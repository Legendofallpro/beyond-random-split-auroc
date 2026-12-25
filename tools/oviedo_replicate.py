"""Full replication of the preregistered Oviedo v1 benchmark (2026-11-22), unchanged except for the output folder.

Why: the original run's per-frame score checkpoints (cache/oviedo/parts) are no longer on disk, so results_v1.json
cannot be re-verified from scores. This re-runs tools/oviedo_benchmark.py exactly (same code, folds, epochs, seeds
2026 + fold, models, metrics, decisions) and writes to results/oviedo_replication/ so that the original
results/oviedo_benchmark/results_v1.json is never overwritten. MPS training is not bit-reproducible, so agreement is
judged within tolerance by tools/compare_oviedo_replication.py.

    nohup caffeinate -i .venv/bin/python -I tools/oviedo_replicate.py > results/logs/oviedo_replication.log 2>&1 &
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import oviedo_benchmark as ob  # noqa: E402

if __name__ == "__main__":
    ob.OUT = ob.ROOT / "results/oviedo_replication"
    assert ob.OUT != ob.ROOT / "results/oviedo_benchmark"
    ob.main()
