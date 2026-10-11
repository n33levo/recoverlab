"""Run the frozen damage-branch world-model study locally."""

import argparse
import json
import os
from pathlib import Path

from recoverlab.damage_study import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/damage-model.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    result = run(json.loads(args.config.read_text()), args.output)
    print(json.dumps(result["controllers"], indent=2))


if __name__ == "__main__":
    main()
