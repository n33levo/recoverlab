"""Evaluate an exact action guard on fresh tasks without refitting or retuning."""

import argparse
import json
from pathlib import Path

from recoverlab.guarded_study import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path("runs/damage-02"))
    parser.add_argument("--anchored", type=Path, default=Path("runs/anchored-01"))
    parser.add_argument("--config", type=Path, default=Path("configs/guarded-planning.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            run(json.loads(args.config.read_text()), args.original, args.anchored, args.output),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
