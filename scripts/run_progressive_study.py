"""Evaluate progressive verification on fresh tasks without refitting models."""

import argparse
import json
from pathlib import Path

from recoverlab.progressive_study import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=Path("runs/damage-02"))
    parser.add_argument("--config", type=Path, default=Path("configs/progressive-planning.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(json.loads(args.config.read_text()), args.parent, args.output), indent=2))


if __name__ == "__main__":
    main()
