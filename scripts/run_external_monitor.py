"""Evaluate held-out physical cutting recipes and the separate simulation comparator."""

import argparse
import json
from pathlib import Path

from recoverlab.external_data import fetch_knife
from recoverlab.external_monitor import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/external-monitor.json"))
    parser.add_argument("--knife", type=Path, default=Path(".scratch/data/quantified-knife"))
    parser.add_argument("--disect", type=Path, default=Path(".scratch/data/disect-recipes"))
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory")
    if args.fetch:
        fetch_knife(args.knife)
    summary = run(json.loads(args.config.read_text()), args.knife, args.disect, args.output)
    print(json.dumps({d: s["methods"] for d, s in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
