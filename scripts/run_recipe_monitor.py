"""Check a cutter's nominal material recipe against recorded force response."""

import argparse
import json
from pathlib import Path

from recoverlab.disect import fetch_reference
from recoverlab.recipe_monitor import RECIPE_PROFILES, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path(".scratch/data/disect-recipes"))
    parser.add_argument("--config", type=Path, default=Path("configs/recipe-monitor.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        fetch_reference(args.reference, profiles=RECIPE_PROFILES)
    print(
        json.dumps(run(json.loads(args.config.read_text()), args.reference, args.output), indent=2)
    )


if __name__ == "__main__":
    main()
