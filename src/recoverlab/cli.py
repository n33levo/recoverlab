import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Local recovery experiments with Rapier, Datasets, and FAISS"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    experiment = commands.add_parser("experiment")
    experiment.add_argument("--config", type=Path, default=Path("configs/pilot.json"))
    experiment.add_argument("--output", type=Path, required=True)
    experiment.add_argument("--resume", action="store_true")
    replay = commands.add_parser("replay")
    replay.add_argument("run", type=Path)
    replay.add_argument("--scenario", default="test-000")
    replay.add_argument("--controller", default="compatible_retrieval")
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    if args.command == "experiment":
        from .experiment import run

        result = run(json.loads(args.config.read_text()), args.output, resume=args.resume)
        print(json.dumps(result["controllers"], indent=2))
    else:
        from .replay import render

        print(render(args.run, args.scenario, args.controller))


if __name__ == "__main__":
    main()
