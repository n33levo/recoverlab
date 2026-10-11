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
    replay.add_argument("--budget", type=int, default=3)
    audit_parser = commands.add_parser("audit")
    audit_parser.add_argument("run", type=Path)
    validation = commands.add_parser("validate")
    validation.add_argument("--config", type=Path, default=Path("configs/stress.json"))
    validation.add_argument("--output", type=Path, required=True)
    benchmark = commands.add_parser("benchmark-replay")
    benchmark.add_argument("dataset", type=Path)
    benchmark.add_argument("--output", type=Path, required=True)
    benchmark.add_argument("--training-only", action="store_true")
    capture_parser = commands.add_parser("capture")
    capture_parser.add_argument("suite", type=Path)
    capture_parser.add_argument("--output", type=Path, required=True)
    prediction_parser = commands.add_parser("evaluate-prediction")
    prediction_parser.add_argument("suite", type=Path)
    prediction_parser.add_argument("--reference", type=Path, default=Path(".scratch/data/disect"))
    prediction_parser.add_argument(
        "--config", type=Path, default=Path("configs/prediction-evaluation.json")
    )
    prediction_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    if args.command == "experiment":
        from .experiment import run

        result = run(json.loads(args.config.read_text()), args.output, resume=args.resume)
        print(json.dumps(result["controllers"], indent=2))
    elif args.command == "replay":
        from .replay import render

        print(render(args.run, args.scenario, args.controller, args.budget))
    elif args.command == "audit":
        from .audit import audit

        result = audit(args.run)
        print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))
    elif args.command == "validate":
        from .validation import validate

        print(json.dumps(validate(json.loads(args.config.read_text()), args.output), indent=2))
    elif args.command == "capture":
        from .capture import capture

        print(capture(args.suite, args.output))
    elif args.command == "evaluate-prediction":
        from .prediction_evaluation import evaluate

        print(
            json.dumps(
                evaluate(
                    json.loads(args.config.read_text()), args.suite, args.reference, args.output
                ),
                indent=2,
            )
        )
    else:
        from .benchmarks import benchmark_replay

        columns = ["features", "targets"] if args.training_only else None
        print(json.dumps(benchmark_replay(args.dataset, args.output, columns=columns), indent=2))


if __name__ == "__main__":
    main()
