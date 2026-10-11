"""Run the frozen multi-seed simulation study and retain all outcomes locally."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

from recoverlab.audit import audit
from recoverlab.benchmarks import benchmark_replay
from recoverlab.experiment import aggregate, run, write_json
from recoverlab.replay import render
from recoverlab.validation import validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/validation-suite.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.output.exists():
        raise FileExistsError(
            "Use a fresh suite directory; individual experiments support --resume"
        )
    args.output.mkdir(parents=True)
    write_json(args.output / "config.json", config)
    episodes, runs = [], []
    for seed in config["seeds"]:
        destination = args.output / f"seed-{seed}"
        report = run({**config["experiment"], "seed": seed}, destination)
        paired = audit(destination)
        rows = json.loads((destination / "episodes.json").read_text())
        episodes.extend({**row, "experiment_seed": seed} for row in rows)
        runs.append(
            {
                "seed": seed,
                "provenance": report["evaluation_provenance"],
                "audit": {k: v for k, v in paired.items() if k != "rows"},
            }
        )
        # Render the first observed instance of each outcome, not a hand-picked success.
        for outcome in sorted({row["outcome"] for row in rows}):
            row = next(row for row in rows if row["outcome"] == outcome)
            render(destination, row["scenario_id"], row["controller"], row["budget"])
    stress = validate(config["stress"], args.output / "stress")
    benchmark = benchmark_replay(
        args.output / f"seed-{config['seeds'][0]}" / "transitions-train",
        args.output / "replay-benchmark.json",
    )
    summary = {
        "evidence_domain": "simulation_only",
        "physical_trials": 0,
        "distinct_test_scenarios": len(config["seeds"]) * config["experiment"]["counts"]["test"],
        "controller_episodes": len(episodes),
        "runs": runs,
        "controllers": {
            str(budget): aggregate([row for row in episodes if row["budget"] == budget])
            for budget in config["experiment"]["planning_budgets"]
        },
        "stress_cases_passed": stress["passed"],
        "gather_outputs_equal": benchmark["all_outputs_equal"],
    }
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
