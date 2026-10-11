"""Compare clients from local Git history using identical workers and responses."""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from recoverlab.experiment import provenance, write_json
from recoverlab.simulator import ROOT, Simulator

BASELINE = "549d468"


def benchmark(output, rounds=40):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if type(rounds) is not int or rounds < 2:
        raise ValueError("Need at least two rounds")
    source = subprocess.check_output(
        ["git", "show", f"{BASELINE}:src/recoverlab/simulator.py"],
        cwd=ROOT,
        text=True,
    )
    # Only the fixed, local historical source is executed; there is no remote code input.
    namespace = {"__file__": str(ROOT / "src/recoverlab/simulator.py")}
    exec(compile(source, "historical_simulator.py", "exec"), namespace)
    metrics = {}
    with Simulator() as current, namespace["Simulator"]() as previous:
        assert current.reset({}) == previous.reset({})
        for geometry in (False, True):
            timings = {"current": [], "previous": []}
            for index in range(rounds + 2):
                order = [("current", current), ("previous", previous)]
                if index % 2:
                    order.reverse()
                replies = {}
                for name, sim in order:
                    started = time.perf_counter()
                    replies[name] = sim.call("observe", geometry=geometry)
                    elapsed = (time.perf_counter() - started) * 1000
                    if index >= 2:
                        timings[name].append(elapsed)
                if replies["current"] != replies["previous"]:
                    raise AssertionError("Client responses differ")
            metrics["geometry" if geometry else "compact"] = {
                name: {
                    "median_ms": float(np.median(values)),
                    "p95_ms": float(np.quantile(values, 0.95)),
                    "samples_ms": values,
                }
                for name, values in timings.items()
            }
    result = {
        "baseline_commit": BASELINE,
        "same_worker_for_both_clients": True,
        "all_responses_equal": True,
        "warmup_rounds": 2,
        "rounds": rounds,
        "metrics": metrics,
        "provenance": provenance({"rounds": rounds}),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.output), indent=2))
