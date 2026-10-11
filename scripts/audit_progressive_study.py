"""Replay every progressive-study episode and verify decisions from captured branches."""

import argparse
import gzip
import json
from pathlib import Path

from recoverlab.damage_study import summarize_study
from recoverlab.experiment import write_json
from recoverlab.progressive_study import PLANNERS
from recoverlab.simulator import Simulator, binary_digest, worker_for_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh audit output")
    manifest = json.loads((args.run / "manifest.json").read_text())
    assert not manifest["git_dirty"]
    for name, digest in json.loads((args.run / "checksums.json").read_text()).items():
        assert binary_digest(args.run / name) == digest, name
    with gzip.open(args.run / "episodes.json.gz", "rt") as stream:
        episodes = json.load(stream)
    assert len(episodes) == 96 and len({(e["seed"], e["scenario_id"]) for e in episodes}) == 24
    summary = json.loads((args.run / "summary.json").read_text())
    recalculated = summarize_study([], episodes, {}, planners=PLANNERS)["controllers"]
    widening = sum(
        h["decision"]["widening_batches"] > 0
        for e in episodes
        if e["planner"] == "progressive_verification"
        for h in e["history"]
    )
    recalculated["progressive_verification"]["widened_decisions"] = widening
    assert recalculated == summary
    verified, actions = 0, 0
    with Simulator(worker_for_run(manifest)) as sim:
        for episode in episodes:
            sim.reset(episode["scenario"])
            for entry in episode["history"]:
                actual = sim.step(entry["action"])["observation"]
                assert actual == entry["after"]
                actions += 1
                candidates = [
                    c
                    for c in entry["decision"].get("verified_candidates", [])
                    if c["actions"][0] == entry["action"]
                ]
                if candidates:
                    predicted = candidates[0]["transitions"][0]["observation"]
                    for key in (
                        "force",
                        "position",
                        "angle",
                        "simulation_time",
                        "gripper_position",
                        "gripper_angle",
                    ):
                        assert predicted[key] == actual[key], (
                            episode["seed"],
                            episode["scenario_id"],
                            key,
                        )
                    cut = episode["scenario"]["damage_step"]
                    if cut is None or not entry["before"]["step"] < cut <= actual["step"]:
                        for key in ("connected", "shape", "torn_cells", "outcome"):
                            assert predicted[key] == actual[key], key
                    verified += 1
                if episode["planner"] == "progressive_verification":
                    assert entry["decision"]["rollouts"] <= 11
    result = {
        "replayed_episodes": len(episodes),
        "replayed_actions": actions,
        "verified_first_steps": verified,
        "verifier_mismatches": 0,
        "widened_decisions": widening,
        "physical_trials": 0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
