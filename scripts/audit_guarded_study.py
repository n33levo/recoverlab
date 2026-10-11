"""Reproduce every guarded decision and independently replay its executed action."""

import argparse
import json
from pathlib import Path

import joblib
from audit_anchored_study import load, verify_source

from recoverlab.experiment import write_json
from recoverlab.guarded_study import PLANNERS, guarded_decision, summarize
from recoverlab.simulator import Simulator, binary_digest, worker_for_run


def stable(value):
    if isinstance(value, dict):
        return {
            k: stable(v)
            for k, v in value.items()
            if k not in ("planning_ms", "simulation_ms", "worker_elapsed_ms")
        }
    if isinstance(value, list):
        return [stable(v) for v in value]
    return value


def audit(run, original, anchored):
    manifest = json.loads((run / "manifest.json").read_text())
    verify_source(manifest)
    for name, digest in json.loads((run / "checksums.json").read_text()).items():
        assert binary_digest(run / name) == digest
    for name, directory in (("original", original), ("anchored", anchored)):
        for file, digest in manifest["parent_checksums"][name].items():
            assert binary_digest(directory / file) == digest
    settings = manifest["parent_manifest"]["parent_manifest"]["config"]
    episodes = load(run / "episodes.json.gz")
    assert len(episodes) == len(manifest["config"]["seed_pairs"]) * settings["counts"][
        "test"
    ] * len(PLANNERS)
    assert summarize(episodes) == json.loads((run / "summary.json").read_text())
    models = {
        m: {
            "damage_branches": joblib.load(original / f"seed-{m}/damage_branches.joblib"),
            "anchored_branches": joblib.load(anchored / f"seed-{m}/anchored_branches.joblib"),
        }
        for _, m in manifest["config"]["seed_pairs"]
    }
    actions, verified, guards, blocked = 0, 0, 0, 0
    with Simulator(worker_for_run(manifest)) as sim:
        for episode in episodes:
            before, previous = sim.reset(episode["scenario"]), None
            for entry in episode["history"]:
                assert before == entry["before"]
                action, details = guarded_decision(
                    sim,
                    before,
                    previous,
                    episode["planner"],
                    models[episode["model_seed"]],
                    settings,
                )
                assert action == entry["action"] and stable(details) == stable(entry["decision"])
                candidates = details.get("verified_candidates", [])
                selected = [c for c in candidates if c["actions"][0] == action]
                if episode["planner"].startswith("guarded_"):
                    assert details["rollouts"] <= 12
                    if action != "stop":
                        assert any(
                            c["transitions"][0]["observation"]["outcome"] != "force_violation"
                            for c in selected
                        )
                    guards += details["first_action_guard"]
                    blocked += details["guard_blocked"]
                actual = sim.step(action)["observation"]
                assert actual == entry["after"]
                actions += 1
                if selected:
                    predicted = selected[-1]["transitions"][0]["observation"]
                    for key in (
                        "position",
                        "angle",
                        "force",
                        "max_force",
                        "gripper_position",
                        "gripper_angle",
                        "simulation_time",
                        "velocity",
                        "angular_velocity",
                    ):
                        assert predicted[key] == actual[key]
                    cut = episode["scenario"]["damage_step"]
                    if cut is None or not before["step"] < cut <= actual["step"]:
                        assert predicted == actual
                    verified += 1
                previous, before = before, actual
            assert before["outcome"] == episode["outcome"] and before["done"]
    return {
        "replayed_episodes": len(episodes),
        "recomputed_decisions": actions,
        "replayed_actions": actions,
        "verified_first_steps": verified,
        "first_action_guards": guards,
        "unsafe_actions_blocked": blocked,
        "verifier_mismatches": 0,
        "physical_trials": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--original", type=Path, default=Path("runs/damage-02"))
    parser.add_argument("--anchored", type=Path, default=Path("runs/anchored-01"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Audit outputs are immutable")
    result = audit(args.run, args.original, args.anchored)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
