"""Independently check frozen evidence, actual replays, and verifier fidelity."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np

from recoverlab.damage_model import Mode
from recoverlab.damage_study import summarize_study
from recoverlab.experiment import write_json
from recoverlab.simulator import Simulator, binary_digest, worker_for_run
from recoverlab.world_model import state_errors


def read_gzip(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def audit(run):
    manifest = json.loads((run / "manifest.json").read_text())
    assert not manifest["git_dirty"], "Numerical run did not start from committed source"
    checksums = json.loads((run / "checksums.json").read_text())
    for name, expected in checksums.items():
        assert binary_digest(run / name) == expected, name
    scenarios = json.loads((run / "scenarios.json").read_text())
    episodes = read_gzip(run / "episodes.json.gz")
    windows, coverage, teachers = [], [], []
    for seed in manifest["config"]["seeds"]:
        directory = run / f"seed-{seed}"
        definitions = scenarios[str(seed)]
        splits = {split: {r["id"] for r in rows} for split, rows in definitions.items()}
        assert not splits["train"] & (splits["calibration"] | splits["test"])
        assert not splits["calibration"] & splits["test"]
        fitting = read_gzip(directory / "fitting-rows.json.gz")
        for split, rows in fitting.items():
            for row in rows:
                assert row["split"] == split and row["scenario_id"] in splits[split]
                if row["source"] == "executed":
                    cut = next(
                        s["parameters"]["damage_step"]
                        for s in definitions[split]
                        if s["id"] == row["scenario_id"]
                    )
                    assert cut is None or not row["before"]["step"] < cut <= row["after"]["step"]
        rows = read_gzip(directory / "windows.json.gz")
        for row in rows:
            np.testing.assert_allclose(
                list(row["errors"].values()),
                list(state_errors(row["prediction"], row["truth"]).values()),
                atol=1e-12,
            )
            assert row["scenario_id"] in splits["test"] and row["seed"] == seed
        windows.extend(rows)
        teacher = read_gzip(directory / "test-teachers.json.gz")
        teachers.extend(teacher)
        model = joblib.load(directory / "damage_branches.joblib")
        history = [(e, h) for e in teacher for h in e["history"] if h["action"] != "stop"]
        beliefs = model.advance_many(
            [[Mode(1, h["before"])] for _, h in history], [h["action"] for _, h in history]
        )
        for (episode, entry), belief in zip(history, beliefs, strict=True):
            before, after = entry["before"], entry["after"]
            upper = (
                max(m.observation["force"] for m in belief) / before["force_limit"]
                + model.force_margin
            )
            cut = episode["scenario"]["damage_step"]
            coverage.append(
                {
                    "seed": seed,
                    "scenario_id": episode["scenario_id"],
                    "step": after["step"],
                    "upper_load_ratio": upper,
                    "actual_load_ratio": after["force"] / before["force_limit"],
                    "covered": after["force"] / before["force_limit"] <= upper,
                    "crossing_external_cut": cut is not None
                    and before["step"] < cut <= after["step"],
                }
            )
    summary = json.loads((run / "summary.json").read_text())
    assert summarize_study(windows, episodes, summary["calibration"]) == summary
    replayed_actions = 0
    with Simulator(worker_for_run(manifest)) as sim:
        for episode in episodes + teachers:
            sim.reset(episode["scenario"])
            for entry in episode["history"]:
                actual = sim.step(entry["action"])["observation"]
                assert actual == entry["after"], (
                    episode["seed"],
                    episode["scenario_id"],
                    entry["action"],
                )
                replayed_actions += 1
    mismatches = []
    verified_first_steps = 0
    for episode in episodes:
        for entry in episode["history"]:
            decision = entry["decision"]
            candidates = [
                c
                for c in decision.get("verified_candidates", [])
                if c["actions"][0] == entry["action"]
            ]
            if not candidates:
                continue
            # Compare the executed first action, not a different shortlisted action's outcome.
            predicted = candidates[0]["transitions"][0]["observation"]
            actual = entry["after"]
            verified_first_steps += 1
            cut = episode["scenario"]["damage_step"]
            crossing = cut is not None and entry["before"]["step"] < cut <= actual["step"]
            keys = (
                "force",
                "position",
                "angle",
                "gripper_position",
                "gripper_angle",
                "velocity",
                "angular_velocity",
                "simulation_time",
            )
            if not crossing:
                keys += ("connected", "shape", "torn_cells", "outcome")
            if any(predicted[key] != actual[key] for key in keys):
                mismatches.append(
                    {
                        "seed": episode["seed"],
                        "scenario_id": episode["scenario_id"],
                        "planner": episode["planner"],
                        "step": actual["step"],
                        "action": entry["action"],
                        "predicted_force_n": predicted["force"],
                        "actual_force_n": actual["force"],
                        "predicted_outcome": predicted["outcome"],
                        "actual_outcome": actual["outcome"],
                        "crossing_external_cut": crossing,
                    }
                )
    paired = {}
    by_task = defaultdict(dict)
    for episode in episodes:
        by_task[episode["seed"], episode["scenario_id"]][episode["planner"]] = episode["outcome"]
    for baseline in (
        "delta_model",
        "residual_model",
        "damage_branches",
        "always_three_verification",
        "physics_eleven",
    ):
        comparisons = [
            (o["adaptive_verification"] == "success", o[baseline] == "success")
            for o in by_task.values()
        ]
        paired[baseline] = {
            "both_success": sum(a and b for a, b in comparisons),
            "adaptive_only_success": sum(a and not b for a, b in comparisons),
            "baseline_only_success": sum(b and not a for a, b in comparisons),
            "neither_success": sum(not a and not b for a, b in comparisons),
        }
    return {
        "files_checksum_verified": len(checksums),
        "prediction_error_rows_verified": len(windows),
        "replayed_episodes": len(episodes) + len(teachers),
        "replayed_actions": replayed_actions,
        "verified_first_steps": verified_first_steps,
        "verifier_mismatches": mismatches,
        "paired_success_counts": paired,
        "load_coverage": coverage,
        "load_coverage_fraction": float(np.mean([r["covered"] for r in coverage])),
        "physical_trials": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-faithful-verifier", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh audit output")
    result = audit(args.run)
    if args.require_faithful_verifier:
        assert not result["verifier_mismatches"], "Physics verification differs from execution"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    compact = {k: v for k, v in result.items() if k not in ("load_coverage", "verifier_mismatches")}
    compact["verifier_mismatch_count"] = len(result["verifier_mismatches"])
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
