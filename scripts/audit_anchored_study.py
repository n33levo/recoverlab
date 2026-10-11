"""Independently replay the frozen study and check every exact-search candidate."""

import argparse
import gzip
import hashlib
import json
import subprocess
from pathlib import Path

import joblib
from datasets import Dataset

from recoverlab.anchored_study import PLANNERS, PREDICTORS, summarize_results
from recoverlab.damage_study import definitions, drift
from recoverlab.experiment import write_json
from recoverlab.learning import cost
from recoverlab.prediction_evaluation import phase
from recoverlab.simulator import ROOT, Simulator, binary_digest, worker_for_run
from recoverlab.world_model import state_errors


def load(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def comparable(candidate):
    return {
        **candidate,
        "transitions": [
            {key: value for key, value in t.items() if key != "simulation_ms"}
            for t in candidate["transitions"]
        ],
    }


def verify_source(manifest):
    assert not manifest["git_dirty"]
    source = hashlib.sha256()
    names = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", manifest["git_commit"]], cwd=ROOT, text=True
    ).splitlines()
    for name in sorted(names):
        if (name.startswith(("src/", "scripts/")) and name.endswith(".py")) or (
            name.startswith("sim/") and name.endswith(".rs")
        ):
            source.update(name.encode())
            source.update(
                subprocess.check_output(
                    ["git", "show", f"{manifest['git_commit']}:{name}"], cwd=ROOT
                )
            )
    assert source.hexdigest() == manifest["source_sha256"]


def audit(run, parent):
    manifest = json.loads((run / "manifest.json").read_text())
    verify_source(manifest)
    for name, digest in json.loads((run / "checksums.json").read_text()).items():
        assert binary_digest(run / name) == digest, name
    for name, digest in manifest["parent_checksums"].items():
        assert binary_digest(parent / name) == digest, name
    config = manifest["config"]
    settings = manifest["parent_manifest"]["config"]
    scenarios = json.loads((run / "scenarios.json").read_text())
    assert scenarios == {
        str(seed): definitions({**settings, "cut_steps": config["cut_steps"]}, seed)["test"]
        for seed, _ in config["seed_pairs"]
    }
    episodes, windows = load(run / "episodes.json.gz"), load(run / "windows.json.gz")
    tasks = {(int(s), t["id"]): t for s, rows in scenarios.items() for t in rows}
    by_key = {(e["seed"], e["scenario_id"], e["planner"]): e for e in episodes}
    assert len(by_key) == len(episodes) == len(tasks) * len(PLANNERS)
    assert set(by_key) == {(s, t, p) for s, t in tasks for p in PLANNERS}
    summary = json.loads((run / "summary.json").read_text())
    assert summary == summarize_results(windows, episodes, summary["calibration"])
    assert summary["exact_search"]["all_paths_equal"]
    window_keys = set()
    for row in windows:
        key = (row["seed"], row["scenario_id"], row["start"], row["horizon"], row["method"])
        assert key not in window_keys
        window_keys.add(key)
        assert row["method"] in PREDICTORS and row["horizon"] in config["horizons"]
        teacher = by_key[row["seed"], row["scenario_id"], "physics_eleven"]
        history = teacher["history"]
        truth = history[row["start"] + row["horizon"] - 1]["after"]
        assert row["truth"] == truth
        assert row["errors"] == state_errors(row["prediction"], truth)
        assert row["common_start"] == (len(history) - row["start"] >= max(config["horizons"]))
        assert row["phase"] == phase(teacher["scenario"], history[row["start"]]["before"], truth)
    expected_windows = {
        (e["seed"], e["scenario_id"], start, h, method)
        for e in episodes
        if e["planner"] == "physics_eleven"
        for start in range(len(e["history"]))
        for h in config["horizons"]
        if start + h <= len(e["history"])
        for method in PREDICTORS
    }
    assert window_keys == expected_windows
    for model_seed in sorted({m for _, m in config["seed_pairs"]}):
        model = joblib.load(run / f"seed-{model_seed}/anchored_branches.joblib")
        cal = Dataset.load_from_disk(str(parent / f"seed-{model_seed}/transitions-calibration"))
        assert (
            model.calibrate(cal, settings["calibration_quantile"])
            == summary["calibration"][str(model_seed)]
        )
        models = {
            name: joblib.load(parent / f"seed-{model_seed}/{name}.joblib")
            for name in ("delta_model", "residual_model", "damage_branches")
        }
        for seed, fitted_seed in config["seed_pairs"]:
            if fitted_seed != model_seed:
                continue
            teachers = [
                e for e in episodes if e["seed"] == seed and e["planner"] == "physics_eleven"
            ]
            reproduced = drift(
                models,
                teachers,
                config["horizons"],
                branch_models={
                    "damage_branches": models["damage_branches"],
                    "anchored_branches": model,
                },
            )
            assert reproduced == [r for r in windows if r["seed"] == seed]
    actions, first_steps, compared, shared_decisions = 0, 0, 0, 0
    with Simulator(worker_for_run(manifest)) as sim:
        for episode in episodes:
            assert (
                episode["scenario"] == tasks[episode["seed"], episode["scenario_id"]]["parameters"]
            )
            before = sim.reset(episode["scenario"])
            for entry in episode["history"]:
                assert before == entry["before"]
                details = entry["decision"]
                candidates = details.get("verified_candidates", [])
                if episode["planner"] == "shared_physics_eleven":
                    full = by_key[episode["seed"], episode["scenario_id"], "physics_eleven"]
                    independent = full["history"][before["step"]]["decision"]["verified_candidates"]
                    assert [comparable(c) for c in candidates] == [
                        comparable(c) for c in independent
                    ]
                    reproduced = sim.evaluate_shared([c["actions"] for c in candidates])
                    assert [comparable(c) for c in reproduced["candidates"]] == [
                        comparable(c) for c in candidates
                    ]
                    unique = {}
                    for c in candidates:
                        for offset, t in enumerate(c["transitions"], 1):
                            prefix = tuple(c["actions"][:offset])
                            assert (
                                unique.setdefault(prefix, t["physics_steps"]) == t["physics_steps"]
                            )
                    assert (
                        sum(unique.values())
                        == details["planning_physics_steps"]
                        == reproduced["computed_physics_steps"]
                    )
                    assert (
                        len(unique) == details["computed_actions"] == reproduced["computed_actions"]
                    )
                    assert (
                        sum(t["physics_steps"] for c in candidates for t in c["transitions"])
                        == details["logical_physics_steps"]
                    )
                    compared += len(candidates)
                    shared_decisions += 1
                if candidates:
                    safe = [
                        c for c in candidates if c["observation"]["outcome"] != "force_violation"
                    ]
                    selected = (
                        min(safe, key=lambda c: cost(c["observation"]))["actions"][0]
                        if safe
                        else "stop"
                    )
                    # Progressive widening selects the first safe batch, not the global minimum.
                    if episode["planner"] in ("physics_eleven", "shared_physics_eleven"):
                        assert selected == entry["action"]
                actual = sim.step(entry["action"])["observation"]
                assert actual == entry["after"]
                actions += 1
                matching = [c for c in candidates if c["actions"][0] == entry["action"]]
                if matching:
                    predicted = matching[0]["transitions"][0]["observation"]
                    for key in (
                        "force",
                        "position",
                        "angle",
                        "simulation_time",
                        "gripper_position",
                        "gripper_angle",
                    ):
                        assert predicted[key] == actual[key]
                    cut = episode["scenario"]["damage_step"]
                    if cut is None or not before["step"] < cut <= actual["step"]:
                        assert predicted == actual
                    first_steps += 1
                before = actual
            assert before["outcome"] == episode["outcome"] and before["done"]
    return {
        "tasks": len(tasks),
        "replayed_episodes": len(episodes),
        "replayed_actions": actions,
        "checked_prediction_rows": len(windows),
        "reproduced_prediction_rows": len(windows),
        "shared_decisions": shared_decisions,
        "compared_candidates": compared,
        "verified_first_steps": first_steps,
        "verifier_mismatches": 0,
        "physical_trials": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--parent", type=Path, default=Path("runs/damage-02"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Audit outputs are immutable")
    result = audit(args.run, args.parent)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
