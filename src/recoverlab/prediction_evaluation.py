"""Evaluate recursive state predictions against held-out, replay-verified Rapier paths."""

import gzip
import json
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from datasets import load_from_disk

from .cutting_benchmark import benchmark_cutting
from .experiment import collection_checksums, provenance, write_json
from .replay import replay_observations
from .simulator import ROOT
from .world_model import StateDynamics, persistence_step, state_errors


def phase(scenario, before, after):
    cut = scenario.get("damage_step")
    if cut is None:
        return "no_scheduled_cut"
    if before["step"] < cut <= after["step"]:
        return "crossing_scheduled_cut"
    return "after_scheduled_cut" if before["step"] >= cut else "before_scheduled_cut"


def window_errors(model, observations, episode, seed, horizons):
    rows = []
    actions = [row["action"] for row in episode["history"]]
    for start in range(len(actions)):
        available = min(max(horizons), len(actions) - start)
        predicted = observations[start]
        persistence = observations[start]
        velocity = observations[start]
        for offset, action in enumerate(actions[start : start + available], 1):
            predicted = model.step(predicted, action)
            persistence = persistence_step(persistence, action)
            velocity = persistence_step(velocity, action, velocity=True)
            if offset not in horizons:
                continue
            truth = observations[start + offset]
            conditioned = model.step(observations[start + offset - 1], action)
            for method, result in [
                ("recursive_model", predicted),
                ("persistence", persistence),
                ("constant_velocity", velocity),
                ("observed_one_step", conditioned),
            ]:
                rows.append(
                    {
                        "seed": seed,
                        "scenario_id": episode["scenario_id"],
                        "controller": episode["controller"],
                        "budget": episode["budget"],
                        "start": start,
                        "horizon": offset,
                        "method": method,
                        "common_start": available == max(horizons),
                        "phase": phase(episode["scenario"], observations[start], truth),
                        "errors": state_errors(result, truth),
                        "prediction": {
                            key: result[key]
                            for key in (
                                "position",
                                "angle",
                                "force",
                                "shape",
                                "connected",
                                "torn_cells",
                            )
                        },
                        "truth": {
                            key: truth[key]
                            for key in (
                                "position",
                                "angle",
                                "force",
                                "shape",
                                "connected",
                                "torn_cells",
                            )
                        },
                    }
                )
    return rows


def aggregate_drift(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["seed"], row["scenario_id"]].append(row["errors"])
    if not groups:
        return {"windows": 0, "scenarios": 0, "metrics": {}}
    metrics = {
        field: float(np.mean([np.mean([e[field] for e in errors]) for errors in groups.values()]))
        for field in rows[0]["errors"]
    }
    return {"windows": len(rows), "scenarios": len(groups), "metrics": metrics}


def summarize_drift(rows, horizons):
    result = []
    methods = ("recursive_model", "persistence", "constant_velocity", "observed_one_step")
    for horizon in horizons:
        for method in methods:
            selected = [
                row for row in rows if row["horizon"] == horizon and row["method"] == method
            ]
            result.append(
                {
                    "horizon": horizon,
                    "method": method,
                    "all_starts": aggregate_drift(selected),
                    "common_starts": aggregate_drift(
                        [row for row in selected if row["common_start"]]
                    ),
                    "phases": {
                        name: aggregate_drift([row for row in selected if row["phase"] == name])
                        for name in sorted({r["phase"] for r in rows})
                    },
                }
            )
    return result


def evaluate_rapier(suite, output, config):
    output.mkdir()
    rows, examples, sources = [], [], []
    for seed in config["seeds"]:
        run = suite / f"seed-{seed}"
        manifest = json.loads((run / "manifest.json").read_text())
        if collection_checksums(run, "train") != json.loads(
            (run / "checksums-train.json").read_text()
        ):
            raise ValueError("Training collection checksum mismatch")
        dataset = load_from_disk(str(run / "transitions-train"))
        definitions = json.loads((run / "scenarios.json").read_text())
        training_ids = {s["id"] for s in definitions["train"]}
        if set(dataset["scenario_id"]) != training_ids or set(dataset["split"]) != {"train"}:
            raise ValueError("Training split membership mismatch")
        with gzip.open(
            ROOT / f"results/validation-02/seed-{seed}/episodes.json.gz", "rt"
        ) as source:
            archived = json.load(source)
        episodes = json.loads((run / "episodes.json").read_text())
        if episodes != archived:
            raise ValueError("Local evaluation episodes differ from frozen archive")
        if any(e["scenario_id"] not in {s["id"] for s in definitions["test"]} for e in episodes):
            raise ValueError("Non-test trajectory entered evaluation")
        model = StateDynamics(
            seed, **{k: config[k] for k in ("trees", "min_samples_leaf", "max_depth")}
        ).fit(dataset)
        joblib.dump(model, output / f"state-model-{seed}.joblib")
        sources.append(manifest)
        for episode in episodes:
            observations = replay_observations(run, episode)
            rows.extend(window_errors(model, observations, episode, seed, config["horizons"]))
            if (
                seed == config["seeds"][0]
                and episode["scenario_id"] == "test-001"
                and episode["controller"] == "compatible_retrieval"
                and episode["budget"] == 3
            ):
                predictions = model.rollout(
                    observations[0], [h["action"] for h in episode["history"]]
                )
                examples.append(
                    {
                        "seed": seed,
                        "episode": episode,
                        "actual": observations,
                        "predicted": [observations[0], *predictions],
                    }
                )
        print(f"drift seed={seed}: {len(episodes)} replay-verified episodes", flush=True)
    write_json(output / "windows.json", rows)
    write_json(output / "examples.json", examples)
    summary = {
        "sources": sources,
        "config": config,
        "evidence_domain": "simulation_prediction",
        "physical_trials": 0,
        "distinct_test_scenarios": len({(r["seed"], r["scenario_id"]) for r in rows}),
        "controller_episodes": len(
            {(r["seed"], r["scenario_id"], r["controller"], r["budget"]) for r in rows}
        ),
        "aggregation": "Average windows within seed/scenario, then average scenarios",
        "rows": summarize_drift(rows, config["horizons"]),
        "per_seed": {
            str(seed): summarize_drift([r for r in rows if r["seed"] == seed], config["horizons"])
            for seed in config["seeds"]
        },
    }
    write_json(output / "summary.json", summary)
    return summary


def evaluate(config, suite, reference, output):
    suite, output = Path(suite), Path(output)
    if output.exists():
        raise FileExistsError("Use a fresh prediction evaluation directory")
    if config["rapier"]["horizons"] != [1, 2, 4, 8] or config["disect"]["forecast_horizon_s"] <= 0:
        raise ValueError("Invalid frozen evaluation configuration")
    output.mkdir(parents=True)
    manifest = provenance(config)
    write_json(output / "manifest.json", manifest)
    rapier = evaluate_rapier(suite, output / "rapier", config["rapier"])
    cutting = benchmark_cutting(reference, output / "disect", config["disect"], config["seed"])
    summary = {
        "provenance": manifest,
        "rapier_controller_episodes": rapier["controller_episodes"],
        "rapier_test_scenarios": rapier["distinct_test_scenarios"],
        "disect_recordings": cutting["source_recordings"],
        "disect_recording_limit_cases": cutting["recording_limit_cases"],
        "disect_counterfactual_physics": False,
        "physical_trials": 0,
    }
    write_json(output / "summary.json", summary)
    return summary
