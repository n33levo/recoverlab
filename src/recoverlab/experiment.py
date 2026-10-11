"""Collect disjoint scenarios, train on transitions, and evaluate actual closed-loop outcomes."""

import hashlib
import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path

import faiss
import joblib
import numpy as np
from datasets import Dataset, load_from_disk

from .controllers import CONTROLLERS, evaluate_episode
from .learning import Dynamics, Memory, cost, features, targets
from .simulator import ROOT, Simulator, archive_worker, binary_digest

TEACHER_SEQUENCES = [
    ["pull", "pull"],
    ["peel_left", "pull"],
    ["peel_right", "pull"],
    ["peel_left", "peel_left"],
    ["peel_right", "peel_right"],
]


def write_json(path, value):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def scenarios(config):
    validate_config(config)
    result = {}
    offsets = {"train": 1000, "calibration": 2000, "test": 3000}
    for split in offsets:
        rng = np.random.default_rng(config["seed"] + offsets[split])
        rows = []
        for i in range(config["counts"][split]):
            length = float(rng.choice(config["lengths"][split]))
            weak_side = i % 2
            weakness = [1.0, 1.0]
            weakness[weak_side] = float(rng.uniform(0.5, 0.9))
            rows.append(
                {
                    "id": f"{split}-{i:03d}",
                    "split": split,
                    "parameters": {
                        "length": length,
                        "thickness": float(rng.uniform(0.055, 0.085)),
                        "young_modulus": float(rng.uniform(1200, 2200)),
                        "tear_strain": float(rng.uniform(0.10, 0.20)),
                        "weakness": weakness,
                        "force_limit": float(rng.uniform(*config["force_limits"])),
                        "max_steps": 24,
                        "damage_step": 3 if i % 3 != 0 else None,
                        "damage_side": weak_side,
                    },
                }
            )
        result[split] = rows
    ids = [r["id"] for rows in result.values() for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Scenario IDs must be disjoint")
    signatures = [
        json.dumps(r["parameters"], sort_keys=True) for rows in result.values() for r in rows
    ]
    if len(set(signatures)) != len(signatures):
        raise ValueError("Scenario configurations must be disjoint")
    return result


def validate_config(config):
    if not isinstance(config, dict):
        raise ValueError("Experiment configuration must be an object")
    splits = ("train", "calibration", "test")
    if type(config.get("seed")) is not int or config["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    if any(
        type(config.get("counts", {}).get(s)) is not int or config["counts"][s] < 1 for s in splits
    ):
        raise ValueError("Every split requires a positive integer scenario count")
    lengths = config.get("lengths", {})
    for split in splits:
        values = lengths.get(split)
        if (
            not isinstance(values, list)
            or not values
            or any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not np.isfinite(v)
                or not 0.3 <= v <= 1.5
                for v in values
            )
        ):
            raise ValueError("Each split needs finite lengths between 0.3 and 1.5")
    if any(
        set(lengths[a]) & set(lengths[b]) for i, a in enumerate(splits) for b in splits[i + 1 :]
    ):
        raise ValueError("Training, calibration, and test lengths must be disjoint")
    limits = config.get("force_limits")
    if (
        not isinstance(limits, list)
        or len(limits) != 2
        or any(
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not np.isfinite(v)
            or not 0.01 <= v <= 1000
            for v in limits
        )
        or limits[0] > limits[1]
    ):
        raise ValueError("force_limits must be ordered, finite, and between 0.01 and 1000")
    budgets = config.get("planning_budgets", [config.get("planning_budget", 3)])
    if (
        not isinstance(budgets, list)
        or not budgets
        or any(type(b) is not int or not 1 <= b <= 6 for b in budgets)
        or len(set(budgets)) != len(budgets)
    ):
        raise ValueError("Planning budgets must be distinct integers between 1 and 6")
    return budgets


def collection_checksums(output, split):
    directory = output / f"transitions-{split}"
    paths = sorted(directory.glob("data-*.arrow"))
    paths.extend([directory / "state.json", directory / "dataset_info.json"])
    paths.append(output / f"memory-{split}.json")
    return {str(p.relative_to(output)): binary_digest(p) for p in paths}


def transition_row(scenario, before, action, after):
    return {
        "scenario_id": scenario["id"],
        "split": scenario["split"],
        "before": before,
        "action": action,
        "after": after,
        "features": features(before, action).tolist(),
        "targets": targets(before, after).tolist(),
    }


def collect(scenario_list):
    rows, memories, episodes = [], [], []
    with Simulator() as sim:
        for scenario in scenario_list:
            observation = sim.reset(scenario["parameters"])
            history = []
            while not observation["done"]:
                candidates = sim.evaluate(TEACHER_SEQUENCES)
                for candidate in candidates:
                    before = observation
                    for action, transition in zip(
                        candidate["actions"], candidate["transitions"], strict=False
                    ):
                        after = transition["observation"]
                        rows.append(transition_row(scenario, before, action, after))
                        before = after
                safe = [c for c in candidates if c["observation"]["outcome"] != "force_violation"]
                action = (
                    min(safe, key=lambda c: cost(c["observation"]))["actions"][0]
                    if safe
                    else "stop"
                )
                transition = sim.step(action)
                history.append(
                    {"before": observation, "action": action, "after": transition["observation"]}
                )
                observation = transition["observation"]
            if observation["outcome"] == "success":
                for i, entry in enumerate(history):
                    continuation = [h["action"] for h in history[i : i + 2]]
                    if len(continuation) == 2:
                        memories.append(
                            {
                                "scenario_id": scenario["id"],
                                "before": entry["before"],
                                "actions": continuation,
                            }
                        )
            episodes.append(
                {
                    "scenario_id": scenario["id"],
                    "outcome": observation["outcome"],
                    "steps": len(history),
                    "torn_cells": observation["torn_cells"],
                }
            )
            print(
                f"collect {scenario['id']}: {observation['outcome']} ({len(history)} actions)",
                flush=True,
            )
    return Dataset.from_list(rows), memories, episodes


def provenance(config):
    source_files = sorted(
        [*ROOT.glob("src/**/*.py"), *ROOT.glob("sim/*.rs"), *ROOT.glob("scripts/*.py")]
    )
    source_digest = hashlib.sha256()
    for file in source_files:
        source_digest.update(str(file.relative_to(ROOT)).encode())
        source_digest.update(file.read_bytes())
    return {
        "config": config,
        "worker_sha256": archive_worker(),
        "source_sha256": source_digest.hexdigest(),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "versions": {
            p: importlib.metadata.version(p)
            for p in ("datasets", "numpy", "pyarrow", "scikit-learn")
        },
        "faiss": {"version": faiss.__version__, "compile_options": faiss.get_compile_options()},
        "sources": json.loads((ROOT / ".deps/sources.json").read_text()),
    }


def aggregate(episodes):
    summary = {}
    for controller in CONTROLLERS:
        rows = [e for e in episodes if e["controller"] == controller]
        n = len(rows)
        counts = {
            outcome: sum(e["outcome"] == outcome for e in rows)
            for outcome in ("success", "force_violation", "stopped", "timeout")
        }
        summary[controller] = {
            "n": n,
            **counts,
            "success_rate": counts["success"] / n,
            "mean_episode_ms": float(np.mean([e["episode_ms"] for e in rows])),
            "mean_planning_ms": float(np.mean([e["planning_ms"] for e in rows])),
            "mean_rollouts": float(np.mean([e["rollouts"] for e in rows])),
            "mean_planning_physics_steps": float(
                np.mean([e["planning_physics_steps"] for e in rows])
            ),
            "incompatible_returned": sum(e["incompatible_returned"] for e in rows),
            "p95_decision_ms": float(
                np.quantile(
                    [h["decision"]["planning_ms"] for e in rows for h in e["history"]], 0.95
                )
            ),
        }
    return summary


def run(config, output, *, resume=False):
    faiss.omp_set_num_threads(1)
    output = Path(output)
    budgets = validate_config(config)
    if (output / "summary.json").exists():
        raise FileExistsError("Completed runs are immutable; use a new output directory")
    manifest = provenance(config)
    if output.exists():
        if not resume:
            raise FileExistsError(f"{output} already exists; choose a new run or pass --resume")
        previous = json.loads((output / "manifest.json").read_text())
        for field in (
            "config",
            "worker_sha256",
            "source_sha256",
            "versions",
            "python",
            "platform",
            "faiss",
            "sources",
        ):
            if previous.get(field) != manifest[field]:
                raise ValueError(f"Cannot resume with changed {field}")
        # Preserve the provenance of the original run, not a later documentation commit.
        manifest = previous
    else:
        output.mkdir(parents=True)
        write_json(output / "manifest.json", manifest)
    definitions = scenarios(config)
    write_json(output / "scenarios.json", definitions)
    data = {}
    for split, rows in definitions.items():
        destination = output / f"transitions-{split}"
        completion = output / f"collection-{split}.json"
        if completion.exists():
            checksums = json.loads((output / f"checksums-{split}.json").read_text())
            if checksums != collection_checksums(output, split):
                raise ValueError(f"Cached {split} collection checksum mismatch")
            data[split] = load_from_disk(str(destination))
            continue
        dataset, memories, episodes = collect(rows)
        dataset.save_to_disk(str(destination))
        write_json(output / f"memory-{split}.json", memories)
        write_json(output / f"checksums-{split}.json", collection_checksums(output, split))
        write_json(completion, episodes)
        data[split] = dataset
    train_memory = json.loads((output / "memory-train.json").read_text())
    training_ids = {s["id"] for s in definitions["train"]}
    if any(row["scenario_id"] not in training_ids for row in train_memory):
        raise ValueError("Non-training scenario leaked into memory")
    model = Dynamics(config["seed"]).fit(data["train"])
    model.calibrate(data["calibration"])
    joblib.dump(model, output / "dynamics.joblib")
    memory = Memory(train_memory)
    model_report = model.metrics(data["test"])
    write_json(output / "model.json", model_report)
    episodes = []
    checkpoints = output / "evaluations"
    checkpoints.mkdir(exist_ok=True)
    with Simulator() as sim:
        for scenario_index, scenario in enumerate(definitions["test"]):
            # Rotate run order to distribute warm-up and thermal effects between controllers.
            controllers = np.roll(CONTROLLERS, scenario_index % len(CONTROLLERS))
            for budget in budgets:
                for controller in controllers:
                    checkpoint = checkpoints / f"{scenario['id']}-b{budget}-{controller}.json"
                    if checkpoint.exists():
                        episode = json.loads(checkpoint.read_text())
                        if any(
                            episode.get(k) != v
                            for k, v in {
                                "scenario_id": scenario["id"],
                                "scenario": scenario["parameters"],
                                "controller": str(controller),
                                "budget": budget,
                            }.items()
                        ):
                            raise ValueError(
                                f"Evaluation checkpoint identity mismatch: {checkpoint}"
                            )
                        episodes.append(episode)
                        continue
                    episode = evaluate_episode(
                        sim,
                        scenario["parameters"],
                        str(controller),
                        config["seed"] + scenario_index,
                        model=model,
                        memory=memory,
                        budget=budget,
                    )
                    episode.update(
                        scenario_id=scenario["id"], scenario=scenario["parameters"], budget=budget
                    )
                    write_json(checkpoint, episode)
                    episodes.append(episode)
                    print(
                        f"evaluate {scenario['id']} {controller} "
                        f"budget={budget}: {episode['outcome']}",
                        flush=True,
                    )
    write_json(output / "episodes.json", episodes)
    summary = {
        "controllers": {
            str(b): aggregate([e for e in episodes if e["budget"] == b]) for b in budgets
        },
        "model": model_report,
        "training_transitions": len(data["train"]),
        "memory_continuations": len(train_memory),
        "evaluation_provenance": manifest,
    }
    write_json(output / "summary.json", summary)
    return summary
