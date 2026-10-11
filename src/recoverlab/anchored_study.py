"""Compare anchored predictions and exact prefix sharing on untouched scenarios."""

import json
import time
from pathlib import Path

import joblib
from datasets import Dataset

from .anchored_model import AnchoredDynamics
from .controllers import SEQUENCES
from .damage_study import (
    definitions,
    drift,
    planning_decision,
    run_episode,
    save_gzip,
    summarize_study,
)
from .experiment import provenance, write_json
from .learning import cost
from .progressive_study import progressive_decision
from .simulator import Simulator, binary_digest

PLANNERS = (
    "physics_eleven",
    "shared_physics_eleven",
    "progressive_verification",
    "anchored_progressive",
    "damage_branches",
    "anchored_branches",
)
PREDICTORS = (
    "delta_model",
    "command_following",
    "residual_model",
    "damage_branches",
    "anchored_branches",
)


def decision(sim, observation, previous, planner, models, config):
    if planner == "shared_physics_eleven":
        started = time.perf_counter()
        result = sim.evaluate_shared(SEQUENCES)
        candidates = result["candidates"]
        safe = [c for c in candidates if c["observation"]["outcome"] != "force_violation"]
        action = min(safe, key=lambda c: cost(c["observation"]))["actions"][0] if safe else "stop"
        logical_steps = sum(t["physics_steps"] for c in candidates for t in c["transitions"])
        return action, {
            "rollouts": len(candidates),
            "planning_physics_steps": result["computed_physics_steps"],
            "logical_physics_steps": logical_steps,
            "computed_actions": result["computed_actions"],
            "cache_hits": result["cache_hits"],
            "worker_elapsed_ms": result["worker_elapsed_ms"],
            "trigger": [],
            "verified_candidates": candidates,
            "planning_ms": (time.perf_counter() - started) * 1000,
        }
    if planner not in PLANNERS:
        raise ValueError(f"Unknown anchored-study planner: {planner}")
    anchored = planner.startswith("anchored_")
    active_models = (
        {**models, "damage_branches": models["anchored_branches"]} if anchored else models
    )
    if planner in ("progressive_verification", "anchored_progressive"):
        return progressive_decision(
            sim, observation, previous, "progressive_verification", active_models, config
        )
    return planning_decision(
        sim,
        observation,
        previous,
        "damage_branches" if anchored else planner,
        active_models,
        config,
    )


def summarize_results(windows, episodes, calibration):
    result = summarize_study(
        windows, episodes, calibration, planners=PLANNERS, prediction_methods=PREDICTORS
    )
    paired = {}
    for episode in episodes:
        paired.setdefault((episode["seed"], episode["scenario_id"]), {})[episode["planner"]] = (
            episode
        )
    equal = 0
    for group in paired.values():
        full, shared = group["physics_eleven"], group["shared_physics_eleven"]
        same = full["outcome"] == shared["outcome"] and [
            (e["action"], e["after"]) for e in full["history"]
        ] == [(e["action"], e["after"]) for e in shared["history"]]
        equal += same
    result["exact_search"] = {
        "paired_tasks": len(paired),
        "identical_action_and_state_paths": equal,
        "all_paths_equal": equal == len(paired),
    }
    return result


def run(config, parent, output):
    parent, output = Path(parent), Path(output)
    if output.exists():
        raise FileExistsError("Anchored study outputs are immutable")
    pairs = config.get("seed_pairs", [])
    if (
        not isinstance(pairs, list)
        or not pairs
        or any(not isinstance(p, list) or len(p) != 2 for p in pairs)
        or any(type(s) is not int or s < 0 for p in pairs for s in p)
        or len({p[0] for p in pairs}) != len(pairs)
        or config.get("horizons") != [1, 2, 4, 8]
    ):
        raise ValueError("Distinct fresh scenario/model seed pairs and fixed horizons required")
    parent_manifest = json.loads((parent / "manifest.json").read_text())
    settings = parent_manifest["config"]
    if any(m not in settings["seeds"] for _, m in pairs):
        raise ValueError("Unknown training seed")
    if {s for s, _ in pairs} & {97, 131, 173, 211, 257, 307, 401, 503, 601}:
        raise ValueError("Held-out scenarios must use untouched seeds")
    checksums = json.loads((parent / "checksums.json").read_text())
    for name, digest in checksums.items():
        if binary_digest(parent / name) != digest:
            raise ValueError(f"Parent checksum mismatch: {name}")
    tasks = {
        str(seed): definitions({**settings, "cut_steps": config["cut_steps"]}, seed)["test"]
        for seed, _ in pairs
    }
    manifest = provenance(config)
    if manifest["git_dirty"]:
        raise ValueError("Commit the frozen source before evaluation")
    output.mkdir(parents=True)
    write_json(
        output / "manifest.json",
        {**manifest, "parent_manifest": parent_manifest, "parent_checksums": checksums},
    )
    write_json(output / "scenarios.json", tasks)
    models_by_seed, calibration = {}, {}
    for model_seed in sorted({m for _, m in pairs}):
        source, destination = parent / f"seed-{model_seed}", output / f"seed-{model_seed}"
        destination.mkdir()
        training = Dataset.load_from_disk(str(source / "transitions-train"))
        cal = Dataset.load_from_disk(str(source / "transitions-calibration"))
        model = AnchoredDynamics(
            model_seed, **{k: settings[k] for k in ("trees", "min_samples_leaf", "max_depth")}
        ).fit(training)
        calibration[str(model_seed)] = model.calibrate(cal, settings["calibration_quantile"])
        joblib.dump(model, destination / "anchored_branches.joblib")
        models_by_seed[model_seed] = {
            name: joblib.load(source / f"{name}.joblib")
            for name in ("delta_model", "residual_model", "damage_branches")
        }
        models_by_seed[model_seed]["anchored_branches"] = model
        print(f"anchored model {model_seed}: fit and calibration complete", flush=True)
    episodes, windows = [], []
    with Simulator() as sim:
        for seed, model_seed in pairs:
            models = models_by_seed[model_seed]
            teachers = []
            for index, scenario in enumerate(tasks[str(seed)]):
                # Rotate execution order to reduce systematic timing-order bias.
                planners = PLANNERS[index % len(PLANNERS) :] + PLANNERS[: index % len(PLANNERS)]
                for planner in planners:
                    episode = run_episode(
                        sim, scenario, seed, planner, models, settings, decider=decision
                    )
                    episode["model_seed"] = model_seed
                    episodes.append(episode)
                    if planner == "physics_eleven":
                        teachers.append(episode)
                    save_gzip(
                        output / f"episode-{seed}-{scenario['id']}-{planner}.json.gz", episode
                    )
                    print(
                        f"anchored study {seed} {scenario['id']} {planner}: {episode['outcome']}",
                        flush=True,
                    )
            print(f"drift {seed}: fixed full-search trajectories", flush=True)
            seed_windows = drift(
                models,
                teachers,
                config["horizons"],
                branch_models={
                    name: models[name] for name in ("damage_branches", "anchored_branches")
                },
            )
            save_gzip(output / f"windows-{seed}.json.gz", seed_windows)
            windows.extend(seed_windows)
    save_gzip(output / "windows.json.gz", windows)
    save_gzip(output / "episodes.json.gz", episodes)
    summary = summarize_results(windows, episodes, calibration)
    write_json(output / "summary.json", summary)
    write_json(
        output / "checksums.json",
        {
            str(p.relative_to(output)): binary_digest(p)
            for p in sorted(output.rglob("*"))
            if p.is_file()
        },
    )
    return summary
