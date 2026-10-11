"""Widen an unsafe learned shortlist instead of confusing it with infeasibility."""

import json
import time
from pathlib import Path

import joblib

from .damage_study import (
    definitions,
    evaluate_sequences,
    planning_decision,
    run_episode,
    save_gzip,
    summarize_study,
)
from .experiment import provenance, write_json
from .learning import cost
from .simulator import Simulator, binary_digest, worker_for_run

PLANNERS = (
    "adaptive_verification",
    "progressive_verification",
    "always_three_verification",
    "physics_eleven",
)


def progressive_decision(sim, observation, previous, planner, models, config, *, evaluator=None):
    if planner != "progressive_verification":
        raise ValueError(f"Unknown progressive planner: {planner}")
    started = time.perf_counter()
    args = (sim, observation, previous, "adaptive_verification", models, config)
    action, details = (
        planning_decision(*args)
        if evaluator is None
        else planning_decision(*args, evaluator=evaluator)
    )
    details["widening_batches"] = 0
    if action == "stop" and details["rollouts"]:
        budget = config["verification_budget"]
        remaining = details["ranked_sequences"][budget:]
        for offset in range(0, len(remaining), budget):
            candidates = (evaluate_sequences if evaluator is None else evaluator)(
                sim, remaining[offset : offset + budget]
            )
            details["widening_batches"] += 1
            details["rollouts"] += len(candidates)
            details["planning_physics_steps"] += sum(
                t["physics_steps"] for c in candidates for t in c["transitions"]
            )
            details["verified_candidates"].extend(candidates)
            safe = [c for c in candidates if c["observation"]["outcome"] != "force_violation"]
            if safe:
                action = min(safe, key=lambda c: cost(c["observation"]))["actions"][0]
                break
    details["planning_ms"] = (time.perf_counter() - started) * 1000
    return action, details


def run(config, parent, output):
    parent, output = Path(parent), Path(output)
    if output.exists():
        raise FileExistsError("Progressive study outputs are immutable")
    if (
        not isinstance(config.get("seed_pairs"), list)
        or len(config["seed_pairs"]) != 2
        or any(
            not isinstance(p, list) or len(p) != 2 or any(type(s) is not int or s < 0 for s in p)
            for p in config["seed_pairs"]
        )
        or len({p[0] for p in config["seed_pairs"]}) != 2
    ):
        raise ValueError("Two distinct scenario/model seed pairs required")
    parent_manifest = json.loads((parent / "manifest.json").read_text())
    settings = parent_manifest["config"]
    if any(model_seed not in settings["seeds"] for _, model_seed in config["seed_pairs"]):
        raise ValueError("Unknown frozen model seed")
    if {p[0] for p in config["seed_pairs"]} & {*settings["seeds"], 97, 131, 173, 211, 257}:
        raise ValueError("Evaluation scenarios must use fresh seeds")
    checksums = json.loads((parent / "checksums.json").read_text())
    for name, digest in checksums.items():
        if binary_digest(parent / name) != digest:
            raise ValueError(f"Frozen parent checksum mismatch: {name}")
    worker = worker_for_run(parent_manifest)
    manifest = provenance(config)
    if manifest["worker_sha256"] != parent_manifest["worker_sha256"]:
        raise ValueError("Progressive comparison requires the same corrected worker")
    output.mkdir(parents=True)
    write_json(
        output / "manifest.json",
        {**manifest, "parent_manifest": parent_manifest, "parent_checksums": checksums},
    )
    write_json(
        output / "scenarios.json",
        {str(s): definitions(settings, s)["test"] for s, _ in config["seed_pairs"]},
    )
    episodes = []
    with Simulator(worker) as sim:
        for seed, model_seed in config["seed_pairs"]:
            model_file = parent / f"seed-{model_seed}/damage_branches.joblib"
            model = joblib.load(model_file)
            for scenario in definitions(settings, seed)["test"]:
                for planner in PLANNERS:
                    episode = run_episode(
                        sim,
                        scenario,
                        seed,
                        planner,
                        {"damage_branches": model},
                        settings,
                        decider=progressive_decision
                        if planner == "progressive_verification"
                        else planning_decision,
                    )
                    episode["model_seed"] = model_seed
                    episodes.append(episode)
                    save_gzip(
                        output / f"episode-{seed}-{scenario['id']}-{planner}.json.gz", episode
                    )
                    print(
                        f"progressive study {seed} {scenario['id']} {planner}: "
                        f"{episode['outcome']}",
                        flush=True,
                    )
    save_gzip(output / "episodes.json.gz", episodes)
    summary = summarize_study([], episodes, {}, planners=PLANNERS)["controllers"]
    summary["progressive_verification"]["widened_decisions"] = sum(
        h["decision"]["widening_batches"] > 0
        for e in episodes
        if e["planner"] == "progressive_verification"
        for h in e["history"]
    )
    write_json(output / "summary.json", summary)
    write_json(
        output / "checksums.json",
        {
            str(p.relative_to(output)): binary_digest(p)
            for p in sorted(output.iterdir())
            if p.is_file()
        },
    )
    return summary
