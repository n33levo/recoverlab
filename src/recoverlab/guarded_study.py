"""Require an exact first-action check even when a learned risk trigger is quiet."""

import json
import time
from pathlib import Path

import joblib

from .anchored_study import decision as anchored_decision
from .damage_study import definitions, run_episode, save_gzip, summarize_study
from .experiment import provenance, write_json
from .learning import cost
from .progressive_study import progressive_decision
from .simulator import Simulator, binary_digest

PLANNERS = (
    "progressive_verification",
    "guarded_old_shared",
    "guarded_anchored_shared",
    "shared_physics_eleven",
)


def guarded_decision(sim, observation, previous, planner, models, config):
    if planner == "shared_physics_eleven":
        return anchored_decision(sim, observation, previous, planner, models, config)
    if planner == "progressive_verification":
        return progressive_decision(sim, observation, previous, planner, models, config)
    if planner not in ("guarded_old_shared", "guarded_anchored_shared"):
        raise ValueError(f"Unknown guarded planner: {planner}")
    started = time.perf_counter()
    counts = {"physics_steps": 0, "actions": 0, "cache_hits": 0}

    def evaluate(worker, sequences):
        result = worker.evaluate_shared(sequences)
        counts["physics_steps"] += result["computed_physics_steps"]
        counts["actions"] += result["computed_actions"]
        counts["cache_hits"] += result["cache_hits"]
        return result["candidates"]

    active = (
        {**models, "damage_branches": models["anchored_branches"]}
        if planner == "guarded_anchored_shared"
        else models
    )
    action, details = progressive_decision(
        sim, observation, previous, "progressive_verification", active, config, evaluator=evaluate
    )
    details.update(first_action_guard=False, guard_blocked=False)
    if details["rollouts"] == 0:
        candidate = evaluate(sim, [[action]])[0]
        details["first_action_guard"] = True
        details["rollouts"] = 1
        details["verified_candidates"] = [candidate]
        if candidate["observation"]["outcome"] == "force_violation":
            details["guard_blocked"] = True
            action = "stop"
            budget = config["verification_budget"]
            sequences = details["ranked_sequences"]
            for offset in range(0, len(sequences), budget):
                candidates = evaluate(sim, sequences[offset : offset + budget])
                details["rollouts"] += len(candidates)
                details["verified_candidates"].extend(candidates)
                details["widening_batches"] += 1
                safe = [c for c in candidates if c["observation"]["outcome"] != "force_violation"]
                if safe:
                    action = min(safe, key=lambda c: cost(c["observation"]))["actions"][0]
                    break
    details["logical_physics_steps"] = sum(
        t["physics_steps"] for c in details["verified_candidates"] for t in c["transitions"]
    )
    details["planning_physics_steps"] = counts["physics_steps"]
    details["computed_actions"] = counts["actions"]
    details["cache_hits"] = counts["cache_hits"]
    details["planning_ms"] = (time.perf_counter() - started) * 1000
    return action, details


def summarize(episodes):
    result = summarize_study([], episodes, {}, planners=PLANNERS)["controllers"]
    for planner in PLANNERS:
        decisions = [
            h["decision"] for e in episodes if e["planner"] == planner for h in e["history"]
        ]
        result[planner]["first_action_guards"] = sum(
            d.get("first_action_guard", False) for d in decisions
        )
        result[planner]["unsafe_actions_blocked"] = sum(
            d.get("guard_blocked", False) for d in decisions
        )
    return result


def run(config, original, anchored, output):
    original, anchored, output = Path(original), Path(anchored), Path(output)
    if output.exists():
        raise FileExistsError("Guarded evaluation outputs are immutable")
    pairs = config.get("seed_pairs")
    if (
        not isinstance(pairs, list)
        or not pairs
        or any(
            not isinstance(p, list) or len(p) != 2 or any(type(s) is not int or s < 0 for s in p)
            for p in pairs
        )
        or len({p[0] for p in pairs}) != len(pairs)
    ):
        raise ValueError("Distinct fresh seed pairs required")
    parent_manifest = json.loads((anchored / "manifest.json").read_text())
    settings = parent_manifest["parent_manifest"]["config"]
    used = {
        97,
        131,
        173,
        211,
        257,
        307,
        401,
        503,
        601,
        *[s for s, _ in parent_manifest["config"]["seed_pairs"]],
    }
    if any(s in used or m not in settings["seeds"] for s, m in pairs):
        raise ValueError("Use fresh scenarios and existing fitted models")
    parents = {}
    for name, path in (("original", original), ("anchored", anchored)):
        checksums = json.loads((path / "checksums.json").read_text())
        for file, digest in checksums.items():
            if binary_digest(path / file) != digest:
                raise ValueError(f"Parent checksum mismatch: {name}/{file}")
        parents[name] = checksums
    tasks = {
        str(s): definitions({**settings, "cut_steps": config["cut_steps"]}, s)["test"]
        for s, _ in pairs
    }
    manifest = provenance(config)
    if manifest["git_dirty"] or manifest["worker_sha256"] != parent_manifest["worker_sha256"]:
        raise ValueError("Commit source and retain the same evaluated worker")
    output.mkdir(parents=True)
    write_json(
        output / "manifest.json",
        {**manifest, "parent_manifest": parent_manifest, "parent_checksums": parents},
    )
    write_json(output / "scenarios.json", tasks)
    models = {
        m: {
            "damage_branches": joblib.load(original / f"seed-{m}/damage_branches.joblib"),
            "anchored_branches": joblib.load(anchored / f"seed-{m}/anchored_branches.joblib"),
        }
        for m in sorted({m for _, m in pairs})
    }
    episodes = []
    with Simulator() as sim:
        for seed, model in pairs:
            for index, scenario in enumerate(tasks[str(seed)]):
                planners = PLANNERS[index % len(PLANNERS) :] + PLANNERS[: index % len(PLANNERS)]
                for planner in planners:
                    episode = run_episode(
                        sim,
                        scenario,
                        seed,
                        planner,
                        models[model],
                        settings,
                        decider=guarded_decision,
                    )
                    episode["model_seed"] = model
                    episodes.append(episode)
                    save_gzip(
                        output / f"episode-{seed}-{scenario['id']}-{planner}.json.gz", episode
                    )
                    print(
                        f"guarded study {seed} {scenario['id']} {planner}: {episode['outcome']}",
                        flush=True,
                    )
    save_gzip(output / "episodes.json.gz", episodes)
    result = summarize(episodes)
    write_json(output / "summary.json", result)
    write_json(
        output / "checksums.json",
        {
            str(p.relative_to(output)): binary_digest(p)
            for p in sorted(output.iterdir())
            if p.is_file()
        },
    )
    return result
