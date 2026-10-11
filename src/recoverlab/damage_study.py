"""Fresh, frozen comparison of hybrid world models and their planning value."""

import gzip
import json
import time
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from datasets import Dataset

from .controllers import SEQUENCES, force_threshold_action
from .damage_model import DamageDynamics, Mode, ResidualDynamics, command_following_step
from .experiment import provenance, scenarios, write_json
from .learning import cost
from .prediction_evaluation import aggregate_drift, phase
from .simulator import ACTIONS, Simulator, binary_digest
from .world_model import StateDynamics, state_errors

PLANNERS = (
    "force_threshold",
    "delta_model",
    "residual_model",
    "damage_branches",
    "adaptive_verification",
    "always_three_verification",
    "physics_eleven",
)


def definitions(config, seed):
    rows = scenarios({**config, "seed": seed})
    steps = config["cut_steps"]
    if (
        not isinstance(steps, list)
        or not steps
        or any(type(s) is not int or not 1 <= s <= 24 for s in steps)
    ):
        raise ValueError("cut_steps must be integer actions within the episode")
    for scenarios_in_split in rows.values():
        for i, row in enumerate(scenarios_in_split):
            row["parameters"]["damage_step"] = None if i % 3 == 0 else steps[(i // 3) % len(steps)]
    return rows


def save_gzip(path, rows):
    with gzip.open(path, "wt") as stream:
        json.dump(rows, stream, allow_nan=False)


def evaluate_sequences(sim, sequences):
    # The worker caps each request at six independent branches.
    return [
        candidate
        for offset in range(0, len(sequences), 6)
        for candidate in sim.evaluate(sequences[offset : offset + 6])
    ]


def collect_teacher(scenario_list, seed, *, fitting):
    rows, episodes = [], []
    with Simulator() as sim:
        for scenario in scenario_list:
            before = sim.reset(scenario["parameters"])
            history = []
            while not before["done"]:
                if fitting:
                    for action, candidate in zip(
                        ACTIONS, sim.evaluate([[a] for a in ACTIONS]), strict=True
                    ):
                        rows.append(
                            {
                                "scenario_id": scenario["id"],
                                "split": scenario["split"],
                                "before": before,
                                "after": candidate["observation"],
                                "action": action,
                                "source": "natural_candidate",
                            }
                        )
                candidates = evaluate_sequences(sim, SEQUENCES)
                safe = [c for c in candidates if c["observation"]["outcome"] != "force_violation"]
                action = (
                    min(safe, key=lambda c: cost(c["observation"]))["actions"][0]
                    if safe
                    else "stop"
                )
                transition = sim.step(action)
                after = transition["observation"]
                history.append({"before": before, "action": action, "after": after})
                crossing = phase(scenario["parameters"], before, after) == "crossing_scheduled_cut"
                if fitting and action in ACTIONS and not crossing:
                    rows.append(
                        {
                            "scenario_id": scenario["id"],
                            "split": scenario["split"],
                            "before": before,
                            "after": after,
                            "action": action,
                            "source": "executed",
                        }
                    )
                before = after
            episodes.append(
                {
                    "seed": seed,
                    "scenario_id": scenario["id"],
                    "scenario": scenario["parameters"],
                    "outcome": before["outcome"],
                    "history": history,
                }
            )
            print(
                f"teacher {seed} {scenario['id']}: {before['outcome']} ({len(history)} actions)",
                flush=True,
            )
    return Dataset.from_list(rows) if fitting else None, episodes


def drift(models, episodes, horizons, *, branch_models=None):
    branches = (
        branch_models
        if branch_models is not None
        else {"damage_branches": models["damage_branches"]}
    )
    rows = []
    for episode in episodes:
        history = episode["history"]
        for start in range(len(history)):
            available = min(max(horizons), len(history) - start)
            initial = history[start]["before"]
            predictions = {
                "delta_model": initial,
                "command_following": initial,
                "residual_model": initial,
            }
            beliefs = {name: [Mode(1, initial)] for name in branches}
            for offset, entry in enumerate(history[start : start + available], 1):
                action = entry["action"]
                predictions["delta_model"] = models["delta_model"].step(
                    predictions["delta_model"], action
                )
                predictions["command_following"] = command_following_step(
                    predictions["command_following"], action
                )
                predictions["residual_model"] = models["residual_model"].step(
                    predictions["residual_model"], action
                )
                beliefs = {
                    name: model.advance_many([beliefs[name]], [action])[0]
                    for name, model in branches.items()
                }
                if offset not in horizons:
                    continue
                for method, prediction in [
                    *predictions.items(),
                    *((name, model.merge_modes(beliefs[name])) for name, model in branches.items()),
                ]:
                    rows.append(
                        {
                            "seed": episode["seed"],
                            "scenario_id": episode["scenario_id"],
                            "start": start,
                            "horizon": offset,
                            "method": method,
                            "common_start": available == max(horizons),
                            "phase": phase(episode["scenario"], initial, entry["after"]),
                            "prediction": prediction,
                            "truth": entry["after"],
                            "errors": state_errors(prediction, entry["after"]),
                        }
                    )
    return rows


def ranked_sequences(model, observation, *, branching):
    if branching:
        beliefs = model.rollout_many(observation, SEQUENCES)
    else:
        states = [observation for _ in SEQUENCES]
        for offset in range(2):
            actions = [s[offset] for s in SEQUENCES]
            if isinstance(model, ResidualDynamics):
                states = model.step_many(states, actions)
            else:
                states = [model.step(o, a) for o, a in zip(states, actions, strict=True)]
        beliefs = [[Mode(1, o)] for o in states]
    scores = [
        sum(m.probability * predicted_cost(m.observation) for m in belief) for belief in beliefs
    ]
    ids = np.argsort(scores, kind="stable")
    return [(SEQUENCES[i], beliefs[i], float(scores[i])) for i in ids]


def predicted_cost(observation):
    # Apply the same known terminal criteria to all model architectures.
    outcome = (
        "force_violation"
        if observation["max_force"] > observation["force_limit"]
        else "success"
        if max(observation["connected"]) < 0.5 and observation["position"][1] >= 0.32
        else "running"
    )
    return cost({**observation, "outcome": outcome})


def planning_decision(sim, observation, previous, planner, models, config, *, evaluator=None):
    started = time.perf_counter()
    details = {"rollouts": 0, "planning_physics_steps": 0, "trigger": []}
    if planner not in PLANNERS:
        raise ValueError(f"Unknown planner: {planner}")
    if planner == "force_threshold":
        action = force_threshold_action(observation["force"], observation["force_limit"])
    else:
        if planner == "physics_eleven":
            sequences = SEQUENCES
            verify = True
        else:
            key = planner if planner in ("delta_model", "residual_model") else "damage_branches"
            ranking = ranked_sequences(models[key], observation, branching=key == "damage_branches")
            sequence, belief, _ = ranking[0]
            action = sequence[0]
            if planner in ("adaptive_verification", "always_three_verification"):
                model = models["damage_branches"]
                if model.force_margin is None:
                    raise ValueError("Planner requires independent load calibration")
                change = sum(
                    m.probability
                    for m in belief
                    if m.observation["connected"] != observation["connected"]
                )
                upper = (
                    max(m.observation["max_force"] for m in belief) / observation["force_limit"]
                    + model.force_margin
                )
                if change >= config["verification_change_probability"]:
                    details["trigger"].append("predicted_attachment_change")
                if upper >= config["verification_force_ratio"]:
                    details["trigger"].append("upper_load")
                if previous is not None and previous["connected"] != observation["connected"]:
                    details["trigger"].append("observed_damage")
                details.update(
                    predicted_change_probability=change, predicted_upper_load_ratio=upper
                )
            verify = planner == "always_three_verification" or (
                planner == "adaptive_verification" and bool(details["trigger"])
            )
            sequences = [row[0] for row in ranking[: config["verification_budget"]]]
            details["ranked_sequences"] = [list(row[0]) for row in ranking]
        if verify:
            candidates = (evaluate_sequences if evaluator is None else evaluator)(sim, sequences)
            details["rollouts"] = len(candidates)
            details["planning_physics_steps"] = sum(
                t["physics_steps"] for c in candidates for t in c["transitions"]
            )
            safe = [c for c in candidates if c["observation"]["outcome"] != "force_violation"]
            action = (
                min(safe, key=lambda c: cost(c["observation"]))["actions"][0] if safe else "stop"
            )
            details["verified_candidates"] = candidates
        elif planner in ("delta_model", "residual_model", "damage_branches"):
            if all(
                m.observation["max_force"] > m.observation["force_limit"] for m in ranking[0][1]
            ):
                action = "stop"
    details["planning_ms"] = (time.perf_counter() - started) * 1000
    return action, details


def run_episode(sim, scenario, seed, planner, models, config, *, decider=planning_decision):
    before = sim.reset(scenario["parameters"])
    previous = None
    history = []
    while not before["done"]:
        action, decision = decider(sim, before, previous, planner, models, config)
        transition = sim.step(action)
        after = transition["observation"]
        history.append({"before": before, "action": action, "after": after, "decision": decision})
        previous, before = before, after
    return {
        "seed": seed,
        "scenario_id": scenario["id"],
        "scenario": scenario["parameters"],
        "planner": planner,
        "outcome": before["outcome"],
        "steps": len(history),
        "max_force_ratio": before["max_force"] / before["force_limit"],
        "history": history,
    }


def summarize_study(
    windows,
    episodes,
    calibration,
    *,
    planners=PLANNERS,
    prediction_methods=("delta_model", "command_following", "residual_model", "damage_branches"),
):
    predictions = {}
    for method in prediction_methods:
        predictions[method] = {
            str(horizon): {
                cohort: aggregate_drift(
                    [
                        r
                        for r in windows
                        if r["method"] == method
                        and r["horizon"] == horizon
                        and (cohort == "all" or r["common_start"])
                    ]
                )
                for cohort in ("all", "common")
            }
            for horizon in sorted({r["horizon"] for r in windows})
        }
    controllers = {}
    for planner in planners:
        subset = [e for e in episodes if e["planner"] == planner]
        decisions = [h["decision"] for e in subset for h in e["history"]]
        controllers[planner] = {
            "episodes": len(subset),
            **{
                outcome: sum(e["outcome"] == outcome for e in subset)
                for outcome in ("success", "force_violation", "stopped", "timeout")
            },
            "actions": sum(e["steps"] for e in subset),
            "rollouts": sum(d["rollouts"] for d in decisions),
            "planning_physics_steps": sum(d["planning_physics_steps"] for d in decisions),
            "mean_decision_ms": float(np.mean([d["planning_ms"] for d in decisions])),
            "p95_decision_ms": float(np.quantile([d["planning_ms"] for d in decisions], 0.95)),
            "verified_decisions": sum(d["rollouts"] > 0 for d in decisions),
            "decision_count": len(decisions),
            "trigger_counts": {
                trigger: sum(trigger in d["trigger"] for d in decisions)
                for trigger in ("upper_load", "predicted_attachment_change", "observed_damage")
            },
        }
    cut_groups = defaultdict(list)
    for row in windows:
        if row["method"] == "damage_branches":
            cut_groups[row["phase"], row["horizon"]].append(row)
    return {
        "prediction": predictions,
        "controllers": controllers,
        "damage_phases": {
            f"{p}/h{h}": aggregate_drift(rows) for (p, h), rows in sorted(cut_groups.items())
        },
        "calibration": calibration,
    }


def run(config, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Study outputs are immutable; use a fresh directory")
    if (
        not config.get("seeds")
        or len(set(config["seeds"])) != len(config["seeds"])
        or any(type(s) is not int or s < 0 for s in config["seeds"])
        or config["horizons"] != [1, 2, 4, 8]
        or type(config["verification_budget"]) is not int
        or not 1 <= config["verification_budget"] <= len(SEQUENCES)
        or not 0 < config["calibration_quantile"] < 1
        or not 0 < config["verification_change_probability"] <= 1
        or not 0 < config["verification_force_ratio"] <= 1
    ):
        raise ValueError("Invalid frozen study configuration")
    all_definitions = {str(seed): definitions(config, seed) for seed in config["seeds"]}
    output.mkdir(parents=True)
    write_json(output / "manifest.json", provenance(config))
    write_json(output / "scenarios.json", all_definitions)
    windows, episodes, calibrations = [], [], {}
    settings = {k: config[k] for k in ("trees", "min_samples_leaf", "max_depth")}
    for seed in config["seeds"]:
        destination = output / f"seed-{seed}"
        destination.mkdir()
        scenarios_for_seed = all_definitions[str(seed)]
        training, teachers = collect_teacher(scenarios_for_seed["train"], seed, fitting=True)
        calibration, cal_teachers = collect_teacher(
            scenarios_for_seed["calibration"], seed, fitting=True
        )
        training.save_to_disk(str(destination / "transitions-train"))
        calibration.save_to_disk(str(destination / "transitions-calibration"))
        save_gzip(destination / "train-teachers.json.gz", teachers)
        save_gzip(destination / "calibration-teachers.json.gz", cal_teachers)
        save_gzip(
            destination / "fitting-rows.json.gz",
            {"train": list(training), "calibration": list(calibration)},
        )
        models = {
            "delta_model": StateDynamics(seed, **settings).fit(training),
            "residual_model": ResidualDynamics(seed, **settings).fit(training),
            "damage_branches": DamageDynamics(seed, **settings).fit(training),
        }
        calibrations[str(seed)] = models["damage_branches"].calibrate(
            calibration, config["calibration_quantile"]
        )
        for name, model in models.items():
            joblib.dump(model, destination / f"{name}.joblib")
        _, teacher_test = collect_teacher(scenarios_for_seed["test"], seed, fitting=False)
        save_gzip(destination / "test-teachers.json.gz", teacher_test)
        print(f"drift {seed}: scoring held-out recursive windows", flush=True)
        seed_windows = drift(models, teacher_test, config["horizons"])
        save_gzip(destination / "windows.json.gz", seed_windows)
        windows.extend(seed_windows)
        with Simulator() as sim:
            for scenario in scenarios_for_seed["test"]:
                for planner in PLANNERS:
                    episode = run_episode(sim, scenario, seed, planner, models, config)
                    save_gzip(destination / f"episode-{scenario['id']}-{planner}.json.gz", episode)
                    episodes.append(episode)
                    print(
                        f"closed loop {seed} {scenario['id']} {planner}: {episode['outcome']}",
                        flush=True,
                    )
    save_gzip(output / "episodes.json.gz", episodes)
    summary = summarize_study(windows, episodes, calibrations)
    write_json(output / "summary.json", summary)
    files = sorted(p for p in output.rglob("*") if p.is_file())
    write_json(
        output / "checksums.json", {str(p.relative_to(output)): binary_digest(p) for p in files}
    )
    return summary
