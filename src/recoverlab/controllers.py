"""Controllers share the same simulator rollout budget and outcome cost."""

import itertools
import time

import numpy as np

from .learning import cost

SEQUENCES = list(itertools.product(("pull", "peel_left", "peel_right"), repeat=2))
SEQUENCES += [("unload", "pull"), ("probe", "pull")]
CONTROLLERS = ("force_threshold", "simulator", "learned", "retrieval", "compatible_retrieval")


def force_threshold_action(force, force_limit):
    return "stop" if force >= 0.8 * force_limit else "pull"


def decide(simulator, observation, controller, rng, *, model=None, memory=None, budget=3):
    started = time.perf_counter()
    details = {
        "rollouts": 0,
        "planning_physics_steps": 0,
        "incompatible_returned": 0,
        "rejected": 0,
    }
    if controller not in CONTROLLERS:
        raise ValueError(f"Unknown controller: {controller}")
    if type(budget) is not int or not 1 <= budget <= 6:
        raise ValueError("budget must be between 1 and 6")
    if controller == "force_threshold":
        action = force_threshold_action(observation["force"], observation["force_limit"])
    else:
        sequences = []
        if controller in ("retrieval", "compatible_retrieval"):
            retrieved, stats = memory.retrieve(
                observation,
                gated=controller == "compatible_retrieval",
                count=budget,
            )
            details.update(stats)
            sequences = [tuple(row["actions"]) for row in retrieved]
        if controller != "simulator":
            ranked = model.rank(observation)
            fallback = [(a, "pull") for a in ranked]
        else:
            fallback = [SEQUENCES[i] for i in rng.permutation(len(SEQUENCES))]
        for candidate in fallback:
            if len(sequences) == budget:
                break
            if candidate not in sequences:
                sequences.append(candidate)
        candidates = simulator.evaluate(sequences)
        details["rollouts"] = len(candidates)
        details["planning_physics_steps"] = sum(
            t["physics_steps"] for c in candidates for t in c["transitions"]
        )
        safe = [c for c in candidates if c["observation"]["outcome"] != "force_violation"]
        action = min(safe, key=lambda c: cost(c["observation"]))["actions"][0] if safe else "stop"
        details["candidate_costs"] = [cost(c["observation"]) for c in candidates]
        details["candidates"] = [c["actions"] for c in candidates]
    details["planning_ms"] = (time.perf_counter() - started) * 1000
    return action, details


def evaluate_episode(simulator, scenario, controller, seed, **kwargs):
    observation = simulator.reset(scenario)
    rng = np.random.default_rng(seed)
    history = []
    started = time.perf_counter()
    while not observation["done"]:
        action, decision = decide(simulator, observation, controller, rng, **kwargs)
        transition = simulator.step(action)
        history.append(
            {"before": observation, "action": action, **transition, "decision": decision}
        )
        observation = transition["observation"]
    return {
        "controller": controller,
        "outcome": observation["outcome"],
        "steps": len(history),
        "max_force_ratio": observation["max_force"] / observation["force_limit"],
        "torn_cells": observation["torn_cells"],
        "episode_ms": (time.perf_counter() - started) * 1000,
        "planning_ms": sum(h["decision"]["planning_ms"] for h in history),
        "planning_physics_steps": sum(h["decision"]["planning_physics_steps"] for h in history),
        "rollouts": sum(h["decision"]["rollouts"] for h in history),
        "incompatible_returned": sum(h["decision"]["incompatible_returned"] for h in history),
        "rejected": sum(h["decision"]["rejected"] for h in history),
        "history": history,
    }
