"""Simulation stress and discretization checks, not physical robot validation."""

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .experiment import provenance, write_json
from .simulator import ACTIONS, Simulator


def check_observation(before, after):
    for field in (
        "shape",
        "position",
        "velocity",
        "angle",
        "angular_velocity",
        "force",
        "max_force",
    ):
        if not np.all(np.isfinite(after[field])):
            raise AssertionError(f"Non-finite {field}")
    if any(
        now and not previous
        for previous, now in zip(before["connected"], after["connected"], strict=True)
    ):
        raise AssertionError("Material connection regrew")
    if after["simulation_time"] < before["simulation_time"]:
        raise AssertionError("Simulation time moved backward")
    if after["outcome"] == "force_violation":
        assert after["max_force"] > after["force_limit"]
    if after["outcome"] == "success":
        assert after["connected"] == [False, False]
        assert after["position"][1] >= 0.32
        assert after["max_force"] <= after["force_limit"]


def stress_scenarios(seed, count):
    rng = np.random.default_rng(seed)
    for index in range(count):
        yield {
            "length": float(rng.uniform(0.3, 1.2)),
            "thickness": float(rng.uniform(0.035, 0.16)),
            "young_modulus": float(np.exp(rng.uniform(np.log(100), np.log(5000)))),
            "tear_strain": float(rng.uniform(0.03, 0.7)),
            "weakness": rng.uniform(0.15, 1.8, size=2).tolist(),
            "force_limit": float(rng.uniform(1, 45)),
            "max_steps": 24,
            "damage_step": (None, 1, 3, 6)[index % 4],
            "damage_side": index % 2,
        }


def stress_case(sim, scenario, seed):
    rng = np.random.default_rng(seed)
    observation = sim.reset(scenario)
    branches = sim.evaluate([["pull", "pull"], ["peel_left", "pull"], ["pull", "pull"]])
    assert branches[0]["observation"] == branches[2]["observation"]
    assert sim.call("observe")["observation"] == observation
    sim.call("save", name="initial")
    first = sim.step("probe")["observation"]
    sim.call("restore", name="initial")
    repeated_transition = sim.step("probe")
    repeated = repeated_transition["observation"]
    for field in ("shape", "force", "position", "angle"):
        np.testing.assert_allclose(first[field], repeated[field], rtol=1e-5, atol=1e-6)
    assert first["connected"] == repeated["connected"]
    check_observation(observation, repeated)
    observation = repeated
    latencies, physics_steps, actions = [], repeated_transition["physics_steps"], 1
    while not observation["done"]:
        # Include sustained extraction and mixed motions without adapting to outcomes.
        action = "pull" if seed % 2 == 0 else str(rng.choice(ACTIONS))
        started = time.perf_counter()
        transition = sim.step(action)
        latencies.append((time.perf_counter() - started) * 1000)
        after = transition["observation"]
        check_observation(observation, after)
        observation = after
        physics_steps += transition["physics_steps"]
        actions += 1
    return {
        "outcome": observation["outcome"],
        "actions": actions,
        "physics_steps": physics_steps,
        "max_force_ratio": observation["max_force"] / observation["force_limit"],
        "step_wall_ms": latencies,
        "final_observation": observation,
    }


def discretization(sim):
    rows = []
    for length in (0.6, 0.9):
        observations = {}
        for divisor in (1, 2, 4):
            sim.reset(
                {
                    "length": length,
                    "tear_strain": 0.8,
                    "force_limit": 1000,
                    "timestep_divisor": divisor,
                }
            )
            for _ in range(4):
                observation = sim.step("pull")["observation"]
            observations[divisor] = observation
        reference = observations[4]
        for divisor, observation in observations.items():
            rows.append(
                {
                    "length": length,
                    "timestep_divisor": divisor,
                    "simulation_time": observation["simulation_time"],
                    "position_error_m_vs_divisor4": float(
                        np.linalg.norm(np.asarray(observation["position"]) - reference["position"])
                    ),
                    "load_error_n_vs_divisor4": abs(observation["force"] - reference["force"]),
                    "reference_load_n": reference["force"],
                    "connectivity_matches_divisor4": observation["connected"]
                    == reference["connected"],
                }
            )
    return rows


def validate(config, output):
    if (
        not isinstance(config.get("seeds"), list)
        or not config["seeds"]
        or any(type(seed) is not int or seed < 0 for seed in config["seeds"])
        or len(set(config["seeds"])) != len(config["seeds"])
    ):
        raise ValueError("Stress seeds must be distinct nonnegative integers")
    count = config.get("cases_per_seed")
    if type(count) is not int or count < 1:
        raise ValueError("cases_per_seed must be a positive integer")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    manifest = provenance(config)
    write_json(output / "manifest.json", manifest)
    rows = []
    with Simulator() as sim:
        for seed in config["seeds"]:
            for index, scenario in enumerate(stress_scenarios(seed, count)):
                row = {"seed": seed, "index": index, "scenario": scenario}
                try:
                    row.update(stress_case(sim, scenario, seed + index))
                    row["passed"] = True
                except (AssertionError, ValueError, RuntimeError, TimeoutError) as error:
                    row.update(passed=False, error=f"{type(error).__name__}: {error}")
                    sim.close()
                    # A failed worker is never reused for another scenario.
                    raise RuntimeError(f"Stress case failed: {json.dumps(row)}") from error
                finally:
                    rows.append(row)
                    write_json(output / "stress-cases.json", rows)
                print(f"stress seed={seed} case={index}: {row['outcome']}", flush=True)
        sensitivity = discretization(sim)
    latencies = [ms for row in rows for ms in row["step_wall_ms"]]
    report = {
        "evidence_domain": "simulation_only",
        "physical_trials": 0,
        "cases": len(rows),
        "passed": sum(r["passed"] for r in rows),
        "outcomes": dict(Counter(r["outcome"] for r in rows)),
        "actions": sum(r["actions"] for r in rows),
        "step_wall_ms_median": float(np.median(latencies)) if latencies else None,
        "step_wall_ms_p95": float(np.quantile(latencies, 0.95)) if latencies else None,
        "discretization": sensitivity,
        "provenance": manifest,
    }
    write_json(output / "summary.json", report)
    return report
