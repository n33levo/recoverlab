"""Paired interventions distinguish plan invalidation from a merely different graph."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .experiment import TEACHER_SEQUENCES, write_json
from .learning import cost, descriptor
from .simulator import ROOT, Simulator


def audit(run):
    run = Path(run)
    expected = json.loads((run / "manifest.json").read_text())["worker_sha256"]
    with (ROOT / "target/release/recoverlab-sim").open("rb") as binary:
        if hashlib.file_digest(binary, "sha256").hexdigest() != expected:
            raise ValueError("Audit requires the experiment's compiled worker")
    definitions = json.loads((run / "scenarios.json").read_text())["test"]
    rows = []
    with Simulator() as sim:
        for scenario in definitions:
            parameters = {**scenario["parameters"], "damage_step": None}
            observation = sim.reset(parameters)
            # The same two preparatory actions for every scenario; no test-specific selection.
            for _ in range(2):
                observation = sim.step("pull")["observation"]
                if observation["done"]:
                    break
            if observation["done"] or not all(observation["connected"]):
                rows.append({"scenario_id": scenario["id"], "eligible": False})
                continue
            sim.call("save", name="before-damage")
            intact = sim.evaluate(TEACHER_SEQUENCES)
            selected = min(range(len(intact)), key=lambda i: cost(intact[i]["observation"]))
            for side in (0, 1):
                sim.call("restore", name="before-damage")
                broken_observation = sim.call("damage", side=side)["observation"]
                broken = sim.evaluate(TEACHER_SEQUENCES)
                intact_cost = [cost(r["observation"]) for r in intact]
                broken_cost = [cost(r["observation"]) for r in broken]
                rows.append(
                    {
                        "scenario_id": scenario["id"],
                        "eligible": True,
                        "broken_side": side,
                        "descriptor_equal": bool(
                            np.array_equal(descriptor(observation), descriptor(broken_observation))
                        ),
                        "previous_best_actions": TEACHER_SEQUENCES[selected],
                        "previous_plan_force_before": intact[selected]["observation"]["force"],
                        "previous_plan_force_after": broken[selected]["observation"]["force"],
                        "became_unsafe": intact[selected]["observation"]["outcome"]
                        != "force_violation"
                        and broken[selected]["observation"]["outcome"] == "force_violation",
                        "regret_after_damage": broken_cost[selected] - min(broken_cost),
                        "costs_before": intact_cost,
                        "costs_after": broken_cost,
                    }
                )
    valid = [r for r in rows if r["eligible"]]
    result = {
        "eligible_pairs": len(valid),
        "identical_descriptors": sum(r["descriptor_equal"] for r in valid),
        "plans_became_unsafe": sum(r["became_unsafe"] for r in valid),
        "plans_became_suboptimal": sum(r["regret_after_damage"] > 1e-4 for r in valid),
        "rows": rows,
    }
    destination = run / "invalidation-audit.json"
    if destination.exists():
        raise FileExistsError(destination)
    write_json(destination, result)
    return result
