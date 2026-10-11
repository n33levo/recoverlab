import copy
import gzip
import json
from unittest.mock import Mock

import pytest

from recoverlab.progressive_study import progressive_decision
from recoverlab.simulator import ROOT


@pytest.mark.parametrize("safe_batch", [None, 0, 1, 2])
def test_progressive_search_is_bounded_and_stops_at_first_safe_batch(monkeypatch, safe_batch):
    ranked = [["pull", "pull"] for _ in range(11)]
    details = {
        "rollouts": 3,
        "planning_physics_steps": 3,
        "ranked_sequences": ranked,
        "verified_candidates": [],
        "planning_ms": 0,
    }
    monkeypatch.setattr(
        "recoverlab.progressive_study.planning_decision", lambda *args: ("stop", details)
    )
    batches = []

    def evaluate(sim, sequences):
        index = len(batches)
        batches.append(sequences)
        safe = index == safe_batch
        observation = {
            "outcome": "success" if safe else "force_violation",
            "max_force": 0.2 if safe else 2,
            "force_limit": 1,
        }
        return [
            {"actions": s, "observation": observation, "transitions": [{"physics_steps": 1}]}
            for s in sequences
        ]

    monkeypatch.setattr("recoverlab.progressive_study.evaluate_sequences", evaluate)
    action, result = progressive_decision(
        Mock(), {}, None, "progressive_verification", {}, {"verification_budget": 3}
    )
    assert result["rollouts"] == (
        11 if safe_batch is None or safe_batch == 2 else 6 + 3 * safe_batch
    )
    assert action == ("stop" if safe_batch is None else "pull")
    assert result["widening_batches"] == (3 if safe_batch is None else safe_batch + 1)
    assert all(len(b) <= 3 for b in batches)


def test_safe_initial_choice_does_not_widen(monkeypatch):
    details = {"rollouts": 0, "planning_ms": 0}
    monkeypatch.setattr(
        "recoverlab.progressive_study.planning_decision", lambda *args: ("probe", details)
    )
    evaluator = Mock()
    monkeypatch.setattr("recoverlab.progressive_study.evaluate_sequences", evaluator)
    action, result = progressive_decision(Mock(), {}, None, "progressive_verification", {}, {})
    assert action == "probe" and result["widening_batches"] == 0
    evaluator.assert_not_called()


def test_widening_does_not_invent_a_safe_continuation_from_a_stranded_state(sim, monkeypatch):
    with gzip.open(ROOT / "results/damage-02/episodes.json.gz", "rt") as source:
        episodes = json.load(source)
    episode = next(
        e
        for e in episodes
        if e["seed"] == 401
        and e["scenario_id"] == "test-008"
        and e["planner"] == "adaptive_verification"
    )
    assert episode["outcome"] == "stopped"
    observation = sim.reset(episode["scenario"])
    for entry in episode["history"][:-1]:
        observation = sim.step(entry["action"])["observation"]
    last = episode["history"][-1]
    assert observation == last["before"]
    details = copy.deepcopy(last["decision"])
    monkeypatch.setattr(
        "recoverlab.progressive_study.planning_decision", lambda *args: ("stop", details)
    )
    action, decision = progressive_decision(
        sim, observation, None, "progressive_verification", {}, {"verification_budget": 3}
    )
    assert action == "stop" and decision["rollouts"] == 11
    assert all(
        c["observation"]["outcome"] == "force_violation" for c in decision["verified_candidates"]
    )
    assert sim.call("observe")["observation"] == observation
