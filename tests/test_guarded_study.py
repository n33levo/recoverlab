import copy
import gzip
import json
from unittest.mock import Mock

import pytest

from recoverlab.guarded_study import guarded_decision, run
from recoverlab.simulator import ROOT


@pytest.mark.parametrize("safe", [False, True])
def test_quiet_learned_trigger_still_checks_the_actual_first_action(sim, monkeypatch, safe):
    before = sim.reset({"force_limit": 1000 if safe else 0.01})
    details = {
        "rollouts": 0,
        "planning_physics_steps": 0,
        "trigger": [],
        "widening_batches": 0,
        "ranked_sequences": [["pull", "pull"]] * 11,
    }
    monkeypatch.setattr(
        "recoverlab.guarded_study.progressive_decision",
        lambda *a, **k: ("pull", copy.deepcopy(details)),
    )
    action, result = guarded_decision(
        sim, before, None, "guarded_old_shared", {}, {"verification_budget": 3}
    )
    assert action == ("pull" if safe else "stop")
    assert result["first_action_guard"] and result["guard_blocked"] == (not safe)
    assert result["rollouts"] == (1 if safe else 12)
    assert result["planning_physics_steps"] <= result["logical_physics_steps"]
    assert sim.call("observe")["observation"] == before


def test_existing_verified_choice_uses_shared_work_without_an_extra_guard(sim, monkeypatch):
    before = sim.reset({"force_limit": 1000})

    def initial(worker, state, previous, planner, models, config, *, evaluator):
        candidates = evaluator(worker, [["probe", "pull"], ["probe", "probe"]])
        return "probe", {
            "rollouts": 2,
            "verified_candidates": candidates,
            "widening_batches": 0,
            "trigger": [],
        }

    monkeypatch.setattr("recoverlab.guarded_study.progressive_decision", initial)
    action, details = guarded_decision(sim, before, None, "guarded_old_shared", {}, {})
    assert action == "probe" and not details["first_action_guard"]
    assert details["planning_physics_steps"] == 48 and details["logical_physics_steps"] == 64


def test_invalid_guarded_planner_and_outputs_fail_without_changes(tmp_path):
    with pytest.raises(ValueError, match="Unknown"):
        guarded_decision(Mock(), {}, None, "bad", {}, {})
    with pytest.raises(FileExistsError, match="immutable"):
        run({}, tmp_path, tmp_path, tmp_path)
    with pytest.raises(ValueError, match="seed pairs"):
        run({"seed_pairs": [[True, 307]]}, tmp_path, tmp_path, tmp_path / "new")
    assert not (tmp_path / "new").exists()


def test_exact_guard_blocks_the_retained_optimistic_force_prediction(sim, monkeypatch):
    with gzip.open(ROOT / "results/anchored-01/episodes.json.gz", "rt") as stream:
        episodes = json.load(stream)
    episode = next(
        e
        for e in episodes
        if e["planner"] == "anchored_progressive" and e["outcome"] == "force_violation"
    )
    final = episode["history"][-1]
    assert final["decision"]["rollouts"] == 0
    assert final["decision"]["predicted_upper_load_ratio"] < 0.8
    before = sim.reset(episode["scenario"])
    for entry in episode["history"][:-1]:
        before = sim.step(entry["action"])["observation"]
    assert before == final["before"]
    config = json.loads((ROOT / "configs/damage-model-corrected.json").read_text())
    monkeypatch.setattr(
        "recoverlab.guarded_study.progressive_decision",
        lambda *a, **k: (final["action"], copy.deepcopy(final["decision"])),
    )
    action, details = guarded_decision(
        sim,
        before,
        episode["history"][-2]["before"],
        "guarded_anchored_shared",
        {"anchored_branches": Mock()},
        config,
    )
    assert details["guard_blocked"] and details["first_action_guard"]
    assert action != final["action"]
    assert sim.call("observe")["observation"] == before
    assert sim.step(action)["observation"]["outcome"] != "force_violation"
