import copy
import json
from unittest.mock import Mock

import pytest

from recoverlab.controllers import SEQUENCES
from recoverlab.damage_model import Mode
from recoverlab.damage_study import (
    collect_teacher,
    definitions,
    evaluate_sequences,
    planning_decision,
    predicted_cost,
    run,
)
from recoverlab.simulator import ROOT


@pytest.fixture
def config():
    return json.loads((ROOT / "configs/damage-model.json").read_text())


def test_frozen_scenarios_are_disjoint_and_vary_hidden_cut_timing(config):
    sets = definitions(config, config["seeds"][0])
    assert {r["parameters"]["damage_step"] for r in sets["test"]} == {None, 2, 5, 7}
    signatures = [
        json.dumps(r["parameters"], sort_keys=True) for rows in sets.values() for r in rows
    ]
    assert len(set(signatures)) == sum(config["counts"].values())
    assert not set(config["seeds"]) & {97, 131, 173}
    with pytest.raises(ValueError, match="cut_steps"):
        definitions({**config, "cut_steps": [False]}, 211)


def test_correctness_amendment_keeps_settings_and_uses_fresh_seeds(config):
    corrected = json.loads((ROOT / "configs/damage-model-corrected.json").read_text())
    assert {k: v for k, v in corrected.items() if k != "seeds"} == {
        k: v for k, v in config.items() if k != "seeds"
    }
    assert not set(corrected["seeds"]) & {*config["seeds"], 97, 131, 173}


@pytest.mark.parametrize("trigger", [None, "damage", "load", "predicted_change"])
def test_adaptive_verifier_really_skips_or_executes_three_candidates(
    sim, config, monkeypatch, trigger
):
    observation = sim.reset({"force_limit": 1000})
    previous = copy.deepcopy(observation)
    predicted = copy.deepcopy(observation)
    predicted.update(force=0, max_force=0)
    if trigger == "damage":
        previous["connected"] = [0, 0]
    elif trigger == "load":
        predicted["max_force"] = 900
    elif trigger == "predicted_change":
        predicted["connected"] = [0, 0]
    model = Mock(force_margin=0)
    ranking = [
        (s, [Mode(1, predicted)], 0)
        for s in [("probe", "pull"), ("pull", "pull"), ("unload", "pull")]
    ]
    monkeypatch.setattr("recoverlab.damage_study.ranked_sequences", lambda *a, **k: ranking)
    original_evaluate = sim.evaluate
    sim.evaluate = Mock(side_effect=original_evaluate)
    before = copy.deepcopy(observation)
    action, decision = planning_decision(
        sim, observation, previous, "adaptive_verification", {"damage_branches": model}, config
    )
    assert observation == before
    assert action in ("pull", "probe", "unload")
    assert decision["rollouts"] == (3 if trigger else 0)
    assert bool(decision["trigger"]) == bool(trigger)
    assert sim.evaluate.call_count == (1 if trigger else 0)
    if trigger:
        assert decision["planning_physics_steps"] > 0
    assert sim.call("observe")["observation"]["step"] == 0


def test_terminal_scoring_does_not_favor_a_model_with_stale_outcome_flags(sim):
    observation = sim.reset({})
    observation.update(max_force=observation["force_limit"] * 1.1, outcome="running")
    assert predicted_cost(observation) > 100
    observation.update(max_force=0, connected=[0, 0], position=[0, 0.4, 0])
    assert predicted_cost(observation) == -10


def test_completed_run_cannot_be_overwritten_and_bad_config_creates_nothing(tmp_path, config):
    with pytest.raises(FileExistsError, match="immutable"):
        run(config, tmp_path)
    missing = tmp_path / "new"
    with pytest.raises(ValueError, match="configuration"):
        run({**config, "seeds": [211, 211]}, missing)
    assert not missing.exists()


def test_full_candidate_batch_respects_worker_limit_and_preserves_state(sim, config):
    before = sim.reset({})
    candidates = evaluate_sequences(sim, SEQUENCES)
    assert len(candidates) == 11
    assert sim.call("observe")["observation"] == before
    data, episodes = collect_teacher(
        [{"id": "train-smoke", "split": "train", "parameters": {"max_steps": 2, "damage_step": 1}}],
        1,
        fitting=True,
    )
    assert len(data) > 0 and len(episodes) == 1
    assert all(row["split"] == "train" for row in data)
    assert all(
        not (row["source"] == "executed" and row["before"]["step"] < 1 <= row["after"]["step"])
        for row in data
    )
