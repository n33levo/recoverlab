import json
from unittest.mock import Mock

import pytest

from recoverlab.anchored_study import decision, run
from recoverlab.damage_study import definitions, planning_decision
from recoverlab.simulator import ROOT


@pytest.mark.parametrize("cut", [None, 1, 3])
def test_shared_planner_preserves_full_search_choices_and_counts_actual_work(sim, cut):
    config = json.loads((ROOT / "configs/damage-model-corrected.json").read_text())
    before = sim.reset({"force_limit": 1000, "damage_step": cut})
    previous = None
    for _ in range(5):
        if before["done"]:
            break
        full_action, full = planning_decision(sim, before, previous, "physics_eleven", {}, config)
        shared_action, shared = decision(sim, before, previous, "shared_physics_eleven", {}, config)
        assert full_action == shared_action
        assert shared["rollouts"] == full["rollouts"] == 11
        assert shared["logical_physics_steps"] == full["planning_physics_steps"]
        assert shared["planning_physics_steps"] < full["planning_physics_steps"]
        for a, b in zip(full["verified_candidates"], shared["verified_candidates"], strict=True):
            assert a["observation"] == b["observation"]
        assert sim.call("observe")["observation"] == before
        previous, before = before, sim.step(shared_action)["observation"]


def test_anchored_planners_use_new_model_without_mutating_old_mapping(monkeypatch):
    old, new = Mock(), Mock()
    models = {"damage_branches": old, "anchored_branches": new}
    calls = []

    def planner(sim, observation, previous, name, active, config):
        calls.append((name, active["damage_branches"]))
        return "probe", {}

    monkeypatch.setattr("recoverlab.anchored_study.planning_decision", planner)
    monkeypatch.setattr("recoverlab.anchored_study.progressive_decision", planner)
    decision(Mock(), {}, None, "anchored_branches", models, {})
    decision(Mock(), {}, None, "anchored_progressive", models, {})
    decision(Mock(), {}, None, "progressive_verification", models, {})
    assert calls == [
        ("damage_branches", new),
        ("progressive_verification", new),
        ("progressive_verification", old),
    ]
    assert models["damage_branches"] is old
    with pytest.raises(ValueError, match="Unknown"):
        decision(Mock(), {}, None, "other", models, {})


def test_fresh_protocol_has_disjoint_scenarios_and_new_cut_times():
    config = json.loads((ROOT / "configs/anchored-planning.json").read_text())
    parent = json.loads((ROOT / "configs/damage-model-corrected.json").read_text())
    assert len(config["seed_pairs"]) == 4
    signatures = set()
    for seed, model in config["seed_pairs"]:
        assert seed not in [97, 131, 173, 211, 257, 307, 401, 503, 601]
        assert model in parent["seeds"]
        tasks = definitions({**parent, "cut_steps": config["cut_steps"]}, seed)["test"]
        assert {s["parameters"]["damage_step"] for s in tasks} == {None, 4, 6, 9}
        signatures.update(json.dumps(s["parameters"], sort_keys=True) for s in tasks)
    assert len(signatures) == 48


def test_immutable_outputs_and_bad_seed_configuration_create_nothing(tmp_path):
    with pytest.raises(FileExistsError, match="immutable"):
        run({}, tmp_path, tmp_path)
    for pairs in ([[701, 307], [701, 401]], [[True, 307]], [[701]], "bad"):
        with pytest.raises(ValueError, match="seed pairs"):
            run({"seed_pairs": pairs, "horizons": [1, 2, 4, 8]}, tmp_path, tmp_path / "new")
        assert not (tmp_path / "new").exists()
