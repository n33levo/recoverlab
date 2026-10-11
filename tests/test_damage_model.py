import copy
from unittest.mock import Mock

import numpy as np
import pytest
from datasets import Dataset

from recoverlab.damage_model import (
    DamageDynamics,
    Mode,
    ResidualDynamics,
    attachment_mask,
    command_following_step,
    reconstruct,
    residual_features,
    residual_target,
    summarize,
)
from recoverlab.simulator import ACTIONS
from recoverlab.world_model import SCALE, state_vector


def test_command_relative_target_round_trips_actual_physics(sim):
    before = sim.reset({"force_limit": 1000})
    for action in ACTIONS:
        after = sim.evaluate([[action]])[0]["observation"]
        target = residual_target(before, after, action)
        prediction = reconstruct(before, action, target, attachment_mask(after))
        np.testing.assert_allclose(state_vector(prediction), state_vector(after), atol=1e-12)
        assert prediction["outcome"] == after["outcome"]
    baseline = command_following_step(before, "pull")
    assert baseline["position"][1] == pytest.approx(before["position"][1] + 0.045)


def test_branching_never_uses_a_fractional_attachment_as_a_physical_state(sim):
    before = sim.reset({})
    before["connected"] = [1, 0]
    original = copy.deepcopy(before)
    model = DamageDynamics(7)
    model.topology = Mock()
    model.topology.classes_ = np.array([0, 1, 2, 3])
    model.topology.predict_proba.side_effect = lambda x: np.tile([0.3, 0.1, 0.3, 0.3], (len(x), 1))
    for mask in range(4):
        expert = Mock()
        output = np.zeros(22)
        output[8] = 0.2 if mask == 0 else 0.6
        expert.predict.side_effect = lambda x, output=output: np.tile(output, (len(x), 1))
        model.experts[mask] = expert
    belief = model.advance_many([[Mode(1, before)]], ["probe"])[0]
    assert before == original
    assert {attachment_mask(m.observation) for m in belief} == {0, 1}
    assert sum(m.probability for m in belief) == pytest.approx(1)
    summary = summarize(belief)
    assert summary["connected"] == pytest.approx([0.25, 0])
    assert summary["observation_mode"] == "distribution_summary"
    with pytest.raises(ValueError, match="binary"):
        model.advance_many([[Mode(1, summary)]], ["probe"])
    next_belief = model.advance_many([belief], ["probe"])[0]
    assert sum(m.probability for m in next_belief if attachment_mask(m.observation) == 1) <= 0.25
    assert all(attachment_mask(m.observation) in (0, 1) for m in next_belief)


def test_estimated_terminal_modes_are_absorbing_and_not_merged_away(sim):
    before = sim.reset({})
    before["connected"] = [0, 0]
    bad = np.zeros(22)
    bad[8] = 1.1
    failure = reconstruct(before, "pull", bad, 0)
    success = copy.deepcopy(failure)
    success.update(force=0, max_force=0, outcome="success", position=[0, 0.4, 0])
    model = DamageDynamics(7)
    model.topology = Mock()
    result = model.advance_many([[Mode(0.4, failure), Mode(0.6, success)]], ["pull"])[0]
    model.topology.predict_proba.assert_not_called()
    assert len(result) == 2
    assert {m.observation["outcome"] for m in result} == {"force_violation", "success"}
    assert (
        sum(m.probability for m in result if m.observation["outcome"] == "force_violation") == 0.4
    )
    assert all(m.observation["step"] == failure["step"] for m in result)


def test_models_train_on_same_transitions_and_ignore_hidden_future_events(sim):
    before = sim.reset({"force_limit": 1000})
    rows = []
    for action in ACTIONS:
        after = sim.evaluate([[action]])[0]["observation"]
        rows.extend(
            {"before": before, "after": after, "action": action, "scenario_id": "train-0"}
            for _ in range(4)
        )
    data = Dataset.from_list(rows)
    branch = DamageDynamics(5, trees=4).fit(data)
    residual = ResidualDynamics(5, trees=4).fit(data)
    for action in ACTIONS:
        assert np.isfinite(state_vector(residual.step(before, action))).all()
        belief = branch.rollout_many(before, [(action, "pull")])[0]
        assert np.isfinite(state_vector(summarize(belief))).all()
    poisoned = {**before, "damage_step": 1, "future_observation": {"force": 10000}}
    np.testing.assert_array_equal(
        residual_features(before, "pull"), residual_features(poisoned, "pull")
    )
    assert SCALE.shape == (22,)
    assert branch.calibrate(data)["force_margin"] >= 0
    with pytest.raises(ValueError, match="sum to one"):
        summarize([Mode(0.5, before)])
    with pytest.raises(ValueError, match="One action"):
        branch.advance_many([[Mode(1, before)]], [])
    with pytest.raises(ValueError, match="Unknown action"):
        residual.step(before, "invented")


def test_training_rejects_reconnection_and_empty_data(sim):
    before = sim.reset({})
    after = copy.deepcopy(before)
    before["connected"] = [0, 0]
    row = {"before": before, "after": after, "action": "pull"}
    with pytest.raises(ValueError, match="reconnects"):
        DamageDynamics(1).fit(Dataset.from_list([row]))
    with pytest.raises(ValueError, match="No motion"):
        DamageDynamics(1).fit([])
    with pytest.raises(ValueError, match="Calibration"):
        DamageDynamics(1).calibrate([])
