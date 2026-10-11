import copy
from unittest.mock import Mock

import numpy as np
import pytest
from datasets import Dataset

from recoverlab.prediction_evaluation import aggregate_drift, window_errors
from recoverlab.simulator import ACTIONS
from recoverlab.world_model import (
    SCALE,
    StateDynamics,
    command_state,
    model_features,
    state_errors,
    state_vector,
)


@pytest.mark.parametrize("action", ACTIONS)
def test_known_command_matches_real_gripper_motion_without_reading_future_state(sim, action):
    before = sim.reset({"force_limit": 1000})
    prediction = command_state(before, action)
    after = sim.step(action)["observation"]
    np.testing.assert_allclose(prediction["gripper_position"], after["gripper_position"], atol=1e-6)
    np.testing.assert_allclose(prediction["gripper_angle"], after["gripper_angle"], atol=1e-6)
    assert before["gripper_position"] == [0, 0, 0]


def test_rollout_consumes_its_predictions_and_projects_irreversible_state(sim):
    initial = sim.reset({})
    initial["connected"] = [True, False]
    initial["torn_cells"] = 4
    output = np.zeros(22)
    output[0] = 0.1
    output[8] = -100
    output[19:21] = [1.5, 1.5]
    output[21] = -10
    model = StateDynamics(1)
    model.model = Mock()
    model.model.predict.return_value = output[None]
    original = copy.deepcopy(initial)
    predictions = model.rollout(initial, ["probe"] * 3)
    assert initial == original
    np.testing.assert_allclose(
        [row["position"][0] for row in predictions], [0.03, 0.06, 0.09], atol=1e-8
    )
    assert all(row["connected"] == [1, 0] for row in predictions)
    assert all(row["torn_cells"] == 4 and row["force"] == 0 for row in predictions)
    inputs = [call.args[0][0] for call in model.model.predict.call_args_list]
    np.testing.assert_allclose([row[0] for row in inputs], [0, 0.1, 0.2], atol=1e-8)
    assert all("geometry" not in row for row in predictions)
    with pytest.raises(ValueError, match="Unknown action"):
        model.step(initial, "invented")


def test_training_uses_only_recorded_before_action_and_after_states(sim):
    before = sim.reset({"force_limit": 1000})
    rows = []
    for action in ACTIONS:
        after = sim.evaluate([[action]])[0]["observation"]
        rows.extend({"before": before, "after": after, "action": action} for _ in range(4))
    model = StateDynamics(5, trees=4).fit(Dataset.from_list(rows))
    for action in ACTIONS:
        predicted = model.step(before, action)
        assert state_vector(predicted).shape == SCALE.shape
        assert np.all(np.isfinite(state_vector(predicted)))
    stop = model.step(before, "stop")
    np.testing.assert_array_equal(state_vector(stop), state_vector(before))
    assert stop["done"] and stop["outcome"] == "stopped"
    poisoned = {**before, "future_cut": 3, "future_state": {"force": 9999}}
    np.testing.assert_array_equal(model_features(before, "pull"), model_features(poisoned, "pull"))


def test_drift_metrics_use_physical_units_and_correct_attachment_scores(sim):
    truth = sim.reset({})
    prediction = copy.deepcopy(truth)
    prediction["position"] = (np.asarray(truth["position"]) + [0.003, 0.004, 0]).tolist()
    prediction["force"] += 2
    prediction["shape"] = (np.asarray(truth["shape"]) + 0.002).tolist()
    prediction["connected"] = [0, 1]
    prediction["torn_cells"] += 2
    errors = state_errors(prediction, truth)
    assert errors["position_error_mm"] == pytest.approx(5)
    assert errors["shape_mae_mm"] == pytest.approx(2)
    assert errors["force_error_n"] == 2
    assert errors["attachment_brier"] == 0.5
    assert errors["attachment_mask_accuracy"] == 0
    assert errors["torn_cell_error"] == 2


def test_drift_windows_preserve_counts_common_support_and_task_weighting(sim):
    observations = [sim.reset({"force_limit": 1000, "damage_step": 3})]
    for _ in range(4):
        observations.append(sim.step("probe")["observation"])
    episode = {
        "history": [{"action": "probe"}] * 4,
        "scenario_id": "test-0",
        "controller": "simulator",
        "budget": 1,
        "scenario": {"damage_step": 3},
    }
    model = Mock()
    model.step.side_effect = lambda before, action: command_state(before, action)
    rows = window_errors(model, observations, episode, 1, [1, 2, 4])
    assert len(rows) == (4 + 3 + 1) * 4
    assert all(row["start"] == 0 for row in rows if row["common_start"])
    assert any(row["phase"] == "crossing_scheduled_cut" for row in rows)
    report = aggregate_drift(
        [
            {"seed": 1, "scenario_id": "a", "errors": {"force_error_n": 1}},
            *[{"seed": 1, "scenario_id": "b", "errors": {"force_error_n": 9}}] * 20,
        ]
    )
    assert report["scenarios"] == 2 and report["metrics"]["force_error_n"] == 5
