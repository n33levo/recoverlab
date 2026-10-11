import copy
from unittest.mock import Mock

import numpy as np
import pytest
from datasets import Dataset

from recoverlab.anchored_model import AnchoredDynamics
from recoverlab.damage_model import Mode, attachment_mask
from recoverlab.simulator import ACTIONS
from recoverlab.world_model import SCALE, state_vector


def test_absolute_anchor_round_trips_actual_physics_and_body_count(sim):
    before = sim.reset({"force_limit": 1000})
    for action in ACTIONS:
        after = sim.evaluate([[action]])[0]["observation"]
        output = AnchoredDynamics.target(before, after, action)
        prediction = AnchoredDynamics.decode(before, action, output, attachment_mask(after))
        # The worker applies commands in f32; Python's nominal endpoint uses f64.
        np.testing.assert_allclose(state_vector(prediction), state_vector(after), atol=1e-8)
        assert prediction["num_bodies"] == pytest.approx(after["num_bodies"])


def test_constant_learned_offset_does_not_accumulate_across_steps(sim):
    before = sim.reset({"force_limit": 1000})
    model = AnchoredDynamics(1)
    model.model = Mock()
    output = np.zeros(24)
    output[0] = 0.0001 / SCALE[0]
    output[19:21] = 1
    output[22] = before["num_bodies"] / 240
    output[23] = 1
    model.model.predict.side_effect = lambda x: np.tile(output, (len(x), 1))
    state = before
    for _ in range(8):
        state = model.step(state, "probe")
        assert state["position"][0] - state["gripper_position"][0] == pytest.approx(0.0001)
    assert before["step"] == 0


def test_fragmentation_history_is_predicted_and_probability_weighted(sim):
    before = sim.reset({})
    after = copy.deepcopy(before)
    after["num_bodies"] = 10
    merged = AnchoredDynamics.merge_modes([Mode(0.75, before), Mode(0.25, after)])
    assert merged["num_bodies"] == 4
    poisoned = {**before, "future_cut": 5, "future_num_bodies": 1000}
    np.testing.assert_array_equal(
        AnchoredDynamics.features(before, "pull"), AnchoredDynamics.features(poisoned, "pull")
    )
    with pytest.raises(ValueError, match="body count"):
        AnchoredDynamics.features({**before, "num_bodies": float("nan")}, "pull")


def test_anchored_fit_uses_only_current_state_and_projects_irreversible_state(sim):
    before = sim.reset({"force_limit": 1000})
    rows = []
    for action in ACTIONS:
        after = sim.evaluate([[action]])[0]["observation"]
        rows.extend(
            {"before": before, "after": after, "action": action, "scenario_id": "train-0"}
            for _ in range(4)
        )
    model = AnchoredDynamics(4, trees=4).fit(Dataset.from_list(rows))
    belief = model.rollout_many(before, [["probe", "pull"]])[0]
    assert sum(m.probability for m in belief) == pytest.approx(1)
    assert all(m.observation["num_bodies"] >= before["num_bodies"] for m in belief)
    assert all(np.isfinite(state_vector(m.observation)).all() for m in belief)
    assert model.decode(before, "stop", np.zeros(24))["outcome"] == "stopped"
    assert model.calibrate(Dataset.from_list(rows))["force_margin"] >= 0


@pytest.mark.parametrize("action", ["pull", "peel_left", "peel_right"])
def test_early_force_stop_is_not_mislabeled_as_component_compliance(sim, action):
    before = sim.reset({"force_limit": 0.01})
    after = sim.step(action)["observation"]
    assert after["outcome"] == "force_violation"
    target = AnchoredDynamics.target(before, after, action)
    assert 0 < target[23] < 1
    prediction = AnchoredDynamics.decode(before, action, target, attachment_mask(after))
    np.testing.assert_allclose(prediction["position"], after["position"], atol=1e-8)
    np.testing.assert_allclose(prediction["gripper_position"], after["gripper_position"], atol=1e-8)
    assert prediction["angle"] == pytest.approx(after["angle"], abs=1e-8)
    assert prediction["outcome"] == "force_violation"
