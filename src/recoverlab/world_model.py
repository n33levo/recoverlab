"""A recursive reduced-state dynamics model with explicit physical projections."""

import copy

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from .simulator import ACTIONS

SCALE = np.array([0.3, 1.2, 0.12, 0.65, 0.5, 0.5, 0.5, 2, 1, *([1.0] * 10), 1, 1, 240])
MOTIONS = {
    "pull": ([0, 0.045, 0], 0),
    "peel_left": ([-0.025, 0.025, 0], -0.13),
    "peel_right": ([0.025, 0.025, 0], 0.13),
    "probe": ([0, 0.006, 0], 0),
    "unload": ([0, -0.02, 0], 0),
}


def state_vector(observation):
    limit = observation["force_limit"]
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("Positive finite force limit required")
    values = np.array(
        [
            *observation["position"],
            observation["angle"],
            *observation["velocity"],
            observation["angular_velocity"],
            observation["force"] / limit,
            *observation["shape"],
            *observation["connected"],
            observation["torn_cells"],
        ],
        dtype=float,
    )
    if values.shape != SCALE.shape or not np.all(np.isfinite(values)):
        raise ValueError("Expected 22 finite reduced-state coordinates")
    return values / SCALE


def model_features(observation, action):
    return np.concatenate(
        [
            state_vector(observation),
            np.asarray(observation["gripper_position"])[:2] / [0.3, 1.2],
            [
                observation["gripper_angle"] / 0.65,
                observation["length"] / 1.5,
                observation["thickness"] / 0.1,
                observation["force_limit"] / 20,
            ],
            np.eye(len(ACTIONS))[ACTIONS.index(action)],
        ]
    )


def command_state(observation, action):
    predicted = copy.deepcopy(
        {key: value for key, value in observation.items() if key != "geometry"}
    )
    predicted["observation_mode"] = "prediction"
    if action == "stop":
        predicted.update(done=True, outcome="stopped")
        return predicted
    if action not in MOTIONS:
        raise ValueError(f"Unknown action: {action}")
    delta, rotation = MOTIONS[action]
    predicted["gripper_position"] = np.clip(
        np.asarray(observation["gripper_position"]) + delta,
        [-0.3, -0.04, 0],
        [0.3, 1.2, 0],
    ).tolist()
    predicted["gripper_angle"] = float(
        np.clip(observation["gripper_angle"] + rotation, -0.65, 0.65)
    )
    predicted["step"] = observation["step"] + 1
    predicted["simulation_time"] = observation["simulation_time"] + 16 / 120
    return predicted


def persistence_step(observation, action, *, velocity=False):
    predicted = command_state(observation, action)
    if velocity and action != "stop":
        predicted["position"] = (
            np.asarray(observation["position"]) + np.asarray(observation["velocity"]) * (16 / 120)
        ).tolist()
        predicted["angle"] = observation["angle"] + observation["angular_velocity"] * (16 / 120)
    return predicted


class StateDynamics:
    def __init__(self, seed, *, trees=64, min_samples_leaf=3, max_depth=16):
        self.model = ExtraTreesRegressor(
            n_estimators=trees,
            min_samples_leaf=min_samples_leaf,
            max_depth=max_depth,
            random_state=seed,
            n_jobs=1,
        )

    def fit(self, dataset):
        inputs, outputs = [], []
        for row in dataset.select_columns(["before", "after", "action"]):
            if row["action"] == "stop":
                continue
            before, after = state_vector(row["before"]), state_vector(row["after"])
            target = after - before
            target[19:21] = after[19:21]
            inputs.append(model_features(row["before"], row["action"]))
            outputs.append(target)
        if not inputs:
            raise ValueError("No motion transitions to train on")
        self.model.fit(np.asarray(inputs), np.asarray(outputs))
        return self

    def step(self, observation, action):
        predicted = command_state(observation, action)
        if action == "stop":
            return predicted
        before = state_vector(observation)
        output = self.model.predict(model_features(observation, action)[None])[0]
        after = before + output
        after[19:21] = np.minimum(before[19:21], np.clip(output[19:21], 0, 1))
        after[21] = np.clip(after[21], before[21], 1)
        after[8] = max(0, after[8])
        physical = after * SCALE
        shape = physical[9:19]
        shape[3:6] = np.maximum(shape[3:6], 0)
        for low, high in ((6, 7), (8, 9)):
            shape[low], shape[high] = min(shape[low], shape[high]), max(shape[low], shape[high])
        predicted.update(
            position=physical[:3].tolist(),
            angle=float(physical[3]),
            velocity=physical[4:7].tolist(),
            angular_velocity=float(physical[7]),
            force=float(physical[8] * observation["force_limit"]),
            shape=shape.tolist(),
            connected=after[19:21].tolist(),
            torn_cells=float(physical[21]),
        )
        predicted["max_force"] = max(observation["max_force"], predicted["force"])
        state_vector(predicted)
        return predicted

    def rollout(self, observation, actions):
        states = []
        for action in actions:
            observation = self.step(observation, action)
            states.append(observation)
        return states


def state_errors(prediction, truth):
    probabilities = np.asarray(prediction["connected"], dtype=float)
    connections = np.asarray(truth["connected"], dtype=float)
    return {
        "position_error_mm": float(
            np.linalg.norm(np.asarray(prediction["position"]) - truth["position"]) * 1000
        ),
        "angle_error_rad": abs(prediction["angle"] - truth["angle"]),
        "force_error_n": abs(prediction["force"] - truth["force"]),
        "shape_mae_mm": float(
            np.mean(np.abs(np.asarray(prediction["shape"]) - truth["shape"])) * 1000
        ),
        "attachment_brier": float(np.mean(np.square(probabilities - connections))),
        "attachment_mask_accuracy": float(
            np.array_equal(probabilities >= 0.5, connections.astype(bool))
        ),
        "torn_cell_error": abs(prediction["torn_cells"] - truth["torn_cells"]),
    }
