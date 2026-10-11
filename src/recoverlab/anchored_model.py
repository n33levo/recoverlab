"""Predict absolute gripper-relative response without accumulating pose corrections."""

import numpy as np

from .damage_model import DamageDynamics, reconstruct, residual_features, residual_target, summarize
from .world_model import SCALE, command_state


class AnchoredDynamics(DamageDynamics):
    @staticmethod
    def features(observation, action):
        counts = observation["num_bodies"]
        peak = observation["max_force"] / observation["force_limit"]
        if not np.isfinite(counts) or counts < 1 or not np.isfinite(peak) or peak < 0:
            raise ValueError("Finite positive body count and nonnegative load history required")
        return np.concatenate([residual_features(observation, action), [counts / 240, peak]])

    @staticmethod
    def target(before, after, action):
        target = residual_target(before, after, action)
        command = command_state(before, action)
        target[:3] = (np.asarray(after["position"]) - after["gripper_position"]) / SCALE[:3]
        lag = after["angle"] - after["gripper_angle"]
        target[3] = np.arctan2(np.sin(lag), np.cos(lag)) / SCALE[3]
        nominal = np.array(
            [
                *(np.asarray(command["gripper_position"]) - before["gripper_position"]),
                command["gripper_angle"] - before["gripper_angle"],
            ]
        )
        executed = np.array(
            [
                *(np.asarray(after["gripper_position"]) - before["gripper_position"]),
                after["gripper_angle"] - before["gripper_angle"],
            ]
        )
        dimension = int(np.argmax(np.abs(nominal)))
        fraction = executed[dimension] / nominal[dimension] if nominal[dimension] else 1.0
        return np.concatenate([target, [after["num_bodies"] / 240, np.clip(fraction, 0, 1)]])

    @staticmethod
    def decode(before, action, output, mask=None):
        if before["done"] or action == "stop":
            return reconstruct(before, action, np.zeros(22), mask)
        if np.shape(output) != (24,) or not np.isfinite(output).all():
            raise ValueError("Expected 24 finite response coordinates")
        command = command_state(before, action)
        adjusted = np.array(output[:22], copy=True)
        # Only a force violation interrupts an action before the nominal endpoint.
        fraction = float(np.clip(output[23], 0, 1)) if output[8] > 1 else 1.0
        delta = np.asarray(command["gripper_position"]) - before["gripper_position"]
        rotation = command["gripper_angle"] - before["gripper_angle"]
        grip = np.asarray(before["gripper_position"]) + fraction * delta
        grip_angle = before["gripper_angle"] + fraction * rotation
        adjusted[:3] = (grip + output[:3] * SCALE[:3] - before["position"] - delta) / SCALE[:3]
        adjusted[3] = (grip_angle + output[3] * SCALE[3] - before["angle"] - rotation) / SCALE[3]
        result = reconstruct(before, action, adjusted, mask)
        result["num_bodies"] = float(np.clip(output[22] * 240, before["num_bodies"], 240))
        result["gripper_position"] = grip.tolist()
        result["gripper_angle"] = float(grip_angle)
        result["simulation_time"] = before["simulation_time"] + fraction * (16 / 120)
        return result

    @staticmethod
    def merge_modes(belief):
        result = summarize(belief)
        result["num_bodies"] = float(
            sum(m.probability * m.observation["num_bodies"] for m in belief)
        )
        return result
