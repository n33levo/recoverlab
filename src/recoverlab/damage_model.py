"""Command-relative dynamics with separate irreversible attachment futures."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

from .simulator import ACTIONS
from .world_model import SCALE, command_state, model_features, state_vector


def attachment_mask(observation):
    values = np.asarray(observation["connected"])
    if values.shape != (2,) or not np.all((values == 0) | (values == 1)):
        raise ValueError("A physical branch requires two binary attachment states")
    return int(values[0]) | (int(values[1]) << 1)


def command_following_step(observation, action):
    result = command_state(observation, action)
    if action == "stop" or observation["done"]:
        return command_state(observation, "stop") if action == "stop" else dict(observation)
    displacement = np.asarray(result["gripper_position"]) - observation["gripper_position"]
    rotation = result["gripper_angle"] - observation["gripper_angle"]
    result["position"] = (np.asarray(observation["position"]) + displacement).tolist()
    result["angle"] = observation["angle"] + rotation
    result["velocity"] = (displacement / (16 / 120)).tolist()
    result["angular_velocity"] = rotation / (16 / 120)
    return result


def residual_features(observation, action):
    values = model_features(observation, action)
    values[:3] -= np.asarray(observation["gripper_position"]) / SCALE[:3]
    values[3] -= observation["gripper_angle"] / SCALE[3]
    return values


def residual_target(before, after, action):
    target = state_vector(after) - state_vector(command_following_step(before, action))
    absolute = state_vector(after)
    target[4:9] = absolute[4:9]
    target[19:21] = absolute[19:21]
    return target


def reconstruct(before, action, output, mask=None):
    result = command_following_step(before, action)
    if before["done"] or action == "stop":
        return result
    after = state_vector(result) + output
    after[4:9] = output[4:9]
    after[8] = max(0.0, after[8])
    after[19:21] = (
        [mask & 1, (mask >> 1) & 1]
        if mask is not None
        else np.minimum(state_vector(before)[19:21], np.clip(output[19:21], 0, 1))
    )
    after[21] = np.clip(after[21], state_vector(before)[21], 1)
    physical = after * SCALE
    shape = physical[9:19]
    shape[3:6] = np.maximum(shape[3:6], 0)
    for low, high in ((6, 7), (8, 9)):
        shape[low], shape[high] = min(shape[low], shape[high]), max(shape[low], shape[high])
    result.update(
        position=physical[:3].tolist(),
        angle=float(np.arctan2(np.sin(physical[3]), np.cos(physical[3]))),
        velocity=physical[4:7].tolist(),
        angular_velocity=float(physical[7]),
        force=float(physical[8] * before["force_limit"]),
        shape=shape.tolist(),
        connected=after[19:21].tolist(),
        torn_cells=float(physical[21]),
    )
    result["max_force"] = max(before["max_force"], result["force"])
    # These are model-estimated terminal events, not copied simulator outcomes.
    result["outcome"] = (
        "force_violation"
        if result["force"] > result["force_limit"]
        else "success"
        if max(result["connected"]) < 0.5 and result["position"][1] >= 0.32
        else "timeout"
        if result["step"] >= 24
        else "running"
    )
    result["done"] = result["outcome"] != "running"
    state_vector(result)
    return result


class ResidualDynamics:
    features = staticmethod(residual_features)
    target = staticmethod(residual_target)
    decode = staticmethod(reconstruct)

    def __init__(self, seed, **settings):
        self.settings = {
            "n_estimators": settings.get("trees", 64),
            "min_samples_leaf": settings.get("min_samples_leaf", 3),
            "max_depth": settings.get("max_depth", 16),
            "random_state": seed,
            "n_jobs": 1,
        }
        self.model = ExtraTreesRegressor(**self.settings)

    def fit(self, dataset):
        rows = [row for row in dataset if row["action"] in ACTIONS]
        if not rows:
            raise ValueError("No motion transitions to train on")
        x = np.stack([self.features(row["before"], row["action"]) for row in rows])
        y = np.stack([self.target(row["before"], row["after"], row["action"]) for row in rows])
        self.model.fit(x, y)
        return self

    def step_many(self, observations, actions):
        if len(observations) != len(actions):
            raise ValueError("One action required per state")
        if not observations:
            return []
        active = [i for i, o in enumerate(observations) if not o["done"] and actions[i] != "stop"]
        results = [command_following_step(o, a) for o, a in zip(observations, actions, strict=True)]
        if active:
            outputs = self.model.predict(
                np.stack([self.features(observations[i], actions[i]) for i in active])
            )
            for i, output in zip(active, outputs, strict=True):
                results[i] = self.decode(observations[i], actions[i], output)
        return results

    def step(self, observation, action):
        return self.step_many([observation], [action])[0]


@dataclass
class Mode:
    probability: float
    observation: dict


def summarize(belief):
    if not belief or not np.isclose(sum(m.probability for m in belief), 1):
        raise ValueError("Mode probabilities must sum to one")
    result = dict(belief[0].observation)
    physical = sum(m.probability * state_vector(m.observation) for m in belief) * SCALE
    result.update(
        position=physical[:3].tolist(),
        angle=float(physical[3]),
        velocity=physical[4:7].tolist(),
        angular_velocity=float(physical[7]),
        force=float(physical[8] * result["force_limit"]),
        shape=physical[9:19].tolist(),
        connected=physical[19:21].tolist(),
        torn_cells=float(physical[21]),
        max_force=float(sum(m.probability * m.observation["max_force"] for m in belief)),
        observation_mode="distribution_summary",
        outcome="distribution_summary",
        done=all(m.observation["done"] for m in belief),
    )
    return result


class DamageDynamics(ResidualDynamics):
    merge_modes = staticmethod(summarize)

    def __init__(self, seed, **settings):
        super().__init__(seed, **settings)
        self.topology = ExtraTreesClassifier(**self.settings)
        self.experts = {}
        self.force_margin = None

    def fit(self, dataset):
        rows = [row for row in dataset if row["action"] in ACTIONS]
        if not rows:
            raise ValueError("No motion transitions to train on")
        for row in rows:
            before, after = attachment_mask(row["before"]), attachment_mask(row["after"])
            if after & ~before:
                raise ValueError("Training transition reconnects a broken attachment")
        x = np.stack([self.features(row["before"], row["action"]) for row in rows])
        y = np.stack([self.target(row["before"], row["after"], row["action"]) for row in rows])
        labels = np.array([attachment_mask(row["after"]) for row in rows])
        self.model.fit(x, y)
        self.topology.fit(x, labels)
        self.experts = {
            int(mask): ExtraTreesRegressor(**self.settings).fit(
                x[labels == mask], y[labels == mask]
            )
            for mask in np.unique(labels)
        }
        return self

    def advance_many(self, beliefs, actions):
        if len(beliefs) != len(actions):
            raise ValueError("One action required per belief")
        flattened, candidates = [], [[] for _ in beliefs]
        for i, (belief, action) in enumerate(zip(beliefs, actions, strict=True)):
            summarize(belief)
            for mode in belief:
                attachment_mask(mode.observation)
                if mode.observation["done"] or action == "stop":
                    candidates[i].append(
                        Mode(mode.probability, command_following_step(mode.observation, action))
                    )
                else:
                    flattened.append((i, mode, action))
        if flattened:
            x = np.stack([self.features(m.observation, a) for _, m, a in flattened])
            probabilities = self.topology.predict_proba(x)
            reachable = np.zeros((len(x), 4))
            for j, (_, mode, _) in enumerate(flattened):
                before_mask = attachment_mask(mode.observation)
                for column, mask in enumerate(self.topology.classes_):
                    if not int(mask) & ~before_mask:
                        reachable[j, int(mask)] = probabilities[j, column]
                if reachable[j].sum() == 0:
                    reachable[j, before_mask] = 1
                reachable[j] /= reachable[j].sum()
            for mask in range(4):
                ids = np.flatnonzero(reachable[:, mask] > 0)
                if not len(ids):
                    continue
                outputs = self.experts.get(mask, self.model).predict(x[ids])
                for j, output in zip(ids, outputs, strict=True):
                    i, mode, action = flattened[j]
                    candidates[i].append(
                        Mode(
                            mode.probability * float(reachable[j, mask]),
                            self.decode(mode.observation, action, output, mask),
                        )
                    )
        results = []
        for candidates_for_state in candidates:
            merged = []
            # Keep terminal/nonterminal modes separate; otherwise an absorbing failure can vanish.
            keys = {
                (attachment_mask(m.observation), m.observation["outcome"])
                for m in candidates_for_state
            }
            for mask, outcome in sorted(keys):
                modes = [
                    m
                    for m in candidates_for_state
                    if (attachment_mask(m.observation), m.observation["outcome"]) == (mask, outcome)
                ]
                probability = sum(m.probability for m in modes)
                state = self.merge_modes(
                    [Mode(m.probability / probability, m.observation) for m in modes]
                )
                state.update(
                    connected=[mask & 1, (mask >> 1) & 1],
                    outcome=outcome,
                    done=outcome != "running",
                    observation_mode="prediction",
                )
                merged.append(Mode(probability, state))
            results.append(merged)
        return results

    def rollout_many(self, observation, sequences):
        if not sequences or not sequences[0] or len({len(s) for s in sequences}) != 1:
            raise ValueError("Equal, nonempty action-sequence lengths required")
        beliefs = [[Mode(1.0, observation)] for _ in sequences]
        for offset in range(len(sequences[0])):
            beliefs = self.advance_many(beliefs, [s[offset] for s in sequences])
        return beliefs

    def calibrate(self, dataset, quantile=0.9):
        rows = [row for row in dataset if row["action"] in ACTIONS]
        if not rows or not 0 < quantile < 1:
            raise ValueError("Calibration requires transitions and a quantile in (0, 1)")
        beliefs = self.advance_many(
            [[Mode(1, row["before"])] for row in rows], [row["action"] for row in rows]
        )
        maxima = {}
        for row, belief in zip(rows, beliefs, strict=True):
            predicted = max(m.observation["force"] for m in belief) / row["before"]["force_limit"]
            residual = row["after"]["force"] / row["before"]["force_limit"] - predicted
            key = row["scenario_id"]
            maxima[key] = max(maxima.get(key, 0.0), residual)
        self.force_margin = float(np.quantile(list(maxima.values()), quantile, method="higher"))
        return {"scenario_residuals": maxima, "force_margin": self.force_margin}
