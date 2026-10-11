"""Compact transition learning and retrieval with an explicit connectivity gate."""

import faiss
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from .simulator import ACTIONS

# Six fixture/load coordinates and ten mass-weighted shape statistics, in fixed units.
LOW = np.array([-0.3, -0.04, -0.65, 0, 0.3, 0.025, -1, -0.1, -0.2, 0, 0, 0, -2, 0, -0.5, 0])
HIGH = np.array([0.3, 1.2, 0.65, 1.5, 1.5, 0.2, 1, 1.2, 0.2, 2, 1, 0.3, 0, 2, 0.5, 1.5])


def coordinates(observation):
    values = np.array(
        [
            observation["position"][0],
            observation["position"][1],
            observation["angle"],
            observation["force"] / observation["force_limit"],
            observation["length"],
            observation["thickness"],
            *observation["shape"],
        ],
        dtype=np.float64,
    )
    if values.shape != LOW.shape or not np.all(np.isfinite(values)):
        raise ValueError("Descriptor must have 16 finite physical coordinates")
    return (values - LOW) / (HIGH - LOW)


def descriptor(observation):
    return np.rint(np.clip(coordinates(observation), 0, 1) * 255).astype(np.float32)


def mask(observation):
    return int(observation["connected"][0]) | (int(observation["connected"][1]) << 1)


def features(observation, action):
    action_id = ACTIONS.index(action)
    return np.concatenate(
        [
            coordinates(observation),
            np.asarray(observation["connected"], dtype=float),
            [
                observation["torn_cells"] / 240,
                observation["force_limit"] / 20,
                observation["gripper_position"][0] - observation["position"][0],
                observation["gripper_position"][1] - observation["position"][1],
                observation["gripper_angle"] - observation["angle"],
                *observation["velocity"],
                observation["angular_velocity"],
            ],
            np.eye(len(ACTIONS))[action_id],
        ]
    ).astype(np.float32)


def targets(before, after):
    return np.array(
        [
            after["force"] / after["force_limit"],
            after["position"][1] - before["position"][1],
            *map(float, after["connected"]),
            float(after["torn_cells"] > before["torn_cells"]),
        ],
        dtype=np.float32,
    )


def cost(observation):
    if observation["outcome"] == "force_violation":
        return 100.0 + observation["max_force"] / observation["force_limit"]
    if observation["outcome"] == "success":
        return -10.0
    return (
        0.3 * sum(observation["connected"])
        - 5 * observation["position"][1]
        + 0.15 * observation["force"] / observation["force_limit"]
    )


class Dynamics:
    def __init__(self, seed=7):
        self.model = ExtraTreesRegressor(
            n_estimators=64,
            min_samples_leaf=3,
            max_depth=16,
            random_state=seed,
            n_jobs=1,
        )
        self.force_margin = 0.0

    def fit(self, dataset):
        x, y = [], []
        for batch in (
            dataset.select_columns(["features", "targets"]).shuffle(seed=7).iter(batch_size=128)
        ):
            x.extend(batch["features"])
            y.extend(batch["targets"])
        if not x:
            raise ValueError("Cannot train on an empty dataset")
        self.model.fit(np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float32))
        return self

    def calibrate(self, dataset):
        prediction = self.model.predict(np.asarray(dataset["features"]))
        residual = np.asarray(dataset["targets"])[:, 0] - prediction[:, 0]
        self.force_margin = max(0.0, float(np.quantile(residual, 0.95)))

    def rank(self, observation):
        prediction = self.model.predict(np.stack([features(observation, a) for a in ACTIONS]))
        score = (
            0.3 * prediction[:, 2:4].sum(axis=1)
            - 5 * prediction[:, 1]
            + 0.15 * prediction[:, 0]
            + 3 * np.maximum(prediction[:, 0] + self.force_margin - 1, 0)
        )
        return [ACTIONS[i] for i in np.argsort(score, kind="stable")]

    def metrics(self, dataset):
        truth = np.asarray(dataset["targets"])
        prediction = self.model.predict(np.asarray(dataset["features"]))
        persistence = np.array(
            [
                [
                    row["before"]["force"] / row["before"]["force_limit"],
                    0,
                    *map(float, row["before"]["connected"]),
                    0,
                ]
                for row in dataset
            ]
        )
        return {
            "n_transitions": len(dataset),
            "model_mae": np.abs(prediction - truth).mean(axis=0).tolist(),
            "persistence_mae": np.abs(persistence - truth).mean(axis=0).tolist(),
            "targets": ["force_ratio", "delta_y", "left_connected", "right_connected", "new_tear"],
            "force_margin": self.force_margin,
            "force_upper_bound_coverage": float(
                np.mean(truth[:, 0] <= prediction[:, 0] + self.force_margin)
            ),
        }


class Memory:
    def __init__(self, records):
        self.records = records
        self.codes = (
            np.stack([descriptor(row["before"]) for row in records])
            if records
            else np.empty((0, 16), dtype=np.float32)
        )
        self.masks = np.array([mask(row["before"]) for row in records])
        self.index = self._index(np.arange(len(records)))
        self.partitions = {
            key: (ids, self._index(ids))
            for key in range(4)
            if len(ids := np.flatnonzero(self.masks == key))
        }

    def _index(self, ids):
        index = faiss.IndexScalarQuantizer(
            16, faiss.ScalarQuantizer.QT_8bit_direct, faiss.METRIC_L2
        )
        index.add(np.ascontiguousarray(self.codes[ids]))
        return index

    def retrieve(self, observation, *, gated, count=3):
        if type(count) is not int or count <= 0:
            raise ValueError("count must be positive")
        if not self.records:
            return [], {"eligible": 0, "rejected": 0, "incompatible_returned": 0}
        if gated:
            partition = self.partitions.get(mask(observation))
            if partition is None:
                return [], {
                    "eligible": 0,
                    "rejected": len(self.records),
                    "incompatible_returned": 0,
                }
            ids, index = partition
        else:
            ids, index = np.arange(len(self.records)), self.index
        query = descriptor(observation)[None, :]
        # Search progressively when many neighboring frames recommend the same continuation.
        k = min(16, len(ids))
        selected = []
        while True:
            distances, neighbors = index.search(query, k)
            selected, seen = [], set()
            for distance, local_id in zip(distances[0], neighbors[0], strict=True):
                record = self.records[int(ids[local_id])]
                sequence = tuple(record["actions"])
                if sequence in seen:
                    continue
                seen.add(sequence)
                selected.append({**record, "distance": float(distance)})
                if len(selected) == count:
                    break
            if len(selected) == count or k == len(ids):
                break
            k = min(k * 2, len(ids))
        return selected, {
            "eligible": len(ids),
            "rejected": len(self.records) - len(ids),
            "incompatible_returned": sum(
                mask(row["before"]) != mask(observation) for row in selected
            ),
        }
