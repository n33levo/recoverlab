import copy
import json

import faiss
import numpy as np
import pytest
from datasets import Dataset, load_from_disk

from recoverlab.controllers import decide
from recoverlab.experiment import scenarios
from recoverlab.learning import Dynamics, Memory, descriptor, features, targets
from recoverlab.simulator import ROOT


def test_connectivity_gate_rejects_a_visually_identical_incompatible_memory(sim):
    intact = sim.call("observe")["observation"]
    broken = sim.call("damage", side=0)["observation"]
    np.testing.assert_array_equal(descriptor(intact), descriptor(broken))
    memory = Memory(
        [
            {"scenario_id": "train-0", "before": intact, "actions": ["peel_left", "pull"]},
            {"scenario_id": "train-1", "before": broken, "actions": ["peel_right", "pull"]},
        ]
    )
    ordinary, stats = memory.retrieve(broken, gated=False, count=2)
    assert len(ordinary) == 2 and stats["incompatible_returned"] == 1
    gated, stats = memory.retrieve(broken, gated=True, count=2)
    assert len(gated) == 1 and gated[0]["scenario_id"] == "train-1"
    assert stats["rejected"] == 1 and stats["incompatible_returned"] == 0
    both_broken = sim.call("damage", side=1)["observation"]
    assert memory.retrieve(both_broken, gated=True)[0] == []


def test_byte_distances_and_large_dimension_overflow_against_int64_oracle():
    rng = np.random.default_rng(42)
    for dimension in [16, 33040, 65536]:
        vectors = rng.integers(0, 256, (9, dimension), dtype=np.int64)
        vectors[0] = 0
        vectors[-1] = 255
        query = np.zeros((1, dimension), dtype=np.float32)
        index = faiss.IndexScalarQuantizer(dimension, faiss.ScalarQuantizer.QT_8bit_direct)
        index.add(vectors.astype(np.float32))
        distances, ids = index.search(query, len(vectors))
        reference = np.square(vectors).sum(axis=1, dtype=np.int64)
        np.testing.assert_array_equal(ids[0], np.argsort(reference))
        np.testing.assert_allclose(
            distances[0], reference[ids[0]].astype(np.float32), rtol=0, atol=0
        )


def test_compact_replay_shuffle_gather_and_persistence_preserve_alignment(sim, tmp_path):
    before = sim.call("observe")["observation"]
    after = sim.step("probe")["observation"]
    rows = [
        {
            "id": i,
            "features": features(before, "probe").tolist(),
            "targets": targets(before, after).tolist(),
        }
        for i in range(512)
    ]
    dataset = Dataset.from_list(rows)
    destination = tmp_path / "replay"
    dataset.save_to_disk(str(destination))
    loaded = load_from_disk(str(destination)).shuffle(seed=42)
    indices = [7, 3, 7, 99, 0] * 40
    batch = loaded[indices]
    assert batch["id"] == [loaded[i]["id"] for i in indices]
    np.testing.assert_allclose(batch["features"], np.tile(rows[0]["features"], (200, 1)))
    assert loaded[[]]["id"] == []


def test_splits_are_reproducible_and_disjoint():
    config = json.loads((ROOT / "configs/pilot.json").read_text())
    a, b = scenarios(config), scenarios(config)
    assert a == b
    ids = [{r["id"] for r in a[split]} for split in a]
    assert all(not x & y for i, x in enumerate(ids) for y in ids[i + 1 :])
    assert not set(config["lengths"]["train"]) & set(config["lengths"]["test"])


def test_descriptor_rejects_nonfinite_inputs(sim):
    observation = copy.deepcopy(sim.call("observe")["observation"])
    observation["shape"][0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        descriptor(observation)


def test_empty_memory_falls_back_to_the_model(sim):
    from unittest.mock import Mock

    memory = Memory([])
    observation = sim.call("observe")["observation"]
    assert memory.retrieve(observation, gated=True)[0] == []
    model = Mock()
    model.rank.return_value = ["probe", "pull"]
    _, stats = decide(
        sim,
        observation,
        "compatible_retrieval",
        np.random.default_rng(1),
        memory=memory,
        model=model,
        budget=1,
    )
    assert stats["rollouts"] == 1
    assert stats["candidates"] == [["probe", "pull"]]


def test_controller_budget_counts_actual_rollouts_and_preserves_live_state(sim):
    observation = sim.call("observe")["observation"]
    action, details = decide(sim, observation, "simulator", np.random.default_rng(2), budget=2)
    assert details["rollouts"] == 2
    assert 0 < details["planning_physics_steps"] <= 2 * 2 * 16
    assert sim.call("observe")["observation"] == observation
    assert action in ("pull", "peel_left", "peel_right", "probe", "unload", "stop")


def test_training_column_projection_preserves_exact_predictions(sim):
    before = sim.call("observe")["observation"]
    rows = []
    for action in ("pull", "peel_left", "peel_right", "probe", "unload"):
        after = sim.evaluate([[action]])[0]["observation"]
        rows.extend(
            {
                "before": before,
                "after": after,
                "features": features(before, action).tolist(),
                "targets": targets(before, after).tolist(),
            }
            for _ in range(30)
        )
    dataset = Dataset.from_list(rows)
    reference = Dynamics(13)
    shuffled = dataset.shuffle(seed=7)
    reference.model.fit(
        np.asarray(shuffled["features"], dtype=np.float32),
        np.asarray(shuffled["targets"], dtype=np.float32),
    )
    projected = Dynamics(13).fit(dataset)
    np.testing.assert_array_equal(
        reference.model.predict(np.asarray(dataset["features"])),
        projected.model.predict(np.asarray(dataset["features"])),
    )
