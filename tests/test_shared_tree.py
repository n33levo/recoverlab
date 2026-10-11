import itertools

import pytest

from recoverlab.controllers import SEQUENCES
from recoverlab.damage_study import evaluate_sequences


@pytest.mark.parametrize("damage_step", [None, 1, 3])
def test_prefix_reuse_matches_every_candidate_after_tearing(sim, damage_step):
    before = sim.reset({"force_limit": 1000, "damage_step": damage_step})
    sequences = [list(s) for s in SEQUENCES]
    sequences += [["probe"], ["probe", "pull", "peel_left"], ["probe", "pull", "stop"]]
    for _ in range(5):
        for offset in range(0, len(sequences), 11):
            subset = sequences[offset : offset + 11]
            expected = evaluate_sequences(sim, subset)
            shared = sim.evaluate_shared(subset)
            assert sim.call("observe")["observation"] == before
            for actual, reference in zip(shared["candidates"], expected, strict=True):
                assert actual["actions"] == reference["actions"]
                assert actual["observation"] == reference["observation"]
                assert len(actual["transitions"]) == len(reference["transitions"])
                for a, b in zip(actual["transitions"], reference["transitions"], strict=True):
                    assert {k: v for k, v in a.items() if k != "simulation_ms"} == {
                        k: v for k, v in b.items() if k != "simulation_ms"
                    }
            assert shared["computed_physics_steps"] <= sum(
                t["physics_steps"] for c in expected for t in c["transitions"]
            )
        before = sim.step("probe")["observation"]


def test_shared_tree_counts_unique_edges_not_repeated_candidate_steps(sim):
    sim.reset({"force_limit": 1000, "tear_strain": 0.8})
    sequences = list(itertools.product(("probe", "pull"), repeat=2))
    result = sim.evaluate_shared(sequences)
    assert result["computed_actions"] == 6
    assert result["computed_physics_steps"] == 6 * 16
    assert result["cache_hits"] == 2
    duplicate = sim.evaluate_shared([["probe", "pull"]] * 11)
    assert duplicate["computed_actions"] == 2 and duplicate["cache_hits"] == 20
    assert duplicate["computed_physics_steps"] == 32


@pytest.mark.parametrize("sequences", [[], [["pull"]] * 12, [["pull"] * 5], [["unknown"]]])
def test_bad_shared_requests_leave_the_live_state_unchanged(sim, sequences):
    before = sim.call("observe")
    with pytest.raises(ValueError):
        sim.evaluate_shared(sequences)
    assert sim.call("observe") == before


def test_shared_terminal_prefixes_are_not_stepped_and_cache_is_not_reused_across_actions(sim):
    sim.reset({"force_limit": 0.01})
    first = sim.evaluate_shared([["pull", "pull"], ["pull", "peel_left"], ["stop", "pull"]])
    assert first["computed_actions"] == 2
    assert all(len(c["transitions"]) == 1 for c in first["candidates"])
    sim.step("stop")
    with pytest.raises(ValueError, match="terminal"):
        sim.evaluate_shared([["probe"]])
    sim.reset({"force_limit": 1000, "damage_step": 1, "tear_strain": 0.8})
    initial = sim.evaluate_shared([["probe"]])["candidates"][0]["observation"]
    assert initial["connected"] == [True, True]
    sim.step("probe")
    after = sim.evaluate_shared([["probe"]])["candidates"][0]["observation"]
    assert after["connected"] == [False, True]
