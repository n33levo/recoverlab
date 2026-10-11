import numpy as np
import pytest


def test_real_solid_fracture_preserves_geometry_and_changes_connectivity(sim):
    before = sim.call("observe", geometry=True)["observation"]
    assert all(len(cell) == 4 for body in before["geometry"] for cell in body["cells"])
    assert sum(len(body["cells"]) for body in before["geometry"]) == 240
    after = sim.call("damage", side=0)["observation"]
    assert before["connected"] == [True, True]
    assert after["connected"] == [False, True]
    np.testing.assert_allclose(before["shape"], after["shape"], atol=2e-6)
    assert sim.call("damage", side=0)["torn_cells"] == 0
    assert sim.call("damage", side=1)["observation"]["connected"] == [False, False]


def test_branches_are_independent_and_leave_live_world_unchanged(sim):
    before = sim.step("pull")["observation"]
    branches = sim.evaluate([["peel_left"], ["peel_right"], ["peel_left"]])
    assert sim.call("observe")["observation"] == before
    assert branches[0]["observation"] == branches[2]["observation"]
    sim.call("save", name="a")
    actual = sim.step("peel_left")["observation"]
    sim.call("restore", name="a")
    replayed = sim.step("peel_left")["observation"]
    np.testing.assert_allclose(actual["shape"], replayed["shape"], atol=1e-6)
    np.testing.assert_allclose(actual["force"], replayed["force"], rtol=1e-5)
    assert actual["connected"] == replayed["connected"]


def test_future_external_damage_is_hidden_from_rollouts(sim):
    sim.reset({"damage_step": 1, "tear_strain": 0.8, "force_limit": 100})
    branch = sim.evaluate([["probe"]])[0]["observation"]
    actual = sim.step("probe")["observation"]
    assert branch["connected"] == [True, True]
    assert actual["connected"] == [False, True]


def test_extraction_requires_disconnect_and_distance(sim):
    sim.reset({"force_limit": 100})
    sim.call("damage", side=0)
    sim.call("damage", side=1)
    for _ in range(7):
        obs = sim.step("pull")["observation"]
        assert not obs["done"]
    assert sim.step("pull")["observation"]["outcome"] == "success"


def test_force_violation_is_not_silently_clamped(sim):
    sim.reset({"force_limit": 0.1})
    result = sim.step("pull")
    obs = result["observation"]
    assert obs["done"] and obs["outcome"] == "force_violation"
    assert obs["force"] > obs["force_limit"]
    assert obs["simulation_time"] == pytest.approx(result["physics_steps"] / 120, rel=1e-6)


@pytest.mark.parametrize(
    "op,arguments",
    [
        ("step", {"action": "teleport"}),
        ("evaluate", {"actions": []}),
        ("evaluate", {"actions": [["pull"]] * 7}),
        ("evaluate", {"actions": [["pull"] * 5]}),
        ("evaluate", {"actions": [["pull"], ["invalid"]]}),
        ("damage", {"side": 2}),
        ("reset", {"scenario": {"thickness": -1}}),
        ("reset", {"scenario": {"unrecognized": 1}}),
        ("restore", {"name": "missing"}),
    ],
)
def test_invalid_commands_do_not_change_state(sim, op, arguments):
    before = sim.call("observe")
    with pytest.raises(ValueError):
        sim.call(op, **arguments)
    assert sim.call("observe") == before


def test_stop_and_timeout_are_distinct_from_success(sim):
    stopped = sim.step("stop")
    assert stopped["observation"]["outcome"] == "stopped"
    assert stopped["physics_steps"] == stopped["torn_cells"] == stopped["simulation_ms"] == 0
    with pytest.raises(ValueError, match="terminal"):
        sim.step("pull")
    with pytest.raises(ValueError, match="terminal"):
        sim.call("damage", side=0)
    with pytest.raises(ValueError, match="terminal"):
        sim.evaluate([["pull"]])
    sim.reset({"max_steps": 1})
    assert sim.step("probe")["observation"]["outcome"] == "timeout"


@pytest.mark.parametrize("side", [0, 1])
def test_natural_tearing_and_repeated_damage_remain_finite(sim, side):
    sim.reset({"tear_strain": 0.08, "force_limit": 100, "damage_step": 3, "damage_side": side})
    for _ in range(12):
        obs = sim.step("pull")["observation"]
        assert np.all(np.isfinite(obs["shape"]))
        if obs["done"]:
            break
    assert obs["torn_cells"] > 0
    assert obs["outcome"] == "success"


def test_compliant_grasp_allows_load_redistribution_after_damage(sim):
    sim.reset({"force_limit": 100, "tear_strain": 0.8})
    sim.step("pull")
    sim.step("pull")
    sim.call("save", name="loaded")
    sim.step("pull")
    intact = sim.step("pull")["observation"]
    sim.call("restore", name="loaded")
    sim.call("damage", side=0)
    sim.step("pull")
    broken = sim.step("pull")["observation"]
    np.testing.assert_allclose(intact["gripper_position"], broken["gripper_position"])
    assert abs(intact["angle"] - broken["angle"]) > 0.001
    assert abs(intact["force"] - broken["force"]) > 0.1


def test_material_connections_never_regrow(sim):
    sim.reset({"force_limit": 100, "tear_strain": 0.1, "damage_step": 3})
    previous = [True, True]
    for _ in range(24):
        obs = sim.step("peel_right")["observation"]
        assert all(
            not now or before for before, now in zip(previous, obs["connected"], strict=True)
        )
        previous = obs["connected"]
        if obs["done"]:
            break


@pytest.mark.parametrize("divisor", [1, 2, 4])
def test_refined_timesteps_preserve_action_duration(sim, divisor):
    sim.reset({"force_limit": 100, "timestep_divisor": divisor})
    sim.call("damage", side=0)
    sim.call("damage", side=1)
    result = sim.step("pull")
    assert result["physics_steps"] == 16 * divisor
    assert result["observation"]["simulation_time"] == pytest.approx(16 / 120)
    assert result["observation"]["gripper_position"][1] == pytest.approx(0.045)
