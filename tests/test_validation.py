import copy

import pytest

from recoverlab.validation import check_observation, stress_scenarios, validate


def test_stress_definitions_are_reproducible_and_cover_damage_timing():
    rows = list(stress_scenarios(71, 8))
    assert rows == list(stress_scenarios(71, 8))
    assert rows != list(stress_scenarios(72, 8))
    assert {row["damage_step"] for row in rows} == {None, 1, 3, 6}


def test_validation_rejects_fabricated_success_and_regrowth(sim):
    observation = sim.call("observe")["observation"]
    after = copy.deepcopy(observation)
    after["outcome"] = "success"
    with pytest.raises(AssertionError):
        check_observation(observation, after)
    before = {**observation, "connected": [False, True]}
    with pytest.raises(AssertionError, match="regrew"):
        check_observation(before, observation)


def test_real_worker_stress_and_timestep_checks(tmp_path):
    report = validate({"seeds": [71], "cases_per_seed": 2}, tmp_path / "validation")
    assert report["cases"] == report["passed"] == 2
    assert report["physical_trials"] == 0
    assert len(report["discretization"]) == 6
    for row in report["discretization"]:
        assert row["simulation_time"] == pytest.approx(64 / 120)
    with pytest.raises(FileExistsError):
        validate({"seeds": [71], "cases_per_seed": 2}, tmp_path / "validation")
