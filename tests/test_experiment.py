import copy
import json

import pytest

from recoverlab import experiment
from recoverlab.experiment import run
from recoverlab.replay import render


def small_config():
    return {
        "seed": 17,
        "counts": {"train": 2, "calibration": 1, "test": 1},
        "lengths": {"train": [0.65, 0.85], "calibration": [0.7], "test": [0.9]},
        "force_limits": [50.0, 60.0],
        "planning_budgets": [1],
    }


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", True),
        ("seed", -1),
        ("force_limits", [20, 10]),
        ("force_limits", [float("nan"), 20]),
        ("planning_budgets", [True]),
        ("planning_budgets", [1, 1]),
        ("counts", {"train": True, "calibration": 1, "test": 1}),
        ("lengths", {"train": [0.5], "calibration": [0.7], "test": [0.5]}),
        ("lengths", {"train": [], "calibration": [0.7], "test": [0.9]}),
    ],
)
def test_invalid_configuration_has_no_output_side_effects(tmp_path, field, value):
    config = {**small_config(), field: value}
    output = tmp_path / "invalid"
    with pytest.raises(ValueError):
        run(config, output)
    assert not output.exists()


@pytest.mark.parametrize("changed", ["source_sha256", "versions", "sources", "worker_sha256"])
def test_resume_rejects_changed_execution_contract(tmp_path, monkeypatch, changed):
    config = small_config()
    manifest = experiment.provenance(config)
    experiment.write_json(tmp_path / "manifest.json", manifest)
    altered = copy.deepcopy(manifest)
    altered[changed] = "changed"
    monkeypatch.setattr(experiment, "provenance", lambda _: altered)
    with pytest.raises(ValueError, match=f"changed {changed}"):
        run(config, tmp_path, resume=True)


def test_interrupted_evaluation_resumes_without_repeating_finished_episodes(tmp_path, monkeypatch):
    original = experiment.evaluate_episode
    calls = []

    def interrupted(*args, **kwargs):
        if len(calls) == 2:
            raise RuntimeError("simulated interruption")
        calls.append(args[2])
        return original(*args, **kwargs)

    output = tmp_path / "resume"
    monkeypatch.setattr(experiment, "evaluate_episode", interrupted)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        run(small_config(), output)
    finished = list((output / "evaluations").glob("*.json"))
    before = {p.name: p.read_bytes() for p in finished}
    assert len(before) == 2
    monkeypatch.setattr(experiment, "evaluate_episode", original)
    report = run(small_config(), output, resume=True)
    assert len(list((output / "evaluations").glob("*.json"))) == 5
    assert all(p.read_bytes() == before[p.name] for p in finished)
    assert all(m["n"] == 1 for m in report["controllers"]["1"].values())


def test_collection_checksum_detects_modified_memory(tmp_path):
    config = small_config()
    run(config, tmp_path / "tamper")
    output = tmp_path / "tamper"
    (output / "summary.json").unlink()
    (output / "memory-train.json").write_text("[]")
    with pytest.raises(ValueError, match="checksum mismatch"):
        run(config, output, resume=True)


def test_full_pipeline_uses_training_memory_and_reports_every_controller(tmp_path):
    config = {
        "seed": 17,
        "counts": {"train": 2, "calibration": 1, "test": 1},
        "lengths": {"train": [0.65, 0.85], "calibration": [0.7], "test": [0.9]},
        "force_limits": [50.0, 60.0],
        "planning_budgets": [1],
    }
    output = tmp_path / "experiment"
    report = run(config, output)
    assert report["training_transitions"] > 0
    assert report["memory_continuations"] > 0
    assert len(report["controllers"]["1"]) == 5
    memories = json.loads((output / "memory-train.json").read_text())
    assert all(m["scenario_id"].startswith("train-") for m in memories)
    for controller, metrics in report["controllers"]["1"].items():
        assert metrics["n"] == 1
        assert sum(metrics[k] for k in ("success", "force_violation", "stopped", "timeout")) == 1
        if controller == "compatible_retrieval":
            assert metrics["incompatible_returned"] == 0
    with pytest.raises(FileExistsError, match="immutable"):
        run(config, output, resume=True)
    replay = render(output, "test-000", "compatible_retrieval", budget=1)
    assert "plotly.js" in replay.read_text()
    assert replay.with_suffix(".png").stat().st_size > 1000
