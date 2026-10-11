import json

import pytest

from recoverlab.experiment import run
from recoverlab.replay import render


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
