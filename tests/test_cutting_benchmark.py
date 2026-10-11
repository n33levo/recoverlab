import json
from unittest.mock import Mock

import numpy as np
import pytest

from recoverlab.cutting_benchmark import (
    benchmark_cutting,
    causal_features,
    evaluate_recording,
    forecast_rows,
    linear_forecast,
    score_suggestion,
)
from recoverlab.disect import PROFILES, REVISION
from recoverlab.simulator import ROOT, binary_digest


def config():
    return {
        **json.loads((ROOT / "configs/prediction-evaluation.json").read_text())["disect"],
        "trees": 4,
    }


def test_force_features_are_causal_and_linear_trend_uses_actual_past_age():
    times = np.array([0, 0.011, 0.022, 0.033])
    force = 100 * times
    x = causal_features(times, force, 50, 2, [0.01, 0.02])
    changed = force.copy()
    changed[3] = 1e9
    np.testing.assert_array_equal(x, causal_features(times, changed, 50, 2, [0.01, 0.02]))
    prediction = linear_forecast(x[None], config())[0]
    np.testing.assert_allclose(prediction, [7.2, 7.2])
    zero = causal_features(times, force, 50, 0, [0.01, 0.02])
    assert np.all(np.isfinite(linear_forecast(zero[None], config())))


def test_forecast_labels_have_complete_future_support_without_tail_extrapolation():
    recording = {"times": np.arange(0, 0.101, 0.001), "force": np.arange(101), "velocity": 50}
    indices, x, y = forecast_rows(recording, config())
    assert np.all(recording["times"][indices] + 0.05 <= recording["times"][-1])
    assert len(x) == len(y) == len(indices)
    assert np.all(y[:, 1] >= x[:, 0])
    assert max(indices) <= 50


def test_stop_scoring_distinguishes_false_stops_misses_and_late_warnings():
    times, force = np.array([0, 0.1, 0.2]), np.array([0, 5, 10])
    assert score_suggestion(times, force, 6, 0.1)["category"] == "early_warning"
    assert score_suggestion(times, force, 6, 0.2)["category"] == "late_warning"
    assert score_suggestion(times, force, 6, None)["category"] == "missed_crossing"
    assert score_suggestion(times, force, 12, 0.1)["category"] == "false_stop"
    assert score_suggestion(times, force, 12, None)["category"] == "no_crossing_no_stop"
    assert score_suggestion(times, force, 6, 0.1)["warning_lead_s"] == 0.1


def test_forecast_guard_never_overrides_a_known_limit_crossing():
    times = np.arange(0, 0.111, 0.001)
    recording = {"name": "test", "times": times, "force": times * 1000, "velocity": 50}
    model = Mock()
    model.predict.side_effect = lambda x: np.zeros((len(x), 2))
    reports, data = evaluate_recording(
        recording,
        model,
        {"linear_trend": 0, "learned_peak": 0},
        {**config(), "force_limits_n": [40]},
        "test",
    )
    stops = {row["method"]: row["stop_suggestion_s"] for row in reports if "category" in row}
    assert stops["learned_peak"] == stops["at_limit"]
    assert all(
        row["decisions"]["learned_peak"]["suggestion"] == "stop"
        for row in data["decisions"]
        if row["force_n"] >= 40
    )


def test_complete_cutting_benchmark_holds_out_whole_recordings_and_checks_cache(tmp_path):
    data = tmp_path / "reference"
    data.mkdir()
    receipts = []
    for name, _, _, velocity in PROFILES:
        path = data / f"{name}_resultant_force_xyz.csv"
        values = np.arange(0, 0.201, 0.001)
        path.write_text(
            "LS-DYNA\nTime,Ma 1 X-force,Time,Ma 1 Y-force,Time,Ma 1 Z-force,\n"
            + "".join(f"{t},0,{t},{t * velocity * 8},{t},0,\n" for t in values)
        )
        receipts.append(
            {"path": path.name, "bytes": path.stat().st_size, "sha256": binary_digest(path)}
        )
    (data / "manifest.json").write_text(json.dumps({"revision": REVISION, "files": receipts}))
    report = benchmark_cutting(data, tmp_path / "evaluation", config(), 43)
    assert report["source_recordings"] == 9 and report["recording_limit_cases"] == 27
    assert not report["counterfactual_physics"] and report["physical_trials"] == 0
    for fold in report["folds"]:
        assert not set(fold["train"]) & set(fold["test"])
        assert fold["calibration"] not in fold["train"] + fold["test"]
    decisions = [row for row in report["rows"] if "category" in row]
    assert len(decisions) == 27 * 4
    with pytest.raises(FileExistsError):
        benchmark_cutting(data, tmp_path / "evaluation", config(), 43)
    (data / receipts[0]["path"]).write_text("modified")
    with pytest.raises(ValueError, match="checksum mismatch"):
        benchmark_cutting(data, tmp_path / "tamper", config(), 43)
