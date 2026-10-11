import gzip
import hashlib
import json

import numpy as np
import pytest

from recoverlab.cutting_benchmark import score_suggestion
from recoverlab.disect import load_forces
from recoverlab.prediction_evaluation import summarize_drift
from recoverlab.simulator import ROOT
from recoverlab.world_model import state_errors


def test_frozen_drift_errors_and_macro_averages_match_retained_predictions():
    directory = ROOT / "results/prediction-01"
    manifest = json.loads((directory / "manifest.json").read_text())
    assert not manifest["git_dirty"] and manifest["config"]["rapier"]["horizons"] == [1, 2, 4, 8]
    with gzip.open(directory / "rapier/windows.json.gz", "rt") as source:
        rows = json.load(source)
    assert len({(r["seed"], r["scenario_id"]) for r in rows}) == 36
    assert len({(r["seed"], r["scenario_id"], r["controller"], r["budget"]) for r in rows}) == 360
    for row in rows:
        assert row["errors"] == pytest.approx(state_errors(row["prediction"], row["truth"]))
    stored = json.loads((directory / "rapier/summary.json").read_text())
    recomputed = summarize_drift(rows, [1, 2, 4, 8])
    for actual, expected in zip(stored["rows"], recomputed, strict=True):
        assert (actual["method"], actual["horizon"]) == (expected["method"], expected["horizon"])
        for cohort in ("all_starts", "common_starts"):
            assert actual[cohort]["windows"] == expected[cohort]["windows"]
            assert actual[cohort]["scenarios"] == expected[cohort]["scenarios"]
            assert actual[cohort]["metrics"] == pytest.approx(expected[cohort]["metrics"])


def test_frozen_cutting_labels_and_stop_scores_match_original_published_records(tmp_path):
    directory = ROOT / "results/prediction-01/disect"
    summary = json.loads((directory / "summary.json").read_text())
    receipts = {r["path"].split("/")[-1]: r for r in summary["source"]["files"]}
    for fold in summary["folds"]:
        assert not set(fold["train"]) & set(fold["test"])
        assert fold["calibration"] not in fold["train"] + fold["test"]
        for name in fold["test"]:
            filename = f"{name}_resultant_force_xyz.csv"
            with gzip.open(directory / "forces" / (filename + ".gz"), "rb") as source:
                raw = source.read()
            assert hashlib.sha256(raw).hexdigest() == receipts[filename]["sha256"]
            path = tmp_path / filename
            path.write_bytes(raw)
            times, xyz = load_forces(path)
            forces = np.linalg.norm(xyz, axis=1)
            data = json.loads((directory / f"{name}.json").read_text())
            for i, index in enumerate(data["indices"]):
                end = np.searchsorted(times, times[index] + summary["config"]["forecast_horizon_s"])
                assert data["target_time_s"][i] == times[end]
                assert data["truth"][i] == pytest.approx(
                    [forces[end], forces[index : end + 1].max()]
                )
                assert data["predictions"]["learned_peak"][i][1] >= forces[index]
            rows = [r for r in summary["rows"] if r["recording"] == name]
            for row in rows:
                method = row["method"]
                if "category" in row:
                    decisions = [d for d in data["decisions"] if d["limit_n"] == row["limit_n"]]
                    stop = next(
                        (
                            d["time_s"]
                            for d in decisions
                            if d["decisions"][method]["suggestion"] == "stop"
                        ),
                        None,
                    )
                    score = score_suggestion(times, forces, row["limit_n"], stop)
                    for key, value in score.items():
                        assert row[key] == (
                            pytest.approx(value) if isinstance(value, float) else value
                        )
                else:
                    error = np.abs(np.asarray(data["predictions"][method]) - data["truth"]).mean(
                        axis=0
                    )
                    assert row["force_mae_n"] == pytest.approx(error[0])
                    assert row["peak_mae_n"] == pytest.approx(error[1])
