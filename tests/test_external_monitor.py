import copy
import gzip
import json

import numpy as np
import pytest
from openpyxl import Workbook

from recoverlab import external_data, external_monitor
from recoverlab.external_data import FOOD_MOTIONS, knife_folds, read_knife_workbook
from recoverlab.external_monitor import (
    METHODS,
    Reference,
    bootstrap,
    calibration,
    case,
    descending,
    fit,
    metrics,
    prepare,
    score,
)
from recoverlab.simulator import ROOT


@pytest.fixture
def config():
    return {
        **json.loads((ROOT / "configs/external-monitor.json").read_text()),
        "isolation_trees": 5,
        "bootstrap_repetitions": 5,
    }


def record(index=0, recipe="Bread", group="knife-0"):
    time_axis = np.linspace(0, 6, 121)
    return {
        "id": f"{group}/{recipe}/{index}",
        "recipe": recipe,
        "group": group,
        "family": FOOD_MOTIONS[recipe],
        "time": time_axis,
        "travel": time_axis * 10,
        "force": 2 + time_axis * 4 + index / 10,
        "source_rows": np.arange(len(time_axis)),
    }


def test_workbook_reconstructs_clocks_preserves_units_and_rejects_ambiguity(tmp_path):
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Food Cutting Raw Data"
    sheet.append(
        ["ID", "BladeID", "Sample", "Trial", "TimeElapsedMS", "PosZ", "Force", "PosX", "Pitch"]
    )
    sheet.append([2, "knife", "Bread", 1, 200, 98, -10, 310, 160])
    sheet.append([1, "knife", "Bread", 1, 100, 100, -5, 309, 159])
    sheet.append([3, "knife", "Potato", 1, 100, 100, 5, 309, 159])
    sheet.append([4, "knife", "Potato", 1, 100, 99, 6, 310, 160])
    sheet.append([5, "knife", "Tomato", 1, 100, 100, 5, 319.9, 166.2])
    sheet.append([6, "knife", "Tomato", 1, 200, 98, 6, 319.9, 166.2])
    path = tmp_path / "source.xlsx"
    workbook.save(path)
    records, inventory = read_knife_workbook(path)
    assert len(records) == 1
    bread = records["knife/Bread/1"]
    assert bread["force"].tolist() == [-5, -10]
    assert bread["travel"].tolist() == [0, 2]
    assert bread["time"].tolist() == [0, 0.1]
    assert bread["source_rows"].tolist() == [1, 2]
    assert inventory[0]["reordered"]
    assert inventory[1]["rejection"] == "ambiguous_duplicate_timestamp"
    assert inventory[2]["rejection"] == "recipe_motion_mismatch"
    assert inventory[2]["logged_motion_family"] == "push"


def test_acquisition_refuses_wrong_cached_blob_before_writing_receipts(tmp_path):
    (tmp_path / "source.xlsx").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="blob mismatch"):
        external_data.fetch_knife(tmp_path)
    assert not (tmp_path / "manifest.json").exists()


def test_knife_groups_are_disjoint_and_do_not_mix_motion_families():
    records = {}
    for group in range(21):
        for recipe in FOOD_MOTIONS:
            current = record(recipe=recipe, group=f"knife-{group}")
            records[current["id"]] = current
    definitions = knife_folds(records, 1729)
    assert definitions == knife_folds(dict(reversed(list(records.items()))), 1729)
    assert len(definitions) == 15
    for fold in definitions:
        sets = [{records[n]["group"] for n in fold[s]} for s in ("train", "calibration", "test")]
        assert all(len(s) == 7 for s in sets)
        assert not sets[0] & sets[1] and not sets[0] & sets[2] and not sets[1] & sets[2]
        assert all(
            records[n]["recipe"] == fold["expected"] for n in fold["train"] + fold["calibration"]
        )
        assert all(records[n]["family"] == FOOD_MOTIONS[fold["expected"]] for n in fold["test"])
    for name in records:
        assert (
            sum(name in f["test"] and f["expected"] == records[name]["recipe"] for f in definitions)
            == 1
        )


def test_descending_is_causal_and_never_normalizes_by_future_endpoint(config):
    current = record()
    current["travel"][15:20] = 4
    current["travel"][20:25] = -1
    rows = descending(current, config)
    assert np.all(np.diff(rows["travel"]) > 0)
    assert np.all(rows["travel"] >= 0) and max(rows["travel"]) <= 50
    prefix = {**current, **{k: current[k][:70] for k in ("time", "travel", "force", "source_rows")}}
    short = descending(prefix, config)
    for key in rows:
        np.testing.assert_array_equal(short[key], rows[key][rows["source_rows"] < 70])
    broken = copy.deepcopy(current)
    broken["time"][1] = 0
    with pytest.raises(ValueError, match="chronological"):
        descending(broken, config)
    fast = {
        **record(),
        "time": np.array([0, 0.001, 0.006, 0.008]),
        "travel": np.array([0, 3, 2, 4]),
        "force": np.ones(4),
        "source_rows": np.arange(4),
    }
    assert descending(fast, config)["source_rows"].tolist() == [0, 3]


def test_simulation_reference_preserves_known_speed_interpolation():
    references = []
    for velocity in (35, 65):
        current = record()
        current["velocity"] = velocity
        current["travel"] = current["time"] * velocity
        current["force"] = current["travel"].copy()
        references.append(current)
    memory = Reference(references)
    assert memory.predict(0.2, 10, "travel", 50) == pytest.approx(10)
    assert memory.predict(0.2, 10, "time", 50) == pytest.approx(7)


def test_window_preparation_uses_only_past_signals_and_support(config):
    memory = Reference([record(1), record(2)])
    current = record()
    full = prepare(current, memory, config)
    short_record = {
        **current,
        **{k: current[k][:60] for k in ("time", "travel", "force", "source_rows")},
    }
    short = prepare(short_record, memory, config)
    changed = copy.deepcopy(current)
    changed["force"][60:] += 100000
    changed["recipe"] = "unavailable_to_detector"
    changed["travel"][60:] += 5
    altered = prepare(changed, memory, config)
    for key in full:
        if key != "coverage":
            np.testing.assert_array_equal(short[key], full[key][: len(short["time"])])
            np.testing.assert_array_equal(short[key], altered[key][: len(short["time"])])
    assert full["coverage"]["warming_updates"] > 0
    assert np.all(full["features"][:, 0] >= config["window_mm"])
    np.testing.assert_allclose(full["features"][:, 5], 10)
    assert memory.predict(100, 100, "travel") is None
    empty = prepare(current, Reference([{**record(), "travel": record()["travel"] + 1000}]), config)
    assert empty["coverage"]["unsupported_updates"] == empty["coverage"]["descending_updates"]
    assert not len(empty["features"])


def test_external_scores_match_canonical_estimators_and_scaling_is_training_only(config):
    training = [record(i) for i in range(3)]
    memory, scaler, models, _ = fit(training, config)
    train_features = np.concatenate([prepare(r, memory, config)["features"] for r in training])
    np.testing.assert_allclose(scaler.mean_, train_features.mean(axis=0))
    current = record(5)
    prepared = prepare(current, memory, config)
    scores = score(prepared, scaler, models)
    for name, model in models.items():
        np.testing.assert_array_equal(
            scores[name], -model.score_samples(scaler.transform(prepared["features"]))
        )
    assert models["lof"].novelty is True
    before = scaler.mean_.copy()
    changed = copy.deepcopy(current)
    changed["force"] += 1e8
    score(prepare(changed, memory, config), scaler, models)
    np.testing.assert_array_equal(scaler.mean_, before)
    empty = {"features": np.array([])}
    assert all(not len(v) for v in score(empty, scaler, models).values())


def test_calibration_record_maxima_alarm_and_explicit_abstention(config):
    memories = [{m: np.array([v, v / 2]) for m in METHODS} for v in [1, 2, 3]]
    settings = calibration(memories, config["calibration_quantile"])
    assert all(s["threshold"] == 3 and s["supported_recordings"] == 3 for s in settings.values())
    prepared = {
        "time": np.array([1.0, 2.0, 3.0]),
        "travel": np.array([10.0, 20.0, 30.0]),
        "coverage": {"supported_windows": 3},
    }
    fold = {"id": "fold", "expected": "Bread"}
    result = case(
        record(recipe="Potato"),
        fold,
        "travel_memory",
        prepared,
        {"travel_memory": np.array([1, 4, 2])},
        settings["travel_memory"],
    )
    assert result["alarm_time_s"] == 2 and result["alarm_travel_mm"] == 20
    assert result["mismatch"] and result["maximum_score"] == 4
    empty = case(
        record(),
        fold,
        "travel_memory",
        {**prepared, "coverage": {"supported_windows": 0}},
        {"travel_memory": np.array([])},
        settings["travel_memory"],
    )
    assert empty["normalized_score"] is None and empty["alarm_time_s"] is None
    with pytest.raises(ValueError, match="calibration"):
        calibration([{m: np.array([]) for m in METHODS}], 0.95)


def metric_case(group, mismatch, value, method="travel_memory"):
    return {
        "group": group,
        "recording": f"{group}/{mismatch}",
        "mismatch": mismatch,
        "method": method,
        "normalized_score": value,
        "alarm_time_s": 1 if value is not None and value > 0 else None,
        "supported_windows": 1 if value is not None else 0,
        "descending_updates": 2,
        "unsupported_updates": 0,
        "warming_updates": 1,
    }


def test_metrics_do_not_count_abstentions_as_correct_and_match_fpr_without_deploying_it():
    cases = [
        metric_case("g", False, 0.5),
        metric_case("g", False, -1),
        metric_case("g", True, 1),
        metric_case("g", True, -0.5),
        metric_case("g", False, None),
    ]
    result = metrics(cases, 0.05)
    assert result["auroc"] == 0.75
    assert result["false_alarms"] == 1 and result["detections"] == 1
    assert result["retrospective_tpr_at_fpr_cap"] == 0.5
    assert result["normal_queries"] == 2 and result["abstained_queries"] == 1
    assert cases[0]["alarm_time_s"] == 1


def test_bootstrap_preserves_pairs_and_whole_groups(config):
    cases = [
        metric_case(g, label, float(label), m)
        for g in ["a", "b", "c"]
        for label in (False, True)
        for m in METHODS
    ]
    result = bootstrap(cases, config)
    assert result == bootstrap(cases, config)
    assert result["groups"] == 3 and result["unit"] == "whole knife"
    assert all(v == [1, 1] for v in result["auroc_percentile_95"].values())
    assert all(
        v == [0, 0] for v in result["paired_travel_minus_baseline_auroc_percentile_95"].values()
    )


def test_independent_rank_audit_agrees_on_ties_and_cap(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from audit_external_monitor import independent_roc, verify_metrics

    for values in [(-1, 0.5, -0.5, 1), (0, 0, 0, 0), (0, 0, 1, 1)]:
        cases = [metric_case("g", i >= 2, v) for i, v in enumerate(values)]
        saved = metrics(cases, 0.05)
        assert independent_roc(cases, 0.05) == (
            saved["auroc"],
            saved["retrospective_tpr_at_fpr_cap"],
        )
        verify_metrics(cases, saved, 0.05)


def test_immutable_outputs_invalid_settings_and_clean_source_required(
    tmp_path, config, monkeypatch
):
    with pytest.raises(FileExistsError, match="immutable"):
        external_monitor.run(config, "", "", tmp_path)
    for field, value in [
        ("seed", True),
        ("window_mm", float("nan")),
        ("svm_nu", 1),
        ("matched_fpr", 0),
        ("lof_neighbors", 0),
    ]:
        with pytest.raises(ValueError, match="settings"):
            external_monitor.run({**config, field: value}, "", "", tmp_path / "invalid")
    monkeypatch.setattr(external_monitor, "load_sources", lambda *a: {})
    monkeypatch.setattr(external_monitor, "provenance", lambda c: {"git_dirty": True})
    with pytest.raises(ValueError, match="Commit"):
        external_monitor.run(config, "", "", tmp_path / "dirty")
    assert not (tmp_path / "dirty").exists()


def test_synthetic_end_to_end_retains_scores_cases_and_checksums(tmp_path, config, monkeypatch):
    records = {
        r["id"]: r
        for r in [
            record(i, group=g, recipe=food)
            for g in ["a", "b", "c"]
            for food in ["Bread", "Potato"]
            for i in range(2)
        ]
    }
    fold = {
        "id": "a",
        "expected": "Bread",
        "train": [n for n, r in records.items() if r["group"] == "a" and r["recipe"] == "Bread"],
        "calibration": [
            n for n, r in records.items() if r["group"] == "b" and r["recipe"] == "Bread"
        ],
        "test": [n for n, r in records.items() if r["group"] == "c"],
    }
    monkeypatch.setattr(
        external_monitor,
        "load_sources",
        lambda *a: {"knife": {"records": records, "folds": [fold]}},
    )
    monkeypatch.setattr(external_monitor, "provenance", lambda c: {"config": c, "git_dirty": False})
    output = tmp_path / "run"
    summary = external_monitor.run(config, "", "", output)
    assert summary["knife"]["methods"]["travel_memory"]["query_exposures"] == 4
    assert summary["knife"]["methods"]["travel_memory"]["mismatch_queries"] == 2
    with gzip.open(output / "cases.json.gz", "rt") as stream:
        cases = json.load(stream)
    assert len(cases) == 24
    checksums = json.loads((output / "checksums.json").read_text())
    assert len([n for n in checksums if n.endswith(".npz")]) == 4
    assert all((output / p).is_file() for p in checksums)
