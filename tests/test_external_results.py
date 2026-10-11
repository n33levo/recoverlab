import gzip
import json

import pytest

from recoverlab.external_monitor import METHODS, metrics
from recoverlab.simulator import ROOT, binary_digest

EVIDENCE = ROOT / "results/external-monitor-01"


def load(name):
    path = EVIDENCE / name
    if name.endswith(".gz"):
        with gzip.open(path, "rt") as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def test_retained_independent_data_splits_cases_and_run_hashes():
    manifest = load("manifest.json")
    assert manifest["git_commit"].startswith("2580191")
    assert not manifest["git_dirty"] and not manifest["worker_used"]
    assert manifest["own_physical_trials"] == 0 and not manifest["counterfactual_interventions"]
    assert manifest["config"] == load("config.json")
    inventory = manifest["datasets"]["knife"]["inventory"]
    assert len(inventory) == 523 and sum(r["reordered"] for r in inventory) == 117
    assert not any(r["rejection"] for r in inventory)
    assert manifest["datasets"]["knife"]["force_units"] == "source scale units"
    assert manifest["datasets"]["disect"]["force_units"] == "N"
    cases = load("cases.json.gz")
    assert len(cases) == 8280
    assert len({(r["dataset"], r["fold"], r["recording"], r["method"]) for r in cases}) == 8280
    physical = [r for r in cases if r["dataset"] == "knife" and r["method"] == METHODS[0]]
    assert len(physical) == 1362 and len({r["recording"] for r in physical}) == 523
    assert len({r["group"] for r in physical}) == 21
    controls = [r["recording"] for r in physical if not r["mismatch"]]
    assert len(controls) == len(set(controls)) == 523
    for fold in manifest["datasets"]["knife"]["folds"]:
        groups = [{n.split("/")[0] for n in fold[k]} for k in ("train", "calibration", "test")]
        assert all(1 <= len(g) <= 7 for g in groups)
        if fold["expected"] != "Cheese":
            assert all(len(g) == 7 for g in groups)
        else:
            assert all(6 <= len(g) <= 7 for g in groups)
        assert not groups[0] & groups[1] and not groups[0] & groups[2] and not groups[1] & groups[2]
    for name in (
        "manifest.json",
        "cases.json.gz",
        "thresholds.json",
        "summary.json",
        "timing.json",
    ):
        assert binary_digest(EVIDENCE / name) == load("checksums.json")[name]


def test_retained_metrics_calibration_and_negative_result_remain_explicit(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from audit_external_monitor import verify_metrics

    summary, cases = load("summary.json"), load("cases.json.gz")
    cap = load("config.json")["matched_fpr"]
    for dataset in summary:
        for method in METHODS:
            subset = [c for c in cases if c["dataset"] == dataset and c["method"] == method]
            saved = summary[dataset]["methods"][method]
            assert metrics(subset, cap) == saved
            verify_metrics(subset, saved, cap)
    settings = load("thresholds.json")
    for case in cases:
        setting = settings[f"{case['dataset']}/{case['fold']}"][case["method"]]
        assert case["threshold"] == setting["threshold"]
        assert case["mismatch"] == (case["actual_recipe"] != case["expected_recipe"])
        if case["maximum_score"] is not None:
            assert (
                case["normalized_score"]
                == (case["maximum_score"] - setting["threshold"]) / setting["scale"]
            )
            assert (case["alarm_time_s"] is not None) == (
                case["maximum_score"] > setting["threshold"]
            )
    physical = summary["knife"]["methods"]
    assert physical["travel_memory"]["auroc"] == pytest.approx(0.7214794084736222)
    assert physical["lof"]["auroc"] > physical["travel_memory"]["auroc"]
    assert (
        physical["lof"]["retrospective_tpr_at_fpr_cap"]
        > physical["travel_memory"]["retrospective_tpr_at_fpr_cap"]
    )
    assert physical["travel_memory"]["false_alarms"] == 48
    assert physical["travel_memory"]["detections"] == 297
    assert physical["travel_memory"]["misses"] == 542
    for recipe in ("Carrot", "Tomato"):
        assert summary["knife"]["by_recipe"][recipe]["travel_memory"]["detections"] == 0
    bootstrap = summary["knife"]["bootstrap"]
    assert bootstrap["groups"] == 21 and bootstrap["repetitions"] == 1000
    assert bootstrap["paired_travel_minus_baseline_auroc_percentile_95"]["lof"][1] < 0


def test_retained_audit_and_visual_receipts_match_frozen_source():
    audit = load("audit.json")
    assert audit["mismatches"] == 0 and audit["independent_roc_and_bootstrap"]
    assert audit["recomputed_method_cases"] == 8280
    assert audit["recomputed_query_windows"] == 122072
    assert audit["prefix_and_future_poisoning_checks"] == 21
    assert audit["physical_source_recordings"] == 523
    assert audit["simulation_source_recordings"] == 14
    assert audit["own_physical_trials"] == 0 and not audit["counterfactual_interventions"]
    rendered = load("verification/render-manifest.json")
    assert rendered["source_commit"] == load("manifest.json")["git_commit"]
    assert not rendered["render_dirty"]
    assert rendered["animations"] == {"external-replay": 20}
    assert rendered["source_checksums"] == load("checksums.json")
    checks = load("verification/browser-checks.json")
    assert {r["viewport"] for r in checks} == {"desktop", "narrow"}
    for result in checks:
        assert result["images_loaded_and_labeled"] == 4 and result["gifs_verified"] == 1
        assert result["browser_gif_changed_pixels"] and result["local_links_exist"]
        assert not result["horizontal_overflow"] and not result["page_errors"]
        assert not result["network_requests"]


def test_corrected_cohort_retains_quality_exclusion_and_all_negative_outcomes(monkeypatch):
    directory = ROOT / "results/external-monitor-02"
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["git_commit"].startswith("db48c03") and not manifest["git_dirty"]
    assert manifest["config"] == load("config.json")
    inventory = manifest["datasets"]["knife"]["inventory"]
    assert len(inventory) == 523
    excluded = [r for r in inventory if r["rejection"]]
    assert len(excluded) == 1
    assert excluded[0]["recording"] == "MAT-8-01/Tomato/4"
    assert excluded[0]["rejection"] == "recipe_motion_mismatch"
    assert excluded[0]["logged_motion_family"] == "push"
    with gzip.open(directory / "cases.json.gz", "rt") as stream:
        cases = json.load(stream)
    assert len(cases) == 8262
    assert not any(c["recording"] == excluded[0]["recording"] for c in cases)
    summary = json.loads((directory / "summary.json").read_text())
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from audit_external_monitor import verify_metrics

    for dataset in summary:
        for method in METHODS:
            rows = [c for c in cases if c["dataset"] == dataset and c["method"] == method]
            verify_metrics(
                rows, summary[dataset]["methods"][method], manifest["config"]["matched_fpr"]
            )
    travel = summary["knife"]["methods"]["travel_memory"]
    assert travel["unique_recordings"] == travel["normal_queries"] == 522
    assert travel["mismatch_queries"] == 837 and travel["detections"] == 296
    assert travel["false_alarms"] == 48 and travel["misses"] == 541
    assert summary["knife"]["methods"]["lof"]["auroc"] > travel["auroc"]
    for recipe in ("Carrot", "Tomato"):
        assert summary["knife"]["by_recipe"][recipe]["travel_memory"]["detections"] == 0
    audit = json.loads((directory / "audit.json").read_text())
    assert audit["mismatches"] == 0 and audit["recomputed_query_windows"] == 121805
    assert audit["excluded_physical_recordings"] == [excluded[0]["recording"]]
    render = json.loads((directory / "verification/render-manifest.json").read_text())
    assert render["source_commit"] == manifest["git_commit"] and not render["render_dirty"]
    for name, digest in json.loads((directory / "checksums.json").read_text()).items():
        if (directory / name).is_file():
            assert binary_digest(directory / name) == digest


def test_locked_bootstrap_includes_workbook_reader():
    pins = (ROOT / "requirements.lock").read_text().splitlines()
    assert "openpyxl==3.1.5" in pins
    assert "et-xmlfile==2.0.0" in pins
