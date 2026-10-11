import gzip
import json
from collections import Counter

import numpy as np
import pytest

from recoverlab.experiment import aggregate
from recoverlab.simulator import ROOT


@pytest.mark.parametrize(
    "directory",
    ["benchmark-01", *(f"validation-02/seed-{seed}" for seed in (97, 131, 173))],
)
def test_frozen_summary_matches_retained_episode_histories(directory):
    results = ROOT / "results" / directory
    summary = json.loads((results / "summary.json").read_text())
    manifest = json.loads((results / "manifest.json").read_text())
    with gzip.open(results / "episodes.json.gz", "rt") as source:
        episodes = json.load(source)
    assert summary["evaluation_provenance"] == manifest
    assert not manifest["git_dirty"]
    n = manifest["config"]["counts"]["test"]
    assert len({e["scenario_id"] for e in episodes}) == n
    for budget, controllers in summary["controllers"].items():
        rows = [e for e in episodes if e["budget"] == int(budget)]
        assert len(rows) == n * len(controllers)
        recomputed = aggregate(rows)
        for controller, metrics in controllers.items():
            assert metrics == pytest.approx(recomputed[controller])
    for episode in episodes:
        final = episode["history"][-1]["observation"]
        assert final["done"] and final["outcome"] == episode["outcome"]
        if episode["outcome"] == "success":
            assert final["connected"] == [False, False]
            assert final["position"][1] >= 0.32
            assert episode["max_force_ratio"] <= 1
        elif episode["outcome"] == "force_violation":
            assert episode["max_force_ratio"] > 1


def test_pooled_validation_matches_all_seed_histories():
    results = ROOT / "results/validation-02"
    summary = json.loads((results / "summary.json").read_text())
    episodes, identities = [], set()
    for run in summary["runs"]:
        directory = results / f"seed-{run['seed']}"
        assert run["provenance"] == json.loads((directory / "manifest.json").read_text())
        audit = json.loads((directory / "invalidation-audit.json").read_text())
        assert run["audit"] == {k: v for k, v in audit.items() if k != "rows"}
        with gzip.open(directory / "episodes.json.gz", "rt") as source:
            rows = json.load(source)
        episodes.extend(rows)
        identities.update((run["seed"], row["scenario_id"]) for row in rows)
    assert summary["physical_trials"] == 0
    assert summary["evidence_domain"] == "simulation_only"
    assert summary["controller_episodes"] == len(episodes) == 360
    assert summary["distinct_test_scenarios"] == len(identities) == 36
    for budget, controllers in summary["controllers"].items():
        recomputed = aggregate([e for e in episodes if e["budget"] == int(budget)])
        for controller, metrics in controllers.items():
            assert metrics == pytest.approx(recomputed[controller])


def test_stress_summary_matches_cases_and_timings():
    results = ROOT / "results/validation-02/stress"
    summary = json.loads((results / "summary.json").read_text())
    rows = json.loads((results / "stress-cases.json").read_text())
    assert summary["provenance"] == json.loads((results / "manifest.json").read_text())
    assert not summary["provenance"]["git_dirty"]
    assert summary["physical_trials"] == 0
    assert summary["cases"] == len(rows) == 72
    assert summary["passed"] == sum(row["passed"] for row in rows) == 72
    assert summary["outcomes"] == dict(Counter(row["outcome"] for row in rows))
    assert summary["actions"] == sum(row["actions"] for row in rows)
    latencies = [ms for row in rows for ms in row["step_wall_ms"]]
    assert summary["step_wall_ms_median"] == pytest.approx(np.median(latencies))
    assert summary["step_wall_ms_p95"] == pytest.approx(np.quantile(latencies, 0.95))
    for row in rows:
        final = row["final_observation"]
        assert final["done"] and final["outcome"] == row["outcome"]
        if row["outcome"] == "force_violation":
            assert row["max_force_ratio"] > 1
        elif row["outcome"] == "success":
            assert row["max_force_ratio"] <= 1
            assert final["connected"] == [False, False]
            assert final["position"][1] >= 0.32
    for length in (0.6, 0.9):
        checks = [row for row in summary["discretization"] if row["length"] == length]
        assert {row["timestep_divisor"] for row in checks} == {1, 2, 4}
        assert all(row["connectivity_matches_divisor4"] for row in checks)
        assert [row["simulation_time"] for row in checks] == pytest.approx([16 / 30] * 3)


def test_performance_evidence_retains_samples_and_equivalence():
    results = ROOT / "results/validation-02"
    for name in ("gather-full", "gather-training"):
        report = json.loads((results / f"{name}.json").read_text())
        assert report["all_outputs_equal"]
        assert not report["provenance"]["git_dirty"]
        for metrics in report["metrics"].values():
            assert len(metrics["samples_ms"]) == report["rounds"] == 40
            assert metrics["median_ms"] == pytest.approx(np.median(metrics["samples_ms"]))
            assert metrics["median_read_and_format_ms"] == pytest.approx(
                np.median(metrics["read_and_format_samples_ms"])
            )
    protocol = json.loads((results / "protocol-benchmark.json").read_text())
    assert protocol["all_responses_equal"] and protocol["same_worker_for_both_clients"]
    for comparison in protocol["metrics"].values():
        for metrics in comparison.values():
            assert len(metrics["samples_ms"]) == protocol["rounds"] == 40
            assert metrics["median_ms"] == pytest.approx(np.median(metrics["samples_ms"]))
    projection = json.loads((results / "projection-equivalence.json").read_text())
    assert sum(row["test_transitions"] for row in projection["runs"]) == 3125
    assert all(
        row["predictions_exactly_equal"] and row["calibration_margin_exactly_equal"]
        for row in projection["runs"]
    )


@pytest.mark.parametrize("outcome", ["success", "failure", "stopped", "timeout"])
def test_browser_evidence_covers_both_viewports(outcome):
    path = ROOT / "results/validation-02" / f"browser-{outcome}" / "checks.json"
    checks = json.loads(path.read_text())
    assert {row["viewport"] for row in checks} == {"desktop", "narrow"}
    for row in checks:
        assert row["colored_canvas_pixels"] > 0
        assert row["animation_changed_pixels"] and row["play_pause_clicked"]
        assert row["geometry_in_frame"] and not row["horizontal_overflow"]
        assert not row["page_errors"] and not row["network_requests"]
