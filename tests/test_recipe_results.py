import gzip
import json

from recoverlab.recipe_monitor import METHODS, folds, summarize
from recoverlab.simulator import ROOT, binary_digest


def test_recipe_evidence_preserves_all_outcomes_calibration_splits_and_alarm_timing():
    root = ROOT / "results/recipe-01"
    for name, digest in json.loads((root / "archive-checksums.json").read_text()).items():
        assert binary_digest(root / name) == digest
    manifest = json.loads((root / "manifest.json").read_text())
    assert not manifest["git_dirty"] and not manifest["worker_used"]
    assert manifest["physical_trials"] == 0 and not manifest["counterfactual_physics"]
    assert json.loads((root / "folds.json").read_text()) == folds()
    cases = json.loads((root / "cases.json").read_text())
    with gzip.open(root / "diagnostics.json.gz", "rt") as stream:
        rows = json.load(stream)
    summary = json.loads((root / "summary.json").read_text())
    assert summarize(cases, rows) == summary
    assert len(cases) == 54 and len(rows) == 9858
    assert summary["primary"]["travel_memory"]["detected_mismatches"] == 4
    assert summary["primary"]["travel_memory"]["false_alarms"] == 1
    assert summary["primary"]["time_memory"]["detected_mismatches"] == 2
    assert summary["primary"]["high_force"]["detected_mismatches"] == 1
    assert len({c["recording"] for c in cases if c["material_mismatch"]}) == 4
    for case in cases:
        selected = [
            r
            for r in rows
            if r["fold"] == case["fold"]
            and r["recording"] == case["recording"]
            and r["method"] == case["method"]
        ]
        assert case["method"] in METHODS and len(selected) == case["decision_rows"]
        first = next((r for r in selected if r["triggered"]), None)
        assert case["alarm_time_s"] == (first["time_s"] if first else None)
        assert case["alarm_travel_mm"] == (first["travel_mm"] if first else None)
        if first:
            assert all(
                r["inspection_requested"] for r in selected if r["time_s"] >= first["time_s"]
            )
    audit = json.loads((root / "audit.json").read_text())
    assert audit["recomputed_diagnostic_rows"] == len(rows)
    assert audit["causal_prefix_checks"] == 18 and audit["mismatches"] == 0
