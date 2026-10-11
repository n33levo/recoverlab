import gzip
import json

import pytest

from recoverlab.damage_study import summarize_study
from recoverlab.progressive_study import PLANNERS as PROGRESSIVE_PLANNERS
from recoverlab.simulator import ROOT, binary_digest
from recoverlab.world_model import state_errors


def load_gzip(path):
    with gzip.open(path, "rt") as source:
        return json.load(source)


@pytest.mark.parametrize("study", ["damage-01", "damage-02"])
def test_retained_damage_study_errors_outcomes_and_hashes_are_reconstructible(study):
    directory = ROOT / "results" / study
    for name, expected in json.loads((directory / "archive-checksums.json").read_text()).items():
        assert binary_digest(directory / name) == expected, name
    manifest = json.loads((directory / "manifest.json").read_text())
    assert not manifest["git_dirty"]
    summary = json.loads((directory / "summary.json").read_text())
    episodes = load_gzip(directory / "episodes.json.gz")
    assert len(episodes) == 168
    windows = []
    for seed in manifest["config"]["seeds"]:
        rows = load_gzip(directory / f"seed-{seed}/windows.json.gz")
        for row in rows:
            assert row["errors"] == pytest.approx(state_errors(row["prediction"], row["truth"]))
        windows.extend(rows)
        fitting = load_gzip(directory / f"seed-{seed}/fitting-rows.json.gz")
        assert all(
            r["split"] == "train" and r["scenario_id"].startswith("train-")
            for r in fitting["train"]
        )
        assert all(
            r["split"] == "calibration" and r["scenario_id"].startswith("calibration-")
            for r in fitting["calibration"]
        )
    assert summarize_study(windows, episodes, summary["calibration"]) == summary
    for episode in episodes:
        final = episode["history"][-1]["after"]
        assert final["done"] and final["outcome"] == episode["outcome"]
        assert len(episode["history"]) == episode["steps"]
        assert final["max_force"] / final["force_limit"] == episode["max_force_ratio"]
        if episode["outcome"] == "force_violation":
            assert final["max_force"] > final["force_limit"]


def test_verifier_fix_retains_negative_evidence_and_new_replay_receipt():
    original = json.loads((ROOT / "results/damage-01/audit.json").read_text())
    corrected = json.loads((ROOT / "results/damage-02/audit.json").read_text())
    assert any(
        r["predicted_outcome"] == "success" and r["actual_outcome"] == "force_violation"
        for r in original["verifier_mismatches"]
    )
    assert corrected["verifier_mismatches"] == []
    assert corrected["verified_first_steps"] > 500
    assert corrected["replayed_episodes"] == 192
    assert corrected["physical_trials"] == 0


def test_fresh_progressive_comparison_reuses_models_and_preserves_all_failures():
    directory = ROOT / "results/damage-03"
    for name, digest in json.loads((directory / "archive-checksums.json").read_text()).items():
        assert binary_digest(directory / name) == digest
    manifest = json.loads((directory / "manifest.json").read_text())
    assert not manifest["git_dirty"]
    assert manifest["config"]["seed_pairs"] == [[503, 307], [601, 401]]
    assert manifest["parent_manifest"]["config"]["seeds"] == [307, 401]
    episodes = load_gzip(directory / "episodes.json.gz")
    assert len(episodes) == 96
    summary = summarize_study([], episodes, {}, planners=PROGRESSIVE_PLANNERS)["controllers"]
    progressive = [e for e in episodes if e["planner"] == "progressive_verification"]
    summary["progressive_verification"]["widened_decisions"] = sum(
        h["decision"]["widening_batches"] > 0 for e in progressive for h in e["history"]
    )
    assert summary == json.loads((directory / "summary.json").read_text())
    assert summary["progressive_verification"]["success"] == 23
    assert summary["physics_eleven"]["success"] == 24
    assert all(h["decision"]["rollouts"] <= 11 for e in progressive for h in e["history"])
    audit = json.loads((directory / "audit.json").read_text())
    assert audit["replayed_episodes"] == 96 and audit["verifier_mismatches"] == 0
