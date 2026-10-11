import gzip
import json

import pytest

from recoverlab.experiment import aggregate
from recoverlab.simulator import ROOT


def test_frozen_summary_matches_retained_episode_histories():
    results = ROOT / "results/benchmark-01"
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
