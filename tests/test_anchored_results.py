import gzip
import json

from recoverlab.anchored_study import summarize_results
from recoverlab.simulator import ROOT, binary_digest
from recoverlab.world_model import state_errors


def test_anchored_evidence_preserves_frozen_errors_paths_and_negative_outcomes():
    directory = ROOT / "results/anchored-01"
    for name, digest in json.loads((directory / "archive-checksums.json").read_text()).items():
        assert binary_digest(directory / name) == digest
    with gzip.open(directory / "episodes.json.gz", "rt") as stream:
        episodes = json.load(stream)
    with gzip.open(directory / "windows.json.gz", "rt") as stream:
        windows = json.load(stream)
    summary = json.loads((directory / "summary.json").read_text())
    assert summarize_results(windows, episodes, summary["calibration"]) == summary
    assert len(episodes) == 288 and len(windows) == 6480
    for row in windows:
        assert row["errors"] == state_errors(row["prediction"], row["truth"])
    assert summary["exact_search"]["identical_action_and_state_paths"] == 48
    controllers = summary["controllers"]
    assert controllers["physics_eleven"]["success"] == 47
    assert controllers["progressive_verification"]["success"] == 48
    assert controllers["anchored_progressive"]["force_violation"] == 1
    assert controllers["anchored_branches"]["force_violation"] == 4
    assert (
        controllers["shared_physics_eleven"]["rollouts"]
        == controllers["physics_eleven"]["rollouts"]
    )
    assert (
        controllers["shared_physics_eleven"]["planning_physics_steps"]
        < controllers["physics_eleven"]["planning_physics_steps"]
    )
    audit = json.loads((directory / "audit.json").read_text())
    assert audit["reproduced_prediction_rows"] == len(windows)
    assert audit["compared_candidates"] == controllers["physics_eleven"]["rollouts"]
    assert audit["verifier_mismatches"] == audit["physical_trials"] == 0
