import gzip
import json

from recoverlab.guarded_study import summarize
from recoverlab.simulator import ROOT, binary_digest


def test_guarded_evidence_checks_every_decision_and_preserves_the_unsolved_task():
    directory = ROOT / "results/guarded-01"
    for name, digest in json.loads((directory / "archive-checksums.json").read_text()).items():
        assert binary_digest(directory / name) == digest
    with gzip.open(directory / "episodes.json.gz", "rt") as stream:
        episodes = json.load(stream)
    summary = json.loads((directory / "summary.json").read_text())
    assert len(episodes) == 96 and summarize(episodes) == summary
    for values in summary.values():
        assert values["success"] == 23 and values["stopped"] == 1
        assert values["force_violation"] == 0
    for episode in episodes:
        if episode["planner"].startswith("guarded_"):
            for h in episode["history"]:
                assert 1 <= h["decision"]["rollouts"] <= 12
                assert (
                    h["decision"]["planning_physics_steps"]
                    <= h["decision"]["logical_physics_steps"]
                )
                if h["action"] != "stop":
                    matching = [
                        c
                        for c in h["decision"]["verified_candidates"]
                        if c["actions"][0] == h["action"]
                    ]
                    assert any(
                        c["transitions"][0]["observation"]["outcome"] != "force_violation"
                        for c in matching
                    )
    original = {
        (e["seed"], e["scenario_id"]): e
        for e in episodes
        if e["planner"] == "progressive_verification"
    }
    guarded = {
        (e["seed"], e["scenario_id"]): e for e in episodes if e["planner"] == "guarded_old_shared"
    }
    assert original.keys() == guarded.keys()
    for key in original:
        assert [(h["action"], h["after"]) for h in original[key]["history"]] == [
            (h["action"], h["after"]) for h in guarded[key]["history"]
        ]
    audit = json.loads((directory / "audit.json").read_text())
    assert audit["recomputed_decisions"] == audit["replayed_actions"] == 825
    assert audit["verified_first_steps"] == 804 and audit["first_action_guards"] == 26
    assert (
        audit["unsafe_actions_blocked"]
        == audit["verifier_mismatches"]
        == audit["physical_trials"]
        == 0
    )
