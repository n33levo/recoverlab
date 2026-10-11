"""Recompute recipe calibration and every causal decision from pinned source CSVs."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from audit_anchored_study import verify_source
from datasets import Dataset

from recoverlab.experiment import write_json
from recoverlab.recipe_monitor import (
    ForceMemory,
    calibrate,
    folds,
    load_records,
    monitor,
    summarize,
)
from recoverlab.simulator import binary_digest


def audit(run, reference):
    manifest = json.loads((run / "manifest.json").read_text())
    verify_source(manifest)
    for name, digest in json.loads((run / "checksums.json").read_text()).items():
        assert binary_digest(run / name) == digest, name
    for row in manifest["source"]["files"]:
        path = reference / Path(row["path"]).name
        assert path.stat().st_size == row["bytes"] and binary_digest(path) == row["sha256"]
    records, source = load_records(reference)
    assert source == manifest["source"] and not manifest["worker_used"]
    definitions = json.loads((run / "folds.json").read_text())
    assert definitions == folds()
    thresholds = json.loads((run / "thresholds.json").read_text())
    cases = json.loads((run / "cases.json").read_text())
    with gzip.open(run / "diagnostics.json.gz", "rt") as stream:
        rows = json.load(stream)
    assert list(Dataset.load_from_disk(str(run / "diagnostics-arrow"))) == rows
    assert summarize(cases, rows) == json.loads((run / "summary.json").read_text())
    inspected, prefixes = 0, 0
    for fold in definitions:
        assert not set(fold["train"]) & set(fold["test"])
        assert fold["calibration"] not in fold["train"] + fold["test"]
        memory = ForceMemory([records[n] for n in fold["train"]])
        assert (
            calibrate(memory, records[fold["calibration"]], manifest["config"])
            == thresholds[fold["id"]]
        )
        for name in fold["test"]:
            record = records[name]
            reproduced, first = monitor(record, memory, thresholds[fold["id"]], manifest["config"])
            saved = [r for r in rows if r["fold"] == fold["id"] and r["recording"] == name]
            assert len(reproduced) == len(saved)
            for actual, expected in zip(reproduced, saved, strict=True):
                assert {k: v for k, v in actual.items() if k != "latency_ms"} == {
                    k: v
                    for k, v in expected.items()
                    if k not in ("latency_ms", "fold", "recording")
                }
                assert actual["time_s"] == record["times"][actual["index"]]
                assert actual["force_n"] == record["force"][actual["index"]]
            for case in [c for c in cases if c["fold"] == fold["id"] and c["recording"] == name]:
                assert case["material_mismatch"] == (
                    record["material"] != fold["expected_material"]
                )
                assert case["actual_material"] == record["material"]
                assert case["alarm_time_s"] == first[case["method"]]
                subset = [r for r in saved if r["method"] == case["method"]]
                alarm = next((r for r in subset if r["triggered"]), None)
                assert case["alarm_travel_mm"] == (alarm["travel_mm"] if alarm else None)
                assert case["decision_rows"] == len(subset)
                for status, field in (
                    ("supported", "supported_rows"),
                    ("unsupported", "unsupported_rows"),
                    ("warming", "warming_rows"),
                ):
                    assert case[field] == sum(r["status"] == status for r in subset)
            # Replaying a truncated stream must reproduce its complete causal prefix.
            index = int(np.median([r["index"] for r in saved]))
            short = {
                **record,
                "times": record["times"][: index + 1],
                "force": record["force"][: index + 1],
            }
            prefix, _ = monitor(short, memory, thresholds[fold["id"]], manifest["config"])
            assert [{k: v for k, v in r.items() if k != "latency_ms"} for r in prefix] == [
                {k: v for k, v in r.items() if k != "latency_ms"}
                for r in reproduced
                if r["index"] <= index
            ]
            prefixes += 1
            inspected += len(saved)
    assert inspected == len(rows)
    assert len(cases) == 54 and len({(r["fold"], r["recording"], r["method"]) for r in cases}) == 54
    return {
        "source_force_recordings": len(records),
        "recomputed_diagnostic_rows": inspected,
        "recomputed_cases": len(cases),
        "causal_prefix_checks": prefixes,
        "mismatches": 0,
        "physical_trials": 0,
        "counterfactual_physics": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--reference", type=Path, default=Path(".scratch/data/disect-recipes"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh audit output")
    result = audit(args.run, args.reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
