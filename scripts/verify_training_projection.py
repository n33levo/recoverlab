"""Refit saved local experiments and compare all held-out predictions exactly."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from datasets import load_from_disk

from recoverlab.experiment import provenance, write_json
from recoverlab.learning import Dynamics


def verify(suite, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    rows = []
    for run in sorted(Path(suite).glob("seed-*")):
        seed = json.loads((run / "manifest.json").read_text())["config"]["seed"]
        previous = joblib.load(run / "dynamics.joblib")
        projected = Dynamics(seed).fit(load_from_disk(str(run / "transitions-train")))
        projected.calibrate(load_from_disk(str(run / "transitions-calibration")))
        test = load_from_disk(str(run / "transitions-test"))
        features = np.asarray(test["features"])
        np.testing.assert_array_equal(
            previous.model.predict(features), projected.model.predict(features)
        )
        if projected.force_margin != previous.force_margin:
            raise AssertionError("Calibration margin changed")
        rows.append(
            {
                "seed": seed,
                "test_transitions": len(test),
                "predictions_exactly_equal": True,
                "calibration_margin_exactly_equal": True,
            }
        )
    if not rows:
        raise ValueError("No local experiment models found")
    report = {"runs": rows, "provenance": provenance({"check": "training_column_projection"})}
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.suite, args.output), indent=2))
