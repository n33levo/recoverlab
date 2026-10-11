"""Causal recipe-validity monitoring of published, fixed-speed cutting records."""

import gzip
import json
import time
from pathlib import Path

import numpy as np
from datasets import Dataset

from .disect import PROFILES, REVISION, load_forces
from .experiment import provenance, write_json
from .simulator import binary_digest

RECIPE_PROFILES = [p for p in PROFILES if p[1] in ("cylinder", "sphere")]
RECIPE_PROFILES += [(f"sphere_fine_vel{v}", "sphere", "apple", v) for v in (35, 45, 55, 65)]
RECIPE_PROFILES += [
    ("sphere_fine_prismprops", "sphere", "potato", 50),
    ("sphere_fine_cylinderprops", "sphere", "cucumber", 50),
]
RECIPES = {"cylinder": "cucumber", "sphere": "apple"}
METHODS = ("travel_memory", "time_memory", "high_force")


class ForceMemory:
    def __init__(self, records):
        if not records:
            raise ValueError("At least one reference recording required")
        self.records = sorted(records, key=lambda r: r["velocity"])
        self.velocities = np.array([r["velocity"] for r in self.records])
        if len(set(self.velocities)) != len(self.velocities):
            raise ValueError("Reference velocities must be distinct")

    def predict(self, now, velocity, method):
        if not np.isfinite(now) or now < 0 or not np.isfinite(velocity) or velocity <= 0:
            raise ValueError("Finite nonnegative time and positive velocity required")
        if method not in ("travel_memory", "time_memory"):
            raise ValueError("Unknown force-memory alignment")
        if not self.velocities[0] <= velocity <= self.velocities[-1]:
            return None
        if method == "time_memory":
            reference = min(self.records, key=lambda r: abs(r["velocity"] - velocity))
            if not reference["times"][0] <= now <= reference["times"][-1]:
                return None
            return float(np.interp(now, reference["times"], reference["force"]))
        right = int(np.searchsorted(self.velocities, velocity, side="left"))
        left = right if self.velocities[right] == velocity else right - 1
        values = []
        travel = now * velocity
        for index in (left, right):
            reference = self.records[index]
            axis = reference["times"] * reference["velocity"]
            if not axis[0] <= travel <= axis[-1]:
                return None
            values.append(float(np.interp(travel, axis, reference["force"])))
        weight = (
            0
            if left == right
            else (velocity - self.velocities[left])
            / (self.velocities[right] - self.velocities[left])
        )
        return float((1 - weight) * values[0] + weight * values[1])


def window_error(travel, errors, width):
    if len(travel) < 2 or travel[-1] - travel[0] < width:
        return None
    start = travel[-1] - width
    i = int(np.searchsorted(travel, start, side="right"))
    axis = np.array([start, *travel[i:]])
    values = np.array([np.interp(start, travel, errors), *errors[i:]])
    return float(np.trapezoid(values, axis) / width)


def monitor(record, memory, thresholds, config):
    rows, first = [], {method: None for method in METHODS}
    histories = {method: ([], []) for method in METHODS[:2]}
    next_time = record["times"][0]
    for index, now in enumerate(record["times"]):
        travel = float(now * record["velocity"])
        if travel > config["max_travel_mm"]:
            break
        if now < next_time:
            continue
        next_time = now + config["decision_period_s"]
        force = float(record["force"][index])
        for method in METHODS:
            started = time.perf_counter()
            prediction = None
            if method == "high_force":
                score, status = force, "supported"
            else:
                prediction = memory.predict(float(now), record["velocity"], method)
                axis, errors = histories[method]
                if prediction is None:
                    score, status = None, "unsupported"
                    axis.clear()
                    errors.clear()
                else:
                    axis.append(travel)
                    errors.append(abs(force - prediction))
                    score = window_error(axis, errors, config["window_mm"])
                    status = "supported" if score is not None else "warming"
            threshold = thresholds.get(method)
            triggered = threshold is not None and score is not None and score > threshold
            if triggered and first[method] is None:
                first[method] = float(now)
            rows.append(
                {
                    "index": index,
                    "time_s": float(now),
                    "travel_mm": travel,
                    "method": method,
                    "force_n": force,
                    "prediction_n": prediction,
                    "score_n": score,
                    "threshold_n": threshold,
                    "status": status,
                    "triggered": bool(triggered),
                    "inspection_requested": first[method] is not None,
                    "latency_ms": (time.perf_counter() - started) * 1000,
                }
            )
    return rows, first


def calibrate(memory, record, config):
    rows, _ = monitor(record, memory, {}, config)
    maxima = {}
    for method in METHODS[:2]:
        values = [r["score_n"] for r in rows if r["method"] == method and r["score_n"] is not None]
        if not values:
            raise ValueError("Calibration recording has no supported complete windows")
        maxima[method] = max(values)
    maxima["high_force"] = max(
        float(np.max(r["force"][r["times"] * r["velocity"] <= config["max_travel_mm"]]))
        for r in [*memory.records, record]
    )
    return {
        m: v * config["calibration_multiplier"] + config["calibration_floor_n"]
        for m, v in maxima.items()
    }


def folds():
    rows = []
    for shape, expected in RECIPES.items():
        normal = {
            v: name
            for name, s, material, v in RECIPE_PROFILES
            if s == shape and material == expected
        }
        mismatch = [
            name for name, s, material, _ in RECIPE_PROFILES if s == shape and material != expected
        ]
        for test, cal in ((45, 50), (50, 55), (55, 45)):
            rows.append(
                {
                    "id": f"{shape}-v{test}",
                    "shape": shape,
                    "expected_material": expected,
                    "train": [normal[v] for v in sorted(normal) if v not in (test, cal)],
                    "calibration": normal[cal],
                    "test": [normal[test], *mismatch],
                    "primary": test == 50,
                }
            )
    return rows


def load_records(reference):
    source = json.loads((reference / "manifest.json").read_text())
    if source["revision"] != REVISION:
        raise ValueError("Unexpected DiSECt source revision")
    receipts = {Path(r["path"]).name: r for r in source["files"]}
    if len(receipts) != len(source["files"]):
        raise ValueError("Duplicate reference receipts")
    records = {}
    for name, shape, material, velocity in RECIPE_PROFILES:
        path = reference / f"{name}_resultant_force_xyz.csv"
        receipt = receipts.get(path.name)
        if (
            receipt is None
            or not path.is_file()
            or path.stat().st_size != receipt["bytes"]
            or binary_digest(path) != receipt["sha256"]
        ):
            raise ValueError(f"Reference checksum mismatch: {name}")
        times, force = load_forces(path)
        records[name] = {
            "name": name,
            "shape": shape,
            "material": material,
            "velocity": velocity,
            "times": times,
            "force": np.linalg.norm(force, axis=1),
        }
    return records, source


def summarize(cases, diagnostics):
    result = {}
    for cohort in ("primary", "all_folds"):
        result[cohort] = {}
        for method in METHODS:
            subset = [
                c
                for c in cases
                if c["method"] == method and (cohort == "all_folds" or c["primary"])
            ]
            result[cohort][method] = {
                "normal_cases": sum(not c["material_mismatch"] for c in subset),
                "mismatch_cases": sum(c["material_mismatch"] for c in subset),
                "false_alarms": sum(
                    not c["material_mismatch"] and c["alarm_time_s"] is not None for c in subset
                ),
                "detected_mismatches": sum(
                    c["material_mismatch"] and c["alarm_time_s"] is not None for c in subset
                ),
                "missed_mismatches": sum(
                    c["material_mismatch"] and c["alarm_time_s"] is None for c in subset
                ),
                "unsupported_rows": sum(c["unsupported_rows"] for c in subset),
                "unique_recordings": len({c["recording"] for c in subset}),
            }
    for method in METHODS:
        latency = [d["latency_ms"] for d in diagnostics if d["method"] == method]
        result["all_folds"][method]["mean_update_ms"] = float(np.mean(latency))
        result["all_folds"][method]["p95_update_ms"] = float(np.quantile(latency, 0.95))
    return result


def run(config, reference, output):
    reference, output = Path(reference), Path(output)
    if output.exists():
        raise FileExistsError("Recipe-monitor runs are immutable")
    if (
        any(
            type(config.get(k)) not in (int, float) or not np.isfinite(config[k]) or config[k] <= 0
            for k in (
                "decision_period_s",
                "window_mm",
                "max_travel_mm",
                "calibration_multiplier",
                "calibration_floor_n",
            )
        )
        or config["window_mm"] >= config["max_travel_mm"]
        or config["calibration_multiplier"] < 1
    ):
        raise ValueError("Finite positive recipe settings and complete travel windows required")
    records, source = load_records(reference)
    manifest = provenance(config)
    if manifest["git_dirty"]:
        raise ValueError("Commit the source and protocol before evaluation")
    definitions = folds()
    output.mkdir(parents=True)
    write_json(
        output / "manifest.json",
        {
            **manifest,
            "source": source,
            "worker_used": False,
            "counterfactual_physics": False,
            "physical_trials": 0,
        },
    )
    write_json(output / "folds.json", definitions)
    cases, diagnostics, thresholds = [], [], {}
    for fold in definitions:
        memory = ForceMemory([records[n] for n in fold["train"]])
        thresholds[fold["id"]] = calibrate(memory, records[fold["calibration"]], config)
        for name in fold["test"]:
            record = records[name]
            rows, first = monitor(record, memory, thresholds[fold["id"]], config)
            diagnostics.extend({"fold": fold["id"], "recording": name, **r} for r in rows)
            for method in METHODS:
                subset = [r for r in rows if r["method"] == method]
                alarm = next((r for r in subset if r["triggered"]), None)
                cases.append(
                    {
                        "fold": fold["id"],
                        "recording": name,
                        "method": method,
                        "primary": fold["primary"],
                        "shape": fold["shape"],
                        "expected_material": fold["expected_material"],
                        "actual_material": record["material"],
                        "material_mismatch": record["material"] != fold["expected_material"],
                        "velocity_mm_s": record["velocity"],
                        "alarm_time_s": first[method],
                        "alarm_travel_mm": alarm["travel_mm"] if alarm else None,
                        "supported_rows": sum(r["status"] == "supported" for r in subset),
                        "unsupported_rows": sum(r["status"] == "unsupported" for r in subset),
                        "warming_rows": sum(r["status"] == "warming" for r in subset),
                        "decision_rows": len(subset),
                    }
                )
            print(f"recipe {fold['id']} {name}: {first}", flush=True)
    write_json(output / "thresholds.json", thresholds)
    write_json(output / "cases.json", cases)
    with gzip.open(output / "diagnostics.json.gz", "wt") as stream:
        json.dump(diagnostics, stream, allow_nan=False)
    Dataset.from_list(diagnostics).save_to_disk(str(output / "diagnostics-arrow"))
    result = summarize(cases, diagnostics)
    write_json(output / "summary.json", result)
    write_json(
        output / "checksums.json",
        {
            str(p.relative_to(output)): binary_digest(p)
            for p in sorted(output.rglob("*"))
            if p.is_file()
        },
    )
    return result
