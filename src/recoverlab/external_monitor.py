"""Held-out cutting inspection against established, nominal-only anomaly methods."""

import gzip
import json
import math
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from .experiment import provenance, write_json
from .external_data import load_sources
from .recipe_monitor import ForceMemory, window_error
from .simulator import binary_digest

METHODS = ("travel_memory", "time_memory", "high_force", "isolation_forest", "lof", "one_class_svm")
FEATURES = ("travel_mm", "elapsed_s", "force", "window_mean", "window_std", "descent_mm_s")


class Reference:
    def __init__(self, records):
        if not records:
            raise ValueError("Nominal reference records required")
        self.records = records
        self.speed_memory = (
            ForceMemory(
                [
                    {"times": r["time"], "force": r["force"], "velocity": r["velocity"]}
                    for r in records
                ]
            )
            if all("velocity" in r for r in records)
            else None
        )

    def predict(self, now, travel, alignment, velocity=None):
        if self.speed_memory is not None:
            return self.speed_memory.predict(now, velocity, f"{alignment}_memory")
        values = []
        for record in self.records:
            axis = record[alignment]
            query = travel if alignment == "travel" else now
            if axis[0] <= query <= axis[-1]:
                values.append(float(np.interp(query, axis, record["force"])))
        return float(np.median(values)) if values else None


def descending(record, config):
    time_axis, travel, force = (np.asarray(record[k]) for k in ("time", "travel", "force"))
    if (
        time_axis.ndim != 1
        or len(time_axis) < 2
        or travel.shape != time_axis.shape
        or force.shape != time_axis.shape
        or not all(np.isfinite(a).all() for a in (time_axis, travel, force))
        or np.any(np.diff(time_axis) <= 0)
    ):
        raise ValueError("Finite chronological aligned cutting arrays required")
    selected = []
    highest, next_time = -math.inf, time_axis[0]
    for index, (now, position) in enumerate(zip(time_axis, travel, strict=True)):
        if position > config["max_travel_mm"]:
            break
        if position <= highest:
            continue
        highest = position
        if position < 0 or now < next_time:
            continue
        selected.append(index)
        next_time = now + config["decision_period_s"]
    return {k: np.asarray(record[k])[selected] for k in ("time", "travel", "force", "source_rows")}


def prepare(record, reference, config):
    rows = descending(record, config)
    axis, forces, clocks, travel_errors, time_errors = [], [], [], [], []
    prepared = {k: [] for k in ("features", "travel_score", "time_score", "predictions", "indices")}
    unsupported, warming = 0, 0
    width = config["window_mm"]
    for index, (now, travel, force) in enumerate(
        zip(rows["time"], rows["travel"], rows["force"], strict=True)
    ):
        predictions = [
            reference.predict(now, travel, key, record.get("velocity"))
            for key in ("travel", "time")
        ]
        if any(p is None for p in predictions):
            unsupported += 1
            axis.clear()
            forces.clear()
            clocks.clear()
            travel_errors.clear()
            time_errors.clear()
            continue
        axis.append(travel)
        forces.append(force)
        clocks.append(now)
        travel_errors.append(abs(force - predictions[0]))
        time_errors.append(abs(force - predictions[1]))
        score = window_error(axis, travel_errors, width)
        if score is None:
            warming += 1
            continue
        start = travel - width
        left = int(np.searchsorted(axis, start, side="right"))
        x = np.array([start, *axis[left:]])
        f = np.array([np.interp(start, axis, forces), *forces[left:]])
        mean = float(np.trapezoid(f, x) / width)
        variance = max(0.0, float(np.trapezoid(f**2, x) / width) - mean**2)
        speed = width / (now - np.interp(start, axis, clocks))
        prepared["features"].append([travel, now, force, mean, math.sqrt(variance), speed])
        prepared["travel_score"].append(score)
        prepared["time_score"].append(window_error(axis, time_errors, width))
        prepared["predictions"].append(predictions)
        prepared["indices"].append(index)
    indices = np.array(prepared["indices"], dtype=int)
    return {
        **{
            k: np.asarray(prepared[k], dtype=float)
            for k in ("features", "travel_score", "time_score", "predictions")
        },
        **{k: values[indices] for k, values in rows.items()},
        "coverage": {
            "raw_rows": len(record["time"]),
            "descending_updates": len(rows["time"]),
            "supported_windows": len(indices),
            "unsupported_updates": unsupported,
            "warming_updates": warming,
        },
    }


def fit(records, config):
    clean = [{**r, **descending(r, config)} for r in records]
    reference = Reference([r for r in clean if len(r["time"]) >= 2])
    features = [prepare(r, reference, config)["features"] for r in records]
    features = np.concatenate([x for x in features if len(x)])
    if len(features) < 3:
        raise ValueError("At least three supported training windows required")
    scaler = StandardScaler().fit(features)
    transformed = scaler.transform(features)
    models = {
        "isolation_forest": IsolationForest(
            n_estimators=config["isolation_trees"],
            max_samples=min(256, len(features)),
            random_state=config["seed"],
            n_jobs=1,
        ),
        "lof": LocalOutlierFactor(
            n_neighbors=min(config["lof_neighbors"], len(features) - 1),
            novelty=True,
        ),
        "one_class_svm": OneClassSVM(nu=config["svm_nu"], gamma="scale"),
    }
    timings = {}
    for name, model in models.items():
        started = time.perf_counter()
        model.fit(transformed)
        timings[name] = time.perf_counter() - started
    return reference, scaler, models, timings


def score(prepared, scaler, models):
    if not len(prepared["features"]):
        return {m: np.array([]) for m in METHODS}
    transformed = scaler.transform(prepared["features"])
    return {
        "travel_memory": prepared["travel_score"],
        "time_memory": prepared["time_score"],
        "high_force": prepared["features"][:, 2],
        **{name: -model.score_samples(transformed) for name, model in models.items()},
    }


def calibration(score_sets, quantile):
    result = {}
    for method in METHODS:
        maxima = np.array([np.max(s[method]) for s in score_sets if len(s[method])])
        if not len(maxima):
            raise ValueError("No supported calibration cuts")
        result[method] = {
            "threshold": float(np.quantile(maxima, quantile, method="higher")),
            "scale": max(float(np.std(maxima)), 1e-12),
            "supported_recordings": len(maxima),
        }
    return result


def case(record, fold, method, prepared, scores, setting):
    values = np.asarray(scores[method])
    alarm = np.flatnonzero(values > setting["threshold"])
    maximum = float(np.max(values)) if len(values) else None
    return {
        "fold": fold["id"],
        "recording": record["id"],
        "group": record["group"],
        "expected_recipe": fold["expected"],
        "actual_recipe": record["recipe"],
        "mismatch": record["recipe"] != fold["expected"],
        "method": method,
        "maximum_score": maximum,
        "threshold": setting["threshold"],
        "normalized_score": (
            (maximum - setting["threshold"]) / setting["scale"] if maximum is not None else None
        ),
        "alarm_time_s": float(prepared["time"][alarm[0]]) if len(alarm) else None,
        "alarm_travel_mm": float(prepared["travel"][alarm[0]]) if len(alarm) else None,
        **prepared["coverage"],
    }


def metrics(cases, matched_fpr):
    usable = [r for r in cases if r["normalized_score"] is not None]
    labels = np.array([r["mismatch"] for r in usable])
    scores = np.array([r["normalized_score"] for r in usable])
    normal = [r for r in usable if not r["mismatch"]]
    mismatch = [r for r in usable if r["mismatch"]]
    auc, matched_tpr = None, None
    if len(set(labels)) == 2:
        auc = float(roc_auc_score(labels, scores))
        fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
        matched_tpr = float(max(tpr[fpr <= matched_fpr]))
    return {
        "query_exposures": len(cases),
        "unique_recordings": len({r["recording"] for r in cases}),
        "groups": len({r["group"] for r in cases}),
        "normal_queries": len(normal),
        "mismatch_queries": len(mismatch),
        "false_alarms": sum(r["alarm_time_s"] is not None for r in normal),
        "detections": sum(r["alarm_time_s"] is not None for r in mismatch),
        "misses": sum(r["alarm_time_s"] is None for r in mismatch),
        "abstained_queries": len(cases) - len(usable),
        "auroc": auc,
        "retrospective_tpr_at_fpr_cap": matched_tpr,
        "fpr_cap": matched_fpr,
        "supported_windows": sum(r["supported_windows"] for r in cases),
        "descending_updates": sum(r["descending_updates"] for r in cases),
        "unsupported_updates": sum(r["unsupported_updates"] for r in cases),
        "warming_updates": sum(r["warming_updates"] for r in cases),
    }


def bootstrap(cases, config):
    by_method = {m: [c for c in cases if c["method"] == m] for m in METHODS}
    groups = sorted({c["group"] for c in cases})
    by_group = {
        m: {g: [c for c in rows if c["group"] == g] for g in groups}
        for m, rows in by_method.items()
    }
    samples = {m: [] for m in METHODS}
    rng = np.random.default_rng(config["seed"])
    for _ in range(config["bootstrap_repetitions"]):
        draw = rng.choice(groups, len(groups), replace=True)
        for method in METHODS:
            subset = [c for group in draw for c in by_group[method][group]]
            value = metrics(subset, config["matched_fpr"])["auroc"]
            if value is None:
                raise ValueError("Bootstrap lost an evaluation class")
            samples[method].append(value)
    return {
        "unit": "whole knife",
        "groups": len(groups),
        "repetitions": config["bootstrap_repetitions"],
        "auroc_percentile_95": {
            m: np.quantile(v, [0.025, 0.975]).tolist() for m, v in samples.items()
        },
        "paired_travel_minus_baseline_auroc_percentile_95": {
            m: np.quantile(
                np.array(samples["travel_memory"]) - np.array(samples[m]), [0.025, 0.975]
            ).tolist()
            for m in METHODS
            if m != "travel_memory"
        },
    }


def summarize(cases, config):
    result = {}
    for dataset in sorted({c["dataset"] for c in cases}):
        subset = [c for c in cases if c["dataset"] == dataset]
        result[dataset] = {
            "methods": {
                m: metrics([c for c in subset if c["method"] == m], config["matched_fpr"])
                for m in METHODS
            },
            "by_recipe": {
                recipe: {
                    m: metrics(
                        [c for c in subset if c["expected_recipe"] == recipe and c["method"] == m],
                        config["matched_fpr"],
                    )
                    for m in METHODS
                }
                for recipe in sorted({c["expected_recipe"] for c in subset})
            },
        }
        if dataset == "knife":
            result[dataset]["bootstrap"] = bootstrap(subset, config)
    return result


def validate(config):
    positive = ("window_mm", "max_travel_mm", "decision_period_s")
    integers = ("seed", "bootstrap_repetitions", "isolation_trees", "lof_neighbors")
    if (
        any(
            type(config.get(k)) not in (int, float) or not np.isfinite(config[k]) or config[k] <= 0
            for k in positive
        )
        or any(
            type(config.get(k)) is not int or config[k] < (0 if k == "seed" else 1)
            for k in integers
        )
        or any(
            type(config.get(k)) not in (int, float)
            or not np.isfinite(config[k])
            or not 0 < config[k] < 1
            for k in ("calibration_quantile", "matched_fpr", "svm_nu")
        )
        or config["window_mm"] >= config["max_travel_mm"]
    ):
        raise ValueError("Invalid external evaluation settings")


def run(config, knife_directory, disect_directory, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("External monitor runs are immutable")
    validate(config)
    sources = load_sources(knife_directory, disect_directory, config["seed"])
    manifest = provenance(config)
    if manifest["git_dirty"]:
        raise ValueError("Commit source and protocol before evaluating")
    output.mkdir(parents=True)
    write_json(
        output / "manifest.json",
        {
            **manifest,
            "worker_used": False,
            "own_physical_trials": 0,
            "counterfactual_interventions": False,
            "features": list(FEATURES),
            "datasets": {
                name: {k: v for k, v in s.items() if k != "records"} for name, s in sources.items()
            },
        },
    )
    all_cases, settings, timing = [], {}, []
    for dataset, source in sources.items():
        records = source["records"]
        for fold in source["folds"]:
            print(f"{dataset}: {fold['id']}", flush=True)
            started = time.perf_counter()
            reference, scaler, models, fit_times = fit([records[n] for n in fold["train"]], config)
            cal_scores = [
                score(prepare(records[n], reference, config), scaler, models)
                for n in fold["calibration"]
            ]
            thresholds = calibration(cal_scores, config["calibration_quantile"])
            settings[f"{dataset}/{fold['id']}"] = thresholds
            preparation_done = time.perf_counter()
            for name in fold["test"]:
                record = records[name]
                prepared = prepare(record, reference, config)
                scores = score(prepared, scaler, models)
                identity = f"{dataset}/{fold['id']}/{name}"
                trace = output / "traces" / (identity.replace("/", "_") + ".npz")
                trace.parent.mkdir(exist_ok=True)
                np.savez_compressed(
                    trace, **{k: v for k, v in prepared.items() if k != "coverage"}, **scores
                )
                all_cases.extend(
                    {
                        "dataset": dataset,
                        "trace": str(trace.relative_to(output)),
                        **case(record, fold, m, prepared, scores, thresholds[m]),
                    }
                    for m in METHODS
                )
            timing.append(
                {
                    "dataset": dataset,
                    "fold": fold["id"],
                    "fit_model_seconds": fit_times,
                    "fit_features_and_calibration_seconds": preparation_done - started,
                    "test_batch_seconds": time.perf_counter() - preparation_done,
                }
            )
    with gzip.open(output / "cases.json.gz", "wt") as stream:
        json.dump(all_cases, stream, allow_nan=False)
    write_json(output / "thresholds.json", settings)
    write_json(output / "timing.json", timing)
    summary = summarize(all_cases, config)
    write_json(output / "summary.json", summary)
    write_json(
        output / "checksums.json",
        {
            str(p.relative_to(output)): binary_digest(p)
            for p in sorted(output.rglob("*"))
            if p.is_file()
        },
    )
    return summary
