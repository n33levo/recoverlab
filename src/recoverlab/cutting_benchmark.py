"""Causal force forecasts and stop suggestions on held-out DiSECt recordings."""

import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from .controllers import force_threshold_action
from .disect import PROFILES, REVISION, load_forces
from .experiment import write_json
from .simulator import binary_digest


def causal_features(times, forces, velocity, index, lags):
    now = times[index]
    history = [forces[index]]
    ages = []
    for lag in lags:
        previous = np.searchsorted(times[: index + 1], now - lag, side="right") - 1
        previous = max(0, previous)
        history.append(forces[previous])
        ages.append(now - times[previous])
    return np.array([*history, now, velocity * now, velocity, *ages], dtype=float)


def forecast_rows(recording, config):
    times, force, velocity = recording["times"], recording["force"], recording["velocity"]
    indices, features, labels = [], [], []
    next_decision = times[0]
    for index, now in enumerate(times):
        if now < next_decision:
            continue
        next_decision = now + config["decision_period_s"]
        end = np.searchsorted(times, now + config["forecast_horizon_s"], side="left")
        if end >= len(times):
            continue
        indices.append(index)
        features.append(causal_features(times, force, velocity, index, config["history_lags_s"]))
        labels.append([force[end], np.max(force[index : end + 1])])
    if not indices:
        raise ValueError("No fully observed forecast intervals")
    return np.array(indices), np.array(features), np.array(labels)


def linear_forecast(features, config):
    slope = np.divide(
        features[:, 0] - features[:, 1],
        features[:, 6],
        out=np.zeros(len(features)),
        where=features[:, 6] > 0,
    )
    endpoint = np.maximum(0, features[:, 0] + slope * config["forecast_horizon_s"])
    return np.column_stack([endpoint, np.maximum(features[:, 0], endpoint)])


def score_suggestion(times, force, limit, stop_time):
    crossings = np.flatnonzero(force > limit)
    crossing = float(times[crossings[0]]) if len(crossings) else None
    if crossing is None:
        category = "false_stop" if stop_time is not None else "no_crossing_no_stop"
    elif stop_time is None:
        category = "missed_crossing"
    else:
        category = "early_warning" if stop_time < crossing else "late_warning"
    return {
        "first_logged_crossing_s": crossing,
        "stop_suggestion_s": stop_time,
        "warning_lead_s": crossing - stop_time
        if crossing is not None and stop_time is not None
        else None,
        "recorded_motion_fraction": (stop_time / times[-1]) if stop_time is not None else 1.0,
        "category": category,
    }


def fit_forecaster(recordings, training, calibration, config, seed):
    train_rows = [forecast_rows(recordings[name], config) for name in training]
    model = ExtraTreesRegressor(
        n_estimators=config["trees"],
        min_samples_leaf=config["min_samples_leaf"],
        max_depth=config["max_depth"],
        random_state=seed,
        n_jobs=1,
    )
    model.fit(
        np.concatenate([r[1] for r in train_rows]), np.concatenate([r[2] for r in train_rows])
    )
    _, x, y = forecast_rows(recordings[calibration], config)
    calibration_prediction = model.predict(x)
    calibration_prediction[:, 1] = np.maximum(calibration_prediction[:, 1], x[:, 0])
    margins = {
        "learned_peak": max(
            0.0,
            float(
                np.quantile(y[:, 1] - calibration_prediction[:, 1], config["calibration_quantile"])
            ),
        ),
        "linear_trend": max(
            0.0,
            float(
                np.quantile(
                    y[:, 1] - linear_forecast(x, config)[:, 1], config["calibration_quantile"]
                )
            ),
        ),
    }
    return model, margins


def evaluate_recording(recording, model, margins, config, fold):
    times, force = recording["times"], recording["force"]
    indices, x, y = forecast_rows(recording, config)
    predictions = {"learned_peak": model.predict(x), "linear_trend": linear_forecast(x, config)}
    predictions["learned_peak"][:, 1] = np.maximum(predictions["learned_peak"][:, 1], x[:, 0])
    reports = []
    for name, prediction in predictions.items():
        reports.append(
            {
                "fold": fold,
                "recording": recording["name"],
                "method": name,
                "windows": len(x),
                "force_mae_n": float(np.mean(np.abs(prediction[:, 0] - y[:, 0]))),
                "peak_mae_n": float(np.mean(np.abs(prediction[:, 1] - y[:, 1]))),
                "active_windows": int(np.count_nonzero(y[:, 1] > 1)),
                "active_peak_mae_n": float(
                    np.mean(np.abs(prediction[y[:, 1] > 1, 1] - y[y[:, 1] > 1, 1]))
                )
                if np.any(y[:, 1] > 1)
                else None,
                "calibration_margin_n": margins[name],
            }
        )
    decisions = []
    forecasts = {int(i): j for j, i in enumerate(indices)}
    for limit in config["force_limits_n"]:
        stopped = {
            name: None for name in ("force_threshold", "at_limit", "linear_trend", "learned_peak")
        }
        next_decision = times[0]
        for index, now in enumerate(times):
            if now < next_decision:
                continue
            next_decision = now + config["decision_period_s"]
            values = {}
            for method in stopped:
                started = time.perf_counter()
                if method == "force_threshold":
                    stop = force_threshold_action(force[index], limit) == "stop"
                elif method == "at_limit":
                    stop = force[index] >= limit
                elif index not in forecasts:
                    stop = force_threshold_action(force[index], limit) == "stop"
                else:
                    features = causal_features(
                        times, force, recording["velocity"], index, config["history_lags_s"]
                    )[None]
                    forecast = (
                        model.predict(features)[0]
                        if method == "learned_peak"
                        else linear_forecast(features, config)[0]
                    )
                    stop = max(force[index], forecast[1]) + margins[method] >= limit
                latency = (time.perf_counter() - started) * 1000
                if stop and stopped[method] is None:
                    stopped[method] = float(now)
                values[method] = {
                    "suggestion": "stop" if stop else "continue",
                    "latency_ms": latency,
                }
            decisions.append(
                {
                    "index": index,
                    "time_s": float(now),
                    "force_n": float(force[index]),
                    "limit_n": limit,
                    "decisions": values,
                }
            )
        for method, stop in stopped.items():
            reports.append(
                {
                    "fold": fold,
                    "recording": recording["name"],
                    "method": method,
                    "limit_n": limit,
                    **score_suggestion(times, force, limit, stop),
                }
            )
    forecast_data = {
        "indices": indices.tolist(),
        "time_s": times[indices].tolist(),
        "target_time_s": times[
            np.searchsorted(times, times[indices] + config["forecast_horizon_s"])
        ].tolist(),
        "truth": y.tolist(),
        "predictions": {name: p.tolist() for name, p in predictions.items()},
        "margins_n": margins,
        "decisions": decisions,
        "decision_rows_without_full_forecast": sum(
            i not in forecasts for i in {row["index"] for row in decisions}
        ),
    }
    return reports, forecast_data


def benchmark_cutting(reference, output, config, seed):
    reference, output = Path(reference), Path(output)
    source = json.loads((reference / "manifest.json").read_text())
    if source["revision"] != REVISION:
        raise ValueError("Unexpected external dataset revision")
    for receipt in source["files"]:
        path = reference / Path(receipt["path"]).name
        if path.stat().st_size != receipt["bytes"] or binary_digest(path) != receipt["sha256"]:
            raise ValueError("External reference checksum mismatch")
    output.mkdir()
    recordings = {}
    for name, shape, material, velocity in PROFILES:
        times, force = load_forces(reference / f"{name}_resultant_force_xyz.csv")
        recordings[name] = {
            "name": name,
            "shape": shape,
            "material": material,
            "velocity": velocity,
            "times": times,
            "force": np.linalg.norm(force, axis=1),
        }
    names = [
        name
        for name, shape, material, _ in PROFILES
        if shape == "cylinder" and material == "cucumber"
    ]
    folds, rows = [], []
    for index, test in enumerate(names):
        calibration = names[(index + 1) % len(names)]
        train = [name for name in names if name not in (test, calibration)]
        folds.append(
            {
                "id": f"velocity-{index}",
                "domain": "held_out_velocity",
                "train": train,
                "calibration": calibration,
                "test": [test],
            }
        )
    folds.append(
        {
            "id": "transfer",
            "domain": "new_material_or_shape",
            "train": ["cylinder_fine_vel35", "cylinder_fine", "cylinder_fine_vel65"],
            "calibration": "cylinder_fine_vel45",
            "test": [name for name in recordings if name not in names],
        }
    )
    for fold in folds:
        assert not set(fold["train"]) & set(fold["test"])
        assert fold["calibration"] not in fold["train"] + fold["test"]
        model, margins = fit_forecaster(
            recordings, fold["train"], fold["calibration"], config, seed
        )
        joblib.dump(model, output / f"force-model-{fold['id']}.joblib")
        for name in fold["test"]:
            report, data = evaluate_recording(recordings[name], model, margins, config, fold["id"])
            rows.extend({"domain": fold["domain"], **r} for r in report)
            write_json(output / f"{name}.json", data)
    write_json(output / "rows.json", rows)
    report = {
        "source": source,
        "config": config,
        "folds": folds,
        "evidence_domain": "logged_simulation_decisions",
        "physical_trials": 0,
        "counterfactual_physics": False,
        "source_recordings": len(recordings),
        "recording_limit_cases": len(recordings) * len(config["force_limits_n"]),
        "rows": rows,
    }
    write_json(output / "summary.json", report)
    return report
