import copy
import hashlib
import io
import json

import numpy as np
import pytest

from recoverlab import disect
from recoverlab.recipe_monitor import ForceMemory, calibrate, folds, monitor, run, window_error
from recoverlab.simulator import ROOT


@pytest.fixture
def config():
    return json.loads((ROOT / "configs/recipe-monitor.json").read_text())


def record(velocity, coefficient=1):
    times = np.linspace(0, 60 / velocity, 601)
    return {"times": times, "force": coefficient * times * velocity, "velocity": velocity}


def stable(rows):
    return [{k: v for k, v in r.items() if k != "latency_ms"} for r in rows]


def test_memory_aligns_known_travel_and_never_extrapolates():
    memory = ForceMemory([record(35), record(65)])
    assert memory.predict(0.2, 50, "travel_memory") == pytest.approx(10)
    assert memory.predict(0.2, 50, "time_memory") == pytest.approx(7)
    assert memory.predict(0.2, 65, "travel_memory") == pytest.approx(13)
    assert memory.predict(0.2, 34, "travel_memory") is None
    assert memory.predict(2, 50, "travel_memory") is None
    assert memory.predict(2, 50, "time_memory") is None
    for now, speed in [(float("nan"), 50), (0, 0), (-1, 50)]:
        with pytest.raises(ValueError, match="Finite"):
            memory.predict(now, speed, "travel_memory")
    with pytest.raises(ValueError, match="Unknown"):
        memory.predict(0.2, 50, "other")
    with pytest.raises(ValueError, match="distinct"):
        ForceMemory([record(35), record(35)])


def test_window_integrates_the_partial_boundary_and_requires_full_history():
    assert window_error([0, 1], [0, 1], 2) is None
    assert window_error([0, 1, 3], [0, 1, 3], 1) == pytest.approx(2.5)
    assert window_error([0, 1, 3], [0, 1, 3], 2) == pytest.approx(2)


def test_monitor_is_causal_and_does_not_read_true_material(config):
    memory = ForceMemory([record(35), record(65)])
    current = record(50, coefficient=1.5)
    thresholds = {"travel_memory": 1, "time_memory": 1, "high_force": 40}
    rows, _ = monitor(current, memory, thresholds, config)
    changed = copy.deepcopy(current)
    changed["force"][101:] = 1e6
    changed["material"] = "secret_future_material"
    altered, _ = monitor(changed, memory, thresholds, config)
    assert stable([r for r in rows if r["index"] <= 100]) == stable(
        [r for r in altered if r["index"] <= 100]
    )
    prefix = {**current, "times": current["times"][:101], "force": current["force"][:101]}
    truncated, _ = monitor(prefix, memory, thresholds, config)
    assert stable(truncated) == stable([r for r in rows if r["index"] <= 100])
    assert all(
        r["score_n"] is None
        for r in rows
        if r["method"] == "travel_memory" and r["travel_mm"] < config["window_mm"]
    )


def test_calibration_uses_only_held_out_nominal_data_and_alarm_latches(config):
    memory = ForceMemory([record(35), record(65)])
    thresholds = calibrate(memory, record(45), config)
    rows, first = monitor(record(50), memory, thresholds, config)
    assert first["travel_memory"] is None
    assert thresholds["travel_memory"] == pytest.approx(config["calibration_floor_n"])
    altered = record(50)
    altered["force"][20:100] += 30
    rows, first = monitor(altered, memory, thresholds, config)
    assert first["travel_memory"] is not None
    assert all(
        r["inspection_requested"]
        for r in rows
        if r["method"] == "travel_memory" and r["time_s"] >= first["travel_memory"]
    )
    unsupported, _ = monitor(record(100), memory, thresholds, config)
    assert all(
        r["status"] == "unsupported" and not r["triggered"]
        for r in unsupported
        if r["method"] == "travel_memory"
    )
    with pytest.raises(ValueError, match="supported"):
        calibrate(memory, record(100), config)


def test_whole_recording_folds_preserve_geometry_and_never_fit_mismatches():
    definitions = folds()
    assert len(definitions) == 6 and sum(f["primary"] for f in definitions) == 2
    from recoverlab.recipe_monitor import RECIPE_PROFILES

    profiles = {p[0]: p[1:] for p in RECIPE_PROFILES}
    for fold in definitions:
        assert not set(fold["train"]) & set(fold["test"])
        assert fold["calibration"] not in fold["train"] + fold["test"]
        assert {profiles[n][2] for n in fold["train"]} >= {35, 65}
        assert all(
            profiles[n][:2] == (fold["shape"], fold["expected_material"])
            for n in [*fold["train"], fold["calibration"]]
        )
        assert all(profiles[n][0] == fold["shape"] for n in fold["test"])


def test_existing_reference_import_still_supports_an_explicit_profile_set(tmp_path, monkeypatch):
    content = b"reference"
    digest = hashlib.sha256(content).hexdigest()
    pointer = (
        f"version https://git-lfs.github.com/spec/v1\noid sha256:{digest}\nsize {len(content)}\n"
    ).encode()
    urls = []

    def response(url, timeout):
        urls.append(url)
        return io.BytesIO(
            content
            if "media.githubusercontent.com" in url or url.endswith("README.md")
            else pointer
        )

    monkeypatch.setattr(disect.urllib.request, "urlopen", response)
    result = disect.fetch_reference(tmp_path, profiles=[("one", "sphere", "apple", 50)])
    assert len(result["files"]) == 2
    assert all("forces/" not in u or "one_resultant_force_xyz.csv" in u for u in urls)


def test_bad_settings_and_existing_outputs_do_not_overwrite_any_data(tmp_path, config):
    with pytest.raises(FileExistsError, match="immutable"):
        run(config, tmp_path, tmp_path)
    for bad in [float("nan"), True, -1, 0]:
        with pytest.raises(ValueError, match="settings"):
            run({**config, "window_mm": bad}, tmp_path, tmp_path / "new")
        assert not (tmp_path / "new").exists()


def test_complete_recipe_pipeline_checks_input_and_keeps_whole_recording_splits(
    tmp_path, config, monkeypatch
):
    from recoverlab import recipe_monitor
    from recoverlab.simulator import binary_digest

    reference = tmp_path / "reference"
    reference.mkdir()
    receipts = []
    for name, shape, material, velocity in recipe_monitor.RECIPE_PROFILES:
        coefficient = 1 if material == recipe_monitor.RECIPES[shape] else 2
        path = reference / f"{name}_resultant_force_xyz.csv"
        values = np.linspace(0, 55 / velocity, 101)
        path.write_text(
            "LS-DYNA\nTime,Ma 1 X-force,Time,Ma 1 Y-force,Time,Ma 1 Z-force,\n"
            + "".join(f"{t},0,{t},{coefficient * t * velocity},{t},0,\n" for t in values)
        )
        receipts.append(
            {"path": path.name, "bytes": path.stat().st_size, "sha256": binary_digest(path)}
        )
    (reference / "manifest.json").write_text(
        json.dumps({"revision": disect.REVISION, "files": receipts})
    )
    monkeypatch.setattr(recipe_monitor, "provenance", lambda c: {"config": c, "git_dirty": False})
    summary = run(config, reference, tmp_path / "run")
    assert summary["primary"]["travel_memory"]["false_alarms"] == 0
    assert summary["primary"]["travel_memory"]["detected_mismatches"] == 4
    assert (tmp_path / "run/diagnostics-arrow").is_dir()
    with pytest.raises(FileExistsError, match="immutable"):
        run(config, reference, tmp_path / "run")
    (reference / receipts[0]["path"]).write_text("tampered")
    with pytest.raises(ValueError, match="checksum"):
        run(config, reference, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
