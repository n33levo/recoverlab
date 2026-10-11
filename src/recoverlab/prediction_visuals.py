"""Labeled figures for recursive drift and logged cutting decisions."""

import json
import subprocess
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection

from .capture import save_animation, save_figure
from .experiment import write_json
from .replay import surface
from .simulator import ROOT, binary_digest

METHODS = {
    "recursive_model": ("Recursive learned model", "#138d90"),
    "persistence": ("Persistence", "#777777"),
    "constant_velocity": ("Constant velocity", "#b93e50"),
    "observed_one_step": ("Observed-state one step", "#9b761f"),
}


def drift_figure(summary, output):
    figure, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    metrics = [
        ("position_error_mm", "Component position error (mm)"),
        ("force_error_n", "Attachment-load error (N)"),
        ("attachment_brier", "Attachment Brier error"),
    ]
    for row_index, cohort in enumerate(("all_starts", "common_starts")):
        for axis, (metric, label) in zip(axes[row_index], metrics, strict=True):
            for method, (title, color) in METHODS.items():
                rows = [r for r in summary["rows"] if r["method"] == method]
                axis.plot(
                    [r["horizon"] for r in rows],
                    [r[cohort]["metrics"][metric] for r in rows],
                    "o-",
                    label=title,
                    color=color,
                    markersize=4,
                )
            axis.set(
                xticks=[1, 2, 4, 8], xlabel="Forecast horizon (recorded actions)", ylabel=label
            )
            axis.grid(alpha=0.15)
            axis.set_title(
                "All supported starts"
                if row_index == 0
                else "Same starts, all supporting 8 actions",
                fontsize=11,
            )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    figure.suptitle(
        "Held-out Rapier prediction drift | task-averaged errors across three seeds", fontsize=14
    )
    save_figure(figure, output / "rapier-drift.png")

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    phases = [
        "no_scheduled_cut",
        "before_scheduled_cut",
        "crossing_scheduled_cut",
        "after_scheduled_cut",
    ]
    labels = ["No scheduled cut", "Before cut\n(no 4-action windows)", "Crossing cut", "After cut"]
    for axis, (metric, title) in zip(axes, metrics[1:], strict=True):
        for method in ("recursive_model", "observed_one_step"):
            row = next(r for r in summary["rows"] if r["method"] == method and r["horizon"] == 4)
            values = [row["phases"][p]["metrics"].get(metric, np.nan) for p in phases]
            axis.plot(range(4), values, "o-", color=METHODS[method][1], label=METHODS[method][0])
        axis.set(xticks=range(4), xticklabels=labels, ylabel=title)
        axis.tick_params(axis="x", rotation=15)
        axis.grid(alpha=0.15)
        axis.legend(fontsize=9)
    figure.suptitle(
        "Four-action predictions by scheduled-cut phase | future blade event is not an input",
        fontsize=13,
    )
    save_figure(figure, output / "rapier-damage-phases.png")


def cutting_figures(summary, directory, output):
    decisions = [r for r in summary["rows"] if "category" in r]
    names = ("force_threshold", "at_limit", "linear_trend", "learned_peak")
    titles = ["Threshold at 80%", "Trigger at limit", "Linear forecast", "Learned forecast"]
    categories = {
        "early_warning": ("Early warning", "#138d90"),
        "late_warning": ("Late warning", "#b93e50"),
        "missed_crossing": ("Missed crossing", "#592a3a"),
        "false_stop": ("False stop", "#e4af30"),
        "no_crossing_no_stop": ("No crossing, no stop", "#777777"),
    }
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained", sharey=True)
    for axis, domain in zip(axes, ("held_out_velocity", "new_material_or_shape"), strict=True):
        selected = [r for r in decisions if r["domain"] == domain]
        left = np.zeros(4)
        for category, (label, color) in categories.items():
            counts = np.array(
                [
                    sum(r["category"] == category for r in selected if r["method"] == method)
                    for method in names
                ]
            )
            axis.barh(range(4), counts, left=left, color=color, label=label)
            for i, value in enumerate(counts):
                if value:
                    axis.text(
                        left[i] + value / 2,
                        i,
                        str(value),
                        ha="center",
                        va="center",
                        color="#222222" if category == "false_stop" else "white",
                    )
            left += counts
        axis.set(
            yticks=range(4),
            yticklabels=titles,
            xlabel="Recording / force-limit cases",
            title="Five held-out speeds, 15 cases"
            if domain == "held_out_velocity"
            else "Four transfer records, 12 cases",
        )
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    figure.suptitle(
        "DiSECt logged stop suggestions | thresholds 40, 60, 80 N | no counterfactual physics",
        fontsize=13,
    )
    save_figure(figure, output / "disect-decision-outcomes.png")

    data = json.loads((directory / "cylinder_fine_vel55.json").read_text())
    times = np.asarray(data["time_s"])
    truth = np.asarray(data["truth"])
    figure, axis = plt.subplots(figsize=(10, 4.8), layout="constrained")
    axis.plot(
        times, truth[:, 1], color="#222222", label="Actual peak over future interval", linewidth=1.2
    )
    for name, title, color in [
        ("learned_peak", "Learned forecast", "#138d90"),
        ("linear_trend", "Linear forecast", "#a85670"),
    ]:
        prediction = np.asarray(data["predictions"][name])[:, 1]
        axis.plot(times, prediction, color=color, label=title, linewidth=1.1)
    axis.set(
        xlabel="Decision time in published recording (s)",
        ylabel="Future ~50 ms peak knife force (N)",
        title="Held-out 55 mm/s cylinder/cucumber record | calibration on 65 mm/s",
    )
    axis.grid(alpha=0.15)
    axis.legend(fontsize=9)
    figure.supxlabel(
        "Heiden et al., RSS 2021 | LS-DYNA data | CC BY-NC 4.0 | complete forecast intervals only",
        fontsize=9,
    )
    save_figure(figure, output / "disect-held-out-force.png")


def drift_animation(example, destination):
    actual, predicted = example["actual"], example["predicted"]
    episode = example["episode"]
    figure, (scene, load) = plt.subplots(
        2,
        1,
        figsize=(9, 7.6),
        dpi=100,
        layout="constrained",
        gridspec_kw={"height_ratios": [1.6, 1]},
    )
    times = [o["simulation_time"] for o in actual]

    def draw(index):
        scene.clear()
        load.clear()
        points, triangles = surface(actual[index]["geometry"])
        scene.add_collection(
            PolyCollection(
                points[triangles, :2],
                facecolor="#138d90",
                edgecolor="#155d62",
                linewidth=0.2,
                alpha=0.4,
            )
        )
        for state, label, color, fill in [
            (actual[index], "Actual component", "#e4af30", True),
            (predicted[index], "Recursive pose forecast", "#b93e50", False),
        ]:
            a = state["angle"]
            rotation = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            corners = (
                np.array([[-0.2, -0.12], [0.2, -0.12], [0.2, 0.12], [-0.2, 0.12]]) @ rotation.T
                + state["position"][:2]
            )
            scene.add_collection(
                PolyCollection(
                    [corners],
                    facecolor=color if fill else "none",
                    edgecolor=color if not fill else "#555555",
                    linewidth=2 if not fill else 1,
                    linestyle="-" if fill else "--",
                    label=label,
                )
            )
        scene.set(
            xlim=(-1.3, 1.3),
            ylim=(-0.25, 0.85),
            aspect="equal",
            xlabel="x position (m)",
            ylabel="y position (m)",
        )
        error = (
            np.linalg.norm(np.asarray(actual[index]["position"]) - predicted[index]["position"])
            * 1000
        )
        angle_error = abs(actual[index]["angle"] - predicted[index]["angle"]) * 180 / np.pi
        scene.set_title(
            f"Action {index} | actual t = {times[index]:.3f} s | position error = {error:.1f} mm\n"
            f"Angle error = {angle_error:.1f} deg | "
            f"actual attachments: {actual[index]['connected']}",
            fontsize=11,
        )
        scene.grid(alpha=0.15)
        scene.legend(loc="upper right", fontsize=9)
        for values, color, label in [
            (actual, "#222222", "Actual attachment load"),
            (predicted, "#b93e50", "Recursive load forecast"),
        ]:
            load.plot(
                times[: index + 1],
                [o["force"] for o in values[: index + 1]],
                "o-",
                color=color,
                label=label,
                markersize=3,
            )
        load.axhline(
            episode["scenario"]["force_limit"],
            color="#777777",
            linestyle="--",
            label="Configured limit",
        )
        load.axvline(times[3], color="#138d90", linestyle=":", label="Scheduled blade intervention")
        load.set(
            xlim=(0, times[-1]),
            ylim=(
                0,
                max(episode["scenario"]["force_limit"], max(o["force"] for o in actual + predicted))
                * 1.2,
            ),
            xlabel="Actual recorded simulation time (s)",
            ylabel="Load estimate (N)",
        )
        load.grid(alpha=0.15)
        load.legend(fontsize=8, loc="upper left")
        figure.suptitle(
            f"Recursive model drift | seed {example['seed']} / {episode['scenario_id']}\n"
            "Known recorded actions; model receives only the initial physical state",
            fontsize=13,
        )
        figure.supxlabel(
            "Teal mesh: actual Rapier geometry, not a mesh forecast | 250 ms/recorded frame",
            fontsize=9,
        )

    return save_animation(figure, draw, len(actual), destination)


def render_prediction_results(run, output):
    run, output = Path(run), Path(output)
    if output.exists():
        raise FileExistsError("Use a fresh visual evidence directory")
    output.mkdir(parents=True)
    rapier = json.loads((run / "rapier/summary.json").read_text())
    cutting = json.loads((run / "disect/summary.json").read_text())
    drift_figure(rapier, output)
    cutting_figures(cutting, run / "disect", output)
    example = json.loads((run / "rapier/examples.json").read_text())[0]
    frames = drift_animation(example, output / "recursive-model-drift.gif")
    cases = [r for r in cutting["rows"] if "category" in r]
    counts = {
        method: dict(Counter(r["category"] for r in cases if r["method"] == method))
        for method in sorted({r["method"] for r in cases})
    }
    write_json(
        output / "manifest.json",
        {
            "source": str(run.resolve()),
            "source_manifest": json.loads((run / "manifest.json").read_text()),
            "render_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "render_dirty": bool(
                subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)
            ),
            "gif_frames": frames,
            "cutting_decision_counts": counts,
            "physical_trials": 0,
        },
    )
    plot_names = [
        "rapier-drift",
        "rapier-damage-phases",
        "disect-decision-outcomes",
        "disect-held-out-force",
    ]
    plots = "".join(
        f'<figure><a href="{name}.png"><img src="{name}.png" '
        f'alt="{name.replace("-", " ")}"></a>'
        f"<figcaption>{name.replace('-', ' ').capitalize()} | "
        f'<a href="{name}.pdf">PDF</a></figcaption></figure>'
        for name in plot_names
    )
    (output / "index.html").write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RecoverLab prediction benchmarks</title><style>
body{{margin:0;color:#222;background:#fff;font:16px/1.5 system-ui,sans-serif}}
main{{max-width:1100px;margin:auto;padding:24px 16px}}h1{{font-size:26px}}h2{{font-size:20px}}
figure{{margin:24px 0;border-top:1px solid #ddd;padding-top:16px}}
img{{display:block;width:100%;height:auto}}a{{color:#167678}}
figcaption{{font-size:14px;overflow-wrap:anywhere}}p{{max-width:850px}}
</style></head><body><main><h1>RecoverLab prediction benchmarks</h1>
<p>Recursive state predictions checked against held-out Rapier paths, and causal
stop suggestions tested on held-out published DiSECt cutting records.</p>
<h2>Prediction after a scheduled tear</h2><figure>
<a href="recursive-model-drift.gif">
<img src="recursive-model-drift.gif" width="900" height="760"
alt="Recorded component pose and recursive forecast with load curves and intervention time"></a>
<figcaption>Seed 97, test-001, recorded filtered-retrieval actions. The model sees no intermediate
physical states or future blade schedule. Actual geometry is shown separately from predicted pose.
Playback: 250 ms per recorded state; image timestamps show simulation time.</figcaption></figure>
<h2>Evaluation figures</h2>{plots}
<p>Window errors are averaged within each scenario before averaging the 36 test scenarios.
The matched-start view avoids comparing different surviving trajectories across horizons.</p>
<p>DiSECt gives nine fixed-motion simulation recordings and 27 recording/limit cases.
Stop times are suggestions scored against logged continuation; braking and changed motion
are not simulated. Source:
<a href="https://github.com/NVlabs/DiSECt">DiSECt, Heiden et al., RSS 2021</a>,
<a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a>.</p>
<p><a href="manifest.json">Source provenance</a>. Physical trials: zero.</p>
</main></body></html>""")
    (output / "SHA256SUMS").write_text(
        "\n".join(f"{binary_digest(p)}  {p.name}" for p in sorted(output.iterdir()) if p.is_file())
        + "\n"
    )
    return output / "index.html"
