"""Render labeled damage-branch evidence without modifying the numeric study."""

import argparse
import gzip
import html
import json
import subprocess
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection

from recoverlab.capture import save_animation, save_figure
from recoverlab.damage_model import Mode
from recoverlab.experiment import write_json
from recoverlab.replay import surface
from recoverlab.simulator import ROOT, Simulator, binary_digest, worker_for_run

NAMES = {
    "delta_model": "Delta model",
    "command_following": "Command following",
    "residual_model": "Command-relative model",
    "damage_branches": "Damage branches",
    "force_threshold": "Force threshold",
    "adaptive_verification": "Adaptive verification",
    "progressive_verification": "Progressive verification",
    "always_three_verification": "Always verify three",
    "physics_eleven": "Physics: eleven branches",
}
COLORS = ["#68707a", "#c59920", "#a44568", "#128a83"]
MODE_COLORS = ["#7259a1", "#c59920", "#bc4356", "#3386b1"]
MODE_NAMES = ["Neither", "Left only", "Right only", "Both"]


def read_gzip(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def figures(summary, output, seeds):
    figure, axes = plt.subplots(2, 3, figsize=(13, 7.2), layout="constrained")
    for row, cohort in enumerate(("all", "common")):
        for axis, (metric, label) in zip(
            axes[row],
            [
                ("position_error_mm", "Position error (mm)"),
                ("angle_error_rad", "Angle error (rad)"),
                ("force_error_n", "Attachment-load error (N)"),
            ],
            strict=True,
        ):
            for (method, values), color in zip(summary["prediction"].items(), COLORS, strict=True):
                horizons = [int(h) for h in values]
                axis.plot(
                    horizons,
                    [values[str(h)][cohort]["metrics"].get(metric, np.nan) for h in horizons],
                    "o-",
                    color=color,
                    label=NAMES[method],
                    markersize=4,
                )
            axis.set(xticks=[1, 2, 4, 8], xlabel="Forecast actions", ylabel=label)
            axis.set_title(
                "All supported starts"
                if cohort == "all"
                else "Same starts supporting eight actions",
                fontsize=11,
            )
            axis.grid(alpha=0.15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    seed_label = ", ".join(str(seed) for seed in seeds)
    figure.suptitle(f"Held-out dynamics | task-averaged errors | seeds {seed_label}", fontsize=14)
    save_figure(figure, output / "damage-drift.png")

    planning_figure(summary["controllers"], output / "damage-planning.png")


def planning_figure(controllers, destination, *, names=None):
    names = NAMES if names is None else names
    methods = list(controllers)
    figure, axes = plt.subplots(1, 3, figsize=(15, 5.5), layout="constrained")
    left = np.zeros(len(methods))
    for outcome, color in [
        ("success", "#128a83"),
        ("force_violation", "#bc4356"),
        ("stopped", "#c59920"),
        ("timeout", "#68707a"),
    ]:
        counts = np.array([controllers[m][outcome] for m in methods])
        axes[0].barh(
            range(len(methods)), counts, left=left, color=color, label=outcome.replace("_", " ")
        )
        for i, value in enumerate(counts):
            if value:
                axes[0].text(
                    left[i] + value / 2, i, str(value), ha="center", va="center", fontsize=9
                )
        left += counts
    axes[0].set(
        yticks=range(len(methods)),
        yticklabels=[names[m] for m in methods],
        xlabel=f"Test tasks ({controllers[methods[0]]['episodes']} per controller)",
    )
    axes[0].invert_yaxis()
    for axis, field, label in [
        (axes[1], "rollouts", "Total speculative physics branches"),
        (axes[2], "p95_decision_ms", "95th-percentile decision time (ms)"),
    ]:
        values = [controllers[m][field] for m in methods]
        axis.barh(range(len(methods)), values, color="#68707a")
        for i, value in enumerate(values):
            axis.text(value + max(values) * 0.015, i, f"{value:.0f}", va="center", fontsize=9)
        axis.set(
            yticks=range(len(methods)), yticklabels=[], xlabel=label, xlim=(0, max(values) * 1.23)
        )
        axis.invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    figure.suptitle(
        "Actual closed-loop Rapier outcomes | all test tasks retained | no physical trials",
        fontsize=14,
    )
    save_figure(figure, destination)


def animation(run, output, manifest):
    teachers = [
        episode
        for seed in manifest["config"]["seeds"]
        for episode in read_gzip(run / f"seed-{seed}/test-teachers.json.gz")
    ]
    episode = next(
        e for e in teachers if e["scenario"]["damage_step"] is not None and len(e["history"]) >= 8
    )
    seed = episode["seed"]
    model_path = run / f"seed-{seed}/damage_branches.joblib"
    model = joblib.load(model_path)
    beliefs = model.advance_many(
        [[Mode(1, h["before"])] for h in episode["history"]],
        [h["action"] for h in episode["history"]],
    )
    observations = []
    with Simulator(worker_for_run(manifest)) as sim:
        initial = sim.reset(episode["scenario"])
        np.testing.assert_allclose(
            initial["position"], episode["history"][0]["before"]["position"], atol=1e-6
        )
        observations.append(sim.call("observe", geometry=True)["observation"])
        for entry in episode["history"]:
            actual = sim.step(entry["action"], geometry=True)["observation"]
            for key in (
                "position",
                "angle",
                "shape",
                "force",
                "max_force",
                "connected",
                "torn_cells",
            ):
                np.testing.assert_allclose(actual[key], entry["after"][key], atol=1e-5, rtol=1e-5)
            assert actual["outcome"] == entry["after"]["outcome"]
            observations.append(actual)
    write_json(
        output / "animation-source.json",
        {
            "selection": (
                "First held-out teacher with a scheduled cut and at least eight actions, "
                "regardless of outcome"
            ),
            "episode": episode,
            "model_sha256": binary_digest(model_path),
        },
    )
    figure, axes = plt.subplots(
        3,
        1,
        figsize=(10, 9.4),
        dpi=100,
        gridspec_kw={"height_ratios": [2, 1, 0.8]},
        layout="constrained",
    )
    scene, load, topology = axes
    times = [o["simulation_time"] for o in observations]
    forces = [o["force"] for o in observations]
    limit = episode["scenario"]["force_limit"]
    cut = episode["scenario"]["damage_step"]
    all_points = np.concatenate([surface(o["geometry"])[0] for o in observations])
    xlim = (min(-1.2, all_points[:, 0].min() - 0.1), max(1.2, all_points[:, 0].max() + 0.1))
    ylim = (min(-0.25, all_points[:, 1].min() - 0.1), max(0.75, all_points[:, 1].max() + 0.1))

    def outline(observation, **style):
        angle = observation["angle"]
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        corners = (
            np.array([[-0.2, -0.12], [0.2, -0.12], [0.2, 0.12], [-0.2, 0.12], [-0.2, -0.12]])
            @ rotation.T
            + observation["position"][:2]
        )
        scene.plot(*corners.T, **style)

    def draw(index):
        for axis in axes:
            axis.clear()
        actual = observations[index]
        points, triangles = surface(actual["geometry"])
        scene.add_collection(
            PolyCollection(
                points[triangles, :2],
                facecolor="#128a83",
                edgecolor="#155d62",
                alpha=0.35,
                linewidth=0.2,
            )
        )
        outline(actual, color="#222222", linewidth=2, label="Actual component")
        probabilities = np.zeros(4)
        belief = beliefs[index - 1] if index else [Mode(1, actual)]
        for i, mode in enumerate(belief):
            mask = int(mode.observation["connected"][0]) | (
                int(mode.observation["connected"][1]) << 1
            )
            probabilities[mask] += mode.probability
            if index:
                outline(
                    mode.observation,
                    color=MODE_COLORS[mask],
                    alpha=max(0.15, mode.probability),
                    linestyle="--",
                    linewidth=1.2,
                    label="One-action forecast modes" if i == 0 else None,
                )
        scene.set(xlim=xlim, ylim=ylim, aspect="equal", xlabel="x (m)", ylabel="y (m)")
        action = "initial" if index == 0 else episode["history"][index - 1]["action"]
        scene.set_title(
            f"Action {index}: {action} | actual t = {times[index]:.3f} s | {actual['outcome']}\n"
            f"Left: {'attached' if actual['connected'][0] else 'detached'} | "
            f"Right: {'attached' if actual['connected'][1] else 'detached'} | "
            f"Torn cells: {actual['torn_cells']}",
            fontsize=11,
        )
        scene.legend(loc="upper left", fontsize=8)
        scene.grid(alpha=0.15)
        load.plot(
            times[: index + 1],
            forces[: index + 1],
            "o-",
            color="#222222",
            markersize=3,
            label="Actual sampled attachment load",
        )
        if index:
            for i, mode in enumerate(belief):
                mask = int(mode.observation["connected"][0]) | (
                    int(mode.observation["connected"][1]) << 1
                )
                load.scatter(
                    times[index],
                    mode.observation["force"],
                    color=MODE_COLORS[mask],
                    alpha=max(0.15, mode.probability),
                    s=30,
                    label="One-action forecast modes" if i == 0 else None,
                )
        load.axhline(
            limit, color="#68707a", linestyle="--", label=f"Configured limit: {limit:.2f} N"
        )
        if cut < len(times):
            load.axvline(
                times[cut], color="#c59920", linestyle=":", label="Hidden scheduled blade event"
            )
        load.set(
            xlim=(0, max(times[-1], 0.1) * 1.03),
            ylim=(
                0,
                max(limit, max(forces), max(m.observation["force"] for b in beliefs for m in b))
                * 1.15,
            ),
            xlabel="Actual recorded time (s)",
            ylabel="Load estimate (N)",
        )
        load.legend(loc="upper left", fontsize=8)
        load.grid(alpha=0.15)
        topology.bar(range(4), probabilities, color=MODE_COLORS)
        topology.set(
            xticks=range(4),
            xticklabels=MODE_NAMES,
            ylim=(0, 1.17),
            ylabel="Forecast probability",
        )
        for i, probability in enumerate(probabilities):
            topology.text(i, probability + 0.025, f"{probability:.2f}", ha="center", fontsize=9)
        figure.suptitle(
            f"Damage-branch forecasts | seed {seed} / {episode['scenario_id']}\n"
            "Reanchored before each action; future blade schedule is not a model input",
            fontsize=13,
        )
        figure.supxlabel(
            "Teal mesh: actual Rapier geometry, not a mesh prediction | 250 ms per recorded state",
            fontsize=9,
        )

    return save_animation(figure, draw, len(observations), output / "damage-branches.gif")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--progressive", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new visual evidence directory")
    manifest = json.loads((args.run / "manifest.json").read_text())
    checksums = json.loads((args.run / "checksums.json").read_text())
    for name, digest in checksums.items():
        if binary_digest(args.run / name) != digest:
            raise ValueError(f"Numeric evidence checksum mismatch: {name}")
    args.output.mkdir(parents=True)
    figures(
        json.loads((args.run / "summary.json").read_text()),
        args.output,
        manifest["config"]["seeds"],
    )
    progressive_manifest = None
    if args.progressive:
        for name, digest in json.loads((args.progressive / "checksums.json").read_text()).items():
            if binary_digest(args.progressive / name) != digest:
                raise ValueError(f"Progressive evidence checksum mismatch: {name}")
        planning_figure(
            json.loads((args.progressive / "summary.json").read_text()),
            args.output / "progressive-planning.png",
        )
        progressive_manifest = json.loads((args.progressive / "manifest.json").read_text())
    frames = animation(args.run, args.output, manifest)
    write_json(
        args.output / "manifest.json",
        {
            "source_manifest": manifest,
            "source": str(args.run.resolve()),
            "render_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "render_dirty": bool(
                subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)
            ),
            "animations": {"damage-branches": frames},
            "physical_trials": 0,
            "progressive_source_manifest": progressive_manifest,
        },
    )
    plots = "".join(
        f'<figure><a href="{name}.png"><img src="{name}.png" alt="{html.escape(label)}"></a>'
        f'<figcaption>{html.escape(label)} | <a href="{name}.pdf">PDF</a></figcaption></figure>'
        for name, label in [
            (
                "damage-drift",
                "Recursive predictions on fresh held-out tasks; matched-start comparison included",
            ),
            (
                "damage-planning",
                "Actual closed-loop outcomes, physics branches, and measured decision latency",
            ),
        ]
    )
    if args.progressive:
        plots += (
            '<figure><a href="progressive-planning.png"><img src="progressive-planning.png" '
            'alt="Progressive verification compared on fresh tasks with unchanged models"></a>'
            "<figcaption>Fresh seeds 503/601, unchanged models 307/401. Progressive verification "
            "widens an unsafe shortlist up to eleven branches, not a fixed-three budget. "
            '<a href="progressive-planning.pdf">PDF</a></figcaption></figure>'
        )
    (args.output / "index.html").write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RecoverLab damage-branch evaluation</title><style>
body{{margin:0;background:#fff;color:#222;font:16px/1.5 system-ui,sans-serif}}
main{{max-width:1150px;margin:auto;padding:24px 16px}}h1{{font-size:26px}}h2{{font-size:20px}}
figure{{margin:24px 0;border-top:1px solid #ddd;padding-top:16px}}
img{{display:block;width:100%;height:auto}}
a{{color:#167678}}figcaption{{font-size:14px;overflow-wrap:anywhere}}
</style></head><body><main><h1>RecoverLab damage-branch evaluation</h1>
<h2>Predictions around an unobserved intervention</h2><figure><a href="damage-branches.gif">
<img src="damage-branches.gif" width="1000" height="940"
alt="Actual geometry and separate one-action forecasts, load and attachment probabilities"></a>
<figcaption>The first held-out teacher episode with a scheduled cut and at least eight actions,
regardless of outcome. Each forecast sees only the preceding observation and action.
The mesh is actual simulation data, not a predicted mesh. Playback: 250 ms per recorded state;
timestamps are simulation time.</figcaption></figure>
<h2>Frozen comparisons</h2>{plots}<p>Two training seeds, 24 held-out tasks, all seven planners.
Task-averaged prediction errors. The physics-eleven baseline has a larger budget;
the always-three verifier is the matched ablation. Reduced physics branches are not
automatically a latency improvement.</p>
<p>Oracle attachment observations, synthetic materials, zero gravity, no contact jamming
or actual regrasp. Immediate simulated stops do not establish physical braking safety.
Physical trials: zero. Research novelty is not established.</p>
<p><a href="manifest.json">Provenance</a> |
<a href="animation-source.json">Recorded animation source and selection</a></p>
</main></body></html>""")
    (args.output / "SHA256SUMS").write_text(
        "\n".join(
            f"{binary_digest(p)}  {p.name}" for p in sorted(args.output.iterdir()) if p.is_file()
        )
        + "\n"
    )
    print(args.output / "index.html")


if __name__ == "__main__":
    main()
