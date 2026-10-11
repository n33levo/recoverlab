"""Render actual held-out outcomes and unreanchored forecasts from retained evidence."""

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
from render_damage_results import planning_figure

from recoverlab.capture import save_animation, save_figure
from recoverlab.damage_model import Mode
from recoverlab.experiment import write_json
from recoverlab.replay import surface
from recoverlab.simulator import ROOT, Simulator, binary_digest, worker_for_run

NAMES = {
    "delta_model": "Delta",
    "command_following": "Command following",
    "residual_model": "Incremental residual",
    "damage_branches": "Old damage branches",
    "anchored_branches": "Anchored branches",
    "physics_eleven": "Independent full search",
    "shared_physics_eleven": "Exact shared full search",
    "progressive_verification": "Old progressive",
    "anchored_progressive": "Anchored progressive",
    "guarded_old_shared": "Guarded old model + shared",
    "guarded_anchored_shared": "Guarded anchored + shared",
}
COLORS = ["#68707a", "#c59920", "#a44568", "#3386b1", "#128a83"]


def load(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def figures(summary, episodes, output):
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.8), layout="constrained")
    for axis, metric, label in zip(
        axes,
        ("position_error_mm", "force_error_n", "attachment_brier"),
        ("Payload position error (mm)", "Attachment-load error (N)", "Attachment Brier score"),
        strict=True,
    ):
        for (name, values), color in zip(summary["prediction"].items(), COLORS, strict=True):
            horizons = [int(h) for h in values]
            axis.plot(
                horizons,
                [values[str(h)]["common"]["metrics"].get(metric, np.nan) for h in horizons],
                "o-",
                color=color,
                label=NAMES[name],
                markersize=4,
            )
        axis.set(xticks=[1, 2, 4, 8], xlabel="Recursive forecast actions", ylabel=label)
        axis.grid(alpha=0.15)
    figure.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False
    )
    figure.suptitle(
        "Held-out prediction drift | same eight-action starts | task-averaged errors", fontsize=13
    )
    save_figure(figure, output / "anchored-drift.png")

    controllers = summary["controllers"]
    names = list(controllers)
    figure, axes = plt.subplots(1, 3, figsize=(15, 5.2), layout="constrained")
    left = np.zeros(len(names))
    for outcome, color in [
        ("success", "#128a83"),
        ("force_violation", "#bc4356"),
        ("stopped", "#c59920"),
        ("timeout", "#68707a"),
    ]:
        counts = np.array([controllers[n][outcome] for n in names])
        axes[0].barh(
            range(len(names)), counts, left=left, color=color, label=outcome.replace("_", " ")
        )
        for i, count in enumerate(counts):
            if count:
                axes[0].text(
                    left[i] + count / 2, i, str(count), ha="center", va="center", fontsize=9
                )
        left += counts
    axes[0].set(
        yticks=range(len(names)),
        yticklabels=[NAMES[n] for n in names],
        xlabel="Held-out tasks (48 each)",
    )
    axes[0].invert_yaxis()
    for axis, metric, label in [
        (axes[1], "planning_physics_steps", "Unique speculative solver ticks"),
        (axes[2], "p95_decision_ms", "95th-percentile decision latency (ms)"),
    ]:
        values = [controllers[n][metric] for n in names]
        axis.barh(range(len(names)), values, color="#68707a")
        for i, value in enumerate(values):
            axis.text(value + max(values) * 0.015, i, f"{value:,.0f}", va="center", fontsize=9)
        axis.set(
            yticks=range(len(names)), yticklabels=[], xlabel=label, xlim=(0, max(values) * 1.23)
        )
        axis.invert_yaxis()
    figure.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False
    )
    figure.suptitle(
        "Closed-loop simulation | all outcomes retained | unchanged costs and force limits",
        fontsize=13,
    )
    save_figure(figure, output / "anchored-planning.png")

    paired = {}
    for e in episodes:
        if e["planner"] in ("physics_eleven", "shared_physics_eleven"):
            paired.setdefault((e["seed"], e["scenario_id"]), {})[e["planner"]] = float(
                np.mean([h["decision"]["planning_ms"] for h in e["history"]])
            )
    x = [p["physics_eleven"] for p in paired.values()]
    y = [p["shared_physics_eleven"] for p in paired.values()]
    maximum = max(*x, *y) * 1.1
    figure, axis = plt.subplots(figsize=(6.5, 5.4), layout="constrained")
    axis.scatter(x, y, color="#128a83", s=25, label="One point per held-out task")
    axis.plot([0, maximum], [0, maximum], "--", color="#68707a", label="Equal measured latency")
    axis.set(
        xlim=(0, maximum),
        ylim=(0, maximum),
        xlabel="Independent full search: task mean (ms)",
        ylabel="Shared full search: task mean (ms)",
        title="Paired latency | identical candidate coverage and paths",
    )
    axis.legend(fontsize=9)
    axis.grid(alpha=0.15)
    save_figure(figure, output / "exact-search-latency.png")


def animation(run, parent, output, manifest, episodes):
    episode = next(
        e
        for e in episodes
        if e["planner"] == "physics_eleven"
        and e["scenario"]["damage_step"] is not None
        and len(e["history"]) >= 8
    )
    old = joblib.load(parent / f"seed-{episode['model_seed']}/damage_branches.joblib")
    new = joblib.load(run / f"seed-{episode['model_seed']}/anchored_branches.joblib")
    forecasts = []
    for model in (old, new):
        belief = [Mode(1, episode["history"][0]["before"])]
        states = [model.merge_modes(belief)]
        for entry in episode["history"]:
            belief = model.advance_many([belief], [entry["action"]])[0]
            states.append(model.merge_modes(belief))
        forecasts.append(states)
    observations = []
    with Simulator(worker_for_run(manifest)) as sim:
        sim.reset(episode["scenario"])
        observations.append(sim.call("observe", geometry=True)["observation"])
        for entry in episode["history"]:
            actual = sim.step(entry["action"], geometry=True)["observation"]
            assert {k: v for k, v in actual.items() if k != "geometry"} == entry["after"]
            observations.append(actual)
    write_json(
        output / "animation-source.json",
        {
            "selection": (
                "First full-search episode with a hidden cut and at least eight actions, "
                "irrespective of outcome"
            ),
            "episode": episode,
            "forecasts": forecasts,
        },
    )
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(10, 7.5),
        dpi=100,
        layout="constrained",
        gridspec_kw={"height_ratios": [2, 1]},
    )
    times = [o["simulation_time"] for o in observations]
    points = np.concatenate([surface(o["geometry"])[0] for o in observations])
    xlim = (min(-1.2, points[:, 0].min() - 0.1), max(1.2, points[:, 0].max() + 0.1))
    ylim = (min(-0.25, points[:, 1].min() - 0.1), max(0.8, points[:, 1].max() + 0.1))
    limit = episode["scenario"]["force_limit"]

    def draw(index):
        scene, load_axis = axes
        for axis in axes:
            axis.clear()
        actual = observations[index]
        vertices, triangles = surface(actual["geometry"])
        scene.add_collection(
            PolyCollection(
                vertices[triangles, :2],
                facecolor="#128a83",
                edgecolor="#155d62",
                alpha=0.3,
                linewidth=0.2,
            )
        )
        for state, color, label, style in [
            (actual, "#222222", "Actual payload", "-"),
            (forecasts[0][index], "#3386b1", "Old recursive forecast", "--"),
            (forecasts[1][index], "#a44568", "Anchored recursive forecast", ":"),
        ]:
            a = state["angle"]
            rotation = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            corners = (
                np.array([[-0.2, -0.12], [0.2, -0.12], [0.2, 0.12], [-0.2, 0.12], [-0.2, -0.12]])
                @ rotation.T
                + state["position"][:2]
            )
            scene.plot(*corners.T, color=color, linestyle=style, linewidth=1.8, label=label)
        scene.set(xlim=xlim, ylim=ylim, aspect="equal", xlabel="x (m)", ylabel="y (m)")
        action = episode["history"][index - 1]["action"] if index else "initial"
        scene.set_title(
            f"Action {index}: {action} | actual t={times[index]:.3f} s | {actual['outcome']}\n"
            f"Actual attachments: {actual['connected']} | torn cells: {actual['torn_cells']}",
            fontsize=11,
        )
        scene.legend(loc="upper left", fontsize=8)
        scene.grid(alpha=0.15)
        for states, color, label, style in [
            (observations, "#222222", "Actual sampled load", "-"),
            (forecasts[0], "#3386b1", "Old forecast", "--"),
            (forecasts[1], "#a44568", "Anchored forecast", ":"),
        ]:
            load_axis.plot(
                times[: index + 1],
                [s["force"] for s in states[: index + 1]],
                linestyle=style,
                color=color,
                label=label,
            )
        load_axis.axhline(
            limit, color="#68707a", linestyle="--", label=f"Configured limit: {limit:.2f} N"
        )
        cut = episode["scenario"]["damage_step"]
        if cut < len(times):
            load_axis.axvline(
                times[cut], color="#c59920", linestyle=":", label="Hidden blade event"
            )
        load_axis.set(
            xlim=(0, times[-1] * 1.03),
            ylim=(
                0,
                max(limit, *[s["force"] for states in [observations, *forecasts] for s in states])
                * 1.15,
            ),
            xlabel="Actual trajectory time (s)",
            ylabel="Load estimate (N)",
        )
        load_axis.legend(fontsize=8, ncol=2)
        load_axis.grid(alpha=0.15)
        figure.suptitle(
            f"Held-out seed {episode['seed']} / {episode['scenario_id']} | "
            "open-loop multi-step forecasts\nBoth models receive only the initial state "
            "and action sequence, not future blade timing",
            fontsize=12,
        )
        figure.supxlabel(
            "Teal mesh: recorded Rapier geometry, not a predicted mesh | playback: 250 ms/state",
            fontsize=9,
        )

    return save_animation(figure, draw, len(observations), output / "anchored-rollout.gif")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--parent", type=Path, default=Path("runs/damage-02"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--guarded", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Visual evidence is immutable")
    for name, digest in json.loads((args.run / "checksums.json").read_text()).items():
        assert binary_digest(args.run / name) == digest, name
    manifest = json.loads((args.run / "manifest.json").read_text())
    summary = json.loads((args.run / "summary.json").read_text())
    episodes = load(args.run / "episodes.json.gz")
    args.output.mkdir(parents=True)
    figures(summary, episodes, args.output)
    guarded_manifest = None
    if args.guarded:
        for name, digest in json.loads((args.guarded / "checksums.json").read_text()).items():
            assert binary_digest(args.guarded / name) == digest, name
        planning_figure(
            json.loads((args.guarded / "summary.json").read_text()),
            args.output / "guarded-planning.png",
            names=NAMES,
        )
        guarded_manifest = json.loads((args.guarded / "manifest.json").read_text())
    frames = animation(args.run, args.parent, args.output, manifest, episodes)
    write_json(
        args.output / "manifest.json",
        {
            "source_manifest": manifest,
            "animations": {"anchored-rollout": frames},
            "render_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "render_dirty": bool(
                subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)
            ),
            "physical_trials": 0,
            "guarded_source_manifest": guarded_manifest,
        },
    )
    guarded_plot = ""
    if args.guarded:
        guarded_plot = (
            '<h2>Independent guard evaluation</h2><figure><a href="guarded-planning.png">'
            '<img src="guarded-planning.png" alt="Exact first-action guard on 24 new '
            'configurations, compared with unchanged progressive and full shared search"></a>'
            "<figcaption>Fresh seeds 1103/1217; unchanged fitted models and thresholds. "
            "Every moving action in guarded planners receives an exact physics check. "
            "Worst case: one guard plus eleven fallback candidates, not a fixed-three budget. "
            '<a href="guarded-planning.pdf">PDF</a></figcaption></figure>'
        )
    plots = "".join(
        f'<figure><a href="{name}.png"><img src="{name}.png" '
        f'alt="{html.escape(label)}"></a><figcaption>{html.escape(label)} | '
        f'<a href="{name}.pdf">PDF</a></figcaption></figure>'
        for name, label in [
            (
                "anchored-drift",
                "Same forecast starts and unchanged errors; "
                "models trained on old training splits only",
            ),
            (
                "anchored-planning",
                "All 48 tasks per controller, including violations, stops, "
                "solver work and measured latency",
            ),
            (
                "exact-search-latency",
                "Paired task latency: full independent versus exact shared simulation, "
                "not a model speedup",
            ),
        ]
    )
    plots += guarded_plot
    (args.output / "index.html").write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RecoverLab anchored evaluation</title><style>
body{{margin:0;background:#fff;color:#222;font:16px/1.5 system-ui,sans-serif}}
main{{max-width:1150px;margin:auto;padding:24px 16px}}h1{{font-size:26px}}h2{{font-size:20px}}
figure{{margin:24px 0;border-top:1px solid #ddd;padding-top:16px}}
img{{display:block;width:100%;height:auto}}a{{color:#167678}}
figcaption{{font-size:14px;overflow-wrap:anywhere}}
</style></head><body><main><h1>RecoverLab anchored evaluation</h1>
<h2>Unreanchored forecasts after damage</h2><figure><a href="anchored-rollout.gif">
<img src="anchored-rollout.gif" width="1000" height="750"
alt="Actual simulation geometry compared with two recursive model forecasts and load histories">
</a><figcaption>First eligible held-out full-search episode, irrespective of outcome.
Forecasts never receive later observations or future cut timing. The mesh is actual simulation
data, not a predicted mesh. Playback: 250 ms per recorded state;
timestamps are actual simulation time.</figcaption></figure>
<h2>Frozen comparisons</h2>{plots}<p>48 distinct synthetic configurations, six controllers,
four fresh seeds. Full and shared search consider the same eleven candidates.
Reduced solver work is separate from learned prediction quality.
Correlated forecast windows are not independent trials.</p>
<p>Oracle connectivity, synthetic loads and materials, zero gravity, no contact jamming
or regrasping. No physical safety or research novelty claim. Physical trials: zero.</p>
<p><a href="manifest.json">Provenance</a> |
<a href="animation-source.json">Animation source and selection</a></p>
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
