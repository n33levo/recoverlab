"""Capture labeled scientific visuals from frozen records and published cutting data."""

import html
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from PIL import Image, ImageChops

from .disect import LICENSE, PROFILES, SOURCE, fetch_reference, load_forces, load_motion
from .experiment import write_json
from .replay import render, replay_observations, surface
from .simulator import ROOT, binary_digest

LABELS = {
    "force_threshold": "Force threshold",
    "simulator": "Simulator planning",
    "learned": "Model planning",
    "retrieval": "Ordinary retrieval",
    "compatible_retrieval": "Connectivity-filtered retrieval",
}
COLORS = {
    "success": "#138d90",
    "force_violation": "#b93e50",
    "stopped": "#e4af30",
    "timeout": "#777777",
}


def save_figure(figure, destination):
    figure.savefig(destination, dpi=180, facecolor="white")
    figure.savefig(destination.with_suffix(".pdf"), facecolor="white")
    plt.close(figure)


def save_animation(figure, draw, count, destination):
    frames = []
    for index in range(count):
        draw(index)
        figure.canvas.draw()
        frames.append(
            Image.fromarray(np.asarray(figure.canvas.buffer_rgba()).copy()).convert("RGB")
        )
    frames[0].save(destination.with_name(destination.stem + "-initial.png"))
    frames[-1].save(destination.with_name(destination.stem + "-final.png"))
    frames[0].save(
        destination,
        save_all=True,
        append_images=frames[1:],
        duration=[250] * (count - 1) + [1250],
        loop=0,
        disposal=2,
        optimize=False,
    )
    plt.close(figure)
    with Image.open(destination) as animation:
        if animation.n_frames != count:
            raise AssertionError("GIF lost recorded frames")
        animation.seek(0)
        first = animation.convert("RGB")
        animation.seek(count - 1)
        if not ImageChops.difference(first, animation.convert("RGB")).getbbox():
            raise AssertionError("GIF first and last frames are identical")
    return count


def episode_animation(observations, episode, seed, destination):
    figure, (scene, load) = plt.subplots(
        2,
        1,
        figsize=(9, 7.6),
        dpi=100,
        gridspec_kw={"height_ratios": [1.65, 1]},
        layout="constrained",
    )
    times = np.array([row["simulation_time"] for row in observations])
    forces = np.array([row["force"] for row in observations])
    limit = episode["scenario"]["force_limit"]
    all_points = np.concatenate([surface(row["geometry"])[0] for row in observations])
    xlim = (min(-1.3, all_points[:, 0].min() - 0.1), max(1.3, all_points[:, 0].max() + 0.1))
    ylim = (min(-0.25, all_points[:, 1].min() - 0.1), max(0.85, all_points[:, 1].max() + 0.1))

    def draw(index):
        observation = observations[index]
        scene.clear()
        load.clear()
        points, triangles = surface(observation["geometry"])
        scene.add_collection(
            PolyCollection(
                points[triangles, :2],
                facecolor="#138d90",
                edgecolor="#155d62",
                linewidth=0.2,
                alpha=0.45,
            )
        )
        angle = observation["angle"]
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        corners = (
            np.array([[-0.2, -0.12], [0.2, -0.12], [0.2, 0.12], [-0.2, 0.12]]) @ rotation.T
            + observation["position"][:2]
        )
        scene.add_collection(PolyCollection([corners], facecolor="#e4af30", edgecolor="#444444"))
        grip = observation["gripper_position"]
        scene.scatter(
            *grip[:2], marker="D", s=35, color="#383838", zorder=5, label="Gripper target"
        )
        scene.axhline(0.32, color="#999999", linestyle=":", linewidth=1, label="Extraction height")
        scene.set(
            xlim=xlim, ylim=ylim, aspect="equal", xlabel="x position (m)", ylabel="y position (m)"
        )
        action = (
            "Initial state"
            if index == 0
            else episode["history"][index - 1]["action"].replace("_", " ")
        )
        connections = ["attached" if value else "detached" for value in observation["connected"]]
        state = observation["outcome"].replace("_", " ")
        scene.set_title(
            f"Action {index}: {action} | t = {times[index]:.3f} s | {state}\n"
            f"Left: {connections[0]}    Right: {connections[1]}",
            fontsize=12,
        )
        scene.legend(loc="upper right", fontsize=9)
        scene.grid(alpha=0.15)
        load.plot(
            times[: index + 1],
            forces[: index + 1],
            "o-",
            color="#b93e50",
            markersize=3,
            label="Sampled attachment load",
        )
        load.plot(
            times[: index + 1],
            [o["max_force"] for o in observations[: index + 1]],
            color="#9b761f",
            linestyle=":",
            label="Peak sampled load so far",
        )
        load.axhline(
            limit, color="#555555", linestyle="--", label=f"Configured limit: {limit:.2f} N"
        )
        load.set(
            xlim=(0, max(times[-1], 0.1)),
            ylim=(0, max(limit, forces.max()) * 1.2),
            xlabel="Simulation time (s)",
            ylabel="Load estimate (N)",
        )
        load.legend(loc="upper left", fontsize=9)
        load.grid(alpha=0.15)
        figure.suptitle(
            f"RecoverLab | {LABELS[episode['controller']]}\n"
            f"Seed {seed} / {episode['scenario_id']} / budget {episode['budget']} / "
            f"{episode['outcome'].replace('_', ' ')}",
            fontsize=14,
        )
        figure.supxlabel(
            "Rapier record | x-y projection | sampled action boundaries | playback: 250 ms/frame",
            fontsize=9,
        )

    return save_animation(figure, draw, len(observations), destination)


def benchmark_figures(suite, output):
    summary = json.loads((suite / "summary.json").read_text())
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained", sharey=True)
    names = list(LABELS)
    for axis, budget in zip(axes, ("1", "3"), strict=True):
        left = np.zeros(len(names))
        for outcome, color in COLORS.items():
            counts = np.array([summary["controllers"][budget][name][outcome] for name in names])
            axis.barh(
                range(len(names)), counts, left=left, color=color, label=outcome.replace("_", " ")
            )
            for i, value in enumerate(counts):
                if value:
                    axis.text(
                        left[i] + value / 2,
                        i,
                        str(value),
                        ha="center",
                        va="center",
                        fontsize=10,
                        color="white" if outcome != "stopped" else "#222222",
                    )
            left += counts
        axis.set(
            xlim=(0, 36),
            xlabel="Episodes (36 per controller)",
            title=f"Maximum rollouts per decision: {budget}",
            yticks=range(len(names)),
            yticklabels=list(LABELS.values()),
        )
    axes[0].invert_yaxis()
    handles, labels = axes[1].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    figure.suptitle("RecoverLab outcomes | three seeds, 36 distinct test scenarios", fontsize=14)
    save_figure(figure, output / "controller-outcomes.png")

    figure, axis = plt.subplots(figsize=(9, 4.8), layout="constrained")
    y = np.arange(len(names))
    for offset, budget, color in [(-0.17, "1", "#138d90"), (0.17, "3", "#a85670")]:
        values = [summary["controllers"][budget][name]["mean_episode_ms"] for name in names]
        axis.barh(y + offset, values, height=0.3, color=color, label=f"Budget {budget}")
    axis.set(
        yticks=y,
        yticklabels=list(LABELS.values()),
        xlabel="Mean episode wall time (ms)",
        title="Planning + executed simulation | 36 episodes per row and budget",
    )
    axis.invert_yaxis()
    axis.legend()
    figure.supxlabel(
        "Outcomes and episode lengths differ; these timings are not equal-total-work comparisons.",
        fontsize=9,
    )
    save_figure(figure, output / "episode-latency.png")

    stress = json.loads((suite / "stress/summary.json").read_text())
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for axis, field, label, scale in [
        (axes[0], "load_error_n_vs_divisor4", "Load difference from 1/480 s result (N)", 1),
        (
            axes[1],
            "position_error_m_vs_divisor4",
            "Position difference from 1/480 s result (mm)",
            1000,
        ),
    ]:
        for length, color in [(0.6, "#138d90"), (0.9, "#a85670")]:
            rows = [r for r in stress["discretization"] if r["length"] == length]
            axis.plot(
                [0, 1, 2],
                [r[field] * scale for r in rows],
                "o-",
                color=color,
                label=f"Retainer length {length} m",
            )
        axis.set(
            xticks=[0, 1, 2],
            xticklabels=["1/120", "1/240", "1/480"],
            xlabel="Simulation timestep (s)",
            ylabel=label,
        )
        axis.grid(alpha=0.15)
        axis.legend(fontsize=9)
    figure.suptitle(
        "Numerical sensitivity | equal commanded duration, two intact loading cases", fontsize=13
    )
    save_figure(figure, output / "timestep-sensitivity.png")

    full = json.loads((suite / "gather-full.json").read_text())
    projected = json.loads((suite / "gather-training.json").read_text())
    protocol = json.loads((suite / "protocol-benchmark.json").read_text())
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    for offset, client, color in [(-0.16, "previous", "#777777"), (0.16, "current", "#138d90")]:
        axes[0].bar(
            np.arange(2) + offset,
            [protocol["metrics"][k][client]["median_ms"] for k in ("compact", "geometry")],
            width=0.3,
            color=color,
            label=client.capitalize(),
        )
    axes[0].set(
        xticks=[0, 1],
        xticklabels=["Compact observation", "Geometry observation"],
        ylabel="Median request time (ms)",
        title="Same worker, two Python clients",
    )
    for offset, name, color in [
        (-0.16, "patched_gather", "#138d90"),
        (0.16, "row_slice_reference", "#a85670"),
    ]:
        axes[1].bar(
            np.arange(2) + offset,
            [r["metrics"][name]["median_read_and_format_ms"] for r in (full, projected)],
            width=0.3,
            color=color,
            label="Patched gather" if name == "patched_gather" else "Row-slice reference",
        )
    axes[1].set(
        xticks=[0, 1],
        xticklabels=["Full records", "Features + targets"],
        ylabel="Median read + format time (ms)",
        title="128 rows per batch",
    )
    for axis in axes:
        axis.legend(fontsize=9)
        axis.grid(axis="y", alpha=0.15)
    figure.suptitle("Isolated measurements | 40 samples, two warmup rounds excluded", fontsize=14)
    figure.supxlabel(
        "Stage timings only. Raw row slicing is faster when formatting is excluded.", fontsize=9
    )
    save_figure(figure, output / "stage-performance.png")


def external_figures(directory, output):
    profiles = []
    for name, shape, material, velocity in PROFILES:
        times, forces = load_forces(directory / f"{name}_resultant_force_xyz.csv")
        profiles.append(
            {
                "name": name,
                "shape": shape,
                "material": material,
                "velocity": velocity,
                "times": times,
                "force": np.linalg.norm(forces, axis=1),
            }
        )
    figure, axes = plt.subplots(2, 1, figsize=(9, 7), layout="constrained")
    for row in profiles:
        if row["shape"] != "cylinder":
            continue
        if row["material"] == "cucumber":
            axes[0].plot(row["times"], row["force"], linewidth=1.2, label=f"{row['velocity']} mm/s")
        if row["velocity"] == 50:
            axes[1].plot(
                row["times"], row["force"], linewidth=1.2, label=row["material"].capitalize()
            )
    for axis, title in zip(
        axes,
        [
            "Fixed cylinder and cucumber material | knife-speed sweep",
            "Fixed cylinder and 50 mm/s knife speed | material sweep",
        ],
        strict=True,
    ):
        axis.set(
            xlabel="Published simulation time (s)", ylabel="Resultant knife force (N)", title=title
        )
        axis.grid(alpha=0.15)
        axis.legend(fontsize=9)
    figure.suptitle("DiSECt reference | Ansys LS-DYNA cutting records", fontsize=14)
    figure.supxlabel(
        "Source: NVlabs/DiSECt, Heiden et al. (RSS 2021) | CC BY-NC 4.0 | simulated data",
        fontsize=9,
    )
    save_figure(figure, output / "disect-controlled-force-sweeps.png")
    times, positions, indices = load_motion(directory / "cylinder_node_xyz.npz")
    force_times, forces = load_forces(directory / "cylinder_fine_resultant_force_xyz.csv")
    if times[0] < force_times[0] or times[-1] > force_times[-1] + 1e-5:
        raise ValueError("Motion time lies outside the corresponding force recording")
    displacement = np.linalg.norm(positions - positions[0], axis=2) * 1000
    figure, (scene, load) = plt.subplots(
        2,
        1,
        figsize=(9, 7.6),
        dpi=100,
        layout="constrained",
        gridspec_kw={"height_ratios": [1.65, 1]},
    )
    points = scene.scatter(
        positions[0, :, 0] * 1000,
        positions[0, :, 1] * 1000,
        c=displacement[0],
        s=1.5,
        cmap="viridis",
        vmin=0,
        vmax=displacement.max(),
    )
    figure.colorbar(points, ax=scene, label="Displacement from initial position (mm)")
    scene.set(
        xlim=(-56, 56),
        ylim=(-5, 56),
        aspect="equal",
        xlabel="x position (mm)",
        ylabel="y position (mm)",
    )
    magnitude = np.linalg.norm(forces, axis=1)

    def draw(index):
        points.set_offsets(positions[index, :, :2] * 1000)
        points.set_array(displacement[index])
        scene.set_title(
            f"Published node state {index + 1}/{len(times)} | t = {times[index]:.3f} s\n"
            f"{len(indices):,} recorded nodes | x-y projection",
            fontsize=12,
        )
        load.clear()
        visible = force_times <= times[index]
        load.plot(force_times[visible], magnitude[visible], color="#b93e50", linewidth=1.1)
        load.set(
            xlim=(0, force_times[-1]),
            ylim=(0, magnitude.max() * 1.1),
            xlabel="Published simulation time (s)",
            ylabel="Resultant knife force (N)",
        )
        load.grid(alpha=0.15)
        figure.suptitle(
            "DiSECt | cylinder with cucumber properties | downward knife speed 50 mm/s", fontsize=13
        )
        figure.supxlabel(
            "Heiden et al., RSS 2021 | Ansys LS-DYNA | CC BY-NC 4.0\n"
            "Playback: 250 ms/frame; motion uses the recorded states",
            fontsize=8,
        )

    count = save_animation(figure, draw, len(times), output / "disect-cylinder-cutting.gif")
    report = {
        "profiles": [
            {k: v for k, v in row.items() if k not in ("times", "force")}
            | {"samples": len(row["times"]), "peak_resultant_force_n": float(row["force"].max())}
            for row in profiles
        ],
        "motion_frames": count,
        "recorded_nodes": len(indices),
        "motion_times_s": times.tolist(),
        "position_units_source": (
            "SI coordinates used unchanged by the published loader; display converted m to mm"
        ),
        "topology_labels": (
            "No inferred fracture connectivity labels are added to these node records"
        ),
    }
    write_json(output / "disect-summary.json", report)
    return report


def capture(suite, output):
    suite, output = Path(suite), Path(output)
    summary = json.loads((suite / "summary.json").read_text())
    if output.exists():
        raise FileExistsError("Use a fresh capture directory")
    output.mkdir(parents=True)
    sources = output / "sources"
    sources.mkdir()
    for path in (
        "summary.json",
        "config.json",
        "gather-full.json",
        "gather-training.json",
        "protocol-benchmark.json",
        "stress/summary.json",
    ):
        shutil.copy2(suite / path, sources / path.replace("/", "-"))
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    benchmark_figures(suite, output)
    reference = fetch_reference(output.parent / "data/disect")
    external = external_figures(output.parent / "data/disect", output)
    chosen = []
    for record in summary["runs"]:
        run = suite / f"seed-{record['seed']}"
        rows = json.loads((run / "episodes.json").read_text())
        chosen.extend((record["seed"], run, row) for row in rows)
    selections = []
    for outcome in ("success", "force_violation", "stopped", "timeout"):
        selections.append((outcome, next(row for row in chosen if row[2]["outcome"] == outcome)))
    recovery = next(
        row
        for row in chosen
        if row[2]["controller"] == "compatible_retrieval"
        and row[2]["budget"] == 3
        and row[2]["outcome"] == "success"
        and row[2]["scenario"].get("damage_step") is not None
        and any(sum(h["observation"]["connected"]) == 1 for h in row[2]["history"])
    )
    selections.insert(0, ("damage-recovery", recovery))
    recordings = []
    for label, (seed, run, episode) in selections:
        print(
            f"capture {label}: seed={seed} {episode['scenario_id']} {episode['controller']}",
            flush=True,
        )
        observations = replay_observations(run, episode)
        frame_count = episode_animation(observations, episode, seed, output / f"{label}.gif")
        destination = render(run, episode["scenario_id"], episode["controller"], episode["budget"])
        shutil.copy2(destination, output / f"{label}.html")
        manifest = json.loads((run / "manifest.json").read_text())
        write_json(
            output / f"{label}-data.json",
            {"source": manifest, "episode": episode, "observations": observations},
        )
        recordings.append(
            {
                "label": label,
                "seed": seed,
                "scenario_id": episode["scenario_id"],
                "controller": episode["controller"],
                "budget": episode["budget"],
                "outcome": episode["outcome"],
                "frames": frame_count,
                "simulation_times_s": [o["simulation_time"] for o in observations],
                "worker_sha256": manifest["worker_sha256"],
            }
        )
    manifest = {
        "suite": str(suite.resolve()),
        "suite_summary_sha256": binary_digest(suite / "summary.json"),
        "capture_source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "capture_source_dirty": bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)
        ),
        "evidence_domain": "simulation_only",
        "physical_trials": 0,
        "selection": (
            "First recorded instance of each outcome; first successful gated budget-3 "
            "scheduled-damage episode with a one-attachment state"
        ),
        "gif_playback": (
            "250 ms per recorded frame; final frame held 1250 ms; no state interpolation"
        ),
        "recordings": recordings,
        "external_dataset": reference,
        "external_summary": external,
    }
    write_json(output / "manifest.json", manifest)
    write_json(output / "benchmark-source.json", summary)
    build_gallery(output, recordings)
    receipts = []
    for path in sorted(output.rglob("*")):
        if path.is_file():
            receipts.append(f"{binary_digest(path)}  {path.relative_to(output)}")
    (output / "SHA256SUMS").write_text("\n".join(receipts) + "\n")
    return output / "index.html"


def build_gallery(output, recordings):
    figures = [
        (
            "controller-outcomes",
            "All controller outcomes",
            "360 episodes on 36 distinct scenarios. Stops and timeouts count as failures.",
        ),
        (
            "episode-latency",
            "Episode wall time",
            "Planning and execution together. Different outcomes and durations "
            "mean unequal total work.",
        ),
        (
            "timestep-sensitivity",
            "Timestep sensitivity",
            "Default load estimates differ by 11-16% from the finest result in two cases.",
        ),
        (
            "stage-performance",
            "Measured stage performance",
            "40 timings per comparison. No whole-episode speedup is inferred.",
        ),
        (
            "disect-controlled-force-sweeps",
            "Published cutting reference",
            "Fixed geometry with separate speed and material sweeps. These are knife forces.",
        ),
    ]
    episodes = "".join(
        "<figure><h3>"
        f"{html.escape(row['label'].replace('-', ' ').replace('_', ' ').capitalize())}</h3>"
        f'<a href="{row["label"]}.gif"><img src="{row["label"]}.gif" width="900" height="760" '
        f'alt="Recorded {html.escape(row["label"])} simulation with geometry and load trace"></a>'
        f"<figcaption>Seed {row['seed']}, {row['scenario_id']}; {LABELS[row['controller']]}; "
        f"budget {row['budget']}; {row['outcome'].replace('_', ' ')}. "
        f'<a href="{row["label"]}.html">Interactive replay</a> &middot; '
        f'<a href="{row["label"]}-data.json">Raw recording</a></figcaption></figure>'
        for row in recordings
    )
    plots = "".join(
        f'<figure><h3>{title}</h3><a href="{name}.png">'
        f'<img loading="lazy" src="{name}.png" alt="{title}"></a>'
        f'<figcaption>{caption} <a href="{name}.pdf">PDF</a></figcaption></figure>'
        for name, title, caption in figures
    )
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RecoverLab recordings</title><style>
*{{box-sizing:border-box}}
body{{margin:0;background:#fff;color:#222;font:16px/1.5 system-ui,sans-serif}}
main{{max-width:1140px;margin:auto;padding:28px 20px}}
h1{{font-size:26px;margin:0}}h2{{font-size:20px;margin:30px 0 12px}}
h3{{font-size:16px;margin:0 0 10px}}p{{max-width:850px}}a{{color:#167678}}
.grid{{display:grid;grid-template-columns:minmax(0,1fr);gap:28px}}
figure{{margin:0;min-width:0;padding:16px 0;border-top:1px solid #ddd}}
img{{display:block;width:100%;height:auto}}
figcaption{{font-size:14px;margin-top:10px;overflow-wrap:anywhere}}
footer{{border-top:1px solid #ddd;margin-top:28px;padding-top:16px;font-size:14px}}
@media(max-width:720px){{.grid{{grid-template-columns:1fr}}main{{padding:20px 12px}}}}
</style></head><body><main><h1>RecoverLab recordings</h1>
<p>Damage recovery in a tearable solid fixture. Frozen Rapier episodes and an independently
published cutting reference, with their source records.</p>
<p>All recordings shown here are simulated. GIFs show recorded states at 250 ms per frame;
on-image timestamps show simulation time.</p>
<h2>Recorded recoveries and failures</h2><div class="grid">{episodes}</div>
<h2>Published cutting trajectory</h2>
<figure><h3>DiSECt cylinder with cucumber material properties</h3>
<a href="disect-cylinder-cutting.gif">
<img src="disect-cylinder-cutting.gif" width="900" height="760"
alt="Published LS-DYNA cylinder cutting node motion with synchronized knife force trace"
></a>
<figcaption>22 recorded states, 16,652 tracked nodes; downward knife speed 50 mm/s.
Color shows displacement, not inferred fragment identity.
Source: <a href="{SOURCE}">DiSECt, Heiden et al., RSS 2021</a>.
<a href="{LICENSE}">CC BY-NC 4.0</a>. Changes: x-y projection, displacement coloring,
and a corresponding force plot.</figcaption></figure>
<h2>Benchmark figures</h2><div class="grid">{plots}</div>
<footer><a href="manifest.json">Capture provenance</a> &middot;
<a href="benchmark-source.json">Full benchmark summary</a> &middot;
<a href="SHA256SUMS">Artifact checksums</a>
<p>Simulation findings do not establish physical force calibration or robot safety.
Knife-force reference data and attachment-load estimates represent different measurements.</p>
</footer>
</main></body></html>"""
    (output / "index.html").write_text(page)
