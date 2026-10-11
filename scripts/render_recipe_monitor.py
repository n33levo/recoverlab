"""Visualize actual cutting logs and their causal recipe-inspection decisions."""

import argparse
import gzip
import html
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from recoverlab.capture import save_animation, save_figure
from recoverlab.experiment import write_json
from recoverlab.recipe_monitor import METHODS
from recoverlab.simulator import ROOT, binary_digest

NAMES = {
    "travel_memory": "Travel-aligned memory",
    "time_memory": "Time-aligned memory",
    "high_force": "High-force alarm",
}
COLORS = ["#128a83", "#a44568", "#68707a"]


def outcome(case):
    alarm = case["alarm_time_s"] is not None
    return (
        ("detected", "#128a83")
        if case["material_mismatch"] and alarm
        else ("missed", "#bc4356")
        if case["material_mismatch"]
        else ("false alarm", "#c59920")
        if alarm
        else ("no alarm", "#e4e7e9")
    )


def figures(cases, summary, output):
    keys = list(dict.fromkeys((c["fold"], c["recording"]) for c in cases))
    figure, axis = plt.subplots(figsize=(12, 9), layout="constrained")
    lookup = {(c["fold"], c["recording"], c["method"]): c for c in cases}
    for row, key in enumerate(keys):
        for column, method in enumerate(METHODS):
            case = lookup[*key, method]
            label, color = outcome(case)
            axis.add_patch(plt.Rectangle((column - 0.48, row - 0.45), 0.96, 0.9, color=color))
            text = (
                f"{label}: {case['alarm_travel_mm']:.1f} mm"
                if case["alarm_travel_mm"] is not None
                else label
            )
            if case["unsupported_rows"]:
                text += f"\n{case['unsupported_rows']} unsupported updates"
            axis.text(column, row, text, ha="center", va="center", fontsize=9)
    labels = []
    for key in keys:
        case = lookup[*key, METHODS[0]]
        labels.append(f"{case['fold']} | {case['actual_material']}, {case['velocity_mm_s']} mm/s")
    axis.set(
        xlim=(-0.5, 2.5),
        ylim=(len(keys) - 0.5, -0.5),
        xticks=range(3),
        xticklabels=[NAMES[m] for m in METHODS],
        yticks=range(len(keys)),
        yticklabels=labels,
    )
    axis.xaxis.tick_top()
    figure.suptitle("Recipe inspection | all held-out outcomes retained", fontsize=14)
    figure.legend(
        handles=[
            Patch(color=c, label=n)
            for n, c in [
                ("Nominal: no alarm", "#e4e7e9"),
                ("Mismatch detected", "#128a83"),
                ("Mismatch missed", "#bc4356"),
                ("Nominal false alarm", "#c59920"),
            ]
        ],
        loc="outside lower center",
        ncol=2,
        frameon=False,
    )
    save_figure(figure, output / "recipe-outcomes.png")

    figure, axes = plt.subplots(1, 3, figsize=(12, 4.3), layout="constrained")
    for axis, field, label, maximum in [
        (axes[0], "detected_mismatches", "Detected mismatches (four unique records)", 4),
        (axes[1], "false_alarms", "False alarms (two nominal controls)", 2),
    ]:
        values = [summary["primary"][m][field] for m in METHODS]
        axis.barh(range(3), values, color=COLORS)
        axis.set(
            yticks=range(3),
            yticklabels=[NAMES[m] for m in METHODS] if axis == axes[0] else [],
            xlabel=label,
            xlim=(0, maximum + 0.7),
        )
        axis.invert_yaxis()
        for i, v in enumerate(values):
            axis.text(v + 0.08, i, str(v), va="center")
    values = [summary["all_folds"][m]["p95_update_ms"] for m in METHODS]
    axes[2].barh(range(3), values, color=COLORS)
    axes[2].set(
        yticks=range(3),
        yticklabels=[],
        xlabel="Measured P95 update time (ms)",
        xlim=(0, max(values) * 1.35),
    )
    axes[2].invert_yaxis()
    for i, v in enumerate(values):
        axes[2].text(v + max(values) * 0.02, i, f"{v:.3g}", va="center", fontsize=9)
    figure.suptitle(
        "Primary same-speed comparison | not twelve independent mismatch trials", fontsize=13
    )
    save_figure(figure, output / "recipe-comparison.png")


def animation(cases, rows, output):
    selected = [
        next(
            c
            for c in cases
            if c["primary"]
            and c["method"] == "travel_memory"
            and c["material_mismatch"] == mismatch
        )
        for mismatch in (False, True)
    ]
    recordings = [
        [
            r
            for r in rows
            if r["fold"] == c["fold"]
            and r["recording"] == c["recording"]
            and r["method"] == "travel_memory"
        ]
        for c in selected
    ]
    count = min(20, *[len(r) for r in recordings])
    frame_indices = [np.linspace(0, len(r) - 1, count, dtype=int).tolist() for r in recordings]
    write_json(
        output / "animation-source.json",
        {
            "selection": (
                "First primary nominal and first primary mismatch, regardless of detected outcome"
            ),
            "cases": selected,
            "frame_indices": frame_indices,
            "diagnostics": recordings,
        },
    )
    figure, axes = plt.subplots(2, 2, figsize=(12, 7.7), dpi=100, layout="constrained")

    def draw(frame):
        for column, (case, data) in enumerate(zip(selected, recordings, strict=True)):
            current = frame_indices[column][frame]
            top, bottom = axes[:, column]
            top.clear()
            bottom.clear()
            visible = data[: current + 1]
            x = [r["travel_mm"] for r in visible]
            top.plot(
                x, [r["force_n"] for r in visible], color="#222222", label="Logged resultant force"
            )
            top.plot(
                x,
                [r["prediction_n"] if r["prediction_n"] is not None else np.nan for r in visible],
                "--",
                color="#128a83",
                label="Nominal force memory",
            )
            top.set(
                xlim=(0, 50),
                ylim=(0, max(max(r["force_n"], r["prediction_n"] or 0) for r in data) * 1.17 + 1),
                xlabel="Commanded knife travel (mm)",
                ylabel="Resultant force (N)",
            )
            current_row = data[current]
            top.set_title(
                f"Expected: {case['expected_material']} | "
                f"actual simulated properties: {case['actual_material']}\n"
                f"{case['shape']}, {case['velocity_mm_s']} mm/s | "
                f"logged t={current_row['time_s']:.3f} s",
                fontsize=11,
            )
            bottom.plot(
                x,
                [r["score_n"] if r["score_n"] is not None else np.nan for r in visible],
                color="#a44568",
                label="Trailing 2 mm residual",
            )
            bottom.axhline(
                current_row["threshold_n"],
                color="#68707a",
                linestyle="--",
                label="Held-out calibration threshold",
            )
            bottom.set(
                xlim=(0, 50),
                ylim=(0, max(current_row["threshold_n"], *[r["score_n"] or 0 for r in data]) * 1.2),
                xlabel="Commanded knife travel (mm)",
                ylabel="Mean absolute force residual (N)",
            )
            status = (
                "INSPECTION REQUESTED"
                if current_row["inspection_requested"]
                else "No alarm yet"
                if current_row["status"] == "supported"
                else current_row["status"].capitalize()
            )
            bottom.set_title(
                status,
                color="#bc4356" if current_row["inspection_requested"] else "#222222",
                fontsize=11,
            )
            if case["alarm_travel_mm"] is not None and current_row["inspection_requested"]:
                for axis in (top, bottom):
                    axis.axvline(case["alarm_travel_mm"], color="#c59920", linestyle=":")
            for axis in (top, bottom):
                axis.legend(fontsize=8, loc="upper left")
                axis.grid(alpha=0.15)
        figure.suptitle(
            "Cutting recipe verification | actual published LS-DYNA force data", fontsize=13
        )
        figure.supxlabel(
            "Logged trace replay, not robot control | DiSECt / NVIDIA, "
            "CC BY-NC 4.0 | 250 ms per displayed state",
            fontsize=9,
        )

    return save_animation(figure, draw, count, output / "recipe-monitor.gif")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Visual outputs are immutable")
    for name, digest in json.loads((args.run / "checksums.json").read_text()).items():
        assert binary_digest(args.run / name) == digest, name
    cases = json.loads((args.run / "cases.json").read_text())
    summary = json.loads((args.run / "summary.json").read_text())
    with gzip.open(args.run / "diagnostics.json.gz", "rt") as stream:
        rows = json.load(stream)
    args.output.mkdir(parents=True)
    figures(cases, summary, args.output)
    frames = animation(cases, rows, args.output)
    write_json(
        args.output / "manifest.json",
        {
            "source_manifest": json.loads((args.run / "manifest.json").read_text()),
            "animations": {"recipe-monitor": frames},
            "render_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "render_dirty": bool(
                subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)
            ),
            "physical_trials": 0,
        },
    )
    figures_html = "".join(
        f'<figure><a href="{name}.png"><img src="{name}.png" alt="{html.escape(label)}"></a>'
        f'<figcaption>{html.escape(label)} | <a href="{name}.pdf">PDF</a></figcaption></figure>'
        for name, label in [
            (
                "recipe-outcomes",
                "All six recording-held-out folds, including misses, false alarms "
                "and unsupported updates",
            ),
            (
                "recipe-comparison",
                "Primary 50 mm/s comparison: four distinct mismatch cuts and two nominal controls",
            ),
        ]
    )
    (args.output / "index.html").write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RecoverLab recipe verification</title><style>
body{{margin:0;background:#fff;color:#222;font:16px/1.5 system-ui,sans-serif}}
main{{max-width:1150px;margin:auto;padding:24px 16px}}h1{{font-size:26px}}h2{{font-size:20px}}
figure{{margin:24px 0;border-top:1px solid #ddd;padding-top:16px}}
img{{display:block;width:100%;height:auto}}a{{color:#167678}}
figcaption{{font-size:14px;overflow-wrap:anywhere}}
</style></head><body><main><h1>Cutting recipe verification</h1>
<p>Inspect whether the observed material response still matches a nominal cutting recipe.</p>
<figure><a href="recipe-monitor.gif"><img src="recipe-monitor.gif" width="1200" height="770"
alt="Causal force-memory monitor replaying a nominal and mismatched simulated cut"></a>
<figcaption>First primary nominal and first mismatch recording, irrespective of outcome.
Material labels are evaluation metadata, not detector inputs. The replay uses actual recorded
samples; no robot motion or successful intervention is claimed. Playback: 250 ms per displayed
state; timestamps are logged simulation time.</figcaption></figure>
<h2>Whole-recording comparisons</h2>{figures_html}
<p>Four unique mismatched-material cuts are reused across folds, not twelve independent trials.
Calibration uses nominal cuts only. No alarm does not establish material validity,
particularly during unsupported intervals.</p>
<p>DiSECt / Eric Heiden and collaborators, NVIDIA / RSS 2021. Published LS-DYNA simulation,
CC BY-NC 4.0. Wrong-recipe assignments are constructed diagnostic scenarios, not historical
incidents. Physical trials: zero; no counterfactual stopping or damage-prevention result.</p>
<p><a href="manifest.json">Source and render provenance</a> |
<a href="animation-source.json">Replay source and selection</a></p>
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
