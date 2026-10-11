"""Capture held-out operating points, ROC diagnostics and a physical trace replay."""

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
from sklearn.metrics import roc_curve

from recoverlab.capture import save_animation, save_figure
from recoverlab.experiment import write_json
from recoverlab.external_monitor import METHODS
from recoverlab.simulator import ROOT, binary_digest

NAMES = {
    "travel_memory": "Travel memory",
    "time_memory": "Time memory",
    "high_force": "High force",
    "isolation_forest": "Isolation Forest",
    "lof": "Local Outlier Factor",
    "one_class_svm": "One-Class SVM",
}
COLORS = ("#128a83", "#627a9d", "#717171", "#bf7837", "#b14869", "#748939")


def figures(cases, summary, output):
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.4), layout="constrained")
    for axis, dataset, label in zip(
        axes,
        ("knife", "disect"),
        ("Published physical cuts", "DiSECt simulation (small, reused)"),
        strict=True,
    ):
        for method, color in zip(METHODS, COLORS, strict=True):
            rows = [
                r
                for r in cases
                if r["dataset"] == dataset
                and r["method"] == method
                and r["normalized_score"] is not None
            ]
            fpr, tpr, _ = roc_curve(
                [r["mismatch"] for r in rows], [r["normalized_score"] for r in rows]
            )
            axis.plot(
                fpr,
                tpr,
                label=f"{NAMES[method]}: {summary[dataset]['methods'][method]['auroc']:.3f}",
                color=color,
                linewidth=1.8,
            )
        axis.axvline(0.05, color="#555", linestyle=":", label="5% retrospective FPR cap")
        axis.set(
            xlim=(0, 1),
            ylim=(0, 1.02),
            xlabel="False-positive rate (nominal queries)",
            ylabel="Sensitivity (mismatch queries)",
            title=label,
        )
        axis.legend(fontsize=8, loc="lower right")
        axis.grid(alpha=0.15)
    figure.suptitle(
        "Recipe discrepancy | test ROC is diagnostic, not a deployment threshold", fontsize=13
    )
    save_figure(figure, output / "external-roc.png")

    figure, axes = plt.subplots(1, 3, figsize=(12, 4.5), layout="constrained")
    report = summary["knife"]["methods"]
    for axis, key, denominator, title in [
        (axes[0], "detections", "mismatch_queries", "Prospective detection (%)"),
        (axes[1], "false_alarms", "normal_queries", "Prospective false alarms (%)"),
        (axes[2], "retrospective_tpr_at_fpr_cap", None, "Sensitivity at test FPR <= 5% (%)"),
    ]:
        values = [
            report[m][key] / report[m][denominator] * 100 if denominator else report[m][key] * 100
            for m in METHODS
        ]
        axis.barh(range(len(METHODS)), values, color=COLORS)
        axis.set(
            yticks=range(len(METHODS)),
            yticklabels=[NAMES[m] for m in METHODS] if axis == axes[0] else [],
            xlim=(0, 115),
            xlabel=title,
        )
        axis.invert_yaxis()
        for i, value in enumerate(values):
            axis.text(value + 1, i, f"{value:.1f}", va="center", fontsize=9)
    figure.suptitle(
        "Held-out knives | fixed nominal calibration vs retrospective matched-FPR diagnostic",
        fontsize=13,
    )
    figure.supxlabel(
        "Wrong-food queries are constructed; repeated queries are correlated. "
        "No intervention was tested.",
        fontsize=9,
    )
    save_figure(figure, output / "external-operating-points.png")

    figure, axis = plt.subplots(figsize=(10, 4.5), layout="constrained")
    for i, (method, color) in enumerate(zip(METHODS, COLORS, strict=True)):
        value = report[method]["auroc"]
        low, high = summary["knife"]["bootstrap"]["auroc_percentile_95"][method]
        axis.plot([low, high], [i, i], color=color, linewidth=3)
        axis.plot(value, i, "o", color=color)
        axis.text(high + 0.005, i, f"{value:.3f} [{low:.3f}, {high:.3f}]", va="center", fontsize=9)
    axis.set(
        yticks=range(len(METHODS)),
        yticklabels=[NAMES[m] for m in METHODS],
        xlim=(0.4, 1.15),
        xlabel="AUROC | 95% whole-knife percentile bootstrap interval",
    )
    axis.invert_yaxis()
    axis.set_title(
        "21 knife clusters | 1,000 paired resamples | not a leaderboard result", fontsize=13
    )
    axis.grid(axis="x", alpha=0.15)
    save_figure(figure, output / "external-intervals.png")


def animation(cases, run, output):
    selected = [
        next(
            c
            for c in cases
            if c["dataset"] == "knife"
            and c["method"] == "travel_memory"
            and c["expected_recipe"] == "Bread"
            and c["fold"] == "knife-0-Bread"
            and c["mismatch"] == mismatch
            and c["supported_windows"] >= 20
        )
        for mismatch in (False, True)
    ]
    traces = []
    for case in selected:
        with np.load(run / case["trace"], allow_pickle=False) as source:
            traces.append({k: source[k].copy() for k in source.files})
    count = 20
    indices = [np.linspace(0, len(t["time"]) - 1, count, dtype=int) for t in traces]
    write_json(
        output / "animation-source.json",
        {
            "selection": (
                "First nominal and mismatch Bread-recipe queries in fold 0 with "
                "20 supported replay states, independent of alarm outcome"
            ),
            "cases": selected,
            "indices": [i.tolist() for i in indices],
        },
    )
    figure, axes = plt.subplots(2, 2, figsize=(12, 7.7), dpi=100, layout="constrained")

    def draw(frame):
        for column, (case, data) in enumerate(zip(selected, traces, strict=True)):
            end = indices[column][frame] + 1
            top, bottom = axes[:, column]
            top.clear()
            bottom.clear()
            top.plot(
                data["travel"][:end],
                data["force"][:end],
                color="#222",
                label="Published scale signal",
            )
            top.plot(
                data["travel"][:end],
                data["predictions"][:end, 0],
                "--",
                color=COLORS[0],
                label="Training-only nominal memory",
            )
            low = min(0, data["force"].min(), data["predictions"][:, 0].min())
            high = max(data["force"].max(), data["predictions"][:, 0].max(), 1)
            top.set(
                xlim=(0, 50),
                ylim=(low - 0.05 * high, 1.2 * high),
                xlabel="Downward displacement from first sample (mm)",
                ylabel="Source scale units (not N)",
            )
            top.set_title(
                f"{case['group']} | expected Bread / recorded {case['actual_recipe']}\n"
                f"Time since first logged sample: {data['time'][end - 1]:.3f} s",
                fontsize=11,
            )
            top.legend(fontsize=8, loc="upper left")
            bottom.plot(
                data["travel"][:end],
                data["travel_memory"][:end],
                color=COLORS[0],
                label="Causal 2 mm residual",
            )
            bottom.axhline(
                case["threshold"],
                linestyle="--",
                color=COLORS[4],
                label="Nominal calibration threshold",
            )
            alarm = (
                case["alarm_time_s"] is not None and data["time"][end - 1] >= case["alarm_time_s"]
            )
            if alarm:
                bottom.axvline(case["alarm_travel_mm"], color=COLORS[4], linestyle=":")
            bottom.set(
                xlim=(0, 50),
                ylim=(0, max(data["travel_memory"].max(), case["threshold"], 1) * 1.2),
                xlabel="Downward displacement (mm)",
                ylabel="Residual (source scale units)",
            )
            bottom.set_title(
                "Inspection requested" if alarm else "No inspection request yet",
                fontsize=11,
                color=COLORS[4] if alarm else "#222",
            )
            bottom.legend(fontsize=8, loc="upper left")
            for axis in (top, bottom):
                axis.grid(alpha=0.15)
        figure.suptitle(
            "Physical recordings, offline replay | food labels are evaluation metadata only",
            fontsize=13,
        )
        figure.supxlabel(
            "Seattle Ultrasonics / Quantified Knife Project | "
            "no counterfactual robot action | playback 250 ms/frame",
            fontsize=9,
        )

    return save_animation(figure, draw, count, output / "external-replay.gif")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh capture directory")
    run_manifest = json.loads((args.run / "manifest.json").read_text())
    inventory = run_manifest["datasets"]["knife"]["inventory"]
    source_cuts = len(inventory)
    matched_cuts = sum(r["rejection"] is None for r in inventory)
    for name, digest in json.loads((args.run / "checksums.json").read_text()).items():
        assert binary_digest(args.run / name) == digest
    with gzip.open(args.run / "cases.json.gz", "rt") as stream:
        cases = json.load(stream)
    summary = json.loads((args.run / "summary.json").read_text())
    args.output.mkdir(parents=True)
    figures(cases, summary, args.output)
    count = animation(cases, args.run, args.output)
    write_json(
        args.output / "manifest.json",
        {
            "source_run": str(args.run),
            "source_commit": run_manifest["git_commit"],
            "render_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "render_dirty": bool(
                subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)
            ),
            "source_checksums": json.loads((args.run / "checksums.json").read_text()),
            "animations": {"external-replay": count},
            "own_physical_trials": 0,
        },
    )
    labels = {
        "external-roc": "Independent physical dataset and separate small simulation ROC comparison",
        "external-operating-points": (
            "Nominal-only calibrated alarms and retrospective matched-false-alarm sensitivity"
        ),
        "external-intervals": (
            "Whole-knife uncertainty intervals, not independent-window confidence"
        ),
    }
    figures_html = "".join(
        f'<figure><a href="{name}.png"><img src="{name}.png" '
        f'alt="{html.escape(label)}"></a><figcaption>{html.escape(label)} | '
        f'<a href="{name}.pdf">PDF</a></figcaption></figure>'
        for name, label in labels.items()
    )
    (
        args.output / "index.html"
    ).write_text(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RecoverLab external evaluation</title><style>
body{{margin:0;font:16px/1.5 system-ui;color:#222;background:white}}
main{{max-width:1150px;margin:auto;padding:24px 16px}}
h1{{font-size:25px}}h2{{font-size:20px}}
figure{{margin:24px 0;padding-top:16px;border-top:1px solid #ddd}}
img{{display:block;width:100%;height:auto}}
figcaption{{font-size:14px;overflow-wrap:anywhere}}a{{color:#167678}}
</style></head><body><main><h1>External cutting-recipe evaluation</h1>
<p>{source_cuts} published physical cuts across 21 knives; {matched_cuts} compatible traces
enter the matched-motion comparison. The source inventory retains exclusions.
A separate comparison uses 14 simulation recordings. Knife-level splits keep complete
tools out of training and calibration.</p>
<figure><a href="external-replay.gif"><img src="external-replay.gif"
alt="Offline replay of nominal and mismatched physical cutting recipe signals"></a>
<figcaption>First supported nominal and mismatch Bread-recipe cuts in fold 0, irrespective
of detector outcome. Original scale units, not Newtons. Motion replay is measured signals,
not an animated robot or an intervention. Timestamps are relative to the first logged sample;
playback is 250 ms per displayed state.</figcaption></figure>
<h2>Comparisons</h2>{figures_html}
<p>Matched-FPR curves use test labels for retrospective diagnostics only. They do not set
deployment alarms. Repeat queries share recordings; uncertainty resamples whole knives.
Wrong-recipe labels are constructed, not documented historical faults. Food geometry,
preparation and material effects remain confounded.</p>
<p>Physical source: Seattle Ultrasonics, Quantified Knife Project (2024). Simulation source:
DiSECt, Eric Heiden and collaborators, NVIDIA, RSS 2021, CC BY-NC 4.0. Zero new physical trials.
No robot safety, intervention-success, world-model superiority or state-of-the-art claim.</p>
<p><a href="manifest.json">Provenance</a> |
<a href="animation-source.json">Replay selection</a></p></main></body></html>""")
    (args.output / "SHA256SUMS").write_text(
        "\n".join(
            f"{binary_digest(p)}  {p.name}" for p in sorted(args.output.iterdir()) if p.is_file()
        )
        + "\n"
    )
    print(args.output / "index.html")


if __name__ == "__main__":
    main()
