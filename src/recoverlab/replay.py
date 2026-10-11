"""Render recorded actions against the same worker and check the replayed outcome."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .simulator import ROOT, Simulator


def surface(geometry):
    points, triangles = [], []
    for body in geometry:
        offset = len(points)
        points.extend(body["points"])
        faces = Counter()
        for a, b, c, d in body["cells"]:
            faces.update(tuple(sorted(f)) for f in [(a, b, c), (a, b, d), (a, c, d), (b, c, d)])
        triangles.extend([v + offset for v in face] for face, count in faces.items() if count == 1)
    return np.asarray(points), np.asarray(triangles)


def traces(observation):
    vertices, triangles = surface(observation["geometry"])
    x, y, z = vertices.T
    i, j, k = triangles.T
    body = go.Mesh3d(
        x=x,
        y=y,
        z=z,
        i=i,
        j=j,
        k=k,
        color="#138d90",
        opacity=0.8,
        name="Solid retainers",
        flatshading=True,
    )
    center = np.asarray(observation["position"])
    angle = observation["angle"]
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    )
    corners = np.array(
        [[x, y, z] for x in [-0.2, 0.2] for y in [-0.12, 0.12] for z in [-0.12, 0.12]]
    )
    corners = corners @ rotation.T + center
    component = go.Mesh3d(
        x=corners[:, 0],
        y=corners[:, 1],
        z=corners[:, 2],
        alphahull=0,
        color="#e4af30",
        name="Reusable component",
    )
    grip = observation["gripper_position"]
    gripper = go.Scatter3d(
        x=[grip[0]],
        y=[grip[1]],
        z=[grip[2] + 0.2],
        mode="markers",
        marker={"size": 7, "color": "#383838", "symbol": "diamond"},
        name="Gripper target",
    )
    return [body, component, gripper]


def render(run, scenario_id, controller, budget=3):
    run = Path(run)
    manifest = json.loads((run / "manifest.json").read_text())
    worker_digest = hashlib.file_digest(
        (ROOT / "target/release/recoverlab-sim").open("rb"), "sha256"
    ).hexdigest()
    if worker_digest != manifest["worker_sha256"]:
        raise ValueError("Replay requires the same compiled worker as the recorded experiment")
    episodes = json.loads((run / "episodes.json").read_text())
    matches = [
        e
        for e in episodes
        if e["scenario_id"] == scenario_id
        and e["controller"] == controller
        and e.get("budget", 3) == budget
    ]
    if len(matches) != 1:
        raise ValueError("Select one recorded scenario and controller")
    episode = matches[0]
    observations = []
    with Simulator() as sim:
        sim.reset(episode["scenario"])
        observations.append(sim.call("observe", geometry=True)["observation"])
        for entry in episode["history"]:
            observation = sim.step(entry["action"], geometry=True)["observation"]
            expected = entry["observation"]
            if (
                observation["outcome"] != expected["outcome"]
                or observation["connected"] != expected["connected"]
            ):
                raise RuntimeError("Replay differs from the recorded outcome or connectivity")
            np.testing.assert_allclose(observation["shape"], expected["shape"], atol=1e-6)
            observations.append(observation)
    figure = make_subplots(
        rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "xy"}]], column_widths=[0.7, 0.3]
    )
    for trace in traces(observations[0]):
        figure.add_trace(trace, row=1, col=1)
    forces = [o["force"] for o in observations]
    figure.add_trace(
        go.Scatter(
            x=list(range(len(forces))),
            y=forces,
            mode="lines+markers",
            line={"color": "#b93e50"},
            name="Attachment load",
        ),
        row=1,
        col=2,
    )
    figure.add_hline(
        y=episode["scenario"]["force_limit"], line_dash="dash", line_color="#555", row=1, col=2
    )
    figure.frames = [
        go.Frame(name=str(i), data=traces(o), traces=[0, 1, 2]) for i, o in enumerate(observations)
    ]
    steps = [
        {
            "label": str(i),
            "method": "animate",
            "args": [[str(i)], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}}],
        }
        for i in range(len(observations))
    ]
    figure.update_layout(
        title=f"RecoverLab | {scenario_id} | {controller} | {episode['outcome']}",
        template="plotly_white",
        height=650,
        margin={"l": 20, "r": 20, "t": 70, "b": 60},
        scene={
            "aspectmode": "data",
            "xaxis": {"range": [-1.3, 1.3], "title": "x (m)"},
            "yaxis": {"range": [-0.2, 0.8], "title": "y (m)"},
            "zaxis": {"range": [-0.25, 0.35], "title": "z (m)"},
        },
        sliders=[{"steps": steps, "active": 0, "currentvalue": {"prefix": "Action "}}],
        updatemenus=[
            {
                "type": "buttons",
                "buttons": [
                    {
                        "label": "Play",
                        "method": "animate",
                        "args": [
                            None,
                            {"frame": {"duration": 300, "redraw": True}, "fromcurrent": True},
                        ],
                    },
                    {
                        "label": "Pause",
                        "method": "animate",
                        "args": [[None], {"mode": "immediate"}],
                    },
                ],
            }
        ],
    )
    figure.update_xaxes(title_text="Action", row=1, col=2)
    figure.update_yaxes(title_text="Load estimate (N)", row=1, col=2)
    destination = run / f"replay-{scenario_id}-{controller}-b{budget}.html"
    figure.write_html(destination, include_plotlyjs=True, auto_play=False)
    plot_summary(observations, destination.with_suffix(".png"))
    return destination


def plot_summary(observations, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    indices = np.linspace(0, len(observations) - 1, 3, dtype=int)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for ax, index in zip(axes, indices, strict=True):
        obs = observations[index]
        points, triangles = surface(obs["geometry"])
        ax.add_collection(
            PolyCollection(
                points[triangles, :2],
                facecolor="#138d90",
                edgecolor="#155d62",
                linewidth=0.15,
                alpha=0.45,
            )
        )
        center = np.array(obs["position"][:2])
        a = obs["angle"]
        rotation = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        corners = (
            np.array([[-0.2, -0.12], [0.2, -0.12], [0.2, 0.12], [-0.2, 0.12]]) @ rotation.T + center
        )
        ax.add_collection(PolyCollection([corners], facecolor="#e4af30", edgecolor="#555"))
        ax.set(
            xlim=(-1.3, 1.3),
            ylim=(-0.25, 0.85),
            xlabel="x (m)",
            ylabel="y (m)",
            aspect="equal",
            title=f"Action {index}: {obs['force']:.1f} N\nConnections: {obs['connected']}",
        )
        ax.grid(alpha=0.15)
    fig.savefig(destination, dpi=160)
    plt.close(fig)
