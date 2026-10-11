"""Read the published LS-DYNA cutting reference without running external code."""

import csv
import urllib.request
from pathlib import Path

import numpy as np

from .experiment import write_json
from .simulator import binary_digest

REVISION = "ff90165070335bb8033000373d2d20c6aac13edd"
SOURCE = f"https://github.com/NVlabs/DiSECt/tree/{REVISION}/dataset"
LICENSE = "https://creativecommons.org/licenses/by-nc/4.0/"
PROFILES = [
    ("cylinder_fine_vel35", "cylinder", "cucumber", 35),
    ("cylinder_fine_vel45", "cylinder", "cucumber", 45),
    ("cylinder_fine", "cylinder", "cucumber", 50),
    ("cylinder_fine_vel55", "cylinder", "cucumber", 55),
    ("cylinder_fine_vel65", "cylinder", "cucumber", 65),
    ("cylinder_fine_prismprops", "cylinder", "potato", 50),
    ("cylinder_fine_sphereprops", "cylinder", "apple", 50),
    ("prism_fine", "prism", "potato", 50),
    ("sphere_fine", "sphere", "apple", 50),
]


def fetch_reference(directory, *, profiles=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = [
        f"forces/{name}_resultant_force_xyz.csv"
        for name, *_ in (PROFILES if profiles is None else profiles)
    ]
    paths += ["motions/cylinder_node_xyz.npz"]
    receipts = []
    for path in paths:
        raw_url = f"https://raw.githubusercontent.com/NVlabs/DiSECt/{REVISION}/dataset/{path}"
        with urllib.request.urlopen(raw_url, timeout=30) as response:
            pointer = response.read(1024).decode("ascii")
        lines = pointer.splitlines()
        if len(lines) != 3 or lines[0] != "version https://git-lfs.github.com/spec/v1":
            raise ValueError(f"Expected a Git LFS pointer: {path}")
        digest = lines[1].removeprefix("oid sha256:")
        size = int(lines[2].removeprefix("size "))
        if len(digest) != 64 or not 0 < size <= 16 * 1024 * 1024:
            raise ValueError(f"Invalid or unexpectedly large reference: {path}")
        destination = directory / Path(path).name
        url = f"https://media.githubusercontent.com/media/NVlabs/DiSECt/{REVISION}/dataset/{path}"
        if not destination.exists():
            partial = destination.with_suffix(destination.suffix + ".partial")
            try:
                with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as out:
                    out.write(response.read(size + 1))
                if partial.stat().st_size != size or binary_digest(partial) != digest:
                    raise ValueError(f"Download checksum mismatch: {path}")
                partial.replace(destination)
            finally:
                partial.unlink(missing_ok=True)
        if destination.stat().st_size != size or binary_digest(destination) != digest:
            raise ValueError(f"Cached reference checksum mismatch: {path}")
        receipts.append({"path": path, "url": url, "sha256": digest, "bytes": size})
    with urllib.request.urlopen(
        f"https://raw.githubusercontent.com/NVlabs/DiSECt/{REVISION}/dataset/README.md", timeout=30
    ) as response:
        (directory / "UPSTREAM_README.md").write_bytes(response.read())
    manifest = {
        "repository": "NVlabs/DiSECt",
        "revision": REVISION,
        "source": SOURCE,
        "license": LICENSE,
        "attribution": "DiSECt dataset; Eric Heiden and collaborators, NVIDIA; RSS 2021",
        "evidence_domain": "published_LS-DYNA_simulation",
        "physical_trials": 0,
        "files": receipts,
    }
    write_json(directory / "manifest.json", manifest)
    return manifest


def load_forces(path):
    with Path(path).open(newline="") as source:
        rows = csv.reader(source)
        next(rows, None)
        header = next(rows, [])
        if (
            len(header) < 6
            or header[0] != "Time"
            or not all(
                header[i].endswith(f" {axis}-force")
                for i, axis in zip((1, 3, 5), "XYZ", strict=True)
            )
        ):
            raise ValueError("Expected the published time/XYZ force CSV schema")
        values = np.array([[float(value) for value in row[:6]] for row in rows if row])
    if values.ndim != 2 or values.shape[1] != 6 or not np.all(np.isfinite(values)):
        raise ValueError("Invalid force samples")
    times = values[:, 0]
    if not np.array_equal(times, values[:, 2]) or not np.array_equal(times, values[:, 4]):
        raise ValueError("Force axes have different sample times")
    if len(times) < 2 or not np.all(np.diff(times) > 0):
        raise ValueError("Force times must increase strictly")
    return times, values[:, [1, 3, 5]]


def load_motion(path):
    with np.load(path, allow_pickle=False) as source:
        times, positions, indices = (source[key] for key in ("times", "node_positions", "indices"))
    # The published merger stores identical clocks for surface and interior nodes.
    if times.ndim == 2:
        if not np.all(times == times[:, :1]):
            raise ValueError("Node groups have different sample times")
        times = times[:, 0]
    if (
        times.ndim != 1
        or len(times) < 2
        or indices.ndim != 1
        or not len(indices)
        or not np.issubdtype(indices.dtype, np.integer)
        or positions.shape != (len(times), len(indices), 3)
        or not np.all(np.isfinite(positions))
        or not np.all(np.isfinite(times))
        or not np.all(np.diff(times) > 0)
        or len(np.unique(indices)) != len(indices)
    ):
        raise ValueError("Invalid published node trajectories")
    return times, positions, indices
