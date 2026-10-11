"""Pinned cutting records with explicit acquisition and chronological reconstruction."""

import hashlib
import json
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from .experiment import write_json
from .recipe_monitor import folds as disect_folds
from .recipe_monitor import load_records
from .simulator import binary_digest

KNIFE_REPO = "seattleultrasonics/Quantified-Knife-Project"
KNIFE_REVISION = "e07ab76d42139d56f5ee5f8cb2be33b9840b9769"
KNIFE_FILES = {
    "source.xlsx": (
        "Data/Quantified Knife Project Source Data.xlsx",
        "ddffff79cbc965fc27d701116428b5c3d3a82d1c",
    ),
    "README.md": ("README.md", "4b3a96e053bc4da26e5fe138bf736dcad7255050"),
    "LICENSE": ("LICENSE", "2a8de4097b8955fde23c3ced735374654ea5d913"),
    "CutTestController.cs": (
        "Software/Quantified Knife Project Robot Controller/CutTestController.cs",
        "e49f7b0b59dd4ccc2bced10efad4fd1b5205dcec",
    ),
}
FOOD_MOTIONS = {
    "Bread": "slice",
    "Potato": "slice",
    "Tomato": "slice",
    "Carrot": "push",
    "Cheese": "push",
}


def git_blob_digest(content):
    return hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()


def fetch_knife(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    files = []
    for name, (source, expected) in KNIFE_FILES.items():
        path = directory / name
        url = (
            f"https://raw.githubusercontent.com/{KNIFE_REPO}/{KNIFE_REVISION}/"
            + urllib.parse.quote(source)
        )
        if path.exists():
            content = path.read_bytes()
        else:
            with urllib.request.urlopen(url, timeout=60) as response:
                content = response.read(10_000_001)
        if len(content) > 10_000_000 or git_blob_digest(content) != expected:
            raise ValueError(f"Pinned Git blob mismatch: {name}")
        if not path.exists():
            temporary = path.with_suffix(".partial")
            temporary.write_bytes(content)
            temporary.replace(path)
        files.append(
            {
                "path": name,
                "url": url,
                "git_blob": expected,
                "sha256": hashlib.sha256(content).hexdigest(),
                "bytes": len(content),
            }
        )
    manifest = {"repository": KNIFE_REPO, "revision": KNIFE_REVISION, "files": files}
    receipt = directory / "manifest.json"
    if receipt.exists() and json.loads(receipt.read_text()) != manifest:
        raise ValueError("Existing acquisition receipt differs")
    if not receipt.exists():
        write_json(receipt, manifest)
    return manifest


def read_knife_workbook(path):
    grouped = defaultdict(list)
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = workbook["Food Cutting Raw Data"].values
        names = next(rows)
        required = (
            "ID",
            "BladeID",
            "Sample",
            "Trial",
            "TimeElapsedMS",
            "PosZ",
            "Force",
            "PosX",
        )
        if not all(n in names for n in required):
            raise ValueError("Missing raw cutting columns")
        indices = [names.index(n) for n in required]
        for row in rows:
            row_id, blade, food, trial, clock, z, force, x = (row[i] for i in indices)
            if food not in FOOD_MOTIONS or not isinstance(blade, str) or type(trial) is not int:
                raise ValueError("Unexpected cutting labels")
            values = np.array([clock, z, force, x], dtype=float)
            if not np.isfinite(values).all() or clock < 0:
                raise ValueError("Invalid physical cutting signal")
            grouped[blade, food, trial].append((row_id, *values))
    finally:
        workbook.close()
    records, inventory = {}, []
    for (blade, food, trial), rows in sorted(grouped.items()):
        name = f"{blade}/{food}/{trial}"
        original = np.array(rows)
        order = np.argsort(original[:, 1], kind="stable")
        values = original[order]
        # Offline cohort metadata, not a future-dependent detector feature.
        motion = "push" if np.ptp(values[:, 4]) < 1.0 else "slice"
        rejection = (
            "ambiguous_duplicate_timestamp"
            if np.any(np.diff(values[:, 1]) <= 0)
            else "too_short"
            if len(values) < 2
            else "recipe_motion_mismatch"
            if motion != FOOD_MOTIONS[food]
            else None
        )
        inventory.append(
            {
                "recording": name,
                "knife": blade,
                "recipe": food,
                "trial": trial,
                "logged_motion_family": motion,
                "raw_rows": len(rows),
                "reordered": bool(np.any(order != np.arange(len(rows)))),
                "rejection": rejection,
            }
        )
        if rejection is not None:
            continue
        records[name] = {
            "id": name,
            "group": blade,
            "recipe": food,
            "family": motion,
            "time": (values[:, 1] - values[0, 1]) / 1000,
            "travel": values[0, 2] - values[:, 2],
            "force": values[:, 3],
            "source_rows": values[:, 0].astype(int),
        }
    return records, inventory


def knife_folds(records, seed):
    knives = sorted(
        {r["group"] for r in records.values()},
        key=lambda name: hashlib.sha256(f"{seed}:{name}".encode()).hexdigest(),
    )
    if len(knives) < 3 or len(knives) % 3:
        raise ValueError("Three equal whole-knife groups required")
    groups = [list(group) for group in np.array_split(knives, 3)]
    result = []
    for index in range(3):
        for recipe, family in FOOD_MOTIONS.items():
            selections = {}
            for split, group_index in (("train", index), ("calibration", (index + 1) % 3)):
                selections[split] = sorted(
                    name
                    for name, r in records.items()
                    if r["group"] in groups[group_index] and r["recipe"] == recipe
                )
            selections["test"] = sorted(
                name
                for name, r in records.items()
                if r["group"] in groups[(index + 2) % 3] and r["family"] == family
            )
            if not all(selections.values()):
                raise ValueError("A recipe has an empty split")
            result.append({"id": f"knife-{index}-{recipe}", "expected": recipe, **selections})
    return result


def load_sources(knife_directory, disect_directory, seed):
    knife_directory, disect_directory = Path(knife_directory), Path(disect_directory)
    receipt = json.loads((knife_directory / "manifest.json").read_text())
    if receipt["revision"] != KNIFE_REVISION or receipt["repository"] != KNIFE_REPO:
        raise ValueError("Unexpected physical source revision")
    if {r["path"] for r in receipt["files"]} != set(KNIFE_FILES):
        raise ValueError("Incomplete physical source receipt")
    for row in receipt["files"]:
        path = knife_directory / row["path"]
        if (
            not path.is_file()
            or path.stat().st_size != row["bytes"]
            or binary_digest(path) != row["sha256"]
            or git_blob_digest(path.read_bytes()) != KNIFE_FILES[row["path"]][1]
        ):
            raise ValueError("Physical source checksum mismatch")
    knife, inventory = read_knife_workbook(knife_directory / "source.xlsx")
    simulated, simulated_receipt = load_records(disect_directory)
    disect = {
        name: {
            "id": name,
            "group": record["shape"],
            "recipe": record["material"],
            "family": record["shape"],
            "time": record["times"],
            "travel": record["times"] * record["velocity"],
            "force": record["force"],
            "velocity": record["velocity"],
            "source_rows": np.arange(len(record["times"])),
        }
        for name, record in simulated.items()
    }
    definitions = [
        {
            "id": fold["id"],
            "expected": fold["expected_material"],
            "train": fold["train"],
            "calibration": [fold["calibration"]],
            "test": fold["test"],
        }
        for fold in disect_folds()
    ]
    return {
        "knife": {
            "records": knife,
            "inventory": inventory,
            "folds": knife_folds(knife, seed),
            "source": receipt,
            "force_units": "source scale units",
            "origin": "published physical robot recordings",
        },
        "disect": {
            "records": disect,
            "folds": definitions,
            "source": simulated_receipt,
            "force_units": "N",
            "origin": "published LS-DYNA simulation",
        },
    }
