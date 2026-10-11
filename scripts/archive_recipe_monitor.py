"""Retain compact recipe evidence while keeping Arrow caches and figures local."""

import argparse
import json
import shutil
from pathlib import Path

from recoverlab.experiment import write_json
from recoverlab.simulator import binary_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Evidence archives are immutable")
    for name, digest in json.loads((args.run / "checksums.json").read_text()).items():
        if binary_digest(args.run / name) != digest:
            raise ValueError(f"Numeric checksum mismatch: {name}")
    audit = json.loads(args.audit.read_text())
    if audit["mismatches"] != 0 or audit["recomputed_diagnostic_rows"] <= 0:
        raise ValueError("A completed successful audit is required")
    args.output.mkdir(parents=True)
    for name in (
        "manifest.json",
        "folds.json",
        "thresholds.json",
        "cases.json",
        "summary.json",
        "diagnostics.json.gz",
        "checksums.json",
    ):
        shutil.copy2(args.run / name, args.output / name)
    shutil.copy2(args.audit, args.output / "audit.json")
    shutil.copy2(args.run.with_suffix(".log"), args.output / "run.log")
    write_json(
        args.output / "archive-checksums.json",
        {
            str(p.relative_to(args.output)): binary_digest(p)
            for p in sorted(args.output.iterdir())
            if p.is_file()
        },
    )
    print(args.output)


if __name__ == "__main__":
    main()
