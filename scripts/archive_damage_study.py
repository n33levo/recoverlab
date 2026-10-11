"""Keep compact evidence in Git while retaining heavy model/Arrow files locally."""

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
    manifest = json.loads((args.run / "manifest.json").read_text())
    original = json.loads((args.run / "checksums.json").read_text())
    for name, expected in original.items():
        if binary_digest(args.run / name) != expected:
            raise ValueError(f"Source evidence checksum mismatch: {name}")
    args.output.mkdir(parents=True)
    for name in (
        "manifest.json",
        "scenarios.json",
        "summary.json",
        "episodes.json.gz",
        "checksums.json",
    ):
        shutil.copy2(args.run / name, args.output / name)
    if (args.run / "windows.json.gz").is_file():
        shutil.copy2(args.run / "windows.json.gz", args.output / "windows.json.gz")
    shutil.copy2(args.audit, args.output / "audit.json")
    shutil.copy2(args.run.with_suffix(".log"), args.output / "run.log")
    for seed in manifest["config"].get("seeds", []):
        destination = args.output / f"seed-{seed}"
        destination.mkdir()
        for source in sorted((args.run / f"seed-{seed}").glob("*.json.gz")):
            if not source.name.startswith("episode-"):
                shutil.copy2(source, destination / source.name)
    model_hashes = {}
    for name, digest in {**manifest.get("parent_checksums", {}), **original}.items():
        if isinstance(digest, dict):
            model_hashes.update(
                {
                    f"{name}/{path}": checksum
                    for path, checksum in digest.items()
                    if path.endswith(".joblib")
                }
            )
        elif name.endswith(".joblib"):
            model_hashes[name] = digest
    write_json(args.output / "local-model-checksums.json", model_hashes)
    files = sorted(p for p in args.output.rglob("*") if p.is_file())
    write_json(
        args.output / "archive-checksums.json",
        {str(p.relative_to(args.output)): binary_digest(p) for p in files},
    )
    print(args.output)


if __name__ == "__main__":
    main()
