"""Fetch pinned sources and build locally; never calls Git or changes sibling repos."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args, **kwargs):
    print("+", " ".join(map(str, args)), flush=True)
    subprocess.run(list(map(str, args)), check=True, cwd=ROOT, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources-only", action="store_true")
    parser.add_argument("--faiss-module", type=Path, help="Reuse a previously built patched module")
    args = parser.parse_args()
    deps = ROOT / ".deps"
    deps.mkdir(exist_ok=True)
    pins = json.loads((ROOT / "dependencies.json").read_text())
    previous = (
        json.loads((deps / "sources.json").read_text()) if (deps / "sources.json").exists() else {}
    )
    evidence = {}
    for name, pin in pins.items():
        archive = deps / f"{name}-{pin['revision']}.tar.gz"
        if not archive.exists():
            url = f"https://codeload.github.com/{pin['repository']}/tar.gz/{pin['revision']}"
            temporary = archive.with_suffix(".partial")
            print(f"Downloading {name} at {pin['revision']}", flush=True)
            with (
                urllib.request.urlopen(url, timeout=60) as response,
                temporary.open("wb") as target,
            ):
                shutil.copyfileobj(response, target)
            temporary.replace(archive)
        digest = hashlib.file_digest(archive.open("rb"), "sha256").hexdigest()
        if digest != pin["sha256"]:
            raise RuntimeError(f"Checksum mismatch for {name}")
        evidence[name] = {**pin, "archive_sha256": digest}
        if args.sources_only and previous.get(name, {}).get("archive_sha256") == digest:
            evidence[name] = {**previous[name], **evidence[name]}
        destination = deps / name
        if not destination.exists():
            with tarfile.open(archive) as source:
                members = source.getmembers()
                top = members[0].name.split("/")[0]
                source.extractall(deps, filter="data")
            (deps / top).rename(destination)
    (deps / "sources.json").write_text(json.dumps(evidence, indent=2) + "\n")
    if args.sources_only:
        return
    os.environ["UV_CACHE_DIR"] = str(ROOT / ".cache/uv")
    os.environ["CARGO_TARGET_DIR"] = str(ROOT / "target")
    uv = shutil.which("uv") or "/opt/homebrew/bin/uv"
    if not (ROOT / ".venv").exists():
        run(uv, "venv", "--python", "3.12", ".venv")
    python = ROOT / ".venv/bin/python"
    lock = ROOT / "requirements.lock"
    if lock.exists():
        run(uv, "pip", "sync", "--python", python, lock)
    else:
        run(uv, "pip", "install", "--python", python, "-e", ".[dev]", deps / "datasets")
    run(uv, "pip", "install", "--python", python, "--no-deps", "-e", ".", deps / "datasets")
    site = Path(
        subprocess.check_output(
            [str(python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True
        ).strip()
    )
    if args.faiss_module:
        module = args.faiss_module.resolve()
        if not (module / "_swigfaiss.so").is_file():
            raise ValueError("Expected a built faiss package containing _swigfaiss.so")
    else:
        build = deps / "faiss-build"
        omp = Path(subprocess.check_output(["brew", "--prefix", "libomp"], text=True).strip())
        omp_flags = f"-Xpreprocessor -fopenmp -I{omp / 'include'}"
        run(
            "cmake",
            "-S",
            deps / "faiss",
            "-B",
            build,
            "-DCMAKE_BUILD_TYPE=Release",
            "-DFAISS_ENABLE_GPU=OFF",
            "-DFAISS_ENABLE_METAL=OFF",
            "-DFAISS_ENABLE_MKL=OFF",
            "-DFAISS_ENABLE_PYTHON=ON",
            "-DFAISS_ENABLE_EXTRAS=OFF",
            "-DFAISS_ENABLE_SVS=OFF",
            "-DFAISS_OPT_LEVEL=dd",
            "-DBUILD_TESTING=OFF",
            "-DBLA_VENDOR=Apple",
            f"-DPython_EXECUTABLE={python}",
            f"-DOpenMP_CXX_FLAGS={omp_flags}",
            f"-DOpenMP_C_FLAGS={omp_flags}",
            "-DOpenMP_CXX_LIB_NAMES=omp",
            "-DOpenMP_C_LIB_NAMES=omp",
            f"-DOpenMP_omp_LIBRARY={omp / 'lib/libomp.dylib'}",
        )
        run("cmake", "--build", build, "--target", "swigfaiss", "-j", "4")
        # The generated setup script assembles the Python package around the extension.
        subprocess.run([str(python), "setup.py", "build"], cwd=build / "faiss/python", check=True)
        module = build / "faiss/python/faiss"
    shutil.copytree(
        module, site / "faiss", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__")
    )
    evidence["faiss"]["extension_sha256"] = hashlib.file_digest(
        (site / "faiss/_swigfaiss.so").open("rb"), "sha256"
    ).hexdigest()
    evidence["faiss"]["build"] = "reused module" if args.faiss_module else "local source build"
    (deps / "sources.json").write_text(json.dumps(evidence, indent=2) + "\n")
    cargo = shutil.which("cargo") or str(Path.home() / ".cargo/bin/cargo")
    run(cargo, "build", "--release", "--locked")


if __name__ == "__main__":
    main()
