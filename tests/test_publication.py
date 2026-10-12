import json
import re
import subprocess

import numpy as np
from PIL import Image, ImageChops

from recoverlab.simulator import ROOT, binary_digest


def test_local_credentials_and_large_caches_stay_ignored():
    paths = [
        ".env",
        ".env.local",
        "private/signing.pem",
        "private/signing.key",
        "private/client.p12",
        "private/client.pfx",
        "private/id_rsa",
        "private/id_ed25519",
        ".scratch/data/source.xlsx",
        ".deps/library/source.py",
        ".venv/pyvenv.cfg",
        ".cache/model.joblib",
        "runs/run/model.joblib",
        "target/release/recoverlab-sim",
    ]
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "--stdin"],
        cwd=ROOT,
        input="\n".join(paths) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    assert result.stdout.splitlines() == paths
    for name in (".env.example", "configs/external-monitor.json", "NOTICE.md"):
        assert (
            subprocess.run(
                ["git", "check-ignore", "--no-index", name], cwd=ROOT, capture_output=True
            ).returncode
            == 1
        )


def test_reader_documentation_links_exist():
    for name in ("README.md", "NOTICE.md", "docs/RUNNING.md", "docs/media/README.md"):
        source = ROOT / name
        for target in re.findall(r"\]\(([^)]+)\)", source.read_text()):
            if not target.startswith(("https://", "http://", "#")):
                assert (source.parent / target).is_file(), target


def test_preview_images_match_verified_captures_and_animate():
    media = ROOT / "docs/media"
    provenance = json.loads((media / "provenance.json").read_text())
    assert set(provenance) == {
        "recovery-rollout.gif",
        "cutting-replay.gif",
        "cutting-comparison.png",
    }
    for name, source in provenance.items():
        path = media / name
        assert binary_digest(path) == source["sha256"]
        receipt = (ROOT / source["receipt"]).read_text().splitlines()
        assert f"{source['sha256']}  {source['original_file']}" in receipt
        with Image.open(path) as picture:
            count = source.get("frames", 1)
            assert picture.n_frames == count
            first = picture.convert("RGB").copy()
            for index in range(count):
                picture.seek(index)
                pixels = np.asarray(picture.convert("RGB")).astype(int)
                assert np.count_nonzero(np.ptp(pixels, axis=2) > 60) > 100
            if count > 1:
                assert ImageChops.difference(first, picture.convert("RGB")).getbbox()
