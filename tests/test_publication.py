import re
import subprocess

from recoverlab.simulator import ROOT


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
    for name in ("README.md", "NOTICE.md", "docs/RUNNING.md"):
        source = ROOT / name
        for target in re.findall(r"\]\(([^)]+)\)", source.read_text()):
            if not target.startswith(("https://", "http://", "#")):
                assert (source.parent / target).is_file(), target
