import hashlib
import json
import runpy
import sys

from recoverlab.simulator import ROOT


def test_sources_only_preserves_existing_build_provenance(tmp_path, monkeypatch):
    module = runpy.run_path(str(ROOT / "scripts/bootstrap.py"), run_name="bootstrap_test")
    monkeypatch.setitem(module["main"].__globals__, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["bootstrap.py", "--sources-only"])
    deps = tmp_path / ".deps"
    (deps / "faiss").mkdir(parents=True)
    archive = deps / "faiss-test.tar.gz"
    archive.write_bytes(b"test archive already extracted")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    pin = {"revision": "test", "repository": "test/faiss", "sha256": digest}
    (tmp_path / "dependencies.json").write_text(json.dumps({"faiss": pin}))
    previous = {
        **pin,
        "archive_sha256": digest,
        "extension_sha256": "built-hash",
        "build": "local source build",
    }
    (deps / "sources.json").write_text(json.dumps({"faiss": previous}))
    module["main"]()
    assert json.loads((deps / "sources.json").read_text())["faiss"] == previous
