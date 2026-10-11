import sys
import time

import pytest

from recoverlab.simulator import Simulator, worker_for_run


def worker(tmp_path, body):
    path = tmp_path / "worker"
    path.write_text(f"#!{sys.executable}\nimport json, sys, time\n{body}\n")
    path.chmod(0o755)
    return path


@pytest.mark.parametrize("prefix", ["", 'sys.stdout.write("{"); sys.stdout.flush()'])
def test_timeout_covers_partial_lines_and_closes_process(tmp_path, prefix):
    path = worker(tmp_path, f"sys.stdin.readline()\n{prefix}\ntime.sleep(30)")
    sim = Simulator(path, timeout=0.4)
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="timed out"):
        sim.call("observe")
    assert time.monotonic() - started < 2
    assert sim.process.poll() is not None
    sim.close()
    with pytest.raises(RuntimeError, match="closed"):
        sim.call("observe")


def test_stderr_cannot_block_a_valid_response(tmp_path):
    path = worker(
        tmp_path,
        'sys.stdin.readline()\nsys.stderr.write("x" * 200000)\nsys.stderr.flush()\n'
        'print(json.dumps({"ok": True, "result": {"ready": True}}), flush=True)',
    )
    with Simulator(path, timeout=3) as sim:
        assert sim.call("observe") == {"ready": True}


@pytest.mark.parametrize("reply", ["not-json", "[]", '{"ok": true}', '{"ok": 1, "result": {}}'])
def test_malformed_responses_close_worker(tmp_path, reply):
    with Simulator(worker(tmp_path, f"sys.stdin.readline()\nprint({reply!r}, flush=True)")) as sim:
        with pytest.raises(RuntimeError, match="protocol failed"):
            sim.call("observe")
        assert sim.process.poll() is not None


def test_large_request_is_fully_written(tmp_path):
    path = worker(
        tmp_path,
        "data=json.loads(sys.stdin.readline())\n"
        'print(json.dumps({"ok": True, "result": len(data["value"])}), flush=True)',
    )
    with Simulator(path) as sim:
        assert sim.call("echo", value="x" * 200000) == 200000


def test_worker_failure_retains_diagnostic(tmp_path):
    path = worker(tmp_path, 'sys.stdin.readline()\nsys.stderr.write("diagnostic failure")')
    with Simulator(path) as sim:
        with pytest.raises(RuntimeError, match="diagnostic failure"):
            sim.call("observe")


@pytest.mark.parametrize("digest", ["../../bad", "x" * 64, None])
def test_archive_lookup_rejects_invalid_hash(digest):
    with pytest.raises(ValueError, match="checksum"):
        worker_for_run({"worker_sha256": digest})
