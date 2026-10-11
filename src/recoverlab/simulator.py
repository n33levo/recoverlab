"""One owned Rust subprocess per simulation, with independent speculative branches."""

import hashlib
import json
import math
import os
import select
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ACTIONS = ("pull", "peel_left", "peel_right", "probe", "unload")


def binary_digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def archive_worker():
    worker = ROOT / "target/release/recoverlab-sim"
    digest = binary_digest(worker)
    destination = ROOT / ".cache/workers" / digest
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        temporary = destination.with_suffix(".partial")
        shutil.copy2(worker, temporary)
        temporary.replace(destination)
    if binary_digest(destination) != digest:
        raise ValueError("Archived worker checksum mismatch")
    return digest


def worker_for_run(manifest):
    digest = manifest["worker_sha256"]
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
    ):
        raise ValueError("Invalid worker checksum")
    for candidate in (ROOT / "target/release/recoverlab-sim", ROOT / ".cache/workers" / digest):
        if candidate.is_file() and binary_digest(candidate) == digest:
            return candidate
    raise ValueError(
        "Replay requires the recorded worker; its checksum-matched binary is unavailable"
    )


class Simulator:
    def __init__(self, executable=None, *, timeout=60):
        if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        executable = Path(executable or ROOT / "target/release/recoverlab-sim")
        if not executable.is_file():
            raise FileNotFoundError(f"Build the worker first: cargo build --release ({executable})")
        self.timeout = timeout
        self._closed = False
        self._buffer = bytearray()
        # A regular file avoids stderr pipe backpressure deadlocking the protocol.
        self._stderr = tempfile.TemporaryFile()
        try:
            self.process = subprocess.Popen(
                [str(executable)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr,
                env={**os.environ, "RUST_BACKTRACE": "1"},
                bufsize=0,
            )
        except OSError:
            self._stderr.close()
            raise
        os.set_blocking(self.process.stdin.fileno(), False)
        os.set_blocking(self.process.stdout.fileno(), False)

    def _diagnostic(self):
        size = self._stderr.seek(0, os.SEEK_END)
        self._stderr.seek(max(0, size - 8192))
        return self._stderr.read().decode(errors="replace")

    def _wait(self, deadline, *, writing=False):
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not any(
            select.select(
                [] if writing else [self.process.stdout],
                [self.process.stdin] if writing else [],
                [],
                remaining,
            )[:2]
        ):
            raise TimeoutError("Simulation worker request timed out")

    def call(self, op, **arguments):
        if self._closed:
            raise RuntimeError("Simulation worker is closed")
        message = json.dumps({"op": op, **arguments}, allow_nan=False).encode() + b"\n"
        if len(message) > 1024 * 1024:
            raise ValueError("Worker requests must not exceed 1 MiB")
        deadline = time.monotonic() + self.timeout
        try:
            offset = 0
            while offset < len(message):
                self._wait(deadline, writing=True)
                offset += os.write(self.process.stdin.fileno(), message[offset:])
            while b"\n" not in self._buffer:
                self._wait(deadline)
                chunk = os.read(self.process.stdout.fileno(), 65536)
                if not chunk:
                    raise RuntimeError("Simulation worker exited: " + self._diagnostic())
                self._buffer.extend(chunk)
                if len(self._buffer) > 16 * 1024 * 1024:
                    raise RuntimeError("Worker response exceeds 16 MiB")
            raw, _, self._buffer = self._buffer.partition(b"\n")
            response = json.loads(raw)
            if (
                not isinstance(response, dict)
                or type(response.get("ok")) is not bool
                or (response["ok"] and "result" not in response)
                or (not response["ok"] and not isinstance(response.get("error"), str))
            ):
                raise RuntimeError("Malformed worker response")
        except (OSError, RuntimeError, ValueError) as error:
            diagnostic = self._diagnostic()
            self.close()
            if isinstance(error, TimeoutError):
                raise TimeoutError(f"Simulation worker timed out during {op}") from error
            raise RuntimeError(
                f"Simulation worker protocol failed: {error}\n{diagnostic}"
            ) from error
        if not response["ok"]:
            raise ValueError(response["error"])
        return response["result"]

    def reset(self, scenario):
        return self.call("reset", scenario=scenario)["observation"]

    def step(self, action, *, geometry=False):
        return self.call("step", action=action, geometry=geometry)

    def evaluate(self, sequences):
        return self.call("evaluate", actions=sequences)["candidates"]

    def evaluate_shared(self, sequences):
        return self.call("evaluate_shared", actions=sequences)

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self.process.poll() is None:
            try:
                os.write(self.process.stdin.fileno(), b'{"op":"quit"}\n')
                self.process.wait(timeout=0.2)
            except (OSError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait()
        for pipe in (self.process.stdin, self.process.stdout, self._stderr):
            pipe.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
