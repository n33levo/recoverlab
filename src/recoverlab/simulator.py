"""One owned Rust subprocess per simulation, with independent speculative branches."""

import json
import os
import select
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ACTIONS = ("pull", "peel_left", "peel_right", "probe", "unload")


class Simulator:
    def __init__(self, executable=None):
        executable = Path(executable or ROOT / "target/release/recoverlab-sim")
        if not executable.is_file():
            raise FileNotFoundError(f"Build the worker first: cargo build --release ({executable})")
        self.process = subprocess.Popen(
            [str(executable)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, "RUST_BACKTRACE": "1"},
            bufsize=0,
        )

    def call(self, op, **arguments):
        if self.process.poll() is not None:
            raise RuntimeError("Simulation worker exited: " + self.process.stderr.read().decode())
        message = json.dumps({"op": op, **arguments}, allow_nan=False).encode() + b"\n"
        self.process.stdin.write(message)
        if not select.select([self.process.stdout], [], [], 60)[0]:
            self.close()
            raise TimeoutError(f"Simulation worker timed out during {op}")
        raw = self.process.stdout.readline()
        if not raw:
            self.process.wait(timeout=5)
            raise RuntimeError("Simulation worker exited: " + self.process.stderr.read().decode())
        response = json.loads(raw)
        if not response["ok"]:
            raise ValueError(response["error"])
        return response["result"]

    def reset(self, scenario):
        return self.call("reset", scenario=scenario)["observation"]

    def step(self, action, *, geometry=False):
        return self.call("step", action=action, geometry=geometry)

    def evaluate(self, sequences):
        return self.call("evaluate", actions=sequences)["candidates"]

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.write(b'{"op":"quit"}\n')
                self.process.wait(timeout=5)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait()
        for pipe in (self.process.stdin, self.process.stdout, self.process.stderr):
            pipe.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
