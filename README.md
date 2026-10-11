# RecoverLab

Local experiments in recovery after irreversible damage. A component is held by
two deformable, tearable solid retainers. The controller must extract it without
exceeding a force budget, while recognizing when earlier experience no longer
matches the remaining attachments.

Research question: does filtering retrieved plans by current material
connectivity improve recovery after a tear, at a fixed simulation budget?

This repository starts with an oracle-state simulation benchmark. Material
parameters are synthetic. Physical calibration, partial perception, robot
hardware, and research novelty are not established by this experiment.

The working pipeline contains a Rust simulation worker, compact Arrow replay,
a small supervised transition model, FAISS retrieval, five controllers, and
an offline interactive replay. See [the experiment plan](docs/EXPERIMENT.md),
[methods](docs/METHODS.md), [first results](docs/RESULTS.md),
[validation results](docs/VALIDATION_RESULTS.md),
[validation protocol](docs/VALIDATION_PLAN.md), and [work log](docs/WORK_LOG.md).

For labeled GIFs, benchmark figures, and the published DiSECt cutting-data
reference, see [data selection and visual records](docs/DATA_AND_VISUALS.md).
Generated captures live in the local `.scratch/` directory.

The [recursive prediction and external decision evaluation](docs/PREDICTION_RESULTS.md)
adds a 22-variable state dynamics model, held-out 1/2/4/8-action drift measurements,
and causal force forecasts/stop suggestions on nine published DiSECt recordings.
The learned model improves position and external-force forecasts in these tests;
long-horizon load error and false-stop counts still expose limitations.

The [damage-aware world-model study](docs/DAMAGE_MODEL_RESULTS.md) adds separate
irreversible attachment futures and bounded physics verification. It also fixes
a simulator snapshot defect that affected older speculative branches. Earlier
recorded outcomes are preserved, but those branches must not be assumed faithful
to execution. See [the model design](docs/WORLD_MODEL_DESIGN.md) for the tested
scope and the stronger recovery-viability research question.

The [latest optimization and model comparison](docs/ANCHORED_MODEL_RESULTS.md)
adds exact shared-prefix planning and an executed-gripper response model.
Shared full search preserves all 48 tested action/state paths while lowering mean
decision latency 28.5%. A separate 24-task action-guard comparison checks every
decision with 11.5% lower mean latency than original progressive verification.
Forecast gains are modest; model-only force violations and unsolved tasks remain
recorded. The preferred configuration is guarded original-model shared verification,
not unguarded anchored control.

The [second application](docs/RECIPE_MONITOR_RESULTS.md) is cutting-recipe
inspection on fourteen published DiSECt force recordings. Travel-aligned force
memory detects all four same-speed material-mismatch cases, but falsely flags
one of two nominal controls. Causal diagnostics, whole-recording calibration,
explicit abstention, all outcomes, and a labeled recorded-data replay are included.
This is inspection evidence, not robot-control or physical-safety validation.

The [independent-data comparison](docs/EXTERNAL_MONITOR_RESULTS.md) adds
523 independently collected physical cutting traces, whole-knife holdouts,
Isolation Forest, novelty LOF and One-Class SVM comparisons, and matched-false-alarm
diagnostics. This tests force-response inspection, not world-model or robot-policy
superiority. LOF leads the 522-cut matched-motion comparison (AUROC 0.839 versus travel memory's
0.721); the latter's small simulation advantage does not establish external
dominance. The workbook reader needs `openpyxl==3.1.5` (the `benchmark` extra).

The first frozen experiment completed 180 controller episodes on 18 held-out
scenarios. It did not show an advantage for exact-connectivity filtering:
ordinary retrieval completed 18/18 scenarios at budget three, versus 17/18 for
the filtered controller. The retained negative result guides the next experiment.

The subsequent three-seed study completed 360 episodes on 36 test scenarios and
72 software stress cases. At budget three, filtered retrieval succeeded on 33/36,
ordinary retrieval on 32/36, and simulator planning on 35/36. This is a working,
tested simulation baseline, not an established retrieval advantage or physical
validation. Raw results and failure examples are retained in
[`results/validation-02/`](results/validation-02/README.md).

## Run locally

The tested target is macOS arm64 with Python 3.12, Rust/Cargo, `uv`, CMake,
SWIG, and Homebrew `libomp`. The native build uses Apple's Accelerate library.
The bootstrap downloads checksum-pinned source archives, builds FAISS and Rapier,
and installs the patched Datasets revision in `.venv/`. It does not call Git.

```sh
python3.12 scripts/bootstrap.py
.venv/bin/python -m recoverlab experiment --config configs/pilot.json --output runs/my-pilot
.venv/bin/python -m recoverlab replay runs/my-pilot --scenario test-000
```

Open the generated HTML directly in a browser. Its plot library and replay data
are embedded; no server, account, API key, or remote service is involved.

The larger, frozen experiment uses 24 training, 6 calibration, and 18 test
scenarios, evaluated with one and three candidate rollouts per decision:

```sh
OMP_NUM_THREADS=1 .venv/bin/python -m recoverlab experiment --config configs/benchmark.json --output runs/benchmark
.venv/bin/python -m recoverlab audit runs/benchmark
.venv/bin/python -m recoverlab replay runs/benchmark --scenario test-000 --budget 3
.venv/bin/python scripts/check_replay.py runs/benchmark/replay-test-000-compatible_retrieval-b3.html --output runs/benchmark/browser-checks
```

Completed runs cannot be overwritten. `--resume` resumes incomplete collection
and evaluation only when source, settings, worker, and dependency versions match.
Cached collection checksums are verified; finished episode checkpoints are reused.
Worker binaries are archived locally by hash so older runs remain replayable.
Large Arrow files, models, HTML, and build products remain in ignored directories.
Source commits, dependency locks, compact results, and verification records are retained in Git.
No remote is configured.

The browser check requires a local Google Chrome installation and checks both
desktop and narrow viewports. The HTML itself works offline without that check.

The broader simulation-only study, including three independent training seeds,
stress cases, timestep sensitivity, and a replay-gather benchmark, runs with:

```sh
.venv/bin/python scripts/run_validation.py --output runs/validation-suite
```

Use `.venv/bin/python -m recoverlab validate --output runs/stress` for stress checks
alone. None of these commands operates physical hardware or establishes real-world safety.

## Verify

```sh
cargo test --release --locked
cargo clippy --all-targets --locked -- -D warnings
cargo fmt --check
OMP_NUM_THREADS=1 .venv/bin/pytest -q
.venv/bin/ruff check src tests scripts
.venv/bin/ruff format --check src tests scripts
git diff --check
```

The copied FAISS binary used in the first development pilot was subsequently
replaced by a fresh build inside this repository. Each run records the native
binary hashes, dependency revisions, package versions, settings, and Git state.
