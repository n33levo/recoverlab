# RecoverLab

Experiments in recovering after material tears. A simulated gripper pulls a
component out of two solid retainers while staying below an attachment-load limit.
When a retainer breaks, the controller has to reconsider its next move.

Rust runs the Rapier simulation. Python handles training, retrieval, planning and
evaluation. A second experiment checks whether recorded cutting forces still
match an expected recipe.

![Recorded recovery trajectory and model forecasts](docs/media/recovery-rollout.gif)
Recorded simulation with forecast overlays, not a physical robot trial.

**What's Here**
- A solid-fracture simulator and replay viewer.
- A 22-variable dynamics model, damage-aware forecasts and physics-checked plans.
- FAISS retrieval and compact replay datasets.
- Cutting-force comparisons on published simulation and physical recordings.

**Results**
| Experiment | Finding |
| --- | --- |
| Shared-prefix planning | 28.5% lower mean planning latency; identical paths on 48 simulated tasks. |
| Guarded planning | Checks every proposed action; 11.5% lower mean latency on a separate 24-task comparison. |
| Physical cutting inspection | Travel memory: 0.721 AUROC. LOF: 0.839, across 522 compatible cuts from 21 knives. |

The cutting monitor does not beat every baseline. It still misses discrepancies
and raises false alarms. Simulation results use known state and synthetic
materials; they do not establish real-robot safety or research novelty.

[Planning results](docs/ANCHORED_MODEL_RESULTS.md) |
[Cutting results](docs/EXTERNAL_MONITOR_RESULTS.md) |
[Mechanics](docs/METHODS.md) | [Model design](docs/WORLD_MODEL_DESIGN.md)

**Run Locally**
Tested on Apple Silicon with Python 3.12, Rust/Cargo, `uv`, CMake, SWIG and Homebrew
`libomp`. The bootstrap builds the pinned native dependencies inside this folder.

```sh
python3.12 scripts/bootstrap.py
.venv/bin/python -m recoverlab experiment --config configs/pilot.json --output runs/my-pilot
.venv/bin/python -m recoverlab replay runs/my-pilot --scenario test-000
```

Open the replay HTML directly in a browser. Completed runs cannot be overwritten.
Large datasets, models and build files stay local. Compact results and checks are
in `results/`; the experiment history is in [the work log](docs/WORK_LOG.md).

[Setup, cutting-data downloads and tests](docs/RUNNING.md)

[Data and software notices](NOTICE.md)

[Labeled replays and comparison plot](docs/media/README.md)
