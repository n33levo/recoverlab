# Laptop validation results

Later correction: this run used serialization-based physics branches, which
can differ from execution after tearing. Recorded outcomes remain replayable,
but speculative verification must not be assumed faithful. See the
[corrected damage study](DAMAGE_MODEL_RESULTS.md). Numerical records are unchanged.

## Conclusion

The local simulation pipeline runs end to end. Worker failure handling, damage
after earlier tearing, interrupted-run recovery, cache integrity, and empty
retrieval memories now have regression coverage. Training avoids loading unused
observation columns. All four episode outcomes have verified offline replays.

This is simulation evidence, not physical validation. The user has no robot or
recorded physical experiments. External manipulation datasets were assessed in
the [validation protocol](VALIDATION_PLAN.md); none was substituted for missing
fracture and force ground truth. Physical trials: **zero**.

The research result is still mixed. Exact-connectivity filtering gains one
success over ordinary retrieval at each budget in this study, but simulator-only
planning succeeds more often. The [first frozen study](RESULTS.md) found a loss
from filtering. Neither study establishes a general recovery advantage, safety,
statistical significance, or novelty.

## Reproducibility

- Frozen simulation source: `6f9eb63eb2dd9b77947f3ff9fe45ddf1a5a53c74`, clean.
- Three separately trained seeds: 97, 131, 173. Each has 12 training, 4 calibration,
  and 12 test scenarios, with disjoint length sets across splits.
- Five controllers, budgets one and three: 360 episodes on **36 distinct test
  scenarios**, not 360 independent tasks.
- Apple M1, macOS 26.2, Python 3.12.13; one-thread numerical settings.
- Worker SHA-256: `fcfe450e9f9b499b0498ecdbd743fd2a2f2be7490fbd9bec18e20172d86810e2`.
- The subsequent training projection and protocol measurements use clean commit
  `b8e14c0`. The worker is unchanged. Refitting all three models gives exactly
  equal predictions on all 3,125 held-out transitions and identical calibration
  margins. This equivalence check is not a second closed-loop benchmark.

See the [retained evidence](../results/validation-02/README.md) for manifests,
raw histories, measurements, screenshots, and checksum verification. Full Arrow
data, trained models, and interactive HTML remain locally in
`runs/validation-02/`. The original experiment is preserved unchanged.

## Closed-loop outcomes

Every row has the same 36 scenarios. Stop and timeout are unsuccessful outcomes.
Budget is the maximum number of two-action rollouts per decision, not equal
total computation per episode. The threshold controller performs no rollouts.

| Budget | Controller | Success | Force violation | Stop | Timeout | Mean episode ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Force threshold | 26 | 2 | 8 | 0 | 118.6 |
| 1 | Simulator | 32 | 0 | 4 | 0 | 548.9 |
| 1 | Learned | 29 | 0 | 7 | 0 | 395.1 |
| 1 | Retrieval | 30 | 0 | 6 | 0 | 389.2 |
| 1 | Compatible retrieval | 31 | 0 | 5 | 0 | 367.0 |
| 3 | Force threshold | 26 | 2 | 8 | 0 | 119.7 |
| 3 | Simulator | 35 | 0 | 1 | 0 | 1104.1 |
| 3 | Learned | 31 | 0 | 4 | 1 | 940.1 |
| 3 | Retrieval | 32 | 0 | 4 | 0 | 884.4 |
| 3 | Compatible retrieval | 33 | 0 | 3 | 0 | 882.8 |

Exact-mask gating removes 111 mismatched retrieval returns at budget one and
344 at budget three, by construction. These are repeated returns, not distinct
unsafe plans. No planning controller violated the sampled load limit in this
study; this does not guarantee that it never will. Earlier experiments contain
such failures and remain part of the record.

Episode timings include planning and executed simulation. Controllers terminate
at different times and perform different total work. Do not interpret the table
as isolated library speedups or real-robot execution times.

## Damage audit

Across 72 paired interventions, all 72 quantized descriptors remained identical
immediately after a cut. Three previously best short plans became force-violating
and 15 became suboptimal. All three unsafe cases occurred in seed 173; per-seed
counts and every intervention are retained.

This supports the motivating ambiguity: an unchanged descriptor can conceal a
change in action consequences. It does not show that exact-mask retrieval
prevents those failures. The two cuts per scenario are correlated, and the audit
uses known simulator state and a fixed short candidate set.

## Stress and discretization

All **72 stress cases passed software invariants**, covering 901 executed
actions. Task outcomes were 30 successful extractions, 28 force violations, and
14 timeouts. These are not 72 successful extractions. Checks cover finite state,
mass and topology consistency, irreversible connectivity, snapshot restoration,
independent speculative branches, time, and terminal-state consistency.

Median measured step wall time was 10.78 ms; p95 was 40.77 ms. This includes IPC
and executed physics, excludes initialization and the initial snapshot probe,
and is not an isolated tearing benchmark.

Two intact loading cases ran for equal command duration at 1/120, 1/240, and
1/480 second timesteps. Relative to the finest discretization:

| Length (m) | Timestep | Position difference (m) | Load difference (N) |
| --- | --- | ---: | ---: |
| 0.6 | 1/120 | 0.00006058 | 1.7403 |
| 0.6 | 1/240 | 0.00001100 | 0.4866 |
| 0.9 | 1/120 | 0.00002766 | 1.7222 |
| 0.9 | 1/240 | 0.00000471 | 0.5215 |

Connectivity agrees in these cases. At the default timestep, load differs by
approximately 11.4% and 16.1% from the finest result. This is a material numerical
limitation, not proof of physical accuracy or convergence. No safety margin is
derived from these two samples. The load remains an impulse-based attachment
estimate that can miss transients inside unsampled solver substeps.

## Measured optimizations

Measurements alternate comparison order, exclude two warmup rounds, retain 40
timings, and check output equality. They are local microbenchmarks, not hardware
claims or a product of speedups.

| Worker observation | Previous client median ms | Current client median ms |
| --- | ---: | ---: |
| Compact state | 0.3147 | 0.0317 |
| Geometry | 4.8719 | 0.2700 |

Both clients used the identical current worker. The previous client is loaded
from local commit `549d468`. Chunked reads replace byte-at-a-time reads; the
same change also enforces a complete-request deadline.

| 128-row read | Patched gather only ms | Patched read + format ms | Row-slice reference read + format ms |
| --- | ---: | ---: | ---: |
| Full transition record | 1.1546 | 1.7018 | 4.6746 |
| Training features and targets | 0.1486 | 0.2509 | 0.3284 |

Projecting training columns reduces patched read-and-format time by about 6.8x
in this test. It is not a measured 6.8x training or episode speedup. The reference
builds 128 row slices; patched gathering produces one batch. Raw slicing alone
is faster (0.1673 ms full, 0.0943 ms projected), so the gain depends on downstream
formatting. The original gather-only measurement is also retained, including
its unfavorable patched timing. The reference is explicit local code, not a
separate upstream installation. No isolated Rapier speedup is claimed.

## Verification

Final suite outputs are retained in `results/validation-02/verification/`.

- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/pytest -q`: 75 passed.
- `cargo test --release --locked`: 4 passed.
- `cargo clippy --all-targets --locked -- -D warnings`: passed.
- `cargo fmt --check`: passed.
- `.venv/bin/ruff check src tests scripts`: passed.
- `.venv/bin/ruff format --check src tests scripts`: 26 files already formatted.
- `git diff --check`: passed.

The replay checks cover success, force violation, stop, and timeout in desktop
1440x900 and narrow 390x844 Chrome viewports: visible WebGL geometry, framing,
frame changes, Play/Pause, no JavaScript errors, no network requests, and no
horizontal overflow. An original-study replay also passed numeric state checks
using its archived worker despite the newer current executable.

To reproduce the study in a fresh directory:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/run_validation.py --output runs/validation-new
```

The separate optimization checks, using retained local training data:

```sh
OMP_NUM_THREADS=1 .venv/bin/python scripts/verify_training_projection.py runs/validation-02 --output runs/projection-new.json
.venv/bin/python scripts/benchmark_protocol.py --output runs/protocol-new.json
.venv/bin/python -m recoverlab benchmark-replay runs/validation-02/seed-97/transitions-train --output runs/gather-new.json
.venv/bin/python -m recoverlab benchmark-replay runs/validation-02/seed-97/transitions-train --training-only --output runs/gather-training-new.json
```

## Remaining boundaries

The software baseline and laptop validation are complete for this fixture.
There is still no contact-induced jamming, gravity, true regrasp, partial-state
perception, calibrated material law, or physical robot test. The task ultimately
requires both retainers to break. A load-bearing support task with verified
contact and plan-specific prerequisites is a separate research experiment, not
an already implemented feature. Stronger controllers must improve on the saved
baselines without tuning against these test outcomes.
