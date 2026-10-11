# First frozen experiment

Later correction: this run used serialization-based physics branches, which
can differ from execution after tearing. Recorded outcomes remain replayable,
but speculative verification must not be assumed faithful. See the
[corrected damage study](DAMAGE_MODEL_RESULTS.md). Numerical records are unchanged.

## Conclusion

The end-to-end system runs, but this experiment does **not** establish a recovery
advantage for connectivity-gated retrieval. At budget three, ordinary retrieval
and model-ranked planning succeed on 18/18 scenarios; the gated controller
succeeds on 17/18. Rejecting a different connectivity mask is not the same as
rejecting a physically unusable plan.

Treat RecoverLab as a tested research baseline, not a validated new robotics
method. No claim of real-world safety, statistical significance, or novelty is
supported by these results.

## Setup

- Frozen source: `238c9f52e9a2990bbb9dfaa0f1c23f2a8fe0a082`, clean when launched.
- Configuration: `configs/benchmark.json`, seed 43; development used seed 17.
- Apple M1, macOS 26.2, Python 3.12.13; CPU execution with one-thread numerical
  settings. Exact dependency and binary hashes are in the recorded manifest.
- 24 training, 6 calibration, 18 held-out test scenarios. There are 180 controller
  episodes, but only 18 distinct test scenarios, not 180 independent tasks.
- 1,940 training transitions and 175 successful training continuations.
- Budget is the maximum number of two-action rollouts per decision. Actual
  episode lengths and physics steps differ and are retained in the raw results.
- All three patched dependencies were built or installed from checksum-pinned
  sources inside this repository. No public repository was changed.

The complete [summary](../results/benchmark-01/summary.json),
[manifest](../results/benchmark-01/manifest.json), and compressed
[episode histories](../results/benchmark-01/episodes.json.gz) are retained.
Later changes to replay rendering and documentation did not change the frozen
worker, controllers, model, scenario definitions, or recorded outcomes.

## Closed-loop outcomes

Every row uses the same 18 test scenarios. Stop is an unsuccessful termination,
not an extraction. There were no timeouts.

| Budget | Controller | Success | Force violation | Stop | Mean episode ms |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Force threshold | 17 | 0 | 1 | 145.2 |
| 1 | Simulator | 16 | 0 | 2 | 515.7 |
| 1 | Learned | 15 | 0 | 3 | 389.1 |
| 1 | Retrieval | 17 | 1 | 0 | 426.6 |
| 1 | Compatible retrieval | 17 | 1 | 0 | 455.5 |
| 3 | Force threshold | 17 | 0 | 1 | 141.1 |
| 3 | Simulator | 17 | 0 | 1 | 1093.0 |
| 3 | Learned | 18 | 0 | 0 | 1013.9 |
| 3 | Retrieval | 18 | 0 | 0 | 1109.6 |
| 3 | Compatible retrieval | 17 | 0 | 1 | 1083.0 |

Ordinary retrieval returned 38 mismatched-mask continuations at budget one and
192 at budget three. Gating reduced both counts to zero, by construction. These
are repeated retrieval events, not distinct unsafe plans. Gating did not improve
success or force violations and lost one success (`test-012`) at budget three.
Both retrieval variants violated the load budget on `test-013` at budget one.
The threshold baseline already performs strongly on this fixture.

Timing includes model/retrieval overhead and speculative physics. These are
single-run observations on one laptop, not component speedup measurements.
Different episode lengths mean the rows are not equal-total-work comparisons.
The zero-rollout threshold controller is intentionally a cheaper baseline.

## Did damage invalidate plans?

The [paired audit](../results/benchmark-01/invalidation-audit.json) applied either
left or right damage after two fixed preparatory pulls. Sixteen of eighteen
scenarios still had both attachments and were eligible, giving 32 paired tests.
Two scenarios were already disconnected or terminal and were excluded.

All 32 pairs had identical quantized descriptors immediately before and after
the cut. In five pairs, the previously best plan became suboptimal under the
existing short-horizon cost. In zero pairs did that plan become force-violating.
The two cuts per scenario are correlated; this is not 32 independent tasks.
This supports observation aliasing and changed action ranking, **not** the
stronger hypothesis of preventing newly dangerous remembered plans.

## Predictive model

Held-out teacher trajectories supplied 1,551 candidate transitions. Errors below
are mean absolute errors; the connection and tear targets are binary labels.

| Target | Learned model | Persistence baseline |
| --- | ---: | ---: |
| Load / force budget | 0.0869 | 0.0932 |
| Vertical movement (m) | 0.0031 | 0.0328 |
| Left connection | 0.0632 | 0.0522 |
| Right connection | 0.0902 | 0.0825 |
| New tear | 0.3478 | 0.4197 |

Motion prediction improves over persistence; connection prediction does not.
The calibration-derived upper load margin covered 92.5% of test transitions.
It is not a safety bound or a promised 95% coverage guarantee.

## Verification

- `cargo test --release --locked`: 3 passed.
- `cargo clippy --all-targets --locked -- -D warnings`: passed.
- `cargo fmt --check`: passed.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/pytest -q`: 29 passed,
  including collection, training, all controllers, HTML/PNG replay export, and
  independent recomputation of the frozen summary from all retained episodes.
- Ruff lint and format checks: passed.
- Browser verification uses actual Chrome WebGL rendering, desktop 1440x900 and
  narrow 390x844, pixel-level geometry/framing checks, animation, and Play/Pause.
  Screenshots and exact checks are retained alongside the results.
- FAISS byte distances match an integer oracle at dimensions 16, 33,040, and
  65,536. The application uses only 16 meaningful components.
- A 128-row shuffled read of the actual training table returned one Arrow batch,
  117,579 bytes total, exercising the compact gather path. Large geometry and
  full simulator snapshots are not embedded in replay rows.

No upstream-versus-patched speedup experiment has been run in RecoverLab. No
component speedup, isolated tearing latency, or real-world safety is claimed.

## Next experiment

The present task ultimately requires both retainers to break, has no gravity or
contact-induced jamming, and uses known simulator state. Those simplifications
can make damage helpful rather than hazardous. More tuning of the test set would
not establish the intended hypothesis.

Before training a more complex controller, build a separate fixture where a
support must remain attached until a new load-bearing grasp is established.
Add gravity and verified contact mechanics, then demonstrate a deterministic
paired case where damage changes an otherwise successful plan into a failed
one. Derive plan-specific support prerequisites; do not equate an entire matching
graph with feasibility. Keep this first benchmark intact as the negative control.

Only then freeze a fresh scenario split and compare prerequisite-aware retrieval,
ordinary retrieval, exact-mask filtering, and simulator planning. Partial
observations and calibrated physical data come afterward. Diverse UMI is a
candidate for failure/recovery observations, subject to schema and license
inspection; it does not supply verified force or connectivity labels here.
