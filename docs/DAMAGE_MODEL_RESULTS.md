# Damage-aware world-model results

## What changed

Added command-relative continuous dynamics, separate irreversible attachment
futures, adaptive physics verification, and bounded widening when a verified
shortlist is unsafe. These are small reduced-state models, not video/foundation
models. See [design and research direction](WORLD_MODEL_DESIGN.md) and the
[frozen protocol and amendments](DAMAGE_MODEL_PROTOCOL.md).

The evaluation also found and fixed a real simulator branching defect. A
serialization-based speculative pull predicted 9.043 N and success, while
execution reached 12.590 N and violated its 11.132 N budget. In-memory forks
now retain the pending simulation state. The reproducer failed before the fix;
six Rust tests passed afterward, including 120 fork-versus-replay comparisons.

## Corrected model comparison

`damage-02`, source `5d723b7`, fresh seeds 307/401: 32 training, 16 calibration,
24 test scenarios. Seven controllers, 168 closed-loop episodes.

| Controller | Success | Violations | Stops | Physics branches |
| --- | ---: | ---: | ---: | ---: |
| Force threshold | 19/24 | 2 | 3 | 0 |
| Delta model | 20/24 | 3 | 1 | 0 |
| Command-relative model | 21/24 | 3 | 0 | 0 |
| Damage branches alone | 21/24 | 3 | 0 | 0 |
| Adaptive verification | 23/24 | 0 | 1 | 588 |
| Always verify three | 23/24 | 0 | 1 | 669 |
| Physics: all eleven | 24/24 | 0 | 0 | 2,464 |

Adaptive verification used 12.1% fewer physics branches than always verifying
three with the same task-level outcomes. It did not match full planning's
completion rate. Branching alone did not outperform the residual model in
completion/violation counts; adding verification did.

On common starts supporting eight actions, damage-branch load MAE was 1.85 N
versus 2.50 N for the delta model; attachment Brier error was 0.132 versus 0.158.
Its pose MAE was worse: 10.52 mm versus 1.11 mm. Command following achieved
0.42 mm without learning, exposing how easy component translation is here.
Early model-estimated terminal events contribute to long-horizon pose drift.
Neither this accuracy comparison nor the larger per-mode model capacity
establishes an independent architecture advantage.

The empirical load envelope covered 220/224 held-out teacher action loads
(98.2%), not every load. This is a shifted-geometry heuristic with only eight
calibration scenarios per seed, not a calibrated physical safety guarantee.

Independent audit reconstructed 2,528 prediction rows, replayed 192 episodes/
1,754 actions, and checked 641 executed verified first steps with zero mismatches.
Raw inputs, predictions, failures, outcomes, model hashes, and audit receipts:
[`results/damage-02/`](../results/damage-02/README.md).

## Fresh fallback comparison

`damage-03`, source `0159ad4`: 24 new test scenarios from seeds 503/601, using
the unchanged fitted/calibrated models 307/401. No refitting or threshold tuning.

| Controller | Success | Violations | Stops | Physics branches | Mean Decision (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adaptive verification | 21/24 | 0 | 3 | 543 | 85.9 |
| Progressive verification | 23/24 | 0 | 1 | 602 | 88.5 |
| Always verify three | 21/24 | 0 | 3 | 624 | 95.6 |
| Physics: all eleven | 24/24 | 0 | 0 | 2,453 | 311.5 |

The progressive controller widened four decisions and recovered two tasks
where the fixed shortlist stopped. Across these tasks it used 75.5% fewer
physics branches than full planning, but still missed one completion.
The worst-case decision budget is eleven, not three. Latencies are measurements
of these local implementations on an M1, not hardware-independent speedups.
Learned inference, batching, Python overhead, and verification are included.

Widening cannot undo a bad earlier choice. The remaining failure gets stranded
in a state with no safe continuation among the eleven considered two-action
sequences. Full planning takes a different earlier route. The original corrected
study's stranded state is also retained as a native-backed regression: widening
exhausts the list and stops rather than inventing a safe path.

## Interpretation

The useful result is a tested damage-aware surrogate/verifier pipeline with a
measured compute/completion tradeoff, plus a fixed ground-truth fidelity defect.
It is not evidence of a new foundation model, established novelty, or physical
robot safety. Plain learned control still violates sampled load limits.

The strongest next research question is predicting **future recovery viability**:
which early actions leave a feasible recovery after damage? A support-preservation
task with actual handoffs and partial observations is needed to test that,
because the current fixture has zero gravity, no contact jamming, no regrasp,
oracle connectivity, synthetic materials, and immediate simulated stops.

The initial `damage-01` run is preserved with its 100 verifier mismatches and
false-safe outcome. Older studies also used serialization-based candidates;
their recorded outcomes remain evidence of the original implementation, but
their speculative verifier must not be assumed to reproduce execution.
No earlier numerical artifact was overwritten. Physical trials: zero.

## Reproduce

```sh
OMP_NUM_THREADS=1 .venv/bin/python scripts/run_damage_study.py --config configs/damage-model-corrected.json --output runs/new-damage
.venv/bin/python scripts/audit_damage_study.py runs/new-damage --output runs/new-damage-audit.json --require-faithful-verifier
OMP_NUM_THREADS=1 .venv/bin/python scripts/run_progressive_study.py --parent runs/new-damage --output runs/new-progressive
.venv/bin/python scripts/audit_progressive_study.py runs/new-progressive --output runs/new-progressive-audit.json
```

Completed outputs are immutable. The progressive comparison verifies the parent
checksums and worker hash and uses its recorded models unchanged.

## Verification and visuals

Final checks passed: 119 Python tests, six Rust tests, strict Clippy, Rust
formatting, Ruff lint/format, and whitespace checks. The progressive audit
replayed all 96 episodes/860 actions and checked 800 executed verified first
steps with zero mismatches. There are no physical trial results.

The local gallery is `.scratch/damage-04/index.html`: three PNG/PDF figures and
a ten-frame GIF from actual, replay-checked Rapier geometry with separately
labeled one-action model forecasts. Rendering started from clean source
`90d24f4`. Desktop 1440x900 and narrow 390x844 checks passed: four labeled images,
all GIF frames retained and nonblank, visible animation, valid local links,
no horizontal overflow, browser errors, or network requests. Numeric results
are untouched by rendering. Receipts are in
`results/damage-03/verification/`; large local media remain ignored by Git.
