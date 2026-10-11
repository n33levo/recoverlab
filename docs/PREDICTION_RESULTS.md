# Recursive prediction and external decision results

Later correction: the Rapier training candidates used serialization-based
branches, which can differ from execution after tearing. Recorded drift remains
reconstructible, but those candidate labels must not be assumed faithful.
See the [corrected damage study](DAMAGE_MODEL_RESULTS.md). The independently
recorded DiSECt evaluation is unaffected; numerical records are unchanged.

## What ran

Both evaluations completed from clean source `b269292`, using the settings fixed
in [the protocol](PREDICTION_PROTOCOL.md). Original experiments remain intact.
No hyperparameters, train/test membership, thresholds, or scoring rules were
changed after these results appeared.

The new [reduced-state world model](../src/recoverlab/world_model.py) predicts
22 dynamic quantities and recursively feeds its own predictions into subsequent
steps. Known gripper commands update deterministically. This supplies a real
multi-step prediction test beyond the earlier five-target action-ranking model.

The external benchmark evaluates causal force forecasting and continue/stop
suggestions on [DiSECt's published LS-DYNA records](https://github.com/NVlabs/DiSECt/blob/ff90165070335bb8033000373d2d20c6aac13edd/dataset/README.md).
The existing RecoverLab force-threshold rule is reused. The data does not contain
retainer extraction or outcomes after changed knife motions, so this is a
decision-component benchmark, not a transferred gripper-controller trial.

Retained [evidence](../results/prediction-01/README.md) includes original force
CSV bytes, prediction/target values, every decision and drift window, manifests,
source hashes, and failed cases. Models remain locally in `runs/prediction-01/`.
Physical trials: zero.

## Rapier drift

Replayed and verified all 360 controller episodes on 36 held-out scenarios,
across three separately trained seeds. Training collections passed their cached
checksums and split-membership checks; local test episodes match the frozen
archives. The source worker was selected by SHA-256 and its replayed state
matched the recorded force, shape, pose, connectivity, time, and outcomes.

There are 9,406 supported start/horizon windows and 37,624 method/window records,
not that many independent tasks. Errors are averaged within each seed/scenario,
then across scenarios. Controllers and budgets share task identities.

For comparable horizon curves, the common-start view contains 889 starts from
317 sufficiently long episodes, with all 36 scenarios represented. The 43
shorter episodes are excluded only from that matched view. The all-start view
retains every supported endpoint, including stops and violations.

| Horizon (actions) | Recursive position error (mm) | Constant velocity (mm) | Persistence (mm) | Observed-state one step (mm) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 3.92 | 28.97 | 38.64 | 3.92 |
| 2 | 7.76 | 56.28 | 73.08 | 4.02 |
| 4 | 15.93 | 111.02 | 141.55 | 4.35 |
| 8 | 30.23 | 219.81 | 278.69 | 3.80 |

These are common-start, task-averaged endpoint errors. Recursive position
prediction outperforms the two simple baselines here, but error accumulates.
The observed-state comparator receives the true state immediately before the
endpoint prediction; it is an observation-refresh diagnostic, not an equivalent
open-loop method or a demonstrated new closed-loop controller.

| Horizon | Recursive load MAE (N) | Persistence load MAE (N) | Recursive attachment Brier | Observed-state attachment Brier |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.86 | 2.29 | 0.055 | 0.055 |
| 2 | 1.54 | 3.75 | 0.126 | 0.089 |
| 4 | 3.06 | 4.75 | 0.269 | 0.070 |
| 8 | 3.40 | 3.39 | 0.179 | 0.057 |

At eight actions, load prediction is slightly worse than persistence. Shape
summary MAE is 48.83 mm and attachment-mask accuracy is 55.8% for the recursive
model. Do not claim uniformly accurate state prediction or use these numbers
as a force-safety guarantee. Attachment scores are bounded estimates, not
calibrated probabilities. Brier error need not grow monotonically: many later
states have both attachments detached.
The reference load remains an impulse-based synthetic estimate with the
timestep sensitivity recorded in `VALIDATION_RESULTS.md`; worker agreement
does not establish physical force calibration.

At four actions, windows crossing a scheduled cut have attachment Brier error
0.320 and mask accuracy 22.3%, versus 0.035 and 92.7% for the observed-state
one-step comparator. The model does not receive the future external blade
schedule. This quantifies a disturbance it cannot reliably foresee; it does
not establish prediction of unknown interventions.

Actions in each forecast are the known recorded action sequence. That sequence
was originally chosen using simulator feedback. The evaluation measures dynamics
conditioned on those actions, not planning them in advance. The model predicts
reduced dynamic quantities, not full mesh geometry, terminal flags, or exact
partial-action termination time. Nominal gripper updates use a full action's
duration. Copied metadata flags in forecast dictionaries are not interpreted as
predicted simulator outcomes. No forecast is scored past the recorded endpoint.

## DiSECt forecasts

Five entire cylinder/cucumber recordings are held out one at a time. Each fold
uses three other speeds for training and one for calibration. Four additional
material/shape recordings are never used for fitting or calibration and form
the separate transfer set. No random sample-level split is used.

Forecast labels cover the first native sample at or after 50 ms, approximately
50.6 ms in the inspected recordings. Exact target timestamps are retained.
Inputs use current and past observations only, with last-observation lookup and
the actual age of lagged samples. The learned peak is projected to be at least
the currently observed force.

| Cohort | Recordings | Forecast windows | Learned endpoint MAE (N) | Linear endpoint MAE (N) | Learned peak MAE (N) | Linear peak MAE (N) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Held-out velocity | 5 | 502 | 2.54 | 7.91 | 1.88 | 5.10 |
| New material/shape | 4 | 384 | 4.58 | 8.64 | 3.06 | 5.98 |

Errors are averaged per recording before averaging recordings. Active-load
errors are retained separately so approach intervals with near-zero load are
visible in the accounting. These nine correlated simulation records are not
population-level evidence or real force-sensor trials.

## Stop suggestions

Each record is tested at configured limits 40, 60, and 80 N, giving 27 cases.
Twenty-three logged continuations exceed their configured limit; four do not.
First suggestions are scored using exact recorded crossing times, including
crossings between the roughly 10 ms decision instants.

| Method | Early warnings | Late warnings | Missed crossings | False stops | No crossing / no stop |
| --- | ---: | ---: | ---: | ---: | ---: |
| Existing 80% threshold | 23 | 0 | 0 | 3 | 1 |
| Trigger at limit | 0 | 21 | 2 | 0 | 4 |
| Linear forecast + margin | 23 | 0 | 0 | 4 | 0 |
| Learned forecast + margin | 23 | 0 | 0 | 3 | 1 |

The learned guard improves forecasting but does not improve these warning/false
stop counts over the conservative 80% threshold. It suggests stopping later:

| Cohort | Threshold mean recorded fraction | Learned mean recorded fraction | Threshold early-warning lead (ms) | Learned early-warning lead (ms) |
| --- | ---: | ---: | ---: | ---: |
| Held-out velocity | 65.3% | 68.5% | 95.0 | 65.4 |
| New material/shape | 60.4% | 65.2% | 133.8 | 70.0 |

Fractions include all cases; cases with no stop suggestion use a fraction of one.
Leads average only
early-warning cases. Later suggestions preserve more logged progress but allow
less warning time. The dataset gives no stopping dynamics with which to decide
whether that tradeoff is desirable on a robot. The calibration residual margin
is a heuristic from one other recording, not a safety bound.

End-of-recording decisions with incomplete forecast support use the existing
reactive rule and are counted in each detailed case. All policies are queried
on logged states for diagnostics; only their first stop suggestion defines the
case result. Continued force after that suggestion is retrospective ground truth,
not a simulation of the robot ignoring or executing a stop. No early stop is
labeled a completed cut, no braking behavior is invented, and no avoidance of
physical force violations is claimed.

## Verification and reproduction

Tests prove causal prefix behavior, actual-age slopes, whole-recording split
separation, full forecast support, known-limit handling, recursive model inputs,
physical metric units, and exact known-command agreement with the worker.
Evidence tests recompute errors from retained prediction/target pairs and stop
scores from SHA-verified original CSV bytes. Existing suites still pass.

Final checks: 95 Python tests and 4 Rust tests pass. Strict Clippy, Rust format,
Ruff lint/format, source/evidence/model checksums, and whitespace checks pass.
The new gallery passes desktop 1440x900 and narrow 390x844 checks: all five images
load with labels, all ten GIF frames are present and nonblank, animation changes
visible pixels, links resolve, and there are no errors, external requests, or
horizontal overflow. The original eleven-image/six-GIF gallery also passes again.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m recoverlab evaluate-prediction runs/validation-02 --output runs/prediction-new
.venv/bin/python scripts/render_prediction_results.py runs/prediction-new --output .scratch/prediction-new
```

The numeric evaluation and models use frozen source `b269292`. Later renderer
changes add readable angle-error labels, keep the force-limit line in range,
and record renderer provenance; they do not alter evaluation results. Figures,
PDFs, the pose/load comparison GIF, and the offline gallery remain in `.scratch/`.

For the original outputs, verify `results/prediction-01/SHA256SUMS` from the
repository root. Model binaries and detailed local run files have separate
checksums. Completed evaluation and capture directories cannot be overwritten.

This makes the benchmark and its claims reviewable. It does not establish a
new robotics method, a multimodal foundation model, an operational force safety
case, or physical deployment readiness. The next model change should be chosen
from calibration-only evidence and evaluated on a fresh frozen test split.
