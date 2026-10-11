# Frozen prediction and decision evaluation

This protocol and `configs/prediction-evaluation.json` are written before fitting
the new models or reading their evaluation results. Earlier source recordings
have been visualized and analyzed; these are model-fitting holdouts, not a claim
that nobody has previously seen the recordings. Physical trials: zero.

## Rapier prediction drift

Reuse the three fixed train/calibration/test splits of `validation-02`. Every
model fits only that seed's training transitions. Check cached collection hashes
and split membership first. Never pool held-out observations into fitting.

The original five-target model cannot update all the inputs required for its
next prediction. Add a separate reduced-state transition model with the existing
64-tree ExtraTrees architecture. Its predicted state contains component pose,
velocity, load, ten shape summaries, attachment probabilities, and torn-cell
count. It predicts normalized deltas for continuous state and next attachment
probabilities. Known commanded gripper motions update deterministically.

The model does not see future blade interventions, future observations, material
stiffness, or tear thresholds. It rolls forward using its own predicted state.
Nonnegative loads, irreversible attachment loss, and nondecreasing torn-cell
count are explicit projections, not separately learned successes. This is a
compact state dynamics model, not image/video generation or a full mesh model.

Evaluate every supported window of all 360 saved controller episodes on the
36 distinct test scenarios, at horizons 1, 2, 4, and 8 actions. Include stop
actions as known no-motion termination commands. Do not generate predictions
beyond the recorded terminal state. Report endpoint pose error in millimeters,
load error in newtons, shape-summary error in millimeters, attachment Brier
error/mask accuracy, and torn-cell error.

Compare recursive prediction with persistence, constant-velocity prediction,
and one-step prediction supplied the true immediately preceding state. Label
the last comparator as observation-conditioned, never as a recursive rollout.
Do not provide the nominally recursive model with measured future gripper poses,
clock values, or connectivity.

Retain every evaluated window and count available windows/episodes/scenarios
at each horizon. Longer horizons select longer surviving recordings; also
report a common-start subset supporting all eight future actions. Average
windows within each seed/scenario before the overall mean so long episodes do
not become independent task evidence. Per-seed results remain available.

Separate windows crossing a scheduled cut, windows after one, and other windows.
The unseen external blade event is an unmodeled disturbance; its error is not
silently discarded or interpreted as foreseeable material fracture. Replay
every source trajectory against its exact worker before using it as ground truth.

## DiSECt decision benchmark

The published files contain constant-speed knife recordings, not retainer
extraction trajectories or outcomes after arbitrary new actions. Evaluate a
causal continue/stop *suggestion* adapter, not counterfactual cutting physics.
The existing force-threshold rule is reused unchanged as a baseline.

For the five cylinder/cucumber speeds, use leave-one-recording-out evaluation.
The next speed in the ordered list is the calibration recording; the remaining
three are training recordings. No samples from a test recording enter fitting
or calibration. The four other imported material/shape recordings are a
separate transfer test, using train speeds 35/50/65 and calibration speed 45.
They are never used to tune the cylinder model.

At each observed sample selected by a 10 ms decision cadence, model features
use current force, past force at 10/20 ms lags, elapsed time, commanded knife
travel, and the documented constant speed. Past values use last-observation
lookup, not interpolation from a later measurement. A fixed model forecasts
the endpoint force and maximum logged force over the next 50 ms. Future values
are training/scoring labels only. Forecasts without a complete future interval
are excluded and counted; end-of-recording decisions use the reactive rule.

Compare current-load threshold at 80% of the configured limit, a trigger at the
limit, a causal linear-trend forecast, and the learned peak forecast. Linear
and learned forecasts each receive a 95th-percentile residual margin from the
one calibration recording. This is a heuristic, not a conformal or safety bound.
Use fixed force limits 40, 60, and 80 N.

Forecast peak is projected to be at least the currently observed force; a known
limit crossing cannot be overridden by a lower model prediction. Linear slope
uses the actual age of the past sample, not an assumed perfectly uniform clock.
The future target is the first published sample at or after 50 ms; its exact
timestamp is retained. No force between native samples is invented.

Report force/peak errors and first stop-suggestion times, first logged threshold
crossings, signed warning lead time, missed/late warnings, false stops on records
that never cross, and fraction of recorded motion completed at the suggestion.
Do not call an early stop a successful cut. Logs after a suggested stop are used
only for retrospective scoring. They cannot establish the forces after actual
braking, completed cutting under a changed policy, or extraction success.

There are nine distinct source recordings and 27 recording/limit cases;
repeated policies and thousands of time samples do not increase that count.
Several records share geometry and material, so they are not independent random
trials and do not support a population-level statistical claim.
Retain all decisions, all exclusions, train/calibration/test IDs, data hashes,
model settings, units, latency measurements, and negative results.

## Outputs

Source and compact evidence remain in Git inside RecoverLab. Models, detailed
prediction arrays, labeled PNG/PDF figures, and replay-derived GIFs remain in
local ignored `runs/` and `.scratch/`. Existing studies are immutable. No PR or
remote publication is part of this work.
