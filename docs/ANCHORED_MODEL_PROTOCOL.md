# Anchored Response and Exact Prefix Sharing

Frozen before the new evaluation. Earlier studies remain unchanged, including
their failures. No force threshold, success rule, sequence cost, or metric changes.

## Changes

- Predict absolute payload offset relative to the executed gripper, rather than
  recursively adding learned pose corrections. Predict partial command execution
  separately when an estimated force violation interrupts motion.
- Use currently observed fragmentation count and peak load as additional causal
  features. Predict the next count and propagate it through binary topology modes.
  Hidden blade timing and future geometry are not features. Estimated terminal
  events remain absorbing; do not suppress failures to improve drift scores.
- Evaluate all eleven existing two-action sequences using a request-local prefix
  tree. Reuse complete in-memory worlds, not rounded observations or serialization.
  Preserve candidate order and terminal prefixes. Do not cache across decisions.
  Candidate coverage is unchanged; only unique simulation work is reduced.

Training diagnostics exposed an important distinction: the maximum payload offset
relative to a nominal gripper endpoint was 28.9 mm, but only 2.6 mm relative to the
executed endpoint. Early force stops caused the discrepancy. This informed the
target design, not a change to the evaluation metric.

## Data and Comparisons

Reuse only the checksum-verified training/calibration splits of `damage-02`
(model seeds 307 and 401). No refitting on old or new test trajectories. Keep the
same 64 trees, depth 16, minimum leaf size 3, 90th-percentile scenario calibration,
verification triggers, three-candidate shortlist, and eleven canonical sequences.

Fresh scenario/model pairs: (701,307), (809,401), (907,307), (1009,401), twelve
tasks each. Keep existing held-out geometries/material distributions. Hidden cuts
use previously unevaluated action times 4, 6, and 9. Freeze all settings before
running these 48 tasks. Never reuse completed output directories.

Compare full independent physics, exact shared-prefix physics, old progressive
verification, anchored progressive verification, old model-only branching, and
anchored model-only branching. Rotate controller execution order across tasks.
Full-search paths supply held-out drift truth for every predictor on identical
windows at horizons 1, 2, 4, and 8. Report both all windows and common eight-step
starts, plus the existing attachment Brier/load/pose/shape errors.

## Acceptance and Interpretation

Exact search must reproduce all independent candidate observations, transitions,
selected actions, executed states, and outcomes. Count actual unique solver ticks
separately from logical candidate ticks. Measure end-to-end decision latency;
fewer ticks alone do not establish a speedup. All eleven candidates are still
considered. The simulator optimization is not evidence of learned-model quality.

Require checksums, clean-source provenance, independent full episode replay,
per-decision candidate equivalence, error/summary recomputation, and source tests.
Report every controller's violations/stops, including unfavorable comparisons.
Forecast windows from a task are correlated; they are not independent trials.

This remains an oracle-state, synthetic-load, zero-gravity simulator experiment.
It does not validate physical safety, learned perception, contact jamming,
regrasping, real materials, or research novelty. DiSECt's fixed cutting records
remain an external force-forecast check, not counterfactual gripper-control data.
