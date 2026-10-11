# Exact First-Action Guard

The frozen `anchored-01` comparison exposed a real regression: on seed 809,
test-008, the anchored planner predicted an upper load ratio of 0.794, below the
unchanged 0.8 verification trigger, then executed a pull reaching 1.067. The
calibrated empirical margin is not a guarantee. Preserve that failed experiment.

## Correction

Keep existing learned ranking, trigger thresholds, calibration, and progressive
candidate policy. Use exact shared-prefix simulation in each verification batch.
If the trigger would skip verification, simulate the selected first action anyway.
Do not execute it if it violates the configured limit. Try ranked batches of three
and widen up to the original eleven sequences, or stop if no safe continuation is
found. Never execute an unchecked moving action.

The maximum logical budget is twelve: one guard plus eleven fallback candidates.
Sharing is request-local, not across separate batches. This requires some extra
work on low-risk decisions and does not establish hardware braking safety.
Previously verified choices and safe quiet-trigger choices remain unchanged.

## Fresh Comparison

Freeze before evaluation: scenario/model pairs (1103,307) and (1217,401), twelve
tasks each, hidden cut times 4/6/9, unchanged geometry/material distributions.
Do not refit either model or adjust any threshold. Use original progressive,
guarded original-model shared verification, guarded anchored-model shared
verification, and exact shared full search. Rotate execution order per task.

Measure actual success/violations/stops, unique solver ticks, logical candidates,
end-to-end decision latency, guard calls, and blocked unsafe choices. Independently
recompute every decision from the fixed models, replay every action, and compare
chosen first-action predictions to execution. Require checksum and clean-source
provenance. The 48 earlier tasks are development evidence now, not a fresh test
of the guard. Neither the old nor the new result may be rewritten.

Oracle connectivity, synthetic forces/materials, zero gravity, and absence of
contact jamming/regrasping remain unchanged. No physical trial or novelty claim.
