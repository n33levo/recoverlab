# Frozen evidence

See [interpretation and limitations](../../docs/RESULTS.md) before citing these
results. The benchmark source is commit `238c9f5`; subsequent replay rendering
changes do not alter its simulation or controller outcomes.

- `manifest.json`: settings, source state, dependency revisions, binary hashes.
- `summary.json`, `model.json`: all controller and model metrics.
- `episodes.json.gz`: losslessly compressed histories for all 180 episodes.
- `scenarios.json`, `collection-*.json`: disjoint definitions and teacher outcomes.
- `invalidation-audit.json`: every eligible and excluded paired intervention.
- `run.log`: captured experiment output, including failed controller outcomes.
- `replay-*.png`: success, force violation, and stop examples, not aggregate evidence.
- `browser-checks/`: success replay in desktop and narrow Chrome viewports.
- `browser-checks-failure/`: force-violation replay in the same viewports.

The full local run, Arrow tables, trained model, and offline interactive HTML
remain in `runs/benchmark-01/`. Large generated artifacts are not Git inputs.
The source and pinned configuration regenerate a fresh experiment; archived
worker hashes prevent silently replaying old data with different physics.

From the repository root:

```sh
shasum -a 256 -c results/benchmark-01/SHA256SUMS
OMP_NUM_THREADS=1 .venv/bin/pytest -q tests/test_results.py
```

The checksum file covers result data and images. The test recomputes summary
metrics from every episode and verifies their terminal states.
