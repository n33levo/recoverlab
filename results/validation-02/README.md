# Simulation validation evidence

Read [results and limits](../../docs/VALIDATION_RESULTS.md) before citing numbers.
All data is simulated. Physical trials: zero. No remote is configured.

- `summary.json`, `config.json`: pooled outcomes and frozen suite settings.
- `seed-*/`: all three manifests, summaries, model metrics, scenarios, collection
  metadata, cache checksums, paired audits, and losslessly compressed episode
  histories. All 360 episodes are retained, including failures and stops.
- `stress/`: all 72 cases, their settings and final states, timestep sensitivity,
  performance samples, and source provenance.
- `replay-benchmark.json`: original gather-only comparison, including the slower
  patched result. `gather-full.json` and `gather-training.json` additionally
  measure downstream formatting and the training column projection.
- `protocol-benchmark.json`: historical and current clients with the same worker.
- `projection-equivalence.json`: all 3,125 held-out model predictions agree after
  training column projection; calibration margins agree exactly too.
- `browser-*/`: Chrome checks and first/final screenshots at two viewport sizes.
- `verification/`: final command output. `run.log`: full study output.

The study ran from clean commit `6f9eb63`; the later performance/equivalence
checks ran from clean commit `b8e14c0`. Exact hashes are inside each manifest.
Documentation and evidence tests were added afterward and do not replace those
recorded source revisions.

Browser examples are the first occurrence of each outcome, not selected for
appearance: seed 97 `test-000` success, `test-007` force violation, `test-002`
stop (all threshold, budget one), and seed 131 `test-011` timeout (learned,
budget three). Interactive HTML, Arrow tables, and models remain in ignored
`runs/validation-02/`; per-run worker binaries are retained in `.cache/workers/`.

From the repository root:

```sh
shasum -a 256 -c results/validation-02/SHA256SUMS
OMP_NUM_THREADS=1 .venv/bin/pytest -q tests/test_results.py
```

Checksums cover data, logs, and screenshots. Tests recompute aggregate metrics
from raw histories, stress counts and latencies from cases, and timing medians
from samples. Browser evidence is preserved separately from task performance.
