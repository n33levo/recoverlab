# Frozen prediction evidence

See [results and limits](../../docs/PREDICTION_RESULTS.md). Numeric source:
`b269292`, clean when launched. Physical trials: zero.

- `manifest.json`, `summary.json`: source/binary/settings provenance and counts.
- `rapier/summary.json`: all starts, common starts, cut phases, and per-seed metrics.
- `rapier/windows.json.gz`: all 37,624 method/window records with predicted and
  actual physical quantities, errors, IDs, and cohort membership.
- `rapier/examples.json.gz`: the fixed illustrative case, actual geometry, and
  recursive forecasts. It is an example, not the aggregate result.
- `disect/`: all forecasts, native target times, margins, per-instant suggestions,
  latencies, fold membership, exclusions, and first-stop results for all records.
- `disect/forces/*.csv.gz`: original signed XYZ/time CSV bytes, losslessly compressed.
  Their SHA-256 matches the pinned Git LFS receipts. The upstream data README
  retains the publisher's attribution and license.
- `verification/`: final suite output. `run.log`: captured evaluation output.
- `render-manifest.json`: separate clean renderer provenance and numeric source.
- `render-SHA256SUMS`: checksums relative to `.scratch/prediction-03/`.
- `model-SHA256SUMS`: checksums relative to the repository root for local fitted models.
- `SHA256SUMS`: checksums relative to the repository root.

Full fitted models remain in `runs/prediction-01/`. Media is in
`.scratch/prediction-03/`; numeric input and renderer provenance are separate.
The external evaluation is logged decision-component testing, not counterfactual
knife physics or a retainer-extraction trial. The original 360-episode controller
study remains unchanged.

External dataset credit: Heiden et al., *DiSECt*, RSS 2021, NVIDIA and collaborators.
Dataset and derived external-data figures retain
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) conditions.
Source: [pinned dataset](https://github.com/NVlabs/DiSECt/tree/ff90165070335bb8033000373d2d20c6aac13edd/dataset).

```sh
shasum -a 256 -c results/prediction-01/SHA256SUMS
OMP_NUM_THREADS=1 .venv/bin/pytest -q tests/test_prediction_results.py
```
