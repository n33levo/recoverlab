# Independent Cutting-Data Comparison

The tables below preserve original run 01. Its motion-family assignment includes
one incompatible Tomato push cut. A corrected run 02 follows the source-quality
amendment in the protocol; these original results are retained, not rebranded
as a fully matched-motion cohort.

**The monitor does not lead the physical-data comparison.** Travel memory ranks
above several standard baselines, but Local Outlier Factor (LOF) performs better
overall. The small simulation result does not generalize into an external win.
This evaluates cutting inspection, not the Rapier world model or controller.

## Data and Controls

Imported 523 raw physical cuts from 21 knives in Seattle Ultrasonics'
[Quantified Knife Project](https://github.com/seattleultrasonics/Quantified-Knife-Project/tree/e07ab76d42139d56f5ee5f8cb2be33b9840b9769).
The README describes 525 trials; the workbook actually contains 523 identifiable
traces. Reconstruct 117 out-of-order traces by logged timestamp. All 523 are
retained; none has an ambiguous duplicate timestamp. Preserve source scale units:
the controller logs `scale.Mass` without an explicit Newton conversion.

Three fixed whole-knife folds use seven training, seven calibration and seven
test knives each. Every cut appears once as a nominal test; different-food queries
within the same motion family add correlated discrepancy tests. There are 1,362
query exposures (523 nominal, 839 mismatched), not 1,362 independent experiments.
Slicing and push-cutting comparisons remain separate. Shape, preparation,
initial cut height and material are confounded; labels describe constructed
recipe/execution discrepancies, not historical equipment failures.

Source and protocol were committed as `2580191` before evaluating outcomes.
Fit models/scalers on nominal training cuts only, and thresholds on different
nominal calibration knives. Current/future test labels never enter a detector.
All methods use identical supported causal 2 mm windows through 50 mm of downward
displacement, with no final-depth/duration normalization or unsupported extrapolation.
Standard algorithms use their actual [scikit-learn implementations](https://scikit-learn.org/stable/modules/outlier_detection.html),
not rewritten approximations. No evaluation-driven hyperparameter changes.

## Physical Results

Prospective alarms use the frozen nominal-only empirical 95th-percentile
calibration. The final column is a **retrospective** test-ROC diagnostic at
FPR <= 5%; its test-derived threshold never sets the actual monitor's alarms.

| Method | AUROC | Detected / 839 | False alarms / 523 | Sensitivity at test FPR <= 5% |
| --- | ---: | ---: | ---: | ---: |
| Travel memory | 0.721 | 297 | 48 | 32.4% |
| Time memory | 0.717 | 300 | 48 | 32.7% |
| High-force alarm | 0.526 | 231 | 48 | 23.7% |
| Isolation Forest | 0.624 | 276 | 38 | 28.2% |
| Local Outlier Factor | **0.840** | **463** | 51 | **43.6%** |
| One-Class SVM | 0.693 | 376 | 49 | 32.7% |

Travel memory's 95% whole-knife bootstrap AUROC interval is [0.692, 0.753]; LOF's
is [0.799, 0.873]. Their paired travel-minus-LOF difference is -0.119, with interval
[-0.155, -0.072]. These 1,000 resamples preserve complete knife clusters and method
pairs. Intervals condition on the frozen models/splits; they do not include repeated
retraining or establish general superiority beyond this dataset and protocol.

Travel memory is not uniformly useful. It detects 167/212 Bread-recipe mismatches
and 94/105 Cheese-recipe mismatches, but only 36/211 Potato-recipe mismatches and
**0/102 Carrot and 0/209 Tomato mismatches** at its prospective thresholds. Tomato
AUROC is 0.381. All outcomes remain in the report. Whole-recording residual maxima
are sensitive to nominal trace variability; this result is consistent with that
limitation, not proof of its sole cause. No corrective threshold tuning follows.

The 5% calibration target also fails to produce a 5% physical test false-alarm
rate: travel memory has 48/523 (9.2%), LOF 51/523 (9.8%). Neither is deployment
qualified. LOF is a useful next candidate, but selecting it from this test set
would require further independent evaluation before making a new selection claim.

There are 119,004 supported query windows, 342 unsupported updates and 7,284
startup updates without complete windows; zero queries abstain for their whole
duration. Missing intervals are not certified normal. Window counts reuse cuts.
Retained wall times measure fitting and test batches, including shared preparation
and trace writing; they are not online inference latency or robot step time.

## Separate Simulation Comparison

Reuse the fourteen pinned [DiSECt LS-DYNA force recordings](https://github.com/NVlabs/DiSECt/blob/ff90165070335bb8033000373d2d20c6aac13edd/dataset/README.md)
and their original whole-recording folds. Ten distinct recordings enter tests;
twelve mismatch exposures reuse four mismatched records. This is not fresh
external replication. Keep simulation force units and metrics separate.

Travel memory has AUROC 0.972, detects 12/12 mismatch exposures and falsely flags
3/6 nominal exposures. One-Class SVM has AUROC 0.750, detections 10/12 and false
alarms 4/6; the other baselines have lower AUROC. Only two geometry clusters
exist, so no simulation bootstrap interval is presented. This new comparison
uses a common supported-window range and a different calibration protocol from
`recipe-01`; it does not overwrite or directly reproduce that earlier study.

## Verification and Reproduction

The independent audit refits every comparator, regenerates thresholds and scores,
reconstructs 8,280 method cases / 122,072 query windows, and checks 21 causal
prefixes with future-force/label poisoning. Independently implemented rank-based
ROC and cluster bootstrap match the saved results. Zero mismatches. Source tests
pass 170 Python tests; retained-evidence tests extend the final suite.

Three labeled PNG/PDF figures and a twenty-frame GIF are in
`.scratch/external-monitor-01/index.html`. The GIF uses actual logged physical
signals, not invented robot motion, and selects the first supported nominal and
mismatch Bread-recipe traces regardless of alarm outcome. Desktop and narrow
browser checks pass for all four images, every GIF frame, animation, labels,
local links, offline operation and overflow. Media hashes pass.

```sh
uv pip install --python .venv/bin/python 'openpyxl==3.1.5'
.venv/bin/python scripts/run_external_monitor.py --fetch --output runs/new-external
.venv/bin/python scripts/audit_external_monitor.py runs/new-external --output runs/new-external-audit.json
.venv/bin/python scripts/render_external_monitor.py runs/new-external --output .scratch/new-external
.venv/bin/python scripts/check_gallery.py .scratch/new-external --output .scratch/new-external-browser
```

Use committed source and unused output paths. Repeating fixed folds is a
reproduction, not new independent evidence. The preexisting DiSECt recipe cache
must be present. Compact cases, metrics, calibration and receipts:
[results/external-monitor-01](../results/external-monitor-01/README.md).
Raw measurements and the workbook remain in ignored local storage, not Git.

Physical data: Seattle Ultrasonics, 2024; repository MIT license, with mixed
license text in the workbook noted in the protocol. Simulation data: Eric Heiden
and collaborators, NVIDIA, RSS 2021, CC BY-NC 4.0. Zero new physical trials or
counterfactual interventions. No safety, material identification, world-model
superiority, novelty, published leaderboard or state-of-the-art claim.
