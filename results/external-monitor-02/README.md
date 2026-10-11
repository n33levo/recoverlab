# Corrected External Cutting Inspection Evidence

Frozen source `db48c03`. Protocol and source-quality amendment:
[EXTERNAL_MONITOR_PROTOCOL.md](../../docs/EXTERNAL_MONITOR_PROTOCOL.md).
Results: [EXTERNAL_MONITOR_RESULTS.md](../../docs/EXTERNAL_MONITOR_RESULTS.md).

523 physical source cuts remain in the inventory. One incompatible push-cut
Tomato trace is excluded from matched-motion training, calibration and tests;
522 compatible cuts from 21 knives enter 1,359 correlated recipe queries.
Missing Cheese data for one knife is not fabricated. This corrects run 01's
source assumptions on already examined data, without algorithm tuning.

`manifest.json` retains pinned source hashes, versions, full inventory/exclusion
and disjoint whole-knife folds. `cases.json.gz` retains all 8,262 method cases.
`summary.json` includes prospective alarms, retrospective matched-FPR diagnostics,
per-recipe results and 1,000 paired whole-knife bootstrap intervals.
`thresholds.json` / `config.json` retain nominal-only calibration/settings.
`timing.json` measures batch computation, not real-time robot latency.
`audit.json` confirms refitting/reconstruction of 121,805 query windows, independent
ROC/bootstrap and 21 causal-prefix/future-poisoning checks with zero mismatches.

`checksums.json` is the complete run receipt, including ignored per-query traces.
Raw measurements/workbook/traces are retained locally, not redistributed in Git.
`verification/` retains tests, run/audit logs and clean-source visual receipts.
Figures and twenty-frame GIF: `.scratch/external-monitor-02/index.html`.
Original results and failure log: `../external-monitor-01/`, unchanged numerically.

LOF leads this custom physical-data comparison, not a published leaderboard.
Source: Seattle Ultrasonics, Quantified Knife Project (2024); separate simulation
source: DiSECt, Eric Heiden and collaborators, NVIDIA, RSS 2021, CC BY-NC 4.0.
Zero new physical trials or counterfactual robot actions. No world-model
superiority, robot safety or general state-of-the-art claim. Local repository only.
