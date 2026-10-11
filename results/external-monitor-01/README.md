# External Cutting Inspection Evidence

Source-quality correction: this original run precedes validation of the
push-cut `MAT-8-01/Tomato/4` trace and the missing `MIY-KAI-01` Cheese series.
Its numbers/audit remain unchanged, but it is not the corrected matched-motion
cohort. See the protocol amendment and `external-monitor-02` for that evaluation.

Frozen source `2580191`. Protocol: [EXTERNAL_MONITOR_PROTOCOL.md](../../docs/EXTERNAL_MONITOR_PROTOCOL.md).
Results: [EXTERNAL_MONITOR_RESULTS.md](../../docs/EXTERNAL_MONITOR_RESULTS.md).

- `manifest.json`: pinned data hashes, source digest, software versions, all
  whole-recording splits and physical import inventory (523 cuts, 117 reordered).
- `cases.json.gz`: all 8,280 method/query outcomes, including misses and false
  alarms. Repeated queries share 523 physical cuts and ten simulated test curves.
- `summary.json`: prospective alarm counts, retrospective matched-FPR metrics,
  per-recipe results and 1,000 whole-knife bootstrap intervals.
- `thresholds.json` / `config.json`: nominal-only calibration and frozen settings.
- `timing.json`: batch computation wall times, not real-time update latency.
- `audit.json`: refit/recomputed cases and windows, independent ROC/bootstrap,
  future poisoning checks, zero mismatches and zero new physical trials.
- `checksums.json`: hashes of the complete original run, including ignored trace
  archives. It is the run receipt, not a claim that raw traces are tracked here.
- `verification/`: test, benchmark, audit and browser logs; render provenance
  and generated media hashes. Figures/GIF: `.scratch/external-monitor-01/`.

Original raw measurements, workbook and generated trace archives are retained
locally but not redistributed through Git. This is a custom exploratory task
using independent physical recordings and established algorithm implementations,
not a published external benchmark score. LOF outperforms travel memory on the
pooled physical comparison. All previous RecoverLab evidence is unchanged.

Seattle Ultrasonics / Quantified Knife Project, 2024. DiSECt / Eric Heiden and
collaborators, NVIDIA / RSS 2021 / CC BY-NC 4.0. No counterfactual robot action,
physical safety or world-model superiority result. Local repository only.
