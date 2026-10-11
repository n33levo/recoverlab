# Cutting Recipe Verification

Second application: identify when a remembered nominal force response should no
longer be trusted because the material recipe does not match observed behavior.
An alarm requests inspection; it does not identify a material or command a robot.

## Source and Scope

Use 14 published [DiSECt LS-DYNA force recordings](https://github.com/NVlabs/DiSECt/blob/ff90165070335bb8033000373d2d20c6aac13edd/dataset/README.md),
pinned revision `ff90165070335bb8033000373d2d20c6aac13edd` and LFS SHA-256 values.
Two recipes: cylinder/cucumber and sphere/apple, five nominal feed speeds each
(35/45/50/55/65 mm/s) and two other material-property settings at 50 mm/s each.
Known geometry stays fixed within a recipe. The three differently shaped prism
records are not mixed into the material-mismatch evaluation.

The wrong-recipe assignment is our diagnostic scenario, not a published incident.
Labels use the documented simulated material parameters, not real faults. Existing
cylinder data was already examined for the older force-forecast study; this is an
exploratory recording-held-out study, not a fresh external replication. Six sphere
force files are newly imported. Keep the original nine-file cache unchanged.
The source license is CC BY-NC 4.0; preserve DiSECt/NVIDIA attribution. No commercial
deployment, physical trial, or research novelty claim.

## Memory and Calibration

Predict nominal resultant force by interpolating reference curves at the same
commanded knife travel, then between neighboring reference feed velocities.
Commanded travel is speed multiplied by logged time; it is not measured penetration.
Reject unsupported speed/travel ranges instead of extrapolating. Detector inputs
are current time, known speed, past forces, and nominal references only. Actual
material labels appear only in the evaluator.

Compare nearest-speed time-aligned memory and a one-sided high-force alarm.
The diagnostic score is trailing mean absolute residual over 2 mm of travel,
integrated over observed samples only. Do not fill startup windows with zero.
Evaluate logged samples at least 5 ms apart through 50 mm of commanded travel.
Calibrate each score on
one entire held-out nominal recording: maximum complete-window score times 1.1
plus 0.5 N. High-force threshold uses the maximum training/calibration force with
the same slack. These are empirical settings, not confidence or safety bounds.
Freeze them before inspecting mismatch results; never choose thresholds on tests.

## Splits and Metrics

For each recipe, train on three whole nominal recordings including speed anchors
35 and 65. Test/calibration speeds: (45,50), (50,55), (55,45). Test the two mismatched
materials in every fold, without ever fitting or calibrating on them.

Primary comparison uses the 50 mm/s test fold: two nominal controls and four
mismatch records, all at the same feed speed. Secondary folds test speed robustness.
Repeated mismatch exposures across folds are correlated; there are only four
distinct mismatched records, not twelve independent experiments.

Report false alarms, detections, misses, first alarm time/travel, startup and
unsupported rows, and actual update latency. An unalarmed unsupported interval
is not evidence that the recipe is valid. Retain misses and false alarms.
Do not claim prevention of damage or fewer force violations from fixed trajectories.

## Verification

Require sign-preserving source parsing, vector-magnitude conversion, source and
output checksums, separate whole-recording splits, no future/test-label leakage,
causal window integration, explicit abstention, immutable outputs, independently
recomputed calibration/diagnostics/summary, and a labeled data replay. Keep all
work and commits inside RecoverLab; no remote operations.
