# External Recipe-Monitor Evaluation

Freeze this protocol before evaluating new detector outcomes. This evaluates
force-response inspection, not the Rapier world model or a closed-loop controller.
Keep all older studies unchanged. No public repository operations.

## Data

Independent physical source: Seattle Ultrasonics' [Quantified Knife Project](https://github.com/seattleultrasonics/Quantified-Knife-Project/tree/e07ab76d42139d56f5ee5f8cb2be33b9840b9769).
Its workbook has 523 identifiable cuts, 21 knives and five foods, despite the
README's description of 525 trials. Use raw trials, not averaged curves. Original
rows are sometimes out of time order; reconstruct by logged `TimeElapsedMS`,
retaining the original row IDs. Reject ambiguous duplicate timestamps, malformed
signals and traces without sufficient descending motion, and report every rejection.
Keep raw force in **source scale units**: the controller writes `scale.Mass` without
an explicit conversion. Do not relabel it as Newtons. Keep original signed values.
The repository license is MIT (Seattle Ultrasonics, 2024), but the workbook's
License Terms sheet also contains partial Creative Commons text. Do not redistribute
the workbook or raw measurements; retain its hash, provenance and attribution.

Construct wrong-recipe queries from other food labels, not published fault labels.
Compare only within documented motion families: slicing (Bread/Potato/Tomato),
push cutting (Carrot/Cheese). Material, shape, initial cut height and preparation
are not separated, so this tests **recipe/execution discrepancy**, not pure material
identification. Recorded physical experiments do not constitute our own physical
tests or proof that an intervention would prevent damage.

Second source: the fourteen pinned DiSECt simulation force recordings from the
existing recipe study. Reuse its whole-recording folds, without treating repeated
mismatch queries as independent recordings or fresh external replication.
Do not pool its force units, data or metrics with the physical source.

The McGill AML wood-cutting recordings were considered but not selected because
their documentation says force/robot synchronization is unfinished. AURSAD was
considered but is a different screwdriving task and a 6.4 GB source. Neither is
claimed as evaluated. No arbitrary unrelated benchmark or synthetic fault injection.

## Splits and Signals

Sort knife IDs by SHA-256 of `1729:<ID>`, then divide into three seven-knife groups.
Rotate training, calibration and test groups in three folds. Every physical cut
is a test recording exactly once; no knife crosses a split within a fold.
For each expected food, fit only its training knives' nominal cuts, calibrate
only its calibration knives' nominal cuts, test all foods in its motion family.
Repeat queries of one cut are correlated; count unique recordings and bootstrap
whole knives, not rows or repeated queries. This is an exploratory transfer study
with 21 tool clusters, not hundreds of independent tools or a published leaderboard.

For physical traces, elapsed time starts at the first logged sample. Downward
displacement is initial `PosZ` minus current `PosZ` (mm), not penetration. Keep
only new descending maxima, causally; do not normalize by final duration/depth,
or use the workbook's index-based Cut Position. For DiSECt, travel is speed*time.
Use complete trailing 2 mm windows through 50 mm. Both time and travel memories
must have at least one training reference covering a query. All methods score
the same supported windows. Report missing coverage, including all-window abstention.

## Methods and Calibration

Travel memory is an adaptation of the existing causal residual monitor to repeated
physical curves: median nominal reference prediction at equal downward displacement.
Time memory uses equal elapsed time. No speed interpolation claim for physical data.
For DiSECt, preserve the existing known-speed interpolation and nearest-speed
time memory instead of discarding the supplied feed velocity. Its generic methods
also receive descent speed in their common feature vector.
Each score is the trailing mean absolute force residual, using the existing
boundary-interpolated trapezoid helper. A high-force baseline uses current force.

Compare published algorithm families using their maintained [scikit-learn implementations](https://scikit-learn.org/stable/modules/outlier_detection.html):
Isolation Forest (Liu et al., 2008; 200 trees, max_samples=256, seeded), Local Outlier
Factor (Breunig et al., 2000; 20 neighbors, novelty=True), and RBF One-Class SVM
(Scholkopf et al., 2001; nu=0.05, gamma=scale). Fit StandardScaler on training
windows only. Common causal features: downward displacement, elapsed time,
current force, trailing force mean/std, and mean descent speed over that window.
No actual food label, whole-test normalization or current record's future samples.
These are standard-method comparisons, not reproductions of their papers' scores
or comprehensive state-of-the-art robotics model comparisons. No hyperparameter
search on evaluation records.

For every method, use its calibration recordings' maximum supported-window scores
to set an empirical 95th percentile (`higher`). Compare prospective alarms against
that threshold; a calibration target is not a guaranteed test false-alarm rate.
Normalize each record score by calibration standard deviation about the threshold
for pooled ROC analysis; no test values enter that normalization. An alarm requests
inspection, not autonomous stopping. Record first alarm time and displacement.

## Metrics and Verification

Report unique cuts, query exposures, false alarms, detections/misses, abstentions,
supported-window coverage and per-material results. Report AUROC and maximum
sensitivity at **test FPR <= 5%**, clearly labeled retrospective: that ROC threshold
uses test labels and must never drive the prospective monitor. It is the matched
false-alarm diagnostic, not a deployment result. No point adjustment or fabricated
anomaly-onset timestamps. Include 1,000 seeded whole-knife bootstrap intervals for
physical AUROC and paired travel-minus-baseline AUROC differences. Simulation has
too few independent clusters for such intervals. No win claim when evidence does
not establish one. Record fit/scoring wall time as batch computation, not realtime
update latency or end-to-end robot performance.

Require checksum-pinned source acquisition, immutable run outputs, committed source,
split audits, causal prefix/future poisoning tests, trained-only transforms, canonical
scikit-learn score equivalence, independent reconstruction of metrics and bootstrap,
and regeneration of detector scores from the original records. Capture labeled
figures and logged-trace replay GIF in `.scratch/`; verify desktop/mobile rendering.
No physical safety, learned world-model superiority, novel algorithm or SOTA claim.

## Source-Quality Correction Before Run 02

Final pose checks identify `MAT-8-01/Tomato/4` as a push-cut trace in a nominally
slicing recipe. Assign offline motion-family metadata from the recorded `PosX`
range: push if below 1 mm, slice otherwise. Push records vary by at most 0.125 mm;
other slicing records vary by more than 10 mm. First-pose absolute coordinates
alone are unreliable because tool poses vary. The full-record pose check is
offline cohort curation, not an online motion classifier or detector input.
No force value, detector outcome or test-derived alarm threshold enters the flag.
The other 522 cuts match their assigned
motion family. Exclude that single incompatible trace from matched-motion fitting,
calibration and evaluation; retain it and its exclusion reason in the source
inventory. It cannot be treated as a matched-motion nominal control.

Also, `MIY-KAI-01` has no Cheese recordings. The assigned seven-knife partitions
remain disjoint, but a Cheese training/calibration split can contain only six
observed knives. Do not fabricate missing cuts or require seven nominal knives
where the source lacks them.

Keep run 01, its source, metrics and audit unchanged, marked as preceding these
quality corrections. Run 02 uses the same seed, parameters, algorithm families,
calibration rule and bootstrap. It is a correction on already examined data,
not a new blind replication or additional independent evidence. Freeze this
amendment before rerunning. No performance-motivated exclusion or tuning.
