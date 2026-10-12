# Work log

## 2026-10-10: Foundation

- Created an independent repository at `recoverlab/`, branch
  `nsarkar/recoverlab`. No remote. Sibling repositories are read-only inputs.
- Read `../skill1.md` and the requested Ponytail instructions at
  `https://github.com/DietrichGebert/ponytail/blob/main/skills/ponytail/SKILL.md`.
  Applied their requirements to read interfaces first, keep the implementation
  small, test meaningful behavior, and state unverified limits.
- Inspected Rapier's solid tearing example, material model, attachment impulse
  accessors, substep configuration, and tear-event remapping.
- Recorded the research question and evaluation boundaries before implementation.
- The workspace's actual path is `/Users/neelmac1/Projects/opensource`; the old
  `/Users/neelmac1/Documents/opensource` path does not exist.

## First working pilot

- Downloaded pinned Rapier, Datasets, and FAISS source archives into `.deps/` and
  recorded SHA-256 checksums. Built the Rust worker locally. Copied the existing
  patched FAISS Python extension into the isolated environment and verified its
  overflow behavior against an integer oracle. No sibling repository was modified.
- Implemented JSON-lines simulation, counterfactual branches, compact replay,
  a small ExtraTrees transition model, byte-vector retrieval, connectivity-gated
  retrieval, and five closed-loop controllers.
- An initial manual tear selection did not reliably sever the entire section.
  Replaced the controlled fault intervention with Rapier's geometric blade cut;
  automatic material failure remains strain-driven solid-cell tearing.
- Rust: 3 tests passed. Python: 24 tests passed. Verified independent branches,
  state restoration, real extraction, force violations, compact shuffled reads,
  graph-state retrieval gates, and overflow-safe FAISS reductions.
- Pilot: 6 training, 2 calibration, 3 test scenarios; 490 training transitions,
  45 successful continuations. All four planning controllers succeeded on all
  three test scenarios. The threshold baseline succeeded on two. Gating removed
  36 incompatible returned memories but did not improve task success or latency.
- Preserved the pilot in `results/pilot-01/`. It is a development result, not
  evidence of a recovery advantage. The prescribed component pose limits load
  redistribution; the next experiment introduces a compliant grasp.

## Compliant fixture and frozen evaluation

- Replaced the prescribed component pose with a dynamic component and a
  force-based compliant grasp. Kept the gripper trajectory kinematic. A sensor
  collider supplies component inertia without artificial self-contact at its
  attached boundary. Tests check actual component motion and delayed load
  redistribution after a cut.
- Added a geometric replay, an independent paired damage audit, and a second
  planning budget. The audit distinguishes unsafe plans from merely suboptimal
  ones; matching connectivity alone is not evidence that a plan is safe.
- Completed a fresh patched FAISS build inside `.deps/`. Its extension hash and
  build provenance replace the reused binary for subsequent runs. Datasets and
  Rapier are also built from checksum-pinned sources inside this repository.
- Froze `configs/benchmark.json` before evaluating it: seed 43, 24 training,
  6 calibration, 18 test scenarios, force limits 10..24, budgets 1 and 3.
  The development pilots used seed 17. The larger experiment will retain every
  outcome and report exact-match filtering losses as well as wins.
- Reviewed the requested Diverse UMI article. Recorded it as a future real-data
  candidate; no external data or unverified force/topology annotations are used.

## Frozen results and replay validation

- Completed all 180 controller episodes: 18 distinct held-out scenarios, five
  controllers, two rollout budgets. Preserved the frozen commit, source and
  worker hashes, raw histories, metrics, and run output in `results/benchmark-01/`.
- Exact-mask gating did not improve recovery. At budget three, ordinary
  retrieval and model-ranked planning succeeded on 18/18 scenarios, versus
  17/18 for gating. Both retrieval variants violated the force budget once at
  budget one. No test settings were adjusted after seeing these results.
- The paired audit found 32 identical-descriptor damage pairs, five changed
  best-plan rankings, and no newly force-violating best plans. Recorded this
  distinction and the missing load-bearing prerequisite task in `docs/RESULTS.md`.
- Replay export exposed a Plotly mixed-3D/2D `add_hline` failure. Replaced that
  call with an explicitly referenced line shape and added export to the full
  pipeline regression. No simulation or benchmark logic changed.
- Browser screenshots exposed cropped geometry with the default camera.
  Added responsive perspective framing, a stacked scientific plot, and pixel
  checks. Browser verification exercises actual geometry, frame changes, and
  Play/Pause rather than accepting a nonempty page as sufficient.
- Plotly rejects an interrupted animation promise on pause. The replay now owns
  the button handler and handles that expected cancellation while surfacing
  other failures. Desktop and narrow browser checks confirm Play/Pause works,
  geometry stays in frame, and there are no page errors or network requests.
- Added a regression that recomputes every summary metric from the archived
  180 episode histories and checks terminal outcomes against physical state.
- Final suites: 29 Python tests and 3 Rust tests pass. Strict Clippy, Rust format,
  Ruff lint, and Python format checks pass. All tests ran locally on Apple M1.
- The initial coordinate error was in RecoverLab's intervention code, not the
  Rapier contribution. No existing PR or dependency source was changed.

## Laptop-only completion and fault handling

- The user confirmed there is no robot, force sensor, or recorded physical data.
  Assessed RoboMimic and Diverse UMI; neither reviewed source establishes the
  fracture/connectivity/load labels required here. Kept all evaluation explicitly
  simulation-only and recorded the assessment in `VALIDATION_PLAN.md`.
- Commit `6f9eb63` hardens the worker protocol: bounded requests/responses,
  whole-request deadlines, chunked nonblocking I/O, stderr backpressure handling,
  malformed-response cleanup, and idempotent close.
- Corrected the stop response schema. Damage now locates live connected material
  instead of stale pre-fracture body handles. Rust tests cover a subsequent cut
  after each of the 120 possible original-cell interventions.
- Added strict configuration validation, empty-memory fallback, immutable run
  provenance, cached-data checksums, per-episode resume checkpoints, and archived
  worker selection for replay. Bootstrap preserves existing build provenance.
- Froze the three-seed study before running it. Completed all 360 episodes on 36
  scenarios, 72 paired damage interventions, and 72 stress cases. Retained stops,
  timeouts, and violations. No test settings were changed after outcomes appeared.
- Three paired plans became force-violating; 15 became suboptimal. Exact-mask
  gating improves by one success over ordinary retrieval at each budget but
  remains below simulator planning. This does not overturn the earlier negative
  result or establish novelty or a general recovery benefit.
- Stress invariants pass in all cases, but task outcomes include 28 violations
  and 14 timeouts. Default-timestep load estimates differ by about 11-16% from
  the finest tested timestep; recorded this limitation without claiming calibration.

## Measured data and protocol optimization

- Profiling found model fitting read nested observations it never used. Commit
  `b8e14c0` projects to features and targets before shuffled batching.
- Refitting three models reproduces all 3,125 held-out predictions exactly and
  all three calibration margins. Recorded this as model equivalence, not a new
  closed-loop performance run.
- In 40-round isolated measurements, training batch read-and-format falls from
  about 1.70 ms to 0.25 ms. Preserved the opposing result that raw zero-copy row
  slicing is faster than gathering when formatting is excluded.
- Compared historical and current Python clients using the identical worker.
  Compact observation median falls from 0.315 to 0.032 ms; geometry observation
  from 4.872 to 0.270 ms. All responses agree. No whole-episode speedup is inferred.
- Verified success, force violation, stopped, and timeout replays in desktop and
  narrow Chrome viewports, including pixels, animation, Play/Pause, framing,
  errors, and offline operation. Replayed the original frozen benchmark with
  its archived binary and verified numeric force, pose, time, shape, and outcome.
- Archived complete compact evidence in `results/validation-02/` and added tests
  recomputing summaries, stress metrics, and benchmark medians. Large generated
  data remains local and ignored. Only this repository was changed; no push or
  PR was made.
- Final verification: 75 Python tests and 4 Rust tests passed; strict Clippy,
  Rust formatting, Ruff lint/format, and whitespace checks passed. Preserved
  the command output with the evidence.

## Published simulation data and labeled captures

- Created an ignored `.scratch/` folder inside RecoverLab. Added a reproducible
  capture command for figures, GIFs, raw selected episode records, source inputs,
  checksums, and an offline gallery.
- Reviewed DiSECt, DoughNet, TopoCut, RoboMimic, and Diverse UMI against the
  actual required measurements, access, units, laptop cost, and dataset terms.
  Recorded the choice and limits in `DATA_AND_VISUALS.md`.
- Imported nine complete DiSECt LS-DYNA force profiles and its cylinder motion
  archive from pinned revision `ff90165070335bb8033000373d2d20c6aac13edd`.
  Checked SHA-256/size against Git LFS pointers. Preserved the dataset's source
  and CC BY-NC 4.0 attribution. No external Python code is executed.
- These published records provide cutting-force and motion analysis. Their
  force definition and tasks differ from the attachment-load/extraction targets,
  so the RecoverLab model is not trained on incompatible labels.
- Selected five recorded episodes by explicit criteria, including all four
  outcomes and a cut-then-peel successful extraction. Shared the checked replay
  path with the capture code rather than reconstructing an illustrative motion.
- GIF labels show controller, seed, scenario, budget, outcome, action, time,
  units, attachment state, and playback sampling. Kept actual sampled states;
  no motion interpolation. Figures include failure counts and timestep limits.
- Visual inspection caught a legend covering a count; moved it outside the plot.
  The gallery uses full-width figures for readable labels and links to original
  PNG/PDF/GIF files and source records.
- Final software suite: 79 Python tests pass, including external schema/clock
  checks, corrupted-cache rejection, pickle refusal, replay mismatch rejection,
  and frame-preserving GIF export from a real simulated damage sequence.
- Generated `.scratch/gallery-02/` from clean source `7a70e42`. Six GIFs, five
  PNG/PDF benchmark/reference figures, and five copied interactive replays are
  retained with complete chosen records and source inputs. Every generated file
  passed checksum verification; external files retain their pinned LFS hashes.
- Browser checks passed at desktop 1440x900 and narrow 390x844: eleven labeled
  images load, six GIFs retain all frames, animation changes visible pixels,
  local links exist, and there are no errors, external requests, or horizontal
  overflow. Inspected screenshots and final figures for label/legend placement.
- Preserved compact receipts in `results/capture-02/` and the media in local
  `.scratch/`. Physical trials remain zero. No remote or PR was created.

## Recursive world-state prediction and external decisions

- Wrote `PREDICTION_PROTOCOL.md` and frozen model/evaluation settings before
  fitting or viewing the new evaluation results. Source recordings had already
  been visualized; described holdouts as fitting holdouts, not unseen-to-everyone.
- Added a separate 22-variable reduced-state transition model. It updates all
  dynamic inputs recursively, with known gripper motions and explicit load,
  attachment, and torn-cell projections. It predicts neither video/full meshes
  nor physical terminal flags. Kept the original action-ranking model unchanged.
- Causal and recurrent-input tests prove that forecasts do not read future
  observations; all five deterministic command updates match the real worker.
  Metric tests check millimeter/newton units and attachment scores by hand.
- DiSECt logs cannot provide arbitrary changed-motion or extraction outcomes.
  Built a causal continue/stop suggestion adapter instead. Reused the existing
  80% force-threshold rule, held out whole recordings, separated calibration,
  and counted false stops, missed crossings, progress, and warning lead time.
- Frozen source `b269292` replay-verified all 360 held-out Rapier episodes and
  evaluated all nine DiSECt records. Retained 37,624 method/window records and
  all 27 recording/limit cases, plus original signed force CSV bytes.
- Recursive matched-start position error grows from 3.92 to 30.23 mm over one
  to eight actions, below constant velocity's 219.81 mm at eight. Load error at
  eight is slightly worse than persistence. Kept that failure and cut-phase errors.
- Learned nominal-50-ms peak-force MAE is 1.88 N versus linear's 5.10 N on held-out
  speeds, and 3.06 versus 5.98 N on transfer records. Learned and 80% threshold
  guards both yield 23 early warnings and three false stops. Learned suggestions
  happen later, trading shorter warning lead for more recorded progress.
- Added evidence tests that reconstruct every drift error/macro average and
  every forecast target/first-stop result from retained predictions and original
  SHA-verified source CSVs. The two evidence tests pass.
- Scientific visuals label actual geometry separately from model pose, mark
  unmodeled blade events, expose empty cohorts, and show force limits in range.
  Rendering changes do not alter the frozen numeric evaluation.
- Final suites: 95 Python tests, 4 Rust tests, strict Clippy, Rust format, Ruff,
  and source/evidence/model/media checksums pass. The new five-image/one-GIF
  gallery passes desktop/narrow checks, including every frame, visible animation,
  labels, links, errors, and offline rendering. The original six-GIF gallery also
  passes its regression check. All work stays local on `nsarkar/recoverlab`.

## Damage-branch world-model study

- Reviewed primary work on topological manipulation, probabilistic dynamics,
  conformal control, and geometric memory. These ideas are not themselves new;
  wrote a narrower testable hypothesis and explicit novelty limits.
- Added command-relative residual dynamics and a separate irreversible
  attachment-mode model. Continuous predictions remain conditioned on binary
  attachment states; probability-averaged states are evaluation summaries only.
- Kept absorbing terminal outcomes separate when merging same-mask futures.
  Added an adaptive physics verifier and a matched always-three verification
  ablation. The all-eleven physics baseline has an explicitly larger budget.
- Frozen seeds, material distributions, cut timing, model settings, calibration,
  baselines, metrics, and failure criteria in `DAMAGE_MODEL_PROTOCOL.md` before
  running held-out comparisons. Existing studies and the Rust worker are intact.
- Initial full Python suite: 108 tests passed, including actual worker branches,
  residual target round trips, no reconnection/fractional-state feedback, hidden
  cut inputs, terminal absorption, verification triggers, immutable outputs,
  request-size batching, and exclusion of unobserved external-cut fitting labels.
- The initial run exposed a real verifier bug. Serialization-based branches
  differed from execution after tearing (9.043 versus 12.590 N in one case).
  Added a native reproducer that failed before the fix. In-memory forks now
  preserve pending soft-body state; independent replay checks across all five
  motion actions, natural tears, external cuts, and restores pass (6 Rust tests).
- Preserved `damage-01`; amended the protocol to use fresh seeds 307/401 after
  correcting the worker, without changing any modeling or planner settings.
- Corrected run: 168 episodes on 24 fresh tasks, plus teacher drift. Adaptive
  verification completed 23/24 with zero observed violations; always-three
  produced the same outcomes. Adaptive used 588 versus 669 physics branches.
  Full eleven-branch planning completed 24/24. Branching alone had three
  violations. Archived all outcomes rather than promoting the model as safer.
- Independent replay verified 192 episodes/1,754 actions, 2,528 prediction rows,
  and 641 executed verified first steps with no verifier mismatches. The original
  run's 100 mismatches, including its false-safe outcome, remain archived.
- Added a bounded widening fallback for failed shortlists. Frozen a separate
  comparison on seeds 503/601 using the existing, unchanged 307/401 models.
- Fresh fallback comparison completed 96 episodes: progressive verification
  rescued two tasks, succeeding on 23/24 versus adaptive/always-three's 21/24.
  Full planning completed 24/24. Widening occurred four times; one early stranded
  state remained. Independent audit replayed 860 actions and checked 800 verified
  first steps without mismatch. No model refit or threshold change.
- A native-backed regression initially disproved the assumption that widening
  would rescue the earlier study's stranded case: all eleven considered futures
  were unsafe by then. Retained that state as a refusal/exhaustion regression,
  rather than adjusting predictions or calling its stop a success.
- Updated older report interpretation with the newly discovered serialization
  limitation; preserved their raw numerical evidence and DiSECt results.
- Final verification: 119 Python tests, six Rust tests, strict Clippy, both
  formatters, Ruff, and whitespace checks pass. Captured the real command output.
  The clean-source `.scratch/damage-04/` gallery contains three scientific
  figures and a ten-frame recorded-geometry/forecast GIF. Desktop and narrow
  checks pass for labels, nonblank frames, animation, links, errors, and overflow.
  Render/browser provenance and checksums are retained with the compact evidence.
  No remote, PR, robot trial, or research novelty claim was created.

## Anchored response and exact search

- Investigated the remaining model pose drift and full-search planning overhead.
  Kept existing benchmark outcomes, costs, thresholds, and errors unchanged.
- Added an absolute executed-gripper response target, separate partial execution
  prediction for force-interrupted commands, causal fragmentation/load-history
  features, and recursive fragmentation propagation. Terminal modes stay absorbing.
- Added a request-local native prefix tree that evaluates all eleven sequences
  while reusing exact in-memory worlds. Candidate order, transitions, selected
  action, hidden-cut handling, and the live environment are preserved.
- Added full/partial command round trips, eight-step fixed-offset regression,
  causal-feature tests, real planner equivalence across damage, unique solver-work
  accounting, invalid requests, terminal prefixes, and no cross-decision caching.
- Frozen `ANCHORED_MODEL_PROTOCOL.md` and `configs/anchored-planning.json` before
  testing 48 new configurations (seeds 701/809/907/1009, hidden cuts 4/6/9).
  Reuse only the original 307/401 training/calibration data and model settings.
  Compare six controllers and five forecasts, with rotated controller order.
- Pre-evaluation verification: 141 Python tests, six Rust tests, strict Clippy,
  both formatters, Ruff, and whitespace checks pass. These are implementation
  checks, not performance results. No benchmark win is assumed before measurement.
- Completed the frozen 48-task comparison: exact shared search retained every
  action/state path and all 5,016 candidate predictions while reducing solver
  ticks 28.7% and mean decision latency 28.5%. Both full planners completed 47/48;
  original progressive completed 48/48. Kept the full planner's stop as a failure.
- Anchored forecasts modestly improved long-horizon pose/angle/load error versus
  old damage branches, but simpler baselines still predict position better and
  torn-cell error worsened. Anchored progressive introduced an unchecked force
  violation; both model-only controllers still had four violations.
- Independent audit reproduced all 6,480 forecast rows, replayed 288 episodes /
  2,666 actions, compared all full-search candidates, and verified 1,733 executed
  first steps with zero mismatches. Archived all positive and negative evidence.
- Added an exact first-action guard when learned risk triggers are quiet, with
  shared-prefix batching for ordinary verification. Unsafe choices trigger ranked
  widening or refusal. Frozen a separate 24-task protocol (1103/1217) before
  evaluating the guard; no model refit or threshold adjustment is involved.
- The exact guard blocks the retained optimistic 0.794-versus-1.067 load-ratio
  failure in a real-worker regression. Models are not required for this source
  test; the failed frozen decision is injected and checked against actual physics.
- Fresh guard comparison: 96 episodes on 24 new tasks. All four controllers
  complete 23/24, with zero observed force violations and one stop. Guarded
  original-model verification checks all 203 decisions, including 17 previously
  unchecked actions, with 14.2% fewer solver ticks and 11.5% lower mean latency.
  Guarded anchored control is slower than guarded original; do not call it best.
  No unsafe proposals were blocked in this fresh set; the known failure is a
  separate regression. Worst-case logical budget is twelve, not three.
- Independent guard audit regenerated all 825 decisions, replayed all 825 actions,
  and checked 804 verified first steps without mismatch. Archived all 96 episodes
  and retained model/source/worker hashes. No remote or physical test was created.
- Final source verification: 148 Python tests, six release Rust tests, strict
  Clippy, Ruff, both formatters, and whitespace checks pass. Full command
  transcripts are retained with the compact results. The preferred tested
  controller is guarded original-model shared verification, not model-only or
  unguarded anchored control. None of the stopped tasks is called recovered.
- Clean-source `610889b` capture: four labeled PNG/PDF figures and ten recorded
  GIF frames in `.scratch/anchored-01/`. Both forecasts unroll from initial state
  only; actual geometry is labeled separately. Desktop/narrow browser and pixel
  checks pass for all five images, GIF frames/animation, labels, local links,
  offline operation, and overflow. Media checksums and QA receipts are retained.
  All changes and evidence stay local in RecoverLab, without a Git remote.

## Second application: cutting recipe verification

- Selected material-recipe validity monitoring rather than inferring unrecorded
  jams, gripper actions, or successful physical interventions from cutting logs.
  Published DiSECt data provides matched geometries with different material
  properties, supporting a clearly labeled constructed mismatch task.
- Imported six additional sphere force profiles in a separate checksum-verified
  cache. Evaluation uses fourteen force recordings across cylinder/cucumber and
  sphere/apple recipes. The original nine-profile import remains unchanged.
- Added travel-aligned nominal force memory with speed interpolation, explicit
  unsupported-range abstention, a causal trailing 2 mm error score, and latched
  inspection requests. Compare time-aligned memory and high-force alarms.
- Frozen whole-recording splits and thresholds before evaluation. Actual material
  labels are evaluator metadata only. Four mismatched curves are reused across
  folds; they are not twelve independent trials. Dataset license/attribution and
  simulation-only limitations are retained in `RECIPE_MONITOR_PROTOCOL.md`.
- Source verification: 156 Python tests, Ruff, formatting, and whitespace checks
  pass, including future-force/label poisoning, exact window integration, missing
  startup history, abstention, immutable outputs, checksum tampering, full Arrow
  pipeline execution, and compatibility with the original reference downloader.
  No benchmark outcome is assumed before the frozen run.
- Frozen run `recipe-01`: travel-aligned memory detects 4/4 distinct primary
  mismatch cuts, versus time memory's 2/4 and high-force alarm's 1/4. It falsely
  flags 1/2 nominal controls; preserve the tradeoff rather than retuning thresholds.
  Supplementary folds reuse the four mismatch cuts and are not independent trials.
- Independent audit recomputes thresholds and all 9,858 diagnostic rows / 54
  method cases from source CSVs, checks eighteen causal prefixes, and verifies
  JSON/Arrow equality with zero mismatches. No physical or counterfactual trial.
- Clean-source data replay selects the first nominal and mismatch primary cuts
  regardless of outcome, including the nominal false alarm. Two labeled PNG/PDF
  figures and twenty GIF frames are captured in `.scratch/recipe-01/`. Desktop
  and narrow browser checks pass for labels, frames, animation, links, overflow,
  and offline operation. All source, results, and commits remain local.
- Final verification: 157 Python tests pass, including compact-evidence outcome
  and alarm reconstruction. The published dataset's nominal false alarm remains
  explicit; this is an inspection prototype, not a production-qualified detector.
  Refined only visual timing precision so sub-microsecond baseline updates are
  not rounded to an apparent zero. Numerical results and thresholds are unchanged.
- Final clean-source renderer `060b373` captures `.scratch/recipe-02/` with the
  same twenty diagnostic frames and two PNG/PDF figures. Media checksums, all
  PNG pixel checks, GIF-frame/animation checks, and both browser viewports pass.
  Final render and verification provenance are retained with compact evidence.

## Independent data and external-method comparison

- Selected Seattle Ultrasonics' raw Quantified Knife Project workbook after
  checking available signals, controller code and licensing. It contains 523
  identifiable physical cuts from 21 knives; all 523 import without rejection.
  Reconstruct 117 out-of-order traces from their logged timestamps. Preserve
  signed scale values and raw source row IDs; do not invent Newton conversion.
- Keep slicing and push-cut recipes separate. Actual food properties, geometry,
  preparation and initial logged height are confounded; this is constructed
  recipe/execution discrepancy, not labeled historical failure detection.
- Add three disjoint whole-knife folds, nominal-only fitting/calibration, and
  canonical Isolation Forest, novelty LOF and One-Class SVM comparators. The
  small DiSECt study remains a separate simulation comparison with known-speed
  memory intact. Older sources and benchmark artifacts remain unchanged.
- Freeze `EXTERNAL_MONITOR_PROTOCOL.md` and `configs/external-monitor.json`
  before computing outcomes. Include prospective alarms, retrospective matched
  false-alarm ROC analysis and paired whole-knife uncertainty, without tuning
  on new test results or claiming external state-of-the-art performance.
- Source tests cover chronological import, pinned-source tampering, whole-knife
  disjointness, motion-family separation, original speed interpolation, causal
  windows/descending selection, future-force and label poisoning, training-only
  scaling, canonical estimator scores, abstentions, tied-score independent ROC,
  paired cluster bootstrap, immutable outputs and a synthetic complete run.
  Raw recordings stay in ignored local cache; no remote writes or new physical
  trials. Real-data comparisons and independently recomputed evidence follow.
- Frozen `external-monitor-01` at source `2580191`: 523 physical cuts from 21
  completely held-out knife groups, 1,362 correlated recipe queries, plus eighteen
  separate DiSECt queries from ten test recordings. Six methods, 8,280 cases.
  Physical travel-memory AUROC 0.721 is below LOF's 0.840. At retrospective test
  FPR <= 5%, their sensitivities are 32.4% and 43.6%. Preserve the negative result:
  no test-driven retuning, selective recipe reporting or controller promotion.
- Physical prospective travel-memory detection is 297/839, with 48/523 false
  alarms. It detects no Carrot- or Tomato-recipe mismatches at the frozen alarm
  thresholds. Paired whole-knife AUROC difference versus LOF has a wholly
  negative 95% interval. Nominal calibration does not attain the target 5% test
  false-alarm rate. These are substantive limitations, not deployment evidence.
- Independent audit refits all methods and regenerates thresholds, cases and
  122,072 supported query windows. Separate rank-based ROC and 1,000 whole-knife
  resamples match. Twenty-one prefix/future-poisoning checks pass; zero mismatches.
  Source verification: 170 Python tests pass in 50.21 seconds, Ruff and formatting
  pass. No Rust changes or new physical/control trials.
- Clean-source capture: three labeled PNG/PDF figures and twenty real-trace GIF
  frames in `.scratch/external-monitor-01/`. Every frame is nonblank; desktop and
  narrow browser checks confirm four loaded/labeled images, animation, local
  links, no overflow/errors/network access. Manual plot/GIF inspection and all
  generated media hashes pass. Compact receipts/results remain local in Git;
  raw physical data stays in ignored storage, with original source attribution.
- Final source review found two metadata assumptions needing correction: no
  `MIY-KAI-01` Cheese series, and a `MAT-8-01/Tomato/4` trace whose horizontal
  motion matches push cutting, not its recipe's slicing motion. Absolute first
  poses vary across tools, so derive this offline metadata from horizontal range.
  Fix the overly strict archive-test completeness assertion; add motion-family
  validation and a synthetic incompatible-motion regression. Preserve all run
  01 results and its failed final-test log. Before corrected run 02, freeze a
  protocol amendment excluding only the incompatible trace from all matched
  splits, without changing model parameters/calibration or fabricating data.
- Corrected source `db48c03` / `external-monitor-02`: preserve all 523 source cuts
  in the inventory, exclude only the incompatible push-cut Tomato trace, and
  evaluate 522 compatible cuts through 1,359 recipe queries. No algorithm settings
  changed. Travel-memory AUROC 0.721 remains below LOF's 0.839; retrospective
  sensitivity at test FPR <= 5% is 32.4% versus 44.4%. Prospective travel-memory
  detection is 296/837, with 48/522 false alarms and the same Carrot/Tomato misses.
- Corrected independent audit refits all six method families, reconstructs
  8,262 method cases / 121,805 query windows, verifies ROC and 1,000 paired
  whole-knife resamples, and checks twenty-one causal prefixes/future poisoning.
  Zero mismatches; excluded trace and missing source combination remain explicit.
  Original data/results/capture and failed source-assumption test log are retained.
- Corrected clean-source capture `.scratch/external-monitor-02/`: three PNG/PDF
  figures, twenty recorded physical-trace GIF frames, desktop/narrow browser QA
  and all media hashes pass. Lock only the new workbook parser and its XML
  dependency so the existing locked bootstrap also installs them; no unrelated
  package refresh. All work remains local inside RecoverLab.
- Final verification: 175 Python tests pass in 52.23 seconds. Ruff, formatting,
  whitespace and both capture hash manifests pass. The lock resolver dry run
  passes without changing the environment; no fresh full bootstrap or Rust build
  was needed/rerun. Original and corrected numerical evidence, source-quality
  correction, missed detections and false alarms remain recorded. No remote.

## Private Repository Preparation

- Shortened the overview and collected setup/test commands in `docs/RUNNING.md`.
  Kept the results, missed detections and platform limits unchanged.
- Added source notices, credential ignore rules and publication checks. The
  original workbook, local data caches, models and build outputs remain excluded.
- Copied two labeled replays and the complete physical-comparison plot into
  `docs/media/`. Their hashes match the saved render receipts; frame and animation
  checks pass. No new visuals or benchmark outcomes were fabricated.
- Before upload: 178 Python tests and six Rust tests pass. Clippy, Rust formatting,
  Ruff and whitespace checks pass. History and decompressed tracked-file secret
  scans report no findings. Preserve the original commit history and add five
  separate, substantive preparation commits for the private backup.
