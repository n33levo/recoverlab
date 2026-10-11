# Damage-branch world model: frozen protocol

## Question

Can an action-conditioned model that keeps irreversible attachment futures
separate replace some speculative physics calls without increasing observed
force violations? Prediction accuracy alone does not answer this question.

This is a small hybrid state world model, not a foundation/video model. Its
proposed contribution is a damage-conditioned planning and evaluation artifact.
No claim of a first-of-its-kind architecture or real-world safety is made.

## Prior work and difference to test

- [DoughNet](https://arxiv.org/abs/2404.12524) already predicts geometric and
  topological changes of deformable objects for planning.
- [TopoCut](https://proceedings.mlr.press/v305/wang25c.html) already learns
  topology-aware representations for multi-step cutting.
- [PETS](https://arxiv.org/abs/1805.12114) already propagates dynamics uncertainty
  through sampled trajectories.
- [Chee et al.](https://proceedings.mlr.press/v242/chee24a.html) already robustify
  model-based control using conformal uncertainty regions.
- [Mem-World](https://arxiv.org/abs/2606.18960) uses geometric memory to preserve
  action-conditioned visual rollouts. It does not justify a novelty claim here.

The specific hypothesis here concerns losing load-bearing attachments: retain
separate discrete surviving-attachment modes, learn continuous response relative
to known gripper commands inside each mode, and ask the simulator to verify
uncertain decisions or decisions immediately after observed damage. Broken
attachments cannot return. A probability-averaged state is used only to score
prediction errors; it is never fed back as a physical branch.

## Fixed design

- Existing worker, materials, force definition, action space, and native hashes
  remain unchanged. No changes to previously frozen studies.
- Fit on fresh training scenarios, including all five single-action candidates
  at the visited states of a deterministic physics-planning teacher. Include
  actual executed motion transitions as well as speculative transitions.
- Train on natural action-induced damage and observed post-cut states. Do not
  expose the scheduled future cut to any model or planner. Actual cut-crossing
  transitions are excluded from fitting: an unobserved external intervention is
  not an action-conditioned fracture mechanism.
- 64 trees per ExtraTrees regressor/classifier, depth 16, minimum leaf 3,
  one CPU thread; no model-size search. The branch model has a classifier,
  per-mask regressors, and a global fallback, so its total capacity is larger
  than a single-regressor ablation. Measured latency includes that extra work.
- Compare old normalized delta regression, command-following baseline,
  command-relative residual regression, and topology-conditioned residual
  branches. All learned variants receive the same fitting transitions.
- Four attachment masks, with terminal outcomes kept separate (at most sixteen
  mask/outcome modes). Combine continuous states only within a mode;
  retain all nonzero reachable mode probabilities. Report approximation: this
  preserves discrete modes, not all continuous trajectories/history within one.
- Calibration: per-scenario maximum positive load prediction residual, then
  empirical 90th percentile across calibration scenarios. This is a conservative
  heuristic on a shifted geometry distribution, not a certified bound.
- Learned planners rank the same eleven two-action sequences. The adaptive
  planner verifies the best three when the top sequence has >=20% probability
  of attachment change, its upper load estimate exceeds 80% of the force limit,
  or the last executed action changed observed attachments. Otherwise it uses
  the learned choice. The matched verification ablation always verifies three.
- Independent physics-only baseline evaluates all eleven sequences. Its larger
  budget is explicit, not a matched-budget comparator. Force-threshold baseline
  remains the existing 80% rule.

## Frozen scenarios and outcomes

Seeds 211 and 257; each 16 training, 8 calibration, 12 test scenarios. Training
lengths 0.65/0.75/0.85 m, calibration 0.70/0.80 m, test 0.60/0.90 m. Use the
existing material/weakness/force distributions (10--24 N force limits). Vary
scheduled cut action across 2/5/7, with one third having no scheduled cut.
These seeds/scenarios have not been used to select this model. No setting may
be changed after examining test results without a new protocol/run/test split.

Store every teacher episode, training transition, held-out prediction, decision,
actual episode, source/dependency/worker hash, and model hash. Complete runs are
immutable. Test cases do not enter fitting or calibration. No external DiSECt
cutting labels are mixed with incompatible attachment/extraction labels.

Score recursive horizons 1/2/4/8 on the same held-out teacher trajectories and
common starts supporting eight actions. Report position/angle/load/shape errors,
attachment Brier and mask accuracy, and torn-cell error. Separate windows that
cross an unobserved scheduled blade event from natural dynamics.

Run force threshold, learned delta, learned residual, damage-branch, adaptive
verification, always-three verification, and all-eleven physics planning on
every test task. Report success, violation, stop, timeout, decision latency,
speculative physics calls/steps, and actual extraction actions. Savings in calls
are not automatically speedups: Python prediction latency must be measured.

## Limits and failure criterion

An approach with more violations, poor calibration, or worse success cannot be
called safer or better overall, even if pose drift or physics-call counts improve.
The simulator exposes exact attachment state. It has zero gravity, no contact
jamming, and no physical regrasp. A simulated stop is immediate. A useful result
here would justify a later support-preservation task and partial-observation
study, not establish real robotic damage recovery or research novelty.

## Correctness amendment before the second study

The first run (`damage-01`, seeds 211/257) exposed a verifier fidelity defect:
the worker branched through serialization, which omits transient soft-body state.
After repeated tearing, a speculative pull reported 9.043 N/success while actual
execution reached 12.590 N/violation at an 11.132 N limit. A native regression
reproduced this before the fix. The local worker now forks its simulation sets
in memory, retaining pending state, with new workspace pipelines.

Preserve that first run, including its failures; do not reinterpret it as a
correct-verifier comparison. A second frozen run uses fresh seeds 307/401 and
the corrected worker. All model settings, thresholds, distributions, cut timing,
baselines, and scoring remain unchanged. No tuning against first-run test results.
Verify fork-versus-replay equivalence across natural and external tears, all five
motion actions, and save/restore before collecting the replacement study.

## Progressive search amendment

The corrected run completed 23/24 tasks with adaptive verification, stopping on
one task that full eleven-branch planning completed. A failed three-plan shortlist
is not evidence that every action is unsafe. Add bounded search widening: after
all three verified candidates violate the limit, check the next three ranked
sequences, then the next three, then the last two, stopping at the first batch
with a safe plan. Stop only after exhausting all eleven if none are safe.

Freeze a separate planning comparison on new scenario seeds 503/601, twelve
test tasks each, with the already fitted/calibrated models 307/401 respectively.
No refitting, threshold changes, or test-informed model changes. Compare adaptive,
progressive, always-three verification, and full eleven-branch physics. This
tests a budget/fallback improvement, not a claim that widening itself is new.
Preserve both earlier studies. Report widening frequency and variable worst-case
budget, not a false fixed-three budget for the progressive controller.
