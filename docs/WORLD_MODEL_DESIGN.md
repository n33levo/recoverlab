# A world model for decisions after damage

## Intended value

The useful output is not a plausible future video. It is an answer to a concrete
question: **which extraction actions remain credible after a load-bearing
attachment disappears, and when is the model too uncertain to choose?**

The application is recovering a reusable module from a damaged retaining insert.
A tear changes how forces travel through the remaining material. A cheap model
can shortlist actions, while expensive deformable physics checks the shortlist.
This study tests that division of work in simulation, not deployment safety.

## Implemented model

The attachment mask is a discrete mechanical mode: both attached, left only,
right only, or neither. From "right only", only "right only" and "neither" are
reachable. A broken attachment cannot be recreated by a forecast.

1. A classifier predicts probabilities over reachable next masks from the
   current reduced physical state and commanded action.
2. Each next mask has a continuous response regressor. Its pose prediction is
   a residual relative to the known gripper motion; it also predicts velocity,
   attachment load, ten shape summaries, and new torn-cell count.
3. Recursive rollouts retain separate mask/outcome states. Continuous states
   are merged only within the same mask and terminal outcome. The weighted
   mean is a diagnostic summary, never the input to the next physical branch.
4. Predicted failure/success/timeout states are absorbing. These are model
   estimates using the fixture's criteria, not observed terminal labels.
5. A receding-horizon planner ranks eleven two-action sequences. An adaptive
   verifier checks three when predicted damage, an upper load estimate, or
   newly observed attachment loss triggers verification. Every executed action
   receives a fresh simulator observation before planning again.

Implementation: `src/recoverlab/damage_model.py` and
`src/recoverlab/damage_study.py`. The original models and studies remain intact.

The model's categorical probabilities do not represent all uncertainty. There
is no learned continuous probability density or hidden-material posterior.
Its per-mode experts also give it more total tree capacity than the single
regression baselines; accuracy alone would not isolate the value of branching.
Moment merging loses distinct continuous histories within the same mask.
The load margin is an empirical calibration heuristic, not a safety certificate.
Unexpected external cuts are disturbances: the model cannot know their timing
in advance, and must reanchor after observing their effect.

## What could be distinctive

Topology prediction, probabilistic rollouts, memory, residual dynamics, and
event-triggered planning all have prior work. Combining them does not establish
novelty. The specific research target is **decision validity after irreversible
damage**, rather than visual persistence or pose accuracy.

The present implementation makes that question testable and debuggable. To
justify a research claim, a subsequent study must show that preserving damage
modes improves decisions over a similarly verified non-branching model, not
just that adding physics checks improves a weak learned controller. The current
always-three ablation tests the verification scheduler, not the independent
value of every architectural ingredient.

## Next scientific gate

The current fixture has a major limitation: both retainers ultimately need to
break, so a tear is often helpful. Its force-based grasp makes component pose
closely follow a known command, allowing a strong analytic pose baseline.
A larger model will not fix a task that fails to require it.

The next meaningful task should require preserving support until a new grasp
or support is established. Add gravity, an actual release/handoff, and at least
three support relations, then introduce a hidden tear that can destroy a route
to success. Predict remaining feasible recovery actions, not merely next pose.
Start with oracle topology; then infer it from partial geometry/load history.
This is a proposed follow-up, not functionality already implemented.

Run matched-budget verified residual and branch planners, a reactive controller,
and full physics planning. Measure extraction completion, support loss,
load-limit violations, incorrect feasible-action predictions, physics work,
and elapsed planning time on frozen unseen configurations. Retain ordinary
successful tasks too, to detect needless verification or stopping.

The potential interview story must be earned by those comparisons:
"After a tear, we keep mechanically different futures separate and check the
decisions that the model cannot support." It is not a claim of a new foundation
model, physical validation, or established research novelty.
