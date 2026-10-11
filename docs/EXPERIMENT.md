# Experiment specification

## Scope and application

Extract a reusable component held between two solid retainers. Breakage changes
the load paths. The experiment concerns replanning after that change. It uses
small tetrahedral meshes and a kinematic manipulation fixture on a CPU.
It does not establish realistic foam, adhesive, brittle fracture, or robot
grasping behavior. A successful extraction must actually leave the fixture;
stopping safely is a separate outcome.

## Hypothesis and falsification

Stored action continuations have prerequisites: which retainers remain connected
to the fixture and component. Use that information to reject incompatible
memories before spending the simulation budget. Compare the resulting controller
with geometric retrieval, a force-threshold controller, and simulator-only
planning. Use the same candidate evaluation budget for the planning controllers.
Report controller overhead separately. A stronger simulator baseline can win.
No improvement is a valid result and must remain in the report.

## Minimal complete experiment

1. A Rust worker advances the real patched Rapier engine and emits structured
   observations, tear events, force estimates, and serializable snapshots.
2. Python stores compact transitions in patched Datasets. Large snapshots and
   replay geometry are separate. Scenario-level splits prevent temporal leakage.
3. Patched FAISS retrieves byte-quantized physical descriptors. Descriptor size
   follows available information; it is not padded to trigger an overflow case.
4. A small supervised dynamics model predicts force, displacement, and damage.
   Compare it with a persistence baseline on held-out scenarios.
5. Execute controllers in closed loop, recording actual outcomes and all seeds.
   Rendering and debugging snapshots never enter the observation descriptor.

## Verification

- Finite states, valid topology, mass conservation across tears, deterministic
  replay on the tested build, and independent snapshot branches.
- Attachment impulse conversion uses the actual configured solver substep.
- Retrieval distances checked against an independent integer oracle; large
  dimensions are a separate regression test, not an application feature.
- Training/calibration/test scenarios are disjoint. Models and retrieval memory
  are fitted only on training data. Controller settings are fixed before test.
- A changed connectivity observation can invalidate a memory, while a compatible
  one remains eligible. No eligible memory falls back to a documented planner.
- Record extraction, force violations, stop/timeout outcomes, and planning time.
  Count simulations and physics steps rather than assuming equal work.

## Prior art and boundaries

- [DoughNet](https://dough-net.github.io/) predicts geometry and topology changes
  for manipulation of deformable objects (ECCV 2024).
- [TopoCut](https://proceedings.mlr.press/v305/wang25c.html) studies multi-step
  cutting with topology-aware perception and policy learning (CoRL 2025).
- [Mem-World](https://arxiv.org/abs/2606.18960) adds geometric memory to
  action-conditioned world models (2026).
- [Generative Failure-to-Success Bridging](https://junhahyung.github.io/FailureToSuccess/)
  proposes retrieval and world models for recovery data; the project reports
  preliminary work, not a completed general recovery system.

The proposed contribution is an experiment about compatibility of remembered
plans after irreversible damage. No claim of being first is made. Oracle-state
results cannot establish performance with depth/force-only observations.

## Engineering constraints

Everything authored and all Git operations stay in this repository. No remote
is configured. Dependency source snapshots, caches, and build products live in
ignored local directories. Pin sources and retain their licenses. Track source,
lockfiles, experiment definitions, compact results, and verification evidence;
regenerate large artifacts using recorded commands.
