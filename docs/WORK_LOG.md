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
