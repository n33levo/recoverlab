# Corrected damage-branch study

Frozen source `5d723b7`, fresh seeds 307 and 401, corrected in-memory simulation
forks. Seven controllers, 24 test tasks, 168 actual closed-loop episodes.
Independent audit replayed those episodes and 24 teacher episodes, reconstructed
2,528 prediction error rows, and checked 641 executed verified first steps with
zero verifier mismatches.

Adaptive verification succeeded on 23/24 tasks with zero observed load-limit
violations, using 588 speculative physics branches versus 669 for always-three
verification. Full eleven-branch planning completed 24/24 using 2,464 branches.
Learned branching alone completed 21/24 with three violations. These results do
not establish physical safety or an independent benefit from branching.

Every episode, teacher trajectory, fitting/calibration transition, prediction,
source/worker/model hash, command output, and replay/fidelity audit is retained.
Heavy joblib/Arrow artifacts remain under ignored `runs/damage-02/`.
`archive-checksums.json` verifies the captured numeric evidence;
`checksums.json` records the complete original run, including local-only files.
