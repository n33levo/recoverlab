# Initial damage-branch study

Frozen source `6b24b24`, seeds 211 and 257. This run exposed a correctness
defect in serialization-based speculative physics branches after tearing.
Its raw observations and results are preserved, not presented as a comparison
with a faithful physics verifier. See the protocol amendment and corrected
study in `../damage-02/`.

Retained evidence includes every closed-loop episode, teacher trajectory,
fitting/calibration transition, scored prediction, original source/worker/model
hashes, command output, and independent replay/fidelity audit. Heavy joblib/Arrow
artifacts remain under the ignored local `runs/damage-01/`.

`archive-checksums.json` verifies the captured numeric inputs and outputs.
`checksums.json` records the complete original run, including local-only files.
No physical robot trials or braking experiments were performed.
