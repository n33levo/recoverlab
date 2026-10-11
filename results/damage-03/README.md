# Fresh progressive-verification comparison

Frozen source `0159ad4`. New scenario seeds 503/601; fixed models/calibration
from 307/401. Four controllers, 24 tasks, 96 closed-loop episodes.

Progressive verification completed 23/24 tasks with no observed sampled-load
violations, versus 21/24 for adaptive/always-three verification and 24/24 for
full physics planning. It widened four decisions and recovered two tasks.
Its total speculative physics branches were 602 versus full planning's 2,453.
One task still gets stranded earlier; widening cannot undo that choice.

Independent audit replayed 96 episodes/860 actions and checked 800 executed
verified first steps with zero mismatches. The worst-case search budget is
eleven, not three. No physical trials or novelty claim.

Raw scenarios, every episode/decision, parent model hashes, source/worker
provenance, command output, and audit are retained here. Archive checksums
cover captured numeric evidence; complete per-episode local outputs remain in
ignored `runs/damage-03/`.
