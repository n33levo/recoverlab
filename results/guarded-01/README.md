# Fresh exact-action guard comparison

Frozen source `5718d38`, fresh scenario seeds 1103/1217, fixed models 307/401.
Four controllers, 24 tasks, 96 episodes. No refit or threshold adjustment.

All controllers complete 23/24 tasks with zero observed force violations and
one stop. Guarded original-model shared verification checks every one of its
203 decisions, including 17 otherwise unchecked actions. It uses 14,579 versus
original progressive's 16,983 solver ticks (14.2% fewer). Mean decision time is
80.2 versus 90.6 ms (11.5% lower); p95 is 137.2 versus 158.2 ms.

Guarded anchored control also checks every decision, but is slower than guarded
original control and does not improve success count. Full shared search has the
same outcomes with more planning work. The stopped task is still unsolved.

Independent audit recomputes all 825 decisions from the saved models, replays
all 825 actions, and checks 804 verified first steps with zero mismatches.
The 26 supplemental first-action guards in this fresh run block no proposals;
the earlier unsafe pull is separately blocked in a real-worker regression.
Worst-case logical budget is twelve: one guard plus eleven fallback sequences.

Scenarios, episodes, all outcomes, source/worker/model hashes, command output,
and audit are retained here. Heavy models remain local in ignored runs. Oracle
state, synthetic forces/materials, zero gravity, no contact jamming or regrasp,
and zero physical trials. No safety or research novelty claim.
