# Anchored response and exact prefix sharing

Frozen implementation `62d64fa`, fresh seeds 701/809/907/1009, 48 tasks,
six controllers, 288 episodes. Original train/calibration data only; no threshold,
cost, success rule, or metric changes. All unfavorable outcomes remain recorded.

Exact shared search matched independent full search on all 48 action/state paths
and all 5,016 candidates over 456 decisions. Both completed 47/48 tasks with no
observed force violations and one stop. Solver ticks decreased from 152,125 to
108,443 (28.7%). Mean decision latency decreased from 299.5 to 214.3 ms (28.5%);
p95 decreased from 562.2 to 399.0 ms. All eleven candidates are still considered.

On matched eight-action forecast starts, anchored versus old damage branches:
position 10.95 versus 11.63 mm, angle 0.184 versus 0.201 rad, load 1.972 versus
2.043 N. Attachment Brier scores were nearly unchanged (0.1367 versus 0.1369);
torn-cell error worsened. The simpler delta/command-following baselines still
have substantially lower position error. These are modest, not universal gains.

Old progressive verification completed 48/48 with no violations. Anchored
progressive completed 47/48 with one unchecked force violation. Both model-only
planners completed 44/48 with four violations. This rules out deploying the new
model as an unverified controller. Its underestimated load is retained as an
exact-guard regression, not reclassified as success.

Independent audit replayed 2,666 actions, reproduced all 6,480 prediction rows,
and checked 1,733 verified first steps without mismatches. The source digest
matches the frozen commit. Full model/Arrow files stay in local ignored runs;
their checksums and all compact numeric evidence are retained here.

Oracle state, synthetic materials/load estimates, zero gravity, no contact
jamming/regrasp, and zero physical trials. No research novelty or physical safety
claim. The separate guard study must use fresh scenarios, not these 48 tasks.
