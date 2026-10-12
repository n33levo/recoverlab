# Replays and Results

**Recovery After a Tear**
![Recorded Rapier trajectory with two model forecasts](recovery-rollout.gif)

Seed 701, test-001. The mesh and black outline are recorded simulator state;
dashed outlines are forecasts. Both models receive the initial state and action
sequence, not later observations. This example was the first full-search episode
with a hidden cut and at least eight actions, regardless of outcome.
[All planning results](../ANCHORED_MODEL_RESULTS.md).

**Cutting Inspection**
![Recorded nominal and mismatched cutting-force traces](cutting-replay.gif)

Seattle Ultrasonics recordings: expected Bread, recorded Bread/Potato.
These are the first supported queries in fold 0, selected regardless of alarm
outcome. Scale units are not Newtons. This is an offline replay, not a robot stop.

![All six methods compared on held-out physical cuts](cutting-comparison.png)

LOF leads this comparison. The right panel uses a retrospective test false-alarm
cap; it does not set the monitor's deployed threshold.
[Full cutting results and source exclusions](../EXTERNAL_MONITOR_RESULTS.md).

GIF playback uses 250 ms per displayed state; plot timestamps are recorded time.
Media are unchanged copies of the saved captures. Hashes and original render
receipts are in [provenance.json](provenance.json). Source notices: [NOTICE.md](../../NOTICE.md).
