# Anchored Models and Shared Verification

Two separately frozen, simulation-only comparisons. Costs, force limits, success
rules, model size, original train/calibration data, and evaluation errors remain
unchanged. Earlier negative studies are preserved.

## Exact Search

`anchored-01`: 48 new tasks, six controllers, 288 episodes; source `62d64fa`.
Independent versus exact shared full search:

| Measurement | Independent | Shared |
| --- | ---: | ---: |
| Successes / tasks | 47 / 48 | 47 / 48 |
| Force violations | 0 | 0 |
| Logical candidates | 5,016 | 5,016 |
| Actual solver ticks | 152,125 | 108,443 |
| Mean decision latency (ms) | 299.5 | 214.3 |
| P95 decision latency (ms) | 562.2 | 399.0 |

Shared search is 28.5% lower in measured mean latency and uses 28.7% fewer solver
ticks. It is faster on all 48 paired task means in this run. Every candidate,
action, and executed state path matches exactly, including the one stopped task.
This is a simulator optimization, not a learned-model improvement. Request-local
caching trades extra world copies for fewer solves; the eleven-by-four request
limit bounds storage to at most 45 worlds (17 for the normal complete two-action
tree). Large-scene memory scaling and other hardware are not benchmarked.

## Learned Forecasts

Matched eight-action starts: 120 correlated windows from 48 tasks. Task-averaged
anchored versus old damage-branch errors:

| Error | Old | Anchored |
| --- | ---: | ---: |
| Position (mm) | 11.632 | 10.954 |
| Angle (rad) | 0.2011 | 0.1843 |
| Attachment load (N) | 2.0425 | 1.9716 |
| Attachment Brier | 0.13691 | 0.13669 |
| Torn-cell count | 10.332 | 10.517 |

These are modest gains, not dominance: the delta baseline's position error is
1.120 mm, and command following's is 0.406 mm. Predicted absorbing terminal modes
still contribute substantial pose drift. Torn-cell error regresses. No hidden
blade schedule or later observation is supplied to recursive forecasts.

Old progressive verification completes 48/48 with no violations. Anchored
progressive completes 47/48 with one violation after its learned load estimate
suppresses verification. Both model-only controllers complete 44/48 with four
violations. Do not replace the original controller with unguarded anchored control.

## Exact Action Guard

`guarded-01`: 24 further new tasks, four controllers, 96 episodes; source `5718d38`.
Models and thresholds are unchanged. An action that would otherwise run without
verification receives an exact one-action check. Unsafe choices trigger ranked
widening or refusal. Shared prefixes are reused within each verification batch.

| Controller | Successes | Violations | Solver ticks | Mean / P95 latency (ms) |
| --- | ---: | ---: | ---: | ---: |
| Original progressive | 23/24 | 0 | 16,983 | 90.6 / 158.2 |
| Guarded original + shared | 23/24 | 0 | 14,579 | 80.2 / 137.2 |
| Guarded anchored + shared | 23/24 | 0 | 15,206 | 86.6 / 144.3 |
| Shared full search | 23/24 | 0 | 50,585 | 204.3 / 372.0 |

Guarded original-model verification is the preferred conservative configuration
in these comparisons: all 203 decisions receive verification, including 17 the
baseline leaves unchecked, with 14.2% fewer ticks and 11.5% lower measured mean
latency. Guarded anchored control also checks every decision but does not win
against guarded original control. All methods still stop on one task.

The fresh guard set contains no blocked unsafe proposals; that count stays zero.
The real unsafe pull from the earlier run is separately blocked by a native-backed
regression. This distinction matters: fixing a known failure is not proof that the
fresh set contained it, or that every unseen task can be recovered. Maximum budget
is one guard plus eleven fallback candidates, not three. No threshold retuning.

## Reproduce

From the repository root, after the original `damage-02` data/model run exists:

```sh
.venv/bin/python scripts/run_anchored_study.py --output runs/new-anchored
.venv/bin/python scripts/audit_anchored_study.py runs/new-anchored --output runs/new-anchored-audit.json
.venv/bin/python scripts/run_guarded_study.py --anchored runs/new-anchored --output runs/new-guarded
.venv/bin/python scripts/audit_guarded_study.py runs/new-guarded --anchored runs/new-anchored --output runs/new-guarded-audit.json
.venv/bin/python scripts/render_anchored_results.py runs/new-anchored --guarded runs/new-guarded --output .scratch/new-anchored
```

Use clean committed source and fresh output paths. Repeating these fixed seeds is
a reproducibility check, not another independent held-out experiment. Frozen
protocols: [anchored](ANCHORED_MODEL_PROTOCOL.md) and [guard](GUARDED_MODEL_PROTOCOL.md).
Compact records: [anchored](../results/anchored-01/README.md) and
[guard](../results/guarded-01/README.md). Large model/Arrow files and generated
visuals remain local and ignored.

Independent audits replay 384 episodes / 3,491 actions, reproduce all 6,480
forecast rows and the guard study's 825 decisions, compare all 5,016 full-search
candidates, and verify 2,537 selected first steps without mismatches. Source,
data, models, and numeric files are checksum-checked. Final source tests pass:
148 Python tests, six release Rust tests, strict Clippy, both formatters, Ruff,
and whitespace validation. Command transcripts are retained with the evidence.

The clean-source gallery at `.scratch/anchored-01/index.html` contains four
PNG/PDF figures and a ten-frame actual-geometry/recursive-forecast GIF. Desktop
and narrow browser checks pass, including every frame, labels, local links,
animation, and offline rendering. Its selection rule does not filter for which
model looks better.

Oracle connectivity, synthetic materials/load estimates, zero gravity, no contact
jamming or regrasping, and zero physical trials still apply. These experiments do
not establish physical safety, a general-purpose world model, or research novelty.
