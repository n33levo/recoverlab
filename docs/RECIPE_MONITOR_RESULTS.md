# Cutting Recipe Verification

Second use case: **first-slice material inspection for automated cutting**.
A machine expects a nominal material recipe, but the observed force response
may correspond to different material properties. Compare the cut with nominal
force-response memory and request inspection before processing the rest of a
batch. This is a possible application, not a tested production deployment.

## Implementation and Data

Travel-aligned memory compares force responses at the same commanded knife
travel, then interpolates between known feed speeds. A causal trailing 2 mm
residual score requests inspection when it exceeds a held-out nominal calibration
threshold. Unsupported reference ranges abstain; startup windows are not filled
with zeros. No actual material label or future observation enters the monitor.

This adds a separate force-response model suited to the available signals. It
does not pretend the Rapier gripper model transfers to missing DiSECt robot-state
fields. It reuses RecoverLab's data loaders, compact Arrow records, source
provenance, causal evaluation, scientific capture, and browser verification.
The reference is intentionally independent of the current observed forces:
an autoregressive forecaster could follow a wrong-material trace closely and
therefore conceal the recipe mismatch it is supposed to help identify.

Use fourteen checksum-pinned [DiSECt LS-DYNA force recordings](https://github.com/NVlabs/DiSECt/blob/ff90165070335bb8033000373d2d20c6aac13edd/dataset/README.md):
seven cylindrical and seven spherical cuts. Within each known geometry, nominal
material properties have five feed speeds; two other materials use 50 mm/s.
The expected/wrong recipe assignments are constructed diagnostic scenarios,
not incidents reported by the dataset authors. Ten unique recordings appear
in held-out testing; four speed-anchor recordings are training references only.

Frozen source: `3dbbf9a`. No threshold changes after seeing mismatch results.
Protocol: [RECIPE_MONITOR_PROTOCOL.md](RECIPE_MONITOR_PROTOCOL.md).

## Results

Primary comparison: same 50 mm/s speed, two nominal controls and four distinct
material-mismatch records across the two geometries.

| Method | Detected mismatches | Misses | Nominal false alarms |
| --- | ---: | ---: | ---: |
| Travel-aligned memory | 4/4 | 0 | 1/2 |
| Time-aligned memory | 2/4 | 2 | 0/2 |
| High-force alarm | 1/4 | 3 | 0/2 |

Travel-aligned alarms occur at 29.4-37.7 mm of commanded travel for the mismatched
records. The nominal cylinder falsely alarms at 43.45 mm. These are not immediate
material identification or proof that stopping would prevent damage. Inspection
is intentionally a weaker action than autonomous stopping or material rejection.

Across all six folds, travel-aligned memory detects 12/12 mismatch exposures with
2/6 nominal false alarms; time-aligned memory detects 6/12 with 2/6 false alarms;
high-force alarms detect 3/12 with 0/6 false alarms. The twelve mismatch exposures
reuse four source curves and are **not twelve independent trials**. No unsupported
test updates occur inside the evaluated range; out-of-range abstention is separately
unit-tested. Measured travel-memory P95 update time is 0.026 ms on this laptop,
excluding file I/O, startup, and the dataset writer. No end-to-end realtime claim.

The false alarms mean this is an inspection prototype, not a calibrated
production-quality detector. More repeated nominal cuts, physical sensor data,
and operating-condition coverage are needed before deployment. The advantage
over a high-force threshold is sensitivity to changed response, including lower
forces; it is not an established safety or novelty result.

## Verification and Visuals

Independent audit rechecks all source files, recomputes thresholds and all 9,858
diagnostic rows / 54 method cases, and checks eighteen truncated-stream prefixes.
There are zero recomputation mismatches. JSON and compact Arrow records agree.
All original benchmarks and the original nine-profile cache remain unchanged.
The final suite passes 157 Python tests, including the earlier RecoverLab tests.
Ruff, formatting, data hashes, and generated media hashes pass.

`.scratch/recipe-02/index.html` contains two labeled PNG/PDF figures and a
twenty-frame force-trace GIF. The replay selects the first primary nominal and
first primary mismatch regardless of detector outcome, so its nominal false
alarm is shown rather than hidden. It uses recorded samples, not a fabricated
robot animation. Desktop and narrow-browser checks pass for labels, frames,
animation, local links, overflow, and offline rendering.

```sh
.venv/bin/python scripts/run_recipe_monitor.py --fetch --output runs/new-recipe
.venv/bin/python scripts/audit_recipe_monitor.py runs/new-recipe --output runs/new-recipe-audit.json
.venv/bin/python scripts/render_recipe_monitor.py runs/new-recipe --output .scratch/new-recipe
.venv/bin/python scripts/check_gallery.py .scratch/new-recipe --output .scratch/new-recipe-browser
```

Use committed source and fresh output paths. Repeating the fixed folds is a
reproducibility check, not additional independent evidence. Compact source hashes,
cases, diagnostics, and audits: [results/recipe-01](../results/recipe-01/README.md).

DiSECt data: Eric Heiden and collaborators, NVIDIA, RSS 2021, CC BY-NC 4.0.
Published simulation only, zero physical trials and no counterfactual stopping,
force-reduction, or damage-prevention claim. All work remains local.
