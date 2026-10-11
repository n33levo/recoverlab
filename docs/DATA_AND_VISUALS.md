# Data selection and visual records

## Selected external reference

[DiSECt's published cutting dataset](https://github.com/NVlabs/DiSECt/blob/ff90165070335bb8033000373d2d20c6aac13edd/dataset/README.md)
is the closest immediately usable reference found for this laptop workflow.
It provides Ansys LS-DYNA simulated knife forces, recorded node motion, and mesh
assets for deformable solids. The published task deliberately changes the solid
by cutting, making it more relevant than general rigid-object demonstrations.

The local import uses immutable revision
`ff90165070335bb8033000373d2d20c6aac13edd`:

- Nine force recordings: the complete cylinder speed sweep (35, 45, 50, 55,
  65 mm/s), its potato/apple material variants at 50 mm/s, and the canonical
  prism/potato and sphere/apple recordings. Each is imported in full.
- One cylinder/cucumber node-motion recording: 22 states, 16,652 recorded nodes.
- SHA-256 and byte size are checked against each pinned Git LFS pointer before
  data is used. The source README and an import manifest are retained.
- CSV parsing preserves signed XYZ force components and requires equal,
  strictly increasing clocks. Figures plot the resultant norm in newtons.
- The motion archive is loaded with `allow_pickle=False`. Its duplicate node
  group clocks must agree. Coordinates follow the publisher's SI convention;
  node figures convert meters to millimeters explicitly.

The force sweeps hold geometry fixed and vary speed or material separately.
Comparing a sphere/apple trial with a prism/potato trial would confound geometry
and material, so those are imported but not used to infer an isolated effect.
The cylinder GIF uses all 22 published states and its corresponding force file.
Its color is displacement from the initial state, not a fabricated fragment ID.

This is an **external simulation reference**. Knife contact forces are not the
same target as RecoverLab's summed attachment-load estimate. The files contain
no RecoverLab extraction-success label or retainer-attachment mask. They are
therefore imported for reproducible force/motion analysis, not silently pooled
into the existing controller's training set. Calibrating Rapier against them
would require reproducing the cutting geometry, contact, boundary conditions,
material, and measured force definition first.

Credit: Eric Heiden, Miles Macklin, Yashraj Narang, Dieter Fox, Animesh Garg, and
Fabio Ramos, *DiSECt: A Differentiable Simulation Engine for Autonomous Robotic
Cutting*, RSS 2021. Dataset license:
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
Derived figures retain source and license notices. Changes are projection,
displacement coloring, and force plotting. Use here remains local research;
the dataset has a noncommercial restriction.

## Other candidates reviewed

| Candidate | Relevant content | Why it was not selected for this import |
| --- | --- | --- |
| [DoughNet](https://github.com/dornik/doughnet) | Geometry and topology prediction; synthetic and real manipulation trajectories | The [hosted file listing](https://real.stanford.edu/doughnet/) lists a 15G HDF5 file. Its loader README names `train`, `val_test`, and `real` splits, but establishes neither force labels nor an explicit dataset license. Better future perception candidate; not downloaded. The code's MIT license is not assumed to cover separately hosted data. |
| [TopoCut](https://topocut.github.io/) | Multi-step cutting with particle damage and topology reconstruction | The reviewed project page still marks code as coming soon and does not provide a usable raw dataset/schema download. Videos alone cannot supply verified force or connectivity labels. |
| [RoboMimic](https://robomimic.github.io/docs/v0.4/datasets/robomimic_v0.1.html) | Published simulation and physical manipulation demonstrations | Documented tasks do not establish the fracture/connectivity labels needed by the present solid-retainer experiment. |
| [Diverse UMI](https://pantheon.inc/research/diverse-umi) | Deliberate failure and recovery collection | Useful future observation data; the reviewed article does not establish calibrated fracture/load annotations for this task. |

Dataset age is not a selection criterion by itself. Available raw measurements,
relevant mechanics, documented units, reproducible access, laptop cost, and clear
usage terms are what make the selected reference useful.

## RecoverLab visual evidence

`.scratch/` is a local, ignored artifact directory inside this repository.
Source, capture logic, and this method record are tracked. Downloaded data,
large replay HTML, GIFs, and generated figures stay local.

The gallery includes five recorded RecoverLab episodes: the first instance of
success, force violation, stop, and timeout in the frozen suite, plus the first
successful budget-three filtered-retrieval episode with a scheduled cut and
a recorded one-attachment state. The latter is seed 97, `test-001`: a cut occurs
at action three; the final action is `peel_right`, and extraction succeeds.
This is an illustrative case, not evidence that every recovery succeeds.

Every trajectory is rerun with the source worker selected by SHA-256. Force,
running maximum load, pose, shape, connectivity, time, and outcome are checked
against the saved record before frames are rendered. The complete chosen
episode and reconstructed geometry are saved beside each animation.

Visual conventions:

- Titles include controller, seed, scenario, rollout budget, and terminal outcome.
- Every animation frame includes recorded simulation time and action/state.
- RecoverLab uses a labeled x-y projection in meters, with left/right attachment
  states, actual component pose, and gripper target.
- Load curves label newtons and distinguish sampled load, running sampled peak,
  and the configured limit. The peak avoids hiding a violation after load drops.
- DiSECt uses millimeters for node position/displacement and newtons for knife
  force. Both its image and caption identify the dataset and simulation source.
- GIF playback is 250 ms per recorded state; the final state is held 1250 ms.
  Simulation timestamps are authoritative. No intervening states are invented.
- Aggregate figures show every controller outcome, episode latency, numerical
  sensitivity, and isolated stage timings. Their inputs are copied into the
  capture's `sources/` directory. PNG and PDF exports are retained.
- The gallery has source records, local interactive replays, manifests, file
  hashes, and desktop/narrow browser checks. Dataset attribution is preserved.

## Reproduce

The initial capture downloads about 10 MB of published reference files. It needs
internet access and the existing local simulation worker. No GPU is required.

```sh
.venv/bin/python -m recoverlab capture runs/validation-02 --output .scratch/gallery-new
.venv/bin/python scripts/check_gallery.py .scratch/gallery-new --output .scratch/checks-new
```

Open `.scratch/gallery-new/index.html` directly in a browser. The generated
gallery, GIFs, and copied interactive replays work offline.

From the capture directory, `shasum -a 256 -c SHA256SUMS` verifies generated files.
The import manifest separately verifies downloaded files. Existing capture
directories are never overwritten. Physical trials remain zero.

## Latest model and guard gallery

`.scratch/anchored-01/index.html` contains four labeled PNG/PDF figures and a
ten-frame GIF rendered from clean source `610889b`. The GIF selects the first
full-search held-out episode with a scheduled cut and at least eight actions,
irrespective of outcome. Old and anchored forecasts are unrolled from the initial
observation only; no later observations or blade timing are supplied. Forecast
curves are aligned by action index to the actual trajectory timestamps. The teal
mesh is recorded Rapier geometry, not predicted geometry.

The figures retain every outcome from both separately frozen comparisons,
including model-only violations, the unguarded anchored controller's failure,
and the guard study's remaining stop. Full-search timing pairs use identical
candidate coverage and action/state paths; guard results use 24 further fresh
configurations. Reduced unique solver work is not mislabeled as fewer candidates.

Desktop and 390-pixel-width checks pass for all five images, every GIF frame,
animation, nonblank content, alt labels, links, offline rendering, and overflow.
Media checksums, clean-source provenance, and browser receipts are retained with
`results/guarded-01/verification/`. No physical experiment was performed.

## Recipe-inspection replay

The second application uses fourteen published force profiles in a separate
`.scratch/data/disect-recipes/` cache, including six additional sphere curves.
Existing references and benchmark records are unchanged. Material-property
mismatches use the same geometry and feed speed, not unrelated shapes.

`.scratch/recipe-02/index.html` contains two labeled PNG/PDF figures and twenty
diagnostic GIF frames. The first primary nominal and first mismatched-material
cut are selected irrespective of detector outcome. The nominal false alarm is
visible in the replay. These are source force traces with causal diagnostics,
not generated robot motion or claimed successful stops. Units distinguish force
in newtons, commanded knife travel in millimeters, and logged simulation time.

The clean-source renderer and desktop/narrow browser receipts, nonblank pixel
checks, and media hashes are retained in `results/recipe-01/verification/`.
DiSECt / Eric Heiden and collaborators, NVIDIA / RSS 2021, CC BY-NC 4.0.
The task is a constructed recipe-inspection experiment on published simulation;
no physical trial, counterfactual stopping result, or production validation.

## Independent physical cutting comparison

The [external comparison](EXTERNAL_MONITOR_RESULTS.md) imports Seattle Ultrasonics'
Quantified Knife Project workbook: 523 raw cut traces from 21 knives. It supplies
logged time, tool pose and scale signal, unlike video-only manipulation datasets.
Keep original scale units; do not invent a Newton conversion. Record missing
knife/food combinations and timestamp reconstruction. An offline motion check
excludes one incompatible Tomato push-cut trace; all source traces and the original
exploratory run remain retained. The corrected cohort contains 522 cuts.

Three figures and a twenty-frame measured-signal GIF live in
`.scratch/external-monitor-02/index.html`. They compare frozen inspection alarms,
retrospective matched-FPR sensitivity, ROC and whole-knife uncertainty. Both browser
sizes and all media hashes pass. No generated robot motion or counterfactual
intervention. LOF leads the physical comparison; travel memory's remaining misses
and false alarms are included. This is not external world-model validation.
