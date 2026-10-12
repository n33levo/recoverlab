# Running RecoverLab

Run commands from the repository root. The tested setup is macOS on Apple Silicon,
Python 3.12, Rust/Cargo, `uv`, CMake, SWIG and Homebrew `libomp`. Linux and GPU builds
have not been tested. Native dependencies are pinned in `dependencies.json`.

**Build and Try a Simulation**
```sh
python3.12 scripts/bootstrap.py
.venv/bin/python -m recoverlab experiment --config configs/pilot.json --output runs/my-pilot
.venv/bin/python -m recoverlab replay runs/my-pilot --scenario test-000
```

The bootstrap downloads and checks the pinned archives, installs the locked
Python packages, builds FAISS, and builds the Rust worker. It writes only inside
this repository. Open the generated replay HTML directly in a browser.

**Cutting-Force Comparison**
Download the DiSECt reference recordings first:

```sh
.venv/bin/python -c "from recoverlab.disect import fetch_reference; from recoverlab.recipe_monitor import RECIPE_PROFILES; fetch_reference('.scratch/data/disect-recipes', profiles=RECIPE_PROFILES)"
.venv/bin/python scripts/run_external_monitor.py --fetch --output runs/my-cutting
.venv/bin/python scripts/audit_external_monitor.py runs/my-cutting --output runs/my-cutting-audit.json
.venv/bin/python scripts/render_external_monitor.py runs/my-cutting --output .scratch/my-cutting
```

`--fetch` imports the pinned Quantified Knife Project workbook. Data downloads
require internet access; evaluation does not use hosted models or API keys.
The source inventory records exclusions and missing recipe combinations.
See [the comparison protocol](EXTERNAL_MONITOR_PROTOCOL.md) and
[data sources](../NOTICE.md) before reusing the recordings.

**Tests**
```sh
cargo test --release --locked
cargo clippy --all-targets --locked -- -D warnings
cargo fmt --check
OMP_NUM_THREADS=1 .venv/bin/pytest -q
.venv/bin/ruff check src tests scripts
.venv/bin/ruff format --check src tests scripts
git diff --check
```

Browser checks use a local Google Chrome installation:

```sh
.venv/bin/python scripts/check_gallery.py .scratch/my-cutting --output .scratch/my-cutting-browser
```

**Saved Runs**
Finished runs cannot be overwritten. Choose a new output path for each run.
The experiment command's `--resume` option only accepts matching source, settings
and dependencies. Historical audits also need their matching worker/model files;
those large local caches are not included in Git.

`results/` keeps compact metrics, source hashes, failures and verification logs.
`runs/`, `.scratch/`, `.deps/`, `.venv/`, `.cache/` and `target/` stay local.
These experiments do not operate a physical robot.
