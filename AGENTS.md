# AGENTS.md

Guidance for AI coding agents and human contributors working in this repository. Read this file before making changes.

## 1. Project summary

`post-stroke-plasticity-sim` is a lightweight, reproducible **Brian 2** spiking neural network (SNN) simulation. It explores how focal lesions (a deliberately simplified proxy for stroke) degrade associative pattern recall in a recurrent leaky integrate-and-fire (LIF) network, and whether spike-timing-dependent plasticity (STDP) supports recovery over time.

- **Scope and requirements:** `docs/PRD.md` is the author's verbatim PRD and the source of truth. It is **local-only and git-ignored**: never commit, push, or link to it, and never mention it in `README.md` or other public-facing files. Do not edit it silently. If the implementation has to deviate from it, document the change in `README.md`.
- **Current status:** MVP implementation, documentation, and clean-clone Definition-of-Done verification are complete. All modules in `src/` (`config.py`, `network.py`, `lesion.py`, `metrics.py`, `plasticity.py`, `plotting.py`, `experiments.py`, `progressive.py`) are implemented and tested; `notebooks/01_experiments.ipynb` executes the single-seed pipeline, 5-seed × 7-condition grid (exporting under `results/`), figure generation (`figures/`), and the optional progressive-degradation quick run (3-seed × 2-mode stacked-lesion table, exporting under `results/`); and `README.md` embeds all three figures with verified multi-seed findings, calibrated hyperparameters, progressive-run results, and model limitations.
- **Hard boundary:** this is a computational neuroscience learning project. It is **not** a clinical model of stroke, a diagnostic tool, or a biophysically realistic cortex. Never imply clinical validity in code, figures, commit messages or docs.

## 2. Commands

The pinned environment targets Python 3.10+ (see `requirements.txt`; pins are selected per interpreter version with environment markers).

```bash
make setup        # create .venv, install runtime + dev dependencies (override with PYTHON=python3.12)
make check        # ruff lint + format check + pytest
make test         # pytest only
make lint         # ruff check + ruff format --check
make format       # ruff format + ruff check --fix
make notebook     # execute notebooks/01_experiments.ipynb headlessly and save outputs in place
make clean        # remove caches (keeps .venv)

# interactive work
.venv/bin/jupyter lab notebooks/01_experiments.ipynb

# equivalent direct commands
.venv/bin/python -m pytest
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/jupyter nbconvert --to notebook --execute notebooks/01_experiments.ipynb --inplace --ExecutePreprocessor.timeout=5400
```

Do not add dependencies without pinning them in `requirements.txt` (runtime) or `requirements-dev.txt` (dev only), and keep the Python 3.10+ markers working. No `pandas`, `seaborn`, `scikit-learn` etc. in the MVP: NumPy, SciPy, Matplotlib, Brian 2 and Jupyter are the whole runtime stack.

## 3. Repository map

```text
├── docs/PRD.md              # LOCAL-ONLY requirements (git-ignored, never pushed)
├── README.md                # framing, how to run, embedded figures, verified findings, design notes, limitations
├── AGENTS.md                # this file
├── requirements.txt         # pinned runtime deps with per-Python-version markers
├── requirements-dev.txt     # pytest, ruff
├── pyproject.toml           # ruff + pytest config (tool config only, not a build config)
├── Makefile                 # setup / test / lint / notebook shortcuts
├── src/
│   ├── config.py            # central dataclasses, experiment grid, deterministic seeds
│   ├── network.py           # LIF network builder, pattern encoding, recall probing and scoring
│   ├── lesion.py            # deterministic neuron/synapse lesion selection and application
│   ├── plasticity.py        # bounded STDP on E->E synapses and post-lesion recovery protocol
│   ├── metrics.py           # firing rate, pattern overlap, weight drift, mean±std summary
│   ├── plotting.py          # headless raster, recovery curve and weight heatmap figures
│   ├── experiments.py       # multi-seed grid runner, aggregation and CSV/JSON/NPZ export
│   └── progressive.py       # optional stacked-lesion quick run, aggregation and CSV/JSON export
├── notebooks/
│   └── 01_experiments.ipynb # end-to-end single-seed, 5-seed grid, figures and progressive quick run
├── tests/
│   ├── test_config.py       # config, condition grid and seed-derivation tests
│   ├── test_environment.py  # dependency import smoke tests
│   ├── test_experiment_pipeline.py # fast end-to-end build/encode/probe/lesion/recovery smoke (numpy runtime)
│   ├── test_experiments.py  # multi-seed grid runner, aggregation, export and determinism tests
│   ├── test_lesion.py       # lesion selection, edge fractions and neuron/synapse effect tests
│   ├── test_metrics.py      # firing rate, overlap, weight drift and summary metric tests
│   ├── test_network.py      # builder, encoding/probing determinism, selective recall and runtime smoke tests
│   ├── test_plasticity.py   # STDP bounds/off-equality, recovery determinism and per-epoch records
│   ├── test_plotting.py     # headless PNG output, default output paths and input validation
│   └── test_progressive.py  # stacked-lesion quick run, nesting, aggregation, export and determinism
└── figures/                 # committed PNGs (raster_comparison, recovery_curves, weight_heatmap)
```

`results/` is created at runtime for raw per-seed outputs and is git-ignored. `src/plasticity.py`, `src/plotting.py`, `src/experiments.py` and `src/progressive.py` are intentional additions to the original illustrative tree so plasticity, figures, multi-seed aggregation/export and the optional progressive quick run remain modular and unit-testable.

## 4. Architecture and data flow

```text
config.py (ExperimentConfig, config_for, derive_seed)
   -> network.py     build_network -> encode_patterns -> probe_patterns
   -> lesion.py      apply_lesion (after encoding)
   -> plasticity.py  configure_stdp -> run_recovery (periodic cues, per-epoch probes)
   -> metrics.py     mean_firing_rate_hz, pattern_overlap_score, weight_drift, summarize
   -> experiments.py run_experiment_grid -> aggregate_results -> save_results (results/)
   -> progressive.py run_progressive_degradation -> aggregate_progressive_results -> save_progressive_results (results/)
   -> plotting.py    plot_raster_comparison, plot_recovery_curves, plot_weight_heatmap (figures/)
   -> notebooks/01_experiments.ipynb orchestrates end-to-end runs and displays summaries
```

- The notebook orchestrates and presents; simulation and analysis logic lives in `src/` so it can be unit-tested.
- `src` modules must be importable without side effects. No simulation at import time and no top-level file writes.
- A single run is fully described by an `ExperimentConfig`. Use `config_for(condition, seed)` to build it; do not pass loose parameter overrides around.
- Keep `src/config.py` free of Brian 2 imports. It stores plain numbers in the unit named by each field (`_ms`, `_mV`, `_hz`); convert to Brian 2 units at the module boundary (`tau_mem_ms * ms`).
- No magic simulation numbers outside `src/config.py`. If a new parameter is needed, add it to the right dataclass (with validation in `__post_init__`) and to `tests/test_config.py`.

### Simulation contract

- **Neurons:** LIF, current-based delta synapses, 320 excitatory + 80 inhibitory (80/20), no self-connections, sparse random connectivity from a seed-derived mask.
- **Patterns:** `n_patterns` disjoint assemblies of `assembly_size` excitatory neurons (default 3 × 40). A cue is Poisson input to the assembly.
- **Lesion:** applied only *after* encoding. `LesionConfig.fraction` is the share of **excitatory** neurons selected, using `derive_seed(seed, "lesion", fraction)` only, so `"neuron"` and `"synapse"` targets hit the same cells for a given seed and fraction. `"neuron"` holds selected somas silent; `"synapse"` removes/zeros their outgoing synapses.
- **Optional progressive lesion:** nested cumulative subsets from one seeded permutation (`derive_seed(seed, "progressive_lesion")`) at cumulative fractions `0.10 -> 0.50` in `0.10` steps; each step applies the cumulative subset via `apply_progressive_lesion`, runs one 1 s recovery epoch with advancing `epoch_offset`, and probes recall/firing rate/weight drift.
- **STDP:** pair-based, excitatory → excitatory synapses only, hard bounds `[w_min_mV, w_max_mV]`. When `stdp.enabled` is False, weights must be bit-for-bit unchanged by recovery — test exact equality.
- **Recovery:** `protocol.recovery_epochs` epochs with periodic cues; probe after each epoch. With STDP off this is the time-matched control.
- **Probe window:** per-pattern evoked response = per-neuron spike counts (converted to Hz) over `protocol.probe_window_ms` after cue onset. Baseline, post-lesion and post-recovery probes must use identical timing.

### Metric definitions (fixed)

- **Firing rate (Hz):** `mean(spike_counts) / (duration_ms / 1000)`. Report baseline, immediately post-lesion, and post-recovery.
- **Pattern overlap:** cosine similarity between the evoked response vector and the binary target assembly vector over all excitatory neurons; `0.0` if either vector is all zeros. Report per pattern and averaged across patterns, with the exact aggregation stated in the notebook/README.
- **Weight drift:** `after - before` on the E→E weight matrix: `mean_delta` (signed), `mean_abs_delta`, `max_abs_delta`, `fraction_changed`.
- **Across seeds:** mean ± sample std (`ddof=1`; std `0.0` for n < 2), n = `len(SEEDS)` = 5 unless a run is explicitly labelled otherwise.
- Changing any of these definitions requires a note in `README.md` and updated tests.

## 5. Scientific integrity rules

1. **Never fabricate results.** No invented numbers, figures, tables or "expected" outputs presented as observed. README findings and figures come only from an actual executed notebook / saved run outputs.
2. **Stay honest about uncertainty.** Report mean ± std and seed count; report null, negative or unstable results as they are; never cherry-pick a seed for aggregate claims. If a single representative seed is shown in a figure, say which seed and why.
3. **Reproducibility is mandatory.** All randomness (connectivity, pattern assignment, lesion selection, Poisson background, cues) must flow from `derive_seed(base_seed, tag...)` / `SEEDS`. Never use unseeded `np.random`, Python's `random`, or `hash()` for seeding. Seed Brian 2 explicitly before each run/build (`brian2.seed(...)` or the equivalent device call) and re-seed after reinitialising the device so repeated runs produce identical results. Add a determinism test for any stochastic component.
4. **Tune on purpose.** Hyperparameters may be tuned to get a stable, responsive baseline (spontaneous activity that is neither silent nor saturating) before lesion experiments. Tune in `src/config.py`, not in the notebook, and record the final values in the README.
5. **Do not overclaim.** The model is a toy LIF network with random, non-spatial connectivity and no homeostasis in the MVP. Limitations must stay in the README even when results look good.
6. **No clinical or diagnostic language** anywhere (README, docstrings, figures, commit messages).

## 6. Coding conventions

- Python 3.10+ compatible syntax only (CI/users may run 3.10/3.11). Use `from __future__ import annotations`, built-in generics (`tuple[int, ...]`, `dict[str, float]`), `X | None`, dataclasses, and `pathlib.Path`.
- Type hints on public functions; short NumPy-style or Google-style docstrings. Keep functions small and testable.
- Use `matplotlib.use("Agg")` (or `matplotlib.pyplot.switch_backend("Agg")` when headless) in `plotting.py`; never call `plt.show()` in library code. `figures/` PNGs are committed; `results/` is not.
- Prefer Brian 2's `cython` runtime when a working compiler is available and fall back to `numpy` otherwise; do not require a C compiler for correctness. Keep Brian 2 code inside `src/` (the notebook only calls `src` functions).
- Keep notebook code cells thin: setup, orchestration, display. No copy-pasted simulation equations in the notebook.
- Ruff settings live in `pyproject.toml` (line length 100, py310 target). Run `make format` and `make check` before committing.

## 7. Testing expectations

- Unit-test pure logic without running a full simulation where possible: lesion selection determinism, size and target-invariance; lesion fraction 0.0 → no-op; STDP weight bounds; exact no-weight-change with STDP off; cosine overlap (identical, orthogonal, zero vectors); firing-rate conversion; weight-drift keys; `summarize` with 1 and many values.
- Add a fast Brian 2 smoke test (small network or `numpy` runtime) once `build_network` exists, so `pytest` catches broken equations without running the full experiment grid.
- After implementing the MVP, verify the Definition of Done from a clean environment: fresh clone, `make setup`, `make check`, `make notebook`; confirm all three PNGs exist in `figures/`, the README embeds them, and the notebook shows no errors and is committed with its outputs.

## 8. Git and collaboration

- **Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/):** `<type>(<optional scope>): <summary>`.
  - Types: `feat`, `fix`, `docs`, `test`, `refactor`, `chore`, `build`, `perf`, `ci`, `style`.
  - Imperative mood, lowercase summary, no trailing period, first line <= 72 characters.
  - Add a body (blank line after the summary) when the *why* is not obvious; use footers such as `BREAKING CHANGE: ...` when applicable.
  - Examples: `feat(network): add recurrent LIF network builder`, `feat(lesion): add deterministic neuron and synapse silencing`, `test(metrics): cover overlap edge cases`, `docs(readme): add verified multi-seed findings`, `chore(deps): pin runtime dependencies for Python 3.10-3.13`.
- **Commit atomically:** one logical change per commit (implementation + its tests + relevant docs). Do not mix unrelated refactors or docs rewrites into a feature commit.
- **Land work through pull requests and preserve atomic commits when merging.**
  - Put feature, fix and docs work on a neutral branch and land it through a PR whose description closes its issue (`Closes #<issue>`) after `make check` passes. Do not push feature work directly to `main`.
  - Give the PR title the same Conventional Commit form as a commit summary (imperative, lowercase, no trailing period, <= 72 characters).
  - Merge with **Rebase and merge** so each atomic Conventional Commit in the PR lands on `main` individually in a linear history. Do not use GitHub's default `Merge pull request #...` / `Merging #...` message.
  - Squash only when the whole PR is a single logical change; use a Conventional Commit summary as the squash message and put the details and `Closes #<issue>` in the body.
- **Never** add `Co-Authored-By` trailers or any AI/agent attribution to commits, PR descriptions or docs.
- Keep branch names neutral and descriptive of the change (e.g. `feat/lesion-module`), not of internal tooling.
- Commit the executed notebook (with outputs) and the three `figures/*.png` files; do not commit `.venv/`, `results/`, `docs/PRD.md`, caches or `.ipynb_checkpoints/`.
- Keep the README and `AGENTS.md` in sync when commands, structure or conventions change.

## 9. MVP status and next steps

Completed MVP stages:

1. `src/network.py`, `src/metrics.py`, `src/lesion.py`, `src/plasticity.py`, `src/plotting.py`, `src/experiments.py` and their unit/smoke tests.
2. End-to-end execution of `notebooks/01_experiments.ipynb` across all 5 seeds × 7 conditions, exporting raw/aggregated metrics under `results/` and committing the three PNGs in `figures/`.
3. `README.md` with embedded figures, verified multi-seed findings, final calibrated hyperparameters/design notes, and model limitations.
4. Clean-clone Definition-of-Done verification (`make setup`, `make check`, `make notebook`, figure hash check, PRD exclusion check, and fixed-seed determinism checks).
5. Optional progressive-degradation quick run (`src/progressive.py`, nested lesion selection in `src/lesion.py`, notebook section 8, and README results table; 3 seeds × 2 STDP modes × 5 cumulative steps, exported under `results/progressive_*`).

## 10. Out of scope for the MVP (V2 backlog)

Homeostatic synaptic scaling, spatially contiguous (2D grid) lesions, multi-stage progressive degeneration, grounding in open datasets (MNE/Nibabel), and an interactive widget/Streamlit explorer. Do not start these before the MVP Definition of Done is met.
