# AGENTS.md

Guidance for AI coding agents and human contributors working in this repository. Read this file before making changes.

## 1. Project summary

`post-stroke-plasticity-sim` is a lightweight, reproducible **Brian 2** spiking neural network (SNN) simulation. It explores how focal lesions (a deliberately simplified proxy for stroke) degrade associative pattern recall in a recurrent leaky integrate-and-fire (LIF) network, and whether spike-timing-dependent plasticity (STDP) supports recovery over time.

- **Scope and requirements:** `docs/PRD.md` is the author's verbatim PRD and the source of truth. It is **local-only and git-ignored**: never commit, push, or link to it, and never mention it in `README.md` or other public-facing files. Do not edit it silently. If the implementation has to deviate from it, document the change in `README.md`.
- **Current status:** implementation in progress. `src/config.py`, `src/network.py` (builder, pattern encoding and recall probing), `src/lesion.py`, `src/metrics.py`, `src/plasticity.py` (bounded STDP and recovery protocol) and `src/plotting.py` (headless PNG figure generation) are implemented. `notebooks/01_experiments.ipynb` implements the single-seed pipeline in sections 1–4 (build/encode/probe, acute lesion sweep, recovery with per-epoch records and a summary table); sections 5–7 (multi-seed aggregation, figures, README findings) remain `TODO`. Baseline defaults are calibrated on seed 0; multi-seed results do not exist yet.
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
.venv/bin/jupyter nbconvert --to notebook --execute notebooks/01_experiments.ipynb --inplace --ExecutePreprocessor.timeout=1800
```

Do not add dependencies without pinning them in `requirements.txt` (runtime) or `requirements-dev.txt` (dev only), and keep the Python 3.10+ markers working. No `pandas`, `seaborn`, `scikit-learn` etc. in the MVP: NumPy, SciPy, Matplotlib, Brian 2 and Jupyter are the whole runtime stack.

## 3. Repository map

```text
├── docs/PRD.md              # LOCAL-ONLY requirements (git-ignored, never pushed)
├── README.md                # framing, how to run, verified findings, figures, limitations
├── AGENTS.md                # this file
├── requirements.txt         # pinned runtime deps with per-Python-version markers
├── requirements-dev.txt     # pytest, ruff
├── pyproject.toml           # ruff + pytest config (tool config only, not a build config)
├── Makefile                 # setup / test / lint / notebook shortcuts
├── src/
│   ├── config.py            # IMPLEMENTED: dataclasses, experiment grid, deterministic seeds
│   ├── network.py           # implemented: build LIF network, encode patterns, probe recall
│   ├── lesion.py            # implemented: deterministic neuron/synapse lesion selection + application
│   ├── plasticity.py        # implemented: bounded STDP on E->E synapses, recovery phase
│   ├── metrics.py           # implemented: firing rate, pattern overlap, weight drift, mean±std
│   └── plotting.py          # implemented: headless raster, recovery and weight figures (addition to the original module list)
├── notebooks/
│   └── 01_experiments.ipynb # single-seed pipeline (sections 1-4); multi-seed/figures TODO
├── tests/
│   ├── test_config.py       # config, condition grid and seed-derivation tests
│   ├── test_environment.py  # dependency import smoke tests
│   ├── test_experiment_pipeline.py # fast end-to-end build/encode/probe/lesion/recovery smoke (numpy runtime)
│   ├── test_lesion.py       # lesion selection, edge fractions and neuron/synapse effect tests
│   ├── test_metrics.py      # firing rate, overlap, weight drift and summary metric tests
│   ├── test_network.py      # builder, encoding/probing determinism, selective recall and runtime smoke tests
│   ├── test_plotting.py     # headless PNG output, default output paths and input validation
│   └── test_plasticity.py   # STDP bounds/off-equality, recovery determinism and per-epoch records
└── figures/                 # committed PNGs (raster_comparison, recovery_curves, weight_heatmap)
```

`results/` is created at runtime for raw per-seed outputs and is git-ignored. `src/plotting.py` and `src/plasticity.py` are intentional additions to the original illustrative tree: the specification requires both plasticity and figures.

## 4. Architecture and data flow

```text
config.py (ExperimentConfig, config_for, derive_seed)
   -> network.py     build_network -> encode_patterns -> probe_patterns
   -> lesion.py      apply_lesion (after encoding)
   -> plasticity.py  configure_stdp -> run_recovery (periodic cues, per-epoch probes)
   -> metrics.py     mean_firing_rate_hz, pattern_overlap_score, weight_drift, summarize
   -> plotting.py    plot_raster_comparison, plot_recovery_curves, plot_weight_heatmap
   -> notebooks/01_experiments.ipynb orchestrates, aggregates across seeds, writes results/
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

## 9. Implementation order (next steps)

1. `src/network.py`: build the LIF network, seed handling, pattern assemblies, background/cue drive; verify a stable baseline firing rate and clean raster.
2. `src/metrics.py` + tests; baseline encoding and probing.
3. `src/lesion.py` + tests; post-lesion probe and firing-rate drop.
4. `src/plasticity.py` + tests; STDP on/off recovery with periodic cues and weight-bound checks.
5. Wire `src/plotting.py` into `notebooks/01_experiments.ipynb` across all seeds in `SEEDS` (plus optional progressive-degradation quick run).
6. Run `make notebook`; inspect figures; write verified findings, limitations and deviations into `README.md`; embed the three figures; tick the Definition of Done.

## 10. Out of scope for the MVP (V2 backlog)

Homeostatic synaptic scaling, spatially contiguous (2D grid) lesions, multi-stage progressive degeneration, grounding in open datasets (MNE/Nibabel), and an interactive widget/Streamlit explorer. Do not start these before the MVP Definition of Done is met.
