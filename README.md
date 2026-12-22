# post-stroke-plasticity-sim

A lightweight, reproducible spiking neural network (SNN) simulation exploring how focal lesions — a deliberately simplified proxy for stroke damage — degrade associative memory recall, and whether **spike-timing-dependent plasticity (STDP)** helps the surviving network reorganize and recover.

**Stack:** Python 3.10+, [Brian 2](https://brian2.readthedocs.io/), NumPy, SciPy, Matplotlib, Jupyter.

> **Project status: in progress.** The environment, central configuration, recurrent LIF network builder and pattern encoding/recall probing (`src/network.py`), deterministic neuron/synapse lesions (`src/lesion.py`), quantitative metrics (`src/metrics.py`), bounded STDP with a post-lesion recovery protocol (`src/plasticity.py`), headless figure generation (`src/plotting.py`) and the multi-seed experiment runner/exporter (`src/experiments.py`) are implemented and tested. `notebooks/01_experiments.ipynb` runs sections 1–6 (single-seed pipeline, 5-seed × 7-condition aggregation saved under `results/`, and the three PNG figures in `figures/`). Verified README findings and embedded figures (section 7) remain pending.

---

## What this is — and what it is not

**What this is**

- A self-contained computational neuroscience learning and exploration project.
- A demonstration of Brian 2 simulation, quantitative experimental comparison across random seeds, and scientific visualization.
- A toy model for asking a clear question: *when part of a recurrent network is silenced, how much pattern recall is lost, and does Hebbian plasticity help the remaining neurons recover it?*

**What this is NOT**

- **Not a clinical model of stroke.** Lesions here are uniform random silencing of model neurons; real stroke is heterogeneous, vascular, anatomical and time-dependent.
- **Not a diagnostic tool** and not a basis for any medical claim or decision.
- **Not a biophysically realistic cortex.** The neurons are single-compartment LIF units, connectivity is sparse and random (not spatially organized), and the MVP has no homeostasis, dendritic structure, or neuromodulation.

## Why this model

Pattern recall in cortical networks depends on recurrent excitation within learned assemblies, balanced by inhibition. Damage that removes neurons or their outgoing synapses weakens those assemblies and can push the network below the threshold for reliable recall. STDP is a local, activity-dependent mechanism that strengthens co-active surviving pathways and weakens uncorrelated ones, so it is a natural first candidate for post-lesion reorganization.

This model strips that idea down to its essentials so the question can be studied reproducibly on a laptop CPU:

- **Network:** 320 excitatory + 80 inhibitory LIF neurons (80/20 ratio), sparse random recurrent connectivity, current-based synapses, Poisson background drive (250 Hz × 2.0 mV per neuron).
- **Memories:** 3 disjoint assemblies of 40 excitatory neurons, each cued by Poisson stimulation (400 Hz × 2.0 mV per assembly neuron).
- **Lesion:** after encoding, a deterministic random fraction (0%, 10%, 30%, 50%) of excitatory neurons is silenced — either the somas themselves or their outgoing synapses.
- **Plasticity:** pair-based STDP on excitatory → excitatory synapses, with hard weight bounds, toggled on or off; recovery consists of periodic cue stimulation with probes after each epoch.

## Repository structure

```text
.
├── README.md                    # This file
├── AGENTS.md                    # Conventions and build plan for contributors/agents
├── requirements.txt             # Pinned runtime dependencies (per-Python-version markers)
├── requirements-dev.txt         # pytest + ruff
├── pyproject.toml               # Ruff and pytest configuration
├── Makefile                     # setup / test / lint / notebook shortcuts
├── src/
│   ├── config.py                # Central hyperparameters, experiment grid, seed derivation
│   ├── network.py               # LIF network builder, pattern encoding, recall probing and scoring (implemented)
│   ├── lesion.py                # Deterministic neuron/synapse lesion logic (implemented)
│   ├── plasticity.py            # Bounded STDP and post-lesion recovery (implemented)
│   ├── metrics.py               # Firing rate, pattern overlap, weight drift (implemented)
│   └── plotting.py              # Headless figure generation (implemented)
├── notebooks/
│   └── 01_experiments.ipynb     # Single-seed pipeline (sections 1–4); multi-seed/figures TODO
├── tests/
│   ├── test_config.py
│   ├── test_environment.py
│   ├── test_experiment_pipeline.py # fast end-to-end build/encode/probe/lesion/recovery smoke
│   ├── test_lesion.py           # selection determinism/edges, neuron and synapse lesion effects
│   ├── test_metrics.py          # firing rate, overlap, weight drift and summary metrics
│   ├── test_network.py          # builder, encoding/probing determinism, selective recall, runtime smoke
│   ├── test_plotting.py         # headless PNG output, default paths and input validation
│   └── test_plasticity.py       # STDP bounds/off-equality, recovery per-epoch records and determinism
└── figures/                     # Generated PNGs embedded below (populated by the notebook)
```

## How to run

Requires Python 3.10 or newer. `requirements.txt` selects pinned versions appropriate for your interpreter (3.10 through 3.13+).

```bash
git clone https://github.com/nurenijamiu/post-stroke-plasticity-sim.git
cd post-stroke-plasticity-sim

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt     # runtime deps + pytest + ruff (or requirements.txt alone)
jupyter lab notebooks/01_experiments.ipynb
```

Or use the Makefile:

```bash
make setup          # create .venv and install pinned dependencies
make notebook       # execute notebooks/01_experiments.ipynb headlessly and save outputs
make check          # ruff lint + format check + pytest
```

Run `jupyter lab notebooks/01_experiments.ipynb` and execute all cells to reproduce the single-seed experiment; once the multi-seed and figure sections are implemented it will also regenerate the figures in `figures/`.

**Verified environment:** the scaffold was installed, linted, tested (`make check`) and the notebook executed (`make notebook`) on Python 3.15.2 / macOS with brian2 2.11.0, numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2. Pins for Python 3.10–3.13 are resolved via the markers in `requirements.txt` but have not yet been run end-to-end on those interpreters. The first Brian 2 run compiles generated Cython code (roughly a minute on a laptop); later runs reuse the cache.

## Experiments

Seven core conditions, each repeated across 5 seeds (`SEEDS = (0, 1, 2, 3, 4)`):

| Condition | Lesion (% of excitatory neurons) | STDP |
|---|---|---|
| Control | 0% | Off |
| Acute lesion | 10%, 30%, 50% | Off |
| Lesion + plasticity | 10%, 30%, 50% | On |

An optional progressive-degradation run (stacked lesions) is planned as a quick extension in the notebook.

**Metrics**

- **Mean population firing rate (Hz):** baseline, immediately post-lesion, and post-recovery.
- **Pattern-recall overlap:** cosine similarity between the evoked firing-rate response and the baseline target assembly, averaged over stored patterns.
- **Synaptic weight drift:** change in the excitatory → excitatory weight matrix over recovery (dense snapshots via `excitatory_weight_matrix` before/after the lesion and after recovery; see `src/lesion.py`).

Exact operational definitions are fixed in [`AGENTS.md`](AGENTS.md) and documented in `src/metrics.py`.

## Figures

The notebook generates three figures into `figures/` (placeholders below will be replaced by embedded images once the experiments exist):

1. **Spike raster comparison** — Baseline → Post-lesion → Post-STDP recovery for one representative seed.
2. **Recovery curves** — recall overlap vs. lesion severity (10%, 30%, 50%) with STDP on vs. off, mean ± std across seeds.
3. **Synaptic weight heatmap** — excitatory → excitatory weight matrices before and after recovery, showing where plasticity strengthens surviving pathways.

<!-- Embed once generated by `make notebook`:
![Spike raster comparison](figures/raster_comparison.png)
![Recovery curves](figures/recovery_curves.png)
![Synaptic weight heatmap](figures/weight_heatmap.png)
-->

## Key observations

**Pending multi-seed findings.** The notebook now contains executed single-seed summary tables (seed 0 only). Verified findings will be written here only after the multi-seed grid runs, and will report observed effects (including null or unexpected ones) as mean ± std across seeds. No multi-seed results are claimed yet.

## Model limitations

- **Toy lesion model:** uniform random silencing of excitatory neurons or their outgoing synapses, applied once after encoding. Real focal strokes are spatially contiguous and affect multiple cell types and projections.
- **Simplified neurons and synapses:** current-based delta synapses on single-compartment LIF neurons; no conductance-based dynamics, adaptation, or delays beyond a fixed synaptic delay.
- **No homeostasis (in the MVP):** STDP with hard bounds alone can drift toward saturation or silence; homeostatic synaptic scaling is a V2 priority.
- **No spatial topology:** random connectivity means lesions are scattered rather than anatomically local.
- **Small scale and short timescales:** a few hundred neurons and seconds of simulated time per run; no claim of scaling to cortical circuits.
- **Synthetic memories:** patterns are experimenter-defined disjoint assemblies, not memories learned from realistic input.
- **No clinical or biological validation:** findings are statements about this model only.

## Future work (V2)

- Homeostatic plasticity (synaptic scaling) alongside STDP for stable recovery without runaway activity.
- Spatial/topological connectivity (2D grid) so lesions are contiguous.
- Multi-stage progressive degeneration over longer time windows.
- Grounding qualitative findings against open neuroimaging/EEG datasets.
- An interactive explorer (`ipywidgets` or Streamlit) for lesion %, STDP rate, and simulation duration.

## Author and license

**Author:** Nureni Jamiu Olawale

Licensed under the [MIT License](LICENSE).

- Repository: [github.com/nurenijamiu/post-stroke-plasticity-sim](https://github.com/nurenijamiu/post-stroke-plasticity-sim)
