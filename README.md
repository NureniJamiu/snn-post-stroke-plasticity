# post-stroke-plasticity-sim

A lightweight, reproducible spiking neural network (SNN) simulation exploring how focal lesions — a deliberately simplified proxy for stroke damage — degrade associative memory recall, and whether **spike-timing-dependent plasticity (STDP)** helps the surviving network reorganize and recover.

**Stack:** Python 3.10+, [Brian 2](https://brian2.readthedocs.io/), NumPy, SciPy, Matplotlib, Jupyter.

---

## What this is — and what it is not

**What this is**

- A self-contained computational neuroscience learning and exploration project.
- A demonstration of Brian 2 simulation, quantitative experimental comparison across random seeds, and reproducible scientific visualization.
- A toy model for asking a clear question: *when part of a recurrent network is silenced, how much pattern recall is lost, and does Hebbian plasticity help the remaining neurons recover it?*

**What this is NOT**

- **Not a clinical model of stroke.** Lesions here are uniform random silencing of model neurons; real stroke is heterogeneous, vascular, anatomical, and time-dependent.
- **Not a diagnostic tool** and not a basis for any medical claim or decision.
- **Not a biophysically realistic cortex.** The neurons are single-compartment LIF units, connectivity is sparse and random (not spatially organized), and the MVP has no homeostasis, dendritic structure, or neuromodulation.

## Why this model

Pattern recall in cortical networks depends on recurrent excitation within learned assemblies, balanced by inhibition. Damage that removes neurons or their outgoing synapses weakens those assemblies and can push the network below the threshold for reliable recall. STDP is a local, activity-dependent mechanism that strengthens co-active surviving pathways and weakens uncorrelated ones, so it is a natural first candidate for post-lesion reorganization.

This model strips that idea down to its essentials so the question can be studied reproducibly on a laptop CPU:

- **Network:** 320 excitatory + 80 inhibitory LIF neurons (80/20 ratio), sparse random recurrent connectivity (`p = 0.10`, no self-connections), current-based delta synapses, Poisson background drive (`250 Hz × 2.0 mV` per neuron).
- **Memories:** 3 disjoint assemblies of 40 excitatory neurons, each cued by Poisson stimulation (`400 Hz × 2.0 mV` per assembly neuron).
- **Lesion:** applied after encoding as a deterministic uniform random subset (`0%`, `10%`, `30%`, `50%`) of excitatory neurons — silencing either the somas themselves (`"neuron"`, default in the core grid) or their outgoing synapses (`"synapse"`).
- **Plasticity:** pair-based STDP on excitatory → excitatory synapses only, with hard weight bounds `[0.05, 2.0] mV`, toggled on or off; recovery consists of 10 epochs (1 s each) of periodic cue stimulation with recall probes after every epoch.

## Repository structure

```text
.
├── README.md                    # Framing, how to run, figures, verified findings, design notes, limitations
├── AGENTS.md                    # Conventions, module contracts, and workflow guidance
├── requirements.txt             # Pinned runtime dependencies (per-Python-version markers)
├── requirements-dev.txt         # Runtime dependencies plus pytest and ruff
├── pyproject.toml               # Ruff and pytest configuration
├── Makefile                     # setup / test / lint / format / notebook / check / clean shortcuts
├── src/
│   ├── config.py                # Central hyperparameters, experiment grid, deterministic seed derivation
│   ├── network.py               # LIF network builder, pattern encoding, recall probing, and scoring
│   ├── lesion.py                # Deterministic neuron/synapse lesion selection and application
│   ├── plasticity.py            # Bounded E→E STDP toggle and post-lesion recovery protocol
│   ├── metrics.py               # Firing rate, pattern overlap, weight drift, and across-seed summary
│   ├── plotting.py              # Headless PNG figure generation (raster, recovery curves, weight heatmap)
│   ├── experiments.py           # Multi-seed grid runner, aggregation, and CSV/JSON/NPZ export
│   └── progressive.py           # Optional stacked-lesion quick run, aggregation, and CSV/JSON export
├── notebooks/
│   └── 01_experiments.ipynb     # End-to-end single-seed, 5-seed grid, figures, and progressive quick run
├── tests/
│   ├── test_config.py           # Config validation, condition grid, and seed-derivation tests
│   ├── test_environment.py      # Dependency import smoke tests
│   ├── test_experiment_pipeline.py # Fast end-to-end build/encode/probe/lesion/recovery smoke test
│   ├── test_experiments.py      # Multi-seed grid runner, aggregation, export, and determinism tests
│   ├── test_lesion.py           # Selection determinism/edges, neuron and synapse lesion effect tests
│   ├── test_metrics.py          # Firing rate, overlap, weight drift, and summary metric tests
│   ├── test_network.py          # Builder, encoding/probing determinism, selective recall, runtime smoke
│   ├── test_plasticity.py       # STDP bounds/off-equality, recovery per-epoch records, determinism
│   ├── test_plotting.py         # Headless PNG output, default paths, and input validation
│   └── test_progressive.py      # Stacked-lesion quick run, aggregation, export, and determinism tests
└── figures/                     # Committed PNG figures embedded below
```

`results/` is created at runtime when executing the notebook (per-seed CSV, aggregated CSV, full JSON, compressed recovery trajectories NPZ, and optional progressive quick-run CSV/JSON) and is git-ignored.

## How to run

Requires Python 3.10 or newer. `requirements.txt` selects pinned package versions per interpreter via environment markers (`3.10` through `3.13+`).

```bash
git clone https://github.com/NureniJamiu/snn-post-stroke-plasticity.git
cd snn-post-stroke-plasticity

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt     # runtime deps + pytest + ruff (or requirements.txt alone)
```

Or use the Makefile shortcuts:

```bash
make setup          # create .venv and install pinned runtime + dev dependencies
make check          # run ruff lint, ruff format --check, and pytest
make notebook       # execute notebooks/01_experiments.ipynb headlessly and save outputs in place
```

To explore interactively, open the notebook with:

```bash
.venv/bin/jupyter lab notebooks/01_experiments.ipynb
```

**Reproducing outputs and runtime notes**

- Executing `make notebook` (or running all cells top-to-bottom in JupyterLab) runs the single-seed diagnostic pipeline (`seed 0`), executes the full 5-seed × 7-condition grid (35 runs, reusing `seed 0` from the earlier section), writes raw and aggregated tables under `results/` (`per_seed_metrics.csv`, `aggregated_metrics.csv`, `experiment_results.json`, `recovery_trajectories.npz`), regenerates all three PNGs in `figures/`, and runs the optional progressive-degradation quick run (3 seeds × 2 STDP modes × 5 cumulative lesion steps, writing `progressive_steps.csv`, `progressive_aggregated.csv`, and `progressive_results.json` under `results/`).
- **Runtime:** each single-condition run takes roughly 70–85 seconds on a standard CPU; the full end-to-end notebook takes roughly 50–65 minutes including the optional progressive quick run (`make notebook` sets `--ExecutePreprocessor.timeout=5400`). The progressive quick run alone took `181.0 s` (`3.0 min`) on the verified macOS environment. The first Brian 2 run also compiles generated Cython code (roughly a minute); later runs reuse the compiled cache. When no C compiler is available, Brian 2 falls back to its pure-NumPy runtime automatically (slower, numerically equivalent).
- **Fast verification:** `make check` runs linting, formatting checks, and the full unit/smoke test suite (using fast small-network / `numpy`-runtime tests) in a few minutes without running the 35-run grid.

**Verified environment**

- Full end-to-end notebook execution (`make notebook`), figure regeneration, and `make check` were verified on **Python 3.12 / Linux** with `brian2 2.10.1`, `numpy 2.5.5`, `scipy 1.18.1`, `matplotlib 3.11.2`.
- Clean-clone reproduction from `92a70d9` (`make setup`, `make check`, `make notebook`, and fixed-seed determinism checks) passed on **Python 3.12.16 / Linux x86_64** (`Intel Xeon @ 2.00GHz`, 4 vCPUs, `cython 3.1.3`, `pytest 9.2.0`, `ruff 0.17.8`): `make setup` in `1m 33s`, `make check` (`103 passed`) in `5m 30s`, `make notebook` in `~54m` with 0 errors and bit-for-bit identical regenerated PNGs in `figures/`.
- Initial installation, lint/test checks, and single-seed scaffold execution were also verified on **Python 3.15.2 / macOS** with `brian2 2.11.0`, `numpy 2.5.5`, `scipy 1.18.1`, `matplotlib 3.11.2`.
- The optional progressive-degradation quick run was executed as part of the full notebook on **Python 3.15.2 / macOS** (`brian2 2.11.0`, `numpy 2.5.5`, `scipy 1.18.1`, `matplotlib 3.11.2`): 3 seeds × 2 STDP modes × 5 cumulative steps completed in `181.0 s` (`3.0 min`), core 5-seed grid metrics matched the committed run, and regenerated core figures were pixel-identical to the committed PNGs.
- Pins for Python 3.10–3.11 are specified via environment markers in `requirements.txt` and have not yet been verified end-to-end on those interpreters.

## Experiments

Seven core conditions, each repeated across 5 independent random seeds (`SEEDS = (0, 1, 2, 3, 4)`), using neuron-silencing lesions (`lesion_target = "neuron"`):

| Condition | Lesion (% of excitatory neurons) | STDP |
|---|---:|---|
| `control` | 0% | Off |
| `acute_lesion_10`, `acute_lesion_30`, `acute_lesion_50` | 10%, 30%, 50% | Off |
| `lesion_stdp_10`, `lesion_stdp_30`, `lesion_stdp_50` | 10%, 30%, 50% | On |

Synapse-target lesions (`lesion_target = "synapse"`, zeroing outgoing E→E and E→I synapses of the exact same seed-derived neuron subset) are also implemented and unit-tested in `src/lesion.py`.

**Metrics**

- **Mean population firing rate (Hz):** `mean(spike_counts) / (probe_window_ms / 1000)` over all 320 excitatory neurons, averaged across the 3 pattern probes at baseline, immediately post-lesion, and post-recovery.
- **Pattern-recall overlap:** cosine similarity in `[0, 1]` between each pattern's 300 ms evoked firing-rate vector and its binary target assembly vector over all 320 excitatory neurons (`0.0` if either vector is all zeros). Each run averages overlap across the 3 stored patterns; per-pattern values are also exported in `results/`.
- **Synaptic weight drift:** `after - before` over the full dense `320 × 320` E→E weight matrix (`102,400` entries, of which ~10% ≈ 10,200 are existing synapses), reporting `mean_delta` (signed), `mean_abs_delta`, `max_abs_delta`, and `fraction_changed` (share of dense matrix entries with non-zero change) for both baseline → post-lesion (acute) and post-lesion → post-recovery (recovery).
- **Across-seed aggregation:** mean ± sample standard deviation (`ddof=1`), `n = 5` seeds.

Exact operational definitions are fixed in [`AGENTS.md`](AGENTS.md) and implemented in `src/metrics.py`.

**Optional progressive-degradation quick run**

Section 8 of the notebook runs an optional stacked-lesion quick protocol after the core grid, reusing `src/progressive.py` along with the existing network, lesion, plasticity, and metrics functions. It does not modify the core grid's records or exported results and does not replace any of the three required figures:

- **Seeds:** `PROGRESSIVE_SEEDS = (0, 1, 2)` (`n = 3`, a documented subset of `SEEDS`).
- **Conditions:** STDP off and STDP on (`PROGRESSIVE_STDP_MODES = (False, True)`).
- **Protocol:** each seed/mode starts from a fresh build and encoding with no lesion. Cumulative excitatory-neuron lesions at `10%`, `20%`, `30%`, `40%`, and `50%` use a nested deterministic subset (`select_progressive_lesioned_neurons`, seeded from `derive_seed(seed, "progressive_lesion")`). After each cumulative step, one 1 s recovery epoch of periodic cues runs (`run_recovery` with advancing `epoch_offset`) followed by a full recall probe.
- **Recorded metrics:** per step, mean firing rate, per-pattern and mean recall overlap, and E→E weight drift both step-to-step and cumulative from the post-encoding baseline, aggregated as mean ± sample std across seeds.
- **No new figure:** results are reported as a compact table in the notebook/README and exported to `results/progressive_steps.csv`, `results/progressive_aggregated.csv`, and `results/progressive_results.json`.

## Figures

All three figures below were generated directly by `notebooks/01_experiments.ipynb` via `src/plotting.py` from the executed 5-seed experiment run. For single-seed visualizations (Figures 1 and 3), `seed 0` (`SEEDS[0]`) was selected upfront as the default first seed (not cherry-picked after inspecting all seeds), and `lesion_stdp_30` (30% excitatory lesion with STDP enabled) was chosen as the intermediate severity where silenced rows, recall loss, and surviving-pathway weight changes are all clearly visible.

### 1. Spike raster comparison

![Spike raster comparison](figures/raster_comparison.png)

*Figure 1 — Excitatory spike rasters across Baseline, Post-lesion, and Post-STDP recovery for representative `seed 0` (`lesion_stdp_30`, 96/320 excitatory neurons silenced), showing the Pattern 0 probe window aligned to cue onset (`[0, 300] ms`, cue offset dashed at `100 ms`). Orange ticks and shaded rows mark the lesioned neurons, which are active at baseline and completely silent after the lesion.*

### 2. Recovery curves across lesion severities

![Recovery curves](figures/recovery_curves.png)

*Figure 2 — Post-recovery mean pattern-recall overlap vs. lesion severity (`10%`, `30%`, `50%` excitatory neurons silenced) with STDP off (blue solid) vs. STDP on (orange dashed), shown as mean ± sample std across `n = 5` seeds (`SEEDS = (0, 1, 2, 3, 4)`). The dotted reference line marks the unlesioned `0%` control (`0.598 ± 0.005`). Across all severities, STDP-on and STDP-off curves overlap closely within one standard deviation.*

### 3. Synaptic weight heatmap

![Synaptic weight heatmap](figures/weight_heatmap.png)

*Figure 3 — Dense excitatory → excitatory (`320 × 320`) synaptic weight matrices immediately before recovery, after 10 recovery epochs, and their difference (`Δw = After − Before`, clipped at ±95th percentile of changed synapses) for representative `seed 0` (`lesion_stdp_30`). Neurons are grouped into surviving (`0–223`) and lesioned (`224–319`) blocks separated by dashed lines. All `4,903 / 10,237` changed synapses lie strictly inside the surviving-to-surviving block; connections touching lesioned neurons have `Δw = 0`.*

## Key observations

All numbers below come directly from the committed 5-seed × 7-condition execution of `notebooks/01_experiments.ipynb` (`n = 5` seeds, `SEEDS = (0, 1, 2, 3, 4)`, mean ± sample std, `ddof=1`), matching the tables exported to `results/aggregated_metrics.csv`.

| Condition | Lesion | STDP | Base Hz | Base recall | Lesion Hz | Lesion recall | Recovery Hz | Recovery recall | Recovery mean Δw (mV) | Recovery max \|Δw\| (mV) | Matrix changed |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `control` | 0% | off | 9.91 ± 0.42 | 0.596 ± 0.008 | 9.89 ± 0.32 | 0.602 ± 0.005 | 9.89 ± 0.38 | 0.598 ± 0.005 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00 ± 0.00% |
| `acute_lesion_10` | 10% | off | 9.91 ± 0.42 | 0.596 ± 0.008 | 8.33 ± 0.26 | 0.586 ± 0.012 | 8.23 ± 0.26 | 0.586 ± 0.010 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00 ± 0.00% |
| `acute_lesion_30` | 30% | off | 9.91 ± 0.42 | 0.596 ± 0.008 | 5.81 ± 0.10 | 0.556 ± 0.018 | 5.79 ± 0.13 | 0.553 ± 0.018 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00 ± 0.00% |
| `acute_lesion_50` | 50% | off | 9.91 ± 0.42 | 0.596 ± 0.008 | 3.59 ± 0.16 | 0.436 ± 0.041 | 3.56 ± 0.15 | 0.435 ± 0.041 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00 ± 0.00% |
| `lesion_stdp_10` | 10% | on | 9.91 ± 0.42 | 0.596 ± 0.008 | 8.33 ± 0.26 | 0.586 ± 0.012 | 7.99 ± 0.19 | 0.592 ± 0.013 | −0.00127 ± 0.00004 | 0.19420 ± 0.01358 | 8.08 ± 0.08% |
| `lesion_stdp_30` | 30% | on | 9.91 ± 0.42 | 0.596 ± 0.008 | 5.81 ± 0.10 | 0.556 ± 0.018 | 5.68 ± 0.13 | 0.557 ± 0.017 | −0.00061 ± 0.00003 | 0.18146 ± 0.00904 | 4.88 ± 0.08% |
| `lesion_stdp_50` | 50% | on | 9.91 ± 0.42 | 0.596 ± 0.008 | 3.59 ± 0.16 | 0.436 ± 0.041 | 3.55 ± 0.17 | 0.434 ± 0.041 | −0.00022 ± 0.00001 | 0.17266 ± 0.01581 | 2.50 ± 0.07% |

- **Stable, selective baseline:** Before lesioning, all seeds fire at `9.91 ± 0.42 Hz` with mean recall overlap `0.596 ± 0.008` (per-pattern: `p0 = 0.584 ± 0.008`, `p1 = 0.590 ± 0.018`, `p2 = 0.615 ± 0.014`). On `seed 0`, cued assemblies fire at `19.58–20.08 Hz` vs. `8.81–9.31 Hz` outside the cued assembly. The unlesioned `control` condition stays stable through both post-lesion (`9.89 ± 0.32 Hz`, `0.602 ± 0.005`) and post-recovery (`9.89 ± 0.38 Hz`, `0.598 ± 0.005`).
- **Steeper-than-linear firing-rate drop with lesion severity:** Immediately post-lesion, silencing 10%, 30%, and 50% of excitatory neurons lowers mean excitatory firing rate from `9.91 ± 0.42 Hz` to `8.33 ± 0.26 Hz` (−15.9%), `5.81 ± 0.10 Hz` (−41.4%), and `3.59 ± 0.16 Hz` (−63.8%). Firing drops faster than the silenced fraction because removing excitatory somas also eliminates their recurrent excitatory drive onto surviving cells while inhibitory neurons remain active.
- **Recall degrades monotonically with severity and becomes more variable at 50%:** Post-lesion mean recall overlap drops from `0.602 ± 0.005` (0%) to `0.586 ± 0.012` (10%), `0.556 ± 0.018` (30%), and `0.436 ± 0.041` (50%). Cross-seed spread increases sharply at 50% (`± 0.041`, with per-pattern spreads up to `0.449 ± 0.081` on `p0`) because uniform random silencing hits different fractions of each 40-neuron assembly across seeds.
- **Minimal / null STDP benefit on recall overlap under the MVP protocol:** After 10 recovery epochs (10 s of periodic cues), STDP-on recall remains within one sample standard deviation of the time-matched STDP-off control at every severity: `+0.006` at 10% (`0.592 ± 0.013` vs. `0.586 ± 0.010`), `+0.004` at 30% (`0.557 ± 0.017` vs. `0.553 ± 0.018`), and `−0.001` at 50% (`0.434 ± 0.041` vs. `0.435 ± 0.041`). Three properties of this MVP explain the weak effect: (1) overlap is computed against the original full assembly including permanently silenced cells, which imposes an upper bound on achievable cosine similarity; (2) baseline encoding runs with fixed uniform E→E weights (`0.5 mV`, STDP off), so external cue drive (`400 Hz × 2.0 mV`) dominates probe responses relative to sparse recurrent weights; and (3) the asymmetric STDP rule (`a_minus_mV = 0.012 > a_plus_mV = 0.010`) produces net depression over the short 10 s window rather than strong recurrent assembly strengthening.
- **Bounded, localized synaptic reorganization with slight net depression:** Every STDP-off run exhibits bit-for-bit zero weight change (`0.00000 ± 0.00000 mV`, `0.00 ± 0.00%` changed), and acute baseline → post-lesion E→E matrix drift is `0.00000 ± 0.00000 mV` across all 7 neuron-lesion conditions. With STDP on, weight updates occur solely on surviving-to-surviving E→E connections, modifying `8.08 ± 0.08%`, `4.88 ± 0.08%`, and `2.50 ± 0.07%` of all `320 × 320` matrix entries at 10%, 30%, and 50% lesion — closely matching `(1 − f)^2 × 10%` (nearly every surviving-to-surviving synapse). Net drift is slightly negative (`mean Δw = −0.00127 ± 0.00004`, `−0.00061 ± 0.00003`, `−0.00022 ± 0.00001 mV`; `mean |Δw| = 0.00270 ± 0.00005`, `0.00145 ± 0.00004`, `0.00065 ± 0.00003 mV`), with individual shifts up to `max |Δw| ≈ 0.17–0.19 mV`, keeping every weight well inside `[0.05, 2.0] mV` and slightly reducing post-recovery firing rate compared to STDP off (`7.99 ± 0.19` vs. `8.23 ± 0.26 Hz` at 10%; `5.68 ± 0.13` vs. `5.79 ± 0.13 Hz` at 30%; `3.55 ± 0.17` vs. `3.56 ± 0.15 Hz` at 50%).

### Optional progressive-degradation quick run (`n = 3` seeds)

The optional stacked-lesion quick run in notebook section 8 was also executed in the same committed notebook run (`PROGRESSIVE_SEEDS = (0, 1, 2)`, `n = 3` seeds, STDP off and on, cumulative 10% steps from 10% to 50%, one 1 s recovery epoch per step). Its post-encoding baseline on this seed subset is `10.04 ± 0.49 Hz` firing rate and `0.592 ± 0.005` mean recall overlap (identical for STDP off and on). Results below are mean ± sample std across the three seeds, matching `results/progressive_aggregated.csv`; drift is cumulative relative to the post-encoding baseline matrix, while per-step drift and per-pattern recall are in `results/progressive_steps.csv`.

| Cumulative lesion | STDP | Recall overlap | Firing rate (Hz) | Mean Δw (mV) | Mean \|Δw\| (mV) | Max \|Δw\| (mV) | Matrix changed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10% | off | 0.578 ± 0.005 | 8.31 ± 0.26 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00 ± 0.00% |
| 20% | off | 0.561 ± 0.020 | 6.91 ± 0.30 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00 ± 0.00% |
| 30% | off | 0.519 ± 0.029 | 5.69 ± 0.13 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00 ± 0.00% |
| 40% | off | 0.494 ± 0.031 | 4.59 ± 0.12 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00 ± 0.00% |
| 50% | off | 0.459 ± 0.054 | 3.73 ± 0.11 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00 ± 0.00% |
| 10% | on | 0.578 ± 0.005 | 8.34 ± 0.31 | −0.00014 ± 0.00002 | 0.00077 ± 0.00001 | 0.06769 ± 0.00619 | 8.10 ± 0.09% |
| 20% | on | 0.559 ± 0.017 | 6.97 ± 0.25 | −0.00023 ± 0.00003 | 0.00102 ± 0.00003 | 0.09188 ± 0.00700 | 8.12 ± 0.10% |
| 30% | on | 0.520 ± 0.030 | 5.68 ± 0.15 | −0.00029 ± 0.00002 | 0.00116 ± 0.00003 | 0.09619 ± 0.00673 | 8.12 ± 0.10% |
| 40% | on | 0.491 ± 0.037 | 4.60 ± 0.15 | −0.00032 ± 0.00002 | 0.00123 ± 0.00003 | 0.10793 ± 0.01265 | 8.12 ± 0.10% |
| 50% | on | 0.463 ± 0.056 | 3.68 ± 0.12 | −0.00035 ± 0.00003 | 0.00129 ± 0.00004 | 0.12948 ± 0.01271 | 8.12 ± 0.10% |

- **Stacked lesions worsen recall and firing progressively and roughly monotonically:** Across cumulative 10% → 50% neuron silencing, mean recall declines from `0.578 ± 0.005` to `0.459 ± 0.054` (STDP off) and from `0.578 ± 0.005` to `0.463 ± 0.056` (STDP on), while mean firing rate falls from `8.31 ± 0.26` to `3.73 ± 0.11 Hz` (STDP off) and `8.34 ± 0.31` to `3.68 ± 0.12 Hz` (STDP on).
- **STDP on vs. off again shows no meaningful recall benefit in this short protocol:** Differences between STDP-on and STDP-off mean recall stay within `±0.004` at every cumulative step (`+0.001`, `−0.003`, `+0.001`, `−0.003`, `+0.003`), well within one sample std. STDP-off weight drift remains bit-for-bit zero at every step (`0.00000 ± 0.00000 mV`, `0.00 ± 0.00%` changed). With STDP on, cumulative reorganization is again localized and bounded: `mean Δw` drifts slightly negative from `−0.00014 ± 0.00002` to `−0.00035 ± 0.00003 mV`, `mean |Δw|` grows from `0.00077 ± 0.00001` to `0.00129 ± 0.00004 mV`, `max |Δw|` reaches `0.12948 ± 0.01271 mV`, and about `8.10–8.12%` of the dense E→E matrix changes — all well inside `[0.05, 2.0] mV`.
- **Scope caveat:** This is an optional 3-seed quick run with one 1 s recovery epoch per cumulative step, not a full multi-session degeneration model; no additional figure was generated and the three required figures are unchanged.

## Design notes

### Final calibrated hyperparameters (`src/config.py`)

| Group | Parameter | Final value |
|---|---|---|
| **Network** | `n_excitatory`, `n_inhibitory` | `320`, `80` (80/20 ratio) |
| | `tau_mem_ms`, `refractory_ms` | `20.0 ms`, `5.0 ms` |
| | `v_rest_mV`, `v_reset_mV`, `v_threshold_mV` | `−65.0 mV`, `−70.0 mV`, `−50.0 mV` |
| | `w_exc_mV`, `w_inh_mV` | `+0.5 mV`, `−2.0 mV` |
| | `p_exc_exc`, `p_exc_inh`, `p_inh_exc`, `p_inh_inh` | `0.10` (all four, no self-connections) |
| **Drive & patterns** | `background_rate_hz`, `background_weight_mV` | `250.0 Hz`, `2.0 mV` |
| | `n_patterns`, `assembly_size` | `3`, `40` (disjoint excitatory assemblies) |
| | `cue_rate_hz`, `cue_weight_mV` | `400.0 Hz`, `2.0 mV` |
| **STDP (E→E only)** | `tau_pre_ms`, `tau_post_ms` | `20.0 ms`, `20.0 ms` |
| | `a_plus_mV`, `a_minus_mV` | `0.01 mV`, `0.012 mV` |
| | `w_min_mV`, `w_max_mV` | `0.05 mV`, `2.0 mV` |
| **Protocol** | `dt_ms` | `0.1 ms` |
| | `encoding_duration_ms`, `cue_duration_ms`, `cue_period_ms` | `2000.0 ms`, `100.0 ms`, `500.0 ms` |
| | `probe_window_ms`, `probe_settle_ms` | `300.0 ms`, `300.0 ms` |
| | `recovery_epochs`, `recovery_epoch_ms` | `10`, `1000.0 ms` |

### Calibration and implementation decisions

- **Drive calibration:** An initial weak background drive left the unstimulated LIF network silent. Tuning `background_rate_hz = 250.0` at `background_weight_mV = 2.0` gives ~10 mV mean depolarization above rest and steady baseline activity near `10 Hz` without saturation. Raising cue drive to `400.0 Hz × 2.0 mV` produces selective baseline recall (`~0.596` overlap; cued assemblies near `20 Hz` vs. `~9 Hz` outside).
- **Fixed weights during encoding and probes:** `synapses_ee.stdp_gain` is `0` during baseline encoding and paused during every recall probe, isolating plastic weight change strictly to the recovery epochs.
- **Instantaneous delta synapses:** Recurrent synapses apply instantaneous voltage jumps (`v_post += w`) with no explicit conduction delay in the MVP.
- **Modular structure:** `src/plasticity.py`, `src/plotting.py`, and `src/experiments.py` were separated into dedicated library modules (beyond the initial network/lesion/metrics core) so recovery logic, headless figure generation, and multi-seed aggregation/export are independently unit-tested outside the notebook.
- **Weight-heatmap difference panel:** `plot_weight_heatmap` renders a third diverging `Δw = After − Before` panel (clipped at ±95th percentile of changed synapses) with surviving and lesioned neurons grouped into contiguous blocks so sparse, small-amplitude shifts remain visually clear.
- **Headless notebook timeout:** `make notebook` sets `--ExecutePreprocessor.timeout=5400` so the full 35-run multi-seed cell and optional progressive quick run finish reliably on slower CPUs.
- **Optional progressive quick run:** `src/config.py` fixes a small documented subset (`PROGRESSIVE_SEEDS = (0, 1, 2)`, `PROGRESSIVE_LESION_FRACTIONS = (0.10, 0.20, 0.30, 0.40, 0.50)`, `PROGRESSIVE_EPOCHS_PER_STEP = 1`, both STDP modes). `src/lesion.py` derives one seeded permutation (`derive_seed(seed, "progressive_lesion")`) so cumulative fractions are strictly nested, and `src/progressive.py` reuses `apply_progressive_lesion`, `run_recovery` (advancing `epoch_offset` across steps), `probe_patterns`, and existing metrics; it writes `results/progressive_steps.csv`, `results/progressive_aggregated.csv`, and `results/progressive_results.json` and leaves the core grid and required figures untouched.

## Model limitations

- **Toy lesion model:** uniform random silencing of excitatory neurons (or their outgoing synapses), applied once after encoding. Real focal strokes are spatially contiguous and affect multiple cell types, glia, and vascular territories.
- **Simplified neurons and synapses:** current-based delta synapses on single-compartment LIF neurons; no conductance-based dynamics, spike-frequency adaptation, or synaptic transmission delays.
- **Fixed-weight encoding and target-vector scoring:** patterns are experimenter-defined disjoint assemblies cued with fixed initial weights rather than learned as Hebbian recurrent attractors before lesioning, and cosine overlap is scored against the original full assembly including silenced cells (which caps post-lesion overlap).
- **No homeostasis (in the MVP):** pair-based STDP with hard bounds alone tends toward slight net depression here (or saturation under potentiation-biased parameters); homeostatic synaptic scaling is deferred to V2.
- **No spatial topology:** random connectivity means lesions are scattered across the population rather than anatomically local.
- **Small scale and short timescales:** 400 neurons and seconds of simulated time per run; no claim of scaling to cortical circuits or long-term plasticity timescales.
- **No clinical or biological validation:** findings are statements about this toy simulation only.

## Future work (V2)

- Homeostatic plasticity (synaptic scaling) alongside STDP for stable recovery without runaway drift or net depression.
- Plastic encoding phase (Hebbian attractor formation before lesioning) and surviving-subassembly recall metrics.
- Spatial/topological connectivity (2D grid) so lesions are contiguous.
- Multi-stage progressive degeneration over longer time windows.
- Grounding qualitative findings against open neuroimaging/EEG datasets.
- An interactive explorer (`ipywidgets` or Streamlit) for lesion %, STDP rate, and simulation duration.

## Author and license

**Author:** Nureni Jamiu Olawale

Licensed under the [MIT License](LICENSE).

- Repository: [github.com/NureniJamiu/snn-post-stroke-plasticity](https://github.com/NureniJamiu/snn-post-stroke-plasticity)
