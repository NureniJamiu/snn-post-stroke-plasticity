"""Focal lesion logic: deterministic silencing of excitatory neurons or synapses.

Lesions are applied *after* the encoding phase. Selection is a uniformly random
subset of excitatory neurons seeded only from
``derive_seed(config.seed, "lesion", config.lesion.fraction)`` so the neuron
and synapse targets at a given seed and fraction hit exactly the same cells.

For the optional progressive-degradation quick run,
:func:`select_progressive_lesioned_neurons` draws one seeded permutation of
excitatory neurons (``derive_seed(config.seed, "progressive_lesion")``) and
returns its first ``round(fraction * n_excitatory)`` entries, so successive
cumulative fractions are strictly nested subsets that add newly silenced cells
at every step.

Weight snapshot contract
------------------------
``select_lesioned_neurons`` never mutates the network, and ``apply_lesion``
changes weights only for the ``"synapse"`` target. To measure the acute
lesion effect with :func:`src.metrics.weight_drift`, snapshot the dense
excitatory-to-excitatory matrix before and after applying the lesion::

    weights_before = excitatory_weight_matrix(network)
    selected = apply_lesion(network, config)
    weights_after = excitatory_weight_matrix(network)
    drift = weight_drift(weights_before, weights_after)

``EncodingSnapshot.weights_ee_mV`` returned by
:func:`src.network.encode_patterns` is an equivalent baseline snapshot. After
recovery, take another snapshot and compare it with ``weights_after`` to
isolate plasticity-driven drift from the acute lesion. For a ``"neuron"``
lesion the E->E matrix is unchanged (the synapses remain but the presynaptic
somas never spike); for a ``"synapse"`` lesion the rows belonging to selected
presynaptic neurons are zeroed in the E->E matrix, and their outgoing E->I
synapses are zeroed as well.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from brian2 import Synapses, mV

from src.config import ExperimentConfig, derive_seed

if TYPE_CHECKING:
    from src.network import NetworkBundle


def select_lesioned_neurons(config: ExperimentConfig) -> np.ndarray:
    """Return sorted indices of the excitatory neurons hit by the lesion.

    The selection is a deterministic, uniformly random subset of
    ``range(config.network.n_excitatory)`` of size
    ``round(config.lesion.fraction * config.network.n_excitatory)``. It is
    seeded only from ``derive_seed(config.seed, "lesion", config.lesion.fraction)``
    so that neuron-target and synapse-target lesions at the same seed and
    fraction hit exactly the same cells.

    A fraction of 0.0 returns an empty integer array and a fraction of 1.0
    returns every excitatory index.
    """
    n_excitatory = config.network.n_excitatory
    n_lesioned = int(round(config.lesion.fraction * n_excitatory))
    if n_lesioned <= 0:
        return np.empty(0, dtype=int)
    if n_lesioned >= n_excitatory:
        return np.arange(n_excitatory, dtype=int)

    seed = derive_seed(config.seed, "lesion", config.lesion.fraction)
    rng = np.random.default_rng(seed)
    selected = rng.choice(n_excitatory, size=n_lesioned, replace=False)
    selected.sort()
    return selected.astype(int, copy=False)


def select_progressive_lesioned_neurons(config: ExperimentConfig) -> np.ndarray:
    """Return sorted indices of the cumulative progressive lesion subset.

    The selection size is ``round(config.lesion.fraction * n_excitatory)``.
    All progressive fractions for a seed share one seeded random permutation
    (``derive_seed(config.seed, "progressive_lesion")``) and take its first
    ``n_lesioned`` entries, so lower fractions are strict subsets of higher
    fractions. Target invariance matches :func:`select_lesioned_neurons`:
    ``"neuron"`` and ``"synapse"`` lesions hit the same cells.
    """
    n_excitatory = config.network.n_excitatory
    n_lesioned = int(round(config.lesion.fraction * n_excitatory))
    if n_lesioned <= 0:
        return np.empty(0, dtype=int)
    if n_lesioned >= n_excitatory:
        return np.arange(n_excitatory, dtype=int)

    seed = derive_seed(config.seed, "progressive_lesion")
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_excitatory)
    selected = order[:n_lesioned]
    selected.sort()
    return selected.astype(int, copy=False)


def _zero_outgoing_synapses(synapses: Synapses, selected: np.ndarray) -> None:
    """Set weights to zero for every synapse whose presynaptic cell is selected.

    Plastic E->E synapses also get their ``stdp_mask`` cleared so removed
    synapses are never resurrected by STDP bounds during recovery.
    """
    presynaptic = np.asarray(synapses.i)
    indices = np.flatnonzero(np.isin(presynaptic, selected))
    if indices.size:
        synapses.w[indices] = 0 * mV
        if hasattr(synapses, "stdp_mask"):
            synapses.stdp_mask[indices] = 0.0


def _apply_selected_lesion(
    network: NetworkBundle, config: ExperimentConfig, selected: np.ndarray
) -> np.ndarray:
    """Apply the configured lesion target to explicit ``selected`` indices."""
    if selected.size == 0:
        return selected

    n_excitatory = int(network.excitatory.N)
    if n_excitatory != config.network.n_excitatory:
        raise ValueError("Network excitatory population size does not match the lesion config")

    if config.lesion.target == "neuron":
        network.excitatory.silenced[selected] = True
    elif config.lesion.target == "synapse":
        _zero_outgoing_synapses(network.synapses_ee, selected)
        _zero_outgoing_synapses(network.synapses_ei, selected)
    else:  # pragma: no cover - validated by LesionConfig
        raise ValueError(f"Unknown lesion target: {config.lesion.target!r}")
    return selected


def apply_lesion(network: NetworkBundle, config: ExperimentConfig) -> np.ndarray:
    """Apply the configured lesion to ``network`` in place after encoding.

    * ``target == "neuron"``: the selected excitatory neurons are marked
      ``silenced`` so they stop spiking and therefore stop driving their
      targets. Their membrane state, outgoing weights and the rest of the
      network are left untouched.
    * ``target == "synapse"``: outgoing synapses of the selected excitatory
      neurons onto both excitatory and inhibitory targets are set to zero; the
      somas are not silenced and keep receiving input.

    A lesion fraction of 0.0 is a true no-op: no state variable or weight is
    touched. Returns the sorted array of selected neuron indices (empty when
    the fraction is 0).
    """
    selected = select_lesioned_neurons(config)
    return _apply_selected_lesion(network, config, selected)


def apply_progressive_lesion(network: NetworkBundle, config: ExperimentConfig) -> np.ndarray:
    """Apply the nested cumulative progressive lesion selected by ``config``.

    ``config.lesion.fraction`` is the cumulative fraction of excitatory neurons
    silenced after this step. Applying it repeatedly with increasing fractions
    is idempotent on already-lesioned cells and adds newly selected cells,
    keeping the same seeded ordering established by
    :func:`select_progressive_lesioned_neurons`. The lesion target semantics
    are identical to :func:`apply_lesion`.
    """
    selected = select_progressive_lesioned_neurons(config)
    return _apply_selected_lesion(network, config, selected)
