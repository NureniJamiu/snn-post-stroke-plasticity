"""Focal lesion logic: deterministic silencing of excitatory neurons or synapses.

STATUS: interface stub only -- implementation is an MVP task (see AGENTS.md).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.config import ExperimentConfig


def select_lesioned_neurons(config: ExperimentConfig) -> np.ndarray:
    """Return sorted indices of the excitatory neurons hit by the lesion.

    The selection is a deterministic, uniformly random subset of
    ``range(config.network.n_excitatory)`` of size
    ``round(config.lesion.fraction * config.network.n_excitatory)``. It must be
    seeded only from ``derive_seed(config.seed, "lesion", config.lesion.fraction)``
    so that neuron-target and synapse-target lesions at the same seed and
    fraction hit exactly the same cells.

    A fraction of 0.0 returns an empty integer array.
    """
    raise NotImplementedError("lesion.select_lesioned_neurons is not implemented yet (MVP task)")


def apply_lesion(network: Any, config: ExperimentConfig) -> np.ndarray:
    """Apply the configured lesion to ``network`` in place after encoding.

    * ``target == "neuron"``: the selected excitatory neurons are silenced
      (they stop spiking and therefore stop driving their targets).
    * ``target == "synapse"``: the outgoing synapses of the selected excitatory
      neurons are removed or zeroed; the somas themselves keep receiving input.

    Returns the array of selected neuron indices (empty when fraction is 0).
    """
    raise NotImplementedError("lesion.apply_lesion is not implemented yet (MVP task)")
