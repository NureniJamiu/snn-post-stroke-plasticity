"""Quantitative metrics: firing rate, pattern-recall overlap and weight drift.

STATUS: interface stub only -- implementation is an MVP task (see AGENTS.md).
Definitions here are fixed for the whole project; changing one requires a
note in the README and updated tests.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def mean_firing_rate_hz(spike_counts: np.ndarray, duration_ms: float) -> float:
    """Mean population firing rate in Hz.

    Parameters
    ----------
    spike_counts:
        1-D array with the number of spikes fired by each neuron during the
        measurement window.
    duration_ms:
        Length of the measurement window in milliseconds.
    """
    raise NotImplementedError("metrics.mean_firing_rate_hz is not implemented yet (MVP task)")


def pattern_overlap_score(response_rates: np.ndarray, target_pattern: np.ndarray) -> float:
    """Cosine similarity between an evoked response and a stored pattern.

    Both inputs are 1-D vectors over the same excitatory neurons (``response_rates``
    is the per-neuron firing rate during the probe window; ``target_pattern`` is
    the binary assembly membership vector). Returns a value in ``[0, 1]`` for
    non-negative inputs, and ``0.0`` if either vector is all zeros.
    """
    raise NotImplementedError("metrics.pattern_overlap_score is not implemented yet (MVP task)")


def weight_drift(weights_before: np.ndarray, weights_after: np.ndarray) -> dict[str, float]:
    """Summarise how much a weight matrix changed: ``after - before``.

    Returns a dict with keys ``mean_delta`` (signed mean change), ``mean_abs_delta``,
    ``max_abs_delta`` and ``fraction_changed`` (share of entries with non-zero change).
    """
    raise NotImplementedError("metrics.weight_drift is not implemented yet (MVP task)")


def summarize(values: Sequence[float] | np.ndarray) -> tuple[float, float]:
    """Return ``(mean, std)`` across seeds.

    Uses the sample standard deviation (``ddof=1``) and returns ``0.0`` for the
    standard deviation when fewer than two values are supplied.
    """
    raise NotImplementedError("metrics.summarize is not implemented yet (MVP task)")
