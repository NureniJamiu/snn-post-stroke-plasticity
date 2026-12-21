"""Quantitative metrics: firing rate, pattern-recall overlap and weight drift.

Definitions here are fixed for the whole project; changing one requires a
note in the README and updated tests.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _as_finite_float_array(values: object, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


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
    counts = _as_finite_float_array(spike_counts, "spike_counts")
    if counts.ndim != 1:
        raise ValueError("spike_counts must be a 1-D array")
    if counts.size == 0:
        raise ValueError("spike_counts must not be empty")
    if np.any(counts < 0):
        raise ValueError("spike_counts must be non-negative")
    duration = float(duration_ms)
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("duration_ms must be a positive finite number")
    return float(np.mean(counts) / (duration / 1000.0))


def pattern_overlap_score(response_rates: np.ndarray, target_pattern: np.ndarray) -> float:
    """Cosine similarity between an evoked response and a stored pattern.

    Both inputs are 1-D vectors over the same excitatory neurons (``response_rates``
    is the per-neuron firing rate during the probe window; ``target_pattern`` is
    the binary assembly membership vector). Returns a value in ``[0, 1]`` for
    non-negative inputs, and ``0.0`` if either vector is all zeros.
    """
    response = _as_finite_float_array(response_rates, "response_rates")
    target = _as_finite_float_array(target_pattern, "target_pattern")
    if response.ndim != 1 or target.ndim != 1:
        raise ValueError("response_rates and target_pattern must be 1-D arrays")
    if response.shape != target.shape:
        raise ValueError("response_rates and target_pattern must have the same shape")
    if response.size == 0:
        raise ValueError("response_rates and target_pattern must not be empty")
    if np.any(response < 0) or np.any(target < 0):
        raise ValueError("response_rates and target_pattern must be non-negative")
    response_norm = float(np.linalg.norm(response))
    target_norm = float(np.linalg.norm(target))
    if response_norm == 0.0 or target_norm == 0.0:
        return 0.0
    similarity = float(np.dot(response, target) / (response_norm * target_norm))
    return float(np.clip(similarity, 0.0, 1.0))


def weight_drift(weights_before: np.ndarray, weights_after: np.ndarray) -> dict[str, float]:
    """Summarise how much a weight matrix changed: ``after - before``.

    Returns a dict with keys ``mean_delta`` (signed mean change), ``mean_abs_delta``,
    ``max_abs_delta`` and ``fraction_changed`` (share of entries with non-zero change).
    """
    before = _as_finite_float_array(weights_before, "weights_before")
    after = _as_finite_float_array(weights_after, "weights_after")
    if before.ndim != 2 or after.ndim != 2:
        raise ValueError("weights_before and weights_after must be 2-D arrays")
    if before.shape != after.shape:
        raise ValueError("weights_before and weights_after must have the same shape")
    if before.size == 0:
        raise ValueError("weights_before and weights_after must not be empty")
    delta = after - before
    return {
        "mean_delta": float(np.mean(delta)),
        "mean_abs_delta": float(np.mean(np.abs(delta))),
        "max_abs_delta": float(np.max(np.abs(delta))),
        "fraction_changed": float(np.count_nonzero(delta) / delta.size),
    }


def summarize(values: Sequence[float] | np.ndarray) -> tuple[float, float]:
    """Return ``(mean, std)`` across seeds.

    Uses the sample standard deviation (``ddof=1``) and returns ``0.0`` for the
    standard deviation when fewer than two values are supplied.
    """
    array = _as_finite_float_array(values, "values")
    if array.ndim != 1:
        raise ValueError("values must be a 1-D sequence")
    if array.size == 0:
        raise ValueError("values must not be empty")
    mean = float(np.mean(array))
    std = float(np.std(array, ddof=1)) if array.size > 1 else 0.0
    return mean, std
