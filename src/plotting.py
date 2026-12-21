"""Figure generation for the README (matplotlib, headless-safe).

STATUS: interface stub only -- implementation is an MVP task (see AGENTS.md).
Every function saves into ``figures/`` using the file names in
``src.config.FIGURE_FILES`` and returns the path it wrote.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np


def plot_raster_comparison(
    phases: Mapping[str, tuple[np.ndarray, np.ndarray]],
    lesioned_indices: np.ndarray,
    out_path: Path | None = None,
) -> Path:
    """Side-by-side spike rasters: Baseline -> Post-lesion -> Post-STDP recovery.

    ``phases`` maps a panel label to ``(spike_times_ms, neuron_indices)`` for
    one representative seed; ``lesioned_indices`` highlights silenced neurons
    (e.g. as a shaded band or distinct colour). Saves to
    ``figures/raster_comparison.png`` by default.
    """
    raise NotImplementedError("plotting.plot_raster_comparison is not implemented yet (MVP task)")


def plot_recovery_curves(
    lesion_fractions: Sequence[float],
    recall_mean: Mapping[str, Sequence[float]],
    recall_std: Mapping[str, Sequence[float]],
    out_path: Path | None = None,
) -> Path:
    """Recall overlap vs lesion severity, STDP off vs on, as mean +/- std.

    ``recall_mean`` and ``recall_std`` map a series label (e.g. ``"STDP off"``,
    ``"STDP on"``) to values aligned with ``lesion_fractions``. Saves to
    ``figures/recovery_curves.png`` by default.
    """
    raise NotImplementedError("plotting.plot_recovery_curves is not implemented yet (MVP task)")


def plot_weight_heatmap(
    weights_before: np.ndarray,
    weights_after: np.ndarray,
    out_path: Path | None = None,
) -> Path:
    """Before/after E->E synaptic weight heatmaps for one representative seed.

    Both matrices are ``(n_excitatory, n_excitatory)`` arrays; lesioned neurons
    have zero outgoing weights. Saves to ``figures/weight_heatmap.png`` by default.
    """
    raise NotImplementedError("plotting.plot_weight_heatmap is not implemented yet (MVP task)")
