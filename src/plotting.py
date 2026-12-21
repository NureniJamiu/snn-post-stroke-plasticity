"""Headless figure generation for the README (matplotlib, Agg backend).

Every function saves a PNG into ``figures/`` using the file names in
``src.config.FIGURE_FILES`` unless an explicit ``out_path`` is given, closes
the figure it created, and returns the path it wrote. ``plt.show()`` is never
called.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

from src.config import FIGURE_FILES, FIGURES_DIR

# Non-interactive backend so the functions work in headless CI and notebooks.
matplotlib.use("Agg")

# Colorblind-friendly Okabe-Ito palette, reused across the figures.
_COLOR_SURVIVING = "#0072B2"
_COLOR_LESIONED = "#D55E00"
_SERIES_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00")
_SERIES_MARKERS = ("o", "s", "^", "D", "v")


def _resolve_out_path(out_path: Path | None, key: str) -> Path:
    """Return the output path and make sure its parent directory exists."""
    path = Path(out_path) if out_path is not None else FIGURES_DIR / FIGURE_FILES[key]
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _save_figure(fig: plt.Figure, path: Path) -> Path:
    """Save ``fig`` to ``path`` and always close it afterwards."""
    try:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    finally:
        plt.close(fig)
    return path


def _validate_vector(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array")
    if array.size and not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _lesion_shading_runs(lesioned: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive ``(start, stop)`` runs of contiguous lesioned indices."""
    if lesioned.size == 0:
        return []
    unique = np.unique(lesioned)
    breaks = np.flatnonzero(np.diff(unique) != 1)
    starts = np.concatenate(([0], breaks + 1))
    stops = np.concatenate((breaks, [unique.size - 1]))
    return [
        (int(unique[start]), int(unique[stop])) for start, stop in zip(starts, stops, strict=True)
    ]


def plot_raster_comparison(
    phases: Mapping[str, tuple[np.ndarray, np.ndarray]],
    lesioned_indices: np.ndarray,
    out_path: Path | None = None,
) -> Path:
    """Side-by-side spike rasters: Baseline -> Post-lesion -> Post-STDP recovery.

    ``phases`` maps a panel label to ``(spike_times_ms, neuron_indices)`` for
    one representative seed; ``lesioned_indices`` highlights silenced neurons
    with distinct spike colours and shaded rows. Saves to
    ``figures/raster_comparison.png`` by default.
    """
    phase_items = list(phases.items())
    if not phase_items:
        raise ValueError("phases must contain at least one phase")

    lesioned_array = np.asarray(lesioned_indices)
    if lesioned_array.ndim != 1:
        raise ValueError("lesioned_indices must be a one-dimensional array")
    if lesioned_array.size and not np.issubdtype(lesioned_array.dtype, np.integer):
        raise ValueError("lesioned_indices must contain integer neuron indices")
    lesioned = np.unique(lesioned_array.astype(int))
    if lesioned.size and lesioned[0] < 0:
        raise ValueError("lesioned_indices must be non-negative")
    lesioned_set = set(lesioned.tolist())

    validated: list[tuple[str, np.ndarray, np.ndarray]] = []
    max_neuron = int(lesioned.max()) if lesioned.size else 0
    max_time = 0.0
    for label, phase in phase_items:
        if len(phase) != 2:
            raise ValueError(f"phase {label!r} must be a (spike_times, neuron_indices) pair")
        times = _validate_vector(np.asarray(phase[0], dtype=float), f"{label} spike times")
        indices = np.asarray(phase[1])
        if indices.ndim != 1:
            raise ValueError(f"{label} neuron indices must be one-dimensional")
        if indices.size and not np.issubdtype(indices.dtype, np.integer):
            raise ValueError(f"{label} neuron indices must be integers")
        indices = indices.astype(int)
        if times.shape != indices.shape:
            raise ValueError(f"{label} spike times and neuron indices must have equal length")
        if indices.size:
            if indices.min() < 0:
                raise ValueError(f"{label} neuron indices must be non-negative")
            max_neuron = max(max_neuron, int(indices.max()))
        if times.size:
            max_time = max(max_time, float(times.max()))
        validated.append((str(label), times, indices))

    n_panels = len(validated)
    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(4.6 * n_panels, 4.8),
        sharex=True,
        sharey=True,
        squeeze=False,
        constrained_layout=True,
    )
    panel_axes = axes[0]
    n_neurons = max(max_neuron + 1, 1)

    for ax, (label, times, indices) in zip(panel_axes, validated, strict=True):
        for start, stop in _lesion_shading_runs(lesioned):
            ax.axhspan(
                start - 0.5,
                stop + 0.5,
                color=_COLOR_LESIONED,
                alpha=0.10,
                linewidth=0,
                zorder=0,
            )
        in_lesion = np.fromiter(
            (int(i) in lesioned_set for i in indices), dtype=bool, count=indices.size
        )
        surviving = ~in_lesion
        ax.scatter(
            times[surviving],
            indices[surviving],
            s=6,
            marker="|",
            color=_COLOR_SURVIVING,
            linewidths=0.8,
            label="Surviving neuron",
        )
        if np.any(in_lesion):
            ax.scatter(
                times[in_lesion],
                indices[in_lesion],
                s=6,
                marker="|",
                color=_COLOR_LESIONED,
                linewidths=0.8,
                label="Lesioned neuron",
            )
        ax.set_title(label)
        ax.set_xlabel("Time (ms)")
        ax.set_ylim(-0.5, n_neurons - 0.5)
        ax.grid(axis="x", alpha=0.2, linewidth=0.5)
        ax.set_axisbelow(True)

    panel_axes[0].set_ylabel("Neuron index")
    if max_time > 0:
        panel_axes[0].set_xlim(0.0, max_time * 1.02)
    else:
        panel_axes[0].set_xlim(0.0, 1.0)

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=_COLOR_SURVIVING,
            marker="|",
            linestyle="None",
            markersize=9,
            label="Surviving neuron",
        ),
    ]
    if lesioned.size:
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=_COLOR_LESIONED,
                marker="|",
                linestyle="None",
                markersize=9,
                label="Lesioned neuron",
            )
        )
    panel_axes[-1].legend(
        handles=legend_handles,
        loc="upper right",
        fontsize="small",
        framealpha=0.9,
    )
    fig.suptitle("Spike raster comparison across lesion and recovery phases", fontsize=12)

    path = _resolve_out_path(out_path, "raster")
    return _save_figure(fig, path)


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
    fractions = _validate_vector(np.asarray(lesion_fractions, dtype=float), "lesion_fractions")
    if fractions.size == 0:
        raise ValueError("lesion_fractions must not be empty")
    if np.any((fractions < 0.0) | (fractions > 1.0)):
        raise ValueError("lesion_fractions must lie in [0, 1]")
    if not recall_mean:
        raise ValueError("recall_mean must contain at least one series")
    if set(recall_mean) != set(recall_std):
        raise ValueError("recall_mean and recall_std must have the same series labels")

    order = np.argsort(fractions)
    fractions = fractions[order]
    percent = fractions * 100.0

    series: list[tuple[str, np.ndarray, np.ndarray]] = []
    for label, values in recall_mean.items():
        mean = _validate_vector(np.asarray(values, dtype=float), f"{label} recall_mean")
        std = _validate_vector(np.asarray(recall_std[label], dtype=float), f"{label} recall_std")
        if mean.shape != fractions.shape or std.shape != fractions.shape:
            raise ValueError(f"Series {label!r} must align with lesion_fractions")
        if np.any(std < 0.0):
            raise ValueError(f"Series {label!r} recall_std must be non-negative")
        if np.any((mean < 0.0) | (mean > 1.0)):
            raise ValueError(f"Series {label!r} recall_mean must lie in [0, 1]")
        series.append((str(label), mean[order], std[order]))

    fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
    for index, (label, mean, std) in enumerate(series):
        color = _SERIES_COLORS[index % len(_SERIES_COLORS)]
        marker = _SERIES_MARKERS[index % len(_SERIES_MARKERS)]
        lower = np.clip(mean - std, 0.0, 1.0)
        upper = np.clip(mean + std, 0.0, 1.0)
        ax.fill_between(percent, lower, upper, color=color, alpha=0.20, linewidth=0)
        ax.plot(
            percent,
            mean,
            color=color,
            marker=marker,
            markersize=6,
            linewidth=2.0,
            label=f"{label} (mean ± std)",
        )

    ax.set_ylim(0.0, 1.0)
    ax.set_yticks(np.linspace(0.0, 1.0, 6))
    ticks = np.unique(percent)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{tick:g}%" for tick in ticks])
    if ticks.size == 1:
        ax.set_xlim(ticks[0] - 5.0, ticks[0] + 5.0)
    else:
        padding = max(2.0, 0.05 * float(ticks[-1] - ticks[0]))
        ax.set_xlim(max(0.0, ticks[0] - padding), min(100.0, ticks[-1] + padding))
    ax.set_xlabel("Lesion severity (% excitatory neurons silenced)")
    ax.set_ylabel("Mean pattern recall overlap (cosine similarity)")
    ax.set_title("Pattern recall vs lesion severity with and without STDP")
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="best", framealpha=0.9)

    path = _resolve_out_path(out_path, "recovery")
    return _save_figure(fig, path)


def plot_weight_heatmap(
    weights_before: np.ndarray,
    weights_after: np.ndarray,
    out_path: Path | None = None,
) -> Path:
    """Before/after E->E synaptic weight heatmaps for one representative seed.

    Both matrices are ``(n_excitatory, n_excitatory)`` arrays; lesioned neurons
    have zero outgoing weights. Saves to ``figures/weight_heatmap.png`` by default.
    """
    before = np.asarray(weights_before, dtype=float)
    after = np.asarray(weights_after, dtype=float)
    if before.ndim != 2 or before.size == 0 or before.shape[0] != before.shape[1]:
        raise ValueError("weights_before must be a non-empty square matrix")
    if after.shape != before.shape:
        raise ValueError("weights_after must have the same shape as weights_before")
    if not np.all(np.isfinite(before)) or not np.all(np.isfinite(after)):
        raise ValueError("Weight matrices must contain only finite values")

    vmin = float(min(before.min(), after.min()))
    vmax = float(max(before.max(), after.max()))
    if vmax <= vmin:
        vmax = vmin + 1.0
    norm = Normalize(vmin=vmin, vmax=vmax)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.5, 4.8),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    panels = (("Before recovery", before), ("After recovery", after))
    image = None
    for ax, (title, matrix) in zip(axes, panels, strict=True):
        image = ax.imshow(
            matrix,
            origin="lower",
            aspect="equal",
            cmap="cividis",
            norm=norm,
            interpolation="nearest",
        )
        ax.set_title(title)
        ax.set_xlabel("Postsynaptic neuron index")
    axes[0].set_ylabel("Presynaptic neuron index")

    fig.colorbar(image, ax=list(axes), shrink=0.9, pad=0.02, label="Synaptic weight (mV)")
    fig.suptitle("Excitatory-to-excitatory synaptic weights", fontsize=12)

    path = _resolve_out_path(out_path, "weights")
    return _save_figure(fig, path)
