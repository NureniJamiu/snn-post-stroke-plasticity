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
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from src.config import FIGURE_FILES, FIGURES_DIR

# Non-interactive backend so the functions work in headless CI and notebooks.
matplotlib.use("Agg")

# Colorblind-friendly Okabe-Ito palette, reused across the figures.
_COLOR_SURVIVING = "#0072B2"
_COLOR_LESIONED = "#D55E00"
_COLOR_CONTROL = "#4D4D4D"
_SERIES_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00")
_SERIES_MARKERS = ("o", "s", "^", "D", "v")
_SERIES_LINESTYLES = ("-", "--", "-.", ":")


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
    *,
    cue_duration_ms: float | None = None,
    subtitle: str | None = None,
) -> Path:
    """Side-by-side spike rasters: Baseline -> Post-lesion -> Post-STDP recovery.

    ``phases`` maps a panel label to ``(spike_times_ms, neuron_indices)`` for
    one representative seed (times aligned to cue onset for shared x-axes);
    ``lesioned_indices`` highlights silenced neurons with distinct spike colours
    and shaded rows. Saves to ``figures/raster_comparison.png`` by default.
    """
    phase_items = list(phases.items())
    if not phase_items:
        raise ValueError("phases must contain at least one phase")
    if cue_duration_ms is not None and (
        not np.isfinite(cue_duration_ms) or float(cue_duration_ms) <= 0.0
    ):
        raise ValueError("cue_duration_ms must be a positive finite number")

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
        figsize=(4.6 * n_panels, 5.1),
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
                alpha=0.14,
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
            s=7,
            marker="|",
            color=_COLOR_SURVIVING,
            linewidths=0.9,
            zorder=2,
        )
        if np.any(in_lesion):
            ax.scatter(
                times[in_lesion],
                indices[in_lesion],
                s=7,
                marker="|",
                color=_COLOR_LESIONED,
                linewidths=0.9,
                zorder=3,
            )
        if cue_duration_ms is not None:
            ax.axvline(
                float(cue_duration_ms),
                color=_COLOR_CONTROL,
                linestyle="--",
                linewidth=1.0,
                alpha=0.75,
                zorder=1,
            )
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("Time since cue onset (ms)")
        ax.set_ylim(-0.5, n_neurons - 0.5)
        ax.grid(axis="x", alpha=0.2, linewidth=0.5)
        ax.set_axisbelow(True)

    panel_axes[0].set_ylabel("Excitatory neuron index")
    upper_x = max(max_time, float(cue_duration_ms) if cue_duration_ms is not None else 0.0)
    if upper_x > 0:
        panel_axes[0].set_xlim(0.0, upper_x * 1.02)
    else:
        panel_axes[0].set_xlim(0.0, 1.0)

    legend_handles: list[Line2D | Patch] = [
        Line2D(
            [0],
            [0],
            color=_COLOR_SURVIVING,
            marker="|",
            linestyle="None",
            markersize=9,
            markeredgewidth=1.4,
            label="Surviving neuron spike",
        ),
    ]
    if lesioned.size:
        legend_handles.extend(
            [
                Line2D(
                    [0],
                    [0],
                    color=_COLOR_LESIONED,
                    marker="|",
                    linestyle="None",
                    markersize=9,
                    markeredgewidth=1.4,
                    label="Lesioned neuron spike",
                ),
                Patch(
                    facecolor=_COLOR_LESIONED,
                    alpha=0.22,
                    edgecolor="none",
                    label="Lesioned neuron rows",
                ),
            ]
        )
    if cue_duration_ms is not None:
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=_COLOR_CONTROL,
                linestyle="--",
                linewidth=1.1,
                label=f"Cue offset ({float(cue_duration_ms):g} ms)",
            )
        )

    title = "Spike raster comparison across lesion and recovery phases"
    if subtitle:
        title = f"{title}\n{subtitle}"
    fig.suptitle(title, fontsize=12)
    fig.legend(
        handles=legend_handles,
        loc="outside lower center",
        ncol=len(legend_handles),
        fontsize="small",
        frameon=True,
        framealpha=0.95,
    )

    path = _resolve_out_path(out_path, "raster")
    return _save_figure(fig, path)


def plot_recovery_curves(
    lesion_fractions: Sequence[float],
    recall_mean: Mapping[str, Sequence[float]],
    recall_std: Mapping[str, Sequence[float]],
    out_path: Path | None = None,
    *,
    control_recall: tuple[float, float] | None = None,
    subtitle: str | None = None,
) -> Path:
    """Recall overlap vs lesion severity, STDP off vs on, as mean +/- std.

    ``recall_mean`` and ``recall_std`` map a series label (e.g. ``"STDP off"``,
    ``"STDP on"``) to values aligned with ``lesion_fractions``. Optional
    ``control_recall`` supplies ``(mean, std)`` for the unlesioned 0% control
    rendered as a horizontal reference band. Saves to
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

    if control_recall is not None:
        if len(control_recall) != 2:
            raise ValueError("control_recall must be a (mean, std) pair")
        ctrl_mean, ctrl_std = float(control_recall[0]), float(control_recall[1])
        if not (np.isfinite(ctrl_mean) and np.isfinite(ctrl_std)):
            raise ValueError("control_recall values must be finite")
        if not 0.0 <= ctrl_mean <= 1.0 or ctrl_std < 0.0:
            raise ValueError("control_recall requires mean in [0, 1] and std >= 0")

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

    fig, ax = plt.subplots(figsize=(7.6, 4.9), constrained_layout=True)

    if control_recall is not None:
        ctrl_mean, ctrl_std = float(control_recall[0]), float(control_recall[1])
        ax.axhspan(
            max(0.0, ctrl_mean - ctrl_std),
            min(1.0, ctrl_mean + ctrl_std),
            color=_COLOR_CONTROL,
            alpha=0.10,
            linewidth=0,
            zorder=0,
        )
        ax.axhline(
            ctrl_mean,
            color=_COLOR_CONTROL,
            linestyle=":",
            linewidth=1.5,
            zorder=1,
            label=f"Control 0% lesion ({ctrl_mean:.3f} ± {ctrl_std:.3f})",
        )

    n_series = len(series)
    # Apply a small horizontal dodge to overlapping error bars so both series
    # remain legible when STDP-off and STDP-on means are nearly identical.
    if n_series > 1 and percent.size > 1:
        min_gap = float(np.min(np.diff(np.unique(percent))))
        dodge_step = min(0.7, 0.035 * min_gap)
        offsets = (np.arange(n_series, dtype=float) - 0.5 * (n_series - 1)) * dodge_step
    else:
        offsets = np.zeros(n_series, dtype=float)

    for index, (label, mean, std) in enumerate(series):
        color = _SERIES_COLORS[index % len(_SERIES_COLORS)]
        marker = _SERIES_MARKERS[index % len(_SERIES_MARKERS)]
        linestyle = _SERIES_LINESTYLES[index % len(_SERIES_LINESTYLES)]
        x_plot = percent + offsets[index]
        lower = np.clip(mean - std, 0.0, 1.0)
        upper = np.clip(mean + std, 0.0, 1.0)
        yerr_low = mean - lower
        yerr_high = upper - mean

        ax.fill_between(percent, lower, upper, color=color, alpha=0.12, linewidth=0, zorder=1)
        ax.errorbar(
            x_plot,
            mean,
            yerr=[yerr_low, yerr_high],
            color=color,
            marker=marker,
            markersize=6.5,
            markerfacecolor="white" if index % 2 == 1 else color,
            markeredgewidth=1.5,
            linestyle=linestyle,
            linewidth=2.0,
            capsize=4,
            elinewidth=1.4,
            capthick=1.2,
            zorder=3 + index,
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
        padding = max(3.0, 0.08 * float(ticks[-1] - ticks[0]))
        ax.set_xlim(max(0.0, ticks[0] - padding), min(100.0, ticks[-1] + padding))
    ax.set_xlabel("Lesion severity (% excitatory neurons silenced)")
    ax.set_ylabel("Mean pattern recall overlap (cosine similarity)")
    title = "Pattern recall vs lesion severity with and without STDP"
    if subtitle:
        title = f"{title}\n{subtitle}"
    ax.set_title(title, fontsize=11.5)
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", framealpha=0.95, fontsize="small")

    path = _resolve_out_path(out_path, "recovery")
    return _save_figure(fig, path)


def plot_weight_heatmap(
    weights_before: np.ndarray,
    weights_after: np.ndarray,
    out_path: Path | None = None,
    *,
    lesioned_indices: np.ndarray | None = None,
    subtitle: str | None = None,
) -> Path:
    """Before/after E->E weight heatmaps plus weight change (Delta w) panel.

    Both matrices are ``(n_excitatory, n_excitatory)`` arrays in mV indexed
    ``[presynaptic, postsynaptic]``. Absent synapses are zero; neuron-target
    lesions leave silenced neurons' weights unchanged (``Delta w = 0``), while
    surviving plastic pathways shift over recovery. When ``lesioned_indices``
    is supplied, rows and columns are grouped into surviving neurons followed by
    lesioned neurons with a dashed boundary. Saves to
    ``figures/weight_heatmap.png`` by default.
    """
    before = np.asarray(weights_before, dtype=float)
    after = np.asarray(weights_after, dtype=float)
    if before.ndim != 2 or before.size == 0 or before.shape[0] != before.shape[1]:
        raise ValueError("weights_before must be a non-empty square matrix")
    if after.shape != before.shape:
        raise ValueError("weights_after must have the same shape as weights_before")
    if not np.all(np.isfinite(before)) or not np.all(np.isfinite(after)):
        raise ValueError("Weight matrices must contain only finite values")

    n_neurons = before.shape[0]
    n_surviving: int | None = None
    if lesioned_indices is not None:
        lesioned_array = np.asarray(lesioned_indices)
        if lesioned_array.ndim != 1:
            raise ValueError("lesioned_indices must be a one-dimensional array")
        if lesioned_array.size and not np.issubdtype(lesioned_array.dtype, np.integer):
            raise ValueError("lesioned_indices must contain integer neuron indices")
        lesioned = np.unique(lesioned_array.astype(int))
        if lesioned.size and (lesioned[0] < 0 or lesioned[-1] >= n_neurons):
            raise ValueError("lesioned_indices must lie in [0, n_neurons)")
        if 0 < lesioned.size < n_neurons:
            mask = np.zeros(n_neurons, dtype=bool)
            mask[lesioned] = True
            surviving = np.flatnonzero(~mask)
            order = np.concatenate((surviving, lesioned))
            before = before[np.ix_(order, order)]
            after = after[np.ix_(order, order)]
            n_surviving = int(surviving.size)

    delta = after - before
    vmin = float(min(before.min(), after.min()))
    vmax = float(max(before.max(), after.max()))
    if vmax <= vmin:
        vmax = vmin + 1.0
    weight_norm = Normalize(vmin=vmin, vmax=vmax)

    nonzero_abs = np.abs(delta[delta != 0.0])
    if nonzero_abs.size:
        max_abs_delta = float(nonzero_abs.max())
        p95 = float(np.percentile(nonzero_abs, 95))
        if p95 > 0.0 and p95 < max_abs_delta:
            delta_lim = p95
            delta_extend = "both"
            delta_label = "Weight change Δw (mV, clipped at ±95th pct)"
        else:
            delta_lim = max_abs_delta
            delta_extend = "neither"
            delta_label = "Weight change Δw (mV)"
    else:
        delta_lim = 1.0
        delta_extend = "neither"
        delta_label = "Weight change Δw (mV)"
    delta_norm = Normalize(vmin=-delta_lim, vmax=delta_lim)

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12.6, 4.8),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    xlabel = (
        "Postsynaptic neuron (surviving | lesioned)"
        if n_surviving is not None
        else "Postsynaptic neuron index"
    )
    ylabel = (
        "Presynaptic neuron (surviving | lesioned)"
        if n_surviving is not None
        else "Presynaptic neuron index"
    )

    weight_image = None
    for ax, (panel_title, matrix) in zip(
        axes[:2],
        (("Before recovery", before), ("After recovery", after)),
        strict=True,
    ):
        weight_image = ax.imshow(
            matrix,
            origin="lower",
            aspect="equal",
            cmap="cividis",
            norm=weight_norm,
            interpolation="nearest",
        )
        if n_surviving is not None:
            ax.axvline(
                n_surviving - 0.5, color="#FFFFFF", linestyle="--", linewidth=1.0, alpha=0.85
            )
            ax.axhline(
                n_surviving - 0.5, color="#FFFFFF", linestyle="--", linewidth=1.0, alpha=0.85
            )
        ax.set_title(panel_title, fontsize=11)
        ax.set_xlabel(xlabel)

    delta_image = axes[2].imshow(
        delta,
        origin="lower",
        aspect="equal",
        cmap="RdBu_r",
        norm=delta_norm,
        interpolation="nearest",
    )
    if n_surviving is not None:
        axes[2].axvline(
            n_surviving - 0.5, color="#333333", linestyle="--", linewidth=1.0, alpha=0.85
        )
        axes[2].axhline(
            n_surviving - 0.5, color="#333333", linestyle="--", linewidth=1.0, alpha=0.85
        )
        if n_neurons >= 20:
            n_lesioned = n_neurons - n_surviving
            axes[2].text(
                n_surviving / 2.0,
                n_surviving + n_lesioned / 2.0,
                "Lesioned\n(Δw = 0)",
                ha="center",
                va="center",
                fontsize=8.5,
                color="#444444",
            )
            axes[2].text(
                n_surviving + n_lesioned / 2.0,
                n_surviving / 2.0,
                "Lesioned\n(Δw = 0)",
                ha="center",
                va="center",
                fontsize=8.5,
                color="#444444",
            )
    axes[2].set_title("Weight change (After − Before)", fontsize=11)
    axes[2].set_xlabel(xlabel)
    axes[0].set_ylabel(ylabel)

    fig.colorbar(
        weight_image,
        ax=list(axes[:2]),
        location="bottom",
        shrink=0.72,
        pad=0.04,
        aspect=32,
        label="Synaptic weight (mV)",
    )
    delta_cbar = fig.colorbar(
        delta_image,
        ax=axes[2],
        location="bottom",
        shrink=0.92,
        pad=0.04,
        aspect=18,
        extend=delta_extend,
        label=delta_label,
    )
    delta_cbar.locator = MaxNLocator(nbins=5)
    delta_cbar.update_ticks()

    title = "Excitatory-to-excitatory synaptic weights across recovery"
    if subtitle:
        title = f"{title}\n{subtitle}"
    fig.suptitle(title, fontsize=12)

    path = _resolve_out_path(out_path, "weights")
    return _save_figure(fig, path)
