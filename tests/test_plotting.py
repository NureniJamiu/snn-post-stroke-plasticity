"""Headless tests for the three README figure functions."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pytest

from src import plotting
from src.config import FIGURE_FILES
from src.plotting import (
    plot_raster_comparison,
    plot_recovery_curves,
    plot_weight_heatmap,
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _assert_png(path: Path) -> None:
    assert isinstance(path, Path)
    assert path.is_file()
    payload = path.read_bytes()
    assert len(payload) > 100
    assert payload.startswith(PNG_SIGNATURE)


def _assert_no_open_figures() -> None:
    import matplotlib.pyplot as plt

    assert plt.get_fignums() == []


def test_plotting_selects_non_interactive_backend() -> None:
    assert matplotlib.get_backend().lower() == "agg"


def test_plot_raster_comparison_writes_png(tmp_path: Path) -> None:
    phases = {
        "Baseline": (
            np.array([1.0, 2.5, 4.0, 7.0]),
            np.array([0, 1, 2, 3], dtype=int),
        ),
        "Post-lesion": (
            np.array([1.5, 5.0]),
            np.array([0, 3], dtype=int),
        ),
        "Post-STDP recovery": (
            np.array([1.2, 3.4, 6.1]),
            np.array([0, 2, 3], dtype=int),
        ),
    }
    lesioned = np.array([1, 3], dtype=int)
    out_path = tmp_path / "raster.png"

    result = plot_raster_comparison(phases, lesioned, out_path=out_path)

    assert result == out_path
    _assert_png(result)
    _assert_no_open_figures()


def test_plot_raster_comparison_allows_empty_lesion_and_spikes(tmp_path: Path) -> None:
    phases = {
        "Baseline": (np.array([], dtype=float), np.array([], dtype=int)),
        "Post-lesion": (np.array([], dtype=float), np.array([], dtype=int)),
    }
    out_path = tmp_path / "empty_raster.png"

    result = plot_raster_comparison(phases, np.array([], dtype=int), out_path=out_path)

    _assert_png(result)
    _assert_no_open_figures()


def test_plot_recovery_curves_writes_png(tmp_path: Path) -> None:
    fractions = (0.10, 0.30, 0.50)
    recall_mean = {
        "STDP off": [0.70, 0.50, 0.30],
        "STDP on": [0.70, 0.55, 0.40],
    }
    recall_std = {
        "STDP off": [0.05, 0.04, 0.03],
        "STDP on": [0.05, 0.05, 0.06],
    }
    out_path = tmp_path / "recovery.png"

    result = plot_recovery_curves(fractions, recall_mean, recall_std, out_path=out_path)

    assert result == out_path
    _assert_png(result)
    _assert_no_open_figures()


def test_plot_weight_heatmap_writes_png(tmp_path: Path) -> None:
    weights_before = np.array(
        [
            [0.0, 0.5, 0.0, 0.2],
            [0.5, 0.0, 0.4, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.2, 0.0, 0.3, 0.0],
        ]
    )
    weights_after = weights_before.copy()
    weights_after[0, 1] = 0.8
    weights_after[1, 0] = 0.3
    out_path = tmp_path / "weights.png"

    result = plot_weight_heatmap(weights_before, weights_after, out_path=out_path)

    assert result == out_path
    _assert_png(result)
    _assert_no_open_figures()


def test_default_output_paths_use_configured_figures_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(plotting, "FIGURES_DIR", tmp_path)

    raster_path = plot_raster_comparison(
        {"Baseline": (np.array([1.0]), np.array([0], dtype=int))},
        np.array([], dtype=int),
    )
    recovery_path = plot_recovery_curves(
        (0.10, 0.30),
        {"STDP off": [0.7, 0.5]},
        {"STDP off": [0.05, 0.04]},
    )
    heatmap_path = plot_weight_heatmap(np.eye(2), np.eye(2))

    assert raster_path == tmp_path / FIGURE_FILES["raster"]
    assert recovery_path == tmp_path / FIGURE_FILES["recovery"]
    assert heatmap_path == tmp_path / FIGURE_FILES["weights"]
    for path in (raster_path, recovery_path, heatmap_path):
        _assert_png(path)
    _assert_no_open_figures()


def test_plot_raster_comparison_rejects_invalid_inputs(tmp_path: Path) -> None:
    out_path = tmp_path / "invalid.png"
    with pytest.raises(ValueError):
        plot_raster_comparison({}, np.array([], dtype=int), out_path=out_path)
    with pytest.raises(ValueError):
        plot_raster_comparison(
            {"Baseline": (np.array([1.0]), np.array([0, 1], dtype=int))},
            np.array([], dtype=int),
            out_path=out_path,
        )
    with pytest.raises(ValueError):
        plot_raster_comparison(
            {"Baseline": (np.array([1.0]), np.array([0], dtype=int))},
            np.array([0.5]),
            out_path=out_path,
        )


def test_plot_recovery_curves_rejects_invalid_inputs(tmp_path: Path) -> None:
    out_path = tmp_path / "invalid.png"
    with pytest.raises(ValueError):
        plot_recovery_curves([], {}, {}, out_path=out_path)
    with pytest.raises(ValueError):
        plot_recovery_curves(
            [0.10, 0.30],
            {"STDP off": [0.5]},
            {"STDP off": [0.1]},
            out_path=out_path,
        )
    with pytest.raises(ValueError):
        plot_recovery_curves(
            [0.10],
            {"STDP off": [0.5]},
            {"STDP off": [-0.1]},
            out_path=out_path,
        )
    with pytest.raises(ValueError):
        plot_recovery_curves(
            [0.10],
            {"STDP off": [0.5]},
            {"STDP on": [0.1]},
            out_path=out_path,
        )


def test_plot_weight_heatmap_rejects_invalid_inputs(tmp_path: Path) -> None:
    out_path = tmp_path / "invalid.png"
    with pytest.raises(ValueError):
        plot_weight_heatmap(np.ones((2, 3)), np.ones((2, 3)), out_path=out_path)
    with pytest.raises(ValueError):
        plot_weight_heatmap(np.ones((2, 2)), np.ones((3, 3)), out_path=out_path)
    with pytest.raises(ValueError):
        plot_weight_heatmap(
            np.array([[np.nan, 0.0], [0.0, 0.0]]),
            np.zeros((2, 2)),
            out_path=out_path,
        )
