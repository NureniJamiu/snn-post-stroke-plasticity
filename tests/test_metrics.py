"""Tests for the quantitative metric functions."""

from __future__ import annotations

import numpy as np
import pytest

from src.metrics import (
    mean_firing_rate_hz,
    pattern_overlap_score,
    summarize,
    weight_drift,
)


def test_mean_firing_rate_converts_counts_to_hz() -> None:
    counts = np.array([0, 2, 4, 6])
    assert mean_firing_rate_hz(counts, 500.0) == pytest.approx(6.0)
    assert mean_firing_rate_hz(np.array([3.0]), 1000.0) == pytest.approx(3.0)
    assert mean_firing_rate_hz(np.zeros(5), 250.0) == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("counts", "duration"),
    [
        (np.zeros((2, 2)), 100.0),
        (np.array([]), 100.0),
        (np.array([1.0, -1.0]), 100.0),
        (np.array([np.nan]), 100.0),
        (np.array([1.0]), 0.0),
        (np.array([1.0]), -10.0),
        (np.array([1.0]), np.inf),
        ([[1.0, 2.0]], 100.0),
        (np.array([1.0]), [100.0]),
    ],
)
def test_mean_firing_rate_rejects_invalid_inputs(counts: object, duration: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        mean_firing_rate_hz(counts, duration)  # type: ignore[arg-type]


def test_pattern_overlap_identical_and_orthogonal_vectors() -> None:
    response = np.array([1.0, 0.0, 2.0, 0.0])
    target = np.array([2.0, 0.0, 4.0, 0.0])
    assert pattern_overlap_score(response, response) == pytest.approx(1.0)
    assert pattern_overlap_score(response, target) == pytest.approx(1.0)
    assert pattern_overlap_score(response, target) == pytest.approx(
        pattern_overlap_score(target, response)
    )

    orthogonal = np.array([0.0, 1.0, 0.0, 1.0])
    assert pattern_overlap_score(response, orthogonal) == pytest.approx(0.0)


def test_pattern_overlap_zero_vectors_return_zero() -> None:
    vector = np.array([1.0, 2.0, 0.0])
    zeros = np.zeros(3)
    assert pattern_overlap_score(zeros, vector) == 0.0
    assert pattern_overlap_score(vector, zeros) == 0.0
    assert pattern_overlap_score(zeros, zeros) == 0.0


def test_pattern_overlap_is_scale_invariant_and_within_unit_interval() -> None:
    response = np.array([2.0, 1.0, 0.5, 0.0])
    target = np.array([1.0, 0.0, 1.0, 0.0])
    base = pattern_overlap_score(response, target)
    assert pattern_overlap_score(3.5 * response, 7.0 * target) == pytest.approx(base)
    assert pattern_overlap_score(response, 10.0 * target) == pytest.approx(base)
    assert 0.0 <= base <= 1.0
    assert base == pytest.approx(2.5 / (np.linalg.norm(response) * np.sqrt(2.0)))


@pytest.mark.parametrize(
    ("response", "target"),
    [
        (np.zeros((2, 2)), np.zeros((2, 2))),
        (np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0])),
        (np.array([1.0, -2.0]), np.array([1.0, 2.0])),
        (np.array([1.0, 2.0]), np.array([1.0, np.nan])),
        (np.array([]), np.array([])),
        ([[1.0, 2.0]], [1.0, 2.0]),
    ],
)
def test_pattern_overlap_rejects_invalid_inputs(response: object, target: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        pattern_overlap_score(response, target)  # type: ignore[arg-type]


def test_weight_drift_reports_expected_keys_and_values() -> None:
    before = np.array([[1.0, 2.0], [3.0, 4.0]])
    after = np.array([[1.5, 2.0], [1.0, 4.0]])
    drift = weight_drift(before, after)
    assert set(drift) == {"mean_delta", "mean_abs_delta", "max_abs_delta", "fraction_changed"}
    assert drift["mean_delta"] == pytest.approx((0.5 + 0.0 - 2.0 + 0.0) / 4.0)
    assert drift["mean_abs_delta"] == pytest.approx((0.5 + 0.0 + 2.0 + 0.0) / 4.0)
    assert drift["max_abs_delta"] == pytest.approx(2.0)
    assert drift["fraction_changed"] == pytest.approx(0.5)


def test_weight_drift_unchanged_matrix_is_zero() -> None:
    weights = np.array([[1.0, 0.0], [0.5, 2.0]])
    drift = weight_drift(weights, weights.copy())
    assert drift == {
        "mean_delta": pytest.approx(0.0),
        "mean_abs_delta": pytest.approx(0.0),
        "max_abs_delta": pytest.approx(0.0),
        "fraction_changed": pytest.approx(0.0),
    }


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (np.zeros((2, 2)), np.zeros((2, 3))),
        (np.zeros(4), np.zeros(4)),
        (np.zeros((2, 2)), np.zeros((1, 2, 2))),
        (np.array([]), np.array([])),
        (np.array([[np.nan, 0.0]]), np.array([[0.0, 0.0]])),
    ],
)
def test_weight_drift_rejects_invalid_inputs(before: object, after: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        weight_drift(before, after)  # type: ignore[arg-type]


def test_summarize_empty_raises() -> None:
    with pytest.raises(ValueError):
        summarize([])
    with pytest.raises(ValueError):
        summarize(np.array([]))


def test_summarize_single_value_has_zero_std() -> None:
    assert summarize([2.5]) == (pytest.approx(2.5), 0.0)
    assert summarize(np.array([-1.0])) == (pytest.approx(-1.0), 0.0)


def test_summarize_many_values_uses_sample_std() -> None:
    mean, std = summarize(np.array([1.0, 2.0, 3.0, 4.0]))
    assert mean == pytest.approx(2.5)
    assert std == pytest.approx(np.std([1.0, 2.0, 3.0, 4.0], ddof=1))


@pytest.mark.parametrize(
    "values",
    [np.zeros((2, 2)), [1.0, np.nan], [np.inf], 3.0],
)
def test_summarize_rejects_invalid_inputs(values: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        summarize(values)  # type: ignore[arg-type]
