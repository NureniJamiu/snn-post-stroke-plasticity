"""Tests for the optional progressive-degradation quick run."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import brian2
import numpy as np
import pytest

from src.config import (
    ExperimentConfig,
    LesionConfig,
    NetworkConfig,
    ProtocolConfig,
    STDPConfig,
)
from src.metrics import summarize
from src.progressive import (
    aggregate_progressive_results,
    run_progressive_degradation,
    save_progressive_results,
)

DRIFT_KEYS = {"mean_delta", "mean_abs_delta", "max_abs_delta", "fraction_changed"}


@pytest.fixture(autouse=True)
def _numpy_runtime() -> None:
    """Use Brian 2's numpy runtime so unit tests stay fast without compilation."""
    previous = brian2.prefs.codegen.target
    brian2.prefs.codegen.target = "numpy"
    try:
        yield
    finally:
        brian2.prefs.codegen.target = previous


def _small_progressive_config(seed: int, stdp_enabled: bool) -> ExperimentConfig:
    return ExperimentConfig(
        seed=seed,
        network=NetworkConfig(
            n_excitatory=40,
            n_inhibitory=10,
            n_patterns=2,
            assembly_size=5,
            p_exc_exc=0.20,
            p_exc_inh=0.20,
            p_inh_exc=0.20,
            p_inh_inh=0.20,
        ),
        lesion=LesionConfig(fraction=0.0, target="neuron"),
        stdp=STDPConfig(enabled=stdp_enabled),
        protocol=ProtocolConfig(
            dt_ms=0.2,
            encoding_duration_ms=100.0,
            cue_duration_ms=20.0,
            cue_period_ms=50.0,
            probe_window_ms=60.0,
            probe_settle_ms=20.0,
            recovery_epochs=1,
            recovery_epoch_ms=100.0,
        ),
    )


def test_progressive_run_records_metrics_and_is_deterministic() -> None:
    kwargs = {
        "seeds": (0,),
        "cumulative_fractions": (0.2, 0.4),
        "stdp_modes": (False, True),
        "config_builder": _small_progressive_config,
    }
    first = run_progressive_degradation(**kwargs)
    second = run_progressive_degradation(**kwargs)

    assert len(first) == len(second) == 2
    for first_run, second_run in zip(first, second, strict=True):
        assert first_run.seed == second_run.seed == 0
        assert first_run.stdp_enabled is second_run.stdp_enabled
        assert first_run.baseline_firing_rate_hz == second_run.baseline_firing_rate_hz
        assert first_run.baseline_recall_per_pattern == second_run.baseline_recall_per_pattern
        assert first_run.baseline_recall_mean == second_run.baseline_recall_mean
        assert len(first_run.baseline_recall_per_pattern) == 2
        assert first_run.baseline_firing_rate_hz > 0.0
        assert 0.0 <= first_run.baseline_recall_mean <= 1.0
        assert len(first_run.steps) == len(second_run.steps) == 2

        for first_step, second_step in zip(first_run.steps, second_run.steps, strict=True):
            assert first_step.cumulative_fraction == second_step.cumulative_fraction
            assert first_step.lesioned_count == second_step.lesioned_count
            assert first_step.newly_lesioned_count == second_step.newly_lesioned_count
            assert first_step.firing_rate_hz == second_step.firing_rate_hz
            assert first_step.recall_per_pattern == second_step.recall_per_pattern
            assert first_step.recall_mean == second_step.recall_mean
            assert first_step.step_drift == second_step.step_drift
            assert first_step.cumulative_drift == second_step.cumulative_drift

        off_or_on = first_run.stdp_enabled
        first_steps = first_run.steps
        assert [s.cumulative_fraction for s in first_steps] == [0.2, 0.4]
        assert [s.lesioned_count for s in first_steps] == [8, 16]
        assert [s.newly_lesioned_count for s in first_steps] == [8, 8]
        for step in first_steps:
            assert step.firing_rate_hz > 0.0
            assert len(step.recall_per_pattern) == 2
            assert 0.0 <= step.recall_mean <= 1.0
            assert set(step.step_drift) == DRIFT_KEYS
            assert set(step.cumulative_drift) == DRIFT_KEYS
            assert all(np.isfinite(value) for value in step.step_drift.values())
            assert all(np.isfinite(value) for value in step.cumulative_drift.values())
            if not off_or_on:
                assert all(value == 0.0 for value in step.step_drift.values())
                assert all(value == 0.0 for value in step.cumulative_drift.values())
        if off_or_on:
            assert first_steps[-1].cumulative_drift["max_abs_delta"] > 0.0


def test_progressive_validates_inputs_and_config_builder() -> None:
    with pytest.raises(ValueError, match="seeds"):
        run_progressive_degradation(seeds=())
    with pytest.raises(ValueError, match="cumulative_fractions"):
        run_progressive_degradation(cumulative_fractions=())
    with pytest.raises(ValueError, match="stdp_modes"):
        run_progressive_degradation(stdp_modes=())
    with pytest.raises(ValueError, match="fractions"):
        run_progressive_degradation(cumulative_fractions=(0.0, 0.2))
    with pytest.raises(ValueError, match="fractions"):
        run_progressive_degradation(cumulative_fractions=(0.2, 0.2))
    with pytest.raises(ValueError, match="fractions"):
        run_progressive_degradation(cumulative_fractions=(0.4, 0.2))

    def wrong_seed(seed: int, stdp_enabled: bool) -> ExperimentConfig:
        return _small_progressive_config(seed + 1, stdp_enabled)

    def wrong_stdp(seed: int, stdp_enabled: bool) -> ExperimentConfig:
        return _small_progressive_config(seed, not stdp_enabled)

    def no_recovery(seed: int, stdp_enabled: bool) -> ExperimentConfig:
        config = _small_progressive_config(seed, stdp_enabled)
        return ExperimentConfig(
            seed=config.seed,
            network=config.network,
            lesion=config.lesion,
            stdp=config.stdp,
            protocol=ProtocolConfig(
                dt_ms=config.protocol.dt_ms,
                encoding_duration_ms=config.protocol.encoding_duration_ms,
                cue_duration_ms=config.protocol.cue_duration_ms,
                cue_period_ms=config.protocol.cue_period_ms,
                probe_window_ms=config.protocol.probe_window_ms,
                probe_settle_ms=config.protocol.probe_settle_ms,
                recovery_epochs=0,
                recovery_epoch_ms=config.protocol.recovery_epoch_ms,
            ),
        )

    common = {
        "seeds": (0,),
        "cumulative_fractions": (0.2,),
        "stdp_modes": (False,),
    }
    with pytest.raises(ValueError, match="mismatched seed"):
        run_progressive_degradation(config_builder=wrong_seed, **common)
    with pytest.raises(ValueError, match="mismatched STDP"):
        run_progressive_degradation(config_builder=wrong_stdp, **common)
    with pytest.raises(ValueError, match="at least one recovery epoch"):
        run_progressive_degradation(config_builder=no_recovery, **common)


def test_aggregate_and_save_progressive_results(tmp_path: Path) -> None:
    runs = run_progressive_degradation(
        seeds=(0, 1),
        cumulative_fractions=(0.2, 0.4),
        stdp_modes=(False, True),
        config_builder=_small_progressive_config,
    )
    summaries = aggregate_progressive_results(runs)

    assert len(summaries) == 4
    assert [(summary.stdp_enabled, summary.cumulative_fraction) for summary in summaries] == [
        (False, 0.2),
        (False, 0.4),
        (True, 0.2),
        (True, 0.4),
    ]
    for summary in summaries:
        assert summary.n_seeds == 2
        assert summary.seeds == (0, 1)
        assert "firing_rate_hz" in summary.metrics
        assert "recall_mean" in summary.metrics
        assert "recall_p0" in summary.metrics
        assert "step_mean_abs_delta" in summary.metrics
        assert "cumulative_max_abs_delta" in summary.metrics
        group_steps = [
            step
            for run in runs
            for step in run.steps
            if step.stdp_enabled is summary.stdp_enabled
            and step.cumulative_fraction == summary.cumulative_fraction
        ]
        assert summary.metrics["recall_mean"] == summarize(
            [step.recall_mean for step in group_steps]
        )
        assert summary.metrics["cumulative_mean_delta"] == summarize(
            [step.cumulative_drift["mean_delta"] for step in group_steps]
        )

    paths = save_progressive_results(
        runs,
        summaries,
        out_dir=tmp_path,
        metadata={"note": "progressive-unit-test"},
    )
    for path in paths.values():
        assert path.exists()

    with paths["progressive_steps_csv"].open(encoding="utf-8") as handle:
        step_rows = list(csv.DictReader(handle))
    assert len(step_rows) == 8
    assert "recall_p0" in step_rows[0]
    assert "step_mean_delta" in step_rows[0]
    assert "cumulative_mean_abs_delta" in step_rows[0]

    with paths["progressive_aggregated_csv"].open(encoding="utf-8") as handle:
        agg_rows = list(csv.DictReader(handle))
    assert len(agg_rows) == 4
    assert "recall_mean_mean" in agg_rows[0]
    assert "cumulative_max_abs_delta_std" in agg_rows[0]

    payload = json.loads(paths["progressive_results_json"].read_text(encoding="utf-8"))
    assert payload["metadata"] == {"note": "progressive-unit-test"}
    assert len(payload["baselines"]) == 4
    assert len(payload["per_step"]) == 8
    assert len(payload["aggregated"]) == 4
