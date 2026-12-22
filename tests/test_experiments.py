"""Unit and smoke tests for multi-seed experiment execution, aggregation and export."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import brian2
import numpy as np
import pytest

from src.config import (
    Condition,
    ExperimentConfig,
    LesionConfig,
    NetworkConfig,
    ProtocolConfig,
    STDPConfig,
)
from src.experiments import (
    aggregate_results,
    run_experiment_grid,
    run_single_condition,
    save_results,
)
from src.metrics import summarize


@pytest.fixture(autouse=True)
def _numpy_runtime() -> None:
    """Use Brian 2's numpy runtime so unit tests stay fast without compilation."""
    previous = brian2.prefs.codegen.target
    brian2.prefs.codegen.target = "numpy"
    try:
        yield
    finally:
        brian2.prefs.codegen.target = previous


def _small_config(condition: Condition, seed: int, *, recovery_epochs: int = 2) -> ExperimentConfig:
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
        lesion=LesionConfig(fraction=condition.lesion_fraction, target="neuron"),
        stdp=STDPConfig(enabled=condition.stdp_enabled),
        protocol=ProtocolConfig(
            dt_ms=0.5,
            encoding_duration_ms=40.0,
            cue_duration_ms=10.0,
            cue_period_ms=20.0,
            probe_window_ms=20.0,
            probe_settle_ms=10.0,
            recovery_epochs=recovery_epochs,
            recovery_epoch_ms=20.0,
        ),
    )


def test_run_grid_aggregate_and_save(tmp_path: Path) -> None:
    conditions = (
        Condition("control", lesion_fraction=0.0, stdp_enabled=False),
        Condition("lesion_stdp_30", lesion_fraction=0.3, stdp_enabled=True),
    )
    seeds = (0, 1)

    records = run_experiment_grid(
        conditions=conditions,
        seeds=seeds,
        config_builder=_small_config,
    )
    assert len(records) == len(conditions) * len(seeds)

    for record in records:
        assert len(record.baseline_recall_per_pattern) == 2
        assert len(record.post_lesion_recall_per_pattern) == 2
        assert record.post_recovery_recall_per_pattern is not None
        assert len(record.post_recovery_recall_per_pattern) == 2
        assert record.epoch_recall_scores.shape == (2,)
        assert record.epoch_firing_rates_hz.shape == (2,)
        if not record.condition.stdp_enabled:
            assert record.recovery_drift["max_abs_delta"] == 0.0
            assert record.recovery_drift["fraction_changed"] == 0.0

    summaries = aggregate_results(records)
    assert len(summaries) == 2
    ctrl_records = [r for r in records if r.condition.name == "control"]
    ctrl_summary = summaries[0]
    assert ctrl_summary.n_seeds == 2
    assert ctrl_summary.seeds == (0, 1)
    assert ctrl_summary.metrics["baseline_rate_hz"] == summarize(
        [r.baseline_rate_hz for r in ctrl_records]
    )
    assert ctrl_summary.metrics["post_recovery_recall_p0"] == summarize(
        [
            r.post_recovery_recall_per_pattern[0]
            for r in ctrl_records
            if r.post_recovery_recall_per_pattern is not None
        ]
    )

    paths = save_results(
        records,
        summaries,
        out_dir=tmp_path,
        metadata={"note": "unit-test"},
    )
    for path in paths.values():
        assert path.exists()

    with paths["per_seed_csv"].open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    assert "baseline_recall_p0" in rows[0]
    assert "recovery_mean_delta" in rows[0]

    with paths["aggregated_csv"].open(encoding="utf-8") as handle:
        agg_rows = list(csv.DictReader(handle))
    assert len(agg_rows) == 2
    assert "post_recovery_recall_mean_mean" in agg_rows[0]
    assert "post_recovery_recall_mean_std" in agg_rows[0]

    payload = json.loads(paths["results_json"].read_text(encoding="utf-8"))
    assert payload["metadata"] == {"note": "unit-test"}
    assert len(payload["per_seed"]) == 4
    assert len(payload["aggregated"]) == 2

    loaded = np.load(paths["trajectories_npz"])
    assert "control__seed_0__epoch_recall" in loaded
    assert loaded["control__seed_0__epoch_recall"].shape == (2,)


def test_run_single_condition_is_deterministic() -> None:
    condition = Condition("acute_lesion_30", lesion_fraction=0.3, stdp_enabled=False)
    cfg = _small_config(condition, seed=0)

    first = run_single_condition(condition, 0, config=cfg)
    second = run_single_condition(condition, 0, config=cfg)

    assert first.baseline_rate_hz == second.baseline_rate_hz
    assert first.baseline_recall_per_pattern == second.baseline_recall_per_pattern
    assert first.post_lesion_rate_hz == second.post_lesion_rate_hz
    assert first.post_recovery_rate_hz == second.post_recovery_rate_hz
    assert first.recovery_drift == second.recovery_drift
    assert first.recovery_drift["max_abs_delta"] == 0.0
    np.testing.assert_array_equal(first.epoch_recall_scores, second.epoch_recall_scores)
