"""Optional progressive-degradation quick run.

The core experiment grid applies one acute lesion per run. This module adds a
lightweight *optional* protocol for worsening decline: starting from the same
encoded baseline network, it stacks successive 10% excitatory-lesion increments
(cumulative fractions 10% -> 50%), running one recovery epoch of periodic cues
after each increment and probing recall, firing rate and E->E weight drift.

All randomness flows from the existing seed derivation rules: the nested lesion
ordering comes from :mod:`src.lesion`, recovery epochs advance via
``derive_seed(seed, "recovery", "epoch", epoch_offset + epoch)``, probes use
:func:`src.network.probe_patterns`, and STDP off remains bit-for-bit
weight-invariant. Results are aggregated with mean +/- sample std across the
small documented seed subset in :mod:`src.config`.
"""

from __future__ import annotations

import csv
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from src.config import (
    PROGRESSIVE_LESION_FRACTIONS,
    PROGRESSIVE_SEEDS,
    PROGRESSIVE_STDP_MODES,
    RESULTS_DIR,
    ExperimentConfig,
    LesionConfig,
    progressive_config_for,
)
from src.lesion import apply_progressive_lesion, select_progressive_lesioned_neurons
from src.metrics import summarize, weight_drift
from src.network import (
    ProbeResult,
    build_network,
    encode_patterns,
    excitatory_weight_matrix,
    pattern_recall_scores,
)
from src.plasticity import run_recovery

_DRIFT_KEYS: tuple[str, ...] = (
    "mean_delta",
    "mean_abs_delta",
    "max_abs_delta",
    "fraction_changed",
)


@dataclass(frozen=True)
class ProgressiveStepRecord:
    """Metrics recorded after one cumulative progressive-lesion step."""

    seed: int
    stdp_enabled: bool
    cumulative_fraction: float
    lesioned_count: int
    newly_lesioned_count: int
    firing_rate_hz: float
    recall_per_pattern: tuple[float, ...]
    recall_mean: float
    step_drift: dict[str, float]
    cumulative_drift: dict[str, float]
    elapsed_s: float

    def to_flat_row(self) -> dict[str, Any]:
        """Return a flat dictionary suitable for CSV/JSON export."""
        row: dict[str, Any] = {
            "seed": self.seed,
            "stdp_enabled": self.stdp_enabled,
            "cumulative_fraction": self.cumulative_fraction,
            "lesioned_count": self.lesioned_count,
            "newly_lesioned_count": self.newly_lesioned_count,
            "firing_rate_hz": self.firing_rate_hz,
            "recall_mean": self.recall_mean,
        }
        for idx, score in enumerate(self.recall_per_pattern):
            row[f"recall_p{idx}"] = score
        for key in _DRIFT_KEYS:
            row[f"step_{key}"] = self.step_drift[key]
        for key in _DRIFT_KEYS:
            row[f"cumulative_{key}"] = self.cumulative_drift[key]
        row["elapsed_s"] = self.elapsed_s
        return row


@dataclass(frozen=True)
class ProgressiveRunRecord:
    """Baseline probe metrics and cumulative steps for one seed and STDP mode."""

    seed: int
    stdp_enabled: bool
    baseline_firing_rate_hz: float
    baseline_recall_per_pattern: tuple[float, ...]
    baseline_recall_mean: float
    steps: tuple[ProgressiveStepRecord, ...]
    elapsed_s: float

    def baseline_payload(self) -> dict[str, Any]:
        """Return a JSON-friendly baseline summary."""
        return {
            "seed": self.seed,
            "stdp_enabled": self.stdp_enabled,
            "firing_rate_hz": self.baseline_firing_rate_hz,
            "recall_mean": self.baseline_recall_mean,
            "recall_per_pattern": list(self.baseline_recall_per_pattern),
        }


@dataclass(frozen=True)
class AggregatedProgressiveStep:
    """Mean +/- sample std across seeds for one progressive lesion step."""

    stdp_enabled: bool
    cumulative_fraction: float
    n_seeds: int
    seeds: tuple[int, ...]
    metrics: dict[str, tuple[float, float]]

    def to_flat_row(self) -> dict[str, Any]:
        """Return a flat dictionary with ``<metric>_mean`` and ``<metric>_std`` keys."""
        row: dict[str, Any] = {
            "stdp_enabled": self.stdp_enabled,
            "cumulative_fraction": self.cumulative_fraction,
            "n_seeds": self.n_seeds,
            "seeds": " ".join(str(seed) for seed in self.seeds),
        }
        for metric_name, (mean, std) in self.metrics.items():
            row[f"{metric_name}_mean"] = mean
            row[f"{metric_name}_std"] = std
        return row


def _probe_metrics(probe: ProbeResult) -> tuple[float, tuple[float, ...], float]:
    scores = pattern_recall_scores(probe)
    return (
        float(np.mean(probe.mean_firing_rates_hz)),
        tuple(float(value) for value in scores),
        float(np.mean(scores)),
    )


def _validate_run_inputs(
    seeds: Sequence[int],
    cumulative_fractions: Sequence[float],
    stdp_modes: Sequence[bool],
) -> None:
    if not seeds:
        raise ValueError("seeds must not be empty")
    if not cumulative_fractions:
        raise ValueError("cumulative_fractions must not be empty")
    if not stdp_modes:
        raise ValueError("stdp_modes must not be empty")
    previous = 0.0
    for fraction in cumulative_fractions:
        value = float(fraction)
        if not 0.0 < value <= 1.0:
            raise ValueError("progressive cumulative fractions must lie in (0, 1]")
        if value <= previous:
            raise ValueError("progressive cumulative fractions must be strictly increasing")
        previous = value


def run_progressive_degradation(
    *,
    seeds: Sequence[int] = PROGRESSIVE_SEEDS,
    cumulative_fractions: Sequence[float] = PROGRESSIVE_LESION_FRACTIONS,
    stdp_modes: Sequence[bool] = PROGRESSIVE_STDP_MODES,
    config_builder: Callable[[int, bool], ExperimentConfig] | None = None,
    progress: bool = False,
) -> list[ProgressiveRunRecord]:
    """Run the optional stacked-lesion quick protocol across seeds and STDP modes.

    For each ``(seed, stdp_enabled)`` a fresh network is built and encoded once
    with no lesion. Each cumulative fraction then creates a step config with
    that cumulative lesion fraction, applies the nested progressive lesion
    through :func:`src.lesion.apply_progressive_lesion`, runs
    ``config.protocol.recovery_epochs`` epochs via
    :func:`src.plasticity.run_recovery` (advancing the recovery RNG stream with
    ``epoch_offset``), and records probe recall, firing rate and E->E weight
    drift. ``step_drift`` compares the matrix immediately before the step with
    the matrix after its recovery epoch; ``cumulative_drift`` compares against
    the post-encoding baseline matrix.

    The default config builder is :func:`src.config.progressive_config_for`
    (one 1 s recovery epoch per step). Callers may supply a faster
    ``config_builder(seed, stdp_enabled)`` for tests.
    """
    _validate_run_inputs(seeds, cumulative_fractions, stdp_modes)
    builder = config_builder if config_builder is not None else progressive_config_for
    runs: list[ProgressiveRunRecord] = []

    for seed in seeds:
        for stdp_enabled in stdp_modes:
            run_t0 = time.perf_counter()
            base_config = builder(seed, bool(stdp_enabled))
            if base_config.seed != seed:
                raise ValueError("config_builder returned a config with a mismatched seed")
            if base_config.stdp.enabled is not bool(stdp_enabled):
                raise ValueError("config_builder returned a config with mismatched STDP mode")
            if base_config.protocol.recovery_epochs < 1:
                raise ValueError("progressive run requires at least one recovery epoch per step")

            bundle = build_network(base_config)
            encoding = encode_patterns(bundle, base_config)
            baseline_weights = encoding.weights_ee_mV.copy()
            baseline_rate, baseline_per_pattern, baseline_mean = _probe_metrics(
                encoding.baseline_probe
            )

            steps: list[ProgressiveStepRecord] = []
            previous_selected = np.empty(0, dtype=int)
            epoch_offset = 0

            for fraction in cumulative_fractions:
                step_t0 = time.perf_counter()
                step_config = replace(
                    base_config,
                    lesion=LesionConfig(
                        fraction=float(fraction),
                        target=base_config.lesion.target,
                    ),
                )
                selected = select_progressive_lesioned_neurons(step_config)
                if not np.all(np.isin(previous_selected, selected)):
                    raise RuntimeError("progressive lesion selection must be nested")
                newly_lesioned = int(selected.size - previous_selected.size)

                weights_before_step = excitatory_weight_matrix(bundle)
                apply_progressive_lesion(bundle, step_config)
                recovery = run_recovery(bundle, step_config, epoch_offset=epoch_offset)
                if recovery.final_probe is None:
                    raise RuntimeError("recovery step did not produce a probe")
                epoch_offset += step_config.protocol.recovery_epochs

                weights_after_step = recovery.final_weights_ee_mV.copy()
                rate_hz, per_pattern, recall_mean = _probe_metrics(recovery.final_probe)
                steps.append(
                    ProgressiveStepRecord(
                        seed=seed,
                        stdp_enabled=bool(stdp_enabled),
                        cumulative_fraction=float(fraction),
                        lesioned_count=int(selected.size),
                        newly_lesioned_count=newly_lesioned,
                        firing_rate_hz=rate_hz,
                        recall_per_pattern=per_pattern,
                        recall_mean=recall_mean,
                        step_drift=weight_drift(weights_before_step, weights_after_step),
                        cumulative_drift=weight_drift(baseline_weights, weights_after_step),
                        elapsed_s=time.perf_counter() - step_t0,
                    )
                )
                previous_selected = selected

            elapsed_s = time.perf_counter() - run_t0
            runs.append(
                ProgressiveRunRecord(
                    seed=seed,
                    stdp_enabled=bool(stdp_enabled),
                    baseline_firing_rate_hz=baseline_rate,
                    baseline_recall_per_pattern=baseline_per_pattern,
                    baseline_recall_mean=baseline_mean,
                    steps=tuple(steps),
                    elapsed_s=elapsed_s,
                )
            )
            if progress:
                step_text = " ".join(
                    f"{step.cumulative_fraction:.2f}:{step.recall_mean:.3f}" for step in steps
                )
                print(
                    f"progressive seed={seed} stdp={'on' if stdp_enabled else 'off'} "
                    f"recall[{step_text}] ({elapsed_s:.1f}s)",
                    flush=True,
                )

    return runs


def aggregate_progressive_results(
    runs: Sequence[ProgressiveRunRecord],
) -> list[AggregatedProgressiveStep]:
    """Aggregate progressive steps across seeds, grouped by STDP mode and fraction."""
    if not runs:
        raise ValueError("runs must not be empty")

    grouped: dict[tuple[bool, float], list[ProgressiveStepRecord]] = {}
    for run in runs:
        for step in run.steps:
            key = (step.stdp_enabled, step.cumulative_fraction)
            grouped.setdefault(key, []).append(step)

    summaries: list[AggregatedProgressiveStep] = []
    for key in sorted(grouped):
        group = grouped[key]
        n_patterns = len(group[0].recall_per_pattern)
        metrics: dict[str, tuple[float, float]] = {
            "firing_rate_hz": summarize([step.firing_rate_hz for step in group]),
            "recall_mean": summarize([step.recall_mean for step in group]),
            "lesioned_count": summarize([step.lesioned_count for step in group]),
            "newly_lesioned_count": summarize([step.newly_lesioned_count for step in group]),
        }
        for idx in range(n_patterns):
            metrics[f"recall_p{idx}"] = summarize([step.recall_per_pattern[idx] for step in group])
        for drift_key in _DRIFT_KEYS:
            metrics[f"step_{drift_key}"] = summarize([step.step_drift[drift_key] for step in group])
        for drift_key in _DRIFT_KEYS:
            metrics[f"cumulative_{drift_key}"] = summarize(
                [step.cumulative_drift[drift_key] for step in group]
            )
        summaries.append(
            AggregatedProgressiveStep(
                stdp_enabled=key[0],
                cumulative_fraction=key[1],
                n_seeds=len(group),
                seeds=tuple(step.seed for step in group),
                metrics=metrics,
            )
        )
    return summaries


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_progressive_results(
    runs: Sequence[ProgressiveRunRecord],
    summaries: Sequence[AggregatedProgressiveStep],
    out_dir: Path = RESULTS_DIR,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Path]:
    """Save progressive per-step metrics, aggregated summaries and JSON payload."""
    if not runs:
        raise ValueError("runs must not be empty")
    if not summaries:
        raise ValueError("summaries must not be empty")

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    step_rows = [step.to_flat_row() for run in runs for step in run.steps]
    aggregated_rows = [summary.to_flat_row() for summary in summaries]

    steps_csv = target_dir / "progressive_steps.csv"
    aggregated_csv = target_dir / "progressive_aggregated.csv"
    results_json = target_dir / "progressive_results.json"

    _write_csv(steps_csv, step_rows)
    _write_csv(aggregated_csv, aggregated_rows)

    payload: dict[str, Any] = {
        "metadata": dict(metadata) if metadata is not None else {},
        "baselines": [run.baseline_payload() for run in runs],
        "per_step": step_rows,
        "aggregated": aggregated_rows,
    }
    results_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return {
        "progressive_steps_csv": steps_csv,
        "progressive_aggregated_csv": aggregated_csv,
        "progressive_results_json": results_json,
    }
