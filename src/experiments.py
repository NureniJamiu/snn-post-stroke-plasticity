"""Multi-seed experiment runner, aggregation and result export."""

from __future__ import annotations

import csv
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.config import (
    MVP_CONDITIONS,
    RESULTS_DIR,
    SEEDS,
    Condition,
    ExperimentConfig,
    config_for,
)
from src.lesion import apply_lesion
from src.metrics import summarize, weight_drift
from src.network import (
    ProbeResult,
    build_network,
    encode_patterns,
    excitatory_weight_matrix,
    pattern_recall_scores,
    probe_patterns,
)
from src.plasticity import RecoveryResult, run_recovery

DRIFT_KEYS: tuple[str, ...] = (
    "mean_delta",
    "mean_abs_delta",
    "max_abs_delta",
    "fraction_changed",
)


@dataclass(frozen=True)
class ConditionRunRecord:
    """Per-seed metrics and recovery trajectories for one condition."""

    condition: Condition
    seed: int
    baseline_rate_hz: float
    baseline_recall_per_pattern: tuple[float, ...]
    baseline_recall_mean: float
    post_lesion_rate_hz: float
    post_lesion_recall_per_pattern: tuple[float, ...]
    post_lesion_recall_mean: float
    post_recovery_rate_hz: float | None
    post_recovery_recall_per_pattern: tuple[float, ...] | None
    post_recovery_recall_mean: float | None
    acute_drift: dict[str, float]
    recovery_drift: dict[str, float]
    epoch_recall_scores: np.ndarray
    epoch_firing_rates_hz: np.ndarray
    elapsed_s: float

    def to_flat_row(self) -> dict[str, Any]:
        """Return a flat dictionary suitable for CSV/JSON export."""
        row: dict[str, Any] = {
            "condition": self.condition.name,
            "lesion_fraction": self.condition.lesion_fraction,
            "stdp_enabled": self.condition.stdp_enabled,
            "seed": self.seed,
            "baseline_rate_hz": self.baseline_rate_hz,
            "baseline_recall_mean": self.baseline_recall_mean,
            "post_lesion_rate_hz": self.post_lesion_rate_hz,
            "post_lesion_recall_mean": self.post_lesion_recall_mean,
            "post_recovery_rate_hz": self.post_recovery_rate_hz,
            "post_recovery_recall_mean": self.post_recovery_recall_mean,
        }
        for idx, score in enumerate(self.baseline_recall_per_pattern):
            row[f"baseline_recall_p{idx}"] = score
        for idx, score in enumerate(self.post_lesion_recall_per_pattern):
            row[f"post_lesion_recall_p{idx}"] = score
        if self.post_recovery_recall_per_pattern is not None:
            for idx, score in enumerate(self.post_recovery_recall_per_pattern):
                row[f"post_recovery_recall_p{idx}"] = score
        else:
            for idx in range(len(self.baseline_recall_per_pattern)):
                row[f"post_recovery_recall_p{idx}"] = None
        for key in DRIFT_KEYS:
            row[f"acute_{key}"] = self.acute_drift[key]
        for key in DRIFT_KEYS:
            row[f"recovery_{key}"] = self.recovery_drift[key]
        row["elapsed_s"] = self.elapsed_s
        return row


@dataclass(frozen=True)
class AggregatedConditionSummary:
    """Mean +/- sample std across seeds for one condition."""

    condition: Condition
    n_seeds: int
    seeds: tuple[int, ...]
    metrics: dict[str, tuple[float, float]]

    def to_flat_row(self) -> dict[str, Any]:
        """Return a flat dictionary with ``<metric>_mean`` and ``<metric>_std`` keys."""
        row: dict[str, Any] = {
            "condition": self.condition.name,
            "lesion_fraction": self.condition.lesion_fraction,
            "stdp_enabled": self.condition.stdp_enabled,
            "n_seeds": self.n_seeds,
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


def record_from_run(
    *,
    condition: Condition,
    seed: int,
    baseline_probe: ProbeResult,
    post_lesion_probe: ProbeResult,
    recovery: RecoveryResult,
    weights_before_lesion: np.ndarray,
    weights_post_lesion: np.ndarray,
    elapsed_s: float = 0.0,
) -> ConditionRunRecord:
    """Build a :class:`ConditionRunRecord` from completed phase outputs."""
    base_rate, base_per_pattern, base_mean = _probe_metrics(baseline_probe)
    lesion_rate, lesion_per_pattern, lesion_mean = _probe_metrics(post_lesion_probe)
    final_probe = recovery.final_probe
    if final_probe is not None:
        rec_rate, rec_per_pattern, rec_mean = _probe_metrics(final_probe)
    else:
        rec_rate, rec_per_pattern, rec_mean = None, None, None

    return ConditionRunRecord(
        condition=condition,
        seed=seed,
        baseline_rate_hz=base_rate,
        baseline_recall_per_pattern=base_per_pattern,
        baseline_recall_mean=base_mean,
        post_lesion_rate_hz=lesion_rate,
        post_lesion_recall_per_pattern=lesion_per_pattern,
        post_recovery_rate_hz=rec_rate,
        post_recovery_recall_per_pattern=rec_per_pattern,
        post_recovery_recall_mean=rec_mean,
        post_lesion_recall_mean=lesion_mean,
        acute_drift=weight_drift(weights_before_lesion, weights_post_lesion),
        recovery_drift=weight_drift(weights_post_lesion, recovery.final_weights_ee_mV),
        epoch_recall_scores=np.array(recovery.mean_recall_scores, dtype=float, copy=True),
        epoch_firing_rates_hz=np.array(recovery.mean_firing_rates_hz, dtype=float, copy=True),
        elapsed_s=float(elapsed_s),
    )


def run_single_condition(
    condition: Condition,
    seed: int,
    *,
    config: ExperimentConfig | None = None,
) -> ConditionRunRecord:
    """Build, encode, probe, lesion, probe and recover one condition for one seed."""
    resolved = config if config is not None else config_for(condition, seed)
    t0 = time.perf_counter()

    bundle = build_network(resolved)
    encoding = encode_patterns(bundle, resolved)
    weights_before_lesion = excitatory_weight_matrix(bundle)
    apply_lesion(bundle, resolved)
    weights_post_lesion = excitatory_weight_matrix(bundle)
    post_lesion_probe = probe_patterns(bundle, resolved)
    recovery = run_recovery(bundle, resolved)

    elapsed_s = time.perf_counter() - t0
    return record_from_run(
        condition=condition,
        seed=resolved.seed,
        baseline_probe=encoding.baseline_probe,
        post_lesion_probe=post_lesion_probe,
        recovery=recovery,
        weights_before_lesion=weights_before_lesion,
        weights_post_lesion=weights_post_lesion,
        elapsed_s=elapsed_s,
    )


def run_experiment_grid(
    conditions: Sequence[Condition] = MVP_CONDITIONS,
    seeds: Sequence[int] = SEEDS,
    *,
    precomputed: Mapping[tuple[str, int], ConditionRunRecord] | None = None,
    config_builder: Any | None = None,
    progress: bool = False,
) -> list[ConditionRunRecord]:
    """Run every ``(condition, seed)`` pair and return per-seed records.

    ``precomputed`` optionally supplies already-executed records keyed by
    ``(condition.name, seed)`` so callers such as the notebook do not repeat
    a seed that was just run in an earlier section.
    """
    if not conditions:
        raise ValueError("conditions must not be empty")
    if not seeds:
        raise ValueError("seeds must not be empty")

    cached = precomputed or {}
    records: list[ConditionRunRecord] = []
    total = len(seeds) * len(conditions)
    index = 0

    for seed in seeds:
        for condition in conditions:
            index += 1
            key = (condition.name, seed)
            if key in cached:
                record = cached[key]
                if progress:
                    print(
                        f"[{index:>2}/{total}] seed={seed} {condition.name:<16} (reused prior run)"
                    )
            else:
                cfg = (
                    config_builder(condition, seed)
                    if config_builder is not None
                    else config_for(condition, seed)
                )
                record = run_single_condition(condition, seed, config=cfg)
                if progress:
                    rec_str = (
                        f"{record.post_recovery_recall_mean:.3f}"
                        if record.post_recovery_recall_mean is not None
                        else "n/a"
                    )
                    print(
                        f"[{index:>2}/{total}] seed={seed} {condition.name:<16} "
                        f"base={record.baseline_recall_mean:.3f} -> "
                        f"lesion={record.post_lesion_recall_mean:.3f} -> "
                        f"recovery={rec_str} ({record.elapsed_s:.1f}s)"
                    )
            records.append(record)
    return records


def aggregate_results(
    records: Sequence[ConditionRunRecord],
) -> list[AggregatedConditionSummary]:
    """Aggregate per-seed records into mean +/- sample std per condition."""
    if not records:
        raise ValueError("records must not be empty")

    grouped: dict[str, list[ConditionRunRecord]] = {}
    order: list[str] = []
    for record in records:
        name = record.condition.name
        if name not in grouped:
            grouped[name] = []
            order.append(name)
        grouped[name].append(record)

    summaries: list[AggregatedConditionSummary] = []
    for name in order:
        group = grouped[name]
        condition = group[0].condition
        n_patterns = len(group[0].baseline_recall_per_pattern)
        metrics: dict[str, tuple[float, float]] = {
            "baseline_rate_hz": summarize([r.baseline_rate_hz for r in group]),
            "baseline_recall_mean": summarize([r.baseline_recall_mean for r in group]),
            "post_lesion_rate_hz": summarize([r.post_lesion_rate_hz for r in group]),
            "post_lesion_recall_mean": summarize([r.post_lesion_recall_mean for r in group]),
        }
        for idx in range(n_patterns):
            metrics[f"baseline_recall_p{idx}"] = summarize(
                [r.baseline_recall_per_pattern[idx] for r in group]
            )
            metrics[f"post_lesion_recall_p{idx}"] = summarize(
                [r.post_lesion_recall_per_pattern[idx] for r in group]
            )

        rec_rates = [r.post_recovery_rate_hz for r in group if r.post_recovery_rate_hz is not None]
        if len(rec_rates) == len(group):
            metrics["post_recovery_rate_hz"] = summarize(rec_rates)
            metrics["post_recovery_recall_mean"] = summarize(
                [
                    r.post_recovery_recall_mean
                    for r in group
                    if r.post_recovery_recall_mean is not None
                ]
            )
            for idx in range(n_patterns):
                metrics[f"post_recovery_recall_p{idx}"] = summarize(
                    [
                        r.post_recovery_recall_per_pattern[idx]
                        for r in group
                        if r.post_recovery_recall_per_pattern is not None
                    ]
                )

        for key in DRIFT_KEYS:
            metrics[f"acute_{key}"] = summarize([r.acute_drift[key] for r in group])
        for key in DRIFT_KEYS:
            metrics[f"recovery_{key}"] = summarize([r.recovery_drift[key] for r in group])

        summaries.append(
            AggregatedConditionSummary(
                condition=condition,
                n_seeds=len(group),
                seeds=tuple(r.seed for r in group),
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


def save_results(
    records: Sequence[ConditionRunRecord],
    summaries: Sequence[AggregatedConditionSummary],
    out_dir: Path = RESULTS_DIR,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Path]:
    """Save raw per-seed metrics, aggregated mean +/- std and trajectories."""
    if not records:
        raise ValueError("records must not be empty")
    if not summaries:
        raise ValueError("summaries must not be empty")

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    per_seed_rows = [record.to_flat_row() for record in records]
    aggregated_rows = [summary.to_flat_row() for summary in summaries]

    per_seed_csv = target_dir / "per_seed_metrics.csv"
    aggregated_csv = target_dir / "aggregated_metrics.csv"
    results_json = target_dir / "experiment_results.json"
    trajectories_npz = target_dir / "recovery_trajectories.npz"

    _write_csv(per_seed_csv, per_seed_rows)
    _write_csv(aggregated_csv, aggregated_rows)

    payload: dict[str, Any] = {
        "metadata": dict(metadata) if metadata is not None else {},
        "per_seed": per_seed_rows,
        "aggregated": aggregated_rows,
    }
    results_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    arrays: dict[str, np.ndarray] = {}
    for record in records:
        prefix = f"{record.condition.name}__seed_{record.seed}"
        arrays[f"{prefix}__epoch_recall"] = record.epoch_recall_scores
        arrays[f"{prefix}__epoch_rate_hz"] = record.epoch_firing_rates_hz
    np.savez_compressed(trajectories_npz, **arrays)

    return {
        "per_seed_csv": per_seed_csv,
        "aggregated_csv": aggregated_csv,
        "results_json": results_json,
        "trajectories_npz": trajectories_npz,
    }
