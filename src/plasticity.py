"""STDP plasticity and post-lesion recovery routines.

Pair-based STDP is implemented on excitatory -> excitatory synapses in
:mod:`src.network` and switched on or off through a shared 0/1 gain
(:func:`configure_stdp`). Weights are hard-clamped to
``[w_min_mV, w_max_mV]`` from :class:`src.config.STDPConfig`; inhibitory and
excitatory -> inhibitory synapses have no STDP variables and are never plastic.
With STDP disabled the gain is 0, so no weight can change at all.

The recovery phase (:func:`run_recovery`) drives stored patterns with periodic
cues, probes recall after every epoch, and records per-epoch metrics and weight
snapshots. Probes are run with plasticity paused so they measure the state
reached by the preceding epoch without further weight updates.
"""

from __future__ import annotations

from dataclasses import dataclass

import brian2
import numpy as np
from brian2 import ms

from src.config import ExperimentConfig, derive_seed
from src.metrics import pattern_overlap_score
from src.network import (
    NetworkBundle,
    ProbeResult,
    excitatory_weight_matrix,
    probe_patterns,
)


@dataclass(frozen=True)
class RecoveryEpoch:
    """Recorded state after one recovery epoch and its recall probe.

    Attributes
    ----------
    epoch:
        Zero-based epoch index.
    probe:
        :class:`src.network.ProbeResult` from probing every stored pattern after
        the epoch. Contains the evoked firing-rate matrix and spike data used
        for recovery metrics and raster plots.
    recall_scores:
        Per-pattern cosine overlap between each probe response and its target
        assembly, shape ``(n_patterns,)``.
    recall_score:
        Mean of :attr:`recall_scores` across stored patterns.
    firing_rates_hz:
        Per-pattern population mean excitatory firing rate during the probe
        window (Hz), shape ``(n_patterns,)``.
    mean_firing_rate_hz:
        Mean of :attr:`firing_rates_hz` across patterns (Hz).
    weights_ee_mV:
        Dense ``(n_excitatory, n_excitatory)`` E->E weight matrix in mV after
        the epoch and its probe, indexed ``[pre, post]``.
    """

    epoch: int
    probe: ProbeResult
    recall_scores: np.ndarray
    recall_score: float
    firing_rates_hz: np.ndarray
    mean_firing_rate_hz: float
    weights_ee_mV: np.ndarray

    @property
    def evoked_rates_hz(self) -> np.ndarray:
        """Per-pattern per-neuron evoked firing rates (Hz) from the probe."""
        return self.probe.evoked_rates_hz

    @property
    def spike_times_ms(self) -> list[np.ndarray]:
        """Excitatory probe spike times (ms) for each pattern."""
        return self.probe.spike_times_ms

    @property
    def spike_indices(self) -> list[np.ndarray]:
        """Excitatory probe neuron indices for each pattern."""
        return self.probe.spike_indices


@dataclass(frozen=True)
class RecoveryResult:
    """Result of :func:`run_recovery` across all configured epochs.

    The object is iterable/indexable over its per-epoch records and also exposes
    them as :attr:`epochs`. Weight matrices are indexed ``[pre, post]``.
    """

    epochs: tuple[RecoveryEpoch, ...]
    initial_weights_ee_mV: np.ndarray
    final_weights_ee_mV: np.ndarray
    stdp_enabled: bool

    def __len__(self) -> int:
        return len(self.epochs)

    def __iter__(self):
        return iter(self.epochs)

    def __getitem__(self, index: int | slice) -> RecoveryEpoch | tuple[RecoveryEpoch, ...]:
        return self.epochs[index]

    @property
    def records(self) -> tuple[RecoveryEpoch, ...]:
        """Alias for :attr:`epochs`."""
        return self.epochs

    @property
    def n_epochs(self) -> int:
        """Number of completed recovery epochs."""
        return len(self.epochs)

    @property
    def recall_scores(self) -> np.ndarray:
        """Per-epoch per-pattern recall overlap, shape ``(n_epochs, n_patterns)``."""
        if not self.epochs:
            return np.empty((0, 0), dtype=float)
        return np.stack([record.recall_scores for record in self.epochs])

    @property
    def mean_recall_scores(self) -> np.ndarray:
        """Mean recall overlap per epoch, shape ``(n_epochs,)``."""
        if not self.epochs:
            return np.empty(0, dtype=float)
        return np.array([record.recall_score for record in self.epochs], dtype=float)

    @property
    def firing_rates_hz(self) -> np.ndarray:
        """Per-epoch per-pattern firing rates (Hz), shape ``(n_epochs, n_patterns)``."""
        if not self.epochs:
            return np.empty((0, 0), dtype=float)
        return np.stack([record.firing_rates_hz for record in self.epochs])

    @property
    def mean_firing_rates_hz(self) -> np.ndarray:
        """Mean probe firing rate per epoch (Hz), shape ``(n_epochs,)``."""
        if not self.epochs:
            return np.empty(0, dtype=float)
        return np.array([record.mean_firing_rate_hz for record in self.epochs], dtype=float)

    @property
    def weight_snapshots(self) -> np.ndarray:
        """Stacked E->E weight snapshots, shape ``(n_epochs, n_e, n_e)`` in mV."""
        if not self.epochs:
            return np.empty((0, 0, 0), dtype=float)
        return np.stack([record.weights_ee_mV for record in self.epochs])

    @property
    def final_probe(self) -> ProbeResult | None:
        """Probe from the last epoch, or ``None`` when there are no epochs."""
        if not self.epochs:
            return None
        return self.epochs[-1].probe


def configure_stdp(network: NetworkBundle, config: ExperimentConfig) -> bool:
    """Attach or disable pair-based STDP on excitatory -> excitatory synapses.

    * When ``config.stdp.enabled`` is True, weights are potentiated for
      pre-before-post pairs and depressed for post-before-pre pairs with the
      time constants and amplitudes in :class:`src.config.STDPConfig`, clamped
      to ``[w_min_mV, w_max_mV]``. Inhibitory and excitatory -> inhibitory
      synapses are never plastic.
    * When disabled, weights must not change at all during recovery (exact
      equality, not tolerance-based).

    Returns whether plasticity is active.
    """
    synapses_ee = network.synapses_ee
    if not hasattr(synapses_ee, "stdp_gain"):
        raise ValueError("Network excitatory synapses were built without STDP support")
    enabled = bool(config.stdp.enabled)
    synapses_ee.stdp_gain = 1.0 if enabled else 0.0
    return enabled


def _run_periodic_cues(
    network: NetworkBundle,
    config: ExperimentConfig,
    duration_ms: float,
    start_cycle: int = 0,
) -> int:
    """Run periodic pattern cues for ``duration_ms``; return the next cycle index.

    Each cycle lasts ``protocol.cue_period_ms`` and drives pattern
    ``cycle % n_patterns`` at ``cue_rate_hz`` for ``cue_duration_ms`` before
    turning the cue off for the remainder. Partial final cycles are honoured.
    Timing and pattern selection are deterministic.
    """
    protocol = config.protocol
    cue_duration_ms = float(protocol.cue_duration_ms)
    cue_period_ms = float(protocol.cue_period_ms)
    remaining_ms = float(duration_ms)
    cycle = start_cycle

    network.set_cue(None)
    while remaining_ms > 1e-9:
        pattern_index = cycle % network.n_patterns
        cue_on_ms = min(cue_duration_ms, remaining_ms)
        if cue_on_ms > 0:
            network.set_cue(pattern_index)
            network.network.run(cue_on_ms * ms)
            remaining_ms -= cue_on_ms
        network.set_cue(None)
        cue_off_ms = min(cue_period_ms - cue_on_ms, remaining_ms)
        if cue_off_ms > 0:
            network.network.run(cue_off_ms * ms)
            remaining_ms -= cue_off_ms
        cycle += 1
    network.set_cue(None)
    return cycle


def _recall_scores(probe: ProbeResult, n_excitatory: int) -> np.ndarray:
    """Cosine overlap of each pattern's evoked response with its target assembly."""
    scores = np.zeros(probe.evoked_rates_hz.shape[0], dtype=float)
    for pattern_index in range(scores.size):
        target = np.zeros(n_excitatory, dtype=float)
        target[probe.pattern_assemblies[pattern_index]] = 1.0
        scores[pattern_index] = pattern_overlap_score(probe.evoked_rates_hz[pattern_index], target)
    return scores


def run_recovery(network: NetworkBundle, config: ExperimentConfig) -> RecoveryResult:
    """Run the post-lesion recovery phase with periodic cue stimulation.

    The recovery phase lasts ``protocol.recovery_epochs`` epochs of
    ``protocol.recovery_epoch_ms`` each, delivering periodic cues to the stored
    patterns. After every epoch, record a recall probe and the E->E weight
    snapshot so recovery trajectories can be plotted. With STDP disabled this
    is a time-matched control that isolates the effect of plasticity.

    Every epoch seeds Brian 2 from
    ``derive_seed(config.seed, "recovery", "epoch", epoch)``; probes use their
    own deterministic seed through :func:`src.network.probe_patterns`.
    Plasticity is paused while each probe runs so the probe measures recall
    without additionally updating weights.

    Returns a :class:`RecoveryResult` with per-epoch records (recall scores,
    firing rates, E->E weight snapshots and probe spike data).
    """
    active = configure_stdp(network, config)
    protocol = config.protocol
    n_excitatory = config.network.n_excitatory

    network.set_cue(None)
    initial_weights = excitatory_weight_matrix(network)
    records: list[RecoveryEpoch] = []
    cycle = 0

    for epoch in range(protocol.recovery_epochs):
        brian2.seed(derive_seed(config.seed, "recovery", "epoch", epoch))
        cycle = _run_periodic_cues(
            network,
            config,
            duration_ms=float(protocol.recovery_epoch_ms),
            start_cycle=cycle,
        )

        if active:
            network.synapses_ee.stdp_gain = 0.0
        try:
            probe = probe_patterns(network, config)
        finally:
            if active:
                network.synapses_ee.stdp_gain = 1.0

        weights_after = excitatory_weight_matrix(network)
        recall_scores = _recall_scores(probe, n_excitatory)
        firing_rates = np.array(probe.mean_firing_rates_hz, dtype=float, copy=True)
        records.append(
            RecoveryEpoch(
                epoch=epoch,
                probe=probe,
                recall_scores=recall_scores,
                recall_score=float(np.mean(recall_scores)),
                firing_rates_hz=firing_rates,
                mean_firing_rate_hz=float(np.mean(firing_rates)),
                weights_ee_mV=weights_after,
            )
        )

    network.set_cue(None)
    final_weights = records[-1].weights_ee_mV.copy() if records else initial_weights.copy()
    return RecoveryResult(
        epochs=tuple(records),
        initial_weights_ee_mV=initial_weights,
        final_weights_ee_mV=final_weights,
        stdp_enabled=active,
    )
