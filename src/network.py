"""Recurrent LIF network builder and pattern-encoding routines."""

from __future__ import annotations

from dataclasses import dataclass

import brian2
import numpy as np
from brian2 import (
    Clock,
    Hz,
    Network,
    NeuronGroup,
    PoissonGroup,
    SpikeMonitor,
    Synapses,
    ms,
    mV,
)

from src.config import ExperimentConfig, STDPConfig, derive_seed
from src.metrics import pattern_overlap_score

#: LIF membrane equation with current-based delta input (see build_network).
_NEURON_EQS = """
dv/dt = (v_rest - v) / tau_mem : volt (unless refractory)
silenced : boolean
"""

#: Excitatory -> excitatory synapse model with gated pair-based STDP.
#: ``stdp_gain`` is a shared 0/1 switch set by :func:`src.plasticity.configure_stdp`;
#: ``stdp_mask`` keeps non-plastic synapses (including lesioned ones) fixed.
_STDP_SYNAPSE_MODEL = """
w : volt
dapre/dt = -apre / tau_pre : 1 (event-driven)
dapost/dt = -apost / tau_post : 1 (event-driven)
stdp_gain : 1 (shared)
stdp_mask : 1
"""

_STDP_ON_PRE = """
v_post += w
w = w + stdp_gain * stdp_mask * (clip(w - a_minus * apost, w_min, w_max) - w)
apre += stdp_gain
"""

_STDP_ON_POST = """
w = w + stdp_gain * stdp_mask * (clip(w + a_plus * apre, w_min, w_max) - w)
apost += stdp_gain
"""


@dataclass
class NetworkBundle:
    """Brian 2 objects and metadata that make up one simulated network.

    Attributes
    ----------
    config:
        The :class:`ExperimentConfig` used to build the network.
    clock:
        Shared Brian 2 clock whose ``dt`` comes from ``config.protocol.dt_ms``.
    excitatory, inhibitory:
        LIF neuron groups. Both expose a ``silenced`` boolean variable (initially
        ``False``) that gates threshold crossing, so a neuron-target lesion can
        hold selected excitatory neurons silent without touching the rest.
    synapses_ee, synapses_ei, synapses_ie, synapses_ii:
        Recurrent synapse populations. ``w`` is the postsynaptic voltage jump
        per presynaptic spike, initialised from the configured weight.
        ``synapses_ee`` additionally exposes ``stdp_gain`` (shared 0/1 switch,
        initially 0) and per-synapse ``stdp_mask`` (1 for plastic synapses, 0
        for removed/lesioned ones) consumed by :mod:`src.plasticity`.
    background:
        Poisson group of size ``n_excitatory + n_inhibitory`` driving every
        neuron at ``config.network.background_rate_hz``.
    background_to_exc, background_to_inh:
        One-to-one background synapses onto the two populations.
    cue:
        Poisson group of size ``n_excitatory`` projecting one-to-one onto the
        excitatory population. It is silent until :meth:`set_cue` is called.
    cue_to_exc:
        One-to-one cue synapses.
    pattern_assemblies:
        Integer array of shape ``(n_patterns, assembly_size)`` holding disjoint
        excitatory neuron indices for each stored pattern.
    exc_monitor, inh_monitor:
        Spike monitors on the excitatory and inhibitory populations.
    network:
        The explicit :class:`brian2.Network` containing every object above.
    """

    config: ExperimentConfig
    clock: Clock
    excitatory: NeuronGroup
    inhibitory: NeuronGroup
    synapses_ee: Synapses
    synapses_ei: Synapses
    synapses_ie: Synapses
    synapses_ii: Synapses
    background: PoissonGroup
    background_to_exc: Synapses
    background_to_inh: Synapses
    cue: PoissonGroup
    cue_to_exc: Synapses
    pattern_assemblies: np.ndarray
    exc_monitor: SpikeMonitor
    inh_monitor: SpikeMonitor
    network: Network

    @property
    def n_patterns(self) -> int:
        """Number of stored pattern assemblies."""
        return int(self.pattern_assemblies.shape[0])

    def set_cue(self, pattern_index: int | None) -> None:
        """Direct cue input to one stored pattern's assembly, or turn it off.

        Parameters
        ----------
        pattern_index:
            Row of :attr:`pattern_assemblies` to drive at
            ``config.network.cue_rate_hz``; ``None`` sets every cue rate to 0.
            The caller controls the duration by calling ``set_cue(None)``
            after ``config.protocol.cue_duration_ms``.
        """
        self.cue.rates[:] = 0 * Hz
        if pattern_index is None:
            return
        if not 0 <= pattern_index < self.n_patterns:
            raise IndexError(
                f"pattern_index {pattern_index} out of range for {self.n_patterns} patterns"
            )
        self.cue.rates[self.pattern_assemblies[pattern_index]] = (
            self.config.network.cue_rate_hz * Hz
        )


def _connectivity(
    *,
    n_pre: int,
    n_post: int,
    probability: float,
    seed: int,
    no_self: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw a sparse random connectivity mask, excluding self-connections."""
    rng = np.random.default_rng(seed)
    mask = rng.random((n_post, n_pre)) < probability
    if no_self:
        np.fill_diagonal(mask, False)
    post_idx, pre_idx = np.nonzero(mask)
    return pre_idx, post_idx


def _recurrent_synapses(
    *,
    name: str,
    source: NeuronGroup,
    target: NeuronGroup,
    probability: float,
    seed: int,
    weight_mV: float,
    clock: Clock,
    no_self: bool,
    stdp: STDPConfig | None = None,
) -> Synapses:
    """Create one recurrent synapse population with uniform initial weights."""
    pre_idx, post_idx = _connectivity(
        n_pre=source.N,
        n_post=target.N,
        probability=probability,
        seed=seed,
        no_self=no_self,
    )
    if stdp is None:
        synapses = Synapses(
            source,
            target,
            model="w : volt",
            on_pre="v_post += w",
            clock=clock,
            name=name,
        )
    else:
        namespace = {
            "tau_pre": stdp.tau_pre_ms * ms,
            "tau_post": stdp.tau_post_ms * ms,
            "a_plus": stdp.a_plus_mV * mV,
            "a_minus": stdp.a_minus_mV * mV,
            "w_min": stdp.w_min_mV * mV,
            "w_max": stdp.w_max_mV * mV,
        }
        synapses = Synapses(
            source,
            target,
            model=_STDP_SYNAPSE_MODEL,
            on_pre=_STDP_ON_PRE,
            on_post=_STDP_ON_POST,
            namespace=namespace,
            clock=clock,
            name=name,
        )
    synapses.connect(i=pre_idx, j=post_idx)
    synapses.w = weight_mV * mV
    if stdp is not None:
        synapses.stdp_gain = 0.0
        synapses.stdp_mask = 1.0
    return synapses


def _assign_patterns(
    *, n_excitatory: int, n_patterns: int, assembly_size: int, seed: int
) -> np.ndarray:
    """Assign disjoint excitatory assemblies from a seeded permutation."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_excitatory)
    assemblies = order[: n_patterns * assembly_size].reshape(n_patterns, assembly_size)
    return np.sort(assemblies, axis=1)


def build_network(config: ExperimentConfig) -> NetworkBundle:
    """Build the recurrent LIF network described by ``config``.

    The network has ``n_excitatory`` and ``n_inhibitory`` leaky integrate-and-
    fire neurons with current-based delta synapses: each presynaptic spike adds
    the synaptic weight (in mV) directly to the postsynaptic membrane potential.
    Recurrent connectivity is sparse and random, with no self-connections,
    drawn from ``derive_seed(config.seed, "connectivity", tag)`` for tags
    ``"ee"``, ``"ei"``, ``"ie"`` and ``"ii"``. Stored patterns are disjoint
    excitatory assemblies drawn from ``derive_seed(config.seed, "patterns")``.

    Every neuron receives independent background Poisson input at
    ``config.network.background_rate_hz`` with weight
    ``config.network.background_weight_mV``. A separate silent cue Poisson
    group projects one-to-one onto the excitatory population; call
    :meth:`NetworkBundle.set_cue` to drive a selected stored assembly at
    ``config.network.cue_rate_hz`` with weight ``config.network.cue_weight_mV``.

    Brian 2's random seed is set from ``derive_seed(config.seed, "network")`` at
    build time. Callers that simulate the returned bundle should re-seed Brian 2
    explicitly before each run if they need run-to-run reproducibility of the
    Poisson inputs.

    Returns
    -------
    NetworkBundle
        The Brian 2 objects, pattern assemblies and explicit ``Network``.

    Notes
    -----
    Every Brian object gets an explicit, build-independent name. Brian 2 breaks
    scheduling-order ties by object name, so auto-generated names (which change
    as more objects are created in a process) would otherwise reorder the two
    Poisson groups between builds and make their random streams differ.
    """
    brian2.seed(derive_seed(config.seed, "network"))
    net_cfg = config.network
    clock = Clock(dt=config.protocol.dt_ms * ms, name="network_clock")

    namespace = {
        "v_rest": net_cfg.v_rest_mV * mV,
        "tau_mem": net_cfg.tau_mem_ms * ms,
        "v_threshold": net_cfg.v_threshold_mV * mV,
        "v_reset": net_cfg.v_reset_mV * mV,
    }
    neuron_kwargs = {
        "threshold": "v > v_threshold and not silenced",
        "reset": "v = v_reset",
        "refractory": net_cfg.refractory_ms * ms,
        "namespace": namespace,
        "clock": clock,
        "method": "exact",
    }
    excitatory = NeuronGroup(net_cfg.n_excitatory, _NEURON_EQS, name="excitatory", **neuron_kwargs)
    inhibitory = NeuronGroup(net_cfg.n_inhibitory, _NEURON_EQS, name="inhibitory", **neuron_kwargs)
    excitatory.v = net_cfg.v_rest_mV * mV
    inhibitory.v = net_cfg.v_rest_mV * mV

    synapses_ee = _recurrent_synapses(
        name="synapses_ee",
        source=excitatory,
        target=excitatory,
        probability=net_cfg.p_exc_exc,
        seed=derive_seed(config.seed, "connectivity", "ee"),
        weight_mV=net_cfg.w_exc_mV,
        clock=clock,
        no_self=True,
        stdp=config.stdp,
    )
    synapses_ei = _recurrent_synapses(
        name="synapses_ei",
        source=excitatory,
        target=inhibitory,
        probability=net_cfg.p_exc_inh,
        seed=derive_seed(config.seed, "connectivity", "ei"),
        weight_mV=net_cfg.w_exc_mV,
        clock=clock,
        no_self=False,
    )
    synapses_ie = _recurrent_synapses(
        name="synapses_ie",
        source=inhibitory,
        target=excitatory,
        probability=net_cfg.p_inh_exc,
        seed=derive_seed(config.seed, "connectivity", "ie"),
        weight_mV=net_cfg.w_inh_mV,
        clock=clock,
        no_self=False,
    )
    synapses_ii = _recurrent_synapses(
        name="synapses_ii",
        source=inhibitory,
        target=inhibitory,
        probability=net_cfg.p_inh_inh,
        seed=derive_seed(config.seed, "connectivity", "ii"),
        weight_mV=net_cfg.w_inh_mV,
        clock=clock,
        no_self=True,
    )

    # Background indices are 0..n_excitatory-1 for excitatory neurons and
    # n_excitatory..n_total-1 for inhibitory neurons.
    n_e = net_cfg.n_excitatory
    n_i = net_cfg.n_inhibitory
    background = PoissonGroup(
        net_cfg.n_total,
        rates=net_cfg.background_rate_hz * Hz,
        clock=clock,
        name="background",
    )
    background_to_exc = Synapses(
        background,
        excitatory,
        model="w : volt",
        on_pre="v_post += w",
        clock=clock,
        name="background_to_exc",
    )
    background_to_exc.connect(i=np.arange(n_e), j=np.arange(n_e))
    background_to_exc.w = net_cfg.background_weight_mV * mV
    background_to_inh = Synapses(
        background,
        inhibitory,
        model="w : volt",
        on_pre="v_post += w",
        clock=clock,
        name="background_to_inh",
    )
    background_to_inh.connect(i=np.arange(n_e, n_e + n_i), j=np.arange(n_i))
    background_to_inh.w = net_cfg.background_weight_mV * mV

    cue = PoissonGroup(n_e, rates=0 * Hz, clock=clock, name="cue")
    cue_to_exc = Synapses(
        cue,
        excitatory,
        model="w : volt",
        on_pre="v_post += w",
        clock=clock,
        name="cue_to_exc",
    )
    cue_to_exc.connect(i=np.arange(n_e), j=np.arange(n_e))
    cue_to_exc.w = net_cfg.cue_weight_mV * mV

    pattern_assemblies = _assign_patterns(
        n_excitatory=n_e,
        n_patterns=net_cfg.n_patterns,
        assembly_size=net_cfg.assembly_size,
        seed=derive_seed(config.seed, "patterns"),
    )

    exc_monitor = SpikeMonitor(excitatory, name="exc_monitor")
    inh_monitor = SpikeMonitor(inhibitory, name="inh_monitor")

    network = Network(
        excitatory,
        inhibitory,
        synapses_ee,
        synapses_ei,
        synapses_ie,
        synapses_ii,
        background,
        background_to_exc,
        background_to_inh,
        cue,
        cue_to_exc,
        exc_monitor,
        inh_monitor,
        name="network",
    )

    return NetworkBundle(
        config=config,
        clock=clock,
        excitatory=excitatory,
        inhibitory=inhibitory,
        synapses_ee=synapses_ee,
        synapses_ei=synapses_ei,
        synapses_ie=synapses_ie,
        synapses_ii=synapses_ii,
        background=background,
        background_to_exc=background_to_exc,
        background_to_inh=background_to_inh,
        cue=cue,
        cue_to_exc=cue_to_exc,
        pattern_assemblies=pattern_assemblies,
        exc_monitor=exc_monitor,
        inh_monitor=inh_monitor,
        network=network,
    )


@dataclass(frozen=True)
class ProbeResult:
    """Per-pattern evoked responses recorded by :func:`probe_patterns`.

    Attributes
    ----------
    evoked_rates_hz:
        Array of shape ``(n_patterns, n_excitatory)`` holding each excitatory
        neuron's mean firing rate (Hz) over the probe window after cueing the
        corresponding stored pattern.
    mean_firing_rates_hz:
        Array of shape ``(n_patterns,)`` with the population mean across
        excitatory neurons for each pattern probe.
    spike_times_ms, spike_indices:
        Lists with one entry per pattern. Entry ``k`` contains the times (ms)
        and excitatory neuron indices of spikes recorded during pattern
        ``k``'s probe window, suitable for raster plots and metric checks.
    probe_window_ms:
        Length in milliseconds of the measurement window after cue onset.
    pattern_assemblies:
        Copy of the disjoint excitatory assembly indices of shape
        ``(n_patterns, assembly_size)``.
    """

    evoked_rates_hz: np.ndarray
    mean_firing_rates_hz: np.ndarray
    spike_times_ms: list[np.ndarray]
    spike_indices: list[np.ndarray]
    probe_window_ms: float
    pattern_assemblies: np.ndarray


@dataclass(frozen=True)
class EncodingSnapshot:
    """Baseline state captured after the encoding phase.

    Attributes
    ----------
    weights_ee_mV:
        Dense ``(n_excitatory, n_excitatory)`` excitatory-to-excitatory weight
        matrix in millivolts, indexed ``[presynaptic, postsynaptic]``.
    baseline_probe:
        Baseline :class:`ProbeResult` obtained immediately after encoding.
    """

    weights_ee_mV: np.ndarray
    baseline_probe: ProbeResult


def excitatory_weight_matrix(network: NetworkBundle) -> np.ndarray:
    """Return the dense E->E weight matrix in mV, indexed ``[pre, post]``.

    Missing synapses are zero; existing synapses carry ``synapses_ee.w`` in mV.
    Rows therefore correspond to presynaptic (outgoing) neurons, so a
    synapse-target lesion zeroes the affected rows.
    """
    n_excitatory = network.config.network.n_excitatory
    weights = np.zeros((n_excitatory, n_excitatory), dtype=float)
    pre = np.asarray(network.synapses_ee.i)
    post = np.asarray(network.synapses_ee.j)
    weights[pre, post] = np.asarray(network.synapses_ee.w / mV)
    return weights


def _recorded_spikes(network: NetworkBundle) -> tuple[np.ndarray, np.ndarray]:
    """Return the excitatory monitor's spike times (ms) and indices as copies."""
    return (
        np.array(network.exc_monitor.t / ms, dtype=float, copy=True),
        np.array(network.exc_monitor.i, dtype=int, copy=True),
    )


def probe_patterns(network: NetworkBundle, config: ExperimentConfig) -> ProbeResult:
    """Cue each stored pattern in turn and record the evoked network response.

    Probe timing is identical for every call (baseline, post-lesion and
    post-recovery): for each pattern ``k`` in order,

    1. set the cue on pattern ``k``'s assembly and run for
       ``min(cue_duration_ms, probe_window_ms)``;
    2. if the cue is shorter than the probe window, turn the cue off and run
       the rest of the probe window;
    3. collect excitatory spikes in ``[cue onset, cue onset + probe_window_ms)``
       and convert per-neuron counts to Hz over ``probe_window_ms``;
    4. turn the cue off and run for ``probe_settle_ms`` before the next
       pattern.

    No spikes from the settle period are counted in the response. Brian 2 is
    re-seeded from ``derive_seed(config.seed, "probe")`` at the start of every
    call so repeated probes from equivalent network states are deterministic.
    """
    brian2.seed(derive_seed(config.seed, "probe"))
    protocol = config.protocol
    n_excitatory = config.network.n_excitatory
    probe_window_ms = float(protocol.probe_window_ms)
    cue_on_ms = min(float(protocol.cue_duration_ms), probe_window_ms)
    cue_off_ms = probe_window_ms - cue_on_ms
    settle_ms = float(protocol.probe_settle_ms)

    evoked_rates = np.zeros((network.n_patterns, n_excitatory), dtype=float)
    mean_rates = np.zeros(network.n_patterns, dtype=float)
    spike_times: list[np.ndarray] = []
    spike_indices: list[np.ndarray] = []

    for pattern_index in range(network.n_patterns):
        count_before = len(network.exc_monitor.t)
        network.set_cue(pattern_index)
        network.network.run(cue_on_ms * ms)
        if cue_off_ms > 0:
            network.set_cue(None)
            network.network.run(cue_off_ms * ms)

        times, indices = _recorded_spikes(network)
        window_times = times[count_before:]
        window_indices = indices[count_before:]
        counts = np.bincount(window_indices, minlength=n_excitatory)
        pattern_rates = counts.astype(float) / (probe_window_ms / 1000.0)
        evoked_rates[pattern_index] = pattern_rates
        mean_rates[pattern_index] = float(np.mean(pattern_rates))
        spike_times.append(window_times)
        spike_indices.append(window_indices)

        network.set_cue(None)
        if settle_ms > 0:
            network.network.run(settle_ms * ms)

    return ProbeResult(
        evoked_rates_hz=evoked_rates,
        mean_firing_rates_hz=mean_rates,
        spike_times_ms=spike_times,
        spike_indices=spike_indices,
        probe_window_ms=probe_window_ms,
        pattern_assemblies=network.pattern_assemblies.copy(),
    )


def pattern_recall_scores(probe: ProbeResult) -> np.ndarray:
    """Return each pattern's cosine overlap with its target assembly.

    Parameters
    ----------
    probe:
        A :class:`ProbeResult` containing one evoked response per stored pattern
        and the matching pattern assemblies.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(n_patterns,)`` with the cosine similarity between each
        pattern's per-neuron evoked response and its binary target assembly.
        Values lie in ``[0, 1]`` (see :func:`src.metrics.pattern_overlap_score`).
    """
    n_patterns = probe.evoked_rates_hz.shape[0]
    n_excitatory = probe.evoked_rates_hz.shape[1]
    scores = np.zeros(n_patterns, dtype=float)
    for pattern_index in range(n_patterns):
        target = np.zeros(n_excitatory, dtype=float)
        target[probe.pattern_assemblies[pattern_index]] = 1.0
        scores[pattern_index] = pattern_overlap_score(probe.evoked_rates_hz[pattern_index], target)
    return scores


def encode_patterns(network: NetworkBundle, config: ExperimentConfig) -> EncodingSnapshot:
    """Run the encoding phase: cycle cues through every stored pattern.

    The network is simulated for ``protocol.encoding_duration_ms``. Each
    ``protocol.cue_period_ms`` cycle drives pattern ``cycle % n_patterns`` for
    ``protocol.cue_duration_ms`` and leaves the cue off for the remainder of
    the cycle; partial final cycles are honoured. Brian 2 is re-seeded from
    ``derive_seed(config.seed, "encoding")`` at the start of encoding.

    Returns an :class:`EncodingSnapshot` containing the dense E->E weight
    matrix in mV and the baseline :class:`ProbeResult` from
    :func:`probe_patterns` (identical probe timing for every later phase).
    """
    brian2.seed(derive_seed(config.seed, "encoding"))
    protocol = config.protocol
    total_ms = float(protocol.encoding_duration_ms)
    cue_duration_ms = float(protocol.cue_duration_ms)
    cue_period_ms = float(protocol.cue_period_ms)
    elapsed_ms = 0.0
    cycle = 0

    network.set_cue(None)
    while elapsed_ms < total_ms - 1e-9:
        remaining_ms = total_ms - elapsed_ms
        cycle_start_offset = 0.0
        pattern_index = cycle % network.n_patterns
        cue_on_ms = min(cue_duration_ms, cue_period_ms, remaining_ms)
        if cue_on_ms > 0:
            network.set_cue(pattern_index)
            network.network.run(cue_on_ms * ms)
            elapsed_ms += cue_on_ms
            cycle_start_offset += cue_on_ms
        network.set_cue(None)
        cycle_remaining_ms = min(cue_period_ms - cycle_start_offset, total_ms - elapsed_ms)
        if cycle_remaining_ms > 0:
            network.network.run(cycle_remaining_ms * ms)
            elapsed_ms += cycle_remaining_ms
        cycle += 1

    network.set_cue(None)
    weights_ee_mV = excitatory_weight_matrix(network)
    baseline_probe = probe_patterns(network, config)
    return EncodingSnapshot(weights_ee_mV=weights_ee_mV, baseline_probe=baseline_probe)
