"""Recurrent LIF network builder and pattern-encoding routines.

``build_network`` is implemented. ``encode_patterns`` and ``probe_patterns``
remain interface stubs until the encoding/probing task is implemented.
"""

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

from src.config import ExperimentConfig, derive_seed

#: LIF membrane equation with current-based delta input (see build_network).
_NEURON_EQS = """
dv/dt = (v_rest - v) / tau_mem : volt (unless refractory)
silenced : boolean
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
) -> Synapses:
    """Create one recurrent synapse population with uniform initial weights."""
    pre_idx, post_idx = _connectivity(
        n_pre=source.N,
        n_post=target.N,
        probability=probability,
        seed=seed,
        no_self=no_self,
    )
    synapses = Synapses(
        source,
        target,
        model="w : volt",
        on_pre="v_post += w",
        clock=clock,
        name=name,
    )
    synapses.connect(i=pre_idx, j=post_idx)
    synapses.w = weight_mV * mV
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


def encode_patterns(network: NetworkBundle, config: ExperimentConfig) -> object:
    """Run the encoding phase: cycle cues through every stored pattern.

    Returns a baseline snapshot (at minimum: E->E weight matrix and baseline
    evoked responses for each pattern) to be compared against post-lesion and
    post-recovery measurements.
    """
    raise NotImplementedError("network.encode_patterns is not implemented yet (MVP task)")


def probe_patterns(network: NetworkBundle, config: ExperimentConfig) -> object:
    """Cue each stored pattern in turn and record the evoked network response.

    For each pattern, present the cue for ``protocol.cue_duration_ms`` and
    record spiking for ``protocol.probe_window_ms``, leaving
    ``protocol.probe_settle_ms`` between patterns. Returns per-pattern evoked
    responses (per-neuron firing rates) plus spike data for raster plots.
    """
    raise NotImplementedError("network.probe_patterns is not implemented yet (MVP task)")
