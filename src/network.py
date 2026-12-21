"""LIF recurrent network builder and pattern-encoding routines.

STATUS: interface stub only -- implementation is the first MVP task (see AGENTS.md).
"""

from __future__ import annotations

from typing import Any

from src.config import ExperimentConfig


def build_network(config: ExperimentConfig) -> Any:
    """Build the recurrent LIF network described by ``config``.

    Expected responsibilities:

    * create excitatory and inhibitory LIF neuron groups in an 80/20 ratio;
    * create sparse random synapses (E->E, E->I, I->E, I->I) from the seed-derived
      connectivity mask, with current-based delta synapses;
    * assign disjoint excitatory neuron assemblies for each stored pattern;
    * add background Poisson drive and cue Poisson input;
    * attach spike monitors for later raster plots and metrics.

    Returns an implementation-defined bundle holding the Brian 2 objects and
    pattern metadata; the caller must not need to reach into Brian 2 internals.
    """
    raise NotImplementedError("network.build_network is not implemented yet (MVP task)")


def encode_patterns(network: Any, config: ExperimentConfig) -> Any:
    """Run the encoding phase: cycle cues through every stored pattern.

    Returns a baseline snapshot (at minimum: E->E weight matrix and baseline
    evoked responses for each pattern) to be compared against post-lesion and
    post-recovery measurements.
    """
    raise NotImplementedError("network.encode_patterns is not implemented yet (MVP task)")


def probe_patterns(network: Any, config: ExperimentConfig) -> Any:
    """Cue each stored pattern in turn and record the evoked network response.

    For each pattern, present the cue for ``protocol.cue_duration_ms`` and
    record spiking for ``protocol.probe_window_ms``, leaving
    ``protocol.probe_settle_ms`` between patterns. Returns per-pattern evoked
    responses (per-neuron firing rates) plus spike data for raster plots.
    """
    raise NotImplementedError("network.probe_patterns is not implemented yet (MVP task)")
