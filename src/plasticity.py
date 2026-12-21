"""STDP plasticity and post-lesion recovery routines.

STATUS: interface stub only -- implementation is an MVP task (see AGENTS.md).
"""

from __future__ import annotations

from typing import Any

from src.config import ExperimentConfig


def configure_stdp(network: Any, config: ExperimentConfig) -> bool:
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
    raise NotImplementedError("plasticity.configure_stdp is not implemented yet (MVP task)")


def run_recovery(network: Any, config: ExperimentConfig) -> Any:
    """Run the post-lesion recovery phase with periodic cue stimulation.

    The recovery phase lasts ``protocol.recovery_epochs`` epochs of
    ``protocol.recovery_epoch_ms`` each, delivering periodic cues to the stored
    patterns. After every epoch, record a recall probe and the E->E weight
    snapshot so recovery trajectories can be plotted. With STDP disabled this
    is a time-matched control that isolates the effect of plasticity.

    Returns per-epoch records (recall score, firing rates, weight snapshots).
    """
    raise NotImplementedError("plasticity.run_recovery is not implemented yet (MVP task)")
