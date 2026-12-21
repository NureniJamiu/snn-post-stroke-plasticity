"""End-to-end smoke test for the single-seed experiment pipeline."""

from __future__ import annotations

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
from src.lesion import apply_lesion
from src.metrics import weight_drift
from src.network import (
    build_network,
    encode_patterns,
    excitatory_weight_matrix,
    pattern_recall_scores,
    probe_patterns,
)
from src.plasticity import run_recovery


@pytest.fixture(autouse=True)
def _numpy_runtime() -> None:
    """Run tests on Brian 2's numpy runtime for a fast, compiler-free smoke test."""
    previous = brian2.prefs.codegen.target
    brian2.prefs.codegen.target = "numpy"
    try:
        yield
    finally:
        brian2.prefs.codegen.target = previous


def _pipeline_config(*, stdp_enabled: bool, fraction: float = 0.30) -> ExperimentConfig:
    """Small config that still exercises every phase of the experiment."""
    return ExperimentConfig(
        seed=0,
        network=NetworkConfig(
            n_excitatory=40,
            n_inhibitory=10,
            n_patterns=1,
            assembly_size=5,
            p_exc_exc=0.20,
            p_exc_inh=0.20,
            p_inh_exc=0.20,
            p_inh_inh=0.20,
        ),
        lesion=LesionConfig(fraction=fraction, target="neuron"),
        stdp=STDPConfig(enabled=stdp_enabled),
        protocol=ProtocolConfig(
            dt_ms=0.5,
            encoding_duration_ms=50.0,
            cue_duration_ms=10.0,
            cue_period_ms=25.0,
            probe_window_ms=30.0,
            probe_settle_ms=5.0,
            recovery_epochs=1,
            recovery_epoch_ms=12.5,
        ),
    )


@pytest.mark.parametrize("stdp_enabled", [False, True])
def test_single_seed_pipeline_builds_encodes_probes_lesions_and_recovers(
    stdp_enabled: bool,
) -> None:
    config = _pipeline_config(stdp_enabled=stdp_enabled)
    n_e = config.network.n_excitatory
    n_patterns = config.network.n_patterns

    # Build + encode + baseline probe.
    bundle = build_network(config)
    encoding = encode_patterns(bundle, config)
    baseline_probe = encoding.baseline_probe
    assert encoding.weights_ee_mV.shape == (n_e, n_e)
    assert baseline_probe.evoked_rates_hz.shape == (n_patterns, n_e)
    baseline_scores = pattern_recall_scores(baseline_probe)
    assert baseline_scores.shape == (n_patterns,)
    assert np.all(np.isfinite(baseline_scores))
    assert np.all(np.asarray(bundle.cue.rates) == 0 * brian2.Hz)

    # Acute lesion + immediate post-lesion probe.
    weights_before = encoding.weights_ee_mV
    apply_lesion(bundle, config)
    post_lesion_probe = probe_patterns(bundle, config)
    weights_post_lesion = excitatory_weight_matrix(bundle)
    post_lesion_scores = pattern_recall_scores(post_lesion_probe)
    acute_drift = weight_drift(weights_before, weights_post_lesion)

    assert post_lesion_probe.evoked_rates_hz.shape == (n_patterns, n_e)
    assert post_lesion_scores.shape == (n_patterns,)
    assert np.all(np.isfinite(post_lesion_scores))
    # A neuron-target lesion silences somas without editing the E->E matrix.
    assert acute_drift == {
        "mean_delta": 0.0,
        "mean_abs_delta": 0.0,
        "max_abs_delta": 0.0,
        "fraction_changed": 0.0,
    }
    assert np.mean(baseline_probe.mean_firing_rates_hz) > 0.0
    assert np.mean(post_lesion_probe.mean_firing_rates_hz) >= 0.0

    # Recovery + per-epoch probes and weight snapshots.
    recovery = run_recovery(bundle, config)
    assert len(recovery) == config.protocol.recovery_epochs
    assert recovery.final_probe is not None
    assert recovery.final_weights_ee_mV.shape == (n_e, n_e)
    assert recovery.weight_snapshots.shape == (
        config.protocol.recovery_epochs,
        n_e,
        n_e,
    )
    final_scores = pattern_recall_scores(recovery.final_probe)
    assert final_scores.shape == (n_patterns,)
    assert np.all(np.isfinite(final_scores))
    assert np.all(recovery.mean_firing_rates_hz >= 0.0)

    recovery_drift = weight_drift(weights_post_lesion, recovery.final_weights_ee_mV)
    if stdp_enabled:
        assert recovery_drift["fraction_changed"] > 0.0
        existing = recovery.final_weights_ee_mV[weights_post_lesion != 0.0]
        assert np.all(existing >= config.stdp.w_min_mV - 1e-12)
        assert np.all(existing <= config.stdp.w_max_mV + 1e-12)
    else:
        assert recovery_drift == {
            "mean_delta": 0.0,
            "mean_abs_delta": 0.0,
            "max_abs_delta": 0.0,
            "fraction_changed": 0.0,
        }
