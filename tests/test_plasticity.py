"""Tests for bounded STDP and the post-lesion recovery protocol."""

from __future__ import annotations

import brian2
import numpy as np
import pytest
from brian2 import mV

from src.config import (
    ExperimentConfig,
    LesionConfig,
    LesionTarget,
    NetworkConfig,
    ProtocolConfig,
    STDPConfig,
)
from src.lesion import apply_lesion
from src.network import build_network, excitatory_weight_matrix
from src.plasticity import (
    RecoveryEpoch,
    RecoveryResult,
    configure_stdp,
    run_recovery,
)


@pytest.fixture(autouse=True)
def _numpy_runtime() -> None:
    """Run tests on Brian 2's numpy runtime unless a test overrides it."""
    previous = brian2.prefs.codegen.target
    brian2.prefs.codegen.target = "numpy"
    try:
        yield
    finally:
        brian2.prefs.codegen.target = previous


def _config(
    seed: int = 0,
    *,
    stdp_enabled: bool = False,
    fraction: float = 0.0,
    target: LesionTarget = "neuron",
    recovery_epochs: int = 2,
) -> ExperimentConfig:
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
        lesion=LesionConfig(fraction=fraction, target=target),
        stdp=STDPConfig(enabled=stdp_enabled),
        protocol=ProtocolConfig(
            dt_ms=0.2,
            encoding_duration_ms=100.0,
            cue_duration_ms=20.0,
            cue_period_ms=50.0,
            probe_window_ms=60.0,
            probe_settle_ms=20.0,
            recovery_epochs=recovery_epochs,
            recovery_epoch_ms=100.0,
        ),
    )


def _synapse_weights_mV(synapses: object) -> np.ndarray:
    return np.asarray(synapses.w / mV).copy()  # type: ignore[attr-defined]


def test_configure_stdp_toggles_active_state() -> None:
    config_off = _config(seed=0, stdp_enabled=False)
    config_on = _config(seed=0, stdp_enabled=True)
    bundle = build_network(config_off)

    assert not configure_stdp(bundle, config_off)
    assert float(np.asarray(bundle.synapses_ee.stdp_gain).ravel()[0]) == 0.0

    assert configure_stdp(bundle, config_on)
    assert float(np.asarray(bundle.synapses_ee.stdp_gain).ravel()[0]) == 1.0

    assert not configure_stdp(bundle, config_off)
    assert float(np.asarray(bundle.synapses_ee.stdp_gain).ravel()[0]) == 0.0


def test_stdp_off_leaves_every_weight_bit_identical_during_recovery() -> None:
    config = _config(seed=1, stdp_enabled=False, recovery_epochs=2)
    bundle = build_network(config)
    weights_before = excitatory_weight_matrix(bundle)
    ee_before = _synapse_weights_mV(bundle.synapses_ee)
    other_before = {
        name: _synapse_weights_mV(getattr(bundle, name))
        for name in ("synapses_ei", "synapses_ie", "synapses_ii")
    }

    result = run_recovery(bundle, config)

    assert isinstance(result, RecoveryResult)
    assert result.stdp_enabled is False
    np.testing.assert_array_equal(excitatory_weight_matrix(bundle), weights_before)
    np.testing.assert_array_equal(_synapse_weights_mV(bundle.synapses_ee), ee_before)
    for name, before in other_before.items():
        np.testing.assert_array_equal(_synapse_weights_mV(getattr(bundle, name)), before)
    np.testing.assert_array_equal(result.initial_weights_ee_mV, weights_before)
    np.testing.assert_array_equal(result.final_weights_ee_mV, weights_before)
    for record in result:
        np.testing.assert_array_equal(record.weights_ee_mV, weights_before)

    # The network was actually active, so the exact no-change guarantee is not trivial.
    total_probe_spikes = sum(
        sum(int(times.size) for times in record.spike_times_ms) for record in result
    )
    assert total_probe_spikes > 0


def test_stdp_on_changes_ee_weights_within_bounds_and_keeps_others_fixed() -> None:
    config = _config(seed=0, stdp_enabled=True, recovery_epochs=3)
    bundle = build_network(config)
    ee_before = _synapse_weights_mV(bundle.synapses_ee)
    non_plastic_names = (
        "synapses_ei",
        "synapses_ie",
        "synapses_ii",
        "background_to_exc",
        "background_to_inh",
        "cue_to_exc",
    )
    non_plastic_before = {
        name: np.asarray(getattr(bundle, name).w / mV).copy() for name in non_plastic_names
    }

    result = run_recovery(bundle, config)

    assert result.stdp_enabled is True
    ee_after = _synapse_weights_mV(bundle.synapses_ee)
    assert not np.array_equal(ee_after, ee_before)
    assert np.all(ee_after >= config.stdp.w_min_mV - 1e-12)
    assert np.all(ee_after <= config.stdp.w_max_mV + 1e-12)
    for snapshot in result.weight_snapshots:
        existing = snapshot[np.asarray(bundle.synapses_ee.i), np.asarray(bundle.synapses_ee.j)]
        assert np.all(existing >= config.stdp.w_min_mV - 1e-12)
        assert np.all(existing <= config.stdp.w_max_mV + 1e-12)

    for name, before in non_plastic_before.items():
        np.testing.assert_array_equal(np.asarray(getattr(bundle, name).w / mV), before)

    # Activity remains bounded and non-silent across recovery epochs.
    assert np.all(result.mean_firing_rates_hz > 0.0)
    assert np.all(result.mean_firing_rates_hz < 100.0)


def test_recovery_records_have_expected_epochs_shapes_and_metrics() -> None:
    config = _config(seed=2, stdp_enabled=True, recovery_epochs=2)
    bundle = build_network(config)
    result = run_recovery(bundle, config)

    n_epochs = config.protocol.recovery_epochs
    n_patterns = config.network.n_patterns
    n_e = config.network.n_excitatory

    assert isinstance(result, RecoveryResult)
    assert len(result) == len(result.epochs) == result.n_epochs == n_epochs
    assert result.records == result.epochs
    assert result.recall_scores.shape == (n_epochs, n_patterns)
    assert result.mean_recall_scores.shape == (n_epochs,)
    assert result.firing_rates_hz.shape == (n_epochs, n_patterns)
    assert result.mean_firing_rates_hz.shape == (n_epochs,)
    assert result.weight_snapshots.shape == (n_epochs, n_e, n_e)
    assert result.final_probe is result.epochs[-1].probe
    np.testing.assert_array_equal(result.final_weights_ee_mV, result.epochs[-1].weights_ee_mV)

    for index, record in enumerate(result):
        assert isinstance(record, RecoveryEpoch)
        assert record.epoch == index
        assert record.evoked_rates_hz.shape == (n_patterns, n_e)
        assert record.recall_scores.shape == (n_patterns,)
        assert np.all((record.recall_scores >= 0.0) & (record.recall_scores <= 1.0))
        assert record.recall_score == pytest.approx(float(np.mean(record.recall_scores)))
        assert record.firing_rates_hz.shape == (n_patterns,)
        assert record.mean_firing_rate_hz == pytest.approx(float(np.mean(record.firing_rates_hz)))
        assert record.weights_ee_mV.shape == (n_e, n_e)
        assert len(record.spike_times_ms) == n_patterns
        assert len(record.spike_indices) == n_patterns
        for times, indices in zip(record.spike_times_ms, record.spike_indices, strict=True):
            assert times.shape == indices.shape
            assert np.all((indices >= 0) & (indices < n_e))


def test_zero_epoch_recovery_is_a_noop() -> None:
    config = _config(seed=3, stdp_enabled=True, recovery_epochs=0)
    bundle = build_network(config)
    before = excitatory_weight_matrix(bundle)

    result = run_recovery(bundle, config)

    assert isinstance(result, RecoveryResult)
    assert len(result) == 0
    assert result.epochs == ()
    assert result.final_probe is None
    assert result.weight_snapshots.shape == (0, 0, 0)
    assert result.mean_recall_scores.shape == (0,)
    np.testing.assert_array_equal(result.initial_weights_ee_mV, before)
    np.testing.assert_array_equal(result.final_weights_ee_mV, before)
    np.testing.assert_array_equal(excitatory_weight_matrix(bundle), before)


def test_recovery_with_stdp_is_deterministic() -> None:
    config = _config(seed=4, stdp_enabled=True, fraction=0.3, recovery_epochs=2)

    def _run() -> RecoveryResult:
        bundle = build_network(config)
        apply_lesion(bundle, config)
        return run_recovery(bundle, config)

    first = _run()
    second = _run()

    np.testing.assert_array_equal(first.recall_scores, second.recall_scores)
    np.testing.assert_array_equal(first.firing_rates_hz, second.firing_rates_hz)
    np.testing.assert_array_equal(first.weight_snapshots, second.weight_snapshots)
    for first_record, second_record in zip(first, second, strict=True):
        for first_times, second_times in zip(
            first_record.spike_times_ms, second_record.spike_times_ms, strict=True
        ):
            np.testing.assert_array_equal(first_times, second_times)
        for first_indices, second_indices in zip(
            first_record.spike_indices, second_record.spike_indices, strict=True
        ):
            np.testing.assert_array_equal(first_indices, second_indices)


def test_synapse_lesion_removes_synapses_from_plasticity_mask() -> None:
    config = _config(
        seed=5,
        stdp_enabled=True,
        fraction=0.3,
        target="synapse",
        recovery_epochs=2,
    )
    bundle = build_network(config)
    selected = apply_lesion(bundle, config)
    assert selected.size > 0

    mask = np.asarray(bundle.synapses_ee.stdp_mask)
    presynaptic = np.asarray(bundle.synapses_ee.i)
    assert np.all(mask[np.isin(presynaptic, selected)] == 0.0)
    assert np.all(mask[~np.isin(presynaptic, selected)] == 1.0)

    result = run_recovery(bundle, config)
    weights_after = excitatory_weight_matrix(bundle)

    np.testing.assert_array_equal(weights_after[selected, :], 0.0)
    for record in result:
        np.testing.assert_array_equal(record.weights_ee_mV[selected, :], 0.0)
    presynaptic = np.asarray(bundle.synapses_ee.i)
    surviving = _synapse_weights_mV(bundle.synapses_ee)[~np.isin(presynaptic, selected)]
    assert surviving.size > 0
    assert np.all(surviving >= config.stdp.w_min_mV - 1e-12)
    assert np.all(surviving <= config.stdp.w_max_mV + 1e-12)


def test_recovery_epoch_offset_is_validated_and_deterministic() -> None:
    config = _config(seed=6, stdp_enabled=True, recovery_epochs=1)

    def _run(offset: int) -> RecoveryResult:
        bundle = build_network(config)
        return run_recovery(bundle, config, epoch_offset=offset)

    assert _run(0).recall_scores.tolist() == _run(0).recall_scores.tolist()
    offset_one = _run(1)
    offset_one_repeat = _run(1)
    np.testing.assert_array_equal(offset_one.recall_scores, offset_one_repeat.recall_scores)
    np.testing.assert_array_equal(offset_one.firing_rates_hz, offset_one_repeat.firing_rates_hz)
    np.testing.assert_array_equal(offset_one.weight_snapshots, offset_one_repeat.weight_snapshots)
    assert offset_one.epochs[0].epoch == 0

    with pytest.raises(ValueError, match="epoch_offset"):
        run_recovery(build_network(config), config, epoch_offset=-1)
