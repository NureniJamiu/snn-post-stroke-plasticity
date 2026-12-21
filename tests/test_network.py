"""Tests for the recurrent LIF network builder (small configs, fast runtimes)."""

from __future__ import annotations

import shutil

import brian2
import numpy as np
import pytest
from brian2 import Hz, ms, mV

from src.config import ExperimentConfig, NetworkConfig, ProtocolConfig, derive_seed
from src.metrics import pattern_overlap_score
from src.network import (
    EncodingSnapshot,
    NetworkBundle,
    ProbeResult,
    build_network,
    encode_patterns,
    excitatory_weight_matrix,
    pattern_recall_scores,
    probe_patterns,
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


def _small_config(seed: int = 0, **network_overrides: object) -> ExperimentConfig:
    network_kwargs: dict[str, object] = {
        "n_excitatory": 40,
        "n_inhibitory": 10,
        "n_patterns": 2,
        "assembly_size": 5,
        "p_exc_exc": 0.20,
        "p_exc_inh": 0.20,
        "p_inh_exc": 0.20,
        "p_inh_inh": 0.20,
    }
    network_kwargs.update(network_overrides)
    return ExperimentConfig(
        seed=seed,
        network=NetworkConfig(**network_kwargs),  # type: ignore[arg-type]
        protocol=ProtocolConfig(dt_ms=0.1),
    )


def _pattern_config(seed: int = 0) -> ExperimentConfig:
    """Small, short-duration config for encoding and probing tests."""
    return ExperimentConfig(
        seed=seed,
        network=NetworkConfig(
            n_excitatory=80,
            n_inhibitory=20,
            n_patterns=3,
            assembly_size=10,
            p_exc_exc=0.20,
            p_exc_inh=0.20,
            p_inh_exc=0.20,
            p_inh_inh=0.20,
        ),
        protocol=ProtocolConfig(
            dt_ms=0.5,
            encoding_duration_ms=200.0,
            cue_duration_ms=50.0,
            cue_period_ms=100.0,
            probe_window_ms=150.0,
            probe_settle_ms=50.0,
            recovery_epoch_ms=250.0,
        ),
    )


def _spike_arrays(bundle: NetworkBundle) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray(bundle.exc_monitor.t / ms),
        np.asarray(bundle.exc_monitor.i),
    )


def test_default_network_has_80_20_populations() -> None:
    bundle = build_network(ExperimentConfig(seed=0))
    n_e = int(bundle.excitatory.N)
    n_i = int(bundle.inhibitory.N)
    assert n_e == 320
    assert n_i == 80
    assert n_i / (n_e + n_i) == pytest.approx(0.2)
    assert bundle.exc_monitor.source is bundle.excitatory
    assert bundle.inh_monitor.source is bundle.inhibitory
    cue_n = int(bundle.cue.N)
    background_n = int(bundle.background.N)
    assert cue_n == n_e
    assert background_n == n_e + n_i


def test_clock_and_initial_state_come_from_config() -> None:
    config = ExperimentConfig(
        seed=3,
        network=NetworkConfig(n_excitatory=30, n_inhibitory=10, n_patterns=2, assembly_size=5),
        protocol=ProtocolConfig(dt_ms=0.2),
    )
    bundle = build_network(config)
    assert bundle.clock.dt / ms == pytest.approx(0.2)
    assert bundle.excitatory.clock is bundle.clock
    assert bundle.inhibitory.clock is bundle.clock
    assert bundle.background.clock is bundle.clock
    assert bundle.cue.clock is bundle.clock
    assert np.all(np.asarray(bundle.excitatory.v / mV) == config.network.v_rest_mV)
    assert np.all(np.asarray(bundle.inhibitory.v / mV) == config.network.v_rest_mV)
    assert not np.any(np.asarray(bundle.excitatory.silenced))
    assert not np.any(np.asarray(bundle.inhibitory.silenced))


def test_repeated_builds_with_same_config_are_identical() -> None:
    config = _small_config(seed=5)
    first = build_network(config)
    second = build_network(config)

    np.testing.assert_array_equal(first.pattern_assemblies, second.pattern_assemblies)
    for name in ("synapses_ee", "synapses_ei", "synapses_ie", "synapses_ii"):
        first_syn = getattr(first, name)
        second_syn = getattr(second, name)
        np.testing.assert_array_equal(np.asarray(first_syn.i), np.asarray(second_syn.i))
        np.testing.assert_array_equal(np.asarray(first_syn.j), np.asarray(second_syn.j))
        np.testing.assert_array_equal(np.asarray(first_syn.w / mV), np.asarray(second_syn.w / mV))


def test_different_seeds_change_connectivity_and_patterns() -> None:
    first = build_network(_small_config(seed=0))
    second = build_network(_small_config(seed=1))

    assert not np.array_equal(first.pattern_assemblies, second.pattern_assemblies)
    assert not (
        np.array_equal(np.asarray(first.synapses_ee.i), np.asarray(second.synapses_ee.i))
        and np.array_equal(np.asarray(first.synapses_ee.j), np.asarray(second.synapses_ee.j))
    )


def test_recurrent_synapses_have_no_self_connections() -> None:
    bundle = build_network(_small_config(seed=2))
    for name in ("synapses_ee", "synapses_ii"):
        synapses = getattr(bundle, name)
        pre = np.asarray(synapses.i)
        post = np.asarray(synapses.j)
        assert len(pre) > 0
        assert not np.any(pre == post)


def test_connection_densities_follow_configured_probabilities() -> None:
    config = _small_config(
        seed=4,
        n_excitatory=60,
        n_inhibitory=20,
        n_patterns=2,
        assembly_size=5,
        p_exc_exc=0.25,
        p_exc_inh=0.20,
        p_inh_exc=0.30,
        p_inh_inh=0.10,
    )
    bundle = build_network(config)
    n_e = 60
    n_i = 20
    expected = {
        "synapses_ee": (n_e * (n_e - 1), 0.25),
        "synapses_ei": (n_e * n_i, 0.20),
        "synapses_ie": (n_i * n_e, 0.30),
        "synapses_ii": (n_i * (n_i - 1), 0.10),
    }
    for name, (n_pairs, probability) in expected.items():
        synapses = getattr(bundle, name)
        density = len(np.asarray(synapses.i)) / n_pairs
        assert density == pytest.approx(probability, abs=0.12)


def test_synapse_weights_and_input_rates_match_config() -> None:
    config = _small_config(
        seed=6,
        p_exc_exc=0.20,
        p_exc_inh=0.20,
        p_inh_exc=0.20,
        p_inh_inh=0.20,
        w_exc_mV=0.7,
        w_inh_mV=-1.5,
        background_rate_hz=123.0,
        background_weight_mV=1.25,
        cue_rate_hz=321.0,
        cue_weight_mV=0.9,
    )
    bundle = build_network(config)

    np.testing.assert_allclose(
        np.asarray(bundle.synapses_ee.w / mV), np.full(len(bundle.synapses_ee.i), 0.7)
    )
    np.testing.assert_allclose(
        np.asarray(bundle.synapses_ei.w / mV), np.full(len(bundle.synapses_ei.i), 0.7)
    )
    np.testing.assert_allclose(
        np.asarray(bundle.synapses_ie.w / mV), np.full(len(bundle.synapses_ie.i), -1.5)
    )
    np.testing.assert_allclose(
        np.asarray(bundle.synapses_ii.w / mV), np.full(len(bundle.synapses_ii.i), -1.5)
    )
    np.testing.assert_allclose(
        np.asarray(bundle.background_to_exc.w / mV),
        np.full(len(bundle.background_to_exc.i), 1.25),
    )
    np.testing.assert_allclose(
        np.asarray(bundle.background_to_inh.w / mV),
        np.full(len(bundle.background_to_inh.i), 1.25),
    )
    np.testing.assert_allclose(
        np.asarray(bundle.cue_to_exc.w / mV),
        np.full(len(bundle.cue_to_exc.i), 0.9),
    )
    np.testing.assert_allclose(np.asarray(bundle.background.rates / Hz), np.full(50, 123.0))

    bundle.set_cue(1)
    rates = np.asarray(bundle.cue.rates / Hz)
    expected = np.zeros(config.network.n_excitatory)
    expected[bundle.pattern_assemblies[1]] = 321.0
    np.testing.assert_array_equal(rates, expected)

    bundle.set_cue(None)
    assert np.all(np.asarray(bundle.cue.rates / Hz) == 0.0)


def test_pattern_assemblies_are_disjoint_and_valid() -> None:
    config = _small_config(
        seed=7,
        n_excitatory=40,
        n_patterns=3,
        assembly_size=6,
    )
    bundle = build_network(config)
    assemblies = bundle.pattern_assemblies
    assert assemblies.shape == (3, 6)
    assert np.issubdtype(assemblies.dtype, np.integer)
    assert assemblies.min() >= 0
    assert assemblies.max() < config.network.n_excitatory
    assert len(np.unique(assemblies)) == 3 * 6
    assert bundle.n_patterns == 3


def test_set_cue_rejects_out_of_range_pattern() -> None:
    bundle = build_network(_small_config(seed=0))
    with pytest.raises(IndexError, match="pattern_index"):
        bundle.set_cue(-1)
    with pytest.raises(IndexError, match="pattern_index"):
        bundle.set_cue(bundle.n_patterns)


def test_seeded_runs_are_reproducible() -> None:
    config = _small_config(seed=8)
    first = build_network(config)
    brian2.seed(derive_seed(config.seed, "network-test-run"))
    first.network.run(100 * ms)
    first_spikes = _spike_arrays(first)

    second = build_network(config)
    brian2.seed(derive_seed(config.seed, "network-test-run"))
    second.network.run(100 * ms)
    second_spikes = _spike_arrays(second)

    np.testing.assert_array_equal(first_spikes[0], second_spikes[0])
    np.testing.assert_array_equal(first_spikes[1], second_spikes[1])
    assert len(first_spikes[0]) > 0


def test_unstimulated_default_network_is_spontaneously_active() -> None:
    config = ExperimentConfig(seed=0)
    bundle = build_network(config)
    brian2.seed(derive_seed(config.seed, "baseline-smoke"))
    duration_ms = 500.0
    bundle.network.run(duration_ms * ms)

    e_spikes = np.asarray(bundle.exc_monitor.i)
    i_spikes = np.asarray(bundle.inh_monitor.i)
    e_rate = len(e_spikes) / (config.network.n_excitatory * duration_ms / 1000.0)
    i_rate = len(i_spikes) / (config.network.n_inhibitory * duration_ms / 1000.0)
    active_fraction = len(np.unique(e_spikes)) / config.network.n_excitatory

    assert 0.5 < e_rate < 50.0
    assert 0.5 < i_rate < 50.0
    assert active_fraction > 0.5


def test_encode_and_probe_return_expected_shapes_and_timing() -> None:
    config = _pattern_config(seed=0)
    bundle = build_network(config)
    snapshot = encode_patterns(bundle, config)
    probe = snapshot.baseline_probe

    n_e = config.network.n_excitatory
    n_patterns = config.network.n_patterns
    assert isinstance(snapshot, EncodingSnapshot)
    assert isinstance(probe, ProbeResult)
    assert snapshot.weights_ee_mV.shape == (n_e, n_e)
    np.testing.assert_array_equal(snapshot.weights_ee_mV, excitatory_weight_matrix(bundle))
    assert probe.evoked_rates_hz.shape == (n_patterns, n_e)
    assert probe.mean_firing_rates_hz.shape == (n_patterns,)
    assert np.all(np.isfinite(probe.evoked_rates_hz))
    assert np.all(probe.evoked_rates_hz >= 0.0)
    assert len(probe.spike_times_ms) == n_patterns
    assert len(probe.spike_indices) == n_patterns
    assert probe.probe_window_ms == pytest.approx(config.protocol.probe_window_ms)
    np.testing.assert_array_equal(probe.pattern_assemblies, bundle.pattern_assemblies)

    for pattern_index in range(n_patterns):
        times = probe.spike_times_ms[pattern_index]
        indices = probe.spike_indices[pattern_index]
        assert times.shape == indices.shape
        assert np.all((indices >= 0) & (indices < n_e))
        counts = np.bincount(indices, minlength=n_e)
        expected_rates = counts / (config.protocol.probe_window_ms / 1000.0)
        np.testing.assert_allclose(probe.evoked_rates_hz[pattern_index], expected_rates)
        assert probe.mean_firing_rates_hz[pattern_index] == pytest.approx(np.mean(expected_rates))
        probe_start_ms = config.protocol.encoding_duration_ms + pattern_index * (
            config.protocol.probe_window_ms + config.protocol.probe_settle_ms
        )
        if len(times) > 0:
            assert times.min() >= probe_start_ms - 1e-9
            assert times.max() < probe_start_ms + config.protocol.probe_window_ms + 1e-9

    expected_total_ms = config.protocol.encoding_duration_ms + n_patterns * (
        config.protocol.probe_window_ms + config.protocol.probe_settle_ms
    )
    assert bundle.network.t / ms == pytest.approx(expected_total_ms)
    assert np.all(np.asarray(bundle.cue.rates / Hz) == 0.0)


def test_encode_and_probe_are_deterministic() -> None:
    config = _pattern_config(seed=3)
    first = build_network(config)
    first_snapshot = encode_patterns(first, config)

    second = build_network(config)
    second_snapshot = encode_patterns(second, config)

    np.testing.assert_array_equal(first_snapshot.weights_ee_mV, second_snapshot.weights_ee_mV)
    np.testing.assert_array_equal(
        first_snapshot.baseline_probe.evoked_rates_hz,
        second_snapshot.baseline_probe.evoked_rates_hz,
    )
    for first_times, second_times in zip(
        first_snapshot.baseline_probe.spike_times_ms,
        second_snapshot.baseline_probe.spike_times_ms,
        strict=True,
    ):
        np.testing.assert_array_equal(first_times, second_times)
    for first_indices, second_indices in zip(
        first_snapshot.baseline_probe.spike_indices,
        second_snapshot.baseline_probe.spike_indices,
        strict=True,
    ):
        np.testing.assert_array_equal(first_indices, second_indices)


def test_probe_patterns_is_deterministic_from_equivalent_states() -> None:
    config = _pattern_config(seed=4)
    first = build_network(config)
    second = build_network(config)

    first_probe = probe_patterns(first, config)
    second_probe = probe_patterns(second, config)

    np.testing.assert_array_equal(first_probe.evoked_rates_hz, second_probe.evoked_rates_hz)
    for first_times, second_times in zip(
        first_probe.spike_times_ms, second_probe.spike_times_ms, strict=True
    ):
        np.testing.assert_array_equal(first_times, second_times)


def test_baseline_probe_shows_selective_recall() -> None:
    config = _pattern_config(seed=0)
    bundle = build_network(config)
    probe = encode_patterns(bundle, config).baseline_probe

    n_e = config.network.n_excitatory
    target_vectors = []
    for assembly in bundle.pattern_assemblies:
        target = np.zeros(n_e)
        target[assembly] = 1.0
        target_vectors.append(target)

    target_scores = []
    non_target_scores = []
    for pattern_index in range(bundle.n_patterns):
        response = probe.evoked_rates_hz[pattern_index]
        scores = [pattern_overlap_score(response, target) for target in target_vectors]
        target_score = scores[pattern_index]
        other_scores = [s for i, s in enumerate(scores) if i != pattern_index]
        assert target_score > max(other_scores)
        target_scores.append(target_score)
        non_target_scores.extend(other_scores)

        assembly_rate = float(np.mean(response[bundle.pattern_assemblies[pattern_index]]))
        non_assembly = np.delete(response, bundle.pattern_assemblies[pattern_index])
        assert assembly_rate > float(np.mean(non_assembly))

    assert float(np.mean(target_scores)) > 0.4
    assert float(np.mean(target_scores)) > float(np.mean(non_target_scores)) + 0.15


def test_pattern_recall_scores_match_manual_overlap() -> None:
    config = _pattern_config(seed=0)
    bundle = build_network(config)
    probe = encode_patterns(bundle, config).baseline_probe

    scores = pattern_recall_scores(probe)

    assert scores.shape == (config.network.n_patterns,)
    n_excitatory = config.network.n_excitatory
    for pattern_index, assembly in enumerate(probe.pattern_assemblies):
        target = np.zeros(n_excitatory)
        target[assembly] = 1.0
        expected = pattern_overlap_score(probe.evoked_rates_hz[pattern_index], target)
        assert scores[pattern_index] == pytest.approx(expected)
    assert np.all((scores >= 0.0) & (scores <= 1.0))


def test_network_builds_and_runs_with_cython_runtime() -> None:
    if shutil.which("gcc") is None and shutil.which("clang") is None:
        pytest.skip("No C compiler available for Brian 2's cython runtime")
    pytest.importorskip("cython")

    config = _small_config(seed=9)
    previous = brian2.prefs.codegen.target
    brian2.prefs.codegen.target = "cython"
    try:
        bundle = build_network(config)
        brian2.seed(derive_seed(config.seed, "cython-smoke"))
        bundle.network.run(20 * ms)
        assert bundle.network.t / ms == pytest.approx(20.0)
        assert np.asarray(bundle.exc_monitor.i).ndim == 1
    finally:
        brian2.prefs.codegen.target = previous
