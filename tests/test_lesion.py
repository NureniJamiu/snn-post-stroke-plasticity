"""Tests for deterministic neuron and synapse lesion selection and application."""

from __future__ import annotations

import brian2
import numpy as np
import pytest
from brian2 import ms, mV

from src.config import (
    ExperimentConfig,
    LesionConfig,
    LesionTarget,
    NetworkConfig,
    ProtocolConfig,
    derive_seed,
)
from src.lesion import (
    apply_lesion,
    apply_progressive_lesion,
    select_lesioned_neurons,
    select_progressive_lesioned_neurons,
)
from src.network import (
    NetworkBundle,
    build_network,
    excitatory_weight_matrix,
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
    fraction: float = 0.0,
    target: LesionTarget = "neuron",
    *,
    n_excitatory: int = 40,
) -> ExperimentConfig:
    return ExperimentConfig(
        seed=seed,
        network=NetworkConfig(
            n_excitatory=n_excitatory,
            n_inhibitory=10,
            n_patterns=2,
            assembly_size=5,
            p_exc_exc=0.20,
            p_exc_inh=0.20,
            p_inh_exc=0.20,
            p_inh_inh=0.20,
        ),
        lesion=LesionConfig(fraction=fraction, target=target),
        protocol=ProtocolConfig(dt_ms=0.1),
    )


def _exc_spikes(bundle: NetworkBundle) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray(bundle.exc_monitor.t / ms, dtype=float),
        np.asarray(bundle.exc_monitor.i, dtype=int),
    )


def test_selection_is_deterministic_for_same_config() -> None:
    config = _config(seed=5, fraction=0.3)
    first = select_lesioned_neurons(config)
    second = select_lesioned_neurons(config)
    np.testing.assert_array_equal(first, second)


def test_selection_size_is_rounded_fraction_of_excitatory() -> None:
    assert select_lesioned_neurons(_config(n_excitatory=35, fraction=0.1)).size == 4
    assert select_lesioned_neurons(_config(n_excitatory=320, fraction=0.10)).size == 32
    assert select_lesioned_neurons(_config(n_excitatory=320, fraction=0.30)).size == 96
    assert select_lesioned_neurons(_config(n_excitatory=320, fraction=0.50)).size == 160


def test_selection_is_sorted_unique_and_in_range() -> None:
    for seed, fraction in ((0, 0.1), (1, 0.3), (2, 0.5), (3, 1.0)):
        selected = select_lesioned_neurons(_config(seed=seed, fraction=fraction))
        assert selected.ndim == 1
        assert np.issubdtype(selected.dtype, np.integer)
        assert np.all(selected[:-1] <= selected[1:])
        assert len(np.unique(selected)) == selected.size
        assert selected.min() >= 0
        assert selected.max() < 40


def test_selection_is_invariant_to_lesion_target() -> None:
    neuron_cfg = _config(seed=7, fraction=0.3, target="neuron")
    synapse_cfg = _config(seed=7, fraction=0.3, target="synapse")
    np.testing.assert_array_equal(
        select_lesioned_neurons(neuron_cfg),
        select_lesioned_neurons(synapse_cfg),
    )


def test_selection_depends_on_seed_and_fraction() -> None:
    base = select_lesioned_neurons(_config(seed=0, fraction=0.3))
    assert not np.array_equal(base, select_lesioned_neurons(_config(seed=1, fraction=0.3)))
    assert not np.array_equal(base, select_lesioned_neurons(_config(seed=0, fraction=0.5)))


def test_selection_edge_fractions() -> None:
    empty = select_lesioned_neurons(_config(seed=0, fraction=0.0))
    assert empty.size == 0
    assert np.issubdtype(empty.dtype, np.integer)

    full = select_lesioned_neurons(_config(seed=0, fraction=1.0))
    np.testing.assert_array_equal(full, np.arange(40))


def test_neuron_lesion_silences_selected_without_touching_weights() -> None:
    config = _config(seed=0, fraction=0.3, target="neuron")
    bundle = build_network(config)
    weights_before = excitatory_weight_matrix(bundle)
    v_before = np.asarray(bundle.excitatory.v / mV).copy()

    selected = apply_lesion(bundle, config)

    np.testing.assert_array_equal(selected, select_lesioned_neurons(config))
    silenced = np.asarray(bundle.excitatory.silenced, dtype=bool)
    assert np.all(silenced[selected])
    unselected = np.setdiff1d(np.arange(config.network.n_excitatory), selected)
    assert not np.any(silenced[unselected])
    np.testing.assert_array_equal(excitatory_weight_matrix(bundle), weights_before)
    np.testing.assert_array_equal(np.asarray(bundle.excitatory.v / mV), v_before)

    brian2.seed(derive_seed(config.seed, "lesion-test-run"))
    bundle.network.run(200 * ms)
    _, spike_indices = _exc_spikes(bundle)
    assert spike_indices.size > 0
    assert not np.isin(spike_indices, selected).any()
    assert np.any(np.isin(spike_indices, unselected))


def test_synapse_lesion_zeroes_outgoing_weights_and_keeps_somas_active() -> None:
    config = _config(seed=0, fraction=0.3, target="synapse")
    bundle = build_network(config)
    weights_before = excitatory_weight_matrix(bundle)
    selected = apply_lesion(bundle, config)

    np.testing.assert_array_equal(selected, select_lesioned_neurons(config))
    assert not np.any(np.asarray(bundle.excitatory.silenced, dtype=bool))

    for synapses in (bundle.synapses_ee, bundle.synapses_ei):
        presynaptic = np.asarray(synapses.i)
        weights_mV = np.asarray(synapses.w / mV)
        from_selected = np.isin(presynaptic, selected)
        assert np.any(from_selected)
        assert np.any(~from_selected)
        assert np.all(weights_mV[from_selected] == 0.0)
        np.testing.assert_allclose(weights_mV[~from_selected], config.network.w_exc_mV)

    weights_after = excitatory_weight_matrix(bundle)
    assert np.all(weights_after[selected, :] == 0.0)
    unselected = np.setdiff1d(np.arange(config.network.n_excitatory), selected)
    np.testing.assert_array_equal(weights_after[unselected], weights_before[unselected])

    # Somas still receive background and cue input and can still spike.
    assert np.all(
        np.asarray(bundle.background_to_exc.w / mV) == config.network.background_weight_mV
    )
    assert np.all(np.asarray(bundle.cue_to_exc.w / mV) == config.network.cue_weight_mV)

    brian2.seed(derive_seed(config.seed, "lesion-test-run"))
    bundle.network.run(200 * ms)
    _, spike_indices = _exc_spikes(bundle)
    assert np.isin(spike_indices, selected).any()


@pytest.mark.parametrize("target", ["neuron", "synapse"])
def test_repeated_lesion_application_is_reproducible(target: str) -> None:
    config = _config(seed=3, fraction=0.3, target=target)
    first = build_network(config)
    second = build_network(config)

    first_selected = apply_lesion(first, config)
    second_selected = apply_lesion(second, config)

    np.testing.assert_array_equal(first_selected, second_selected)
    np.testing.assert_array_equal(
        np.asarray(first.excitatory.silenced), np.asarray(second.excitatory.silenced)
    )
    np.testing.assert_array_equal(excitatory_weight_matrix(first), excitatory_weight_matrix(second))

    brian2.seed(derive_seed(config.seed, "lesion-repro"))
    first.network.run(100 * ms)
    first_spikes = _exc_spikes(first)
    brian2.seed(derive_seed(config.seed, "lesion-repro"))
    second.network.run(100 * ms)
    second_spikes = _exc_spikes(second)
    np.testing.assert_array_equal(first_spikes[0], second_spikes[0])
    np.testing.assert_array_equal(first_spikes[1], second_spikes[1])


@pytest.mark.parametrize("target", ["neuron", "synapse"])
def test_fraction_zero_lesion_is_true_noop(target: str) -> None:
    config = _config(seed=0, fraction=0.0, target=target)
    treated = build_network(config)
    control = build_network(config)
    weights_before = excitatory_weight_matrix(treated)
    ee_weights_before = np.asarray(treated.synapses_ee.w / mV).copy()
    ei_weights_before = np.asarray(treated.synapses_ei.w / mV).copy()

    selected = apply_lesion(treated, config)

    assert selected.size == 0
    assert not np.any(np.asarray(treated.excitatory.silenced, dtype=bool))
    np.testing.assert_array_equal(excitatory_weight_matrix(treated), weights_before)
    np.testing.assert_array_equal(np.asarray(treated.synapses_ee.w / mV), ee_weights_before)
    np.testing.assert_array_equal(np.asarray(treated.synapses_ei.w / mV), ei_weights_before)

    brian2.seed(derive_seed(config.seed, "lesion-zero"))
    treated.network.run(100 * ms)
    treated_spikes = _exc_spikes(treated)
    brian2.seed(derive_seed(config.seed, "lesion-zero"))
    control.network.run(100 * ms)
    control_spikes = _exc_spikes(control)
    np.testing.assert_array_equal(treated_spikes[0], control_spikes[0])
    np.testing.assert_array_equal(treated_spikes[1], control_spikes[1])


def test_fraction_one_neuron_lesion_silences_all_excitatory_neurons() -> None:
    config = _config(seed=0, fraction=1.0, target="neuron")
    bundle = build_network(config)
    selected = apply_lesion(bundle, config)

    np.testing.assert_array_equal(selected, np.arange(config.network.n_excitatory))
    assert np.all(np.asarray(bundle.excitatory.silenced, dtype=bool))

    brian2.seed(derive_seed(config.seed, "lesion-full"))
    bundle.network.run(100 * brian2.ms)
    _, spike_indices = _exc_spikes(bundle)
    assert spike_indices.size == 0


def test_fraction_one_synapse_lesion_zeroes_all_excitatory_outgoing_weights() -> None:
    config = _config(seed=0, fraction=1.0, target="synapse")
    bundle = build_network(config)
    selected = apply_lesion(bundle, config)

    np.testing.assert_array_equal(selected, np.arange(config.network.n_excitatory))
    assert np.all(excitatory_weight_matrix(bundle) == 0.0)
    assert np.all(np.asarray(bundle.synapses_ei.w / mV) == 0.0)
    assert not np.any(np.asarray(bundle.excitatory.silenced, dtype=bool))


def test_apply_lesion_rejects_mismatched_network_size() -> None:
    lesion_config = _config(seed=0, fraction=0.3, target="neuron")
    bundle = build_network(lesion_config)
    mismatched = ExperimentConfig(
        seed=lesion_config.seed,
        network=NetworkConfig(
            n_excitatory=39,
            n_inhibitory=10,
            n_patterns=2,
            assembly_size=5,
        ),
        lesion=lesion_config.lesion,
    )
    with pytest.raises(ValueError, match="does not match"):
        apply_lesion(bundle, mismatched)


def test_progressive_selection_is_nested_deterministic_and_target_invariant() -> None:
    fractions = (0.10, 0.20, 0.30, 0.40, 0.50)
    neuron_cfgs = [_config(seed=4, fraction=f, target="neuron") for f in fractions]
    selected = [select_progressive_lesioned_neurons(cfg) for cfg in neuron_cfgs]

    for psi, cfg in zip(selected, neuron_cfgs, strict=True):
        assert psi.size == int(round(cfg.lesion.fraction * cfg.network.n_excitatory))
        assert np.all(psi[:-1] <= psi[1:])
        assert len(np.unique(psi)) == psi.size
        assert np.all((psi >= 0) & (psi < cfg.network.n_excitatory))

    for previous, current in zip(selected[:-1], selected[1:], strict=True):
        assert set(previous).issubset(set(current))

    for seed, fraction in ((0, 0.1), (1, 0.3), (4, 0.5)):
        first = select_progressive_lesioned_neurons(_config(seed=seed, fraction=fraction))
        second = select_progressive_lesioned_neurons(_config(seed=seed, fraction=fraction))
        np.testing.assert_array_equal(first, second)
        synapse = select_progressive_lesioned_neurons(
            _config(seed=seed, fraction=fraction, target="synapse")
        )
        np.testing.assert_array_equal(first, synapse)

    assert not np.array_equal(
        selected[2],
        select_progressive_lesioned_neurons(_config(seed=5, fraction=0.30, target="neuron")),
    )


def test_progressive_lesion_edges_and_cumulative_application() -> None:
    assert select_progressive_lesioned_neurons(_config(fraction=0.0)).size == 0
    np.testing.assert_array_equal(
        select_progressive_lesioned_neurons(_config(fraction=1.0)),
        np.arange(40),
    )

    config_10 = _config(seed=0, fraction=0.10, target="neuron")
    config_20 = _config(seed=0, fraction=0.20, target="neuron")
    bundle = build_network(config_10)
    weights_before = excitatory_weight_matrix(bundle)

    first = apply_progressive_lesion(bundle, config_10)
    second = apply_progressive_lesion(bundle, config_20)

    assert set(first).issubset(set(second))
    silenced = np.asarray(bundle.excitatory.silenced, dtype=bool)
    assert np.all(silenced[second])
    assert np.array_equal(np.flatnonzero(silenced), second)
    np.testing.assert_array_equal(excitatory_weight_matrix(bundle), weights_before)

    synapse_10 = _config(seed=0, fraction=0.10, target="synapse")
    synapse_20 = _config(seed=0, fraction=0.20, target="synapse")
    synapse_bundle = build_network(synapse_10)
    apply_progressive_lesion(synapse_bundle, synapse_10)
    apply_progressive_lesion(synapse_bundle, synapse_20)
    weights_after = excitatory_weight_matrix(synapse_bundle)
    assert np.all(weights_after[second, :] == 0.0)
    surviving = np.setdiff1d(np.arange(40), second)
    np.testing.assert_array_equal(
        weights_after[surviving],
        excitatory_weight_matrix(build_network(synapse_10))[surviving],
    )
