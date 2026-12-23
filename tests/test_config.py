"""Tests for the central configuration and experimental design constants."""

from __future__ import annotations

import pytest

from src.config import (
    FIGURE_FILES,
    LESION_FRACTIONS,
    MVP_CONDITIONS,
    PROGRESSIVE_EPOCHS_PER_STEP,
    PROGRESSIVE_LESION_FRACTIONS,
    PROGRESSIVE_SEEDS,
    PROGRESSIVE_STDP_MODES,
    SEEDS,
    Condition,
    ExperimentConfig,
    LesionConfig,
    NetworkConfig,
    ProtocolConfig,
    STDPConfig,
    config_for,
    derive_seed,
    progressive_config_for,
)


def test_default_network_is_80_20_excitatory_inhibitory() -> None:
    net = NetworkConfig()
    assert net.n_excitatory == 320
    assert net.n_inhibitory == 80
    assert net.n_total == 400
    assert net.inhibitory_fraction == pytest.approx(0.2)


def test_stored_patterns_are_disjoint_assemblies() -> None:
    net = NetworkConfig()
    assert 2 <= net.n_patterns <= 3
    assert net.n_patterns * net.assembly_size <= net.n_excitatory


def test_experiment_grid_matches_spec() -> None:
    assert SEEDS == (0, 1, 2, 3, 4)
    assert len(SEEDS) >= 3
    assert LESION_FRACTIONS == (0.0, 0.10, 0.30, 0.50)

    names = [c.name for c in MVP_CONDITIONS]
    assert names == [
        "control",
        "acute_lesion_10",
        "acute_lesion_30",
        "acute_lesion_50",
        "lesion_stdp_10",
        "lesion_stdp_30",
        "lesion_stdp_50",
    ]

    control = MVP_CONDITIONS[0]
    assert control.lesion_fraction == 0.0
    assert control.stdp_enabled is False
    for condition in MVP_CONDITIONS[1:]:
        assert condition.lesion_fraction in LESION_FRACTIONS[1:]
        assert condition.lesion_target == "neuron"


def test_config_for_wires_condition_into_config() -> None:
    for condition in MVP_CONDITIONS:
        for seed in SEEDS:
            cfg = config_for(condition, seed)
            assert cfg.seed == seed
            assert cfg.lesion.fraction == condition.lesion_fraction
            assert cfg.lesion.target == condition.lesion_target
            assert cfg.stdp.enabled is condition.stdp_enabled
            # Non-plastic conditions must be a strict STDP-off configuration.
            if not condition.stdp_enabled:
                assert cfg.stdp == STDPConfig(enabled=False)


def test_default_config_has_no_lesion_and_no_plasticity() -> None:
    cfg = ExperimentConfig()
    assert cfg.seed == 0
    assert cfg.lesion == LesionConfig(fraction=0.0, target="neuron")
    assert cfg.stdp.enabled is False


def test_figure_file_names_are_fixed() -> None:
    assert FIGURE_FILES == {
        "raster": "raster_comparison.png",
        "recovery": "recovery_curves.png",
        "weights": "weight_heatmap.png",
    }


def test_derive_seed_is_deterministic_and_purpose_specific() -> None:
    a = derive_seed(3, "lesion", 0.3, "neuron")
    assert a == derive_seed(3, "lesion", 0.3, "neuron")
    assert a != derive_seed(4, "lesion", 0.3, "neuron")
    assert a != derive_seed(3, "lesion", 0.5, "neuron")
    assert a != derive_seed(3, "connectivity")
    assert 0 <= a < 2**32


def test_derive_seed_rejects_out_of_range_base_seed() -> None:
    with pytest.raises(ValueError):
        derive_seed(-1, "connectivity")
    with pytest.raises(ValueError):
        derive_seed(2**32, "connectivity")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"fraction": -0.1}, "fraction"),
        ({"fraction": 1.1}, "fraction"),
        ({"target": "axon"}, "target"),
    ],
)
def test_lesion_config_validation(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        LesionConfig(**kwargs)  # type: ignore[arg-type]


def test_network_config_validation() -> None:
    with pytest.raises(ValueError, match="disjoint"):
        NetworkConfig(n_excitatory=100, assembly_size=40, n_patterns=3)
    with pytest.raises(ValueError, match="p_exc_exc"):
        NetworkConfig(p_exc_exc=1.5)
    with pytest.raises(ValueError, match="v_reset_mV"):
        NetworkConfig(v_reset_mV=-40.0, v_rest_mV=-65.0, v_threshold_mV=-50.0)
    with pytest.raises(ValueError, match="w_inh_mV"):
        NetworkConfig(w_inh_mV=1.0)


def test_stdp_config_validation_and_bounds() -> None:
    with pytest.raises(ValueError, match="w_min_mV"):
        STDPConfig(w_min_mV=2.0, w_max_mV=2.0)
    with pytest.raises(ValueError, match="within the STDP weight bounds"):
        ExperimentConfig(stdp=STDPConfig(enabled=True, w_max_mV=0.2))
    # Disabled STDP places no constraint on the base weight.
    assert ExperimentConfig(stdp=STDPConfig(enabled=False, w_max_mV=0.2)).stdp.enabled is False


def test_protocol_config_validation() -> None:
    with pytest.raises(ValueError, match="cue_duration_ms"):
        ProtocolConfig(cue_duration_ms=600.0, cue_period_ms=500.0)
    with pytest.raises(ValueError, match="dt_ms"):
        ProtocolConfig(dt_ms=0.0)


def test_condition_validation() -> None:
    with pytest.raises(ValueError, match="fraction"):
        Condition("bad", lesion_fraction=2.0, stdp_enabled=False)


def test_progressive_quick_run_constants_and_config() -> None:
    assert PROGRESSIVE_LESION_FRACTIONS == (0.10, 0.20, 0.30, 0.40, 0.50)
    assert PROGRESSIVE_SEEDS == (0, 1, 2)
    assert set(PROGRESSIVE_SEEDS).issubset(SEEDS)
    assert len(PROGRESSIVE_SEEDS) < len(SEEDS)
    assert PROGRESSIVE_STDP_MODES == (False, True)
    assert PROGRESSIVE_EPOCHS_PER_STEP == 1

    for seed in PROGRESSIVE_SEEDS:
        for stdp_enabled in PROGRESSIVE_STDP_MODES:
            cfg = progressive_config_for(seed, stdp_enabled)
            assert cfg.seed == seed
            assert cfg.lesion == LesionConfig(fraction=0.0, target="neuron")
            assert cfg.stdp.enabled is stdp_enabled
            assert cfg.protocol.recovery_epochs == PROGRESSIVE_EPOCHS_PER_STEP
