"""Central configuration for the post-stroke plasticity simulation.

Every simulation, experiment and plotting module reads its parameters from here
so that runs are reproducible and directly comparable across conditions.

Conventions
-----------
* Values are plain Python numbers in the unit named by the field
  (``_ms`` milliseconds, ``_mV`` millivolts, ``_hz`` hertz). This keeps the
  module free of Brian 2 imports; simulation modules convert to Brian 2 units
  at their boundary (``config.tau_mem_ms * ms``).
* Synapses are current-based delta synapses in the MVP: a presynaptic spike
  adds ``w_*_mV`` millivolts to the postsynaptic membrane potential.
* All randomness in the project must be derived from :data:`SEEDS` through
  :func:`derive_seed` so that every condition and phase is reproducible.

Calibration
-----------
The numeric defaults were validated on seed 0 with the default protocol: the
unstimulated network is spontaneously active without saturating, cueing a
stored assembly evokes a selective response, and STDP-on recovery keeps E->E
weights inside their hard bounds. Tune parameters here, not in notebooks, and
record any deviation from the project specification in the README.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR = PROJECT_ROOT / "results"

# ---------------------------------------------------------------------------
# Experiment design constants
# ---------------------------------------------------------------------------

#: Master seeds. One independent network is simulated per seed.
SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)

#: Lesion severities required by the project specification (fractions of excitatory neurons).
LESION_FRACTIONS: tuple[float, ...] = (0.0, 0.10, 0.30, 0.50)

#: What a lesion silences. ``"neuron"`` holds the selected excitatory neurons
#: silent; ``"synapse"`` removes their outgoing synapses. Both modes select the
#: same neuron set for a given ``(seed, fraction)``.
LesionTarget = Literal["neuron", "synapse"]

#: Output file names expected by the README and the plotting contract.
FIGURE_FILES: dict[str, str] = {
    "raster": "raster_comparison.png",
    "recovery": "recovery_curves.png",
    "weights": "weight_heatmap.png",
}


# ---------------------------------------------------------------------------
# Configuration dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NetworkConfig:
    """Recurrent LIF network and stored-pattern parameters."""

    # Population sizes (80/20 excitatory/inhibitory ratio).
    n_excitatory: int = 320
    n_inhibitory: int = 80

    # Leaky integrate-and-fire neuron parameters.
    tau_mem_ms: float = 20.0
    v_rest_mV: float = -65.0
    v_reset_mV: float = -70.0
    v_threshold_mV: float = -50.0
    refractory_ms: float = 5.0

    # Synaptic efficacy (postsynaptic voltage jump per presynaptic spike).
    w_exc_mV: float = 0.5
    w_inh_mV: float = -2.0

    # Recurrent connection probabilities (sparse, random, no self-connections).
    p_exc_exc: float = 0.10
    p_exc_inh: float = 0.10
    p_inh_exc: float = 0.10
    p_inh_inh: float = 0.10

    # Background Poisson drive to every neuron (keeps the network spontaneously active).
    # Tuned so an unstimulated baseline fires at a few Hz without saturating:
    # rate * weight * tau_mem gives a mean depolarization of ~10 mV above rest.
    background_rate_hz: float = 250.0
    background_weight_mV: float = 2.0

    # Stored memories: disjoint assemblies of excitatory neurons.
    n_patterns: int = 3
    assembly_size: int = 40
    #: Per-neuron Poisson cue rate and weight driving an assembly during a cue.
    #: Tuned so the cued assembly is clearly more active than non-target
    #: assemblies during a probe, giving selective baseline recall while the
    #: population mean stays near ~10 Hz (no runaway excitation).
    cue_rate_hz: float = 400.0
    cue_weight_mV: float = 2.0

    def __post_init__(self) -> None:
        if self.n_excitatory < 1 or self.n_inhibitory < 1:
            raise ValueError("Both excitatory and inhibitory populations must be non-empty")
        if not 0.0 <= self.p_exc_exc <= 1.0:
            raise ValueError("p_exc_exc must be in [0, 1]")
        for name in ("p_exc_inh", "p_inh_exc", "p_inh_inh"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.tau_mem_ms <= 0 or self.refractory_ms < 0:
            raise ValueError("tau_mem_ms must be > 0 and refractory_ms must be >= 0")
        if not self.v_reset_mV <= self.v_rest_mV < self.v_threshold_mV:
            raise ValueError("Require v_reset_mV <= v_rest_mV < v_threshold_mV")
        if self.w_exc_mV <= 0:
            raise ValueError("w_exc_mV must be positive")
        if self.w_inh_mV >= 0:
            raise ValueError("w_inh_mV must be negative (inhibitory)")
        if self.background_rate_hz < 0 or self.cue_rate_hz < 0:
            raise ValueError("Poisson rates must be non-negative")
        if self.n_patterns < 1 or self.assembly_size < 1:
            raise ValueError("n_patterns and assembly_size must be >= 1")
        if self.n_patterns * self.assembly_size > self.n_excitatory:
            raise ValueError(
                "Stored patterns must be disjoint assemblies: "
                "n_patterns * assembly_size must not exceed n_excitatory"
            )

    @property
    def n_total(self) -> int:
        """Total number of neurons in the network."""
        return self.n_excitatory + self.n_inhibitory

    @property
    def inhibitory_fraction(self) -> float:
        """Fraction of neurons that are inhibitory."""
        return self.n_inhibitory / self.n_total


@dataclass(frozen=True)
class LesionConfig:
    """Focal lesion applied after encoding.

    ``fraction`` is the share of *excitatory* neurons selected for the lesion.
    Selection is uniformly random (not spatially contiguous in the MVP) and
    fully determined by the experiment seed and fraction.
    """

    fraction: float = 0.0
    target: LesionTarget = "neuron"

    def __post_init__(self) -> None:
        if not 0.0 <= self.fraction <= 1.0:
            raise ValueError("Lesion fraction must be in [0, 1]")
        if self.target not in ("neuron", "synapse"):
            raise ValueError("Lesion target must be 'neuron' or 'synapse'")


@dataclass(frozen=True)
class STDPConfig:
    """Pair-based STDP rule applied to excitatory -> excitatory synapses only."""

    enabled: bool = False
    tau_pre_ms: float = 20.0
    tau_post_ms: float = 20.0
    #: Potentiation per pre-before-post pair and depression per post-before-pre pair.
    #: With the default network and recovery protocol, weights stay well inside
    #: ``[w_min_mV, w_max_mV]``; because ``a_minus_mV > a_plus_mV`` the net drift
    #: over recovery is slight depression rather than potentiation.
    a_plus_mV: float = 0.01
    a_minus_mV: float = 0.012
    #: Hard bounds on plastic weights.
    w_min_mV: float = 0.05
    w_max_mV: float = 2.0

    def __post_init__(self) -> None:
        if self.tau_pre_ms <= 0 or self.tau_post_ms <= 0:
            raise ValueError("STDP time constants must be positive")
        if self.a_plus_mV < 0 or self.a_minus_mV < 0:
            raise ValueError("STDP amplitudes must be non-negative")
        if self.w_min_mV >= self.w_max_mV:
            raise ValueError("Require w_min_mV < w_max_mV")


@dataclass(frozen=True)
class ProtocolConfig:
    """Timing of the encoding, probe and recovery phases (in milliseconds)."""

    dt_ms: float = 0.1

    # Phase 1: encode stored patterns by cycling cues through all assemblies.
    encoding_duration_ms: float = 2000.0
    cue_duration_ms: float = 100.0
    cue_period_ms: float = 500.0

    # Probes: cue one pattern and record the evoked response for the probe window.
    probe_window_ms: float = 300.0
    probe_settle_ms: float = 300.0

    # Phase 3: post-lesion recovery with periodic cues (STDP on or off).
    recovery_epochs: int = 10
    recovery_epoch_ms: float = 1000.0

    def __post_init__(self) -> None:
        for name in (
            "dt_ms",
            "encoding_duration_ms",
            "cue_duration_ms",
            "cue_period_ms",
            "probe_window_ms",
            "probe_settle_ms",
            "recovery_epoch_ms",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.cue_duration_ms >= self.cue_period_ms:
            raise ValueError("cue_duration_ms must be shorter than cue_period_ms")
        if self.cue_duration_ms >= self.recovery_epoch_ms:
            raise ValueError("cue_duration_ms must be shorter than recovery_epoch_ms")
        if self.recovery_epochs < 0:
            raise ValueError("recovery_epochs must be >= 0")


@dataclass(frozen=True)
class ExperimentConfig:
    """Complete description of one simulation run."""

    seed: int = 0
    network: NetworkConfig = field(default_factory=NetworkConfig)
    lesion: LesionConfig = field(default_factory=LesionConfig)
    stdp: STDPConfig = field(default_factory=STDPConfig)
    protocol: ProtocolConfig = field(default_factory=ProtocolConfig)

    def __post_init__(self) -> None:
        if not 0 <= self.seed < 2**32:
            raise ValueError("seed must be in [0, 2**32)")
        if self.stdp.enabled and not (
            self.stdp.w_min_mV <= self.network.w_exc_mV <= self.stdp.w_max_mV
        ):
            raise ValueError("Initial w_exc_mV must lie within the STDP weight bounds")


@dataclass(frozen=True)
class Condition:
    """One row of the experimental design (see :data:`MVP_CONDITIONS`)."""

    name: str
    lesion_fraction: float
    stdp_enabled: bool
    lesion_target: LesionTarget = "neuron"

    def __post_init__(self) -> None:
        if not 0.0 <= self.lesion_fraction <= 1.0:
            raise ValueError("Lesion fraction must be in [0, 1]")
        if self.lesion_target not in ("neuron", "synapse"):
            raise ValueError("Lesion target must be 'neuron' or 'synapse'")


# ---------------------------------------------------------------------------
# Experimental design
# ---------------------------------------------------------------------------

#: The seven MVP conditions: control, acute lesion (STDP off), lesion + STDP.
#: The optional progressive-degradation condition is built in the notebook by
#: stacking lesions and is intentionally not part of this core grid.
MVP_CONDITIONS: tuple[Condition, ...] = (
    Condition("control", lesion_fraction=0.0, stdp_enabled=False),
    Condition("acute_lesion_10", lesion_fraction=0.10, stdp_enabled=False),
    Condition("acute_lesion_30", lesion_fraction=0.30, stdp_enabled=False),
    Condition("acute_lesion_50", lesion_fraction=0.50, stdp_enabled=False),
    Condition("lesion_stdp_10", lesion_fraction=0.10, stdp_enabled=True),
    Condition("lesion_stdp_30", lesion_fraction=0.30, stdp_enabled=True),
    Condition("lesion_stdp_50", lesion_fraction=0.50, stdp_enabled=True),
)

#: Optional progressive-degradation quick run: cumulative excitatory lesion
#: fractions, adding 10 percentage points per step, and a small documented
#: seed subset. Each step runs one recovery epoch before the recall probe.
PROGRESSIVE_LESION_FRACTIONS: tuple[float, ...] = (0.10, 0.20, 0.30, 0.40, 0.50)
PROGRESSIVE_SEEDS: tuple[int, ...] = SEEDS[:3]
PROGRESSIVE_STDP_MODES: tuple[bool, ...] = (False, True)
PROGRESSIVE_EPOCHS_PER_STEP: int = 1


def config_for(condition: Condition, seed: int) -> ExperimentConfig:
    """Build the :class:`ExperimentConfig` for one condition and one seed."""
    base = ExperimentConfig()
    return replace(
        base,
        seed=seed,
        lesion=LesionConfig(
            fraction=condition.lesion_fraction,
            target=condition.lesion_target,
        ),
        stdp=replace(base.stdp, enabled=condition.stdp_enabled),
    )


def progressive_config_for(seed: int, stdp_enabled: bool) -> ExperimentConfig:
    """Build the base config for the optional progressive-degradation run.

    The base config has no lesion yet; per-step cumulative lesion fractions are
    applied by :mod:`src.progressive` using nested deterministic selection.
    """
    condition = Condition(
        name="progressive_stdp_on" if stdp_enabled else "progressive_stdp_off",
        lesion_fraction=0.0,
        stdp_enabled=stdp_enabled,
    )
    config = config_for(condition, seed)
    return replace(
        config,
        protocol=replace(config.protocol, recovery_epochs=PROGRESSIVE_EPOCHS_PER_STEP),
    )


# ---------------------------------------------------------------------------
# Deterministic seed derivation
# ---------------------------------------------------------------------------


def derive_seed(base_seed: int, *tags: object) -> int:
    """Derive a stable 32-bit seed from ``base_seed`` and purpose ``tags``.

    Uses BLAKE2b rather than :func:`hash` so values are identical across
    processes, platforms and Python versions. Examples::

        derive_seed(seed, "connectivity")
        derive_seed(seed, "lesion", 0.30, "neuron")
        derive_seed(seed, "background", "recovery", epoch)
    """
    if not 0 <= base_seed < 2**32:
        raise ValueError("base_seed must be in [0, 2**32)")
    payload = "|".join([str(base_seed), *(str(tag) for tag in tags)]).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=4).digest()
    return int.from_bytes(digest, "big")
