"""Typed configuration of a pretraining run (the sections of an experiment YAML file, docs/training.md)."""

from __future__ import annotations

import dataclasses
import itertools
import math
import os
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Self

import numpy as np

from ..data import CACHE_LABEL_FIELDS, DEFAULT_CACHE_ROOT
from ..model import QUERY_MODE_QUANTUM, QUERY_MODES, ModelConfig
from .files import resolve_config

# Where an experiment without a run_root writes its run, below the working directory. The fit commands set it.
DEFAULT_RUN_ROOT = Path("runs")
# Consecutive skipped steps after which GradientSpikeGuard raises.
SPIKE_GUARD_MAX_CONSECUTIVE = 20
GIBBS_FIELD = "gibbs_residual_eV_per_atom"

# Ranges of numeric fields: the test that rejects a value, the message, and the names of the fields.
Bounds = tuple[tuple[Callable[[Any], bool], str, str], ...]


def _check_bounds(config: Any, bounds: Bounds) -> None:
    for rejects, message, names in bounds:
        for name in names.split():
            if rejects(getattr(config, name)):
                raise ValueError(f"{name} {message}.")


def _check_problems(problems: Mapping[str, bool]) -> None:
    """Raise with the first message whose condition holds."""

    for message, found in problems.items():
        if found:
            raise ValueError(f"{message}.")


@dataclass(frozen=True, slots=True)
class LoaderConfig:
    """Limits and worker settings for structure batches."""

    max_atoms: int = 8192
    max_edges: int = 1_000_000
    max_structures: int = 256
    validation_max_structures: int = 1
    num_workers: int = 4
    pin_memory: bool = True

    def __post_init__(self) -> None:
        bounds: Bounds = (
            (lambda x: x < 1, "must be positive", "max_atoms max_edges max_structures validation_max_structures"),
            (lambda x: x < 0, "cannot be negative", "num_workers"),
        )
        _check_bounds(self, bounds)


@dataclass(frozen=True, slots=True)
class OptimizerConfig:
    """AdamW hyperparameters."""

    learning_rate: float = 3.0e-4
    weight_decay: float = 1.0e-5
    beta1: float = 0.9
    beta2: float = 0.999

    def __post_init__(self) -> None:
        bounds: Bounds = (
            (lambda x: x <= 0.0, "must be positive", "learning_rate"),
            (lambda x: x < 0.0, "cannot be negative", "weight_decay"),
            (lambda x: not 0.0 <= x < 1.0, "must lie in [0, 1)", "beta1 beta2"),
        )
        _check_bounds(self, bounds)


# Loss groups of TrainingConfig.loss_weight_schedules and the weights that each group's multiplier scales. "qha" scales
# the quantum (mode 0) label term, which has no weight field (mode_masked_l1_losses quantum_weight).
LOSS_WEIGHT_GROUP_FIELDS: dict[str, tuple[str, ...]] = {
    "qha": (),
    "classical": ("classical_loss_weight",),
    "md_state": ("md_state_loss_weight", "md_anharmonic_target_weight"),
    "md_pair": ("md_dg_weight", "md_volume_weight"),
    "polymorph": ("md_polymorph_weight",),
    "qha_pair": ("qha_pair_ds_weight",),
    "static_node": ("static_node_enthalpy_weight", "static_node_volume_weight"),
    "spectral_node": (
        "spectral_node_log_weight",
        "spectral_node_mean_weight",
        "spectral_node_square_weight",
        "spectral_node_entropy_weight",
    ),
    "physics": ("physics_penalty_weight",),
    "gate": ("instability_gate_weight",),
}
LOSS_WEIGHT_GROUPS = tuple(LOSS_WEIGHT_GROUP_FIELDS)


def _loss_weight_schedule(group: str, knots: Any) -> tuple[tuple[float, float], ...]:
    """Validated ``((progress, multiplier), ...)`` knots of one loss-weight schedule."""

    name = f"loss_weight_schedules[{group!r}]"
    try:
        pairs = tuple((float(progress), float(multiplier)) for progress, multiplier in knots)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a list of [progress, multiplier] pairs.") from error
    progress = [value for value, _ in pairs]
    increasing = all(earlier < later for earlier, later in itertools.pairwise(progress))
    _check_problems(
        {
            f"{name} needs at least one knot": not pairs,
            f"{name} progress values must increase strictly within [0, 1]": not (
                increasing and all(0.0 <= value <= 1.0 for value in progress)
            ),
            f"{name} multipliers must be finite and nonnegative": not all(
                0.0 <= multiplier < math.inf for _, multiplier in pairs
            ),
        }
    )
    return pairs


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Schedule, sampling, loss terms and recovery options of a run. A weight of 0 turns its term off."""

    # Schedule: linear warmup, then cosine decay to zero at max_steps
    max_steps: int = 100_000
    warmup_steps: int = 1_000
    validation_interval: int = 1_000
    log_interval: int = 20
    gradient_clip_norm: float = 10.0

    # Label groups by query mode, each a separately normalized L1 beside the quantum QHA labels (mode 0): classical
    # QHA labels (mode 1) and MD Gibbs energies (modes 2 and 3)
    classical_loss_weight: float = 1.0
    md_state_loss_weight: float = 1.0
    # If positive, drop B and expansion labels above this bound (GPa), where the quasi-harmonic fit breaks down, and
    # penalize predictions above it linearly in 1/B, which bounds the gradient at the pole of B.
    bulk_modulus_max_GPa: float = 0.0

    # MD pressure pairs (provider md_pairs_*): L1 of dG = G(T, P) - G(T, 0) in eV/atom, and of the relative volume
    # error beyond the tolerance (microUMA NPT volumes are about 1% off UMA)
    md_dg_weight: float = 0.0
    md_volume_weight: float = 0.0
    md_volume_tolerance: float = 0.005

    # Anharmonic target of the MD states at P = 0 (provider md_anharmonic_target_path): Huber loss of
    # [G(mode 2) - G(mode 1)] - (F_MD - F_classical-QHA), with a companion mode-1 query at each targeted state
    md_anharmonic_target_weight: float = 0.0

    # Polymorph pairs (provider md_polymorph_*): L1 of the Gibbs-energy difference of two same-formula structures at
    # shared MD states, in eV/atom (PolymorphPairSampler, md_polymorph_loss)
    md_polymorph_weight: float = 0.0
    # Partner weight max(floor, exp(-d / scale)), d the smallest MD |dG| of the pair in meV/atom (0: uniform).
    md_polymorph_partner_scale_meV: float = 0.0
    md_polymorph_partner_floor: float = 0.05
    # A family (connected set of partners) of total pair mass M is weighted by M^-balance, so balance 1 gives every
    # family the same share.
    md_polymorph_family_balance: float = 0.0

    # QHA polymorph pairs (provider qha_pair_*): with probability qha_pair_rate each batch unit brings a separate pair
    # that is trained on QHA differences only (qha_pair_losses)
    qha_pair_rate: float = 0.0
    # Partner weights and family balance, as for the MD pairs.
    qha_pair_partner_scale_meV: float = 0.0
    qha_pair_partner_floor: float = 0.05
    qha_pair_family_balance: float = 0.0
    # Entropy difference (eV/atom/K).
    qha_pair_ds_weight: float = 0.0

    # Static nodes (ExperimentConfig.static_nodes_root): L1 of H (eV/atom) and V (A^3/atom) on the static isotherm at
    # the relaxed compression nodes, averaged over the nodes of each structure first
    static_node_enthalpy_weight: float = 0.0
    static_node_volume_weight: float = 0.0

    # Spectral nodes (ExperimentConfig.spectral_nodes_root): L1 of the harmonic phonon moments <ln hw>, ln<hw> and
    # ln<(hw)^2> / 2, and of the fixed-volume harmonic entropy (eV/atom/K), averaged over the nodes of each structure
    spectral_node_log_weight: float = 0.0
    spectral_node_mean_weight: float = 0.0
    spectral_node_square_weight: float = 0.0
    spectral_node_entropy_weight: float = 0.0
    # Factor of the same four terms on the partner - anchor differences of the QHA polymorph pairs.
    spectral_pair_weight: float = 0.0

    # Physics penalty on S < 0, C_P < 0 and C_P above a ceiling at unlabeled states, log-uniform in T on [5, 4000] K
    # and uniform in P on [0, physics_max_pressure_GPa]
    physics_queries_per_structure: int = 0
    physics_penalty_weight: float = 0.0
    physics_max_pressure_GPa: float = 40.0
    physics_cp_ceiling_kB: float = 6.0
    # Query modes given round-robin to the physics queries.
    physics_query_modes: tuple[int, ...] = (QUERY_MODE_QUANTUM,)
    # Weight, times the volume label weight, of the mean of (dV/dP)+ x 10 GPa + (-V)+ in A^3/atom at all unlabeled
    # states (raw dV/dP).
    physics_mechanical_weight: float = 0.0
    # Cold compressed queries at 5 K, P uniform on [10, 40] GPa, with the modes and penalties of the physics queries.
    physics_cold_queries_per_structure: int = 0
    # Classical (mode 2) queries, T uniform on the range, C_P penalties only: classical S is negative below theta / e.
    physics_classical_queries_per_structure: int = 0
    physics_classical_temperature_range_K: tuple[float, float] = (300.0, 4000.0)
    # If positive, the upper temperature of a structure is this multiple of its melting point, within the range.
    physics_classical_temperature_melting_factor: float = 0.0

    # Priors on the anharmonic coefficients
    # Weight of the mean over atoms of a3^2 (eV^2), a3 the bounded cubic anharmonic coefficient. It keeps a2 and a3
    # from growing large with opposite signs.
    anharmonic_cubic_ridge_weight: float = 0.0
    # Mean (k - prior)^2 of the anharmonic volume exponent k (ModelConfig.anharmonic_volume_coupling).
    anharmonic_volume_exponent_prior_weight: float = 0.0
    anharmonic_volume_exponent_prior: float = 4.0

    # Instability gate (ModelConfig.instability_gate, ExperimentConfig.instability_labels): cross-entropy against
    # targets from the minimum harmonic frequency f, 0 for f >= -stable, 1 for f <= -unstable, linear in ln|f| between
    instability_gate_weight: float = 0.0
    instability_stable_THz: float = 0.1
    instability_unstable_THz: float = 1.0

    # {group: [[progress, multiplier], ...]} for the groups of LOSS_WEIGHT_GROUP_FIELDS: the weights of a group times
    # a multiplier piecewise linear in step / max_steps. The logged objective keeps the base weights.
    loss_weight_schedules: dict[str, tuple[tuple[float, float], ...]] = field(default_factory=dict)

    # Gradient spikes (GradientSpikeGuard, SpikeRecovery)
    # Skip steps whose gradient norm exceeds this multiple of the running median or is not finite. 0: off, and a
    # non-finite norm raises.
    gradient_skip_factor: float = 0.0
    # After this many consecutive skipped steps, restore the last confirmed in-memory snapshot (0: off).
    spike_recovery_consecutive: int = 0
    # Steps between snapshots, and clean steps that confirm one.
    spike_recovery_interval: int = 100
    # Restores allowed per run, counted across resumes.
    spike_recovery_max_restores: int = 3

    # When a key loss term jumps and stays high, restore an earlier snapshot (LossRollback).
    loss_rollback: bool = False

    # Periodic checkpoints periodic-step<N> (0: off), and how many of the newest are kept
    checkpoint_interval: int = 0
    checkpoint_keep: int = 3

    def __post_init__(self) -> None:
        object.__setattr__(self, "physics_query_modes", tuple(int(mode) for mode in self.physics_query_modes))
        low, high = (float(value) for value in self.physics_classical_temperature_range_K)
        object.__setattr__(self, "physics_classical_temperature_range_K", (low, high))
        _check_bounds(self, _TRAINING_BOUNDS)
        modes = self.physics_query_modes
        _check_problems(
            {
                "warmup_steps must lie in [0, max_steps)": not 0 <= self.warmup_steps < self.max_steps,
                f"physics_query_modes must be a nonempty subset of {QUERY_MODES}": not (
                    modes and all(mode in QUERY_MODES for mode in modes)
                ),
                "physics_classical_temperature_range_K must be (low, high) with 0 < low <= high": (
                    not 0.0 < low <= high < math.inf
                ),
                f"spike_recovery_consecutive must lie in [0, {SPIKE_GUARD_MAX_CONSECUTIVE}]": (
                    not 0 <= self.spike_recovery_consecutive <= SPIKE_GUARD_MAX_CONSECUTIVE
                ),
                "spike_recovery_consecutive needs gradient_skip_factor": (
                    self.spike_recovery_consecutive > 0 and self.gradient_skip_factor == 0.0
                ),
                "spectral_pair_weight needs qha_pair_rate > 0": (
                    self.spectral_pair_weight > 0.0 and not self.uses_qha_pairs
                ),
                "anharmonic_volume_exponent_prior must be finite": (
                    not math.isfinite(self.anharmonic_volume_exponent_prior)
                ),
                "The thresholds need 0 < instability_stable_THz < instability_unstable_THz < inf": (
                    not 0.0 < self.instability_stable_THz < self.instability_unstable_THz < math.inf
                ),
            }
        )
        schedules = self.loss_weight_schedules
        if not isinstance(schedules, Mapping):
            raise TypeError("loss_weight_schedules must map loss groups to knot lists.")
        unknown = set(schedules) - set(LOSS_WEIGHT_GROUPS)
        if unknown:
            raise ValueError(
                f"Unknown loss_weight_schedules groups {sorted(unknown)}; known groups: {list(LOSS_WEIGHT_GROUPS)}."
            )
        knots = {name: _loss_weight_schedule(name, schedules[name]) for name in LOSS_WEIGHT_GROUPS if name in schedules}
        object.__setattr__(self, "loss_weight_schedules", knots)

    @property
    def uses_static_nodes(self) -> bool:
        return self.static_node_enthalpy_weight > 0.0 or self.static_node_volume_weight > 0.0

    @property
    def uses_qha_pairs(self) -> bool:
        return self.qha_pair_rate > 0.0

    @property
    def uses_spectral_nodes(self) -> bool:
        weights = [getattr(self, name) for name in LOSS_WEIGHT_GROUP_FIELDS["spectral_node"]]
        return max(weights) > 0.0 or self.spectral_pair_weight > 0.0


_TRAINING_BOUNDS: Bounds = (
    (lambda x: x < 1, "must be positive", """
        max_steps validation_interval log_interval spike_recovery_interval checkpoint_keep"""),
    (lambda x: x <= 0.0, "must be positive", "gradient_clip_norm physics_cp_ceiling_kB"),
    (lambda x: x < 0, "cannot be negative", """
        physics_queries_per_structure physics_penalty_weight physics_max_pressure_GPa md_dg_weight md_volume_weight
        md_volume_tolerance classical_loss_weight md_state_loss_weight physics_cold_queries_per_structure
        physics_classical_queries_per_structure spike_recovery_max_restores md_polymorph_weight checkpoint_interval"""),
    (lambda x: not 0.0 <= x < math.inf, "must be nonnegative and finite", """
        physics_mechanical_weight physics_classical_temperature_melting_factor anharmonic_cubic_ridge_weight
        md_anharmonic_target_weight md_polymorph_partner_scale_meV qha_pair_partner_scale_meV qha_pair_ds_weight
        bulk_modulus_max_GPa static_node_enthalpy_weight static_node_volume_weight spectral_node_log_weight
        spectral_node_mean_weight spectral_node_square_weight spectral_node_entropy_weight spectral_pair_weight
        anharmonic_volume_exponent_prior_weight instability_gate_weight"""),
    (lambda x: not 0.0 <= x <= 1.0, "must lie in [0, 1]", """
        md_polymorph_family_balance qha_pair_rate qha_pair_family_balance"""),
    (lambda x: not 0.0 < x <= 1.0, "must lie in (0, 1]", "md_polymorph_partner_floor qha_pair_partner_floor"),
    (lambda x: x < 0.0 or 0.0 < x <= 1.0, "must be 0 (off) or above 1", "gradient_skip_factor"),
)


def _default_loss_weights() -> dict[str, float]:
    """Label weights: S and C_P are stored in eV/atom/K and weighted per J/mol/K, the expansion per 1e-5/K."""

    joules_per_eV_mol = 96_485.33212331002
    return {
        "gibbs_residual_eV_per_atom": 1.0,
        "volume_A3_per_atom": 0.25,
        "entropy_eV_per_atom_K": 0.005 * joules_per_eV_mol,
        "heat_capacity_cp_eV_per_atom_K": 0.003 * joules_per_eV_mol,
        "bulk_modulus_GPa": 3.0e-3,
        "thermal_expansion_1_per_K": 5.0e-2 * 1.0e5,
    }


_OPTIONAL_PATHS = (
    "sidecar_root",
    "l2_root",
    "layers_root",
    "static_nodes_root",
    "spectral_nodes_root",
    "instability_labels",
    "init_checkpoint",
)


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """The configuration of one pretraining run."""

    seed: int = 42
    cache_root: Path = DEFAULT_CACHE_ROOT
    run_root: Path = DEFAULT_RUN_ROOT
    model: ModelConfig = field(default_factory=ModelConfig)
    loader: LoaderConfig = field(default_factory=LoaderConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    loss_weights: dict[str, float] = field(default_factory=_default_loss_weights)
    # Optional companions of the cache, each written by the tips.fit.cache module in parentheses
    # Atomic reference volumes and static EOS fits (build_sidecar).
    sidecar_root: Path | None = None
    # l = 2 embedding channels (build_l2_sidecar).
    l2_root: Path | None = None
    # Intermediate UMA block outputs (build_layer_sidecar). model.embedding_dim is then 128 * (1 + blocks).
    layers_root: Path | None = None
    # Relaxed static nodes (build_static_nodes) and phonon moments of the stable nodes (build_spectral_nodes).
    static_nodes_root: Path | None = None
    spectral_nodes_root: Path | None = None
    # Settings of the external query provider, read by the training script.
    provider: dict[str, Any] = field(default_factory=dict)
    # Minimum harmonic frequencies (build_instability_labels) for training.instability_gate_weight.
    instability_labels: Path | None = None
    # Fine-tuning start: a training checkpoint (path without suffix) with the same model section. Only its weights are
    # taken, and a resume takes precedence.
    init_checkpoint: Path | None = None

    def __post_init__(self) -> None:
        keys, expected = set(self.loss_weights), set(CACHE_LABEL_FIELDS)
        weights = [float(value) for value in self.loss_weights.values()]
        model, training, provider = self.model, self.training, self.provider
        spectral = model.thermal_basis == "spectral"
        gated = model.instability_gate != "none"
        targeted = training.md_anharmonic_target_weight > 0.0
        _check_problems(
            {
                "loss_weights must contain exactly the cached label fields; "
                f"missing={sorted(expected - keys)}, extra={sorted(keys - expected)}": keys != expected,
                "loss_weights must be positive and finite": not all(0.0 < weight < math.inf for weight in weights),
                "volume_anchor requires sidecar_root": self.sidecar_root is None and model.volume_anchor != "none",
                "l2_features require l2_root": self.l2_root is None and model.l2_features != "none",
                "The static-node losses require static_nodes_root": (
                    training.uses_static_nodes and self.static_nodes_root is None
                ),
                "The spectral-node losses require spectral_nodes_root": (
                    training.uses_spectral_nodes and self.spectral_nodes_root is None
                ),
                "The spectral-node losses need thermal_basis 'spectral' and eos_form 'gruneisen'": (
                    training.uses_spectral_nodes and not (spectral and model.eos_form == "gruneisen")
                ),
                "anharmonic_volume_exponent_prior_weight needs model.anharmonic_volume_coupling": (
                    training.anharmonic_volume_exponent_prior_weight > 0.0 and not model.anharmonic_volume_coupling
                ),
                "anharmonic_cubic_ridge_weight needs model.anharmonic": (
                    training.anharmonic_cubic_ridge_weight > 0.0 and not model.anharmonic
                ),
                "physics_classical_queries_per_structure needs the spectral basis with anharmonic terms (mode 2)": (
                    training.physics_classical_queries_per_structure > 0 and not (spectral and model.anharmonic)
                ),
                "instability_gate_weight needs model.instability_gate and instability_labels": (
                    training.instability_gate_weight > 0.0 and not (gated and self.instability_labels is not None)
                ),
                "instability_gate_detach needs instability_gate_weight, which alone trains a detached gate": (
                    model.instability_gate_detach and training.instability_gate_weight == 0.0
                ),
                "md_anharmonic_target_weight needs model.anharmonic (mode 2)": targeted and not model.anharmonic,
                "md_anharmonic_target_weight needs provider.md_anharmonic_target_path": (
                    targeted and not provider.get("md_anharmonic_target_path")
                ),
                "md_anharmonic_target_weight needs provider.md_states_path and md_states_per_material > 0": (
                    targeted
                    and not (provider.get("md_states_path") and int(provider.get("md_states_per_material", 0)) > 0)
                ),
            }
        )

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> Self:
        unknown = set(value) - {item.name for item in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"Unknown experiment configuration keys: {sorted(unknown)}")

        def mapping(name: str, default: Any) -> dict[str, Any]:
            raw = value.get(name, default)
            if not isinstance(raw, Mapping):
                raise TypeError(f"{name} must be a mapping.")
            return dict(raw)

        def section(name: str, section_type: type[Any]) -> Any:
            raw = mapping(name, {})
            extra = set(raw) - {item.name for item in dataclasses.fields(section_type)}
            if extra:
                raise ValueError(f"Unknown {name} keys: {sorted(extra)}")
            return section_type(**raw)

        weights = mapping("loss_weights", _default_loss_weights())
        provider = value.get("provider", {}) or {}
        if not isinstance(provider, Mapping):
            raise TypeError("provider must be a mapping.")
        return cls(
            seed=int(value.get("seed", cls().seed)),
            cache_root=Path(value.get("cache_root", DEFAULT_CACHE_ROOT)),
            run_root=Path(value.get("run_root", DEFAULT_RUN_ROOT)),
            model=section("model", ModelConfig),
            loader=section("loader", LoaderConfig),
            optimizer=section("optimizer", OptimizerConfig),
            training=section("training", TrainingConfig),
            loss_weights={str(key): float(weight) for key, weight in weights.items()},
            provider=dict(provider),
            **{name: Path(value[name]) for name in _OPTIONAL_PATHS if value.get(name) is not None},
        )

    @classmethod
    def from_yaml(cls, path: str | os.PathLike[str]) -> Self:
        """Parse an experiment YAML file and the fragments it includes (resolve_config)."""

        return cls.from_mapping(resolve_config(path).mapping)

    def to_dict(self) -> dict[str, Any]:
        """The configuration with every default filled in, as checkpoints store it."""

        return _jsonable(self)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value):
        return {key: _jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value
