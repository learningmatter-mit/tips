"""Distributed pretraining for cached thermodynamic response data (docs/training.md)."""

from __future__ import annotations

from .checkpoints import (
    CHECKPOINT_FORMAT_VERSION,
    CheckpointState,
    load_checkpoint,
    save_checkpoint,
)
from .config import (
    DEFAULT_RUN_ROOT,
    GIBBS_FIELD,
    LOSS_WEIGHT_GROUP_FIELDS,
    LOSS_WEIGHT_GROUPS,
    ExperimentConfig,
    LoaderConfig,
    OptimizerConfig,
    TrainingConfig,
)
from .files import (
    CONFIG_INCLUDE_KEY,
    RESOLVED_CONFIG_FILENAME,
    ResolvedConfig,
    merge_config_mappings,
    resolve_config,
    resolved_config_yaml,
    save_resolved_config,
)
from .loop import TrainingResult, train
from .losses import (
    bounded_bulk_modulus_error,
    masked_l1_losses,
    mode_masked_l1_losses,
    spectral_node_l1_losses,
    spectral_pair_l1_losses,
    static_node_l1_losses,
)
from .pair_losses import (
    md_anharmonic_target_losses,
    md_anharmonic_target_rows,
    md_pair_losses,
    md_polymorph_loss,
    qha_pair_losses,
    with_md_anharmonic_companions,
)
from .penalties import (
    MECHANICAL_PENALTY_PRESSURE_GPa,
    anharmonic_cubic_ridge,
    anharmonic_volume_exponent_terms,
    classical_cp_penalty,
    instability_gate_terms,
    instability_targets,
    mechanical_penalty,
    physics_penalty,
    physics_queries,
    unlabeled_queries,
)
from .recovery import (
    GradientSpikeGuard,
    SpikeRecovery,
    TrainingSnapshot,
    spike_guard_norm,
)
from .rollback import PAUSE_EXIT_CODE, LossRollback, TrainingPaused
from .runtime import (
    DistributedContext,
    JsonlLogger,
    initialize_distributed,
    move_batch,
    predict_batch,
)
from .samplers import (
    AtomBudgetBatchSampler,
    PolymorphPairSampler,
    cached_edge_counts,
    cached_node_counts,
    partner_rows,
)
from .schedules import (
    learning_rate_at_step,
    loss_weight_multipliers,
    scheduled_training_weights,
)
from .uma_statistics import (
    UMA_STATISTICS_STD_FLOOR,
    uma_invariant_statistics,
)
from .validation import validation_metrics

__all__ = [
    "CHECKPOINT_FORMAT_VERSION",
    "CONFIG_INCLUDE_KEY",
    "DEFAULT_RUN_ROOT",
    "GIBBS_FIELD",
    "LOSS_WEIGHT_GROUPS",
    "LOSS_WEIGHT_GROUP_FIELDS",
    "PAUSE_EXIT_CODE",
    "RESOLVED_CONFIG_FILENAME",
    "UMA_STATISTICS_STD_FLOOR",
    "AtomBudgetBatchSampler",
    "CheckpointState",
    "DistributedContext",
    "ExperimentConfig",
    "GradientSpikeGuard",
    "JsonlLogger",
    "LoaderConfig",
    "LossRollback",
    "MECHANICAL_PENALTY_PRESSURE_GPa",
    "OptimizerConfig",
    "PolymorphPairSampler",
    "ResolvedConfig",
    "SpikeRecovery",
    "TrainingConfig",
    "TrainingPaused",
    "TrainingResult",
    "TrainingSnapshot",
    "anharmonic_cubic_ridge",
    "anharmonic_volume_exponent_terms",
    "bounded_bulk_modulus_error",
    "cached_edge_counts",
    "cached_node_counts",
    "classical_cp_penalty",
    "initialize_distributed",
    "instability_gate_terms",
    "instability_targets",
    "learning_rate_at_step",
    "load_checkpoint",
    "loss_weight_multipliers",
    "masked_l1_losses",
    "md_anharmonic_target_losses",
    "md_anharmonic_target_rows",
    "md_pair_losses",
    "md_polymorph_loss",
    "mechanical_penalty",
    "merge_config_mappings",
    "mode_masked_l1_losses",
    "move_batch",
    "partner_rows",
    "physics_penalty",
    "physics_queries",
    "predict_batch",
    "qha_pair_losses",
    "resolve_config",
    "resolved_config_yaml",
    "save_checkpoint",
    "save_resolved_config",
    "scheduled_training_weights",
    "spectral_node_l1_losses",
    "spectral_pair_l1_losses",
    "spike_guard_norm",
    "static_node_l1_losses",
    "train",
    "uma_invariant_statistics",
    "unlabeled_queries",
    "validation_metrics",
    "with_md_anharmonic_companions",
]
