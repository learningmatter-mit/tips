"""Datasets, samplers, model and optimizer of a training run."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Sampler

from ..clustering import ClusterBalancedSampler
from ..data import CachedQHADataset
from .config import ExperimentConfig
from .runtime import DistributedContext
from .samplers import (
    AtomBudgetBatchSampler,
    PolymorphPairSampler,
    cached_edge_counts,
    cached_node_counts,
    partner_rows,
)


def build_datasets(config: ExperimentConfig, query_provider: Any | None) -> tuple[CachedQHADataset, CachedQHADataset]:
    """The training and the validation dataset."""

    training = config.training
    shared: dict[str, Any] = {
        "query_provider": query_provider,
        "sidecar_root": config.sidecar_root,
        "l2_root": config.l2_root,
        "layers_root": config.layers_root,
        "static_nodes_root": config.static_nodes_root if training.uses_static_nodes else None,
    }
    train_dataset = CachedQHADataset(
        config.cache_root,
        split="train",
        query_grid="train",
        instability_labels=config.instability_labels if training.instability_gate_weight > 0.0 else None,
        spectral_nodes_root=config.spectral_nodes_root if training.uses_spectral_nodes else None,
        **shared,
    )
    validation_dataset = CachedQHADataset(
        config.cache_root, split="validation", query_grid="evaluation", require_qha=True, **shared
    )
    return train_dataset, validation_dataset


def check_provider(config: ExperimentConfig, query_provider: Any | None) -> None:
    """Match the pair weights and anharmonic targets of the configuration with the query provider."""

    caller_of_train = 4
    training = config.training
    if training.qha_pair_ds_weight > 0.0 and not training.uses_qha_pairs:
        warnings.warn("qha_pair_ds_weight acts only with qha_pair_rate > 0.", stacklevel=caller_of_train)
    # A provider without the attribute may emit MD_ANHARMONIC_TARGET_FIELD on its own.
    targets = getattr(query_provider, "md_anharmonic_target_path", "")
    if training.md_anharmonic_target_weight > 0.0 and targets is None:
        raise ValueError("md_anharmonic_target_weight needs a query provider with md_anharmonic_target_path.")
    if training.md_anharmonic_target_weight == 0.0 and targets:
        warnings.warn(
            "The query provider emits per-state anharmonic targets but md_anharmonic_target_weight is 0: unused.",
            stacklevel=caller_of_train,
        )


def with_polymorph_pairs(
    config: ExperimentConfig, dataset: CachedQHADataset, sampler: ClusterBalancedSampler, query_provider: Any | None
) -> Sampler[Any]:
    """``sampler``, wrapped in a PolymorphPairSampler if the configuration trains polymorph pairs."""

    training = config.training
    material_ids = [str(row["material_id"]) for row in dataset.rows]
    streams: dict[str, Any] = {}
    if training.md_polymorph_weight > 0.0:
        weights = query_provider.polymorph_partner_weights(
            training.md_polymorph_partner_scale_meV, training.md_polymorph_partner_floor
        )
        streams["md_partners"] = partner_rows(material_ids, query_provider.polymorph_partners(), weights)
        streams["md_family_balance"] = training.md_polymorph_family_balance
    if training.uses_qha_pairs:
        weights = query_provider.qha_pair_partner_weights(
            training.qha_pair_partner_scale_meV, training.qha_pair_partner_floor
        )
        streams["qha_partners"] = partner_rows(material_ids, query_provider.qha_pair_partners(), weights)
        streams["qha_family_balance"] = training.qha_pair_family_balance
        streams["qha_rate"] = training.qha_pair_rate
    return PolymorphPairSampler(sampler, seed=config.seed, **streams) if streams else sampler


def build_loader(
    config: ExperimentConfig,
    dataset: CachedQHADataset,
    source: Sampler[Any],
    collate_fn: Callable[..., Any],
    context: DistributedContext,
) -> DataLoader[Any]:
    batches = AtomBudgetBatchSampler(
        source,
        cached_node_counts(dataset),
        max_atoms=config.loader.max_atoms,
        max_structures=config.loader.max_structures,
        edge_counts=cached_edge_counts(dataset),
        max_edges=config.loader.max_edges,
    )
    return DataLoader(
        dataset,
        batch_sampler=batches,
        collate_fn=collate_fn,
        num_workers=config.loader.num_workers,
        pin_memory=config.loader.pin_memory and context.device.type == "cuda",
        persistent_workers=config.loader.num_workers > 0,
    )


def build_optimizer(config: ExperimentConfig, model: nn.Module) -> torch.optim.AdamW:
    return torch.optim.AdamW(
        model.parameters(),
        lr=config.optimizer.learning_rate,
        weight_decay=config.optimizer.weight_decay,
        betas=(config.optimizer.beta1, config.optimizer.beta2),
    )
