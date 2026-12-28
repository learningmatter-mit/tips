"""Validation errors during training."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader

from ..clustering import cluster_weighted_mean
from ..data import CACHE_LABEL_FIELDS, COLD_EOS_FIELDS, CachedQHADataset, collate_cached_qha
from .config import LoaderConfig
from .losses import STATIC_NODE_TERMS
from .runtime import DistributedContext, move_batch, predict_batch, sum_over_ranks
from .samplers import AtomBudgetBatchSampler, cached_edge_counts, cached_node_counts


@torch.no_grad()
def validation_metrics(
    model: nn.Module,
    dataset: CachedQHADataset,
    *,
    loader_config: LoaderConfig,
    context: DistributedContext,
    collate_fn: Callable[[Sequence[Mapping[str, Any]]], Mapping[str, Any]] = collate_cached_qha,
) -> dict[str, float]:
    """Mean absolute error of every field in stored units: mean over the states of a structure, then over the
    structures of a cluster, then over the clusters. Static fits and static nodes add their plain means.
    """

    model.eval()
    batches = AtomBudgetBatchSampler(
        list(range(context.rank, len(dataset), context.world_size)),
        cached_node_counts(dataset),
        max_atoms=loader_config.max_atoms,
        max_structures=loader_config.validation_max_structures,
        edge_counts=cached_edge_counts(dataset),
        max_edges=loader_config.max_edges,
    )
    loader = DataLoader(
        dataset,
        batch_sampler=batches,
        collate_fn=collate_fn,
        num_workers=loader_config.num_workers,
        pin_memory=loader_config.pin_memory and context.device.type == "cuda",
        persistent_workers=loader_config.num_workers > 0,
    )
    rows: list[tuple[str, str, list[float | None]]] = []
    cold_sums = np.zeros(len(COLD_EOS_FIELDS) + 1, dtype=np.float64)  # |dV0|, |dB0|, |dB'|, count
    static_sums = np.zeros(3, dtype=np.float64)  # |dH|, |dV|, node count
    for cpu_batch in loader:
        batch = move_batch(cpu_batch, context.device)
        with_cold = "cold_eos_targets" in batch
        with_static = "static_node_pressure_GPa" in batch
        if with_cold or with_static:
            outputs = predict_batch(
                model,
                batch,
                return_cold_equation_of_state=with_cold,
                return_static_isotherm=with_static,
            )
            output = outputs[0]
        else:
            output = predict_batch(model, batch)
        if with_cold:
            cold = outputs[1]
            labels = batch["cold_eos_targets"]
            ok = batch["cold_eos_valid"] & torch.isfinite(labels).all(dim=1)
            if bool(ok.any()):
                cold_sums[0] += float((cold.volume_A3_per_atom - labels[:, 0])[ok].abs().sum())
                cold_sums[1] += float((cold.bulk_modulus_GPa - labels[:, 1])[ok].abs().sum())
                cold_sums[2] += float((cold.bulk_derivative - labels[:, 2])[ok].abs().sum())
                cold_sums[3] += float(ok.sum())
        if with_static:
            static = outputs[-1]
            for index, (name, field_name, _) in enumerate(STATIC_NODE_TERMS):
                label = batch[name].to(static.volume_A3_per_atom.dtype)
                static_sums[index] += float((getattr(static, field_name) - label).abs().sum())
            static_sums[2] += float(batch["static_node_pressure_GPa"].shape[0])
        for graph_index, (material_id, representative_id) in enumerate(
            zip(batch["material_id"], batch["representative_id"], strict=True)
        ):
            graph_mask = batch["query_to_graph"] == graph_index
            field_maes: list[float | None] = []
            for field_index, name in enumerate(CACHE_LABEL_FIELDS):
                prediction = getattr(output, name)
                target = batch["targets"][:, field_index].to(prediction.dtype)
                mask = graph_mask & batch["target_valid"][:, field_index] & torch.isfinite(target)
                if bool((~torch.isfinite(prediction[mask])).any()):
                    raise FloatingPointError(f"Validation prediction is non-finite for {name}.")
                value = (
                    float((prediction[mask] - target[mask]).abs().mean().cpu())
                    if bool(mask.any())
                    else None
                )
                field_maes.append(value)
            rows.append((str(material_id), str(representative_id), field_maes))
    if context.world_size > 1:
        gathered: list[list[tuple[str, str, list[float | None]]] | None] = [None] * context.world_size
        dist.all_gather_object(gathered, rows)
        rows = [row for part in gathered if part is not None for row in part]
        cold_tensor, static_tensor = (
            torch.as_tensor(sums, device=context.device) for sums in (cold_sums, static_sums)
        )
        sum_over_ranks(cold_tensor, static_tensor)
        cold_sums, static_sums = cold_tensor.cpu().numpy(), static_tensor.cpu().numpy()
    rows.sort(key=lambda item: item[0])
    metrics: dict[str, float] = {}
    for field_index, name in enumerate(CACHE_LABEL_FIELDS):
        available = [row for row in rows if row[2][field_index] is not None]
        if not available:
            metrics[name] = math.nan
            continue
        values = np.asarray([float(row[2][field_index]) for row in available], dtype=np.float64)
        metrics[name] = cluster_weighted_mean(values, [row[1] for row in available])
    if cold_sums[3] > 0:
        metrics["cold_volume_mae_A3_per_atom"] = float(cold_sums[0] / cold_sums[3])
        metrics["cold_bulk_modulus_mae_GPa"] = float(cold_sums[1] / cold_sums[3])
        metrics["cold_bulk_derivative_mae"] = float(cold_sums[2] / cold_sums[3])
    if static_sums[2] > 0:
        metrics["static_node_enthalpy_mae_eV_per_atom"] = float(static_sums[0] / static_sums[2])
        metrics["static_node_volume_mae_A3_per_atom"] = float(static_sums[1] / static_sums[2])
    return metrics
