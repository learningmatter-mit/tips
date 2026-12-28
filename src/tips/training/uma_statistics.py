"""Standardization of the frozen-UMA invariants of ModelConfig.thermal_uma_features."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor

from ..data import CachedQHADataset
from ..model import ModelConfig, ThermoModel, uma_invariants
from .config import ExperimentConfig

# The statistics come from the atoms of this many training structures, drawn with this seed.
UMA_STATISTICS_STRUCTURES = 2048
UMA_STATISTICS_SEED = 0
UMA_STATISTICS_STD_FLOOR = 1.0e-3


def uma_invariant_statistics(
    dataset: Any,
    config: ModelConfig,
    *,
    structures: int = UMA_STATISTICS_STRUCTURES,
    seed: int = UMA_STATISTICS_SEED,
) -> tuple[Tensor, Tensor, int]:
    """Mean and floored standard deviation of each invariant over the atoms of a random subset of the structures, and
    the number of atoms.
    """

    count = len(dataset)
    if count == 0:
        raise ValueError("uma_invariant_statistics needs a nonempty dataset")
    rows = np.sort(np.random.default_rng(seed).choice(count, size=min(structures, count), replace=False))
    total: Tensor | None = None
    squares: Tensor | None = None
    atoms = 0
    for row in rows:
        embeddings = torch.as_tensor(np.asarray(dataset[int(row)]["node_embeddings"]), dtype=torch.float32)
        values = uma_invariants(embeddings, config).double()
        if total is None or squares is None:
            total = values.sum(dim=0)
            squares = values.square().sum(dim=0)
        else:
            total += values.sum(dim=0)
            squares += values.square().sum(dim=0)
        atoms += values.shape[0]
    assert total is not None and squares is not None
    mean = total / atoms
    variance = (squares / atoms - mean.square()).clamp_min(0.0) * (atoms / max(atoms - 1, 1))
    std = variance.sqrt().clamp_min(UMA_STATISTICS_STD_FLOOR)
    return mean.float(), std.float(), atoms


def set_thermal_uma_statistics(model: ThermoModel, config: ExperimentConfig) -> dict[str, float]:
    """Set the standardization buffers of the head from the training structures, and return a summary for the log."""

    dataset = CachedQHADataset(
        config.cache_root,
        split="train",
        query_grid="train",
        l2_root=config.l2_root,
        layers_root=config.layers_root,
    )
    mean, std, atoms = uma_invariant_statistics(dataset, config.model)
    head = model.head
    with torch.no_grad():
        head.thermal_uma_mean.copy_(mean.to(head.thermal_uma_mean.device))
        head.thermal_uma_std.copy_(std.to(head.thermal_uma_std.device))
    return {
        "structures": float(min(UMA_STATISTICS_STRUCTURES, len(dataset))),
        "atoms": float(atoms),
        "median_std": float(std.median()),
        "median_abs_mean": float(mean.abs().median()),
    }
