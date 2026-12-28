"""Rotation-invariant inputs of the heads: norms of the frozen embedding."""

from __future__ import annotations

import torch
from torch import Tensor

from .config import ModelConfig


def uma_invariant_count(config: ModelConfig) -> int:
    """Number of invariant blocks: l = 0, |l = 1| and, with 9 embedding channels, |l = 2|."""

    return 3 if (config.l2_features != "none" or config.trunk == "esen") else 2


def uma_invariants(embeddings: Tensor, config: ModelConfig) -> Tensor:
    """``[atoms, blocks * embedding_dim]`` invariants of the frozen embedding ``[atoms, channels, embedding_dim]``.

    The l = 0 channel, then the norm of each l = 1 and l = 2 feature, smoothed as ``config.uma_invariant_smoothing``
    says."""

    frozen = embeddings.detach().float()
    floor = float(config.uma_invariant_smoothing)
    floor_l1 = floor if config.uma_invariant_smoothing_l1 is None else float(config.uma_invariant_smoothing_l1)

    def norm(block: Tensor, e0: float) -> Tensor:
        if e0 <= 0.0:
            return torch.linalg.vector_norm(block, dim=1)
        square = block.square().sum(dim=1)
        root = torch.sqrt(square + e0 * e0)
        if config.uma_invariant_smoothing_form == "ratio":
            return square / root
        return square / (root + e0)  # sqrt(s + e0^2) - e0 without the cancellation

    parts = [frozen[:, 0, :], norm(frozen[:, 1:4, :], floor_l1)]
    if uma_invariant_count(config) == 3:
        if frozen.shape[1] < 9:
            raise ValueError("the l = 2 invariants need 9 embedding channels")
        parts.append(norm(frozen[:, 4:9, :], floor))
    return torch.cat(parts, dim=1)


def direct_head_inputs(embeddings: Tensor, config: ModelConfig) -> dict[str, Tensor]:
    """The keyword inputs of ThermodynamicHead.coefficients that depend on the frozen embedding only.

    For callers that run the trunk and the head separately."""

    users = {"thermal_inputs": config.thermal_uma_features, "overlay_inputs": config.r2scan_overlay}
    if not any(users.values()):
        return {}
    invariants = uma_invariants(embeddings, config)
    return {name: invariants for name, used in users.items() if used}
