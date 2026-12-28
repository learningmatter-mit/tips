"""Small building blocks shared by the heads."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import Tensor, nn


def zero_output_mlp(inputs: int, width: int, depth: int, outputs: int) -> nn.Sequential:
    """MLP with ``depth`` hidden SiLU layers and a zero-initialized output layer."""

    layers: list[nn.Module] = [nn.Linear(inputs, width), nn.SiLU()]
    for _ in range(depth - 1):
        layers += [nn.Linear(width, width), nn.SiLU()]
    final = nn.Linear(width, outputs)
    with torch.no_grad():
        final.weight.zero_()
        final.bias.zero_()
    return nn.Sequential(*layers, final)


def element_mask(elements: Iterable[int], size: int) -> Tensor:
    """``[size]`` boolean table over atomic numbers, True for ``elements``."""

    mask = torch.zeros(size, dtype=torch.bool)
    mask[[z for z in elements if z < size]] = True
    return mask


def graph_count(batch: Tensor) -> int:
    """Number of structures of a batch, from the structure index of each atom."""

    return int(batch.max().item()) + 1


def structure_means(values: Tensor, batch: Tensor, n_graphs: int | None = None) -> Tensor:
    """Means of the atomwise ``values`` (``[atoms]`` or ``[atoms, columns]``) over each structure."""

    n_graphs = graph_count(batch) if n_graphs is None else n_graphs
    counts = torch.bincount(batch, minlength=n_graphs).to(values.dtype).clamp_min(1.0)
    sums = values.new_zeros(n_graphs, *values.shape[1:]).index_add_(0, batch, values)
    return sums / counts.reshape(-1, *[1] * (values.ndim - 1))


def replaced_columns(values: Tensor, columns: slice, new: Tensor) -> Tensor:
    """``values`` with the given columns replaced by ``new``."""

    return torch.cat((values[:, : columns.start], new, values[:, columns.stop :]), dim=1)
