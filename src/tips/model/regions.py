"""Neighborhoods on the trunk's graph (first shell, cutoff sphere) and weighted means over them.

Edges run from the sender ``edge_index[0]`` to the receiver ``edge_index[1]`` and include periodic images. Every
neighborhood also holds the atom itself with weight 1, which the pair lists leave out.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from .constants import (
    EXPERIMENTAL_LOCAL_POOLING_TAPER_A,
    EXPERIMENTAL_LOCAL_SHELL,
    EXPERIMENTAL_LOCAL_SHELL_HALF_WIDTH,
)


class Neighborhood(NamedTuple):
    """Directed pairs of atoms (batch indices) with weights in (0, 1]."""

    receiver: Tensor
    sender: Tensor
    weight: Tensor


_COVALENT_RADII: dict[tuple[str, torch.dtype], Tensor] = {}


def covalent_radii(device: torch.device | str, dtype: torch.dtype = torch.float32) -> Tensor:
    """Covalent radii (A) by atomic number (ase.data.covalent_radii, Cordero et al. 2008)."""

    key = (str(device), dtype)
    if key not in _COVALENT_RADII:
        from ase.data import covalent_radii as table

        _COVALENT_RADII[key] = torch.as_tensor(table, dtype=dtype, device=device)
    return _COVALENT_RADII[key]


def _tapered_pairs(edge_index: Tensor, step: Tensor) -> Neighborhood:
    """Edges weighted by a cosine from exactly 1 at ``step`` <= 0 to exactly 0 at ``step`` >= 1, zeros dropped."""

    step = step.clamp(0.0, 1.0)
    weight = 0.5 * (1.0 + torch.cos(math.pi * step))
    weight = torch.where(step <= 0.0, 1.0, torch.where(step >= 1.0, 0.0, weight))
    keep = weight > 0.0
    return Neighborhood(edge_index[1].long()[keep], edge_index[0].long()[keep], weight[keep])


def local_shell(atomic_numbers: Tensor, edge_index: Tensor, edge_vectors: Tensor) -> Neighborhood:
    """First coordination shell: d_ij / (r_i + r_j) below EXPERIMENTAL_LOCAL_SHELL, r the covalent radii.

    The weights fall from 1 to 0 within EXPERIMENTAL_LOCAL_SHELL_HALF_WIDTH of it."""

    radii = covalent_radii(edge_vectors.device, edge_vectors.dtype).index_select(0, atomic_numbers.long())
    bond = radii.index_select(0, edge_index[0].long()) + radii.index_select(0, edge_index[1].long())
    scaled = torch.linalg.vector_norm(edge_vectors, dim=1) / bond
    half_width = EXPERIMENTAL_LOCAL_SHELL_HALF_WIDTH
    return _tapered_pairs(edge_index, (scaled - (EXPERIMENTAL_LOCAL_SHELL - half_width)) / (2.0 * half_width))


def local_pooling(
    edge_index: Tensor, edge_vectors: Tensor, cutoff: float, taper: float = EXPERIMENTAL_LOCAL_POOLING_TAPER_A
) -> Neighborhood:
    """Cutoff sphere: weight 1 up to ``cutoff - taper`` and 0 from ``cutoff`` (A)."""

    distance = torch.linalg.vector_norm(edge_vectors, dim=1)
    return _tapered_pairs(edge_index, (distance - (cutoff - taper)) / taper)


def neighborhood_regions(
    atomic_numbers: Tensor, edge_index: Tensor, edge_vectors: Tensor, cutoff: float
) -> dict[str, Neighborhood]:
    """Region arguments of ThermodynamicHead.coefficients: first shell and cutoff sphere."""

    return {
        "neighborhood": local_shell(atomic_numbers, edge_index, edge_vectors),
        "pooling": local_pooling(edge_index, edge_vectors, cutoff),
    }


def neighborhood_composition(neighborhood: Neighborhood, atomic_numbers: Tensor, n_elements: int) -> Tensor:
    """``[atoms, n_elements]`` weighted element counts of each atom's neighborhood."""

    numbers = atomic_numbers.long()
    composition = F.one_hot(numbers, n_elements).to(neighborhood.weight.dtype)
    index = (neighborhood.receiver, numbers.index_select(0, neighborhood.sender))
    return composition.index_put_(index, neighborhood.weight, accumulate=True)


def _total_weights(pooling: Neighborhood, n_atoms: int) -> Tensor:
    return pooling.weight.new_ones(n_atoms).index_add_(0, pooling.receiver, pooling.weight)


def pooled_means(values: Tensor, pooling: Neighborhood, neighbors: Tensor | None = None) -> Tensor:
    """``[atoms, k]`` weighted means of the rows ``values`` over each atom's neighborhood.

    ``neighbors`` holds the rows of ``pooling.sender`` if already selected."""

    weight = pooling.weight.to(values.dtype)
    totals = values.clone()
    neighbors = values.index_select(0, pooling.sender) if neighbors is None else neighbors
    totals.index_add_(0, pooling.receiver, weight.unsqueeze(1) * neighbors)
    counts = values.new_ones(values.shape[0]).index_add_(0, pooling.receiver, weight)
    return totals / counts.unsqueeze(1)


def pooled_extreme(
    values: Tensor, pooling: Neighborhood, reduce: str, neighbors: Tensor | None = None
) -> Tensor:
    """Largest ("amax") or smallest ("amin") of ``w_ij v_j + (1 - w_ij) v_i`` over each atom's neighborhood."""

    weight = pooling.weight.to(values.dtype).reshape(-1, *[1] * (values.ndim - 1))
    neighbors = values.index_select(0, pooling.sender) if neighbors is None else neighbors
    blended = weight * neighbors + (1.0 - weight) * values.index_select(0, pooling.receiver)
    index = pooling.receiver.reshape(weight.shape).expand_as(blended)
    return values.clone().scatter_reduce(0, index, blended, reduce=reduce, include_self=True)


def pooled_composition(pooling: Neighborhood, atomic_numbers: Tensor, n_elements: int) -> Tensor:
    """``[atoms, n_elements]`` element fractions, the pooled_means of the one-hot elements."""

    counts = neighborhood_composition(pooling, atomic_numbers, n_elements)
    return counts / _total_weights(pooling, atomic_numbers.shape[0]).unsqueeze(1)


def balanced_pooling(pooling: Neighborhood, n_atoms: int) -> tuple[Tensor, Tensor]:
    """Weights of the symmetric (Metropolis-Hastings) average, as ``(edges, diagonal)``.

    a_ij = w_ij / max(W_i, W_j) with W_i = 1 + sum_j w_ij, and a_ii = 1 - sum_j a_ij. Rows sum to 1 and a is symmetric,
    so repeated passes converge to the plain mean over the atoms of a connected structure."""

    totals = _total_weights(pooling, n_atoms)
    larger = torch.maximum(totals.index_select(0, pooling.receiver), totals.index_select(0, pooling.sender))
    edges = pooling.weight / larger
    diagonal = 1.0 - edges.new_zeros(n_atoms).index_add_(0, pooling.receiver, edges)
    return edges, diagonal


def balanced_means(values: Tensor, pooling: Neighborhood, edges: Tensor, diagonal: Tensor) -> Tensor:
    """One pass of the symmetric average over the rows ``values``, with the weights of balanced_pooling."""

    neighbors = edges.to(values.dtype).unsqueeze(1) * values.index_select(0, pooling.sender)
    moved = values.new_zeros(values.shape).index_add_(0, pooling.receiver, neighbors)
    return diagonal.to(values.dtype).unsqueeze(1) * values + moved


def balanced_composition(
    pooling: Neighborhood, atomic_numbers: Tensor, n_elements: int, edges: Tensor, diagonal: Tensor
) -> Tensor:
    """``[atoms, n_elements]`` balanced_means of the one-hot elements."""

    numbers = atomic_numbers.long()
    composition = diagonal.unsqueeze(1) * F.one_hot(numbers, n_elements).to(edges.dtype)
    return composition.index_put_((pooling.receiver, numbers.index_select(0, pooling.sender)), edges, accumulate=True)


def sphere_means(
    values: Tensor | None,
    pooling: Neighborhood,
    passes: int,
    weights: str,
    *,
    atomic_numbers: Tensor | None = None,
    n_elements: int | None = None,
) -> Tensor:
    """``[atoms, k]`` means of the rows ``values`` over ``pooling``, applied ``passes`` times.

    ``weights`` is "balanced" (balanced_means) or "pooling" (pooled_means). With ``values`` None: the element fractions
    of ``atomic_numbers``."""

    if weights not in ("balanced", "pooling"):
        raise ValueError(f"unknown sphere-mean weights {weights!r}")
    if values is None and (atomic_numbers is None or n_elements is None):
        raise ValueError("the sphere composition needs atomic_numbers and n_elements")
    balanced = weights == "balanced"
    if balanced:
        n_atoms = atomic_numbers.shape[0] if values is None else values.shape[0]
        edges, diagonal = balanced_pooling(pooling, n_atoms)
    remaining = int(passes)
    if values is None:
        remaining -= 1
        if balanced:
            values = balanced_composition(pooling, atomic_numbers, n_elements, edges, diagonal)
        else:
            values = pooled_composition(pooling, atomic_numbers, n_elements)
    for _ in range(remaining):
        values = balanced_means(values, pooling, edges, diagonal) if balanced else pooled_means(values, pooling)
    return values
