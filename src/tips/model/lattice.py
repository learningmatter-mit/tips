"""Lattice types and neighborhoods from the trunk's graph."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from .config import ModelConfig
from .constants import ELEMENT_STRUCTURE_SHELL
from .regions import local_pooling, neighborhood_regions


def encode_regions(
    config: ModelConfig, atomic_numbers: Tensor, edge_index: Tensor, edge_vectors: Tensor
) -> dict[str, object]:
    """The neighborhood arguments of ThermodynamicHead.coefficients that ``config`` needs, from the trunk's graph."""

    regions: dict[str, object] = {}
    if config.neighborhood_inputs:
        regions.update(neighborhood_regions(atomic_numbers, edge_index, edge_vectors, config.cutoff_A))
    elif config.instability_gate_local:
        regions["pooling"] = local_pooling(edge_index, edge_vectors, config.cutoff_A)
    if config.experimental_local_means:
        regions["local_means"] = config.experimental_local_means_passes, config.experimental_local_means_weights
    if config.experimental_magnetic_tstar_inputs == "lattice":
        regions["atom_lattice"] = element_atom_types(edge_index, edge_vectors, atomic_numbers.shape[0])
    return regions


def element_atom_types(
    edge_index: Tensor, edge_vectors: Tensor, n_atoms: int, shell: float = ELEMENT_STRUCTURE_SHELL
) -> Tensor:
    """``[atoms]`` type of each atom's surroundings, 1 + the index in ELEMENT_STRUCTURE_TYPES.

    Nearest neighbors are the graph neighbors within ``shell`` times the atom's shortest bond: 8 in bcc, 12 in
    close-packed lattices. bcc if the atom and all its nearest neighbors have 8 of them, close_packed if they have 12,
    else complex."""

    receiver = edge_index[1].long()
    distance = torch.linalg.vector_norm(edge_vectors.to(torch.float64), dim=1)
    shortest = torch.full((n_atoms,), math.inf, dtype=torch.float64, device=distance.device)
    shortest = shortest.scatter_reduce(0, receiver, distance, "amin")
    within = distance <= shell * shortest.index_select(0, receiver)
    count = torch.zeros(n_atoms, dtype=torch.long, device=distance.device)
    count.index_add_(0, receiver, within.to(torch.long))
    bond_receiver, bond_sender = receiver[within], edge_index[0].long()[within]

    def every(target: int) -> Tensor:
        off = (count != target).to(torch.long)
        return off.clone().index_add_(0, bond_receiver, off.index_select(0, bond_sender)) == 0

    return torch.where(every(8), 1, torch.where(every(12), 2, 3))
