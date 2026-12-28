"""Periodic neighbor graphs of directed edges, on the CPU with ASE or on the GPU.

:func:`build_nvidia_graph` needs the optional packages ``nvalchemi-toolkit-ops`` and ``warp-lang``. Both functions
give the same edges in a different order, so the results of a model differ by rounding.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from ase.neighborlist import neighbor_list


class NeighborOverflowError(RuntimeError):
    """An atom has more neighbors (``degree``) than the rows of the neighbor matrix can hold."""

    def __init__(self, degree: int, allocation: int) -> None:
        super().__init__(f"an atom has {degree} neighbors, more than neighbor_allocation={allocation}")
        self.degree = degree


def ase_graph(atoms: Any, cutoff: float) -> tuple[np.ndarray, np.ndarray]:
    """``(edge_index [2, E], edge_offsets [E, 3])``, sorted by center.

    ``edge_index`` has the center and the neighbor, and the edge vector is
    ``positions[neighbor] + offset - positions[center]``. Pairs at exactly ``cutoff`` are excluded.
    """

    centers, neighbors, shifts = neighbor_list("ijS", atoms, float(cutoff), self_interaction=False)
    offsets = np.asarray(shifts, dtype=np.float64) @ np.asarray(atoms.cell.array, dtype=np.float64)
    vectors = atoms.positions[neighbors] + offsets - atoms.positions[centers]
    keep = np.linalg.norm(vectors, axis=1) < cutoff
    order = np.argsort(centers[keep], kind="stable")
    edge_index = np.stack((centers[keep][order], neighbors[keep][order])).astype(np.int64)
    return edge_index, offsets[keep][order]


@torch.no_grad()
def build_nvidia_graph(
    positions: torch.Tensor, cell: torch.Tensor, *, cutoff: float, allocation: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(edge_index [2, E], edge_offsets [E, 3])`` of one periodic structure on a CUDA device.

    ``cell`` is ``[1, 3, 3]``. Pairs at exactly ``cutoff`` are included. ``allocation`` is the largest number of
    neighbors per atom, and :class:`NeighborOverflowError` reports a larger one.
    """

    import warp
    from nvalchemiops.torch.neighbors import batch_cell_list

    atom_batch = torch.zeros(positions.shape[0], dtype=torch.long, device=positions.device)
    pbc = torch.ones((1, 3), dtype=torch.bool, device=positions.device)
    fractional = torch.einsum("ni,nij->nj", positions, torch.linalg.inv(cell)[atom_batch])
    wrapped_positions = torch.einsum("ni,nij->nj", fractional - torch.floor(fractional), cell[atom_batch])

    # Warp must run on the stream of the PyTorch tensors. Its default stream is not synchronized with them.
    warp.init()
    torch_stream = torch.cuda.current_stream(positions.device)
    with warp.ScopedStream(warp.stream_from_torch(torch_stream)):
        neighbor_matrix, neighbor_counts, integer_shifts = batch_cell_list(
            wrapped_positions,
            float(cutoff) + 1.0e-6,
            cell,
            pbc,
            atom_batch.to(torch.int32),
            max_neighbors=allocation,
        )
    degree = int(neighbor_counts.max().item())
    if degree > allocation:
        raise NeighborOverflowError(degree, allocation)

    width = neighbor_matrix.shape[1]
    valid = torch.arange(width, device=positions.device)[None, :] < neighbor_counts[:, None]
    centers = torch.arange(positions.shape[0], device=positions.device)[:, None]
    centers = centers.expand_as(neighbor_matrix)[valid].long()
    neighbors = neighbor_matrix[valid].long()
    shifts = integer_shifts[valid].to(dtype=positions.dtype)

    wrapped_offsets = torch.bmm(shifts.unsqueeze(1), cell[atom_batch[centers]]).squeeze(1)
    displacements = wrapped_positions[neighbors] - wrapped_positions[centers] + wrapped_offsets
    within_cutoff = torch.sum(displacements.square(), dim=1) <= cutoff * cutoff
    keep = within_cutoff & torch.any(displacements != 0.0, dim=1)
    centers = centers[keep]
    neighbors = neighbors[keep]
    # The offsets refer to the original positions.
    edge_offsets = displacements[keep] - (positions[neighbors] - positions[centers])
    return torch.stack((centers, neighbors)), edge_offsets


__all__ = ["NeighborOverflowError", "ase_graph", "build_nvidia_graph"]
