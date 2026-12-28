"""The microUMA network: an energy per atom from the invariants of its neighborhood within the cutoff."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import MicroUMAConfig
from .descriptor import DPA4CDescriptor


@dataclass
class Graph:
    """The model input: atoms, directed edges ``[2, E]`` (center, neighbor) and Cartesian lattice offsets [A]."""

    z: Tensor
    pos: Tensor
    cell: Tensor
    atom_batch: Tensor
    edge_index: Tensor
    edge_offsets: Tensor

    @property
    def num_graphs(self) -> int:
        return int(self.cell.shape[0])


def _deformation_gradient(strain: Tensor) -> Tensor:
    """``1 + strain`` as matrices ``[graphs, 3, 3]`` from ``[graphs, 6]`` (xx, yy, zz, yz, xz, xy, with shear 2e)."""

    xx, yy, zz, yz, xz, xy = strain.unbind(dim=-1)
    half = 0.5
    strain_matrix = torch.stack(
        (
            torch.stack((xx, half * xy, half * xz), dim=-1),
            torch.stack((half * xy, yy, half * yz), dim=-1),
            torch.stack((half * xz, half * yz, zz), dim=-1),
        ),
        dim=-2,
    )
    identity = torch.eye(3, dtype=strain.dtype, device=strain.device).expand(strain.shape[0], -1, -1)
    return identity + strain_matrix


class MicroUMA(nn.Module):
    """The network of ``config``. Its tensors come from ``<name>.safetensors``, whose keys are the attribute names.

    A residual multilayer perceptron maps the standardized descriptor to the energy. Every element has a scale and a
    shift for the first hidden layers and a term of its own in the output layer. The cross term is a product of
    projections of the L = 0 moments and of the rest of the descriptor.
    """

    def __init__(self, config: MicroUMAConfig) -> None:
        super().__init__()
        self.config = config
        elements, width = config.max_atomic_number + 1, config.readout_width
        self.dpa4c_descriptor = DPA4CDescriptor(config)
        descriptor_dim, scalars = self.dpa4c_descriptor.descriptor_dim, config.channels[0]
        self.register_buffer("descriptor_calibration_mean", torch.empty(descriptor_dim))
        self.register_buffer("descriptor_calibration_scale", torch.empty(descriptor_dim))

        layers: list[nn.Module] = []
        for index in range(config.readout_layers - 1):
            layers.extend((nn.Linear(descriptor_dim if index == 0 else width, width), nn.SiLU()))
        layers.append(nn.Linear(width, 1))
        # This memory layout selects the matrix product, so it affects the rounding of the energy of a single atom.
        layers[-1].weight = nn.Parameter(torch.empty(width, 1).T)
        self.readout = nn.Sequential(*layers)
        self.species_hidden_film_gamma = nn.Parameter(torch.empty(config.film_layers, elements, width))
        self.species_hidden_film_beta = nn.Parameter(torch.empty(config.film_layers, elements, width))
        self.species_bilinear_type_projection = nn.Linear(scalars, config.species_head_rank, bias=False)
        self.species_bilinear_hidden_projection = nn.Linear(width, config.species_head_rank, bias=False)
        self.cross_scalar_projection = nn.Linear(scalars, config.cross_rank)
        self.cross_geometry_projection = nn.Linear(descriptor_dim - scalars, config.cross_rank)
        self.cross_output = nn.Linear(config.cross_rank, 1, bias=False)
        # Energies per element [eV]
        self.register_buffer("atomic_references", torch.empty(elements))
        self.register_buffer("atomic_reference_correction", torch.empty(elements))

    def forward(self, graph: Graph, strain: Tensor) -> Tensor:
        """Total energy of every structure [eV].

        ``strain`` ``[graphs, 6]`` deforms the structures, in ASE's order xx, yy, zz, yz, xz, xy with engineering
        shear.
        """

        z = graph.z
        if bool(torch.any((z < 1) | (z > self.config.max_atomic_number))):
            raise ValueError(f"atomic numbers must lie in [1, {self.config.max_atomic_number}]")
        center, neighbor = graph.edge_index
        edge_vectors = graph.pos[neighbor] + graph.edge_offsets - graph.pos[center]
        deformation = _deformation_gradient(strain)
        edge_vectors = torch.einsum("eij,ej->ei", deformation[graph.atom_batch[center]], edge_vectors)
        descriptor = self.dpa4c_descriptor(z, edge_vectors, center, neighbor)
        descriptor = (descriptor - self.descriptor_calibration_mean) / self.descriptor_calibration_scale
        energy = self._readout(descriptor, z).squeeze(-1)
        atomic_energy = self.atomic_references[z] + self.atomic_reference_correction[z] + energy
        return atomic_energy.new_zeros(graph.num_graphs).index_add(0, graph.atom_batch, atomic_energy)

    def _film(self, layer: int, hidden: Tensor, z: Tensor) -> Tensor:
        """Scale and shift the first hidden layers by element."""

        if layer >= self.config.film_layers:
            return hidden
        gamma, beta = self.species_hidden_film_gamma[layer, z], self.species_hidden_film_beta[layer, z]
        return (1.0 + gamma) * hidden + beta

    def _readout(self, descriptor: Tensor, z: Tensor) -> Tensor:
        """Energy per atom [eV] without the reference energies, ``[atoms, 1]``."""

        first_layer, *residual_layers, output_layer = self.readout[::2]
        hidden = self._film(0, F.silu(first_layer(descriptor)), z)
        for index, layer in enumerate(residual_layers, start=1):
            hidden = self._film(index, hidden + F.silu(layer(hidden)), z)
        output = output_layer(hidden)
        type_rank = self.species_bilinear_type_projection(self.dpa4c_descriptor.type_embedding)[z]
        hidden_rank = self.species_bilinear_hidden_projection(hidden)
        output = output + (type_rank * hidden_rank).sum(dim=-1, keepdim=True)
        scalars = self.config.channels[0]
        scalar_rank = F.silu(self.cross_scalar_projection(descriptor[..., :scalars]))
        geometry_rank = F.silu(self.cross_geometry_projection(descriptor[..., scalars:]))
        return output + self.cross_output(scalar_rank * geometry_rank)


__all__ = ["Graph", "MicroUMA"]
