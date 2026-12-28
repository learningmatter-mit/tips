"""The DPA4C-Plus descriptor: rotation invariants of the moments of an atom's neighborhood.

DPA4C-Plus is a descriptor architecture of DeePMD-kit without message passing, applied here to microUMA's list of
directed edges. Every edge ``j -> i`` has 128 radial channels that depend on the ordered element pair. Their products
with real harmonics, summed over the neighbors, are the L = 0 to 3 moments of atom ``i`` with 128, 16, 8 and 1
channels. The descriptor is made of their rotation invariants (:mod:`.invariants`), the two coordination numbers and
the element embedding.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import MicroUMAConfig
from .invariants import DPA4CInvariants, RowLinear, real_harmonics


def _swiglu(values: Tensor) -> Tensor:
    gate, value = values.chunk(2, dim=-1)
    return F.silu(gate) * value


class PairFiLM(nn.Module):
    """Coefficients of the radial channels for ordered element pairs, from the two element embeddings.

    A linear map of a hidden state is added to a softmax-weighted sum of low-rank experts.
    """

    def __init__(self, config: MicroUMAConfig) -> None:
        super().__init__()
        self.channels, self.radial_modes = config.channels[0], config.radial_modes
        hidden_dim, experts, rank = config.pair_hidden_dim, config.pair_experts, config.pair_expert_rank
        coefficients = self.channels * (2 + self.radial_modes)
        self.hidden = RowLinear(2 * self.channels, 2 * hidden_dim)
        self.output = RowLinear(hidden_dim, coefficients)
        self.router = nn.Linear(hidden_dim, experts, bias=False)
        self.expert_input = nn.Linear(hidden_dim, rank, bias=False)
        self.expert_weight = nn.Parameter(torch.empty(experts, rank, rank))
        self.expert_bias = nn.Parameter(torch.empty(experts, rank))
        self.expert_output = nn.Linear(rank, coefficients, bias=False)

    def forward(self, type_embedding: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Scale and shift ``[Z, Z, channels]`` and mixing ``[Z, Z, channels, radial_modes]`` for center, neighbor."""

        pair_shape = (type_embedding.shape[0], type_embedding.shape[0], self.channels)
        pair_input = torch.cat(
            (type_embedding[:, None, :].expand(pair_shape), type_embedding[None, :, :].expand(pair_shape)), dim=-1
        )
        hidden = _swiglu(self.hidden(pair_input))
        probability = torch.softmax(self.router(hidden), dim=-1)
        latent = F.silu(self.expert_input(hidden))
        expert = torch.einsum("...r,erk->...ek", latent, self.expert_weight)
        expert = F.silu(expert + self.expert_bias)
        mixed = (probability.unsqueeze(-1) * expert).sum(dim=-2)
        logits = 0.1 * self.output(hidden) + self.expert_output(mixed)
        scale, shift, mixing = logits.split(
            (self.channels, self.channels, self.channels * self.radial_modes), dim=-1
        )
        return (
            1.0 + torch.tanh(scale),
            type_embedding[:, None, :] + type_embedding[None, :, :] + torch.tanh(shift),
            torch.tanh(mixing).unflatten(-1, (self.channels, self.radial_modes)),
        )


class DPA4CDescriptor(nn.Module):
    """The descriptor ``[atoms, descriptor_dim]``. The L > 0 moments use the leading radial channels."""

    norm_floor = 0.25
    distance_epsilon = 1.0e-7  # A

    def __init__(self, config: MicroUMAConfig) -> None:
        super().__init__()
        self.cutoff = config.cutoff
        self.degree_channels = config.channels
        self.channels = config.channels[0]
        self.type_embedding = nn.Parameter(torch.empty(config.max_atomic_number + 1, self.channels))
        self.radial_frequencies = nn.Parameter(torch.empty(1, config.radial_basis_size))
        self.radial_hidden = RowLinear(config.radial_basis_size, 2 * config.radial_hidden_dim)
        self.radial_output = RowLinear(config.radial_hidden_dim, self.channels)
        self.radial_mode_head = RowLinear(config.radial_hidden_dim, config.radial_modes)
        self.pair_film = PairFiLM(config)
        self.invariant_readout = DPA4CInvariants(config.channels, config.projected_channels)
        self.descriptor_dim = self.invariant_readout.output_dim + 2 + self.channels

    def _envelope(self, distance: Tensor) -> Tensor:
        """``u^4 (1 + 4x + 10x^2 + 20x^3 + 35x^4)`` with ``u = 1 - r / cutoff`` and ``x = 1 - u``."""

        x = (distance / self.cutoff).clamp(0.0, 1.0)
        polynomial = 1.0 + x * (4.0 + x * (10.0 + x * (20.0 + x * 35.0)))
        return (1.0 - x).square().square() * polynomial

    def _radial_basis(self, distance: Tensor) -> Tensor:
        """``sin(w_k r) / r``."""

        argument = distance * self.radial_frequencies
        return self.radial_frequencies * (torch.sin(argument) / argument)

    def forward(self, atomic_numbers: Tensor, edge_vectors: Tensor, center: Tensor, neighbor: Tensor) -> Tensor:
        center_z, neighbor_z = atomic_numbers[center], atomic_numbers[neighbor]
        distance = torch.sqrt(edge_vectors.square().sum(dim=-1, keepdim=True) + self.distance_epsilon**2)
        direction = edge_vectors / distance
        envelope = self._envelope(distance).squeeze(-1)

        radial_hidden = _swiglu(self.radial_hidden(self._radial_basis(distance)))
        radial = self.radial_output(radial_hidden)
        radial_modes = self.radial_mode_head(radial_hidden)
        scale, shift, mixing = (table[center_z, neighbor_z] for table in self.pair_film(self.type_embedding))
        amplitude = radial * scale + shift
        amplitude = amplitude + (mixing * radial_modes[:, None]).sum(dim=-1)
        amplitude = amplitude * envelope.unsqueeze(-1)

        harmonics = real_harmonics(direction)
        angular_payload = [
            (
                harmonics[degree].unsqueeze(-1)
                * amplitude[:, : self.degree_channels[degree]].unsqueeze(1)
                * envelope[:, None, None]
            ).flatten(start_dim=1)
            for degree in range(1, 4)
        ]
        envelope_squared = envelope.square()
        payload = torch.cat(
            (envelope_squared[:, None], envelope_squared.square()[:, None], amplitude, *angular_payload), dim=-1
        )
        reduced = payload.new_zeros(atomic_numbers.shape[0], payload.shape[1]).index_add(0, center, payload)
        # The scalar moments are divided by sqrt(sum envelope^2 + floor), the others by sqrt(sum envelope^4 + floor).
        divisors = torch.sqrt(reduced[:, :2] + self.norm_floor)
        scalar_end = 2 + self.channels
        scalar = reduced[:, 2:scalar_end] / divisors[:, :1]
        angular = reduced[:, scalar_end:] / divisors[:, 1:2]
        moments = torch.cat((scalar, angular), dim=-1)
        return torch.cat((self.invariant_readout(moments), divisors, self.type_embedding[atomic_numbers]), dim=-1)


__all__ = ["DPA4CDescriptor"]
