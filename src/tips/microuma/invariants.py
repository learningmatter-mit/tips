"""Rotation invariants of the moments of :mod:`.descriptor`.

The moments of an atom are sums of real harmonics of degree L = 0 to 3 with 128, 16, 8 and 1 channels. The invariants
are the L = 0 moments, the scalar products of the channels of each other degree, and products of three and four
moments of a smaller number of projected channels.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor, nn

# Couplings and channel weights are rounded to float32 in every dtype, the precision of the saved models.
# Degrees of the cubic invariants; (1, 1, 2) has a cheaper form of its own.
_CUBIC_DEGREES = ((1, 2, 3), (2, 2, 2), (2, 3, 3))


class RowLinear(nn.Module):
    """``x @ weight``, with the transposed weight of ``nn.Linear``."""

    def __init__(self, width_in: int, width_out: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(width_in, width_out))

    def forward(self, values: Tensor) -> Tensor:
        return values @ self.weight


def real_harmonics(direction: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Real harmonics ``[..., 2 L + 1]`` for L = 0 to 3 as homogeneous polynomials of ``direction[..., 3]``.

    For a unit vector the squares of each degree add up to 1.
    """

    x, y, z = direction.unbind(dim=-1)
    norm2 = direction.square().sum(dim=-1)
    # (x + iy)^2 and (x + iy)^3
    real2, imag2 = x * x - y * y, 2.0 * x * y
    real3, imag3 = x * real2 - y * imag2, x * imag2 + y * real2
    zz = z * z
    zonal = math.sqrt(3 / 8) * (5.0 * zz - norm2)
    degree_two = (
        math.sqrt(3) / 2 * imag2,
        math.sqrt(3) * y * z,
        1.5 * zz - 0.5 * norm2,
        math.sqrt(3) * x * z,
        math.sqrt(3) / 2 * real2,
    )
    degree_three = (
        math.sqrt(5 / 8) * imag3,
        math.sqrt(15) / 2 * z * imag2,
        zonal * y,
        z * (2.5 * zz - 1.5 * norm2),
        zonal * x,
        math.sqrt(15) / 2 * z * real2,
        math.sqrt(5 / 8) * real3,
    )
    return (
        torch.ones_like(direction[..., :1]),
        direction,
        torch.stack(degree_two, dim=-1),
        torch.stack(degree_three, dim=-1),
    )


def _coupling(degrees: tuple[int, int, int]) -> Tensor:
    """Integral of the products of three harmonics over the unit sphere, with Frobenius norm 1.

    The first nonzero entry is positive. The quadrature, Gauss-Legendre in z and uniform in the azimuth, is exact for
    polynomials up to degree 11.
    """

    nodes, node_weights = np.polynomial.legendre.leggauss(6)
    azimuth = np.arange(12) * (2 * math.pi / 12)
    z, phi = (grid.ravel() for grid in np.meshgrid(nodes, azimuth, indexing="ij"))
    radius = np.sqrt(1.0 - z * z)
    points = torch.from_numpy(np.stack((radius * np.cos(phi), radius * np.sin(phi), z), axis=-1))
    harmonics = real_harmonics(points)
    factors = [harmonics[degree] for degree in degrees]
    coupling = torch.einsum("p,pi,pj,pk->ijk", torch.from_numpy(np.repeat(node_weights, 12)), *factors)
    coupling = coupling / torch.linalg.vector_norm(coupling)
    coupling[coupling.abs() < 1e-12] = 0.0
    return (coupling * coupling[coupling != 0.0][0].sign()).to(torch.float32)


def _channel_pairs(channels: int, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    """The pairs ``first <= second`` in row-major order and the square roots of their numbers of distinct orderings."""

    first, second = torch.triu_indices(channels, channels, device=device)
    return first, second, (1 + (first != second).to(torch.float32)).sqrt()


def _gram_features(moments: Tensor) -> Tensor:
    """Scalar products of the pairs of channels of ``moments[atoms, components, channels]``."""

    first, second, scales = _channel_pairs(moments.shape[-1], moments.device)
    gram = moments.transpose(1, 2) @ moments
    return gram[:, first, second] * scales


def _tensor_matrices(moments: Tensor) -> Tensor:
    """Symmetric traceless matrices ``[atoms, channels, 3, 3]`` of L = 2 moments ``[atoms, 5, channels]``.

    The basis matrices ``B_m`` are orthonormal, with ``v^T B_m v`` equal to ``sqrt(2 / 3)`` times harmonic m of ``v``.
    """

    xy, yz, axial, xz, planar = (moments / math.sqrt(2)).unbind(dim=1)
    axial = axial / math.sqrt(3)
    entries = (planar - axial, xy, xz, xy, -planar - axial, yz, xz, yz, 2.0 * axial)
    return torch.stack(entries, dim=-1).unflatten(-1, (3, 3))


class _CubicInvariants(nn.Module):
    """Products ``sum_ijk C_ijk P_ia Q_jb R_kc`` of the projected moments of three degrees, for all channels a, b, c.

    Channels of equal degrees are taken in non-decreasing order only, with the square root of the number of distinct
    orderings as a factor.
    """

    def __init__(self, degrees: tuple[int, int, int], ranks: Sequence[int]) -> None:
        super().__init__()
        self.degrees = degrees
        channels = [
            triple
            for triple in itertools.product(*(range(ranks[degree - 1]) for degree in degrees))
            if all(degrees[i] != degrees[i + 1] or triple[i] <= triple[i + 1] for i in range(2))
        ]
        scales = [
            math.sqrt(
                math.prod(map(math.factorial, Counter(degrees).values()))
                / math.prod(map(math.factorial, Counter(zip(degrees, triple, strict=True)).values()))
            )
            for triple in channels
        ]
        self.output_dim = len(channels)
        self.register_buffer("coupling", _coupling(degrees), persistent=False)
        self.register_buffer("channels", torch.tensor(channels).T, persistent=False)
        self.register_buffer("scales", torch.tensor(scales, dtype=torch.float32), persistent=False)

    def forward(self, moments: Sequence[Tensor]) -> Tensor:
        first, second, third = (
            moments[degree - 1][..., index] for degree, index in zip(self.degrees, self.channels, strict=True)
        )
        return torch.einsum("ijk,nit,njt,nkt->nt", self.coupling, first, second, third) * self.scales


class DPA4CInvariants(nn.Module):
    """Invariants ``[atoms, output_dim]`` of the normalized moments ``[atoms, 223]``.

    Each degree of the moments is stored by components, ``[2 L + 1, channels]``. ``projected_channels`` are the numbers
    of projected channels for L = 1 and 2. The single channel of L = 3 is not projected.
    """

    def __init__(self, degree_channels: Sequence[int], projected_channels: tuple[int, int]) -> None:
        super().__init__()
        scalars, *channels = degree_channels
        self.moment_sizes = [scalars, *((2 * degree + 1) * width for degree, width in enumerate(channels, start=1))]
        self.channel_alignment = nn.ModuleList(RowLinear(width, width) for width in channels[:2])
        rank_one, rank_two = projected_channels
        self.probe_l1 = RowLinear(channels[0], rank_one)
        self.probe_l2 = RowLinear(channels[1], rank_two)
        ranks = (rank_one, rank_two, channels[2])
        self.cubic = nn.ModuleList(_CubicInvariants(degrees, ranks) for degrees in _CUBIC_DEGREES)
        self.output_dim = scalars + sum(width * (width + 1) // 2 for width in channels)
        self.output_dim += rank_one * (rank_one + 1) // 2 * rank_two  # (1, 1, 2)
        self.output_dim += sum(cubic.output_dim for cubic in self.cubic) + rank_two * rank_one

    def forward(self, moments: Tensor) -> Tensor:
        scalars, *flat = moments.split(self.moment_sizes, dim=-1)
        aligned = [values.unflatten(-1, (2 * degree + 1, -1)) for degree, values in enumerate(flat, start=1)]
        for index, alignment in enumerate(self.channel_alignment):
            aligned[index] = aligned[index] + alignment(aligned[index])
        features = [scalars, *(_gram_features(values) for values in aligned)]
        projected = (self.probe_l1(aligned[0]), self.probe_l2(aligned[1]), aligned[2])
        vectors = projected[0]
        products = _tensor_matrices(projected[1]) @ vectors.unsqueeze(1)  # [atoms, L2 channel, 3, L1 channel]
        first, second, scales = _channel_pairs(vectors.shape[-1], moments.device)
        forms = (vectors[:, None, :, first] * products[..., second]).sum(dim=2) / -math.sqrt(5)
        features.append((forms * scales).transpose(1, 2).flatten(start_dim=1))
        features.extend(cubic(projected) for cubic in self.cubic)
        features.append(products.square().sum(dim=2).flatten(start_dim=1))
        return torch.cat(features, dim=-1)


__all__ = ["DPA4CInvariants", "RowLinear", "real_harmonics"]
