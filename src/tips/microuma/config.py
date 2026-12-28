"""Architecture of a microUMA model, read from its ``<name>.json``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

FORMAT = "tips-microuma-torch-v1"


@dataclass(frozen=True)
class MicroUMAConfig:
    """Sizes of the network."""

    cutoff: float  # A
    max_atomic_number: int
    channels: tuple[int, int, int, int]  # channels of the moments of degree L = 0 to 3
    radial_basis_size: int
    radial_hidden_dim: int
    radial_modes: int
    pair_hidden_dim: int
    pair_experts: int
    pair_expert_rank: int
    projected_channels: tuple[int, int]  # channels of L = 1 and 2 in the products of three and four moments
    readout_width: int
    readout_layers: int  # with the output layer
    film_layers: int  # hidden layers with a scale and a shift per element
    species_head_rank: int
    cross_rank: int

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> MicroUMAConfig:
        """The sizes in the contents of ``<name>.json``."""

        if record.get("format") != FORMAT:
            raise ValueError(f"unsupported microUMA architecture format {record.get('format')!r}")
        sizes, readout = record["model_config"], record["mechanisms"]
        return cls(
            cutoff=float(sizes["cutoff"]),
            max_atomic_number=sizes["max_atomic_number"],
            channels=tuple(sizes["channels"]),
            radial_basis_size=sizes["radial_basis_size"],
            radial_hidden_dim=sizes["radial_hidden_dim"],
            radial_modes=sizes["radial_modes"],
            pair_hidden_dim=sizes["pair_hidden_dim"],
            pair_experts=sizes["pair_moe_num_experts"],
            pair_expert_rank=sizes["pair_moe_expert_rank"],
            projected_channels=(sizes["cubic_rank_l1"], sizes["cubic_rank_l2"]),
            readout_width=sizes["readout_width"],
            readout_layers=sizes["readout_layers"],
            film_layers=readout["species_hidden_film_stages"],
            species_head_rank=readout["species_bilinear_head_rank"],
            cross_rank=readout["scalar_geometry_cross_tower_rank"],
        )


__all__ = ["MicroUMAConfig"]
