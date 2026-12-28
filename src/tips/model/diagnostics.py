"""Validity flags of the head's queries, and how to join the diagnostics of query subsets."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor

from ..thermo import ResponseDiagnostics


class QueryValidity(NamedTuple):
    """Per-query flags of states outside the valid domain, from the response of the queried level."""

    compliance_nonnegative: Tensor  # dV/dP >= 0 before the bulk modulus is clamped
    volume_nonpositive: Tensor
    heat_capacity_negative: Tensor
    no_minimum: Tensor  # no free energy minimum within the strain cap: one of the next two
    minimum_on_bound: Tensor  # the search ended on the strain cap
    curvature_nonpositive: Tensor  # curvature at or below thermo.EXACT_RELAXATION_MIN_CURVATURE of the static one
    volume_runaway: Tensor  # V outside V_M(P) exp(-+ thermo.EXACT_RELAXATION_STRAIN_CAP), V_M the static isotherm
    entropy_negative: Tensor  # S < -ENTROPY_NEGATIVE_TOLERANCE, quantum statistics only (query modes 0, 3, 4)
    nonfinite: Tensor  # an output is NaN or infinite


# eV/K per atom (1e-4 J/(K mol-atom)), above the float32 rounding of S = 0 at T -> 0
ENTROPY_NEGATIVE_TOLERANCE = 1.0e-9


def _merged_diagnostics(parts: list[tuple[Tensor, ResponseDiagnostics]], n_queries: int) -> ResponseDiagnostics:
    """Join the diagnostics of disjoint query subsets, each with its indices.

    Where a subset lacks a field, a flag is False and a value NaN. A field that no subset has is None."""

    merged: dict[str, Tensor | None] = {}
    for name in ResponseDiagnostics._fields:
        present = [(indices, getattr(part, name)) for indices, part in parts if getattr(part, name) is not None]
        merged[name] = None
        if present:
            like = present[0][1]
            missing = False if like.dtype == torch.bool else math.nan
            merged[name] = torch.full((n_queries,), missing, dtype=like.dtype, device=like.device)
        for indices, value in present:
            merged[name] = merged[name].to(value.dtype).index_copy(0, indices, value)
    return ResponseDiagnostics(**merged)
