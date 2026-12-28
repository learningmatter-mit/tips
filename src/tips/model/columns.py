"""Shifts of the encoded coefficient columns, and pressure saturation.

Zero-pressure columns hold the spectrum and the anharmonic term, equation-of-state columns V0, B0, B', gamma and q. A
shift of zero leaves a column unchanged to the last bit."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from ..thermo import SPECTRAL_TEMPERATURE_OFFSETS
from .constants import (
    EXPERIMENTAL_ELECTRONIC_START,
    EXPERIMENTAL_NEGATIVE_PRESSURE_FRACTION,
    EXPERIMENTAL_POSITIVE_GAIN,
    EXPERIMENTAL_PRESSURE_BOUND_GPA,
    EXPERIMENTAL_SPECTRAL_BOUND,
    EXPERIMENTAL_SPECTRAL_SCALE,
    R2SCAN_EOS_DERIVATIVE_MIN,
)


def _softplus_inverse(value: Tensor) -> Tensor:
    """``y`` with ``softplus(y) = value`` (``value > 0``)."""

    return value + torch.log(-torch.expm1(-value))


def bounded_output(raw: Tensor, scale: float, bound: float) -> Tensor:
    """``B tanh(s raw / B)``."""

    return bound * torch.tanh(scale * raw / bound)


def positive_output(
    raw: Tensor, scale: float | Tensor, start: float = EXPERIMENTAL_ELECTRONIC_START
) -> Tensor:
    """``scale * softplus(EXPERIMENTAL_POSITIVE_GAIN * raw + c)``, with c such that raw = 0 gives ``scale * start``."""

    return scale * F.softplus(EXPERIMENTAL_POSITIVE_GAIN * raw + math.log(math.expm1(start)))


def shifted_eos_columns(
    eos: Tensor,
    log_bulk: Tensor,
    derivative_shift: Tensor | None = None,
    *,
    bulk_init_offset_GPa: float = 0.0,
) -> Tensor:
    """Columns with B0 times ``exp(log_bulk)`` and B' plus ``derivative_shift``, above R2SCAN_EOS_DERIVATIVE_MIN."""

    columns = list(eos.unbind(dim=1))
    bulk = F.softplus(eos[:, 3] + bulk_init_offset_GPa)
    columns[3] = eos[:, 3] + (_softplus_inverse(bulk * torch.exp(log_bulk)) - _softplus_inverse(bulk))
    if derivative_shift is not None:
        value = F.softplus(eos[:, 6])
        floor = torch.full_like(value, R2SCAN_EOS_DERIVATIVE_MIN)
        target = torch.maximum(value + derivative_shift, torch.minimum(value, floor))
        columns[6] = eos[:, 6] + (_softplus_inverse(target) - _softplus_inverse(value))
    return torch.stack(columns, dim=1)


def _saturated_pressure(
    requested: Tensor, softness: Tensor, batch: Tensor, n_graphs: int, offset: Tensor | None = None
) -> Tensor:
    """Pressure shift per structure: _saturated_atom_pressure at the structure's softest atom."""

    softest = requested.new_full((n_graphs,), torch.inf).scatter_reduce(0, batch, softness, reduce="amin")
    return _saturated_atom_pressure(requested, softest, None if offset is None else offset.to(requested.dtype))


def _saturated_atom_pressure(requested: Tensor, softness: Tensor, offset: Tensor | None = None) -> Tensor:
    """Saturated pressure shifts, ``U tanh(p / U)`` above zero and ``L tanh(p / L)`` below.

    U is EXPERIMENTAL_PRESSURE_BOUND_GPA and L is EXPERIMENTAL_NEGATIVE_PRESSURE_FRACTION times ``softness`` = B0 / B'.
    With ``offset``, a shift already applied, the bounds hold for the sum."""

    lower = EXPERIMENTAL_NEGATIVE_PRESSURE_FRACTION * softness
    upper = torch.full_like(lower, EXPERIMENTAL_PRESSURE_BOUND_GPA)
    if offset is not None:
        lower = torch.clamp_min(lower + offset, 1.0e-6 * lower)
        upper = torch.clamp_min(upper - offset, 1.0e-6 * upper)
    return torch.where(
        requested >= 0.0,
        upper * torch.tanh(requested / upper),
        lower * torch.tanh(requested / lower),
    )


def spectral_log_scale(raw: Tensor) -> Tensor:
    """``dln(theta) = B tanh(s raw / B)`` with EXPERIMENTAL_SPECTRAL_SCALE and EXPERIMENTAL_SPECTRAL_BOUND."""

    return bounded_output(raw, EXPERIMENTAL_SPECTRAL_SCALE, EXPERIMENTAL_SPECTRAL_BOUND)


def scaled_spectrum_columns(zero_pressure: Tensor, log_scale: Tensor) -> Tensor:
    """Zero-pressure columns with the three spectrum temperatures multiplied by ``exp(log_scale)`` per row."""

    offsets = torch.tensor(SPECTRAL_TEMPERATURE_OFFSETS, device=zero_pressure.device, dtype=zero_pressure.dtype)
    thermal = F.softplus(zero_pressure[:, 0:3] + offsets)
    shift = _softplus_inverse(thermal * torch.exp(log_scale).unsqueeze(1)) - _softplus_inverse(thermal)
    return torch.cat((zero_pressure[:, 0:3] + shift, zero_pressure[:, 3:]), dim=1)


MASS_PRIOR_REFERENCE_U = 40.0
# softplus(shift) = 1e-4, so the nonpositive anharmonic offset starts at -0.1 meV.
NONPOSITIVE_OFFSET_RAW_SHIFT = math.log(math.expm1(1.0e-4))
