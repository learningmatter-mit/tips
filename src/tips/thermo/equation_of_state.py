"""Isotherms ``V(P)`` of an atom and their free energy ``int_0^P V dP`` (volumes in A^3, pressures in GPa).

The raw equation-of-state columns are ``[V0: c0 c1 c2 | B0: c3 c4 c5 | B': c6 c7 c8]``, polynomials of a temperature
variable ``x``.  The static isotherm of the "gruneisen" form has ``x = 0`` and so reads columns 0, 3 and 6 only.  All
isotherms are Murnaghan's, ``V = V0 (1 + B' P / B0)^(-1 / B')`` (constant ``B'``).
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from .coefficients import GPA_A3_TO_EV
from .tensors import check_query_shapes, exprel, in_working_dtype, working_dtype

# Options of the raw rows' decoding (decode_murnaghan_parameters) at x = 0.
STATIC_OPTIONS = (
    "volume_floor_A3",
    "bulk_floor_GPa",
    "bulk_init_offset_GPa",
    "pressure_derivative_floor",
    "reference_volume_A3",
    "anchor_log_volume_bound",
)
# How temperature enters the equation of state: "polynomial" through V0(x), B0(x) and B'(x), "gruneisen" through the
# volume dependence of the spectrum (tips.thermo.gruneisen).
EOS_FORMS = ("polynomial", "gruneisen")


def decode_murnaghan_parameters(
    raw_coefficients: Tensor,
    temperature_variable: Tensor,
    *,
    volume_floor_A3: float = 1.0e-6,
    bulk_floor_GPa: float = 1.0e-3,
    bulk_init_offset_GPa: float = 0.0,
    pressure_derivative_floor: float = 1.001,
    reference_volume_A3: Tensor | None = None,
    anchor_log_volume_bound: float = 0.25,
) -> tuple[Tensor, Tensor, Tensor]:
    """``V0`` (A^3), ``B0`` (GPa) and ``B'`` of raw rows ``[rows, 9]``.

    Each is ``softplus(polynomial in x) + floor`` with ``x = temperature_variable``.  With ``reference_volume_A3`` the
    volume is ``V_ref exp(b tanh(c0 / b) + c1 x + c2 x^2)`` instead, where ``b = anchor_log_volume_bound`` bounds the
    static part only.
    """

    if raw_coefficients.ndim != 2 or raw_coefficients.shape[1] != 9:
        raise ValueError("raw_coefficients must have shape [queries, 9]")
    check_query_shapes(temperature_variable)
    if raw_coefficients.shape[0] != temperature_variable.shape[0]:
        raise ValueError("coefficients and temperature must have the same query count")

    dtype = working_dtype(raw_coefficients, temperature_variable)
    coefficients = raw_coefficients.to(dtype=dtype)
    x = temperature_variable.to(device=coefficients.device, dtype=dtype)
    powers = torch.stack((torch.ones_like(x), x, x.square()), dim=1)

    raw_bulk = (coefficients[:, 3:6] * powers).sum(dim=1) + float(bulk_init_offset_GPa)
    raw_derivative = (coefficients[:, 6:9] * powers).sum(dim=1)
    if reference_volume_A3 is None:
        raw_volume = (coefficients[:, 0:3] * powers).sum(dim=1)
        volume = F.softplus(raw_volume) + float(volume_floor_A3)
    else:
        if anchor_log_volume_bound <= 0.0:
            raise ValueError("anchor_log_volume_bound must be positive")
        reference = reference_volume_A3.to(device=coefficients.device, dtype=dtype)
        if reference.shape != x.shape:
            raise ValueError("reference_volume_A3 needs one entry per coefficient row")
        bound = float(anchor_log_volume_bound)
        log_ratio = (
            bound * torch.tanh(coefficients[:, 0] / bound) + coefficients[:, 1] * x + coefficients[:, 2] * x.square()
        )
        volume = reference * torch.exp(log_ratio) + float(volume_floor_A3)
    bulk = F.softplus(raw_bulk) + float(bulk_floor_GPa)
    pressure_derivative = F.softplus(raw_derivative) + float(pressure_derivative_floor)
    return volume, bulk, pressure_derivative


def static_parameters(eos_coefficients: Tensor, **options: object) -> tuple[Tensor, Tensor, Tensor]:
    """``V0``, ``B0`` and ``B'`` at ``x = 0`` (``options`` as in :func:`decode_murnaghan_parameters`)."""

    zeros = eos_coefficients.new_zeros(eos_coefficients.shape[:1])
    return decode_murnaghan_parameters(eos_coefficients, zeros, **options)


def murnaghan_volume_and_integral(
    reference_volume_A3: Tensor,
    reference_bulk_modulus_GPa: Tensor,
    pressure_derivative: Tensor,
    pressure_GPa: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """``(int_0^P V dP [eV], V, B)`` of the Murnaghan isotherm, finite at ``B' = 1``."""

    check_query_shapes(reference_volume_A3, reference_bulk_modulus_GPa, pressure_derivative, pressure_GPa)
    volume0, bulk0, derivative, pressure = in_working_dtype(
        reference_volume_A3, reference_bulk_modulus_GPa, pressure_derivative, pressure_GPa
    )
    # The clamp keeps pressures beyond the spinodal P = -B0 / B' finite.
    compression = (1.0 + derivative * pressure / bulk0).clamp_min(torch.finfo(volume0.dtype).tiny)
    log_compression = torch.log(compression)
    volume = volume0 * torch.exp(-log_compression / derivative)
    bulk = bulk0 + derivative * pressure

    exponent = (derivative - 1.0) / derivative * log_compression
    integral_GPa_A3 = volume0 * (bulk0 / derivative) * log_compression * exprel(exponent)
    return integral_GPa_A3 * GPA_A3_TO_EV, volume, bulk


# ----------------------------------------------------------------------------------------- static isotherm


def static_energy(
    reference_volume_A3: Tensor,
    reference_bulk_modulus_GPa: Tensor,
    pressure_derivative: Tensor,
    log_volume_ratio: Tensor,
) -> Tensor:
    """``E(V) - E(V0) = (B0 V0 / B') [(x^(1 - B') - 1) / (B' - 1) + x - 1]`` in eV at ``ln x = ln(V / V0)``.

    Finite at ``B' = 1``.
    """

    log_ratio = log_volume_ratio
    shape = -log_ratio * exprel(-(pressure_derivative - 1.0) * log_ratio) + torch.expm1(log_ratio)
    return reference_volume_A3 * (reference_bulk_modulus_GPa / pressure_derivative) * shape * GPA_A3_TO_EV


def static_pressure(
    reference_bulk_modulus_GPa: Tensor, pressure_derivative: Tensor, log_volume_ratio: Tensor
) -> Tensor:
    """Pressure of the isotherm in GPa at ``ln(V / V0)``."""

    return (reference_bulk_modulus_GPa / pressure_derivative) * torch.expm1(-pressure_derivative * log_volume_ratio)


class StaticState(NamedTuple):
    """Static isotherm of each row at its pressure."""

    static_eV: Tensor  # int_0^P V_M dP
    volume_A3: Tensor  # V_M(P)
    bulk_modulus_GPa: Tensor  # B_M(P)
    reference_volume_A3: Tensor  # V0
    reference_bulk_modulus_GPa: Tensor  # B0
    pressure_derivative: Tensor  # B'


def gruneisen_static_state(eos_coefficients: Tensor, pressure_GPa: Tensor, **options: object) -> StaticState:
    """Static state of raw rows (``options`` as in :func:`decode_murnaghan_parameters`)."""

    volume0, bulk0, derivative = static_parameters(eos_coefficients, **options)
    integral, volume, bulk = murnaghan_volume_and_integral(volume0, bulk0, derivative, pressure_GPa)
    return StaticState(integral, volume, bulk, volume0, bulk0, derivative)
