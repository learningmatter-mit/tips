"""Vibrational free energy of an atom at zero pressure, as a function of temperature.

Spectral basis: the atom's three modes follow a mixture of one Debye and two Einstein spectra with weights ``w_k``
(sum 1) and temperatures ``theta_k``.  With ``phi`` the harmonic energy per mode,

    F = 3 sum_k w_k f_k(T) + c1 phi + c2 phi^2 + anharmonic terms (tips.thermo.anharmonic).

The "polynomial" basis is one Einstein oscillator plus a cubic polynomial instead.
Temperatures are reduced by ``temperature_scale_K``: ``t = T / T_scale``, and energies per mode are in units of
``k_B T_scale`` unless a name ends in ``_eV``.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .anharmonic import (
    ANHARMONIC_BOUND_EV,
    anharmonic_coefficients,
    anharmonic_free_energy,
    anharmonic_offset_eV,
)
from .coefficients import (
    ANHARMONIC_OFFSET_COLUMN,
    BOLTZMANN_EV_PER_K,
    zero_pressure_width,
)
from .tensors import check_query_shapes, device_constant, working_dtype

# "quantum" leaves out the zero-point energy (the convention of zero-point-removed labels), "quantum_zp" includes it.
SPECTRAL_STATISTICS = ("quantum", "quantum_zp", "classical")
# Raw offsets of the Debye and the two Einstein temperatures: 350, 150 and 600 K at zero network output.
SPECTRAL_TEMPERATURE_OFFSETS = (-2.39, -3.26, -1.82)
# Bounds of c1 and c2 (eV).  |c1| < k_B T_scale keeps the sign of the low-temperature entropy.
SPECTRAL_LINEAR_BOUND_EV = 0.25
SPECTRAL_QUADRATIC_BOUND_EV = 1.0
# t^3 / (e^t - 1) is below 1e-20 of its peak beyond t = 60.
DEBYE_INTEGRAL_CAP = 60.0
# Zero-point energy per mode over theta: 3/8 for the Debye spectrum, 1/2 for an Einstein mode.
ZERO_POINT_FACTORS = (0.375, 0.5, 0.5)
_TEMPERATURE_FLOOR = 1.0e-8  # smallest reduced temperature in a denominator
# Reduced spectrum temperature theta / t beyond which a mode's entropy is taken as zero.
_ENTROPY_EXPONENT_CAP = 200.0
_DEBYE_NODES, _DEBYE_WEIGHTS = (
    torch.tensor(values, dtype=torch.float64) for values in np.polynomial.legendre.leggauss(48)
)


@cache
def _debye_rule(device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """Gauss-Legendre nodes and weights on ``[0, 1]``."""

    nodes = 0.5 * (_DEBYE_NODES.to(device=device, dtype=dtype) + 1.0)
    return nodes, 0.5 * _DEBYE_WEIGHTS.to(device=device, dtype=dtype)


def debye_function_3(x: Tensor, *, overflow_safe: bool = False) -> Tensor:
    """Debye function ``D3(x) = 3 / x^3 int_0^x t^3 / (e^t - 1) dt`` by quadrature (relative error below 1e-9).

    ``overflow_safe`` writes the integrand as ``t^3 e^-t / (1 - e^-t)``, whose second-order reverse-mode derivatives
    stay finite in float32.
    """

    dtype = x.dtype
    nodes, weights = _debye_rule(x.device, dtype)
    small = x < 1.0e-3
    safe_x = torch.where(small, torch.ones_like(x), x)
    upper = safe_x.clamp(max=DEBYE_INTEGRAL_CAP)
    t = upper.unsqueeze(-1) * nodes
    if overflow_safe:
        integrand = t.pow(3) * torch.exp(-t) / (-torch.expm1(-t))
    else:
        integrand = t.pow(3) / torch.expm1(t).clamp_min(torch.finfo(dtype).tiny)
    integral = upper * (integrand * weights).sum(dim=-1)
    series = 1.0 - 0.375 * x + 0.05 * x.square()
    return torch.where(small, series, 3.0 * integral / safe_x.pow(3))


def einstein_reduced_energy(einstein_temperature: Tensor, reduced_temperature: Tensor) -> Tensor:
    """Thermal energy ``theta / (e^(theta / t) - 1)`` of an Einstein mode.

    It vanishes with all derivatives as ``t -> 0``, so a smooth function of it obeys the third law.
    """

    exponent = einstein_temperature / reduced_temperature.clamp_min(_TEMPERATURE_FLOOR)
    decay = torch.exp(-exponent)
    return einstein_temperature * decay / (-torch.expm1(-exponent))


# ------------------------------------------------------------------------------------------ spectral basis


def _check_statistics(statistics: str) -> None:
    if statistics not in SPECTRAL_STATISTICS:
        raise ValueError(f"statistics must be one of {SPECTRAL_STATISTICS}")


def spectral_parameters(
    raw_coefficients: Tensor,
    *,
    einstein_temperature_min: float = 1.0e-4,
    theta_scale: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Reduced temperatures ``theta`` (Debye, Einstein 1, Einstein 2) and mixture weights, ``[rows, 3]`` each.

    ``theta_scale`` multiplies the temperatures: one factor per row, or ``[rows, 3]``.
    """

    offsets = device_constant(SPECTRAL_TEMPERATURE_OFFSETS, raw_coefficients.device, raw_coefficients.dtype)
    theta = F.softplus(raw_coefficients[:, 0:3] + offsets) + float(einstein_temperature_min)
    if theta_scale is not None:
        scale = theta_scale.to(dtype=theta.dtype)
        theta = theta * (scale if scale.ndim == 2 else scale.unsqueeze(1))
    return theta, torch.softmax(raw_coefficients[:, 3:6], dim=1)


def _component_energies(
    theta: Tensor, t: Tensor, statistics: str, overflow_safe: bool
) -> tuple[Tensor, Tensor, Tensor]:
    """Quantum energy per mode of the Debye, first and second Einstein spectrum, ``[rows]`` each."""

    debye = t * debye_function_3(theta[:, 0] / t, overflow_safe=overflow_safe)
    first = einstein_reduced_energy(theta[:, 1], t)
    second = einstein_reduced_energy(theta[:, 2], t)
    if statistics == "quantum_zp":
        debye = debye + 0.375 * theta[:, 0]
        first = first + 0.5 * theta[:, 1]
        second = second + 0.5 * theta[:, 2]
    return debye, first, second


def spectral_thermal_energy(
    raw_coefficients: Tensor,
    reduced_temperature: Tensor,
    *,
    statistics: str = "quantum",
    einstein_temperature_min: float = 1.0e-4,
    theta_scale: Tensor | None = None,
    classical: Tensor | None = None,
    overflow_safe: bool = False,
) -> Tensor:
    """Harmonic energy per mode ``phi``, ``[rows]``.

    Quantum: ``w_D t D3(theta_D / t) + sum_i w_i theta_i / (e^(theta_i / t) - 1)``, with the zero-point energies
    ``3 theta_D / 8`` and ``theta_i / 2`` for "quantum_zp".  Classical: ``t``.  Rows flagged by ``classical`` use
    classical statistics whatever ``statistics`` is, so one call can mix them.
    """

    _check_statistics(statistics)
    t = reduced_temperature.clamp_min(_TEMPERATURE_FLOOR)
    if statistics == "classical":
        return t
    theta, weights = spectral_parameters(
        raw_coefficients, einstein_temperature_min=einstein_temperature_min, theta_scale=theta_scale
    )
    debye, first, second = _component_energies(theta, t, statistics, overflow_safe)
    value = weights[:, 0] * debye + weights[:, 1] * first + weights[:, 2] * second
    return value if classical is None else torch.where(classical, t, value)


def spectral_component_energies(
    raw_coefficients: Tensor,
    reduced_temperature: Tensor,
    *,
    statistics: str = "quantum",
    einstein_temperature_min: float = 1.0e-4,
    theta_scale: Tensor | None = None,
    classical: Tensor | None = None,
    overflow_safe: bool = False,
) -> Tensor:
    """Terms ``w_k phi_k`` of :func:`spectral_thermal_energy`, ``[rows, 3]`` (Debye, Einstein 1, Einstein 2)."""

    _check_statistics(statistics)
    t = reduced_temperature.clamp_min(_TEMPERATURE_FLOOR)
    theta, weights = spectral_parameters(
        raw_coefficients, einstein_temperature_min=einstein_temperature_min, theta_scale=theta_scale
    )
    if statistics == "classical":
        return weights * t.unsqueeze(1)
    value = weights * torch.stack(_component_energies(theta, t, statistics, overflow_safe), dim=1)
    if classical is None:
        return value
    return torch.where(classical.unsqueeze(1), weights * t.unsqueeze(1), value)


def spectral_component_slopes(
    raw_coefficients: Tensor,
    reduced_temperature: Tensor,
    *,
    statistics: str = "quantum",
    einstein_temperature_min: float = 1.0e-4,
    theta_scale: Tensor | None = None,
    classical: Tensor | None = None,
    overflow_safe: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """``(phi_k, psi_k, theta_k, w_k)`` with ``psi_k = theta_k d phi_k / d theta_k``, ``[rows, 3]`` each.

    With ``x = theta / t`` and ``n = 1 / (e^x - 1)``, the Einstein modes have ``phi = theta n`` and
    ``psi = theta n (1 - x (1 + n))``, and the Debye spectrum ``phi = t D3(x)`` and ``psi = -3 t D3(x) + 3 theta n``.
    The zero-point energy ``z theta`` adds to both.  Classical modes have ``phi = t`` and ``psi = 0``.
    """

    _check_statistics(statistics)
    t = reduced_temperature.clamp_min(_TEMPERATURE_FLOOR)
    theta, weights = spectral_parameters(
        raw_coefficients, einstein_temperature_min=einstein_temperature_min, theta_scale=theta_scale
    )
    flat = t.unsqueeze(1).expand_as(theta)
    if statistics == "classical":
        return flat, torch.zeros_like(theta), theta, weights
    x = theta / flat
    decay = torch.exp(-x)
    occupation = decay / (-torch.expm1(-x))
    einstein = theta * occupation
    einstein_slope = einstein * (1.0 - x * (1.0 + occupation))
    debye = t * debye_function_3(x[:, 0], overflow_safe=overflow_safe)
    debye_slope = -3.0 * debye + 3.0 * einstein[:, 0]
    energies = torch.cat((debye.unsqueeze(1), einstein[:, 1:]), dim=1)
    slopes = torch.cat((debye_slope.unsqueeze(1), einstein_slope[:, 1:]), dim=1)
    if statistics == "quantum_zp":
        zero_point = theta * device_constant(ZERO_POINT_FACTORS, theta.device, theta.dtype)
        energies, slopes = energies + zero_point, slopes + zero_point
    if classical is not None:
        rows = classical.unsqueeze(1)
        energies = torch.where(rows, flat, energies)
        slopes = torch.where(rows, torch.zeros_like(slopes), slopes)
    return energies, slopes, theta, weights


def spectral_corrections(raw_coefficients: Tensor) -> tuple[Tensor, Tensor]:
    """``c1`` and ``c2`` (eV) from columns 6 and 7, each ``B tanh(c / B)``."""

    linear = SPECTRAL_LINEAR_BOUND_EV * torch.tanh(raw_coefficients[:, 6] / SPECTRAL_LINEAR_BOUND_EV)
    quadratic = SPECTRAL_QUADRATIC_BOUND_EV * torch.tanh(raw_coefficients[:, 7] / SPECTRAL_QUADRATIC_BOUND_EV)
    return linear, quadratic


def _zero_point_energy(theta: Tensor, weights: Tensor) -> Tensor:
    factors = device_constant(ZERO_POINT_FACTORS, theta.device, theta.dtype)
    return (weights * theta * factors).sum(dim=1)


def spectral_zero_point_energy(
    raw_coefficients: Tensor,
    *,
    einstein_temperature_min: float = 1.0e-4,
    theta_scale: Tensor | None = None,
    classical: Tensor | None = None,
) -> Tensor:
    """``phi_0``, the value of :func:`spectral_thermal_energy` at ``T = 0`` with "quantum_zp" statistics.

    ``3 w_D theta_D / 8 + w_1 theta_1 / 2 + w_2 theta_2 / 2``, and zero on ``classical`` rows.
    """

    value = _zero_point_energy(
        *spectral_parameters(
            raw_coefficients, einstein_temperature_min=einstein_temperature_min, theta_scale=theta_scale
        )
    )
    return value if classical is None else torch.where(classical, torch.zeros_like(value), value)


def _harmonic_free_energy(
    theta: Tensor,
    weights: Tensor,
    temperature: Tensor,
    t: Tensor,
    *,
    statistics: str,
    temperature_scale_K: float,
    classical: Tensor | None,
    overflow_safe: bool,
) -> Tensor:
    """Harmonic free energy ``3 sum_k w_k f_k`` in eV per atom (see :func:`spectral_free_energy`)."""

    def classical_harmonic() -> Tensor:
        per_mode = torch.log(theta / t.unsqueeze(1))
        per_mode = torch.cat((per_mode[:, :1] - 1.0 / 3.0, per_mode[:, 1:]), dim=1)
        return 3.0 * BOLTZMANN_EV_PER_K * temperature * (weights * per_mode).sum(dim=1)

    if statistics == "classical":
        return classical_harmonic()
    exponent = theta / t.unsqueeze(1)
    log_terms = torch.log1p(-torch.exp(-exponent).clamp_max(1.0 - torch.finfo(theta.dtype).eps))
    debye = debye_function_3(exponent[:, 0], overflow_safe=overflow_safe)
    per_mode = torch.cat((log_terms[:, :1] - debye.unsqueeze(1) / 3.0, log_terms[:, 1:]), dim=1)
    harmonic = 3.0 * BOLTZMANN_EV_PER_K * temperature * (weights * per_mode).sum(dim=1)
    if statistics == "quantum_zp":
        zero_point = _zero_point_energy(theta, weights)
        harmonic = harmonic + 3.0 * BOLTZMANN_EV_PER_K * float(temperature_scale_K) * zero_point
    return harmonic if classical is None else torch.where(classical, classical_harmonic(), harmonic)


def spectral_free_energy(
    raw_coefficients: Tensor,
    temperature_K: Tensor,
    *,
    temperature_scale_K: float = 4000.0,
    einstein_temperature_min: float = 1.0e-4,
    temperature_variable: Tensor | None = None,
    statistics: str = "quantum",
    anharmonic: bool = False,
    anharmonic_bound_eV: float = ANHARMONIC_BOUND_EV,
    theta_scale: Tensor | None = None,
    linear_correction: bool = True,
    anharmonic_offset: bool = False,
    classical: Tensor | None = None,
    anharmonic_rows: Tensor | None = None,
    overflow_safe: bool = False,
    anharmonic_scale: Tensor | None = None,
    anharmonic_reference: Tensor | None = None,
) -> Tensor:
    """Vibrational free energy of the spectral basis, eV per atom, ``[rows]``.

    ``F = 3 sum_k w_k f_k + c1 phi + c2 phi^2 + s (a2 phi^2 + a3 phi^3) + a0`` with, per mode,

    - quantum: ``f_E = kT ln(1 - e^-x)`` and ``f_D = kT [ln(1 - e^-x) - D3(x) / 3]``, ``x = theta / t``, plus the
      zero-point energy for "quantum_zp",
    - classical: ``f_E = kT ln x`` and ``f_D = kT (ln x - 1/3)``.

    ``linear_correction=False`` drops ``c1 phi``, which can make ``S`` and ``C_P`` negative at low temperature because
    it is first order in the thermal excitation, like the harmonic part.

    ``temperature_variable`` is ``phi`` if already computed.  ``classical`` and ``anharmonic_rows`` (boolean per row)
    select the rows with classical statistics and with the anharmonic terms.  ``anharmonic_scale`` is ``s`` per row (1
    by default), and ``anharmonic_reference`` a ``phi_0`` per row at which the terms in ``a2`` and ``a3`` are zeroed.
    """

    width = zero_pressure_width("spectral", anharmonic, anharmonic_offset)
    if raw_coefficients.ndim != 2 or raw_coefficients.shape[1] != width:
        raise ValueError(f"raw_coefficients must have shape [queries, {width}]")
    _check_statistics(statistics)
    for name, value in (
        ("anharmonic_rows", anharmonic_rows),
        ("anharmonic_scale", anharmonic_scale),
        ("anharmonic_reference", anharmonic_reference),
    ):
        if value is not None and not anharmonic:
            raise ValueError(f"{name} needs anharmonic=True")
    check_query_shapes(temperature_K)
    dtype = working_dtype(raw_coefficients, temperature_K)
    coefficients = raw_coefficients.to(dtype=dtype)

    def like(value: Tensor) -> Tensor:
        return value.to(device=coefficients.device, dtype=dtype)

    temperature = like(temperature_K)
    reduced = temperature / float(temperature_scale_K)
    t = reduced.clamp_min(_TEMPERATURE_FLOOR)
    theta, weights = spectral_parameters(
        coefficients, einstein_temperature_min=einstein_temperature_min, theta_scale=theta_scale
    )
    harmonic = _harmonic_free_energy(
        theta,
        weights,
        temperature,
        t,
        statistics=statistics,
        temperature_scale_K=temperature_scale_K,
        classical=classical,
        overflow_safe=overflow_safe,
    )
    if temperature_variable is None:
        phi = spectral_thermal_energy(
            coefficients,
            reduced,
            statistics=statistics,
            einstein_temperature_min=einstein_temperature_min,
            theta_scale=theta_scale,
            classical=classical,
            overflow_safe=overflow_safe,
        )
    else:
        phi = like(temperature_variable)
    linear, quadratic = spectral_corrections(coefficients)
    value = harmonic + quadratic * phi.square()
    if linear_correction:
        value = value + linear * phi
    if not anharmonic:
        return value
    reference = None if anharmonic_reference is None else like(anharmonic_reference)
    if anharmonic_scale is None:
        a2, a3 = anharmonic_coefficients(coefficients, anharmonic_bound_eV)
        corrected = value + a2 * phi.square() + a3 * phi.pow(3)
        if reference is not None:
            corrected = corrected - (a2 * reference.square() + a3 * reference.pow(3))
    else:
        corrected = value + like(anharmonic_scale) * anharmonic_free_energy(
            coefficients, phi, anharmonic_bound_eV, reference
        )
    if anharmonic_offset:
        corrected = corrected + anharmonic_offset_eV(coefficients[:, ANHARMONIC_OFFSET_COLUMN])
    return corrected if anharmonic_rows is None else torch.where(anharmonic_rows, corrected, value)


def mode_entropy(x: Tensor) -> Tensor:
    """Quantum harmonic entropy per mode in ``k_B`` at ``x = theta / t``, ``[rows, 3, ...]`` (Debye, two Einstein)."""

    x = x.clamp(max=_ENTROPY_EXPONENT_CAP)
    log_term = -torch.log(-torch.expm1(-x))
    einstein = x / torch.expm1(x) + log_term
    debye = (4.0 / 3.0) * debye_function_3(x[:, 0], overflow_safe=True) + log_term[:, 0]
    return torch.cat((debye.unsqueeze(1), einstein[:, 1:]), dim=1)


# ---------------------------------------------------------------------------------------- polynomial basis


def einstein_free_energy(
    raw_coefficients: Tensor,
    temperature_K: Tensor,
    *,
    temperature_scale_K: float = 4000.0,
    einstein_temperature_min: float = 1.0e-4,
) -> Tensor:
    """``3 kT ln(1 - e^(-theta / t)) + c1 t + c2 t^2 + c3 t^3`` in eV per atom, zero at ``T = 0``.

    The columns are ``[unused, c1, c2, c3, raw theta]``.
    """

    if raw_coefficients.ndim != 2 or raw_coefficients.shape[1] != 5:
        raise ValueError("raw_coefficients must have shape [queries, 5]")
    check_query_shapes(temperature_K)
    if raw_coefficients.shape[0] != temperature_K.shape[0]:
        raise ValueError("coefficients and temperature must have the same query count")
    if temperature_scale_K <= 0.0 or einstein_temperature_min <= 0.0:
        raise ValueError("temperature scales must be positive")

    dtype = working_dtype(raw_coefficients, temperature_K)
    coefficients = raw_coefficients.to(dtype=dtype)
    temperature = temperature_K.to(device=coefficients.device, dtype=dtype)
    reduced = temperature / float(temperature_scale_K)
    _, linear, quadratic, cubic, raw_einstein_temperature = coefficients.unbind(dim=1)
    polynomial = linear * reduced + quadratic * reduced.square() + cubic * reduced.pow(3)

    einstein_temperature = F.softplus(raw_einstein_temperature) + float(einstein_temperature_min)
    exponent = einstein_temperature / reduced.clamp_min(_TEMPERATURE_FLOOR)
    exp_negative = torch.exp(-exponent).clamp_max(1.0 - torch.finfo(dtype).eps)
    oscillator = 3.0 * BOLTZMANN_EV_PER_K * temperature * torch.log1p(-exp_negative)
    return polynomial + oscillator
