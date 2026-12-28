"""Grueneisen form: volume dependence of an atom's vibrational free energy.

Every spectrum temperature follows ``d ln theta / d ln V = -gamma (V / V0)^q``, so

    ln(theta(V) / theta(V0)) = -gamma ((V / V0)^q - 1) / q,

and the harmonic energy ``E`` exerts the Mie-Grueneisen thermal pressure ``P_th = gamma(V) E / V``.  Columns 7 and 8 of
the equation-of-state rows hold ``gamma`` and ``q``, columns 2 and 5 the parameters of the single spectral components.
"""

from __future__ import annotations

import math
from functools import cache
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from .anharmonic import (
    ANHARMONIC_BOUND_EV,
    AnharmonicVolumeScale,
    anharmonic_coefficients,
    anharmonic_free_energy,
    anharmonic_volume_scale,
)
from .coefficients import BOLTZMANN_EV_PER_K
from .equation_of_state import STATIC_OPTIONS, gruneisen_static_state
from .spectrum import (
    ZERO_POINT_FACTORS,
    spectral_component_energies,
    spectral_component_slopes,
    spectral_corrections,
    spectral_free_energy,
    spectral_thermal_energy,
    spectral_zero_point_energy,
)
from .tensors import check_query_shapes, device_constant, in_working_dtype

GRUNEISEN_OFFSET = 1.2  # gamma = 1.46 at zero network output
GRUNEISEN_Q_BOUND = 3.0
# Columns that shift gamma of two spectral components (the static isotherm does not use them).
GRUNEISEN_COMPONENT_COLUMNS = (2, 5)

# --------------------------------------------------------------------------------------------- parameters


@cache
def gruneisen_negative_offset(negative_bound: float) -> float:
    """Raw offset ``o_m`` with ``softplus(o_m) - m = softplus(GRUNEISEN_OFFSET)``, ``m = negative_bound``."""

    target = math.log1p(math.exp(GRUNEISEN_OFFSET)) + float(negative_bound)
    return target + math.log(-math.expm1(-target))  # softplus^-1(target) = ln(e^target - 1)


def gruneisen_parameter(raw_gamma: Tensor, negative_bound: float = 0.0) -> Tensor:
    """``gamma = softplus(c + 1.2) > 0``, or with ``m = negative_bound > 0`` ``softplus(c + o_m) - m > -m``.

    A negative ``gamma`` gives negative thermal expansion.  Both forms agree at ``c = 0``.
    """

    if negative_bound == 0.0:
        return F.softplus(raw_gamma + GRUNEISEN_OFFSET)
    if not 0.0 < negative_bound < math.inf:
        raise ValueError("gruneisen_negative_bound must be nonnegative and finite")
    bound = float(negative_bound)
    return F.softplus(raw_gamma + gruneisen_negative_offset(bound)) - bound


def gruneisen_parameters(
    eos_coefficients: Tensor, negative_bound: float = 0.0, spectral_components: bool = False
) -> Tensor:
    """``gamma`` of raw rows, ``g(c7)`` (:func:`gruneisen_parameter`), ``[rows]``.

    With ``spectral_components`` the values ``g(c7)``, ``g(c7 + c2)`` and ``g(c7 + c5)`` of the Debye and the two
    Einstein components, ``[rows, 3]``.
    """

    raw = eos_coefficients[:, 7]
    if spectral_components:
        first, second = (eos_coefficients[:, column] for column in GRUNEISEN_COMPONENT_COLUMNS)
        raw = raw.unsqueeze(1) + torch.stack((torch.zeros_like(raw), first, second), dim=1)
    return gruneisen_parameter(raw, negative_bound)


def gruneisen_volume_exponent(raw_exponent: Tensor, exponent_range: tuple[float, float] | None = None) -> Tensor:
    """Volume exponent ``q = 3 tanh(c / 3)``, or a value in ``exponent_range = (low, high)``, ``low < 0 < high``.

    With ``m`` the middle and ``h`` the half width of the range, ``q = m + h tanh(c / h - atanh(m / h))``, which is
    zero at ``c = 0``.
    """

    if exponent_range is None:
        return GRUNEISEN_Q_BOUND * torch.tanh(raw_exponent / GRUNEISEN_Q_BOUND)
    low, high = (float(value) for value in exponent_range)
    if not low < 0.0 < high:
        raise ValueError("the Grueneisen exponent range must contain zero")
    middle, half = 0.5 * (low + high), 0.5 * (high - low)
    return middle + half * torch.tanh(raw_exponent / half + math.atanh(-middle / half))


def compression_seen(log_ratio: Tensor, cap: float | None) -> tuple[Tensor, Tensor | None]:
    """Log compression that enters the thermal terms, ``C tanh(ln(V / V0) / C)``, and its derivative in ``ln V``.

    Without a cap ``C`` it is ``ln(V / V0)``, and the derivative is None.
    """

    if cap is None:
        return log_ratio, None
    if not 0.0 < cap < math.inf:
        raise ValueError("the compression cap must be positive and finite")
    bounded = torch.tanh(log_ratio / float(cap))
    return float(cap) * bounded, 1.0 - bounded.square()


class SpectrumScaling(NamedTuple):
    """Spectrum temperatures of rows at a compression; ``[rows]``, or ``[rows, 3]`` with one gamma per component."""

    theta_scale: Tensor  # theta(V) / theta(V0)
    gamma: Tensor  # -d ln theta / d ln V in the compression seen
    log_ratio: Tensor  # [rows], compression_seen
    compression_slope: Tensor | None  # [rows]


def spectrum_scaling(
    eos_coefficients: Tensor,
    log_volume_ratio: Tensor,
    *,
    log_scale_bound: float | None = None,
    negative_bound: float = 0.0,
    spectral_components: bool = False,
    exponent_range: tuple[float, float] | None = None,
    compression_cap: float | None = None,
) -> SpectrumScaling:
    """``theta(V) / theta(V0)`` and ``gamma(V)`` at ``ln(V / V0)`` by the equations above.

    ``log_scale_bound`` (``L``) replaces ``ln(theta / theta0)`` by ``L tanh(. / L)``.  It keeps the spectrum of an atom
    finite whose static isotherm collapses under pressure (tiny ``B0``, ``q < 0``).
    """

    gamma = gruneisen_parameters(eos_coefficients, negative_bound, spectral_components)
    exponent = gruneisen_volume_exponent(eos_coefficients[:, 8], exponent_range)
    log_ratio, compression_slope = compression_seen(log_volume_ratio, compression_cap)
    q, compression = exponent, log_ratio
    if spectral_components:  # the components share the atom's exponent and compression
        q, compression = exponent.unsqueeze(1), log_ratio.unsqueeze(1)
    small = q.abs() < 1.0e-4
    safe = torch.where(small, torch.ones_like(q), q)
    log_scale = torch.where(small, -gamma * compression, -gamma * torch.expm1(safe * compression) / safe)
    local_gamma = gamma * torch.exp(q * compression)
    if log_scale_bound is not None:
        if log_scale_bound <= 0.0:
            raise ValueError("log_scale_bound must be positive")
        bounded = torch.tanh(log_scale / float(log_scale_bound))
        log_scale = float(log_scale_bound) * bounded
        local_gamma = local_gamma * (1.0 - bounded.square())
    return SpectrumScaling(torch.exp(log_scale), local_gamma, log_ratio, compression_slope)


# --------------------------------------------------------------------------- vibrational terms at a volume


class GruneisenVibration(NamedTuple):
    """Vibrational free energy of each row at its volume and the energies behind its thermal pressure, eV."""

    free_energy_eV: Tensor
    # P_th V = gamma E, plus the explicit volume dependence of a coupled anharmonic term.
    gamma_energy_eV: Tensor
    volume_slope_eV: Tensor | None = None  # exact -dF/d ln V, with volume_slope=True


def gruneisen_vibration(
    zero_pressure_coefficients: Tensor,
    eos_coefficients: Tensor,
    temperature_K: Tensor,
    log_volume_ratio: Tensor,
    *,
    temperature_scale_K: float = 4000.0,
    einstein_temperature_min: float = 1.0e-4,
    statistics: str = "quantum",
    classical: Tensor | None = None,
    linear_correction: bool = True,
    anharmonic: bool = False,
    anharmonic_bound_eV: float = ANHARMONIC_BOUND_EV,
    anharmonic_offset: bool = False,
    anharmonic_rows: Tensor | None = None,
    anharmonic_volume_coupling: bool = False,
    anharmonic_zero_point: bool = False,
    log_scale_bound: float | None = None,
    negative_bound: float = 0.0,
    spectral_components: bool = False,
    exponent_range: tuple[float, float] | None = None,
    compression_cap: float | None = None,
    overflow_safe: bool = False,
    volume_slope: bool = False,
) -> GruneisenVibration:
    """Vibrational part of the Gibbs energy at ``ln(V / V0)``, all inputs ``[rows, ...]`` in one dtype.

    Spectral options are those of :func:`tips.thermo.spectrum.spectral_free_energy`, and volume options those of
    :func:`spectrum_scaling`.  Further options:

    - ``anharmonic_volume_coupling``: the last zero-pressure column is the exponent of the factor ``s(V)`` on the
      terms in ``a2`` and ``a3`` (:func:`tips.thermo.anharmonic.anharmonic_volume_scale`).  The gamma energy includes
      their thermal pressure ``-(d ln s / d ln V) F_anh / V``.
    - ``anharmonic_zero_point``: zero these terms at ``phi_0``, their value at ``T = 0`` ("quantum_zp").
    - ``volume_slope``: also return the exact ``-dF/d ln V``, which adds to the gamma energy the volume dependence of
      the polynomial and anharmonic terms through ``phi``.
    """

    zero = zero_pressure_coefficients
    scaling = spectrum_scaling(
        eos_coefficients,
        log_volume_ratio,
        log_scale_bound=log_scale_bound,
        negative_bound=negative_bound,
        spectral_components=spectral_components,
        exponent_range=exponent_range,
        compression_cap=compression_cap,
    )
    coupling = None
    if anharmonic_volume_coupling:
        coupling = anharmonic_volume_scale(zero[:, -1], scaling.log_ratio)
        zero = zero[:, :-1]
    reduced = temperature_K / float(temperature_scale_K)
    spectrum = {
        "statistics": statistics,
        "einstein_temperature_min": einstein_temperature_min,
        "theta_scale": scaling.theta_scale,
        "classical": classical,
        "overflow_safe": overflow_safe,
    }
    phi = spectral_thermal_energy(zero, reduced, **spectrum)
    phi_0 = None
    if anharmonic_zero_point and anharmonic and statistics == "quantum_zp":
        phi_0 = spectral_zero_point_energy(
            zero,
            einstein_temperature_min=einstein_temperature_min,
            theta_scale=scaling.theta_scale,
            classical=classical,
        )
    free_energy = spectral_free_energy(
        zero,
        temperature_K,
        temperature_scale_K=temperature_scale_K,
        temperature_variable=phi,
        linear_correction=linear_correction,
        anharmonic=anharmonic,
        anharmonic_bound_eV=anharmonic_bound_eV,
        anharmonic_offset=anharmonic_offset,
        anharmonic_rows=anharmonic_rows,
        anharmonic_scale=None if coupling is None else coupling.scale,
        anharmonic_reference=phi_0,
        **spectrum,
    )

    unit = 3.0 * BOLTZMANN_EV_PER_K * float(temperature_scale_K)  # eV per atom and unit of phi
    if spectral_components:
        components = spectral_component_energies(zero, reduced, **spectrum)
        gamma_energy = unit * (scaling.gamma * components).sum(dim=1)
    else:
        gamma_energy = scaling.gamma * (unit * phi)
    if coupling is not None:
        explicit = coupling.exponent * (
            coupling.scale * anharmonic_free_energy(zero, phi, anharmonic_bound_eV, phi_0)
        )
        gamma_energy = gamma_energy - _on_rows(explicit, anharmonic_rows)
    slope = None
    if volume_slope:
        phi_slope, phi_0_slope = _correction_slopes(
            zero,
            phi,
            phi_0,
            coupling,
            linear_correction=linear_correction,
            anharmonic=anharmonic,
            anharmonic_bound_eV=anharmonic_bound_eV,
            anharmonic_rows=anharmonic_rows,
        )
        slope = _harmonic_slope(zero, reduced, scaling.gamma, unit, phi_slope, phi_0_slope, spectrum)
        if coupling is not None:
            explicit = (
                coupling.exponent * coupling.scale * anharmonic_free_energy(zero, phi, anharmonic_bound_eV, phi_0)
            )
            slope = slope - _on_rows(explicit, anharmonic_rows)
    if scaling.compression_slope is not None:  # from the compression seen to ln V
        gamma_energy = gamma_energy * scaling.compression_slope
        slope = None if slope is None else slope * scaling.compression_slope
    return GruneisenVibration(free_energy, gamma_energy, slope)


def _on_rows(values: Tensor, rows: Tensor | None) -> Tensor:
    """The values on the flagged rows and zero elsewhere (all rows if None)."""

    return values if rows is None else torch.where(rows, values, torch.zeros_like(values))


def _correction_slopes(
    zero: Tensor,
    phi: Tensor,
    phi_0: Tensor | None,
    coupling: AnharmonicVolumeScale | None,
    *,
    linear_correction: bool,
    anharmonic: bool,
    anharmonic_bound_eV: float,
    anharmonic_rows: Tensor | None,
) -> tuple[Tensor, Tensor | None]:
    """``dF/d phi`` and ``-dF/d phi_0`` (None without ``phi_0``) of the polynomial and anharmonic terms."""

    linear, quadratic = spectral_corrections(zero)
    slope = 2.0 * quadratic * phi
    if linear_correction:
        slope = slope + linear
    if not anharmonic:
        return slope, None
    a2, a3 = anharmonic_coefficients(zero, anharmonic_bound_eV)

    def anharmonic_slope(value: Tensor) -> Tensor:
        result = 2.0 * a2 * value + 3.0 * a3 * value.square()
        return _on_rows(result if coupling is None else coupling.scale * result, anharmonic_rows)

    return slope + anharmonic_slope(phi), None if phi_0 is None else anharmonic_slope(phi_0)


def _harmonic_slope(
    zero: Tensor,
    reduced: Tensor,
    gamma: Tensor,
    unit: float,
    phi_slope: Tensor,
    phi_0_slope: Tensor | None,
    spectrum: dict[str, object],
) -> Tensor:
    """``-dF/d ln V`` through the spectrum temperatures, ``d ln theta_k / d ln V = -gamma_k``.

    ``sum_k gamma_k w_k [unit phi_k + (dF/d phi) psi_k + (dF/d phi_0) z_k theta_k]``, with ``psi_k`` of
    :func:`tips.thermo.spectrum.spectral_component_slopes` and the zero-point factors ``z_k``.
    """

    energies, slopes, theta, weights = spectral_component_slopes(zero, reduced, **spectrum)
    per_mode = unit * energies
    if phi_0_slope is not None:
        zero_point = theta * device_constant(ZERO_POINT_FACTORS, theta.device, theta.dtype)
        classical = spectrum["classical"]
        if classical is not None:
            zero_point = torch.where(classical.unsqueeze(1), torch.zeros_like(zero_point), zero_point)
        per_mode = per_mode - phi_0_slope.unsqueeze(1) * zero_point
    per_mode = per_mode + phi_slope.unsqueeze(1) * slopes
    if gamma.ndim == 1:
        gamma = gamma.unsqueeze(1)
    return (gamma * weights * per_mode).sum(dim=1)


# ------------------------------------------------------------------------ terms at the static volume V_M(P)


class GruneisenTerms(NamedTuple):
    """Terms of each row's Gibbs energy at its static volume ``V_M(P)``, without the thermal expansion."""

    static_eV: Tensor  # int_0^P V_M dP
    vibrational_eV: Tensor
    gamma_energy_eV: Tensor  # P_th V_M (GruneisenVibration)
    volume_A3: Tensor  # V_M
    bulk_modulus_GPa: Tensor  # B_M
    reference_volume_A3: Tensor  # V0
    reference_bulk_modulus_GPa: Tensor  # B0
    pressure_derivative: Tensor  # B'


def split_static_options(options: dict[str, object]) -> tuple[dict[str, object], dict[str, object]]:
    """Options of :func:`gruneisen_terms` divided into those of the static isotherm and of the vibration."""

    static = {name: value for name, value in options.items() if name in STATIC_OPTIONS}
    return static, {name: value for name, value in options.items() if name not in STATIC_OPTIONS}


def gruneisen_terms(
    zero_pressure_coefficients: Tensor,
    eos_coefficients: Tensor,
    temperature_K: Tensor,
    pressure_GPa: Tensor,
    **options: object,
) -> GruneisenTerms:
    """Static and vibrational terms of raw rows at ``(T, P)``.

    ``options`` are those of :func:`tips.thermo.equation_of_state.decode_murnaghan_parameters` at ``x = 0`` and of
    :func:`gruneisen_vibration`.
    """

    check_query_shapes(temperature_K, pressure_GPa)
    if options.get("anharmonic_volume_coupling") and not options.get("anharmonic"):
        raise ValueError("anharmonic_volume_coupling needs anharmonic=True")
    eos, zero, temperature, pressure = in_working_dtype(
        eos_coefficients, zero_pressure_coefficients, temperature_K, pressure_GPa
    )
    static_options, vibration_options = split_static_options(options)
    static = gruneisen_static_state(eos, pressure, **static_options)
    vibration = gruneisen_vibration(
        zero, eos, temperature, torch.log(static.volume_A3 / static.reference_volume_A3), **vibration_options
    )
    return GruneisenTerms(static.static_eV, vibration.free_energy_eV, vibration.gamma_energy_eV, *static[1:])
