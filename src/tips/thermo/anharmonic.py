"""Anharmonic free energy ``s(V) (a2 phi^2 + a3 phi^3) + a0`` of an atom (spectral basis).

``phi`` is the reduced harmonic energy per mode (:func:`tips.thermo.spectrum.spectral_thermal_energy`).  ``s`` is the
optional volume factor of :func:`anharmonic_volume_scale` and ``a0`` the optional offset, constant in ``T`` and ``P``.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor

ANHARMONIC_BOUND_EV = 0.1  # default bound of |a2| and |a3|
# The static reference of a dynamically stabilized phase (e.g. bcc Ti) is a saddle point ~0.1 eV above the basin that
# its MD samples.  The offset a0 holds this difference, which the terms in phi (zero at T = 0) cannot.
ANHARMONIC_OFFSET_BOUND_EV = 0.5
ANHARMONIC_VOLUME_EXPONENT_BOUND = 10.0
ANHARMONIC_VOLUME_LOG_BOUND = 2.0  # bound of |ln s|, for atoms whose static isotherm collapses


def anharmonic_offset_eV(raw_offset: Tensor) -> Tensor:
    """Offset ``a0 = B tanh(c / B)`` in eV, B = 0.5 eV."""

    return ANHARMONIC_OFFSET_BOUND_EV * torch.tanh(raw_offset / ANHARMONIC_OFFSET_BOUND_EV)


def anharmonic_coefficients(raw_coefficients: Tensor, bound_eV: float) -> tuple[Tensor, Tensor]:
    """``a2`` and ``a3`` (eV) from columns 8 and 9, each ``B tanh(c / B)``."""

    bound = float(bound_eV)
    return tuple(bound * torch.tanh(raw_coefficients[:, column] / bound) for column in (8, 9))


def anharmonic_free_energy(
    raw_coefficients: Tensor,
    variable: Tensor,
    anharmonic_bound_eV: float = ANHARMONIC_BOUND_EV,
    reference: Tensor | None = None,
) -> Tensor:
    """``a2 phi^2 + a3 phi^3`` in eV, minus its value at ``phi_0 = reference`` if given."""

    a2, a3 = anharmonic_coefficients(raw_coefficients, anharmonic_bound_eV)
    value = a2 * variable.square() + a3 * variable.pow(3)
    if reference is None:
        return value
    return value - (a2 * reference.square() + a3 * reference.pow(3))


def anharmonic_volume_exponent(raw_exponent: Tensor) -> Tensor:
    """Volume exponent ``k = K tanh(c / K)``, K = 10."""

    bound = ANHARMONIC_VOLUME_EXPONENT_BOUND
    return bound * torch.tanh(raw_exponent / bound)


class AnharmonicVolumeScale(NamedTuple):
    """Volume factor of the anharmonic terms and its logarithmic derivative."""

    scale: Tensor  # s
    exponent: Tensor  # d ln s / d ln V


def anharmonic_volume_scale(raw_exponent: Tensor, log_volume_ratio: Tensor) -> AnharmonicVolumeScale:
    """``s = exp(L tanh(k ln(V / V0) / L))`` with L = 2, at the log compression ``ln(V / V0)``.

    ``s = 1`` at ``V0``, and ``k > 0`` shrinks the anharmonic terms under compression.
    """

    log_bound = ANHARMONIC_VOLUME_LOG_BOUND
    exponent = anharmonic_volume_exponent(raw_exponent)
    bounded = torch.tanh(exponent * log_volume_ratio / log_bound)
    return AnharmonicVolumeScale(torch.exp(log_bound * bounded), exponent * (1.0 - bounded.square()))
