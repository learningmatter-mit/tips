"""Thermal terms of the experimental mode in closed form: electronic and magnetic G, S and C_P."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor

from ..thermo import BOLTZMANN_EV_PER_K
from .constants import EXPERIMENTAL_DOS_TC_K, EXPERIMENTAL_IHJ_P


class ExperimentalTerms(NamedTuple):
    """Decoded corrections of the experimental mode, one row per atom except ``pressure_GPa`` (one per structure).

    Terms that are switched off are zero or None. ``zero_pressure`` has the spectral and anharmonic corrections applied.
    The ``level_*`` fields and ``equation_of_state`` belong to the level the adapter corrects."""

    static_offset_eV: Tensor  # sum of the energy terms below
    pressure_GPa: Tensor
    pressure_constant_eV: Tensor  # G3(0, p) - G3(0, 0)
    electronic_eV_per_K2: Tensor
    zero_pressure: Tensor
    structure_offset_eV: Tensor | None = None  # static_offset term
    composition_offset_eV: Tensor | None = None
    hubbard_offset_eV: Tensor | None = None
    metal_offset_eV: Tensor | None = None
    dos_gamma0_eV_per_K2: Tensor | None = None  # scaled and masked
    dos_gamma1_eV_per_K2: Tensor | None = None
    magnetic_entropy_kB: Tensor | None = None  # L = ln(beta + 1), scaled
    spectral_local_log_scale: Tensor | None = None  # dln(theta)
    magnetic_tstar_K: Tensor | None = None
    level_pressure_GPa: Tensor | None = None  # per structure
    level_offset_eV: Tensor | None = None  # added to the static offset
    equation_of_state: Tensor | None = None  # None: the encoded columns
    atom_pressure_GPa: Tensor | None = None  # with local rules, pressure_GPa is its structure mean
    level_atom_pressure_GPa: Tensor | None = None  # replaces level_pressure_GPa with r2scan_volume_local
    element_electronic_eV_per_K2: Tensor | None = None  # weighted, already part of electronic_eV_per_K2
    # Saturating form of the per-element term, not part of electronic_eV_per_K2: gamma and entropy cap (eV/K).
    capped_electronic_eV_per_K2: Tensor | None = None
    capped_electronic_cap_eV_per_K: Tensor | None = None


def electronic_dos_terms(
    temperature: Tensor, gamma0: Tensor, gamma1: Tensor, crossover_K: float = EXPERIMENTAL_DOS_TC_K
) -> tuple[Tensor, Tensor, Tensor]:
    """``(G, S, C_P)`` of the electronic DOS term (eV, eV/K per atom).

    With ``x = T^2 / (T^2 + Tc^2)``: ``S = T [g0 + (g1 - g0) x]``, ``C_P = T [g0 + (g1 - g0)(3 x - 2 x^2)]``
    (nonnegative for ``g1 >= g0 / 9``) and ``G = -(g0 / 2) T^2 - ((g1 - g0) / 2) [T^2 - Tc^2 ln(1 + T^2 / Tc^2)]``."""

    square = temperature.square()
    scale = crossover_K * crossover_K
    x = square / (square + scale)
    change = gamma1 - gamma0
    gibbs = -0.5 * gamma0 * square - 0.5 * change * (square - scale * torch.log1p(square / scale))
    entropy = temperature * (gamma0 + change * x)
    heat_capacity = temperature * (gamma0 + change * x * (3.0 - 2.0 * x))
    return gibbs, entropy, heat_capacity


def ihj_magnetic_terms(temperature_K: Tensor, entropy_kB: Tensor, tstar_K: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """``(G, S, C_P)`` (eV, eV/K per atom) of the Inden-Hillert-Jarl magnetic term with S = 0 at T = 0.

    ``L = ln(beta + 1)`` (``entropy_kB``), ``p`` = EXPERIMENTAL_IHJ_P, ``tau = T / T*``, ``G = H - T S``,
    ``D = 518/1125 + (11692/15975)(1/p - 1)``, ``K = (474/497)(1/p - 1)`` and ``A = 79 / (140 p)``. Below T*, with
    ``g = tau^3/6 + tau^9/135 + tau^15/600``: ``S = k L K (g + tau g') / D``, ``H = k T* L K tau^2 g' / D``,
    ``C_P = k L K tau (2 g' + tau g'') / D``. Above, with ``h = tau^-5/10 + tau^-15/315 + tau^-25/1500``:
    ``S = k L [1 + (h + tau h') / D]``, ``H = k T* L (A + tau^2 h') / D``, ``C_P = k L tau (2 h' + tau h'') / D``."""

    p = EXPERIMENTAL_IHJ_P
    one_over_p = 1.0 / p
    d = 518.0 / 1125.0 + (11692.0 / 15975.0) * (one_over_p - 1.0)
    k_coef = (474.0 / 497.0) * (one_over_p - 1.0)
    a_coef = 79.0 / (140.0 * p)
    temperature = temperature_K.to(entropy_kB.dtype)
    tstar = tstar_K.to(entropy_kB.dtype).clamp_min(1.0e-3)
    tau = (temperature / tstar).clamp_min(0.0)
    low = tau <= 1.0
    t = torch.where(low, tau, torch.ones_like(tau))
    u = torch.where(low, torch.ones_like(tau), tau)
    g = t**3 / 6.0 + t**9 / 135.0 + t**15 / 600.0
    g1 = t**2 / 2.0 + t**8 / 15.0 + t**14 / 40.0
    g2 = t + 8.0 * t**7 / 15.0 + 14.0 * t**13 / 40.0
    h = u**-5 / 10.0 + u**-15 / 315.0 + u**-25 / 1500.0
    h1 = -(u**-6 / 2.0 + u**-16 / 21.0 + u**-26 / 60.0)
    h2 = 3.0 * u**-7 + 16.0 * u**-17 / 21.0 + 26.0 * u**-27 / 60.0
    s_red = torch.where(low, k_coef * (g + t * g1) / d, 1.0 + (h + u * h1) / d)
    h_red = torch.where(low, k_coef * t**2 * g1 / d, (a_coef + u**2 * h1) / d)
    c_red = torch.where(low, k_coef * t * (2.0 * g1 + t * g2) / d, u * (2.0 * h1 + u * h2) / d)
    k_l = BOLTZMANN_EV_PER_K * entropy_kB
    entropy = k_l * s_red
    enthalpy = k_l * tstar * h_red
    return enthalpy - temperature * entropy, entropy, k_l * c_red


def experimental_thermal_terms(
    temperature_K: Tensor,
    electronic_eV_per_K2: Tensor,
    dos_gamma0_eV_per_K2: Tensor | None = None,
    dos_gamma1_eV_per_K2: Tensor | None = None,
    magnetic_entropy_kB: Tensor | None = None,
    magnetic_tstar_K: Tensor | None = None,
    capped_electronic_eV_per_K2: Tensor | None = None,
    capped_electronic_cap_eV_per_K: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """``(G, S, C_P)`` rows, the sum of the terms given.

    Sommerfeld ``G = -gamma T^2 / 2``, the electronic DOS term, the magnetic term (``G = -k T L`` without an ordering
    temperature) and the saturating electronic term."""

    temperature = temperature_K.to(electronic_eV_per_K2.dtype)
    entropy = electronic_eV_per_K2 * temperature
    gibbs = -0.5 * entropy * temperature
    heat_capacity = entropy
    if dos_gamma0_eV_per_K2 is not None and dos_gamma1_eV_per_K2 is not None:
        g, s, c = electronic_dos_terms(temperature, dos_gamma0_eV_per_K2, dos_gamma1_eV_per_K2)
        gibbs, entropy, heat_capacity = gibbs + g, entropy + s, heat_capacity + c
    if magnetic_entropy_kB is not None and magnetic_tstar_K is not None:
        g, s, c = ihj_magnetic_terms(temperature, magnetic_entropy_kB, magnetic_tstar_K)
        gibbs, entropy, heat_capacity = gibbs + g, entropy + s, heat_capacity + c
    elif magnetic_entropy_kB is not None:
        magnetic = BOLTZMANN_EV_PER_K * magnetic_entropy_kB
        gibbs = gibbs - magnetic * temperature
        entropy = entropy + magnetic
    if capped_electronic_eV_per_K2 is not None and capped_electronic_cap_eV_per_K is not None:
        g, s, c = capped_electronic_terms(temperature, capped_electronic_eV_per_K2, capped_electronic_cap_eV_per_K)
        gibbs, entropy, heat_capacity = gibbs + g, entropy + s, heat_capacity + c
    return gibbs, entropy, heat_capacity


def capped_electronic_terms(temperature: Tensor, gamma: Tensor, cap: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """``(G, S, C_P)`` (eV, eV/K per atom) of the saturating Sommerfeld term, zero where ``cap`` is 0.

    With ``x = gamma T / cap``: ``S = cap tanh(x)``, ``G = -cap T ln(cosh x) / x``, ``C_P = gamma T sech^2(x)``."""

    on = cap > 0.0
    safe_cap = torch.where(on, cap, torch.ones_like(cap))
    x = (gamma * temperature / safe_cap).clamp_min(0.0)
    # ln(cosh x) / x, with its series near 0.
    log_cosh = x + torch.log1p(torch.exp(-2.0 * x)) - math.log(2.0)
    small = x < 1.0e-3
    ratio = torch.where(small, 0.5 * x - x.pow(3) / 12.0, log_cosh / torch.where(small, torch.ones_like(x), x))
    tanh = torch.tanh(x)
    zero = torch.zeros_like(x)
    gibbs = torch.where(on, -safe_cap * temperature * ratio, zero)
    entropy = torch.where(on, safe_cap * tanh, zero)
    heat_capacity = torch.where(on, gamma * temperature * (1.0 - tanh.square()), zero)
    return gibbs, entropy, heat_capacity


def _thermal_term_rows(terms: ExperimentalTerms, atom_index: Tensor) -> tuple[Tensor | None, ...]:
    """The arguments of experimental_thermal_terms after the temperature, at the rows ``atom_index``."""

    def rows(value: Tensor | None) -> Tensor | None:
        return None if value is None else value.index_select(0, atom_index)

    return (
        terms.electronic_eV_per_K2.index_select(0, atom_index),
        rows(terms.dos_gamma0_eV_per_K2),
        rows(terms.dos_gamma1_eV_per_K2),
        rows(terms.magnetic_entropy_kB),
        rows(terms.magnetic_tstar_K),
        rows(terms.capped_electronic_eV_per_K2),
        rows(terms.capped_electronic_cap_eV_per_K),
    )
