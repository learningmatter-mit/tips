"""Thermal expansion of the Grueneisen form: relaxation of the volume under the thermal pressure.

The terms of :func:`tips.thermo.gruneisen.gruneisen_terms` hold at the static volume ``V_M(P)``.  The relaxation adds

- "atom": ``-V_i P_th,i^2 / (2 B_i)``, each atom on its own (:func:`atom_relaxation`).
- "exact": the minimum of the structure's free energy in one strain that scales every atom's static volume
  (:func:`exact_relaxation`).

A group is the rows of one structure at one state.  Group indices lie below the row count, which sizes group tensors.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor

from .coefficients import GPA_A3_TO_EV
from .equation_of_state import (
    StaticState,
    gruneisen_static_state,
    static_energy,
    static_pressure,
)
from .gruneisen import GruneisenTerms, GruneisenVibration, gruneisen_vibration, split_static_options
from .tensors import in_working_dtype

THERMAL_RELAXATIONS = ("atom", "exact")

# Newton iteration of the exact relaxation in the strain ``ln(V / V_M)``.
EXACT_RELAXATION_STEPS = 12
EXACT_RELAXATION_TOLERANCE = 1.0e-6  # a group stops iterating below this step
EXACT_RELAXATION_CONVERGED = 1.0e-4  # largest last step of a valid minimum
EXACT_RELAXATION_MAX_STEP = 0.1
EXACT_RELAXATION_STRAIN_CAP = 0.3  # largest |ln(V / V_M)|
# A valid minimum's curvature must exceed this fraction of the static curvature.  Where the minimum merges with a
# maximum (a spinodal) the curvature falls to its float32 finite-difference noise, ~1e-5 of the static one, and the
# derivatives, divided by it, would run away.
EXACT_RELAXATION_MIN_CURVATURE = 1.0e-3
# Finite-difference step of the curvature, taken on the analytic slope.
_CURVATURE_STEP = {torch.float64: 1.0e-5, torch.float32: 3.0e-4}


def atom_relaxation(terms: GruneisenTerms) -> Tensor:
    """``-V_i P_th,i^2 / (2 B_i)`` of each row, eV."""

    thermal_pressure = terms.gamma_energy_eV / (terms.volume_A3 * GPA_A3_TO_EV)
    return -terms.volume_A3 * thermal_pressure.square() / (2.0 * terms.bulk_modulus_GPa) * GPA_A3_TO_EV


class RelaxationPath:
    """Gibbs energy ``g_i(x)`` of each row at ``V_i = V_M,i(P) e^x``, ``x`` the strain of its group.

    ``g_i`` is the static work ``E_i(V_i) - E_i(V0_i) + P V_i`` plus the vibrational free energy ``F_i(T, V_i)``.  All
    tensors are ``[rows, ...]`` in one dtype, and ``vibration`` holds options of
    :func:`tips.thermo.gruneisen.gruneisen_vibration`.
    """

    def __init__(
        self,
        static: StaticState,
        zero: Tensor,
        eos: Tensor,
        temperature: Tensor,
        pressure: Tensor,
        groups: Tensor,
        vibration: dict[str, object],
        group_count: int | None = None,
    ) -> None:
        self.static = static
        self.zero = zero
        self.eos = eos
        self.temperature = temperature
        self.pressure = pressure
        self.groups = groups
        self.group_count = groups.shape[0] if group_count is None else group_count
        self.vibration = vibration
        self.parameters = (static.reference_volume_A3, static.reference_bulk_modulus_GPa, static.pressure_derivative)
        self.reference_log = torch.log(static.volume_A3 / static.reference_volume_A3)
        self.pressure_eV = pressure * GPA_A3_TO_EV
        self.static_work = self._work(self.reference_log)  # static part of g_i at the static volume

    def select(self, rows: Tensor, groups: Tensor, group_count: int) -> RelaxationPath:
        """The path of some rows (whole groups), renumbered to ``groups``."""

        def take(value: object) -> object:
            return value.index_select(0, rows) if isinstance(value, Tensor) else value

        return RelaxationPath(
            StaticState(*map(take, self.static)),
            *map(take, (self.zero, self.eos, self.temperature, self.pressure)),
            groups,
            {name: take(value) for name, value in self.vibration.items()},
            group_count,
        )

    def group_sum(self, values: Tensor) -> Tensor:
        """``[rows]`` summed to ``[groups]``."""

        return values.new_zeros(self.group_count).index_add_(0, self.groups, values)

    def _vibration_at(self, log_volume_ratio: Tensor, volume_slope: bool = False) -> GruneisenVibration:
        return gruneisen_vibration(
            self.zero, self.eos, self.temperature, log_volume_ratio, volume_slope=volume_slope, **self.vibration
        )

    def _work(self, log_ratio: Tensor) -> Tensor:
        energy = static_energy(*self.parameters, log_ratio)
        return energy + self.pressure_eV * self.static.reference_volume_A3 * torch.exp(log_ratio)

    def energy(self, x: Tensor) -> Tensor:
        """``g_i(x)`` in eV at a value per row."""

        log_ratio = self.reference_log + x
        vibration = self._vibration_at(log_ratio)
        return self._work(log_ratio) + vibration.free_energy_eV

    def slope(self, x: Tensor) -> Tensor:
        """``dg_i/dx = V_i (P - p_i(V_i)) + dF_i/d ln V_i`` in eV."""

        log_ratio = self.reference_log + x
        vibration = self._vibration_at(log_ratio, volume_slope=True)
        volume = self.static.reference_volume_A3 * torch.exp(log_ratio)
        excess = self.pressure - static_pressure(*self.parameters[1:], log_ratio)
        return excess * volume * GPA_A3_TO_EV - vibration.volume_slope_eV


def gruneisen_relaxation_path(
    zero_pressure_coefficients: Tensor,
    eos_coefficients: Tensor,
    temperature_K: Tensor,
    pressure_GPa: Tensor,
    relaxation_groups: Tensor,
    **options: object,
) -> RelaxationPath:
    """The path of raw rows (``options`` as in :func:`tips.thermo.gruneisen.gruneisen_terms`)."""

    if relaxation_groups.dtype != torch.long or relaxation_groups.shape != temperature_K.shape:
        raise ValueError("relaxation_groups must be a torch.long tensor with one entry per row")
    eos, zero, temperature, pressure = in_working_dtype(
        eos_coefficients, zero_pressure_coefficients, temperature_K, pressure_GPa
    )
    static_options, vibration = split_static_options(options)
    static = gruneisen_static_state(eos, pressure, **static_options)
    groups = relaxation_groups.to(device=eos.device)
    return RelaxationPath(static, zero, eos, temperature, pressure, groups, vibration)


# --------------------------------------------------------------------------------------- exact relaxation


class RelaxationRoot(NamedTuple):
    """Free-energy minimum of each group in its strain (:class:`RelaxationPath`), detached.

    Where no minimum exists ``position`` is the last iterate, and ``valid`` is False.
    """

    position: Tensor
    curvature: Tensor  # second derivative of the group's Gibbs energy, eV
    valid: Tensor  # converged, inside the strain cap, curvature above the floor
    on_bound: Tensor  # ended on the strain cap
    curvature_floor: Tensor  # EXACT_RELAXATION_MIN_CURVATURE of the static curvature


def gruneisen_relaxation_root(
    zero_pressure_coefficients: Tensor,
    eos_coefficients: Tensor,
    temperature_K: Tensor,
    pressure_GPa: Tensor,
    relaxation_groups: Tensor,
    **options: object,
) -> RelaxationRoot:
    """Locate the minimum of every group (other arguments as in :func:`gruneisen_relaxation_path`)."""

    with torch.no_grad():
        rows = (zero_pressure_coefficients, eos_coefficients, temperature_K, pressure_GPa, relaxation_groups)
        detached = {name: value.detach() if isinstance(value, Tensor) else value for name, value in options.items()}
        path = gruneisen_relaxation_path(*(value.detach() for value in rows), **detached)
        return _locate_minimum(path)


def _slope_and_curvature(path: RelaxationPath, position: Tensor, step: float) -> tuple[Tensor, Tensor]:
    """Group sums of the slope at ``position`` and of its forward difference."""

    x = position.index_select(0, path.groups)
    slope = path.group_sum(path.slope(x))
    return slope, (path.group_sum(path.slope(x + step)) - slope) / step


def _locate_minimum(path: RelaxationPath) -> RelaxationRoot:
    """Newton iteration from the static volume, with steps capped and clamped to the strain cap."""

    groups, largest, cap = path.groups, EXACT_RELAXATION_MAX_STEP, EXACT_RELAXATION_STRAIN_CAP
    used = path.group_sum(torch.ones_like(path.pressure)) > 0.0
    stiffness = path.group_sum(path.static.volume_A3 * path.static.bulk_modulus_GPa) * GPA_A3_TO_EV
    static_curvature = torch.where(used, stiffness, 1.0)  # of the static work, eV
    difference = _CURVATURE_STEP[path.pressure.dtype]
    position = torch.zeros_like(static_curvature)
    curvature = static_curvature
    step = torch.full_like(position, math.inf)
    active = used.clone()  # groups still iterating
    for iteration in range(EXACT_RELAXATION_STEPS):
        row_active = active.index_select(0, groups)
        if iteration == 0 or bool(row_active.float().mean() > 0.5):
            slope, curvature = _slope_and_curvature(path, position, difference)
        else:  # evaluate the rows of the active groups only
            rows = torch.nonzero(row_active, as_tuple=True)[0]
            ids, compact = torch.unique(groups.index_select(0, rows), return_inverse=True)
            part = path.select(rows, compact, ids.shape[0])
            part_slope, part_curvature = _slope_and_curvature(part, position.index_select(0, ids), difference)
            slope = torch.zeros_like(position).index_copy(0, ids, part_slope)
            curvature = curvature.index_copy(0, ids, part_curvature)
        newton = -slope / torch.where(curvature > 0.0, curvature, static_curvature)
        moved = (position + newton.clamp(-largest, largest)).clamp(-cap, cap)
        moved = torch.where(active, moved, position)
        step = torch.where(active, moved - position, step)
        position = moved
        active = active & (step.abs() > EXACT_RELAXATION_TOLERANCE)
        if not bool(active.any()):
            break
    x = position.index_select(0, groups)
    above, below = path.group_sum(path.slope(x + difference)), path.group_sum(path.slope(x - difference))
    curvature = (above - below) / (2.0 * difference)
    inside = position.abs() < cap
    floor = EXACT_RELAXATION_MIN_CURVATURE * static_curvature
    valid = (curvature > floor) & (step.abs() <= EXACT_RELAXATION_CONVERGED) & inside
    return RelaxationRoot(position, curvature, valid, used & ~inside, floor)


def exact_relaxation(path: RelaxationPath, root: RelaxationRoot) -> Tensor:
    """Gibbs energy of each row at its group's minimum ``x*``, eV: static, vibrational and relaxation parts together.

    One Newton step from the detached root, with the root's curvature held fixed, carries the derivatives in ``T``,
    ``P`` and the coefficients.  The energy is stationary at the root, so they are exact through third order.  Groups
    without a valid minimum stay at the last iterate.
    """

    dtype = path.pressure.dtype
    position = root.position.to(dtype=dtype).index_select(0, path.groups)
    curvature = torch.where(root.valid, root.curvature.to(dtype=dtype), 1.0)
    slope = path.group_sum(path.slope(position))
    step = torch.where(root.valid, -slope / curvature, torch.zeros_like(slope))
    position = position + step.index_select(0, path.groups)
    return path.static.static_eV + (path.energy(position) - path.static_work)
