"""Static equation of state and harmonic spectrum of whole structures, computed without state derivatives.

Training targets are often given at a few pressures ("nodes") per structure, and ``node_to_graph`` maps them to it.
Decoding options are those of :func:`tips.thermo.equation_of_state.decode_murnaghan_parameters`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import NamedTuple

import torch
from torch import Tensor

from .coefficients import BOLTZMANN_EV_PER_K
from .equation_of_state import murnaghan_volume_and_integral, static_parameters
from .gruneisen import spectrum_scaling
from .rows import _expanded_atom_queries, atom_rows_of
from .spectrum import mode_entropy, spectral_parameters
from .tensors import check_query_shapes, device_constant, working_dtype


def _check_eos_rows(eos_coefficients: Tensor, atom_to_graph: Tensor) -> None:
    if eos_coefficients.ndim != 2 or eos_coefficients.shape[1] != 9:
        raise ValueError("eos_coefficients must have shape [atoms, 9]")
    if atom_to_graph.shape != eos_coefficients.shape[:1]:
        raise ValueError("atom_to_graph needs one entry per coefficient row")


def _node_mean(node_index: Tensor, node_counts: Tensor) -> Callable[[Tensor], Tensor]:
    """Mean over each node's atom rows, ``[rows, ...]`` to ``[nodes, ...]``."""

    def mean(values: Tensor) -> Tensor:
        total = values.new_zeros((node_counts.shape[0], *values.shape[1:])).index_add_(0, node_index, values)
        return total / node_counts.to(dtype=values.dtype).reshape(-1, *([1] * (values.ndim - 1)))

    return mean


class ColdEquationOfState(NamedTuple):
    """``V0``, ``B0`` and ``dB/dP`` of each structure at zero temperature and pressure."""

    volume_A3_per_atom: Tensor
    bulk_modulus_GPa: Tensor
    bulk_derivative: Tensor


def atomwise_cold_equation_of_state(
    eos_coefficients: Tensor, atom_to_graph: Tensor, **options: object
) -> ColdEquationOfState:
    """Mean volume ``V = <V_i>``, ``B = V / C`` with ``C = <V_i / B_i>``, and

    ``dB/dP = V <V_i (1 + B'_i) / B_i^2> / C^2 - 1``.
    """

    _check_eos_rows(eos_coefficients, atom_to_graph)
    volume0, bulk0, derivative = static_parameters(eos_coefficients, **options)
    n_graphs = int(atom_to_graph.max().item()) + 1
    # index_add_ avoids the two GPU synchronizations of bincount.
    counts = (
        torch.zeros(n_graphs, dtype=torch.long, device=atom_to_graph.device)
        .index_add_(0, atom_to_graph, torch.ones_like(atom_to_graph))
        .to(volume0.dtype)
    )

    def graph_mean(values: Tensor) -> Tensor:
        return values.new_zeros(n_graphs).index_add_(0, atom_to_graph, values) / counts

    volume = graph_mean(volume0)
    compliance = graph_mean(volume0 / bulk0)
    curvature = graph_mean(volume0 * (1.0 + derivative) / bulk0.square())
    return ColdEquationOfState(volume, volume / compliance, volume * curvature / compliance.square() - 1.0)


class StaticIsotherm(NamedTuple):
    """Static isotherm of each node's structure at the node's pressure, ``[nodes]``."""

    enthalpy_eV_per_atom: Tensor  # int_0^P V dP = H(P) - E(V0)
    volume_A3_per_atom: Tensor


def atomwise_static_isotherm(
    eos_coefficients: Tensor,
    atom_to_graph: Tensor,
    pressure_GPa: Tensor,
    node_to_graph: Tensor,
    *,
    reference_volume_A3: Tensor | None = None,
    **options: object,
) -> StaticIsotherm:
    """Atom means of ``int_0^P V_i dP`` and ``V_i(P)`` at each node."""

    check_query_shapes(pressure_GPa, node_to_graph)
    _check_eos_rows(eos_coefficients, atom_to_graph)
    dtype = working_dtype(eos_coefficients, pressure_GPa)
    if node_to_graph.numel() == 0:
        empty = eos_coefficients.new_zeros(0, dtype=dtype)
        return StaticIsotherm(empty, empty)
    atom_index, node_index, node_counts = _expanded_atom_queries(atom_to_graph, node_to_graph)
    eos = eos_coefficients.to(dtype=dtype).index_select(0, atom_index)
    reference = atom_rows_of("reference_volume_A3", reference_volume_A3, atom_to_graph, atom_index, eos)
    parameters = static_parameters(eos, reference_volume_A3=reference, **options)
    pressure = pressure_GPa.to(device=eos.device, dtype=dtype).index_select(0, node_index)
    integral, volume, _ = murnaghan_volume_and_integral(*parameters, pressure)
    mean = _node_mean(node_index, node_counts)
    return StaticIsotherm(mean(integral), mean(volume))


class SpectralMoments(NamedTuple):
    """Harmonic spectrum of each node's structure at its static volume ``V_M(P)``, means over all modes, ``[nodes]``."""

    log_energy: Tensor  # <ln(hbar w / eV)>
    mean_energy_eV: Tensor  # <hbar w>
    square_energy_eV2: Tensor  # <(hbar w)^2>
    entropy_eV_per_atom_K: Tensor  # [nodes, temperatures], quantum harmonic


# Mode moments of the Debye spectrum: <ln w> = ln Theta - 1/3, <w> = 3 Theta / 4, <w^2> = 3 Theta^2 / 5.
_LOG_SHIFT = (1.0 / 3.0, 0.0, 0.0)
_FIRST_FACTOR = (0.75, 1.0, 1.0)
_SECOND_FACTOR = (0.6, 1.0, 1.0)


def atomwise_spectral_moments(
    zero_pressure_coefficients: Tensor,
    eos_coefficients: Tensor,
    atom_to_graph: Tensor,
    pressure_GPa: Tensor,
    node_to_graph: Tensor,
    temperatures_K: tuple[float, ...] = (),
    *,
    temperature_scale_K: float = 4000.0,
    einstein_temperature_min: float = 1.0e-4,
    reference_volume_A3: Tensor | None = None,
    minimum_compression: float = 0.5,
    volume_floor_A3: float = 1.0e-6,
    bulk_floor_GPa: float = 1.0e-3,
    bulk_init_offset_GPa: float = 0.0,
    pressure_derivative_floor: float = 1.001,
    anchor_log_volume_bound: float = 0.25,
    **scaling: object,
) -> SpectralMoments:
    """Moments and entropies of the spectrum that the "gruneisen" form uses at each node, in float64.

    ``scaling`` holds the options of :func:`tips.thermo.gruneisen.spectrum_scaling`.  Each atom's pressure is kept at or
    above ``(minimum_compression - 1) B0 / B'``, so that expanded nodes stay off the spinodal of soft atoms.
    """

    check_query_shapes(pressure_GPa, node_to_graph)
    _check_eos_rows(eos_coefficients, atom_to_graph)
    if zero_pressure_coefficients.ndim != 2 or zero_pressure_coefficients.shape[1] < 6:
        raise ValueError("zero_pressure_coefficients need the six spectral columns")
    if not 0.0 < minimum_compression <= 1.0:
        raise ValueError("minimum_compression must lie in (0, 1]")
    dtype = torch.float64
    count = len(temperatures_K)
    if node_to_graph.numel() == 0:
        empty = eos_coefficients.new_zeros(0, dtype=dtype)
        return SpectralMoments(empty, empty, empty, eos_coefficients.new_zeros((0, count), dtype=dtype))
    atom_index, node_index, node_counts = _expanded_atom_queries(atom_to_graph, node_to_graph)
    zero = zero_pressure_coefficients.to(dtype=dtype).index_select(0, atom_index)
    eos = eos_coefficients.to(dtype=dtype).index_select(0, atom_index)
    volume0, bulk0, derivative = static_parameters(
        eos,
        reference_volume_A3=atom_rows_of("reference_volume_A3", reference_volume_A3, atom_to_graph, atom_index, eos),
        volume_floor_A3=volume_floor_A3,
        bulk_floor_GPa=bulk_floor_GPa,
        bulk_init_offset_GPa=bulk_init_offset_GPa,
        pressure_derivative_floor=pressure_derivative_floor,
        anchor_log_volume_bound=anchor_log_volume_bound,
    )
    pressure = pressure_GPa.to(device=eos.device, dtype=dtype).index_select(0, node_index)
    pressure = torch.maximum(pressure, (float(minimum_compression) - 1.0) * bulk0 / derivative)
    _, volume, _ = murnaghan_volume_and_integral(volume0, bulk0, derivative, pressure)
    theta, weights = spectral_parameters(
        zero,
        einstein_temperature_min=einstein_temperature_min,
        theta_scale=spectrum_scaling(eos, torch.log(volume / volume0), **scaling).theta_scale,
    )
    unit = BOLTZMANN_EV_PER_K * float(temperature_scale_K)  # eV per reduced temperature
    shift, first, second = (
        device_constant(values, theta.device, dtype) for values in (_LOG_SHIFT, _FIRST_FACTOR, _SECOND_FACTOR)
    )
    log_energy = (weights * (torch.log(theta) - shift)).sum(dim=1) + math.log(unit)
    mean_energy = (weights * theta * first).sum(dim=1) * unit
    square_energy = (weights * theta.square() * second).sum(dim=1) * unit**2
    mean = _node_mean(node_index, node_counts)
    entropy = theta.new_zeros((node_to_graph.shape[0], 0))
    if count:
        reduced = torch.as_tensor(
            [float(value) / float(temperature_scale_K) for value in temperatures_K], device=theta.device, dtype=dtype
        )
        per_mode = mode_entropy(theta.unsqueeze(-1) / reduced)
        entropy = mean(3.0 * BOLTZMANN_EV_PER_K * (weights.unsqueeze(-1) * per_mode).sum(dim=1))
    return SpectralMoments(mean(log_energy), mean(mean_energy), mean(square_energy), entropy)
