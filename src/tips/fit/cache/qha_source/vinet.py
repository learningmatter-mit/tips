"""Vinet fits of isotherms, their quality gates and the volume nodes that may label a material."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt
from scipy.optimize import leastsq

from .archive import QHAData
from .settings import (
    CENTRAL_FIT_HALF_WIDTH,
    EOS_MAX_REFERENCE_VOLUME_RATIO,
    EOS_MAX_RESIDUAL_NORM_EV_PER_ATOM,
    EOS_MIN_BULK_MODULUS_GPA,
    GPA_PER_EV_A3,
    LABEL_QC_MAX_BULK_DERIVATIVE,
    LABEL_QC_MAX_ZPE_RISE_EV_PER_ATOM,
    LABEL_QC_NODE_CURVATURE_RATIO,
)


@dataclass(frozen=True, slots=True)
class VinetParameters:
    energy_eV_per_atom: float
    volume_A3_per_atom: float
    bulk_modulus_eV_per_A3: float
    bulk_derivative: float


@dataclass(frozen=True, slots=True)
class VinetFitResult:
    """A fitted isotherm with the reasons, if any, to reject its labels."""

    parameters: VinetParameters | None
    residual_norm_eV_per_atom: float
    reference_volume_ratio: float
    invalid_reasons: tuple[str, ...]

    @property
    def valid(self) -> bool:
        return self.parameters is not None and not self.invalid_reasons


def vinet_energy(
    volume_A3_per_atom: npt.ArrayLike, parameters: VinetParameters
) -> npt.NDArray[np.float64]:
    volume = np.asarray(volume_A3_per_atom, dtype=np.float64)
    x = np.cbrt(volume / parameters.volume_A3_per_atom)
    eta = 1.5 * (parameters.bulk_derivative - 1.0)
    displacement = 1.0 - x
    if abs(eta) < 1.0e-6:
        scaled_shape = (
            0.5 * displacement**2 + eta * displacement**3 / 3.0 + eta**2 * displacement**4 / 8.0
        )
    else:
        exponential = np.exp(eta * displacement)
        scaled_shape = (1.0 + (eta * displacement - 1.0) * exponential) / eta**2
    scale = 9.0 * parameters.bulk_modulus_eV_per_A3 * parameters.volume_A3_per_atom
    return parameters.energy_eV_per_atom + scale * scaled_shape


def fit_vinet(
    volume_A3_per_atom: npt.ArrayLike,
    energy_eV_per_atom: npt.ArrayLike,
    *,
    initial: npt.ArrayLike | None = None,
) -> VinetParameters:
    """Least-squares Vinet fit of one isotherm. ``initial`` is the start ``[E0, B0 (eV/A^3), B', V0]``."""

    volume = np.asarray(volume_A3_per_atom, dtype=np.float64)
    energy = np.asarray(energy_eV_per_atom, dtype=np.float64)
    if volume.ndim != 1 or energy.shape != volume.shape or volume.size < 4:
        raise ValueError("Vinet fitting requires at least four matching volume-energy points.")
    if not np.all(np.isfinite(volume)) or not np.all(np.isfinite(energy)):
        raise ValueError("Vinet fitting inputs must be finite.")
    if np.any(volume <= 0.0) or np.any(np.diff(volume) <= 0.0):
        raise ValueError("Vinet volumes must be positive and strictly increasing.")

    if initial is None:
        # V0 at the smallest volume and B0 = 160 GPa. The solve has no bounds, and its result is checked below.
        initial = np.asarray([energy[0], 1.0, 4.0, volume[0]], dtype=np.float64)
    else:
        initial = np.asarray(initial, dtype=np.float64)
        if initial.shape != (4,) or not np.all(np.isfinite(initial)):
            raise ValueError("Vinet initial values must be four finite numbers.")

    displacement = np.empty_like(volume)
    shape = np.empty_like(volume)
    exponential = np.empty_like(volume)

    def residual(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        # vinet_energy(volume, parameters) - energy with the same floating-point operations, inlined into preallocated
        # buffers for speed. The returned array must be new, because leastsq keeps earlier ones.
        energy0, bulk_modulus, bulk_derivative, volume0 = values.tolist()
        np.divide(volume, volume0, out=displacement)
        np.cbrt(displacement, out=displacement)
        np.subtract(1.0, displacement, out=displacement)
        eta = 1.5 * (bulk_derivative - 1.0)
        if abs(eta) < 1.0e-6:
            np.copyto(
                shape,
                0.5 * displacement**2
                + eta * displacement**3 / 3.0
                + eta**2 * displacement**4 / 8.0,
            )
        else:
            np.multiply(eta, displacement, out=shape)
            np.exp(shape, out=exponential)
            np.subtract(shape, 1.0, out=shape)
            np.multiply(shape, exponential, out=shape)
            np.add(1.0, shape, out=shape)
            np.divide(shape, eta**2, out=shape)
        np.multiply(9.0 * bulk_modulus * volume0, shape, out=shape)
        np.add(energy0, shape, out=shape)
        return np.subtract(shape, energy)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        fitted, _covariance, _information, message, status = leastsq(residual, initial, full_output=True)
    parameters = VinetParameters(
        energy_eV_per_atom=float(fitted[0]),
        volume_A3_per_atom=float(fitted[3]),
        bulk_modulus_eV_per_A3=float(fitted[1]),
        bulk_derivative=float(fitted[2]),
    )
    parameter_values = np.asarray(
        [
            parameters.energy_eV_per_atom,
            parameters.volume_A3_per_atom,
            parameters.bulk_modulus_eV_per_A3,
            parameters.bulk_derivative,
        ],
        dtype=np.float64,
    )
    if status not in {1, 2, 3, 4}:
        raise ValueError(f"Vinet fit did not converge: {message}")
    if not np.all(np.isfinite(parameter_values)):
        raise ValueError(f"Vinet fit returned non-finite parameters: {message}")
    return parameters


def _gated_fit(
    parameters: VinetParameters, residual: float, bound: float, residual_norm: float, reference_volume: float
) -> VinetFitResult:
    """The fit with the reasons that reject it (``residual`` is compared with ``bound``)."""

    reference_volume = float(reference_volume)
    volume_ratio = (
        parameters.volume_A3_per_atom / reference_volume
        if math.isfinite(reference_volume) and reference_volume > 0.0
        else math.nan
    )
    values = (
        parameters.energy_eV_per_atom,
        parameters.volume_A3_per_atom,
        parameters.bulk_modulus_eV_per_A3,
        parameters.bulk_derivative,
        residual,
        volume_ratio,
    )
    reasons: list[str] = []
    if not all(map(math.isfinite, values)):
        reasons.append("nonfinite")
    if residual > bound:
        reasons.append("residual_norm")
    if parameters.bulk_modulus_eV_per_A3 * GPA_PER_EV_A3 < EOS_MIN_BULK_MODULUS_GPA:
        reasons.append("bulk_modulus")
    if (
        reference_volume <= 0.0
        or parameters.volume_A3_per_atom <= 0.0
        or volume_ratio > EOS_MAX_REFERENCE_VOLUME_RATIO
    ):
        reasons.append("reference_volume")
    return VinetFitResult(parameters, residual_norm, volume_ratio, tuple(reasons))


def vinet_initial_guess(
    volume_A3_per_atom: npt.ArrayLike, energy_eV_per_atom: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """A start ``[E0, B0, B', V0]`` for :func:`fit_vinet`: vertex and curvature of the parabola through the lowest node
    and its neighbors, with ``B' = 4``.

    The default start of :func:`fit_vinet` can converge to a negative ``B0`` when the nodes lie far from the minimum.
    """

    volume = np.asarray(volume_A3_per_atom, dtype=np.float64)
    energy = np.asarray(energy_eV_per_atom, dtype=np.float64)
    if volume.ndim != 1 or energy.shape != volume.shape or volume.size < 3:
        raise ValueError("A Vinet initial guess needs three matching volume-energy points.")
    lowest = int(np.argmin(energy))
    first = min(max(lowest - 1, 0), volume.size - 3)
    x0, x1, x2 = (volume[first : first + 3] - volume[lowest]).tolist()
    y0, y1, y2 = energy[first : first + 3].tolist()
    slope = (y1 - y0) / (x1 - x0)
    curvature = ((y2 - y1) / (x2 - x1) - slope) / (x2 - x0)
    if not (math.isfinite(curvature) and curvature > 0.0):
        return np.asarray([energy[lowest], 0.1, 4.0, volume[lowest]], dtype=np.float64)
    offset = 0.5 * (x0 + x1) - slope / (2.0 * curvature)
    offset = min(max(offset, 0.8 * volume[0] - volume[lowest]), 1.2 * volume[-1] - volume[lowest])
    minimum = y0 + slope * (offset - x0) + curvature * (offset - x0) * (offset - x1)
    v0 = float(volume[lowest] + offset)
    return np.asarray([minimum, max(2.0 * curvature * v0, 1.0e-4), 4.0, v0], dtype=np.float64)


def central_window(count: int, index: int, half_width: int = CENTRAL_FIT_HALF_WIDTH) -> slice:
    """The ``2 half_width + 1`` nodes centered on ``index``, shifted to lie inside ``count`` nodes."""

    width = min(int(count), 2 * int(half_width) + 1)
    start = min(max(int(index) - int(half_width), 0), int(count) - width)
    return slice(start, start + width)


def central_residual_bound(count: int) -> float:
    """Largest residual RMS per node of a central fit through ``count`` nodes."""

    return EOS_MAX_RESIDUAL_NORM_EV_PER_ATOM / math.sqrt(int(count))


def _window_fit(
    volume: npt.NDArray[np.float64],
    energy: npt.NDArray[np.float64],
    initial: npt.ArrayLike | None = None,
) -> tuple[VinetParameters, float]:
    """Vinet fit of a node window from :func:`vinet_initial_guess`, with its residual RMS."""

    start = vinet_initial_guess(volume, energy) if initial is None else initial
    parameters = fit_vinet(volume, energy, initial=start)
    with np.errstate(over="ignore", invalid="ignore"):
        residual = vinet_energy(volume, parameters) - energy
    return parameters, float(np.sqrt(np.mean(residual * residual)))


def fit_vinet_central_with_diagnostics(
    volume_A3_per_atom: npt.ArrayLike,
    energy_eV_per_atom: npt.ArrayLike,
    *,
    reference_volume_A3_per_atom: float,
    window: slice | None = None,
) -> tuple[VinetFitResult, slice]:
    """Fit an isotherm on a node window, by default :func:`central_window` around the lowest node, and apply the
    quality gates. Returns the fit and its window."""

    volume = np.asarray(volume_A3_per_atom, dtype=np.float64)
    energy = np.asarray(energy_eV_per_atom, dtype=np.float64)
    if window is None:
        window = central_window(volume.size, int(np.argmin(energy)))
    try:
        parameters, rms = _window_fit(volume[window], energy[window])
    except (ValueError, FloatingPointError, OverflowError):
        return VinetFitResult(None, math.inf, math.nan, ("fit_failed",)), window
    count = window.stop - window.start
    result = _gated_fit(
        parameters, rms, central_residual_bound(count), rms * math.sqrt(count), reference_volume_A3_per_atom
    )
    return result, window


def _central_reference_fit(
    volume: npt.NDArray[np.float64], energy: npt.NDArray[np.float64]
) -> tuple[VinetParameters, slice]:
    """Electronic zero-pressure fit in the window around the lowest node. ValueError if it fails the reference gates."""

    window = central_window(volume.size, int(np.argmin(energy)))
    parameters, rms = _window_fit(volume[window], energy[window])
    values = np.asarray(
        [
            parameters.energy_eV_per_atom,
            parameters.volume_A3_per_atom,
            parameters.bulk_modulus_eV_per_A3,
            parameters.bulk_derivative,
            rms,
        ]
    )
    if (
        not np.all(np.isfinite(values))
        or parameters.volume_A3_per_atom <= 0.0
        or parameters.bulk_modulus_eV_per_A3 < 0.0
        or rms > central_residual_bound(window.stop - window.start)
    ):
        raise ValueError("Electronic reference EOS fit is invalid.")
    return parameters, window


def central_branch_nodes(qha: QHAData) -> slice:
    """The volume nodes of the state of a material at zero strain.

    1. Convexity: the contiguous nodes around the center on which the finite-difference pressure ``-dE/dV`` decreases
    strictly with volume. A flat or rising pressure marks a transformation, and the nodes past it belong to another
    state.
    2. Vinet consistency: starting from the window around the lowest node, the range grows outward one node at a time
    while the window ending at the new node fits a Vinet curve within :func:`central_residual_bound`.

    If the first window fails, the convex range is returned. The reference fit of the material then fails, and it gets no
    labels.
    """

    volume = qha.volume_A3_per_atom
    energy = qha.energy_eV_per_atom
    count = volume.size
    center = qha.center_index
    with np.errstate(divide="ignore", invalid="ignore"):
        pressure = -np.diff(energy) / np.diff(volume)  # between neighboring nodes
    # A node joins when the curvature at its inner neighbor, the current end, is positive.
    first = center
    while first > 0 and (first == count - 1 or pressure[first - 1] > pressure[first]):
        first -= 1
    last = center
    while last < count - 1 and (last == 0 or pressure[last - 1] > pressure[last]):
        last += 1
    convex = slice(first, last + 1)
    volume, energy = volume[convex], energy[convex]
    try:
        reference, window = _central_reference_fit(volume, energy)
    except (ValueError, FloatingPointError, OverflowError):
        return convex
    width = window.stop - window.start
    bound = central_residual_bound(width)
    start = [
        reference.energy_eV_per_atom,
        reference.bulk_modulus_eV_per_A3,
        reference.bulk_derivative,
        reference.volume_A3_per_atom,
    ]

    def consistent(offset: int) -> bool:
        nodes = slice(offset, offset + width)
        try:
            parameters, rms = _window_fit(volume[nodes], energy[nodes], start)
        except (ValueError, FloatingPointError, OverflowError):
            return False
        return bool(rms <= bound and parameters.bulk_modulus_eV_per_A3 > 0.0)

    lower, upper = window.start, window.stop
    while lower > 0 and consistent(lower - 1):
        lower -= 1
    while upper < volume.size and consistent(upper + 1 - width):
        upper += 1
    return slice(first + lower, first + upper)


def node_bulk_modulus(
    volume_A3_per_atom: npt.ArrayLike,
    potential_eV_per_atom: npt.ArrayLike,
    volume0_A3_per_atom: float,
) -> float:
    """Bulk modulus ``V d2(F + PV)/dV2`` (eV/A^3) at the node nearest ``volume0``, from the second divided difference
    of that node and its neighbors (of the next inner node at a grid end)."""

    volume = np.asarray(volume_A3_per_atom, dtype=np.float64)
    potential = np.asarray(potential_eV_per_atom, dtype=np.float64)
    if volume.size < 3:
        return math.nan
    with np.errstate(invalid="ignore"):
        node = int(np.argmin(np.abs(volume - float(volume0_A3_per_atom))))
    node = min(max(node, 1), volume.size - 2)
    v0, v1, v2 = volume[node - 1 : node + 2].tolist()
    p0, p1, p2 = potential[node - 1 : node + 2].tolist()
    curvature = ((p2 - p1) / (v2 - v1) - (p1 - p0) / (v1 - v0)) / (0.5 * (v2 - v0))
    return float(v1 * curvature)


def ill_posed_fit_reasons(
    volume_A3_per_atom: npt.ArrayLike,
    potential_eV_per_atom: npt.ArrayLike,
    parameters: VinetParameters,
) -> tuple[str, ...]:
    """Reasons to reject a Vinet fit that passed the quality gates: ``B'`` outside
    ``(0, LABEL_QC_MAX_BULK_DERIVATIVE]``, or a bulk modulus outside LABEL_QC_NODE_CURVATURE_RATIO times
    :func:`node_bulk_modulus`."""

    reasons: list[str] = []
    if not 0.0 < parameters.bulk_derivative <= LABEL_QC_MAX_BULK_DERIVATIVE:
        reasons.append("bulk_derivative")
    node = node_bulk_modulus(
        volume_A3_per_atom, potential_eV_per_atom, parameters.volume_A3_per_atom
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.float64(parameters.bulk_modulus_eV_per_A3) / np.float64(node)
    lower, upper = LABEL_QC_NODE_CURVATURE_RATIO
    if not lower < ratio < upper:
        reasons.append("node_curvature")
    return tuple(reasons)


def _with_label_qc(
    result: VinetFitResult, volume: npt.NDArray[np.float64], potential: npt.NDArray[np.float64]
) -> VinetFitResult:
    if result.parameters is None:
        return result
    reasons = ill_posed_fit_reasons(volume, potential, result.parameters)
    return replace(result, invalid_reasons=result.invalid_reasons + reasons) if reasons else result


def zero_point_monotone_nodes(qha: QHAData) -> slice:
    """The largest run of nodes around zero strain on which the zero-point energy rises with volume by at most
    LABEL_QC_MAX_ZPE_RISE_EV_PER_ATOM between neighbors.

    Phonons normally stiffen under compression. A rise means that they soften, as at a spin or electronic transition
    inside the grid.
    """

    zero_point = np.asarray(qha.free_energy_eV_per_atom[0], dtype=np.float64)
    first = last = qha.center_index
    while (
        first > 0 and zero_point[first] - zero_point[first - 1] <= LABEL_QC_MAX_ZPE_RISE_EV_PER_ATOM
    ):
        first -= 1
    while (
        last < zero_point.size - 1
        and zero_point[last + 1] - zero_point[last] <= LABEL_QC_MAX_ZPE_RISE_EV_PER_ATOM
    ):
        last += 1
    return slice(first, last + 1)


def central_reference_volume(qha: QHAData) -> float:
    """Volume of the electronic zero-pressure fit. ValueError if the fit is invalid."""

    parameters, _ = _central_reference_fit(qha.volume_A3_per_atom, qha.energy_eV_per_atom)
    return float(parameters.volume_A3_per_atom)


def label_nodes(qha: QHAData) -> QHAData:
    """The data at the volume nodes that label a material: :func:`central_branch_nodes` within
    :func:`zero_point_monotone_nodes`."""

    nodes, run = central_branch_nodes(qha), zero_point_monotone_nodes(qha)
    return qha.nodes(slice(max(nodes.start, run.start), min(nodes.stop, run.stop)))
