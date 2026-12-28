"""Response labels of temperature-pressure queries from pressure-shifted Vinet fits of the QHA surfaces."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from tips.data import CACHE_LABEL_FIELDS

from .archive import QHAData
from .settings import EV_A3_PER_GPA, GPA_PER_EV_A3
from .vinet import (
    VinetFitResult,
    _with_label_qc,
    central_reference_volume,
    central_window,
    fit_vinet_central_with_diagnostics,
)


@dataclass(frozen=True, slots=True)
class ResponseQueries:
    """Labels of paired temperature-pressure queries."""

    temperature_K: npt.NDArray[np.float64]
    pressure_GPa: npt.NDArray[np.float64]
    gibbs_residual_eV_per_atom: npt.NDArray[np.float64]
    volume_A3_per_atom: npt.NDArray[np.float64]
    entropy_eV_per_atom_K: npt.NDArray[np.float64]
    heat_capacity_cp_eV_per_atom_K: npt.NDArray[np.float64]
    bulk_modulus_GPa: npt.NDArray[np.float64]
    thermal_expansion_1_per_K: npt.NDArray[np.float64]
    valid: npt.NDArray[np.bool_]

    def stacked(self) -> npt.NDArray[np.float32]:
        fields = [np.asarray(getattr(self, name)) for name in CACHE_LABEL_FIELDS]
        return np.stack(fields, axis=-1).astype(np.float32, copy=False)


@dataclass(slots=True)
class _PreparedResponse:
    qha: QHAData
    helmholtz_eV_per_atom: npt.NDArray[np.float64]
    reference_volume_A3_per_atom: float
    reference_energy_eV_per_atom: float
    # Keys (temperature index, pressure, first and last node of the window).
    fit_cache: dict[tuple[Any, ...], VinetFitResult]


def interpolate_volume_property(
    volumes_A3_per_atom: npt.ArrayLike,
    values: npt.ArrayLike,
    equilibrium_volume_A3_per_atom: float,
) -> float:
    """Property at ``volume``, linear between nodes and extrapolated beyond them."""

    volumes = np.asarray(volumes_A3_per_atom, dtype=np.float64)
    property_values = np.asarray(values, dtype=np.float64)
    if volumes.ndim != 1 or property_values.shape != volumes.shape or volumes.size < 2:
        raise ValueError("Volume interpolation requires matching one-dimensional arrays.")
    if not np.all(np.isfinite(volumes)) or not np.all(np.isfinite(property_values)):
        raise ValueError("Volume interpolation inputs must be finite.")
    target = float(equilibrium_volume_A3_per_atom)
    if volumes[0] <= target <= volumes[-1]:
        return float(np.interp(target, volumes, property_values))
    if target < volumes[0]:
        first, second = 0, 1
    else:
        first, second = volumes.size - 2, volumes.size - 1
    slope = (property_values[second] - property_values[first]) / (volumes[second] - volumes[first])
    return float(property_values[first] + slope * (target - volumes[first]))


def _prepare_response(qha: QHAData, reference_energy_eV_per_atom: float) -> _PreparedResponse:
    """The reference fit and Helmholtz surface shared by the queries of one material."""

    reference_energy = float(reference_energy_eV_per_atom)
    if not math.isfinite(reference_energy):
        raise ValueError("Reference energy must be finite.")
    return _PreparedResponse(
        qha=qha,
        helmholtz_eV_per_atom=qha.thermal_helmholtz_eV_per_atom(),
        reference_volume_A3_per_atom=central_reference_volume(qha),
        reference_energy_eV_per_atom=reference_energy,
        fit_cache={},
    )


def _empty_response_queries(
    temperatures_K: npt.NDArray[np.float64],
    pressures_GPa: npt.NDArray[np.float64],
) -> ResponseQueries:
    outputs = {
        name: np.full(temperatures_K.shape, np.nan, dtype=np.float64)
        for name in CACHE_LABEL_FIELDS
    }
    return ResponseQueries(
        temperature_K=temperatures_K,
        pressure_GPa=pressures_GPa,
        valid=np.zeros((temperatures_K.size, len(CACHE_LABEL_FIELDS)), dtype=np.bool_),
        **outputs,
    )


def concatenate_responses(items: Sequence[ResponseQueries]) -> ResponseQueries:
    names = ("temperature_K", "pressure_GPa", "valid", *CACHE_LABEL_FIELDS)
    return ResponseQueries(**{name: np.concatenate([getattr(item, name) for item in items]) for name in names})


def _native_temperature_indices(
    qha: QHAData, temperatures_K: npt.NDArray[np.float64]
) -> npt.NDArray[np.int64]:
    indices = np.searchsorted(qha.temperatures_K, temperatures_K)
    clipped = np.clip(indices, 0, qha.temperatures_K.size - 1)
    matches = np.isclose(qha.temperatures_K[clipped], temperatures_K, rtol=0.0, atol=1.0e-8)
    if not np.all(matches):
        first = float(temperatures_K[np.flatnonzero(~matches)[0]])
        raise ValueError(f"Temperature {first:g} K is not a native QHA grid point.")
    return clipped.astype(np.int64, copy=False)


def _fit_state(
    prepared: _PreparedResponse, temperature_index: int, pressure: float, window: slice | None = None
) -> tuple[VinetFitResult, slice]:
    """Checked isotherm fit at one state and its node window, by default the window around the lowest node. Cached."""

    volume = prepared.qha.volume_A3_per_atom
    potential = prepared.helmholtz_eV_per_atom[temperature_index] + volume * float(pressure) * EV_A3_PER_GPA
    if window is None:
        window = central_window(potential.size, int(np.argmin(potential)))
    key = (int(temperature_index), float(pressure), window.start, window.stop)
    if key not in prepared.fit_cache:
        fit, _ = fit_vinet_central_with_diagnostics(
            volume,
            potential,
            reference_volume_A3_per_atom=prepared.reference_volume_A3_per_atom,
            window=window,
        )
        prepared.fit_cache[key] = _with_label_qc(fit, volume, potential)
    return prepared.fit_cache[key], window


def _derivative_weights(stencil_K: npt.NDArray[np.float64], temperature_K: float) -> npt.NDArray[np.float64]:
    """Weights of the first derivative at ``temperature_K`` of the parabola through three points."""

    offsets = stencil_K - float(temperature_K)
    matrix = np.stack((np.ones(3), offsets, offsets**2), axis=0)
    return np.linalg.solve(matrix, np.asarray([0.0, 1.0, 0.0]))


def _stencil_derivatives(
    prepared: _PreparedResponse, index: int, pressure: float, window: slice, volume_A3_per_atom: float
) -> tuple[float, float] | None:
    """``(alpha, C_P)`` from the fits at a temperature and its neighbors, or None if one of them is invalid.

    The three fits use the node ``window`` of the query, because a window shift would enter the derivatives.
    """

    qha = prepared.qha
    indices = [index - 1, index, index + 1]
    fits = [_fit_state(prepared, i, pressure, window)[0] for i in indices]
    if not all(fit.valid and fit.parameters is not None for fit in fits):
        return None
    temperature = float(qha.temperatures_K[index])
    weights = _derivative_weights(qha.temperatures_K[indices], temperature)
    volumes = np.asarray([fit.parameters.volume_A3_per_atom for fit in fits], dtype=np.float64)
    entropies = np.asarray(
        [
            interpolate_volume_property(qha.volume_A3_per_atom, qha.entropy_eV_per_atom_K[i], volume)
            for i, volume in zip(indices, volumes.tolist(), strict=True)
        ],
        dtype=np.float64,
    )
    expansion = float(np.dot(weights, volumes)) / volume_A3_per_atom
    return expansion, temperature * float(np.dot(weights, entropies))


def derive_response_queries(
    qha: QHAData,
    temperatures_K: npt.ArrayLike,
    pressures_GPa: npt.ArrayLike,
    *,
    reference_energy_eV_per_atom: float,
    _prepared: _PreparedResponse | None = None,
    masked_outside: tuple[float, float] | None = None,
) -> ResponseQueries:
    """Labels of paired queries at native temperatures, from the nodes of :func:`label_nodes`.

    ``masked_outside = (lower, upper)`` states that the caller masks queries with an equilibrium volume outside this
    window (:func:`volume_window_bounds`). They keep the labels of the central fit and skip the entropy and the stencil
    fits of alpha and C_P.
    """

    temperatures = np.asarray(temperatures_K, dtype=np.float64)
    pressures = np.asarray(pressures_GPa, dtype=np.float64)
    if temperatures.ndim != 1 or pressures.shape != temperatures.shape:
        raise ValueError("Temperature and pressure queries must be matching 1D arrays.")
    if np.any(~np.isfinite(temperatures)) or np.any((temperatures < 0.0) | (temperatures > 4000.0)):
        raise ValueError("Temperatures must be finite and within 0--4000 K.")
    if np.any(~np.isfinite(pressures)) or np.any((pressures < 0.0) | (pressures > 40.0)):
        raise ValueError("Pressures must be finite and within 0--40 GPa.")
    if temperatures.size == 0:
        raise ValueError("Temperature and pressure queries cannot be empty.")
    temperature_indices = _native_temperature_indices(qha, temperatures)

    empty = _empty_response_queries(temperatures, pressures)
    outputs = {name: np.asarray(getattr(empty, name)) for name in CACHE_LABEL_FIELDS}
    valid = empty.valid
    if _prepared is None:
        try:
            prepared = _prepare_response(qha, reference_energy_eV_per_atom)
        except (ValueError, FloatingPointError, OverflowError):
            return empty
    else:
        if _prepared.qha is not qha:
            raise ValueError("Prepared response context belongs to a different QHA record.")
        prepared = _prepared
    for query_index, (native_index_value, pressure_value) in enumerate(
        zip(temperature_indices, pressures, strict=True)
    ):
        native_index = int(native_index_value)
        pressure = float(pressure_value)
        central_result, window = _fit_state(prepared, native_index, pressure)
        central = central_result.parameters
        if not central_result.valid or central is None:
            continue
        central_values = np.asarray(
            [
                central.energy_eV_per_atom - prepared.reference_energy_eV_per_atom,
                central.volume_A3_per_atom,
                central.bulk_modulus_eV_per_A3 * GPA_PER_EV_A3,
            ],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(central_values)):
            continue
        outputs["gibbs_residual_eV_per_atom"][query_index] = central_values[0]
        outputs["volume_A3_per_atom"][query_index] = central_values[1]
        outputs["bulk_modulus_GPa"][query_index] = central_values[2]
        valid[query_index, [0, 1, 4]] = True
        if masked_outside is not None and not (
            masked_outside[0] <= central_values[1] <= masked_outside[1]
        ):
            continue

        try:
            entropy = interpolate_volume_property(
                qha.volume_A3_per_atom,
                qha.entropy_eV_per_atom_K[native_index],
                central.volume_A3_per_atom,
            )
        except (ValueError, FloatingPointError, OverflowError):
            entropy = math.nan
        if math.isfinite(entropy):
            outputs["entropy_eV_per_atom_K"][query_index] = entropy
            valid[query_index, 2] = True

        if native_index == 0 or native_index == qha.temperatures_K.size - 1:
            continue
        derivatives = _stencil_derivatives(prepared, native_index, pressure, window, central.volume_A3_per_atom)
        if derivatives is None:
            continue
        expansion, heat_capacity = derivatives
        if math.isfinite(expansion):
            outputs["thermal_expansion_1_per_K"][query_index] = expansion
            valid[query_index, 5] = True
        if math.isfinite(heat_capacity):
            outputs["heat_capacity_cp_eV_per_atom_K"][query_index] = heat_capacity
            valid[query_index, 3] = True

    return ResponseQueries(
        temperature_K=temperatures,
        pressure_GPa=pressures,
        valid=valid,
        **outputs,
    )


def volume_window_bounds(qha: QHAData) -> tuple[float, float]:
    """The sampled volume range."""

    return float(qha.volume_A3_per_atom.min()), float(qha.volume_A3_per_atom.max())


def outside_volume_window(qha: QHAData, volumes_A3_per_atom: npt.ArrayLike) -> npt.NDArray[np.bool_]:
    """Whether equilibrium volumes lie outside the sampled volume range. Non-finite volumes do."""

    volumes = np.asarray(volumes_A3_per_atom, dtype=np.float64)
    lower, upper = volume_window_bounds(qha)
    with np.errstate(invalid="ignore"):
        return ~((volumes >= lower) & (volumes <= upper))
