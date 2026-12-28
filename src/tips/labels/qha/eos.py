"""Quasi-harmonic G, V, B, S, C_P and alpha of one material from its volume nodes, as in the training labels.

At each state (T on the 5 K grid of the nodes, P up to 40 GPa) a Vinet equation of state is fitted to
``E(V) + F_vib(V, T) + P V`` over the nine nodes centered on the lowest one (fewer at the ends). It gives G relative to
the static energy of the center, V and B. S is the entropy of the nodes interpolated linearly to V, and alpha and C_P
are central differences between the neighboring temperatures. The checks of a fit are in :func:`central_fit` and
:func:`_with_label_qc`, and the choice of nodes is in :func:`label_nodes`.

``qh`` uses the quantum harmonic free energy with the zero-point energy, and ``ch`` the classical harmonic one,
``F = 3 kB T ln(theta_log(V) / T)``.
"""

from __future__ import annotations

import math
from dataclasses import astuple, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import leastsq

EV_A3_PER_GPA = 0.006_241_509_074_460_763
GPA_PER_EV_A3 = 1.0 / EV_A3_PER_GPA
KB_EV_PER_K = 8.617_333_262_145e-5
EOS_MAX_RESIDUAL_NORM_EV_PER_ATOM = 0.005
EOS_MIN_BULK_MODULUS_GPA = 5.0
EOS_MAX_REFERENCE_VOLUME_RATIO = 1.25
CENTRAL_FIT_HALF_WIDTH = 4
LABEL_QC_MAX_BULK_DERIVATIVE = 20.0
LABEL_QC_NODE_CURVATURE_RATIO = (0.5, 2.0)
LABEL_QC_MAX_ZPE_RISE_EV_PER_ATOM = 5.0e-4
FIELDS = (
    "gibbs_residual_eV_per_atom",
    "volume_A3_per_atom",
    "entropy_eV_per_atom_K",
    "heat_capacity_cp_eV_per_atom_K",
    "bulk_modulus_GPa",
    "thermal_expansion_1_per_K",
)


@dataclass(frozen=True, slots=True)
class QHAData:
    """Volume-dependent harmonic data of one material (nodes sorted by volume)."""

    temperatures_K: npt.NDArray[np.float64]
    linear_strain: npt.NDArray[np.float64]
    volume_A3_per_atom: npt.NDArray[np.float64]
    energy_eV_per_atom: npt.NDArray[np.float64]
    free_energy_eV_per_atom: npt.NDArray[np.float64]  # [temperature, node]
    entropy_eV_per_atom_K: npt.NDArray[np.float64]

    @classmethod
    def from_nodes(cls, temperatures, strain, volume, energy, free_energy, entropy) -> QHAData:
        volume = np.asarray(volume, dtype=np.float64)
        order = np.argsort(volume, kind="stable")
        if np.any(np.diff(volume[order]) <= 0.0):
            raise ValueError("Volumes must be distinct.")
        values = {
            "strain": np.asarray(strain, dtype=np.float64)[order],
            "energy": np.asarray(energy, dtype=np.float64)[order],
            "free": np.asarray(free_energy, dtype=np.float64)[:, order],
            "entropy": np.asarray(entropy, dtype=np.float64)[:, order],
        }
        for name, array in values.items():
            if not np.all(np.isfinite(array)):
                raise ValueError(f"{name} contains non-finite values.")
        if np.flatnonzero(np.isclose(values["strain"], 0.0, rtol=0.0, atol=1.0e-12)).size != 1:
            raise ValueError("linear_strain must contain exactly one zero-strain node.")
        return cls(
            temperatures_K=np.ascontiguousarray(temperatures, dtype=np.float64),
            linear_strain=np.ascontiguousarray(values["strain"]),
            volume_A3_per_atom=np.ascontiguousarray(volume[order]),
            energy_eV_per_atom=np.ascontiguousarray(values["energy"]),
            free_energy_eV_per_atom=np.ascontiguousarray(values["free"]),
            entropy_eV_per_atom_K=np.ascontiguousarray(values["entropy"]),
        )

    @property
    def center_index(self) -> int:
        return int(np.flatnonzero(np.isclose(self.linear_strain, 0.0, rtol=0.0, atol=1.0e-12))[0])

    def nodes(self, selection: slice) -> QHAData:
        return replace(
            self,
            linear_strain=self.linear_strain[selection],
            volume_A3_per_atom=self.volume_A3_per_atom[selection],
            energy_eV_per_atom=self.energy_eV_per_atom[selection],
            free_energy_eV_per_atom=self.free_energy_eV_per_atom[:, selection],
            entropy_eV_per_atom_K=self.entropy_eV_per_atom_K[:, selection],
        )

    def classical_harmonic(self) -> QHAData:
        """The data with ``F = 3 kB T ln(theta_log(V)/T)`` and ``S = 3 kB (1 + ln(T/theta_log))``, zero at T = 0.

        theta_log comes from the quantum entropy at 3000 K and at the highest temperature, which give the leading
        ``1/T^2`` quantum correction.
        """

        temperatures = self.temperatures_K
        high = float(temperatures[-1])
        low = min(3000.0, 0.75 * high)
        s_low = np.asarray(
            [np.interp(low, temperatures, column) for column in self.entropy_eV_per_atom_K.T]
        )
        s_high = self.entropy_eV_per_atom_K[-1]
        correction = (s_low - s_high - 3.0 * KB_EV_PER_K * np.log(low / high)) / (1.0 / high**2 - 1.0 / low**2)
        log_theta = 1.0 + np.log(high) - (s_high + correction / high**2) / (3.0 * KB_EV_PER_K)
        positive = temperatures > 0.0
        log_t = np.log(np.where(positive, temperatures, 1.0))[:, None]
        free = np.where(
            positive[:, None], 3.0 * KB_EV_PER_K * temperatures[:, None] * (log_theta[None, :] - log_t), 0.0
        )
        entropy = np.where(positive[:, None], 3.0 * KB_EV_PER_K * (1.0 + log_t - log_theta[None, :]), 0.0)
        return replace(self, free_energy_eV_per_atom=free, entropy_eV_per_atom_K=entropy)


@dataclass(frozen=True, slots=True)
class Vinet:
    energy_eV_per_atom: float
    volume_A3_per_atom: float
    bulk_modulus_eV_per_A3: float
    bulk_derivative: float


@dataclass(frozen=True, slots=True)
class Fit:
    parameters: Vinet | None
    invalid_reasons: tuple[str, ...]

    @property
    def valid(self) -> bool:
        return self.parameters is not None and not self.invalid_reasons


def vinet_energy(volume, parameters: Vinet) -> npt.NDArray[np.float64]:
    volume = np.asarray(volume, dtype=np.float64)
    x = np.cbrt(volume / parameters.volume_A3_per_atom)
    eta = 1.5 * (parameters.bulk_derivative - 1.0)
    displacement = 1.0 - x
    if abs(eta) < 1.0e-6:
        shape = 0.5 * displacement**2 + eta * displacement**3 / 3.0 + eta**2 * displacement**4 / 8.0
    else:
        shape = (1.0 + (eta * displacement - 1.0) * np.exp(eta * displacement)) / eta**2
    scale = 9.0 * parameters.bulk_modulus_eV_per_A3 * parameters.volume_A3_per_atom
    return parameters.energy_eV_per_atom + scale * shape


def fit_vinet(volume, energy, *, initial) -> Vinet:
    """Four-parameter Vinet fit (MINPACK Levenberg-Marquardt through ``scipy.optimize.leastsq``)."""

    volume = np.asarray(volume, dtype=np.float64)
    energy = np.asarray(energy, dtype=np.float64)
    if volume.ndim != 1 or energy.shape != volume.shape or volume.size < 4:
        raise ValueError("Vinet fitting requires at least four matching volume-energy points.")
    if not np.all(np.isfinite(volume)) or not np.all(np.isfinite(energy)):
        raise ValueError("Vinet fitting inputs must be finite.")
    if np.any(volume <= 0.0) or np.any(np.diff(volume) <= 0.0):
        raise ValueError("Vinet volumes must be positive and strictly increasing.")
    initial = np.asarray(initial, dtype=np.float64)
    displacement = np.empty_like(volume)
    shape = np.empty_like(volume)
    exponential = np.empty_like(volume)

    def residual(values):
        energy0, bulk, derivative, volume0 = values.tolist()
        np.divide(volume, volume0, out=displacement)
        np.cbrt(displacement, out=displacement)
        np.subtract(1.0, displacement, out=displacement)
        eta = 1.5 * (derivative - 1.0)
        if abs(eta) < 1.0e-6:
            np.copyto(shape, 0.5 * displacement**2 + eta * displacement**3 / 3.0 + eta**2 * displacement**4 / 8.0)
        else:
            np.multiply(eta, displacement, out=shape)
            np.exp(shape, out=exponential)
            np.subtract(shape, 1.0, out=shape)
            np.multiply(shape, exponential, out=shape)
            np.add(1.0, shape, out=shape)
            np.divide(shape, eta**2, out=shape)
        np.multiply(9.0 * bulk * volume0, shape, out=shape)
        np.add(energy0, shape, out=shape)
        return np.subtract(shape, energy)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        fitted, _covariance, _information, message, status = leastsq(residual, initial, full_output=True)
    parameters = Vinet(float(fitted[0]), float(fitted[3]), float(fitted[1]), float(fitted[2]))
    if status not in {1, 2, 3, 4}:
        raise ValueError(f"Vinet fit did not converge: {message}")
    if not np.all(np.isfinite(fitted)):
        raise ValueError(f"Vinet fit returned non-finite parameters: {message}")
    return parameters


def initial_guess(volume, energy) -> npt.NDArray[np.float64]:
    """``[E0, B0, B', V0]`` from the parabola through the lowest node and its neighbors (B' = 4)."""

    volume = np.asarray(volume, dtype=np.float64)
    energy = np.asarray(energy, dtype=np.float64)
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
    width = min(int(count), 2 * int(half_width) + 1)
    start = min(max(int(index) - int(half_width), 0), int(count) - width)
    return slice(start, start + width)


def residual_bound(count: int) -> float:
    return EOS_MAX_RESIDUAL_NORM_EV_PER_ATOM / math.sqrt(int(count))


def _window_fit(volume, energy, initial=None) -> tuple[Vinet, float]:
    start = initial_guess(volume, energy) if initial is None else initial
    parameters = fit_vinet(volume, energy, initial=start)
    with np.errstate(over="ignore", invalid="ignore"):
        residual = vinet_energy(volume, parameters) - energy
    return parameters, float(np.sqrt(np.mean(residual * residual)))


def central_fit(volume, energy, *, reference_volume: float, window: slice | None = None) -> tuple[Fit, slice]:
    volume = np.asarray(volume, dtype=np.float64)
    energy = np.asarray(energy, dtype=np.float64)
    if window is None:
        window = central_window(volume.size, int(np.argmin(energy)))
    try:
        parameters, rms = _window_fit(volume[window], energy[window])
    except (ValueError, FloatingPointError, OverflowError):
        return Fit(None, ("fit_failed",)), window
    ratio = parameters.volume_A3_per_atom / reference_volume
    reasons = []
    if not np.all(np.isfinite([*astuple(parameters), rms])):
        reasons.append("nonfinite")
    if rms > residual_bound(window.stop - window.start):
        reasons.append("residual_norm")
    if parameters.bulk_modulus_eV_per_A3 * GPA_PER_EV_A3 < EOS_MIN_BULK_MODULUS_GPA:
        reasons.append("bulk_modulus")
    if parameters.volume_A3_per_atom <= 0.0 or ratio > EOS_MAX_REFERENCE_VOLUME_RATIO:
        reasons.append("reference_volume")
    return Fit(parameters, tuple(reasons)), window


def _reference_fit(volume, energy) -> Vinet:
    window = central_window(volume.size, int(np.argmin(energy)))
    parameters, rms = _window_fit(volume[window], energy[window])
    if (
        not np.all(np.isfinite([*astuple(parameters), rms]))
        or parameters.volume_A3_per_atom <= 0.0
        or parameters.bulk_modulus_eV_per_A3 < 0.0
        or rms > residual_bound(window.stop - window.start)
    ):
        raise ValueError("Electronic reference EOS fit is invalid.")
    return parameters


def central_branch_nodes(qha: QHAData) -> slice:
    """The convex part of E(V) around the center, cut where a sliding nine-node Vinet fit exceeds its residual bound."""

    volume, energy = qha.volume_A3_per_atom, qha.energy_eV_per_atom
    count, center = volume.size, qha.center_index
    with np.errstate(divide="ignore", invalid="ignore"):
        pressure = -np.diff(energy) / np.diff(volume)
    first = center
    while first > 0 and (first == count - 1 or pressure[first - 1] > pressure[first]):
        first -= 1
    last = center
    while last < count - 1 and (last == 0 or pressure[last - 1] > pressure[last]):
        last += 1
    convex = slice(first, last + 1)
    volume, energy = volume[convex], energy[convex]
    try:
        window = central_window(volume.size, int(np.argmin(energy)))
        reference = _reference_fit(volume, energy)
    except (ValueError, FloatingPointError, OverflowError):
        return convex
    width = window.stop - window.start
    bound = residual_bound(width)
    start = [reference.energy_eV_per_atom, reference.bulk_modulus_eV_per_A3, reference.bulk_derivative,
             reference.volume_A3_per_atom]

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


def zero_point_monotone_nodes(qha: QHAData) -> slice:
    zero_point = np.asarray(qha.free_energy_eV_per_atom[0], dtype=np.float64)
    first = last = qha.center_index
    while first > 0 and zero_point[first] - zero_point[first - 1] <= LABEL_QC_MAX_ZPE_RISE_EV_PER_ATOM:
        first -= 1
    while last < zero_point.size - 1 and zero_point[last + 1] - zero_point[last] <= LABEL_QC_MAX_ZPE_RISE_EV_PER_ATOM:
        last += 1
    return slice(first, last + 1)


def label_nodes(qha: QHAData) -> QHAData:
    """The nodes that the fits use: the central branch where the zero-point energy does not rise with volume."""

    nodes = central_branch_nodes(qha)
    run = zero_point_monotone_nodes(qha)
    return qha.nodes(slice(max(nodes.start, run.start), min(nodes.stop, run.stop)))


def _node_bulk_modulus(volume, potential, volume0: float) -> float:
    volume = np.asarray(volume, dtype=np.float64)
    potential = np.asarray(potential, dtype=np.float64)
    if volume.size < 3:
        return math.nan
    with np.errstate(invalid="ignore"):
        node = int(np.argmin(np.abs(volume - float(volume0))))
    node = min(max(node, 1), volume.size - 2)
    v0, v1, v2 = volume[node - 1 : node + 2].tolist()
    p0, p1, p2 = potential[node - 1 : node + 2].tolist()
    curvature = ((p2 - p1) / (v2 - v1) - (p1 - p0) / (v1 - v0)) / (0.5 * (v2 - v0))
    return float(v1 * curvature)


def _with_label_qc(fit: Fit, volume, potential) -> Fit:
    if fit.parameters is None:
        return fit
    reasons = []
    if not 0.0 < fit.parameters.bulk_derivative <= LABEL_QC_MAX_BULK_DERIVATIVE:
        reasons.append("bulk_derivative")
    node = _node_bulk_modulus(volume, potential, fit.parameters.volume_A3_per_atom)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.float64(fit.parameters.bulk_modulus_eV_per_A3) / np.float64(node)
    if not LABEL_QC_NODE_CURVATURE_RATIO[0] < ratio < LABEL_QC_NODE_CURVATURE_RATIO[1]:
        reasons.append("node_curvature")
    return replace(fit, invalid_reasons=fit.invalid_reasons + tuple(reasons)) if reasons else fit


def interpolate_volume_property(volumes, values, target: float) -> float:
    volumes = np.asarray(volumes, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(volumes)) or not np.all(np.isfinite(values)):
        raise ValueError("Volume interpolation inputs must be finite.")
    if volumes[0] <= target <= volumes[-1]:
        return float(np.interp(target, volumes, values))
    first, second = (0, 1) if target < volumes[0] else (volumes.size - 2, volumes.size - 1)
    slope = (values[second] - values[first]) / (volumes[second] - volumes[first])
    return float(values[first] + slope * (target - volumes[first]))


def _derivative_weights(stencil, temperature: float) -> npt.NDArray[np.float64]:
    offsets = stencil - float(temperature)
    matrix = np.stack((np.ones(3), offsets, offsets**2), axis=0)
    right = np.zeros(3, dtype=np.float64)
    right[1] = 1.0
    return np.linalg.solve(matrix, right)


def response(qha: QHAData, temperatures, pressures, *, reference_energy: float,
             volume_window: str = "mask") -> dict[str, np.ndarray]:
    """G - E_ref, V, S, C_P, B and alpha at pairs of temperature and pressure, with validity flags.

    With ``volume_window = "mask"`` (the training labels) a state with a volume outside the range of the nodes is
    invalid. ``"keep"`` keeps the extrapolated state.
    """

    temperatures = np.asarray(temperatures, dtype=np.float64)
    pressures = np.asarray(pressures, dtype=np.float64)
    indices = np.clip(np.searchsorted(qha.temperatures_K, temperatures), 0, qha.temperatures_K.size - 1)
    if not np.all(np.isclose(qha.temperatures_K[indices], temperatures, rtol=0.0, atol=1.0e-8)):
        raise ValueError("Temperatures must lie on the native 5 K grid.")
    outputs = {name: np.full(temperatures.shape, np.nan) for name in FIELDS}
    valid = np.zeros((temperatures.size, len(FIELDS)), dtype=bool)
    try:
        reference_volume = float(_reference_fit(qha.volume_A3_per_atom, qha.energy_eV_per_atom).volume_A3_per_atom)
    except (ValueError, FloatingPointError, OverflowError):
        return {**outputs, "valid": valid}
    helmholtz = qha.energy_eV_per_atom[None, :] + qha.free_energy_eV_per_atom
    lower, upper = float(qha.volume_A3_per_atom.min()), float(qha.volume_A3_per_atom.max())
    cache: dict[tuple, Fit] = {}

    def fit_at(index: int, pressure: float, window: slice | None = None) -> tuple[Fit, slice]:
        potential = helmholtz[index] + qha.volume_A3_per_atom * float(pressure) * EV_A3_PER_GPA
        if window is None:
            window = central_window(potential.size, int(np.argmin(potential)))
        key = (int(index), float(pressure), window.start, window.stop)
        if key not in cache:
            fit = central_fit(qha.volume_A3_per_atom, potential, reference_volume=reference_volume, window=window)[0]
            cache[key] = _with_label_qc(fit, qha.volume_A3_per_atom, potential)
        return cache[key], window

    for query, (index, pressure) in enumerate(zip(indices.tolist(), pressures.tolist(), strict=True)):
        result, window = fit_at(index, pressure)
        if not result.valid:
            continue
        central = result.parameters
        values = np.asarray([central.energy_eV_per_atom - reference_energy, central.volume_A3_per_atom,
                             central.bulk_modulus_eV_per_A3 * GPA_PER_EV_A3])
        if not np.all(np.isfinite(values)):
            continue
        outputs["gibbs_residual_eV_per_atom"][query] = values[0]
        outputs["volume_A3_per_atom"][query] = values[1]
        outputs["bulk_modulus_GPa"][query] = values[2]
        valid[query, [0, 1, 4]] = True
        if volume_window == "mask" and not lower <= values[1] <= upper:
            valid[query] = False
            continue
        try:
            entropy = interpolate_volume_property(qha.volume_A3_per_atom, qha.entropy_eV_per_atom_K[index],
                                                  central.volume_A3_per_atom)
        except (ValueError, FloatingPointError, OverflowError):
            entropy = math.nan
        if math.isfinite(entropy):
            outputs["entropy_eV_per_atom_K"][query] = entropy
            valid[query, 2] = True
        if index == 0 or index == qha.temperatures_K.size - 1:
            continue
        stencil = np.asarray([index - 1, index, index + 1], dtype=np.int64)
        results = [fit_at(int(value), pressure, window)[0] for value in stencil]
        if not all(item.valid for item in results):
            continue
        parameters = [item.parameters for item in results]
        weights = _derivative_weights(qha.temperatures_K[stencil], float(qha.temperatures_K[index]))
        volumes = np.asarray([item.volume_A3_per_atom for item in parameters])
        expansion = float(np.dot(weights, volumes)) / central.volume_A3_per_atom
        if math.isfinite(expansion):
            outputs["thermal_expansion_1_per_K"][query] = expansion
            valid[query, 5] = True
        entropies = np.asarray([
            interpolate_volume_property(qha.volume_A3_per_atom, entropy, item.volume_A3_per_atom)
            for entropy, item in zip(qha.entropy_eV_per_atom_K[stencil], parameters, strict=True)
        ])
        cp = float(qha.temperatures_K[index]) * float(np.dot(weights, entropies))
        if math.isfinite(cp):
            outputs["heat_capacity_cp_eV_per_atom_K"][query] = cp
            valid[query, 3] = True
    return {**outputs, "valid": valid}


def material_outputs(qha: QHAData, temperatures, pressures, *, reference_energy: float,
                     volume_window: str = "mask") -> list[dict[str, Any]]:
    """Rows of G, V, B, S, C_P and alpha in qh and ch statistics on a (T, P) grid. Invalid values are NaN."""

    states = np.meshgrid(np.asarray(temperatures, float), np.asarray(pressures, float), indexing="ij")
    flat_t, flat_p = states[0].ravel(), states[1].ravel()
    rows = []
    for statistics, data in (("qh", qha), ("ch", qha.classical_harmonic())):
        values = response(data, flat_t, flat_p, reference_energy=reference_energy, volume_window=volume_window)
        for index, (temperature, pressure) in enumerate(zip(flat_t.tolist(), flat_p.tolist(), strict=True)):
            row = {"statistics": statistics, "temperature_K": temperature, "pressure_GPa": pressure}
            for column, name in enumerate(FIELDS):
                row[name] = float(values[name][index]) if values["valid"][index, column] else math.nan
            rows.append(row)
    return rows


def qha_data_from_nodes(nodes, *, node_classes: str = "relative_asr",
                        minimum_volumes: int = 4) -> tuple[QHAData, float] | None:
    """The fit domain of one material as :class:`QHAData`, and the static energy of its center."""

    from tips.labels.qha.judge import STABLE, fit_domain
    from tips.labels.qha.phonons import temperature_grid

    column = "node_class_relative_asr" if node_classes == "relative_asr" else "node_class"
    analyzed = [row for row in nodes if row.get(column) is not None and int(row[column]) in (0, 1)]
    grid = sorted(row["linear_strain"] for row in nodes if row.get("node_class") is not None)
    if not grid or 0.0 not in [round(value, 12) for value in grid]:
        return None
    classes = {row["linear_strain"]: "stable" if int(row[column]) == STABLE else "unresolved" for row in analyzed}
    domain = fit_domain(grid, classes, minimum_volumes)
    if not domain["fit_eligible"]:
        return None
    chosen = {round(value, 12) for value in domain["selected_linear_strain"]}
    rows = sorted((row for row in nodes if round(row["linear_strain"], 12) in chosen),
                  key=lambda row: row["linear_strain"])
    qha = QHAData.from_nodes(
        temperature_grid(),
        [row["linear_strain"] for row in rows],
        [row["volume_A3_per_atom"] for row in rows],
        [row["static_energy_eV_per_atom"] for row in rows],
        np.column_stack([row["f_vib_eV_per_atom"] for row in rows]),
        np.column_stack([row["entropy_eV_per_atom_K"] for row in rows]),
    )
    center = next(row for row in rows if abs(row["linear_strain"]) <= 1e-12)
    return qha, float(center["static_energy_eV_per_atom"])


def write_outputs(root: Path, temperatures, pressures, settings: dict, *, node_classes: str) -> dict[str, int]:
    """Write ``root/outputs.parquet`` with the outputs of every material in ``root/nodes.parquet``."""

    import pyarrow as pa
    import pyarrow.parquet as pq

    from tips.labels.qha.io import nodes_by_material

    by_material = nodes_by_material(root)
    rows = []
    labeled = 0
    for material_id, nodes in by_material.items():
        prepared = qha_data_from_nodes(nodes, node_classes=node_classes)
        if prepared is None:
            continue
        qha, reference_energy = prepared
        labeled += 1
        for row in material_outputs(label_nodes(qha), temperatures, pressures, reference_energy=reference_energy,
                                    volume_window=settings.get("volume_window", "mask")):
            rows.append({"material_id": material_id, **row})
    pq.write_table(pa.Table.from_pylist(rows) if rows else pa.table({}), Path(root) / "outputs.parquet")
    return {"materials": len(by_material), "labeled": labeled, "rows": len(rows)}
