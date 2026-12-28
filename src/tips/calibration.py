"""Calibration of predicted phase boundaries with known equilibrium points.

Predicted boundaries inherit the static energy errors of the foundation model, typically a few meV/atom.  An error of
1 meV/atom moves a boundary by ``0.1602 / |dV|`` GPa (``dV`` in A^3/atom).  :func:`calibrate_phase_offsets` fits one
constant per phase (eV/atom) to known points ``G_low = G_high`` by weighted least squares.  One point fixes the offset
difference of its two phases.  Boundaries between phases that are linked through calibrated ones follow from it
(:meth:`PhaseCalibration.is_determined`).  With ``entropy=True`` each phase also gets a constant entropy offset, which
corrects the Clapeyron slope of boundaries known at several temperatures.  Offset differences that no point fixes are
set by the minimum-norm solution, so a phase without a point keeps its predicted energy.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

# One phase, or an assemblage {phase: atom fraction} with the fraction-weighted G per atom.
Side = str | Mapping[str, float]
# An offset of 1 meV/atom moves a boundary by GPA_PER_MEV_A3 / |dV| GPa (dV in A^3/atom).
GPA_PER_MEV_A3 = 0.160_217_662_08
_EV_PER_GPA_A3 = 1.0 / 160.217_662_08
_J_PER_MOL_PER_EV = 96_485.332_123_310_02
# Temperature scale of the entropy unknowns, for the conditioning.  The solution does not depend on it.
_ENTROPY_SCALE_K = 1000.0


@dataclass(frozen=True, slots=True)
class EquilibriumPoint:
    """A known equilibrium ``G_low = G_high`` between two phases or assemblages at ``(T, P)``.

    A side is a phase name or ``{phase: atom fraction}`` with fractions that sum to one.  Both sides have the same
    composition, and their order does not matter.  Uncertainties, given for every point or for none, make the fit a
    chi-square fit with the predicted volume and entropy changes at the points.  ``weight`` multiplies the point's
    least-squares weight.
    """

    low: Side
    high: Side
    temperature_K: float
    pressure_GPa: float
    weight: float = 1.0
    pressure_uncertainty_GPa: float | None = None
    temperature_uncertainty_K: float | None = None

    @property
    def has_uncertainty(self) -> bool:
        return self.pressure_uncertainty_GPa is not None or self.temperature_uncertainty_K is not None


def _side_vector(side: Side, index: Mapping[str, int]) -> np.ndarray:
    parts = {side: 1.0} if isinstance(side, str) else dict(side)
    if not parts:
        raise ValueError("an equilibrium side needs at least one phase")
    vector = np.zeros(len(index))
    for phase, fraction in parts.items():
        if phase not in index:
            raise KeyError(f"unknown phase {phase!r}; known: {sorted(index)}")
        if not (np.isfinite(fraction) and fraction > 0.0):
            raise ValueError(f"atom fraction of {phase!r} must be positive, got {fraction}")
        vector[index[phase]] += float(fraction)
    if not np.isclose(vector.sum(), 1.0, rtol=0.0, atol=1e-6):
        raise ValueError(f"atom fractions of an assemblage must sum to 1, got {vector.sum():.6g}")
    return vector


def _reaction_vector(low: Side, high: Side, index: Mapping[str, int]) -> np.ndarray:
    """Coefficients ``c`` with ``c . G = G_high - G_low``."""

    return _side_vector(high, index) - _side_vector(low, index)


def _rank(singular: np.ndarray, shape: tuple[int, ...], scale: float | None = None) -> int:
    reference = singular.max(initial=0.0) if scale is None else scale
    tolerance = reference * max(shape) * np.finfo(float).eps * 16
    return int(np.sum(singular > tolerance))


def _entropy_design(design: np.ndarray, temperatures: np.ndarray) -> np.ndarray:
    """Coefficients of the scaled entropy unknowns ``u = T_scale dS``: ``-T c / T_scale``."""

    return -(temperatures / _ENTROPY_SCALE_K)[:, None] * design


def _operators(
    design: np.ndarray, temperatures: np.ndarray, root: np.ndarray, entropy: bool
) -> tuple[np.ndarray, np.ndarray | None, int, int, np.ndarray, np.ndarray | None]:
    """Weighted least-squares maps from the targets ``-gap`` ``[points]`` to the offsets ``[phases]``.

    Returns the maps to the energy offsets (eV/atom) and to the scaled entropy offsets, their ranks, and orthonormal
    bases of the energy and entropy combinations that the points fix.  The entropy offsets explain only what constant
    offsets cannot.  Among those solutions they change the entropy differences of the given boundaries least, so a
    boundary known at one temperature keeps its predicted slope unless a loop ties it to others, and then have the
    smallest norm.  The energy offsets take the rest.
    """

    points = len(root)
    weighted = root[:, None] * design
    left, singular, right = np.linalg.svd(weighted, full_matrices=False)
    rank = _rank(singular, weighted.shape)
    energy_pinv = right[:rank].T @ (left[:, :rank].T / singular[:rank, None])
    basis = right[:rank]
    if not entropy:
        return energy_pinv * root[None, :], None, rank, 0, basis, None
    scaled = root[:, None] * _entropy_design(design, temperatures)
    projector = np.eye(points) - left[:, :rank] @ left[:, :rank].T
    residual = projector @ scaled
    # The full right basis includes the free entropy directions.
    s_left, s_singular, s_right = np.linalg.svd(residual, full_matrices=True)
    s_rank = _rank(s_singular, residual.shape, scale=float(np.linalg.norm(scaled, 2)))
    entropy_pinv = s_right[:s_rank].T @ (s_left[:, :s_rank].T / s_singular[:s_rank, None])
    entropy_pinv = entropy_pinv @ projector
    free = s_right[s_rank:].T
    if free.shape[1]:
        tied = design @ free
        t_left, t_singular, t_right = np.linalg.svd(tied, full_matrices=False)
        t_rank = _rank(t_singular, tied.shape, scale=float(np.linalg.norm(design, 2)))
        tied_pinv = t_right[:t_rank].T @ (t_left[:, :t_rank].T / t_singular[:t_rank, None])
        entropy_pinv = entropy_pinv - free @ (tied_pinv @ (design @ entropy_pinv))
    energy_pinv = energy_pinv @ (np.eye(points) - scaled @ entropy_pinv)
    return (
        energy_pinv * root[None, :],
        entropy_pinv * root[None, :],
        rank,
        s_rank,
        basis,
        s_right[:s_rank],
    )


def _in_span(vector: np.ndarray, basis: np.ndarray | None) -> bool:
    if basis is None or not len(basis):
        return False
    rest = vector - basis.T @ (basis @ vector)
    return bool(np.linalg.norm(rest) <= 1e-8 * max(1.0, float(np.linalg.norm(vector))))


def _axis_weights(axis: np.ndarray, value: float, name: str) -> list[tuple[int, float]]:
    """Grid indices and weights that interpolate ``value`` linearly."""

    close = np.flatnonzero(np.isclose(axis, value, rtol=1e-6, atol=1e-6))
    if close.size:
        return [(int(close[0]), 1.0)]
    order = np.argsort(axis)
    ordered = axis[order]
    if axis.size < 2 or not (ordered[0] < value < ordered[-1]):
        raise ValueError(f"{name} = {value} lies outside the prediction grid [{ordered[0]:g}, {ordered[-1]:g}]")
    upper = int(np.searchsorted(ordered, value))
    lower = upper - 1
    weight = (value - ordered[lower]) / (ordered[upper] - ordered[lower])
    return [(int(order[lower]), 1.0 - weight), (int(order[upper]), weight)]


def _at_point(
    values: np.ndarray,
    temperatures: np.ndarray,
    pressures: np.ndarray,
    temperature: float,
    pressure: float,
) -> np.ndarray:
    """``values[..., nT, nP]`` interpolated bilinearly at one ``(T, P)``."""

    result = np.zeros(values.shape[:-2])
    for i, wt in _axis_weights(temperatures, temperature, "temperature_K"):
        for j, wp in _axis_weights(pressures, pressure, "pressure_GPa"):
            result = result + wt * wp * values[..., i, j]
    return result


@dataclass(frozen=True, slots=True)
class PhaseCalibration:
    """Per-phase offsets fitted to known equilibrium points.

    The calibrated G per atom of phase ``k`` is ``G + offsets_eV_per_atom[k]``, minus ``T`` times its entropy offset
    with ``entropy=True``.  The ``member_*`` arrays ``[members, phases]`` calibrate each member of an ensemble.
    """

    phases: tuple[str, ...]
    offsets_eV_per_atom: np.ndarray
    points: tuple[EquilibriumPoint, ...]
    gap_eV_per_atom: np.ndarray  # [points], predicted G_high - G_low
    residuals_eV_per_atom: np.ndarray  # [points], the same after calibration
    design: np.ndarray  # [points, phases], coefficients c with c . G = G_high - G_low
    rank: int  # number of independent energy differences that the points fix
    member_offsets_eV_per_atom: np.ndarray | None = None
    uncertainty_eV_per_atom: np.ndarray | None = None  # [points]
    entropy_offsets_J_per_mol_K: np.ndarray | None = None
    member_entropy_offsets_J_per_mol_K: np.ndarray | None = None
    entropy_rank: int = 0
    _energy_basis: np.ndarray | None = None
    _entropy_basis: np.ndarray | None = None

    def _index(self) -> dict[str, int]:
        return {phase: k for k, phase in enumerate(self.phases)}

    def _has_entropy(self) -> bool:
        offsets = self.entropy_offsets_J_per_mol_K
        return offsets is not None and bool(np.any(offsets != 0.0))

    def _shift(self, vector: np.ndarray, temperature_K: float | None) -> float:
        shift = float(vector @ self.offsets_eV_per_atom)
        if self._has_entropy():
            if temperature_K is None:
                raise ValueError("with entropy offsets the shift depends on temperature_K")
            entropy = float(vector @ self.entropy_offsets_J_per_mol_K) / _J_PER_MOL_PER_EV
            shift -= float(temperature_K) * entropy
        return shift

    def offset(self, phase: str, temperature_K: float | None = None) -> float:
        """Shift of one phase's G (eV/atom), at ``temperature_K`` with entropy offsets."""

        vector = np.zeros(len(self.phases))
        vector[self._index()[phase]] = 1.0
        return self._shift(vector, temperature_K)

    def reaction_offset(self, low: Side, high: Side, temperature_K: float | None = None) -> float:
        """Shift of ``G_high - G_low`` (eV/atom), at ``temperature_K`` with entropy offsets."""

        return self._shift(_reaction_vector(low, high, self._index()), temperature_K)

    def is_determined(self, low: Side, high: Side) -> bool:
        """Whether the points fix the offset of ``G_high - G_low``, alone or through a chain of boundaries."""

        return _in_span(_reaction_vector(low, high, self._index()), self._energy_basis)

    def is_entropy_determined(self, low: Side, high: Side) -> bool:
        """Whether points at several temperatures fix the entropy offset of ``G_high - G_low``."""

        return _in_span(_reaction_vector(low, high, self._index()), self._entropy_basis)

    def apply(
        self,
        gibbs: Any,
        *,
        members: bool = False,
        temperature_K: Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Calibrated G per atom (eV/atom).

        ``gibbs`` is a prediction of the calibrated phases in the order of ``phases``, or an array ``[phases, ...]``
        (``[phases, nT, ...]`` on the grid ``temperature_K`` with entropy offsets).  With ``members=True`` it is an
        ensemble prediction or an array ``[members, phases, ...]``, and each member gets its own offsets.
        """

        if members:
            if self.member_offsets_eV_per_atom is None:
                raise ValueError("these offsets were not fitted per member")
            values = (
                np.asarray(gibbs.members["gibbs_free_energy_eV_per_atom"], dtype=float)
                if hasattr(gibbs, "members")
                else np.asarray(gibbs, dtype=float)
            )
            offsets, entropy = self.member_offsets_eV_per_atom, self.member_entropy_offsets_J_per_mol_K
            lead = 2
        else:
            values = np.asarray(getattr(gibbs, "gibbs_free_energy_eV_per_atom", gibbs), dtype=float)
            offsets, entropy = self.offsets_eV_per_atom, self.entropy_offsets_J_per_mol_K
            lead = 1
        if values.shape[:lead] != offsets.shape:
            axes = "members, phases" if members else "phases"
            raise ValueError(f"expected leading axes {offsets.shape} ({axes}), got {values.shape}")
        result = values + offsets.reshape(offsets.shape + (1,) * (values.ndim - lead))
        if self._has_entropy():
            temperatures = getattr(gibbs, "temperature_K", temperature_K)
            if temperatures is None:
                raise ValueError("entropy offsets need the temperature axis (temperature_K)")
            temperatures = np.asarray(temperatures, dtype=float).reshape(-1)
            if values.ndim <= lead or values.shape[lead] != temperatures.size:
                raise ValueError(
                    f"entropy offsets need a temperature axis of length {temperatures.size} after "
                    f"the phases, got {values.shape}"
                )
            term = -(entropy / _J_PER_MOL_PER_EV)[..., None] * temperatures
            result = result + term.reshape(term.shape + (1,) * (values.ndim - lead - 1))
        return result


def _grid_field(name: str, value: Any, shape: tuple[int, ...]) -> np.ndarray | None:
    if value is None:
        return None
    array = np.asarray(value, dtype=float)
    if array.shape != shape:
        raise ValueError(f"{name} must be [phases, nT, nP] = {shape}, got {array.shape}")
    return array


def _point_uncertainties(points, design, at, volume, entropy) -> np.ndarray | None:
    """``sqrt((dV sigma_P)^2 + (dS sigma_T)^2)`` of each point (eV/atom), None without uncertainties."""

    flags = [point.has_uncertainty for point in points]
    if not any(flags):
        return None
    if not all(flags):
        raise ValueError("give a pressure or temperature uncertainty for every point or for none")
    sigma = np.zeros(len(points))
    for k, point in enumerate(points):
        if point.pressure_uncertainty_GPa is not None:
            if volume is None:
                raise ValueError("pressure uncertainties need predicted volumes (properties='volume')")
            sigma_p = float(point.pressure_uncertainty_GPa)
            if not (np.isfinite(sigma_p) and sigma_p >= 0.0):
                raise ValueError(f"pressure uncertainty must be non-negative, got {sigma_p}")
            delta_volume = design[k] @ at(volume, point)  # A^3/atom
            sigma[k] += (delta_volume * sigma_p * _EV_PER_GPA_A3) ** 2
        if point.temperature_uncertainty_K is not None:
            if entropy is None:
                raise ValueError("temperature uncertainties need predicted entropies (properties='entropy')")
            sigma_t = float(point.temperature_uncertainty_K)
            if not (np.isfinite(sigma_t) and sigma_t >= 0.0):
                raise ValueError(f"temperature uncertainty must be non-negative, got {sigma_t}")
            delta_entropy = design[k] @ at(entropy, point) / _J_PER_MOL_PER_EV  # eV/K/atom
            sigma[k] += (delta_entropy * sigma_t) ** 2
    # A floor of 1e-6 eV/atom keeps the weight of a point without uncertainty finite.
    return np.sqrt(np.maximum(sigma, 1e-12))


def calibrate_phase_offsets(
    prediction: Any,
    phases: Sequence[str],
    points: Sequence[EquilibriumPoint],
    *,
    entropy: bool = False,
    temperature_K: Sequence[float] | np.ndarray | None = None,
    pressure_GPa: Sequence[float] | np.ndarray | None = None,
    member_gibbs: np.ndarray | None = None,
    volume_A3_per_atom: np.ndarray | None = None,
    entropy_J_per_mol_K: np.ndarray | None = None,
) -> PhaseCalibration:
    """Fit per-phase offsets to known equilibrium points.

    ``prediction`` holds one structure per entry of ``phases``: a ``ThermoPrediction``, an ``EnsemblePrediction`` or an
    array of G per atom ``[phases, nT, nP]`` (eV/atom) on the grid ``temperature_K`` x ``pressure_GPa``.  With an array
    ``member_gibbs`` ``[members, phases, nT, nP]``, ``volume_A3_per_atom`` and ``entropy_J_per_mol_K``
    ``[phases, nT, nP]`` are optional.  Values at the points are interpolated bilinearly, and points outside the grid
    are rejected.  The offsets minimize ``sum_i w_i (G_high - G_low)_i^2`` with ``w_i = weight_i / sigma_i^2``, where
    the uncertainties ``sigma_i`` need the predicted volumes or entropies.  ``entropy=True`` adds a constant entropy
    offset per phase.  Example::

        points = [EquilibriumPoint("quartz", "coesite", 1000.0, 2.7)]
        calibration = calibrate_phase_offsets(prediction, ["quartz", "coesite", "stishovite"], points)
        G = calibration.apply(prediction)  # [3, nT, nP]
    """

    names = tuple(str(name) for name in phases)
    if len(set(names)) != len(names):
        raise ValueError("phase names must be unique")
    index = {name: k for k, name in enumerate(names)}
    points = tuple(points)
    if not points:
        raise ValueError("at least one equilibrium point is required")
    if hasattr(prediction, "gibbs_free_energy_eV_per_atom"):
        gibbs = np.asarray(prediction.gibbs_free_energy_eV_per_atom, dtype=float)
        temperatures = np.asarray(prediction.temperature_K, dtype=float).reshape(-1)
        pressures = np.asarray(prediction.pressure_GPa, dtype=float).reshape(-1)
        member_values = getattr(prediction, "members", None)
        if member_values is not None and member_gibbs is None:
            member_gibbs = member_values.get("gibbs_free_energy_eV_per_atom")
        if volume_A3_per_atom is None:
            volume_A3_per_atom = getattr(prediction, "volume_A3_per_atom", None)
        if entropy_J_per_mol_K is None:
            entropy_J_per_mol_K = getattr(prediction, "entropy_J_per_mol_K", None)
    else:
        if temperature_K is None or pressure_GPa is None:
            raise ValueError("an array of G needs temperature_K and pressure_GPa")
        gibbs = np.asarray(prediction, dtype=float)
        temperatures = np.asarray(temperature_K, dtype=float).reshape(-1)
        pressures = np.asarray(pressure_GPa, dtype=float).reshape(-1)
    shape = (len(names), temperatures.size, pressures.size)
    if gibbs.shape != shape:
        raise ValueError(f"G must be [phases, nT, nP] = {shape}, got {gibbs.shape}")
    volume = _grid_field("volume_A3_per_atom", volume_A3_per_atom, shape)
    entropy_grid = _grid_field("entropy_J_per_mol_K", entropy_J_per_mol_K, shape)
    if member_gibbs is not None:
        member_gibbs = np.asarray(member_gibbs, dtype=float)
        if member_gibbs.ndim != 4 or member_gibbs.shape[1:] != shape:
            raise ValueError(f"member G must be [members, *{shape}], got {member_gibbs.shape}")

    def at(values: np.ndarray, point: EquilibriumPoint) -> np.ndarray:
        return _at_point(values, temperatures, pressures, point.temperature_K, point.pressure_GPa)

    design = np.stack([_reaction_vector(p.low, p.high, index) for p in points])
    point_temperatures = np.array([float(p.temperature_K) for p in points])
    weights = np.array([float(p.weight) for p in points])
    if not np.all(np.isfinite(weights) & (weights > 0.0)):
        raise ValueError("point weights must be positive and finite")
    gap = np.einsum("ik,ik->i", design, np.stack([at(gibbs, p) for p in points]))
    sigma = _point_uncertainties(points, design, at, volume, entropy_grid)
    if sigma is not None:
        weights = weights / sigma**2
    root = np.sqrt(weights / weights.max())
    energy_op, entropy_op, rank, entropy_rank, energy_basis, entropy_basis = _operators(
        design, point_temperatures, root, entropy
    )

    def entropy_offsets(target: np.ndarray) -> np.ndarray:
        # From the scaled unknowns T_scale dS (eV/atom) to J/(mol K) per atom.
        return entropy_op @ target / _ENTROPY_SCALE_K * _J_PER_MOL_PER_EV

    offsets = energy_op @ -gap
    entropy_values = None if entropy_op is None else entropy_offsets(-gap)
    residuals = gap + design @ offsets
    if entropy_values is not None:
        residuals = residuals - point_temperatures * (design @ entropy_values) / _J_PER_MOL_PER_EV
    member_offsets = member_entropy = None
    if member_gibbs is not None:
        member_gap = np.einsum(
            "ik,mik->mi", design, np.stack([at(member_gibbs, p) for p in points], axis=1)
        )
        member_offsets = -member_gap @ energy_op.T
        if entropy_op is not None:
            member_entropy = np.stack([entropy_offsets(-row) for row in member_gap])
    return PhaseCalibration(
        phases=names,
        offsets_eV_per_atom=offsets,
        points=points,
        gap_eV_per_atom=gap,
        residuals_eV_per_atom=residuals,
        design=design,
        rank=rank,
        member_offsets_eV_per_atom=member_offsets,
        uncertainty_eV_per_atom=sigma,
        entropy_offsets_J_per_mol_K=entropy_values,
        member_entropy_offsets_J_per_mol_K=member_entropy,
        entropy_rank=entropy_rank,
        _energy_basis=energy_basis,
        _entropy_basis=entropy_basis,
    )


__all__ = [
    "GPA_PER_MEV_A3",
    "EquilibriumPoint",
    "PhaseCalibration",
    "Side",
    "calibrate_phase_offsets",
]
