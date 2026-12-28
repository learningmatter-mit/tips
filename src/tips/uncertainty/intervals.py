"""Interval calibrators: the half-width of a calibrated interval from the ensemble spread."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np

from ..model import STATIC_SCALE_ANIONS, STATIC_SCALE_CLASSES, STATIC_SCALE_NONMETALS

# Central interval levels and the lower bound of the spread.
INTERVAL_LEVELS = (0.68, 0.95)
SPREAD_FLOOR = 1.0e-12

# Groups of the optional teacher entry of a calibrator: "f-electron" (Ce-Lu, Ac-Lr), else the chemistry class.
TEACHER_F_BLOCK = frozenset(range(58, 72)) | frozenset(range(89, 104))
TEACHER_GROUPS = (*STATIC_SCALE_CLASSES, "f-electron")
# Two-sided Gaussian quantiles of the interval levels.
GAUSSIAN_Z = {0.68: 0.994457883, 0.95: 1.959963985}
_NONMETALS = frozenset(STATIC_SCALE_NONMETALS)


def gaussian_z(level: float) -> float:
    """The two-sided Gaussian quantile of a central interval level."""

    return GAUSSIAN_Z[level] if level in GAUSSIAN_Z else NormalDist().inv_cdf(0.5 + level / 2.0)


def chemistry_class(atomic_numbers: Sequence[int] | np.ndarray) -> str:
    """The chemistry class of a structure, one of ``STATIC_SCALE_CLASSES``.

    The first match of: one element; with O; with F, Cl, Br or I; with S, Se or Te; with N, P, As or Sb; no nonmetal
    (intermetallic); other (carbides, borides, silicides, hydrides, ...).
    """

    elements = frozenset(int(z) for z in np.asarray(atomic_numbers).reshape(-1))
    if len(elements) == 1:
        return STATIC_SCALE_CLASSES[0]
    for index, members in enumerate(STATIC_SCALE_ANIONS, start=1):
        if elements & set(members):
            return STATIC_SCALE_CLASSES[index]
    return STATIC_SCALE_CLASSES[5] if not elements & _NONMETALS else STATIC_SCALE_CLASSES[6]


def teacher_group(atomic_numbers: Sequence[int] | np.ndarray) -> str:
    """The group of a structure in ``TEACHER_GROUPS``: "f-electron" with an f element, else its chemistry class."""

    elements = frozenset(int(z) for z in np.asarray(atomic_numbers).reshape(-1))
    if elements & TEACHER_F_BLOCK:
        return "f-electron"
    return chemistry_class(sorted(elements))


def _teacher_table(value: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The checked ``teacher`` entry of a calibrator: standard deviations per group at the temperature nodes.

    ``kind`` "absolute" is in calibrator units, "relative" is a fraction of the predicted value. The group "all" is
    used for groups without an entry. Without nodes each group has one value for every temperature."""

    if value is None:
        return None
    kind = str(value["kind"])
    if kind not in ("absolute", "relative"):
        raise ValueError(f"teacher table kind must be 'absolute' or 'relative', got {kind!r}")
    nodes = tuple(float(t) for t in value.get("temperature_K", ()))
    sigma = {str(g): tuple(float(x) for x in v) for g, v in value["sigma"].items()}
    if "all" not in sigma:
        raise ValueError("a teacher table needs the pooled entry 'all'")
    size = max(len(nodes), 1)
    if any(len(v) != size or not all(math.isfinite(x) and x >= 0.0 for x in v) for v in sigma.values()):
        raise ValueError(f"teacher table entries must hold {size} finite nonnegative values")
    if list(nodes) != sorted(nodes):
        raise ValueError("teacher table temperatures must increase")
    return {"kind": kind, "temperature_K": nodes, "sigma": sigma}


def level_tag(level: float) -> str:
    """Key suffix of an interval level: ``"68"`` for 0.68 (``lo68``, ``hi68``)."""

    return f"{round(100 * level)}"


def _bin_index(values: np.ndarray, edges: Sequence[float], side: str) -> np.ndarray:
    # NaN falls into the lowest bin.
    values = np.nan_to_num(np.asarray(values, dtype=float), nan=-np.inf)
    return np.searchsorted(np.asarray(edges, dtype=float), values, side=side)


@dataclass(frozen=True)
class IntervalCalibrator:
    """Half-width of the central intervals of one quantity as a function of the ensemble spread.

    The half-width is the product of

    - a non-decreasing function of the spread: proportional to it (``method`` "scale"), or for "isotonic" interpolated
      in log spread between knots, constant below the first knot and proportional above the last;
    - a global conformal ``factor``;
    - a factor of the pressure and temperature bin (``state_factors``, right-closed bins);
    - a factor of the risk level, the bin of ``p_dsp`` (``risk_factors``).

    Bins without an entry have factor 1. For the level "r2scan" the disagreement between the two reference
    potentials it was fitted to is added in quadrature, ``sqrt(h^2 + (z sigma_T)^2)``, with ``sigma_T`` per group from
    ``teacher`` and ``z`` the Gaussian quantile of the level.
    """

    method: str
    levels: tuple[float, ...]
    knots_spread: Mapping[float, tuple[float, ...]]
    knots_width: Mapping[float, tuple[float, ...]]
    factor: Mapping[float, float]
    pressure_edges: tuple[float, ...] = ()
    temperature_edges: tuple[float, ...] = ()
    risk_edges: tuple[float, ...] = ()
    state_factors: Mapping[str, Mapping[float, float]] = field(default_factory=dict)
    risk_factors: Mapping[str, Mapping[float, float]] = field(default_factory=dict)
    teacher: Mapping[str, Any] | None = None

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> IntervalCalibrator:
        """The calibrator of one entry of ``calibrators.json``."""

        def unkeyed(mapping: Mapping[str, Any]) -> dict[float, Any]:
            return {float(key): item for key, item in mapping.items()}

        if value["method"] not in ("scale", "isotonic"):
            raise ValueError(f"unknown calibration method {value['method']!r}")
        return cls(
            method=str(value["method"]),
            levels=tuple(float(level) for level in value["levels"]),
            knots_spread={
                k: tuple(map(float, v)) for k, v in unkeyed(value["knots_spread"]).items()
            },
            knots_width={k: tuple(map(float, v)) for k, v in unkeyed(value["knots_width"]).items()},
            factor={k: float(v) for k, v in unkeyed(value["factor"]).items()},
            pressure_edges=tuple(float(x) for x in value.get("pressure_edges", ())),
            temperature_edges=tuple(float(x) for x in value.get("temperature_edges", ())),
            risk_edges=tuple(float(x) for x in value.get("risk_edges", ())),
            state_factors={n: unkeyed(v) for n, v in value.get("state_factors", {}).items()},
            risk_factors={n: unkeyed(v) for n, v in value.get("risk_factors", {}).items()},
            teacher=_teacher_table(value.get("teacher")),
        )

    def teacher_sigma(
        self, group: np.ndarray, temperature: np.ndarray | None = None, value: np.ndarray | None = None
    ) -> np.ndarray:
        """The teacher standard deviation (calibrator units) for each element of ``group``.

        It is linear in ``temperature`` between the nodes, constant below the first, and above the last continues the
        last segment if that rises. A relative table is multiplied by ``|value|``."""

        table = self.teacher
        if table is None:
            raise ValueError("this calibrator has no teacher table")
        group = np.asarray(group, dtype=object)
        out = np.empty(group.shape, dtype=float)
        nodes = np.asarray(table["temperature_K"], dtype=float)
        t = None if temperature is None else np.broadcast_to(np.asarray(temperature, dtype=float), group.shape)
        for name in set(group.reshape(-1).tolist()):
            rows = group == name
            sigma = np.asarray(table["sigma"].get(str(name), table["sigma"]["all"]), dtype=float)
            if len(nodes) <= 1 or t is None:
                out[rows] = sigma[0]
                continue
            at = t[rows]
            slope = max((sigma[-1] - sigma[-2]) / (nodes[-1] - nodes[-2]), 0.0)
            out[rows] = np.where(at > nodes[-1], sigma[-1] + slope * (at - nodes[-1]), np.interp(at, nodes, sigma))
        if table["kind"] == "relative":
            if value is None:
                raise ValueError("a relative teacher table needs the predicted values")
            out = out * np.abs(np.broadcast_to(np.asarray(value, dtype=float), group.shape))
        return out

    def base_width(self, spread: np.ndarray, level: float) -> np.ndarray:
        """The spread function times the global factor."""

        spread = np.maximum(np.asarray(spread, dtype=float), SPREAD_FLOOR)
        if self.method == "scale":
            return spread * self.knots_width[level][0] * self.factor[level]
        knots = np.asarray(self.knots_spread[level])
        widths = np.asarray(self.knots_width[level])
        width = np.interp(np.log(spread), np.log(knots), widths)
        width = np.where(spread > knots[-1], widths[-1] * spread / knots[-1], width)
        return width * self.factor[level]

    def _state_factor(
        self, level: float, pressure: np.ndarray | None, temperature: np.ndarray | None
    ) -> np.ndarray | float:
        """The factor of the state bins, labeled ``P<i>``, ``T<j>`` or ``P<i>|T<j>``."""

        bins = [
            (prefix, edges, _bin_index(values, edges, "left"))
            for prefix, edges, values in (
                ("P", self.pressure_edges, pressure),
                ("T", self.temperature_edges, temperature),
            )
            if values is not None and len(edges)
        ]
        if not self.state_factors or not bins:
            return 1.0
        table = {label: values[level] for label, values in self.state_factors.items()}
        if len(bins) == 1:
            prefix, edges, index = bins[0]
            lookup = np.asarray([table.get(f"{prefix}{i}", 1.0) for i in range(len(edges) + 1)])
            return lookup[index]
        (_, p_edges, p_index), (_, t_edges, t_index) = bins
        lookup = np.asarray(
            [
                [table.get(f"P{i}|T{j}", 1.0) for j in range(len(t_edges) + 1)]
                for i in range(len(p_edges) + 1)
            ]
        )
        return lookup[p_index, t_index]

    def _risk_factor(self, level: float, p_dsp: np.ndarray | None) -> np.ndarray | float:
        """The factor of the risk level, labeled ``R<i>`` for ``p_dsp >= risk_edges[i - 1]``."""

        if not self.risk_factors or p_dsp is None or not len(self.risk_edges):
            return 1.0
        table = {label: values[level] for label, values in self.risk_factors.items()}
        lookup = np.asarray([table.get(f"R{i}", 1.0) for i in range(len(self.risk_edges) + 1)])
        return lookup[_bin_index(p_dsp, self.risk_edges, "right")]

    def half_width(
        self,
        spread: np.ndarray,
        level: float,
        *,
        pressure: np.ndarray | None = None,
        temperature: np.ndarray | None = None,
        p_dsp: np.ndarray | None = None,
        group: np.ndarray | None = None,
        value: np.ndarray | None = None,
    ) -> np.ndarray:
        """Half-width at ``level`` (calibrator units) for arrays of matching shape.

        ``group`` holds the :func:`teacher_group` of each element and ``value`` the predictions, which a relative
        teacher table needs. Factors whose argument is None are left out."""

        width = self.base_width(spread, level)
        width = width * self._state_factor(level, pressure, temperature)
        width = width * self._risk_factor(level, p_dsp)
        if self.teacher is not None and group is not None:
            term = gaussian_z(level) * self.teacher_sigma(group, temperature, value)
            width = np.sqrt(width**2 + term**2)
        return width


def load_calibrators(path: str | os.PathLike[str]) -> dict[str, IntervalCalibrator]:
    """The calibrators of a ``calibrators.json`` by name (``qha_G``, ``md_G_P0``, ...)."""

    with Path(path).open(encoding="utf-8") as handle:
        payload = json.load(handle)
    return {str(name): IntervalCalibrator.from_json(value) for name, value in payload.items()}


# (statistics, level) -> ThermoPrediction field -> (calibrator, factor from the field's unit to the calibrator's).
# A pair of calibrators is for P = 0 and P > 0. Missing entries have no calibrated interval.
CalibratedFields = dict[str, tuple[str | tuple[str, str], float]]


def _harmonic_fields(prefix: str) -> CalibratedFields:
    return {
        "gibbs_residual_eV_per_atom": (f"{prefix}_G", 1.0e3),
        "gibbs_free_energy_eV_per_atom": (f"{prefix}_G", 1.0e3),
        "volume_A3_per_atom": (f"{prefix}_V", 1.0),
        "entropy_J_per_mol_K": (f"{prefix}_S", 1.0),
        "heat_capacity_cp_J_per_mol_K": (f"{prefix}_Cp", 1.0),
        "bulk_modulus_GPa": (f"{prefix}_B", 1.0),
        "thermal_expansion_1_per_K": (f"{prefix}_alpha", 1.0e5),
    }


CALIBRATED_FIELDS: dict[tuple[str, str], CalibratedFields] = {
    ("quantum_harmonic", "pbe"): _harmonic_fields("qha"),
    ("classical", "pbe"): {
        "gibbs_residual_eV_per_atom": (("md_G_P0", "md_G_P"), 1.0e3),
        "gibbs_free_energy_eV_per_atom": (("md_G_P0", "md_G_P"), 1.0e3),
    },
    ("quantum_harmonic", "r2scan"): _harmonic_fields("r2scan"),
}


def calibrated_interval(
    calibrators: Mapping[str, IntervalCalibrator],
    statistics: str,
    field_name: str,
    mean: np.ndarray,
    spread: np.ndarray,
    *,
    temperature_K: np.ndarray,
    pressure_GPa: np.ndarray,
    p_dsp: np.ndarray | None = None,
    theory_level: str = "pbe",
    teacher_group: np.ndarray | None = None,
) -> dict[str, np.ndarray] | None:
    """The bounds ``lo68``, ``hi68``, ``lo95`` and ``hi95`` of a prediction field, or None without a calibrator.

    ``mean`` and ``spread`` have the same shape, and the other arrays must broadcast to it. ``teacher_group`` holds the
    :func:`teacher_group` of each structure, for calibrators with a teacher table or group factors. Bounds are in the
    unit of the field.
    """

    entry = CALIBRATED_FIELDS.get((statistics, theory_level), {}).get(field_name)
    if entry is None:
        return None
    names, factor = entry
    zero_name, positive_name = (names, names) if isinstance(names, str) else names
    if zero_name not in calibrators or positive_name not in calibrators:
        return None
    shape = np.shape(mean)
    temperature = np.broadcast_to(np.asarray(temperature_K, dtype=float), shape)
    pressure = np.broadcast_to(np.asarray(pressure_GPa, dtype=float), shape)
    risk = None if p_dsp is None else np.broadcast_to(np.asarray(p_dsp, dtype=float), shape)
    group = None if teacher_group is None else np.broadcast_to(np.asarray(teacher_group, dtype=object), shape)
    scaled = np.asarray(spread, dtype=float) * factor
    zero, positive = calibrators[zero_name], calibrators[positive_name]
    arguments = {"pressure": pressure, "temperature": temperature, "p_dsp": risk, "group": group,
                 "value": np.asarray(mean, dtype=float) * factor}
    bounds: dict[str, np.ndarray] = {}
    for level in sorted(set(zero.levels) & set(positive.levels)):
        half = positive.half_width(scaled, level, **arguments)
        if zero is not positive:
            half = np.where(pressure == 0.0, zero.half_width(scaled, level, **arguments), half)
        half = half / factor
        bounds[f"lo{level_tag(level)}"] = mean - half
        bounds[f"hi{level_tag(level)}"] = mean + half
    return bounds
