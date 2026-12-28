"""Interval calibrators: half-widths of 68 % and 95 % intervals from the spread of an ensemble."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

import numpy as np
import pandas as pd

LEVELS = (0.68, 0.95)
GAUSS_Z = {0.68: 0.994457883, 0.95: 1.959963985}
TINY = 1e-12


def _conformal_quantile(values: np.ndarray, level: float) -> float:
    """The split-conformal quantile of n values: the ceil((n + 1) level)-th smallest."""

    values = np.sort(np.asarray(values, dtype=float))
    n = len(values)
    if n == 0:
        return float("nan")
    rank = min(n, math.ceil((n + 1) * level))
    return float(values[rank - 1])


def _bin_labels(prefix: str, values: np.ndarray | None, edges: Sequence[float], side: str) -> np.ndarray | None:
    """Labels "<prefix>0", "<prefix>1", ... of the bins; with ``side`` "left" a value at an edge is in the lower bin."""

    if values is None or not len(edges):
        return None
    values = np.nan_to_num(np.asarray(values, dtype=float), nan=-np.inf)
    index = np.searchsorted(np.asarray(edges, dtype=float), values, side=side)
    return np.char.add(prefix, index.astype(str))


@dataclass
class SpreadCalibrator:
    """Half-widths of central intervals as a function of the ensemble spread.

    The base width is ``factor`` times s * spread (``scale``) or times a non-decreasing function of the spread
    (``isotonic``: interpolated between the knots in log spread, constant below the first and proportional to the
    spread above the last).  Conformal factors then scale it per pressure and temperature bin and per risk level,
    level i covering risk_edges[i-1] <= p_dsp < risk_edges[i].  A group with fewer than ``min_rows`` calibration rows
    has the factor 1.
    """

    method: str
    levels: tuple[float, ...]
    knots_spread: dict[float, list[float]] = field(default_factory=dict)
    knots_width: dict[float, list[float]] = field(default_factory=dict)
    factor: dict[float, float] = field(default_factory=dict)
    pressure_edges: tuple[float, ...] = ()
    temperature_edges: tuple[float, ...] = ()
    risk_edges: tuple[float, ...] = ()
    state_factors: dict[str, dict[float, float]] = field(default_factory=dict)
    risk_factors: dict[str, dict[float, float]] = field(default_factory=dict)
    group_rows: dict[str, int] = field(default_factory=dict)
    min_rows: int = 50
    calibration_rows: int = 0
    notes: list[str] = field(default_factory=list)

    def base_width(self, spread: np.ndarray, level: float) -> np.ndarray:
        spread = np.maximum(np.asarray(spread, dtype=float), TINY)
        if self.method == "scale":
            return spread * self.knots_width[level][0] * self.factor[level]
        xs = np.asarray(self.knots_spread[level])
        ys = np.asarray(self.knots_width[level])
        width = np.interp(np.log(spread), np.log(xs), ys)
        above = spread > xs[-1]
        width[above] = ys[-1] * spread[above] / xs[-1]
        return width * self.factor[level]

    def state_labels(self, pressure: np.ndarray | None, temperature: np.ndarray | None) -> np.ndarray | None:
        parts = [
            _bin_labels("P", pressure, self.pressure_edges, "left"),
            _bin_labels("T", temperature, self.temperature_edges, "left"),
        ]
        parts = [p for p in parts if p is not None]
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else np.char.add(np.char.add(parts[0], "|"), parts[1])

    def risk_labels(self, p_dsp: np.ndarray | None) -> np.ndarray | None:
        return _bin_labels("R", p_dsp, self.risk_edges, "right")

    @staticmethod
    def _lookup(factors: Mapping[str, Mapping[float, float]], labels: np.ndarray, level: float) -> np.ndarray:
        table = {label: values[level] for label, values in factors.items()}
        return np.array([table.get(label, 1.0) for label in labels], dtype=float)

    def width(
        self,
        spread: np.ndarray,
        level: float,
        pressure: np.ndarray | None = None,
        temperature: np.ndarray | None = None,
        p_dsp: np.ndarray | None = None,
    ) -> np.ndarray:
        """Half-width at ``level``, with the risk factors when ``p_dsp`` is given."""

        width = self.base_width(spread, level)
        states = self.state_labels(pressure, temperature) if self.state_factors else None
        if states is not None:
            width = width * self._lookup(self.state_factors, states, level)
        risks = self.risk_labels(p_dsp) if self.risk_factors else None
        if risks is not None:
            width = width * self._lookup(self.risk_factors, risks, level)
        return width

    def to_json(self) -> dict[str, Any]:
        def keyed(d: Mapping[float, Any]) -> dict[str, Any]:
            return {f"{k:g}": v for k, v in d.items()}

        return {
            "method": self.method,
            "levels": list(self.levels),
            "knots_spread": keyed(self.knots_spread),
            "knots_width": keyed(self.knots_width),
            "factor": keyed(self.factor),
            "pressure_edges": list(self.pressure_edges),
            "temperature_edges": list(self.temperature_edges),
            "risk_edges": list(self.risk_edges),
            "state_factors": {name: keyed(v) for name, v in self.state_factors.items()},
            "risk_factors": {name: keyed(v) for name, v in self.risk_factors.items()},
            "group_rows": self.group_rows,
            "min_rows": self.min_rows,
            "calibration_rows": self.calibration_rows,
            "notes": self.notes,
        }

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> SpreadCalibrator:
        def unkeyed(d: Mapping[str, Any]) -> dict[float, Any]:
            return {float(k): v for k, v in d.items()}

        return cls(
            method=value["method"],
            levels=tuple(float(level) for level in value["levels"]),
            knots_spread=unkeyed(value["knots_spread"]),
            knots_width=unkeyed(value["knots_width"]),
            factor=unkeyed(value["factor"]),
            pressure_edges=tuple(value.get("pressure_edges", ())),
            temperature_edges=tuple(value.get("temperature_edges", ())),
            risk_edges=tuple(value.get("risk_edges", ())),
            state_factors={n: unkeyed(v) for n, v in value.get("state_factors", {}).items()},
            risk_factors={n: unkeyed(v) for n, v in value.get("risk_factors", {}).items()},
            group_rows=dict(value.get("group_rows", {})),
            min_rows=int(value.get("min_rows", 50)),
            calibration_rows=int(value.get("calibration_rows", 0)),
            notes=list(value.get("notes", [])),
        )


def _pava(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted least-squares fit that does not decrease (pool adjacent violators)."""

    values, weights, sizes = [], [], []
    for yi, wi in zip(y, w, strict=True):
        values.append(float(yi))
        weights.append(float(wi))
        sizes.append(1)
        while len(values) > 1 and values[-2] > values[-1]:
            total = weights[-2] + weights[-1]
            merged = (values[-2] * weights[-2] + values[-1] * weights[-1]) / total
            size = sizes[-2] + sizes[-1]
            del values[-1], weights[-1], sizes[-1]
            values[-1], weights[-1], sizes[-1] = merged, total, size
    return np.repeat(values, sizes)


def _group_factors(
    cal: SpreadCalibrator, labels: np.ndarray, ratio: Mapping[float, np.ndarray], ordered: Sequence[str] | None = None
) -> dict[str, dict[float, float]]:
    """Conformal factor per label and level.  Factors of ``ordered`` groups (risk levels, low to high) are made
    non-decreasing, and a group with too few rows takes the factor of the group below it."""

    names = list(ordered) if ordered is not None else sorted(pd.unique(labels))
    factors: dict[str, dict[float, float]] = {}
    for name in names:
        sel = labels == name
        cal.group_rows[str(name)] = int(sel.sum())
        if sel.sum() < cal.min_rows:
            cal.notes.append(f"group {name}: {int(sel.sum())} calibration rows < {cal.min_rows}")
            continue
        factors[str(name)] = {level: _conformal_quantile(ratio[level][sel], level) for level in cal.levels}
    if ordered is None or not factors:
        return factors
    fitted = [n for n in names if n in factors]
    counts = np.array([cal.group_rows[n] for n in fitted], dtype=float)
    for level in cal.levels:
        pooled = _pava(np.array([factors[n][level] for n in fitted]), counts)
        for n, value in zip(fitted, pooled, strict=True):
            factors[n][level] = float(value)
    previous = None
    for name in names:
        if name in factors:
            previous = factors[name]
        elif previous is not None:
            factors[name] = dict(previous)
    return factors


def fit_spread_calibrator(
    spread: np.ndarray,
    abs_error: np.ndarray,
    levels: Sequence[float] = LEVELS,
    pressure: np.ndarray | None = None,
    temperature: np.ndarray | None = None,
    p_dsp: np.ndarray | None = None,
    pressure_edges: Sequence[float] = (),
    temperature_edges: Sequence[float] = (),
    risk_edges: Sequence[float] = (),
    min_rows: int = 50,
) -> SpreadCalibrator:
    """Fit half-widths that contain the fractions ``levels`` of |error|, overall and per group."""

    spread = np.maximum(np.asarray(spread, dtype=float), TINY)
    abs_error = np.abs(np.asarray(abs_error, dtype=float))
    ok = np.isfinite(spread) & np.isfinite(abs_error)

    def keep(x):
        return None if x is None else np.asarray(x)[ok]

    spread, abs_error = spread[ok], abs_error[ok]
    pressure, temperature, p_dsp = keep(pressure), keep(temperature), keep(p_dsp)
    n = len(spread)
    if n < 10:
        raise ValueError(f"need at least 10 calibration rows, got {n}")
    cal = SpreadCalibrator(
        method="isotonic",
        levels=tuple(levels),
        calibration_rows=n,
        pressure_edges=tuple(float(x) for x in pressure_edges) if pressure is not None else (),
        temperature_edges=tuple(float(x) for x in temperature_edges) if temperature is not None else (),
        risk_edges=tuple(float(x) for x in risk_edges) if p_dsp is not None else (),
        min_rows=min_rows,
    )
    bins = int(np.clip(n // 300, 5, 40))
    order = np.argsort(spread, kind="stable")
    s_sorted, e_sorted = spread[order], abs_error[order]
    edges = np.unique(np.linspace(0, n, bins + 1).astype(int))
    centers = np.array([np.exp(np.mean(np.log(s_sorted[lo:hi]))) for lo, hi in pairwise(edges)])
    counts = np.diff(edges).astype(float)
    for level in levels:
        quantiles = np.array([np.quantile(e_sorted[lo:hi], level) for lo, hi in pairwise(edges)])
        fitted = np.maximum(_pava(quantiles, counts), TINY)
        # bins of equal spreads have the same center: keep one knot
        xs, first = np.unique(centers, return_index=True)
        cal.knots_spread[level] = xs.tolist()
        cal.knots_width[level] = fitted[first].tolist()
        cal.factor[level] = 1.0
        cal.factor[level] = _conformal_quantile(abs_error / cal.base_width(spread, level), level)
    states = cal.state_labels(pressure, temperature)
    if states is not None:
        ratio = {lv: abs_error / cal.base_width(spread, lv) for lv in levels}
        cal.state_factors = _group_factors(cal, states, ratio)
    risks = cal.risk_labels(p_dsp)
    if risks is not None:
        ratio = {lv: abs_error / cal.width(spread, lv, pressure, temperature) for lv in levels}
        levels_in_order = [f"R{i}" for i in range(len(cal.risk_edges) + 1)]
        cal.risk_factors = _group_factors(cal, risks, ratio, ordered=levels_in_order)
    return cal


def apply_calibrator(
    cal: SpreadCalibrator,
    mean: np.ndarray,
    spread: np.ndarray,
    pressure: np.ndarray | None = None,
    temperature: np.ndarray | None = None,
    p_dsp: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """The bounds lo68, hi68, lo95 and hi95 of predictions with their ensemble spread."""

    out: dict[str, np.ndarray] = {}
    for level in cal.levels:
        half = cal.width(spread, level, pressure, temperature, p_dsp)
        tag = f"{round(100 * level)}"
        out[f"lo{tag}"] = mean - half
        out[f"hi{tag}"] = mean + half
    return out
