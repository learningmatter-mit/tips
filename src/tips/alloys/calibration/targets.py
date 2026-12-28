"""The measured phase boundaries of a configuration.

``measured`` gives the boundaries at a list of temperatures, from the config's digitized phase ``diagrams`` or from
its table ``measurements`` (docs/experimental_data.md).  With diagrams, a target is the mean composition of the
diagrams with their standard deviation as sigma.  A row of the table gives log10 x with the uncertainty ``fit.sigma``.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass

import numpy as np

from tips.fit import catalog

from .common import System

BRANCHES = ("lo", "hi")  # the boundary of the solution rich in the first element, and of the other
SIGMA_FLOOR = 0.01  # smallest sigma of a mean of diagrams (atom fraction)
SIGMA_SINGLE = 0.02  # sigma where only one diagram has a value
DEFAULT_SIGMA = 0.05  # log10 x


@dataclass(frozen=True)
class Target:
    """A measured composition ``x`` at ``T_K`` with the uncertainty ``sigma``, of log10 x if ``log10``."""

    T_K: float
    branch: str
    x: float
    sigma: float
    log10: bool


def diagram_targets(diagrams: dict, T: float) -> dict[str, tuple[float, float]]:
    """{branch: (mean composition, sigma)} at T of the diagrams that have a point there.

    ``diagrams``: {name: {"gap": [[T, x_lo, x_hi], ...], "critical": [T, x], "critical_is_lower_bound": bool}}."""

    rows = [row[1:] for d in diagrams.values() for row in d["gap"] if row[0] == T]
    if not rows:
        raise ValueError(f"no diagram has the boundaries at {T:g} K")
    out = {}
    for k, branch in enumerate(BRANCHES):
        xs = [float(row[k]) for row in rows]
        sigma = max(SIGMA_FLOOR, float(np.std(xs, ddof=1))) if len(xs) > 1 else SIGMA_SINGLE
        out[branch] = (float(np.mean(xs)), sigma)
    return out


def diagram_temperatures(diagrams: dict) -> list[float]:
    return sorted({float(row[0]) for d in diagrams.values() for row in d["gap"]})


def critical_target(diagrams: dict) -> dict | None:
    """The critical point: mean and spread of the diagrams that show it (None without any), and the highest lower bound
    of the others."""

    shown = [d for d in diagrams.values() if d.get("critical")]
    points = [d["critical"] for d in shown if not d.get("critical_is_lower_bound")]
    bounds = [d["critical"] for d in shown if d.get("critical_is_lower_bound")]
    if not points:
        return None
    T = [float(p[0]) for p in points]
    return {"T_K": float(np.mean(T)), "spread_K": float(np.std(T, ddof=1)) if len(T) > 1 else 0.0,
            "x": float(np.mean([p[1] for p in points])), "lower_bound": max(bounds) if bounds else None}


def table_targets(path, system: System, temperatures, sigma: float) -> list[Target]:
    """The measured compositions of ``system`` at ``temperatures`` in a table with the columns system, kind ("binodal"
    or "solvus"), T_K, phase_1, x_1, phase_2 and x_2."""

    with open(path, newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["system"] == system.name and r["kind"] in ("binodal", "solvus")]
    out = []
    for T in temperatures:
        found = {}
        for row in rows:
            if not math.isclose(float(row["T_K"]), float(T)):
                continue
            for x, phase in ((row["x_1"], row["phase_1"]), (row["x_2"], row["phase_2"])):
                if not x.strip():
                    continue
                branch = "lo" if system.phase is not None or f"{system.elements[0]}-rich" in phase else "hi"
                if branch in found:
                    raise ValueError(f"{path}: more than one {system.name} composition of the branch {branch!r} at "
                                     f"{T:g} K")
                found[branch] = Target(float(T), branch, float(x), float(sigma), True)
        if not found:
            known = ", ".join(f"{t:g}" for t in sorted({float(r["T_K"]) for r in rows}))
            raise ValueError(f"{path}: no {system.name} composition at {T:g} K (temperatures: {known or 'none'})")
        out += found.values()
    return out


def measured(cfg: dict, system: System, temperatures) -> list[Target]:
    """The measured boundaries at ``temperatures`` in the order of that list."""

    if cfg.get("diagrams"):
        return [Target(float(T), branch, x, sigma, False) for T in temperatures
                for branch, (x, sigma) in diagram_targets(cfg["diagrams"], float(T)).items()]
    if not cfg.get("measurements"):
        raise ValueError("the config needs diagrams or measurements")
    return table_targets(catalog.resolve_value(cfg["measurements"]), system, temperatures,
                         cfg["fit"].get("sigma", DEFAULT_SIGMA))


def standardized(target: Target, x):
    """(model - measured) / sigma of the composition ``x`` (torch)."""

    import torch

    if target.log10:
        return (torch.log10(x.clamp_min(1e-30)) - math.log10(target.x)) / target.sigma
    return (x - target.x) / target.sigma
