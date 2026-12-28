"""Shared definitions of the alloy calibration: the system of a configuration, the table temperatures and output files.

Occupation 0 is the first element of a system and 1 the second; x is the atom fraction of the second element.  A system
is the block ``system`` of a config in configs/alloys, or of any other config file (docs/alloys.md).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tips.alloys.montecarlo.estimator import KB_EV_PER_K as KB_EV

__all__ = ["CONFIGS", "KB_EV", "LEVELS", "QUERY_MODE", "T_GRID", "System", "claim", "jsonable", "load_system",
           "write_json"]

CONFIGS = Path(__file__).resolve().parents[4] / "configs" / "alloys"  # of the checkout
QUERY_MODE = {"pbe": 3, "experimental": 4}  # tips.model query modes: quantum with the learned anharmonic term
LEVELS = tuple(QUERY_MODE)
T_GRID = tuple(np.arange(200.0, 2000.1, 50.0).tolist())  # K, the default temperatures of a table


@dataclass(frozen=True)
class System:
    """A binary fcc alloy.  With ``phase`` it is a dilute solution of the second element in the first against that
    compound (dilute), else a solid solution over all compositions."""

    elements: tuple[str, str]
    lattice_A: tuple[float, ...]  # starting fcc lattice parameters (of the host alone with ``phase``)
    features: dict = field(default_factory=dict)  # optional terms of the cluster expansion (ce.FeatureSet)
    seed: int = 0  # of the design cells
    coverage: dict | None = None  # {"T_K", "n"}: states of the coverage cells (baselines coverage)
    phase: dict | None = None  # arguments of ase.spacegroup.crystal: symbols, basis, spacegroup, cellpar

    def __post_init__(self) -> None:
        object.__setattr__(self, "elements", tuple(self.elements))
        object.__setattr__(self, "lattice_A", tuple(float(a) for a in self.lattice_A))
        needed = 2 if self.phase is None else 1
        if len(self.elements) != 2 or len(self.lattice_A) != needed:
            raise ValueError(f"system: two elements and {needed} lattice parameter(s), got {self.elements} and "
                             f"{self.lattice_A}")

    @property
    def key(self) -> str:
        """The system's name in files and cell ids, e.g. "aupt"."""

        return "".join(self.elements).lower()

    @property
    def name(self) -> str:
        return "-".join(self.elements)

    @property
    def numbers(self) -> tuple[int, int]:
        from ase.data import atomic_numbers

        return (atomic_numbers[self.elements[0]], atomic_numbers[self.elements[1]])

    def lattice_guess(self, x: float) -> float:
        """Vegard's law between the starting lattice parameters (every cell is relaxed)."""

        return (1.0 - x) * self.lattice_A[0] + x * self.lattice_A[1]


def load_system(source: str | os.PathLike[str], dilute: bool = False) -> System:
    """The system of a config: a file, or the name of one in configs/alloys ("au-pt").  It must be a dilute alloy with
    ``dilute``, else a solid solution."""

    from tips.training import resolve_config

    path = Path(source)
    if path.suffix not in (".yaml", ".yml", ".json"):
        path = CONFIGS / f"{source}.yaml"
    if not path.is_file():
        raise SystemExit(f"{path}: no such config (known: {', '.join(sorted(p.stem for p in CONFIGS.glob('*.yaml')))})")
    system = System(**resolve_config(path).mapping["system"])
    if (system.phase is not None) != dilute:
        raise SystemExit(f"{path}: " + ("a solid solution (no system.phase)" if dilute else
                                        "a dilute alloy (system.phase), see tips.alloys.calibration.dilute"))
    return system


def claim(out: Path, stale_hours: float = 3.0) -> bool:
    """Claim an output directory: False when it is finished (summary.json) or another task holds a fresh lock."""

    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").is_file():
        return False
    lock = out / "running.lock"
    try:
        lock.mkdir()
        return True
    except FileExistsError:
        if time.time() - lock.stat().st_mtime > stale_hours * 3600.0:
            os.utime(lock)
            return True
        return False


def jsonable(value):
    """``json.dumps`` default for numpy values."""

    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1))
