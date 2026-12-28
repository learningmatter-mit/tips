"""The data of a fit: the alloy's cells with the member's inputs on them, and its measured boundaries."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tips.alloys.expansion import ce

from . import dilute
from .common import System
from .members import MemberInputs, load_features
from .surrogate import design
from .targets import Target, measured


class CellSet:
    """The cached cells of a system (relax output directories) and the member's inputs on them."""

    def __init__(self, dirs, member, device):
        features, record = load_features(dirs)
        self.ids = list(record["ids"])
        self.occupations = record.get("occupations")
        self.inputs = MemberInputs(member, features, device)
        self.index = np.arange(len(self.ids))

    def free_energies(self, temperatures) -> dict[float, np.ndarray]:
        """{T: G [cells] in eV} at the current adapter."""

        G = self.inputs.values(temperatures=temperatures, fields=("G",))["G"]
        return {T: G[:, j].copy() for j, T in enumerate(temperatures)}


@dataclass
class Boundaries:
    """The fitted boundaries of a system.  A solid solution has the projector P of its expansion J_T = P G_T, a dilute
    solution the coefficients {cell: c} of its solution free energy sum_k c_k G_k."""

    system: System
    targets: list[Target]
    projector: np.ndarray | None = None
    combination: dict[int, float] | None = None

    @property
    def temperatures(self) -> list[float]:
        return sorted({t.T_K for t in self.targets})


def load(cfg: dict, member, device) -> tuple[CellSet, Boundaries]:
    """The cells and boundaries of a fit's configuration (options)."""

    system, fit = System(**cfg["system"]), cfg["fit"]
    cells = CellSet(fit["cells"], member, device)
    targets = measured(cfg, system, fit["T_K"])
    if system.phase is not None:
        combination = dilute.combination(system, cells.ids, int(fit.get("size", dilute.SIZES[0])))
        return cells, Boundaries(system, targets, combination=combination)
    return cells, Boundaries(system, targets, projector=ce.projector(design(cells.occupations, system.features)))
