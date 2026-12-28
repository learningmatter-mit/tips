"""Relaxation of one or several structures with a static potential: FIRE on atoms and cell at a fixed space group."""

from __future__ import annotations

import warnings
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import torch
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE


@dataclass(frozen=True, slots=True)
class RelaxationResult:
    """A relaxed structure.

    - ``atoms``: the relaxed copy of the input, without calculator;
    - ``converged``: whether the forces fell below the tolerance within the step limit;
    - ``steps``: number of FIRE steps;
    - ``maximum_force_eV_per_A``: largest atomic force of the relaxed structure;
    - ``symprec_A``: tolerance (A) of the space-group constraint, None without it.
    """

    atoms: Atoms
    converged: bool
    steps: int
    maximum_force_eV_per_A: float
    symprec_A: float | None = None


# Tolerances of ASE's FixSymmetry. The second is used when symmetrizing at the first moves an atom by more than
# MAX_SYMMETRIZATION_DISPLACEMENT_A.
SYMMETRY_TOLERANCES_A = (1e-2, 1e-3)
MAX_SYMMETRIZATION_DISPLACEMENT_A = 0.03


def _symmetrized_copy(atoms: Atoms, symprec_A: float | None) -> tuple[Atoms, Any, float]:
    """A symmetrized copy of ``atoms``, its FixSymmetry constraint and the tolerance used."""

    from ase.constraints import FixSymmetry

    for tolerance in SYMMETRY_TOLERANCES_A if symprec_A is None else (float(symprec_A),):
        trial = atoms.copy()
        constraint = FixSymmetry(trial, symprec=tolerance)
        moved = float(np.linalg.norm(trial.positions - atoms.positions, axis=1).max(initial=0.0))
        if moved <= MAX_SYMMETRIZATION_DISPLACEMENT_A:
            break
    return trial, constraint, tolerance


def _working_copy(atoms: Atoms, fix_symmetry: bool, symprec_A: float | None) -> tuple[Atoms, Any, float | None]:
    """The copy of ``atoms`` to relax, its symmetry constraint and the tolerance (None without ``fix_symmetry``)."""

    if not fix_symmetry:
        return atoms.copy(), None, None
    relaxed, constraint, tolerance = _symmetrized_copy(atoms, symprec_A)
    relaxed.set_constraint([*relaxed.constraints, constraint])
    return relaxed, constraint, tolerance


def _cell_filter(atoms: Atoms, exp_cell_factor: float | None) -> FrechetCellFilter:
    """ASE's FrechetCellFilter on ``atoms``. ``exp_cell_factor`` None is ASE's default, the atom count."""

    if exp_cell_factor is None:
        return FrechetCellFilter(atoms)
    if not (exp_cell_factor > 0.0):
        raise ValueError("exp_cell_factor must be positive")
    return FrechetCellFilter(atoms, exp_cell_factor=float(exp_cell_factor))


def _result(
    relaxed: Atoms, constraint: Any, tolerance: float | None, optimizer: FIRE, converged: bool
) -> RelaxationResult:
    """The result of a finished relaxation. Removes the calculator and the symmetry constraint from ``relaxed``."""

    forces = relaxed.get_forces()
    maximum_force = float(np.linalg.norm(forces, axis=1).max(initial=0.0))
    steps = int(optimizer.get_number_of_steps())
    relaxed.set_constraint([c for c in relaxed.constraints if c is not constraint])
    relaxed.calc = None
    return RelaxationResult(relaxed, converged, steps, maximum_force, tolerance)


def _relax_structure(
    atoms: Atoms,
    calculator: Any,
    *,
    fmax_eV_per_A: float,
    max_steps: int,
    relax_cell: bool,
    fix_symmetry: bool,
    symprec_A: float | None,
    exp_cell_factor: float | None = None,
) -> RelaxationResult:
    """Relax a copy of ``atoms`` with an ASE calculator (options: :meth:`tips.api.ThermoPredictor.relax`)."""

    relaxed, constraint, tolerance = _working_copy(atoms, fix_symmetry, symprec_A)
    relaxed.calc = calculator
    optimizer = FIRE(_cell_filter(relaxed, exp_cell_factor) if relax_cell else relaxed, logfile=None)
    converged = bool(optimizer.run(fmax=float(fmax_eV_per_A), steps=int(max_steps)))
    return _result(relaxed, constraint, tolerance, optimizer, converged)


# One evaluation per structure: energy (eV), forces [atoms, 3] (eV/A), Voigt stress [6] (eV/A^3, ASE sign).
Evaluation = tuple[float, np.ndarray, np.ndarray]


class _EvaluatedProperties(Calculator):
    """Returns the stored evaluation of the current geometry and raises for any other geometry."""

    implemented_properties: ClassVar[list[str]] = ["energy", "free_energy", "forces", "stress"]

    def store(self, atoms: Atoms, evaluation: Evaluation) -> None:
        energy, forces, stress = evaluation
        self.atoms = atoms.copy()
        self.results = {"energy": energy, "free_energy": energy, "forces": forces, "stress": stress}

    def calculate(self, atoms=None, properties=None, system_changes=None):
        raise RuntimeError("the geometry changed without a batched evaluation")


class _LockstepRelaxation:
    """The relaxation of :func:`_relax_structure`, advanced one external evaluation at a time."""

    def __init__(
        self,
        atoms: Atoms,
        *,
        fmax_eV_per_A: float,
        max_steps: int,
        relax_cell: bool,
        fix_symmetry: bool,
        symprec_A: float | None,
        exp_cell_factor: float | None = None,
    ) -> None:
        self.atoms, self.constraint, self.tolerance = _working_copy(atoms, fix_symmetry, symprec_A)
        self.calculator = _EvaluatedProperties()
        self.atoms.calc = self.calculator
        self.optimizer = FIRE(_cell_filter(self.atoms, exp_cell_factor) if relax_cell else self.atoms, logfile=None)
        # What Optimizer.run(fmax, steps) sets before it iterates.
        self.optimizer.fmax = float(fmax_eV_per_A)
        self.optimizer.max_steps = self.optimizer.nsteps + int(max_steps)
        self.converged = False

    def advance(self, evaluation: Evaluation) -> bool:
        """Take the evaluation of the current geometry and make one FIRE step. True when the relaxation has finished.

        One iteration of ASE's ``Dynamics.irun``."""

        self.calculator.store(self.atoms, evaluation)
        optimizer = self.optimizer
        self.converged = bool(optimizer.gradient_converged(optimizer.optimizable.get_gradient()))
        if self.converged or optimizer.nsteps >= optimizer.max_steps:
            return True
        optimizer.step()
        optimizer.nsteps += 1
        return False

    def result(self) -> RelaxationResult:
        return _result(self.atoms, self.constraint, self.tolerance, self.optimizer, self.converged)


def _evaluate_in_parts(
    evaluate: Callable[[list[Atoms]], list[Evaluation]], structures: list[Atoms]
) -> list[Evaluation]:
    """``evaluate(structures)``, halving the batch on a GPU out-of-memory error."""

    try:
        return evaluate(structures)
    except torch.OutOfMemoryError:
        if len(structures) == 1:
            raise
    # Outside the except clause, so that the tensors of the failed attempt are released first.
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    half = len(structures) // 2
    return _evaluate_in_parts(evaluate, structures[:half]) + _evaluate_in_parts(evaluate, structures[half:])


def _relax_structures(
    structures: Sequence[Atoms],
    evaluate: Callable[[list[Atoms]], list[Evaluation]],
    *,
    max_atoms: int,
    max_structures: int,
    **options: Any,
) -> list[RelaxationResult]:
    """Relax several structures together, with the ``options`` of :func:`_relax_structure`.

    Each structure has its own optimizer, cell filter and constraint. Every step makes one ``evaluate`` call on the
    active structures, at most ``max_atoms`` atoms and ``max_structures`` structures (a larger structure runs alone).
    A finished structure is replaced by the next one in input order. An error raised for one structure carries a note
    with its index.
    """

    jobs = []
    for index, atoms in enumerate(structures):
        try:
            jobs.append(_LockstepRelaxation(atoms, **options))
        except Exception as error:
            error.add_note(f"while setting up the relaxation of structure {index}")
            raise
    results: list[RelaxationResult | None] = [None] * len(jobs)
    queue = deque(range(len(jobs)))
    active: list[int] = []
    with warnings.catch_warnings():
        # scipy's matrix logarithm in the cell filter warns at nearly every step about errors of order 1e-13.
        warnings.filterwarnings("ignore", message="logm result may be inaccurate", category=RuntimeWarning)
        while queue or active:
            atoms_in = sum(len(jobs[index].atoms) for index in active)
            while queue and len(active) < max_structures and (
                not active or atoms_in + len(jobs[queue[0]].atoms) <= max_atoms
            ):
                atoms_in += len(jobs[queue[0]].atoms)
                active.append(queue.popleft())
            evaluations = _evaluate_in_parts(evaluate, [jobs[index].atoms for index in active])
            remaining = []
            for index, evaluation in zip(active, evaluations, strict=True):
                try:
                    if jobs[index].advance(evaluation):
                        results[index] = jobs[index].result()
                    else:
                        remaining.append(index)
                except Exception as error:
                    error.add_note(f"while relaxing structure {index}")
                    raise
            active = remaining
    return results
