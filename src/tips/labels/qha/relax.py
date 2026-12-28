"""Relaxations under the symmetry of the input: the center at zero pressure and the strain nodes at fixed volume.

Both use ASE's BFGS with one ``FixSymmetry`` constraint per material. The center first relaxes the positions in the
fixed cell and then positions and cell. A strain node is scaled to its volume and relaxes positions and cell shape.
A relaxation is repeated from its own result until two consecutive results agree and the last one passes its bounds
on forces and stress. The settings are in :mod:`tips.labels.qha.protocol`.
"""

from __future__ import annotations

import copy
import re
import warnings
from collections import OrderedDict
from typing import Any

import numpy as np
from ase import Atoms
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS
from ase.stress import voigt_6_to_full_3x3_stress
from scipy.linalg import expm, logm

GPA_PER_EV_A3 = 160.21766208
_LOGM_ACCURACY_WARNING = re.compile(r"^logm result may be inaccurate, approximate err\s*=\s*")


class CheckedLogm:
    """``scipy.linalg.logm`` with a cache and the check ``||expm(logm(A)) - A||_1 / ||A||_1 <= residual_ceiling``.

    The check replaces SciPy's accuracy warning, which is suppressed.
    """

    def __init__(self, residual_ceiling: float = 1e-10, max_cache_entries: int = 64) -> None:
        self.residual_ceiling = float(residual_ceiling)
        self.max_cache_entries = int(max_cache_entries)
        self._cache: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self.max_reconstruction_residual = 0.0

    def __call__(self, value: np.ndarray) -> np.ndarray:
        array = np.ascontiguousarray(np.asarray(value))
        if array.ndim != 2 or array.shape[0] != array.shape[1] or not np.all(np.isfinite(array)):
            raise FloatingPointError("logm_input_is_not_a_finite_square_matrix")
        key = (array.shape, array.dtype.str, array.tobytes(order="C"))
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached.copy()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = np.asarray(logm(array))
        for warning in caught:
            if not (warning.category is RuntimeWarning and _LOGM_ACCURACY_WARNING.match(str(warning.message))):
                warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)
        if result.shape != array.shape or not np.all(np.isfinite(result)):
            raise FloatingPointError("logm_result_is_nonfinite_or_wrong_shape")
        reconstructed = np.asarray(expm(result))
        denominator = max(float(np.linalg.norm(array, ord=1)), float(np.finfo(float).tiny))
        residual = float(np.linalg.norm(reconstructed - array, ord=1) / denominator)
        if not np.isfinite(residual):
            raise FloatingPointError("logm_reconstruction_residual_is_nonfinite")
        self.max_reconstruction_residual = max(self.max_reconstruction_residual, residual)
        if residual > self.residual_ceiling:
            raise FloatingPointError(
                f"logm_reconstruction_residual_exceeds_ceiling: {residual:.17g} > {self.residual_ceiling:.17g}"
            )
        self._cache[key] = result.copy()
        self._cache.move_to_end(key)
        if len(self._cache) > self.max_cache_entries:
            self._cache.popitem(last=False)
        return result.copy()


class CheckedFrechetCellFilter(FrechetCellFilter):
    """ASE's ``FrechetCellFilter`` with :class:`CheckedLogm` as its matrix logarithm."""

    def __init__(self, atoms, *, constant_volume: bool = False, residual_ceiling: float = 1e-10,
                 max_cache_entries: int = 64) -> None:
        super().__init__(atoms, constant_volume=constant_volume)
        self.logm = CheckedLogm(residual_ceiling, max_cache_entries)


def tag_bulk(atoms: Atoms) -> Atoms:
    """Set the charge and spin of 0 that the OMat task of UMA reads."""

    atoms.info["charge"] = 0
    atoms.info["spin"] = 0
    return atoms


def maximum_displacement(initial: Atoms, final: Atoms) -> float:
    delta = final.get_scaled_positions(wrap=False) - initial.get_scaled_positions(wrap=False)
    delta -= np.rint(delta)
    return float(np.max(np.linalg.norm(delta @ initial.cell.array, axis=1)))


def cell_shape_change(initial_cell: np.ndarray, final_cell: np.ndarray) -> float:
    deformation = final_cell @ np.linalg.inv(initial_cell)
    determinant = float(np.linalg.det(deformation))
    if determinant <= 0:
        return float("inf")
    return float(np.linalg.norm(deformation / determinant ** (1.0 / 3.0) - np.eye(3)))


def _stress_metrics(stress_voigt: np.ndarray) -> tuple[float | None, float | None]:
    """Static pressure (-trace/3, positive under compression) and largest deviatoric component, in GPa."""

    if not np.all(np.isfinite(stress_voigt)):
        return None, None
    full = voigt_6_to_full_3x3_stress(np.asarray(stress_voigt, dtype=float))
    mean_normal = float(np.trace(full) / 3.0)
    deviatoric = full - np.eye(3) * mean_normal
    return -mean_normal * GPA_PER_EV_A3, float(np.max(np.abs(deviatoric)) * GPA_PER_EV_A3)


def _maximum_norm(values: np.ndarray) -> float | None:
    values = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(values)):
        return None
    return float(np.max(np.linalg.norm(values, axis=1)))


def _measure(atoms: Atoms, target_volume: float, *, converged: bool, steps: int) -> dict[str, Any]:
    """Energy, volume, forces and stresses, with (projected) and without (raw) the symmetry constraint."""

    projected_forces = atoms.get_forces(apply_constraint=True)
    raw_forces = atoms.get_forces(apply_constraint=False)
    projected_stress = atoms.get_stress(voigt=True, apply_constraint=True)
    raw_stress = atoms.get_stress(voigt=True, apply_constraint=False)
    projected_pressure, projected_deviatoric = _stress_metrics(projected_stress)
    raw_pressure, raw_deviatoric = _stress_metrics(raw_stress)
    energy = float(atoms.get_potential_energy() / len(atoms))
    volume = float(atoms.get_volume())
    if not (np.all(np.isfinite(projected_forces)) and np.all(np.isfinite([energy, volume, target_volume]))):
        raise RuntimeError("relaxation_nonfinite_measurement")
    reaction = np.asarray(raw_forces) - np.asarray(projected_forces)
    raw_fmax = _maximum_norm(raw_forces)
    reaction_max = _maximum_norm(reaction)
    reaction_rms = (
        float(np.sqrt(np.mean(np.sum(reaction**2, axis=1)))) if np.all(np.isfinite(reaction)) else None
    )
    return {
        "optimizer_converged": bool(converged),
        "optimizer_steps": int(steps),
        "projected_fmax_ev_per_A": float(np.max(np.linalg.norm(projected_forces, axis=1))),
        "raw_fmax_ev_per_A": raw_fmax,
        "constraint_reaction_max_ev_per_A": reaction_max,
        "constraint_reaction_rms_ev_per_A": reaction_rms,
        "energy_ev_per_atom": energy,
        "projected_hydrostatic_stress_gpa": projected_pressure,
        "projected_maximum_deviatoric_stress_gpa": projected_deviatoric,
        "raw_hydrostatic_stress_gpa": raw_pressure,
        "raw_maximum_deviatoric_stress_gpa": raw_deviatoric,
        "target_volume_A3": float(target_volume),
        "actual_volume_A3": volume,
        "cell_determinant_A9": float(np.linalg.det(atoms.cell.array)),
        "target_volume_relative_error": float(abs(volume - target_volume) / target_volume),
    }


_FINITE_FIELDS = (
    "projected_fmax_ev_per_A",
    "raw_fmax_ev_per_A",
    "constraint_reaction_max_ev_per_A",
    "constraint_reaction_rms_ev_per_A",
    "energy_ev_per_atom",
    "projected_hydrostatic_stress_gpa",
    "projected_maximum_deviatoric_stress_gpa",
    "raw_hydrostatic_stress_gpa",
    "raw_maximum_deviatoric_stress_gpa",
    "actual_volume_A3",
    "cell_determinant_A9",
)


def _physical(measurement: dict) -> bool:
    finite = all(measurement[key] is not None and np.isfinite(measurement[key]) for key in _FINITE_FIELDS)
    return bool(finite and measurement["actual_volume_A3"] > 0.0 and measurement["cell_determinant_A9"] > 0.0)


def _measurement_valid(measurement: dict, settings: dict, *, fixed_volume: bool) -> bool:
    if not measurement["optimizer_converged"] or not _physical(measurement):
        return False
    if fixed_volume:
        deviation, bound = measurement["target_volume_relative_error"], settings["maximum_target_volume_relative_error"]
    else:
        deviation = abs(measurement["projected_hydrostatic_stress_gpa"])
        bound = settings["maximum_projected_hydrostatic_stress_gpa"]
    return bool(
        measurement["projected_fmax_ev_per_A"] <= float(settings["projected_fmax_ev_per_A"])
        and measurement["projected_maximum_deviatoric_stress_gpa"]
        <= float(settings["maximum_projected_deviatoric_stress_gpa"])
        and deviation <= float(bound)
    )


def _idempotence(first_atoms: Atoms, first: dict, second_atoms: Atoms, second: dict) -> dict[str, float]:
    return {
        "energy_change_ev_per_atom": abs(float(second["energy_ev_per_atom"]) - float(first["energy_ev_per_atom"])),
        "volume_fraction_change": abs(second_atoms.get_volume() - first_atoms.get_volume()) / first_atoms.get_volume(),
        "maximum_atomic_displacement_A": maximum_displacement(first_atoms, second_atoms),
        "cell_shape_change_frobenius": cell_shape_change(first_atoms.cell.array, second_atoms.cell.array),
    }


def _idempotence_valid(metrics: dict, bounds: dict) -> bool:
    return bool(
        metrics["energy_change_ev_per_atom"] <= float(bounds["maximum_energy_change_ev_per_atom"])
        and metrics["volume_fraction_change"] <= float(bounds["maximum_volume_fraction_change"])
        and metrics["maximum_atomic_displacement_A"] <= float(bounds["maximum_atomic_displacement_A"])
        and metrics["cell_shape_change_frobenius"] <= float(bounds["maximum_cell_shape_change_frobenius"])
    )


def pair_valid(pair: dict, settings: dict, *, fixed_volume: bool) -> bool:
    """Whether the last two results agree and the last one passes its bounds on convergence, forces and stress."""

    return bool(
        _physical(pair["first_relaxation"])
        and _measurement_valid(pair["second_relaxation"], settings, fixed_volume=fixed_volume)
        and _idempotence_valid(pair["idempotence"], settings["idempotence"])
    )


def _relax(atoms: Atoms, target_volume: float | None, settings: dict, logm_settings: dict) -> dict:
    """Relax positions and cell (the cell shape for a ``target_volume``) in place and return the measurement."""

    cell_filter = CheckedFrechetCellFilter(
        atoms, constant_volume=target_volume is not None, residual_ceiling=float(logm_settings["residual_ceiling"]),
        max_cache_entries=int(logm_settings["max_cache_entries"]),
    )
    optimizer = BFGS(cell_filter, logfile=None, maxstep=float(settings["maximum_step_A"]))
    converged = optimizer.run(fmax=float(settings["projected_fmax_ev_per_A"]), steps=int(settings["maximum_steps"]))
    measurement = _measure(atoms, float(atoms.get_volume()) if target_volume is None else target_volume,
                           converged=converged, steps=int(optimizer.get_number_of_steps()))
    atoms.set_constraint([])
    return measurement


def _constrained_copy(initial: Atoms, calc, pinned, target_volume: float | None = None) -> Atoms:
    atoms = initial.copy()
    atoms.set_constraint([])
    if target_volume is not None:
        scale = (target_volume / atoms.get_volume()) ** (1.0 / 3.0)
        atoms.set_cell(atoms.cell.array * scale, scale_atoms=True)
    tag_bulk(atoms)
    atoms.calc = calc
    atoms.set_constraint(copy.deepcopy(pinned))
    return atoms


def relax_center(initial: Atoms, calc, settings: dict, logm_settings: dict, pinned) -> tuple[Atoms, dict]:
    """Relax at zero pressure: the positions in the fixed cell, then positions and cell."""

    atoms = _constrained_copy(initial, calc, pinned)
    fixed = BFGS(atoms, logfile=None, maxstep=float(settings["maximum_step_A"]))
    fixed.run(fmax=float(settings["fixed_cell_projected_fmax_ev_per_A"]),
              steps=int(settings["fixed_cell_maximum_steps"]))
    if not np.all(np.isfinite(atoms.get_forces(apply_constraint=True))):
        raise RuntimeError("relaxation_nonfinite_fixed_cell_projected_force")
    return atoms, _relax(atoms, None, settings, logm_settings)


def relax_fixed_volume(initial: Atoms, calc, target_volume: float, settings: dict, logm_settings: dict,
                       pinned) -> tuple[Atoms, dict]:
    """Scale the cell isotropically to ``target_volume`` [A^3], then relax positions and cell shape."""

    atoms = _constrained_copy(initial, calc, pinned, target_volume)
    return atoms, _relax(atoms, target_volume, settings, logm_settings)


def relax_pair(initial: Atoms, calc, target_volume: float | None, settings: dict, logm_settings: dict,
               pinned) -> tuple[Atoms, dict]:
    """Repeat a relaxation from its own result until the last two agree (at most ``maximum_chunks`` times).

    ``target_volume`` None relaxes the center at zero pressure. Returns the last structure and the record of the last
    two relaxations.
    """

    fixed_volume = target_volume is not None
    history: list[tuple[Atoms, dict]] = []
    atoms = initial
    for _chunk in range(int(settings["maximum_chunks"])):
        if fixed_volume:
            atoms, measurement = relax_fixed_volume(atoms, calc, target_volume, settings, logm_settings, pinned)
        else:
            atoms, measurement = relax_center(atoms, calc, settings, logm_settings, pinned)
        history.append((atoms, measurement))
        if len(history) >= 2 and pair_valid(_pair(history), settings, fixed_volume=fixed_volume):
            break
    if len(history) < 2:
        raise RuntimeError("relaxation_pair_requires_two_chunks")
    return atoms, _pair(history)


def _pair(history: list[tuple[Atoms, dict]]) -> dict[str, Any]:
    first_atoms, first = history[-2]
    second_atoms, second = history[-1]
    return {
        "first_relaxation": first,
        "second_relaxation": second,
        "idempotence": _idempotence(first_atoms, first, second_atoms, second),
        "chunk_count": len(history),
    }


def tightened(settings: dict, policy: dict) -> dict:
    """The tighter fixed-volume settings of the reverse checks."""

    result = copy.deepcopy(settings)
    force_factor = float(policy["force_tolerance_factor"])
    idempotence_factor = float(policy["idempotence_tolerance_factor"])
    result["projected_fmax_ev_per_A"] = float(settings["projected_fmax_ev_per_A"]) * force_factor
    result["maximum_step_A"] = float(settings["maximum_step_A"]) * float(policy["optimizer_step_factor"])
    result["maximum_steps"] = int(np.ceil(int(settings["maximum_steps"]) * float(policy["maximum_steps_factor"])))
    result["maximum_chunks"] = int(settings["maximum_chunks"]) + int(policy["additional_chunks"])
    result["idempotence"] = {key: float(value) * idempotence_factor for key, value in settings["idempotence"].items()}
    return result
