"""Relax the starting structures of a Frenkel-Ladd campaign at fixed symmetry."""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from ase import Atoms
from ase.constraints import FixSymmetry
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS, LBFGS
from ase.stress import voigt_6_to_full_3x3_stress

GPA_PER_EV_A3 = 160.21766208

# BFGS diagonalizes a (3N+9)-square Hessian at every step, so L-BFGS is several times faster from this size.
LBFGS_MINIMUM_ATOMS = 65

# A relaxed structure, its diagnostics, and the label it was relaxed for.
_Relaxed = tuple[Atoms, dict[str, Any], str]


@dataclass(frozen=True)
class RelaxationSettings:
    """Convergence settings, as in :mod:`tips.labels.qha.relax`."""

    symmetry_symprec_A: float = 1.0e-4
    fixed_cell_fmax_eV_A: float = 2.0e-2
    fixed_cell_max_steps: int = 60
    projected_fmax_eV_A: float = 1.0e-3
    center_max_steps: int = 900
    reference_max_steps: int = 600
    maximum_step_A: float = 0.05
    minimum_chunks: int = 2
    maximum_chunks: int = 4
    maximum_residual_stress_GPa: float = 0.05
    maximum_target_volume_relative_error: float = 1.0e-4
    idempotence_energy_eV_per_atom: float = 1.0e-4
    idempotence_volume_fraction: float = 1.0e-4
    idempotence_maximum_displacement_A: float = 0.01
    idempotence_cell_shape_frobenius: float = 1.0e-3


class RelaxationConvergenceError(RuntimeError):
    """A relaxation did not converge or did not keep the symmetry."""

    def __init__(self, label: str, diagnostics: Mapping[str, Any]):
        super().__init__(f"symmetry-constrained relaxation did not converge for {label!r}")
        self.label = label
        self.diagnostics = dict(diagnostics)


@dataclass(frozen=True)
class _Target:
    """Volume (A3) or pressure (GPa) that one reference relaxes to."""

    label: str
    volume_A3: float | None = None
    pressure_GPa: float = 0.0


@dataclass(frozen=True)
class _Relaxer:
    """Calculator, settings, symmetry constraint, and optimizer shared by all references."""

    calculator: Any
    settings: RelaxationSettings
    constraint: FixSymmetry
    optimizer: type

    def optimize(self, system: Any, *, fmax: float, steps: int) -> dict[str, Any]:
        optimizer = self.optimizer(system, logfile=None, maxstep=self.settings.maximum_step_A)
        converged = bool(optimizer.run(fmax=fmax, steps=steps))
        return {"optimizer_converged": converged, "optimizer_steps": int(optimizer.get_number_of_steps())}

    def chunk(self, initial: Atoms, target: _Target) -> tuple[Atoms, dict[str, Any]]:
        """One relaxation: fixed cell and then variable cell, or fixed volume for a volume target."""

        settings = self.settings
        fixed_volume = target.volume_A3 is not None
        atoms = initial.copy()
        atoms.set_constraint([])
        if fixed_volume:
            _scale_to_volume(atoms, target.volume_A3)
        atoms.calc = self.calculator
        atoms.set_constraint(copy.deepcopy(self.constraint))
        fixed_cell_stage = None
        if not fixed_volume:
            fixed_cell_stage = self.optimize(
                atoms, fmax=settings.fixed_cell_fmax_eV_A, steps=settings.fixed_cell_max_steps
            )
            fixed_cell_stage.update(_force_norms(atoms))
        filtered = FrechetCellFilter(
            atoms,
            constant_volume=fixed_volume,
            scalar_pressure=target.pressure_GPa / GPA_PER_EV_A3,
        )
        optimization = self.optimize(
            filtered,
            fmax=settings.projected_fmax_eV_A,
            steps=settings.reference_max_steps if fixed_volume else settings.center_max_steps,
        )
        measurement = {**optimization, **_measurement(atoms, target)}
        if fixed_cell_stage is not None:
            measurement["fixed_cell_stage"] = fixed_cell_stage
        atoms.set_constraint([])
        result = atoms.copy()
        result.calc = None
        return result, measurement

    def relax(self, initial: Atoms, target: _Target) -> _Relaxed:
        """Repeat the relaxation until it converges and a further one no longer changes the structure."""

        settings = self.settings
        current = initial
        chunks: list[dict[str, Any]] = []
        idempotence: dict[str, float] | None = None
        converged = False
        while not converged and len(chunks) < settings.maximum_chunks:
            previous = current
            current, measurement = self.chunk(previous, target)
            chunks.append(measurement)
            if len(chunks) >= settings.minimum_chunks:
                idempotence = _idempotence(previous, chunks[-2], current, measurement)
                converged = _converged(measurement, settings) and _idempotent(idempotence, settings)
        diagnostics = {
            "converged": converged,
            "chunk_count": len(chunks),
            "chunks": chunks,
            "idempotence": idempotence,
        }
        if not converged:
            raise RelaxationConvergenceError(target.label, diagnostics)
        return current, diagnostics, target.label


def _scale_to_volume(atoms: Atoms, volume_A3: float) -> None:
    scale = (volume_A3 / atoms.get_volume()) ** (1.0 / 3.0)
    atoms.set_cell(atoms.cell.array * scale, scale_atoms=True)


def _maximum_norm(values: np.ndarray) -> float:
    if not np.all(np.isfinite(values)):
        raise ValueError("relaxation produced non-finite forces")
    return float(np.max(np.linalg.norm(values, axis=1), initial=0.0))


def _force_norms(atoms: Atoms) -> dict[str, float]:
    return {
        "projected_fmax_eV_A": _maximum_norm(atoms.get_forces(apply_constraint=True)),
        "raw_fmax_eV_A": _maximum_norm(atoms.get_forces(apply_constraint=False)),
    }


def _stress_metrics(stress_voigt: np.ndarray) -> tuple[float, float]:
    """Pressure and largest deviatoric stress component, in GPa."""

    if not np.all(np.isfinite(stress_voigt)):
        raise ValueError("relaxation produced non-finite stress")
    full = voigt_6_to_full_3x3_stress(stress_voigt)
    mean_normal = float(np.trace(full) / 3.0)
    deviatoric = full - np.eye(3) * mean_normal
    return (
        -mean_normal * GPA_PER_EV_A3,
        float(np.max(np.abs(deviatoric)) * GPA_PER_EV_A3),
    )


def _maximum_displacement(initial: Atoms, final: Atoms) -> float:
    fractional_delta = final.get_scaled_positions(wrap=False) - initial.get_scaled_positions(wrap=False)
    fractional_delta -= np.rint(fractional_delta)
    cartesian_delta = fractional_delta @ initial.cell.array
    return float(np.max(np.linalg.norm(cartesian_delta, axis=1), initial=0.0))


def _cell_shape_change(initial_cell: np.ndarray, final_cell: np.ndarray) -> float:
    """Frobenius norm of the volume-conserving part of the deformation, minus one."""

    deformation = np.asarray(final_cell) @ np.linalg.inv(np.asarray(initial_cell))
    determinant = float(np.linalg.det(deformation))
    if not math.isfinite(determinant) or determinant <= 0.0:
        return math.inf
    isochoric = deformation / determinant ** (1.0 / 3.0)
    return float(np.linalg.norm(isochoric - np.eye(3)))


def _measurement(atoms: Atoms, target: _Target) -> dict[str, Any]:
    """Forces, stresses, energy, and volume, with and without the symmetry projection."""

    volume = float(atoms.get_volume())
    measurement: dict[str, Any] = {
        **_force_norms(atoms),
        "energy_eV_per_atom": float(atoms.get_potential_energy() / len(atoms)),
        "volume_A3": volume,
    }
    for name in ("projected", "raw"):
        stress = atoms.get_stress(voigt=True, apply_constraint=name == "projected")
        hydrostatic, deviatoric = _stress_metrics(stress)
        measurement[f"{name}_hydrostatic_stress_GPa"] = hydrostatic
        measurement[f"{name}_maximum_deviatoric_stress_GPa"] = deviatoric
    if target.volume_A3 is not None:
        measurement["target_volume_A3"] = float(target.volume_A3)
        measurement["target_volume_relative_error"] = abs(volume - target.volume_A3) / float(target.volume_A3)
    if target.pressure_GPa:
        measurement["target_pressure_GPa"] = float(target.pressure_GPa)
    return measurement


def _idempotence(
    first: Atoms,
    first_measurement: Mapping[str, Any],
    second: Atoms,
    second_measurement: Mapping[str, Any],
) -> dict[str, float]:
    return {
        "energy_change_eV_per_atom": abs(
            second_measurement["energy_eV_per_atom"] - first_measurement["energy_eV_per_atom"]
        ),
        "volume_fraction_change": abs(second.get_volume() - first.get_volume()) / first.get_volume(),
        "maximum_displacement_A": _maximum_displacement(first, second),
        "cell_shape_change_frobenius": _cell_shape_change(first.cell.array, second.cell.array),
    }


def _idempotent(metrics: Mapping[str, float], settings: RelaxationSettings) -> bool:
    return bool(
        metrics["energy_change_eV_per_atom"] <= settings.idempotence_energy_eV_per_atom
        and metrics["volume_fraction_change"] <= settings.idempotence_volume_fraction
        and metrics["maximum_displacement_A"] <= settings.idempotence_maximum_displacement_A
        and metrics["cell_shape_change_frobenius"] <= settings.idempotence_cell_shape_frobenius
    )


def _converged(measurement: Mapping[str, Any], settings: RelaxationSettings) -> bool:
    if "target_volume_A3" in measurement:
        on_target = measurement["target_volume_relative_error"] <= settings.maximum_target_volume_relative_error
    else:
        excess_GPa = measurement["projected_hydrostatic_stress_GPa"] - measurement.get("target_pressure_GPa", 0.0)
        on_target = abs(excess_GPa) <= settings.maximum_residual_stress_GPa
    return bool(
        on_target
        and measurement["optimizer_converged"]
        and measurement["projected_fmax_eV_A"] <= settings.projected_fmax_eV_A
        and measurement["projected_maximum_deviatoric_stress_GPa"] <= settings.maximum_residual_stress_GPa
    )


def _labeled_strains(linear_strains: Mapping[str, float] | Iterable[float]) -> dict[str, float]:
    if not isinstance(linear_strains, Mapping):
        linear_strains = {f"strain_{index:03d}": strain for index, strain in enumerate(linear_strains)}
    strains = {str(label): float(strain) for label, strain in linear_strains.items()}
    for label, strain in strains.items():
        if label == "center" or not math.isfinite(strain) or strain <= -1.0:
            raise ValueError(f"invalid or reserved linear strain {label!r}: {strain}")
    return strains


def _labeled_pressures(pressures_GPa: Mapping[str, float], strains: Mapping[str, float]) -> dict[str, float]:
    pressures = {str(label): float(pressure) for label, pressure in pressures_GPa.items()}
    for label, pressure in pressures.items():
        if label == "center" or label in strains or not math.isfinite(pressure) or pressure <= 0.0:
            raise ValueError(f"invalid or reserved reference pressure {label!r}: {pressure}")
    return pressures


def relax_frenkel_ladd_references(
    atoms: Atoms,
    calculator: Any,
    linear_strains: Mapping[str, float] | Iterable[float],
    *,
    pressures_GPa: Mapping[str, float] | None = None,
    settings: RelaxationSettings | None = None,
) -> tuple[dict[str, Atoms], dict[str, Any]]:
    """Relax a crystal at zero pressure, at fixed volumes, and at positive pressures.

    The structures are keyed ``center``, by the labels of ``linear_strains`` (relative to the
    center, ``strain_NNN`` for a plain sequence), and by the labels of ``pressures_GPa``. Equal
    strains or pressures are relaxed once, and zero strain is the center.

    Cells of at least ``LBFGS_MINIMUM_ATOMS`` atoms use L-BFGS, and repeat everything with BFGS if
    L-BFGS does not converge.
    """

    settings = settings or RelaxationSettings()
    strains = _labeled_strains(linear_strains)
    pressures = _labeled_pressures(pressures_GPa or {}, strains)

    def relax(optimizer: type) -> tuple[dict[str, Atoms], dict[str, Any]]:
        return _relax_references(atoms, calculator, strains, pressures, settings, optimizer)

    if len(atoms) < LBFGS_MINIMUM_ATOMS:
        structures, diagnostics = relax(BFGS)
        return structures, {**diagnostics, "optimizer": "BFGS"}
    try:
        structures, diagnostics = relax(LBFGS)
        return structures, {**diagnostics, "optimizer": "LBFGS"}
    except RelaxationConvergenceError as error:
        failed_label = error.label
    structures, diagnostics = relax(BFGS)
    return structures, {**diagnostics, "optimizer": "BFGS", "lbfgs_did_not_converge": failed_label}


def _relax_strains(relaxer: _Relaxer, center: _Relaxed, strains: Mapping[str, float]) -> dict[float, _Relaxed]:
    """Relax each distinct strain from its neighbor nearer to the center."""

    center_volume = float(center[0].get_volume())
    labels = {strain: label for label, strain in reversed(strains.items()) if strain != 0.0}
    relaxed = {0.0: center}
    compressed = sorted((strain for strain in labels if strain < 0.0), reverse=True)
    expanded = sorted(strain for strain in labels if strain > 0.0)
    for arm in (compressed, expanded):
        current = center[0]
        for strain in arm:
            target = _Target(labels[strain], volume_A3=center_volume * (1.0 + strain) ** 3)
            scaled = current.copy()
            _scale_to_volume(scaled, target.volume_A3)
            relaxed[strain] = relaxer.relax(scaled, target)
            current = relaxed[strain][0]
    return relaxed


def _relax_pressures(relaxer: _Relaxer, center: _Relaxed, pressures: Mapping[str, float]) -> dict[float, _Relaxed]:
    """Relax each distinct pressure in ascending order, starting from the center."""

    labels = {pressure: label for label, pressure in reversed(pressures.items())}
    relaxed: dict[float, _Relaxed] = {}
    current = center[0]
    for pressure in sorted(labels):
        relaxed[pressure] = relaxer.relax(current, _Target(labels[pressure], pressure_GPa=pressure))
        current = relaxed[pressure][0]
    return relaxed


def _relax_references(
    atoms: Atoms,
    calculator: Any,
    strains: Mapping[str, float],
    pressures: Mapping[str, float],
    settings: RelaxationSettings,
    optimizer: type,
) -> tuple[dict[str, Atoms], dict[str, Any]]:
    seed = atoms.copy()
    seed.set_constraint([])
    relaxer = _Relaxer(calculator, settings, FixSymmetry(seed, symprec=settings.symmetry_symprec_A), optimizer)
    center = relaxer.relax(seed, _Target("center"))
    center_atoms, center_diagnostics, _ = center
    center_volume = float(center_atoms.get_volume())
    structures = {"center": center_atoms.copy()}

    by_strain = _relax_strains(relaxer, center, strains)
    references = {}
    for label, strain in strains.items():
        reference, diagnostics, source = by_strain[strain]
        structures[label] = reference.copy()
        references[label] = {
            "linear_strain": strain,
            "target_volume_A3": center_volume * (1.0 + strain) ** 3,
            "reused_from": source if source != label else None,
            **diagnostics,
        }
    by_pressure = _relax_pressures(relaxer, center, pressures)
    pressure_references = {}
    for label, pressure in pressures.items():
        reference, diagnostics, source = by_pressure[pressure]
        structures[label] = reference.copy()
        pressure_references[label] = {
            "target_pressure_GPa": pressure,
            "reused_from": source if source != label else None,
            **diagnostics,
        }
    record = {
        "settings": asdict(settings),
        "input_to_relaxed_center": {
            "maximum_nonaffine_displacement_A": _maximum_displacement(atoms, center_atoms),
            "volume_fraction_change": center_atoms.get_volume() / atoms.get_volume() - 1.0,
            "cell_shape_change_frobenius": _cell_shape_change(atoms.cell.array, center_atoms.cell.array),
        },
        "center": center_diagnostics,
        "references": references,
    }
    if pressure_references:
        record["pressure_references"] = pressure_references
    return structures, record


__all__ = [
    "RelaxationConvergenceError",
    "RelaxationSettings",
    "relax_frenkel_ladd_references",
]
