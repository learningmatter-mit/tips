"""Group the atoms of a crystal by symmetry orbit. Each group shares one Einstein spring."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

SPRING_GROUP_ARRAY = "fl_spring_group"
DEFAULT_SYMMETRY_TOLERANCE_A = 1.0e-3
SYMMETRY_TOLERANCES_A = (1.0e-4, DEFAULT_SYMMETRY_TOLERANCE_A, 1.0e-2)
SYMMETRY_SELECTION_RULE = "select-1e-3-if-all-space-group-numbers-agree-else-1e-4"


class SpringGroupingError(ValueError):
    """Symmetry or supplied spring groups are unusable."""


def spglib_version() -> str:
    import spglib

    return str(spglib.__version__)


def _group_records(atoms: Any, labels: np.ndarray) -> list[dict[str, Any]]:
    numbers = np.asarray(atoms.numbers, dtype=np.int64)
    symbols = atoms.get_chemical_symbols()
    records: list[dict[str, Any]] = []
    for group_id in np.unique(labels).tolist():
        members = np.flatnonzero(labels == group_id).tolist()
        if np.any(numbers[members] != numbers[members[0]]):
            raise SpringGroupingError(f"{SPRING_GROUP_ARRAY} {group_id} contains multiple chemical elements")
        records.append(
            {
                SPRING_GROUP_ARRAY: group_id,
                "representative_base_cell_index": members[0],
                "base_cell_indices": members,
                "atomic_number": int(numbers[members[0]]),
                "chemical_symbol": symbols[members[0]],
            }
        )
    return records


def _supplied_labels(atoms: Any) -> np.ndarray:
    raw = np.asarray(atoms.arrays[SPRING_GROUP_ARRAY])
    if raw.ndim != 1 or raw.size == 0 or not np.issubdtype(raw.dtype, np.integer) or raw.min() < 1:
        raise SpringGroupingError(f"{SPRING_GROUP_ARRAY} must contain one positive integer label per atom")
    return np.asarray(raw, dtype=np.int64)


def symmetry_spring_groups(
    atoms: Any,
    symmetry_tolerance_A: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Orbit label of each atom, numbered from 1 by first atom, and the symmetry record.

    Without a tolerance, 1e-3 A is used if the space group is the same at all of
    ``SYMMETRY_TOLERANCES_A``, else 1e-4 A.
    """

    import spglib

    if symmetry_tolerance_A is None:
        tolerances = SYMMETRY_TOLERANCES_A
    else:
        tolerances = (float(symmetry_tolerance_A),)
        if not math.isfinite(tolerances[0]) or tolerances[0] <= 0.0:
            raise SpringGroupingError("symmetry_tolerance_A must be finite and positive")
    cell = (
        np.asarray(atoms.cell.array, dtype=np.float64),
        np.asarray(atoms.get_scaled_positions(wrap=True), dtype=np.float64),
        np.asarray(atoms.numbers, dtype=np.int64),
    )
    datasets = []
    for tolerance in tolerances:
        dataset = spglib.get_symmetry_dataset(cell, symprec=tolerance, angle_tolerance=-1.0)
        if dataset is None:
            raise SpringGroupingError(f"spglib could not determine symmetry at tolerance {tolerance:.8g} A")
        datasets.append(dataset)
    space_group_numbers = [int(dataset.number) for dataset in datasets]
    if symmetry_tolerance_A is None:
        selected = 1 if len(set(space_group_numbers)) == 1 else 0
        selection_rule = SYMMETRY_SELECTION_RULE
    else:
        selected = 0
        selection_rule = "explicit-fixed-tolerance"
    symmetry = datasets[selected]
    _, first, inverse = np.unique(symmetry.crystallographic_orbits, return_index=True, return_inverse=True)
    labels = (np.argsort(np.argsort(first)) + 1)[inverse]
    mapping_to_primitive = np.asarray(symmetry.mapping_to_primitive, dtype=np.int64)
    primitive_atom_count = int(np.unique(mapping_to_primitive).size)
    if len(atoms) % primitive_atom_count != 0:
        raise SpringGroupingError("base-cell atom count is incompatible with its primitive mapping")
    metadata = {
        "origin": "generated",
        "method": "spglib-crystallographic-orbits",
        "spglib_version": str(spglib.__version__),
        "symmetry_selection": {
            "evaluated_tolerances_A": list(tolerances),
            "space_group_numbers": space_group_numbers,
            "rule": selection_rule,
            "selected_tolerance_A": tolerances[selected],
        },
        "angle_tolerance_degrees": -1.0,
        "space_group_number": int(symmetry.number),
        "international_symbol": str(symmetry.international),
        "hall_number": int(symmetry.hall_number),
        "hall_symbol": str(symmetry.hall),
        "choice": str(symmetry.choice),
        "base_cell_atom_count": len(atoms),
        "primitive_atom_count": primitive_atom_count,
        "translation_multiplicity": len(atoms) // primitive_atom_count,
        "base_cell_atomic_numbers": np.asarray(atoms.numbers, dtype=np.int64).tolist(),
        "base_cell_mapping_to_primitive": mapping_to_primitive.tolist(),
        "base_cell_atom_spring_group_ids": labels.tolist(),
        "spring_groups": _group_records(atoms, labels),
    }
    return labels, metadata


def resolve_spring_groups(
    atoms: Any,
    symmetry_tolerance_A: float | None = None,
    *,
    infer_translation_multiplicity: bool = True,
) -> dict[str, Any]:
    """Record of the spring groups that ``atoms`` carries, or of orbit groups added to it."""

    if SPRING_GROUP_ARRAY not in atoms.arrays:
        generated_labels, symmetry = symmetry_spring_groups(atoms, symmetry_tolerance_A)
        atoms.new_array(SPRING_GROUP_ARRAY, generated_labels)
        return symmetry

    labels = _supplied_labels(atoms)
    metadata = {
        "origin": "provided",
        "method": "structure-array",
        "array_name": SPRING_GROUP_ARRAY,
        "base_cell_atom_count": len(atoms),
        "base_cell_atomic_numbers": np.asarray(atoms.numbers, dtype=np.int64).tolist(),
        "base_cell_atom_spring_group_ids": labels.tolist(),
        "spring_groups": _group_records(atoms, labels),
    }
    if infer_translation_multiplicity:
        _, symmetry = symmetry_spring_groups(atoms, symmetry_tolerance_A)
        metadata.update(
            primitive_atom_count=symmetry["primitive_atom_count"],
            translation_multiplicity=symmetry["translation_multiplicity"],
            symmetry_reference=symmetry,
        )
    return metadata


__all__ = [
    "DEFAULT_SYMMETRY_TOLERANCE_A",
    "SPRING_GROUP_ARRAY",
    "SYMMETRY_SELECTION_RULE",
    "SYMMETRY_TOLERANCES_A",
    "SpringGroupingError",
    "resolve_spring_groups",
    "spglib_version",
    "symmetry_spring_groups",
]
