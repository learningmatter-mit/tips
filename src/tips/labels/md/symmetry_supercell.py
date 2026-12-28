"""Supercells whose axes follow the crystal axes, as the LAMMPS barostats need.

The integer supercell matrices of the QHA dataset can mix crystal axes. ``fix nph`` couples cell
components, so the crystal systems between cubic and triclinic keep their symmetry only in a cell
aligned with the axes. These functions take spglib's conventional cell, repeat it along its axes
until every face height reaches a target, and label the spring groups again.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .spring_groups import SPRING_GROUP_ARRAY, SpringGroupingError, symmetry_spring_groups

DEFAULT_MINIMUM_SUPERCELL_LENGTH_A = 22.0
_LENGTH_TOLERANCE_A = 1.0e-8
_LAST_SPACE_GROUP = {
    2: "triclinic",
    15: "monoclinic",
    74: "orthorhombic",
    142: "tetragonal",
    167: "trigonal",
    194: "hexagonal",
    230: "cubic",
}


class SymmetrySupercellError(ValueError):
    """A symmetry-aligned structure cannot be constructed."""


def crystal_system_from_space_group(space_group_number: int) -> str:
    """Crystal system of an International space group number."""

    if isinstance(space_group_number, (int, np.integer)) and not isinstance(space_group_number, bool):
        for last, crystal_system in _LAST_SPACE_GROUP.items():
            if 1 <= space_group_number <= last:
                return crystal_system
    raise SymmetrySupercellError("space_group_number must be an integer from 1 through 230")


def requires_symmetry_aligned_supercell(crystal_system: str) -> bool:
    """Whether the barostat coupling of a crystal system needs aligned cell vectors."""

    if crystal_system not in _LAST_SPACE_GROUP.values():
        raise SymmetrySupercellError(f"unknown crystal system: {crystal_system!r}")
    return crystal_system not in {"cubic", "triclinic"}


def face_heights(cell_A: Any) -> np.ndarray:
    """Distances between opposite faces of a cell with lattice vectors in rows."""

    cell = np.asarray(cell_A, dtype=np.float64)
    if cell.shape != (3, 3) or not np.isfinite(cell).all():
        raise SymmetrySupercellError("cell must be a finite 3 by 3 matrix")
    if abs(float(np.linalg.det(cell))) <= 1.0e-12:
        raise SymmetrySupercellError("cell must be nonsingular")
    return 1.0 / np.linalg.norm(np.linalg.inv(cell).T, axis=1)


def shortest_lattice_translation(cell_A: Any) -> float:
    """Length of the shortest nonzero lattice vector of a cell."""

    from ase.geometry import minkowski_reduce

    cell = np.asarray(cell_A, dtype=np.float64)
    face_heights(cell)
    reduced, _ = minkowski_reduce(cell)
    return float(np.linalg.norm(np.asarray(reduced, dtype=np.float64)[0]))


def _meets_length(cell: np.ndarray, target_A: float) -> bool:
    return (
        float(np.min(face_heights(cell))) + _LENGTH_TOLERANCE_A >= target_A
        and shortest_lattice_translation(cell) + _LENGTH_TOLERANCE_A >= target_A
    )


def _minimum_length(value: Any) -> float:
    length = float(value)
    if not math.isfinite(length) or length <= 0.0:
        raise SymmetrySupercellError("minimum_length_A must be positive and finite")
    return length


def diagonal_face_height_matrix(
    cells_A: Any,
    minimum_length_A: float = DEFAULT_MINIMUM_SUPERCELL_LENGTH_A,
) -> np.ndarray:
    """Diagonal repeat matrix that brings all cells to a face height, as the QHA label engine chooses it.

    Each axis repeats by its smallest face height over the cells. If a repeated cell still has a
    shorter oblique lattice vector, all axes repeat by the shortest lattice vector instead.
    """

    cells = np.asarray(cells_A, dtype=np.float64)
    cells = cells[None] if cells.shape == (3, 3) else cells
    target = _minimum_length(minimum_length_A)
    limiting_heights = np.min([face_heights(cell) for cell in cells], axis=0)
    repeats = np.maximum(1, np.ceil(target / limiting_heights - 1.0e-12).astype(np.int64))
    matrix = np.diag(repeats)
    if all(_meets_length(cell, target) for cell in np.einsum("ij,njk->nik", matrix, cells)):
        return matrix
    minimum_translation = min(shortest_lattice_translation(cell) for cell in cells)
    multiplier = max(1, math.ceil(target / minimum_translation - 1.0e-12))
    return multiplier * np.eye(3, dtype=np.int64)


def _symmetry_coupled_repeats(matrix: np.ndarray, crystal_system: str) -> np.ndarray:
    """Raise the repeats of symmetry-equivalent axes to the largest one."""

    repeats = np.diag(np.asarray(matrix, dtype=np.int64)).copy()
    if crystal_system == "cubic":
        repeats[:] = int(repeats.max())
    elif crystal_system in {"tetragonal", "trigonal", "hexagonal"}:
        repeats[:2] = int(repeats[:2].max())
    return np.diag(repeats)


def _validated_repeat_matrix(matrix: Any, crystal_system: str) -> np.ndarray:
    raw = np.asarray(matrix)
    if raw.shape != (3, 3) or not np.issubdtype(raw.dtype, np.integer):
        raise SymmetrySupercellError("repeat_matrix must be a 3 by 3 integer matrix")
    repeats = np.asarray(raw, dtype=np.int64)
    if np.any(np.diag(repeats) <= 0) or not np.array_equal(repeats, _symmetry_coupled_repeats(repeats, crystal_system)):
        raise SymmetrySupercellError(
            f"repeat_matrix must be diagonal, positive, and equal on coupled {crystal_system} axes"
        )
    return repeats


def _lammps_aligned_cell(atoms: Any, crystal_system: str) -> Any:
    """Strain a conventional cell to the exact LAMMPS box of its crystal system, at equal volume."""

    from ase.calculators.lammps.coordinatetransform import Prism

    aligned = atoms.copy()
    cell = np.asarray(Prism(atoms.cell.array, reduce_cell=False).cell, dtype=np.float64)
    lx, ly, lz = np.diag(cell)
    if crystal_system == "cubic":
        length = abs(float(np.linalg.det(cell))) ** (1.0 / 3.0)
        cell = np.diag((length, length, length))
    elif crystal_system == "tetragonal":
        basal = math.sqrt(lx * ly)
        cell = np.diag((basal, basal, lz))
    elif crystal_system in {"trigonal", "hexagonal"}:
        basal = math.sqrt(2.0 * lx * ly / math.sqrt(3.0))
        cell = np.asarray(
            (
                (basal, 0.0, 0.0),
                (-0.5 * basal, 0.5 * math.sqrt(3.0) * basal, 0.0),
                (0.0, 0.0, lz),
            )
        )
    elif crystal_system == "orthorhombic":
        cell = np.diag((lx, ly, lz))
    elif crystal_system == "monoclinic":
        cell[1, 0] = 0.0
        cell[2, 1] = 0.0
    aligned.set_cell(cell, scale_atoms=True)
    return aligned


def _orbit_signature(metadata: Mapping[str, Any]) -> list[tuple[int, int]]:
    """Sorted atomic number and size per primitive cell of every orbit."""

    translations = int(metadata["translation_multiplicity"])
    signature = []
    for group in metadata["spring_groups"]:
        count = len(group["base_cell_indices"])
        if count % translations:
            raise SymmetrySupercellError("spring orbit is incompatible with primitive translations")
        signature.append((int(group["atomic_number"]), count // translations))
    return sorted(signature)


def conventional_symmetry_cell(
    atoms: Any,
    symmetry_tolerance_A: float | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Conventional cell of a crystal in the LAMMPS orientation, with its spring groups and a record."""

    import spglib
    from ase import Atoms

    if len(atoms) == 0 or not np.asarray(atoms.pbc, dtype=bool).all():
        raise SymmetrySupercellError("a nonempty three-dimensional periodic structure is required")
    try:
        _, source_symmetry = symmetry_spring_groups(atoms, symmetry_tolerance_A)
    except SpringGroupingError as error:
        raise SymmetrySupercellError(str(error)) from error
    selected_tolerance = float(source_symmetry["symmetry_selection"]["selected_tolerance_A"])
    spglib_cell = (
        np.asarray(atoms.cell.array, dtype=np.float64),
        np.asarray(atoms.get_scaled_positions(wrap=True), dtype=np.float64),
        np.asarray(atoms.numbers, dtype=np.int64),
    )
    standardized = spglib.standardize_cell(
        spglib_cell,
        to_primitive=False,
        no_idealize=True,
        symprec=selected_tolerance,
        angle_tolerance=-1.0,
    )
    if standardized is None:
        raise SymmetrySupercellError("spglib could not construct a conventional cell")
    lattice, scaled_positions, numbers = standardized
    source_number = int(source_symmetry["space_group_number"])
    crystal_system = crystal_system_from_space_group(source_number)
    conventional = _lammps_aligned_cell(
        Atoms(numbers=numbers, scaled_positions=scaled_positions, cell=lattice, pbc=True), crystal_system
    )
    try:
        spring_groups, symmetry = symmetry_spring_groups(conventional, selected_tolerance)
    except SpringGroupingError as error:
        raise SymmetrySupercellError(str(error)) from error
    conventional.set_array(SPRING_GROUP_ARRAY, spring_groups)

    if int(symmetry["space_group_number"]) != source_number:
        raise SymmetrySupercellError(
            f"conventional cell changed the space group from {source_number} to {symmetry['space_group_number']}"
        )
    if _orbit_signature(symmetry) != _orbit_signature(source_symmetry):
        raise SymmetrySupercellError("conventional cell changed the symmetry orbits")
    volumes = [float(cell.get_volume()) / len(cell) for cell in (conventional, atoms)]
    if not math.isclose(*volumes, rel_tol=1.0e-8, abs_tol=1.0e-10):
        raise SymmetrySupercellError("conventional cell changed the volume per atom")

    metadata = {
        "method": "spglib-conventional-no-idealize",
        "selected_tolerance_A": selected_tolerance,
        "space_group_number": source_number,
        "international_symbol": symmetry["international_symbol"],
        "hall_number": symmetry["hall_number"],
        "choice": symmetry["choice"],
        "crystal_system": crystal_system,
        "lammps_npt_policy": crystal_system,
        "requires_symmetry_aligned_supercell": requires_symmetry_aligned_supercell(crystal_system),
        "source_atom_count": len(atoms),
        "conventional_atom_count": len(conventional),
        "primitive_atom_count": symmetry["primitive_atom_count"],
        "translation_multiplicity": symmetry["translation_multiplicity"],
        "spring_orbits": symmetry,
    }
    return conventional, metadata


def symmetry_compatible_repeat_matrix(
    references: Mapping[str, Any] | Sequence[Any],
    minimum_length_A: float = DEFAULT_MINIMUM_SUPERCELL_LENGTH_A,
    symmetry_tolerance_A: float | None = None,
) -> np.ndarray:
    """Repeat matrix of the conventional cell that suits every reference of one material."""

    if isinstance(references, Mapping):
        rows = [(str(label), atoms) for label, atoms in sorted(references.items())]
    else:
        rows = [(str(index), atoms) for index, atoms in enumerate(references)]
    if not rows:
        raise SymmetrySupercellError("at least one reference structure is required")

    def identity(conventional: Any, metadata: Mapping[str, Any]) -> tuple[Any, ...]:
        names = ("space_group_number", "conventional_atom_count", "primitive_atom_count", "translation_multiplicity")
        return (
            *(metadata[name] for name in names),
            sorted(conventional.numbers.tolist()),
            _orbit_signature(metadata["spring_orbits"]),
        )

    standardized = [conventional_symmetry_cell(atoms, symmetry_tolerance_A) for _, atoms in rows]
    for (label, _), reference in zip(rows, standardized, strict=True):
        if identity(*reference) != identity(*standardized[0]):
            raise SymmetrySupercellError(f"reference {label!r} is not symmetry-compatible with the other references")

    target = _minimum_length(minimum_length_A)
    cells = [conventional.cell.array for conventional, _ in standardized]
    matrix = _symmetry_coupled_repeats(diagonal_face_height_matrix(cells, target), standardized[0][1]["crystal_system"])
    if not all(_meets_length(matrix @ cell, target) for cell in cells):
        raise SymmetrySupercellError("planned supercell does not meet the length target")
    return matrix


def symmetry_compatible_supercell(
    atoms: Any,
    minimum_length_A: float = DEFAULT_MINIMUM_SUPERCELL_LENGTH_A,
    symmetry_tolerance_A: float | None = None,
    repeat_matrix: Any | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Repeat the conventional cell of a crystal and return the supercell and its record.

    The length target applies only without ``repeat_matrix``: a given matrix was sized on another
    reference, for example the center before compression.
    """

    from ase.build import make_supercell

    target = _minimum_length(minimum_length_A)
    conventional, standardization = conventional_symmetry_cell(atoms, symmetry_tolerance_A=symmetry_tolerance_A)
    crystal_system = standardization["crystal_system"]
    if repeat_matrix is None:
        matrix = _symmetry_coupled_repeats(diagonal_face_height_matrix(conventional.cell.array, target), crystal_system)
    else:
        matrix = _validated_repeat_matrix(repeat_matrix, crystal_system)
    supercell = make_supercell(conventional, matrix)
    if repeat_matrix is None and not _meets_length(supercell.cell.array, target):
        raise SymmetrySupercellError("constructed supercell does not meet the length target")

    groups, counts = np.unique(supercell.arrays[SPRING_GROUP_ARRAY], return_counts=True)
    primitive_cells = round(abs(float(np.linalg.det(matrix))) * standardization["translation_multiplicity"])
    metadata = {
        **standardization,
        "minimum_length_target_A": target,
        "ase_supercell_matrix": matrix.tolist(),
        "diagonal_repeats": np.diag(matrix).tolist(),
        "supercell_atom_count": len(supercell),
        "primitive_cell_count": primitive_cells,
        "primitive_cell_volume_A3": float(supercell.get_volume()) / primitive_cells,
        "minimum_face_height_A": float(np.min(face_heights(supercell.cell.array))),
        "shortest_lattice_translation_A": shortest_lattice_translation(supercell.cell.array),
        "spring_group_counts": {
            str(group): count for group, count in zip(groups.tolist(), counts.tolist(), strict=True)
        },
    }
    return supercell, metadata


__all__ = [
    "DEFAULT_MINIMUM_SUPERCELL_LENGTH_A",
    "SymmetrySupercellError",
    "conventional_symmetry_cell",
    "crystal_system_from_space_group",
    "diagonal_face_height_matrix",
    "face_heights",
    "requires_symmetry_aligned_supercell",
    "shortest_lattice_translation",
    "symmetry_compatible_repeat_matrix",
    "symmetry_compatible_supercell",
]
