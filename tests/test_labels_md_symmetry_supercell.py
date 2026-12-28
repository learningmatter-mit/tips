from __future__ import annotations

import math

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.lammps.coordinatetransform import Prism
from ase.spacegroup import crystal

from tips.labels.md.spring_groups import SPRING_GROUP_ARRAY
from tips.labels.md.symmetry_supercell import (
    conventional_symmetry_cell,
    crystal_system_from_space_group,
    diagonal_face_height_matrix,
    face_heights,
    shortest_lattice_translation,
    symmetry_compatible_repeat_matrix,
    symmetry_compatible_supercell,
)


@pytest.mark.parametrize(
    ("space_group", "expected"),
    (
        (1, "triclinic"),
        (2, "triclinic"),
        (3, "monoclinic"),
        (15, "monoclinic"),
        (16, "orthorhombic"),
        (74, "orthorhombic"),
        (75, "tetragonal"),
        (142, "tetragonal"),
        (143, "trigonal"),
        (167, "trigonal"),
        (168, "hexagonal"),
        (194, "hexagonal"),
        (195, "cubic"),
        (230, "cubic"),
    ),
)
def test_crystal_system_boundaries(space_group: int, expected: str) -> None:
    assert crystal_system_from_space_group(space_group) == expected


def test_conventional_cell_of_primitive_bcc_has_new_spring_groups() -> None:
    primitive = bulk("Fe", "bcc", a=2.86, cubic=False)
    primitive.set_array(SPRING_GROUP_ARRAY, np.asarray([99], dtype=np.int64))

    conventional, metadata = conventional_symmetry_cell(primitive, symmetry_tolerance_A=1.0e-6)

    assert metadata["space_group_number"] == 229
    assert metadata["crystal_system"] == "cubic"
    assert metadata["requires_symmetry_aligned_supercell"] is False
    assert len(conventional) == 2
    np.testing.assert_allclose(conventional.cell.lengths(), (2.86, 2.86, 2.86))
    np.testing.assert_allclose(conventional.cell.angles(), (90.0, 90.0, 90.0))
    np.testing.assert_array_equal(conventional.arrays[SPRING_GROUP_ARRAY], (1, 1))
    assert metadata["spring_orbits"]["translation_multiplicity"] == 2


def test_rhombohedral_cell_becomes_hexagonal() -> None:
    rhombohedral = crystal(
        symbols=["Si"],
        basis=[(0.0, 0.0, 0.0)],
        spacegroup=166,
        cellpar=[4.0, 4.0, 10.0, 90.0, 90.0, 120.0],
        primitive_cell=True,
    )

    conventional, metadata = conventional_symmetry_cell(rhombohedral, symmetry_tolerance_A=1.0e-6)

    assert metadata["space_group_number"] == 166
    assert metadata["crystal_system"] == "trigonal"
    assert len(conventional) == 3
    np.testing.assert_allclose(conventional.cell.lengths()[:2], (4.0, 4.0), atol=1.0e-12)
    np.testing.assert_allclose(conventional.cell.angles(), (90.0, 90.0, 120.0), atol=1.0e-12)


def test_monoclinic_cell_has_the_unique_axis_b() -> None:
    monoclinic = crystal(
        symbols=["Si"],
        basis=[(0.13, 0.0, 0.27)],
        spacegroup=14,
        cellpar=[4.1, 5.2, 6.3, 90.0, 108.0, 90.0],
    )

    conventional, metadata = conventional_symmetry_cell(monoclinic, symmetry_tolerance_A=1.0e-6)

    assert metadata["crystal_system"] == "monoclinic"
    assert metadata["requires_symmetry_aligned_supercell"] is True
    vectors = conventional.cell.array
    np.testing.assert_allclose(vectors[0] @ vectors[1], 0.0, atol=1.0e-12)
    np.testing.assert_allclose(vectors[1] @ vectors[2], 0.0, atol=1.0e-12)
    assert not math.isclose(float(vectors[0] @ vectors[2]), 0.0, abs_tol=1.0e-6)
    prism = np.asarray(Prism(conventional.cell.array, reduce_cell=False).cell)
    assert prism[1, 0] == 0.0
    assert prism[2, 1] == 0.0


def test_repeats_follow_the_smallest_face_height() -> None:
    cells = np.asarray((np.diag((2.0, 3.0, 4.0)), np.diag((1.8, 3.3, 4.4))))

    matrix = diagonal_face_height_matrix(cells, minimum_length_A=10.0)

    np.testing.assert_array_equal(matrix, np.diag((6, 4, 3)))
    for cell in cells:
        transformed = matrix @ cell
        assert np.min(face_heights(transformed)) >= 10.0 - 1.0e-8
        assert shortest_lattice_translation(transformed) >= 10.0 - 1.0e-8


def test_hexagonal_supercell_repeats_both_basal_axes_equally() -> None:
    hcp = bulk("Mg", "hcp", a=3.2, c=5.2)

    supercell, metadata = symmetry_compatible_supercell(
        hcp,
        minimum_length_A=8.0,
        symmetry_tolerance_A=1.0e-6,
    )

    assert metadata["space_group_number"] == 194
    assert metadata["crystal_system"] == "hexagonal"
    assert metadata["diagonal_repeats"] == [3, 3, 2]
    assert metadata["supercell_atom_count"] == 36 == len(supercell)
    assert metadata["minimum_face_height_A"] >= 8.0 - 1.0e-8
    assert metadata["shortest_lattice_translation_A"] >= 8.0 - 1.0e-8
    assert SPRING_GROUP_ARRAY in supercell.arrays
    assert set(np.asarray(supercell.arrays[SPRING_GROUP_ARRAY]).tolist()) == {1}
    assert metadata["spring_group_counts"] == {"1": 36}
    prism = np.asarray(Prism(supercell.cell.array, reduce_cell=False).cell)
    assert prism[2, 0] == 0.0
    assert prism[2, 1] == 0.0
    assert prism[1, 0] == pytest.approx(-0.5 * prism[0, 0], abs=1.0e-14)
    assert prism[1, 1] == pytest.approx(0.5 * math.sqrt(3.0) * prism[0, 0], abs=1.0e-14)


def test_one_matrix_suits_all_references() -> None:
    center = bulk("Mg", "hcp", a=3.2, c=5.2)
    expanded = center.copy()
    expanded.set_cell(center.cell.array * 1.01, scale_atoms=True)

    matrix = symmetry_compatible_repeat_matrix(
        {"center": center, "expanded": expanded},
        minimum_length_A=8.32,
        symmetry_tolerance_A=1.0e-6,
    )

    np.testing.assert_array_equal(matrix, np.diag((4, 4, 2)))
    for reference in (center, expanded):
        supercell, metadata = symmetry_compatible_supercell(
            reference,
            minimum_length_A=8.32,
            symmetry_tolerance_A=1.0e-6,
            repeat_matrix=matrix,
        )
        assert len(supercell) == 64
        assert metadata["diagonal_repeats"] == [4, 4, 2]


def test_given_matrix_applies_to_a_compressed_reference() -> None:
    center = bulk("Mg", "hcp", a=3.2, c=5.2)
    compressed = center.copy()
    compressed.set_cell(center.cell.array * 0.97, scale_atoms=True)
    # Just below the 2 x 5.2 A of the uncompressed axis.
    matrix = symmetry_compatible_repeat_matrix({"center": center}, minimum_length_A=10.3, symmetry_tolerance_A=1.0e-6)

    supercell, metadata = symmetry_compatible_supercell(
        compressed,
        minimum_length_A=10.3,
        symmetry_tolerance_A=1.0e-6,
        repeat_matrix=matrix,
    )

    assert len(supercell) == 64
    assert metadata["diagonal_repeats"] == [4, 4, 2]
    assert metadata["minimum_face_height_A"] == pytest.approx(2 * 5.2 * 0.97)


def test_cubic_repeats_are_equal_at_a_rounding_boundary() -> None:
    almost_cubic = Atoms(
        "Si",
        scaled_positions=((0.0, 0.0, 0.0),),
        cell=np.diag((2.0, 2.0, 2.0 + 5.0e-8)),
        pbc=True,
    )

    supercell, metadata = symmetry_compatible_supercell(
        almost_cubic,
        minimum_length_A=6.00000005,
        symmetry_tolerance_A=1.0e-5,
    )

    assert metadata["crystal_system"] == "cubic"
    repeats = metadata["diagonal_repeats"]
    assert repeats[0] == repeats[1] == repeats[2]
    assert np.min(face_heights(supercell.cell.array)) >= 6.00000005 - 1.0e-8
