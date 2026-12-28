"""Periodic neighbor lists and Voronoi volumes: the compiled kernels against ASE and qhull."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, fcc111
from ase.neighborlist import neighbor_list

from tips import geometry
from tips.geometry import (
    batched_reference_volumes,
    clipped_periodic_voronoi_volumes,
    neighbor_lists,
    periodic_voronoi_volumes,
    reference_volumes,
    voronoi_volumes_from_edges,
)

CUTOFF = 6.0


def _skewed_crystal():
    atoms = bulk("NaCl", "rocksalt", a=5.64) * (2, 1, 1)
    cell = atoms.cell.array.copy()
    cell[0] += 0.35 * cell[1]  # triclinic shear
    atoms.set_cell(cell, scale_atoms=True)
    atoms.rattle(stdev=0.05, seed=3)
    return atoms


def _unwrapped_crystal():
    """Atoms several cells away from the home cell, one of them a rounding step below its face."""

    atoms = _skewed_crystal()
    positions = atoms.positions.copy()
    positions[0] += 2.0 * atoms.cell[0] - atoms.cell[2]
    positions[1] -= 3.0 * atoms.cell[1]
    positions[2] -= 1.0e-12 * atoms.cell[0]
    atoms.positions = positions
    return atoms


def _slab():
    """Surface cells reach across the vacuum, beyond the cutoff."""

    atoms = fcc111("Cu", size=(1, 1, 3), vacuum=5.0)
    atoms.pbc = True
    return atoms


SHEARED = Atoms(  # b = 3 a + 2.6 y: the nearest images lie several cells away
    "Al2",
    scaled_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    cell=[[2.6, 0.0, 0.0], [7.8, 2.6, 0.0], [0.0, 0.0, 2.6]],
    pbc=True,
)
UNBOUNDED = Atoms(  # neither the cutoff nor three image shells bound the Voronoi cells
    "Ar2",
    positions=[[0.0, 0.0, 0.0], [0.7, 0.75, 1.0]],
    cell=[[1.5, 0.0, 0.0], [15.0, 1.5, 0.0], [0.0, 0.0, 16.0]],
    pbc=True,
)
COPPER = bulk("Cu", "fcc", a=3.6)  # degenerate (four-plane) Voronoi vertices
IRON = bulk("Fe", "bcc", a=2.87)  # shifts up to three cells
STRUCTURES = [COPPER, _skewed_crystal(), _unwrapped_crystal(), IRON, SHEARED, _slab(), UNBOUNDED]


def _batch(structures):
    positions = np.concatenate([atoms.positions for atoms in structures])
    cells = np.stack([atoms.cell.array for atoms in structures])
    node_ptr = np.concatenate(([0], np.cumsum([len(atoms) for atoms in structures])))
    return positions, cells, node_ptr


def _edges(atoms):
    sender, receiver, vectors = neighbor_list("ijD", atoms, CUTOFF, self_interaction=False)
    return np.stack((sender, receiver)), vectors


@pytest.mark.parametrize("atoms", [COPPER, _skewed_crystal()])
def test_voronoi_volumes_partition_the_cell(atoms) -> None:
    edges = _edges(atoms)
    from_edges = voronoi_volumes_from_edges(len(atoms), *edges)
    from_images = periodic_voronoi_volumes(atoms.positions, atoms.cell.array, image_reach=2)
    volumes = reference_volumes(atoms.positions, atoms.cell.array, *edges)
    np.testing.assert_allclose(from_edges, from_images, rtol=1e-8)
    np.testing.assert_allclose(volumes.sum(), atoms.get_volume(), rtol=1e-6)
    assert np.all(volumes > 0.0)


def test_neighbor_lists_equal_ase() -> None:
    positions, cells, node_ptr = _batch(STRUCTURES)
    graph = neighbor_lists(positions, cells, node_ptr, CUTOFF)
    assert graph.edge_ptr[0] == 0 and graph.edge_ptr[-1] == graph.edge_index.shape[1]
    for index, atoms in enumerate(STRUCTURES):
        i, j, shift, vector = neighbor_list("ijSD", atoms, CUTOFF, self_interaction=False)
        order = np.lexsort((shift[:, 2], shift[:, 1], shift[:, 0], j, i))
        edges = slice(graph.edge_ptr[index], graph.edge_ptr[index + 1])
        np.testing.assert_array_equal(graph.edge_index[:, edges] - node_ptr[index], [i[order], j[order]])
        np.testing.assert_array_equal(graph.cell_shifts[edges], shift[order])
        np.testing.assert_array_equal(graph.vectors_A[edges], vector[order])


def test_large_structures_get_the_same_edges_from_the_cell_list(monkeypatch) -> None:
    batch = _batch([STRUCTURES[1], COPPER * (2, 2, 2), IRON])
    compiled = neighbor_lists(*batch, CUTOFF)
    monkeypatch.setattr(geometry, "_PAIR_SEARCH_ATOMS", 7)  # below the 8 atoms of the middle structure
    mixed = neighbor_lists(*batch, CUTOFF)
    for field in compiled._fields:
        np.testing.assert_array_equal(getattr(mixed, field), getattr(compiled, field))


def test_clipped_cells_equal_the_qhull_intersections() -> None:
    positions, cells, node_ptr = _batch(STRUCTURES)
    graph = neighbor_lists(positions, cells, node_ptr, CUTOFF)
    boxes = np.full(len(positions), 1.0e3)
    clipped, _ = geometry._neighbor_cells(len(positions), graph.edge_index[0], graph.vectors_A, boxes)
    qhull = voronoi_volumes_from_edges(len(positions), graph.edge_index, graph.vectors_A)
    assert np.isnan(qhull).sum() == 4  # open surface cells
    np.testing.assert_allclose(clipped, qhull, rtol=1e-11)


@pytest.mark.parametrize(
    ("index", "image_reach", "initial_reach"),
    [(index, reach, 3.0) for index in (1, 3, 4, 5) for reach in (2, 3)] + [(5, 2, 0.0), (5, 2, 0.5)],
)
def test_clipped_image_cells_equal_the_qhull_diagram(index: int, image_reach: int, initial_reach: float) -> None:
    crystal = STRUCTURES[index].positions, STRUCTURES[index].cell.array
    expected = periodic_voronoi_volumes(*crystal, image_reach=image_reach)
    clipped = clipped_periodic_voronoi_volumes(*crystal, image_reach=image_reach, initial_reach_A=initial_reach)
    np.testing.assert_allclose(clipped, expected, rtol=1e-10)


def test_batched_reference_volumes() -> None:
    batch = _batch(STRUCTURES)
    node_ptr = batch[2]
    volumes, errors = batched_reference_volumes(*batch, neighbor_lists(*batch, CUTOFF))
    assert volumes.dtype == np.float32
    for index, atoms in enumerate(STRUCTURES):
        own = volumes[node_ptr[index] : node_ptr[index + 1]]
        if atoms is UNBOUNDED:
            with pytest.raises(ValueError) as error:
                reference_volumes(atoms.positions, atoms.cell.array, *_edges(atoms))
            assert errors[index] == str(error.value) and not own.any()
            continue
        assert errors[index] is None
        np.testing.assert_allclose(own, reference_volumes(atoms.positions, atoms.cell.array, *_edges(atoms)), rtol=1e-6)


def test_kernels_compile_in_a_background_thread() -> None:
    if not geometry.ACCELERATED:
        pytest.skip("numba is not installed")
    geometry.compile_kernels(background=True)
    geometry.compile_kernels(background=True)  # one thread per process
    geometry._compile_thread.join(timeout=300)
    assert not geometry._compile_thread.is_alive()
    assert geometry._neighbor_pairs.signatures and geometry._clipped_volumes.signatures
