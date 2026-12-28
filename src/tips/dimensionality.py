"""Low-dimensional flag: layered, chain and molecular structures from the bond graph.

The labels have no dispersion, so van der Waals-bonded solids lie outside the reliable domain.  The bond graph is that
of Larsen et al. (Phys. Rev. Mater. 3, 034003, 2019; ``ase.geometry.dimensionality``): atoms i and j are bonded when
d_ij <= k (r_i + r_j) with covalent radii and k = ``K_GAP``.  Covalent, ionic and metallic 3D networks connect at
k <= 1.1 and puckered layers below 1.5, while van der Waals gaps open at k >= 1.5.  Two rules extend it:

- R1: a contact H...A up to k = ``BOND_SEARCH_MAX_K`` that is not covalent (k > ``HBOND_MIN_K``) also counts as a bond
  when chi(A) >= ``HBOND_ACCEPTOR_MIN_CHI`` and d < r_vdW(H) + r_vdW(A) - ``HBOND_VDW_MARGIN_A``.
- R2: a structure is 3D when at least ``MAJORITY_3D_FRACTION`` of its atoms are in 3D-connected components, so that
  frameworks with isolated guest atoms stay 3D.

:func:`reference_structure_dimensionality` applies the rule with ASE's functions.  :func:`structure_dimensionalities`
gives the same result from a compiled kernel (numba) and leaves the structures it cannot decide to the reference.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import NamedTuple

import numpy as np
from ase import Atoms

from .geometry import ACCELERATED, _kernel, _wrap_atoms

K_GAP = 1.5
BOND_SEARCH_MAX_K = 2.6
HBOND_ACCEPTOR_MIN_CHI = 2.9
HBOND_MIN_K = 1.2
HBOND_VDW_MARGIN_A = 0.25
HBOND_INSERT_K = 1.0  # the k given to a hydrogen bond
MAJORITY_3D_FRACTION = 0.8
# Pauling electronegativities by atomic number.
PAULING_ELECTRONEGATIVITY = {
    1: 2.20, 3: 0.98, 4: 1.57, 5: 2.04, 6: 2.55, 7: 3.04, 8: 3.44, 9: 3.98, 11: 0.93, 12: 1.31, 13: 1.61, 14: 1.90,
    15: 2.19, 16: 2.58, 17: 3.16, 19: 0.82, 20: 1.00, 21: 1.36, 22: 1.54, 23: 1.63, 24: 1.66, 25: 1.55, 26: 1.83,
    27: 1.88, 28: 1.91, 29: 1.90, 30: 1.65, 31: 1.81, 32: 2.01, 33: 2.18, 34: 2.55, 35: 2.96, 36: 3.00, 37: 0.82,
    38: 0.95, 39: 1.22, 40: 1.33, 41: 1.6, 42: 2.16, 43: 1.9, 44: 2.2, 45: 2.28, 46: 2.20, 47: 1.93, 48: 1.69,
    49: 1.78, 50: 1.96, 51: 2.05, 52: 2.1, 53: 2.66, 54: 2.60, 55: 0.79, 56: 0.89, 57: 1.10, 58: 1.12, 59: 1.13,
    60: 1.14, 62: 1.17, 64: 1.20, 66: 1.22, 67: 1.23, 68: 1.24, 69: 1.25, 71: 1.27, 72: 1.3, 73: 1.5, 74: 2.36,
    75: 1.9, 76: 2.2, 77: 2.20, 78: 2.28, 79: 2.54, 80: 2.00, 81: 1.62, 82: 2.33, 83: 2.02, 84: 2.0, 85: 2.2, 87: 0.7,
    88: 0.9, 89: 1.1, 90: 1.3, 91: 1.5, 92: 1.38, 93: 1.36, 94: 1.28, 95: 1.3, 96: 1.3, 97: 1.3, 98: 1.3, 99: 1.3,
    100: 1.3,
}
# A k or distance within this relative band of a threshold is left to the reference code.  The kernel's k agrees with
# ASE's to ~1e-15, so outside the band both take the same branch.
THRESHOLD_BAND = 1.0e-9
# Relative and absolute (A) padding of the search reach of each pair.
_REACH_PAD = 1.0e-6


class Dimensionality(NamedTuple):
    """Bond-graph dimensionality of one structure."""

    low_dimensional: bool
    dimtype: str  # dimensionalities of the components, e.g. "3D", "2D" or "03D" (0D + 3D), "" when unclassifiable
    fraction_3d: float  # share of atoms in 3D-connected components


def reference_structure_dimensionality(atoms: Atoms) -> Dimensionality:
    """The rule on ASE's bond generator and rank determination.  Unclassifiable structures are not flagged."""

    from ase.data import covalent_radii, vdw_radii
    from ase.geometry.dimensionality import rank_determination
    from ase.geometry.dimensionality.bond_generator import next_bond

    structure = Atoms(
        numbers=atoms.get_atomic_numbers(), positions=atoms.get_positions(), cell=atoms.get_cell(), pbc=True
    )
    numbers = structure.numbers
    try:
        bonds = []
        for k, i, j, offset in next_bond(structure):
            if k > BOND_SEARCH_MAX_K:
                break
            bonds.append((k, i, j, offset))
        radii = covalent_radii[numbers]
        hydrogen_bonds = []
        for k, i, j, offset in bonds:
            first, second = int(numbers[i]), int(numbers[j])
            if k <= HBOND_MIN_K or (first == 1) == (second == 1):
                continue
            acceptor = second if first == 1 else first
            if PAULING_ELECTRONEGATIVITY.get(acceptor, 0.0) < HBOND_ACCEPTOR_MIN_CHI:
                continue
            if k * (radii[i] + radii[j]) < vdw_radii[1] + vdw_radii[acceptor] - HBOND_VDW_MARGIN_A:
                hydrogen_bonds.append((HBOND_INSERT_K, i, j, offset))
        ranks = rank_determination.RDA(len(structure))
        for k, i, j, offset in sorted(bonds + hydrogen_bonds, key=lambda bond: bond[0]):
            if k > K_GAP:
                break
            ranks.insert_bond(i, j, offset)
        ranks.check()
        labels, dims = ranks.get_components()
    except Exception:  # noqa: BLE001
        return Dimensionality(False, "", float("nan"))
    labels = np.asarray(labels)
    fraction = float(np.mean([dims[label] == 3 for label in labels]))
    dimtype = "".join(str(d) for d in sorted({int(dims[label]) for label in labels})) + "D"
    return Dimensionality(bool(fraction < MAJORITY_3D_FRACTION), dimtype, fraction)


# ---------------------------------------------------------------------------------------------- compiled kernels


@_kernel
def _at_most(value, bound, band):
    """Whether ``value <= bound`` (1 or 0), or -1 within the relative ``band`` around the bound."""

    margin = band * abs(bound)
    if value < bound - margin:
        return 1
    if value > bound + margin:
        return 0
    return -1


@_kernel
def _both(first, second):
    """Three-valued AND of :func:`_at_most` results."""

    if first == 0 or second == 0:
        return 0
    if first < 0 or second < 0:
        return -1
    return 1


@_kernel
def _grown(values, capacity):
    larger = np.empty((capacity, values.shape[1]), dtype=np.int64)
    larger[: values.shape[0]] = values
    return larger


@_kernel
def _bonds(numbers, positions, cell, inverse, radii, hbond_bound, settings):
    """Bonds ``[E, 5]`` (i, j, cell shift of j) of one structure, and whether the kernel can decide all of them.

    It cannot when a k or an H...A distance lies in the band around a threshold, or when no contact has k < 2, because
    ASE's ``next_bond`` then yields no bonds.  The arguments are those of :func:`_bond_graph_ranks`.
    """

    k_gap, k_search, k_hbond_min, band = settings[0], settings[1], settings[2], settings[4]
    hydrogen_bonds = settings[3] > 0.0
    k_bond = min(k_gap, k_search)
    n = numbers.shape[0]
    norm = np.empty(3)
    for c in range(3):
        norm[c] = math.sqrt(inverse[0, c] ** 2 + inverse[1, c] ** 2 + inverse[2, c] ** 2)
    image, fraction = _wrap_atoms(positions, inverse)
    bonds = np.empty((16 * n + 16, 5), dtype=np.int64)
    count = 0
    below_two = False
    for i in range(n):
        for j in range(i, n):
            total = radii[numbers[i]] + radii[numbers[j]]
            reach = k_bond * total
            acceptor_bound = math.nan
            if hydrogen_bonds and (numbers[i] == 1) != (numbers[j] == 1):
                acceptor_bound = hbond_bound[numbers[j]] if numbers[i] == 1 else hbond_bound[numbers[i]]
                if not math.isnan(acceptor_bound):
                    reach = max(reach, min(k_search * total, acceptor_bound))
            reach = reach * (1.0 + _REACH_PAD) + _REACH_PAD
            f0 = fraction[j, 0] - fraction[i, 0]
            f1 = fraction[j, 1] - fraction[i, 1]
            f2 = fraction[j, 2] - fraction[i, 2]
            e0 = reach * norm[0] * (1.0 + 1.0e-9) + 1.0e-9
            e1 = reach * norm[1] * (1.0 + 1.0e-9) + 1.0e-9
            e2 = reach * norm[2] * (1.0 + 1.0e-9) + 1.0e-9
            for t0 in range(math.ceil(-e0 - f0), math.floor(e0 - f0) + 1):
                s0 = t0 + image[i, 0] - image[j, 0]
                for t1 in range(math.ceil(-e1 - f1), math.floor(e1 - f1) + 1):
                    s1 = t1 + image[i, 1] - image[j, 1]
                    for t2 in range(math.ceil(-e2 - f2), math.floor(e2 - f2) + 1):
                        s2 = t2 + image[i, 2] - image[j, 2]
                        if i == j and (s0 < 0 or (s0 == 0 and (s1 < 0 or (s1 == 0 and s2 <= 0)))):
                            continue  # an atom's bond to its own image counts once
                        # p_i - (p_j + S @ cell), as in ase.geometry.dimensionality.bond_generator.get_bond_list.
                        x = positions[i, 0] - (
                            positions[j, 0] + (s0 * cell[0, 0] + s1 * cell[1, 0] + s2 * cell[2, 0])
                        )
                        y = positions[i, 1] - (
                            positions[j, 1] + (s0 * cell[0, 1] + s1 * cell[1, 1] + s2 * cell[2, 1])
                        )
                        z = positions[i, 2] - (
                            positions[j, 2] + (s0 * cell[0, 2] + s1 * cell[1, 2] + s2 * cell[2, 2])
                        )
                        distance = math.sqrt(x * x + y * y + z * z)
                        if distance >= reach:
                            continue
                        k = distance / total
                        if k < 2.0 * (1.0 - band):
                            below_two = True
                        covalent = _both(_at_most(k, k_gap, band), _at_most(k, k_search, band))
                        hydrogen_bond = 0
                        if not math.isnan(acceptor_bound):
                            above_min = _at_most(k, k_hbond_min, band)
                            above_min = 1 - above_min if above_min >= 0 else -1
                            hydrogen_bond = _both(
                                _both(above_min, _at_most(k, k_search, band)),
                                _at_most(k * total, acceptor_bound, band),
                            )
                        if covalent == 1 or hydrogen_bond == 1:
                            if count == bonds.shape[0]:
                                bonds = _grown(bonds, 2 * count)
                            bonds[count, 0], bonds[count, 1] = i, j
                            bonds[count, 2], bonds[count, 3], bonds[count, 4] = s0, s1, s2
                            count += 1
                        elif covalent < 0 or hydrogen_bond < 0:
                            return bonds[:0], False
    return bonds[:count], count == 0 or below_two


@_kernel
def _component_ranks(bonds, ranks):
    """Write the dimensionality (0-3) of each atom's connected component to ``ranks`` ``[n]``.

    A breadth-first tree gives each atom a cell in the unwrapped component.  Every other bond closes a cycle, and the
    dimensionality is the rank of the lattice translations around the cycles, in integer arithmetic.
    """

    n, edges = ranks.shape[0], bonds.shape[0]
    pointer = np.zeros(n + 1, dtype=np.int64)
    for e in range(edges):
        pointer[bonds[e, 0] + 1] += 1
        pointer[bonds[e, 1] + 1] += 1
    for i in range(n):
        pointer[i + 1] += pointer[i]
    fill = pointer[:n].copy()
    neighbor = np.empty(2 * edges, dtype=np.int64)
    offset = np.empty((2 * edges, 3), dtype=np.int64)
    for e in range(edges):
        a, b = bonds[e, 0], bonds[e, 1]
        neighbor[fill[a]] = b
        for c in range(3):
            offset[fill[a], c] = bonds[e, 2 + c]
        fill[a] += 1
        neighbor[fill[b]] = a
        for c in range(3):
            offset[fill[b], c] = -bonds[e, 2 + c]
        fill[b] += 1
    visited = np.zeros(n, dtype=np.bool_)
    atom_cell = np.zeros((n, 3), dtype=np.int64)
    queue = np.empty(n, dtype=np.int64)
    for root in range(n):
        if visited[root]:
            continue
        visited[root] = True
        head, tail = 0, 1
        queue[0] = root
        rank = 0
        b0, b1, b2 = 0, 0, 0  # first translation
        c0, c1, c2 = 0, 0, 0  # normal of the first two independent translations
        while head < tail:
            u = queue[head]
            head += 1
            for a in range(pointer[u], pointer[u + 1]):
                v = neighbor[a]
                w0 = atom_cell[u, 0] + offset[a, 0]
                w1 = atom_cell[u, 1] + offset[a, 1]
                w2 = atom_cell[u, 2] + offset[a, 2]
                if not visited[v]:
                    visited[v] = True
                    atom_cell[v, 0], atom_cell[v, 1], atom_cell[v, 2] = w0, w1, w2
                    queue[tail] = v
                    tail += 1
                    continue
                w0, w1, w2 = w0 - atom_cell[v, 0], w1 - atom_cell[v, 1], w2 - atom_cell[v, 2]
                if rank == 3 or (w0 == 0 and w1 == 0 and w2 == 0):
                    continue
                if rank == 0:
                    b0, b1, b2 = w0, w1, w2
                    rank = 1
                elif rank == 1:
                    c0 = b1 * w2 - b2 * w1
                    c1 = b2 * w0 - b0 * w2
                    c2 = b0 * w1 - b1 * w0
                    if c0 != 0 or c1 != 0 or c2 != 0:
                        rank = 2
                elif c0 * w0 + c1 * w1 + c2 * w2 != 0:
                    rank = 3
        for q in range(tail):
            ranks[queue[q]] = rank


@_kernel
def _bond_graph_ranks(numbers, positions, cells, inverse_cells, node_ptr, radii, hbond_bound, settings, ranks, status):
    """Dimensionality of every atom's bonded component, structure by structure.

    ``radii[Z]`` are covalent radii and ``hbond_bound[Z]`` the largest H...A distance of an acceptor (A, NaN for other
    elements).  ``settings`` holds K_GAP, BOND_SEARCH_MAX_K, HBOND_MIN_K, 1 or 0 for hydrogen bonds and THRESHOLD_BAND.
    ``status[s]`` is 0 when the ranks of structure ``s`` are set and 1 when it is left to the reference code.
    """

    for s in range(node_ptr.shape[0] - 1):
        atoms = slice(node_ptr[s], node_ptr[s + 1])
        status[s] = 1
        if node_ptr[s + 1] == node_ptr[s]:
            continue
        bonds, decided = _bonds(
            numbers[atoms], positions[atoms], cells[s], inverse_cells[s], radii, hbond_bound, settings
        )
        if decided:
            _component_ranks(bonds, ranks[atoms])
            status[s] = 0


def _hbond_bounds(size: int) -> np.ndarray:
    """H...A distance bound (A) of the acceptors by atomic number, NaN for other elements."""

    from ase.data import vdw_radii

    bounds = np.full(size, np.nan)
    for number in range(size):
        if PAULING_ELECTRONEGATIVITY.get(number, 0.0) < HBOND_ACCEPTOR_MIN_CHI:
            continue
        value = vdw_radii[1] + vdw_radii[number] - HBOND_VDW_MARGIN_A
        if np.isfinite(value):
            bounds[number] = value
    return bounds


def _from_ranks(ranks: np.ndarray) -> Dimensionality:
    fraction = int(np.count_nonzero(ranks == 3)) / len(ranks)
    dimtype = "".join(str(d) for d in sorted({int(d) for d in ranks.tolist()})) + "D"
    return Dimensionality(bool(fraction < MAJORITY_3D_FRACTION), dimtype, fraction)


def structure_dimensionalities(structures: Iterable[Atoms]) -> list[Dimensionality]:
    """:func:`reference_structure_dimensionality` of every structure, from the compiled kernel where it applies."""

    from ase.data import covalent_radii

    items = list(structures)
    if not ACCELERATED or not items:
        return [reference_structure_dimensionality(atoms) for atoms in items]
    numbers = [np.asarray(atoms.get_atomic_numbers(), dtype=np.int64) for atoms in items]
    positions = [np.asarray(atoms.get_positions(), dtype=np.float64).reshape(-1, 3) for atoms in items]
    cells = [np.asarray(atoms.get_cell(), dtype=np.float64).reshape(3, 3) for atoms in items]
    taken = []
    for index, (number, position, cell) in enumerate(zip(numbers, positions, cells, strict=True)):
        if not (
            len(number)
            and number.min() >= 0
            and number.max() < len(covalent_radii)
            and np.all(np.isfinite(position))
            and np.all(np.isfinite(cell))
        ):
            continue  # left to the reference code
        with np.errstate(all="ignore"):
            determinant = np.linalg.det(cell)
        if np.isfinite(determinant) and abs(determinant) > 1.0e-6:
            taken.append(index)
    results: list[Dimensionality | None] = [None] * len(items)
    if taken:
        cell_stack = np.stack([cells[index] for index in taken])
        inverse = np.linalg.inv(cell_stack)
        pointer = np.zeros(len(taken) + 1, dtype=np.int64)
        pointer[1:] = np.cumsum([len(numbers[index]) for index in taken])
        settings = np.array(
            [K_GAP, BOND_SEARCH_MAX_K, HBOND_MIN_K, float(not HBOND_INSERT_K > K_GAP), THRESHOLD_BAND]
        )
        ranks = np.zeros(int(pointer[-1]), dtype=np.int64)
        status = np.ones(len(taken), dtype=np.int64)
        if np.all(np.isfinite(inverse)):
            _bond_graph_ranks(
                np.concatenate([numbers[index] for index in taken]),
                np.ascontiguousarray(np.concatenate([positions[index] for index in taken])),
                np.ascontiguousarray(cell_stack),
                np.ascontiguousarray(inverse),
                pointer,
                np.asarray(covalent_radii, dtype=np.float64),
                _hbond_bounds(len(covalent_radii)),
                settings,
                ranks,
                status,
            )
        for position, index in enumerate(taken):
            if status[position] == 0:
                results[index] = _from_ranks(ranks[pointer[position] : pointer[position + 1]])
    return [
        value if value is not None else reference_structure_dimensionality(items[index])
        for index, value in enumerate(results)
    ]


def structure_dimensionality(atoms: Atoms) -> Dimensionality:
    """:func:`structure_dimensionalities` of one structure."""

    return structure_dimensionalities([atoms])[0]


def compile_kernel() -> None:
    """Compile the kernel now.  Without this call numba compiles it on first use."""

    if ACCELERATED:
        water = Atoms("OH2", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]], cell=4.0 * np.eye(3))
        structure_dimensionalities([water])


__all__ = [
    "BOND_SEARCH_MAX_K",
    "HBOND_ACCEPTOR_MIN_CHI",
    "HBOND_INSERT_K",
    "HBOND_MIN_K",
    "HBOND_VDW_MARGIN_A",
    "K_GAP",
    "MAJORITY_3D_FRACTION",
    "PAULING_ELECTRONEGATIVITY",
    "THRESHOLD_BAND",
    "Dimensionality",
    "compile_kernel",
    "reference_structure_dimensionality",
    "structure_dimensionalities",
    "structure_dimensionality",
]
