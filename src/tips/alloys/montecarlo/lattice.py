"""fcc cells, their neighbor tables, sublattices and ordered occupations.

Sites follow ASE's order of ``repeat`` conventional fcc cells (4 sites each).  A neighbor table lists one entry per
neighbor vector, so a site appears more than once in small periodic cells.  Occupations are 0 for the first species
and 1 for the second.
"""

from __future__ import annotations

import math

import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.neighborlist import neighbor_list

SHELL_SIZES = (12, 6, 24, 12)  # neighbors per site on the first four fcc shells


def fcc_cubic_cell(repeat=(2, 2, 2), a: float = 4.0, symbol: str = "Au") -> Atoms:
    """``repeat`` conventional fcc cells (4 sites each), ASE site order."""

    return bulk(symbol, "fcc", a=a, cubic=True).repeat(tuple(repeat))


def random_cell(n_sites: int, n_b: int, rng: np.random.Generator) -> np.ndarray:
    """A random occupation with ``n_b`` atoms of the second species."""

    occ = np.zeros(n_sites, dtype=np.int8)
    occ[rng.choice(n_sites, n_b, replace=False)] = 1
    return occ


def neighbor_shells(atoms: Atoms, n_shells: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """(table [N, sum z] int32, shell index of every column) for the first ``n_shells`` shells of an ideal fcc cell.

    A neighbor vector that maps a site onto itself is an error."""

    distances = atoms.get_all_distances(mic=True)
    np.fill_diagonal(distances, np.inf)
    a = float(distances.min()) * math.sqrt(2.0)
    radii = a * np.sqrt(np.array([0.5, 1.0, 1.5, 2.0, 2.5])[: n_shells + 1])
    cutoff = 0.5 * (radii[n_shells - 1] + radii[n_shells])
    first, second, dist = neighbor_list("ijd", atoms, cutoff, self_interaction=False)
    if np.any(first == second):
        raise ValueError("a neighbor vector maps a site onto itself: use a larger cell")
    shell = np.searchsorted(0.5 * (radii[:-1] + radii[1:]), dist)
    sizes = np.array(SHELL_SIZES[:n_shells])
    n_sites = len(atoms)
    filled = np.zeros((n_sites, n_shells), dtype=np.int64)
    np.add.at(filled, (first, shell), 1)
    if np.any(filled != sizes):
        raise ValueError("some site's shells do not hold the fcc neighbor counts: the cell is not ideal fcc")
    table = second[np.lexsort((second, shell, first))].reshape(n_sites, sizes.sum()).astype(np.int32)
    return table, np.repeat(np.arange(n_shells), sizes).astype(np.int64)


def neighbor_table(atoms: Atoms) -> np.ndarray:
    """[N, 18] int32: columns 0-11 the first-shell, 12-17 the second-shell neighbors of every site."""

    return neighbor_shells(atoms, 2)[0]


def shell_columns(table: np.ndarray, shell_of: np.ndarray, shell: int) -> np.ndarray:
    """[N, z] int64: the neighbors on one shell of a ``neighbor_shells`` table."""

    return np.ascontiguousarray(table[:, shell_of == shell]).astype(np.int64)


def neighborhood(table: np.ndarray, shell_of: np.ndarray, shells: int) -> np.ndarray:
    """[N, 1 + z] int64: every site itself and its first ``shells`` shells."""

    columns = np.flatnonzero(np.asarray(shell_of) < shells)
    return np.column_stack((np.arange(table.shape[0]), table[:, columns])).astype(np.int64)


def sublattice(repeat=(3, 3, 3)) -> np.ndarray:
    """Simple-cubic sublattice 0..3 of every site of fcc_cubic_cell(repeat): (0,0,0), (0,1/2,1/2), (1/2,0,1/2),
    (1/2,1/2,0)."""

    frac = fcc_cubic_cell(repeat).get_scaled_positions() * np.asarray(repeat, dtype=float)
    half = np.round((frac - np.floor(frac + 1e-6)) * 2).astype(int) % 2
    code = {(0, 0, 0): 0, (0, 1, 1): 1, (1, 0, 1): 2, (1, 1, 0): 3}
    return np.array([code[tuple(h)] for h in half])


def blocks(repeat: int, size: int = 2) -> np.ndarray:
    """Block index of every site of an L x L x L cell (blocks of size x size x size conventional cells)."""

    cell = np.floor(fcc_cubic_cell((repeat,) * 3).get_scaled_positions() * repeat + 1e-6).astype(int) % repeat
    b = cell // size
    nb = repeat // size
    return b[:, 0] * nb * nb + b[:, 1] * nb + b[:, 2]


def ordered_cell(x: float, repeat: int) -> tuple[np.ndarray, int]:
    """(perfect ordered occupation, number of equivalent variants) of an L x L x L cell at x = 1/4 or 3/4 (L1_2) or
    1/2 (L1_0, layers along z)."""

    sub = sublattice((repeat,) * 3)
    if abs(x - 0.25) < 1e-6:
        return (sub == 0).astype(np.int8), 4
    if abs(x - 0.75) < 1e-6:
        return (sub != 0).astype(np.int8), 4
    if abs(x - 0.5) < 1e-6:
        return np.isin(sub, (0, 3)).astype(np.int8), 6
    raise ValueError("ordered cells at x = 1/4, 1/2, 3/4")
