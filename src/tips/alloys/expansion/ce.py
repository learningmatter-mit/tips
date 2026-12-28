"""Cluster-expansion features of fcc binaries.

Per occupation (0 = the first species A, 1 = the second species X) of an ideal fcc cell, in this order:

- pairs: unlike pairs on fcc shells 1..4;
- local: sum_i x_i (1 - x_i) (1 - 2 x_i)^k, k = 0..3, x_i the X fraction of site i and its first two shells;
- triangle (optional): sum over nearest-neighbor triangles of s_i s_j s_k, s = 1 - 2 occ;
- environment (optional): sum_{i in A} u_i^m and sum_{i in X} u_i^m for m = 2..3, u_i the unlike first neighbors of
  site i (size-mismatched systems).

``design`` adds the constant and n in front.  The compiled walkers (montecarlo.kernels) update the same features.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np

from tips.alloys.montecarlo.kernels import WalkTables
from tips.alloys.montecarlo.lattice import (
    fcc_cubic_cell,
    neighbor_shells,
    neighborhood,
    shell_columns,
)

SHELLS = 4
LOCAL_SHELLS = 2
ORDER = 4


@dataclass(frozen=True)
class FeatureSet:
    """Which feature groups an expansion uses (pairs and local terms always)."""

    triangle: bool = False
    environment: int = 0  # 0, or the highest power m of the environment terms (2 or 3)

    @staticmethod
    def from_dict(data: dict | None) -> FeatureSet:
        return FeatureSet(**(data or {}))


@cache
def lattice(repeat: tuple[int, int, int] = (3, 3, 3)) -> WalkTables:
    """The tables of ``repeat`` conventional fcc cells with every feature group."""

    table, shell_of = neighbor_shells(fcc_cubic_cell(repeat), SHELLS)
    nbhd = neighborhood(table, shell_of, LOCAL_SHELLS)
    first = shell_columns(table, shell_of, 0)
    return WalkTables(table, shell_of, nbhd, first, triangle_table(first), local_terms(nbhd.shape[1]), 3)


def walk_tables(repeat: int, fs: FeatureSet) -> WalkTables:
    """The tables of an L x L x L cell with the feature groups of ``fs``."""

    tables = lattice((int(repeat),) * 3)
    return tables._replace(tri=tables.tri if fs.triangle else tables.tri[:, :0], env_power=int(fs.environment))


def local_terms(size: int) -> np.ndarray:
    """[ORDER, size + 1]: x (1 - x) (1 - 2x)^k at x = c / size."""

    x = np.arange(size + 1) / size
    return np.stack([x * (1 - x) * (1 - 2 * x) ** k for k in range(ORDER)])


def triangle_table(first: np.ndarray) -> np.ndarray:
    """[N, 24, 2]: for every site the pairs (j, k) of its first neighbors that are first neighbors of each other."""

    n = first.shape[0]
    neighbors = [set(row.tolist()) for row in first]
    out = np.zeros((n, 24, 2), dtype=np.int64)
    for i in range(n):
        pairs = sorted({(min(j, k), max(j, k)) for j in first[i] for k in first[i] if j != k and k in neighbors[j]})
        if len(pairs) != 24:
            raise ValueError(f"site {i} has {len(pairs)} nearest-neighbor triangles (24 expected)")
        out[i] = np.array(pairs)
    return out


def unlike_pairs(occupations: np.ndarray, table: np.ndarray, shell_of: np.ndarray) -> np.ndarray:
    """[configs, shells] unlike pair counts (each pair once)."""

    occ = np.asarray(occupations, dtype=np.int8)
    unlike = occ[:, table] != occ[:, :, None]
    n_shells = int(shell_of.max()) + 1
    return np.stack([unlike[:, :, shell_of == s].sum(axis=(1, 2)) // 2 for s in range(n_shells)], axis=1)


def local_rk_features(occupations: np.ndarray, nbhd: np.ndarray) -> np.ndarray:
    """[configs, ORDER] sums over sites of x_i (1 - x_i) (1 - 2 x_i)^k, x_i the local X fraction."""

    occ = np.asarray(occupations, dtype=np.int8)
    x = occ[:, nbhd].sum(axis=2) / nbhd.shape[1]
    return np.stack([(x * (1 - x) * (1 - 2 * x) ** k).sum(axis=1) for k in range(ORDER)], axis=1)


def triangle_feature(occupations: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """[configs]: sum over nearest-neighbor triangles of s_i s_j s_k (s = 1 - 2 occ), each triangle once."""

    s = 1.0 - 2.0 * np.asarray(occupations, dtype=float)
    return (s * (s[:, tri[:, :, 0]] * s[:, tri[:, :, 1]]).sum(axis=2)).sum(axis=1) / 3.0


def environment_features(occupations: np.ndarray, first: np.ndarray, power: int) -> np.ndarray:
    """[configs, 2 (power - 1)]: sum_{i in A} u_i^m, sum_{i in X} u_i^m for m = 2..power."""

    occ = np.asarray(occupations, dtype=np.int8)
    u = (occ[:, first] != occ[:, :, None]).sum(axis=2).astype(float)
    a = occ == 0
    cols = []
    for m in range(2, power + 1):
        cols += [np.where(a, u**m, 0.0).sum(axis=1), np.where(~a, u**m, 0.0).sum(axis=1)]
    return np.column_stack(cols)


def features(occupations: np.ndarray, fs: FeatureSet, repeat=(3, 3, 3)) -> np.ndarray:
    """[configs, features] of cells of ``repeat`` conventional cells."""

    tables = lattice(tuple(int(r) for r in repeat))
    occ = np.asarray(occupations, dtype=np.int8)
    cols = [unlike_pairs(occ, tables.table, tables.shell_of).astype(float), local_rk_features(occ, tables.nbhd)]
    if fs.triangle:
        cols.append(triangle_feature(occ, tables.tri)[:, None])
    if fs.environment:
        cols.append(environment_features(occ, tables.first, fs.environment))
    return np.column_stack(cols)


def design(occupations: np.ndarray, fs: FeatureSet, repeat=(3, 3, 3)) -> np.ndarray:
    """[configs, 2 + features]: N / 108 (the energy is extensive and the training cells have 108 sites), n, features."""

    occ = np.asarray(occupations, dtype=np.int8)
    return np.column_stack((np.full(len(occ), occ.shape[1] / 108.0), occ.sum(axis=1).astype(float),
                            features(occ, fs, repeat)))


def projector(X: np.ndarray, ridge: float = 1e-8) -> np.ndarray:
    """[p, configs]: the (column-scaled, ridge) least-squares projector of the design X."""

    scale = np.maximum(np.abs(X).max(axis=0), 1.0)
    Xs = X / scale
    return np.linalg.solve(Xs.T @ Xs + ridge * np.eye(Xs.shape[1]), Xs.T) / scale[:, None]


def cv_rmse(X: np.ndarray, G: np.ndarray, n_sites: int, folds: int = 5, seed: int = 0, groups=None) -> dict:
    """Cross-validated and fitted rmse per atom (meV) of the expansion of G (eV per cell).

    ``groups`` (one label per configuration) holds out whole groups instead of random folds."""

    rng = np.random.default_rng(seed)
    pred = np.zeros_like(G)
    if groups is None:
        order = rng.permutation(len(G))
        splits = [order[k::folds] for k in range(folds)]
    else:
        labels = np.asarray(groups)
        splits = [np.flatnonzero(labels == g) for g in np.unique(labels)]
    for test in splits:
        train = np.setdiff1d(np.arange(len(G)), test)
        coef, *_ = np.linalg.lstsq(X[train], G[train], rcond=None)
        pred[test] = X[test] @ coef
    coef, *_ = np.linalg.lstsq(X, G, rcond=None)
    fit = X @ coef
    return {"cv_meV_per_atom": float(1e3 * np.sqrt(np.mean((G - pred) ** 2)) / n_sites),
            "fit_meV_per_atom": float(1e3 * np.sqrt(np.mean((G - fit) ** 2)) / n_sites)}
