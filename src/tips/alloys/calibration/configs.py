"""Homogeneous training cells of the cluster expansion of a solid solution.

The experimental level's free energy of a two-phase cell need not be the sum of its two halves (some of its inputs
average over a region of the structure), so the expansion is fitted on homogeneous cells only.  ``design_set`` (108
sites) has random, short-range-ordered (canonical Monte Carlo of a pair model) and ordered cells (L1_2, L1_0, with
antisites and off stoichiometry).  ``baselines coverage`` adds cells sampled from a fitted expansion.

    python -m tips.alloys.calibration.configs design --system au-pt --out DESIGN.npz

``calibration.relax`` then relaxes the cells and caches their model inputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numba as nb
import numpy as np

from tips.alloys.montecarlo.lattice import (
    fcc_cubic_cell,
    neighbor_shells,
    neighborhood,
    random_cell,
    shell_columns,
    sublattice,
)

from .common import load_system

RANDOM_N = (0, 1, 2, 3, 4, 6, 8, 10, 13, 16, 20, 24, 28, 33, 38, 44, 50, 54, 58, 64, 70, 75, 80, 84, 88, 92, 95, 98,
            100, 102, 104, 105, 106, 107, 108)
SRO_N = (6, 13, 22, 27, 33, 44, 54, 64, 75, 81, 86, 95, 102)
# (beta eps_1, beta eps_2) per unlike pair on shells 1 and 2.  Clustering stays below the critical strength 0.204 and
# ordering below the order-disorder strength 1.14 of the nearest-neighbor model at x = 1/2: the cells stay homogeneous.
SRO_MODELS = ((0.06, 0.0), (0.12, 0.0), (0.17, 0.0), (-0.25, 0.03), (-0.5, 0.05), (-0.8, 0.08))
ANTISITES = (0, 3, 8, 15)
OFF_STOICHIOMETRY = (-12, -6, 6, 12)


@nb.njit(cache=True)
def _pair_canonical(occ, first, second, b1, b2, sweeps, seed):
    """Canonical swap Monte Carlo of beta E = b1 n_1 + b2 n_2 (unlike pairs on shells 1 and 2), in place."""

    np.random.seed(seed)
    n_sites = occ.shape[0]
    a_sites = np.flatnonzero(occ == 0)
    b_sites = np.flatnonzero(occ == 1)
    if a_sites.size == 0 or b_sites.size == 0:
        return occ
    for _ in range(sweeps * n_sites):
        ka = np.random.randint(a_sites.size)
        kb = np.random.randint(b_sites.size)
        i = a_sites[ka]
        j = b_sites[kb]
        d1 = 0.0
        for c in range(first.shape[1]):
            k = first[i, c]
            if k != j:
                d1 += 1.0 if occ[k] == 0 else -1.0  # i becomes B
            k = first[j, c]
            if k != i:
                d1 += 1.0 if occ[k] == 1 else -1.0  # j becomes A
        d2 = 0.0
        for c in range(second.shape[1]):
            k = second[i, c]
            if k != j:
                d2 += 1.0 if occ[k] == 0 else -1.0
            k = second[j, c]
            if k != i:
                d2 += 1.0 if occ[k] == 1 else -1.0
        d = b1 * d1 + b2 * d2
        if d <= 0.0 or np.random.random() < np.exp(-d):
            occ[i] = 1
            occ[j] = 0
            a_sites[ka] = j
            b_sites[kb] = i
    return occ


def tables(repeat=(3, 3, 3)) -> tuple[np.ndarray, np.ndarray]:
    """(first-shell [N, 12], second-shell [N, 6]) neighbor tables of ``repeat`` conventional fcc cells."""

    table, shell_of = neighbor_shells(fcc_cubic_cell(repeat), 2)
    return shell_columns(table, shell_of, 0), shell_columns(table, shell_of, 1)


def ordered_cells(rng, repeat=(3, 3, 3)) -> list[tuple[np.ndarray, str]]:
    """L1_2 and L1_0 cells with ANTISITES exchanges and with OFF_STOICHIOMETRY extra atoms of the second species."""

    sub = sublattice(repeat)
    perfect = {"L12_A3B": (sub == 0), "L10_AB": np.isin(sub, (0, 3)), "L12_AB3": (sub != 0)}
    out = []
    for name, mask in perfect.items():
        base = mask.astype(np.int8)
        for k in ANTISITES:
            for rep in range(1 if k == 0 else 2):
                occ = base.copy()
                b_on = np.flatnonzero(mask & (occ == 1))
                a_off = np.flatnonzero(~mask & (occ == 0))
                if k:
                    occ[rng.choice(b_on, k, replace=False)] = 0
                    occ[rng.choice(a_off, k, replace=False)] = 1
                out.append((occ, f"ordered:{name}:antisite{k}:r{rep}"))
        for extra in OFF_STOICHIOMETRY:
            occ = base.copy()
            if extra > 0:
                occ[rng.choice(np.flatnonzero(~mask), extra, replace=False)] = 1
            else:
                occ[rng.choice(np.flatnonzero(mask), -extra, replace=False)] = 0
            out.append((occ, f"ordered:{name}:off{extra:+d}"))
    return out


def sro_cells(rng, repeat=(3, 3, 3), sweeps: int = 400) -> list[tuple[np.ndarray, str]]:
    first, second = tables(repeat)
    n_sites = first.shape[0]
    out = []
    for b1, b2 in SRO_MODELS:
        for n_b in SRO_N:
            for rep in range(2):
                occ = random_cell(n_sites, n_b, rng)
                occ = _pair_canonical(occ, first, second, float(b1), float(b2), sweeps, int(rng.integers(2**31)))
                out.append((occ.copy(), f"sro:b1={b1:+.2f}:b2={b2:+.2f}:n{n_b}:r{rep}"))
    return out


def design_set(seed: int) -> tuple[np.ndarray, list[str]]:
    """The design set: occupations [configs, 108] and their sources."""

    rng = np.random.default_rng(seed)
    n_sites = 108
    cells: list[tuple[np.ndarray, str]] = []
    for n_b in RANDOM_N:
        for rep in range(1 if n_b in (0, n_sites) else 3):
            cells.append((random_cell(n_sites, n_b, rng), f"random:n{n_b}:r{rep}"))
    cells += sro_cells(rng)
    cells += ordered_cells(rng)
    occupations = np.stack([c for c, _ in cells]).astype(np.int8)
    return occupations, [s for _, s in cells]


def homogeneity(occupations: np.ndarray, repeat=(3, 3, 3)) -> np.ndarray:
    """[configs] variance of the local composition (a site and its first two shells) relative to a random cell's:
    about 1 for random cells, below 1 for ordering and well above 1 for clustering."""

    table, shell_of = neighbor_shells(fcc_cubic_cell(repeat), 2)
    nbhd = neighborhood(table, shell_of, 2)
    occ = np.asarray(occupations, dtype=np.int8)
    local = occ[:, nbhd].mean(axis=2)
    x = occ.mean(axis=1, keepdims=True)
    size = nbhd.shape[1]
    random_var = np.maximum(x * (1 - x) / size, 1e-12)[:, 0]
    return local.var(axis=1) / random_var


def save(path: Path, occupations: np.ndarray, sources: list[str], repeat) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, occupations=np.asarray(occupations, dtype=np.int8), sources=np.array(sources),
             repeat=np.asarray(repeat, dtype=np.int64))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("design", help="the design cells")
    p.add_argument("--system", required=True, help="a config of configs/alloys (au-pt) or a config file")
    p.add_argument("--out", required=True)
    args = parser.parse_args()
    occ, sources = design_set(load_system(args.system).seed)
    save(Path(args.out), occ, sources, (3, 3, 3))
    print(json.dumps({"out": args.out, "configs": len(sources), "homogeneity_max": float(homogeneity(occ).max())}))


if __name__ == "__main__":
    main()
