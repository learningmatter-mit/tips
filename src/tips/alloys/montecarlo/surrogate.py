"""Helpers of the compiled flat-histogram walks (calibration.lattice_mc): composition windows, starting cells and bias,
and the cell free energy F(n) from the recorded flip works.

Windowed walks with a Wang-Landau bias record every flip work.  Bennett's ratio on every edge and the chain give F(n).
"""

from __future__ import annotations

import multiprocessing as mp

import numpy as np

from .bar import bar
from .estimator import beta_of, log_binomial
from .lattice import random_cell
from .sampler import windows_for

MAX_EDGE_WORKS = 200_000  # works per edge and direction used by Bennett's ratio (longer lists are thinned)


def rk_energy(coefficients, size: int, n_sites: int = 1) -> np.ndarray:
    """N x (1 - x) sum_k c_k (1 - 2x)^k at x = 0, 1/size, ..., 1."""

    x = np.arange(size + 1) / size
    return n_sites * x * (1 - x) * sum(c * (1 - 2 * x) ** k for k, c in enumerate(coefficients))


def start_window(n_sites: int, window: tuple[int, int], chain: str, seed: int) -> np.ndarray:
    """A random occupation at the window's lower (chain "A") or upper end."""

    return random_cell(n_sites, window[0] if chain == "A" else window[1], np.random.default_rng(seed))


def prior_bias(energy: np.ndarray, beta: float, window: tuple[int, int]) -> np.ndarray:
    """beta F(n) - beta F(lo) on the window for ideal mixing plus a mean-field energy(n) (eV per cell, n = 0..N)."""

    lo, hi = window
    prior = -log_binomial(energy.size - 1)[lo : hi + 1] + beta * energy[lo : hi + 1]
    return (prior - prior[0]).astype(float)


def cell_windows(n_sites: int) -> list[tuple[int, int]]:
    """Windows of the compiled walks: N / 36 compositions (at least 12) overlapping by a quarter (at least 3)."""

    width = max(12, n_sites // 36)
    return windows_for(n_sites, width, max(3, width // 4))


def map_tasks(function, tasks: list, processes: int, pool=None) -> list:
    """The results of ``tasks`` in ``pool``, in a new pool of ``processes`` or, for one process, here."""

    if pool is not None:
        return pool.map(function, tasks, chunksize=1)
    if processes > 1:
        with mp.get_context("spawn").Pool(processes) as new:
            return new.map(function, tasks, chunksize=1)
    return [function(t) for t in tasks]


def free_energy_from_works(parts: list[dict], n_sites: int, temperature_K: float) -> np.ndarray:
    """beta F(n) (F(0) = 0) from the flip works of window walkers: BAR on every edge, chained."""

    beta = beta_of(temperature_K)
    n_from = np.concatenate([p["n_from"] for p in parts]).astype(np.int64)
    up = np.concatenate([p["up"] for p in parts]).astype(bool)
    works = beta * np.concatenate([p["works"] for p in parts])
    edge = np.where(up, n_from, n_from - 1)

    def thinned(w):
        return w[:: w.size // MAX_EDGE_WORKS + 1] if w.size > MAX_EDGE_WORKS else w

    delta = [bar(thinned(works[(edge == e) & up]), thinned(works[(edge == e) & ~up])).delta for e in range(n_sites)]
    return np.concatenate(([0.0], np.cumsum(delta))) - log_binomial(n_sites)
