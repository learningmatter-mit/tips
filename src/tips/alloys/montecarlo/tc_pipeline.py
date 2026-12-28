"""Composition cumulants of a cell free energy F(n), whose curves for different cell sizes cross at the critical point.

The composition distribution of a cell open to exchange at the potential mu is p(n) ~ exp(-[f(n) - mu n]) with
f = beta F.  Its fourth-order cumulant is U = 1 - m4 / (3 m2^2): 2/3 for two equal sharp peaks, 0 for one Gaussian.
"""

from __future__ import annotations

import itertools

import numpy as np


def moments(f, mu):
    """(mean, second and fourth central moments) of n under p(n) ~ exp(-[f(n) - mu n])."""

    n = np.arange(f.size)
    g = f - mu * n
    p = np.exp(-(g - g.min()))
    p /= p.sum()
    mean = (p * n).sum()
    return mean, (p * (n - mean) ** 2).sum(), (p * (n - mean) ** 4).sum()


def max_variance(f) -> dict:
    """The cumulant U at the mu that maximizes the composition variance (continuous through the critical point)."""

    from scipy.optimize import minimize_scalar

    size = f.size - 1
    slopes = np.diff(f)
    grid = np.linspace(np.percentile(slopes, 2), np.percentile(slopes, 98), 400)
    var = [moments(f, mu)[1] for mu in grid]
    k = int(np.argmax(var))
    res = minimize_scalar(lambda mu: -moments(f, mu)[1], bounds=(grid[max(k - 1, 0)], grid[min(k + 1, 399)]),
                          method="bounded", options={"xatol": 1e-10})
    mean, m2, m4 = moments(f, res.x)
    return {"mu": float(res.x), "U": float(1 - m4 / (3 * m2 * m2)), "x_mean": float(mean / size)}


def crossing(temperatures, curves: dict) -> list[dict]:
    """Crossing temperatures of the U(T) curves of successive cell sizes (linear between grid points)."""

    temps = np.asarray(temperatures, dtype=float)
    out = []
    for a, b in itertools.pairwise(sorted(curves)):
        diff = np.asarray(curves[a]) - np.asarray(curves[b])
        for k in range(len(temps) - 1):
            if diff[k] == 0 or diff[k] * diff[k + 1] < 0:
                t = temps[k] - diff[k] * (temps[k + 1] - temps[k]) / (diff[k + 1] - diff[k])
                out.append({"sizes": (a, b), "T_K": float(t)})
    return out
