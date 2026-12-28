"""Phases of a finite cell from its free energy F(n) by the equal-weight rule.

A cell of N sites open to exchange at the potential dmu (per A -> B flip) visits composition n with probability
p(n) ~ exp(-g(n)), g(n) = f(n) - mu n, f = beta F, mu = beta dmu.  Two phases coexist where their basins of g carry
equal weight (Borgs and Kotecky: exponentially small finite-size errors, against O(1/N) for the convex hull of F(n)),
and the phase compositions are the basin means there.

- Adjacent basins whose barrier (pass height above the higher bottom) is below ``merge_kT`` are merged.
- The two most probable basins are split at the median of the compositions within ``merge_kT`` of the pass, so a
  shallow interface basin (slab states of small cells) does not move the split.  The split can fall on a composition
  (shared equally by both phases) or between two.
- Two phases are called if the barrier at coexistence is at least ``min_barrier_kT``.

For a fixed split the weight ratio ln P_right - ln P_left increases with mu and has one root.  The split is then
recomputed at that root until it stops moving.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp


@dataclass(frozen=True, slots=True)
class Coexistence:
    """Equal-weight phases of one landscape (dimensionless f = beta F; mu = beta dmu).

    ``status``: "two-phase", "unresolved" (equal-weight basins whose barrier is below the minimum: the cell is too
    small or the state near critical) or "single" (one basin at every potential; both compositions are the basin mean
    at the potential that balances the middle split, the barrier is zero)."""

    mu: float
    x: tuple[float, float]
    barrier_kT: float
    split: float  # an integer composition (shared by both phases) or a half-integer between two
    minima: tuple[int, int]
    status: str
    log_weight_ratio: float = 0.0

    @property
    def two_phase(self) -> bool:
        return self.status == "two-phase"


def _local_minima(g: np.ndarray) -> list[int]:
    """Indices of local minima of g (a plateau counts once)."""

    n = g.size
    minima = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and g[j + 1] == g[i]:
            j += 1
        left_ok = i == 0 or g[i - 1] > g[i]
        right_ok = j == n - 1 or g[j + 1] > g[i]
        if left_ok and right_ok:
            minima.append(i)
        i = j + 1
    return minima


def basins(g: np.ndarray, merge_kT: float) -> tuple[list[int], list[int]]:
    """Bottoms and passes of the basins of g after merging those separated by less than
    ``merge_kT``: ``(minima, passes)`` with minima[j] < passes[j] < minima[j + 1]."""

    g = np.asarray(g, dtype=float)
    minima = _local_minima(g)
    passes = [m0 + int(np.argmax(g[m0 : m1 + 1])) for m0, m1 in itertools.pairwise(minima)]
    while passes:
        barriers = [g[p] - max(g[minima[j]], g[minima[j + 1]]) for j, p in enumerate(passes)]
        j = int(np.argmin(barriers))
        if barriers[j] >= merge_kT:
            break
        keep = minima[j] if g[minima[j]] <= g[minima[j + 1]] else minima[j + 1]
        minima[j : j + 2] = [keep]
        del passes[j]
        if j > 0:
            passes[j - 1] = minima[j - 1] + int(np.argmax(g[minima[j - 1] : minima[j] + 1]))
        if j < len(passes):
            passes[j] = minima[j] + int(np.argmax(g[minima[j] : minima[j + 1] + 1]))
    return minima, passes


def split_masks(size: int, split2: int) -> tuple[np.ndarray, np.ndarray]:
    """Weights (1, 1/2 or 0) of every composition 0..size in the left and right phases for the
    doubled split position ``split2`` (even: the composition split2/2 is shared)."""

    n2 = 2 * np.arange(size + 1)
    left = np.where(n2 < split2, 1.0, np.where(n2 == split2, 0.5, 0.0))
    return left, 1.0 - left


def _log_weights(g: np.ndarray, split2: int) -> tuple[float, float]:
    left, right = split_masks(g.size - 1, split2)
    with np.errstate(divide="ignore"):
        return float(logsumexp(-g + np.log(left))), float(logsumexp(-g + np.log(right)))


def _balance_root(h: np.ndarray, split2: int) -> float:
    """mu with equal weights left and right of the split for g = h - mu n."""

    n = np.arange(h.size)

    def balance(mu: float) -> float:
        left, right = _log_weights(h - mu * n, split2)
        return right - left

    slopes = np.diff(h)
    lo, hi = float(slopes.min()) - 1.0, float(slopes.max()) + 1.0
    while balance(lo) > 0.0:
        lo -= max(1.0, hi - lo)
    while balance(hi) < 0.0:
        hi += max(1.0, hi - lo)
    return float(brentq(balance, lo, hi, xtol=1e-13, rtol=4.0 * np.finfo(float).eps))


def _basin_means(g: np.ndarray, split2: int) -> tuple[float, float]:
    n = np.arange(g.size, dtype=float)
    w = np.exp(-(g - g.min()))
    left, right = split_masks(g.size - 1, split2)
    return float((n * w * left).sum() / (w * left).sum()), float((n * w * right).sum() / (w * right).sum())


def _barrier_top_split(g: np.ndarray, m0: int, m1: int, width_kT: float) -> int:
    """Doubled median of the compositions in [m0, m1] within ``width_kT`` of the pass."""

    segment = g[m0 : m1 + 1]
    top = np.flatnonzero(segment >= segment.max() - width_kT) + m0
    return round(2.0 * float(np.median(top)))


def _two_largest(g: np.ndarray, minima: list[int], passes: list[int]) -> tuple[int, int]:
    """Bottoms (in composition order) of the two most probable basins."""

    bounds = [0, *passes, g.size - 1]
    log_w = [logsumexp(-g[bounds[j] : bounds[j + 1] + 1]) for j in range(len(minima))]
    order = np.argsort(log_w)[::-1]
    a, b = sorted(int(i) for i in order[:2])
    return minima[a], minima[b]


def _single(h: np.ndarray, slope: float, split2: int) -> Coexistence:
    n = np.arange(h.size)
    mu = _balance_root(h, split2)
    g = h - mu * n
    w = np.exp(-(g - g.min()))
    x = float((n * w).sum() / w.sum()) / (h.size - 1)
    bottom = int(np.argmin(g))
    return Coexistence(mu + slope, (x, x), 0.0, split2 / 2.0, (bottom, bottom), "single")


def coexistence(f, *, merge_kT: float = 1.0, min_barrier_kT: float = 2.0,
                max_iterations: int = 100) -> Coexistence:
    """Equal-weight coexistence of the landscape f(n) = beta F(n), n = 0..N."""

    f = np.asarray(f, dtype=float).reshape(-1)
    if f.size < 3 or not np.all(np.isfinite(f)):
        raise ValueError("f must hold at least three finite values")
    size = f.size - 1
    n = np.arange(f.size)
    slope = float((f[-1] - f[0]) / size)
    h = f - f[0] - slope * n  # the mixing part; potentials below are relative to the end slope

    def solve_from(split2: int) -> tuple[int, float] | None:
        seen: set[int] = set()
        for _ in range(max_iterations):
            mu = _balance_root(h, split2)
            g = h - mu * n
            minima, passes = basins(g, merge_kT)
            if len(minima) < 2:
                return None
            m0, m1 = _two_largest(g, minima, passes)
            new = _barrier_top_split(g, m0, m1, merge_kT)
            if new == split2:
                return split2, mu
            if new in seen:  # oscillation between splits: settle on the latest one
                return new, _balance_root(h, new)
            seen.add(split2)
            split2 = new
        return split2, _balance_root(h, split2)

    result = solve_from(size)  # start from the middle composition
    if result is None:  # the middle lay inside one basin: try other starting splits
        for k0 in np.unique(np.linspace(1, size - 1, 19).round().astype(int)):
            result = solve_from(2 * int(k0))
            if result is not None:
                break
    if result is None:
        return _single(h, slope, size)
    split2, mu = result
    g = h - mu * n
    if len(basins(g, merge_kT)[0]) < 2:
        return _single(h, slope, split2)
    left_mask, right_mask = split_masks(size, split2)
    m0 = int(np.argmin(np.where(left_mask > 0, g, np.inf)))
    m1 = int(np.argmin(np.where(right_mask > 0, g, np.inf)))
    barrier = float(g[m0 : m1 + 1].max() - max(g[m0], g[m1]))
    left, right = _log_weights(g, split2)
    n_left, n_right = _basin_means(g, split2)
    status = "two-phase" if barrier >= min_barrier_kT else "unresolved"
    return Coexistence(mu + slope, (n_left / size, n_right / size), barrier, split2 / 2.0,
                       (m0, m1), status, right - left)


def coexistence_torch(f, solution: Coexistence | None = None, *, merge_kT: float = 1.0,
                      min_barrier_kT: float = 2.0):
    """(mu, x_left, x_right, barrier) of the landscape tensor f with exact first derivatives with respect to f.

    ``solution`` is the numpy solution at f's value (computed when omitted).  The split and the basin bottoms are held
    at their solved values, and mu follows from one Newton step on the balance condition D at the solved root,
    mu = mu* - D(mu*, f) / dD/dmu with the denominator detached: the implicit function theorem's derivative."""

    import torch

    if solution is None:
        solution = coexistence(f.detach().cpu().numpy(), merge_kT=merge_kT, min_barrier_kT=min_barrier_kT)
    size = f.numel() - 1
    n = torch.arange(f.numel(), dtype=f.dtype, device=f.device)
    slope = (f[-1] - f[0]) / size
    h = f - f[0] - slope * n
    left, right = (torch.as_tensor(mask, dtype=f.dtype, device=f.device)
                   for mask in split_masks(size, round(2.0 * solution.split)))
    mu0 = torch.as_tensor(solution.mu - float(slope.detach()), dtype=f.dtype, device=f.device)

    def weights(mu):
        g = h - mu * n
        shift = g.detach().min()
        return g, shift, torch.exp(-(g - shift))

    def mean(w, side):
        return (n * w * side).sum() / (w * side).sum()

    _, shift, w = weights(mu0)
    single = solution.status == "single"
    if single:
        balance = torch.log((w * right).sum()) - torch.log((w * left).sum())
    else:
        balance = (torch.log((w * right).sum()) - shift) - (torch.log((w * left).sum()) - shift)
    with torch.no_grad():
        derivative = mean(w, right) - mean(w, left)
    mu = mu0 - balance / derivative
    g, _, w = weights(mu)
    if single:
        x = (n * w).sum() / w.sum() / size
        return mu + slope, x, x, torch.zeros((), dtype=f.dtype, device=f.device)
    m0, m1 = solution.minima
    barrier = g[m0 : m1 + 1].max() - torch.maximum(g[m0], g[m1])
    return mu + slope, mean(w, left) / size, mean(w, right) / size, barrier
