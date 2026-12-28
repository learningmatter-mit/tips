"""Monte Carlo on the cluster expansions with stored feature samples (CPU, numba).

A configuration's energy is J . phi, so any change dJ of the coefficients is an exact reweighting of the stored
samples phi (``reweight``).

- ``flat_histogram``: windowed flat-histogram walks in the composition n.  beta F(n) follows from the flip works by
  Bennett's ratio on every edge, and every n keeps a reservoir of feature samples (canonical at fixed n).
- ``order_disorder``: canonical swap Monte Carlo at fixed composition, heating from the perfect ordered cell and
  cooling from a random cell.  Each branch's free energy is the thermodynamic integral of d(beta F)/d(beta) =
  <K_T . phi> (K_T the enthalpy expansion) from the perfect cell at the lowest temperature and from a
  coupling-constant integration at the highest.  ``od_midpoint`` and ``od_temperature`` read T_od from it.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from tips.alloys.expansion import ce
from tips.alloys.montecarlo.estimator import beta_of
from tips.alloys.montecarlo.kernels import WalkTables, canonical_walk, window_walk
from tips.alloys.montecarlo.lattice import (
    SHELL_SIZES,
    blocks,
    ordered_cell,
    random_cell,
    sublattice,
)
from tips.alloys.montecarlo.surrogate import (
    cell_windows,
    free_energy_from_works,
    map_tasks,
    prior_bias,
    rk_energy,
    start_window,
)

from .common import KB_EV

ETA_MIN_ORDERED, PLATEAU_BAND = 0.6, 0.12  # branch_validity


@dataclass
class FlatHistogram:
    """beta F(n) and the feature reservoirs of one temperature (n = 0..N)."""

    temperature_K: float
    coef: np.ndarray
    f: np.ndarray  # beta F(n)
    samples: list  # per n: [k, features]
    counts: np.ndarray
    repeat: int

    @property
    def n_sites(self) -> int:
        return self.f.size - 1


def _window_task(task: dict) -> dict:
    tables, coef, window = task["tables"], task["coef"], task["window"]
    lo, hi = window
    n_sites = tables.table.shape[0]
    beta = beta_of(task["temperature"])
    local = coef[ce.SHELLS : ce.SHELLS + ce.ORDER]
    x = np.arange(n_sites + 1) / n_sites
    guess = rk_energy(local, n_sites, n_sites)
    guess = guess + n_sites * x * (1 - x) * (np.array(SHELL_SIZES) @ coef[: ce.SHELLS])  # random mixing
    steps = int(task["steps"])
    n_from, up, works, visits, samples, offered = window_walk(
        start_window(n_sites, window, task["chain"], task["seed"]), tables, coef, beta, lo, hi, steps, 0.5,
        int(task["seed"]) % (2**31), prior_bias(guess, beta, window), 1.0, 50.0 * (hi - lo + 1),
        int(task["burn_fraction"] * steps), int(task["stride"]), int(task["keep"]))
    burn = int(task["burn_fraction"] * len(works))
    return {"n_from": n_from[burn:], "up": up[burn:], "works": works[burn:], "visits": visits, "window": window,
            "samples": samples, "offered": offered}


def flat_histogram(repeat: int, temperature_K: float, coef, *, triangle: bool, env_power: int,
                   steps: int = 2_000_000, keep: int = 128, stride: int = 8, seed: int = 0, processes: int = 16,
                   burn_fraction: float = 0.2, pool=None) -> FlatHistogram:
    """beta F(n) and up to 2 ``keep`` feature samples per n of an L x L x L cell with the coefficients ``coef``."""

    coef = np.asarray(coef, dtype=float)
    tables = ce.walk_tables(repeat, ce.FeatureSet(triangle, env_power))
    n_sites = tables.table.shape[0]
    common = {"tables": tables, "temperature": float(temperature_K), "coef": coef, "steps": steps,
              "burn_fraction": burn_fraction, "stride": stride, "keep": keep}
    tasks = [{**common, "window": w, "chain": chain, "seed": seed * 1_000_003 + 7919 * k + 104_729 * c + 1}
             for c, chain in enumerate(("A", "B")) for k, w in enumerate(cell_windows(n_sites))]
    parts = map_tasks(_window_task, tasks, processes, pool)
    f = free_energy_from_works(parts, n_sites, temperature_K)
    rng = np.random.default_rng(seed + 17)
    pooled: list[list] = [[np.zeros((0, coef.size))] for _ in range(n_sites + 1)]
    counts = np.zeros(n_sites + 1)
    for p in parts:
        for n, reservoir, offered in zip(itertools.count(p["window"][0]), p["samples"], p["offered"]):
            pooled[n].append(reservoir[: min(offered, keep)])
            counts[n] += offered
    samples = [np.concatenate(s) for s in pooled]
    samples = [s[rng.choice(len(s), 2 * keep, replace=False)] if len(s) > 2 * keep else s for s in samples]
    return FlatHistogram(float(temperature_K), coef, f, samples, counts, int(repeat))


def canonical_samples(occ: np.ndarray, tables: WalkTables, coef, temperature_K: float, *, equilibrate: int,
                      n_samples: int, stride: int, seed: int, ordering=None):
    """(features, block order parameter) of canonical swaps from ``occ`` (changed in place).

    ``equilibrate`` and ``stride`` count sweeps (N attempts).  ``ordering`` holds the ``block_tables``."""

    n_sites = occ.size
    none = np.zeros(0, dtype=np.int64)
    samples, eta, _ = canonical_walk(occ, tables, np.asarray(coef, dtype=float), beta_of(temperature_K),
                                     equilibrate * n_sites, n_samples, stride * n_sites, seed,
                                     *(ordering or (none, none, 0, 1.0)))
    return samples, eta


def block_tables(repeat: int, x: float) -> tuple[np.ndarray, np.ndarray, int, float]:
    """(sublattice [N], block [N], number of blocks, sublattice variance of the perfect order) of an L x L x L cell."""

    blk = np.asarray(blocks(repeat), dtype=np.int64)
    var_max = {0.25: 0.1875, 0.5: 0.25, 0.75: 0.1875}.get(round(x, 2), x * (1 - x))
    return np.asarray(sublattice((repeat,) * 3), dtype=np.int64), blk, int(blk.max()) + 1, float(var_max)


@dataclass
class Branch:
    """One canonical scan at fixed composition."""

    x: float
    direction: str  # "heating" (ordered start) or "cooling" (random start)
    temperatures_K: np.ndarray
    h_mean: np.ndarray  # <K_T . phi> (eV per cell, without the constant and linear terms)
    eta: np.ndarray
    beta_f: np.ndarray = field(default_factory=lambda: np.zeros(0))  # by thermodynamic integration


def _scan_task(task: dict) -> Branch:
    tables, x = task["tables"], task["x"]
    n_sites = tables.table.shape[0]
    rng = np.random.default_rng(task["seed"])
    temps = np.sort(np.asarray(task["temps"], dtype=float))
    if task["direction"] == "heating":
        occ, _ = ordered_cell(x, task["repeat"])
    else:
        occ = random_cell(n_sites, round(x * n_sites), rng)
        temps = temps[::-1]
    ordering = block_tables(task["repeat"], x)
    rows = []
    for T in temps:
        coef, coef_h = task["coef"][float(T)], task["coef_h"][float(T)]
        s, eta = canonical_samples(occ, tables, coef, T, **task["sampling"], seed=int(rng.integers(2**31)),
                                   ordering=ordering)
        rows.append((T, float((s @ coef_h).mean()), float(eta.mean())))
    T, h, eta = zip(*sorted(rows, key=lambda row: row[0]))
    return Branch(x, task["direction"], np.asarray(T), np.asarray(h), np.asarray(eta))


def _lambda_task(task: dict) -> float:
    """<J . phi> of a random cell equilibrated at the couplings lambda J."""

    n_sites = task["tables"].table.shape[0]
    rng = np.random.default_rng(task["seed"])
    occ = random_cell(n_sites, round(task["x"] * n_sites), rng)
    s, _ = canonical_samples(occ, task["tables"], task["lam"] * task["coef"], task["temperature"],
                             **task["sampling"], seed=int(rng.integers(2**31)))
    return float((s @ task["coef"]).mean())


@dataclass
class OrderDisorder:
    """The two branches at one composition, the disordered reference and the crossing."""

    x: float
    ordered: Branch
    disordered: Branch
    beta_f_hot: float  # beta F of the disordered phase at the highest temperature (as Branch.beta_f)
    beta_f_cold: float  # beta F of the ordered phase at the lowest temperature
    t_od: float | None = None
    kind: str = ""


def integrate_branch(branch: Branch, beta_f_ref: float, reference: str) -> np.ndarray:
    """beta F(T) by d(beta F)/d(beta) = <H> (trapezoid in beta) from the "cold" (lowest T) or "hot" (highest T) end."""

    beta = 1.0 / (KB_EV * branch.temperatures_K)
    h = branch.h_mean
    out = np.zeros_like(beta)
    if reference == "cold":
        out[0] = beta_f_ref
        for k in range(1, beta.size):
            out[k] = out[k - 1] + 0.5 * (h[k] + h[k - 1]) * (beta[k] - beta[k - 1])
    else:
        out[-1] = beta_f_ref
        for k in range(beta.size - 2, -1, -1):
            out[k] = out[k + 1] + 0.5 * (h[k] + h[k + 1]) * (beta[k] - beta[k + 1])
    return out


def order_disorder(expansion, x: float, temps, *, repeat: int = 6, equilibrate: int = 200, n_samples: int = 120,
                   stride: int = 4, lambda_nodes: int = 8, seed: int = 0, pool=None) -> OrderDisorder:
    """The heating and cooling branches at x over ``temps`` with their free energies, and T_od by ``od_temperature``.

    The heating branch starts at the expansion's lowest temperature, below which its coefficients are not defined; the
    perfect cell and its variants' entropy give the ordered phase's free energy there."""

    fs = expansion.feature_set
    tables = ce.walk_tables(repeat, fs)
    n_sites = tables.table.shape[0]
    temps = np.sort(np.asarray(temps, dtype=float))
    cold_K = float(np.min(expansion.temperatures_K))
    heat_temps = np.concatenate((np.arange(cold_K, temps.min() - 1e-6, 50.0), temps))
    common = {"tables": tables, "repeat": repeat, "x": x,
              "sampling": {"equilibrate": equilibrate, "n_samples": n_samples, "stride": stride}}
    tasks = [{**common, "direction": direction, "temps": T, "seed": seed * 7 + k,
              "coef": {float(t): expansion.walker_coef(t) for t in T},
              "coef_h": {float(t): expansion.walker_coef(t, True) for t in T}}
             for k, direction, T in ((1, "heating", heat_temps), (2, "cooling", temps))]
    t_hot = float(temps.max())
    nodes, weights = np.polynomial.legendre.leggauss(lambda_nodes)
    lambda_tasks = [{**common, "lam": float(lam), "coef": expansion.walker_coef(t_hot), "temperature": t_hot,
                     "seed": seed * 101 + k} for k, lam in enumerate(0.5 * (nodes + 1.0))]
    ordered, disordered = map_tasks(_scan_task, tasks, 1, pool)
    means = map_tasks(_lambda_task, lambda_tasks, 1, pool)
    n_b = round(x * n_sites)
    ln_binomial = math.lgamma(n_sites + 1) - math.lgamma(n_b + 1) - math.lgamma(n_sites - n_b + 1)
    beta_f_hot = -ln_binomial + 1.0 / (KB_EV * t_hot) * 0.5 * float(np.dot(weights, means))
    perfect, variants = ordered_cell(x, repeat)
    phi = ce.features(perfect[None, :], fs, (repeat,) * 3)[0]
    beta_f_cold = 1.0 / (KB_EV * cold_K) * float(phi @ expansion.walker_coef(cold_K)) - math.log(variants)
    ordered.beta_f = integrate_branch(ordered, beta_f_cold, "cold")
    disordered.beta_f = integrate_branch(disordered, beta_f_hot, "hot")
    result = OrderDisorder(x, ordered, disordered, beta_f_hot, beta_f_cold)
    result.t_od = od_temperature(result)
    return result


def falling_crossing(T: np.ndarray, eta: np.ndarray, level: float):
    """The temperature of the first fall of eta through ``level`` with increasing T (linear interpolation), or None."""

    for k in range(len(T) - 1):
        if eta[k] >= level > eta[k + 1]:
            return float(T[k] + (eta[k] - level) * (T[k + 1] - T[k]) / (eta[k] - eta[k + 1]))
    return None


def od_midpoint(result: OrderDisorder) -> dict:
    """T_od as the mean of the temperatures where the heating and cooling branches' block order parameters cross the
    level halfway between the ordered (heating, lowest T) and disordered (both branches, highest T) values.

    One crossing counts alone when the other branch never crosses; the hysteresis is half their difference."""

    o, d = result.ordered, result.disordered
    high = 0.5 * (o.eta[-1] + d.eta[-1])
    low = o.eta[0]
    level = 0.5 * (low + high)
    if low - high < 0.2:
        return {"level": float(level), "T_od": None, "heating": None, "cooling": None, "hysteresis": None}
    heating = falling_crossing(o.temperatures_K, o.eta, level)
    cooling = falling_crossing(d.temperatures_K, d.eta, level)
    found = [t for t in (heating, cooling) if t is not None]
    return {"level": float(level), "T_od": float(np.mean(found)) if found else None, "heating": heating,
            "cooling": cooling, "hysteresis": None if len(found) < 2 else 0.5 * abs(heating - cooling)}


def branch_validity(result: OrderDisorder):
    """(common temperatures, their index in the ordered and in the disordered branch, valid mask).

    Valid: the ordered branch is ordered (eta >= max(ETA_MIN_ORDERED, the midpoint)) and the disordered branch on its
    high-temperature plateau (eta within PLATEAU_BAND of its median over the upper third of the scan)."""

    o, d = result.ordered, result.disordered
    common = np.intersect1d(np.round(o.temperatures_K, 6), np.round(d.temperatures_K, 6))
    io, idd = (np.array([int(np.flatnonzero(np.isclose(b.temperatures_K, T))[0]) for T in common]) for b in (o, d))
    eta_mid = 0.5 * (o.eta[io].max() + d.eta[idd].min())
    plateau = float(np.median(d.eta[d.temperatures_K >= np.quantile(d.temperatures_K, 2.0 / 3.0)]))
    valid = (o.eta[io] >= max(ETA_MIN_ORDERED, eta_mid)) & (np.abs(d.eta[idd] - plateau) < PLATEAU_BAND)
    return common, io, idd, valid


def crossing_with_extrapolation(T: np.ndarray, delta_f: np.ndarray, valid: np.ndarray, max_steps: int = 3):
    """(T_od, kind): where delta_f = F_ord - F_dis (eV per cell) changes from negative to positive.

    ``kind``: "interpolated" between two valid points, "extrapolated" from the two valid points nearest to the change
    by at most ``max_steps`` grid spacings, or "none" (T_od None)."""

    idx = np.flatnonzero(valid)
    if idx.size < 2:
        return None, "none"
    for a, b in itertools.pairwise(idx):
        if delta_f[a] <= 0.0 < delta_f[b]:
            return float(T[a] + (T[b] - T[a]) * (-delta_f[a]) / (delta_f[b] - delta_f[a])), "interpolated"
    if delta_f[idx[0]] > 0.0:  # disordered more stable over the whole valid window
        a, b = idx[0], idx[1]
        nearest = T[a]
    elif delta_f[idx[-1]] <= 0.0:  # ordered more stable throughout
        a, b = idx[-2], idx[-1]
        nearest = T[b]
    else:
        return None, "none"
    slope = (delta_f[b] - delta_f[a]) / (T[b] - T[a])
    if slope <= 0.0:
        return None, "none"
    t = float(T[a] - delta_f[a] / slope)
    if abs(t - nearest) > max_steps * float(np.median(np.diff(T))):
        return None, "none"
    return t, "extrapolated"


def od_temperature(result: OrderDisorder) -> float | None:
    """Where the branches' free energies cross on their common valid temperatures; sets ``result.kind``."""

    common, io, idd, valid = branch_validity(result)
    delta_f = (result.ordered.beta_f[io] - result.disordered.beta_f[idd]) * KB_EV * common
    t, result.kind = crossing_with_extrapolation(common, delta_f, valid)
    return t
