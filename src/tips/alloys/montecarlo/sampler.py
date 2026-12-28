"""Flat-histogram walk over the composition n of a binary cell (flips and swaps).

The walk samples exp(-beta G(sigma) + b(n)) in a composition window [lo, hi]:

- swap (probability ``swap_fraction``): exchange a random A site and a random B site (fixed n),
  accepted with min(1, exp(-beta dG));
- flip: draw the direction n -> n + 1 or n -> n - 1 with probability 1/2, then a random site of
  the species that changes; accepted with

      min(1, exp(-beta dG + b(n') - b(n)) (N - n) / (n + 1))    for n -> n + 1,
      min(1, exp(-beta dG + b(n') - b(n)) n / (N - n + 1))      for n -> n - 1,

  A flip that would leave the window is rejected without being evaluated.

The distribution at fixed n is canonical for any bias b(n), so no estimator depends on it.  b is the walker's running
estimate of beta F(n) on the window (Bennett's ratio on its flips, a prior before any flips) plus a Wang-Landau term
that lowers b at every visit by f_0 t_0 / (t_0 + t), reset at each refresh (t_0: 50 steps per composition).
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass

import numpy as np

from .bar import bar
from .estimator import KB_EV_PER_K, log_binomial


@dataclass
class Proposal:
    """A trial configuration: ``delta_eV`` = G(new) - G(current) of the sampling free energy, ``payload`` the
    backend's data."""

    kind: str
    sites: tuple[int, ...]
    delta_eV: float
    payload: object = None


@dataclass
class WalkerSettings:
    temperature_K: float
    window: tuple[int, int]
    swap_fraction: float = 0.5
    wl_increment: float = 0.1  # kT, f_0 of the Wang-Landau term
    refresh_interval: int = 200  # steps between bias refreshes (0: never)
    max_refresh_works: int = 20_000  # works kept per edge and direction for the refreshes


@dataclass
class WalkerStats:
    steps: int = 0
    flips_proposed: int = 0
    flips_accepted: int = 0
    swaps_proposed: int = 0
    swaps_accepted: int = 0
    rejected_unevaluated: int = 0
    visits: np.ndarray | None = None  # steps spent at each n of the window
    window_crossings: int = 0  # passages from one end of the window to the other
    _last_end: int = 0


class FlatHistogramWalker:
    """One Markov chain over configurations and compositions.

    ``backend`` holds the configuration and evaluates proposals: ``n_sites``, ``occupation`` (0 = A, 1 = B),
    ``propose_flip(site)``, ``propose_swap(i, j)`` and ``accept(proposal)``.  ``recorder`` (optional) receives
    ``proposal(walker, proposal, n_from, n_to, accepted)`` and ``visit(walker)``."""

    def __init__(self, backend, settings: WalkerSettings, *, prior: np.ndarray | None = None,
                 seed: int = 0, recorder=None) -> None:
        self.backend = backend
        self.settings = settings
        self.recorder = recorder
        self.n_sites = int(backend.n_sites)
        lo, hi = (int(v) for v in settings.window)
        if not 0 <= lo < hi <= self.n_sites:
            raise ValueError("window must satisfy 0 <= lo < hi <= N")
        self.lo, self.hi = lo, hi
        occupation = np.asarray(backend.occupation, dtype=np.int8)
        self.n = int(occupation.sum())
        if not lo <= self.n <= hi:
            raise ValueError(f"the starting composition {self.n} lies outside the window {lo}..{hi}")
        self.beta = 1.0 / (KB_EV_PER_K * float(settings.temperature_K))
        self.sites = [[int(i) for i in np.flatnonzero(occupation == s)] for s in (0, 1)]
        self.position = np.empty(self.n_sites, dtype=np.int64)
        for s in (0, 1):
            for k, i in enumerate(self.sites[s]):
                self.position[i] = k
        self.species = occupation.copy()
        self.rng = random.Random(seed)
        bins = hi - lo + 1
        self.log_binomial = log_binomial(self.n_sites)
        if prior is None:  # ideal mixing: f(n) = -ln C(N, n)
            prior = -self.log_binomial[lo : hi + 1]
        prior = np.asarray(prior, dtype=float)
        if prior.shape != (bins,):
            raise ValueError("prior must give one value per composition of the window")
        self.prior = prior - prior[0]
        self.base = self.prior.copy()
        self.wl = np.zeros(bins)
        self.t0 = 50.0 * bins
        self.works: dict[tuple[int, int], list[float]] = {}
        self.stats = WalkerStats(visits=np.zeros(bins, dtype=np.int64))
        self.refreshes = 0

    def bias(self, n: int) -> float:
        return float(self.base[n - self.lo] + self.wl[n - self.lo])

    def wl_increment(self) -> float:
        return self.settings.wl_increment * self.t0 / (self.t0 + self.stats.steps)

    def refresh_bias(self) -> None:
        """Set the bias to the BAR estimate from the walker's flips (edges without flips keep the prior's step)."""

        base = np.zeros_like(self.base)
        for k, e in enumerate(range(self.lo, self.hi)):
            forward = self.works.get((e, e + 1), [])
            reverse = self.works.get((e + 1, e), [])
            if forward or reverse:
                result = bar(np.asarray(forward), np.asarray(reverse))
                step = result.delta - (self.log_binomial[e + 1] - self.log_binomial[e])
                if not math.isfinite(step):
                    step = self.prior[k + 1] - self.prior[k]
            else:
                step = self.prior[k + 1] - self.prior[k]
            base[k + 1] = base[k] + step
        self.base = base
        self.wl[:] = 0.0
        self.refreshes += 1

    def _random_site(self, species: int) -> int:
        pool = self.sites[species]
        return pool[int(self.rng.random() * len(pool))]

    def _move_site(self, site: int, new_species: int) -> None:
        old = 1 - new_species
        pool = self.sites[old]
        k = int(self.position[site])
        last = pool[-1]
        pool[k] = last
        self.position[last] = k
        pool.pop()
        self.sites[new_species].append(site)
        self.position[site] = len(self.sites[new_species]) - 1
        self.species[site] = new_species

    def _swap_sites(self, i: int, j: int) -> None:
        si, sj = int(self.species[i]), int(self.species[j])
        ki, kj = int(self.position[i]), int(self.position[j])
        self.sites[si][ki] = j
        self.sites[sj][kj] = i
        self.position[i], self.position[j] = kj, ki
        self.species[i], self.species[j] = sj, si

    def _finish(self, proposal: Proposal, n_from: int, n_to: int, accepted: bool) -> None:
        if self.recorder is not None:
            self.recorder.proposal(self, proposal, n_from, n_to, accepted)
        if accepted:
            self.backend.accept(proposal)

    def step(self) -> None:
        settings = self.settings
        rng = self.rng
        n = self.n
        if rng.random() < settings.swap_fraction:
            if 0 < n < self.n_sites:
                i = self._random_site(0)
                j = self._random_site(1)
                proposal = self.backend.propose_swap(i, j)
                self.stats.swaps_proposed += 1
                log_acc = -self.beta * proposal.delta_eV
                accepted = log_acc >= 0.0 or rng.random() < math.exp(log_acc)
                self._finish(proposal, n, n, accepted)
                if accepted:
                    self._swap_sites(i, j)
                    self.stats.swaps_accepted += 1
            else:
                self.stats.rejected_unevaluated += 1
        else:
            up = rng.random() < 0.5
            n_new = n + 1 if up else n - 1
            if n_new < self.lo or n_new > self.hi:
                self.stats.rejected_unevaluated += 1
            else:
                site = self._random_site(0 if up else 1)
                proposal = self.backend.propose_flip(site)
                self.stats.flips_proposed += 1
                ratio = (self.n_sites - n) / (n + 1) if up else n / (self.n_sites - n + 1)
                work = self.beta * proposal.delta_eV
                log_acc = -work + self.bias(n_new) - self.bias(n) + math.log(ratio)
                accepted = log_acc >= 0.0 or rng.random() < math.exp(log_acc)
                bucket = self.works.setdefault((n, n_new), [])
                if len(bucket) < settings.max_refresh_works:
                    bucket.append(work)
                self._finish(proposal, n, n_new, accepted)
                if accepted:
                    self._move_site(site, 1 if up else 0)
                    self.n = n_new
                    self.stats.flips_accepted += 1
        self._after_step()

    def _after_step(self) -> None:
        stats = self.stats
        k = self.n - self.lo
        self.wl[k] -= self.wl_increment()
        stats.visits[k] += 1
        if self.n == self.lo and stats._last_end == self.hi:
            stats.window_crossings += 1
        if self.n == self.hi and stats._last_end == self.lo:
            stats.window_crossings += 1
        if self.n in (self.lo, self.hi):
            stats._last_end = self.n
        stats.steps += 1
        interval = self.settings.refresh_interval
        if interval and stats.steps % interval == 0:
            self.refresh_bias()
        if self.recorder is not None:
            self.recorder.visit(self)

    def run(self, steps: int) -> None:
        for _ in range(int(steps)):
            self.step()

    def state_dict(self) -> dict:
        return {
            "n": self.n,
            "species": self.species.copy(),
            "sites": [list(self.sites[0]), list(self.sites[1])],
            "rng": self.rng.getstate(),
            "base": self.base.copy(),
            "wl": self.wl.copy(),
            "works": {k: list(v) for k, v in self.works.items()},
            "stats": copy.deepcopy(self.stats),
            "refreshes": self.refreshes,
        }

    def load_state_dict(self, state: dict) -> None:
        species = np.asarray(state["species"], dtype=np.int8)
        if not np.array_equal(species, np.asarray(self.backend.occupation, dtype=np.int8)):
            raise ValueError("the checkpoint's occupation does not match the backend's")
        self.n = int(state["n"])
        self.species = species.copy()
        # the pools' order decides which site a random draw picks: restore it exactly
        self.sites = [[int(i) for i in pool] for pool in state["sites"]]
        if any(sorted(self.sites[s]) != list(np.flatnonzero(species == s)) for s in (0, 1)):
            raise ValueError("the checkpoint's site pools do not match its occupation")
        for s in (0, 1):
            for k, i in enumerate(self.sites[s]):
                self.position[i] = k
        self.rng.setstate(state["rng"])
        self.base = np.asarray(state["base"], dtype=float).copy()
        self.wl = np.asarray(state["wl"], dtype=float).copy()
        self.works = {tuple(k): list(v) for k, v in state["works"].items()}
        self.stats = copy.deepcopy(state["stats"])
        self.refreshes = int(state["refreshes"])


def windows_for(n_sites: int, width: int, overlap: int) -> list[tuple[int, int]]:
    """Composition windows of ``width`` that tile 0..N and share ``overlap`` compositions with the next."""

    if width < 2 or not 1 <= overlap < width:
        raise ValueError("need width >= 2 and 1 <= overlap < width")
    windows = []
    lo = 0
    while True:
        hi = min(lo + width, n_sites)
        windows.append((lo, hi))
        if hi == n_sites:
            return windows
        lo = hi - overlap


def ideal_prior(n_sites: int, window: tuple[int, int], *, slope: float = 0.0) -> np.ndarray:
    """beta F(n) of an ideal solution on the window: -ln C(N, n) + slope n, slope = beta [G(pure B) - G(pure A)] / N."""

    lo, hi = window
    n = np.arange(lo, hi + 1)
    return -log_binomial(n_sites)[lo : hi + 1] + slope * n
