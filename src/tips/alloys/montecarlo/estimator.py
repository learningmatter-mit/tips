"""Cell free energy F(n) and the equal-weight binodal from the flips of a Monte Carlo walk.

The walk's bias depends on n alone, so the configurations visited at fixed n are canonical samples of exp(-beta G).
The work of a flip proposal, accepted or rejected, is beta [G(to) - G(from)].  Bennett's acceptance ratio over the two
directions of every edge (n, n + 1) gives d f~ = -ln <exp(-beta dG)> (uniform site choice), and

    f(n) = beta F(n) = sum_{m < n} d f~(m) - ln C(N, n),    F(0) = 0,

the joint maximum-likelihood estimate on the chain of compositions.  The phases follow from ``phases.coexistence``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln, logsumexp

from .bar import bar
from .phases import Coexistence, coexistence

KB_EV_PER_K = 8.617333262e-5


def beta_of(temperature_K: float) -> float:
    return 1.0 / (KB_EV_PER_K * float(temperature_K))


def log_binomial(n_sites: int) -> np.ndarray:
    n = np.arange(n_sites + 1)
    return gammaln(n_sites + 1) - gammaln(n + 1) - gammaln(n_sites - n + 1)


def _coexistence(f: np.ndarray, merge_kT: float, min_barrier_kT: float) -> Coexistence:
    if not np.all(np.isfinite(f)):
        return Coexistence(math.nan, (math.nan, math.nan), math.nan, -1, (-1, -1), "incomplete")
    return coexistence(f, merge_kT=merge_kT, min_barrier_kT=min_barrier_kT)


@dataclass(frozen=True)
class FlipRecords:
    """Flip proposals, accepted or rejected: one row per proposal, or per ``count`` identical ones.

    ``from_id`` and ``to_id`` index the per-configuration free energies, ``n_to`` = ``n_from`` +- 1."""

    from_id: np.ndarray
    to_id: np.ndarray
    n_from: np.ndarray
    n_to: np.ndarray
    temperature_K: np.ndarray
    accepted: np.ndarray | None = None
    count: np.ndarray | None = None

    def __post_init__(self) -> None:
        size = np.asarray(self.from_id).shape[0]
        for name in ("from_id", "to_id", "n_from", "n_to"):
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=np.int64))
        temperature = np.asarray(self.temperature_K, dtype=float)
        if temperature.ndim == 0:
            temperature = np.full(size, float(temperature))
        object.__setattr__(self, "temperature_K", temperature)
        if self.accepted is not None:
            object.__setattr__(self, "accepted", np.asarray(self.accepted, dtype=bool))
        if self.count is not None:
            object.__setattr__(self, "count", np.asarray(self.count, dtype=float))
        for name in ("to_id", "n_from", "n_to", "temperature_K", "accepted", "count"):
            value = getattr(self, name)
            if value is not None and value.shape != (size,):
                raise ValueError(f"{name} must have one entry per record")
        if np.any(np.abs(self.n_to - self.n_from) != 1):
            raise ValueError("flip records change n by exactly one")

    def __len__(self) -> int:
        return int(self.from_id.shape[0])

    @property
    def weights(self) -> np.ndarray:
        return np.ones(len(self)) if self.count is None else self.count


@dataclass(frozen=True)
class EdgeTable:
    """Per-edge BAR results: entry e is the edge (e, e+1)."""

    delta: np.ndarray  # d f~ = beta [F~(e+1) - F~(e)]
    variance: np.ndarray
    size_forward: np.ndarray  # Kish effective sizes of the (reweighted) works
    size_reverse: np.ndarray
    method: tuple[str, ...]


@dataclass(frozen=True)
class Estimate:
    temperature_K: float
    n_sites: int
    f: np.ndarray  # beta F(n), F(0) = 0
    sigma_f: np.ndarray  # cumulative BAR standard error of f(n) - f(0) (independent samples)
    edges: EdgeTable
    coexistence: Coexistence
    ess_by_n: np.ndarray  # Kish ESS of the importance weights of the records leaving n
    ess_config: float  # overall ESS of those weights (normalized to mean one per composition)
    records_by_n: np.ndarray  # (weighted) number of records leaving n

    @property
    def free_energy_eV(self) -> np.ndarray:
        return self.f / beta_of(self.temperature_K)

    @property
    def dmu_eV(self) -> float:
        """Coexistence potential per A -> B flip (eV)."""

        return self.coexistence.mu / beta_of(self.temperature_K)


def _column(G, temperature_K: float | None, temperature_grid_K) -> np.ndarray:
    G = np.asarray(G, dtype=float)
    if G.ndim == 1:
        return G
    if G.ndim != 2 or temperature_grid_K is None or temperature_K is None:
        raise ValueError("a G table [configurations, temperatures] needs its temperature grid")
    grid = np.asarray(temperature_grid_K, dtype=float)
    hits = np.flatnonzero(np.isclose(grid, float(temperature_K)))
    if hits.size != 1:
        raise ValueError(f"temperature {temperature_K} K is not on the grid {grid}")
    return G[:, hits[0]]


def _sampling_temperature(records: FlipRecords, given: float | None) -> float:
    if given is not None:
        return float(given)
    temps = np.unique(records.temperature_K)
    if temps.size != 1:
        raise ValueError("records from several sampling temperatures: give one explicitly")
    return float(temps[0])


def record_works(G, records: FlipRecords, *, temperature_K: float, G_sampling=None,
                 sampling_temperature_K: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Dimensionless works beta [G(to) - G(from)] and log importance weights of the records."""

    G = np.asarray(G, dtype=float)
    beta = beta_of(temperature_K)
    works = beta * (G[records.to_id] - G[records.from_id])
    if G_sampling is None:
        return works, np.zeros(len(records))
    beta_s = beta_of(_sampling_temperature(records, sampling_temperature_K))
    Gs = np.asarray(G_sampling, dtype=float)
    return works, -(beta * G[records.from_id] - beta_s * Gs[records.from_id])


def _groups(records: FlipRecords, n_sites: int) -> np.ndarray:
    """Group of each record: 2 e for forward (e -> e+1), 2 e + 1 for reverse (e+1 -> e)."""

    edge = np.minimum(records.n_from, records.n_to)
    if edge.min(initial=0) < 0 or edge.max(initial=0) >= n_sites:
        raise ValueError("record compositions outside 0..N")
    return 2 * edge + (records.n_from > records.n_to)


def edge_table(records: FlipRecords, works: np.ndarray, log_w: np.ndarray,
               n_sites: int) -> EdgeTable:
    """BAR (or the one-way exponential average) on every edge of the chain 0..N."""

    groups = _groups(records, n_sites)
    order = np.argsort(groups, kind="stable")
    bounds = np.searchsorted(groups[order], np.arange(2 * n_sites + 1))
    counts = records.weights
    delta = np.full(n_sites, np.nan)
    variance = np.full(n_sites, np.inf)
    size_f = np.zeros(n_sites)
    size_r = np.zeros(n_sites)
    methods = []
    for e in range(n_sites):
        rows_f = order[bounds[2 * e] : bounds[2 * e + 1]]
        rows_r = order[bounds[2 * e + 1] : bounds[2 * e + 2]]
        result = bar(
            works[rows_f], works[rows_r],
            forward_counts=counts[rows_f], reverse_counts=counts[rows_r],
            forward_log_weights=log_w[rows_f], reverse_log_weights=log_w[rows_r],
        )
        delta[e], variance[e] = result.delta, result.variance
        size_f[e], size_r[e] = result.size_forward, result.size_reverse
        methods.append(result.method)
    return EdgeTable(delta, variance, size_f, size_r, tuple(methods))


def chain_free_energy(edges: EdgeTable, n_sites: int) -> tuple[np.ndarray, np.ndarray]:
    """f(n) = sum of edge differences - ln C(N, n), and its cumulative standard error."""

    f_tilde = np.concatenate(([0.0], np.cumsum(edges.delta)))
    sigma = np.sqrt(np.concatenate(([0.0], np.cumsum(edges.variance))))
    return f_tilde - log_binomial(n_sites), sigma


def _kish_by_group(groups: np.ndarray, counts: np.ndarray, log_w: np.ndarray, n_groups: int):
    """Kish ESS, total count and per-group-normalized log weights (mean weight one per group)."""

    lc = np.log(np.maximum(counts, 1e-300))
    kish = np.zeros(n_groups)
    total = np.zeros(n_groups)
    normalized = np.empty_like(log_w)
    order = np.argsort(groups, kind="stable")
    bounds = np.searchsorted(groups[order], np.arange(n_groups + 1))
    for g in range(n_groups):
        rows = order[bounds[g] : bounds[g + 1]]
        if rows.size == 0:
            continue
        a = lc[rows] + log_w[rows]
        kish[g] = math.exp(2.0 * logsumexp(a) - logsumexp(lc[rows] + 2.0 * log_w[rows]))
        total[g] = counts[rows].sum()
        normalized[rows] = log_w[rows] - (logsumexp(a) - math.log(total[g]))
    return kish, total, normalized


def _overall_kish(counts: np.ndarray, normalized: np.ndarray) -> float:
    lc = np.log(np.maximum(counts, 1e-300))
    return math.exp(2.0 * logsumexp(lc + normalized) - logsumexp(lc + 2.0 * normalized))


def estimate(G, records: FlipRecords, *, n_sites: int, temperature_K: float,
             G_sampling=None, sampling_temperature_K: float | None = None,
             temperature_grid_K=None, merge_kT: float = 1.0,
             min_barrier_kT: float = 2.0) -> Estimate:
    """F(n) by BAR on every edge and the chain, and the equal-weight binodal.

    ``G`` holds one free energy per configuration (eV per cell) or a table [configurations, temperatures] on
    ``temperature_grid_K``.  Give ``G_sampling`` if the walk sampled another model: the works are then recomputed with
    ``G`` and the records' starting configurations carry the importance weights."""

    G_t = _column(G, temperature_K, temperature_grid_K)
    G_s = None
    if G_sampling is not None:
        sampling_temperature_K = _sampling_temperature(records, sampling_temperature_K)
        G_s = _column(G_sampling, sampling_temperature_K, temperature_grid_K)
    works, log_w = record_works(G_t, records, temperature_K=temperature_K, G_sampling=G_s,
                                sampling_temperature_K=sampling_temperature_K)
    edges = edge_table(records, works, log_w, n_sites)
    f, sigma = chain_free_energy(edges, n_sites)
    kish, total, normalized = _kish_by_group(records.n_from, records.weights, log_w, n_sites + 1)
    return Estimate(float(temperature_K), int(n_sites), f, sigma, edges,
                    _coexistence(f, merge_kT, min_barrier_kT), kish,
                    _overall_kish(records.weights, normalized), total)
