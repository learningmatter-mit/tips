"""Bennett's acceptance ratio (BAR) and the exponential average between two states.

Works are dimensionless: W_F = beta (U_1 - U_0) sampled in state 0, W_R = beta (U_0 - U_1) in state 1, and the
estimates are of df = beta (F_1 - F_0).  Samples can carry frequency counts and log importance weights.  Weighted means
use count x weight and the sample sizes are Kish's (sum c w)^2 / sum c w^2.  BAR solves (Bennett 1976)

    n_F < f(M + W_F - df) >_F = n_R < f(-M + W_R + df) >_R ,   f(x) = 1 / (1 + e^x),   M = ln(n_F / n_R),

monotonic in df, so the root is unique.  The variance is the delta-method value for independent samples, which
correlated Markov-chain samples are not (compare independent runs).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp


@dataclass(frozen=True, slots=True)
class EdgeEstimate:
    """One free-energy difference df = beta (F_to - F_from) and how it was obtained."""

    delta: float
    variance: float
    size_forward: float
    size_reverse: float
    method: str  # "bar", "exp_forward" or "exp_reverse" (one direction only) or "none"


def _prepare(works, counts, log_weights) -> tuple[np.ndarray, np.ndarray, float]:
    """Finite works with positive counts, their ln(c w) and Kish's effective size."""

    works = np.asarray(works, dtype=float).reshape(-1)
    lc = np.zeros(works.shape)
    if counts is not None:
        counts = np.asarray(counts, dtype=float).reshape(-1)
        if counts.shape != works.shape or np.any(counts < 0):
            raise ValueError("counts must be nonnegative and match the works")
        with np.errstate(divide="ignore"):
            lc = np.log(counts)
    lw = np.zeros(works.shape)
    if log_weights is not None:
        lw = np.asarray(log_weights, dtype=float).reshape(-1)
        if lw.shape != works.shape or not np.all(np.isfinite(lw)):
            raise ValueError("log weights must be finite and match the works")
    keep = np.isfinite(lc)
    works, lc, lw = works[keep], lc[keep], lw[keep]
    if not np.all(np.isfinite(works)):
        raise ValueError("works must be finite")
    if works.size == 0:
        return works, lc + lw, 0.0
    size = float(np.exp(2.0 * logsumexp(lc + lw) - logsumexp(lc + 2.0 * lw)))
    return works, lc + lw, size


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, x)


def _bar_terms(df: float, wf, lwf, wr, lwr, m: float) -> tuple[float, float]:
    """ln <f(M + W_F - df)>_F and ln <f(-M + W_R + df)>_R (weighted means)."""

    log_f = logsumexp(lwf - _softplus(m + wf - df)) - logsumexp(lwf)
    log_r = logsumexp(lwr - _softplus(-m + wr + df)) - logsumexp(lwr)
    return float(log_f), float(log_r)


def _relative_variance(log_values: np.ndarray, lw: np.ndarray, size: float) -> float:
    """(<v^2>/<v>^2 - 1)/n for positive values v given as logs, weighted by exp(lw)."""

    lu = lw - logsumexp(lw)
    log_mean = logsumexp(lu + log_values)
    log_second = logsumexp(lu + 2.0 * log_values)
    return float(max(math.expm1(log_second - 2.0 * log_mean), 0.0) / size)


def exp_forward(works, counts=None, log_weights=None) -> EdgeEstimate:
    """Exponential average df = -ln <exp(-W_F)>_F (Zwanzig) from forward works only."""

    wf, lwf, size = _prepare(works, counts, log_weights)
    if size <= 0.0:
        return EdgeEstimate(math.nan, math.inf, 0.0, 0.0, "none")
    log_mean = logsumexp(lwf - wf) - logsumexp(lwf)
    return EdgeEstimate(float(-log_mean), _relative_variance(-wf, lwf, size), size, 0.0,
                        "exp_forward")


def exp_reverse(works, counts=None, log_weights=None) -> EdgeEstimate:
    """Exponential average df = +ln <exp(-W_R)>_R from reverse works only."""

    wr, lwr, size = _prepare(works, counts, log_weights)
    if size <= 0.0:
        return EdgeEstimate(math.nan, math.inf, 0.0, 0.0, "none")
    log_mean = logsumexp(lwr - wr) - logsumexp(lwr)
    return EdgeEstimate(float(log_mean), _relative_variance(-wr, lwr, size), 0.0, size,
                        "exp_reverse")


def bar(forward, reverse, *, forward_counts=None, reverse_counts=None,
        forward_log_weights=None, reverse_log_weights=None, xtol: float = 1e-12) -> EdgeEstimate:
    """Bennett's acceptance ratio from forward and reverse works (falls back to an exponential
    average when one direction has no samples)."""

    wf, lwf, nf = _prepare(forward, forward_counts, forward_log_weights)
    wr, lwr, nr = _prepare(reverse, reverse_counts, reverse_log_weights)
    if nf <= 0.0 and nr <= 0.0:
        return EdgeEstimate(math.nan, math.inf, 0.0, 0.0, "none")
    if nr <= 0.0:
        return exp_forward(forward, forward_counts, forward_log_weights)
    if nf <= 0.0:
        return exp_reverse(reverse, reverse_counts, reverse_log_weights)
    m = math.log(nf / nr)

    def psi(df: float) -> float:
        log_f, log_r = _bar_terms(df, wf, lwf, wr, lwr, m)
        return math.log(nf) + log_f - math.log(nr) - log_r

    guess_f = float(-(logsumexp(lwf - wf) - logsumexp(lwf)))
    guess_r = float(logsumexp(lwr - wr) - logsumexp(lwr))
    lo, hi = min(guess_f, guess_r) - 1.0, max(guess_f, guess_r) + 1.0
    width = hi - lo
    while psi(lo) > 0.0:
        lo -= width
        width *= 2.0
    width = hi - lo
    while psi(hi) < 0.0:
        hi += width
        width *= 2.0
    df = float(brentq(psi, lo, hi, xtol=xtol, rtol=4.0 * np.finfo(float).eps, maxiter=500))
    log_ff = -_softplus(m + wf - df)
    log_fr = -_softplus(-m + wr + df)
    variance = _relative_variance(log_ff, lwf, nf) + _relative_variance(log_fr, lwr, nr)
    return EdgeEstimate(df, variance, nf, nr, "bar")
