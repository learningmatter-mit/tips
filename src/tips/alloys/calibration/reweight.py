"""Reweighted boundary observables of stored Monte Carlo samples, their derivatives and effective sample sizes.

A change dJ of an expansion's feature coefficients changes every stored configuration's energy by dJ . phi, so at fixed
composition n

    beta dF = -ln < exp(-beta dJ . phi) >,        ESS / K = (sum w)^2 / (K sum w^2),  w = exp(-beta dJ . phi).

The observables are differentiable functions of dJ (torch).  At dJ = 0 the gradients are the exact derivatives of the
Monte Carlo estimates, d beta F(n) / dJ = beta <phi>_n.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from tips.alloys.montecarlo.phases import coexistence, coexistence_torch

from .common import KB_EV


def ess_fraction(samples, dJ, beta: float) -> float:
    """ESS / K of reweighting ``samples`` by dJ (numpy)."""

    s = np.asarray(samples, dtype=float)
    if len(s) == 0:
        return 0.0
    e = -beta * (s @ np.asarray(dJ, dtype=float))
    w = np.exp(e - e.max())
    return float(w.sum() ** 2 / (len(w) * (w * w).sum()))


def _tensors(fh, device):
    """(samples [N + 1, K, p] zero-padded, mask [N + 1, K], f) of a FlatHistogram, cached on it for one device."""

    cached = getattr(fh, "_torch_cache", None)
    if cached is None or cached[0] != str(device):
        lengths = np.array([len(s) for s in fh.samples])
        S = np.zeros((lengths.size, lengths.max(), fh.coef.size))
        for n, s in enumerate(fh.samples):
            S[n, : len(s)] = s
        mask = np.arange(lengths.max()) < lengths[:, None]
        cached = fh._torch_cache = (str(device), torch.as_tensor(S, dtype=torch.float64, device=device),
                                    torch.as_tensor(mask, device=device),
                                    torch.as_tensor(fh.f, dtype=torch.float64, device=device))
    return cached[1:]


def reweighted_f(fh, dJ):
    """f(n) + beta dF(n) of a FlatHistogram under dJ [p]; dF at compositions without samples is linear in n between
    the sampled neighbors."""

    beta = 1.0 / (KB_EV * fh.temperature_K)
    S, M, f = _tensors(fh, dJ.device)
    counts = M.sum(dim=1)
    e = torch.where(M, -beta * (S @ dJ), torch.full_like(M, -math.inf, dtype=torch.float64))
    lse = torch.logsumexp(torch.where(M.any(dim=1, keepdim=True), e, torch.zeros_like(e)), dim=1)
    df = -(lse - torch.log(counts.clamp_min(1).to(torch.float64)))
    have = (counts > 0).cpu().numpy()
    if not have.all():
        idx = np.flatnonzero(have)
        rows = []
        for n in range(len(have)):
            k = int(np.searchsorted(idx, n))
            a, b = idx[max(k - 1, 0)], idx[min(k, idx.size - 1)]
            wa = 0.0 if a == b else (b - n) / (b - a)
            rows.append(df[n] if have[n] else wa * df[a] + (1.0 - wa) * df[b])
        df = torch.stack(rows)
    return f + df


def landscape_ess(fh, dJ) -> dict:
    """The probability-weighted mean of the ESS fraction over the compositions at the equal-weight potential of f, and
    its minimum over the compositions above 1% of the largest probability."""

    beta = 1.0 / (KB_EV * fh.temperature_K)
    dJ = np.asarray(dJ, dtype=float)
    ess = np.array([ess_fraction(s, dJ, beta) if len(s) else 0.0 for s in fh.samples])
    g = fh.f - coexistence(fh.f).mu * np.arange(fh.f.size)
    p = np.exp(-(g - g.min()))
    p /= p.sum()
    heavy = p > 0.01 * p.max()
    return {"mean": float((p * ess).sum()), "min_heavy": float(ess[heavy].min())}


def binodal_torch(fh, dJ):
    """The compositions (x_lo, x_hi) of the coexisting phases of the reweighted landscape (differentiable)."""

    f = reweighted_f(fh, dJ)
    return coexistence_torch(f, coexistence(f.detach().cpu().numpy()))[1:3]
