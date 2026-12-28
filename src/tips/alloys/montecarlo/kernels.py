"""Compiled (numba) Monte Carlo kernels on an fcc lattice.

The walkers sample E(sigma) = coef . phi(sigma), phi the features of a cluster expansion (expansion.ce) in the order
unlike pairs per shell, local Redlich-Kister sums, [triangle], [environment terms].  Changes of phi are computed
before the occupation changes; the per-site counts (B atoms in a neighborhood, unlike first neighbors) are updated with
them and restored when a move is rejected.  Every kernel seeds numba's generator with ``np.random.seed``.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numba as nb
import numpy as np


class WalkTables(NamedTuple):
    """The lattice as the kernels read it."""

    table: np.ndarray  # [N, sum z] neighbors, one entry per neighbor vector
    shell_of: np.ndarray  # shell of every column of ``table``
    nbhd: np.ndarray  # [N, 1 + z] the sites whose composition is a site's local composition
    first: np.ndarray  # [N, 12] first neighbors
    tri: np.ndarray  # [N, 24, 2] nearest-neighbor triangles, or [N, 0, 2] without the triangle term
    gtab: np.ndarray  # [order, size + 1] local Redlich-Kister terms g_k(c / size)
    env_power: int  # highest power of the environment terms, 0 without them


# ---------------------------------------------------------------- site pools


@nb.njit(cache=True)
def site_pools(occ):
    """(A sites, B sites, position of every site in its pool, number of A, number of B)."""

    n_sites = occ.shape[0]
    sites_a = np.empty(n_sites, dtype=np.int64)
    sites_b = np.empty(n_sites, dtype=np.int64)
    pos = np.empty(n_sites, dtype=np.int64)
    n_a = 0
    n_b = 0
    for i in range(n_sites):
        if occ[i] == 0:
            sites_a[n_a] = i
            pos[i] = n_a
            n_a += 1
        else:
            sites_b[n_b] = i
            pos[i] = n_b
            n_b += 1
    return sites_a, sites_b, pos, n_a, n_b


@nb.njit(cache=True)
def swap_in_pools(occ, sites_a, sites_b, pos, i, j):
    """Exchange the A site i and the B site j."""

    occ[i] = 1
    occ[j] = 0
    ki = pos[i]
    kj = pos[j]
    sites_a[ki] = j
    sites_b[kj] = i
    pos[j] = ki
    pos[i] = kj


@nb.njit(cache=True)
def move_between_pools(source, n_source, target, n_target, pos, site):
    """Move ``site`` from the end-compacted pool ``source`` to the end of ``target``."""

    k = pos[site]
    last = source[n_source - 1]
    source[k] = last
    pos[last] = k
    target[n_target] = site
    pos[site] = n_target


# ---------------------------------------------------------------- feature changes


@nb.njit(cache=True)
def _pair_shell_delta(occ, table, shell_of, site, out):
    """out[s] += change of the unlike pairs on shell s when ``site`` changes species."""

    s0 = occ[site]
    for c in range(table.shape[1]):
        out[shell_of[c]] += 1.0 if occ[table[site, c]] == s0 else -1.0


@nb.njit(cache=True)
def _local_k_shift(counts, nbhd, gtab, site, step, out, offset):
    """out[offset + k] += change of sum_i g_k(count_i / size) for a +-1 change at ``site``; updates the counts."""

    for c in range(nbhd.shape[1]):
        i = nbhd[site, c]
        for k in range(gtab.shape[0]):
            out[offset + k] += gtab[k, counts[i] + step] - gtab[k, counts[i]]
        counts[i] += step


@nb.njit(cache=True)
def _triangle_flip(occ, tri, site):
    """Change of the triangle sum when ``site`` changes species."""

    s = 1.0 - 2.0 * occ[site]
    total = 0.0
    for t in range(tri.shape[1]):
        total += (1.0 - 2.0 * occ[tri[site, t, 0]]) * (1.0 - 2.0 * occ[tri[site, t, 1]])
    return -2.0 * s * total


@nb.njit(cache=True)
def _env_shift(occ, first, u1, site, power, out, offset):
    """out[offset + 2 (m - 2) + species] += change of sum_{i of species} u_i^m (m = 2..power) when ``site`` changes
    species; updates the unlike-neighbor counts u1."""

    a = occ[site]
    z = first.shape[1]
    old = u1[site]
    new = z - old
    for m in range(2, power + 1):
        out[offset + 2 * (m - 2) + a] -= old**m
        out[offset + 2 * (m - 2) + 1 - a] += new**m
    u1[site] = new
    for c in range(z):
        j = first[site, c]
        step = 1 if occ[j] == a else -1
        for m in range(2, power + 1):
            out[offset + 2 * (m - 2) + occ[j]] += (u1[j] + step) ** m - u1[j] ** m
        u1[j] += step


@nb.njit(cache=True)
def env_unshift(occ, first, u1, site):
    """Undo the update of u1 for a rejected species change of ``site`` (occ[site] still the old species)."""

    a = occ[site]
    z = first.shape[1]
    u1[site] = z - u1[site]
    for c in range(z):
        j = first[site, c]
        u1[j] -= 1 if occ[j] == a else -1


@nb.njit(cache=True)
def initial_counts(occ, nbhd, first):
    """(B atoms in the neighborhood of every site, unlike first neighbors of every site)."""

    n_sites = occ.shape[0]
    counts = np.zeros(n_sites, dtype=np.int64)
    u1 = np.zeros(n_sites, dtype=np.int64)
    for i in range(n_sites):
        for c in range(nbhd.shape[1]):
            counts[i] += occ[nbhd[i, c]]
        for c in range(first.shape[1]):
            if occ[first[i, c]] != occ[i]:
                u1[i] += 1
    return counts, u1


@nb.njit(cache=True)
def _initial_features(occ, tables, counts, u1, n_feat):
    table, shell_of, _, _, tri, gtab, env_power = tables
    n_sites = occ.shape[0]
    n_shells = int(shell_of.max()) + 1
    phi = np.zeros(n_feat)
    for i in range(n_sites):
        for c in range(table.shape[1]):
            if occ[table[i, c]] != occ[i]:
                phi[shell_of[c]] += 0.5
        for k in range(gtab.shape[0]):
            phi[n_shells + k] += gtab[k, counts[i]]
    pos = n_shells + gtab.shape[0]
    if tri.shape[1] > 0:
        t3 = 0.0
        for i in range(n_sites):
            si = 1.0 - 2.0 * occ[i]
            for t in range(tri.shape[1]):
                t3 += si * (1.0 - 2.0 * occ[tri[i, t, 0]]) * (1.0 - 2.0 * occ[tri[i, t, 1]])
        phi[pos] = t3 / 3.0
        pos += 1
    for i in range(n_sites):
        for m in range(2, env_power + 1):
            phi[pos + 2 * (m - 2) + occ[i]] += u1[i] ** m
    return phi


@nb.njit(cache=True)
def _site_delta(occ, tables, counts, u1, site, step, dphi, n_shells):
    """Add to dphi the feature changes of a species change at ``site`` (step +1: A to B); updates counts and u1."""

    table, shell_of, nbhd, first, tri, gtab, env_power = tables
    _pair_shell_delta(occ, table, shell_of, site, dphi)
    _local_k_shift(counts, nbhd, gtab, site, step, dphi, n_shells)
    pos = n_shells + gtab.shape[0]
    if tri.shape[1] > 0:
        dphi[pos] += _triangle_flip(occ, tri, site)
        pos += 1
    if env_power >= 2:
        _env_shift(occ, first, u1, site, env_power, dphi, pos)


@nb.njit(cache=True)
def _swap_delta(occ, tables, counts, u1, i, j, dphi, n_shells):
    """Set dphi to the feature changes of exchanging the A site i and the B site j; updates counts and u1."""

    dphi[:] = 0.0
    _site_delta(occ, tables, counts, u1, i, 1, dphi, n_shells)
    occ[i] = 1
    _site_delta(occ, tables, counts, u1, j, -1, dphi, n_shells)
    occ[i] = 0


@nb.njit(cache=True)
def _undo_counts(counts, nbhd, site, step):
    for c in range(nbhd.shape[1]):
        counts[nbhd[site, c]] -= step


@nb.njit(cache=True)
def _undo_swap(occ, tables, counts, u1, i, j):
    """Restore counts and u1 after a rejected exchange of the A site i and the B site j."""

    _undo_counts(counts, tables.nbhd, j, -1)
    _undo_counts(counts, tables.nbhd, i, 1)
    if tables.env_power >= 2:
        occ[i] = 1
        env_unshift(occ, tables.first, u1, j)
        occ[i] = 0
        env_unshift(occ, tables.first, u1, i)


@nb.njit(cache=True)
def _dot(a, b):
    total = 0.0
    for f in range(a.shape[0]):
        total += a[f] * b[f]
    return total


# ---------------------------------------------------------------- walks


@nb.njit(cache=True)
def flip_ratio(n, n_sites, up):
    """Proposal ratio of a flip: (N - n) / (n + 1) for n -> n + 1, n / (N - n + 1) for n -> n - 1."""

    return (n_sites - n) / (n + 1.0) if up else n / (n_sites - n + 1.0)


@nb.njit(cache=True)
def window_walk(occ, tables, coef, beta, lo, hi, steps, swap_fraction, seed, bias, wl_f0, wl_t0, burn, stride, n_keep):
    """Flat-histogram walk in the compositions lo..hi (flips and swaps).

    ``bias`` (log weights on the window) is lowered at every visit by wl_f0 wl_t0 / (wl_t0 + t), in place.  Returns
    n_from, direction (1: up) and work (eV) of every flip proposal, the visits, and a reservoir of up to ``n_keep``
    feature samples per composition (every ``stride`` steps after ``burn``) with the number of samples offered."""

    np.random.seed(seed)
    n_sites = occ.shape[0]
    n_shells = int(tables.shell_of.max()) + 1
    n_feat = coef.shape[0]
    counts, u1 = initial_counts(occ, tables.nbhd, tables.first)
    phi = _initial_features(occ, tables, counts, u1, n_feat)
    sites_a, sites_b, pos, n_a, n_b = site_pools(occ)
    n = n_b
    width = hi - lo + 1
    rec_n = np.empty(steps, dtype=np.int32)
    rec_up = np.empty(steps, dtype=np.int8)
    rec_w = np.empty(steps, dtype=np.float64)
    m = 0
    visits = np.zeros(width, dtype=np.int64)
    res = np.full((width, n_keep, n_feat), np.nan)
    rcnt = np.zeros(width, dtype=np.int64)
    dphi = np.zeros(n_feat)
    for t in range(steps):
        if np.random.random() < swap_fraction:
            if 0 < n < n_sites:
                i = sites_a[np.random.randint(n_a)]
                j = sites_b[np.random.randint(n_b)]
                _swap_delta(occ, tables, counts, u1, i, j, dphi, n_shells)
                d = _dot(coef, dphi)
                if d <= 0.0 or np.random.random() < math.exp(-beta * d):
                    swap_in_pools(occ, sites_a, sites_b, pos, i, j)
                    phi += dphi
                else:
                    _undo_swap(occ, tables, counts, u1, i, j)
        else:
            up = np.random.random() < 0.5
            n_new = n + 1 if up else n - 1
            if lo <= n_new <= hi:
                site = sites_a[np.random.randint(n_a)] if up else sites_b[np.random.randint(n_b)]
                step = 1 if up else -1
                dphi[:] = 0.0
                _site_delta(occ, tables, counts, u1, site, step, dphi, n_shells)
                d = _dot(coef, dphi)
                rec_n[m] = n
                rec_up[m] = 1 if up else 0
                rec_w[m] = d
                m += 1
                log_acc = -beta * d + bias[n_new - lo] - bias[n - lo] + math.log(flip_ratio(n, n_sites, up))
                if log_acc >= 0.0 or np.random.random() < math.exp(log_acc):
                    if up:
                        move_between_pools(sites_a, n_a, sites_b, n_b, pos, site)
                    else:
                        move_between_pools(sites_b, n_b, sites_a, n_a, pos, site)
                    n_a -= step
                    n_b += step
                    occ[site] = 1 if up else 0
                    n = n_new
                    phi += dphi
                else:
                    _undo_counts(counts, tables.nbhd, site, step)
                    if tables.env_power >= 2:
                        env_unshift(occ, tables.first, u1, site)
        visits[n - lo] += 1
        bias[n - lo] -= wl_f0 * wl_t0 / (wl_t0 + t)
        if t >= burn and (t - burn) % stride == 0:
            w = n - lo
            r = rcnt[w] if rcnt[w] < n_keep else np.random.randint(rcnt[w] + 1)
            if r < n_keep:
                res[w, r] = phi
            rcnt[w] += 1
    return rec_n[:m], rec_up[:m], rec_w[:m], visits, res, rcnt


@nb.njit(cache=True)
def _block_eta(bcount, bsize, var_max):
    """Mean over blocks of sqrt(var_s(c_s) / var_max), c_s the B fraction on simple-cubic sublattice s of the block."""

    total = 0.0
    n_blocks = bcount.shape[0]
    for b in range(n_blocks):
        mean = 0.0
        for s in range(4):
            mean += bcount[b, s] / bsize[b, s]
        mean /= 4.0
        var = 0.0
        for s in range(4):
            d = bcount[b, s] / bsize[b, s] - mean
            var += d * d
        var /= 4.0
        r = var / var_max
        total += math.sqrt(r if r > 0.0 else 0.0)  # noqa: FURB136 (NaN -> 0)
    return total / n_blocks


@nb.njit(cache=True)
def canonical_walk(occ, tables, coef, beta, equilibrate, n_samples, stride, seed, sub, blk, n_blocks, var_max):
    """Swap Monte Carlo at fixed composition (in place): ``equilibrate`` attempts, then a sample every ``stride``.

    Returns the features [n_samples, p], the block order parameter eta of every sample and the acceptance.  eta (with
    the sublattice ``sub`` and block ``blk`` of every site) is 1 in a perfect L1_2 or L1_0 domain, near 0 when
    disordered and insensitive to antiphase domains; ``n_blocks`` = 0 skips it."""

    np.random.seed(seed)
    n_shells = int(tables.shell_of.max()) + 1
    n_feat = coef.shape[0]
    counts, u1 = initial_counts(occ, tables.nbhd, tables.first)
    phi = _initial_features(occ, tables, counts, u1, n_feat)
    bcount = np.zeros((n_blocks, 4))
    bsize = np.zeros((n_blocks, 4))
    if n_blocks:
        for i in range(occ.shape[0]):
            bsize[blk[i], sub[i]] += 1.0
            bcount[blk[i], sub[i]] += occ[i]
    a_sites = np.flatnonzero(occ == 0)
    b_sites = np.flatnonzero(occ == 1)
    samples = np.zeros((n_samples, n_feat))
    etas = np.zeros(n_samples)
    if a_sites.size == 0 or b_sites.size == 0:
        for k in range(n_samples):
            samples[k] = phi
        return samples, etas, 0.0
    dphi = np.zeros(n_feat)
    accepted = 0
    total = equilibrate + n_samples * stride
    k = 0
    for t in range(total):
        ka = np.random.randint(a_sites.size)
        kb = np.random.randint(b_sites.size)
        i = a_sites[ka]
        j = b_sites[kb]
        _swap_delta(occ, tables, counts, u1, i, j, dphi, n_shells)
        d = _dot(coef, dphi)
        if d <= 0.0 or np.random.random() < math.exp(-beta * d):
            occ[i] = 1
            occ[j] = 0
            a_sites[ka] = j
            b_sites[kb] = i
            if n_blocks:
                bcount[blk[i], sub[i]] += 1.0
                bcount[blk[j], sub[j]] -= 1.0
            phi += dphi
            accepted += 1
        else:
            _undo_swap(occ, tables, counts, u1, i, j)
        if t >= equilibrate and (t - equilibrate) % stride == stride - 1 and k < n_samples:
            samples[k] = phi
            if n_blocks:
                etas[k] = _block_eta(bcount, bsize, var_max)
            k += 1
    return samples, etas, accepted / total
