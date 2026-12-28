"""The Vinet fits of :mod:`tips.fit.cache.qha_source` for many states at once, bit for bit.

:func:`lmdif` repeats scipy's ``leastsq`` (MINPACK ``lmdif``) in its order of operations. The residuals use the numpy
functions of ``fit_vinet`` on the whole batch, and the MINPACK algebra is scalar numba code without fused
multiply-adds.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import math

import numpy as np
import numpy.typing as npt
from numba import njit

# MINPACK's machine constants (dpmpar) and the defaults of scipy.optimize.leastsq.
EPSMCH = 2.220446049250313e-16
DWARF = 2.2250738585072014e-308
RGIANT = 2.0**63.5
RDWARF = 0.5 / RGIANT
FTOL = 1.49012e-8
XTOL = 1.49012e-8
GTOL = 0.0
FACTOR = 100.0
N = 4  # parameters
MAXFEV = 200 * (N + 1)
FD_STEP = math.sqrt(EPSMCH)

# Python's ``**`` on floats calls pow of the C library, which differs from x * x in 0.09% of the cases, and fit_vinet
# squares a Python float.
_C_POW = ctypes.CDLL(ctypes.util.find_library("m")).pow
_C_POW.argtypes = (ctypes.c_double, ctypes.c_double)
_C_POW.restype = ctypes.c_double


@njit
def _libm_squares(values, out):
    for i in range(values.size):
        out[i] = _C_POW(values[i], 2.0)


def libm_square(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """``value**2`` of each element with pow of the C library."""

    flat = np.ascontiguousarray(values, dtype=np.float64).reshape(-1)
    out = np.empty_like(flat)
    _libm_squares(flat, out)
    return out.reshape(np.shape(values))


@njit(cache=True, inline="always")
def _fmax(a, b):
    """fmax of C, which ignores a NaN argument."""

    if math.isnan(a):
        return b
    if math.isnan(b):
        return a
    return max(b, a)


@njit(cache=True, inline="always")
def _fmin(a, b):
    """fmin of C, which ignores a NaN argument."""

    if math.isnan(a):
        return b
    if math.isnan(b):
        return a
    return min(b, a)


@njit(cache=True)
def _enorm(x, start, stop):
    count = stop - start
    s1 = 0.0
    s2 = 0.0
    s3 = 0.0
    x1max = 0.0
    x3max = 0.0
    agiant = RGIANT / count
    for i in range(start, stop):
        xabs = abs(x[i])
        if xabs <= RDWARF or xabs >= agiant:
            if xabs > RDWARF:
                if xabs > x1max:
                    ratio = x1max / xabs
                    s1 = 1.0 + s1 * (ratio * ratio)
                    x1max = xabs
                else:
                    ratio = xabs / x1max
                    s1 += ratio * ratio
            else:
                if xabs > x3max:
                    ratio = x3max / xabs
                    s3 = 1.0 + s3 * (ratio * ratio)
                    x3max = xabs
                elif xabs != 0.0:
                    ratio = xabs / x3max
                    s3 += ratio * ratio
        else:
            s2 += xabs * xabs
    if s1 != 0.0:
        return x1max * math.sqrt(s1 + (s2 / x1max) / x1max)
    if s2 != 0.0:
        if s2 >= x3max:
            return math.sqrt(s2 * (1.0 + (x3max / s2) * (x3max * s3)))
        return math.sqrt(x3max * ((s2 / x3max) + (x3max * s3)))
    return x3max * math.sqrt(s3)


def vinet_energy(
    volume: npt.NDArray[np.float64], parameters: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """``qha_source.vinet_energy`` at volumes [rows, nodes] for rows of ``[E0, B0, B', V0]``."""

    return residual(
        parameters, volume, np.zeros_like(volume), np.ones(volume.shape, dtype=np.bool_)
    )


@njit(cache=True)
def _qrfac(a, m, n, ipvt, rdiag, acnorm, wa):
    """MINPACK ``qrfac`` in place. ``a[j]`` is column j of the Jacobian."""

    for j in range(n):
        acnorm[j] = _enorm(a[j], 0, m)
        rdiag[j] = acnorm[j]
        wa[j] = rdiag[j]
        ipvt[j] = j
    for j in range(min(m, n)):
        kmax = j
        for k in range(j, n):
            if rdiag[k] > rdiag[kmax]:
                kmax = k
        if kmax != j:
            for i in range(m):
                temp = a[j, i]
                a[j, i] = a[kmax, i]
                a[kmax, i] = temp
            rdiag[kmax] = rdiag[j]
            wa[kmax] = wa[j]
            k = ipvt[j]
            ipvt[j] = ipvt[kmax]
            ipvt[kmax] = k
        ajnorm = _enorm(a[j], j, m)
        if ajnorm == 0.0:
            rdiag[j] = -ajnorm
            continue
        if a[j, j] < 0.0:
            ajnorm = -ajnorm
        for i in range(j, m):
            a[j, i] /= ajnorm
        a[j, j] += 1.0
        if j == n - 1:
            rdiag[j] = -ajnorm
            continue
        for k in range(j + 1, n):
            ssum = 0.0
            for i in range(j, m):
                ssum += a[j, i] * a[k, i]
            temp = ssum / a[j, j]
            for i in range(j, m):
                a[k, i] -= temp * a[j, i]
            if rdiag[k] != 0.0:
                temp = a[k, j] / rdiag[k]
                rdiag[k] *= math.sqrt(_fmax(0.0, 1.0 - temp * temp))
                ratio = rdiag[k] / wa[k]
                if 0.05 * (ratio * ratio) <= EPSMCH:
                    rdiag[k] = _enorm(a[k], j + 1, m)
                    wa[k] = rdiag[k]
        rdiag[j] = -ajnorm


@njit(cache=True)
def _qrsolv(n, r, ipvt, diag, qtb, x, sdiag, wa):
    """MINPACK ``qrsolv`` with R in the upper triangle of ``r``. The strict lower triangle receives S."""

    for j in range(n):
        for i in range(j, n):
            r[i, j] = r[j, i]
        x[j] = r[j, j]
        wa[j] = qtb[j]
    for j in range(n):
        l = ipvt[j]
        if diag[l] != 0.0:
            for k in range(j, n):
                sdiag[k] = 0.0
            sdiag[j] = diag[l]
            qtbpj = 0.0
            for k in range(j, n):
                if sdiag[k] != 0.0:
                    if abs(r[k, k]) < abs(sdiag[k]):
                        cotan = r[k, k] / sdiag[k]
                        sin = 0.5 / math.sqrt(0.25 + 0.25 * (cotan * cotan))
                        cos = sin * cotan
                    else:
                        tan = sdiag[k] / r[k, k]
                        cos = 0.5 / math.sqrt(0.25 + 0.25 * (tan * tan))
                        sin = cos * tan
                    r[k, k] *= cos
                    r[k, k] += sin * sdiag[k]
                    temp = cos * wa[k] + sin * qtbpj
                    qtbpj = -sin * wa[k] + cos * qtbpj
                    wa[k] = temp
                    for i in range(k + 1, n):
                        temp = cos * r[i, k] + sin * sdiag[i]
                        sdiag[i] = -sin * r[i, k] + cos * sdiag[i]
                        r[i, k] = temp
        sdiag[j] = r[j, j]
        r[j, j] = x[j]
    nsing = n
    for j in range(n):
        if sdiag[j] == 0.0 and nsing == n:
            nsing = j
        if nsing < n:
            wa[j] = 0.0
    for k in range(1, nsing + 1):
        j = nsing - k
        ssum = 0.0
        for i in range(j + 1, nsing):
            ssum += r[i, j] * wa[i]
        wa[j] = (wa[j] - ssum) / sdiag[j]
    for j in range(n):
        x[ipvt[j]] = wa[j]


@njit(cache=True)
def _lmpar(n, r, ipvt, diag, qtb, delta, par, x, sdiag, wa1, wa2):
    """MINPACK ``lmpar``. Returns the parameter and leaves the step, before its sign change, in ``x``."""

    nsing = n
    for j in range(n):
        wa1[j] = qtb[j]
        if r[j, j] == 0.0 and nsing == n:
            nsing = j
        if nsing < n:
            wa1[j] = 0.0
    for k in range(1, nsing + 1):
        j = nsing - k
        wa1[j] /= r[j, j]
        temp = wa1[j]
        for i in range(j):
            wa1[i] -= r[i, j] * temp
    for j in range(n):
        x[ipvt[j]] = wa1[j]
    iteration = 0
    for j in range(n):
        wa2[j] = diag[j] * x[j]
    dxnorm = _enorm(wa2, 0, n)
    fp = dxnorm - delta
    if fp <= 0.1 * delta:
        return 0.0
    parl = 0.0
    if nsing == n:
        for j in range(n):
            l = ipvt[j]
            wa1[j] = diag[l] * (wa2[l] / dxnorm)
        for j in range(n):
            ssum = 0.0
            for i in range(j):
                ssum += r[i, j] * wa1[i]
            wa1[j] = (wa1[j] - ssum) / r[j, j]
        temp = _enorm(wa1, 0, n)
        parl = ((fp / delta) / temp) / temp
    for j in range(n):
        ssum = 0.0
        for i in range(j + 1):
            ssum += r[i, j] * qtb[i]
        wa1[j] = ssum / diag[ipvt[j]]
    gnorm = _enorm(wa1, 0, n)
    paru = gnorm / delta
    if paru == 0.0:
        paru = DWARF / _fmin(delta, 0.1)
    par = _fmin(_fmax(par, parl), paru)
    if par == 0.0:
        par = gnorm / dxnorm
    while True:
        iteration += 1
        if par == 0.0:
            par = _fmax(DWARF, paru * 0.001)
        temp = math.sqrt(par)
        for j in range(n):
            wa1[j] = temp * diag[j]
        _qrsolv(n, r, ipvt, wa1, qtb, x, sdiag, wa2)
        for j in range(n):
            wa2[j] = diag[j] * x[j]
        dxnorm = _enorm(wa2, 0, n)
        temp = fp
        fp = dxnorm - delta
        if abs(fp) <= 0.1 * delta or (parl == 0.0 and fp <= temp < 0.0) or iteration == 10:
            return par
        for j in range(n):
            l = ipvt[j]
            wa1[j] = diag[l] * (wa2[l] / dxnorm)
        for j in range(n):
            wa1[j] /= sdiag[j]
            temp = wa1[j]
            for i in range(j + 1, n):
                wa1[i] -= r[i, j] * temp
        temp = _enorm(wa1, 0, n)
        parc = ((fp / delta) / temp) / temp
        if fp > 0.0:
            parl = _fmax(parl, par)
        if fp < 0.0:
            paru = _fmin(paru, par)
        par = _fmax(parl, par + parc)


def residual(
    parameters: npt.NDArray[np.float64],
    volume: npt.NDArray[np.float64],
    energy: npt.NDArray[np.float64],
    mask: npt.NDArray[np.bool_],
) -> npt.NDArray[np.float64]:
    """The residual of ``fit_vinet`` for rows of ``[E0, B0, B', V0]``, with 0 at masked nodes."""

    energy0, bulk, derivative, volume0 = (parameters[:, i : i + 1] for i in range(4))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        displacement = np.cbrt(volume / volume0)
        displacement = 1.0 - displacement
        eta = 1.5 * (derivative - 1.0)
        shape = eta * displacement
        exponential = np.exp(shape)
        shape = shape - 1.0
        shape = shape * exponential
        shape = 1.0 + shape
        shape = shape / libm_square(eta)
        for row in np.flatnonzero(np.abs(eta[:, 0]) < 1.0e-6).tolist():
            # fit_vinet has this series branch too.
            d = displacement[row]
            e = float(eta[row, 0])
            shape[row] = 0.5 * d**2 + e * d**3 / 3.0 + e**2 * d**4 / 8.0
        shape = ((9.0 * bulk) * volume0) * shape
        shape = energy0 + shape
        out = shape - energy
    return np.where(mask, out, 0.0)


@njit(cache=True)
def _norms(values, m):
    out = np.empty(values.shape[0])
    for k in range(values.shape[0]):
        out[k] = _enorm(values[k], 0, m)
    return out


@njit(cache=True)
def _jacobian_points(x, rows, points):
    for r in range(rows.size):
        k = rows[r]
        for j in range(N):
            for i in range(N):
                points[r * N + j, i] = x[k, i]
            temp = x[k, j]
            h = FD_STEP * abs(temp)
            if h == 0.0:
                h = FD_STEP
            points[r * N + j, j] = temp + h


@njit(cache=True)
def _outer(
    x,
    fvec,
    fpoints,
    slot,
    m,
    info,
    nfev,
    iteration,
    diag,
    xnorm,
    delta,
    fnorm,
    rmat,
    ipvt,
    qtf,
    gnorm,
    par,
    step,
    trial,
    pnorm,
    need,
):
    """Start an outer iteration where the Jacobian is new, and take the inner step of every running row."""

    a = np.empty((N, m))
    ip = np.empty(N, np.int64)
    rdiag = np.empty(N)
    acn = np.empty(N)
    wa = np.empty(N)
    wa3 = np.empty(N)
    wa4 = np.empty(m)
    xs = np.empty(N)
    sdiag = np.empty(N)
    wa1 = np.empty(N)
    wa2 = np.empty(N)
    for k in range(x.shape[0]):
        if info[k] != 0:
            continue
        if need[k]:
            s0 = slot[k] * N
            for j in range(N):
                temp = x[k, j]
                h = FD_STEP * abs(temp)
                if h == 0.0:
                    h = FD_STEP
                for i in range(m):
                    a[j, i] = (fpoints[s0 + j, i] - fvec[k, i]) / h
            nfev[k] += N
            _qrfac(a, m, N, ip, rdiag, acn, wa)
            if iteration[k] == 1:
                for j in range(N):
                    diag[k, j] = acn[j] if acn[j] != 0.0 else 1.0
                for j in range(N):
                    wa3[j] = diag[k, j] * x[k, j]
                xnorm[k] = _enorm(wa3, 0, N)
                delta[k] = FACTOR * xnorm[k]
                if delta[k] == 0.0:
                    delta[k] = FACTOR
            for i in range(m):
                wa4[i] = fvec[k, i]
            for j in range(N):
                if a[j, j] != 0.0:
                    ssum = 0.0
                    for i in range(j, m):
                        ssum += a[j, i] * wa4[i]
                    temp = -ssum / a[j, j]
                    for i in range(j, m):
                        wa4[i] += a[j, i] * temp
                a[j, j] = rdiag[j]
                qtf[k, j] = wa4[j]
            for i in range(N):
                for j in range(N):
                    rmat[k, i, j] = a[j, i] if i <= j else 0.0
                ipvt[k, i] = ip[i]
            g = 0.0
            if fnorm[k] != 0.0:
                for j in range(N):
                    l = ip[j]
                    if acn[l] != 0.0:
                        ssum = 0.0
                        for i in range(j + 1):
                            ssum += rmat[k, i, j] * (qtf[k, i] / fnorm[k])
                        g = _fmax(g, abs(ssum / acn[l]))
            gnorm[k] = g
            if g <= GTOL:
                info[k] = 4
                continue
            for j in range(N):
                diag[k, j] = _fmax(diag[k, j], acn[j])
        par[k] = _lmpar(N, rmat[k], ipvt[k], diag[k], qtf[k], delta[k], par[k], xs, sdiag, wa1, wa2)
        for j in range(N):
            step[k, j] = -xs[j]
            trial[k, j] = x[k, j] + step[k, j]
            wa3[j] = diag[k, j] * step[k, j]
        pnorm[k] = _enorm(wa3, 0, N)
        if iteration[k] == 1:
            delta[k] = _fmin(delta[k], pnorm[k])


@njit(cache=True)
def _inner(
    x,
    fvec,
    ftrial,
    m,
    info,
    nfev,
    fnorm,
    par,
    delta,
    pnorm,
    step,
    trial,
    rmat,
    ipvt,
    diag,
    xnorm,
    iteration,
    gnorm,
    need,
):
    """Judge the trial point of every running row: reductions, step bound, acceptance and convergence tests."""

    wa3 = np.empty(N)
    wa2 = np.empty(N)
    for k in range(x.shape[0]):
        if info[k] != 0:
            need[k] = False
            continue
        nfev[k] += 1
        fnorm1 = _enorm(ftrial[k], 0, m)
        if 0.1 * fnorm1 < fnorm[k]:
            ratio_f = fnorm1 / fnorm[k]
            actred = 1.0 - ratio_f * ratio_f
        else:
            actred = -1.0
        for i in range(N):
            wa3[i] = 0.0
        for j in range(N):
            temp = step[k, ipvt[k, j]]
            for i in range(j + 1):
                wa3[i] += rmat[k, i, j] * temp
        temp1 = _enorm(wa3, 0, N) / fnorm[k]
        temp2 = (math.sqrt(par[k]) * pnorm[k]) / fnorm[k]
        prered = temp1 * temp1 + temp2 * temp2 / 0.5
        dirder = -(temp1 * temp1 + temp2 * temp2)
        ratio = actred / prered if prered != 0.0 else 0.0
        if ratio <= 0.25:
            temp = (0.5 * dirder) / (dirder + 0.5 * actred) if actred < 0.0 else 0.5
            if 0.1 * fnorm1 >= fnorm[k] or temp < 0.1:
                temp = 0.1
            delta[k] = temp * _fmin(delta[k], pnorm[k] / 0.1)
            par[k] /= temp
        elif par[k] == 0.0 or ratio >= 0.75:
            delta[k] = pnorm[k] / 0.5
            par[k] *= 0.5
        success = ratio >= 0.0001
        if success:
            for j in range(N):
                x[k, j] = trial[k, j]
                wa2[j] = diag[k, j] * x[k, j]
            for i in range(m):
                fvec[k, i] = ftrial[k, i]
            xnorm[k] = _enorm(wa2, 0, N)
            fnorm[k] = fnorm1
            iteration[k] += 1
        outcome = 0
        if abs(actred) <= FTOL and prered <= FTOL and 0.5 * ratio <= 1.0:
            outcome = 1
        if delta[k] <= XTOL * xnorm[k]:
            outcome = 2
        if abs(actred) <= FTOL and prered <= FTOL and 0.5 * ratio <= 1.0 and outcome == 2:
            outcome = 3
        if outcome == 0:
            if nfev[k] >= MAXFEV:
                outcome = 5
            if abs(actred) <= EPSMCH and prered <= EPSMCH and 0.5 * ratio <= 1.0:
                outcome = 6
            if delta[k] <= EPSMCH * xnorm[k]:
                outcome = 7
            if gnorm[k] <= EPSMCH:
                outcome = 8
        info[k] = outcome
        need[k] = success


def lmdif(
    volume: npt.NDArray[np.float64],
    energy: npt.NDArray[np.float64],
    mask: npt.NDArray[np.bool_],
    x0: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """``leastsq`` fits from ``x0`` = ``[E0, B0, B', V0]`` to window volumes and energies [rows, nodes].

    ``mask`` marks the nodes of each window. Returns x and MINPACK's ``info``.
    """

    volume = np.ascontiguousarray(volume, dtype=np.float64)
    energy = np.ascontiguousarray(energy, dtype=np.float64)
    mask = np.ascontiguousarray(mask, dtype=np.bool_)
    rows, m = volume.shape
    out_x = np.array(x0, dtype=np.float64, copy=True)
    out_info = np.zeros(rows, np.int64)
    if rows == 0:
        return out_x, out_info
    index = np.arange(rows)
    x = out_x.copy()
    fvec = residual(x, volume, energy, mask)
    state = {
        "x": x,
        "fvec": fvec,
        "nfev": np.ones(rows, np.int64),
        "fnorm": _norms(fvec, m),
        "par": np.zeros(rows),
        "iteration": np.ones(rows, np.int64),
        "info": np.zeros(rows, np.int64),
        "need": np.ones(rows, np.bool_),
        "delta": np.zeros(rows),
        "xnorm": np.zeros(rows),
        "diag": np.zeros((rows, N)),
        "rmat": np.zeros((rows, N, N)),
        "ipvt": np.zeros((rows, N), np.int64),
        "qtf": np.zeros((rows, N)),
        "gnorm": np.zeros(rows),
        "step": np.zeros((rows, N)),
        "trial": np.zeros((rows, N)),
        "pnorm": np.zeros(rows),
        "volume": volume,
        "energy": energy,
        "mask": mask,
    }
    while index.size:
        s = state
        count = index.size
        jacobian_rows = np.flatnonzero(s["need"] & (s["info"] == 0))
        slot = np.zeros(count, np.int64)
        slot[jacobian_rows] = np.arange(jacobian_rows.size)
        points = np.empty((jacobian_rows.size * N, N))
        _jacobian_points(s["x"], jacobian_rows, points)
        repeat = np.repeat(jacobian_rows, N)
        fpoints = residual(points, s["volume"][repeat], s["energy"][repeat], s["mask"][repeat])
        _outer(
            s["x"],
            s["fvec"],
            fpoints,
            slot,
            m,
            s["info"],
            s["nfev"],
            s["iteration"],
            s["diag"],
            s["xnorm"],
            s["delta"],
            s["fnorm"],
            s["rmat"],
            s["ipvt"],
            s["qtf"],
            s["gnorm"],
            s["par"],
            s["step"],
            s["trial"],
            s["pnorm"],
            s["need"],
        )
        running = np.flatnonzero(s["info"] == 0)
        ftrial = np.zeros((count, m))
        ftrial[running] = residual(
            s["trial"][running], s["volume"][running], s["energy"][running], s["mask"][running]
        )
        _inner(
            s["x"],
            s["fvec"],
            ftrial,
            m,
            s["info"],
            s["nfev"],
            s["fnorm"],
            s["par"],
            s["delta"],
            s["pnorm"],
            s["step"],
            s["trial"],
            s["rmat"],
            s["ipvt"],
            s["diag"],
            s["xnorm"],
            s["iteration"],
            s["gnorm"],
            s["need"],
        )
        finished = s["info"] != 0
        done = int(finished.sum())
        if 2 * done > count:
            out_x[index[finished]] = s["x"][finished]
            out_info[index[finished]] = s["info"][finished]
            keep = ~finished
            index = index[keep]
            state = {name: value[keep] for name, value in s.items()}
    return out_x, out_info
