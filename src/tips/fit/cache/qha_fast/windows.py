"""Window fits, their checks and the interpolation of :mod:`tips.fit.cache.qha_source` for many states at once."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch

from tips.fit.cache import qha_exact
from tips.fit.cache.qha_source import (
    CENTRAL_FIT_HALF_WIDTH,
    EOS_MAX_REFERENCE_VOLUME_RATIO,
    EOS_MIN_BULK_MODULUS_GPA,
    GPA_PER_EV_A3,
    LABEL_QC_MAX_BULK_DERIVATIVE,
    LABEL_QC_NODE_CURVATURE_RATIO,
    central_residual_bound,
)

WINDOW = 2 * CENTRAL_FIT_HALF_WIDTH + 1
_RESIDUAL_BOUND = [math.inf] + [central_residual_bound(width) for width in range(1, WINDOW + 1)]


def _sqrt(values: torch.Tensor) -> torch.Tensor:
    """Correctly rounded square root. ``torch.sqrt`` differs from libm in 0.8% of the values."""

    return torch.from_numpy(np.sqrt(values.numpy()))


def _numpy_sum(values: torch.Tensor, width: torch.Tensor) -> torch.Tensor:
    """``np.add.reduce`` of the first ``width`` <= 9 entries of each row, in numpy's order of summation."""

    count = values.shape[1]
    zero = torch.zeros_like(values[:, 0])
    sequential = zero
    for i in range(count):
        sequential = torch.where(i < width, sequential + values[:, i], sequential)
    if count < 8:
        return sequential
    r = [values[:, i] for i in range(8)]
    pairwise = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
    for i in range(8, count):
        pairwise = torch.where(i < width, pairwise + values[:, i], pairwise)
    return torch.where(width >= 8, pairwise, sequential)


def _take(tensor: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    return tensor.gather(1, index[:, None])[:, 0]


def initial_guess(volume: torch.Tensor, energy: torch.Tensor, width: torch.Tensor) -> torch.Tensor:
    """``qha_source.vinet_initial_guess`` per row, of which the first ``width`` >= 3 entries are valid."""

    count = volume.shape[1]
    index = torch.arange(count)
    masked = torch.where(index[None, :] < width[:, None], energy, torch.full_like(energy, math.inf))
    lowest = torch.argmin(masked, dim=1)
    first = torch.clamp(torch.minimum(torch.clamp(lowest - 1, min=0), width - 3), min=0)
    v_low = _take(volume, lowest)
    e_low = _take(energy, lowest)
    x0, x1, x2 = (_take(volume, first + k) - v_low for k in range(3))
    y0, y1, y2 = (_take(energy, first + k) for k in range(3))
    slope = (y1 - y0) / (x1 - x0)
    curvature = ((y2 - y1) / (x2 - x1) - slope) / (x2 - x0)
    usable = torch.isfinite(curvature) & (curvature > 0.0)
    offset = 0.5 * (x0 + x1) - slope / (2.0 * curvature)
    lower = 0.8 * volume[:, 0] - v_low
    upper = 1.2 * _take(volume, torch.clamp(width - 1, min=0)) - v_low
    offset = torch.where(lower > offset, lower, offset)  # Python max(offset, lower)
    offset = torch.where(upper < offset, upper, offset)  # Python min(.., upper)
    minimum = (y0 + slope * (offset - x0)) + (curvature * (offset - x0)) * (offset - x1)
    v0 = v_low + offset
    b0 = (2.0 * curvature) * v0
    b0 = torch.where(1.0e-4 > b0, torch.full_like(b0, 1.0e-4), b0)  # Python max(b0, 1e-4)
    good = torch.stack((minimum, b0, torch.full_like(b0, 4.0), v0), dim=1)
    fallback = torch.stack(
        (e_low, torch.full_like(e_low, 0.1), torch.full_like(e_low, 4.0), v_low), dim=1
    )
    return torch.where(usable[:, None], good, fallback)


def node_bulk_modulus(
    volume: torch.Tensor, potential: torch.Tensor, count: torch.Tensor, volume0: torch.Tensor
) -> torch.Tensor:
    """``qha_source.node_bulk_modulus`` of the first ``count`` nodes of each row."""

    index = torch.arange(volume.shape[1])
    distance = (volume - volume0[:, None]).abs()
    distance = torch.where(
        index[None, :] < count[:, None], distance, torch.full_like(distance, math.inf)
    )
    node = torch.argmin(distance, dim=1)
    node = torch.minimum(torch.clamp(node, min=1), torch.clamp(count - 2, min=1))
    v0, v1, v2 = (_take(volume, node + k) for k in (-1, 0, 1))
    p0, p1, p2 = (_take(potential, node + k) for k in (-1, 0, 1))
    curvature = ((p2 - p1) / (v2 - v1) - (p1 - p0) / (v1 - v0)) / (0.5 * (v2 - v0))
    return torch.where(count >= 3, v1 * curvature, torch.full_like(curvature, math.nan))


class WindowFits(NamedTuple):
    """Fits of a batch of states, one per row."""

    valid: torch.Tensor  # passes every check
    finite: torch.Tensor  # valid with finite G, V and B
    parameters: torch.Tensor  # [rows, 4]: E0, B0 (eV/A^3), B', V0
    start: torch.Tensor  # first node of the window


def fit_windows(
    volume: torch.Tensor,
    potential: torch.Tensor,
    count: torch.Tensor,
    reference_volume: torch.Tensor,
    reference_energy: torch.Tensor,
    *,
    start: torch.Tensor | None = None,
) -> WindowFits:
    """``fit_vinet_central_with_diagnostics`` and the label checks for rows of node volumes and potentials [rows, nodes].

    ``count`` nodes of a row are valid. The window starts at ``start``, by default around the lowest node.
    """

    rows, nodes = volume.shape
    width = torch.clamp(count, max=WINDOW)
    if start is None:
        index = torch.arange(nodes)
        masked = torch.where(
            index[None, :] < count[:, None], potential, torch.full_like(potential, math.inf)
        )
        lowest = torch.argmin(masked, dim=1)
        start = torch.minimum(torch.clamp(lowest - (WINDOW // 2), min=0), count - width)
    offsets = torch.arange(WINDOW)
    window_index = torch.clamp(start[:, None] + offsets[None, :], max=nodes - 1)
    window_mask = offsets[None, :] < width[:, None]
    window_volume = torch.where(
        window_mask, volume.gather(1, window_index), torch.ones_like(volume[:, :1])
    )
    window_energy = torch.where(
        window_mask, potential.gather(1, window_index), torch.zeros_like(volume[:, :1])
    )
    fittable = width >= 4
    x0 = initial_guess(window_volume, window_energy, torch.clamp(width, min=3))
    x0 = torch.where(fittable[:, None], x0, torch.zeros_like(x0))
    order = torch.nonzero(fittable).flatten()
    parameters = torch.full((rows, 4), math.nan, dtype=volume.dtype)
    info = torch.zeros(rows, dtype=torch.long)
    if order.numel():
        windows = (window_volume[order], window_energy[order], window_mask[order], x0[order])
        fitted = qha_exact.lmdif(*(values.numpy() for values in windows))
        parameters[order], info[order] = (torch.from_numpy(values) for values in fitted)
    converged = fittable & (info >= 1) & (info <= 4) & torch.isfinite(parameters).all(dim=1)
    energy0, bulk, derivative, volume0 = parameters.unbind(1)
    model = torch.from_numpy(qha_exact.vinet_energy(window_volume.numpy(), parameters.numpy()))
    residual = torch.where(window_mask, model - window_energy, 0.0)
    rms = _sqrt(_numpy_sum(residual * residual, width) / width.to(volume.dtype))
    bound = torch.tensor(_RESIDUAL_BOUND, dtype=volume.dtype)[width]
    reference_ok = torch.isfinite(reference_volume) & (reference_volume > 0.0)
    ratio = torch.where(
        reference_ok, volume0 / reference_volume, torch.full_like(volume0, math.nan)
    )
    finite_values = torch.isfinite(
        torch.stack((energy0, volume0, bulk, derivative, rms, ratio), 1)
    ).all(1)
    bad = ~finite_values
    bad = bad | (rms > bound)
    bad = bad | (bulk * GPA_PER_EV_A3 < EOS_MIN_BULK_MODULUS_GPA)
    bad = (
        bad
        | (reference_volume <= 0.0)
        | (volume0 <= 0.0)
        | (ratio > EOS_MAX_REFERENCE_VOLUME_RATIO)
    )
    bad = bad | ~((derivative > 0.0) & (derivative <= LABEL_QC_MAX_BULK_DERIVATIVE))
    node_ratio = bulk / node_bulk_modulus(volume, potential, count, volume0)
    lower, upper = LABEL_QC_NODE_CURVATURE_RATIO
    bad = bad | ~((lower < node_ratio) & (node_ratio < upper))
    valid = converged & ~bad
    central = torch.stack((energy0 - reference_energy, volume0, bulk * GPA_PER_EV_A3), 1)
    finite = valid & torch.isfinite(central).all(1)
    return WindowFits(valid, finite, parameters, start)


def _dot3(weights: torch.Tensor, first, second, third) -> torch.Tensor:
    """``np.dot`` of three terms with the fused multiply-adds of BLAS, which ``torch.addcmul`` uses as well."""

    total = weights[:, 0] * first
    total = torch.addcmul(total, weights[:, 1], second)
    return torch.addcmul(total, weights[:, 2], third)


def interpolate_volume_property(
    volume: torch.Tensor, values: torch.Tensor, count: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    """``qha_source.interpolate_volume_property`` per row."""

    nodes = volume.shape[1]
    index = torch.arange(nodes)
    inside_mask = index[None, :] < count[:, None]
    padded = torch.where(inside_mask, volume, torch.full_like(volume, math.inf))
    last = count - 1
    v_first, v_last = volume[:, 0], _take(volume, last)
    inside = (v_first <= target) & (target <= v_last)
    j = torch.searchsorted(padded.contiguous(), target[:, None].contiguous(), right=True)[:, 0] - 1
    j = torch.clamp(j, min=0)
    j = torch.minimum(j, last)
    jn = torch.minimum(j + 1, last)
    xj, xn = _take(volume, j), _take(volume, jn)
    yj, yn = _take(values, j), _take(values, jn)
    slope = (yn - yj) / (xn - xj)
    interpolated = slope * (target - xj) + yj
    retry = slope * (target - xn) + yn
    interpolated = torch.where(torch.isnan(interpolated), retry, interpolated)
    interpolated = torch.where(torch.isnan(interpolated) & (yj == yn), yj, interpolated)
    interpolated = torch.where((j == last) | (xj == target), yj, interpolated)
    below = target < v_first
    first = torch.where(below, torch.zeros_like(last), last - 1)
    second = torch.where(below, torch.ones_like(last), last)
    vf, vs = _take(volume, first), _take(volume, second)
    pf, ps = _take(values, first), _take(values, second)
    extrapolated = pf + ((ps - pf) / (vs - vf)) * (target - vf)
    finite_inputs = (torch.isfinite(volume) | ~inside_mask).all(1) & (
        torch.isfinite(values) | ~inside_mask
    ).all(1)
    result = torch.where(inside, interpolated, extrapolated)
    return torch.where(finite_inputs & (count >= 2), result, torch.full_like(result, math.nan))
