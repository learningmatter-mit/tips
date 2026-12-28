"""The regularizers of the experimental adapter fit that have a backward pass of their own."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from tips.model import spectral_log_scale

SPECTRAL_CACHE_BATCH = 512  # cache structures per step of --spectral-cache-l2


@dataclass
class Penalty:
    """One regularizer: the gradient of weight * value() is added at each step, and value() is logged under ``name``."""

    name: str
    weight: float
    value: Callable[[], torch.Tensor]

    def backward(self) -> float:
        value = self.value()
        (self.weight * value).backward()
        return float(value.detach())


def group_mean(values: torch.Tensor, group: torch.Tensor, n: int) -> torch.Tensor:
    """``[n]`` mean of ``values`` over the entries of each group."""

    counts = torch.bincount(group, minlength=n).to(values.dtype)
    return torch.zeros(n, device=values.device, dtype=values.dtype).index_add(0, group, values) / counts


def spectral_shift(raw: torch.Tensor, column: slice) -> torch.Tensor:
    """Each atom's local dln(theta) in units of 0.1."""

    return spectral_log_scale(raw[:, column][:, 0]) / 0.1


def pressure_pair_groups(inputs, pids) -> list[list[str]]:
    """The groups of two or more structures of ``pids`` with one reduced composition.  Structures with equal static
    energies (to 1 ueV/atom) are duplicates and count once."""

    groups: dict[tuple, dict[float, str]] = {}
    for pid in sorted(pids):
        i = inputs.index[pid]
        a0, a1 = int(inputs.node_ptr[i]), int(inputs.node_ptr[i + 1])
        counts = Counter(int(z) for z in inputs.atomic_numbers[a0:a1].tolist())
        divisor = math.gcd(*counts.values())
        key = tuple(sorted((z, n // divisor) for z, n in counts.items()))
        energy = round(float(inputs.static_per_atom[i]), 6)
        groups.setdefault(key, {}).setdefault(energy, pid)
    return [list(members.values()) for members in groups.values() if len(members) >= 2]


def pair_mean_square(values: torch.Tensor, member: torch.Tensor, n_groups: int) -> torch.Tensor:
    """The mean of (v_i - v_j)^2 over all pairs i < j of one group.  Per group the sum is n sum_i (v_i - mean)^2."""

    counts = torch.bincount(member, minlength=n_groups).to(values.dtype)
    deviation = values - group_mean(values, member, n_groups).index_select(0, member)
    pairs = (counts * (counts - 1.0) / 2.0).sum()
    return (counts.index_select(0, member) * deviation.square()).sum() / pairs


def pressure_pair_strength(rel: float, weights: dict, denominator: float, penalty0: float,
                           reference: float = 0.0) -> float:
    """The weight that makes the pressure-pair penalty ``rel`` times the cell-volume term at the start (which is
    weights["vcell"] / denominator), for a penalty of ``reference`` GPa^2, or ``penalty0`` when that is 0."""

    if "vcell" not in weights:
        raise ValueError("--pressure-pair-rel is relative to the cell-volume term (vcell in --loss-terms)")
    scale = reference if reference > 0 else penalty0
    if scale < 1e-6:
        raise ValueError("--pressure-pair-rel: the penalty is ~0 at the start; give its scale with --pressure-pair-ref")
    return rel * weights["vcell"] / denominator / scale


def fold_penalties(fit) -> list[Penalty]:
    """The penalties that the options of ``fit`` (fold_fit.FoldFit) turn on, in the order of their backward passes."""

    return [p for p in (_spectral_cache(fit), _pressure_pairs(fit)) if p is not None]


def _spectral_cache(fit) -> Penalty | None:
    """Mean square over the atoms of random cache structures of the local dln(theta) (units of 0.1)."""

    teacher, head, column = fit.teacher, fit.model.head, fit.spectral_column
    if column is None or fit.args.spectral_cache_l2 <= 0:
        return None
    rng = np.random.default_rng(fit.args.seed + 31)

    def value() -> torch.Tensor:
        index = rng.choice(len(teacher), size=min(SPECTRAL_CACHE_BATCH, len(teacher)), replace=False)
        features, coefficients, numbers, _ = teacher.batch(index)
        return spectral_shift(head.experimental_raw(features, coefficients, numbers), column).square().mean()

    return Penalty("spectral_cache", fit.args.spectral_cache_l2, value)


def _pressure_pairs(fit) -> Penalty | None:
    """Mean (p_i - p_j)^2 (GPa^2) of the pressure shift over the training structures' polymorph pairs."""

    args, head = fit.args, fit.model.head
    if args.pressure_pair_rel <= 0:
        return None
    if "pressure_shift" not in fit.adapter.columns:
        raise ValueError("--pressure-pair-rel needs the pressure shift")
    groups = pressure_pair_groups(fit.inputs, fit.train_pids)
    if not groups:
        raise ValueError("--pressure-pair-rel: no composition with two training structures")
    pids = [pid for group in groups for pid in group]
    member = torch.as_tensor(np.concatenate([np.full(len(g), j) for j, g in enumerate(groups)]), device=fit.device)

    def value() -> torch.Tensor:
        scalar, coefficients, numbers = fit.inputs.subset(pids)
        raw = head.experimental_raw(scalar, coefficients, numbers)
        p = head.experimental_pressure(coefficients._replace(experimental=raw))
        return pair_mean_square(p, member, len(groups))

    with torch.no_grad():
        start = float(value())
    strength = pressure_pair_strength(args.pressure_pair_rel, fit.weights, fit.denominator, start,
                                      args.pressure_pair_ref)
    fit.log({"event": "pressure_pair_setup", "fold": fit.label, "groups": len(groups), "structures": len(pids),
             "penalty0_GPa2": start, "reference_GPa2": args.pressure_pair_ref, "lambda": strength,
             "rel": args.pressure_pair_rel})
    return Penalty("pressure_pair_GPa2", strength, value)
