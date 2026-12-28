"""Learning-rate and loss-weight schedules."""

from __future__ import annotations

import dataclasses
import itertools
import math
from collections.abc import Mapping, Sequence

from .config import LOSS_WEIGHT_GROUP_FIELDS, TrainingConfig


def learning_rate_at_step(
    step: int, *, base_learning_rate: float, warmup_steps: int, max_steps: int
) -> float:
    """Linear warmup followed by cosine decay to zero."""

    if step < 0 or max_steps < 1 or warmup_steps < 0 or warmup_steps >= max_steps:
        raise ValueError("Invalid schedule bounds.")
    if warmup_steps > 0 and step < warmup_steps:
        return base_learning_rate * float(step + 1) / float(warmup_steps)
    decay_steps = max_steps - warmup_steps
    progress = min(max(step - warmup_steps, 0), decay_steps) / decay_steps
    return base_learning_rate * 0.5 * (1.0 + math.cos(math.pi * progress))


def _piecewise_linear(knots: Sequence[tuple[float, float]], x: float) -> float:
    """Linear interpolation through ``knots`` (increasing x), constant beyond the end knots."""

    if x <= knots[0][0]:
        return knots[0][1]
    for (x0, y0), (x1, y1) in itertools.pairwise(knots):
        if x <= x1:
            if y0 == y1:
                return y0
            t = (x - x0) / (x1 - x0)
            return (1.0 - t) * y0 + t * y1  # exact at both knots
    return knots[-1][1]


def loss_weight_multipliers(
    schedules: Mapping[str, Sequence[tuple[float, float]]], step: int, max_steps: int
) -> dict[str, float]:
    """Multiplier of each scheduled loss group at ``step`` (TrainingConfig.loss_weight_schedules)."""

    if step < 0 or max_steps < 1:
        raise ValueError("Invalid schedule bounds.")
    progress = float(step) / float(max_steps)
    return {group: _piecewise_linear(knots, progress) for group, knots in schedules.items()}


def scheduled_training_weights(
    training: TrainingConfig, multipliers: Mapping[str, float]
) -> TrainingConfig:
    """``training`` with the weights of every scheduled group (LOSS_WEIGHT_GROUP_FIELDS) times its multiplier."""

    if not multipliers:
        return training
    changes = {
        name: float(getattr(training, name)) * float(multipliers[group])
        for group, names in LOSS_WEIGHT_GROUP_FIELDS.items()
        if group in multipliers
        for name in names
    }
    return dataclasses.replace(training, **changes)
