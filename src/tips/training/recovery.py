"""Gradient-spike guard and restore points."""

from __future__ import annotations

import collections
import copy
import math
import statistics
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor, nn

from .config import SPIKE_GUARD_MAX_CONSECUTIVE


class GradientSpikeGuard:
    """Decide from the gradient norm whether to skip an optimizer step.

    A norm is a spike if it is not finite or, after ``warmup`` accepted norms, above ``factor`` times the median of the
    last ``window`` accepted norms. More than ``max_consecutive`` spikes in a row raise.
    """

    def __init__(
        self,
        factor: float,
        *,
        window: int = 200,
        warmup: int = 50,
        max_consecutive: int = SPIKE_GUARD_MAX_CONSECUTIVE,
    ) -> None:
        if factor <= 1.0:
            raise ValueError("factor must exceed 1.")
        self.factor = float(factor)
        self.norms: collections.deque[float] = collections.deque(maxlen=int(window))
        self.warmup = int(warmup)
        self.max_consecutive = int(max_consecutive)
        self.consecutive = 0
        self.skipped = 0

    def skip(self, norm: float) -> bool:
        spike = not math.isfinite(norm) or (
            len(self.norms) >= self.warmup and norm > self.factor * statistics.median(self.norms)
        )
        if not spike:
            self.norms.append(float(norm))
            self.consecutive = 0
            return False
        self.consecutive += 1
        self.skipped += 1
        if self.consecutive > self.max_consecutive:
            raise FloatingPointError(
                f"{self.consecutive} consecutive gradient spikes (last norm {norm}); "
                "training diverged."
            )
        return True


def spike_guard_norm(gradient_norm: Tensor, *, synchronize: bool = False) -> float:
    """Gradient norm for the spike guard. ``synchronize`` takes the maximum over the ranks, so that all decide alike.

    A non-finite norm counts as +inf, because the maximum of NCCL drops NaN.
    """

    if not synchronize:
        return float(gradient_norm)
    norm = gradient_norm.detach().reshape(1).to(torch.float32)
    norm = torch.nan_to_num(norm, nan=math.inf, posinf=math.inf, neginf=math.inf)
    dist.all_reduce(norm, op=dist.ReduceOp.MAX)
    return float(norm)


@dataclass(frozen=True, slots=True)
class TrainingSnapshot:
    """In-memory copy of the training state at the start of a step."""

    step: int
    model: dict[str, Tensor]
    optimizer: dict[str, Any]


class SpikeRecovery:
    """Restore points for spike cascades (TrainingConfig.spike_recovery_*).

    ``observe`` runs at the start of every step. It takes a snapshot, which becomes the newest of two restore points
    after ``interval`` steps without a skip. ``skipped`` drops the pending snapshot on a skipped step. After
    ``consecutive`` skips in a row, ``restore`` loads the newest point and returns its step. The data stream goes on.
    If a second cascade comes before the restored point is confirmed again, the restore falls back to the older point.
    """

    def __init__(
        self,
        consecutive: int,
        interval: int,
        max_restores: int,
        *,
        restores: int = 0,
    ) -> None:
        if not 1 <= consecutive <= SPIKE_GUARD_MAX_CONSECUTIVE:
            raise ValueError(f"consecutive must lie in [1, {SPIKE_GUARD_MAX_CONSECUTIVE}].")
        if interval < 1 or max_restores < 0 or restores < 0:
            raise ValueError("interval must be positive and the restore counts nonnegative.")
        self.consecutive = int(consecutive)
        self.interval = int(interval)
        self.max_restores = int(max_restores)
        self.restores = int(restores)
        self.points: collections.deque[TrainingSnapshot] = collections.deque(maxlen=2)
        self.pending: TrainingSnapshot | None = None
        # Whether a point was confirmed since the last restore.
        self.renewed = True

    @staticmethod
    def snapshot(step: int, model: nn.Module, optimizer: torch.optim.Optimizer) -> TrainingSnapshot:
        return TrainingSnapshot(
            step=int(step),
            model={name: value.detach().clone() for name, value in model.state_dict().items()},
            optimizer=copy.deepcopy(optimizer.state_dict()),
        )

    def start(self, step: int, model: nn.Module, optimizer: torch.optim.Optimizer) -> None:
        """Make the state that a run starts or resumes from a restore point."""

        point = self.snapshot(step, model, optimizer)
        self.points.append(point)
        self.pending = point

    def observe(
        self, step: int, model: nn.Module, optimizer: torch.optim.Optimizer, guard: GradientSpikeGuard
    ) -> None:
        if self.pending is not None and step - self.pending.step >= self.interval:
            if not self.points or self.points[-1] is not self.pending:
                self.points.append(self.pending)
            self.renewed = True
            self.pending = None
        if self.pending is None and guard.consecutive == 0:
            self.pending = self.snapshot(step, model, optimizer)

    def skipped(self) -> None:
        self.pending = None

    def should_restore(self, guard: GradientSpikeGuard) -> bool:
        return (
            guard.consecutive >= self.consecutive
            and self.restores < self.max_restores
            and bool(self.points)
        )

    def restore(self, model: nn.Module, optimizer: torch.optim.Optimizer, guard: GradientSpikeGuard) -> int:
        if not self.renewed and len(self.points) > 1:
            self.points.pop()  # it led to a second cascade
        point = self.points[-1]
        # In place, so that the optimizer and DDP keep their references to the parameters.
        model.load_state_dict(point.model)
        # A copy: the optimizer updates its state tensors in place.
        optimizer.load_state_dict(copy.deepcopy(point.optimizer))
        guard.consecutive = 0
        self.pending = point
        self.renewed = False
        self.restores += 1
        return point.step
