"""Rollback of a training run after a lasting jump of its loss (TrainingConfig.loss_rollback).

After a sudden change of the trunk the loss can stay several times above its recent level, or the instability gate can
stop separating stable from unstable structures, for thousands of steps. LossRollback watches the key loss terms and
restores an earlier snapshot. The data stream goes on, so the batches after the snapshot come in another order.
"""

from __future__ import annotations

import collections
import copy
import math
import statistics
from dataclasses import dataclass
from typing import Any

from torch import Tensor, nn

KEY_TERMS = (
    "objective",
    "instability_gate_bce",
    "volume_A3_per_atom",
    "gibbs_residual_eV_per_atom",
)
# Mean gate of the unstable structures minus that of the stable ones.
GATE_GAP = "instability_gate_gap"
# Steps between snapshots, and snapshots kept.
SNAPSHOT_INTERVAL = 500
SNAPSHOTS = 3
# A key term has jumped when the median of its last RECENT values is at least RATIO times the median of the BASELINE
# values before them.
RECENT = 50
BASELINE = 1000
RATIO = 2.5
# From GATE_MIN_STEP on, the gate has collapsed when the median gate gap is below MIN_GATE_GAP.
MIN_GATE_GAP = 0.3
GATE_MIN_STEP = 5000
# Steps for which a condition must hold.
PERSIST = 50
# The restored snapshot is at least this many steps older than the onset.
MARGIN = 200
# Rollbacks before the run saves its state and stops.
MAX_ROLLBACKS = 2
# Exit status of a paused run (EX_TEMPFAIL).
PAUSE_EXIT_CODE = 75


class TrainingPaused(RuntimeError):
    """Raised after the last allowed rollback, when the state is saved in ``checkpoint``."""

    def __init__(self, step: int, checkpoint: str) -> None:
        super().__init__(
            f"training paused at step {step} after the allowed loss rollbacks; checkpoint {checkpoint}"
        )
        self.step = step
        self.checkpoint = checkpoint


@dataclass
class RollbackSnapshot:
    """Training state after a step, in CPU memory."""

    step: int
    model: dict[str, Tensor]
    optimizer: dict[str, Any]
    guard: tuple[list[float], int, int] | None
    history: dict[str, list[float]]


def _cpu_copy(state: Any) -> Any:
    if isinstance(state, Tensor):
        return state.detach().to("cpu", copy=True)
    if isinstance(state, dict):
        return {key: _cpu_copy(value) for key, value in state.items()}
    if isinstance(state, list):
        return [_cpu_copy(value) for value in state]
    if isinstance(state, tuple):
        return tuple(_cpu_copy(value) for value in state)
    return copy.deepcopy(state)


class LossRollback:
    """Detect a jump, keep snapshots and restore them.

    After a key term has jumped or the gate has collapsed for PERSIST steps, ``observe`` returns the trigger, and
    ``restore_point`` gives the newest snapshot at least MARGIN steps older than the onset. ``rollbacks`` counts the
    restores of the run.
    """

    def __init__(self, rollbacks: int = 0) -> None:
        self.rollbacks = int(rollbacks)
        self.history: dict[str, collections.deque[float]] = {
            name: collections.deque(maxlen=RECENT + BASELINE) for name in (*KEY_TERMS, GATE_GAP)
        }
        self.onsets: dict[str, int] = {}
        self.snapshots: collections.deque[RollbackSnapshot] = collections.deque(maxlen=SNAPSHOTS)

    def observe(self, step: int, values: dict[str, float]) -> dict[str, Any] | None:
        """Add the values of a step, and return the trigger once a condition has held long enough."""

        for name, value in values.items():
            if name in self.history and not math.isnan(value):
                self.history[name].append(float(value))
        trigger = None
        for name in KEY_TERMS:
            column = list(self.history[name])
            condition, ratio = False, None
            if len(column) >= RECENT + max(BASELINE // 2, 1):
                base = statistics.median(column[:-RECENT])
                recent = statistics.median(column[-RECENT:])
                if base > 0.0:
                    ratio = recent / base
                    condition = ratio >= RATIO
            trigger = self._persist(name, condition, step, {"ratio": ratio}) or trigger
        gaps = list(self.history[GATE_GAP])
        condition, gap = False, None
        if step >= GATE_MIN_STEP and len(gaps) >= RECENT:
            gap = statistics.median(gaps[-RECENT:])
            condition = gap < MIN_GATE_GAP
        trigger = self._persist(GATE_GAP, condition, step, {"gap": gap}) or trigger
        return trigger

    def _persist(self, name: str, condition: bool, step: int, detail: dict[str, Any]) -> dict[str, Any] | None:
        if not condition:
            self.onsets.pop(name, None)
            return None
        onset = self.onsets.setdefault(name, step)
        if step - onset < PERSIST:
            return None
        # The jump began within the recent window before the condition first held.
        return {"term": name, "onset_step": onset - RECENT, "trigger_step": step, **detail}

    def maybe_snapshot(self, step: int, model: nn.Module, optimizer: Any, guard: Any) -> bool:
        """Take a snapshot every SNAPSHOT_INTERVAL steps, unless a condition holds."""

        if step <= 0 or step % SNAPSHOT_INTERVAL != 0 or self.onsets:
            return False
        self.snapshots.append(
            RollbackSnapshot(
                step=int(step),
                model=_cpu_copy(model.state_dict()),
                optimizer=_cpu_copy(optimizer.state_dict()),
                guard=None if guard is None else (list(guard.norms), guard.skipped, guard.consecutive),
                history={name: list(values) for name, values in self.history.items()},
            )
        )
        return True

    def restore_point(self, onset_step: int) -> RollbackSnapshot | None:
        """The snapshot to restore, None if no rollback or no old enough snapshot is left."""

        if self.rollbacks >= MAX_ROLLBACKS:
            return None
        candidates = [s for s in self.snapshots if s.step <= onset_step - MARGIN]
        return candidates[-1] if candidates else None

    def restore(self, point: RollbackSnapshot, model: nn.Module, optimizer: Any, guard: Any) -> int:
        model.load_state_dict(point.model)
        optimizer.load_state_dict(point.optimizer)
        if guard is not None and point.guard is not None:
            norms, skipped, consecutive = point.guard
            guard.norms.clear()
            guard.norms.extend(norms)
            guard.skipped, guard.consecutive = skipped, consecutive
        for name, values in point.history.items():
            self.history[name].clear()
            self.history[name].extend(values)
        self.onsets.clear()
        # Later snapshots belong to the abandoned trajectory.
        while self.snapshots and self.snapshots[-1].step > point.step:
            self.snapshots.pop()
        self.rollbacks += 1
        return point.step
