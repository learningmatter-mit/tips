"""Training checkpoints: ``<base>.safetensors`` with all tensors and ``<base>.json`` with the metadata."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

from ..model import EXECUTION_FIELDS, ModelConfig
from .config import GIBBS_FIELD, ExperimentConfig, _jsonable
from .files import atomic_path
from .runtime import atomic_json

CHECKPOINT_FORMAT_VERSION = 2


def _checkpoint_paths(base: str | os.PathLike[str]) -> tuple[Path, Path]:
    path = Path(base)
    if path.is_dir():
        path = path / "last"
    if path.suffix in {".json", ".safetensors"}:
        path = path.with_suffix("")
    return path.with_suffix(".safetensors"), path.with_suffix(".json")


def save_checkpoint(
    base: str | os.PathLike[str],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    step: int,
    epoch: int,
    best_validation_metrics: Mapping[str, float],
    config: ExperimentConfig,
    spike_recovery_restores: int = 0,
    loss_rollbacks: int = 0,
) -> None:
    """Save the weights, the optimizer state and the training state, each file atomically."""

    tensor_path, metadata_path = _checkpoint_paths(base)
    tensors = {f"model.{name}": value.detach().cpu().contiguous() for name, value in model.state_dict().items()}
    optimizer_state = optimizer.state_dict()
    scalar_state: dict[str, dict[str, Any]] = {}
    for state_id, state_values in optimizer_state["state"].items():
        scalars: dict[str, Any] = {}
        for key, value in state_values.items():
            if isinstance(value, Tensor):
                tensors[f"optimizer.state.{state_id}.{key}"] = value.detach().cpu().contiguous()
            else:
                scalars[key] = _jsonable(value)
        scalar_state[str(state_id)] = scalars

    best_metrics = {str(name): float(value) for name, value in best_validation_metrics.items()}
    metadata = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "step": int(step),
        "epoch": int(epoch),
        "best_validation_metrics": best_metrics,
        "best_validation_gibbs_eV_per_atom": float(best_metrics.get(GIBBS_FIELD, math.inf)),
        "config": _jsonable(config),
        "optimizer": {
            "param_groups": _jsonable(optimizer_state["param_groups"]),
            "scalar_state": scalar_state,
        },
        "spike_recovery_restores": int(spike_recovery_restores),
        "loss_rollbacks": int(loss_rollbacks),
    }
    metadata_path.unlink(missing_ok=True)
    with atomic_path(tensor_path) as temporary_name:
        save_file(tensors, temporary_name)
    atomic_json(metadata_path, metadata)


@dataclass(frozen=True, slots=True)
class CheckpointState:
    """Training state of a checkpoint, apart from the weights and the optimizer."""

    step: int
    epoch: int
    best_validation_metrics: dict[str, float]
    learning_rate: float
    # Restores of SpikeRecovery and loss rollbacks of the run so far.
    spike_recovery_restores: int
    loss_rollbacks: int


def load_checkpoint(
    base: str | os.PathLike[str],
    model: nn.Module,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    device: torch.device | str = "cpu",
) -> CheckpointState:
    """Restore the weights of a checkpoint of save_checkpoint, and the state of ``optimizer`` for a resume."""

    tensor_path, metadata_path = _checkpoint_paths(base)
    with metadata_path.open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    if int(metadata.get("format_version", -1)) != CHECKPOINT_FORMAT_VERSION:
        raise ValueError("Unsupported checkpoint format.")
    config = metadata["config"]
    runtime_config = getattr(model, "config", None)
    if isinstance(runtime_config, ModelConfig):
        saved, runtime = (
            {name: value for name, value in fields.items() if name not in EXECUTION_FIELDS}
            for fields in (config["model"], runtime_config.to_dict())
        )
        if saved != runtime:
            raise ValueError("Checkpoint model configuration does not match the runtime model.")
    tensors = load_file(str(tensor_path), device=str(device))
    prefix = "model."
    model.load_state_dict({key[len(prefix) :]: value for key, value in tensors.items() if key.startswith(prefix)})
    if optimizer is not None:
        description = metadata["optimizer"]
        state: dict[int, dict[str, Any]] = {
            int(state_id): dict(values) for state_id, values in description["scalar_state"].items()
        }
        marker = "optimizer.state."
        for key, value in tensors.items():
            if key.startswith(marker):
                state_id, state_key = key[len(marker) :].split(".", 1)
                state.setdefault(int(state_id), {})[state_key] = value
        optimizer.load_state_dict({"state": state, "param_groups": description["param_groups"]})
    metrics = {str(name): float(value) for name, value in metadata.get("best_validation_metrics", {}).items()}
    return CheckpointState(
        step=int(metadata["step"]),
        epoch=int(metadata["epoch"]),
        best_validation_metrics=metrics,
        learning_rate=float(config["optimizer"]["learning_rate"]),
        spike_recovery_restores=int(metadata.get("spike_recovery_restores", 0)),
        loss_rollbacks=int(metadata.get("loss_rollbacks", 0)),
    )


def _periodic_checkpoints(output_dir: Path) -> list[tuple[int, Path]]:
    """Steps and bases of the periodic checkpoints, sorted by step."""

    return sorted(
        (int(path.stem.removeprefix("periodic-step")), path.with_suffix(""))
        for path in output_dir.glob("periodic-step*.json")
    )


def _remove_checkpoint(base: Path) -> None:
    for suffix in (".safetensors", ".json"):
        Path(str(base) + suffix).unlink(missing_ok=True)


def _rotate_periodic_checkpoints(output_dir: Path, keep: int) -> None:
    """Keep the newest ``keep`` periodic checkpoints."""

    for _, base in _periodic_checkpoints(output_dir)[:-keep]:
        _remove_checkpoint(base)


def _drop_periodic_checkpoints(output_dir: Path, *, newer_than: int) -> list[str]:
    """Remove the periodic checkpoints after the step that a loss rollback restored."""

    dropped = []
    for step, base in _periodic_checkpoints(output_dir):
        if step > newer_than:
            _remove_checkpoint(base)
            dropped.append(base.name)
    return dropped
