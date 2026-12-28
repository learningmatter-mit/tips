"""Distributed setup, batches on the device, the model call, and the JSONL log."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor, nn

from ..thermo import ThermoOutput
from .config import _jsonable
from .files import atomic_text


@dataclass(frozen=True, slots=True)
class DistributedContext:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    initialized_here: bool = False

    @property
    def is_primary(self) -> bool:
        return self.rank == 0


def initialize_distributed() -> DistributedContext:
    """Initialize NCCL from torchrun variables, or select one local device."""

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    initialized_here = False
    if world_size > 1:
        if not torch.cuda.is_available():
            raise RuntimeError("Distributed pretraining requires CUDA and the NCCL backend.")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl", init_method="env://", device_id=device)
            initialized_here = True
        if dist.get_backend() != "nccl":
            raise RuntimeError("Distributed pretraining must use NCCL.")
    elif torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    return DistributedContext(rank, local_rank, world_size, device, initialized_here)


def sum_over_ranks(*tensors: Tensor) -> int:
    """Sum the tensors over all ranks in place and return the world size."""

    if not (dist.is_available() and dist.is_initialized()):
        return 1
    for tensor in tensors:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return dist.get_world_size()


def move_batch(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device=device, non_blocking=True) if isinstance(value, Tensor) else value
        for key, value in batch.items()
    }


def predict_batch(
    model: nn.Module,
    batch: Mapping[str, Any],
    *,
    return_cold_equation_of_state: bool = False,
    return_static_isotherm: bool = False,
    return_coefficients: bool = False,
    return_response_diagnostics: bool = False,
) -> ThermoOutput | tuple[Any, ...]:
    """Model output of a batch, followed by the requested extras in the order of tips.model.ThermoModel.forward:
    cold EOS, static isotherm at the static nodes of the batch, coefficients, response diagnostics.
    """

    extra: dict[str, Any] = {}
    if return_response_diagnostics:
        extra["return_response_diagnostics"] = True
    if batch.get("reference_volume_A3") is not None:
        extra["reference_volume_A3"] = batch["reference_volume_A3"]
    if return_cold_equation_of_state:
        extra["return_cold_equation_of_state"] = True
    if return_static_isotherm:
        extra["static_node_pressure_GPa"] = batch["static_node_pressure_GPa"]
        extra["static_node_to_graph"] = batch["static_node_to_graph"]
    if return_coefficients:
        extra["return_coefficients"] = True
    if batch.get("query_mode") is not None:
        extra["query_mode"] = batch["query_mode"]
    return model(
        batch["node_embeddings"],
        batch["atomic_numbers"],
        batch["edge_index"],
        batch["edge_vectors_A"],
        batch["node_to_graph"],
        batch["query_temperature_K"],
        batch["query_pressure_GPa"],
        batch["query_to_graph"],
        **extra,
    )


def _split_output(output: ThermoOutput, count: int) -> tuple[ThermoOutput, ThermoOutput]:
    """The first ``count`` states of an output, and the others."""

    return (
        ThermoOutput(*(field[:count] for field in output)),
        ThermoOutput(*(field[count:] for field in output)),
    )


class JsonlLogger:
    """Append one JSON record with a time stamp per call."""

    def __init__(self, path: Path, enabled: bool = True) -> None:
        self.path = path
        self.enabled = enabled
        if enabled:
            path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, values: Mapping[str, Any]) -> None:
        if not self.enabled:
            return
        record = {"time_unix": time.time(), **values}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(_jsonable(record), sort_keys=True) + "\n")
            handle.flush()


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    atomic_text(path, json.dumps(_jsonable(value), indent=2, sort_keys=True) + "\n")


def _set_query_epoch(query_provider: Any | None, epoch: int) -> None:
    if query_provider is None:
        return
    setter = getattr(query_provider, "set_epoch", None)
    if setter is None or not callable(setter):
        raise TypeError("query_provider must expose a callable set_epoch(epoch) method.")
    setter(int(epoch))


def _query_diagnostics(query_provider: Any | None) -> dict[str, int]:
    if query_provider is None:
        return {}
    diagnostics = getattr(query_provider, "diagnostics", None)
    if diagnostics is None or not callable(diagnostics):
        return {}
    return {str(key): int(value) for key, value in diagnostics().items()}


def _distributed_query_diagnostics(
    query_provider: Any | None,
    context: DistributedContext,
) -> dict[str, int]:
    """Cumulative counters of the query provider, summed over the ranks."""

    local = _query_diagnostics(query_provider)
    if context.world_size == 1:
        return local
    gathered: list[dict[str, int] | None] = [None] * context.world_size
    dist.all_gather_object(gathered, local)
    keys = sorted({key for values in gathered if values is not None for key in values})
    return {
        key: sum(int(values.get(key, 0)) for values in gathered if values is not None)
        for key in keys
    }
