"""Optional fused PaiNN message step on the GPU. Triton is imported on first use, so CPU installations need none."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

import torch
from torch import Tensor, nn

BackendName = Literal["auto", "torch", "triton"]


class AccelerationUnavailable(RuntimeError):
    """The requested fused backend cannot run here."""


@dataclass(slots=True)
class AcceleratedMessageContext:
    """Edge layout and radial tables of a batch, shared by all message layers."""

    layout: Any
    radial_table: Tensor
    envelope_table: Tensor


@lru_cache(maxsize=1)
def _backend_symbols() -> tuple[type[Any], Any, Any]:
    try:
        from .kernels.painn_message import EdgeLayout, build_radial_tables, fused_message
    except Exception as error:  # Triton or the CUDA runtime may be absent
        raise AccelerationUnavailable("the optional fused message backend is unavailable") from error
    return EdgeLayout, build_radial_tables, fused_message


def accelerated_available(device: torch.device | str | None = None) -> bool:
    """Whether the fused backend can run on ``device``."""

    if device is not None and torch.device(device).type != "cuda":
        return False
    if not torch.cuda.is_available():
        return False
    try:
        _backend_symbols()
    except AccelerationUnavailable:
        return False
    return True


def resolve_backend(requested: BackendName, device: torch.device | str) -> Literal["torch", "triton"]:
    """The backend to use on ``device``. "auto" is "triton" where it can run."""

    if requested not in ("auto", "torch", "triton"):
        raise ValueError("backend must be 'auto', 'torch', or 'triton'")
    if requested == "torch":
        return "torch"
    if accelerated_available(device):
        return "triton"
    if requested == "triton":
        raise AccelerationUnavailable(f"the fused message backend cannot run on device {torch.device(device)}")
    return "torch"


def build_accelerated_context(
    edge_index: Tensor,
    edge_vectors: Tensor,
    n_nodes: int,
    radial_basis: nn.Module,
    *,
    cutoff: float,
    table_bins: int = 1024,
    dtype: torch.dtype = torch.float32,
) -> AcceleratedMessageContext:
    """Sort the edges of a batch by receiver and tabulate the radial basis on ``table_bins`` distances."""

    if edge_index.device.type != "cuda" or edge_vectors.device.type != "cuda":
        raise AccelerationUnavailable("the fused message backend requires CUDA tensors")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, edges]")
    if edge_vectors.shape != (edge_index.shape[1], 3):
        raise ValueError("edge_vectors must have shape [edges, 3]")
    if table_bins < 2:
        raise ValueError("table_bins must be at least 2")

    EdgeLayout, build_radial_tables, _ = _backend_symbols()
    order = torch.argsort(edge_index[1], stable=True)
    edges = edge_index.index_select(1, order).contiguous()
    vectors = edge_vectors.index_select(0, order).contiguous()
    distances = torch.linalg.vector_norm(vectors, dim=1)
    directions = vectors / distances.clamp_min(1.0e-12).unsqueeze(1)
    tables = build_radial_tables(radial_basis, float(cutoff), int(table_bins), edge_index.device, dtype=dtype)
    layout = EdgeLayout(
        edges,
        directions,
        distances,
        int(n_nodes),
        float(cutoff),
        int(table_bins),
        build_csc=torch.is_grad_enabled(),
        tables=tables,
    )
    return AcceleratedMessageContext(layout, *tables)


def accelerated_message(
    phi: Tensor, vectors: Tensor, radial_linear: nn.Linear, context: AcceleratedMessageContext
) -> tuple[Tensor, Tensor]:
    """Scalar and vector messages of a PaiNN block (kernels.painn_message.fused_message)."""

    _, _, fused_message = _backend_symbols()
    return fused_message(
        phi, vectors, radial_linear, context.layout, context.radial_table, context.envelope_table
    )


__all__ = [
    "AcceleratedMessageContext",
    "AccelerationUnavailable",
    "BackendName",
    "accelerated_available",
    "accelerated_message",
    "build_accelerated_context",
    "resolve_backend",
]
