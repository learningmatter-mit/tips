"""Batched matrix products for UMA's mixture-of-linear-experts (MoLE) layers.

In these layers every structure of a batch has its own weight matrix, mixed from the experts by its composition.
fairchem's PyTorch layer (``fairchem.core.models.uma.nn.mole.MOLE`` without merged experts) makes one small matrix
product per structure, which is slow for batches of many small cells. :class:`BatchedMOLE` groups the structures by
row count, pads each group to one block and makes one ``bmm`` per group. The products are the same up to the summation
order (float rounding).

:func:`install` swaps the layers of a model. It does so only when the installed fairchem version is in
``SUPPORTED_FAIRCHEM`` and the source of its layer has the recorded digest. Calls that the batched path does not cover
(one structure, activation-checkpoint chunks) run fairchem's forward.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import logging
import textwrap
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

logger = logging.getLogger(__name__)

# fairchem version -> SHA-256 of the source of MOLE.forward and its helper mole.interval_intersection.
SUPPORTED_FAIRCHEM: dict[str, str] = {
    "2.21.0": "615e5aaf919b140f80301f8fa31edbb0c6587e657fc8822d97dd3f732e0ed418",
}
# Structures whose row counts lie within this factor share one product.
SIZE_RATIO = 1.5
REQUIRED_GLOBALS = frozenset({"expert_mixing_coefficients", "mole_sizes", "ac_start_idx"})


def stock_digest() -> str | None:
    """The digest of the installed fairchem layer as in ``SUPPORTED_FAIRCHEM``, None when its source is unavailable."""

    try:
        from fairchem.core.models.uma.nn import mole

        parts = [textwrap.dedent(inspect.getsource(mole.MOLE.forward)),
                 textwrap.dedent(inspect.getsource(mole.interval_intersection))]
    except (ImportError, OSError, TypeError, AttributeError):
        return None
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def compatibility() -> str | None:
    """None when the installed fairchem is supported, else the reason it is not."""

    try:
        import fairchem.core
        from fairchem.core.models.uma.nn import mole
    except ImportError as error:
        return f"fairchem is not importable ({error})"
    version = getattr(fairchem.core, "__version__", None)
    if version not in SUPPORTED_FAIRCHEM:
        return f"fairchem {version} is not a supported version ({', '.join(SUPPORTED_FAIRCHEM)})"
    if stock_digest() != SUPPORTED_FAIRCHEM[version]:
        return f"the MoLE forward of fairchem {version} is not the supported source"
    try:
        fields = {field.name for field in dataclasses.fields(mole.MOLEGlobals)}
    except TypeError:
        fields = set()
    if not REQUIRED_GLOBALS <= fields:
        return f"MOLEGlobals lacks {sorted(REQUIRED_GLOBALS - fields)}"
    return None


@dataclasses.dataclass(frozen=True, slots=True)
class _Bucket:
    systems: Tensor  # structure indices [count]
    count: int
    width: int  # padded rows per structure
    gather: Tensor  # input row of each padded row [count * width], 0 for padding
    select: Tensor  # indices of the padded rows that are not padding


@dataclasses.dataclass(frozen=True, slots=True)
class _Plan:
    key: tuple[bytes, str]  # row counts and device
    rows: int  # total number of rows
    systems: int  # number of structures
    buckets: tuple[_Bucket, ...] = ()
    inverse: Tensor | None = None  # row of the concatenated bucket outputs for each input row

    @property
    def usable(self) -> bool:
        return bool(self.buckets)


def _build_plan(sizes: np.ndarray, device: torch.device, key: tuple[bytes, str]) -> _Plan:
    """The buckets for the row counts ``sizes``. No buckets with fewer than two nonempty structures."""

    sizes = sizes.astype(np.int64, copy=False)
    offsets = np.zeros(sizes.size + 1, dtype=np.int64)
    np.cumsum(sizes, out=offsets[1:])
    rows = int(offsets[-1])
    nonzero = np.flatnonzero(sizes > 0)
    if (sizes < 0).any() or nonzero.size < 2:
        return _Plan(key, rows, int(sizes.size))
    order = nonzero[np.argsort(sizes[nonzero], kind="stable")]
    ordered = sizes[order]
    buckets, destinations, first = [], [], 0
    while first < order.size:
        last = int(np.searchsorted(ordered, SIZE_RATIO * ordered[first], side="right"))
        members = order[first:last]
        width = int(ordered[last - 1])
        columns = np.arange(width, dtype=np.int64)
        valid = columns[None, :] < sizes[members][:, None]
        gather = np.where(valid, offsets[members][:, None] + columns[None, :], 0).reshape(-1)
        select = np.flatnonzero(valid.reshape(-1))
        destinations.append(gather[select])
        buckets.append(
            _Bucket(
                systems=torch.from_numpy(members.copy()).to(device),
                count=int(members.size),
                width=width,
                gather=torch.from_numpy(gather).to(device),
                select=torch.from_numpy(select).to(device),
            )
        )
        first = last
    destination = np.concatenate(destinations)
    inverse = np.empty(rows, dtype=np.int64)
    inverse[destination] = np.arange(rows, dtype=np.int64)
    return _Plan(key, rows, int(sizes.size), tuple(buckets), torch.from_numpy(inverse).to(device))


def _plan(layer: nn.Module, x: Tensor) -> _Plan | None:
    """The plan of this call, or None where fairchem's forward must run. Cached on the layers' shared MOLEGlobals."""

    tensors = layer.global_mole_tensors
    sizes = getattr(tensors, "mole_sizes", None)
    coefficients = getattr(tensors, "expert_mixing_coefficients", None)
    if (
        getattr(tensors, "ac_start_idx", 0) != 0
        or not isinstance(sizes, Tensor)
        or not isinstance(coefficients, Tensor)
        or sizes.ndim != 1
        or sizes.numel() < 2
        or coefficients.ndim != 2
        or coefficients.shape[0] < sizes.numel()
        or x.ndim < 2
        or x.shape[0] == 0
        or sizes.dtype.is_floating_point
    ):
        return None
    values = sizes.detach().cpu().numpy()
    key = (values.astype(np.int64).tobytes(), str(x.device))
    plan = getattr(tensors, "_tips_batched_plan", None)
    if plan is None or plan.key != key:
        plan = _build_plan(values, x.device, key)
        tensors._tips_batched_plan = plan
    if not plan.usable or plan.rows != x.shape[0]:
        return None
    return plan


def _batched_forward(layer: Any, x: Tensor, plan: _Plan) -> Tensor:
    """The matrix products of all structures, one ``bmm`` per bucket."""

    with torch.autocast(device_type=layer.weights.device.type, enabled=False):
        weights = torch.einsum(
            "eoi, be->boi", layer.weights, layer.global_mole_tensors.expert_mixing_coefficients
        )
    rows, features = x.shape[0], x.shape[-1]
    inner = x[0].numel() // features  # product of the middle dimensions
    outputs = weights.shape[1]
    flat = x.reshape(rows, inner * features)
    parts = []
    for bucket in plan.buckets:
        block = flat.index_select(0, bucket.gather).view(bucket.count, bucket.width * inner, features)
        matrices = weights.index_select(0, bucket.systems).transpose(1, 2)
        if layer.bias is None:
            product = torch.bmm(block, matrices)
        else:
            product = torch.baddbmm(layer.bias, block, matrices)
        parts.append(product.reshape(bucket.count * bucket.width, inner * outputs).index_select(0, bucket.select))
    result = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
    return result.index_select(0, plan.inverse).view(*x.shape[:-1], outputs)


_BATCHED_CLASS: type | None = None


def batched_class() -> type:
    """:class:`BatchedMOLE`, a subclass of fairchem's ``MOLE``, created on first use (importing fairchem is slow)."""

    global _BATCHED_CLASS
    if _BATCHED_CLASS is None:
        from fairchem.core.models.uma.nn.mole import MOLE

        class BatchedMOLE(MOLE):
            """fairchem's MoLE layer with batched products (see :mod:`tips.batched_mole`)."""

            def forward(self, x: Tensor) -> Tensor:
                plan = _plan(self, x)
                if plan is None:
                    return super().forward(x)
                return _batched_forward(self, x, plan)

        _BATCHED_CLASS = BatchedMOLE
    return _BATCHED_CLASS


def install(module: nn.Module) -> int:
    """Swap the MoLE layers of ``module`` to :class:`BatchedMOLE` if fairchem is supported. Returns their number."""

    reason = compatibility()
    if reason is not None:
        logger.warning("tips: stock MoLE layers kept (no batched products): %s", reason)
        return 0
    from fairchem.core.models.uma.nn.mole import MOLE

    batched = batched_class()
    count = 0
    for layer in module.modules():
        if type(layer) is MOLE:
            layer.__class__ = batched
            count += 1
    return count


def uninstall(module: nn.Module) -> int:
    """Swap the :class:`BatchedMOLE` layers of ``module`` back to fairchem's. Returns their number."""

    if _BATCHED_CLASS is None:
        return 0
    from fairchem.core.models.uma.nn.mole import MOLE

    count = 0
    for layer in module.modules():
        if type(layer) is _BATCHED_CLASS:
            layer.__class__ = MOLE
            count += 1
    return count


def installed(module: nn.Module) -> bool:
    """Whether ``module`` holds a :class:`BatchedMOLE` layer."""

    return _BATCHED_CLASS is not None and any(type(layer) is _BATCHED_CLASS for layer in module.modules())


__all__ = [
    "SIZE_RATIO",
    "SUPPORTED_FAIRCHEM",
    "batched_class",
    "compatibility",
    "install",
    "installed",
    "stock_digest",
    "uninstall",
]
