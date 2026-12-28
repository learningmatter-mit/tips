"""Small tensor helpers shared by the modules of the package."""

from __future__ import annotations

from functools import cache

import torch
from torch import Tensor


def working_dtype(*tensors: Tensor) -> torch.dtype:
    """float64 if any input is, else float32."""

    return torch.float64 if any(value.dtype == torch.float64 for value in tensors) else torch.float32


def in_working_dtype(first: Tensor, *others: Tensor) -> tuple[Tensor, ...]:
    """The tensors in their working dtype, on the device of the first."""

    dtype = working_dtype(first, *others)
    return first.to(dtype=dtype), *(value.to(device=first.device, dtype=dtype) for value in others)


def check_query_shapes(*values: Tensor) -> None:
    """Raise unless every tensor is one-dimensional and all have the same length."""

    if any(value.ndim != 1 for value in values):
        shapes = ", ".join(str(tuple(value.shape)) for value in values)
        raise ValueError(f"state queries must be one-dimensional; got {shapes}")
    if len({value.shape[0] for value in values}) != 1:
        raise ValueError("all state-query tensors must have the same length")


@cache
def device_constant(values: tuple[float, ...], device: torch.device, dtype: torch.dtype) -> Tensor:
    """Constant vector on a device, made once (each fresh host tensor would synchronize the GPU)."""

    return torch.tensor(values, dtype=torch.float64).to(dtype=dtype).to(device=device)


# The functions below replace the 0 / 0 of the inactive branch by 1, so that its derivatives stay finite.


def exprel(value: Tensor) -> Tensor:
    """``expm1(x) / x``, 1 at ``x = 0``."""

    small = value.abs() < 1.0e-4
    denominator = torch.where(small, torch.ones_like(value), value)
    quotient = torch.expm1(value) / denominator
    series = 1.0 + value * (0.5 + value * (1.0 / 6.0 + value * (1.0 / 24.0 + value / 120.0)))
    return torch.where(small, series, quotient)
