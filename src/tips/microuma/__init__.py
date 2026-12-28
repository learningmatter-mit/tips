"""microUMA, a compact interatomic potential distilled from UMA-S-1.1 on OMat24, for the molecular-dynamics labels.

An atom interacts with its neighbors within 6 A. Two implementations evaluate the same model:
:class:`MicroUMACalculator` in PyTorch, on CPU or GPU, and :class:`NativeMicroUMACalculator` with the CUDA core built
from ``csrc/`` (docs/native_build.md), which the LAMMPS plugin also uses.

``TIPS_MICROUMA_DIR`` names the directory of the model files (:mod:`tips.microuma.pretrained`). Imports are lazy, so
``import tips.microuma`` needs neither CUDA nor the model files.
"""

from __future__ import annotations

from typing import Any

_EXPORTS = {
    "MicroUMACalculator": "reference",
    "load_model": "reference",
    "evaluate": "reference",
    "NativeMicroUMACalculator": "native",
    "NativePotential": "native",
    "model_manifest": "pretrained",
    "native_library_path": "pretrained",
    "pretrained_model_path": "pretrained",
}


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'tips.microuma' has no attribute {name!r}")
    from importlib import import_module

    return getattr(import_module(f"tips.microuma.{module}"), name)


__all__ = [
    "MicroUMACalculator",
    "NativeMicroUMACalculator",
    "NativePotential",
    "evaluate",
    "load_model",
    "model_manifest",
    "native_library_path",
    "pretrained_model_path",
]
