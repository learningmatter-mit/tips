"""The native CUDA core of microUMA behind a Python handle and an ASE calculator.

The core (``csrc/``, docs/native_build.md) takes a directed periodic neighbor graph as compressed sparse rows (CSR) and
returns the energy per atom, the forces and the virial. PyTorch owns the CUDA buffers and the stream. The graph is
built on the GPU if the optional NVIDIA packages are installed (:mod:`tips.microuma.neighbors`) and by ASE otherwise.
Only structures that are periodic in three dimensions are supported.
"""

from __future__ import annotations

import ctypes
import importlib.util
import math
import os
import threading
from contextlib import suppress
from pathlib import Path
from typing import Any, ClassVar, NamedTuple, Self

import numpy as np
import torch
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.neighborlist import neighbor_list

from .neighbors import NeighborOverflowError, build_nvidia_graph
from .pretrained import native_library_path, pretrained_model_path

_ABI_VERSION = 2
_STATUS_SUCCESS = 0
_INT32_MAX = np.iinfo(np.int32).max
_NEIGHBOR_BACKENDS = frozenset(("auto", "nvidia", "ase"))


class _CModelInfo(ctypes.Structure):
    _fields_ = [
        ("cutoff_angstrom", ctypes.c_float),
        ("max_atomic_number", ctypes.c_int32),
    ]


class _Graph(NamedTuple):
    """Edges ``source -> destination`` sorted by destination."""

    row_ptr: torch.Tensor
    source: torch.Tensor
    edge_vectors: torch.Tensor


def _device_index(device: int | str | torch.device) -> int:
    if isinstance(device, bool):
        raise TypeError("device must be a CUDA device index or device specifier")
    if isinstance(device, int):
        index = device
    else:
        parsed = torch.device(device)
        if parsed.type != "cuda":
            raise ValueError(f"native microUMA requires a CUDA device, got {parsed}")
        index = 0 if parsed.index is None else parsed.index
    if index < 0:
        raise ValueError("CUDA device index must be non-negative")
    return index


def _resolve_file(path: str | os.PathLike[str], label: str) -> Path:
    resolved = Path(path).expanduser().resolve(strict=True)
    if not resolved.is_file():
        raise ValueError(f"{label} must be a regular file: {resolved}")
    return resolved


def _nvidia_neighbors_installed() -> bool:
    """Whether the optional neighbor packages are installed (without importing them)."""

    return importlib.util.find_spec("nvalchemiops") is not None and importlib.util.find_spec("warp") is not None


def _load_library(path: Path) -> ctypes.CDLL:
    """The core library with the signatures of ``microuma_c_api.h``."""

    library = ctypes.CDLL(str(path))
    pointer, integer = ctypes.c_void_p, ctypes.c_int32
    signatures = {
        "microuma_abi_version": (ctypes.c_uint32, []),
        "microuma_create": (ctypes.c_int, [ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(pointer)]),
        "microuma_destroy": (None, [pointer]),
        "microuma_get_model_info": (ctypes.c_int, [pointer, ctypes.POINTER(_CModelInfo)]),
        "microuma_compute": (ctypes.c_int, [pointer, *[integer] * 3, *[pointer] * 8]),
        "microuma_last_error": (ctypes.c_char_p, [pointer]),
    }
    missing = [name for name in signatures if not hasattr(library, name)]
    if missing:
        raise RuntimeError(f"{path} lacks the functions {', '.join(missing)}")
    for name, (result, arguments) in signatures.items():
        function = getattr(library, name)
        function.restype, function.argtypes = result, arguments
    version = library.microuma_abi_version()
    if version != _ABI_VERSION:
        raise RuntimeError(f"native core ABI is {version}, expected {_ABI_VERSION}")
    return library


def _validated_geometry(atoms: Atoms) -> tuple[np.ndarray, np.ndarray, float]:
    """Positions and cell in single precision, and the cell volume [A^3]."""

    if len(atoms) < 1:
        raise ValueError("native microUMA cannot evaluate an empty structure")
    if not np.all(atoms.pbc):
        raise ValueError("native microUMA requires periodic boundaries in three dimensions")
    positions = np.asarray(atoms.positions, dtype=np.float32)
    cell = np.asarray(atoms.cell.array, dtype=np.float32)
    if not np.all(np.isfinite(positions)):
        raise ValueError("atomic positions must be finite")
    if not np.all(np.isfinite(cell)):
        raise ValueError("cell must be finite")
    volume = float(abs(np.linalg.det(cell.astype(np.float64))))
    if not math.isfinite(volume) or volume <= 0.0:
        raise ValueError("native microUMA stress requires a finite, nonzero cell volume")
    return positions, cell, volume


def _row_pointer(index: np.ndarray, natoms: int) -> np.ndarray:
    return np.concatenate(([0], np.cumsum(np.bincount(index, minlength=natoms), dtype=np.int64)))


def _ase_edges(
    atoms: Atoms, positions: np.ndarray, cell: np.ndarray, cutoff: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(center, neighbor, edge_vectors)`` sorted by center, in single precision and strictly inside the cutoff."""

    center, neighbor, lattice_shift = neighbor_list("ijS", atoms, cutoff, self_interaction=False)
    shift = np.asarray(lattice_shift, dtype=np.float32) @ cell
    edge_vectors = positions[neighbor] - positions[center] + shift
    inside = np.linalg.norm(edge_vectors, axis=1) < cutoff
    return center[inside], neighbor[inside], edge_vectors[inside]


class NativePotential:
    """A microUMA model on one CUDA device, from the core library and a native weights file.

    ``neighbor_backend`` is "nvidia", "ase", or "auto" for "nvidia" if it is installed. ``neighbor_allocation`` is the
    initial number of neighbors per atom of the NVIDIA backend, which grows when it is too small.
    """

    def __init__(
        self,
        core_path: str | os.PathLike[str],
        weights_path: str | os.PathLike[str],
        *,
        device: int | str | torch.device = 0,
        neighbor_backend: str = "auto",
        neighbor_allocation: int = 512,
    ) -> None:
        if neighbor_backend not in _NEIGHBOR_BACKENDS:
            raise ValueError(f"neighbor_backend must be 'auto', 'nvidia' or 'ase', got {neighbor_backend!r}")
        if (
            isinstance(neighbor_allocation, bool)
            or not isinstance(neighbor_allocation, int)
            or not 0 < neighbor_allocation <= _INT32_MAX
        ):
            raise ValueError("neighbor_allocation must be a positive int32 value")
        nvidia_available = neighbor_backend != "ase" and _nvidia_neighbors_installed()
        if neighbor_backend == "nvidia" and not nvidia_available:
            raise ImportError(
                "neighbor_backend='nvidia' requires the optional packages nvalchemi-toolkit-ops and warp-lang"
            )
        self.core_path = _resolve_file(core_path, "native core")
        self.weights_path = _resolve_file(weights_path, "native weights")
        self.device_index = _device_index(device)
        self.device = torch.device("cuda", self.device_index)
        self.neighbor_backend = neighbor_backend
        self.resolved_neighbor_backend = "nvidia" if nvidia_available else "ase"
        self.neighbor_allocation = neighbor_allocation
        self._lock = threading.RLock()
        self._context = ctypes.c_void_p()
        self._device_buffers: dict[str, torch.Tensor] = {}

        self._library = library = _load_library(self.core_path)
        try:
            status = library.microuma_create(
                os.fsencode(self.weights_path), self.device_index, ctypes.byref(self._context)
            )
            if status != _STATUS_SUCCESS:
                raise RuntimeError(f"microuma_create failed with status {status}: {self.last_error()}")
            info = _CModelInfo()
            library.microuma_get_model_info(self._context, ctypes.byref(info))
            self.cutoff = info.cutoff_angstrom
            self.max_atomic_number = info.max_atomic_number
        except BaseException:
            self.close()
            raise

    @property
    def closed(self) -> bool:
        return not bool(self._context.value)

    def last_error(self) -> str:
        """The last error message of the core."""

        message = self._library.microuma_last_error(self._context)
        return message.decode(errors="replace") if message else "no diagnostic"

    def _ensure_open(self) -> None:
        if self.closed:
            raise RuntimeError("native microUMA potential is closed")

    def close(self) -> None:
        """Free the model and the buffers. Further calls do nothing."""

        with self._lock:
            if self._context.value:
                self._library.microuma_destroy(self._context)
                self._context = ctypes.c_void_p()
            self._device_buffers.clear()

    def __enter__(self) -> Self:
        self._ensure_open()
        return self

    def __exit__(self, *exception: object) -> None:
        self.close()

    def __del__(self) -> None:
        with suppress(Exception):
            self.close()

    def _device_buffer(self, name: str, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        """A view of a buffer that is reused between calls and only grows."""

        required = math.prod(shape)
        buffer = self._device_buffers.get(name)
        if buffer is None or buffer.numel() < required:
            previous = 0 if buffer is None else buffer.numel()
            capacity = max(required, previous + previous // 8 + 64)
            buffer = torch.empty(capacity, dtype=dtype, device=self.device)
            self._device_buffers[name] = buffer
        return buffer[:required].view(shape)

    def _to_device(self, name: str, array: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        target = self._device_buffer(name, array.shape, dtype)
        target.copy_(torch.from_numpy(np.ascontiguousarray(array)))
        return target

    def _ase_graph(self, atoms: Atoms, positions: np.ndarray, cell: np.ndarray) -> _Graph:
        center, neighbor, edge_vectors = _ase_edges(atoms, positions, cell, self.cutoff)
        return _Graph(
            row_ptr=self._to_device("row_ptr", _row_pointer(center, len(atoms)), torch.int64),
            source=self._to_device("source", neighbor, torch.int32),
            edge_vectors=self._to_device("edge_vectors", edge_vectors, torch.float32),
        )

    def _nvidia_edges(self, positions: torch.Tensor, cell: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """:func:`build_nvidia_graph` with a ``neighbor_allocation`` that grows until every atom fits."""

        while True:
            try:
                return build_nvidia_graph(positions, cell, cutoff=self.cutoff, allocation=self.neighbor_allocation)
            except NeighborOverflowError as error:
                grown = max(error.degree + error.degree // 8 + 16, self.neighbor_allocation * 2)
                if grown > _INT32_MAX:
                    raise RuntimeError("neighbor_allocation exceeds int32") from error
                self.neighbor_allocation = grown

    def _nvidia_graph(self, positions: np.ndarray, cell: np.ndarray) -> _Graph:
        natoms = positions.shape[0]
        device_positions = self._to_device("positions", positions, torch.float32)
        device_cell = self._to_device("cell", cell.reshape(1, 3, 3), torch.float32)
        (centers, neighbors), edge_offsets = self._nvidia_edges(device_positions, device_cell)
        vectors = device_positions[neighbors] - device_positions[centers] + edge_offsets
        # Pairs at exactly the cutoff are excluded, as in _ase_edges.
        inside = torch.linalg.vector_norm(vectors, dim=1) < self.cutoff
        centers, neighbors, vectors = centers[inside], neighbors[inside], vectors[inside]

        source = self._device_buffer("source", tuple(neighbors.shape), torch.int32)
        source.copy_(neighbors)
        edge_vectors = self._device_buffer("edge_vectors", tuple(vectors.shape), torch.float32)
        edge_vectors.copy_(vectors)
        row_ptr = self._device_buffer("row_ptr", (natoms + 1,), torch.int64)
        row_ptr[0] = 0
        torch.cumsum(torch.bincount(centers, minlength=natoms), dim=0, out=row_ptr[1:])
        return _Graph(row_ptr=row_ptr, source=source, edge_vectors=edge_vectors)

    def _compute(self, z: torch.Tensor, graph: _Graph, outputs: tuple[torch.Tensor, ...]) -> None:
        """Run the core on the current CUDA stream and wait for it."""

        natoms, nedges = z.shape[0], graph.source.shape[0]
        if nedges > _INT32_MAX:
            raise ValueError("edge count exceeds the int32 limit of the native core")
        stream = torch.cuda.current_stream(self.device)
        status = self._library.microuma_compute(
            self._context,
            natoms,
            natoms,
            nedges,
            *(ctypes.c_void_p(tensor.data_ptr()) for tensor in (z, *graph, *outputs)),
            ctypes.c_void_p(stream.cuda_stream),
        )
        if status != _STATUS_SUCCESS:
            raise RuntimeError(f"microuma_compute failed with status {status}: {self.last_error()}")
        stream.synchronize()

    def evaluate(self, atoms: Atoms) -> dict[str, float | np.ndarray]:
        """Energies [eV], forces [eV/A], virial [eV] and stress [eV/A^3], Voigt order xx, yy, zz, yz, xz, xy."""

        self._ensure_open()
        natoms = len(atoms)
        numbers = np.asarray(atoms.numbers)
        if np.any(numbers < 1) or np.any(numbers > self.max_atomic_number):
            raise ValueError(f"atomic numbers must lie in [1, {self.max_atomic_number}]")
        positions, cell, volume = _validated_geometry(atoms)

        with self._lock:
            self._ensure_open()
            if not torch.cuda.is_available():
                raise RuntimeError("native microUMA evaluation requires an available CUDA device")
            with torch.cuda.device(self.device):
                z = self._to_device("z", numbers, torch.int32)
                if self.resolved_neighbor_backend == "nvidia":
                    graph = self._nvidia_graph(positions, cell)
                else:
                    graph = self._ase_graph(atoms, positions, cell)
                outputs = (
                    self._device_buffer("atomic_energy", (natoms,), torch.float32),
                    self._device_buffer("forces", (natoms, 3), torch.float32),
                    self._device_buffer("virial", (6,), torch.float32),
                )
                self._compute(z, graph, outputs)
                atomic_energies, forces, virial = (tensor.cpu().numpy().astype(np.float64) for tensor in outputs)

        energy = float(atomic_energies.sum(dtype=np.float64))
        stress = virial / volume
        if not (math.isfinite(energy) and np.all(np.isfinite(forces)) and np.all(np.isfinite(stress))):
            raise RuntimeError("native microUMA returned non-finite energy, forces, or stress")
        return {
            "energy": energy,
            "free_energy": energy,
            "atomic_energies": atomic_energies,
            "forces": forces,
            "virial": virial,
            "stress": stress,
        }


class NativeMicroUMACalculator(Calculator):
    """ASE calculator of a :class:`NativePotential`."""

    implemented_properties: ClassVar[list[str]] = ["energy", "free_energy", "forces", "stress"]

    def __init__(
        self,
        *,
        core_path: str | os.PathLike[str],
        weights_path: str | os.PathLike[str],
        device: int | str | torch.device = 0,
        neighbor_backend: str = "auto",
        neighbor_allocation: int = 512,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.potential = NativePotential(
            core_path,
            weights_path,
            device=device,
            neighbor_backend=neighbor_backend,
            neighbor_allocation=neighbor_allocation,
        )

    @classmethod
    def from_pretrained(cls, name: str = "omat-uma50", **kwargs: Any) -> NativeMicroUMACalculator:
        """The calculator of a model of ``models.json`` with the configured core library."""

        return cls(core_path=native_library_path(), weights_path=pretrained_model_path(name), **kwargs)

    @property
    def cutoff(self) -> float:
        return self.potential.cutoff

    @property
    def resolved_neighbor_backend(self) -> str:
        return self.potential.resolved_neighbor_backend

    @property
    def neighbor_allocation(self) -> int:
        return self.potential.neighbor_allocation

    def close(self) -> None:
        """Free the model and the buffers. Further calls do nothing."""

        self.potential.close()

    def __enter__(self) -> Self:
        if self.potential.closed:
            raise RuntimeError("native microUMA calculator is closed")
        return self

    def __exit__(self, *exception: object) -> None:
        self.close()

    def __del__(self) -> None:
        with suppress(Exception):
            self.close()

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes) -> None:
        super().calculate(atoms, properties, system_changes)
        unknown = set(properties) - set(self.implemented_properties)
        if unknown:
            raise ValueError(f"unsupported ASE properties: {sorted(unknown)}")
        prediction = self.potential.evaluate(self.atoms)
        self.results = {name: prediction[name] for name in self.implemented_properties}


__all__ = ["NativeMicroUMACalculator", "NativePotential"]
