"""Model inputs from ASE structures, the same as in the training caches.

Per structure: the frozen foundation's final-layer embeddings with l <= 1 (prepare_cache), optionally followed along the
feature axis by the l <= 1 outputs of intermediate blocks (build_layer_sidecar), and along the component axis by the
final layer's l = 2 channels (build_l2_sidecar). Then the periodic neighbor list, the Voronoi volume of each atom
(build_sidecar) and the foundation's static energy.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ase import Atoms
from torch import Tensor

from .geometry import batched_reference_volumes, neighbor_lists
from .model import ModelConfig

FOUNDATION_WIDTH = 128
FOUNDATION_MAX_ATOMIC_NUMBER = 99  # a larger number crashes the foundation's CUDA kernels
LAYER_RMS_EPSILON = 1.0e-12
LAYER_STORAGE_DTYPE = torch.float16  # precision of the block features in the layer sidecar


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    """The inputs that a model needs."""

    cutoff_A: float = 6.0
    layer_blocks: tuple[int, ...] = ()  # intermediate blocks of the foundation
    l2: bool = False
    reference_volumes: bool = False

    def __post_init__(self) -> None:
        if not self.cutoff_A > 0.0:
            raise ValueError("cutoff_A must be positive")
        blocks = tuple(int(block) for block in self.layer_blocks)
        if any(block < 0 for block in blocks) or len(set(blocks)) != len(blocks):
            raise ValueError("layer_blocks must be distinct nonnegative block indices")
        object.__setattr__(self, "layer_blocks", blocks)

    @property
    def channels(self) -> int:
        """Number of spherical-harmonic components of the embeddings, 4 (l <= 1) or 9 (l <= 2)."""

        return 9 if self.l2 else 4

    @property
    def embedding_dim(self) -> int:
        return FOUNDATION_WIDTH * (1 + len(self.layer_blocks))

    @classmethod
    def for_model(cls, config: ModelConfig, training: Mapping[str, Any] | None = None) -> FeatureSpec:
        """The inputs of a model with ``config``.

        The blocks are those in the manifest of the ``layers_root`` of the ``training`` config if that exists, else the
        first ones up to the width of the model."""

        extra, remainder = divmod(config.embedding_dim - FOUNDATION_WIDTH, FOUNDATION_WIDTH)
        if extra < 0 or remainder:
            raise ValueError(f"embedding_dim {config.embedding_dim} is not {FOUNDATION_WIDTH} x (1 + blocks)")
        blocks = tuple(range(extra))
        layers_root = (training or {}).get("layers_root")
        manifest = None if not layers_root else Path(layers_root) / "manifest.json"
        if extra and manifest is not None and manifest.is_file():
            recorded = tuple(int(block) for block in json.loads(manifest.read_text())["blocks"])
            if len(recorded) != extra:
                raise ValueError(f"{manifest} lists {len(recorded)} blocks, the model needs {extra}")
            blocks = recorded
        return cls(
            cutoff_A=float(config.cutoff_A),
            layer_blocks=blocks,
            l2=config.l2_features != "none" or config.trunk == "esen",
            reference_volumes=config.volume_anchor == "reference",
        )

    def check(self, config: ModelConfig) -> None:
        """Raise unless these inputs fit a model with ``config``."""

        needed = FeatureSpec.for_model(config)
        if self.embedding_dim != config.embedding_dim:
            raise ValueError(f"features have width {self.embedding_dim}, the model needs {config.embedding_dim}")
        if needed.l2 and not self.l2:
            raise ValueError("the model needs the l = 2 embedding channels")
        if needed.reference_volumes and not self.reference_volumes:
            raise ValueError("the model needs Voronoi reference volumes")


@dataclass(frozen=True, slots=True)
class FeatureBatch:
    """Model inputs of a batch of structures, with atoms and edges in the order of the structures."""

    embeddings: Tensor  # [atoms, channels, embedding_dim]
    atomic_numbers: Tensor
    edge_index: Tensor  # [2, edges], sender and receiver as atom indices of the batch
    edge_vectors_A: Tensor  # from sender to receiver
    node_ptr: Tensor  # first atom of each structure, on the CPU
    edge_ptr: Tensor  # first edge of each structure, on the CPU
    static_energy_eV: Tensor  # [structures]
    reference_volume_A3: Tensor | None  # [atoms]

    def __len__(self) -> int:
        return int(self.node_ptr.numel()) - 1

    @property
    def atom_counts(self) -> Tensor:
        return self.node_ptr.diff()

    @property
    def batch(self) -> Tensor:
        """Structure index of each atom."""

        device = self.embeddings.device
        return torch.repeat_interleave(torch.arange(len(self), device=device), self.atom_counts.to(device))

    @property
    def foundation_embeddings(self) -> Tensor:
        """Final-layer embeddings with l <= 1."""

        return self.embeddings[:, :4, :FOUNDATION_WIDTH]

    def structure(self, index: int) -> dict[str, Tensor | None]:
        """Keywords of ThermoModel.encode for one structure."""

        return self.structures(index, index + 1)

    def structures(self, first: int, last: int) -> dict[str, Tensor | None]:
        """Keywords of ThermoModel.encode for the structures ``first:last`` as a batch of their own."""

        start, stop = int(self.node_ptr[first]), int(self.node_ptr[last])
        begin, end = int(self.edge_ptr[first]), int(self.edge_ptr[last])
        device = self.embeddings.device
        if last - first == 1:
            batch = torch.zeros(stop - start, dtype=torch.long, device=device)
        else:
            batch = torch.repeat_interleave(
                torch.arange(last - first, device=device),
                self.node_ptr[first : last + 1].diff().to(device),
            )
        return {
            "embeddings": self.embeddings[start:stop],
            "atomic_numbers": self.atomic_numbers[start:stop],
            "edge_index": self.edge_index[:, begin:end] - start,
            "edge_vectors": self.edge_vectors_A[begin:end],
            "batch": batch,
            "reference_volume_A3": None if self.reference_volume_A3 is None else self.reference_volume_A3[start:stop],
        }


def layer_features(block: Tensor, dtype: torch.dtype | None = None) -> Tensor:
    """Features (CPU, float32) of a block's output: the l <= 1 part of each atom divided by its RMS.

    They are rounded to ``dtype``, float16 by default as in training. Rounding makes predictions jump slightly under a
    small change of the structure, since all equivalent atoms round alike. float32 avoids this."""

    values = block[:, :4, :].detach().float()
    values = values / values.square().mean(dim=(1, 2), keepdim=True).add(LAYER_RMS_EPSILON).sqrt()
    return values.cpu().to(LAYER_STORAGE_DTYPE if dtype is None else dtype).float()


def assemble_embeddings(
    final: Tensor, blocks: Sequence[Tensor] = (), *, l2: bool = False, layer_dtype: torch.dtype | None = None
) -> Tensor:
    """Model embeddings (CPU, float32) ``[atoms, 4 or 9, 128 (1 + blocks)]`` from the foundation's outputs.

    ``final`` ``[atoms, >= 4 (>= 9 with l2), 128]`` is the last layer and ``blocks`` are the raw block outputs, see
    layer_features for ``layer_dtype``. The l = 2 channels are padded with zeros."""

    if final.ndim != 3 or final.shape[1] < (9 if l2 else 4) or final.shape[2] != FOUNDATION_WIDTH:
        raise ValueError(f"unexpected final embedding shape {tuple(final.shape)}")
    parts = [final[:, :4, :].detach().float().cpu(), *(layer_features(block, layer_dtype) for block in blocks)]
    embeddings = torch.cat(parts, dim=2)
    if l2:
        degree2 = final[:, 4:9, :].detach().float().cpu()
        padding = degree2.new_zeros(*degree2.shape[:2], embeddings.shape[2] - FOUNDATION_WIDTH)
        embeddings = torch.cat((embeddings, torch.cat((degree2, padding), dim=2)), dim=1)
    return embeddings


def check_structure(atoms: Atoms) -> None:
    """Raise unless the structure is a finite periodic crystal of elements the foundation knows."""

    if len(atoms) == 0:
        raise ValueError("structures must contain at least one atom")
    numbers = atoms.numbers
    if int(numbers.min()) < 1 or int(numbers.max()) > FOUNDATION_MAX_ATOMIC_NUMBER:
        raise ValueError(f"atomic numbers must lie in [1, {FOUNDATION_MAX_ATOMIC_NUMBER}] for the foundation model")
    if not bool(np.all(atoms.pbc)):
        raise ValueError("all input structures must be periodic in three dimensions")
    if not np.all(np.isfinite(atoms.positions)) or not np.all(np.isfinite(atoms.cell.array)):
        raise ValueError("structure positions and cells must be finite")


def structure_geometry(
    structures: Sequence[Atoms], cutoff_A: float, *, volumes: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Neighbor lists and Voronoi volumes of many structures: ``(edge_index, edge_vectors_A, edge_ptr, volumes)``.

    Edges as in FeatureBatch with float64 vectors. The volumes (float32) are equal shares of the cell where the Voronoi
    construction fails, and None without ``volumes``."""

    items = list(structures)
    node_ptr = np.concatenate(([0], np.cumsum([len(atoms) for atoms in items]))).astype(np.int64)
    positions = np.concatenate([atoms.positions for atoms in items])
    cells = np.stack([atoms.get_cell(complete=True).array for atoms in items])
    graph = neighbor_lists(positions, cells, node_ptr, cutoff_A)
    if not volumes:
        return graph.edge_index, graph.vectors_A, graph.edge_ptr, None
    cells = np.stack([atoms.cell.array for atoms in items])
    reference, errors = batched_reference_volumes(positions, cells, node_ptr, graph)
    for index, error in enumerate(errors):
        if error is not None:
            warnings.warn(f"Voronoi volumes failed ({error}); using equal shares of the cell", stacklevel=3)
            atoms = items[index]
            share = abs(float(np.linalg.det(atoms.cell.array))) / len(atoms)
            reference[node_ptr[index] : node_ptr[index + 1]] = share
    return graph.edge_index, graph.vectors_A, graph.edge_ptr, reference


def atom_batches(atom_counts: Sequence[int], max_atoms: int) -> list[tuple[int, int]]:
    """Consecutive ``[start, stop)`` ranges of structures with at most ``max_atoms`` atoms, or one larger structure."""

    ranges, start, atoms = [], 0, 0
    for index, count in enumerate(atom_counts):
        if index > start and atoms + int(count) > max_atoms:
            ranges.append((start, index))
            start, atoms = index, 0
        atoms += int(count)
    if len(atom_counts):
        ranges.append((start, len(atom_counts)))
    return ranges


def extract_features(
    foundation: Any,
    structures: Sequence[Atoms],
    spec: FeatureSpec,
    *,
    device: str | torch.device = "cpu",
    max_atoms: int = 4096,
    layer_dtype: torch.dtype | None = None,
) -> FeatureBatch:
    """Model inputs of ``structures``. The foundation runs on batches of at most ``max_atoms`` atoms.

    See layer_features for ``layer_dtype``."""

    items = list(structures)
    if not items:
        raise ValueError("at least one structure is required")
    for atoms in items:
        check_structure(atoms)
    embeddings, energies = [], []
    for start, stop in atom_batches([len(atoms) for atoms in items], max_atoms):
        chunk = items[start:stop]
        if spec.channels == 4 and not spec.layer_blocks:
            frozen = foundation.encode(chunk)
        else:
            frozen = foundation.encode(chunk, channels=spec.channels, blocks=spec.layer_blocks)
        blocks = tuple(getattr(frozen, "block_embeddings", ()))
        if len(blocks) != len(spec.layer_blocks):
            expected = len(spec.layer_blocks)
            raise RuntimeError(f"foundation returned {len(blocks)} block outputs, expected {expected}")
        embeddings.append(assemble_embeddings(frozen.embeddings, blocks, l2=spec.l2, layer_dtype=layer_dtype))
        energies.append(frozen.static_energy_eV.detach().float().cpu().reshape(-1))

    edge_index, edge_vectors, edge_ptr, volumes = structure_geometry(
        items, spec.cutoff_A, volumes=spec.reference_volumes
    )
    node_ptr = np.concatenate(([0], np.cumsum([len(atoms) for atoms in items])))

    target = torch.device(device)
    embedding = torch.cat(embeddings, dim=0)
    if embedding.shape[0] != node_ptr[-1]:
        raise RuntimeError("foundation embeddings do not match the atom count")
    static = torch.cat(energies)
    if static.shape != (len(items),):
        raise RuntimeError("foundation energy batch length mismatch")
    return FeatureBatch(
        embeddings=embedding.to(target),
        atomic_numbers=torch.as_tensor(
            np.concatenate([atoms.numbers for atoms in items]), dtype=torch.long, device=target
        ),
        edge_index=torch.as_tensor(edge_index, device=target),
        edge_vectors_A=torch.as_tensor(edge_vectors.astype(np.float32), device=target),
        node_ptr=torch.as_tensor(node_ptr, dtype=torch.long),
        edge_ptr=torch.as_tensor(edge_ptr, dtype=torch.long),
        static_energy_eV=static.to(target),
        reference_volume_A3=None if volumes is None else torch.as_tensor(volumes, dtype=torch.float32, device=target),
    )


__all__ = [
    "FOUNDATION_WIDTH",
    "FeatureBatch",
    "FeatureSpec",
    "assemble_embeddings",
    "atom_batches",
    "extract_features",
    "layer_features",
    "structure_geometry",
]
