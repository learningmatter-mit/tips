"""The arrays of a cache chunk: graphs, frozen features and QHA surfaces of a run of structures."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list

from tips.data import CACHE_FORMAT_VERSION
from tips.fit.cache.files import sha256_lines, write_json
from tips.fit.cache.qha_source import QHAData


def _graph(structure: Atoms, cutoff_A: float) -> dict[str, np.ndarray]:
    source, target, offsets, vectors = neighbor_list(
        "ijSD", structure, cutoff_A, self_interaction=False
    )
    return {
        "edge_index": np.stack((source, target), axis=0).astype(np.int64, copy=False),
        "edge_vectors_A": np.asarray(vectors, dtype=np.float32),
        "cell_offsets": np.asarray(offsets, dtype=np.int32),
    }


def _validate_features(
    structures: Sequence[Atoms], result: dict[str, Any]
) -> tuple[list[np.ndarray], np.ndarray]:
    if "node_embeddings" not in result or "static_energy_eV" not in result:
        raise ValueError("Extractor result must contain node_embeddings and static_energy_eV.")
    embeddings = [np.asarray(value, dtype=np.float32) for value in result["node_embeddings"]]
    energies = np.asarray(result["static_energy_eV"], dtype=np.float64).reshape(-1)
    if len(embeddings) != len(structures) or energies.shape != (len(structures),):
        raise ValueError("Extractor output batch length mismatch.")
    for structure, embedding in zip(structures, embeddings, strict=True):
        if embedding.shape != (len(structure), 4, 128):
            raise ValueError(
                "Expected each node embedding to have shape [atoms, 4, 128], got "
                f"{embedding.shape}."
            )
        if not np.all(np.isfinite(embedding)):
            raise ValueError("Extractor returned non-finite node embeddings.")
    if not np.all(np.isfinite(energies)):
        raise ValueError("Extractor returned non-finite static energies.")
    return embeddings, energies


def extract_features(
    extractor: Any, structures: Sequence[Atoms], batch_size: int
) -> tuple[list[np.ndarray], np.ndarray]:
    """Node embeddings [atoms, 4, 128] and static energies (eV) of the structures."""

    embeddings: list[np.ndarray] = []
    energies: list[np.ndarray] = []
    for start in range(0, len(structures), batch_size):
        batch = structures[start : start + batch_size]
        batch_embeddings, batch_energies = _validate_features(batch, extractor.extract(batch))
        embeddings.extend(batch_embeddings)
        energies.append(batch_energies)
    return embeddings, np.concatenate(energies)


def _pointers(counts: Sequence[int] | np.ndarray) -> np.ndarray:
    return np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(np.asarray(counts, dtype=np.int64))))


def _concatenate(parts: Sequence[np.ndarray]) -> np.ndarray:
    return np.concatenate([np.zeros(0), *(part.reshape(-1) for part in parts)])


def _write_chunk(
    *,
    chunk_path: Path,
    records: Sequence[Any],
    structures: Sequence[Atoms],
    qha_values: Sequence[QHAData | None],
    embeddings: Sequence[np.ndarray],
    static_energy_eV: np.ndarray,
    cutoff_A: float,
    configuration_digest: str,
    reference_energies: Sequence[float] | None = None,
) -> None:
    """Write a cache chunk.

    The Gibbs-residual targets are relative to ``reference_energies`` (eV/atom, one per record). By default this is
    the static energy of the zero-strain QHA node, or the foundation's for a material without QHA labels.
    """

    material_ids = [record.material_id for record in records]
    atom_counts = np.asarray([len(structure) for structure in structures], dtype=np.int64)
    graphs = [_graph(structure, cutoff_A) for structure in structures]
    maximum_degrees = [
        int(np.bincount(graph["edge_index"][1], minlength=len(structure)).max(initial=0))
        for structure, graph in zip(structures, graphs, strict=True)
    ]
    static_energy_per_atom = np.asarray(static_energy_eV, dtype=np.float64) / atom_counts
    if reference_energies is None:
        reference_energies = [
            float(static_energy_per_atom[i]) if qha is None else float(qha.energy_eV_per_atom[qha.center_index])
            for i, qha in enumerate(qha_values)
        ]
    elif len(reference_energies) != len(records):
        raise ValueError("reference_energies needs one value per record.")
    reference_energy_array = np.asarray(reference_energies, dtype=np.float64)
    alignment_error = static_energy_per_atom - reference_energy_array
    if not np.all(np.isfinite(alignment_error)):
        raise ValueError("Foundation/static archive alignment diagnostic is non-finite.")
    available = [qha for qha in qha_values if qha is not None]
    temperature_counts = np.asarray([0 if qha is None else qha.temperatures_K.size for qha in qha_values])
    volume_counts = np.asarray([0 if qha is None else qha.volume_A3_per_atom.size for qha in qha_values])
    melting_points = [np.nan if record.melting_point_K is None else record.melting_point_K for record in records]
    arrays = {
        "material_ids": np.asarray(material_ids, dtype=f"<U{max(map(len, material_ids))}"),
        "node_ptr": _pointers(atom_counts),
        "atomic_numbers": np.concatenate([structure.numbers.astype(np.int64) for structure in structures]),
        "node_embeddings": np.concatenate(embeddings).astype(np.float32, copy=False),
        "invariant_embedding": np.stack(
            [embedding[:, 0, :].mean(axis=0, dtype=np.float64) for embedding in embeddings]
        ).astype(np.float32),
        "positions_A": np.concatenate([np.asarray(s.positions, dtype=np.float32) for s in structures]),
        "cells_A": np.stack([np.asarray(s.cell.array, dtype=np.float32) for s in structures]),
        "pbc": np.stack([np.asarray(s.pbc, dtype=np.bool_) for s in structures]),
        "edge_ptr": _pointers([graph["edge_index"].shape[1] for graph in graphs]),
        "maximum_neighbor_degree": np.asarray(maximum_degrees, dtype=np.int64),
        "edge_index": np.concatenate([graph["edge_index"] for graph in graphs], axis=1),
        "edge_vectors_A": np.concatenate([graph["edge_vectors_A"] for graph in graphs], axis=0),
        "cell_offsets": np.concatenate([graph["cell_offsets"] for graph in graphs], axis=0),
        "static_energy_eV_per_atom": static_energy_per_atom.astype(np.float32),
        "qha_reference_energy_eV_per_atom": reference_energy_array,
        "foundation_alignment_error_eV_per_atom": alignment_error,
        "melting_point_K": np.asarray(melting_points, dtype=np.float32),
        "qha_temperature_ptr": _pointers(temperature_counts),
        "qha_volume_ptr": _pointers(volume_counts),
        "qha_surface_ptr": _pointers(temperature_counts * volume_counts),
        "qha_temperatures_K": _concatenate([qha.temperatures_K for qha in available]),
        "qha_volume_A3_per_atom": _concatenate([qha.volume_A3_per_atom for qha in available]),
        "qha_energy_eV_per_atom": _concatenate([qha.energy_eV_per_atom for qha in available]),
        "qha_free_energy_eV_per_atom": _concatenate([qha.free_energy_eV_per_atom for qha in available]),
        "qha_entropy_eV_per_atom_K": _concatenate([qha.entropy_eV_per_atom_K for qha in available]),
    }

    temporary_path = Path(tempfile.mkdtemp(prefix=f".{chunk_path.name}.", dir=chunk_path.parent))
    try:
        for name, array in arrays.items():
            np.save(temporary_path / f"{name}.npy", np.ascontiguousarray(array), allow_pickle=False)
        write_json(
            temporary_path / "_SUCCESS.json",
            {
                "format_version": CACHE_FORMAT_VERSION,
                "configuration_digest": configuration_digest,
                "record_count": len(records),
                "material_id_sha256": sha256_lines(material_ids),
                "foundation_alignment_max_abs_eV_per_atom": float(np.max(np.abs(alignment_error))),
            },
        )
        os.replace(temporary_path, chunk_path)
    finally:
        if temporary_path.exists():
            shutil.rmtree(temporary_path)


def _existing_chunk_matches(chunk_path: Path, material_ids: Sequence[str], configuration_digest: str) -> bool:
    success_path = chunk_path / "_SUCCESS.json"
    if not success_path.is_file():
        return False
    success = json.loads(success_path.read_text(encoding="utf-8"))
    return (
        int(success.get("format_version", -1)) == CACHE_FORMAT_VERSION
        and success.get("configuration_digest") == configuration_digest
        and int(success.get("record_count", -1)) == len(material_ids)
        and success.get("material_id_sha256") == sha256_lines(list(material_ids))
    )
