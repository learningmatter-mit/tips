"""Epoch tables of precomputed training queries (tips.fit.cache.precompute_training_queries)."""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from tips.data import CACHE_LABEL_FIELDS

# A table holds the QHA part of the training queries (quantum queries, then classical ones at the same states) by
# sampler draw position. PRECOMPUTED_QUERY_ARRAYS are the concatenated queries. The other files are per draw: offsets,
# quantum query count (-1 where nothing is stored), sample index, material hash and provider counter increments.
PRECOMPUTED_QUERY_FORMAT_VERSION = 1
PRECOMPUTED_QUERY_ARRAYS = (
    "query_temperature_K",
    "query_pressure_GPa",
    "targets",
    "target_valid",
    "query_generation_failed",
)
PRECOMPUTED_COUNTERS = (
    "retry_count",
    "exhausted_query_count",
    "static_reference_failure_count",
    "window_rejection_count",
)

def material_hash(material_id: str) -> int:
    """Nonnegative 63-bit hash of a material id."""

    return int.from_bytes(hashlib.sha256(material_id.encode()).digest()[:8], "little") >> 1


def precomputed_epoch_directory(root: str | os.PathLike[str], epoch: int) -> Path:
    return Path(root) / f"epoch-{int(epoch):05d}"


def write_precomputed_epoch(
    root: str | os.PathLike[str],
    epoch: int,
    draws: int,
    entries: Sequence[tuple[int, int, str, int, Mapping[str, npt.NDArray[Any]], Sequence[int]]],
) -> Path:
    """Atomically write the ``(position, sample index, material id, quantum count, query arrays, counter increments)``
    entries of one epoch with ``draws`` sampler positions."""

    ordered = sorted(entries, key=lambda entry: entry[0])
    quantum = np.full(draws, -1, dtype=np.int32)
    sample_index = np.full(draws, -1, dtype=np.int64)
    hashes = np.zeros(draws, dtype=np.int64)
    counters = np.zeros((draws, len(PRECOMPUTED_COUNTERS)), dtype=np.int64)
    lengths = np.zeros(draws, dtype=np.int64)
    for position, row, material_id, count, result, increments in ordered:
        quantum[position] = int(count)
        sample_index[position] = int(row)
        hashes[position] = material_hash(material_id)
        counters[position] = np.asarray(increments, dtype=np.int64)
        lengths[position] = int(np.shape(result["query_temperature_K"])[0])
    arrays: dict[str, npt.NDArray[Any]] = {
        "offsets": np.concatenate(([0], np.cumsum(lengths))).astype(np.int64),
        "quantum": quantum,
        "sample_index": sample_index,
        "material_hash": hashes,
        "counters": counters,
    }
    empty = {
        "query_temperature_K": np.zeros(0, dtype=np.float32),
        "query_pressure_GPa": np.zeros(0, dtype=np.float32),
        "targets": np.zeros((0, len(CACHE_LABEL_FIELDS)), dtype=np.float32),
        "target_valid": np.zeros((0, len(CACHE_LABEL_FIELDS)), dtype=np.bool_),
        "query_generation_failed": np.zeros(0, dtype=np.bool_),
    }
    for name in PRECOMPUTED_QUERY_ARRAYS:
        parts = [np.asarray(entry[4][name]) for entry in ordered]
        arrays[name] = np.concatenate(parts) if parts else empty[name]
    directory = precomputed_epoch_directory(root, epoch)
    directory.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{directory.name}.", dir=directory.parent))
    for name, value in arrays.items():
        np.save(temporary / f"{name}.npy", value, allow_pickle=False)
    if directory.exists():
        directory.rename(directory.with_name(f".{directory.name}.replaced.{os.getpid()}"))
    temporary.rename(directory)
    return directory


def read_precomputed_epoch(
    root: str | os.PathLike[str], epoch: int
) -> dict[str, npt.NDArray[Any]] | None:
    """Memory-mapped arrays of one epoch, or None if it is not in the table."""

    directory = precomputed_epoch_directory(root, epoch)
    if not directory.is_dir():
        return None
    names = ("offsets", "quantum", "sample_index", "material_hash", "counters")
    return {
        name: np.load(directory / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        for name in (*names, *PRECOMPUTED_QUERY_ARRAYS)
    }
