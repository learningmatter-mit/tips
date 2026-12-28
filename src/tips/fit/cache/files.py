"""File, job and digest helpers of the cache builders."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def rank_from_environment() -> int:
    return int(os.environ.get("SLURM_PROCID", os.environ.get("RANK", "0")))


def world_size_from_environment() -> int:
    return int(os.environ.get("SLURM_NTASKS", os.environ.get("WORLD_SIZE", "1")))


def check_rank(rank: int, world_size: int) -> None:
    if not 0 <= rank < world_size:
        raise ValueError("rank must lie in [0, world_size).")


def _temporary(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.with_name(f".{path.name}.{os.getpid()}.tmp")


def write_text(path: Path, text: str) -> None:
    """Write a file under a temporary name and rename it, so that a reader never sees part of it."""

    temporary = _temporary(path)
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, value: Any, **options: Any) -> None:
    write_text(path, json.dumps(value, **{"indent": 2, "sort_keys": True, **options}) + "\n")


def write_table(path: Path, table: pa.Table) -> None:
    """Write a Parquet file under a temporary name and rename it."""

    temporary = _temporary(path)
    pq.write_table(table, temporary, compression="zstd")
    os.replace(temporary, path)


def atomic_save(path: Path, array: np.ndarray) -> None:
    """Write a .npy file under a temporary name and rename it."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.save(handle, np.ascontiguousarray(array), allow_pickle=False)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def sha256_file(path: Path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def sha256_lines(lines: list[str]) -> str:
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def read_ids(path: Path) -> list[str]:
    """The sorted ids of a file with one per line."""

    return sorted({line.strip() for line in Path(path).read_text().splitlines() if line.strip()})


def cache_chunks(cache_root: Path) -> tuple[dict[str, Any], list[str]]:
    """The manifest of a cache and the relative paths of its chunks."""

    manifest = json.loads((Path(cache_root) / "manifest.json").read_text())
    return manifest, [str(chunk["path"]) for chunk in manifest["chunks"]]
