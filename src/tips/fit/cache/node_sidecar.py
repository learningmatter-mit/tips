"""Parts shared by build_static_nodes and build_spectral_nodes: options, chunk jobs, the center checks and outputs."""

from __future__ import annotations

import argparse
import io
import json
import os
from collections.abc import Callable, Iterable, Mapping
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tips.fit.cache.files import atomic_save, cache_chunks
from tips.fit.cache.qha_source import pread_exact

Arrays = dict[str, np.ndarray]


def node_parser(description: str, defaults: Mapping[str, float]) -> argparse.ArgumentParser:
    """Options of a node builder: the common ones and one option per default."""

    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="QHA archive (records.parquet and qha.bin)")
    parser.add_argument("--output", type=Path, required=True, help="new or empty folder")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--max-chunks", type=int, default=0, help="only the first chunks (0: all)")
    for name, value in defaults.items():
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=value)
    return parser


def read_payload(descriptor: int, offset: int, length: int, names: Iterable[str]) -> Arrays:
    """The arrays ``names`` that the payload of a material has."""

    payload = pread_exact(descriptor, offset=offset, length=length)
    with np.load(io.BytesIO(payload), allow_pickle=False) as stored:
        return {name: np.array(stored[name]) for name in names if name in stored.files}


def require_arrays(arrays: Arrays, names: Iterable[str], offset: int) -> Arrays:
    missing = sorted(set(names).difference(arrays))
    if missing:
        raise ValueError(f"qha payload at {offset} lacks arrays {missing}")
    return arrays


def relaxed_flags(arrays: Arrays) -> np.ndarray:
    """Relaxed nodes that converged on the branch of the center in the phase of the input."""

    return (
        np.asarray(arrays["relaxed_in_center_connected_branch"], dtype=bool)
        & np.asarray(arrays["relaxed_phase_preserved"], dtype=bool)
        & np.asarray(arrays["relaxed_optimizer_converged"], dtype=bool)
    )


def find_center(
    record: dict[str, Any],
    strain: np.ndarray,
    volume: np.ndarray,
    pressure: np.ndarray,
    usable: np.ndarray,
    input_volume_A3_per_atom: float,
    *,
    maximum_pressure_GPa: float,
    maximum_volume_mismatch: float,
    missing: str,
) -> int | None:
    """Index of the zero-strain node, or None with the reason in ``record["stop"]``."""

    centers = np.flatnonzero(np.abs(strain) < 1.0e-9)
    if centers.size != 1 or not usable[centers[0]]:
        record["stop"] = missing
        return None
    center = int(centers[0])
    record["center_pressure_GPa"] = float(pressure[center])
    if abs(pressure[center]) > maximum_pressure_GPa:
        record["stop"] = "center_pressure"
        return None
    if abs(volume[center] / input_volume_A3_per_atom - 1.0) > maximum_volume_mismatch:
        record["stop"] = "volume_mismatch"
        return None
    return center


def build_chunk(
    job: Mapping[str, Any],
    select: Callable[[Mapping[str, Any], int, str, float], tuple[Arrays, dict[str, Any]]],
    names: Mapping[str, str],
    empty: Arrays,
    pointer: str,
    absent: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Write the node arrays of a chunk and return one diagnostics row per structure.

    ``select(job, descriptor, material id, input volume)`` returns the arrays of a material and its record. ``names``
    maps them to file names, ``empty`` has them without nodes, and ``absent`` is the record of a material that is not
    in the dataset.
    """

    chunk = Path(job["cache_root"]) / job["relative"]
    material_ids, node_ptr, cells = (
        np.load(chunk / f"{name}.npy", allow_pickle=False) for name in ("material_ids", "node_ptr", "cells_A")
    )
    parts, counts, rows = [empty], [0], []
    descriptor = os.open(job["qha_bin"], os.O_RDONLY)
    try:
        for row, material_id in enumerate(map(str, material_ids)):
            record = {"material_id": material_id, "chunk_path": job["relative"], "chunk_row": row}
            if material_id not in job["locations"]:
                rows.append({**record, **absent, "stop": "not_in_dataset"})
                counts.append(0)
                continue
            atoms = int(node_ptr[row + 1]) - int(node_ptr[row])
            input_volume = abs(float(np.linalg.det(np.asarray(cells[row], np.float64)))) / atoms
            selected, details = select(job, descriptor, material_id, input_volume)
            parts.append(selected)
            counts.append(int(selected["pressure"].size))
            rows.append({**record, "input_volume_A3_per_atom": input_volume, **details})
    finally:
        os.close(descriptor)
    out = Path(job["output"]) / job["relative"]
    atomic_save(out / f"{pointer}.npy", np.cumsum(counts, dtype=np.int64))
    for name, file_name in names.items():
        atomic_save(out / f"{file_name}.npy", np.concatenate([part[name] for part in parts]))
    return rows


def run(
    arguments: argparse.Namespace,
    build: Callable[[dict[str, Any]], list[dict[str, Any]]],
    selection: Mapping[str, float],
    *,
    table: str,
    counted: tuple[str, str, int],
    details: Mapping[str, Any],
) -> None:
    """Build every chunk and write the diagnostics ``table`` and the manifest.

    ``counted = (total, column, minimum)`` adds a total of the structures with at least ``minimum`` in a column.
    ``details`` go into the manifest.
    """

    output = arguments.output
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} exists and is not empty")
    manifest, chunks = cache_chunks(arguments.cache_root)
    if arguments.max_chunks:
        chunks = chunks[: arguments.max_chunks]
    records = pq.read_table(
        arguments.dataset / "records.parquet", columns=["mpid", "qha_offset", "qha_length"]
    ).to_pylist()
    locations = {
        str(r["mpid"]): (int(r["qha_offset"]), int(r["qha_length"])) for r in records if r["qha_offset"] is not None
    }
    jobs = []
    for relative in chunks:
        ids = np.load(arguments.cache_root / relative / "material_ids.npy").tolist()
        jobs.append(
            {
                "cache_root": str(arguments.cache_root),
                "output": str(output),
                "relative": relative,
                "qha_bin": str(arguments.dataset / "qha.bin"),
                "selection": dict(selection),
                "locations": {key: locations[key] for key in ids if key in locations},
            }
        )
    if arguments.workers <= 1:
        results = [build(job) for job in jobs]
    else:
        with Pool(arguments.workers) as pool:
            results = pool.map(build, jobs, chunksize=1)
    rows = [row for chunk_rows in results for row in chunk_rows]
    output.mkdir(parents=True, exist_ok=True)
    columns = dict.fromkeys(name for row in rows for name in row)  # from_pylist takes those of the first row only
    diagnostics = pa.Table.from_pylist([{name: row.get(name) for name in columns} for row in rows])
    pq.write_table(diagnostics, output / table, compression="zstd")
    stops = [str(row["stop"]) for row in rows]
    total, column, minimum = counted
    totals = {
        "structures": len(rows),
        "structures_with_nodes": sum(row["nodes"] > 0 for row in rows),
        total: sum(row[column] >= minimum for row in rows),
        "nodes": sum(row["nodes"] for row in rows),
        "stops": {stop: stops.count(stop) for stop in sorted(set(stops))},
    }
    value = {
        "format_version": 1,
        "cache_root": str(arguments.cache_root),
        "cache_configuration_digest": manifest["configuration_digest"],
        "dataset": str(arguments.dataset),
        "chunks": chunks,
        "selection": dict(selection),
        **details,
        "diagnostics": table,
        "totals": totals,
    }
    (output / "manifest.json").write_text(json.dumps(value, indent=2))
    print(json.dumps(totals))
