"""Sidecar of a cache with the Voronoi volume of each atom and the static Vinet fit of each E(V) curve.

    python -m tips.fit.cache.build_sidecar --cache-root CACHE --sidecar-root OUT [--workers N]
"""

from __future__ import annotations

import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from tips.fit.cache.files import atomic_save, cache_chunks
from tips.fit.cache.qha_source import (
    EOS_MAX_RESIDUAL_NORM_EV_PER_ATOM,
    EOS_MIN_BULK_MODULUS_GPA,
    GPA_PER_EV_A3,
    fit_vinet,
    vinet_energy,
)
from tips.geometry import reference_volumes

MAXIMUM_BULK_DERIVATIVE = 15.0
MAXIMUM_INPUT_VOLUME_MISMATCH = 0.1


def _load(chunk: Path, name: str) -> np.ndarray:
    return np.load(chunk / f"{name}.npy", mmap_mode="r")


def _cold_eos(volume: np.ndarray, energy: np.ndarray, input_volume: float) -> tuple[np.ndarray, bool]:
    """Volume, bulk modulus (GPa) and its derivative of the static fit, and whether they pass the gates."""

    try:
        parameters = fit_vinet(volume, energy)
    except (ValueError, FloatingPointError, OverflowError):
        return np.full(3, np.nan), False
    values = np.asarray(
        [
            parameters.volume_A3_per_atom,
            parameters.bulk_modulus_eV_per_A3 * GPA_PER_EV_A3,
            parameters.bulk_derivative,
        ]
    )
    residual = float(np.linalg.norm(vinet_energy(volume, parameters) - energy))
    valid = bool(
        np.all(np.isfinite(values))
        and residual <= EOS_MAX_RESIDUAL_NORM_EV_PER_ATOM
        and values[1] >= EOS_MIN_BULK_MODULUS_GPA
        and 1.0 < values[2] <= MAXIMUM_BULK_DERIVATIVE
        and abs(values[0] / input_volume - 1.0) < MAXIMUM_INPUT_VOLUME_MISMATCH
    )
    return values, valid


def chunk_voronoi_volumes(chunk: Path) -> tuple[np.ndarray, int]:
    """Voronoi volume of every atom of a chunk (A^3), and the number of structures that got equal shares.

    A structure whose tessellation fails gets the cell volume divided by its number of atoms.
    """

    names = ("node_ptr", "edge_ptr", "positions_A", "cells_A", "edge_index", "edge_vectors_A")
    node_ptr, edge_ptr, positions, cells, edge_index, edge_vectors = (_load(Path(chunk), name) for name in names)
    voronoi = np.empty(int(node_ptr[-1]), dtype=np.float32)
    fallback = 0
    for row in range(len(node_ptr) - 1):
        n0, n1 = int(node_ptr[row]), int(node_ptr[row + 1])
        e0, e1 = int(edge_ptr[row]), int(edge_ptr[row + 1])
        cell = np.asarray(cells[row], dtype=np.float64)
        try:
            voronoi[n0:n1] = reference_volumes(
                positions[n0:n1], cell, edge_index[:, e0:e1], edge_vectors[e0:e1]
            )
        except (ValueError, RuntimeError):
            voronoi[n0:n1] = abs(float(np.linalg.det(cell))) / (n1 - n0)
            fallback += 1
    return voronoi, fallback


def build_chunk(job: tuple[str, str, str]) -> dict[str, int]:
    cache_root, sidecar_root, relative = job
    chunk = Path(cache_root) / relative
    names = ("node_ptr", "qha_volume_ptr", "cells_A", "qha_volume_A3_per_atom", "qha_energy_eV_per_atom")
    node_ptr, volume_ptr, cells, qha_volume, qha_energy = (_load(chunk, name) for name in names)
    n_structures = len(node_ptr) - 1
    voronoi, fallback = chunk_voronoi_volumes(chunk)
    cold = np.full((n_structures, 3), np.nan)
    cold_valid = np.zeros(n_structures, dtype=bool)
    for row in range(n_structures):
        n0, n1 = int(node_ptr[row]), int(node_ptr[row + 1])
        input_volume = abs(float(np.linalg.det(np.asarray(cells[row], dtype=np.float64)))) / (n1 - n0)
        v0, v1 = int(volume_ptr[row]), int(volume_ptr[row + 1])
        if v1 - v0 < 4:  # materials with MD labels only
            continue
        cold[row], cold_valid[row] = _cold_eos(
            np.asarray(qha_volume[v0:v1], float), np.asarray(qha_energy[v0:v1], float), input_volume
        )
    out = Path(sidecar_root) / relative
    atomic_save(out / "voronoi_volume_A3.npy", voronoi)
    atomic_save(out / "cold_eos.npy", cold)
    atomic_save(out / "cold_eos_valid.npy", cold_valid)
    return {
        "structures": n_structures,
        "voronoi_fallback": fallback,
        "cold_valid": int(cold_valid.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--sidecar-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--max-chunks", type=int, default=0, help="only the first chunks (0: all)")
    arguments = parser.parse_args()
    manifest, chunks = cache_chunks(arguments.cache_root)
    if arguments.max_chunks:
        chunks = chunks[: arguments.max_chunks]
    jobs = [(str(arguments.cache_root), str(arguments.sidecar_root), path) for path in chunks]
    with Pool(arguments.workers) as pool:
        results = pool.map(build_chunk, jobs, chunksize=1)
    totals = {key: int(sum(r[key] for r in results)) for key in results[0]}
    sidecar_manifest = {
        "format_version": 1,
        "cache_root": str(arguments.cache_root),
        "cache_configuration_digest": manifest["configuration_digest"],
        "chunks": chunks,
        "arrays": {
            "voronoi_volume_A3": "per-atom periodic Voronoi volume of the relaxed input (A^3)",
            "cold_eos": "static Vinet [V0 (A^3/atom), B0 (GPa), B'] of the archive E(V) curve",
            "cold_eos_valid": "static fit passes residual, B0, B' and input-volume gates",
        },
        "cold_eos_gates": {
            "maximum_residual_norm_eV_per_atom": EOS_MAX_RESIDUAL_NORM_EV_PER_ATOM,
            "minimum_bulk_modulus_GPa": EOS_MIN_BULK_MODULUS_GPA,
            "bulk_derivative_range": [1.0, MAXIMUM_BULK_DERIVATIVE],
            "maximum_input_volume_mismatch": MAXIMUM_INPUT_VOLUME_MISMATCH,
        },
        "totals": totals,
    }
    arguments.sidecar_root.mkdir(parents=True, exist_ok=True)
    (arguments.sidecar_root / "manifest.json").write_text(json.dumps(sidecar_manifest, indent=2))
    print(json.dumps(totals))


if __name__ == "__main__":
    main()
