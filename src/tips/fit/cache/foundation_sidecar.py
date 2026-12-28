"""Parts shared by build_layer_sidecar and build_l2_sidecar, which encode the cached structures again."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable, Iterator, Mapping
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms

from tips.features import atom_batches
from tips.fit.cache.files import atomic_save, cache_chunks

MAXIMUM_L1_DEVIATION = 1.0e-3


def encode_batches(
    foundation: Any, cache_root: Path, relative: str, max_atoms: int, **options: Any
) -> Iterator[tuple[Any, float]]:
    """Batches of ``foundation.encode`` for a chunk, with the deviation of their l <= 1 channels from the cache."""

    names = ("atomic_numbers", "positions_A", "cells_A", "pbc", "node_ptr")
    numbers, positions, cells, pbc, node_ptr = (np.load(cache_root / relative / f"{name}.npy") for name in names)
    cached = np.load(cache_root / relative / "node_embeddings.npy", mmap_mode="r")
    structures = [
        Atoms(
            numbers=numbers[start:stop],
            positions=positions[start:stop].astype(np.float64),
            cell=cells[i].astype(np.float64),
            pbc=pbc[i],
        )
        for i, (start, stop) in enumerate(pairwise(node_ptr))
    ]
    for start, stop in atom_batches(np.diff(node_ptr), max_atoms):
        batch = foundation.encode(structures[start:stop], **options)
        embedding = batch.embeddings[:, :4].cpu().numpy()
        yield batch, float(np.abs(embedding - cached[node_ptr[start] : node_ptr[stop]]).max())


def write_chunk(
    output_root: Path, relative: str, name: str, array: np.ndarray, stats: Mapping[str, Any], deviation: float
) -> None:
    """Save the features of a chunk, then the marker with ``stats`` that makes the chunk complete."""

    if deviation > MAXIMUM_L1_DEVIATION:
        raise RuntimeError(f"{relative}: recomputed embeddings deviate by {deviation:.2e}")
    atomic_save(output_root / relative / f"{name}.npy", array)
    (output_root / relative / "_SUCCESS.json").write_text(json.dumps({"atoms": int(array.shape[0]), **stats}))


def add_job_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--rank", type=int, default=int(os.environ.get("SLURM_PROCID", "0")))
    parser.add_argument("--world-size", type=int, default=int(os.environ.get("SLURM_NTASKS", "1")))
    parser.add_argument("--model-name", default="uma-s-1p1")
    parser.add_argument("--task-name", default="omat")
    parser.add_argument("--max-atoms", type=int, default=4096, help="atoms per encoded batch")


def run(
    arguments: argparse.Namespace,
    write: Callable[[Any, str], tuple[int, float]],
    *,
    deviation: str,
    manifest: Mapping[str, Any],
) -> None:
    """Write the missing chunks of this rank, or with ``--finalize`` the manifest.

    ``write(foundation, relative)`` writes a chunk and returns its atom count and deviation. ``deviation`` is the name
    of the deviation in the markers and in the manifest.
    """

    cache_manifest, chunks = cache_chunks(arguments.cache_root)
    chunks = sorted(chunks)
    output = arguments.output_root
    if arguments.finalize:
        largest = max(json.loads((output / c / "_SUCCESS.json").read_text())[deviation] for c in chunks)
        value = {
            "cache_configuration_digest": cache_manifest["configuration_digest"],
            "model_name": arguments.model_name,
            "task_name": arguments.task_name,
            **manifest,
            "chunks": len(chunks),
            deviation: largest,
        }
        (output / "manifest.json").write_text(json.dumps(value, indent=2))
        print(f"finalized {len(chunks)} chunks; largest deviation {largest:.2e}")
        return

    import torch

    from tips.foundation import FrozenFoundation

    foundation = FrozenFoundation(
        model_name=arguments.model_name,
        task_name=arguments.task_name,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    mine = chunks[arguments.rank :: arguments.world_size]
    for count, relative in enumerate(mine, start=1):
        if (output / relative / "_SUCCESS.json").exists():
            continue
        start = time.time()
        atoms, difference = write(foundation, relative)
        print(
            f"rank {arguments.rank}: {relative} ({count}/{len(mine)}) atoms={atoms} "
            f"dev={difference:.1e} {time.time() - start:.0f} s",
            flush=True,
        )
