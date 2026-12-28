"""Store outputs of intermediate UMA blocks for a cache.

The cache holds only the final embedding. This encodes the cached structures again, checks that the final embedding
matches, scales the l <= 1 output of each block in ``--blocks`` to unit root-mean-square per atom, and writes them to
``node_embeddings_layers.npy`` [atoms, 4, 128 x blocks] of each chunk. Ranks share the chunks, and complete ones are
skipped. ``--finalize`` writes the manifest after the last chunk.

    python -m tips.fit.cache.build_layer_sidecar --cache-root CACHE --output-root OUT [--dtype float32]
        [--rank R --world-size W]
    python -m tips.fit.cache.build_layer_sidecar --cache-root CACHE --output-root OUT [--dtype float32] --finalize
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from tips.features import layer_features
from tips.fit.cache.foundation_sidecar import add_job_arguments, encode_batches, run, write_chunk


def encode_chunk(
    foundation: Any,
    blocks: Sequence[int],
    cache_root: Path,
    relative: str,
    max_atoms: int,
    dtype: npt.DTypeLike = np.float16,
) -> tuple[np.ndarray, float]:
    """The block features of a chunk and the largest deviation of its final embedding from the cache."""

    parts, deviations = [], []
    for batch, deviation in encode_batches(foundation, cache_root, relative, max_atoms, blocks=blocks):
        features = [layer_features(block, torch.float32).numpy() for block in batch.block_embeddings]
        parts.append(np.concatenate(features, axis=2).astype(dtype))
        deviations.append(deviation)
    return np.concatenate(parts), max(deviations)


def build_chunk(
    foundation: Any,
    blocks: Sequence[int],
    cache_root: Path,
    output_root: Path,
    relative: str,
    max_atoms: int,
    dtype: npt.DTypeLike,
) -> tuple[np.ndarray, float]:
    array, deviation = encode_chunk(foundation, blocks, cache_root, relative, max_atoms, dtype)
    stats = {"max_final_deviation": deviation, "dtype": np.dtype(dtype).name}
    write_chunk(output_root, relative, "node_embeddings_layers", array, stats, deviation)
    return array, deviation


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--blocks", type=int, nargs="+", default=[0, 1, 2], help="backbone blocks, counted from 0 (UMA-S has 4)"
    )
    add_job_arguments(parser)
    parser.add_argument(
        "--dtype", choices=("float16", "float32"), default="float16", help="precision of the stored features"
    )
    parser.add_argument("--finalize", action="store_true", help="write the manifest")
    args = parser.parse_args(argv)

    def write(foundation: Any, relative: str) -> tuple[int, float]:
        array, deviation = build_chunk(
            foundation, args.blocks, args.cache_root, args.output_root, relative, args.max_atoms, args.dtype
        )
        return int(array.shape[0]), deviation

    run(
        args,
        write,
        deviation="max_final_deviation",
        manifest={
            "blocks": args.blocks,
            "channels": "l <= 1 block outputs, per-atom unit RMS, concatenated along features",
            "dtype": args.dtype,
        },
    )


if __name__ == "__main__":
    main()
