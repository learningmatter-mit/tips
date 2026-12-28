"""Store the l = 2 channels of the frozen UMA node embeddings of a cache.

The cache holds only l <= 1 (channels 0-3). This encodes the cached structures again, checks that the l <= 1 channels
match, and writes channels 4-8 to ``node_embeddings_l2.npy`` of each chunk. Ranks share the chunks, and complete ones
are skipped. ``--finalize`` writes the manifest after the last chunk.

    python -m tips.fit.cache.build_l2_sidecar --cache-root CACHE --output-root OUT [--rank R --world-size W]
    python -m tips.fit.cache.build_l2_sidecar --cache-root CACHE --output-root OUT --finalize
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from tips.fit.cache.files import atomic_save as _atomic_save  # noqa: F401
from tips.fit.cache.foundation_sidecar import add_job_arguments, encode_batches, run, write_chunk

L2_CHANNELS = slice(4, 9)


def encode_chunk(foundation: Any, cache_root: Path, relative: str, max_atoms: int) -> tuple[np.ndarray, float]:
    """The l = 2 channels [atoms, 5, 128] of a chunk and the largest deviation of its l <= 1 channels."""

    parts, deviations = [], []
    for batch, deviation in encode_batches(foundation, cache_root, relative, max_atoms, channels=9):
        parts.append(batch.embeddings[:, L2_CHANNELS].cpu().numpy())
        deviations.append(deviation)
    return np.concatenate(parts).astype(np.float32, copy=False), max(deviations)


def build_chunk(
    foundation: Any, cache_root: Path, output_root: Path, relative: str, max_atoms: int
) -> tuple[int, float]:
    array, deviation = encode_chunk(foundation, cache_root, relative, max_atoms)
    stats = {"max_l1_deviation": deviation}
    write_chunk(output_root, relative, "node_embeddings_l2", array, stats, deviation)
    return int(array.shape[0]), deviation


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    add_job_arguments(parser)
    parser.add_argument("--finalize", action="store_true", help="write the manifest")
    args = parser.parse_args(argv)
    run(
        args,
        lambda foundation, relative: build_chunk(
            foundation, args.cache_root, args.output_root, relative, args.max_atoms
        ),
        deviation="max_l1_deviation",
        manifest={"channels": "l=2 (spherical-harmonic components 4-8 of the frozen node embedding)"},
    )


if __name__ == "__main__":
    main()
