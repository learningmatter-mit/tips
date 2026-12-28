"""Build the training inputs of the base and r2SCAN fits from the data pack (docs/training.md).

    python -m tips.fit.cache.from_pack --pack PACK --out DIR --stage labels [--materials IDS.txt]
    python -m tips.fit.cache.from_pack --out DIR --stage cache [--shard I --shards N]
    python -m tips.fit.cache.from_pack --out DIR --stage finalize
    python -m tips.fit.cache.from_pack --out DIR --stage targets [--splits validation,test] [--shard I --shards N]
    python -m tips.fit.cache.from_pack --out DIR --stage queries [--seeds 42,43] [--processes P]
    python -m tips.fit.cache.from_pack --out DIR --stage r2scan
    python -m tips.fit.cache.from_pack --pack PACK --out DIR --stage all

labels    splits, static and spectral nodes, MD tables, anharmonic targets, material lists, catalog and settings
cache     (GPU) features and QHA labels of the structures, chunk by chunk. Complete chunks are skipped.
finalize  manifests of the cache and its feature sidecars, after all chunks
targets   labels of the fixed validation (and test) grids
queries   training queries of each seed for all epochs
r2scan    inputs of the r2SCAN fit. It needs only the labels stage.

Use the result with TIPS_CATALOG=DIR/catalog.yaml and TIPS_DATA_ROOT=DIR.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tips.fit.cache.pack_stages.cache import build_cache, finalize
from tips.fit.cache.pack_stages.folder import CHUNK_SIZE
from tips.fit.cache.pack_stages.labels import build_labels
from tips.fit.cache.pack_stages.queries import fixed_targets, training_queries
from tips.fit.cache.pack_stages.r2scan import build_r2scan

STAGES = ("labels", "cache", "finalize", "targets", "queries", "r2scan", "all")
DEFAULT_CONFIG = Path(__file__).resolve().parents[4] / "configs" / "base" / "tip-0p1.yaml"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pack", type=Path, help="labels: root of the data pack (later stages read it from DIR)")
    parser.add_argument("--out", type=Path, required=True, help="output folder DIR")
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--materials", type=Path, help="labels: file with the material ids of a smaller build")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE, help="labels: structures per chunk")
    parser.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_PROCID", "0")),
                        help="cache, targets: index of this job (default SLURM_PROCID)")
    parser.add_argument("--shards", type=int, default=int(os.environ.get("SLURM_NTASKS", "1")),
                        help="cache, targets: number of jobs (default SLURM_NTASKS)")
    parser.add_argument("--device", default="cuda", help="cache: device of uma-s-1p1")
    parser.add_argument("--batch-size", type=int, default=8, help="cache: structures per feature batch")
    parser.add_argument("--max-atoms", type=int, default=4096, help="cache: atoms per block-feature batch")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="targets, queries: base config")
    parser.add_argument("--splits", default="validation", help="targets: comma-separated splits (validation,test)")
    parser.add_argument("--seeds", help="queries: comma-separated seeds (default: all of the config)")
    parser.add_argument("--processes", type=int, help="queries: CPU workers (default: every CPU)")
    parser.add_argument("--epochs", help="queries: START:STOP (default: as many as the longest training needs)")
    return parser


def _run_stage(stage: str, args: argparse.Namespace) -> Any:
    shard, shards = (0, 1) if args.stage == "all" else (args.shard, args.shards)
    if stage == "labels":
        if args.pack is None:
            raise SystemExit("--stage labels needs --pack")
        return build_labels(args.pack, args.out, materials_file=args.materials, chunk_size=args.chunk_size)
    if stage == "cache":
        return build_cache(args.out, shard=shard, shards=shards, device=args.device, batch_size=args.batch_size,
                           max_atoms=args.max_atoms)
    if stage == "finalize":
        return finalize(args.out)
    if stage == "targets":
        splits = [split for split in args.splits.split(",") if split]
        return fixed_targets(args.out, splits=splits, shard=shard, shards=shards)
    if stage == "queries":
        seeds = [int(seed) for seed in args.seeds.split(",")] if args.seeds else None
        return training_queries(args.out, args.config, seeds=seeds, processes=args.processes, epochs=args.epochs)
    return build_r2scan(args.out)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    stages = STAGES[:-1] if args.stage == "all" else (args.stage,)
    report = {stage: _run_stage(stage, args) for stage in stages}
    print(json.dumps(report, indent=1, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
