"""Compute and store the labels of the fixed validation or test grid of a cache.

    python -m tips.fit.cache.cache_fixed_targets --cache-root CACHE --split validation [--rank R --world-size W]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tips.data import CACHE_FORMAT_VERSION, DEFAULT_CACHE_ROOT, CachedQHADataset
from tips.fit.cache.files import (
    check_rank,
    rank_from_environment,
    sha256_lines,
    world_size_from_environment,
    write_json,
)
from tips.fit.cache.qha_source import CachedResponseProvider, fixed_target_digest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--fixed-cache-root", type=Path, help="default: CACHE/fixed-targets")
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--rank", type=int, default=rank_from_environment())
    parser.add_argument("--world-size", type=int, default=world_size_from_environment())
    parser.add_argument("--overwrite", action="store_true", help="compute stored labels again")
    return parser


def cache_rank(arguments: argparse.Namespace) -> dict[str, Any]:
    """Compute the labels of this rank's materials and return the summary that is stored next to them."""

    check_rank(arguments.rank, arguments.world_size)
    cache_root = arguments.cache_root.expanduser().resolve()
    fixed_cache_root = (
        arguments.fixed_cache_root.expanduser().resolve()
        if arguments.fixed_cache_root is not None
        else cache_root / "fixed-targets"
    )
    dataset = CachedQHADataset(
        cache_root,
        require_qha=True,
        split=arguments.split,
        query_grid="raw",
        as_torch=False,
    )
    query_spec = dict(dataset.manifest["query_specs"][arguments.split])
    query_digest = fixed_target_digest(arguments.split, query_spec)
    provider = CachedResponseProvider(
        fixed_cache_root=fixed_cache_root,
        lazy_fixed_splits=(arguments.split,),
        overwrite_fixed_targets=arguments.overwrite,
    )
    assigned_indices = list(range(arguments.rank, len(dataset), arguments.world_size))
    material_ids: list[str] = []
    for completed, index in enumerate(assigned_indices, start=1):
        item = dataset[index]
        material_id = str(item["material_id"])
        provider(
            item["qha_primitives"],
            material_id=material_id,
            sample_index=index,
            draw_index=index,
            query_kind=arguments.split,
            query_spec=query_spec,
        )
        material_ids.append(material_id)
        if completed % 100 == 0 or completed == len(assigned_indices):
            print(
                f"rank={arguments.rank} split={arguments.split} "
                f"completed={completed}/{len(assigned_indices)}",
                flush=True,
            )

    diagnostics = provider.diagnostics()
    summary = {
        "format_version": CACHE_FORMAT_VERSION,
        "configuration_digest": dataset.manifest.get("configuration_digest"),
        "query_digest": query_digest,
        "split": arguments.split,
        "rank": arguments.rank,
        "world_size": arguments.world_size,
        "record_count": len(material_ids),
        "material_id_sha256": sha256_lines(material_ids),
        "fixed_cache_hit_count": diagnostics["fixed_cache_hit_count"],
        "fixed_cache_write_count": diagnostics["fixed_cache_write_count"],
    }
    run_root = fixed_cache_root / "_runs" / arguments.split / query_digest
    write_json(run_root / f"rank-{arguments.rank:05d}.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    summary = cache_rank(_parser().parse_args(argv))
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
