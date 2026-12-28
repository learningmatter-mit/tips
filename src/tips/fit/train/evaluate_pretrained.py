"""Evaluate a checkpoint on the fixed QHA grid of a split.

    python -m tips.fit.train.evaluate_pretrained --config CONFIG --checkpoint RUN/last --output-dir DIR [--split test]

jobs/evaluate.sh runs it under torchrun.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path

from tips.evaluation import evaluate
from tips.fit import catalog
from tips.fit.cache.qha_source import CachedResponseProvider


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--max-structures-per-batch", type=int, default=1)
    parser.add_argument("--max-expanded-atom-queries", type=int, default=1_000_000)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    config = catalog.experiment_config(arguments.config)
    provider = CachedResponseProvider(fixed_cache_root=config.cache_root / "fixed-targets")
    checkpoint = arguments.checkpoint / "best" if arguments.checkpoint.is_dir() else arguments.checkpoint
    result = evaluate(
        config,
        checkpoint=checkpoint,
        output_dir=arguments.output_dir,
        query_provider=provider,
        split=arguments.split,
        max_structures_per_batch=arguments.max_structures_per_batch,
        max_expanded_atom_queries=arguments.max_expanded_atom_queries,
    )
    if int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps({"output_dir": str(result.output_dir)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
