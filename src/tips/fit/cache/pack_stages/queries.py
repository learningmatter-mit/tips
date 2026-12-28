"""The targets and queries stages of from_pack."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from pathlib import Path

import pyarrow.parquet as pq
import yaml

from tips.fit import base, build
from tips.fit.cache import cache_fixed_targets, precompute_training_queries
from tips.fit.cache.files import write_text

from .folder import CACHE, CATALOG, dataset_path, log

# The training job (src/tips/fit/jobs/train.sh) must use the same value.
MAX_RESAMPLE_ATTEMPTS = 20


def load_base_config(out: Path, config: Path) -> dict:
    """The base config with the paths of this folder's datasets."""

    os.environ["TIPS_CATALOG"] = str((Path(out) / CATALOG).resolve())
    os.environ.setdefault("TIPS_DATA_ROOT", str(Path(out).resolve()))
    return base.load_config(config)


def fixed_targets(out: Path, *, splits: Sequence[str] = ("validation",), shard: int = 0,
                  shards: int = 1) -> list[dict]:
    """Compute the labels of the fixed grids (cache_fixed_targets)."""

    summaries = []
    for split in splits:
        argv = ["--cache-root", str(dataset_path(out, CACHE)), "--split", split, "--rank", str(shard),
                "--world-size", str(shards)]
        log(f"targets: {split} (shard {shard}/{shards})")
        cache_fixed_targets.main(argv)
        summaries.append({"split": split, "shard": shard})
    return summaries


def query_epochs(config: dict, draws_per_epoch: int) -> int:
    """Number of epochs that the longest training of any trunk draws, plus one."""

    most = 0
    for spec in config["trunks"].values():
        experiment = build.merge(config["experiment"], spec.get("experiment") or {})
        gpus = int((spec.get("resources") or {}).get("gpus", 1))
        most = max(most, int(experiment["training"]["max_steps"]) * int(experiment["loader"]["max_structures"]) * gpus)
    return math.ceil(most / max(draws_per_epoch, 1)) + 1


def training_queries(out: Path, config: Path, *, seeds: Sequence[int] | None = None, processes: int | None = None,
                     epochs: str | None = None) -> list[str]:
    """Render the config of each member and precompute its training queries (precompute_training_queries)."""

    resolved = load_base_config(out, config)
    trunk = min(resolved["trunks"])
    chosen = [int(s) for s in (seeds or resolved["seeds"])]
    written = []
    for seed in chosen:
        if seed not in resolved["seeds"]:
            raise SystemExit(f"seed {seed} is not a seed of {config} ({resolved['seeds']})")
        member = resolved["seeds"].index(seed)
        mapping = base.member_config(resolved, trunk, member, Path(out) / "runs")
        path = Path(out) / "configs" / f"queries-s{seed}.yaml"
        write_text(path, yaml.safe_dump(mapping, sort_keys=False, width=1_000_000))
        target = Path(mapping["provider"]["precomputed_queries"])
        if epochs is None:
            draws = len(pq.read_table(dataset_path(out, CACHE) / "split_manifest.parquet", columns=["split"],
                                      filters=[("split", "=", "train")]))
            span = f"0:{query_epochs(resolved, draws)}"
        else:
            span = epochs
        argv = ["--config", str(path), "--output", str(target), "--max-resample-attempts", str(MAX_RESAMPLE_ATTEMPTS),
                "--fast", "--epochs", span]
        if processes:
            argv += ["--processes", str(processes)]
        log(f"queries: seed {seed} -> {target} (epochs {span})")
        precompute_training_queries.main(argv)
        written.append(str(target))
    return written
