"""Precompute the QHA part of the training queries of a run.

A query depends on the provider settings, the epoch and the draw of the sampler (row and position). A run whose
provider names ``precomputed_queries: OUTPUT`` reads the stored queries and computes the draws that the table lacks. MD
queries are always drawn online. A run refuses a table made with other settings.

    python -m tips.fit.cache.precompute_training_queries --config CONFIG --output QUERIES
        --max-resample-attempts 20 [--fast]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import multiprocessing as mp
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tips.clustering import ClusterBalancedSampler
from tips.data import CachedQHADataset
from tips.fit import catalog
from tips.fit.cache.files import write_json
from tips.fit.cache.qha_source import (
    PRECOMPUTED_COUNTERS,
    CachedResponseProvider,
    write_precomputed_epoch,
)
from tips.fit.train.train_pretrained import build_provider
from tips.training import ExperimentConfig

_WORKER: dict[str, Any] = {}


def training_dataset(config: ExperimentConfig) -> CachedQHADataset:
    """The training rows of ``tips.training.train``, in its order."""

    return CachedQHADataset(config.cache_root, split="train", query_grid="train")


def computing_provider(
    config: ExperimentConfig, max_resample_attempts: int
) -> CachedResponseProvider:
    """The provider of the config without the precomputed queries."""

    settings = {k: v for k, v in config.provider.items() if k != "precomputed_queries"}
    return build_provider(
        dataclasses.replace(config, provider=settings), max_resample_attempts, md_queries=False
    )


def _initialize(config_path: str, max_resample_attempts: int) -> None:
    config = catalog.experiment_config(config_path)
    _WORKER["provider"] = computing_provider(config, max_resample_attempts)
    _WORKER["dataset"] = training_dataset(config)


def evaluate_draws(
    provider: CachedResponseProvider,
    dataset: CachedQHADataset,
    epoch: int,
    draws: Sequence[tuple[int, int]],
) -> list[tuple[int, int, str, int, dict[str, Any], list[int]]]:
    """Entries for ``write_precomputed_epoch`` of the ``(row, position)`` draws."""

    provider.set_epoch(epoch)
    entries = []
    for row_index, position in draws:
        row = dataset.rows[row_index]
        chunk = dataset._chunk(str(row["chunk_path"]))
        primitives = dataset._primitives(chunk, int(row["chunk_row"]))
        before = provider.diagnostics()
        result, quantum = provider.qha_training_queries(
            primitives,
            sample_index=row_index,
            draw_index=position,
            query_spec=dataset.query_spec,
            material_id=str(row["material_id"]),
        )
        after = provider.diagnostics()
        increments = [after[name] - before[name] for name in PRECOMPUTED_COUNTERS]
        entries.append((position, row_index, str(row["material_id"]), quantum, result, increments))
    return entries


def _evaluate(task: tuple[int, list[tuple[int, int]]]) -> list[tuple[Any, ...]]:
    epoch, draws = task
    return evaluate_draws(_WORKER["provider"], _WORKER["dataset"], epoch, draws)


def qha_draws(
    dataset: CachedQHADataset, sampler: ClusterBalancedSampler, epoch: int
) -> list[tuple[int, int]]:
    """``(row, position)`` of the draws of an epoch whose materials have QHA labels."""

    sampler.set_epoch(epoch)
    return [
        (int(row), int(position))
        for row, position in sampler
        if bool(dataset.rows[int(row)].get("has_qha", True))
    ]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, required=True, help="experiment config of the run")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--max-resample-attempts", type=int, default=50, help="the value of the training job"
    )
    parser.add_argument(
        "--epochs",
        help="START:STOP (default: as many as the training needs, plus one)",
    )
    parser.add_argument("--processes", type=int, default=os.cpu_count(), help="CPU workers")
    parser.add_argument("--chunk", type=int, default=64, help="draws per task")
    parser.add_argument(
        "--fast", action="store_true", help="fit the states of an epoch in batches, with the same results"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    config = catalog.experiment_config(arguments.config)
    dataset = training_dataset(config)
    provider = computing_provider(config, arguments.max_resample_attempts)
    sampler = ClusterBalancedSampler(dataset.representative_ids, seed=config.seed)
    if arguments.epochs:
        start, stop = (int(value) for value in arguments.epochs.split(":"))
    else:
        start = 0
        draws = config.training.max_steps * config.loader.max_structures
        stop = math.ceil(draws / len(sampler)) + 1
    manifest = {
        "settings": provider.training_query_settings(dataset.query_spec),
        "cache_configuration_digest": dataset.manifest.get("configuration_digest"),
        "draws_per_epoch": len(sampler),
        "config": str(arguments.config),
    }
    if arguments.fast:
        return _fast(arguments, provider, dataset, sampler, start, stop, manifest)
    write_json(arguments.output / "manifest.json", manifest)
    context = mp.get_context("fork")
    initargs = (str(arguments.config), arguments.max_resample_attempts)
    with context.Pool(arguments.processes, initializer=_initialize, initargs=initargs) as pool:
        for epoch in range(start, stop):
            began = time.perf_counter()
            draws = qha_draws(dataset, sampler, epoch)
            tasks = [
                (epoch, draws[index : index + arguments.chunk])
                for index in range(0, len(draws), arguments.chunk)
            ]
            entries = [entry for part in pool.imap_unordered(_evaluate, tasks) for entry in part]
            directory = write_precomputed_epoch(arguments.output, epoch, len(sampler), entries)
            record = {
                "epoch": epoch,
                "qha_draws": len(entries),
                "seconds": round(time.perf_counter() - began, 1),
                "directory": str(directory),
            }
            print(json.dumps(record), flush=True)
    return 0


_FAST: dict[str, Any] = {}


def _private_epoch() -> None:
    """Give a worker its own epoch, which forked processes would share otherwise."""

    provider = _FAST["builder"].provider
    provider._epoch = mp.get_context("fork").Value("q", 0)


def _fast_epoch(epoch: int) -> dict[str, Any]:
    """Write the queries of an epoch and return its record."""

    builder, dataset, sampler, output = (
        _FAST[name] for name in ("builder", "dataset", "sampler", "output")
    )
    began = time.perf_counter()
    entries = builder.evaluate_epoch(epoch, qha_draws(dataset, sampler, epoch))
    directory = write_precomputed_epoch(output, epoch, len(sampler), entries)
    return {
        "epoch": epoch,
        "qha_draws": len(entries),
        "seconds": round(time.perf_counter() - began, 1),
        "equilibrium_fits": builder.equilibrium_fits,
        "directory": str(directory),
    }


def _fast(arguments, provider, dataset, sampler, start, stop, manifest) -> int:
    """Write the epochs with FastQueryBuilder. Forked workers share the prepared materials and take one epoch each."""

    import torch

    from tips.fit.cache.qha_fast import BUILDER_VERSION, FastQueryBuilder

    if arguments.processes > 1:
        torch.set_num_threads(1)  # threads do not survive the fork
    builder = FastQueryBuilder(provider, dataset, processes=arguments.processes)
    manifest["builder"] = BUILDER_VERSION
    write_json(arguments.output / "manifest.json", manifest)
    began = time.perf_counter()
    builder.prepare([index for index, row in enumerate(dataset.rows) if row.get("has_qha", True)])
    seconds = round(time.perf_counter() - began, 1)
    print(json.dumps({"prepared_materials": len(builder.materials), "seconds": seconds}), flush=True)
    _FAST.update(builder=builder, dataset=dataset, sampler=sampler, output=arguments.output)
    epochs = list(range(start, stop))
    try:
        if arguments.processes > 1 and len(epochs) > 1:
            builder.close()
            builder.processes = 1
            context = mp.get_context("fork")
            workers = min(arguments.processes, len(epochs))
            with context.Pool(workers, initializer=_private_epoch) as pool:
                for record in pool.imap_unordered(_fast_epoch, epochs):
                    print(json.dumps(record), flush=True)
        else:
            for epoch in epochs:
                print(json.dumps(_fast_epoch(epoch)), flush=True)
    finally:
        builder.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
