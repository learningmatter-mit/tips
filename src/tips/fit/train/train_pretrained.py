"""Train one base member on the query provider of its config.

    python -m tips.fit.train.train_pretrained --config CONFIG --run-dir RUN [--resume CKPT]

jobs/train.sh runs it under torchrun.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path

from tips.fit import catalog
from tips.fit.cache.qha_source import CachedResponseProvider, cache_melting_points
from tips.training import (
    PAUSE_EXIT_CODE,
    ExperimentConfig,
    TrainingPaused,
    resolve_config,
    save_resolved_config,
    train,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--max-resample-attempts", type=int, default=50)
    return parser


# Settings of ``config.provider`` that CachedResponseProvider takes under their own names.
SETTINGS = (
    "classical_queries_per_material", "qha_temperature_melting_factor", "qha_temperature_melting_taper",
    "md_states_per_material", "md_pairs_per_material", "md_min_theta_eff_K", "md_weight_factor",
    "md_polymorph_states_per_pair", "qha_pair_states", "qha_pair_min_temperature_K", "qha_pair_max_temperature_K",
    "qha_pair_max_pressure_GPa", "qha_pair_zero_pressure_fraction",
)
# The tables of MD states and polymorph pairs, and the label weights of the MD states.
MD_SETTINGS = (
    "md_pairs_path", "md_states_path", "md_polymorph_pairs_path", "qha_pair_table_path", "md_label_weight_column",
    "md_anharmonic_target_path",
)
# Settings that build_provider reads or renames.
OTHER_SETTINGS = ("queries_per_material", "precomputed_queries", "md_weight_materials")


def _check_cache(root: str | Path, what: str, cache_root: Path) -> None:
    """Training inputs computed from a cache must come from the config's own."""

    made_from = json.loads((Path(root) / "manifest.json").read_text(encoding="utf-8")).get("cache_configuration_digest")
    manifest = json.loads((cache_root / "manifest.json").read_text(encoding="utf-8"))
    if made_from != manifest.get("configuration_digest"):
        raise ValueError(f"{what} {root} belong to another cache.")


def build_provider(
    config: ExperimentConfig, max_resample_attempts: int, *, md_queries: bool = True
) -> CachedResponseProvider:
    """The query provider of ``config.provider``.  ``md_queries=False`` leaves out the MD tables."""

    unknown = set(config.provider) - {*SETTINGS, *MD_SETTINGS, *OTHER_SETTINGS}
    if unknown:
        raise ValueError(f"Unknown provider settings: {sorted(unknown)}")
    settings = {key: value for key, value in config.provider.items() if value is not None}
    names = {*SETTINGS, *MD_SETTINGS} if md_queries else SETTINGS
    values = {key: settings[key] for key in names if key in settings}
    if "precomputed_queries" in settings:
        _check_cache(settings["precomputed_queries"], "Precomputed queries", config.cache_root)
    if "md_anharmonic_target_path" in values:
        _check_cache(values["md_anharmonic_target_path"], "Anharmonic targets", config.cache_root)
    melting = values.get("qha_temperature_melting_factor", 0.0) > 0.0
    weighted = settings.get("md_weight_materials")
    return CachedResponseProvider(
        train_queries_per_material=int(settings.get("queries_per_material", 1)),
        base_seed=config.seed,
        max_resample_attempts=max_resample_attempts,
        fixed_cache_root=config.cache_root / "fixed-targets",
        mask_fixed_targets=True,
        precomputed_root=settings.get("precomputed_queries"),
        md_weight_materials=Path(weighted).read_text().split() if weighted else None,
        melting_points=cache_melting_points(config.cache_root) if melting else None,
        **values,
    )


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    resolved = resolve_config(arguments.config)
    config = catalog.experiment_config(resolved.mapping)  # the run records the dataset names, unresolved
    run_dir = arguments.run_dir or config.run_root / "initial"
    if int(os.environ.get("RANK", "0")) == 0:
        save_resolved_config(resolved, run_dir)
    provider = build_provider(config, arguments.max_resample_attempts)
    try:
        result = train(config, run_dir=run_dir, resume=arguments.resume, query_provider=provider)
    except TrainingPaused as paused:  # TrainingConfig.loss_rollback
        if int(os.environ.get("RANK", "0")) == 0:
            record = {"run_dir": str(run_dir), "paused": True, "step": paused.step, "checkpoint": paused.checkpoint}
            print(json.dumps(record))
        return PAUSE_EXIT_CODE
    if int(os.environ.get("RANK", "0")) == 0:
        print(
            json.dumps(
                {
                    "run_dir": str(result.run_dir),
                    "step": result.step,
                    "best_validation_metrics": result.best_validation_metrics,
                    "query_provider": provider.diagnostics(),
                },
                sort_keys=True,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
