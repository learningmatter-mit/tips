"""Frenkel-Ladd campaigns of the molecular-dynamics labels, started from a QHA dataset.

``init`` selects materials and states, ``run-shard --stage npt`` prepares their cells, and
``collect-npt`` gates them and writes the FL tasks. ``run-shard --stage fl`` then runs spring
calibration and switching, and ``collect-fl`` writes the free energies.

:func:`tips.labels.qha.io.export_md_dataset` writes the dataset. See docs/labels_md.md.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from .campaign_collect import collect_fl, collect_npt, reopen_fl
from .campaign_init import initialize_campaign
from .campaign_run import run_shard, run_task
from .campaign_settings import DEFAULT_MAXIMUM_SUPERCELL_ATOMS, DatasetCampaignError
from .campaign_store import manifest_count
from .fl_config import FrenkelLaddError


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)
    initialize = subparsers.add_parser("init", help="create a campaign from a QHA dataset")
    add = initialize.add_argument
    add("--dataset", type=Path, required=True)
    add("--root", type=Path, required=True)
    temperatures = initialize.add_mutually_exclusive_group()
    temperatures.add_argument("--temperatures-k", type=float, nargs="+")
    temperatures.add_argument("--temperature-fractions", type=float, nargs="+", help="fractions of the melting point")
    temperatures.add_argument(
        "--state-list",
        type=Path,
        help="JSON lines of mpid, temperature_K, and optionally pressure_GPa; replaces the sampling and "
        "material filters",
    )
    add(
        "--pressure-range-gpa",
        type=float,
        nargs=2,
        metavar=("MINIMUM", "MAXIMUM"),
        help="draw one stratified pressure per state (default: zero pressure)",
    )
    add("--require-qha", action="store_true")
    add("--require-stable-center", action="store_true")
    add("--material-id", action="append", dest="material_ids")
    add("--limit", type=int)
    add("--model", default="omat-uma50")
    add("--npt-equilibration-ps", type=float, default=20.0)
    add("--npt-sampling-ps", type=float, default=40.0)
    add("--calibration-equilibration-ps", type=float, default=5.0)
    add("--calibration-sampling-ps", type=float, default=10.0)
    add("--endpoint-equilibration-ps", type=float, default=5.0)
    add("--switching-ps", type=float, default=30.0)
    add("--replicas", type=int, default=3)
    add("--replicas-per-gpu", type=int, default=3)
    add("--maximum-supercell-atoms", type=int, default=DEFAULT_MAXIMUM_SUPERCELL_ATOMS)
    add("--timestep-fs", type=float, default=1.0, help="spring calibration and switching")
    add("--npt-timestep-fs", type=float, help="default: --timestep-fs")
    add("--hydrogen-timestep-fs", type=float, help="cap for materials that contain hydrogen")
    add(
        "--fl-langevin-gjf",
        action="store_true",
        help="Gronbech-Jensen-Farago Langevin form for calibration and switching",
    )
    add(
        "--melting-point-factor",
        type=float,
        help="draw temperatures on [100 K, factor*Tm] (default: [100 K, Tm+500 K])",
    )
    add(
        "--seed-by-formula",
        action="store_true",
        help="seed temperature and pressure draws by reduced formula (default: by material ID)",
    )
    add(
        "--formula-shard",
        type=int,
        nargs=2,
        metavar=("INDEX", "COUNT"),
        help="keep only materials whose reduced formula hashes to INDEX modulo COUNT",
    )
    add("--base-seed", type=int, default=1_000_003)
    add(
        "--symmetry-tolerance-a",
        type=float,
        help="spglib tolerance [A] (default: select from 1e-4, 1e-3, and 1e-2 as the QHA label engine does)",
    )

    task = subparsers.add_parser("run-task", help="run one indexed material batch")
    shard = subparsers.add_parser(
        "run-shard", help="run the material tasks whose index is SHARD modulo SHARDS, one after another"
    )
    collect_npt_parser = subparsers.add_parser("collect-npt", help="gate NPT and write the FL tasks")
    collect_fl_parser = subparsers.add_parser("collect-fl", help="collect completed FL results")
    reopen = subparsers.add_parser(
        "reopen-fl", help="reopen the calibration rejections that the current fl_gate tolerates"
    )
    count = subparsers.add_parser("count", help="print the number of material tasks of a stage")
    for subparser in (task, shard, collect_npt_parser, collect_fl_parser, reopen, count):
        subparser.add_argument("--root", type=Path, required=True)
    for subparser in (task, shard, count):
        subparser.add_argument("--stage", choices=("npt", "fl"), required=True)
    task.add_argument("--index", type=int, required=True)
    task.add_argument("--batch-size", type=int, default=1)
    shard.add_argument("--shard", type=int, default=0)
    shard.add_argument("--shards", type=int, default=1)
    collect_npt_parser.add_argument(
        "--allow-failed",
        action="store_true",
        help="leave states that still fail after retries out of FL (default: they block)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Command line of ``python -m tips.labels.md campaign``."""

    options = vars(_parser().parse_args(argv))
    command = options.pop("command")
    root = options.pop("root")
    try:
        if command == "count":
            print(manifest_count(root, options["stage"]))
            return
        if command == "init":
            for name in ("temperatures_K", "pressure_range_GPa", "symmetry_tolerance_A"):
                options[name] = options.pop(name.lower())
            result = initialize_campaign(options.pop("dataset"), root, **options)
        elif command == "run-task":
            result = run_task(root, **options)
        elif command == "run-shard":
            result = run_shard(root, **options)
        elif command == "collect-npt":
            result = collect_npt(root, **options)
        elif command == "collect-fl":
            result = collect_fl(root)
        else:
            result = reopen_fl(root)
    except (DatasetCampaignError, FrenkelLaddError, FileNotFoundError) as error:
        raise SystemExit(f"error: {error}") from error
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    if command in {"run-task", "run-shard"} and result["failed_states"]:
        raise SystemExit(1)


__all__ = [
    "DatasetCampaignError",
    "collect_fl",
    "collect_npt",
    "initialize_campaign",
    "main",
    "manifest_count",
    "reopen_fl",
    "run_shard",
    "run_task",
]


if __name__ == "__main__":
    main()
