"""Frenkel-Ladd absolute free energy of one crystal with the microUMA LAMMPS plugin.

A run has an optional NPT stage that averages the cell, a fixed-cell calibration of the Einstein
springs, and independent replicas that switch forward and backward to the Einstein crystal. Each
stage has a manifest with a digest of its inputs, so running a command again resumes it.

Units are eV, angstrom, amu, fs, K, and GPa unless a name says otherwise.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from .fl_config import (
    ConfigurationError,
    FLScientificRejection,
    FrenkelLaddConfig,
    FrenkelLaddError,
    FrenkelLaddSchedule,
    NPTConfig,
    NPTScientificRejection,
    SpringCalibrationConfig,
)
from .fl_lammps_input import (
    render_npt_input,
    render_spring_calibration_input,
    render_switching_input,
)
from .fl_switching import analyze_frenkel_ladd
from .fl_workflow import run_frenkel_ladd


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="generate and execute a JSON configuration")
    run_parser.add_argument("config", type=Path)
    run_parser.add_argument(
        "--dry-run", action="store_true", help="write the available inputs without launching LAMMPS"
    )
    run_parser.add_argument("--stop-after", choices=("npt",), help="stop after the completed NPT stage")
    analyze_parser = subparsers.add_parser("analyze", help="reanalyze completed switching replicas")
    analyze_parser.add_argument("run_directory", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Command line of ``python -m tips.labels.md fl``."""

    args = _build_parser().parse_args(argv)
    try:
        if args.command == "run":
            result = run_frenkel_ladd(args.config, dry_run=args.dry_run, stop_after=args.stop_after)
        else:
            result = analyze_frenkel_ladd(args.run_directory)
    except (ConfigurationError, FrenkelLaddError, FileNotFoundError) as error:
        raise SystemExit(f"error: {error}") from error
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


__all__ = [
    "ConfigurationError",
    "FLScientificRejection",
    "FrenkelLaddConfig",
    "FrenkelLaddError",
    "FrenkelLaddSchedule",
    "NPTConfig",
    "NPTScientificRejection",
    "SpringCalibrationConfig",
    "analyze_frenkel_ladd",
    "main",
    "render_npt_input",
    "render_spring_calibration_input",
    "render_switching_input",
    "run_frenkel_ladd",
]


if __name__ == "__main__":
    main()
