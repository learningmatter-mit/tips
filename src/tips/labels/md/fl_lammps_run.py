"""Locate LAMMPS and its microUMA plugin, run one stage, and parse its timing."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from tips.microuma.pretrained import native_library_path, pretrained_model_path

from .fl_config import FrenkelLaddConfig, FrenkelLaddError, NPTScientificRejection, _positive_float
from .fl_records import _artifact_record, _stage_manifest, _update_stage

# Error emitted by LAMMPS fix nph (base and Kokkos) when a tilt exceeds 1.5 box lengths.
_NPT_SHEAR_ERROR = "has tilted box too far in one step"
_LAMMPS_LOOP_RE = re.compile(
    r"Loop time of\s+(?P<seconds>[0-9.eE+-]+)\s+on\s+"
    r"(?P<processes>\d+)\s+procs?\s+for\s+"
    r"(?P<steps>\d+)\s+steps?\s+with\s+(?P<atoms>\d+)\s+atoms?"
)


def parse_lammps_performance(text: str, timestep_fs: float) -> dict[str, Any]:
    """Summarize the ``Loop time`` lines of one LAMMPS log."""

    timestep = _positive_float(timestep_fs, "timestep_fs")
    loops: list[dict[str, int | float]] = []
    for match in _LAMMPS_LOOP_RE.finditer(text):
        seconds = float(match.group("seconds"))
        processes = int(match.group("processes"))
        steps = int(match.group("steps"))
        atoms = int(match.group("atoms"))
        if steps == 0:
            continue
        if not math.isfinite(seconds) or seconds <= 0.0 or processes <= 0 or atoms <= 0:
            raise FrenkelLaddError(f"LAMMPS reported invalid timing: {match.group(0)}")
        steps_per_second = steps / seconds
        loops.append(
            {
                "seconds": seconds,
                "processes": processes,
                "steps": steps,
                "atoms": atoms,
                "steps_per_second": steps_per_second,
                "atom_steps_per_second": atoms * steps_per_second,
                "simulated_ns_per_day": steps_per_second * timestep * 0.0864,
            }
        )
    if not loops:
        raise FrenkelLaddError("LAMMPS log contains no completed positive-step timing record")
    total_seconds = float(sum(float(loop["seconds"]) for loop in loops))
    total_steps = int(sum(int(loop["steps"]) for loop in loops))
    atom_steps = float(sum(int(loop["atoms"]) * int(loop["steps"]) for loop in loops))
    return {
        "loop_count": len(loops),
        "loop_seconds": total_seconds,
        "steps": total_steps,
        "steps_per_second": total_steps / total_seconds,
        "atom_steps_per_second": atom_steps / total_seconds,
        "simulated_ns_per_day": total_steps / total_seconds * timestep * 0.0864,
        "loops": loops,
    }


def _resolve_model(model: str | os.PathLike[str]) -> Path:
    if isinstance(model, os.PathLike):
        path = Path(model).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"model weights do not exist: {path}")
        return path
    candidate = Path(model).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    if candidate.suffix or "/" in model or "\\" in model:
        raise FileNotFoundError(f"model weights do not exist: {candidate.resolve()}")
    return pretrained_model_path(model, artifact="weights")


def _resolve_executable(value: Path | None) -> Path:
    candidate = value or os.environ.get("LAMMPS_BIN") or shutil.which("lmp")
    if not candidate:
        raise FrenkelLaddError("LAMMPS is unavailable; set lammps_executable or LAMMPS_BIN")
    path = Path(candidate).expanduser().resolve(strict=True)
    if not path.is_file() or not os.access(path, os.X_OK):
        raise FrenkelLaddError(f"LAMMPS executable is not executable: {path}")
    return path


def _resolve_runtime(config: FrenkelLaddConfig, *, require_execution: bool) -> dict[str, Any]:
    """Records of the model, core, plugin, and LAMMPS files. The last three may be None in a dry run."""

    model = _resolve_model(config.model)
    core = config.core_library or os.environ.get("MICROUMA_CORE_LIBRARY")
    if not core and require_execution:
        core = native_library_path()
    plugin = config.plugin_library or os.environ.get("MICROUMA_PLUGIN")
    lammps = config.lammps_executable
    if require_execution:
        if not core:
            raise FrenkelLaddError("native core is unavailable; set core_library or MICROUMA_CORE_LIBRARY")
        if not plugin:
            raise FrenkelLaddError("LAMMPS plugin is unavailable; set plugin_library or MICROUMA_PLUGIN")
        lammps = _resolve_executable(lammps)
    paths = {"model": model, "core": core, "plugin": plugin, "lammps": lammps}
    return {name: _artifact_record(Path(path)) if path else None for name, path in paths.items()}


def _lammps_environment(core: str, plugin: str) -> dict[str, str]:
    """Environment of a one-process LAMMPS run.

    Launcher variables inherited from srun make Open MPI try to rejoin the parent's step, so they are removed.
    """

    environment = {
        name: value for name, value in os.environ.items() if not name.startswith(("PMI_", "PMIX_", "OMPI_", "SLURM_"))
    }
    plugin_paths = (str(Path(plugin).parent), environment.get("LAMMPS_PLUGIN_PATH"))
    environment["LAMMPS_PLUGIN_PATH"] = ":".join(path for path in plugin_paths if path)
    environment["MICROUMA_CORE_LIBRARY"] = str(core)
    return environment


def _volume_runaway(marker: Path) -> NPTScientificRejection:
    """Rejection described by the marker file that the NPT input writes."""

    try:
        name, *fields = marker.read_text(encoding="utf-8").split()
        initial_volume, equilibrated_volume, volume_ratio = map(float, fields)
        if name != "volume-runaway" or not all(map(math.isfinite, (initial_volume, equilibrated_volume, volume_ratio))):
            raise ValueError("unexpected rejection marker contents")
    except (OSError, ValueError) as error:
        raise FrenkelLaddError(f"cannot parse NPT rejection marker: {marker}") from error
    return NPTScientificRejection(
        "volume-runaway",
        "NPT volume exceeded twice its initial value after equilibration",
        diagnostics={
            "initial_volume_A3": initial_volume,
            "equilibrated_volume_A3": equilibrated_volume,
            "equilibrated_to_initial_volume_ratio": volume_ratio,
            "maximum_volume_ratio": 2.0,
        },
    )


def _run_lammps(
    runtime: Mapping[str, Any],
    config: FrenkelLaddConfig,
    input_path: Path,
    stage_directory: Path,
) -> dict[str, Any]:
    """Run one stage, record its outcome in the stage manifest, and return its timing."""

    log = stage_directory / "log.lammps"
    screen = stage_directory / "screen.log"
    rejection_marker = stage_directory / "npt-rejection.txt"
    kokkos = ["-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos", "neigh", "full", "newton", "off", "gpu/aware", "off"]
    weights = ["-var", "microuma_weights", runtime["model"]["path"]]
    files = ["-in", str(input_path), "-log", str(log)]
    command = [runtime["lammps"]["path"], *config.lammps_arguments, *kokkos, *weights, *files]
    environment = _lammps_environment(runtime["core"]["path"], runtime["plugin"]["path"])
    started_unix_s = time.time()
    started_monotonic_s = time.monotonic()
    stage_record = json.loads(_stage_manifest(stage_directory).read_text(encoding="utf-8"))
    _update_stage(
        stage_directory,
        status="running",
        attempt=int(stage_record.get("attempt", 0)) + 1,
        command=command,
        started_unix_s=started_unix_s,
    )
    rejection_marker.unlink(missing_ok=True)
    with screen.open("w", encoding="utf-8") as output:
        result = subprocess.run(
            command,
            cwd=stage_directory,
            env=environment,
            stdout=output,
            stderr=subprocess.STDOUT,
            check=False,
        )
    outcome = {
        "returncode": result.returncode,
        "process_wall_seconds": time.monotonic() - started_monotonic_s,
        "completed_unix_s": time.time(),
    }
    rejection = None
    if result.returncode:
        tail = screen.read_text(encoding="utf-8", errors="replace")[-8_000:]
        shear_errors = [line for line in tail.splitlines() if _NPT_SHEAR_ERROR in line]
        if not shear_errors:
            _update_stage(stage_directory, status="failed", **outcome)
            raise FrenkelLaddError(f"LAMMPS stage failed with exit code {result.returncode}: {stage_directory}\n{tail}")
        # The crystal shears without bound, which is a property of the state.
        rejection = NPTScientificRejection(
            "npt-cell-shear",
            "NPT cell tilted beyond the LAMMPS limit of 1.5 box lengths",
            diagnostics={"lammps_error": shear_errors[-1].strip()},
        )
    elif rejection_marker.is_file():
        rejection = _volume_runaway(rejection_marker)
    if rejection is not None:
        _update_stage(stage_directory, status="rejected", **outcome, rejection=rejection.to_dict())
        raise rejection
    try:
        performance = parse_lammps_performance(log.read_text(encoding="utf-8", errors="replace"), config.timestep_fs)
    except (OSError, FrenkelLaddError) as error:
        _update_stage(stage_directory, status="failed", **outcome, timing_error=str(error))
        raise FrenkelLaddError(
            f"LAMMPS completed but timing could not be parsed: {stage_directory}: {error}"
        ) from error
    performance["process_wall_seconds"] = outcome.pop("process_wall_seconds")
    performance["started_unix_s"] = started_unix_s
    performance["completed_unix_s"] = outcome["completed_unix_s"]
    _update_stage(stage_directory, status="ran", **outcome, performance=performance)
    return performance


def _validate_stage_performance(performance: Mapping[str, Any], *, expected_steps: int, expected_atoms: int) -> None:
    """Check the step and atom counts of a finished stage against its inputs."""

    if int(performance["steps"]) != expected_steps:
        raise FrenkelLaddError(f"LAMMPS timing reports {performance['steps']} steps, expected {expected_steps}")
    atom_counts = {int(loop["atoms"]) for loop in performance["loops"]}
    if atom_counts != {expected_atoms}:
        raise FrenkelLaddError(f"LAMMPS timing reports atom counts {sorted(atom_counts)}, expected {expected_atoms}")
