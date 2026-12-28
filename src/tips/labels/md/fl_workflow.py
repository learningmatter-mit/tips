"""Stages of a Frenkel-Ladd run: optional NPT, spring calibration, and the switching replicas."""

from __future__ import annotations

import functools
import json
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .fl_config import (
    ConfigurationError,
    FrenkelLaddConfig,
    FrenkelLaddError,
    _validate_schedule_table,
)
from .fl_lammps_input import (
    _element_order,
    _load_atoms,
    _masses_by_type,
    _spring_type_layout,
    _write_extxyz,
    _write_lammps_data,
    render_npt_input,
    render_spring_calibration_input,
    render_switching_input,
)
from .fl_lammps_run import _resolve_runtime, _run_lammps, _validate_stage_performance
from .fl_records import (
    _artifact_record,
    _atomic_json,
    _completed_stage_result,
    _prepare_stage,
    _run_snapshot_matches,
    _same_artifact,
    _update_stage,
    _write_once,
)
from .fl_stage_output import (
    _analyze_calibration_dump,
    _analyze_npt_site_moments,
    _parse_cell_samples,
)
from .fl_switching import (
    _RUN_FORMAT,
    _execute_switching_tasks,
    _SwitchingTask,
    analyze_frenkel_ladd,
)
from .spring_groups import SpringGroupingError, resolve_spring_groups


@dataclass(frozen=True)
class _Run:
    """What the stages of one run share."""

    config: FrenkelLaddConfig
    dry_run: bool
    runtime: dict[str, Any]
    snapshot: dict[str, Any]
    structure_sha256: str
    spring_grouping: dict[str, Any]
    type_elements: tuple[str, ...]
    spring_type_labels: tuple[str, ...]

    def open_stage(
        self,
        directory: Path,
        name: str,
        atoms: Any,
        render: Callable[..., str],
        *,
        seed: int,
        inputs: Mapping[str, Any],
        force_skew: bool = True,
    ) -> tuple[Path, dict[str, Any] | None]:
        """Write the manifest and LAMMPS files of a stage and return its input path and completed result."""

        stage_inputs = {
            "config": self.snapshot,
            "spring_grouping": self.spring_grouping,
            "type_elements": self.type_elements,
            "spring_type_labels": self.spring_type_labels,
            **inputs,
        }
        stage = _prepare_stage(directory, name, stage_inputs)
        data_path = directory / "structure.data"
        _write_lammps_data(data_path, atoms, self.type_elements, force_skew=force_skew)
        input_path = directory / "in.lammps"
        text = render(self.config, data_path=data_path, elements=self.type_elements, seed=seed)
        _write_once(input_path, text)
        return input_path, _completed_stage_result(directory, stage)

    def execute(self, input_path: Path, *, expected_steps: int, expected_atoms: int) -> dict[str, Any]:
        performance = _run_lammps(self.runtime, self.config, input_path, input_path.parent)
        _validate_stage_performance(performance, expected_steps=expected_steps, expected_atoms=expected_atoms)
        return performance

    def dry_run_result(self, generated: Sequence[str], deferred: Sequence[str], **extra: Any) -> dict[str, Any]:
        return {
            "format": _RUN_FORMAT,
            "status": "dry-run",
            "output_directory": str(self.config.output_directory),
            "generated_stages": list(generated),
            "deferred_stages": list(deferred),
            **extra,
        }


def _load_config(
    config: FrenkelLaddConfig | Mapping[str, Any] | str | os.PathLike[str], stop_after: str | None
) -> FrenkelLaddConfig:
    """Resolve a configuration and check the files it names."""

    if isinstance(config, (str, os.PathLike)):
        config = FrenkelLaddConfig.from_json(config)
    elif not isinstance(config, FrenkelLaddConfig):
        config = FrenkelLaddConfig.from_mapping(config)
    if stop_after not in {None, "npt"}:
        raise ConfigurationError("stop_after must be null or 'npt'")
    if stop_after == "npt" and config.cell_mode != "npt":
        raise ConfigurationError("stop_after='npt' requires cell_mode='npt'")
    if not config.structure.is_file():
        raise ConfigurationError(f"structure does not exist: {config.structure}")
    output = config.output_directory
    if output == Path(output.anchor) or (output.exists() and not output.is_dir()):
        raise ConfigurationError(f"output_directory must be a directory below the root: {output}")
    if config.schedule.kind == "file":
        _validate_schedule_table(config.schedule.table_path, config.switching_steps)
    return config


def _group_springs(config: FrenkelLaddConfig, atoms: Any) -> dict[str, Any]:
    """Label the spring groups of the input cell and record its primitive volume."""

    volume = config.primitive_cell_volume_A3
    try:
        grouping = resolve_spring_groups(atoms, infer_translation_multiplicity=volume is None)
    except SpringGroupingError as error:
        raise ConfigurationError(f"cannot prepare FL spring groups: {error}") from error
    source = "configuration"
    if volume is None:
        volume = float(atoms.get_volume()) / int(grouping["translation_multiplicity"])
        source = "input-cell-volume-divided-by-translation-multiplicity"
    return {**grouping, "primitive_cell_volume_A3": volume, "primitive_cell_volume_source": source}


def _record_provenance(path: Path, provenance: dict[str, Any]) -> None:
    """Write the provenance of a run, or check it against the recorded one.

    A dry run may have recorded no core, plugin, or LAMMPS executable. A later run fills them in.
    """

    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        provenance = {**provenance, "created_unix_s": old.get("created_unix_s", provenance["created_unix_s"])}
        if old == provenance:
            return
        old_runtime, runtime = old.get("runtime", {}), provenance["runtime"]
        artifacts = {"structure", "schedule_table"}
        unchanged = (
            _same_artifact(old_runtime.get("model"), runtime["model"])
            and all(
                old_runtime.get(name) is None or _same_artifact(old_runtime[name], runtime[name])
                for name in ("core", "plugin", "lammps")
            )
            and all(_same_artifact(old.get(key), provenance[key]) for key in artifacts)
            and all(
                old.get(key) == provenance.get(key) for key in (set(old) | set(provenance)) - artifacts - {"runtime"}
            )
        )
        if not unchanged:
            raise FrenkelLaddError("runtime provenance changed since this run was prepared")
    _atomic_json(path, provenance)


def _provided_springs(run: _Run, elements: Sequence[str]) -> dict[str, float] | None:
    """Springs of the configuration per spring type, given per type or per element."""

    if run.config.spring_constants_eV_A2 is None:
        return None
    provided = dict(run.config.spring_constants_eV_A2)
    if set(provided) == set(run.spring_type_labels):
        return provided
    if set(provided) == set(elements):
        types = zip(run.spring_type_labels, run.type_elements, strict=True)
        return {label: provided[element] for label, element in types}
    raise ConfigurationError(
        f"spring_constants_eV_A2 keys must match either spring types ({', '.join(run.spring_type_labels)}) "
        f"or chemical elements ({', '.join(elements)})"
    )


def _npt_stage(run: _Run, atoms: Any) -> tuple[Any, dict[str, Any] | None]:
    """Average the cell in NPT and return the structure scaled to it and the stage result."""

    config = run.config
    stage_directory = config.output_directory / "01-npt"
    input_path, result = run.open_stage(
        stage_directory,
        "npt",
        atoms,
        render_npt_input,
        seed=config.base_seed,
        inputs={"structure_sha256": run.structure_sha256},
        force_skew=config.npt.barostat_spec.requires_triclinic_box,
    )
    if result is None and run.dry_run:
        return atoms, None
    if result is None:
        performance = run.execute(
            input_path,
            expected_steps=config.npt.equilibration_steps + config.npt.sampling_steps,
            expected_atoms=len(atoms),
        )
        cell, pressure, samples = _parse_cell_samples(stage_directory / "cell_samples.dat")
        result = {
            "averaged_cell_A": cell.tolist(),
            "mean_pressure_GPa": pressure,
            "sample_count": samples,
            "site_motion": _analyze_npt_site_moments(
                stage_directory / "site_moments.dump",
                stage_directory / "initial.dump",
                atoms,
                cell,
                stage_directory / "site_blocks.dump",
            ),
            "performance": performance,
        }
    prepared = atoms.copy()
    prepared.set_cell(np.asarray(result["averaged_cell_A"], dtype=np.float64), scale_atoms=True)
    reference_path = stage_directory / "fl-reference.extxyz"
    _write_extxyz(reference_path, prepared)
    cell_path = stage_directory / "equilibrium-cell.json"
    cell_record = {key: result[key] for key in ("averaged_cell_A", "mean_pressure_GPa", "sample_count")}
    if not cell_path.exists():
        _atomic_json(cell_path, cell_record)
    elif json.loads(cell_path.read_text(encoding="utf-8")) != cell_record:
        raise FrenkelLaddError(f"refusing to replace incompatible generated file: {cell_path}")
    artifacts = {
        "terminal_snapshot": _artifact_record(stage_directory / "final.dump"),
        "equilibrium_cell": _artifact_record(cell_path),
        "fl_reference": _artifact_record(reference_path),
        "cell_samples": _artifact_record(stage_directory / "cell_samples.dat"),
        "site_moments": _artifact_record(stage_directory / "site_moments.dump"),
        "site_blocks": _artifact_record(stage_directory / "site_blocks.dump"),
    }
    if result.get("artifacts") not in (None, artifacts):
        raise FrenkelLaddError("completed NPT artifacts disagree with its result")
    result["artifacts"] = artifacts
    _atomic_json(stage_directory / "result.json", result)
    _update_stage(stage_directory, status="complete", result=result)
    return prepared, result


def _calibration_stage(run: _Run, prepared: Any) -> dict[str, Any] | None:
    """Estimate the spring constants in NVT. Returns None in a dry run without a completed stage."""

    config = run.config
    stage_directory = config.output_directory / "02-spring-calibration"
    input_path, result = run.open_stage(
        stage_directory,
        "spring-calibration",
        prepared,
        render_spring_calibration_input,
        seed=config.base_seed + 1009,
        inputs={
            "structure_sha256": run.structure_sha256,
            "prepared_cell_A": np.asarray(prepared.cell).tolist(),
        },
    )
    if result is None and not run.dry_run:
        performance = run.execute(
            input_path,
            expected_steps=config.calibration.equilibration_steps + config.calibration.sampling_steps,
            expected_atoms=len(prepared),
        )
        result = _analyze_calibration_dump(stage_directory / "moments.dump", prepared, run.spring_type_labels, config)
        result["spring_type_labels"] = list(run.spring_type_labels)
        result["type_elements"] = list(run.type_elements)
        result["performance"] = performance
        _atomic_json(stage_directory / "result.json", result)
        _update_stage(stage_directory, status="complete", result=result)
    return result


def _switching_tasks(run: _Run, prepared: Any, springs: Mapping[str, float]) -> list[_SwitchingTask]:
    """Write the inputs of every replica and return those that have not completed."""

    render = functools.partial(
        render_switching_input,
        spring_constants_eV_A2=springs,
        spring_type_labels=run.spring_type_labels,
    )
    tasks = []
    for replica in range(run.config.replicas):
        name = f"replica-{replica + 1:03d}"
        stage_directory = run.config.output_directory / "03-switching" / name
        seed = run.config.base_seed + 10_000 + 104_729 * replica
        inputs = {
            "prepared_cell_A": np.asarray(prepared.cell).tolist(),
            "springs": springs,
            "seed": seed,
        }
        input_path, result = run.open_stage(stage_directory, name, prepared, render, seed=seed, inputs=inputs)
        if result is None:
            tasks.append(_SwitchingTask(name, stage_directory, input_path))
    return tasks


def _require_mps() -> None:
    pipe_directory = os.environ.get("CUDA_MPS_PIPE_DIRECTORY", "").strip()
    if not pipe_directory or not (Path(pipe_directory).expanduser() / "control").exists():
        raise ConfigurationError(
            "replicas_per_gpu > 1 requires NVIDIA MPS; launch the workflow with "
            "python -m tips.labels.md mps -- COMMAND so CUDA_MPS_PIPE_DIRECTORY points to an "
            "active job-local daemon"
        )


def run_frenkel_ladd(
    config: FrenkelLaddConfig | Mapping[str, Any] | str | os.PathLike[str],
    *,
    dry_run: bool = False,
    stop_after: str | None = None,
) -> dict[str, Any]:
    """Generate and run the stages of a Frenkel-Ladd run.

    Running the same configuration again resumes at the first incomplete stage. A dry run writes
    the inputs of the stages whose upstream results exist.
    """

    config = _load_config(config, stop_after)
    runtime = _resolve_runtime(config, require_execution=not dry_run)
    snapshot = config.to_dict()
    output = config.output_directory
    output.mkdir(parents=True, exist_ok=True)
    _run_snapshot_matches(output / "config.snapshot.json", snapshot)
    structure_record = _artifact_record(config.structure)
    base_atoms = _load_atoms(config.structure)
    spring_grouping = _group_springs(config, base_atoms)
    table_path = config.schedule.table_path
    provenance = {
        "format": _RUN_FORMAT,
        "structure": structure_record,
        "spring_grouping": spring_grouping,
        "runtime": runtime,
        "schedule_table": None if table_path is None else _artifact_record(table_path),
        "python": sys.version,
        "numpy": np.__version__,
        "created_unix_s": time.time(),
    }
    _record_provenance(output / "provenance.json", provenance)

    atoms = base_atoms.repeat(config.repeat)
    elements = _element_order(atoms)
    type_elements, spring_type_labels, atom_types = _spring_type_layout(atoms)
    atoms.set_array("type", atom_types)
    run = _Run(
        config=config,
        dry_run=dry_run,
        runtime=runtime,
        snapshot=snapshot,
        structure_sha256=structure_record["sha256"],
        spring_grouping=spring_grouping,
        type_elements=type_elements,
        spring_type_labels=spring_type_labels,
    )
    springs = _provided_springs(run, elements)

    prepared, npt_result, cell_scale, generated = atoms, None, 1.0, []
    if config.cell_mode == "npt":
        generated.append("npt")
        prepared, npt_result = _npt_stage(run, atoms)
        if npt_result is None:
            return run.dry_run_result(
                generated,
                ["spring-calibration", "switching", "analysis"],
                reason="NPT averaged cell is required before downstream inputs can be generated",
            )
        averaged_volume = abs(np.linalg.det(np.asarray(npt_result["averaged_cell_A"], dtype=np.float64)))
        cell_scale = float(averaged_volume / float(atoms.get_volume()))
        if stop_after == "npt":
            return {
                "format": _RUN_FORMAT,
                "status": "stage-complete",
                "completed_stage": "npt",
                "output_directory": str(output),
                "spring_grouping": spring_grouping,
                "npt": npt_result,
            }

    masses_by_type = _masses_by_type(prepared, type_elements)
    calibration_result = None
    if springs is not None:
        generated.append("provided-springs")
    else:
        generated.append("spring-calibration")
        calibration_result = _calibration_stage(run, prepared)
        if calibration_result is None:
            return run.dry_run_result(
                generated,
                ["switching", "analysis"],
                reason="calibrated spring constants are required before switching inputs can be generated",
            )
        springs = {key: float(value) for key, value in calibration_result["spring_constants_eV_A2"].items()}

    analysis_inputs = {
        "format": _RUN_FORMAT,
        "temperature_K": config.temperature_K,
        "cell_mode": config.cell_mode,
        "target_pressure_GPa": config.npt.target_pressure_GPa,
        "report_gibbs": config.report_gibbs,
        "primitive_cell_volume_A3": spring_grouping["primitive_cell_volume_A3"] * cell_scale,
        "supercell_volume_A3": float(prepared.get_volume()),
        "prepared_cell_A": np.asarray(prepared.cell).tolist(),
        "repeat": list(config.repeat),
        "atom_count": len(prepared),
        "elements": list(elements),
        "type_elements": list(type_elements),
        "spring_type_labels": list(spring_type_labels),
        "spring_grouping": spring_grouping,
        "masses_by_type_amu": masses_by_type,
        "atom_types": atom_types.tolist(),
        "spring_constants_eV_A2": springs,
        "npt": npt_result,
        "calibration": calibration_result,
    }
    _run_snapshot_matches(output / "analysis-inputs.json", analysis_inputs)

    tasks = _switching_tasks(run, prepared, springs)
    if dry_run:
        generated += [f"replica-{replica + 1:03d}" for replica in range(config.replicas)]
        return run.dry_run_result(generated, ["execution", "analysis"])
    if min(config.replicas_per_gpu, len(tasks)) > 1:
        _require_mps()
    _execute_switching_tasks(
        tasks,
        workers=config.replicas_per_gpu,
        runtime=runtime,
        config=config,
        masses_by_type=masses_by_type,
        type_elements=type_elements,
        expected_atoms=len(prepared),
    )
    return analyze_frenkel_ladd(output)
