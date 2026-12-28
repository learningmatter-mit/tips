"""NPT equilibration and sampling of one endpoint, the starting point of every switching protocol."""

from __future__ import annotations

import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .calculators import make_calculator
from .common import (
    RESULT_FORMAT,
    CampaignError,
    _npz_dict,
    _run_stage,
    _stage_result_if_complete,
    _validate_result_metadata,
    atomic_write_json,
    atomic_write_npz,
    json_fingerprint,
    sha256_file,
)
from .dynamics import (
    _atoms_arrays,
    _atoms_from_arrays,
    _guard_atoms,
    _initialize_velocities,
    _load_system_atoms,
    _mtk_arrays,
    _new_mtk,
    _restore_mtk,
)
from .estimators import sample_statistics
from .settings import _npt_ensemble, _seed, _selected_endpoints, _workflow_mode, load_campaign


def _endpoint_directory(root: Path, system: str, replica: int, endpoint: str) -> Path:
    return root / "runs" / system / f"replica-{replica:02d}" / "endpoints" / endpoint


def _endpoint_stage_inputs(
    config: Mapping[str, Any], system: str, replica: int, endpoint: str
) -> dict[str, Any]:
    return {
        "kind": "endpoint-npt",
        "ensemble": _npt_ensemble(config),
        "system": system,
        "replica": replica,
        "endpoint": endpoint,
        "temperature_K": config["temperature_K"],
        "pressure_GPa": config["pressure_GPa"],
        "timestep_fs": config["timestep_fs"],
        "base_seed": config["base_seed"],
        "npt": config["npt"],
        "system_specification": config["systems"][system],
        "calculator": config["endpoints"][endpoint],
    }


def _load_endpoint_result(
    root: Path, config: Mapping[str, Any], *, system: str, replica: int, endpoint: str
) -> dict[str, Any]:
    directory = _endpoint_directory(root, system, replica, endpoint)
    inputs = _endpoint_stage_inputs(config, system, replica, endpoint)
    result = _stage_result_if_complete(directory, json_fingerprint(inputs))
    if result is None:
        raise CampaignError(f"missing completed {endpoint} endpoint for {system} replica {replica}")
    expected = {key: inputs[key] for key in ("kind", "system", "replica", "endpoint")}
    _validate_result_metadata(result, expected, directory / "result.json")
    if Path(str(result["snapshot"])).resolve() != (directory / "snapshot.npz").resolve():
        raise CampaignError(f"endpoint result links an unexpected snapshot: {result['snapshot']}")
    return result


def prepare_endpoint(
    output_root: str | Path,
    *,
    system: str,
    replica: int,
    endpoint: str,
    _wait_for_claim: bool = False,
) -> dict[str, Any]:
    """Run or resume the NPT stage of one endpoint and return its result."""

    root, config = load_campaign(output_root)
    if endpoint not in _selected_endpoints(config):
        raise CampaignError("endpoint is not selected by this workflow")
    if not 0 <= replica < int(config["replicas"]):
        raise ValueError("replica is out of range")
    stage_inputs = _endpoint_stage_inputs(config, system, replica, endpoint)
    fingerprint = json_fingerprint(stage_inputs)
    directory = _endpoint_directory(root, system, replica, endpoint)
    return _run_stage(
        directory,
        lambda: _stage_result_if_complete(directory, fingerprint),
        lambda: _run_endpoint(root, config, directory, stage_inputs, fingerprint),
        wait=_wait_for_claim,
    )


def _run_endpoint(
    root: Path,
    config: Mapping[str, Any],
    directory: Path,
    stage_inputs: Mapping[str, Any],
    fingerprint: str,
) -> dict[str, Any]:
    system, endpoint = stage_inputs["system"], stage_inputs["endpoint"]
    calculator, calculator_provenance = make_calculator(endpoint, config, root, system=system)
    checkpoint = directory / "checkpoint.npz"
    npt = config["npt"]
    equilibration_steps = int(npt["equilibration_steps"])
    total_steps = equilibration_steps + int(npt["sampling_steps"])
    seed = _seed(config, system, stage_inputs["replica"], f"endpoint:{endpoint}")
    arrays: dict[str, np.ndarray] = {}
    done = 0
    volumes: list[float] = []
    temperatures: list[float] = []
    cells: list[np.ndarray] = []
    if checkpoint.is_file():
        arrays = _npz_dict(checkpoint)
        if str(arrays["input_fingerprint"].item()) != fingerprint:
            raise CampaignError(f"checkpoint inputs changed: {checkpoint}")
        atoms = _atoms_from_arrays(arrays)
        done = int(arrays["completed_steps"].item())
        volumes = np.asarray(arrays["sampled_volumes_A3"], dtype=np.float64).tolist()
        temperatures = np.asarray(arrays["sampled_temperatures_K"], dtype=np.float64).tolist()
        if arrays.get("sampled_cells_A", np.empty(0)).shape != (len(volumes), 3, 3):
            raise CampaignError("endpoint checkpoint has an invalid sampled-cell history")
        cells = list(np.asarray(arrays["sampled_cells_A"], dtype=np.float64))
    else:
        atoms = _load_system_atoms(config, system)
        _initialize_velocities(atoms, float(config["temperature_K"]), np.random.default_rng(seed))
    atoms.calc = calculator
    dynamics = _new_mtk(atoms, config)
    if arrays:
        _restore_mtk(dynamics, arrays)

    def sample() -> None:
        volumes.append(float(atoms.get_volume()))
        temperatures.append(float(atoms.get_temperature()))
        cells.append(np.asarray(atoms.cell, dtype=np.float64).copy())

    def state(**progress: Any) -> dict[str, np.ndarray]:
        return {
            **_atoms_arrays(atoms),
            **_mtk_arrays(dynamics),
            "input_fingerprint": np.asarray(fingerprint),
            **progress,
            "sampled_volumes_A3": np.asarray(volumes, dtype=np.float64),
            "sampled_temperatures_K": np.asarray(temperatures, dtype=np.float64),
            "sampled_cells_A": np.asarray(cells, dtype=np.float64).reshape(-1, 3, 3),
        }

    checkpoint_interval = int(config["checkpoint_interval_steps"])
    guard_interval = int(config["guard_interval_steps"])
    sample_interval = int(npt["sample_interval"])
    started = time.time()
    for step in range(done, total_steps):
        dynamics.run(1)
        done = step + 1
        if done > equilibration_steps and (done - equilibration_steps) % sample_interval == 0:
            sample()
        if done % guard_interval == 0 or done == total_steps:
            _guard_atoms(atoms, config)
        if done % checkpoint_interval == 0 or done == total_steps:
            atomic_write_npz(checkpoint, **state(completed_steps=np.asarray(done, dtype=np.int64)))
    if not volumes and _workflow_mode(config) == "alchemical":
        sample()
    if not volumes:
        raise CampaignError("endpoint NPT stage recorded no volume samples")
    diagnostics = _guard_atoms(atoms, config)
    snapshot = directory / "snapshot.npz"
    atomic_write_npz(snapshot, **state())
    result = {
        "format": RESULT_FORMAT,
        "status": "complete",
        "input_fingerprint": fingerprint,
        **stage_inputs,
        "seed": seed,
        "atom_count": len(atoms),
        "completed_steps": total_steps,
        "volume_A3": sample_statistics(volumes),
        "temperature_K_observed": sample_statistics(temperatures),
        "final_cell_A": np.asarray(atoms.cell).tolist(),
        "snapshot": str(snapshot),
        "snapshot_sha256": sha256_file(snapshot),
        "diagnostics": diagnostics,
        "wall_seconds": time.time() - started,
        "calculator_provenance": calculator_provenance,
    }
    atomic_write_json(directory / "result.json", result)
    return result
