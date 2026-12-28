"""Frenkel-Ladd switching of one endpoint in ASE.

The preparation samples the crystal at its mean NPT volume and sets the Einstein spring from the mean
squared displacement. The forward leg switches from the physical potential to the Einstein crystal.
The reverse leg equilibrates the Einstein crystal from the forward end state and switches back. The
center of mass is fixed throughout, the site guard runs after every step, and every stage resumes
from its checkpoint.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .calculators import AlchemicalCalculator, EinsteinCalculator, make_calculator
from .common import (
    RESULT_FORMAT,
    CampaignError,
    _duration_tag,
    _json_array,
    _npz_dict,
    _read_result,
    _run_stage,
    _validate_result_metadata,
    _verify_result_linked_snapshots,
    atomic_write_json,
    atomic_write_npz,
    json_fingerprint,
    sha256_file,
    source_record,
)
from .dynamics import (
    _atoms_arrays,
    _atoms_from_arrays,
    _guard_atoms,
    _load_system_atoms,
    _nearest_neighbor_distance,
    _new_langevin,
    _restore_rng,
    _rng_arrays,
)
from .endpoint import _load_endpoint_result
from .estimators import (
    BOLTZMANN_EV_K,
    absolute_free_energy_from_fl,
    einstein_free_energy,
    fixed_com_correction,
    sample_statistics,
    signed_protocol_work,
    switching_steps,
)
from .settings import _seed, _selected_endpoints, _workflow_mode, load_campaign
from .site_guard import (
    GUARD_METHOD,
    MARGIN_EPSILON_FRACTION,
    _certificate_holds,
    _load_guard_history,
    _minimum_image,
    _site_guard_inputs,
    _validate_checkpoint_atoms,
    _validate_resumed_guard_state,
    guard_history_summary,
    guarded_switching_schedule,
    new_guard_history,
    periodic_site_identity_guard,
    update_guard_history,
)

Direction = Literal["forward", "reverse"]

GUARD_PROVENANCE_FORMAT = "ase-frenkel-ladd-site-guard-v1"
PREPARATION_KIND = "fl-preparation"
SWITCHING_KIND = "frenkel-ladd-switching"
EINSTEIN_EQUILIBRATION_METHOD = "fixed-com-langevin"
FAILURE_FILE = "site-identity-failure.json"


def guard_provenance() -> dict[str, Any]:
    """Description of the guard and digest of the source, stored in every result."""

    return {
        "format": GUARD_PROVENANCE_FORMAT,
        "method": GUARD_METHOD,
        "source_policy": (
            "forward starts from the validated physical snapshot; reverse continues from the "
            "forward terminal state after pure-Einstein equilibration"
        ),
        "runner": {"module": "tips.labels.md.free_energy.ase_frenkel_ladd", **source_record()},
        "guard": {
            "alignment": "mass-weighted-common-translation",
            "reference_sites": "fixed-volume-scaled-ideal-lattice",
            "periodic_metric": "ase.geometry.find_mic",
            "criterion": (
                "identity is the unique minimum-cost periodic bijective assignment with "
                "squared-distance gap > epsilon_fraction*d_nn_ideal^2"
            ),
            "epsilon_fraction": MARGIN_EPSILON_FRACTION,
            "fast_path": (
                "sum of two smallest conservative per-row reassignment margins; exact "
                "Hungarian fallback when the bound does not certify the assignment gap"
            ),
            "frequency": "initial-state-and-after-every-integration-step",
            "assignment_solver": "scipy.optimize.linear_sum_assignment",
            "scipy_version": metadata.version("scipy"),
        },
        "schedule_sanitization": (
            "reject bound or monotonic excursions beyond 1024*machine-epsilon; clip to "
            "[0,1]; monotone-accumulate; force exact endpoints"
        ),
    }


# ---- stage directories, inputs and results ----


def _preparation_directory(root: Path, system: str, replica: int, endpoint: str) -> Path:
    replica_directory = root / "runs" / system / f"replica-{replica:02d}"
    return replica_directory / "frenkel-ladd" / endpoint / "preparation"


def _switching_directory(
    root: Path,
    system: str,
    replica: int,
    endpoint: str,
    duration_ps: float,
    direction: Direction,
) -> Path:
    base = _preparation_directory(root, system, replica, endpoint).parent
    return base / _duration_tag(duration_ps) / direction


def _preparation_stage_inputs(
    config: Mapping[str, Any],
    *,
    system: str,
    replica: int,
    endpoint: str,
    endpoint_result: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "kind": PREPARATION_KIND,
        "einstein_displacement": "unwrapped-cartesian-primary-anchor",
        "ensemble": "fixed-volume-NVT-fixed-center-of-mass",
        "system": system,
        "replica": replica,
        "endpoint": endpoint,
        "endpoint_snapshot_sha256": endpoint_result["snapshot_sha256"],
        "system_specification": config["systems"][system],
        "fixed_volume_A3": float(endpoint_result["volume_A3"]["mean"]),
        "temperature_K": config["temperature_K"],
        "timestep_fs": config["timestep_fs"],
        "base_seed": config["base_seed"],
        "frenkel_ladd": config["frenkel_ladd"],
        "calculator": config["endpoints"][endpoint],
        "site_guard": _site_guard_inputs(),
    }


def _switching_stage_inputs(
    config: Mapping[str, Any],
    *,
    system: str,
    replica: int,
    endpoint: str,
    duration_ps: float,
    direction: Direction,
    preparation: Mapping[str, Any],
    forward_result: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if direction == "forward":
        start_inputs = {"start_snapshot_sha256": preparation["physical_snapshot_sha256"]}
    elif forward_result is None:
        raise CampaignError("reverse FL switching requires the completed forward result")
    else:
        start_inputs = {
            "forward_terminal_snapshot_sha256": forward_result["snapshot_sha256"],
            "forward_switch_fingerprint": forward_result["input_fingerprint"],
            "einstein_equilibration_steps": config["frenkel_ladd"]["equilibration_steps"],
            "einstein_equilibration_method": EINSTEIN_EQUILIBRATION_METHOD,
        }
    return {
        "kind": SWITCHING_KIND,
        "einstein_displacement": "unwrapped-cartesian-primary-anchor",
        "ensemble": "fixed-volume-NVT-fixed-center-of-mass",
        "system": system,
        "replica": replica,
        "endpoint": endpoint,
        "direction": direction,
        "switching_ps": duration_ps,
        "switching_steps": switching_steps(duration_ps, float(config["timestep_fs"])),
        "schedule": config["schedule"],
        "timestep_fs": config["timestep_fs"],
        "base_seed": config["base_seed"],
        "thermostat_damping_fs": config["frenkel_ladd"]["thermostat_damping_fs"],
        "calculator": config["endpoints"][endpoint],
        "preparation_fingerprint": preparation["input_fingerprint"],
        "site_guard": _site_guard_inputs(),
        **start_inputs,
    }


def _load_complete_result(
    directory: Path, stage_inputs: Mapping[str, Any]
) -> dict[str, Any] | None:
    """Result of a finished stage, checked against its inputs, snapshot digests and site guard."""

    path = directory / "result.json"
    result = _read_result(path)
    if result is None:
        return None
    _validate_result_metadata(result, stage_inputs, path)
    if result["input_fingerprint"] != json_fingerprint(stage_inputs):
        raise CampaignError(f"guarded result provenance or inputs changed: {path}")
    reverse = stage_inputs.get("direction") == "reverse"
    if stage_inputs["kind"] == PREPARATION_KIND:
        fl = stage_inputs["frenkel_ladd"]
        steps = int(fl["equilibration_steps"]) + int(fl["calibration_steps"])
        snapshots = ["physical_snapshot"]
    else:
        steps = int(stage_inputs["switching_steps"])
        snapshots = ["snapshot", "einstein_snapshot"] if reverse else ["snapshot"]
    missing = [key for key in snapshots if key not in result]
    if missing:
        raise CampaignError(f"guarded result is missing required snapshots {missing}: {path}")
    _verify_result_linked_snapshots(result, result_path=path)
    if not _certificate_holds(result.get("site_identity"), steps + 1):
        raise CampaignError(f"guarded result has no valid site certificate: {path}")
    if reverse:
        equilibration = result.get("einstein_equilibration", {})
        steps = int(stage_inputs["einstein_equilibration_steps"])
        if (
            result.get("start_snapshot_sha256") != result["einstein_snapshot_sha256"]
            or equilibration.get("method") != EINSTEIN_EQUILIBRATION_METHOD
            or equilibration.get("completed_steps") != steps
            or not _certificate_holds(equilibration.get("site_identity"), steps + 1)
        ):
            raise CampaignError(
                f"reverse FL result has no valid Einstein-equilibration certificate: {path}"
            )
    return result


def _unless_failed(directory: Path, result: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return *result*, or raise if the site guard has stopped this unfinished stage before."""

    failure = directory / FAILURE_FILE
    if result is None and failure.exists():
        raise CampaignError(f"a prior every-step site-identity failure blocks restart: {failure}")
    return result


def _snapshot_arrays(
    atoms: Any,
    fingerprint: str,
    reference: np.ndarray,
    springs: np.ndarray,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    return {
        **_atoms_arrays(atoms),
        **({} if rng is None else _rng_arrays(rng)),
        "input_fingerprint": np.asarray(fingerprint),
        "reference_scaled_positions": reference,
        "spring_constants_eV_A2": springs,
    }


def _write_or_reuse_exact_npz(path: Path, *, label: str, arrays: Mapping[str, Any]) -> None:
    """Write a snapshot, or check that one left by an interrupted run holds the same arrays."""

    # copy() gives C order, so the digest of the file does not depend on the memory layout.
    arrays = {key: np.asarray(value).copy() for key, value in arrays.items()}
    if not path.exists():
        atomic_write_npz(path, **arrays)
        return
    observed = _npz_dict(path)
    if set(observed) != set(arrays) or any(
        observed[key].dtype != value.dtype or not np.array_equal(observed[key], value)
        for key, value in arrays.items()
    ):
        raise CampaignError(
            f"existing {label} differs from the deterministic restart state: {path}"
        )


# ---- guarded trajectory ----


@dataclass
class _GuardedTrajectory:
    """Fixed-cell Langevin trajectory of one stage, its site-guard history and its checkpoint."""

    checkpoint: Path
    label: str
    stage_inputs: Mapping[str, Any]  # copied to the failure record
    fingerprint: str
    atoms: Any
    rng: np.random.Generator
    reference: np.ndarray  # ideal scaled positions
    nearest: float  # ideal nearest-neighbor distance [A]
    steps: int
    series: dict[str, list[float]]  # further checkpoint arrays of the stage
    done: int = 0
    history: dict[str, Any] = field(default_factory=new_guard_history)

    def begin(self) -> None:
        """Resume from the checkpoint, or check the sites of the start configuration."""

        if self.checkpoint.is_file():
            self._load()
        else:
            self._check()

    def run(
        self,
        calculator: Any,
        config: Mapping[str, Any],
        *,
        before_step: Callable[[int], None] | None = None,
        after_step: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Integrate to the last step and return the summary of the site guard.

        *before_step* gets the number of completed steps, *after_step* the guard diagnostic.
        """

        self.atoms.calc = calculator
        dynamics = _new_langevin(self.atoms, config, self.rng)
        checkpoint_interval = int(config["checkpoint_interval_steps"])
        guard_interval = int(config["guard_interval_steps"])
        for index in range(self.done, self.steps):
            if before_step is not None:
                before_step(index)
            dynamics.run(1)
            self.done = index + 1
            diagnostic = self._check()
            if after_step is not None:
                after_step(diagnostic)
            if self.done % guard_interval == 0 or self.done == self.steps:
                _guard_atoms(self.atoms, config)
            if self.done % checkpoint_interval == 0 or self.done == self.steps:
                self.save()
        return guard_history_summary(self.history)

    def _check(self) -> dict[str, Any]:
        diagnostic = periodic_site_identity_guard(self.atoms, self.reference, self.nearest)
        update_guard_history(self.history, diagnostic, step=self.done)
        if not diagnostic["stable_site_identity"]:
            if self.done:
                self.save()
            record = {
                "format": GUARD_PROVENANCE_FORMAT,
                "status": "failed-site-identity",
                "input_fingerprint": self.fingerprint,
                **self.stage_inputs,
                "site_identity": guard_history_summary(self.history),
            }
            atomic_write_json(self.checkpoint.with_name(FAILURE_FILE), record)
            raise CampaignError(f"{self.label} lost labeled-site identity at step {self.done}")
        return diagnostic

    def save(self) -> None:
        atomic_write_npz(
            self.checkpoint,
            **_atoms_arrays(self.atoms),
            **_rng_arrays(self.rng),
            input_fingerprint=np.asarray(self.fingerprint),
            completed_steps=np.asarray(self.done, dtype=np.int64),
            reference_scaled_positions=self.reference,
            **{key: np.asarray(values, dtype=np.float64) for key, values in self.series.items()},
            guard_history_json=_json_array(self.history),
        )

    def _load(self) -> None:
        arrays = _npz_dict(self.checkpoint)
        required = {
            *_atoms_arrays(self.atoms),
            "rng_state_json",
            "input_fingerprint",
            "completed_steps",
            "reference_scaled_positions",
            "guard_history_json",
            *self.series,
        }
        missing = required - set(arrays)
        if missing:
            raise CampaignError(f"checkpoint is missing fields: {sorted(missing)}")
        if str(np.asarray(arrays["input_fingerprint"]).item()) != self.fingerprint:
            raise CampaignError(f"checkpoint inputs changed: {self.checkpoint}")
        done = int(np.asarray(arrays["completed_steps"]).item())
        if not 0 <= done <= self.steps:
            raise CampaignError(f"checkpoint has an invalid step count: {self.checkpoint}")
        atoms = _atoms_from_arrays(arrays)
        _validate_checkpoint_atoms(atoms, self.label)
        reference = arrays["reference_scaled_positions"]
        if (
            reference.shape != self.reference.shape
            or not np.allclose(reference, self.reference, rtol=0.0, atol=1.0e-12)
            or not np.array_equal(atoms.numbers, self.atoms.numbers)
            or not np.array_equal(atoms.pbc, self.atoms.pbc)
            or not np.allclose(atoms.cell, self.atoms.cell, rtol=0.0, atol=1.0e-10)
        ):
            raise CampaignError(f"checkpoint system or ideal reference changed: {self.checkpoint}")
        for key, values in self.series.items():
            if not np.all(np.isfinite(arrays[key])):
                raise CampaignError(f"checkpoint has a nonfinite {key}: {self.checkpoint}")
            values[:] = arrays[key].tolist()
        self.atoms, self.done = atoms, done
        self.history = _load_guard_history(arrays, done)
        _restore_rng(self.rng, arrays)
        diagnostic = periodic_site_identity_guard(atoms, self.reference, self.nearest)
        _validate_resumed_guard_state(self.history, diagnostic, done)


# ---- preparation ----


def _ideal_reference(
    config: Mapping[str, Any], system: str, fixed_volume_A3: float
) -> tuple[Any, np.ndarray, float]:
    """Ideal crystal at the fixed volume, its scaled positions and its nearest-neighbor distance."""

    ideal = _load_system_atoms(config, system)
    scale = (fixed_volume_A3 / ideal.get_volume()) ** (1.0 / 3.0)
    ideal.set_cell(np.asarray(ideal.cell) * scale, scale_atoms=True)
    reference = np.asarray(ideal.get_scaled_positions(wrap=True), dtype=np.float64)
    nearest = _nearest_neighbor_distance(
        ideal, config["systems"][system].get("nearest_neighbor_cutoff_A")
    )
    return ideal, reference, nearest


def _initial_preparation_atoms(endpoint_snapshot: Path, ideal: Any, reference: np.ndarray) -> Any:
    """Snapshot scaled to the fixed cell, with each atom at the image nearest to its site and the
    center of mass on that of the sites."""

    atoms = _atoms_from_arrays(_npz_dict(endpoint_snapshot))
    _validate_checkpoint_atoms(atoms, "preparation")
    if not np.array_equal(atoms.numbers, ideal.numbers):
        raise CampaignError("endpoint snapshot atom order differs from the ideal reference")
    atoms.set_cell(ideal.cell, scale_atoms=True)
    cell = np.asarray(atoms.cell, dtype=np.float64)
    anchors = reference @ cell
    raw = _minimum_image(
        np.asarray(atoms.positions) - anchors, cell, np.asarray(atoms.pbc, dtype=bool)
    )
    masses = np.asarray(atoms.get_masses(), dtype=np.float64)
    common = np.sum(raw * masses[:, None], axis=0) / masses.sum()
    atoms.set_positions(anchors + raw - common)
    return atoms


def _spring_constants_by_symbol(atoms: Any, springs: np.ndarray) -> dict[str, float]:
    symbols = np.asarray(atoms.get_chemical_symbols(), dtype=str)
    return {symbol: float(springs[symbols == symbol][0]) for symbol in sorted(set(symbols))}


def _finished_preparation(
    config: Mapping[str, Any], directory: Path, stage_inputs: Mapping[str, Any]
) -> dict[str, Any] | None:
    """Result of a finished preparation, whose snapshot is compared with the ideal crystal."""

    result = _load_complete_result(directory, stage_inputs)
    if result is None:
        return None
    ideal, reference, nearest = _ideal_reference(
        config, stage_inputs["system"], float(result["fixed_volume_A3"])
    )
    if not math.isclose(
        float(result["nearest_neighbor_distance_A"]), nearest, rel_tol=1.0e-12, abs_tol=1.0e-12
    ):
        raise CampaignError("guarded preparation ideal nearest-neighbor distance changed")
    arrays = _npz_dict(Path(str(result["physical_snapshot"])))
    atoms = _atoms_from_arrays(arrays)
    _validate_checkpoint_atoms(atoms, "guarded physical snapshot")
    springs = arrays["spring_constants_eV_A2"]
    if (
        str(arrays["input_fingerprint"].item()) != result["input_fingerprint"]
        or arrays["reference_scaled_positions"].shape != reference.shape
        or not np.allclose(arrays["reference_scaled_positions"], reference, rtol=0.0, atol=1.0e-12)
        or springs.shape != (len(ideal),)
        or not np.all(np.isfinite(springs) & (springs > 0.0))
        or not np.array_equal(atoms.numbers, ideal.numbers)
        or not np.allclose(atoms.cell, ideal.cell, rtol=0.0, atol=1.0e-10)
    ):
        raise CampaignError("guarded physical snapshot differs from its ideal reference")
    if not periodic_site_identity_guard(atoms, reference, nearest)["stable_site_identity"]:
        raise CampaignError("guarded physical snapshot fails labeled-site identity")
    return result


def _run_preparation(
    root: Path,
    config: Mapping[str, Any],
    directory: Path,
    stage_inputs: Mapping[str, Any],
    endpoint_snapshot: Path,
) -> dict[str, Any]:
    guard = guard_provenance()
    system, replica = stage_inputs["system"], stage_inputs["replica"]
    calculator, calculator_provenance = make_calculator(stage_inputs["endpoint"], config, root)
    temperature = float(config["temperature_K"])
    fixed_volume = stage_inputs["fixed_volume_A3"]
    ideal, reference, nearest = _ideal_reference(config, system, fixed_volume)
    fl = config["frenkel_ladd"]
    equilibration_steps = int(fl["equilibration_steps"])
    sample_interval = int(fl["sample_interval"])
    seed = _seed(config, system, replica, 211)
    msd_samples: list[float] = []
    trajectory = _GuardedTrajectory(
        directory / "checkpoint.npz",
        f"{system} replica {replica}",
        stage_inputs,
        json_fingerprint(stage_inputs),
        atoms=_initial_preparation_atoms(endpoint_snapshot, ideal, reference),
        rng=np.random.default_rng(seed),
        reference=reference,
        nearest=nearest,
        steps=equilibration_steps + int(fl["calibration_steps"]),
        series={"msd_samples_A2": msd_samples},
    )
    trajectory.begin()
    if len(msd_samples) != max(0, (trajectory.done - equilibration_steps) // sample_interval):
        raise CampaignError("preparation checkpoint calibration samples are incomplete")

    def sample(diagnostic: Mapping[str, Any]) -> None:
        step = trajectory.done - equilibration_steps
        if step > 0 and step % sample_interval == 0:
            msd_samples.append(float(diagnostic["rms_displacement_A"]) ** 2)

    started = time.time()
    site_summary = trajectory.run(calculator, config, after_step=sample)
    atoms = trajectory.atoms
    spring = 3.0 * BOLTZMANN_EV_K * temperature / float(np.mean(msd_samples))
    if not 0.01 <= spring <= 100.0:
        raise CampaignError(f"calibrated Einstein spring {spring:g} eV/A^2 is implausible")
    springs = np.full(len(atoms), spring, dtype=np.float64)
    masses = np.asarray(atoms.get_masses(), dtype=np.float64)
    primitive_atoms = int(config["systems"][system]["primitive_atoms"])
    primitive_volume = fixed_volume * primitive_atoms / len(atoms)
    snapshot = directory / "physical.npz"
    _write_or_reuse_exact_npz(
        snapshot,
        label="guarded physical snapshot",
        arrays=_snapshot_arrays(atoms, trajectory.fingerprint, reference, springs),
    )
    result = {
        "format": RESULT_FORMAT,
        "status": "complete",
        "input_fingerprint": trajectory.fingerprint,
        **stage_inputs,
        "seed": seed,
        "atom_count": len(atoms),
        "completed_steps": trajectory.done,
        "spring_constants_eV_A2": _spring_constants_by_symbol(atoms, springs),
        "calibration_msd_A2": sample_statistics(msd_samples),
        "nearest_neighbor_distance_A": nearest,
        "local_voronoi_inradius_A": 0.5 * nearest,
        "maximum_site_displacement_A": site_summary["maximum_d_own_A"],
        "site_identity": site_summary,
        "primitive_cell_volume_A3": primitive_volume,
        "einstein_reference_eV": einstein_free_energy(temperature, springs, masses),
        "fixed_com_correction_eV": fixed_com_correction(
            temperature, primitive_volume, springs, masses
        ),
        "fixed_com_convention": (
            "center of mass constrained in sampling; analytic canonical fixed-COM correction "
            "is added to F_physical"
        ),
        "physical_snapshot": str(snapshot),
        "physical_snapshot_sha256": sha256_file(snapshot),
        "wall_seconds": time.time() - started,
        "calculator_provenance": calculator_provenance,
        "guard_provenance": guard,
    }
    atomic_write_json(directory / "result.json", result)
    return result


def _load_frenkel_ladd_campaign(
    output_root: str | Path, endpoint: str
) -> tuple[Path, dict[str, Any]]:
    root, config = load_campaign(output_root)
    if _workflow_mode(config) != "frenkel-ladd" or endpoint not in _selected_endpoints(config):
        raise CampaignError("endpoint is not selected by this Frenkel-Ladd workflow")
    return root, config


def prepare_frenkel_ladd(
    output_root: str | Path, *, system: str, replica: int, endpoint: str
) -> dict[str, Any]:
    """Run or resume the preparation of one endpoint and return its result."""

    root, config = _load_frenkel_ladd_campaign(output_root, endpoint)
    ids = {"system": system, "replica": replica, "endpoint": endpoint}
    endpoint_result = _load_endpoint_result(root, config, **ids)
    inputs = _preparation_stage_inputs(config, **ids, endpoint_result=endpoint_result)
    directory = _preparation_directory(root, **ids)
    snapshot = Path(str(endpoint_result["snapshot"]))
    return _run_stage(
        directory,
        lambda: _unless_failed(directory, _finished_preparation(config, directory, inputs)),
        lambda: _run_preparation(root, config, directory, inputs, snapshot),
    )


def _load_preparation(
    root: Path, config: Mapping[str, Any], *, system: str, replica: int, endpoint: str
) -> dict[str, Any]:
    ids = {"system": system, "replica": replica, "endpoint": endpoint}
    endpoint_result = _load_endpoint_result(root, config, **ids)
    inputs = _preparation_stage_inputs(config, **ids, endpoint_result=endpoint_result)
    result = _finished_preparation(config, _preparation_directory(root, **ids), inputs)
    if result is None:
        raise CampaignError(
            f"missing FL preparation for {system} replica {replica} endpoint {endpoint}"
        )
    return result


# ---- switching legs ----


def _equilibrate_einstein_endpoint(
    directory: Path,
    config: Mapping[str, Any],
    stage_inputs: Mapping[str, Any],
    *,
    forward_result: Mapping[str, Any],
    nearest: float,
) -> dict[str, Any]:
    """Continue the forward trajectory in the pure Einstein crystal before the reverse switch."""

    start = _npz_dict(Path(str(forward_result["snapshot"])).resolve(strict=True))
    reference = start["reference_scaled_positions"]
    springs = start["spring_constants_eV_A2"]
    rng = np.random.default_rng(0)
    _restore_rng(rng, start)
    system, replica, endpoint = (stage_inputs[key] for key in ("system", "replica", "endpoint"))
    saved_springs = springs.tolist()
    trajectory = _GuardedTrajectory(
        directory / "einstein-equilibration-checkpoint.npz",
        f"{system} replica {replica} {endpoint} Einstein equilibration",
        {**stage_inputs, "phase": "einstein-equilibration"},
        json_fingerprint(stage_inputs),
        atoms=_atoms_from_arrays(start),
        rng=rng,
        reference=reference,
        nearest=nearest,
        steps=int(config["frenkel_ladd"]["equilibration_steps"]),
        series={"spring_constants_eV_A2": saved_springs},
    )
    trajectory.begin()
    if saved_springs != springs.tolist():
        raise CampaignError("Einstein equilibration checkpoint springs changed")
    started = time.time()
    site_summary = trajectory.run(EinsteinCalculator(reference, springs, start["cell_A"]), config)
    snapshot = directory / "einstein-equilibrated.npz"
    _write_or_reuse_exact_npz(
        snapshot,
        label="equilibrated Einstein snapshot",
        arrays=_snapshot_arrays(
            trajectory.atoms, trajectory.fingerprint, reference, springs, trajectory.rng
        ),
    )
    return {
        "method": EINSTEIN_EQUILIBRATION_METHOD,
        "completed_steps": trajectory.done,
        "site_identity": site_summary,
        "snapshot": str(snapshot),
        "snapshot_sha256": sha256_file(snapshot),
        "wall_seconds": time.time() - started,
    }


def _run_switching_leg(
    config: Mapping[str, Any],
    directory: Path,
    stage_inputs: Mapping[str, Any],
    *,
    calculator: Any,
    calculator_provenance: Mapping[str, Any],
    preparation: Mapping[str, Any],
    guard: Mapping[str, Any],
    forward_result: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Integrate one leg to its end and return its result."""

    system, replica = stage_inputs["system"], stage_inputs["replica"]
    direction = stage_inputs["direction"]
    fingerprint = json_fingerprint(stage_inputs)
    nearest = float(preparation["nearest_neighbor_distance_A"])
    seed = _seed(config, system, replica, 401)
    rng = np.random.default_rng(seed)
    equilibration = None
    if forward_result is None:
        start = _npz_dict(Path(str(preparation["physical_snapshot"])).resolve(strict=True))
    else:
        equilibration = _equilibrate_einstein_endpoint(
            directory, config, stage_inputs, forward_result=forward_result, nearest=nearest
        )
        start = _npz_dict(Path(equilibration["snapshot"]))
        _restore_rng(rng, start)
    reference = start["reference_scaled_positions"]
    springs = start["spring_constants_eV_A2"]
    steps = int(stage_inputs["switching_steps"])
    grid = guarded_switching_schedule(steps, direction)
    gaps: list[float] = []  # U_Einstein - U_physical at each lambda jump
    cumulative_work: list[float] = [0.0]
    trajectory = _GuardedTrajectory(
        directory / "checkpoint.npz",
        f"{system} replica {replica} {direction} FL",
        stage_inputs,
        fingerprint,
        atoms=_atoms_from_arrays(start),
        rng=rng,
        reference=reference,
        nearest=nearest,
        steps=steps,
        series={"energy_gaps_eV": gaps, "cumulative_work_eV": cumulative_work},
    )
    trajectory.begin()
    if (len(gaps), len(cumulative_work)) != (trajectory.done, trajectory.done + 1):
        raise CampaignError("switching checkpoint work history is incomplete")
    einstein = EinsteinCalculator(reference, springs, start["cell_A"])
    mixture = AlchemicalCalculator(calculator, einstein, float(grid[trajectory.done]))

    def jump(index: int) -> None:
        mixture.set_lambda(float(grid[index]))
        gap = mixture.energy_gap(trajectory.atoms)
        increment = float(grid[index + 1] - grid[index]) * gap
        gaps.append(gap)
        cumulative_work.append(cumulative_work[-1] + increment)
        mixture.set_lambda(float(grid[index + 1]))

    started = time.time()
    site_summary = trajectory.run(mixture, config, before_step=jump)
    atoms = trajectory.atoms
    work = signed_protocol_work(grid, gaps)
    if not math.isclose(work, cumulative_work[-1], rel_tol=1.0e-12, abs_tol=1.0e-10):
        raise CampaignError("incremental and independently integrated FL work disagree")
    snapshot = directory / "terminal.npz"
    _write_or_reuse_exact_npz(
        snapshot,
        label=f"{direction} FL terminal snapshot",
        arrays=_snapshot_arrays(atoms, fingerprint, reference, springs, rng),
    )
    result = {
        "format": RESULT_FORMAT,
        "status": "complete",
        "input_fingerprint": fingerprint,
        **stage_inputs,
        "seed": seed,
        "work_sign_convention": (
            "A=physical, B=Einstein; W=sum[d_lambda*(U_Einstein-U_physical)]; "
            "reverse is physical Einstein-to-physical work"
        ),
        "work_eV": work,
        "work_eV_per_atom": work / len(atoms),
        "maximum_site_displacement_A": site_summary["maximum_d_own_A"],
        "site_identity": site_summary,
        "snapshot": str(snapshot),
        "snapshot_sha256": sha256_file(snapshot),
        "fixed_volume_A3": float(atoms.get_volume()),
        "gibbs_interpretation": (
            "combine F(Vbar) with P*Vbar as a saddle-volume approximation; this is not "
            "an exact finite-N NPT partition-function evaluation"
        ),
        "wall_seconds": time.time() - started,
        "calculator_provenance": calculator_provenance,
        "guard_provenance": guard,
    }
    if equilibration is not None:
        result["einstein_snapshot"] = equilibration.pop("snapshot")
        result["einstein_snapshot_sha256"] = equilibration.pop("snapshot_sha256")
        result["start_snapshot_sha256"] = result["einstein_snapshot_sha256"]
        result["einstein_equilibration"] = equilibration
    atomic_write_json(directory / "result.json", result)
    return result


def run_frenkel_ladd(
    output_root: str | Path,
    *,
    system: str,
    replica: int,
    endpoint: str,
    switching_ps_value: float,
) -> dict[str, Any]:
    """Run or resume both switching legs of one endpoint and return its absolute free energy."""

    root, config = _load_frenkel_ladd_campaign(output_root, endpoint)
    duration = float(switching_ps_value)
    if duration not in [float(value) for value in config["switching_ps"]]:
        raise ValueError("switching_ps is not in this campaign")
    ids = {"system": system, "replica": replica, "endpoint": endpoint}
    preparation = _load_preparation(root, config, **ids)
    calculator, provenance = make_calculator(endpoint, config, root)
    guard = guard_provenance()

    def leg(direction: Direction, forward_result: Mapping[str, Any] | None) -> dict[str, Any]:
        inputs = _switching_stage_inputs(
            config,
            **ids,
            duration_ps=duration,
            direction=direction,
            preparation=preparation,
            forward_result=forward_result,
        )
        directory = _switching_directory(root, **ids, duration_ps=duration, direction=direction)
        return _run_stage(
            directory,
            lambda: _unless_failed(directory, _load_complete_result(directory, inputs)),
            lambda: _run_switching_leg(
                config,
                directory,
                inputs,
                calculator=calculator,
                calculator_provenance=provenance,
                preparation=preparation,
                guard=guard,
                forward_result=forward_result,
            ),
        )

    forward = leg("forward", None)
    reverse = leg("reverse", forward)
    return _absolute_free_energy(config, preparation, forward, reverse)


def _absolute_free_energy(
    config: Mapping[str, Any],
    preparation: Mapping[str, Any],
    forward: Mapping[str, Any],
    reverse: Mapping[str, Any],
) -> dict[str, float]:
    return absolute_free_energy_from_fl(
        forward_physical_to_einstein_eV=float(forward["work_eV"]),
        reverse_einstein_to_physical_eV=float(reverse["work_eV"]),
        einstein_reference_eV=float(preparation["einstein_reference_eV"]),
        fixed_com_correction_eV=float(preparation["fixed_com_correction_eV"]),
        pressure_GPa=float(config["pressure_GPa"]),
        volume_A3=float(preparation["fixed_volume_A3"]),
    )


def recorded_free_energy(
    root: Path,
    config: Mapping[str, Any],
    *,
    system: str,
    replica: int,
    endpoint: str,
    duration_ps: float,
) -> dict[str, float] | None:
    """Absolute free energy of a finished replica, or ``None`` while a stage is missing."""

    ids = {"system": system, "replica": replica, "endpoint": endpoint}
    if not (_preparation_directory(root, **ids) / "result.json").is_file():
        return None
    preparation = _load_preparation(root, config, **ids)
    legs: list[dict[str, Any]] = []
    for direction in ("forward", "reverse"):
        inputs = _switching_stage_inputs(
            config,
            **ids,
            duration_ps=duration_ps,
            direction=direction,
            preparation=preparation,
            forward_result=legs[0] if legs else None,
        )
        directory = _switching_directory(root, **ids, duration_ps=duration_ps, direction=direction)
        result = _load_complete_result(directory, inputs)
        if result is None:
            return None
        legs.append(result)
    return _absolute_free_energy(config, preparation, *legs)
