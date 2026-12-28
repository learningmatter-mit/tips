"""Alchemical NPT switching between two ASE calculators.

One round trip equilibrates the source endpoint, switches forward, equilibrates the target endpoint
from the forward end state, and switches back. Every stage resumes from its checkpoint. The site guard
runs every ``guards.site_check_interval_steps`` steps, and a leg that fails it ends the round trip.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .calculators import (
    AlchemicalCalculator,
    MultipleTimeStepCalculator,
    assert_resolved_execution_mode,
    make_calculator,
)
from .common import (
    RESULT_FORMAT,
    CampaignError,
    GuardViolation,
    _duration_tag,
    _json_array,
    _npz_dict,
    _read_result,
    _run_stage,
    _stage_result_if_complete,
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
    _element_nearest_neighbor_distances,
    _guard_atoms,
    _load_system_atoms,
    _mtk_arrays,
    _nearest_neighbor_distance,
    _new_mtk,
    _required_mtk_array_names,
    _restore_mtk,
)
from .endpoint import prepare_endpoint
from .estimators import (
    bidirectional_estimate,
    sample_statistics,
    signed_protocol_work,
    switching_steps,
)
from .settings import (
    _endpoint_ids,
    _npt_cell_mode,
    _npt_ensemble,
    _npt_mts_outer_steps,
    _site_check_interval_steps,
    _site_check_same_element,
    _workflow_mode,
    load_campaign,
)
from .site_guard import (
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

GUARD_PROVENANCE_FORMAT = "ase-npt-alchemical-site-guard-v1"
GUARD_METHOD = "periodic-bijective-assignment-every-step-v1"
RESULT_KIND = "npt-alchemical"
TARGET_EQUILIBRATION_KIND = "npt-alchemical-target-equilibration"
# Written by a leg that loses labeled-site identity or leaves the volume guard. The rejection is final.
SITE_IDENTITY_REJECTION_FILE = "site-identity-failure.json"
REJECTION_STATUSES = frozenset({"failed-site-identity", "failed-volume-guard"})


class SiteIdentityRejection(CampaignError):
    """A switching leg that lost labeled-site identity or left the volume guard."""

    def __init__(self, message: str, *, directory: Path, record: Mapping[str, Any]) -> None:
        super().__init__(message)
        self.directory = directory
        self.record = dict(record)


def guard_provenance() -> dict[str, Any]:
    """Description of the guard and digest of the source, stored in every leg result."""

    # The module names are part of the record format; the digest covers all files of the package.
    source = source_record()
    return {
        "format": GUARD_PROVENANCE_FORMAT,
        "method": GUARD_METHOD,
        "source_policy": (
            "source equilibration, forward switching, target equilibration from the "
            "forward terminal state, reverse switching"
        ),
        "runner": {"module": "tips.labels.md.free_energy.ase_alchemical", **source},
        "exact_guard_implementation": {
            "module": "tips.labels.md.free_energy.ase_frenkel_ladd",
            **source,
        },
        "guard": {
            "alignment": "mass-weighted-common-translation",
            "reference_sites": "instantaneously-affinely-scaled-ideal-fractional-lattice",
            "periodic_metric": "ase.geometry.find_mic",
            "criterion": (
                "identity is the unique minimum-cost periodic bijective assignment with "
                "squared-distance gap > epsilon_fraction*d_guard^2"
            ),
            "epsilon_fraction": MARGIN_EPSILON_FRACTION,
            "fast_path": (
                "sum of two smallest conservative per-row reassignment margins; exact "
                "Hungarian fallback when the bound does not certify the assignment gap"
            ),
            "frequency": (
                "initial state, then after every guards.site_check_interval_steps "
                "integration steps (default 1) and the final step"
            ),
            "competitors": (
                "all sites; only same-element sites, with per-element nearest-site "
                "spacings, when guards.site_check_same_element is true"
            ),
            "nearest_neighbor_geometry": (
                "isotropic exact scale; full-cell conservative sigma_min(deformation) bound"
            ),
            "assignment_solver": "scipy.optimize.linear_sum_assignment",
            "scipy_version": metadata.version("scipy"),
        },
        "schedule_sanitization": (
            "reject bound or monotonic excursions beyond 1024*machine-epsilon; clip to "
            "[0,1]; monotone-accumulate; force exact endpoints"
        ),
    }


# ---- stage directories and inputs ----


def _round_trip_directory(root: Path, system: str, replica: int, duration_ps: float) -> Path:
    replica_directory = root / "runs" / system / f"replica-{replica:02d}"
    return replica_directory / "alchemical" / _duration_tag(duration_ps)


def _leg_directory(
    root: Path, system: str, replica: int, duration_ps: float, direction: Direction
) -> Path:
    return _round_trip_directory(root, system, replica, duration_ps) / direction


def _target_equilibration_directory(
    root: Path, system: str, replica: int, duration_ps: float
) -> Path:
    return _round_trip_directory(root, system, replica, duration_ps) / "target-equilibration"


def _stage_inputs(
    config: Mapping[str, Any],
    *,
    system: str,
    replica: int,
    duration_ps: float,
    direction: Direction,
    endpoint_result: Mapping[str, Any],
) -> dict[str, Any]:
    source_endpoint, target_endpoint = _endpoint_ids(config)
    site_guard = _site_guard_inputs()
    interval = _site_check_interval_steps(config)
    if interval > 1:
        site_guard["frequency"] = f"initial-state-and-every-{interval}-integration-steps"
    if _site_check_same_element(config):
        site_guard["site_competitors"] = "same-element"
    return {
        "kind": RESULT_KIND,
        "protocol": "equilibrate-forward-equilibrate-reverse",
        "ensemble": _npt_ensemble(config),
        "system": system,
        "replica": replica,
        "direction": direction,
        "switching_ps": duration_ps,
        "switching_steps": switching_steps(duration_ps, float(config["timestep_fs"])),
        "schedule": config["schedule"],
        "start_endpoint": source_endpoint if direction == "forward" else target_endpoint,
        "start_snapshot_sha256": endpoint_result["snapshot_sha256"],
        "system_specification": config["systems"][system],
        "endpoints": config["endpoints"],
        "temperature_K": config["temperature_K"],
        "pressure_GPa": config["pressure_GPa"],
        "timestep_fs": config["timestep_fs"],
        "npt": config["npt"],
        "guards": config["guards"],
        "site_guard": site_guard,
    }


def _target_equilibration_inputs(
    config: Mapping[str, Any],
    *,
    system: str,
    replica: int,
    duration_ps: float,
    forward_result: Mapping[str, Any],
) -> dict[str, Any]:
    source_endpoint, target_endpoint = _endpoint_ids(config)
    inputs = {
        "kind": TARGET_EQUILIBRATION_KIND,
        "protocol": "equilibrate-forward-equilibrate-reverse",
        "ensemble": _npt_ensemble(config),
        "system": system,
        "replica": replica,
        "endpoint": target_endpoint,
        "switching_ps": duration_ps,
        "equilibration_steps": int(config["npt"]["equilibration_steps"]),
        "start_snapshot_sha256": forward_result["snapshot_sha256"],
        "system_specification": config["systems"][system],
        "calculator": config["endpoints"][target_endpoint],
        "temperature_K": config["temperature_K"],
        "pressure_GPa": config["pressure_GPa"],
        "timestep_fs": config["timestep_fs"],
        "npt": config["npt"],
    }
    if _npt_mts_outer_steps(config) > 1:
        inputs["fast_calculator"] = config["endpoints"][source_endpoint]
    return inputs


# ---- site guard in a changing cell ----


def current_ideal_nearest_neighbor(
    atoms: Any,
    reference_cell_A: Sequence[Sequence[float]] | np.ndarray,
    reference_nearest_neighbor_A: float,
    *,
    cell_mode: Literal["isotropic", "full"],
) -> float:
    """Nearest-site distance of the ideal lattice in the current cell.

    Exact for isotropic scaling. For a full cell it is the lower bound ``d_nn sigma_min(F)`` with
    the smallest singular value of the cell deformation ``F``.
    """

    reference_cell = np.asarray(reference_cell_A, dtype=np.float64)
    current_cell = np.asarray(atoms.cell, dtype=np.float64)
    if not np.all(np.isfinite(current_cell)):
        raise CampaignError("NPT site guard received an invalid cell")
    current_volume = float(np.linalg.det(current_cell))
    if current_volume <= 0.0:
        raise CampaignError("NPT site guard received a left-handed or singular cell")
    if cell_mode == "isotropic":
        scale = (current_volume / float(np.linalg.det(reference_cell))) ** (1.0 / 3.0)
        if not np.allclose(current_cell, reference_cell * scale, rtol=1.0e-10, atol=1.0e-10):
            raise CampaignError("restricted-isotropic NPT cell shape changed")
        return float(reference_nearest_neighbor_A) * scale
    deformation = np.linalg.solve(reference_cell, current_cell)
    minimum_stretch = float(np.linalg.svd(deformation, compute_uv=False).min())
    if not math.isfinite(minimum_stretch) or minimum_stretch <= 0.0:
        raise CampaignError("full-cell NPT site guard received a singular deformation")
    return float(reference_nearest_neighbor_A) * minimum_stretch


@dataclass(frozen=True)
class _IdealLattice:
    """Ideal sites in the cell of the start snapshot, and their nearest-site distances."""

    scaled_positions: np.ndarray
    cell: np.ndarray
    nearest: float
    element_nearest: dict[int, float] | None  # by atomic number; None when all sites compete
    cell_mode: Literal["isotropic", "full"]

    @classmethod
    def from_start(cls, config: Mapping[str, Any], system: str, atoms: Any) -> _IdealLattice:
        ideal = _load_system_atoms(config, system)
        if not np.array_equal(ideal.numbers, atoms.numbers) or not np.all(atoms.pbc):
            raise CampaignError("endpoint system differs from the fully periodic ideal lattice")
        ideal.set_cell(atoms.cell, scale_atoms=True)
        cutoff = config["systems"][system].get("nearest_neighbor_cutoff_A")
        same_element = _site_check_same_element(config)
        return cls(
            scaled_positions=np.asarray(ideal.get_scaled_positions(wrap=True), dtype=np.float64),
            cell=np.asarray(ideal.cell, dtype=np.float64),
            nearest=_nearest_neighbor_distance(ideal, cutoff),
            element_nearest=_element_nearest_neighbor_distances(ideal) if same_element else None,
            cell_mode=_npt_cell_mode(config),
        )

    def current_nearest(self, atoms: Any) -> float:
        return current_ideal_nearest_neighbor(
            atoms, self.cell, self.nearest, cell_mode=self.cell_mode
        )

    def check(self, atoms: Any, current_nearest: float) -> dict[str, Any]:
        element_nearest = None
        if self.element_nearest is not None:
            scale = current_nearest / self.nearest
            element_nearest = {
                number: distance * scale for number, distance in self.element_nearest.items()
            }
        return periodic_site_identity_guard(
            atoms,
            self.scaled_positions,
            current_nearest,
            element_nearest_neighbor_A=element_nearest,
        )


def _site_loss_reason(atoms: Any, reference: np.ndarray, diagnostic: Mapping[str, Any]) -> str:
    """Name a site-identity loss.

    ``hydrogen-group-exchange`` when only H atoms moved and each stays nearest to the heavy atom of
    its own site, as in the rotation of an NH2 group.
    """

    numbers = np.asarray(atoms.numbers, dtype=np.int64)
    migrated = np.asarray(diagnostic["migrated_atom_indices"], dtype=np.int64)
    heavy = np.flatnonzero(numbers != 1)
    if (
        diagnostic["migrated_atom_indices_truncated"]
        or migrated.size == 0
        or heavy.size == 0
        or np.any(numbers[migrated] != 1)
    ):
        return "site-identity"
    cell = np.asarray(atoms.cell, dtype=np.float64)
    pbc = np.asarray(atoms.pbc, dtype=bool)
    sites = np.asarray(reference, dtype=np.float64) @ cell
    positions = np.asarray(atoms.positions, dtype=np.float64)

    def parents(points: np.ndarray, centers: np.ndarray) -> np.ndarray:
        delta = points[:, None, :] - centers[None, :, :]
        images = _minimum_image(delta.reshape(-1, 3), cell, pbc).reshape(delta.shape)
        return np.argmin(np.einsum("ijk,ijk->ij", images, images), axis=1)

    if np.array_equal(
        parents(sites[migrated], sites[heavy]), parents(positions[migrated], positions[heavy])
    ):
        return "hydrogen-group-exchange"
    return "site-identity"


# ---- records of finished and rejected legs ----


def _load_complete(
    directory: Path, stage_inputs: Mapping[str, Any], site_check_interval: int
) -> dict[str, Any] | None:
    """Result of a finished leg, checked against its inputs, snapshot digest and site guard."""

    path = directory / "result.json"
    result = _read_result(path)
    if result is None:
        return None
    _validate_result_metadata(result, stage_inputs, path)
    if result["input_fingerprint"] != json_fingerprint(stage_inputs):
        raise CampaignError(f"guarded NPT result provenance or inputs changed: {path}")
    _verify_result_linked_snapshots(result, result_path=path)
    checks = int(stage_inputs["switching_steps"]) // site_check_interval + 1
    if not _certificate_holds(result.get("site_identity"), checks):
        raise CampaignError(f"guarded NPT result has no valid site certificate: {path}")
    return result


def _write_rejection(
    directory: Path,
    *,
    stage_inputs: Mapping[str, Any],
    fingerprint: str,
    history: Mapping[str, Any],
    reason: str,
    volume_guard: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    record = {
        "format": GUARD_PROVENANCE_FORMAT,
        "status": "failed-site-identity" if volume_guard is None else "failed-volume-guard",
        "reason": reason,
        "input_fingerprint": fingerprint,
        **stage_inputs,
        "site_identity": guard_history_summary(history),
    }
    if volume_guard is not None:
        record["volume_guard"] = dict(volume_guard)
    atomic_write_json(directory / SITE_IDENTITY_REJECTION_FILE, record)
    return record


def _load_rejection(directory: Path, *, fingerprint: str) -> dict[str, Any] | None:
    path = directory / SITE_IDENTITY_REJECTION_FILE
    record = _read_result(path)
    if record is not None and (
        record.get("format") != GUARD_PROVENANCE_FORMAT
        or record.get("status") not in REJECTION_STATUSES
        or record.get("input_fingerprint") != fingerprint
    ):
        raise CampaignError(f"site-identity rejection provenance or inputs changed: {path}")
    return record


def rejection_summary(directory: Path, record: Mapping[str, Any]) -> dict[str, Any]:
    """Outcome reported for a rejected leg."""

    summary = {
        "status": "rejected",
        "reason": record.get("reason", "site-identity"),
        "direction": record["direction"],
        "record": str(directory / SITE_IDENTITY_REJECTION_FILE),
    }
    if "volume_guard" in record:
        guard = record["volume_guard"]
        return {
            **summary,
            "step": int(guard["step"]),
            "volume_per_atom_A3": float(guard["volume_per_atom_A3"]),
        }
    failure = record["site_identity"]["first_failure"]
    return {
        **summary,
        "step": int(failure["step"]),
        "migrated_atom_count": int(failure["migrated_atom_count"]),
    }


def recorded_round_trip(
    root: Path,
    config: Mapping[str, Any],
    *,
    system: str,
    replica: int,
    duration_ps: float,
    source_result: Mapping[str, Any],
) -> dict[str, Any]:
    """Load the finished stages of one round trip and any rejection.

    Stages after a missing or rejected stage are ``None``.
    """

    recorded: dict[str, Any] = {
        "forward": None,
        "target_equilibration": None,
        "reverse": None,
        "rejection": None,
    }
    common = {"system": system, "replica": replica, "duration_ps": duration_ps}
    endpoint_result = source_result
    for direction in ("forward", "reverse"):
        directory = _leg_directory(root, system, replica, duration_ps, direction)
        inputs = _stage_inputs(
            config, **common, direction=direction, endpoint_result=endpoint_result
        )
        leg = _load_complete(directory, inputs, _site_check_interval_steps(config))
        if leg is None:
            rejection = _load_rejection(directory, fingerprint=json_fingerprint(inputs))
            if rejection is not None:
                recorded["rejection"] = rejection_summary(directory, rejection)
            return recorded
        recorded[direction] = leg
        if direction == "forward":
            inputs = _target_equilibration_inputs(config, **common, forward_result=leg)
            endpoint_result = _stage_result_if_complete(
                _target_equilibration_directory(root, system, replica, duration_ps),
                json_fingerprint(inputs),
            )
            if endpoint_result is None:
                return recorded
            recorded["target_equilibration"] = endpoint_result
    return recorded


# ---- target equilibration ----


def _require_target_backend(config: Mapping[str, Any], calculator: Any) -> None:
    """Fail before writing state if a fairchem target fell back to another backend during the run."""

    _, target = _endpoint_ids(config)
    specification = config["endpoints"][target]
    if specification.get("backend") == "fairchem":
        assert_resolved_execution_mode(calculator, specification.get("required_execution_mode"))


def _equilibrate_target_endpoint(
    root: Path,
    config: Mapping[str, Any],
    *,
    system: str,
    replica: int,
    duration_ps: float,
    calculator: Any,
    calculator_provenance: Mapping[str, Any],
    forward_result: Mapping[str, Any],
    fast_calculator: Any | None = None,
) -> dict[str, Any]:
    """Continue the forward trajectory with the target calculator.

    With multiple time stepping, ``fast_calculator`` drives the steps between two outer steps.
    """

    stage_inputs = _target_equilibration_inputs(
        config,
        system=system,
        replica=replica,
        duration_ps=duration_ps,
        forward_result=forward_result,
    )
    fingerprint = json_fingerprint(stage_inputs)
    directory = _target_equilibration_directory(root, system, replica, duration_ps)
    return _run_stage(
        directory,
        lambda: _stage_result_if_complete(directory, fingerprint),
        lambda: _continue_at_target(
            config,
            directory,
            stage_inputs,
            fingerprint,
            start_snapshot=Path(str(forward_result["snapshot"])).resolve(strict=True),
            calculator=calculator,
            calculator_provenance=calculator_provenance,
            fast_calculator=fast_calculator,
        ),
    )


def _continue_at_target(
    config: Mapping[str, Any],
    directory: Path,
    stage_inputs: Mapping[str, Any],
    fingerprint: str,
    *,
    start_snapshot: Path,
    calculator: Any,
    calculator_provenance: Mapping[str, Any],
    fast_calculator: Any | None,
) -> dict[str, Any]:
    arrays, done = _npz_dict(start_snapshot), 0
    atoms = _atoms_from_arrays(arrays)
    _validate_checkpoint_atoms(atoms, "forward alchemical terminal")
    initial_cell = np.asarray(atoms.cell, dtype=np.float64).copy()
    steps = int(stage_inputs["equilibration_steps"])
    outer_steps = _npt_mts_outer_steps(config)
    checkpoint = directory / "checkpoint.npz"
    if checkpoint.is_file():
        arrays = _npz_dict(checkpoint)
        if str(np.asarray(arrays["input_fingerprint"]).item()) != fingerprint:
            raise CampaignError(f"checkpoint inputs changed: {checkpoint}")
        atoms = _atoms_from_arrays(arrays)
        done = int(np.asarray(arrays["completed_steps"]).item())
        if not 0 <= done <= steps or done % outer_steps:
            raise CampaignError("target equilibration checkpoint has an invalid step count")
        _validate_checkpoint_atoms(atoms, "target equilibration")

    atoms.calc = calculator
    if outer_steps > 1:
        atoms.calc = MultipleTimeStepCalculator(fast_calculator, calculator, outer_steps, 1.0)
    dynamics = _new_mtk(atoms, config)
    _restore_mtk(dynamics, arrays)
    if outer_steps > 1:
        # Marks the start configuration as outer before the integrator evaluates it.
        atoms.get_forces()

    def state() -> dict[str, np.ndarray]:
        return {
            **_atoms_arrays(atoms),
            **_mtk_arrays(dynamics),
            "input_fingerprint": np.asarray(fingerprint),
        }

    checkpoint_interval = int(config["checkpoint_interval_steps"])
    started = time.time()
    for step in range(done, steps):
        if outer_steps > 1:
            atoms.calc.next_configuration_is_outer = (step + 1) % outer_steps == 0
        dynamics.run(1)
        done = step + 1
        if done % checkpoint_interval == 0 or done == steps:
            _require_target_backend(config, calculator)
            atomic_write_npz(
                checkpoint, **state(), completed_steps=np.asarray(done, dtype=np.int64)
            )

    snapshot = directory / "snapshot.npz"
    atomic_write_npz(snapshot, **state())
    result = {
        "format": RESULT_FORMAT,
        "status": "complete",
        "input_fingerprint": fingerprint,
        **stage_inputs,
        "completed_steps": steps,
        "initial_cell_A": initial_cell.tolist(),
        "final_cell_A": np.asarray(atoms.cell, dtype=np.float64).tolist(),
        "final_volume_A3": float(atoms.get_volume()),
        "final_temperature_K": float(atoms.get_temperature()),
        "snapshot": str(snapshot),
        "snapshot_sha256": sha256_file(snapshot),
        "wall_seconds": time.time() - started,
        "calculator_provenance": dict(calculator_provenance),
    }
    atomic_write_json(directory / "result.json", result)
    return result


# ---- switching legs ----


@dataclass
class _LegState:
    """Trajectory of a switching leg up to ``done`` steps; the content of its checkpoint."""

    atoms: Any
    dynamics_arrays: Mapping[str, np.ndarray]
    done: int = 0
    gaps_eV: list[float] = field(default_factory=list)  # U_target - U_source at each lambda jump
    cumulative_work_eV: list[float] = field(default_factory=lambda: [0.0])
    volumes_A3: list[float] = field(default_factory=list)
    temperatures_K: list[float] = field(default_factory=list)
    history: dict[str, Any] = field(default_factory=new_guard_history)


def _write_checkpoint(
    path: Path, state: _LegState, dynamics: Any, lattice: _IdealLattice, fingerprint: str
) -> None:
    atomic_write_npz(
        path,
        **_atoms_arrays(state.atoms),
        **_mtk_arrays(dynamics),
        input_fingerprint=np.asarray(fingerprint),
        completed_steps=np.asarray(state.done, dtype=np.int64),
        reference_scaled_positions=lattice.scaled_positions,
        reference_cell_A=lattice.cell,
        reference_nearest_neighbor_A=np.asarray(lattice.nearest, dtype=np.float64),
        energy_gaps_eV=np.asarray(state.gaps_eV, dtype=np.float64),
        cumulative_work_eV=np.asarray(state.cumulative_work_eV, dtype=np.float64),
        volumes_A3=np.asarray(state.volumes_A3, dtype=np.float64),
        temperatures_K=np.asarray(state.temperatures_K, dtype=np.float64),
        guard_history_json=_json_array(state.history),
    )


_CHECKPOINT_FIELDS = frozenset(
    {
        "numbers",
        "positions_A",
        "cell_A",
        "pbc",
        "momenta",
        "charge",
        "spin",
        "input_fingerprint",
        "completed_steps",
        "reference_scaled_positions",
        "reference_cell_A",
        "reference_nearest_neighbor_A",
        "energy_gaps_eV",
        "cumulative_work_eV",
        "volumes_A3",
        "temperatures_K",
        "guard_history_json",
    }
)


def _load_checkpoint(
    path: Path,
    *,
    fingerprint: str,
    total_steps: int,
    lattice: _IdealLattice,
    numbers: np.ndarray,
    outer_steps: int = 1,
    site_check_interval: int = 1,
) -> _LegState:
    """Read a leg checkpoint and check it against the inputs and the ideal lattice of the leg."""

    arrays = _npz_dict(path)
    missing = (_CHECKPOINT_FIELDS | _required_mtk_array_names(arrays)) - set(arrays)
    if missing:
        raise CampaignError(f"checkpoint is missing fields: {sorted(missing)}")
    if str(np.asarray(arrays["input_fingerprint"]).item()) != fingerprint:
        raise CampaignError(f"checkpoint inputs changed: {path}")
    done = int(np.asarray(arrays["completed_steps"]).item())
    if not 0 <= done <= total_steps or done % outer_steps:
        raise CampaignError("NPT switching checkpoint has an invalid completed-step count")
    for key, expected in (
        ("reference_scaled_positions", lattice.scaled_positions),
        ("reference_cell_A", lattice.cell),
        ("reference_nearest_neighbor_A", np.asarray(lattice.nearest)),
    ):
        if arrays[key].shape != expected.shape or not np.allclose(
            arrays[key], expected, rtol=0.0, atol=1.0e-12
        ):
            raise CampaignError(f"NPT switching checkpoint ideal reference changed: {key}")
    atoms = _atoms_from_arrays(arrays)
    _validate_checkpoint_atoms(atoms, "NPT switching")
    if not np.array_equal(atoms.numbers, numbers) or not np.all(atoms.pbc):
        raise CampaignError("NPT switching checkpoint atom order or periodicity changed")
    jumps = done // outer_steps
    histories = {
        "energy_gaps_eV": jumps,
        "cumulative_work_eV": jumps + 1,
        "volumes_A3": done,
        "temperatures_K": done,
    }
    for key, length in histories.items():
        if arrays[key].shape != (length,) or not np.all(np.isfinite(arrays[key])):
            raise CampaignError(f"NPT switching checkpoint history is incomplete: {key}")
    return _LegState(
        atoms,
        arrays,
        done,
        *(np.asarray(arrays[key], dtype=np.float64).tolist() for key in histories),
        history=_load_guard_history(arrays, done, site_check_interval),
    )


def _finished_leg(
    directory: Path, stage_inputs: Mapping[str, Any], site_check_interval: int
) -> dict[str, Any] | None:
    """Result of a finished leg; a leg rejected earlier raises its rejection again."""

    result = _load_complete(directory, stage_inputs, site_check_interval)
    if result is None:
        rejection = _load_rejection(directory, fingerprint=json_fingerprint(stage_inputs))
        if rejection is not None:
            raise SiteIdentityRejection(
                f"a prior site-identity failure is terminal: {directory}",
                directory=directory,
                record=rejection,
            )
    return result


def _run_leg(
    root: Path,
    config: Mapping[str, Any],
    *,
    system: str,
    replica: int,
    duration_ps: float,
    direction: Direction,
    calculator_a: Any,
    calculator_b: Any,
    calculator_provenance: Mapping[str, Any],
    endpoint_result: Mapping[str, Any],
    guard: Mapping[str, Any],
) -> dict[str, Any]:
    """Run or resume one switching leg from the snapshot of *endpoint_result* and return its result."""

    stage_inputs = _stage_inputs(
        config,
        system=system,
        replica=replica,
        duration_ps=duration_ps,
        direction=direction,
        endpoint_result=endpoint_result,
    )
    directory = _leg_directory(root, system, replica, duration_ps, direction)

    def run() -> dict[str, Any]:
        result = _switch(
            config,
            directory,
            stage_inputs,
            start_snapshot=Path(str(endpoint_result["snapshot"])).resolve(strict=True),
            calculator_a=calculator_a,
            calculator_b=calculator_b,
        )
        result.update(calculator_provenance=calculator_provenance, guard_provenance=guard)
        atomic_write_json(directory / "result.json", result)
        return result

    interval = _site_check_interval_steps(config)
    return _run_stage(directory, lambda: _finished_leg(directory, stage_inputs, interval), run)


def _switch(
    config: Mapping[str, Any],
    directory: Path,
    stage_inputs: Mapping[str, Any],
    *,
    start_snapshot: Path,
    calculator_a: Any,
    calculator_b: Any,
) -> dict[str, Any]:
    """Integrate a leg to its end, with a checkpoint at every interval, and return its result."""

    system, direction = stage_inputs["system"], stage_inputs["direction"]
    fingerprint = json_fingerprint(stage_inputs)
    label = f"{system} replica {stage_inputs['replica']} {direction} NPT switching"
    steps = int(stage_inputs["switching_steps"])
    outer_steps = _npt_mts_outer_steps(config)
    site_check_interval = _site_check_interval_steps(config)
    checkpoint_interval = int(config["checkpoint_interval_steps"])
    guard_interval = int(config["guard_interval_steps"])
    grid = guarded_switching_schedule(steps, direction)
    checkpoint = directory / "checkpoint.npz"

    start_arrays = _npz_dict(start_snapshot)
    atoms = _atoms_from_arrays(start_arrays)
    initial_cell = np.asarray(atoms.cell, dtype=np.float64).copy()
    _validate_checkpoint_atoms(atoms, "NPT endpoint")
    lattice = _IdealLattice.from_start(config, system, atoms)

    def reject(
        message: str, reason: str, volume_guard: Mapping[str, Any] | None = None
    ) -> SiteIdentityRejection:
        record = _write_rejection(
            directory,
            stage_inputs=stage_inputs,
            fingerprint=fingerprint,
            history=state.history,
            reason=reason,
            volume_guard=volume_guard,
        )
        return SiteIdentityRejection(message, directory=directory, record=record)

    if checkpoint.is_file():
        state = _load_checkpoint(
            checkpoint,
            fingerprint=fingerprint,
            total_steps=steps,
            lattice=lattice,
            numbers=atoms.numbers,
            outer_steps=outer_steps,
            site_check_interval=site_check_interval,
        )
        atoms = state.atoms
        diagnostic = lattice.check(atoms, lattice.current_nearest(atoms))
        _validate_resumed_guard_state(state.history, diagnostic, state.done)
    else:
        state = _LegState(atoms, start_arrays)
        diagnostic = lattice.check(atoms, lattice.nearest)
        update_guard_history(state.history, diagnostic, step=0)
        if not diagnostic["stable_site_identity"]:
            raise reject(
                "NPT endpoint snapshot does not preserve labeled-site identity",
                _site_loss_reason(atoms, lattice.scaled_positions, diagnostic),
            )

    start_lambda = float(grid[state.done])
    if outer_steps == 1:
        mixture = AlchemicalCalculator(calculator_a, calculator_b, start_lambda)
    else:
        mixture = MultipleTimeStepCalculator(calculator_a, calculator_b, outer_steps, start_lambda)
    atoms.calc = mixture
    dynamics = _new_mtk(atoms, config)
    _restore_mtk(dynamics, state.dynamics_arrays)

    def save() -> None:
        _require_target_backend(config, calculator_b)
        _write_checkpoint(checkpoint, state, dynamics, lattice, fingerprint)

    started = time.time()
    for index in range(state.done, steps):
        # Lambda jumps at fixed coordinates before each outer step.
        if index % outer_steps == 0:
            mixture.set_lambda(float(grid[index]))
            gap = mixture.energy_gap(atoms)
            increment = float(grid[index + outer_steps] - grid[index]) * gap
            state.gaps_eV.append(gap)
            state.cumulative_work_eV.append(state.cumulative_work_eV[-1] + increment)
            mixture.set_lambda(float(grid[index + outer_steps]))
        if outer_steps > 1:
            mixture.next_configuration_is_outer = (index + 1) % outer_steps == 0
        dynamics.run(1)
        done = state.done = index + 1
        state.volumes_A3.append(float(atoms.get_volume()))
        state.temperatures_K.append(float(atoms.get_temperature()))
        if done % site_check_interval == 0:
            diagnostic = lattice.check(atoms, lattice.current_nearest(atoms))
            update_guard_history(state.history, diagnostic, step=done)
            if not diagnostic["stable_site_identity"]:
                save()
                raise reject(
                    f"{label} lost labeled-site identity at step {done}",
                    _site_loss_reason(atoms, lattice.scaled_positions, diagnostic),
                )
        if done % guard_interval == 0 or done == steps:
            try:
                _guard_atoms(atoms, config)
            except GuardViolation as violation:
                # The target model does not hold the structure at this volume, so a rerun cannot help.
                raise reject(
                    f"{label} left the volume guard at step {done}: {violation}",
                    "volume-guard",
                    {"step": done, **violation.details},
                ) from violation
        if done % checkpoint_interval == 0 or done == steps:
            save()

    work = signed_protocol_work(grid[::outer_steps], state.gaps_eV)
    if not math.isclose(work, state.cumulative_work_eV[-1], rel_tol=1.0e-12, abs_tol=1.0e-10):
        raise CampaignError("incremental and independently integrated NPT work disagree")
    site_summary = guard_history_summary(state.history)
    snapshot = directory / "snapshot.npz"
    atomic_write_npz(
        snapshot,
        **_atoms_arrays(atoms),
        **_mtk_arrays(dynamics),
        input_fingerprint=np.asarray(fingerprint),
    )
    return {
        "format": RESULT_FORMAT,
        "status": "complete",
        "input_fingerprint": fingerprint,
        **stage_inputs,
        "work_sign_convention": (
            "W=sum[(lambda[i+1]-lambda[i])*(U_target-U_source)(x_i)]; reverse "
            "starts at the target endpoint"
        ),
        "work_eV": work,
        "work_eV_per_atom": work / len(atoms),
        "initial_volume_A3": state.volumes_A3[0],
        "final_volume_A3": float(atoms.get_volume()),
        "initial_cell_A": initial_cell.tolist(),
        "final_cell_A": np.asarray(atoms.cell, dtype=np.float64).tolist(),
        "volume_A3": sample_statistics(state.volumes_A3),
        "temperature_K_observed": sample_statistics(state.temperatures_K),
        "initial_ideal_nearest_neighbor_distance_A": lattice.nearest,
        "final_ideal_nearest_neighbor_distance_A": lattice.current_nearest(atoms),
        "maximum_site_displacement_A": site_summary["maximum_d_own_A"],
        "site_identity": site_summary,
        "final_lambda": float(grid[-1]),
        "snapshot": str(snapshot),
        "snapshot_sha256": sha256_file(snapshot),
        "wall_seconds": time.time() - started,
    }


def run_alchemical(
    output_root: str | Path, *, system: str, replica: int, switching_ps_value: float
) -> dict[str, Any]:
    """Run or resume one round trip and return its bidirectional estimate.

    A leg that loses its sites or leaves the volume guard gives a ``rejected`` outcome, which a rerun
    returns again.
    """

    root, config = load_campaign(output_root)
    if _workflow_mode(config) != "alchemical":
        raise CampaignError("this campaign is not in alchemical mode")
    duration = float(switching_ps_value)
    if duration not in [float(value) for value in config["switching_ps"]]:
        raise ValueError("switching_ps is not in this campaign")
    source_endpoint, target_endpoint = _endpoint_ids(config)
    source_result = prepare_endpoint(
        root, system=system, replica=replica, endpoint=source_endpoint, _wait_for_claim=True
    )
    common = {"system": system, "replica": replica, "duration_ps": duration}
    recorded = recorded_round_trip(root, config, **common, source_result=source_result)
    if recorded["rejection"] is not None:
        return recorded["rejection"]
    forward, reverse = recorded["forward"], recorded["reverse"]
    target_equilibration = recorded["target_equilibration"]
    if reverse is None:
        guard = guard_provenance()
        calculator_a, provenance_a = make_calculator(source_endpoint, config, root, system=system)
        calculator_b, provenance_b = make_calculator(target_endpoint, config, root, system=system)
        provenance = {source_endpoint: provenance_a, target_endpoint: provenance_b}
        leg = {
            **common,
            "calculator_a": calculator_a,
            "calculator_b": calculator_b,
            "calculator_provenance": provenance,
            "guard": guard,
        }
        multiple_time_steps = _npt_mts_outer_steps(config) > 1
        try:
            if forward is None:
                forward = _run_leg(
                    root, config, **leg, direction="forward", endpoint_result=source_result
                )
            if target_equilibration is None:
                target_equilibration = _equilibrate_target_endpoint(
                    root,
                    config,
                    **common,
                    calculator=calculator_b,
                    calculator_provenance=provenance if multiple_time_steps else provenance_b,
                    forward_result=forward,
                    fast_calculator=calculator_a if multiple_time_steps else None,
                )
            reverse = _run_leg(
                root, config, **leg, direction="reverse", endpoint_result=target_equilibration
            )
        except SiteIdentityRejection as rejection:
            return rejection_summary(rejection.directory, rejection.record)
    return bidirectional_estimate(float(forward["work_eV"]), float(reverse["work_eV"]))
