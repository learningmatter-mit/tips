"""Alchemical NPT legs on two atoms: restarts, terminal rejections and the time-step packing."""

from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.md.nose_hoover_chain import MTKNPT, IsotropicMTKNPT

from tips.labels.md.free_energy import ase_alchemical
from tips.labels.md.free_energy.ase_alchemical import (
    SITE_IDENTITY_REJECTION_FILE,
    SiteIdentityRejection,
    _equilibrate_target_endpoint,
    _leg_directory,
    _run_leg,
    _site_loss_reason,
    current_ideal_nearest_neighbor,
    recorded_round_trip,
    rejection_summary,
)
from tips.labels.md.free_energy.common import atomic_write_npz, sha256_file
from tips.labels.md.free_energy.dynamics import (
    _atoms_arrays,
    _element_nearest_neighbor_distances,
    _initialize_velocities,
    _mtk_arrays,
    _new_mtk,
)
from tips.labels.md.free_energy.site_guard import periodic_site_identity_guard

CELL = np.asarray([[4.0, 0.0, 0.0], [1.0, 5.0, 0.0], [0.5, 0.8, 6.0]])


class HarmonicCalculator(Calculator):
    implemented_properties: ClassVar[list[str]] = ["energy", "free_energy", "forces", "stress"]

    def __init__(self, spring: float) -> None:
        super().__init__()
        self.spring = spring
        self.evaluations = 0

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes) -> None:
        super().calculate(atoms, properties, system_changes)
        self.evaluations += 1
        positions = np.asarray(self.atoms.positions)
        energy = 0.5 * self.spring * float(np.sum(positions * positions))
        self.results = {
            "energy": energy,
            "free_energy": energy,
            "forces": -self.spring * positions,
            "stress": np.zeros(6),
        }


@pytest.fixture
def config() -> dict:
    return {
        "timestep_fs": 1.0,
        "temperature_K": 300.0,
        "pressure_GPa": 0.0,
        "schedule": "ninth-order-polynomial",
        "source_endpoint": "student",
        "target_endpoint": "reference",
        "endpoints": {"student": {}, "reference": {}},
        "npt": {
            "equilibration_steps": 4,
            "thermostat_damping_fs": 100.0,
            "barostat_damping_fs": 1000.0,
            "cell_mode": "full",
        },
        "guards": {
            "minimum_volume_per_atom_A3": 1.0,
            "maximum_volume_per_atom_A3": 1000.0,
            "maximum_cell_condition_number": 100.0,
            "maximum_force_eV_A": 1.0e4,
        },
        "checkpoint_interval_steps": 2,
        "guard_interval_steps": 2,
        "systems": {"solid": {"atom_count": 2}},
    }


def start_atoms(positions: list[list[float]], seed: int | None = None) -> Atoms:
    atoms = Atoms("Cu2", positions=positions, cell=CELL, pbc=True)
    atoms.info.update(charge=0, spin=0)
    atoms.set_momenta(np.zeros((2, 3)))
    if seed is not None:
        _initialize_velocities(atoms, 300.0, np.random.default_rng(seed))
    return atoms


def write_snapshot(path: Path, atoms: Atoms, config: dict) -> dict:
    """Write an NPT end state and return the part of a stage result that points to it."""

    atoms.calc = HarmonicCalculator(0.01)
    dynamics = _new_mtk(atoms, config)
    expected = MTKNPT if config["npt"]["cell_mode"] == "full" else IsotropicMTKNPT
    assert type(dynamics) is expected
    atomic_write_npz(path, **_atoms_arrays(atoms), **_mtk_arrays(dynamics))
    return {"snapshot": str(path), "snapshot_sha256": sha256_file(path)}


def run_leg(root: Path, config: dict, start: dict, target: Calculator | None = None) -> dict:
    """Run a forward leg of four steps."""

    return _run_leg(
        root,
        config,
        system="solid",
        replica=0,
        duration_ps=0.004,
        direction="forward",
        calculator_a=HarmonicCalculator(0.01),
        calculator_b=target or HarmonicCalculator(0.02),
        calculator_provenance={},
        endpoint_result=start,
        guard={},
    )


def interrupt_after_two_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the first checkpoint at step 2 raise after it is written."""

    write = ase_alchemical.atomic_write_npz

    def write_then_stop(path, **arrays):
        write(path, **arrays)
        if Path(path).name == "checkpoint.npz" and int(arrays["completed_steps"]) == 2:
            monkeypatch.setattr(ase_alchemical, "atomic_write_npz", write)
            raise RuntimeError("simulated preemption")

    monkeypatch.setattr(ase_alchemical, "atomic_write_npz", write_then_stop)


@pytest.mark.parametrize(
    ("deformation", "cell_mode"),
    [
        (np.eye(3) * 1.03, "isotropic"),
        ([[1.0, 0.35, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.2]], "full"),
    ],
)
def test_ideal_nearest_neighbor_follows_the_smallest_stretch(deformation, cell_mode: str) -> None:
    atoms = Atoms("Cu", cell=CELL @ deformation, pbc=True)
    nearest = current_ideal_nearest_neighbor(atoms, CELL, 2.8, cell_mode=cell_mode)
    assert nearest == pytest.approx(2.8 * np.linalg.svd(deformation, compute_uv=False).min())


@pytest.mark.parametrize(
    "site_settings", [{}, {"site_check_interval_steps": 2, "site_check_same_element": True}]
)
@pytest.mark.parametrize("outer_steps", [1, 2])
@pytest.mark.parametrize("cell_mode", ["isotropic", "full"])
def test_leg_restart_matches_uninterrupted_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config: dict,
    cell_mode: str,
    outer_steps: int,
    site_settings: dict,
) -> None:
    config["npt"].update(cell_mode=cell_mode, mts_outer_steps=outer_steps)
    config["guards"].update(site_settings)
    atoms = start_atoms([[2.0, 2.0, 2.0], [4.0, 2.0, 2.0]], seed=17)
    start = write_snapshot(tmp_path / "start.npz", atoms, config)
    monkeypatch.setattr(ase_alchemical, "_load_system_atoms", lambda config, system: atoms.copy())

    target = HarmonicCalculator(0.02)
    uninterrupted = run_leg(tmp_path / "uninterrupted", config, start, target)
    # The target model enters only on outer configurations, including both ends.
    assert target.evaluations == 4 // outer_steps + 1
    leg = _leg_directory(tmp_path / "uninterrupted", "solid", 0, 0.004, "forward")
    with np.load(leg / "checkpoint.npz") as stored:
        assert stored["energy_gaps_eV"].shape == (4 // outer_steps,)
        assert stored["volumes_A3"].shape == (4,)

    interrupt_after_two_steps(monkeypatch)
    with pytest.raises(RuntimeError, match="simulated preemption"):
        run_leg(tmp_path / "restarted", config, start)
    restarted = run_leg(tmp_path / "restarted", config, start)

    for key in ("work_eV", "volume_A3", "temperature_K_observed", "site_identity"):
        assert restarted[key] == uninterrupted[key], key
    site = uninterrupted["site_identity"]
    assert site["checks"] == 4 // site_settings.get("site_check_interval_steps", 1) + 1
    assert ("site_competitors" in site["final"]) == bool(site_settings)


@pytest.mark.parametrize(
    ("exchange", "reason"),
    [([1, 2], "hydrogen-group-exchange"), ([1, 4], "site-identity"), ([0, 3], "site-identity")],
)
def test_site_loss_reason_separates_hydrogen_exchange_within_a_group(
    exchange: list[int], reason: str
) -> None:
    # Two NH2 groups: N-H 1 A, H-N-H 106 degrees, groups 4 A apart (not half the cell).
    group = np.asarray([[2.0, 4.0, 4.0], [2.6, 4.8, 4.0], [2.6, 3.2, 4.0]])
    positions = np.concatenate([group, group + [4.0, 0.0, 0.0]])
    atoms = Atoms("NH2NH2", positions=positions, cell=[10.0, 8.0, 8.0], pbc=True)
    reference = np.asarray(atoms.get_scaled_positions())
    positions[exchange] = positions[exchange[::-1]]
    atoms.set_positions(positions)

    diagnostic = periodic_site_identity_guard(
        atoms, reference, 1.0, element_nearest_neighbor_A=_element_nearest_neighbor_distances(atoms)
    )

    assert diagnostic["stable_site_identity"] is False
    assert diagnostic["migrated_atom_indices"] == exchange
    assert _site_loss_reason(atoms, reference, diagnostic) == reason


@pytest.mark.parametrize("reason", ["site-identity", "volume-guard"])
def test_rejection_is_terminal_and_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: dict, reason: str
) -> None:
    # Sites 1.6 A apart, so exchanging the atoms is not a rigid lattice translation.
    atoms = start_atoms([[1.0, 2.0, 2.0], [2.6, 2.0, 2.0]])
    ideal = atoms.copy()
    if reason == "site-identity":
        atoms.set_positions(atoms.get_positions()[::-1])
    else:
        # The cell holds 60 A^3 per atom, so the first check of the volume guard fails.
        config["guards"]["maximum_volume_per_atom_A3"] = 50.0
    start = write_snapshot(tmp_path / "start.npz", atoms, config)
    monkeypatch.setattr(ase_alchemical, "_load_system_atoms", lambda config, system: ideal.copy())

    with pytest.raises(SiteIdentityRejection) as first:
        run_leg(tmp_path, config, start)
    with pytest.raises(SiteIdentityRejection, match="terminal") as again:
        run_leg(tmp_path, config, start)

    record, directory = first.value.record, first.value.directory
    assert again.value.record == record
    summary = rejection_summary(directory, record)
    expected = {
        "status": "rejected",
        "reason": reason,
        "direction": "forward",
        "record": str(directory / SITE_IDENTITY_REJECTION_FILE),
    }
    if reason == "site-identity":
        expected.update(step=0, migrated_atom_count=2)
    else:
        assert summary.pop("volume_per_atom_A3") > 50.0
        expected.update(step=2)
    assert summary == expected
    recorded = recorded_round_trip(
        tmp_path, config, system="solid", replica=0, duration_ps=0.004, source_result=start
    )
    assert recorded == {
        "forward": None,
        "target_equilibration": None,
        "reverse": None,
        "rejection": rejection_summary(directory, record),
    }


@pytest.mark.parametrize("outer_steps", [1, 2])
@pytest.mark.parametrize("cell_mode", ["isotropic", "full"])
def test_target_equilibration_restart_matches_uninterrupted_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config: dict,
    cell_mode: str,
    outer_steps: int,
) -> None:
    config["npt"].update(cell_mode=cell_mode, mts_outer_steps=outer_steps)
    atoms = start_atoms([[0.1, 0.0, 0.0], [1.9, 0.0, 0.0]], seed=19)
    forward = write_snapshot(tmp_path / "forward.npz", atoms, config)

    def run(root: Path, target: Calculator) -> dict:
        return _equilibrate_target_endpoint(
            root,
            config,
            system="solid",
            replica=0,
            duration_ps=3.0,
            calculator=target,
            calculator_provenance={"endpoint": "reference"},
            forward_result=forward,
            fast_calculator=HarmonicCalculator(0.01) if outer_steps > 1 else None,
        )

    target = HarmonicCalculator(0.02)
    uninterrupted = run(tmp_path / "uninterrupted", target)
    assert target.evaluations == 4 // outer_steps + 1
    assert uninterrupted["start_snapshot_sha256"] == forward["snapshot_sha256"]

    interrupt_after_two_steps(monkeypatch)
    with pytest.raises(RuntimeError, match="simulated preemption"):
        run(tmp_path / "restarted", HarmonicCalculator(0.02))
    restarted = run(tmp_path / "restarted", HarmonicCalculator(0.02))
    assert restarted["snapshot_sha256"] == uninterrupted["snapshot_sha256"]


def test_target_backend_fallback_is_never_checkpointed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: dict
) -> None:
    mode = "umas_fast_gpu"
    config["endpoints"]["reference"] = {"backend": "fairchem", "required_execution_mode": mode}
    atoms = start_atoms([[2.0, 2.0, 2.0], [4.0, 2.0, 2.0]], seed=29)
    start = write_snapshot(tmp_path / "start.npz", atoms, config)
    monkeypatch.setattr(ase_alchemical, "_load_system_atoms", lambda config, system: atoms.copy())

    class FallingBackCalculator(HarmonicCalculator):
        """Report the fast backend until the fourth evaluation, then a silent fallback."""

        def __init__(self) -> None:
            super().__init__(0.02)
            settings = SimpleNamespace(execution_mode=mode)
            self.predictor = SimpleNamespace(inference_settings=settings)

        def calculate(self, *args, **kwargs) -> None:
            super().calculate(*args, **kwargs)
            if self.evaluations >= 4:
                self.predictor.inference_settings.execution_mode = "general"

    with pytest.raises(RuntimeError, match="'general'"):
        run_leg(tmp_path, config, start, FallingBackCalculator())

    leg = _leg_directory(tmp_path, "solid", 0, 0.004, "forward")
    with np.load(leg / "checkpoint.npz") as stored:
        assert int(stored["completed_steps"]) == 2
    assert not (leg / "result.json").exists()
