"""Site-identity guard, guarded switching schedule and fixed-volume Frenkel-Ladd stages."""

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from tips.labels.md.free_energy import ase_frenkel_ladd
from tips.labels.md.free_energy.ase_frenkel_ladd import (
    _equilibrate_einstein_endpoint,
    _initial_preparation_atoms,
    _spring_constants_by_symbol,
    _write_or_reuse_exact_npz,
)
from tips.labels.md.free_energy.common import (
    CampaignError,
    _npz_dict,
    atomic_write_npz,
    sha256_file,
)
from tips.labels.md.free_energy.dynamics import (
    _atoms_arrays,
    _initialize_velocities,
    _rng_arrays,
)
from tips.labels.md.free_energy.site_guard import (
    MARGIN_EPSILON_FRACTION,
    guard_history_summary,
    guarded_switching_schedule,
    new_guard_history,
    periodic_site_identity_guard,
    update_guard_history,
)


def copper_chain(
    positions: list[float], sites: tuple[float, ...] = (0.0, 0.5), length: float = 4.0
) -> tuple[Atoms, np.ndarray]:
    """Cu atoms at *positions* [A] along x, and their sites in scaled coordinates."""

    atoms = Atoms(
        f"Cu{len(positions)}",
        positions=[[x, 0.0, 0.0] for x in positions],
        cell=[length, 5.0, 5.0],
        pbc=True,
    )
    return atoms, np.asarray([[x, 0.0, 0.0] for x in sites])


# ---- site guard ----


def test_guard_removes_common_translation_and_uses_fast_certificate() -> None:
    result = periodic_site_identity_guard(*copper_chain([1.2, 1.4]), 2.0)

    assert result["stable_site_identity"] is True
    assert result["migrated_atom_count"] == 0
    assert result["exact_competitor_atom_count"] == 0
    assert result["mass_weighted_common_translation_A"][0] == pytest.approx(0.3)
    assert result["maximum_d_own_A"] == pytest.approx(0.9)
    assert result["minimum_normalized_margin"] == pytest.approx(0.2)


@pytest.mark.parametrize("positions", [[1.1, 0.9], [1.0, 1.0]])
def test_guard_rejects_crossings_and_voronoi_ties(positions: list[float]) -> None:
    result = periodic_site_identity_guard(*copper_chain(positions), 2.0)

    assert result["stable_site_identity"] is False
    assert result["migrated_atom_count"] == 2
    assert result["exact_competitor_atom_count"] == 2
    assert result["minimum_normalized_margin"] <= MARGIN_EPSILON_FRACTION


def test_guard_checks_exact_competitor_beyond_global_half_distance() -> None:
    atoms, reference = copper_chain([-0.55, 1.45, 7.1], (0.0, 0.2, 0.6), 10.0)

    result = periodic_site_identity_guard(atoms, reference, 2.0)

    assert result["stable_site_identity"] is True
    assert result["exact_competitor_atom_count"] == 1
    assert result["maximum_d_own_A"] == pytest.approx(1.1)
    assert result["minimum_normalized_margin"] > MARGIN_EPSILON_FRACTION


def test_guard_accepts_a_local_voronoi_crossing_without_exchange() -> None:
    atoms, reference = copper_chain([1.01, 1.495, 3.495], (0.0, 1.0 / 3.0, 2.0 / 3.0), 6.0)

    result = periodic_site_identity_guard(atoms, reference, 2.0)

    assert result["minimum_local_normalized_margin"] < 0.0
    assert result["assignment_identity_optimal"] is True
    assert result["assignment_unique_with_hysteresis"] is True
    assert result["stable_site_identity"] is True
    assert result["migrated_atom_count"] == 0


def hydroxide(hydrogen_shift_A: float) -> tuple[Atoms, np.ndarray]:
    """Two O-H units with 1 A bonds. Sites of the same element are 6.93 A apart."""

    reference = np.asarray([[0.0, 0.0, 0.0], [0.125, 0.0, 0.0], [0.5, 0.5, 0.5], [0.625, 0.5, 0.5]])
    atoms = Atoms("OHOH", scaled_positions=reference, cell=[8.0, 8.0, 8.0], pbc=True)
    atoms.positions[[1, 3], 0] -= hydrogen_shift_A
    return atoms, reference


def test_same_element_guard_bounds_hydrogen_by_hydrogen_spacing() -> None:
    # Each H sits closer to its O site than to its own site, so two rows have negative
    # all-site margins and force the exact solve. No other H site is anywhere near.
    atoms, reference = hydroxide(0.55)
    spacing = {1: 4.0 * np.sqrt(3.0), 8: 4.0 * np.sqrt(3.0)}

    all_sites = periodic_site_identity_guard(atoms, reference, 1.0)
    same_element = periodic_site_identity_guard(
        atoms, reference, 1.0, element_nearest_neighbor_A=spacing
    )

    assert all_sites["assignment_check_mode"] == "exact-periodic-hungarian"
    assert all_sites["stable_site_identity"] is True
    assert same_element["assignment_check_mode"] == "two-row-margin-lower-bound"
    assert same_element["stable_site_identity"] is True
    assert same_element["exact_competitor_atom_count"] == 0
    assert same_element["site_competitors"] == "same-element"

    atoms.positions[[1, 3]] = atoms.positions[[3, 1]]
    exchanged = periodic_site_identity_guard(
        atoms, reference, 1.0, element_nearest_neighbor_A=spacing
    )
    assert exchanged["stable_site_identity"] is False
    assert exchanged["migrated_atom_indices"] == [1, 3]


def test_same_element_guard_leaves_a_lone_element_without_competitors() -> None:
    atoms, reference = hydroxide(0.0)
    atoms.numbers[2] = 7
    atoms.positions[0] += [1.5, 1.5, 0.0]

    result = periodic_site_identity_guard(
        atoms, reference, 1.0, element_nearest_neighbor_A={1: 4.0 * np.sqrt(3.0)}
    )

    assert result["stable_site_identity"] is True
    assert result["assignment_check_mode"] == "two-row-margin-lower-bound"


@pytest.mark.parametrize("positions", [[1.2, 1.4], [1.1, 0.9], [1.0, 1.0], [-0.55, 1.45, 7.1]])
def test_same_element_guard_matches_all_site_guard_for_one_element(positions: list[float]) -> None:
    chain = ((0.0, 0.5), 4.0) if len(positions) == 2 else ((0.0, 0.2, 0.6), 10.0)
    atoms, reference = copper_chain(positions, *chain)

    all_sites = periodic_site_identity_guard(atoms, reference, 2.0)
    same_element = periodic_site_identity_guard(
        atoms, reference, 2.0, element_nearest_neighbor_A={29: 2.0}
    )

    for key in (
        "stable_site_identity",
        "assignment_check_mode",
        "migrated_atom_indices",
        "minimum_normalized_margin",
        "minimum_local_normalized_margin",
        "exact_competitor_atom_count",
    ):
        assert same_element[key] == pytest.approx(all_sites[key]), key


def test_guard_history_records_every_step_and_first_failure() -> None:
    history = new_guard_history()
    for step, positions in enumerate(([0.8, 1.2], [1.1, 0.9])):
        diagnostic = periodic_site_identity_guard(*copper_chain(positions), 2.0)
        update_guard_history(history, diagnostic, step=step)

    result = guard_history_summary(history)

    assert result["checks"] == 2
    assert result["stable_site_identity"] is False
    assert result["maximum_migrated_atom_count"] == 2
    assert result["first_failure"]["step"] == 1
    assert result["maximum_d_own_over_d_nn"] == pytest.approx(0.55)
    assert result["rms_displacement_A"]["maximum"] == pytest.approx(1.1)


@pytest.mark.parametrize("steps", [1_000, 3_000, 10_000, 30_000, 100_000])
@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_guarded_schedule_clips_roundoff_and_is_monotonic(steps: int, direction: str) -> None:
    grid = guarded_switching_schedule(steps, direction)
    increasing = grid if direction == "forward" else grid[::-1]

    assert increasing[[0, -1]].tolist() == [0.0, 1.0]
    assert np.all((0.0 <= grid) & (grid <= 1.0))
    assert np.all(np.diff(increasing) >= 0.0)


# ---- Frenkel-Ladd stages ----


def test_preparation_lifts_atoms_to_the_image_nearest_to_their_site(tmp_path: Path) -> None:
    cell = np.asarray([[10.0, 0.0, 0.0], [9.0, 1.0, 0.0], [0.0, 0.0, 8.0]])
    reference = np.asarray([[0.0, 0.0, 0.0], [0.25, 0.25, 0.5]])
    ideal = Atoms("Cu2", scaled_positions=reference, cell=cell, pbc=True)
    sites = reference @ cell
    displaced = np.asarray([[0.46, -0.51, 0.0], [-0.46, 0.51, 0.0]])
    expected = np.asarray([[0.01, -0.51, 0.0], [-0.01, 0.51, 0.0]])

    # The result must not depend on the periodic image in the endpoint snapshot.
    for index, images in enumerate(([[1, -2, 0], [-1, 2, 0]], [[-2, 1, 0], [2, -1, 0]])):
        endpoint = ideal.copy()
        endpoint.set_positions(sites + (displaced + images) @ cell)
        snapshot = tmp_path / f"endpoint-{index}.npz"
        atomic_write_npz(snapshot, **_atoms_arrays(endpoint))

        prepared = _initial_preparation_atoms(snapshot, ideal, reference)

        np.testing.assert_allclose(prepared.positions - sites, expected, rtol=0.0, atol=1.0e-12)


def test_snapshot_is_written_once_and_compared_afterwards(tmp_path: Path) -> None:
    path = tmp_path / "snapshot.npz"
    arrays = {"coordinates": np.arange(6.0).reshape(2, 3), "fingerprint": np.asarray("a" * 64)}
    _write_or_reuse_exact_npz(path, label="test snapshot", arrays=arrays)
    original = path.read_bytes()

    changed = {**arrays, "coordinates": arrays["coordinates"] + 1.0}
    with pytest.raises(CampaignError, match="deterministic restart state"):
        _write_or_reuse_exact_npz(path, label="test snapshot", arrays=changed)
    _write_or_reuse_exact_npz(path, label="test snapshot", arrays=arrays)
    assert path.read_bytes() == original

    # The memory layout must not change the file, because later stages are bound to its digest.
    fortran = {**arrays, "coordinates": np.asfortranarray(arrays["coordinates"])}
    _write_or_reuse_exact_npz(tmp_path / "fortran.npz", label="test snapshot", arrays=fortran)
    assert (tmp_path / "fortran.npz").read_bytes() == original


def test_spring_constants_by_symbol() -> None:
    atoms = Atoms("NaClNa", positions=np.zeros((3, 3)))
    springs = _spring_constants_by_symbol(atoms, np.asarray([2.5, 7.0, 2.5]))
    assert springs == {"Cl": 7.0, "Na": 2.5}


def test_einstein_equilibration_restart_matches_uninterrupted_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The H atom starts beyond the cell boundary, with the center of mass on that of the sites.
    reference = np.asarray([[0.98, 0.0, 0.0], [0.5, 0.0, 0.0]])
    atoms = Atoms(["H", "Xe"], scaled_positions=reference, cell=[4.0, 5.0, 5.0], pbc=True)
    masses = atoms.get_masses()
    atoms.positions[:, 0] += [0.2, -0.2 * masses[0] / masses[1]]
    assert atoms.positions[0, 0] > 4.0
    rng = np.random.default_rng(17)
    _initialize_velocities(atoms, 300.0, rng)
    forward = tmp_path / "forward-terminal.npz"
    atomic_write_npz(
        forward,
        **_atoms_arrays(atoms),
        **_rng_arrays(rng),
        input_fingerprint=np.asarray("f" * 64),
        reference_scaled_positions=reference,
        spring_constants_eV_A2=np.full(2, 4.0),
    )
    config = {
        "temperature_K": 300.0,
        "timestep_fs": 0.1,
        "frenkel_ladd": {"equilibration_steps": 4, "thermostat_damping_fs": 100.0},
        "checkpoint_interval_steps": 2,
        "guard_interval_steps": 2,
        "systems": {"solid": {"atom_count": 2}},
        "guards": {
            "minimum_volume_per_atom_A3": 1.0,
            "maximum_volume_per_atom_A3": 100.0,
            "maximum_cell_condition_number": 100.0,
            "maximum_force_eV_A": 1.0e4,
        },
    }

    def run(directory: Path) -> dict:
        return _equilibrate_einstein_endpoint(
            directory,
            config,
            {"system": "solid", "replica": 0, "endpoint": "model"},
            forward_result={"snapshot": str(forward), "snapshot_sha256": sha256_file(forward)},
            nearest=2.0,
        )

    uninterrupted = run(tmp_path / "uninterrupted")
    save = ase_frenkel_ladd._GuardedTrajectory.save

    def save_then_stop(trajectory) -> None:
        save(trajectory)
        if trajectory.done == 2:
            raise RuntimeError("simulated preemption")

    with monkeypatch.context() as patch:
        patch.setattr(ase_frenkel_ladd._GuardedTrajectory, "save", save_then_stop)
        with pytest.raises(RuntimeError, match="simulated preemption"):
            run(tmp_path / "restarted")
    restarted = run(tmp_path / "restarted")

    assert restarted["snapshot_sha256"] == uninterrupted["snapshot_sha256"]
    assert restarted["site_identity"] == uninterrupted["site_identity"]
    assert restarted["completed_steps"] == 4
    assert restarted["site_identity"]["checks"] == 5
    final = _npz_dict(Path(restarted["snapshot"]))
    displacements = final["positions_A"] - reference @ final["cell_A"]
    np.testing.assert_allclose(masses @ displacements, 0.0, rtol=0.0, atol=1.0e-12)
    np.testing.assert_allclose(final["momenta"].sum(axis=0), 0.0, rtol=0.0, atol=1.0e-12)
