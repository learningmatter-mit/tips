from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.io import read, write

from tips.labels.md import fl_lammps_run, fl_records, fl_switching, fl_workflow, spring_groups
from tips.labels.md.fl_config import FrenkelLaddError, npt_barostat_spec
from tips.labels.md.fl_lammps_input import _spring_type_layout, _write_lammps_data
from tips.labels.md.fl_stage_output import (
    _analyze_calibration_dump,
    _analyze_npt_site_moments,
    _parse_cell_samples,
    _read_custom_dump_frames,
    _site_identity_lost,
    _site_nearest_distances,
    _switching_stage_result,
)
from tips.labels.md.fl_thermodynamics import (
    center_of_mass_correction,
    einstein_free_energy,
    spring_constants_from_msd,
    switching_free_energy,
)
from tips.labels.md.frenkel_ladd import (
    FLScientificRejection,
    FrenkelLaddConfig,
    FrenkelLaddSchedule,
    NPTConfig,
    NPTScientificRejection,
    SpringCalibrationConfig,
    analyze_frenkel_ladd,
    render_npt_input,
    render_spring_calibration_input,
    render_switching_input,
    run_frenkel_ladd,
)

KB_EV_PER_K = 8.617333262145e-5
HBAR_EV_S = 6.582119569e-16
EV_J = 1.602176634e-19
ANGSTROM_M = 1.0e-10
AMU_KG = 1.66053906660e-27

INPUT = {"data_path": "crystal.data", "elements": ("O", "Si"), "seed": 7183}
SPRINGS = {"Si": 8.2, "O": 11.4}
ORBITS = ("O@orbit-0001", "O@orbit-0002")


def _config(**updates: object) -> FrenkelLaddConfig:
    values: dict[str, object] = {
        "structure": Path("crystal.data"),
        "output_directory": Path("/tmp/microuma-tests/fl-test"),
        "temperature_K": 1000.0,
        "timestep_fs": 1.0,
        "equilibration_steps": 10,
        "switching_steps": 100,
        "model": "model.weights-v2.bin",
        "replicas": 3,
        "schedule": FrenkelLaddSchedule(kind="polynomial"),
        "cell_mode": "fixed",
        "spring_constants_eV_A2": SPRINGS,
        "primitive_cell_volume_A3": 37.6,
    }
    values.update(updates)
    return FrenkelLaddConfig(**values)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _stage(path: Path) -> Path:
    path.mkdir()
    (path / "stage.json").write_text("{}", encoding="utf-8")
    return path


def _write_dump(path: Path, columns: str, frames: list, types: list[int], length: float = 10.0) -> None:
    """LAMMPS dump of a cubic cell with one row of values per atom and frame."""

    text = ""
    for step, frame in enumerate(frames):
        text += f"ITEM: TIMESTEP\n{step}\nITEM: NUMBER OF ATOMS\n{len(frame)}\nITEM: BOX BOUNDS pp pp pp\n"
        text += f"0 {length}\n" * 3 + f"ITEM: ATOMS id type {columns}\n"
        for atom, (kind, values) in enumerate(zip(types, frame, strict=True), 1):
            text += " ".join(map(str, (atom, kind, *values))) + "\n"
    path.write_text(text, encoding="utf-8")


@pytest.mark.parametrize(
    ("row", "tilt"),
    [
        # Round-off of a hexagonal cell, whose tilt is exactly half the box.
        ("0 30.0 25.9807621135 27.0 -15.0000015 0.0 0.0 0.0", -15.0),
        # An averaged tilt beyond half the box is kept.
        ("1 10.0 10.0 10.0 6.0 0.0 0.0 0.0", 6.0),
    ],
)
def test_npt_cell_tilt(tmp_path: Path, row: str, tilt: float) -> None:
    samples = tmp_path / "cell_samples.dat"
    samples.write_text(f"# step lx ly lz xy xz yz pressure_bar\n{row}\n", encoding="utf-8")

    cell, pressure, count = _parse_cell_samples(samples)

    lengths = [float(value) for value in row.split()[1:4]]
    expected = np.diag(lengths)
    expected[1, 0] = tilt
    np.testing.assert_allclose(cell, expected, rtol=0.0, atol=1.0e-9)
    assert (pressure, count) == (0.0, 1)


def test_npt_site_moments_remove_affine_motion_and_center_of_mass(tmp_path: Path) -> None:
    ideal = [[0.0] * 3, [0.5] * 3]
    atoms = Atoms("Si2", scaled_positions=ideal, cell=[5.0] * 3, pbc=True)
    _write_dump(tmp_path / "initial.dump", "xsu ysu zsu", [ideal], [1, 1])
    # Moments x, y, z, xx, yy, zz, xy, xz, yz in scaled coordinates relative to the center of mass. The
    # variance is 1e-4 in x for atom 1 and 4e-4 in y for atom 2, and the means moved apart in y.
    moments = [
        [-0.25, -0.27, -0.25, 0.0626, 0.0729, 0.0625, 0.0675, 0.0625, 0.0675],
        [0.25, 0.27, 0.25, 0.0625, 0.0733, 0.0625, 0.0675, 0.0625, 0.0675],
    ]
    _write_dump(tmp_path / "moments.dump", _names("f_fl_site_average", 9), [moments], [1, 1])
    cell = np.asarray([[4.0, 0.0, 0.0], [1.0, 5.0, 0.0], [0.5, 0.2, 6.0]])

    def analyze(*blocks: tuple[float, float]) -> dict:
        path = tmp_path / "blocks.dump"
        frames = [[[first] * 3, [second] * 3] for first, second in blocks]
        _write_dump(path, _names("f_fl_site_blocks", 3), frames, [1, 1])
        return _analyze_npt_site_moments(tmp_path / "moments.dump", tmp_path / "initial.dump", atoms, cell, path)

    on_sites = analyze((-0.25, 0.25), (-0.24, 0.26))
    swapped = analyze((-0.25, 0.25), (0.25, -0.25))

    assert (on_sites["site_identity_block_count"], on_sites["site_identity_lost_atom_count"]) == (2, 0)
    assert swapped["site_identity_lost_atom_count"] == 2
    assert on_sites["center_of_mass_shift_A"] == pytest.approx([0.0, 0.0, 0.0])
    # Both the mean shift and the largest rms displacement are 0.02 along the second cell vector.
    expected = np.linalg.norm([0.02, 0.1, 0.0])
    assert on_sites["maximum_mean_nonaffine_displacement_A"] == pytest.approx(expected)
    assert on_sites["maximum_atom_rms_nonaffine_displacement_A"] == pytest.approx(expected)
    assert on_sites["mean_atom_msd_nonaffine_A2"] == pytest.approx(0.006)


def test_switching_estimate_separates_reversible_work_and_dissipation() -> None:
    estimate = switching_free_energy(2.2, -1.8)

    assert estimate.delta_free_energy_eV == pytest.approx(2.0)
    assert estimate.dissipation_eV == pytest.approx(0.2)


def test_lammps_performance_combines_run_blocks() -> None:
    performance = fl_lammps_run.parse_lammps_performance(
        "Loop time of 0 on 1 procs for 0 steps with 4 atoms\n"
        "Loop time of 2.0 on 1 proc for 10 steps with 4 atoms\n"
        "Loop time of 3.0e+00 on 1 procs for 30 steps with 4 atoms",
        timestep_fs=2.0,
    )

    assert (performance["loop_count"], performance["steps"]) == (2, 40)
    assert performance["loop_seconds"] == pytest.approx(5.0)
    assert performance["steps_per_second"] == pytest.approx(8.0)
    assert performance["atom_steps_per_second"] == pytest.approx(32.0)
    assert performance["simulated_ns_per_day"] == pytest.approx(1.3824)


@pytest.fixture
def run_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Run a stage with a fake LAMMPS process that writes files and returns an exit code."""

    stage = _stage(tmp_path / "01-npt")
    input_path = stage / "in.lammps"
    input_path.write_text("run 10\n", encoding="utf-8")
    runtime = {name: {"path": str(tmp_path / name)} for name in ("lammps", "model", "core", "plugin")}

    def run(files: dict[str, str], returncode: int = 0, screen: str = ""):
        calls = []

        def fake_run(command: list[str], **kwargs: object) -> object:
            calls.append((command, kwargs["env"]))
            kwargs["stdout"].write(screen)  # type: ignore[attr-defined]
            for name, text in files.items():
                (stage / name).write_text(text, encoding="utf-8")
            return type("Completed", (), {"returncode": returncode})()

        monkeypatch.setattr(fl_lammps_run.subprocess, "run", fake_run)
        performance = fl_lammps_run._run_lammps(runtime, _config(), input_path, stage)
        return performance, *calls[0]

    return stage, run


def test_lammps_run_drops_launcher_variables_and_stale_output(run_stage, monkeypatch: pytest.MonkeyPatch) -> None:
    stage, run = run_stage
    (stage / "screen.log").write_text("stale output from a failed attempt\n", encoding="utf-8")
    launcher = ("SLURM_PROCID", "PMIX_RANK", "OMPI_COMM_WORLD_RANK")
    for name in launcher:
        monkeypatch.setenv(name, "3")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    performance, command, environment = run({"log.lammps": "Loop time of 1.0 on 1 proc for 10 steps with 4 atoms\n"})

    assert command[command.index("gpu/aware") + 1] == "off"
    assert not set(launcher) & set(environment)
    assert environment["CUDA_VISIBLE_DEVICES"] == "0"
    assert performance["steps_per_second"] == pytest.approx(10.0)
    assert "stale output" not in (stage / "screen.log").read_text(encoding="utf-8")
    assert _read_json(stage / "stage.json")["attempt"] == 1


def test_lammps_run_turns_a_volume_runaway_into_a_rejection(run_stage) -> None:
    stage, run = run_stage

    with pytest.raises(NPTScientificRejection, match="twice its initial value") as caught:
        run({"npt-rejection.txt": "volume-runaway 125 300 2.4\n"})

    assert caught.value.reason == "volume-runaway"
    assert caught.value.diagnostics["equilibrated_to_initial_volume_ratio"] == 2.4
    record = _read_json(stage / "stage.json")
    assert (record["status"], record["rejection"]["reason"]) == ("rejected", "volume-runaway")


@pytest.mark.parametrize(
    ("message", "reason"),
    [
        (
            "ERROR: Fix npt/nph has tilted box too far in one step (src/KOKKOS/fix_nh_kokkos.cpp:467)",
            "npt-cell-shear",
        ),
        ("ERROR: Lost atoms: original 64 current 63 (src/thermo.cpp:494)", None),
    ],
)
def test_lammps_run_rejects_only_the_tilt_limit_exit(run_stage, message: str, reason: str | None) -> None:
    stage, run = run_stage

    with pytest.raises(FrenkelLaddError) as caught:
        run({}, returncode=1, screen=f"Step Temp\n{message}\n")

    record = _read_json(stage / "stage.json")
    assert record["returncode"] == 1
    assert isinstance(caught.value, NPTScientificRejection) is (reason is not None)
    if reason:
        assert caught.value.diagnostics["lammps_error"] == message
        assert (record["status"], record["rejection"]["reason"]) == ("rejected", reason)
    else:
        assert record["status"] == "failed"


def _einstein_reference(temperature_K: float, springs: np.ndarray, masses: np.ndarray) -> float:
    kbt = KB_EV_PER_K * temperature_K
    omega_s = np.sqrt(springs * EV_J / ANGSTROM_M**2 / (masses * AMU_KG))
    return float(3.0 * kbt * np.log(HBAR_EV_S * omega_s / kbt).sum())


def _com_reference(temperature_K: float, volume_A3: float, springs: np.ndarray, masses: np.ndarray) -> float:
    kbt = KB_EV_PER_K * temperature_K
    variance = kbt * np.sum((masses / masses.sum()) ** 2 / springs)
    return float(-kbt * np.log(volume_A3 * (2.0 * np.pi * variance) ** -1.5))


def test_einstein_reference_matches_classical_oscillator_formula() -> None:
    springs = np.array([8.2, 11.4, 11.4])
    masses = np.array([28.085, 15.999, 15.999])

    actual = einstein_free_energy(1000.0, springs, masses)

    assert actual == pytest.approx(_einstein_reference(1000.0, springs, masses), rel=3.0e-7, abs=1.0e-10)


def test_springs_follow_from_three_dimensional_msd() -> None:
    springs = spring_constants_from_msd(800.0, {"Si": 0.12, "O": 0.08})

    kbt = KB_EV_PER_K * 800.0
    assert springs == pytest.approx({"Si": 3.0 * kbt / 0.12, "O": 3.0 * kbt / 0.08})


def test_com_correction_reduces_to_the_monatomic_formula() -> None:
    kbt = KB_EV_PER_K * 700.0
    expected = -kbt * np.log(23.5 * (8 * 7.25 / (2.0 * np.pi * kbt)) ** 1.5)

    actual = center_of_mass_correction(700.0, 23.5, np.full(8, 7.25), np.full(8, 55.845))

    assert actual == pytest.approx(expected, rel=3.0e-10)


def test_com_correction_weights_springs_by_mass() -> None:
    springs = np.array([4.0, 9.0, 9.0])
    masses = np.array([24.305, 15.999, 15.999])

    actual = center_of_mass_correction(1200.0, 41.0, springs, masses)
    permuted = center_of_mass_correction(1200.0, 41.0, springs[[2, 0, 1]], masses[[2, 0, 1]])

    assert actual == pytest.approx(_com_reference(1200.0, 41.0, springs, masses), rel=3.0e-10)
    assert permuted == pytest.approx(actual)


def test_orbit_types_keep_sites_and_isotopes_of_one_element_separate(tmp_path: Path) -> None:
    atoms = Atoms(
        "OOSi",
        scaled_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25], [0.5, 0.5, 0.5]],
        cell=[5.0, 5.0, 5.0],
        pbc=True,
    )
    atoms.set_masses([15.9949146193, 17.9991596121, 28.085])
    atoms.set_array("fl_spring_group", np.asarray([1, 2, 3], dtype=np.int64))

    type_elements, labels, atom_types = _spring_type_layout(atoms)
    atoms.set_array("type", atom_types)
    data = tmp_path / "structure.data"
    _write_lammps_data(data, atoms, type_elements, force_skew=False)
    switching = render_switching_input(
        _config(),
        data_path=data,
        elements=type_elements,
        spring_type_labels=labels,
        spring_constants_eV_A2=dict(zip(labels, (4.0, 7.0, 9.0), strict=True)),
        seed=7183,
    )

    assert type_elements == ("O", "O", "Si")
    assert labels == (*ORBITS, "Si@orbit-0003")
    assert atom_types.tolist() == [1, 2, 3]
    lines = data.read_text(encoding="utf-8").splitlines()
    assert "3 atom types" in lines
    start = lines.index("Masses") + 2
    masses = [float(line.split()[1]) for line in lines[start : start + 3]]
    assert masses == pytest.approx(atoms.get_masses(), rel=0.0, abs=1.0e-12)
    assert "pair_coeff * * O O Si" in switching
    assert "spring 4 7 9 schedule" in next(line for line in switching.splitlines() if "frenkel-ladd/kk" in line)


@pytest.fixture
def fl_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Configuration of a run whose runtime files are fake. Dry runs lack all but the model."""

    model = tmp_path / "model.weights"
    model.touch()

    def artifact(name: str) -> dict[str, object]:
        return {"path": str(tmp_path / name), "sha256": name, "size_bytes": 0, "mtime_ns": 0}

    runtime = {name: artifact(name) for name in ("model", "core", "plugin", "lammps")}

    def resolve(config: FrenkelLaddConfig, *, require_execution: bool) -> dict[str, object]:
        return runtime if require_execution else {**dict.fromkeys(runtime), "model": artifact("model")}

    monkeypatch.setattr(fl_workflow, "_resolve_runtime", resolve)

    def configure(atoms: Atoms, **settings: object) -> FrenkelLaddConfig:
        structure = tmp_path / "structure.extxyz"
        write(structure, atoms)
        values: dict[str, object] = {
            "structure": structure,
            "output_directory": tmp_path / "run",
            "temperature_K": 300.0,
            "timestep_fs": 1.0,
            "equilibration_steps": 0,
            "switching_steps": 1,
            "model": model,
            "replicas": 1,
        }
        return FrenkelLaddConfig(**{**values, **settings})

    return runtime, configure


def test_orbit_groups_precede_the_repeat_and_set_the_primitive_volume(fl_run) -> None:
    primitive = Atoms(
        "Si3",
        scaled_positions=[[0.03, 0.11, 0.19], [0.29, 0.37, 0.43], [0.61, 0.73, 0.89]],
        cell=[[4.1, 0.0, 0.0], [0.7, 5.2, 0.0], [0.3, 0.9, 6.4]],
        pbc=True,
    )
    _, configure = fl_run
    config = configure(primitive.repeat((2, 1, 1)), repeat=(1, 2, 1), spring_constants_eV_A2={"Si": 2.0})

    assert run_frenkel_ladd(config, dry_run=True)["status"] == "dry-run"

    grouping = _read_json(config.output_directory / "provenance.json")["spring_grouping"]
    assert grouping["origin"] == "generated"
    assert grouping["base_cell_atom_count"] == 6
    assert grouping["primitive_atom_count"] == 3
    assert grouping["translation_multiplicity"] == 2
    assert grouping["base_cell_atom_spring_group_ids"] == [1, 2, 3, 1, 2, 3]
    assert grouping["primitive_cell_volume_source"] == "input-cell-volume-divided-by-translation-multiplicity"
    assert grouping["primitive_cell_volume_A3"] == pytest.approx(primitive.get_volume())
    analysis = _read_json(config.output_directory / "analysis-inputs.json")
    labels = ["Si@orbit-0001", "Si@orbit-0002", "Si@orbit-0003"]
    assert analysis["spring_type_labels"] == labels
    assert analysis["atom_types"] == [1, 2, 3, 1, 2, 3] * 2
    assert analysis["spring_constants_eV_A2"] == dict.fromkeys(labels, 2.0)
    stage = _read_json(config.output_directory / "03-switching" / "replica-001" / "stage.json")
    assert stage["inputs"]["spring_grouping"] == grouping


def test_near_symmetry_selects_the_tight_tolerance() -> None:
    # The second atom is 3e-4 A off the body center: cubic at 1e-3 A, lower symmetry at 1e-4 A.
    atoms = Atoms("Ar2", positions=[[0.0, 0.0, 0.0], [2.5003, 2.5, 2.5]], cell=[5.0] * 3, pbc=True)

    _, symmetry = spring_groups.symmetry_spring_groups(atoms)

    selection = symmetry["symmetry_selection"]
    assert selection["space_group_numbers"][1:] == [229, 229]
    assert selection["space_group_numbers"][0] == symmetry["space_group_number"] < 229
    assert selection["selected_tolerance_A"] == 1.0e-4


def test_supplied_groups_are_kept_when_symmetry_gives_the_volume() -> None:
    atoms = Atoms("Ar2", scaled_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], cell=[5.0] * 3, pbc=True)
    atoms.new_array("fl_spring_group", np.asarray([4, 9]))

    grouping = spring_groups.resolve_spring_groups(atoms, infer_translation_multiplicity=True)

    np.testing.assert_array_equal(atoms.arrays["fl_spring_group"], [4, 9])
    assert grouping["origin"] == "provided"
    assert grouping["base_cell_atom_spring_group_ids"] == [4, 9]
    assert (grouping["primitive_atom_count"], grouping["translation_multiplicity"]) == (1, 2)


def test_calibration_stage_records_supplied_groups(fl_run) -> None:
    atoms = Atoms("Ar", positions=[[0.0, 0.0, 0.0]], cell=[5.0] * 3, pbc=True)
    atoms.new_array("fl_spring_group", np.asarray([7]))
    _, configure = fl_run
    config = configure(atoms, primitive_cell_volume_A3=125.0)

    assert run_frenkel_ladd(config, dry_run=True)["status"] == "dry-run"

    stage = _read_json(config.output_directory / "02-spring-calibration" / "stage.json")
    grouping = stage["inputs"]["spring_grouping"]
    assert grouping["origin"] == "provided"
    assert grouping["base_cell_atom_spring_group_ids"] == [7]
    assert grouping["primitive_cell_volume_source"] == "configuration"


def test_a_run_completes_the_provenance_of_a_dry_run(fl_run, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime, configure = fl_run
    config = configure(Atoms("Ar", cell=[5.0] * 3, pbc=True), spring_constants_eV_A2={"Ar": 1.0})
    # The same model through another mount: only path and mtime differ.
    runtime["model"] = {**runtime["model"], "path": str(tmp_path / "mount" / "model"), "mtime_ns": 123}

    assert run_frenkel_ladd(config, dry_run=True)["status"] == "dry-run"

    class Stop(RuntimeError):
        pass

    def stop(*args: object, **kwargs: object) -> None:
        raise Stop

    monkeypatch.setattr(fl_switching, "_run_lammps", stop)
    with pytest.raises(Stop):
        run_frenkel_ladd(config)

    assert _read_json(config.output_directory / "provenance.json")["runtime"] == runtime


class FakeLammps:
    """LAMMPS stand-in for two Ar atoms in a cubic cell that vibrate with a variance of 0.01 A2 per axis."""

    length = 5.05

    def __init__(self) -> None:
        self.stages: list[str] = []

    def run(self, command: list[str], *, cwd: Path, stdout, **kwargs: object) -> object:
        self.stages.append(cwd.name)
        types = [1, 2]
        ideal = np.array([[0.0] * 3, [0.5] * 3])
        sites = ideal * self.length
        if cwd.name == "01-npt":
            _write_dump(cwd / "initial.dump", "xsu ysu zsu", [ideal], types)
            centered = ideal - 0.25
            columns = _names("f_fl_site_average", 9)
            moments = [[*q, *(q**2 + 1.0e-4), *[0.0625] * 3] for q in centered]
            _write_dump(cwd / "site_moments.dump", columns, [moments], types)
            _write_dump(cwd / "site_blocks.dump", _names("f_fl_site_blocks", 3), [centered] * 2, types)
            (cwd / "final.dump").write_text("last frame", encoding="utf-8")
            cells = [f"{step} {self.length} {self.length} {self.length} 0 0 0 20000\n" for step in range(5)]
            (cwd / "cell_samples.dat").write_text("".join(cells), encoding="utf-8")
        else:
            _write_dump(cwd / "initial.dump", "xu yu zu", [sites], types)
            if cwd.name == "02-spring-calibration":
                moments = [[*x, *(x**2 + 0.01)] for x in sites]
                _write_dump(cwd / "moments.dump", _names("f_fl_average", 6), [moments], types)
                _write_dump(cwd / "blocks.dump", _names("f_fl_blocks", 3), [sites] * 3, types)
            else:
                _write_dump(cwd / "final.dump", "xu yu zu", [sites], types)
                stdout.write(SWITCHING_RESULT)
        text = Path(command[command.index("-in") + 1]).read_text(encoding="utf-8")
        runs = [line.split()[1] for line in text.splitlines() if line.startswith("run ")]
        log = "".join(f"Loop time of 1.0 on 1 procs for {steps} steps with 2 atoms\n" for steps in runs)
        (cwd / "log.lammps").write_text(log, encoding="utf-8")
        return type("Completed", (), {"returncode": 0})()


SWITCHING_RESULT = (
    "MICROUMA_FL_RESULT lambda=0 delta_lambda=-0.1 einstein_energy_eV=0 "
    "physical_energy_eV=0 forward_work_eV=2 backward_work_eV=-2 "
    "native_delta_free_energy_eV=2 native_dissipation_eV=0\n"
)


def _names(fix: str, count: int) -> str:
    return " ".join(f"{fix}[{index}]" for index in range(1, count + 1))


def test_run_goes_from_npt_to_the_gibbs_energy_and_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = {name: tmp_path / name for name in ("model", "core.so", "plugin.so", "lmp")}
    for path in files.values():
        path.touch(mode=0o755)
    atoms = Atoms("Ar2", scaled_positions=[[0.0] * 3, [0.5] * 3], cell=[5.0] * 3, pbc=True)
    atoms.new_array("fl_spring_group", np.asarray([1, 2]))
    write(tmp_path / "structure.extxyz", atoms)
    config = FrenkelLaddConfig(
        structure=tmp_path / "structure.extxyz",
        output_directory=tmp_path / "run",
        temperature_K=300.0,
        timestep_fs=1.0,
        equilibration_steps=5,
        switching_steps=30,
        model=files["model"],
        core_library=files["core.so"],
        plugin_library=files["plugin.so"],
        lammps_executable=files["lmp"],
        replicas=2,
        cell_mode="npt",
        npt=NPTConfig(mode="cubic", target_pressure_GPa=2.0, sampling_steps=100, sample_stride=10),
        calibration={"sampling_steps": 100, "sample_stride": 10},
        primitive_cell_volume_A3=62.5,
        report_gibbs=True,
    )
    lammps = FakeLammps()
    monkeypatch.setattr(fl_lammps_run.subprocess, "run", lammps.run)

    npt = run_frenkel_ladd(config, stop_after="npt")

    assert (npt["status"], npt["completed_stage"], lammps.stages) == ("stage-complete", "npt", ["01-npt"])
    np.testing.assert_allclose(npt["npt"]["averaged_cell_A"], np.eye(3) * 5.05)
    assert npt["npt"]["mean_pressure_GPa"] == pytest.approx(2.0)
    reference = read(config.output_directory / "01-npt" / "fl-reference.extxyz")
    assert reference.arrays["fl_spring_group"].tolist() == [1, 2]

    result = run_frenkel_ladd(config)
    assert run_frenkel_ladd(config)["free_energy"] == result["free_energy"]

    assert lammps.stages == ["01-npt", "02-spring-calibration", "replica-001", "replica-002"]
    springs = np.full(2, 3.0 * KB_EV_PER_K * 300.0 / 0.03)
    volume = 5.05**3
    helmholtz = _einstein_reference(300.0, springs, atoms.get_masses()) - 2.0
    helmholtz += _com_reference(300.0, volume / 2.0, springs, atoms.get_masses())
    gibbs = helmholtz + 2.0 * volume / 160.21766208
    assert result["free_energy"]["canonical_gibbs_eV_per_atom"]["mean"] == pytest.approx(gibbs / 2.0, rel=1.0e-7)


def _calibration_case(directory: Path, mean_x: float = 5.0, hop: tuple[float, ...] = (5, 5, 5)) -> tuple[Path, Atoms]:
    """Moments of two O atoms. The second averages ``mean_x`` and visits ``hop`` in one block."""

    atoms = Atoms("O2", positions=[[0.0, 0.0, 0.0], [5.0, 5.0, 5.0]], cell=[10] * 3, pbc=True)
    sites = [(0, 0, 0), (5, 5, 5)]
    types = [1, 2]
    _write_dump(directory / "initial.dump", "xu yu zu", [sites], types)
    moments = directory / "moments.dump"
    second = (mean_x, 5, 5, mean_x**2 + 0.04, 25.04, 25.04)
    _write_dump(moments, _names("f_fl_average", 6), [[(0, 0, 0, 0.01, 0.01, 0.01), second]], types)
    blocks = [sites, [(0, 0, 0), hop], sites]
    _write_dump(directory / "blocks.dump", _names("f_fl_blocks", 3), blocks, types)
    return moments, atoms


def test_calibration_averages_msd_by_orbit(tmp_path: Path) -> None:
    result = _analyze_calibration_dump(*_calibration_case(tmp_path), ORBITS, _config())

    assert result["msd_by_spring_type_A2"] == pytest.approx({ORBITS[0]: 0.03, ORBITS[1]: 0.12})
    springs = result["spring_constants_eV_A2"]
    assert springs[ORBITS[0]] == pytest.approx(4.0 * springs[ORBITS[1]])


@pytest.mark.parametrize(
    ("mean_x", "hop", "lost", "shifted"),
    [
        # One block visits the image of the other site, and the mean stays on the site.
        (5.0, (9.5, 9.5, 9.5), 1, 0),
        # Every block stays nearest its own site, but the mean moved 0.4 A.
        (5.4, (5.4, 5.0, 5.0), 0, 1),
    ],
)
def test_calibration_rejects_atoms_that_left_their_site(
    tmp_path: Path, mean_x: float, hop: tuple[float, ...], lost: int, shifted: int
) -> None:
    with pytest.raises(FLScientificRejection) as raised:
        _analyze_calibration_dump(*_calibration_case(tmp_path, mean_x, hop), ORBITS, _config())

    assert raised.value.reason == "calibration-site-instability"
    assert raised.value.diagnostics["site_identity_lost_atom_count"] == lost
    assert raised.value.diagnostics["shifted_atom_count"] == shifted
    assert raised.value.diagnostics["site_identity_block_count"] == 3


def test_calibration_tolerates_a_few_shifted_atoms_on_their_sites(tmp_path: Path) -> None:
    def analyze(hop: tuple[float, ...], distance_A: float) -> dict:
        tolerance = {"tolerated_shifted_atoms": 1, "tolerated_mean_site_displacement_A": distance_A}
        # The mean of the second atom moved 0.4 A, beyond the 0.3 A limit.
        return _analyze_calibration_dump(*_calibration_case(tmp_path, 5.4, hop), ORBITS, _config(calibration=tolerance))

    diagnostics = analyze((5.4, 5.0, 5.0), 0.45)["diagnostics"]
    assert (diagnostics["shifted_atom_count"], diagnostics["tolerated_shifted_atoms"]) == (1, 1)
    assert diagnostics["stable_site_identity"] is False
    with pytest.raises(FLScientificRejection):
        analyze((5.4, 5.0, 5.0), 0.35)
    # A lost site is never tolerated.
    with pytest.raises(FLScientificRejection):
        analyze((9.5, 9.5, 9.5), 0.45)


def test_analysis_expands_orbit_springs_per_atom(tmp_path: Path) -> None:
    springs_by_type = {ORBITS[0]: 4.0, ORBITS[1]: 9.0}
    masses_by_type = np.asarray([15.9949146193, 17.9991596121])
    atom_types = np.asarray([1, 2, 1, 2])
    inputs = {
        "format": "microuma-frenkel-ladd-run-v1",
        "temperature_K": 900.0,
        "cell_mode": "fixed",
        "target_pressure_GPa": 0.0,
        "report_gibbs": False,
        "primitive_cell_volume_A3": 37.5,
        "supercell_volume_A3": 75.0,
        "prepared_cell_A": np.diag([5.0, 5.0, 3.0]).tolist(),
        "repeat": [1, 1, 1],
        "atom_count": len(atom_types),
        "elements": ["O"],
        "type_elements": ["O", "O"],
        "spring_type_labels": list(ORBITS),
        "spring_grouping": {"origin": "provided", "base_cell_atom_spring_group_ids": [1, 2, 1, 2]},
        "masses_by_type_amu": masses_by_type.tolist(),
        "atom_types": atom_types.tolist(),
        "spring_constants_eV_A2": springs_by_type,
        "npt": None,
        "calibration": None,
    }
    files = {
        "analysis-inputs.json": inputs,
        "config.snapshot.json": {"replicas": 2, "replicas_per_gpu": 1, "max_com_drift_A": 1.0e-6},
        "provenance.json": {},
    }
    for replica, (work, seconds) in enumerate(((1.0, 12.0), (3.0, 14.0)), start=1):
        stage = f"03-switching/replica-{replica:03d}"
        files[f"{stage}/stage.json"] = {"status": "complete", "inputs": {"seed": replica}}
        files[f"{stage}/result.json"] = {
            "forward_work_eV": work,
            "backward_work_eV": -work,
            "center_of_mass_drift_A": 0.0,
            "maximum_site_displacement_A": 0.0,
            "migrated_atom_count": 0,
            "performance": {
                "process_wall_seconds": seconds,
                "loop_seconds": 10.0,
                "steps_per_second": 100.0,
                "atom_steps_per_second": 400.0,
                "simulated_ns_per_day": 8.64,
            },
        }
    for name, value in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(json.dumps(value), encoding="utf-8")

    result = analyze_frenkel_ladd(tmp_path)

    springs = np.asarray([4.0, 9.0, 4.0, 9.0])
    masses = masses_by_type[atom_types - 1]
    einstein = _einstein_reference(900.0, springs, masses)
    com = _com_reference(900.0, 37.5, springs, masses)
    for name in ("spring_type_labels", "spring_grouping", "type_elements"):
        assert result[name] == inputs[name]
    free_energy = result["free_energy"]
    assert free_energy["einstein_reference_eV"] == pytest.approx(einstein)
    assert free_energy["center_of_mass_correction_eV"] == pytest.approx(com)
    assert free_energy["canonical_helmholtz_eV"]["mean"] == pytest.approx(einstein - 2.0 + com)
    assert free_energy["canonical_helmholtz_eV_per_atom"]["mean"] == pytest.approx((einstein - 2.0 + com) / 4)
    # The works 1 and 3 eV have a standard error of 1 eV.
    assert free_energy["canonical_helmholtz_eV"]["standard_error"] == pytest.approx(1.0)
    assert result["performance"]["total_process_wall_seconds"] == pytest.approx(26.0)


def test_config_mapping_resolves_paths_and_rejects_unknown_keys() -> None:
    values = {
        "structure": "crystal.data",
        "output_directory": "/tmp/microuma-tests/fl-test",
        "temperature_K": 1000.0,
        "timestep_fs": 1.0,
        "equilibration_steps": 10,
        "switching_steps": 100,
        "schedule": "linear",
    }

    config = FrenkelLaddConfig.from_mapping(values, base_directory="/tmp")

    assert config.schedule.kind == "linear"
    assert config.structure == Path("/tmp/crystal.data")
    with pytest.raises(ValueError, match="unknown configuration keys"):
        FrenkelLaddConfig.from_mapping({**values, "temprature_K": 1000.0})


def test_unused_options_stay_out_of_the_serialized_config() -> None:
    # Stage digests cover the serialized configuration, so these options must not change old digests.
    default = _config().to_dict()
    assert "langevin_gjf" not in default
    assert "tolerated_shifted_atoms" not in default["calibration"]

    tolerance = SpringCalibrationConfig(tolerated_shifted_atoms=2, tolerated_mean_site_displacement_A=0.35)
    config = _config(langevin_gjf=True, calibration=tolerance, npt=NPTConfig(mode="hexagonal"), replicas_per_gpu=2)
    values = config.to_dict()
    assert FrenkelLaddConfig.from_mapping(values, base_directory="/").to_dict() == {
        **values,
        "model": f"/{config.model}",
    }


def test_artifact_hash_follows_a_rewritten_file(tmp_path: Path) -> None:
    artifact = tmp_path / "model.weights"
    artifact.write_bytes(b"weights-v1")
    first = fl_records._artifact_record(artifact)
    artifact.write_bytes(b"weights-v2")
    os.utime(artifact, ns=(0, first["mtime_ns"] + 1))

    second = fl_records._artifact_record(artifact)

    assert first["size_bytes"] == second["size_bytes"]
    assert first["sha256"] != second["sha256"]


def test_records_without_replicas_per_gpu_still_match(tmp_path: Path) -> None:
    snapshot = _config().to_dict()
    old = {key: value for key, value in snapshot.items() if key != "replicas_per_gpu"}
    path = tmp_path / "config.snapshot.json"
    path.write_text(json.dumps(old), encoding="utf-8")

    fl_records._run_snapshot_matches(path, snapshot)

    assert _read_json(path)["replicas_per_gpu"] == 1

    stage = _stage(tmp_path / "stage")
    inputs = {"config": old, "seed": 12}
    record = {
        "format": "microuma-frenkel-ladd-stage-v1",
        "name": "replica-001",
        "input_digest": fl_records._json_digest(inputs),
        "inputs": inputs,
        "status": "prepared",
    }
    (stage / "stage.json").write_text(json.dumps(record), encoding="utf-8")

    prepared = fl_records._prepare_stage(stage, "replica-001", {"config": snapshot, "seed": 12})

    assert prepared["inputs"]["config"]["replicas_per_gpu"] == 1


def _positions(text: str, fragments: tuple[str, ...]) -> list[int]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return [next(index for index, line in enumerate(lines) if fragment in line) for fragment in fragments]


def test_switching_input_orders_fixes_and_maps_springs_by_type() -> None:
    text = render_switching_input(_config(), spring_constants_eV_A2=SPRINGS, **INPUT)

    fixes = ("nve/kk", "recenter/kk", "microuma/frenkel-ladd/kk", "langevin/kk", "momentum/kk")
    thermostat = ("temp/kk", "compute_modify", "fix_modify")
    for fragments in (fixes, thermostat):
        positions = _positions(text, fragments)
        assert positions == sorted(positions)
    tokens = next(line for line in text.splitlines() if "microuma/frenkel-ladd/kk" in line).split()
    style, spring, schedule = (tokens.index(name) for name in ("microuma/frenkel-ladd/kk", "spring", "schedule"))
    assert tokens[style + 1 : style + 3] == ["100", "10"]
    assert [float(value) for value in tokens[spring + 1 : schedule]] == [11.4, 8.2]
    assert tokens[schedule + 1] == "polynomial"
    assert "run 220" in text.splitlines()


def test_gjf_langevin_precedes_nve_and_follows_the_switching_fix() -> None:
    config = _config(langevin_gjf=True)
    switching = render_switching_input(config, spring_constants_eV_A2=SPRINGS, **INPUT)
    calibration = render_spring_calibration_input(config, **INPUT)

    for text, first in ((switching, ("microuma/frenkel-ladd/kk",)), (calibration, ())):
        positions = _positions(text, (*first, "langevin/kk", "nve/kk", "recenter/kk", "momentum/kk"))
        assert positions == sorted(positions)
        assert "zero no gjf vhalf" in text
    assert "gjf" not in render_npt_input(config, **INPUT)


def test_inputs_convert_femtoseconds_to_picoseconds() -> None:
    config = _config(
        timestep_fs=2.0,
        npt=NPTConfig(pressure_damping_fs=1_000.0),
        calibration=SpringCalibrationConfig(temperature_damping_fs=100.0),
    )

    switching = render_switching_input(config, spring_constants_eV_A2=SPRINGS, **INPUT)
    calibration = render_spring_calibration_input(config, **INPUT)
    npt = render_npt_input(config, **INPUT)

    for text in (switching, calibration, npt):
        assert "timestep 0.002" in text
        assert "langevin/kk 1000 1000 0.1 7200 zero no" in text
        assert "fix fl_momentum all momentum/kk 1 linear 1 1 1" in text
    assert "nph/kk iso 0 0 1" in npt
    assert "compute_modify fl_temperature extra/dof 3" in switching
    assert "compute fl_unwrapped all property/atom xu yu zu" in calibration


@pytest.mark.parametrize(
    ("mode", "barostat"),
    [
        ("iso", "iso 12500 12500 1"),
        ("aniso", "aniso 12500 12500 1"),
        ("tri", "tri 12500 12500 1 flip no"),
        ("cubic", "{normal} couple xyz"),
        ("tetragonal", "{normal} couple xy"),
        ("trigonal", "{normal} couple xy flip no"),
        ("hexagonal", "{normal} couple xy flip no"),
        ("orthorhombic", "{normal} couple none"),
        ("monoclinic", "{normal} xz 0 0 1 couple none flip no"),
        ("triclinic", "{normal} xy 0 0 1 xz 0 0 1 yz 0 0 1 couple none flip no"),
    ],
)
def test_npt_modes_render_their_pressure_components(mode: str, barostat: str) -> None:
    text = render_npt_input(_config(npt=NPTConfig(mode=mode, target_pressure_GPa=1.25)), **INPUT)

    normal = "x 12500 12500 1 y 12500 12500 1 z 12500 12500 1"
    assert f"fix fl_integrate all nph/kk {barostat.format(normal=normal)}" in text.splitlines()


@pytest.mark.parametrize(
    ("mode", "groups"),
    [
        ("cubic", (("xx", "yy", "zz"),)),
        ("hexagonal", (("xx", "yy"), ("zz",))),
        ("monoclinic", (("xx",), ("yy",), ("zz",), ("xz",))),
        ("triclinic", (("xx",), ("yy",), ("zz",), ("yz",), ("xz",), ("xy",))),
    ],
)
def test_npt_modes_group_coupled_strain_components(mode: str, groups: tuple[tuple[str, ...], ...]) -> None:
    assert npt_barostat_spec(mode).kelvin_component_groups == groups


@pytest.mark.parametrize("tilted", [False, True])
def test_dump_frames_are_sorted_by_id_and_keep_the_cell(tmp_path: Path, tilted: bool) -> None:
    dump = tmp_path / "atoms.dump"
    box = ("xy xz yz pp pp pp\n0 5 1\n0 6 0\n0 7 0" if tilted else "pp pp pp\n0 5\n0 6\n0 7").splitlines()
    text = f"ITEM: TIMESTEP\n17\nITEM: NUMBER OF ATOMS\n2\nITEM: BOX BOUNDS {box[0]}\n" + "\n".join(box[1:])
    dump.write_text(f"{text}\nITEM: ATOMS id type xu yu zu\n2 1 4.0 5.0 6.0\n1 2 1.0 2.0 3.0\n", encoding="utf-8")

    ((cell, header, values),) = _read_custom_dump_frames(dump)

    # The bounds of a tilted box include the tilt.
    np.testing.assert_allclose(cell, [[4, 0, 0], [1, 6, 0], [0, 0, 7]] if tilted else np.diag([5, 6, 7]))
    assert header == ["id", "type", "xu", "yu", "zu"]
    np.testing.assert_allclose(values, [[1, 2, 1, 2, 3], [2, 1, 4, 5, 6]])


def test_nearest_site_distances_are_periodic() -> None:
    sites = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [5.0, 5.0, 5.0]])

    nearest = _site_nearest_distances(sites, np.eye(3) * 10.0)

    np.testing.assert_allclose(nearest, [1.5, 1.5, np.sqrt(3.5**2 + 5.0**2 + 5.0**2)])


def test_site_identity_counts_only_atoms_nearer_another_site() -> None:
    cell = np.eye(3) * 10.0
    sites = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    nearest = _site_nearest_distances(sites, cell)
    # 2.6 A from its site, beyond half the 5 A spacing, yet nearest its own site.
    vibration = np.array([[0.0, 2.6, 0.0], [0.0, 0.0, 0.0]])
    # Moved through the periodic boundary to within 1 A of the image of the other site.
    hop = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]])

    for frames, lost in (([vibration], [False, False]), ([hop], [False, True]), ([vibration, hop], [False, True])):
        assert _site_identity_lost(np.array(frames), sites, cell, nearest).tolist() == lost


@pytest.mark.parametrize("seed", range(6))
def test_site_identity_matches_all_pairs_minimum_images_in_skewed_cells(seed: int) -> None:
    from ase.geometry import get_distances

    rng = np.random.default_rng(seed)
    base = np.diag(rng.uniform(3.0, 5.0, 3))
    base[1, 0], base[2, 0], base[2, 1] = rng.uniform(-2.5, 2.5, 3)
    cell = base * np.array([[3], [2], [2]])
    fractional = (np.indices((3, 2, 2)).reshape(3, -1).T + rng.uniform(0.0, 0.3, (12, 3))) / [3, 2, 2]
    sites = fractional @ cell
    nearest = _site_nearest_distances(sites, cell)
    # From small vibrations to several cell lengths, so that some atoms wrap more than once.
    scales = rng.choice([0.3, 1.0, 2.0, 6.0, 20.0], size=(40, len(sites), 1))
    frames = rng.normal(0.0, 1.0, (40, len(sites), 3)) * scales

    expected = np.zeros((len(frames), len(sites)), dtype=bool)
    for frame, lost in zip(frames, expected, strict=True):
        _, distances = get_distances(sites + frame, sites, cell=cell, pbc=True)
        candidates = np.linalg.norm(frame, axis=1) >= 0.5 * nearest
        lost[:] = candidates & (distances.argmin(axis=1) != np.arange(len(sites)))
    observed = np.array([_site_identity_lost(frame[None], sites, cell, nearest) for frame in frames])

    assert 0 < expected.sum() < expected.size
    np.testing.assert_array_equal(observed, expected)
    np.testing.assert_array_equal(_site_identity_lost(frames, sites, cell, nearest), expected.any(axis=0))


# Two NH2 groups 4 A apart: two nitrogens, then the two hydrogens of each group.
AMIDE = [[2.0, 4.0, 4.0], [6.0, 4.0, 4.0], [2.6, 4.8, 4.0], [2.6, 3.2, 4.0], [6.6, 4.8, 4.0], [6.6, 3.2, 4.0]]


@pytest.mark.parametrize(
    ("final_order", "displacement", "exchange"),
    [
        # The hydrogens of the first group trade places.
        ([0, 1, 3, 2, 4, 5], 1.6, True),
        # Hydrogens of different groups trade places.
        ([0, 1, 4, 3, 2, 5], 4.0, False),
        # The nitrogens trade places.
        ([1, 0, 2, 3, 4, 5], 4.0, False),
    ],
)
def test_switching_result_finds_atoms_that_traded_sites(
    tmp_path: Path, final_order: list[int], displacement: float, exchange: bool
) -> None:
    types = [1, 1, 2, 2, 2, 2]
    _write_dump(tmp_path / "initial.dump", "xu yu zu", [AMIDE], types)
    _write_dump(tmp_path / "final.dump", "xu yu zu", [[AMIDE[index] for index in final_order]], types)
    (tmp_path / "screen.log").write_text(SWITCHING_RESULT, encoding="utf-8")

    result = _switching_stage_result(tmp_path, [14.007, 1.008], ["N", "H"], 6)

    assert result["center_of_mass_drift_A"] == pytest.approx(0.0, abs=1.0e-12)
    assert result["maximum_site_displacement_A"] == pytest.approx(displacement)
    assert result["migrated_atom_count"] == 2
    assert result["stable_site_identity"] is False
    assert result["hydrogen_group_exchange"] is exchange


def _switching_tasks(directory: Path, count: int) -> list[fl_switching._SwitchingTask]:
    names = [f"replica-{index:03d}" for index in range(1, count + 1)]
    return [
        fl_switching._SwitchingTask(name, _stage(directory / name), directory / name / "in.lammps") for name in names
    ]


SWITCHING = {"runtime": {}, "masses_by_type": [14.007, 1.008], "type_elements": ["N", "H"], "expected_atoms": 6}


@pytest.fixture
def switching_results(monkeypatch: pytest.MonkeyPatch) -> dict[str, dict]:
    """Results by replica name that replace the LAMMPS runs."""

    results: dict[str, dict] = {}
    stable = {"center_of_mass_drift_A": 0.0, "migrated_atom_count": 0, "maximum_site_displacement_A": 1.2}
    monkeypatch.setattr(fl_switching, "_run_lammps", lambda *args, **kwargs: {})
    monkeypatch.setattr(fl_switching, "_validate_stage_performance", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        fl_switching, "_switching_stage_result", lambda stage, *args: {**stable, **results.get(stage.name, {})}
    )
    return results


def test_replicas_run_with_bounded_concurrency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock = threading.Lock()
    active = []
    observed = []

    def execute(task: object, **kwargs: object) -> dict[str, object]:
        with lock:
            active.append(task)
            observed.append(len(active))
        time.sleep(0.02)
        with lock:
            active.remove(task)
        return {}

    monkeypatch.setattr(fl_switching, "_execute_switching_replica", execute)
    fl_switching._execute_switching_tasks(_switching_tasks(tmp_path, 4), workers=2, config=_config(), **SWITCHING)

    assert (len(observed), max(observed)) == (4, 2)


def test_replicas_stop_after_a_failed_batch(tmp_path: Path, switching_results: dict[str, dict]) -> None:
    # A drifting center of mass is a failure of the run, which a rerun may repair.
    switching_results["replica-002"] = {"center_of_mass_drift_A": 2.0e-6}
    tasks = _switching_tasks(tmp_path, 4)

    with pytest.raises(FrenkelLaddError, match="center of mass drifted") as caught:
        fl_switching._execute_switching_tasks(tasks, workers=2, config=_config(), **SWITCHING)

    assert not isinstance(caught.value, FLScientificRejection)
    status = [_read_json(task.stage_directory / "stage.json").get("status") for task in tasks]
    assert status == ["complete", "failed", None, None]


@pytest.mark.parametrize(
    ("exchanges", "reason"),
    [
        ((True, True), "switching-hydrogen-group-exchange"),
        ((True, False), "switching-site-identity-loss"),
        ((None, False), "switching-site-identity-loss"),
    ],
)
def test_lost_sites_reject_the_state(
    tmp_path: Path, switching_results: dict[str, dict], exchanges: tuple[bool | None, bool], reason: str
) -> None:
    tasks = _switching_tasks(tmp_path, 2)
    for task, exchange in zip(tasks, exchanges, strict=True):
        if exchange is not None:
            switching_results[task.replica_name] = {"migrated_atom_count": 2, "hydrogen_group_exchange": exchange}

    with pytest.raises(FLScientificRejection) as caught:
        fl_switching._execute_switching_tasks(tasks, workers=2, config=_config(), **SWITCHING)

    rejected = [task.replica_name for task, exchange in zip(tasks, exchanges, strict=True) if exchange is not None]
    assert caught.value.reason == reason
    assert caught.value.diagnostics["rejected_replica_count"] == len(rejected)
    assert [item["replica"] for item in caught.value.diagnostics["replicas"]] == rejected
    for name in rejected:
        assert _read_json(tmp_path / name / "stage.json")["status"] == "rejected"
