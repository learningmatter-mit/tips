"""Free-energy campaigns: estimators, calculators, settings, task lists and reports, and whole toy campaigns."""

import json
import os
import sys
from itertools import pairwise
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
from ase import Atoms, units
from ase.build import bulk
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from ase.io import write
from ase.md.verlet import VelocityVerlet

from tips.labels.md.free_energy import calculators, reports, workflow
from tips.labels.md.free_energy.calculators import (
    AlchemicalCalculator,
    EinsteinCalculator,
    MultipleTimeStepCalculator,
    make_calculator,
    make_fairchem_calculator,
    make_microuma_calculator,
)
from tips.labels.md.free_energy.common import (
    RESULT_FORMAT,
    CampaignError,
    _duration_tag,
    _stage_result_if_complete,
    atomic_write_json,
    atomic_write_npz,
    json_fingerprint,
    sha256_file,
    stage_claim,
)
from tips.labels.md.free_energy.dynamics import (
    _element_nearest_neighbor_distances,
    _nearest_neighbor_distance,
)
from tips.labels.md.free_energy.estimators import (
    absolute_free_energy_from_fl,
    bidirectional_estimate,
    dissipation_convergence,
    first_converged_tail,
    paired_convergence,
    polynomial_lambda,
    signed_protocol_work,
    switching_schedule,
    switching_steps,
)
from tips.labels.md.free_energy.settings import _seed, initialize_campaign
from tips.labels.md.free_energy.tasks import run_replica, run_tasks


class ConstantCalculator(Calculator):
    implemented_properties: ClassVar[list[str]] = ["energy", "free_energy", "forces", "stress"]

    def __init__(self, energy: float, force: float, stress: float) -> None:
        super().__init__()
        self.values = energy, force, stress
        self.evaluations = 0

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes) -> None:
        super().calculate(atoms, properties, system_changes)
        self.evaluations += 1
        energy, force, stress = self.values
        self.results = {
            "energy": energy,
            "free_energy": energy,
            "forces": np.full((len(self.atoms), 3), force),
            "stress": np.full(6, stress),
        }


class ToyModel(EMT):
    """EMT with scaled energies. Raises KeyboardInterrupt once *budget* evaluations are used up."""

    budget: ClassVar[float] = np.inf

    def __init__(self, scale: float) -> None:
        super().__init__(asap_cutoff=False)
        self.scale = scale

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes) -> None:
        if ToyModel.budget <= 0:
            raise KeyboardInterrupt("simulated preemption")
        ToyModel.budget -= 1
        # all_changes rebuilds the neighbor list, so the result does not depend on earlier calls.
        super().calculate(atoms, properties, all_changes)
        for name in ("energy", "free_energy", "forces", "stress"):
            self.results[name] = self.results[name] * self.scale


@pytest.fixture
def toy_models(monkeypatch: pytest.MonkeyPatch) -> None:
    for backend, scale in (("microuma", 1.0), ("fairchem", 1.03)):
        monkeypatch.setattr(
            calculators,
            f"make_{backend}_calculator",
            lambda config, root, endpoint, scale=scale: (ToyModel(scale), {"endpoint": endpoint}),
        )
    monkeypatch.setattr(ToyModel, "budget", np.inf)


def campaign_spec(directory: Path, mode: str = "alchemical") -> dict:
    """Specification of a 32-atom fcc Cu campaign with two switching times and two replicas."""

    directory.mkdir(parents=True, exist_ok=True)
    write(directory / "copper.extxyz", bulk("Cu", "fcc", a=3.61, cubic=True))
    for name in ("fast.weights", "fast.so", "accurate.pt"):
        (directory / name).write_bytes(name.encode())
    spec = {
        "format": "microuma-free-energy-spec-v1",
        "mode": mode,
        "systems": {
            "solid": {
                "structure": str(directory / "copper.extxyz"),
                "repeat": [2, 2, 2],
                "primitive_atoms": 1,
            }
        },
        "endpoints": {
            "fast": {
                "backend": "microuma",
                "weights": str(directory / "fast.weights"),
                "native_library": str(directory / "fast.so"),
                "device": 1,
                "neighbor_backend": "nvidia",
                "neighbor_allocation": 256,
            },
            "accurate": {
                "backend": "fairchem",
                "checkpoint": {
                    "path": str(directory / "accurate.pt"),
                    "expected_sha256": sha256_file(directory / "accurate.pt"),
                },
                "task_name": "configured-task",
                "inference_settings": "configured-mode",
                "device": "cuda:1",
            },
        },
        "temperature_K": 600.0,
        "pressure_GPa": 1.5,
        "timestep_fs": 2.0,
        "switching_ps": [0.016, 0.032],
        "reference_switching_ps": 0.032,
        "replicas": 2,
        "base_seed": 11,
        "npt": {
            "equilibration_steps": 6,
            "sampling_steps": 4,
            "sample_interval": 2,
            "thermostat_damping_fs": 50.0,
            "barostat_damping_fs": 500.0,
        },
        "checkpoint_interval_steps": 4,
        "guard_interval_steps": 2,
        "guards": {
            "minimum_volume_per_atom_A3": 5.0,
            "maximum_volume_per_atom_A3": 30.0,
            "maximum_cell_condition_number": 5.0,
            "maximum_force_eV_A": 100.0,
        },
        "convergence": {
            "free_energy_tolerance_meV_per_atom": 1.0,
            "dissipation_tolerance_meV_per_atom": 5.0,
        },
    }
    if mode == "alchemical":
        spec.update(source_endpoint="fast", target_endpoint="accurate")
    else:
        spec["endpoint"] = "fast"
        del spec["endpoints"]["accurate"]
        spec["frenkel_ladd"] = {
            "equilibration_steps": 6,
            "calibration_steps": 8,
            "sample_interval": 2,
            "thermostat_damping_fs": 50.0,
        }
    return spec


# ---- estimators ----


def test_schedule_and_work_estimators() -> None:
    forward = switching_schedule(3000, "forward")
    reverse = switching_schedule(3000, "reverse")
    assert forward[[0, -1]].tolist() == [0.0, 1.0]
    assert reverse.tolist() == forward[::-1].tolist()
    assert np.all(np.diff(forward) >= 0.0)
    assert np.allclose(forward + reverse, 1.0, atol=2.0e-14)
    assert polynomial_lambda(0.5) == pytest.approx(0.5)
    assert switching_steps(3.0, 1.0) == 3000

    work_forward = signed_protocol_work([0.0, 0.25, 1.0], [2.4, 2.4])
    work_reverse = signed_protocol_work([1.0, 0.25, 0.0], [1.6, 1.6])
    estimate = bidirectional_estimate(work_forward, work_reverse)
    assert estimate["delta_free_energy_A_to_B_eV"] == pytest.approx(2.0)
    assert estimate["mean_dissipation_eV"] == pytest.approx(0.4)


def test_absolute_free_energy_from_fl() -> None:
    result = absolute_free_energy_from_fl(
        forward_physical_to_einstein_eV=10.0,
        reverse_einstein_to_physical_eV=-6.0,
        einstein_reference_eV=5.0,
        fixed_com_correction_eV=-1.0,
        pressure_GPa=2.0,
        volume_A3=10.0,
    )
    assert result["gibbs_saddle_eV"] == pytest.approx(-3.87516981852)


def test_convergence_requires_all_replicas_and_a_passing_tail() -> None:
    options = {"atom_count": 1000, "tolerance_meV_per_atom": 0.5}
    current = {0: 10.1, 1: 20.1, 2: 30.1, 3: 40.1}
    reference = {0: 10.0, 1: 20.0, 2: 30.0, 3: 40.0}
    partial = {replica: current[replica] for replica in (0, 1, 2)}
    assert paired_convergence(current, reference, **options)["equivalent_within_tolerance"] is True
    assert paired_convergence(partial, reference, **options)["equivalent_within_tolerance"] is False
    dissipation = dissipation_convergence(dict.fromkeys(range(4), -0.2), **options)
    assert dissipation["significantly_negative"] is True
    assert dissipation["passes"] is False
    rows = [
        {"switching_ps": duration, "passed": passed}
        for duration, passed in ((1.0, True), (3.0, False), (10.0, True), (30.0, True))
    ]
    assert first_converged_tail(rows, "passed") == 10.0


# ---- calculators ----


def test_calculator_mixing() -> None:
    atoms = Atoms("Si", positions=[[0, 0, 0]], cell=[3, 3, 3], pbc=True)
    atoms.calc = AlchemicalCalculator(
        ConstantCalculator(2.0, 1.0, 3.0), ConstantCalculator(6.0, 5.0, 7.0), 0.25
    )
    assert atoms.get_potential_energy() == pytest.approx(3.0)
    assert np.allclose(atoms.get_forces(), 2.0)
    assert np.allclose(atoms.get_stress(), 4.0)


def test_einstein_well_is_not_wrapped_at_the_cell_boundary() -> None:
    atoms = Atoms("Si", positions=[[3.9, 0, 0]], cell=[4, 5, 6], pbc=True)
    atoms.calc = EinsteinCalculator([[0.0, 0.0, 0.0]], [2.0], atoms.cell.array)
    for x, energy, force in ((3.9, 15.21, -7.8), (4.0, 16.0, -8.0), (4.1, 16.81, -8.2)):
        atoms.positions[0, 0] = x
        assert atoms.get_potential_energy() == pytest.approx(energy)
        assert atoms.get_forces()[0, 0] == pytest.approx(force)


def test_einstein_displacement_in_a_skew_cell() -> None:
    cell = np.asarray([[10.0, 0.0, 0.0], [9.0, 1.0, 0.0], [0.0, 0.0, 8.0]])
    atoms = Atoms("Si", positions=[np.asarray([0.46, -0.51, 0.0]) @ cell], cell=cell, pbc=True)
    atoms.calc = EinsteinCalculator([[0.0, 0.0, 0.0]], [2.0], cell)

    np.testing.assert_allclose(atoms.calc.displacements(atoms), [[0.01, -0.51, 0.0]])
    assert atoms.get_potential_energy() == pytest.approx(0.2602)
    np.testing.assert_allclose(atoms.get_forces(), [[-0.02, 1.02, 0.0]])


def test_mts_calculator_scales_only_outer_configurations() -> None:
    atoms = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], cell=[5.0] * 3, pbc=True)
    fast = ConstantCalculator(1.0, 0.25, 0.01)
    slow = ConstantCalculator(3.0, -0.5, 0.04)

    single = MultipleTimeStepCalculator(fast, ConstantCalculator(3.0, -0.5, 0.04), 1, 0.3)
    mixed = AlchemicalCalculator(fast, ConstantCalculator(3.0, -0.5, 0.04), 0.3)
    for name in ("get_potential_energy", "get_forces", "get_stress"):
        assert np.array_equal(getattr(single, name)(atoms), getattr(mixed, name)(atoms))

    packed = MultipleTimeStepCalculator(fast, slow, 3, 0.3)
    atoms.calc = packed
    np.testing.assert_allclose(atoms.get_forces(), 0.1 * 0.25 + 0.9 * -0.5)
    assert packed.energy_gap(atoms) == pytest.approx(2.0)
    packed.next_configuration_is_outer = False
    atoms.positions += 0.01
    np.testing.assert_allclose(atoms.get_forces(), 0.25)
    # A configuration seen again keeps its status after lambda changes.
    packed.next_configuration_is_outer = True
    packed.set_lambda(0.6)
    np.testing.assert_allclose(atoms.get_forces(), 0.25)
    with pytest.raises(CampaignError, match="outer configurations"):
        packed.energy_gap(atoms)
    atoms.positions += 0.01
    np.testing.assert_allclose(atoms.get_forces(), (1.0 - 1.8) * 0.25 + 1.8 * -0.5)
    assert slow.evaluations == 2


def test_mts_impulse_is_exact_for_a_constant_slow_force() -> None:
    atoms = Atoms("Ar", positions=[[1.0, 2.0, 3.0]], cell=[20.0] * 3, pbc=True)
    atoms.set_momenta([[0.1, -0.2, 0.05]])
    outer_steps = 4
    calculator = MultipleTimeStepCalculator(
        ConstantCalculator(0.0, 0.0, 0.0), ConstantCalculator(0.0, 0.3, 0.0), outer_steps, 1.0
    )
    atoms.calc = calculator
    atoms.get_forces()
    timestep = 1.0 * units.fs
    dynamics = VelocityVerlet(atoms, timestep=timestep)
    positions, momenta = atoms.positions.copy(), atoms.get_momenta().copy()
    masses = atoms.get_masses()[:, None]
    for step in range(outer_steps):
        calculator.next_configuration_is_outer = (step + 1) % outer_steps == 0
        dynamics.run(1)

    outer = outer_steps * timestep
    force = np.full((1, 3), 0.3)
    expected = positions + outer * momenta / masses + 0.5 * outer**2 * force / masses
    np.testing.assert_allclose(atoms.get_momenta(), momenta + outer * force, rtol=0, atol=1e-12)
    np.testing.assert_allclose(atoms.positions, expected, rtol=0, atol=1e-12)


def test_model_calculators_are_built_from_the_config(tmp_path: Path, monkeypatch) -> None:
    config = initialize_campaign(tmp_path / "root", campaign_spec(tmp_path))
    config["endpoints"]["packaged"] = {
        "backend": "microuma",
        "pretrained_model": "chosen-in-spec",
        "device": 0,
        "neighbor_backend": "nvidia",
        "neighbor_allocation": 256,
    }
    monkeypatch.setattr(calculators, "_configure_runtime", lambda *args, **kwargs: {})
    calls = []

    class Native:
        resolved_neighbor_backend = "nvidia"
        neighbor_allocation = 256

        def __init__(
            self,
            *,
            core_path=tmp_path / "fast.so",
            weights_path=tmp_path / "fast.weights",
            **options,
        ) -> None:
            calls.append(options)
            self.potential = SimpleNamespace(core_path=core_path, weights_path=weights_path)

        @classmethod
        def from_pretrained(cls, name, **options):
            return cls(name=name, **options)

    monkeypatch.setattr("tips.microuma.native.NativeMicroUMACalculator", Native)
    for endpoint in ("fast", "packaged"):
        _, provenance = make_microuma_calculator(config, tmp_path, endpoint)
        assert provenance["weights"]["sha256"] == sha256_file(tmp_path / "fast.weights")
    assert (calls[0]["device"], calls[0]["neighbor_backend"]) == (1, "nvidia")
    assert calls[1]["name"] == "chosen-in-spec"

    settings = SimpleNamespace(execution_mode="umas_fast_gpu")
    model = SimpleNamespace(predictor=SimpleNamespace(inference_settings=settings))
    fairchem = ModuleType("fairchem.core")
    fairchem.FAIRChemCalculator = SimpleNamespace(
        from_model_checkpoint=lambda path, **options: calls.append(options) or model
    )
    monkeypatch.setitem(sys.modules, "fairchem.core", fairchem)
    origin = {"url": "https://example.invalid/fork.git", "vcs_info": {"commit_id": "abc123"}}
    distribution = SimpleNamespace(version="9.8.7", read_text=lambda name: json.dumps(origin))
    monkeypatch.setattr(calculators.metadata, "distribution", lambda name: distribution)
    _, provenance = make_fairchem_calculator(config, tmp_path, "accurate")
    assert calls[2]["device"] == "cuda:1"
    assert calls[2]["inference_settings"] == "configured-mode"
    assert provenance["actual_execution_mode"] == "umas_fast_gpu"
    assert "abc123" in json.dumps(provenance)


def test_compile_caches_go_below_the_runtime_root(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MICROUMA_RUNTIME_ROOT", str(tmp_path / "runtime"))
    environment = calculators._configure_runtime(tmp_path / "root")
    assert Path(environment["TRITON_CACHE_DIR"]).is_relative_to(tmp_path / "runtime")


def test_reused_calculators_are_keyed_by_endpoint_and_composition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = {
        "endpoints": {
            "fast": {"backend": "microuma"},
            "accurate": {"backend": "fairchem", "required_execution_mode": "umas_fast_gpu"},
        }
    }
    formulas = {"a": "Si2O", "b": "Si2O", "c": "GaAs"}
    monkeypatch.setattr(calculators, "_load_system_atoms", lambda _, name: Atoms(formulas[name]))
    monkeypatch.setattr(calculators, "_configure_runtime", lambda *args, **kwargs: {})
    built = []

    def build(endpoint, config, root):
        built.append(endpoint)
        settings = SimpleNamespace(execution_mode="umas_fast_gpu")
        model = SimpleNamespace(predictor=SimpleNamespace(inference_settings=settings))
        return model, {"endpoint": endpoint}

    monkeypatch.setattr(calculators, "_build_calculator", build)

    def make(endpoint: str, system: str | None = None):
        return make_calculator(endpoint, config, tmp_path, system=system)

    make("fast", "a")
    make("fast", "a")
    assert built == ["fast", "fast"]
    built.clear()
    with calculators.reusable_calculators():
        first, provenance = make("accurate", "a")
        again, reused = make("accurate", "b")
        assert again is first
        assert provenance == {"endpoint": "accurate"}
        assert reused == {"endpoint": "accurate", "reused_in_process": True}
        other, _ = make("accurate", "c")
        assert other is not first
        # A calculator that fell back from its required backend is rebuilt.
        other.predictor.inference_settings.execution_mode = "general"
        assert make("accurate", "c")[0] is not other
        make("fast", "a")
        make("fast")
    assert built == ["accurate", "accurate", "accurate", "fast", "fast"]
    assert calculators._REUSABLE_CALCULATORS is None


# ---- settings and records ----


def test_nearest_neighbor_distances() -> None:
    rocksalt = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    assert _nearest_neighbor_distance(rocksalt) == pytest.approx(5.64 / 2.0)
    same_element = _element_nearest_neighbor_distances(rocksalt)
    assert same_element == pytest.approx({11: 5.64 / np.sqrt(2.0), 17: 5.64 / np.sqrt(2.0)})
    # A lone K atom has no neighbor of its own element.
    rocksalt.numbers[0] = 19
    assert set(_element_nearest_neighbor_distances(rocksalt)) == {11, 17}
    # The bond along y crosses the cell boundary.
    chain = Atoms("NaCl", scaled_positions=[[0, 0, 0], [0.5, 0, 0]], cell=[12, 4, 4], pbc=True)
    assert _nearest_neighbor_distance(chain) == pytest.approx(4.0)


def test_seeds_differ_between_systems_replicas_and_streams() -> None:
    config = {"base_seed": 17}
    streams = [("a", 0, "left"), ("b", 0, "left"), ("a", 1, "left"), ("a", 0, "right")]
    assert len({_seed(config, *stream) for stream in streams}) == 4
    assert _seed(config, *streams[0]) == _seed(config, *streams[0])


def test_fingerprints_and_duration_tags() -> None:
    assert json_fingerprint({"b": [2, 3], "a": 1}) == json_fingerprint({"a": 1, "b": [2, 3]})
    assert _duration_tag(1000.001) != _duration_tag(1000.002)


def test_file_digest_follows_a_change_of_the_file(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.pt"
    digests = []
    for content in (b"a" * 1000, b"b" * 1001):
        path.write_bytes(content)
        digests.append(sha256_file(path))
        assert sha256_file(path) == digests[-1]
    assert digests[0] != digests[1]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda spec: spec["npt"].update(sample_intervall=2), "npt"),
        (
            lambda spec: spec["endpoints"]["accurate"]["checkpoint"].update(
                expected_sha256="0" * 64
            ),
            "digest mismatch",
        ),
        (lambda spec: spec["npt"].update(mts_outer_steps=4), "npt.equilibration_steps"),
    ],
    ids=["unknown-field", "digest", "mts-ratio"],
)
def test_init_rejects_a_bad_specification(tmp_path: Path, change, message: str) -> None:
    spec = campaign_spec(tmp_path)
    change(spec)
    with pytest.raises(CampaignError, match=message):
        initialize_campaign(tmp_path / "root", spec)


def test_stage_result_is_bound_to_its_snapshot(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot.npz"
    atomic_write_npz(snapshot, values=np.asarray([1]))
    record = {
        "format": RESULT_FORMAT,
        "status": "complete",
        "input_fingerprint": "fingerprint",
        "snapshot": str(snapshot),
        "snapshot_sha256": sha256_file(snapshot),
    }
    atomic_write_json(tmp_path / "result.json", record)
    assert _stage_result_if_complete(tmp_path, "fingerprint") == record
    atomic_write_npz(snapshot, values=np.asarray([2]))
    with pytest.raises(CampaignError, match="digest mismatch"):
        _stage_result_if_complete(tmp_path, "fingerprint")


def test_stage_claim_is_exclusive_and_survives_a_dead_owner(tmp_path: Path) -> None:
    with (
        stage_claim(tmp_path),
        pytest.raises(CampaignError, match="already claimed"),
        stage_claim(tmp_path),
    ):
        pass
    lock = tmp_path / ".running.lock"
    atomic_write_json(lock, {"owner": "dead-worker"})
    with stage_claim(tmp_path) as record:
        assert record["pid"] == os.getpid()
    assert json.loads(lock.read_text())["pid"] == os.getpid()


# ---- campaigns ----


def _results(root: Path) -> dict[str, dict]:
    """Result records by stage directory, without times."""

    results = {}
    for path in (root / "runs").rglob("result.json"):
        result = json.loads(path.read_text())
        result.pop("wall_seconds")
        result.get("einstein_equilibration", {}).pop("wall_seconds", None)
        results[str(path.parent.relative_to(root / "runs"))] = result
    return results


def _command(capsys, *arguments: object) -> dict:
    """Run the command line and return the JSON that it prints."""

    capsys.readouterr()
    workflow.main([str(value) for value in arguments])
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("mode", ["alchemical", "frenkel-ladd"])
def test_campaign_from_the_command_line(tmp_path: Path, toy_models, capsys, mode: str) -> None:
    spec = tmp_path / "spec.json"
    atomic_write_json(spec, campaign_spec(tmp_path, mode))
    root = tmp_path / "root"
    config = _command(capsys, "init", "--root", root, "--spec", spec)
    assert config["systems"]["solid"]["species"] == {"Cu": 32}
    manifest = root / "tasks.json"
    tasks = json.loads(manifest.read_text())["tasks"]
    assert len(tasks) == (4 if mode == "alchemical" else 8)
    for index in range(len(tasks)):
        result = _command(
            capsys, "run-task", "--root", root, "--manifest", manifest, "--index", index
        )
    summary = _command(capsys, "aggregate", "--root", root)

    # Every stage starts from the end state of the one before it.
    results = _results(root)
    if mode == "alchemical":
        chain = ["endpoints/fast"] + [
            f"alchemical/0p032ps/{stage}"
            for stage in ("forward", "target-equilibration", "reverse")
        ]
        starts = [results[f"solid/replica-01/{stage}"] for stage in chain]
        for before, after in pairwise(starts):
            assert after["start_snapshot_sha256"] == before["snapshot_sha256"]
        with np.load(starts[0]["snapshot"]) as snapshot:
            assert snapshot["mtk_cell_mode"].item() == "full"
            assert snapshot["sampled_cells_A"].shape == (2, 3, 3)
        name, works = "delta_g_eV", [starts[1]["work_eV"], starts[3]["work_eV"]]
        expected = bidirectional_estimate(*works)["delta_free_energy_A_to_B_eV"]
    else:
        base = "solid/replica-01/frenkel-ladd/fast"
        forward, reverse = (results[f"{base}/0p032ps/{leg}"] for leg in ("forward", "reverse"))
        preparation = results[f"{base}/preparation"]
        assert forward["start_snapshot_sha256"] == preparation["physical_snapshot_sha256"]
        assert reverse["forward_terminal_snapshot_sha256"] == forward["snapshot_sha256"]
        assert reverse["start_snapshot_sha256"] == reverse["einstein_snapshot_sha256"]
        name, expected = "gibbs_eV", result["gibbs_saddle_eV"]

    assert summary["status"] == "complete"
    row = summary["systems"]["solid"][1]
    assert row["matched_replicas"] == [0, 1]
    assert row["per_replica"][1][name] == pytest.approx(expected)
    mean = np.mean([item[name] for item in row["per_replica"]]) / 32
    assert row[f"{name}_per_atom"]["mean"] == pytest.approx(mean)
    assert len((root / "analysis" / "summary.csv").read_text().splitlines()) == 3


@pytest.mark.parametrize(
    ("mode", "budgets"), [("alchemical", (9, 14, 21, 19)), ("frenkel-ladd", (9, 9, 9, 13))]
)
def test_interrupted_campaign_resumes_to_the_same_results(
    tmp_path: Path, toy_models, mode: str, budgets: tuple[int, ...]
) -> None:
    spec = campaign_spec(tmp_path, mode)
    if mode == "alchemical":
        spec["npt"].update(equilibration_steps=8, mts_outer_steps=2)
    whole, resumed = tmp_path / "whole", tmp_path / "resumed"
    for root in (whole, resumed):
        initialize_campaign(root, spec)
    run_replica(whole, system="solid", replica=0)

    stopped_in = set()
    for budget in budgets:
        ToyModel.budget = budget
        with pytest.raises(KeyboardInterrupt):
            run_replica(resumed, system="solid", replica=0)
        stopped_in |= {path.parent.name for path in resumed.rglob("*checkpoint.npz")}
    assert len(stopped_in) >= 3
    # A run started by another version of the code resumes too.
    config = json.loads((resumed / "config.json").read_text())
    atomic_write_json(resumed / "config.json", config | {"implementation": {"fingerprint": "old"}})
    ToyModel.budget = np.inf
    run_replica(resumed, system="solid", replica=0)

    expected = json.dumps(_results(whole), sort_keys=True).replace(str(whole), str(resumed))
    assert json.dumps(_results(resumed), sort_keys=True) == expected


def test_volume_guard_rejects_the_round_trip(tmp_path: Path, toy_models, capsys) -> None:
    spec = campaign_spec(tmp_path)
    spec.update(temperature_K=4000.0, pressure_GPa=-20.0)
    spec["npt"].update(equilibration_steps=2, sampling_steps=0, barostat_damping_fs=60.0)
    spec["guards"]["maximum_volume_per_atom_A3"] = 12.6
    root = tmp_path / "root"
    initialize_campaign(root, spec)
    command = ("alchemical", "--root", root, "--system", "solid", "--switching-ps", 0.032)
    results = [_command(capsys, *command, "--replica", replica) for replica in (0, 1)]
    assert {(item["status"], item["reason"]) for item in results} == {("rejected", "volume-guard")}

    summary = _command(capsys, "aggregate", "--root", root)
    row = summary["systems"]["solid"][1]
    assert [item["replica"] for item in row["rejected_replicas"]] == [0, 1]
    assert summary["acceptance"]["solid"]["status"] == "rejected"


def test_site_loss_stops_a_frenkel_ladd_replica_for_good(tmp_path: Path, toy_models) -> None:
    spec = campaign_spec(tmp_path, "frenkel-ladd")
    spec.update(temperature_K=6000.0, timestep_fs=4.0)
    spec["guards"].update(maximum_volume_per_atom_A3=60.0, maximum_force_eV_A=1.0e6)
    spec["npt"]["equilibration_steps"] = 4
    spec["frenkel_ladd"]["calibration_steps"] = 200
    root = tmp_path / "root"
    initialize_campaign(root, spec)
    with pytest.raises(CampaignError, match="solid replica 0 lost labeled-site identity at step"):
        run_replica(root, system="solid", replica=0)
    ToyModel.budget = 0
    with pytest.raises(CampaignError, match="blocks restart"):
        run_replica(root, system="solid", replica=0)


@pytest.mark.parametrize(
    ("mode", "command"),
    [("alchemical", "prepare-frenkel-ladd"), ("frenkel-ladd", "alchemical")],
)
def test_command_of_the_other_mode_is_refused(tmp_path: Path, mode: str, command: str) -> None:
    initialize_campaign(tmp_path / "root", campaign_spec(tmp_path, mode))
    arguments = [command, "--root", str(tmp_path / "root"), "--system", "solid", "--replica", "0"]
    arguments += ["--switching-ps", "0.032"] if command == "alchemical" else ["--endpoint", "fast"]
    with pytest.raises(CampaignError, match="not in alchemical mode|not selected"):
        workflow.main(arguments)


def test_run_tasks_reports_every_task_and_survives_a_worker_failure(tmp_path: Path) -> None:
    root, corrupt, missing = (tmp_path / name for name in ("root", "corrupt", "missing"))
    initialize_campaign(root, campaign_spec(tmp_path, "frenkel-ladd"))
    tasks = json.loads((root / "tasks.json").read_text())["tasks"]
    switch = next(task["array_index"] for task in tasks if task["kind"] == "frenkel-ladd")
    corrupt.mkdir()
    (corrupt / "config.json").write_text("{")
    task_file = tmp_path / "tasks.txt"
    task_file.write_text(
        f"{root} {root}/tasks.json {switch}\n"
        f"{corrupt} {corrupt}/tasks.json 1\n\n"
        f"{missing} {missing}/tasks.json 2\n"
    )

    outcomes = run_tasks(task_file, log_tag="test")

    # A campaign error ends only its task. The decoding error stops the first worker, and a second
    # worker runs the last task.
    assert [(item["position"], item["status"]) for item in outcomes] == [
        (position, "error") for position in range(3)
    ]
    assert outcomes[0]["error"].startswith("missing completed fast endpoint")
    assert outcomes[1]["error"].startswith("JSONDecodeError")
    assert "not initialized" in outcomes[2]["error"]
    assert "Traceback" in (corrupt / "logs" / "run-task-test-1.err").read_text()


# ---- reports ----


@pytest.fixture
def report_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Two-replica alchemical campaign of 100 atoms, for reports on given work values."""

    config = {
        "mode": "alchemical",
        "systems": {"solid": {"atom_count": 100}},
        "endpoints": {"cheap": {}, "accurate": {}},
        "source_endpoint": "cheap",
        "target_endpoint": "accurate",
        "switching_ps": [3.0],
        "reference_switching_ps": 3.0,
        "timestep_fs": 1.0,
        "replicas": 2,
        "temperature_K": 500.0,
        "pressure_GPa": 0.0,
        "ensemble_convention": {},
        "convergence": {
            "free_energy_tolerance_meV_per_atom": 0.5,
            "dissipation_tolerance_meV_per_atom": 1.0,
        },
    }
    monkeypatch.setattr(reports, "load_campaign", lambda root: (tmp_path, config))
    return config


@pytest.mark.parametrize(
    ("replica_one", "status", "acceptance_status", "reasons"),
    [
        ("complete", "complete", "accepted", []),
        ("dissipative", "complete", "rejected", ["dissipation"]),
        ("rejected", "rejected", "rejected", ["site-identity"]),
        ("pending", "partial", "pending", []),
    ],
)
def test_alchemical_report_states_rejections_and_acceptance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    report_config: dict,
    replica_one: str,
    status: str,
    acceptance_status: str,
    reasons: list[str],
) -> None:
    rejection = {"reason": "site-identity", "direction": "forward", "step": 42}

    def read(root, config, system, replica, duration):
        if replica == 1 and replica_one == "pending":
            return None
        if replica == 1 and replica_one == "rejected":
            return {"rejection": {"status": "rejected", **rejection}}
        # 0.05 eV over 100 atoms is 0.5 meV/atom. The dissipative replica raises the mean to 2.
        dissipation = 0.35 if replica == 1 and replica_one == "dissipative" else 0.05
        return {"delta_g_eV": 1.0 + replica, "dissipation_eV": dissipation}

    monkeypatch.setattr(reports, "_read_alchemical", read)
    summary = reports.aggregate_campaign(tmp_path)

    assert summary["status"] == status
    acceptance = summary["acceptance"]["solid"]
    assert (acceptance["status"], acceptance["reasons"]) == (acceptance_status, reasons)
    row = summary["systems"]["solid"][0]
    rejected = replica_one == "rejected"
    assert row["rejected_replicas"] == ([{"replica": 1, **rejection}] if rejected else [])
    if status == "complete":
        assert row["delta_g_eV_per_atom"]["mean"] == pytest.approx(1.5 / 100)


def test_frenkel_ladd_report(tmp_path: Path, monkeypatch, report_config: dict) -> None:
    report_config.update(mode="frenkel-ladd", endpoint="cheap", switching_ps=[1.0, 3.0, 10.0])
    shifts = {1.0: 0.2, 3.0: 0.0, 10.0: 0.01}

    def read(root, config, system, replica, duration):
        free_energy = -5.0 + 0.01 * replica + shifts[duration]
        return {
            "helmholtz_eV": free_energy,
            "gibbs_eV": free_energy + 1.0,
            "dissipation_eV": 0.05,
        }

    monkeypatch.setattr(reports, "_read_frenkel_ladd", read)
    summary = reports.aggregate_campaign(tmp_path)
    rows = summary["systems"]["solid"]
    assert summary["status"] == "complete"
    assert rows[1]["helmholtz_eV_per_atom"]["mean"] == pytest.approx(-4.995 / 100)
    assert rows[1]["gibbs_eV_per_atom"]["mean"] == pytest.approx(-3.995 / 100)
    # At 1 ps the free energy is off by 2 meV/atom, beyond the tolerance of 0.5.
    assert [row["converged_vs_reference"] for row in rows] == [False, True, True]
    assert summary["recommended_switching_ps"] == {"solid": 3.0}
