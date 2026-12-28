from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, make_supercell
from ase.io import read, write

from tips.labels.md import campaign_init, campaign_relaxation, campaign_run
from tips.labels.md.campaign import (
    DatasetCampaignError,
    collect_fl,
    collect_npt,
    initialize_campaign,
    main,
    manifest_count,
    reopen_fl,
    run_shard,
    run_task,
)
from tips.labels.md.campaign_gates import assess_npt
from tips.labels.md.campaign_sampling import (
    _formula_shard,
    _pressure_label,
    _reduced_formula,
    _temperature_values,
    _warm_start,
)
from tips.labels.md.campaign_settings import CAMPAIGN_FORMAT
from tips.labels.md.campaign_store import (
    _atoms_to_extxyz_bytes,
    _read_archive,
    _read_indexed_records,
)
from tips.labels.md.fl_config import FLScientificRejection, NPTScientificRejection
from tips.labels.md.relaxation import RelaxationConvergenceError
from tips.labels.md.retention import (
    material_bundle_path,
    payload_bytes,
    put_state,
    read_material_bundle,
    temperature_key,
)

STRAINS = np.asarray([-0.02, -0.01, 0.0, 0.01, 0.02])
LABELS = np.asarray(
    [
        "forward_strain_m0200_second",
        "forward_strain_m0100_second",
        "center_second",
        "forward_strain_p0100_second",
        "forward_strain_p0200_second",
    ]
)
SUPERCELL = [[1, 1, 0], [0, 2, 0], [0, 0, 1]]
SILICON = Atoms("Si", cell=[5.0] * 3, pbc=True)
RETAINED = {
    "npt": {"status": "passed", "gate": {"passed": True, "failure_reasons": []}, "primitive_cell_volume_A3": 62.5}
}


class QHADataset:
    """QHA dataset with one row per call of ``add``."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.rows: list[dict[str, object]] = []
        path.mkdir()

    def _append(self, name: str, arrays: dict[str, object]) -> dict[str, int]:
        payload = io.BytesIO()
        np.savez(payload, **arrays)
        with (self.path / f"{name}.bin").open("ab") as archive:
            offset = archive.tell()
            archive.write(payload.getvalue())
        return {f"{name}_offset": offset, f"{name}_length": len(payload.getvalue())}

    def add(
        self,
        mpid: str,
        atoms: Atoms = SILICON,
        *,
        qha: bool = True,
        center_class: str = "stable",
        matrix: list[list[int]] = SUPERCELL,
        target_A: float = 22.0,
        **row: object,
    ) -> None:
        cells = np.asarray([atoms.cell.array * (1.0 + strain) for strain in STRAINS])
        structures = {
            "labels": LABELS,
            "numbers": atoms.numbers,
            "positions": np.asarray([atoms.get_scaled_positions() @ cell for cell in cells]),
            "cells": cells,
            "pbc": atoms.pbc,
        }
        curves = {
            "temperatures_K": np.asarray([300.0, 600.0]),
            "linear_strain": STRAINS,
            "volume_A3_per_atom": 125.0 * (1.0 + STRAINS) ** 3,
            "energy_ev_per_atom": np.zeros(len(STRAINS)),
            # The minimum is at +1% at 300 K and at the boundary at 600 K, which selects the center.
            "free_energy_ev_per_atom": np.asarray([[3.0, 2.0, 1.0, 0.0, 2.0], [3.0, 2.0, 1.0, 0.5, 0.0]]),
        }
        determinant = round(abs(np.linalg.det(matrix)))
        result = {
            "fit_domain": {"center_class": center_class},
            "supercell": {"phonopy_matrix": matrix, "target_A": target_A},
        }
        self.rows.append(
            {
                "row_index": len(self.rows),
                "mpid": mpid,
                "composition": "Si1",
                "melting_point_value": 1000.0,
                "qha_available": qha,
                "supercell_natoms": determinant * len(atoms),
                "matrix_determinant": determinant,
                "result_json": json.dumps(result),
                **self._append("structures", structures),
                **(self._append("qha", curves) if qha else {"qha_offset": None, "qha_length": None}),
                **row,
            }
        )
        manifest = {"format": "qha-parquet-binary-dataset-v1", "record_count": len(self.rows)}
        (self.path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


@pytest.fixture
def qha(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> QHADataset:
    dataset = QHADataset(tmp_path / "qha-dataset")
    monkeypatch.setattr(campaign_init, "_iter_dataset_rows", lambda root: iter(dataset.rows))
    return dataset


def _write_cell_trace(path: Path, lengths: tuple[float, ...], xy: tuple[float, ...] = (0.0,) * 4) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [f"{index} {a} {a} {a} {b} 0 0 0\n" for index, (a, b) in enumerate(zip(lengths, xy, strict=True), 1)]
    path.write_text("".join(rows), encoding="utf-8")


def _npt_result(*, mean_shift: float = 0.01, lost: int = 0) -> dict[str, object]:
    return {
        "site_motion": {
            "maximum_mean_nonaffine_displacement_A": mean_shift,
            "maximum_atom_rms_nonaffine_displacement_A": 0.1,
            "site_identity_lost_atom_count": lost,
        }
    }


class FakeRuns:
    """Stand-ins for the relaxation and for ``run_frenkel_ladd`` that record their calls."""

    def __init__(self) -> None:
        self.relaxations: list[tuple[dict[str, float], dict[str, float]]] = []
        self.calls: list[SimpleNamespace] = []
        self.closed = 0
        self.errors: dict[str, Exception] = {}
        self.dissipation_eV = 0.001

    def close(self) -> None:
        self.closed += 1

    def relax(self, atoms, calculator, linear_strains, *, pressures_GPa, settings):
        self.relaxations.append((dict(linear_strains), dict(pressures_GPa)))
        if "relax" in self.errors:
            raise self.errors["relax"]
        # The shift marks the structures that come from the relaxation.
        center = atoms.copy()
        center.positions += [0.2, 0.0, 0.0]
        relaxed = {"center": center}
        scales = {label: 1.0 + strain for label, strain in linear_strains.items()}
        scales.update({label: 1.0 - 0.001 * pressure for label, pressure in pressures_GPa.items()})
        for label, scale in scales.items():
            relaxed[label] = center.copy()
            relaxed[label].set_cell(center.cell.array * scale, scale_atoms=True)
        return relaxed, {"center": {"converged": True}, "references": {}}

    def run(self, config_path: Path, *, stop_after: str | None = None) -> dict[str, object]:
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        structure = Path(config["structure"])
        atoms = read(structure)
        source_path = structure.parent / "source.json"
        source = json.loads(source_path.read_text(encoding="utf-8")) if source_path.is_file() else None
        stage = stop_after or "fl"
        self.calls.append(SimpleNamespace(stage=stage, config=config, atoms=atoms, source=source))
        if stage in self.errors:
            raise self.errors[stage]
        return self._npt(config, atoms) if stage == "npt" else self._fl(config, atoms)

    def _npt(self, config: dict, atoms: Atoms) -> dict[str, object]:
        directory = Path(config["output_directory"]) / "01-npt"
        directory.mkdir(parents=True)
        write(directory / "fl-reference.extxyz", atoms)
        (directory / "final.dump").write_text("terminal snapshot\n", encoding="utf-8")
        _write_cell_trace(directory / "cell_samples.dat", (5.0,) * 4)
        npt = {"averaged_cell_A": atoms.cell.tolist(), "mean_pressure_GPa": 0.0, "sample_count": 4, **_npt_result()}
        return {"status": "stage-complete", "npt": npt}

    def _fl(self, config: dict, atoms: Atoms) -> dict[str, object]:
        springs = {"Si@orbit-0001": 1.5}
        return {
            "status": "complete",
            "atom_count": len(atoms),
            "primitive_cell_volume_A3": config["primitive_cell_volume_A3"],
            "supercell_volume_A3": atoms.get_volume(),
            "spring_constants_eV_A2": springs,
            "replicas": [{"replica": "replica-001", "dissipation_eV": self.dissipation_eV}],
            "work": {"dissipation_eV": {"count": 1, "mean": self.dissipation_eV}},
            "free_energy": {"canonical_gibbs_eV_per_atom": {"count": 1, "mean": -4.2, "standard_error": 0.0}},
            "diagnostics": {
                "maximum_site_displacement_A": 0.01,
                "calibration": {"spring_constants_eV_A2": springs, "performance": {"discarded": True}},
            },
            "provenance": {"sha256": "must-not-be-retained"},
        }


@pytest.fixture
def runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeRuns:
    fakes = FakeRuns()
    monkeypatch.setenv("MICROUMA_RUNTIME_ROOT", str(tmp_path / "runtime"))
    monkeypatch.setattr(campaign_relaxation, "_make_pre_npt_calculator", lambda model: fakes)
    monkeypatch.setattr(campaign_relaxation, "relax_frenkel_ladd_references", fakes.relax)
    monkeypatch.setattr(campaign_run, "run_frenkel_ladd", fakes.run)
    return fakes


@pytest.fixture
def campaign(qha: QHADataset, tmp_path: Path) -> Path:
    """Campaign of one material at 300 K."""

    qha.add("mp-1")
    root = tmp_path / "campaign"
    initialize_campaign(qha.path, root, temperatures_K=[300.0])
    return root


def _tasks(root: Path, stage: str = "npt") -> list[dict]:
    return _read_indexed_records(root, stage, 0, manifest_count(root, stage))


def _condition_values(task: dict, name: str) -> list:
    return [condition.get(name) for condition in task["conditions"]]


def _states(root: Path, mpid: str = "mp-1") -> dict[str, dict]:
    return read_material_bundle(material_bundle_path(root, mpid))[0]["states"]


def _put(root: Path, temperature_K: float, record: dict, **payloads: bytes) -> None:
    task = _tasks(root)[0]
    bundle = material_bundle_path(root, task["mpid"])
    put_state(bundle, material=task, temperature_K=temperature_K, record=record, payloads=payloads)


def _edit_campaign(root: Path, **settings: object) -> None:
    manifest = json.loads((root / "campaign.json").read_text(encoding="utf-8"))
    manifest["settings"].update(settings)
    (root / "campaign.json").write_text(json.dumps(manifest), encoding="utf-8")


def _ledger(root: Path, name: str) -> list[dict]:
    return [json.loads(line) for line in (root / name).read_text(encoding="utf-8").splitlines()]


def test_campaign_selects_states_and_is_idempotent(qha: QHADataset, tmp_path: Path) -> None:
    qha.add("mp-1")
    qha.add("mp-unavailable", qha=False)
    root = tmp_path / "campaign"
    campaign = initialize_campaign(qha.path, root, temperatures_K=[600.0, 300.0], require_qha=True)

    assert (campaign["npt_material_tasks"], campaign["npt_state_tasks"]) == (1, 2)
    (task,) = _tasks(root)
    assert task["mpid"] == "mp-1"
    assert task["supercell_matrix"] == SUPERCELL
    assert task["supercell_target_A"] == 22.0
    assert task["npt"] == {"strain_policy": "crystal-system", "crystal_system": "cubic", "mode": "cubic"}
    assert _condition_values(task, "temperature_K") == [300.0, 600.0]
    warm_starts = _condition_values(task, "warm_start")
    assert [warm["selected_structure_label"] for warm in warm_starts] == [LABELS[3], LABELS[2]]
    assert warm_starts[1]["source"] == "qha-boundary-fallback-center"
    assert len(set(_condition_values(task, "base_seed"))) == 2
    symmetry = task["source"]["symmetry_orbits"]
    assert symmetry["base_cell_atom_spring_group_ids"] == [1]
    assert symmetry["symmetry_selection"]["selected_tolerance_A"] == 1.0e-3

    manifest = (root / "manifests" / "npt-tasks.jsonl").read_bytes()
    assert initialize_campaign(qha.path, root, temperatures_K=[600.0, 300.0], require_qha=True) == campaign
    assert (root / "manifests" / "npt-tasks.jsonl").read_bytes() == manifest


def test_command_line_creates_the_same_campaign(qha: QHADataset, tmp_path: Path, capsys) -> None:
    qha.add("mp-1")
    options = {"temperatures_K": [300.0, 600.0], "symmetry_tolerance_A": 1.0e-3, "npt_timestep_fs": 2.0}
    expected = initialize_campaign(qha.path, tmp_path / "library", **options)

    values = ["--temperatures-k", "300", "600", "--symmetry-tolerance-a", "1e-3", "--npt-timestep-fs", "2"]
    main(["init", "--dataset", str(qha.path), "--root", str(tmp_path / "cli"), *values])
    assert json.loads(capsys.readouterr().out) == expected
    main(["count", "--root", str(tmp_path / "cli"), "--stage", "npt"])
    assert capsys.readouterr().out == "1\n"


def test_npt_runs_start_from_the_qha_supercell(qha: QHADataset, runs: FakeRuns, tmp_path: Path) -> None:
    qha.add("mp-1")
    root = tmp_path / "campaign"
    initialize_campaign(qha.path, root, temperatures_K=[300.0, 600.0])

    result = run_task(root, "npt", 0)

    assert result == {
        "stage": "npt",
        "material_tasks": 1,
        "completed_states": 2,
        "failed_states": 0,
        "failures": [],
    }
    interior, center = runs.calls
    for call in (interior, center):
        config = call.config
        assert config["npt"]["mode"] == "cubic"
        assert (config["npt"]["equilibration_steps"], config["npt"]["sampling_steps"]) == (20_000, 40_000)
        assert (config["replicas"], config["replicas_per_gpu"], config["repeat"]) == (3, 3, [1, 1, 1])
    base_cell = SILICON.copy()
    base_cell.set_cell(SILICON.cell.array * 1.01, scale_atoms=True)
    expected = make_supercell(base_cell, np.asarray(SUPERCELL).T)
    np.testing.assert_allclose(interior.atoms.cell.array, expected.cell.array)
    assert interior.atoms.arrays["fl_spring_group"].tolist() == [1, 1]
    assert interior.config["primitive_cell_volume_A3"] == pytest.approx(base_cell.get_volume())
    assert center.config["primitive_cell_volume_A3"] == pytest.approx(125.0)
    assert interior.source["npt_reference"] == {
        "source": "microuma-symmetry-relaxed",
        "relative_qha_linear_strain": 0.01,
        "relaxed_reference_label": LABELS[3],
    }
    assert interior.source["npt_supercell"]["source"] == "qha-l22"
    assert interior.source["npt_supercell"]["primitive_cell_count"] == 2


def test_npt_cell_follows_the_crystal_axes_of_intermediate_symmetry(
    qha: QHADataset, runs: FakeRuns, tmp_path: Path
) -> None:
    hcp = bulk("Mg", "hcp", a=3.2, c=5.2)
    qha.add("mp-hcp", hcp, matrix=[[2, 1, 0], [0, 2, 0], [0, 0, 2]], target_A=8.32, composition="Mg2")
    root = tmp_path / "campaign"
    initialize_campaign(qha.path, root, temperatures_K=[300.0, 600.0])

    assert run_task(root, "npt", 0)["failed_states"] == 0

    assert len(runs.calls) == 2
    for call in runs.calls:
        assert call.config["npt"]["mode"] == "hexagonal"
        assert len(call.atoms) == 64
        assert set(call.atoms.arrays["fl_spring_group"].tolist()) == {1}
        supercell = call.source["npt_supercell"]
        assert supercell["source"] == "symmetry-aligned-conventional"
        assert supercell["diagonal_repeats"] == [4, 4, 2]
        assert supercell["primitive_cell_count"] == 32

    capped = tmp_path / "capped"
    initialize_campaign(qha.path, capped, temperatures_K=[300.0], maximum_supercell_atoms=32)
    assert run_task(capped, "npt", 0)["failed_states"] == 0
    rejection = _states(capped, "mp-hcp")[temperature_key(300.0)]["npt"]["rejection"]
    assert rejection["reason"] == "supercell-atom-cap"
    assert rejection["diagnostics"]["required_supercell_atoms"] == 64


def test_relaxation_runs_once_per_material(qha: QHADataset, runs: FakeRuns, tmp_path: Path) -> None:
    qha.add("mp-1")
    root = tmp_path / "campaign"
    initialize_campaign(qha.path, root, temperatures_K=[300.0, 600.0])
    # Failed states run again.
    runs.errors["npt"] = RuntimeError("transient failure")
    assert run_task(root, "npt", 0)["failed_states"] == 2
    del runs.errors["npt"]
    assert run_task(root, "npt", 0)["failed_states"] == 0

    assert runs.relaxations == [({LABELS[3]: 0.01, LABELS[2]: 0.0}, {})]
    assert runs.closed == 1
    positions = [call.atoms.positions[0].tolist() for call in runs.calls]
    np.testing.assert_allclose(positions, [[0.202, 0.0, 0.0], [0.2, 0.0, 0.0]] * 2)
    metadata, payloads = read_material_bundle(material_bundle_path(root, "mp-1"))
    relaxation = metadata["pre_npt_relaxation"]
    assert relaxation["status"] == "complete"
    assert set(relaxation["references"]) == {LABELS[2], LABELS[3]}
    assert payload_bytes(payloads, relaxation["payloads"][relaxation["center"]]).startswith(b"1\n")


def test_unconverged_relaxation_rejects_the_material_once(campaign: Path, runs: FakeRuns) -> None:
    runs.errors["relax"] = RelaxationConvergenceError("center", {"converged": False, "chunk_count": 4})

    for _ in range(2):
        result = run_task(campaign, "npt", 0)
        assert (result["completed_states"], result["failed_states"]) == (1, 0)

    assert (len(runs.relaxations), len(runs.calls)) == (1, 0)
    state = _states(campaign)[temperature_key(300.0)]
    assert state["npt"]["status"] == "rejected"
    assert state["npt"]["gate"]["failure_reasons"] == ["pre-npt-relaxation-nonconvergence"]


def test_failed_relaxation_is_retried(campaign: Path, runs: FakeRuns) -> None:
    runs.errors["relax"] = RuntimeError("transient GPU error")
    failed = run_task(campaign, "npt", 0)
    assert (failed["failed_states"], failed["failures"][0]["stage"]) == (1, "pre-npt-relaxation")
    assert _states(campaign)[temperature_key(300.0)]["npt"]["status"] == "failed"

    del runs.errors["relax"]
    assert run_task(campaign, "npt", 0)["failed_states"] == 0

    assert len(runs.relaxations) == 2
    assert _states(campaign)[temperature_key(300.0)]["npt"]["status"] == "passed"


def test_relaxation_calculator_accepts_a_weights_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import tips.microuma.native as native_module

    weights = tmp_path / "model.weights.bin"
    core = tmp_path / "libmicrouma_md_native.so"
    weights.touch()
    core.touch()
    monkeypatch.setattr(native_module, "NativeMicroUMACalculator", lambda **arguments: arguments)
    monkeypatch.setenv("MICROUMA_CORE_LIBRARY", str(core))

    arguments = campaign_relaxation._make_pre_npt_calculator(str(weights))

    assert (arguments["core_path"], arguments["weights_path"]) == (core.resolve(), weights.resolve())


def test_relaxation_that_gains_a_translation_is_rejected() -> None:
    atoms = Atoms("Si2", scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5]], cell=[5] * 3, pbc=True)
    orbits = {
        "base_cell_atom_spring_group_ids": [1, 2],
        "base_cell_atomic_numbers": [14, 14],
        "translation_multiplicity": 1,
    }
    task = {"mpid": "mp-test", "source": {"symmetry_orbits": orbits}}

    with pytest.raises(RelaxationConvergenceError) as caught:
        campaign_relaxation._relaxed_orbit_metadata({"center": atoms}, task, 1.0e-3)

    assert caught.value.label == "center"
    assert caught.value.diagnostics["reason"] == "translation-multiplicity-changed"


def test_spring_groups_follow_the_atoms_into_the_fl_reference(qha: QHADataset, runs: FakeRuns, tmp_path: Path) -> None:
    triclinic = Atoms(
        "Si3",
        scaled_positions=[[0.03, 0.11, 0.19], [0.29, 0.37, 0.43], [0.61, 0.73, 0.89]],
        cell=[[4.1, 0.0, 0.0], [0.7, 5.2, 0.0], [0.3, 0.9, 6.4]],
        pbc=True,
    )
    qha.add("mp-1", triclinic)
    root = tmp_path / "campaign"
    initialize_campaign(qha.path, root, temperatures_K=[300.0], symmetry_tolerance_A=5.0e-4)
    symmetry = _tasks(root)[0]["source"]["symmetry_orbits"]
    assert symmetry["space_group_number"] == 1
    assert symmetry["base_cell_atom_spring_group_ids"] == [1, 2, 3]
    assert symmetry["symmetry_selection"]["selected_tolerance_A"] == 5.0e-4

    run_task(root, "npt", 0)
    collect_npt(root)
    run_task(root, "fl", 0)

    triclinic.new_array("fl_spring_group", np.asarray([1, 2, 3]))
    expected = make_supercell(triclinic, np.asarray(SUPERCELL).T).arrays["fl_spring_group"]
    assert [call.stage for call in runs.calls] == ["npt", "fl"]
    for call in runs.calls:
        np.testing.assert_array_equal(call.atoms.arrays["fl_spring_group"], expected)


def test_nonprimitive_base_cell_gives_the_primitive_volume(qha: QHADataset, runs: FakeRuns, tmp_path: Path) -> None:
    qha.add("mp-1", SILICON.repeat((2, 1, 1)))
    root = tmp_path / "campaign"
    initialize_campaign(qha.path, root, temperatures_K=[600.0])
    symmetry = _tasks(root)[0]["source"]["symmetry_orbits"]
    assert (symmetry["base_cell_atom_count"], symmetry["primitive_atom_count"]) == (2, 1)

    assert run_task(root, "npt", 0)["failed_states"] == 0

    (call,) = runs.calls
    assert call.config["primitive_cell_volume_A3"] == pytest.approx(125.0)
    assert call.source["base_cell_volume_A3"] == pytest.approx(250.0)
    assert call.source["translation_multiplicity"] == 2


def test_stage_timesteps_are_capped_for_hydrogen(qha: QHADataset, runs: FakeRuns, tmp_path: Path) -> None:
    qha.add("mp-heavy", composition="Hf1 Hg2 O3")
    qha.add("mp-hydride", composition="Ca1 H2 O2")
    root = tmp_path / "campaign"
    steps = {"npt_timestep_fs": 2.0, "hydrogen_timestep_fs": 1.0, "npt_equilibration_ps": 10.0}
    initialize_campaign(qha.path, root, temperatures_K=[300.0], fl_langevin_gjf=True, **steps)
    for stage in ("npt", "fl"):
        assert run_task(root, stage, 0, batch_size=2)["failed_states"] == 0
        if stage == "npt":
            collect_npt(root)

    npt, hydrogen_npt, fl, _ = (call.config for call in runs.calls)
    # Site averages use one sample per 0.1 ps in every stage.
    assert (npt["timestep_fs"], npt["npt"]["sample_stride"], npt["npt"]["equilibration_steps"]) == (2.0, 50, 5000)
    assert (hydrogen_npt["timestep_fs"], hydrogen_npt["npt"]["sample_stride"]) == (1.0, 100)
    assert (fl["timestep_fs"], fl["calibration"]["sample_stride"], fl["switching_steps"]) == (1.0, 100, 30_000)
    assert fl["langevin_gjf"] is True
    assert "langevin_gjf" not in npt


def test_formula_seeds_give_polymorphs_the_same_temperatures() -> None:
    assert [_reduced_formula(name) for name in ("Al1 Co3 C1", "Ca1 H2 O2", "Si2 O4")] == ["AlCCo3", "CaH2O2", "O2Si"]
    quartz = {"mpid": "mp-1", "composition": "Si2 O4", "melting_point_value": 1800.0}
    cristobalite = {"mpid": "mp-2", "composition": "Si1 O2", "melting_point_value": 1800.0}

    def draw(row: dict, **options: object) -> list[float]:
        return _temperature_values(row, temperatures_K=None, temperature_fractions=None, base_seed=7, **options)

    by_formula = [draw(row, melting_point_factor=1.2, seed_by_formula=True) for row in (quartz, cristobalite)]
    by_mpid = [draw(row, melting_point_factor=1.2) for row in (quartz, cristobalite)]

    assert by_formula[0] == by_formula[1]
    assert by_mpid[0] != by_mpid[1]
    assert 100.0 <= min(by_formula[0]) and max(by_formula[0]) <= 1.2 * 1800.0
    # The same draws on [100 K, Tm + 500 K] are higher in every stratum.
    assert all(high > low for high, low in zip(draw(quartz), by_mpid[0], strict=True))


def test_pressure_campaign_shares_temperatures_with_the_zero_pressure_one(qha: QHADataset, tmp_path: Path) -> None:
    qha.add("mp-a")
    qha.add("mp-b", composition="Si2")
    qha.add("mp-cold", melting_point_value=100.0)
    options = {"melting_point_factor": 1.2, "seed_by_formula": True}

    initialize_campaign(qha.path, tmp_path / "zero", **options)
    initialize_campaign(qha.path, tmp_path / "pressure", pressure_range_GPa=(0.0, 40.0), **options)

    zero, pressure = (_tasks(tmp_path / name) for name in ("zero", "pressure"))
    # mp-cold melts below the 100 K minimum.
    assert [task["mpid"] for task in zero] == [task["mpid"] for task in pressure] == ["mp-a", "mp-b"]
    temperatures = [_condition_values(task, "temperature_K") for task in (*zero, *pressure)]
    assert all(values == temperatures[0] for values in temperatures)
    assert max(temperatures[0]) <= 1.2 * 1000.0
    assert _condition_values(pressure[0], "pressure_GPa") == _condition_values(pressure[1], "pressure_GPa")
    # A shard never divides a formula.
    shard = (_formula_shard("Si", 2), 2)
    campaign = initialize_campaign(qha.path, tmp_path / "shard", formula_shard=shard, **options)
    assert campaign["npt_material_tasks"] == 2


def test_state_list_sets_the_states_of_each_material(qha: QHADataset, tmp_path: Path) -> None:
    for mpid in ("mp-a", "mp-b", "mp-c"):
        qha.add(mpid)

    def initialize(name: str, *states: tuple) -> dict:
        path = tmp_path / f"{name}.jsonl"
        fields = ("mpid", "temperature_K", "pressure_GPa")
        path.write_text(
            "".join(json.dumps(dict(zip(fields, state, strict=False))) + "\n" for state in states), encoding="utf-8"
        )
        return initialize_campaign(qha.path, tmp_path / name, state_list=path)

    zero = initialize("zero", ("mp-c", 900.0), ("mp-a", 610.5), ("mp-a", 300.25), ("mp-c", 450.0))

    assert (zero["npt_material_tasks"], zero["npt_state_tasks"]) == (2, 4)
    assert zero["settings"]["target_pressure_GPa"] == 0.0
    tasks = _tasks(tmp_path / "zero")
    # Materials in dataset order with sorted temperatures.
    assert [(task["mpid"], _condition_values(task, "temperature_K")) for task in tasks] == [
        ("mp-a", [300.25, 610.5]),
        ("mp-c", [450.0, 900.0]),
    ]
    seeds = [seed for task in tasks for seed in _condition_values(task, "base_seed")]
    assert seeds == [1_000_003 + 997 * index for index in range(4)]

    pressured = initialize("pressured", ("mp-b", 500.0, 12.5), ("mp-b", 300.0, 3.25))

    assert pressured["settings"]["target_pressure_GPa"] is None
    (task,) = _tasks(tmp_path / "pressured")
    assert _condition_values(task, "temperature_K") == [300.0, 500.0]
    assert _condition_values(task, "pressure_GPa") == [3.25, 12.5]
    archive = _read_archive(qha.path, "qha", 0, int(qha.rows[0]["qha_length"]))
    assert task["conditions"][0]["warm_start"] == _warm_start(archive, 300.0, 3.25)

    with pytest.raises(DatasetCampaignError, match="only 0 were selected"):
        initialize("missing", ("mp-z", 300.0))


def test_materials_are_filtered_only_on_request(qha: QHADataset, tmp_path: Path) -> None:
    qha.add("mp-stable")
    qha.add("mp-unstable", center_class="unstable")
    qha.add("mp-unavailable", qha=False)

    def select(**filters: object) -> list[str]:
        root = tmp_path / "-".join(["campaign", *filters])
        initialize_campaign(qha.path, root, temperatures_K=[300.0], **filters)
        return [task["mpid"] for task in _tasks(root)]

    assert select() == ["mp-stable", "mp-unstable", "mp-unavailable"]
    assert select(require_qha=True) == ["mp-stable", "mp-unstable"]
    assert select(require_stable_center=True) == ["mp-stable", "mp-unavailable"]
    assert select(require_qha=True, require_stable_center=True) == ["mp-stable"]
    assert select(limit=2) == ["mp-stable", "mp-unstable"]
    assert select(material_ids=["mp-unstable"]) == ["mp-unstable"]


def test_tasks_run_by_index_batch_and_shard(qha: QHADataset, runs: FakeRuns, tmp_path: Path) -> None:
    for index in range(1, 6):
        qha.add(f"mp-{index}")
    root = tmp_path / "campaign"
    initialize_campaign(qha.path, root, temperatures_K=[300.0])

    batch = run_task(root, "npt", 3, batch_size=8)
    assert (batch["material_tasks"], batch["completed_states"]) == (2, 2)
    assert [call.source["mpid"] for call in runs.calls] == ["mp-4", "mp-5"]

    runs.calls.clear()
    shard = run_shard(root, "npt", 1, 2)
    assert (shard["material_tasks"], shard["completed_states"]) == (2, 2)
    # Task 3 (mp-4) is complete already.
    assert [call.source["mpid"] for call in runs.calls] == ["mp-2"]
    with pytest.raises(DatasetCampaignError, match="outside the npt manifest"):
        run_task(root, "npt", 5)


def test_npt_runs_without_a_bundle_are_gated_and_continued(
    qha: QHADataset, runs: FakeRuns, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MICROUMA_RUNTIME_ROOT")
    qha.add("mp-1")
    root = tmp_path / "campaign"
    initialize_campaign(qha.path, root, temperatures_K=[300.0, 600.0])
    structure = tmp_path / "structure.extxyz"
    write(structure, SILICON)
    traces = ((5.0, 5.0, 5.001, 5.001), (5.0, 5.0, 5.1, 5.1))
    for condition, lengths in zip(_tasks(root)[0]["conditions"], traces, strict=True):
        state = root / condition["relative_directory"]
        directory = state / "run" / "01-npt"
        _write_cell_trace(directory / "cell_samples.dat", lengths)
        config = {"structure": str(structure), "primitive_cell_volume_A3": 125.0, **condition}
        stage = {"status": "complete", "result": _npt_result()}
        files = {
            state / "config.json": config,
            directory / "result.json": _npt_result(),
            directory / "stage.json": stage,
        }
        for path, value in files.items():
            path.write_text(json.dumps(value), encoding="utf-8")

    summary = collect_npt(root)

    assert (summary["total_states"], summary["passed_states"], summary["rejected_states"]) == (2, 1, 1)
    assert _condition_values(_tasks(root, "fl")[0], "temperature_K") == [300.0]
    accepted, rejected = _ledger(root, "npt-gate.jsonl")
    assert (accepted["status"], rejected["status"]) == ("passed", "rejected")
    assert "volume-block-drift" in rejected["gate"]["failure_reasons"]
    assert run_task(root, "fl", 0)["completed_states"] == 1
    assert [(call.stage, call.config["temperature_K"]) for call in runs.calls] == [("fl", 300.0)]


def test_bundle_hands_npt_to_fl_without_a_run_tree(campaign: Path, runs: FakeRuns, tmp_path: Path) -> None:
    assert run_task(campaign, "npt", 0)["failed_states"] == 0
    assert collect_npt(campaign)["passed_states"] == 1
    assert run_task(campaign, "fl", 0)["failed_states"] == 0

    assert not (campaign / "states").exists()
    assert list((tmp_path / "runtime").iterdir()) == []
    metadata, payloads = read_material_bundle(material_bundle_path(campaign, "mp-1"))
    state = metadata["states"][temperature_key(300.0)]
    assert (state["npt"]["status"], state["fl"]["status"]) == ("passed", "complete")
    assert state["fl"]["calibration"] == {"spring_constants_eV_A2": {"Si@orbit-0001": 1.5}}
    assert "sha256" not in json.dumps(metadata)
    assert payload_bytes(payloads, state["payloads"]["final_npt_snapshot_lammps"]) == b"terminal snapshot\n"
    assert payload_bytes(payloads, state["payloads"]["fl_reference_extxyz"]).startswith(b"2\n")
    npt, fl = (call.config for call in runs.calls)
    assert (npt["cell_mode"], fl["cell_mode"]) == ("npt", "fixed")
    assert "npt" not in fl
    assert fl["calibration"]["tolerated_shifted_atoms"] == 2
    assert collect_fl(campaign)["complete_states"] == 1


def test_dissipation_limit_applies_to_retained_results(campaign: Path, runs: FakeRuns, qha: QHADataset) -> None:
    # 0.006 eV in the cell of two atoms is 3 meV/atom, above the default limit of 2 meV/atom.
    runs.dissipation_eV = 0.006
    run_task(campaign, "npt", 0)
    collect_npt(campaign)
    for _ in range(2):
        assert run_task(campaign, "fl", 0)["failed_states"] == 0

    assert [call.stage for call in runs.calls] == ["npt", "fl"]
    fl = _states(campaign)[temperature_key(300.0)]["fl"]
    assert (fl["status"], fl["rejection"]["reason"]) == ("rejected", "fl-dissipation")
    assert fl["rejection"]["diagnostics"] == {
        "mean_dissipation_meV_per_atom": pytest.approx(3.0),
        "maximum_dissipation_meV_per_atom": 2.0,
    }
    assert fl["result"]["work"]["dissipation_eV"]["mean"] == 0.006
    assert collect_fl(campaign)["rejected_states"] == 1

    # A new limit changes the collected results and leaves the bundle as it is.
    gate = {"maximum_dissipation_meV_per_atom": 3.5}
    _edit_campaign(campaign, fl_gate=gate)
    assert collect_fl(campaign)["complete_states"] == 1
    (record,) = _ledger(campaign, "fl-results.jsonl")
    assert record["dissipation_eV"]["mean"] == 0.006
    assert record["canonical_gibbs_eV_per_atom"]["mean"] == -4.2
    assert _states(campaign)[temperature_key(300.0)]["fl"] == fl
    resumed = initialize_campaign(qha.path, campaign, temperatures_K=[300.0])
    assert resumed["settings"]["fl_gate"] == gate


def test_campaign_without_an_fl_gate_accepts_any_dissipation(campaign: Path, runs: FakeRuns) -> None:
    _edit_campaign(campaign, fl_gate=None)
    runs.dissipation_eV = 0.006

    run_task(campaign, "npt", 0)
    collect_npt(campaign)
    run_task(campaign, "fl", 0)

    assert _states(campaign)[temperature_key(300.0)]["fl"]["status"] == "complete"
    assert collect_fl(campaign)["complete_states"] == 1
    assert "tolerated_shifted_atoms" not in runs.calls[-1].config["calibration"]


def test_reopen_fl_reopens_the_calibration_rejections_that_are_tolerated(qha: QHADataset, tmp_path: Path) -> None:
    qha.add("mp-1")
    root = tmp_path / "campaign"
    initialize_campaign(qha.path, root, temperatures_K=[300.0, 600.0, 900.0])
    # One atom just past the limit at 300 K, three atoms at 600 K, and a lost site at 900 K.
    recorded = {300.0: (0, 1, 0.33), 600.0: (0, 3, 0.33), 900.0: (1, 0, 0.1)}
    for temperature, (lost, shifted, largest) in recorded.items():
        diagnostics = {
            "site_identity_lost_atom_count": lost,
            "shifted_atom_count": shifted,
            "maximum_mean_site_displacement_A": largest,
        }
        rejection = {"reason": "calibration-site-instability", "diagnostics": diagnostics}
        _put(root, temperature, {**RETAINED, "fl": {"status": "rejected", "rejection": rejection}})
    assert collect_npt(root)["passed_states"] == 3

    summary = reopen_fl(root)

    assert (summary["reopened_states"], summary["reopened_material_tasks"]) == (1, 1)
    states = _states(root)
    assert "fl" not in states[temperature_key(300.0)]
    assert states[temperature_key(300.0)]["npt"]["status"] == "passed"
    assert states[temperature_key(600.0)]["fl"]["status"] == "rejected"
    assert states[temperature_key(900.0)]["fl"]["status"] == "rejected"
    assert collect_fl(root)["pending_states"] == 1


@pytest.mark.parametrize(
    ("stage", "error"),
    [
        ("npt", NPTScientificRejection("volume-runaway", "the volume doubled", diagnostics={"observed": 2.4})),
        ("fl", FLScientificRejection("switching-site-identity-loss", "one atom", diagnostics={"observed": 1})),
    ],
)
def test_rejections_are_kept_and_not_retried(campaign: Path, runs: FakeRuns, stage: str, error: Exception) -> None:
    if stage == "fl":
        _put(campaign, 300.0, RETAINED, fl_reference_extxyz=_atoms_to_extxyz_bytes(SILICON))
        collect_npt(campaign)
    runs.errors[stage] = error

    for _ in range(2):
        result = run_task(campaign, stage, 0)
        assert (result["completed_states"], result["failed_states"]) == (1, 0)

    assert len(runs.calls) == 1
    record = _states(campaign)[temperature_key(300.0)][stage]
    assert record["status"] == "rejected"
    assert record["rejection"] == error.to_dict()
    if stage == "npt":
        assert record["gate"] == {"passed": False, "failure_reasons": ["volume-runaway"]}
        assert collect_npt(campaign)["rejected_states"] == 1
        assert manifest_count(campaign, "fl") == 0
    else:
        summary = collect_fl(campaign)
        assert summary["format"] == CAMPAIGN_FORMAT
        assert (summary["total_states"], summary["rejected_states"]) == (1, 1)
        assert _ledger(campaign, "fl-results.jsonl")[0]["rejection"] == error.to_dict()


@pytest.mark.parametrize(
    ("record", "counts"),
    [
        ({"result.json": _npt_result()}, "1 pending and 0 failed"),
        ({"stage.json": {"status": "running"}}, "0 pending and 1 failed"),
        (None, "0 pending and 1 failed"),
    ],
    ids=["no-stage-record", "interrupted", "failed-in-bundle"],
)
def test_incomplete_npt_blocks_the_fl_tasks(campaign: Path, record: dict | None, counts: str) -> None:
    if record is None:
        _put(campaign, 300.0, {"npt": {"status": "failed", "error": {"message": "interrupted"}}})
    else:
        stage = campaign / _tasks(campaign)[0]["conditions"][0]["relative_directory"] / "run" / "01-npt"
        stage.mkdir(parents=True)
        for name, value in record.items():
            (stage / name).write_text(json.dumps(value), encoding="utf-8")

    with pytest.raises(DatasetCampaignError, match=counts):
        collect_npt(campaign)

    assert not list((campaign / "manifests").glob("fl-tasks*"))
    with pytest.raises(DatasetCampaignError, match="NPT gate is incomplete"):
        manifest_count(campaign, "fl")
    if record is None:
        # A state that still fails after retries can be left out.
        assert collect_npt(campaign, allow_failed=True)["failed_states"] == 1
        assert manifest_count(campaign, "fl") == 0


@pytest.mark.parametrize(
    ("mode", "lengths", "xy", "result", "reasons"),
    [
        ("iso", (5.0,) * 4, 0.0, {}, []),
        ("iso", (5.0,) * 4, 0.0, {"lost": 1}, ["site-identity"]),
        ("iso", (5.0,) * 4, 0.0, {"mean_shift": 0.25}, []),
        ("iso", (5.0,) * 4, 0.0, {"mean_shift": 0.31}, ["mean-site-shift"]),
        ("iso", (5.0, 5.0, 5.1, 5.1), 0.0, {}, ["volume-block-drift", "strain-block-drift"]),
        # A shear of 0.4% gives a Kelvin strain of 0.4% / sqrt(2), above the limit of 0.2%.
        ("tri", (5.0,) * 4, 0.02, {}, ["strain-block-drift"]),
        ("tri", (5.0,) * 4, 0.01, {}, []),
        # The isotropic barostat does not move the shear.
        ("iso", (5.0,) * 4, 0.02, {}, []),
    ],
)
def test_npt_gate(tmp_path: Path, mode: str, lengths: tuple, xy: float, result: dict, reasons: list[str]) -> None:
    trace = tmp_path / "cell_samples.dat"
    _write_cell_trace(trace, lengths, (0.0, 0.0, xy, xy))

    gate = assess_npt(_npt_result(**result), trace, mode=mode)

    assert gate["failure_reasons"] == reasons
    assert gate["passed"] is (not reasons)
    if mode == "tri":
        strain = gate["maximum_active_hencky_strain_block_difference"]
        assert strain == pytest.approx(xy / 5.0 / np.sqrt(2.0), rel=1.0e-3)


def test_npt_gate_compares_mean_volumes(tmp_path: Path) -> None:
    trace = tmp_path / "cell_samples.dat"
    # Volumes 1 and 27, and twice their mean.
    _write_cell_trace(trace, (1.0, 3.0, 14.0 ** (1.0 / 3.0), 14.0 ** (1.0 / 3.0)))

    gate = assess_npt(_npt_result(), trace, mode="iso", maximum_strain_block_difference=1.0)

    assert gate["volume_block_difference_fraction"] == pytest.approx(0.0, abs=1.0e-8)
    assert gate["passed"] is True


def test_default_temperatures_are_reproducible_and_stratified(qha: QHADataset, tmp_path: Path) -> None:
    qha.add("mp-1")
    qha.add("mp-2")
    for name in ("first", "second"):
        assert initialize_campaign(qha.path, tmp_path / name, base_seed=12345)["npt_state_tasks"] == 10

    tasks = _tasks(tmp_path / "first")
    temperatures = [_condition_values(task, "temperature_K") for task in tasks]
    # Tm = 1000 K gives five strata on [100, 1500] K.
    for index, temperature in enumerate(temperatures[0]):
        assert 100.0 + index * 280.0 <= temperature < 100.0 + (index + 1) * 280.0
    assert temperatures[0] != temperatures[1]
    assert _tasks(tmp_path / "second") == tasks


def test_pressure_range_draws_one_stratified_pressure_per_state(qha: QHADataset, tmp_path: Path) -> None:
    qha.add("mp-1")
    qha.add("mp-2")
    initialize_campaign(qha.path, tmp_path / "zero", base_seed=12345)
    for name in ("first", "second"):
        initialize_campaign(qha.path, tmp_path / name, base_seed=12345, pressure_range_GPa=(0.0, 40.0))

    zero, first, second = (_tasks(tmp_path / name) for name in ("zero", "first", "second"))
    assert first == second
    assert _condition_values(first[0], "temperature_K") == _condition_values(zero[0], "temperature_K")
    assert not any("pressure_GPa" in condition for condition in zero[0]["conditions"])
    pressures = _condition_values(first[0], "pressure_GPa")
    for index, pressure in enumerate(sorted(pressures)):
        assert 8.0 * index <= pressure < 8.0 * (index + 1)
        assert pressure == round(pressure, 3)
    assert pressures != _condition_values(first[1], "pressure_GPa")


def test_warm_start_minimizes_f_plus_pv() -> None:
    qha = {
        "temperatures_K": np.asarray([300.0]),
        "linear_strain": STRAINS,
        "volume_A3_per_atom": np.asarray([10.0, 11.0, 12.0, 13.0, 14.0]),
        "energy_ev_per_atom": np.zeros(5),
        "free_energy_ev_per_atom": np.asarray([[1.0, 0.3, 0.1, 0.0, 0.2]]),
    }

    strains = [_warm_start(qha, 300.0, pressure)["selected_linear_strain"] for pressure in (0.0, 20.0, 40.0)]
    assert strains == [0.01, 0.0, -0.01]
    # At the boundary, the center is relaxed at the pressure instead.
    assert _warm_start(qha, 300.0, 200.0) == {
        "source": "qha-boundary-fallback-center-at-pressure",
        "qha_temperature_K": 300.0,
        "qha_discrete_minimum_linear_strain": -0.02,
        "selected_linear_strain": None,
        "selected_reference_pressure_GPa": 200.0,
        "selected_structure_label": "center_p200000MPa",
    }


def test_pressure_states_relax_and_run_at_their_pressure(qha: QHADataset, runs: FakeRuns, tmp_path: Path) -> None:
    qha.add("mp-1")
    root = tmp_path / "campaign"
    initialize_campaign(qha.path, root, temperatures_K=[300.0, 600.0], pressure_range_GPa=(0.0, 40.0))
    conditions = _tasks(root)[0]["conditions"]

    assert run_task(root, "npt", 0)["failed_states"] == 0
    collect_npt(root)
    assert run_task(root, "fl", 0)["failed_states"] == 0

    pressures = {
        _pressure_label(condition["pressure_GPa"]): condition["pressure_GPa"]
        for condition in conditions
        if condition["warm_start"]["selected_linear_strain"] is None
    }
    assert pressures
    assert [relaxed for _, relaxed in runs.relaxations] == [pressures]
    for condition, npt, fl in zip(conditions, runs.calls[:2], runs.calls[2:], strict=True):
        assert npt.config["npt"]["target_pressure_GPa"] == condition["pressure_GPa"]
        assert npt.source["pressure_GPa"] == condition["pressure_GPa"]
        # Fixed-cell FL needs the pressure for G = F + PV.
        assert fl.config["npt"] == {"target_pressure_GPa": condition["pressure_GPa"]}
        assert fl.config["report_gibbs"] is True
