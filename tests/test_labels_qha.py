"""CPU tests of the quasi-harmonic label engine (tips.labels.qha) on small fixtures."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("phonopy")
pytest.importorskip("pymatgen")

from tips.labels.qha import cli, eos, judge, phonons, structure, supercell, symmetry
from tips.labels.qha.engine import material_strain_grid
from tips.labels.qha.protocol import DEFAULT_PROTOCOL, load_floors, load_protocol

ROOT = Path(__file__).resolve().parents[1]
KB = 8.617333262e-5


@pytest.fixture(scope="module")
def copper(tmp_path_factory):
    """The engine output of fcc Cu with the EMT potential, small supercells and a coarse mesh."""
    from ase.build import bulk
    from ase.calculators.emt import EMT

    from tips.labels.qha import io
    from tips.labels.qha.calculator import ForceEvaluator
    from tips.labels.qha.engine import run_material

    class Model:
        def fresh(self):
            calc = EMT()
            return calc, ForceEvaluator(calc, 0)

        def release(self):
            pass

    protocol = load_protocol(ROOT / "configs" / "labels" / "qha.yaml")
    protocol["strain_grid"] = {"start": -0.02, "stop": 0.02, "step": 0.01}
    protocol["phonons"]["minimum_supercell_length_A"] = 8.0
    protocol["phonons"]["mesh_spacing_inv_A"] = 1.0 / 20.0
    result = run_material("Cu", bulk("Cu", "fcc", a=3.6), protocol, Model(), floor=-0.03)
    root = tmp_path_factory.mktemp("qha")
    io.write_material(root, result)
    return root, result


def test_strain_grid_and_floor_extension(tmp_path):
    base = material_strain_grid(DEFAULT_PROTOCOL, None)
    assert len(base) == 19 and base[0] == -0.12 and base[-1] == 0.06 and 0.0 in base
    assert (1 + base[0]) ** 3 == pytest.approx(0.681472) and (1 + base[-1]) ** 3 == pytest.approx(1.191016)
    pd.DataFrame({"material_id": ["mp-36"], "compression_floor": [-0.16]}).to_parquet(tmp_path / "floors.parquet")
    extended = material_strain_grid(DEFAULT_PROTOCOL, load_floors(tmp_path / "floors.parquet")["mp-36"])
    assert extended[:5] == [-0.16, -0.15, -0.14, -0.13, -0.12]
    assert material_strain_grid(DEFAULT_PROTOCOL, -0.40)[0] == -0.25


def test_even_mesh_rule():
    assert phonons.even_mesh(np.diag([3.0, 4.0, 10.0]), 1.0 / 120.0) == (40, 30, 12)


def _reference_thermal(frequencies, weights, n_atoms):
    temperatures = phonons.temperature_grid()[1:]
    w = np.broadcast_to(weights[:, None], frequencies.shape)
    positive = frequencies > 0
    energies = phonons.THZ_TO_EV * frequencies[positive]
    wt = w[positive] / (weights.sum() * n_atoms)
    zpe = float((0.5 * energies * wt).sum())
    x = energies[None, :] / (phonons.KB_EV_PER_K * temperatures[:, None])
    free = zpe + (phonons.KB_EV_PER_K * temperatures[:, None] * np.log1p(-np.exp(-x)) * wt).sum(axis=1)
    entropy = (phonons.KB_EV_PER_K * (x / np.expm1(x) - np.log1p(-np.exp(-x))) * wt).sum(axis=1)
    return zpe, free, entropy


def test_thermal_reduction_against_direct_sum():
    rng = np.random.default_rng(0)
    n_atoms, nq = 2, 50
    frequencies = rng.uniform(0.5, 12.0, size=(nq, 3 * n_atoms))
    frequencies[3, 0] = -0.01  # a non-positive mode is left out
    weights = rng.integers(1, 5, size=nq)
    qpoints = rng.uniform(0.05, 0.45, size=(nq, 3))
    batches = [(qpoints[:20], frequencies[:20], weights[:20]), (qpoints[20:], frequencies[20:], weights[20:])]
    result = phonons.reduce_thermal(batches, n_atoms, float(weights.sum()))
    zpe, free, entropy = _reference_thermal(frequencies, weights, n_atoms)
    assert result["zero_point_energy_ev_per_atom"] == pytest.approx(zpe, rel=1e-12)
    assert np.allclose(result["free_energy_ev_per_atom"][1:], free, rtol=1e-10, atol=1e-14)
    assert np.allclose(result["entropy_ev_per_atom_K"][1:], entropy, rtol=1e-10, atol=1e-16)
    assert result["negative_mode_count"] == 1 and result["minimum_frequency_thz"] == pytest.approx(-0.01)
    assert result["omitted_weight_fraction"] == pytest.approx(weights[3] / (weights.sum() * 6))
    # high-temperature limit: three classical modes per atom
    capacity = result["heat_capacity_cv_ev_per_atom_K"][-1]
    assert 2.9 * KB < capacity < 3.0 * KB


def test_thermal_reduction_removes_three_gamma_modes():
    frequencies = np.array([[0.001, -0.002, 0.0005, 5.0, 6.0, 7.0], [4.0, 4.5, 5.0, 8.0, 9.0, 10.0]])
    qpoints = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    result = phonons.reduce_thermal([(qpoints, frequencies, np.array([1, 1]))], 2, 2.0)
    assert result["gamma_sampled"] and result["negative_mode_count"] == 0
    assert result["integrated_mode_count_per_atom"] == pytest.approx(9 / 4)


def test_fit_domain():
    grid = [-0.03, -0.02, -0.01, 0.0, 0.01, 0.02]
    classes = {-0.03: "unresolved", -0.02: "stable", -0.01: "stable", 0.0: "stable", 0.01: "stable", 0.02: "stable"}
    domain = judge.fit_domain(grid, classes)
    assert domain["fit_eligible"] and domain["selected_linear_strain"] == [-0.02, -0.01, 0.0, 0.01, 0.02]
    assert domain["first_blocking_node_by_arm"]["compression"] == {"linear_strain": -0.03, "node_class": "unresolved"}
    classes[0.01] = "unresolved"
    assert judge.fit_domain(grid, classes)["selected_node_count"] == 3
    assert judge.fit_domain(grid, classes)["outcome"] == "fewer_than_four_center_connected_stable_volumes"
    classes.pop(0.0)
    assert judge.fit_domain(grid, classes)["outcome"] == "center_missing_qha_ineligible"


def _qc(**values):
    qc = {
        "raw_translational_max_abs_eV_A2": 1e-4,
        "traditional_translational_max_abs_eV_A2": 1e-13,
        "correction_max_abs_eV_A2": 0.01,
        "correction_rms_eV_A2": 0.001,
        "correction_relative_rms": 0.01,
        "traditional_closest_three_Gamma_max_abs_thz": 1e-5,
    }
    qc.update(values)
    return qc


def test_relative_asr_rule():
    node = {"node_class": 0, "strict_asr_passes": True, "minimum_frequency_THz": 0.2, "omitted_weight_fraction": 0.0,
            "within_frequency_tolerance": True}
    # an absolute correction above 0.1 eV/A^2 that is small relative to the force constants is stable
    assert judge.relative_asr_class({**node, "qc": _qc(correction_max_abs_eV_A2=0.3, correction_rms_eV_A2=0.02,
                                                         correction_relative_rms=0.02)}) == judge.STABLE
    assert judge.relative_asr_class({**node, "qc": _qc(correction_max_abs_eV_A2=0.6, correction_rms_eV_A2=0.02,
                                                         correction_relative_rms=0.02)}) == judge.UNRESOLVED
    assert judge.relative_asr_class({**node, "qc": _qc(correction_relative_rms=0.03)}) == judge.UNRESOLVED
    assert judge.relative_asr_class({**node, "qc": _qc(traditional_translational_max_abs_eV_A2=5e-12)}) == judge.STABLE
    marginal = {**node, "qc": _qc(), "minimum_frequency_THz": -0.1, "within_frequency_tolerance": False}
    assert judge.relative_asr_class({**marginal, "omitted_weight_fraction": 0.002}) == judge.STABLE
    assert judge.relative_asr_class({**marginal, "omitted_weight_fraction": 0.004}) == judge.UNRESOLVED
    assert judge.relative_asr_class({**marginal, "minimum_frequency_THz": -0.5, "omitted_weight_fraction": 0.0}) == judge.UNRESOLVED
    assert judge.relative_asr_class({"node_class": judge.SKIPPED}) == judge.SKIPPED


def test_symmetry_tolerance_containment_and_relation():
    from ase.build import bulk

    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    choice = symmetry.select_symmetry_tolerance(atoms)
    assert choice["symprec_A"] == 1e-3 and choice["spacegroup"] == 225 and choice["operation_count"] == 192
    template, pinned = symmetry.pinned_symmetry(atoms, choice["symprec_A"])
    payload = symmetry.pinned_operation_set(pinned, choice["symprec_A"])
    key = symmetry.identity_key(symmetry.canonical_identity(atoms, choice["symprec_A"]))
    evidence = symmetry.phase_evidence(template, key, payload, choice["symprec_A"])
    assert evidence["matches_pinned_identity"] and evidence["operation_set_containment"]["verified"]
    assert symmetry.phase_relation(evidence, 192) == {"status": "exact_match", "accepted": True,
                                                      "containment_verified": True, "observed_operation_count": 192}
    distorted = template.copy()
    distorted.positions[0] += [0.05, 0.0, 0.0]
    lost = symmetry.phase_evidence(distorted, key, payload, choice["symprec_A"])
    assert not lost["operation_set_containment"]["verified"]
    assert symmetry.phase_relation(lost, 192)["status"] == "rejected_operation_set_not_contained"


def test_supercell_selection_reaches_22_angstrom():
    cell = np.array([[0.0, 1.8, 1.8], [1.8, 0.0, 1.8], [1.8, 1.8, 0.0]])
    cells = np.asarray([cell * (1 + strain) for strain in (-0.02, 0.0, 0.02)])
    spec = supercell.specification(cells, 1, 1, 22.0, 2400)
    matrix = np.asarray(spec["phonopy_matrix"]).T
    for value in cells:
        assert np.min(supercell.face_heights(matrix @ value)) >= 22.0 - 1e-8
    assert spec["supercell_natoms"] == spec["matrix_determinant"] <= 2400


def _node(strain, valid=True, accepted=True):
    return {"strain": strain, "pair_valid": valid, "relation": {"accepted": accepted}}


def _confirmed(parent, child, child_agreed, parent_agreed, energy, internal, distinct=True):
    tolerances = {"maximum_internal_displacement_A": 0.01, "maximum_deviatoric_log_strain_norm": 0.001}
    ok = {"numerically_complete": True, "relation": {"accepted": True}, "evidence": None}
    return {
        "parent": parent, "child": child,
        "forward_comparison": {"mapping_found": True, "maximum_internal_displacement_A": internal,
                               "deviatoric_log_strain_norm": 0.02},
        "confirmation": {
            "nodes": {"forward_parent": ok, "forward_child": ok, "reverse_parent": ok, "reverse_child": ok},
            "rows": {
                "child": {"numerically_complete": True, "phase_preserved": True,
                          "comparison": {"agreed": child_agreed, "mapping_found": True}},
                "parent": {"numerically_complete": True, "phase_preserved": True,
                           "comparison": {"agreed": parent_agreed, "mapping_found": True, "energy_difference_ev_per_atom": energy,
                                          "maximum_internal_displacement_A": 0.5 if distinct else 0.0,
                                          "deviatoric_log_strain_norm": 0.0, "tolerances": tolerances}},
            },
        },
    }


def test_branch_selection_rules():
    grid = [-0.03, -0.02, -0.01, 0.0, 0.01, 0.02]
    nodes = [_node(value) for value in grid]

    def coarse(parent, child):
        return structure.coarse_decision(parent, child, _node(parent), _node(child), has_edge=True)

    # an energy-separated abrupt jump ends the branch at the parent
    terminated = structure.fixed_grid_decision(_confirmed(-0.01, -0.02, True, False, 0.01, 0.2), 1e-4, 0.01)
    assert terminated["outcome"] == "fixed_grid_energy_separated_branch_confirmed"
    decisions = [coarse(0.0, -0.01), terminated, coarse(-0.02, -0.03), coarse(0.0, 0.01), coarse(0.01, 0.02)]
    branch = structure.select_branch(nodes, decisions)
    assert branch["selected_linear_strain"] == [-0.01, 0.0, 0.01, 0.02]
    assert branch["structural_outcome"] == "partial_center_connected_span" and branch["complete"]
    # a cell-shape-only forward edge with a metastable reverse state continues
    continued = structure.fixed_grid_decision(_confirmed(-0.01, -0.02, True, False, 0.01, 0.001), 1e-4, 0.01)
    assert continued["outcome"] == "fixed_grid_forward_cell_shape_continuation_with_reverse_metastability"
    # an ambiguous reverse check is pending: the branch ends one grid node inside the parent
    pending = structure.fixed_grid_decision(_confirmed(-0.02, -0.03, False, False, 0.0, 0.2), 1e-4, 0.01)
    assert pending["termination"]["status"] == "pending"
    decisions = [coarse(0.0, -0.01), coarse(-0.01, -0.02), pending, coarse(0.0, 0.01), coarse(0.01, 0.02)]
    branch = structure.select_branch(nodes, decisions)
    assert branch["selected_linear_strain"] == [-0.01, 0.0, 0.01, 0.02]
    assert branch["structural_outcome"] == "unresolved_structural_interval"
    # a failed relaxation inside the branch fails the material
    nodes[-1] = _node(0.02, valid=False)
    decisions = [coarse(0.0, -0.01), coarse(-0.01, -0.02), coarse(-0.02, -0.03), coarse(0.0, 0.01),
                 structure.coarse_decision(0.01, 0.02, _node(0.01), nodes[-1], has_edge=False)]
    branch = structure.select_branch(nodes, decisions)
    assert not branch["complete"] and branch["structural_outcome"] == "execution_failure"


def test_branch_decisions_on_recorded_evidence():
    cases = json.loads((ROOT / "tests" / "data" / "qha_branch_cases.json").read_text())
    for material, case in cases.items():
        pinned = int(case["pinned_operation_count"])
        nodes = [{"strain": node["strain"], "pair_valid": node["pair_valid"], "evidence": node["evidence"],
                  "relation": symmetry.phase_relation(node["evidence"], pinned)} for node in case["nodes"]]
        by_strain = {node["strain"]: node for node in nodes}
        decisions = []
        for edge in case["edges"]:
            if "rows" not in edge:
                decisions.append(structure.coarse_decision(edge["parent"], edge["child"], by_strain[edge["parent"]],
                                                           by_strain[edge["child"]], has_edge=edge["has_edge"]))
                continue
            confirmation_nodes = {
                key: {**value, "relation": symmetry.phase_relation(value["evidence"], pinned)}
                for key, value in edge["nodes"].items()
            }
            rows = {
                end: {**edge["rows"][end], "phase_preserved": bool(confirmation_nodes[f"forward_{end}"]["relation"]["accepted"]
                                                                     and confirmation_nodes[f"reverse_{end}"]["relation"]["accepted"])}
                for end in ("parent", "child")
            }
            decisions.append(structure.fixed_grid_decision(
                {"parent": edge["parent"], "child": edge["child"], "forward_comparison": edge["forward_comparison"],
                 "confirmation": {"nodes": confirmation_nodes, "rows": rows}}, 1e-4, 0.01))
        branch = structure.select_branch(nodes, decisions)
        expected = case["expected"]
        assert [row["outcome"] for row in decisions] == expected["outcomes"], material
        assert branch["selected_linear_strain"] == expected["selected"], material
        assert branch["structural_outcome"] == expected["structural_outcome"], material
        assert branch["complete"] == expected["complete"], material


def test_vinet_fit_and_response():
    parameters = eos.Vinet(-5.0, 20.0, 0.6, 4.5)
    volume = np.linspace(17.0, 24.0, 11)
    fitted = eos.fit_vinet(volume, eos.vinet_energy(volume, parameters), initial=eos.initial_guess(volume, eos.vinet_energy(volume, parameters)))
    assert fitted.volume_A3_per_atom == pytest.approx(20.0, rel=1e-8)
    assert fitted.bulk_modulus_eV_per_A3 == pytest.approx(0.6, rel=1e-6)
    # a synthetic material: static Vinet plus an Einstein solid whose frequency falls with volume
    temperatures = phonons.temperature_grid()
    theta = 300.0 * (20.0 / volume) ** 1.5
    x = theta[None, :] / np.maximum(temperatures[:, None], 1e-9)
    free = np.where(temperatures[:, None] > 0, 3 * KB * (0.5 * theta[None, :] + temperatures[:, None] * np.log1p(-np.exp(-x))),
                    1.5 * KB * theta[None, :])
    entropy = np.where(temperatures[:, None] > 0, 3 * KB * (x / np.expm1(x) - np.log1p(-np.exp(-x))), 0.0)
    strain = np.cbrt(volume / 20.0) - 1.0
    strain[np.argmin(np.abs(strain))] = 0.0
    qha = eos.QHAData.from_nodes(temperatures, strain, volume, eos.vinet_energy(volume, parameters), free, entropy)
    rows = eos.material_outputs(eos.label_nodes(qha), [300.0, 1000.0], [0.0, 10.0], reference_energy=-5.0)
    by = {(row["statistics"], row["temperature_K"], row["pressure_GPa"]): row for row in rows}
    cold, hot = by[("qh", 300.0, 0.0)], by[("qh", 1000.0, 0.0)]
    assert cold["volume_A3_per_atom"] < hot["volume_A3_per_atom"]  # thermal expansion
    assert hot["thermal_expansion_1_per_K"] > 0 and hot["heat_capacity_cp_eV_per_atom_K"] > 2.9 * KB
    assert by[("qh", 300.0, 10.0)]["volume_A3_per_atom"] < cold["volume_A3_per_atom"]
    assert by[("ch", 1000.0, 0.0)]["gibbs_residual_eV_per_atom"] < hot["gibbs_residual_eV_per_atom"]
    assert math.isfinite(cold["bulk_modulus_GPa"]) and cold["bulk_modulus_GPa"] < 0.6 * eos.GPA_PER_EV_A3


def test_reverse_check_of_an_edge():
    from ase import Atoms
    from ase.calculators.emt import EMT

    # the free coordinates and the cell shape of this cell depend on the volume
    atoms = Atoms("Cu2Au", scaled_positions=[[0, 0, 0.01], [0.5, 0.5, 0.36], [0, 0, 0.66]],
                  cell=[2.7, 2.8, 6.6], pbc=True)
    settings = copy.deepcopy(DEFAULT_PROTOCOL["structure"])
    settings["volume_path"]["adaptive_trigger"] = {"maximum_internal_displacement_A": 1e-9,
                                                   "maximum_deviatoric_log_strain_norm": 1e-9}
    route = structure.run_route(atoms, EMT(), [-0.02, 0.0, 0.02], settings)
    assert [row["outcome"] for row in route["decisions"]] == ["fixed_grid_reverse_rejoins_center_branch"] * 2
    assert route["branch"]["selected_linear_strain"] == [-0.02, 0.0, 0.02]


def test_engine_end_to_end_with_emt(copper, capsys):
    import pyarrow.parquet as pq

    root, result = copper
    record = result["material"]
    assert record["status"] == "complete", record.get("traceback")
    assert [row["linear_strain"] for row in result["nodes"]] == [-0.03, -0.02, -0.01, 0.0, 0.01, 0.02]
    assert record["structural_outcome"] == "full_center_connected_span" and record["spacegroup"] == 225
    assert all(row["node_class"] == judge.STABLE for row in result["nodes"])
    assert record["fit_domain"]["fit_eligible"] and record["fit_domain_relative_asr"]["fit_eligible"]
    energies = [row["static_energy_eV_per_atom"] for row in result["nodes"]]
    assert np.argmin(energies) == 3  # the relaxed center is the minimum

    cli.main(["collect", str(root)])
    cli.main(["outputs", str(root), "--temperatures", "300", "--pressures", "0"])
    cli.main(["pack", str(root), str(root / "qha_nodes.parquet")])
    collected, outputs, packed = map(json.loads, capsys.readouterr().out.splitlines())
    assert collected == {"materials": 1, "nodes": 6} and packed == {"materials": 1, "nodes": 6}
    assert outputs["labeled"] == 1
    states = {row["statistics"]: row for row in pq.read_table(root / "outputs.parquet").to_pylist()}
    assert states["qh"]["volume_A3_per_atom"] > result["nodes"][3]["volume_A3_per_atom"]  # thermal expansion
    exported = pq.read_table(root / "qha_nodes.parquet")
    assert exported.column("node").to_pylist() == list(range(6))
    assert exported.schema.metadata[b"temperatures_K"].decode().split(",")[:3] == ["0", "5", "10"]


def test_md_dataset_from_engine_outputs(copper, tmp_path):
    import pyarrow.parquet as pq

    from tips.fit.cache import build_spectral_nodes, build_static_nodes
    from tips.fit.cache.build_instability_labels import center_decision
    from tips.fit.cache.qha_source.archive import read_record_table
    from tips.labels.md.campaign import initialize_campaign
    from tips.labels.md.campaign_store import _load_base_cell, _read_archive, _read_indexed_records

    root, result = copper
    dataset = tmp_path / "dataset"
    (tmp_path / "melting.yaml").write_text("melting_points: {Cu: 1358.0}\n")
    cli.main(["dataset", str(root), str(dataset), "--melting-points", str(tmp_path / "melting.yaml")])

    (row,) = pq.read_table(dataset / "records.parquet").to_pylist()
    assert row["mpid"] == "Cu" and row["composition"] == "Cu1" and row["melting_point_value"] == 1358.0
    assert row["qha_available"] and row["structure_count"] == 6 and row["qha_strain_count"] == 6
    structures = _read_archive(dataset, "structures", row["structures_offset"], row["structures_length"])
    assert structures["labels"].tolist() == ["center_second", "forward_strain_m0300_second",
                                             "forward_strain_m0200_second", "forward_strain_m0100_second",
                                             "forward_strain_p0100_second", "forward_strain_p0200_second"]
    center = result["nodes"][3]
    assert np.array_equal(_load_base_cell(structures, "center_second").cell.array.ravel(), center["cell"])
    qha = _read_archive(dataset, "qha", row["qha_offset"], row["qha_length"])
    assert qha["free_energy_ev_per_atom"].shape == (801, 6) and qha["temperatures_K"][-1] == 4000.0
    assert qha["linear_strain"].tolist() == [-0.03, -0.02, -0.01, 0.0, 0.01, 0.02]
    # the static and spectral nodes and the instability labels of a training cache
    _, static = build_static_nodes.select_static_nodes(qha, center["volume_A3_per_atom"])
    _, spectral = build_spectral_nodes.select_spectral_nodes(qha, center["volume_A3_per_atom"])
    # the node at +2% strain is below the lowest pressure of the spectral nodes, -5 GPa
    assert static["compressed_nodes"] == 3 and spectral["nodes"] == 5
    assert center_decision(row["result_json"])[1] == center["minimum_frequency_THz"]
    assert len(read_record_table(dataset)) == 1

    # the MD engine initializes a campaign on the dataset
    states = tmp_path / "states.jsonl"
    states.write_text(json.dumps({"mpid": "Cu", "temperature_K": 300.0}) + "\n")
    identity = initialize_campaign(dataset, tmp_path / "campaign", state_list=states)
    assert identity["npt_material_tasks"] == 1 and identity["npt_state_tasks"] == 1
    (task,) = _read_indexed_records(tmp_path / "campaign", "npt", 0, 1)
    assert task["mpid"] == "Cu" and task["npt"]["crystal_system"] == "cubic"
    assert task["supercell_natoms"] == result["material"]["supercell"]["supercell_natoms"]
    assert task["conditions"][0]["warm_start"]["qha_temperature_K"] == 300.0
