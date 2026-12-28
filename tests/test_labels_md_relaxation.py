from __future__ import annotations

from typing import ClassVar

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from tips.labels.md import relaxation
from tips.labels.md.relaxation import (
    RelaxationConvergenceError,
    RelaxationSettings,
    relax_frenkel_ladd_references,
)


class HarmonicCellCalculator(Calculator):
    """Energy quadratic in the distance of the cell from a 3 A cube and of the atom from the origin."""

    implemented_properties: ClassVar[list[str]] = ["energy", "forces", "stress"]

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        cell_delta = atoms.cell.array - 3.0 * np.eye(3)
        stress = atoms.cell.array.T @ (2.0 * cell_delta) / atoms.get_volume()
        self.results = {
            "energy": float(np.sum(atoms.positions**2) + np.sum(cell_delta**2)),
            "forces": -2.0 * atoms.positions,
            "stress": 0.5 * (stress + stress.T),
        }


def _silicon(length: float) -> Atoms:
    return Atoms("Si", cell=[length] * 3, pbc=True)


def test_strain_references_keep_volume_and_structure_data() -> None:
    atoms = _silicon(3.15)
    atoms.info["material_id"] = "test"
    atoms.new_array("fl_spring_group", np.asarray([7], dtype=np.int64))
    strains = {"cold": -0.01, "center_state": 0.0, "hot": 0.01, "hot_copy": 0.01}

    structures, diagnostics = relax_frenkel_ladd_references(atoms, HarmonicCellCalculator(), strains)

    assert list(structures) == ["center", *strains]
    volumes = {label: structure.get_volume() for label, structure in structures.items()}
    assert volumes["center"] == pytest.approx(27.0, rel=2.0e-6)
    for label, strain in strains.items():
        assert volumes[label] == pytest.approx(volumes["center"] * (1.0 + strain) ** 3)
    assert (diagnostics["center"]["converged"], diagnostics["center"]["chunk_count"]) == (True, 2)
    change = diagnostics["input_to_relaxed_center"]
    assert change["volume_fraction_change"] == pytest.approx(volumes["center"] / 3.15**3 - 1.0)
    assert change["maximum_nonaffine_displacement_A"] == 0.0
    references = diagnostics["references"]
    reused = {label: record["reused_from"] for label, record in references.items()}
    assert reused == {"cold": None, "center_state": "center", "hot": None, "hot_copy": "hot"}
    assert references["hot"]["chunks"][-1]["projected_maximum_deviatoric_stress_GPa"] <= 0.05
    for structure in structures.values():
        assert structure.calc is None
        assert structure.info == atoms.info
        np.testing.assert_array_equal(structure.arrays["fl_spring_group"], [7])
    assert atoms.get_volume() == pytest.approx(3.15**3)


def test_pressure_references_reach_their_pressure() -> None:
    pressures = {"high": 4.0, "low": 2.0, "low_copy": 2.0}

    structures, diagnostics = relax_frenkel_ladd_references(
        _silicon(3.0), HarmonicCellCalculator(), [0.0, 0.02], pressures_GPa=pressures
    )

    assert list(structures) == ["center", "strain_000", "strain_001", *pressures]
    volumes = {label: structure.get_volume() for label, structure in structures.items()}
    assert volumes["high"] < volumes["low"] < volumes["center"]
    assert volumes["low_copy"] == volumes["low"]
    references = diagnostics["pressure_references"]
    assert references["low_copy"]["reused_from"] == "low"
    for label, pressure in pressures.items():
        final = references[label]["chunks"][-1]
        assert references[label]["converged"] is True
        assert final["target_pressure_GPa"] == pressure
        assert final["projected_hydrostatic_stress_GPa"] == pytest.approx(pressure, abs=0.05)


def test_unconverged_relaxation_raises_with_its_chunks() -> None:
    settings = RelaxationSettings(fixed_cell_max_steps=0, center_max_steps=0, minimum_chunks=2, maximum_chunks=2)

    with pytest.raises(RelaxationConvergenceError, match="'center'") as caught:
        relax_frenkel_ladd_references(_silicon(4.0), HarmonicCellCalculator(), [], settings=settings)

    assert caught.value.label == "center"
    assert caught.value.diagnostics["converged"] is False
    assert len(caught.value.diagnostics["chunks"]) == 2


def test_large_cells_relax_with_lbfgs_to_the_bfgs_structures(monkeypatch: pytest.MonkeyPatch) -> None:
    strains = {"cold": -0.01, "hot": 0.01}
    expected, bfgs = relax_frenkel_ladd_references(_silicon(3.15), HarmonicCellCalculator(), strains)
    monkeypatch.setattr(relaxation, "LBFGS_MINIMUM_ATOMS", 1)

    structures, lbfgs = relax_frenkel_ladd_references(_silicon(3.15), HarmonicCellCalculator(), strains)

    assert (bfgs["optimizer"], lbfgs["optimizer"]) == ("BFGS", "LBFGS")
    for label, structure in structures.items():
        assert structure.get_volume() == pytest.approx(expected[label].get_volume(), rel=1.0e-6)


def test_bfgs_repeats_a_relaxation_that_lbfgs_does_not_converge(monkeypatch: pytest.MonkeyPatch) -> None:
    class StalledLBFGS(relaxation.LBFGS):
        def run(self, fmax=0.05, steps=None):
            return False

    monkeypatch.setattr(relaxation, "LBFGS", StalledLBFGS)
    monkeypatch.setattr(relaxation, "LBFGS_MINIMUM_ATOMS", 1)

    structures, diagnostics = relax_frenkel_ladd_references(_silicon(3.15), HarmonicCellCalculator(), [])

    assert (diagnostics["optimizer"], diagnostics["lbfgs_did_not_converge"]) == ("BFGS", "center")
    assert structures["center"].get_volume() == pytest.approx(27.0, rel=2.0e-6)
