"""tips.microuma: file lookup, neighbor lists and the PyTorch and native models.

Tests of the released model are skipped without ``TIPS_MICROUMA_DIR``. The native test also needs a CUDA device and
``MICROUMA_CORE_LIBRARY``.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk

from tips.microuma import pretrained
from tips.microuma.neighbors import ase_graph
from tips.microuma.reference import evaluate, load_model

MODEL_DIR = os.environ.get("TIPS_MICROUMA_DIR")
needs_model = pytest.mark.skipif(
    not MODEL_DIR or not (Path(MODEL_DIR) / "omat-uma50.safetensors").is_file(),
    reason="set TIPS_MICROUMA_DIR to the microUMA model files",
)


def rattled_silicon() -> Atoms:
    rng = np.random.default_rng(20261211)
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * (2, 2, 2)
    strain = np.eye(3) + rng.normal(0.0, 0.01, (3, 3))
    atoms.set_cell(atoms.cell.array @ strain, scale_atoms=True)
    atoms.positions += rng.normal(0.0, 0.03, atoms.positions.shape)
    atoms.wrap()
    return atoms


def test_model_lookup_checks_size_and_checksum(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(pretrained.DIRECTORY_VARIABLE, str(tmp_path))
    entry = pretrained.model_manifest()["models"]["omat-uma50"]["files"]["torch_config"]
    path = tmp_path / entry["filename"]
    path.write_bytes(b"x" * int(entry["size_bytes"]))
    with pytest.raises(RuntimeError, match="checksum"):
        pretrained.pretrained_model_path("omat-uma50", artifact="torch_config")
    path.write_bytes(b"short")
    with pytest.raises(RuntimeError, match="bytes"):
        pretrained.pretrained_model_path("omat-uma50", artifact="torch_config")


def test_native_library_comes_from_the_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    library = tmp_path / "libmicrouma_md_native.so"
    library.write_bytes(b"")
    monkeypatch.setenv("MICROUMA_CORE_LIBRARY", str(library))
    assert pretrained.native_library_path() == library.resolve()


def test_ase_graph_matches_a_brute_force_neighbor_search() -> None:
    atoms = bulk("NaCl", "rocksalt", a=4.0) * (2, 1, 1)
    atoms.positions += np.random.default_rng(1).normal(0.0, 0.05, atoms.positions.shape)
    cutoff = 6.0
    edge_index, offsets = ase_graph(atoms, cutoff)
    vectors = atoms.positions[edge_index[1]] + offsets - atoms.positions[edge_index[0]]
    distances = np.linalg.norm(vectors, axis=1)
    assert np.all(distances < cutoff) and np.all(distances > 0.0)
    assert np.all(np.diff(edge_index[0]) >= 0)
    expected = 0
    span = range(-4, 5)
    for i in range(len(atoms)):
        for j in range(len(atoms)):
            for a in span:
                for b in span:
                    for c in span:
                        shift = np.array([a, b, c]) @ atoms.cell.array
                        d = np.linalg.norm(atoms.positions[j] + shift - atoms.positions[i])
                        expected += 0.0 < d < cutoff
    assert edge_index.shape[1] == expected


@needs_model
def test_reference_model_reproduces_the_training_implementation() -> None:
    """The reference values are from the training code of microUMA (PyTorch, CPU, float32)."""

    model = load_model("omat-uma50", directory=MODEL_DIR, device="cpu")
    result = evaluate(model, rattled_silicon())
    assert result["energy"] == pytest.approx(-343.5437927246094, abs=5.0e-4)
    np.testing.assert_allclose(
        result["forces"][:2],
        [[-0.2688430845737457, 0.4825395941734314, 0.3943241238594055],
         [-0.11026565730571747, -0.9142506122589111, 0.3015720248222351]],
        atol=1.0e-4,
    )
    np.testing.assert_allclose(
        result["stress"],
        [-0.031764525920152664, -0.030775783583521843, -0.03189540281891823,
         0.0005572520312853158, 0.015267244540154934, 0.013392381370067596],
        atol=1.0e-6,
    )


@needs_model
def test_reference_forces_and_stress_are_energy_derivatives() -> None:
    """Central differences and a rotated copy in double precision."""

    model = load_model("omat-uma50", directory=MODEL_DIR, device="cpu").double()
    atoms = bulk("MgO", "rocksalt", a=4.21, cubic=True) * (2, 2, 2)
    atoms.positions += np.random.default_rng(3).normal(0.0, 0.05, atoms.positions.shape)
    result = evaluate(model, atoms)
    step = 1.0e-4
    energies = []
    for sign in (1.0, -1.0):
        displaced = atoms.copy()
        displaced.positions[1, 1] += sign * step
        energies.append(evaluate(model, displaced)["energy"])
    assert -(energies[0] - energies[1]) / (2 * step) == pytest.approx(result["forces"][1, 1], abs=1.0e-5)
    energies = []
    for sign in (1.0, -1.0):
        deformation = np.eye(3)
        deformation[0, 1] = deformation[1, 0] = sign * step / 2.0
        deformed = atoms.copy()
        deformed.set_cell(atoms.cell.array @ deformation.T, scale_atoms=True)
        energies.append(evaluate(model, deformed)["energy"])
    assert (energies[0] - energies[1]) / (2 * step * atoms.get_volume()) == pytest.approx(
        result["stress"][5], abs=1.0e-6
    )
    rotated = atoms.copy()
    rotated.rotate(37.0, "x", rotate_cell=True)
    assert evaluate(model, rotated)["energy"] == pytest.approx(result["energy"], abs=1.0e-8)


@pytest.mark.skipif(
    not (MODEL_DIR and os.environ.get("MICROUMA_CORE_LIBRARY") and torch.cuda.is_available()),
    reason="needs the model files, MICROUMA_CORE_LIBRARY and a CUDA device",
)
def test_native_core_agrees_with_the_reference_model() -> None:
    from tips.microuma.native import NativeMicroUMACalculator
    atoms = rattled_silicon()
    reference = evaluate(load_model("omat-uma50", directory=MODEL_DIR, device="cuda"), atoms)
    calculator = NativeMicroUMACalculator(
        core_path=pretrained.native_library_path(),
        weights_path=pretrained.pretrained_model_path("omat-uma50", directory=MODEL_DIR),
        neighbor_backend="ase",
    )
    atoms.calc = calculator
    assert atoms.get_potential_energy() == pytest.approx(reference["energy"], abs=2.0e-3)
    np.testing.assert_allclose(atoms.get_forces(), reference["forces"], atol=8.0e-4)
    np.testing.assert_allclose(atoms.get_stress(), reference["stress"], atol=5.0e-5)
