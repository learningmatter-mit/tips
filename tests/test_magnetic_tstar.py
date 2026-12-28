"""The network of the ordering temperature T* of the magnetic term, and the lattice type of each atom that it reads."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from adapter_utils import (
    assert_equal,
    crystal_features,
    crystal_graph,
    encode_crystals,
    evaluate,
    fit_args,
    models,
    on,
    save_adapter,
)
from ase import Atoms
from ase.build import bulk
from ase.spacegroup import crystal
from safetensors.torch import save_file

from tips.api import _concatenate_coefficients
from tips.checkpoint import load_model_bundle
from tips.fit.adapter.frozen_inputs import FrozenInputs
from tips.fit.adapter.options import fold_options, option_fields
from tips.fit.adapter.start import copy_tstar_network
from tips.model import ELEMENT_STRUCTURE_TYPES, ThermoModel, element_atom_types

NETWORK_TSTAR = 400.0  # K, about the output of the T* network of these models
CUTOFF = 4.0  # A: the first shells, and bcc's second

# alpha-Mn (58 atoms): Lawson et al., J. Appl. Phys. 76, 7049 (1994)
ALPHA_MN = crystal(["Mn"] * 4, basis=[(0.0, 0.0, 0.0), (0.3179, 0.3179, 0.3179), (0.3571, 0.3571, 0.0347),
                                      (0.0896, 0.0896, 0.2819)], spacegroup=217, cellpar=[8.911] * 3 + [90] * 3)
# beta-Mn (20 atoms, 8 with 6 nearest neighbors and 12 with 12): Shoemaker et al., Acta Cryst. B 34, 3573 (1978)
BETA_MN = crystal(["Mn", "Mn"], basis=[(0.0636, 0.0636, 0.0636), (0.125, 0.2022, 0.4522)], spacegroup=213,
                  cellpar=[6.315] * 3 + [90] * 3)
STRUCTURES = {  # name -> (structure, lattice type of its atoms)
    "bcc Fe": (bulk("Fe", "bcc", a=2.87), "bcc"),
    "bcc Fe supercell": (bulk("Fe", "bcc", a=2.87, cubic=True).repeat((2, 1, 1)), "bcc"),
    "fcc Ni": (bulk("Ni", "fcc", a=3.52), "close_packed"),
    "hcp Co": (bulk("Co", "hcp", a=2.507, c=4.07), "close_packed"),
    "hcp Gd": (bulk("Gd", "hcp", a=3.636, c=5.783), "close_packed"),
    "alpha Mn": (ALPHA_MN, "complex"),
    "beta Mn": (BETA_MN, "complex"),
    "fcc Fe": (bulk("Fe", "fcc", a=3.60), "close_packed"),
    "NiO": (bulk("NiO", "rocksalt", a=4.17), "complex"),
    "FeCo B2": (bulk("FeCo", "cesiumchloride", a=2.86), "bcc"),
}


def _crystals(*names: str) -> list[Atoms]:
    return [STRUCTURES[name][0] for name in names]


def _solute_in_iron(n: int) -> Atoms:
    """An n x n x n cubic cell of bcc Fe with one Al atom (index 0)."""

    atoms = bulk("Fe", "bcc", a=2.87, cubic=True).repeat((n, n, n))
    atoms.symbols[0] = "Al"
    return atoms


def _model() -> ThermoModel:
    """A toy model whose T* network reads the sphere composition and the lattice type, with random weights."""

    _, model = models(**on("magnetic", "magnetic_tstar", "local_rules", "local_means"),
                      experimental_magnetic_tstar_inputs="lattice", experimental_local_request="atom",
                      experimental_local_means_passes=3, experimental_local_means_weights="balanced")
    network = model.head.experimental.networks["magnetic_tstar"]
    torch.manual_seed(11)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.normal_(0.0, 0.3)
        network[0].weight[:, -3], network[0].weight[:, -2] = 0.9, -1.7  # bcc and close packed
        network[-1].weight.mul_(0.05)
        network[-1].bias.fill_(math.log(NETWORK_TSTAR))
    return model


def _terms(model: ThermoModel, structures: list[Atoms]):
    """The coefficients and the adapter terms of crystals."""

    coefficients = encode_crystals(model, structures, CUTOFF)
    with torch.no_grad():
        return coefficients, model.head.experimental_terms(coefficients)


def test_lattice_type_of_each_atom() -> None:
    """bcc has 8 nearest neighbors, close packed 12, and the rest is complex."""

    graph = crystal_graph(_crystals(*STRUCTURES), CUTOFF)
    codes = element_atom_types(graph["edge_index"], graph["edge_vectors"], len(graph["batch"]))
    expected = torch.tensor([ELEMENT_STRUCTURE_TYPES.index(kind) + 1 for _, kind in STRUCTURES.values()])
    assert torch.equal(codes, expected[graph["batch"]])


def test_network_reads_the_lattice_type_of_each_atom() -> None:
    """The input is [element one-hot, sphere composition, lattice one-hot], so bcc and fcc Fe differ."""

    model = _model()
    structures = _crystals("bcc Fe", "fcc Fe", "NiO", "alpha Mn")
    coefficients, terms = _terms(model, structures)
    batch = coefficients.atom_to_graph
    assert torch.equal(coefficients.atom_lattice, torch.tensor([1, 2, 3, 3])[batch])
    adapter = model.head.experimental
    numbers = torch.as_tensor(np.concatenate([atoms.numbers for atoms in structures]))
    one_hot = torch.nn.functional.one_hot(numbers, adapter.n_elements).float()
    lattice = torch.nn.functional.one_hot(coefficients.atom_lattice - 1, 3).float()
    with torch.no_grad():
        raw = adapter.networks["magnetic_tstar"](
            torch.cat((one_hot, coefficients.local_mean_composition.float(), lattice), dim=1))[:, 0]
    tstar = terms.magnetic_tstar_K
    torch.testing.assert_close(tstar.float(), torch.exp(raw.clamp(max=math.log(5000.0))), rtol=1e-5, atol=1e-4)
    assert tstar[batch == 0].mean().item() != pytest.approx(tstar[batch == 1].mean().item())


def test_lattice_input_is_size_consistent() -> None:
    model = _model()
    (iron,) = _crystals("bcc Fe")
    _, one = _terms(model, [iron])
    _, many = _terms(model, [iron.repeat((4, 2, 2))])
    torch.testing.assert_close(many.magnetic_tstar_K, one.magnetic_tstar_K.expand(16), rtol=1e-6, atol=0.0)
    coefficients, terms = _terms(model, [_solute_in_iron(4)])
    assert bool((coefficients.atom_lattice == 1).all())  # the solute keeps the bcc lattice
    assert float(terms.magnetic_tstar_K[1:].max() - terms.magnetic_tstar_K[1:].min()) > 0.0


def test_saved_adapters_and_fit_inputs_have_the_lattice_types(tmp_path) -> None:
    """A loaded adapter, the joined batches of the API and the frozen inputs of a fit have the encoder's values."""

    model = _model()
    loaded, _ = load_model_bundle(save_adapter(tmp_path, model))
    assert loaded.config == model.config
    assert_equal(evaluate(loaded.eval()), evaluate(model))
    structures = {"iron": _solute_in_iron(3), "NiO": STRUCTURES["NiO"][0], "Co": STRUCTURES["hcp Co"][0]}
    atoms = list(structures.values())
    joined = _concatenate_coefficients([encode_crystals(model, [a], CUTOFF) for a in atoms])
    assert torch.equal(joined.atom_lattice, encode_crystals(model, atoms, CUTOFF).atom_lattice)
    base, _ = load_model_bundle(tmp_path / "base")
    frozen = FrozenInputs(base, crystal_features(structures), torch.device("cpu"), model.config)
    reordered = encode_crystals(model, [atoms[1], atoms[0], atoms[2]], CUTOFF)
    assert torch.equal(frozen.subset(["NiO", "iron", "Co"])[1].atom_lattice, reordered.atom_lattice)


def test_tstar_inputs_option() -> None:
    for options, fields in (("", {}), ("--tstar-inputs lattice", {"experimental_magnetic_tstar_inputs": "lattice"}),
                            ("--tstar-inputs composition", {"experimental_magnetic_tstar_inputs": ""})):
        assert option_fields(fit_args(options)) == fields


def test_each_fold_plan_takes_its_own_network(tmp_path) -> None:
    """--tstar-network-folds"""

    model = _model()
    network = model.head.experimental.networks["magnetic_tstar"]
    shifted = {f"head.experimental.networks.magnetic_tstar.{name}": value + 0.02
               for name, value in network.state_dict().items()}
    save_file(shifted, tmp_path / "tstar_cv1.safetensors")
    args = fit_args(f"--tstar-network-folds {tmp_path}/tstar_{{fold}}.safetensors")
    copy_tstar_network(model, fold_options(args, "cv1").tstar_network_folds)
    assert_equal(network.state_dict().values(), shifted.values())
    with pytest.raises(ValueError, match="no T\\* network"):
        fold_options(args, "cv2")
