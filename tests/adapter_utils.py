"""Toy models, crystal graphs and small fits for the tests of the experimental adapter."""

from __future__ import annotations

import json
from argparse import Namespace
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ase import Atoms
from ase.data import chemical_symbols
from ase.neighborlist import neighbor_list
from safetensors.torch import load_file
from test_model import REFERENCE_VOLUMES, _graph_inputs, _physical_config

from tips.checkpoint import save_experimental_adapter, save_model_bundle
from tips.fit.adapter import post_train_experimental as post
from tips.fit.adapter.cli import parse_args
from tips.model import EXPERIMENTAL_TERMS, QUERY_MODE_EXPERIMENTAL, ModelConfig, ThermoModel
from tips.thermo import GPA_A3_TO_EV, ThermoOutput

GIBBS, ENTROPY, HEAT_CAPACITY = "gibbs_residual_eV_per_atom", "entropy_eV_per_atom_K", "heat_capacity_cp_eV_per_atom_K"
VOLUME, BULK_MODULUS, EXPANSION = "volume_A3_per_atom", "bulk_modulus_GPa", "thermal_expansion_1_per_K"
QUERIES = (  # T (K), P (GPa) and structure
    torch.tensor([5.0, 300.0, 900.0, 1500.0, 2500.0, 600.0]),
    torch.tensor([0.0, 0.0, 5.0, 1.0, 0.0, 20.0]),
    torch.tensor([0, 1, 0, 1, 0, 1]),
)
UMA_STATIC = {
    "experimental_static_offset": True,
    "experimental_composition_offset": True,
    "experimental_pressure_shift": True,
    "experimental_static_features": "uma",
    "experimental_static_local": True,
}


# ----------------------------------------------------------------------------------- toy models
def on(*terms: str) -> dict:
    """The config fields that switch adapter terms on."""

    return {f"experimental_{term}": True for term in terms}


def base_config(**overrides) -> ModelConfig:
    """A toy-width head with an anharmonic offset <= 0, an instability gate and a volume coupling."""

    head = {
        "anharmonic_offset_sign": "nonpositive",
        "instability_gate": "structure",
        "instability_gate_detach": True,
        "anharmonic_volume_coupling": True,
        "anharmonic_volume_exponent_init": 4.0,
    }
    return _physical_config(**(head | overrides))


def base_model() -> ThermoModel:
    """A seeded toy base model with its instability gate moved off the start."""

    torch.manual_seed(4)
    base = ThermoModel(base_config()).eval()
    with torch.no_grad():
        for parameter in base.head.instability_gate_head[-1].parameters():
            parameter.normal_(0.0, 0.5)
    return base


def models(**fields) -> tuple[ThermoModel, ThermoModel]:
    """The toy base model, and the same weights with a new experimental adapter."""

    base = base_model()
    adapted = ThermoModel(replace(base.config, **fields)).eval()
    missing, unexpected = adapted.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(name.startswith("head.experimental.") for name in missing)
    return base, adapted


def uma_models(**fields) -> tuple[ThermoModel, ThermoModel]:
    """:func:`models` with the statistics of the frozen-UMA invariants moved off the identity."""

    base, adapted = models(**fields)
    randomize(adapted)
    with torch.no_grad():
        adapted.head.experimental.static_uma_mean.normal_(0.0, 0.3)
        adapted.head.experimental.static_uma_std.uniform_(0.5, 2.0)
    return base, adapted


def variant(model: ThermoModel, strict: bool = True, **fields) -> ThermoModel:
    """The weights of ``model`` under a config with other fields."""

    other = ThermoModel(replace(model.config, **fields)).eval()
    other.load_state_dict(model.state_dict(), strict=strict)
    return other


def randomize(model: ThermoModel, scale: float = 0.5) -> None:
    """Draw the output layer of every adapter network."""

    with torch.no_grad():
        for network in model.head.experimental.networks.values():
            for parameter in network[-1].parameters():
                parameter.normal_(0.0, scale)


def set_bias(model: ThermoModel, term: str, value: float, column: int | None = None) -> None:
    """Set the output bias of a term, or of one of its columns."""

    layer, columns = model.head.experimental.output_layer(term)
    with torch.no_grad():
        layer.bias[columns if column is None else columns.start + column] = value


def set_constants(constants: torch.Tensor, values: dict[int, float]) -> None:
    """Set per-element constants of an adapter (atomic number -> value)."""

    with torch.no_grad():
        for z, value in values.items():
            constants[z] = value


# ----------------------------------------------------------------------------------- evaluation
def inputs_with(numbers: list[int]):
    """The two test graphs with other atomic numbers (structure 0: atoms 0-3, structure 1: atoms 4-6)."""

    embeddings, _, edges, vectors, batch = _graph_inputs()
    return embeddings, torch.tensor(numbers), edges, vectors, batch


def other_geometry(inputs=None):
    """The same atoms with other embeddings and edges: another polymorph of each composition."""

    embeddings, numbers, edges, vectors, batch = inputs or _graph_inputs()
    return torch.randn_like(embeddings), numbers, edges, 1.1 * vectors, batch


def encode(model: ThermoModel, inputs=None):
    """The coefficients of ``inputs`` (default: the test graphs of test_model)."""

    return model.encode(*(inputs or _graph_inputs()), reference_volume_A3=REFERENCE_VOLUMES)


def decode(model: ThermoModel, inputs=None):
    """The adapter terms of ``inputs`` in physical units."""

    with torch.no_grad():
        return model.head.experimental_terms(encode(model, inputs))


def evaluate(model: ThermoModel, mode: int = QUERY_MODE_EXPERIMENTAL, coefficients=None) -> ThermoOutput:
    """The outputs at QUERIES in one query mode."""

    t, p, graphs = QUERIES
    with torch.no_grad():
        coefficients = encode(model) if coefficients is None else coefficients
        return model.evaluate(coefficients, t, p, graphs, torch.full_like(graphs, mode))


def assert_equal(actual, expected) -> None:
    """Every field of two outputs is bitwise the same."""

    for index, (value, reference) in enumerate(zip(actual, expected, strict=True)):
        assert torch.equal(value, reference), index


def assert_close(actual, expected, rtol: float, atol: float) -> None:
    """Every field of two outputs agrees within the tolerances."""

    for value, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, reference, rtol=rtol, atol=atol)


def assert_other_modes_equal(adapted: ThermoModel, reference: ThermoModel, inputs=None) -> None:
    """Query modes 0-3 give the outputs of ``reference``."""

    coefficients, expected = encode(adapted, inputs), encode(reference, inputs)
    for mode in range(4):
        assert_equal(evaluate(adapted, mode, coefficients), evaluate(reference, mode, expected))


def assert_consistent(model: ThermoModel, coefficients, share_rtol: float = 2e-6, share_atol: float = 1e-7) -> None:
    """Mode 4 is thermodynamically consistent at the queries with T >= 300 K.

    By central differences: S = -dG/dT, V = dG/dP, C_P = T dS/dT, alpha = dlnV/dT and B = -V dP/dV.  The per-atom shares
    of G, S and V average to the structure's values."""

    t, p, graphs = (query[1:] for query in QUERIES)
    modes = torch.full_like(graphs, QUERY_MODE_EXPERIMENTAL)

    def at(name: str, dt: float = 0.0, dp: float = 0.0) -> torch.Tensor:
        with torch.no_grad():
            return getattr(model.evaluate(coefficients, t + dt, p + dp, graphs, modes), name).double()

    def slope(name: str, dt: float = 0.0, dp: float = 0.0) -> torch.Tensor:
        return (at(name, dt, dp) - at(name, -dt, -dp)) / (2.0 * (dt + dp))

    volume = at(VOLUME)
    for name, expected, rtol, atol in (
        (ENTROPY, -slope(GIBBS, dt=2.0), 2e-4, 1e-8),
        (VOLUME, slope(GIBBS, dp=0.05) / GPA_A3_TO_EV, 1e-4, 1e-4),
        (HEAT_CAPACITY, t.double() * slope(ENTROPY, dt=5.0), 2e-3, 1e-8),
        (EXPANSION, slope(VOLUME, dt=2.0) / volume, 2e-3, 1e-9),
        (BULK_MODULUS, -volume / slope(VOLUME, dp=0.05), 2e-3, 1e-3),
    ):
        torch.testing.assert_close(at(name), expected, rtol=rtol, atol=atol, msg=lambda e, name=name: f"{name} {e}")
    with torch.no_grad():
        shares = model.atomwise_contributions(coefficients, t, p, graphs, modes)
    counts = torch.bincount(shares.query_index, minlength=len(t))
    for values, name in ((shares.gibbs_residual_eV, GIBBS), (shares.entropy_eV_per_K, ENTROPY),
                         (shares.volume_A3, VOLUME)):
        mean = values.new_zeros(t.shape).index_add_(0, shares.query_index, values) / counts
        torch.testing.assert_close(mean, at(name).to(mean), rtol=share_rtol, atol=share_atol)
    torch.testing.assert_close(shares.gibbs_parts_eV.sum(dim=1), shares.gibbs_residual_eV)


# ----------------------------------------------------------------------------------- crystals
def crystal_graph(structures: list[Atoms], cutoff: float = 4.0) -> dict[str, torch.Tensor]:
    """ThermoModel.encode keywords of crystals: embeddings that depend on the element alone and the cutoff (A) graph
    (vectors from sender to receiver)."""

    offsets = np.cumsum([0] + [len(atoms) for atoms in structures])
    edges, vectors = [], []
    for atoms, offset in zip(structures, offsets):
        i, j, d = neighbor_list("ijD", atoms, cutoff)
        edges.append(np.stack((j, i)) + offset)
        vectors.append(-d)
    numbers = torch.as_tensor(np.concatenate([atoms.numbers for atoms in structures]), dtype=torch.long)
    k = torch.arange(5 * 128, dtype=torch.float32).reshape(1, 5, 128)
    sizes = [len(atoms) for atoms in structures]
    return {
        "embeddings": torch.sin(0.37 * numbers.float()[:, None, None] * (k + 1.0) / 128.0),
        "atomic_numbers": numbers,
        "edge_index": torch.as_tensor(np.concatenate(edges, axis=1), dtype=torch.long),
        "edge_vectors": torch.as_tensor(np.concatenate(vectors), dtype=torch.float32),
        "batch": torch.as_tensor(np.repeat(np.arange(len(structures)), sizes)),
        "reference_volume_A3": torch.as_tensor(
            np.repeat([atoms.get_volume() / len(atoms) for atoms in structures], sizes), dtype=torch.float32),
    }


def encode_crystals(model: ThermoModel, structures: list[Atoms], cutoff: float = 4.0):
    """The coefficients of crystals."""

    with torch.no_grad():
        return model.encode(**crystal_graph(structures, cutoff))


def crystal_features(structures: dict[str, Atoms]) -> dict:
    """The FrozenInputs features of crystals (polymorph_id -> structure)."""

    graph = crystal_graph(list(structures.values()))
    edge_batch = graph["batch"][graph["edge_index"][1]]
    starts = lambda batch: torch.cat((torch.zeros(1, dtype=torch.long),
                                      torch.bincount(batch, minlength=len(structures)).cumsum(0)))
    return {
        "polymorph_id": list(structures), "embeddings": graph["embeddings"], "atomic_numbers": graph["atomic_numbers"],
        "edge_index": graph["edge_index"], "edge_vectors_A": graph["edge_vectors"], "node_ptr": starts(graph["batch"]),
        "edge_ptr": starts(edge_batch), "static_energy_eV": torch.zeros(len(structures), dtype=torch.float64),
        "reference_volume_A3": graph["reference_volume_A3"],
    }


# ----------------------------------------------------------------------------------- saved adapters and small fits
def save_adapter(root: Path, model: ThermoModel, name: str = "adapter") -> Path:
    """Save the adapter of ``model`` as root/name, on its base bundle root/base."""

    if not (root / "base").exists():
        base = ThermoModel(base_config())
        base.load_state_dict({key: value for key, value in model.state_dict().items()
                              if not key.startswith("head.experimental.")})
        save_model_bundle(root / "base", base)
    return save_experimental_adapter(root / name, model, base_bundle=root / "base")


def fit_args(options: str = "") -> Namespace:
    """The parsed options of a fit."""

    return parse_args(f"--base b --features f --targets t --out o --seed 3 {options}".split())


# polymorph_id -> atomic numbers and static energy (eV/atom)
OXIDES = {"a": ([14, 8, 8], -7.9), "b": ([13, 13, 8, 8], -7.5)}
METAL_AND_OXIDE = {"a": ([28, 28, 28, 28], -5.5), "b": ([14, 8, 8], -7.9)}


def write_inputs(root: Path, structures: dict = OXIDES, cp: tuple[float, float] = (20.0, 20.0),
                 folds: tuple[int, int] = (1, 2)) -> tuple[Path, Path, Path]:
    """Write what a small fit reads: the base bundle, the features of ``structures`` and the target tables.

    Structures a and b have calorimetric rows (C_P = ``cp`` + T/100 J/(K mol-atom)) and a volume.  formation.parquet has
    a row of b."""

    save_model_bundle(root / "base", base_model())
    generator = torch.Generator().manual_seed(11)
    sizes = [len(numbers) for numbers, _ in structures.values()]
    node_ptr = np.cumsum([0, *sizes])
    edges = [edge for start, n in zip(node_ptr, sizes) for i in range(start, start + n - 1)
             for edge in ((i, i + 1), (i + 1, i))]  # a chain
    vectors = torch.stack([torch.randn(3, generator=generator) for _ in edges])
    atoms = int(node_ptr[-1])
    torch.save({
        "polymorph_id": list(structures), "embeddings": torch.randn(atoms, 5, 128, generator=generator),
        "atomic_numbers": torch.tensor([z for numbers, _ in structures.values() for z in numbers]),
        "edge_index": torch.tensor(edges, dtype=torch.long).t().contiguous(), "edge_vectors_A": vectors,
        "node_ptr": torch.tensor(node_ptr), "edge_ptr": torch.tensor(np.cumsum([0, *(2 * (n - 1) for n in sizes)])),
        "static_energy_eV": torch.tensor([energy * len(numbers) for numbers, energy in structures.values()],
                                         dtype=torch.float64),
        "reference_volume_A3": 10.0 + torch.rand(atoms, generator=generator) * 8.0,
    }, root / "features.pt")

    targets = root / "targets"
    targets.mkdir()
    ids = ["a", "b"]
    elements = [sorted({chemical_symbols[z] for z in structures[pid][0]}) for pid in ids]
    systems = ["-".join(symbols) for symbols in elements]
    pd.DataFrame({"polymorph_id": ids, "chemical_system": systems, "fold": folds, "magnetic": False,
                  "n_elements": [len(e) for e in elements], "metallic": [e == ["Ni"] for e in elements]}).to_parquet(
        targets / "polymorphs.parquet")
    pd.DataFrame([{"polymorph_id": pid, "chemical_system": "x", "source": "barin", "entry": pid, "phase": "SOL",
                   "dataset_id": f"{pid}#1", "T": T, "Cp_atom": cp0 + T / 100, "S_atom": s0 + T / 50, "H_atom": -300.0,
                   "H_inc_atom": (T - 298.15) * 0.02, "H_ref_T": 298.15, "weight": 1.0, "formation_row": False}
                  for pid, cp0, s0 in zip(ids, cp, (14.0, 10.0)) for T in (298.15, 600.0, 1000.0)]).to_parquet(
        targets / "calorimetric.parquet")
    pd.DataFrame({"polymorph_id": ids, "chemical_system": systems, "source": "hp_ds633", "entry": ids, "phase": ids,
                  "T": 298.15, "P_GPa": 0.0001, "V_atom": [7.0, 6.0], "V_A3_atom": [12.0, 10.5]}).to_parquet(
        targets / "volume.parquet")
    pd.DataFrame(columns=["source", "composition", "chemical_system", "polymorph_a", "polymorph_b", "kind",
                          "T_transition", "T", "P_GPa", "dG_atom"]).astype(
        dict.fromkeys(("T", "P_GPa", "dG_atom", "T_transition"), float)).to_parquet(targets / "pairs.parquet")
    pd.DataFrame({"polymorph_id": ["b"], "T": [298.15], "H_atom": [-300.0]}).to_parquet(root / "formation.parquet")
    return root / "base", root / "features.pt", targets


def train(root: Path, name: str, options: str = "", steps: int = 3) -> Path:
    """Run a fit on the files of :func:`write_inputs` and return its output directory root/name.  ``options``
    override the settings here."""

    command = (f"--base {root}/base --features {root}/features.pt --targets {root}/targets --out {root / name} "
               f"--folds final --steps {steps} --eval-steps {steps} --warmup 0 --lr 1e-2 --device cpu --threads 1 "
               f"--seed 1 --save-adapter --width 8 --layers 1 --loss-terms cp,s,v {options}")
    assert post.main(command.split()) == 0
    return root / name


def events(out: Path, kind: str) -> list[dict]:
    """The records of one kind in the log of a run."""

    return [r for r in map(json.loads, (out / "log.jsonl").read_text().splitlines()) if r.get("event") == kind]


def tensors(adapter: Path) -> dict[str, torch.Tensor]:
    """The tensors of a saved adapter, named within the adapter."""

    state = load_file(adapter / "experimental_adapter.safetensors")
    return {name.removeprefix("head.experimental."): value for name, value in state.items()}


def saved_config(adapter: Path) -> dict:
    """The JSON file of a saved adapter: its fields ("model") and metadata."""

    return json.loads((adapter / "experimental_adapter.json").read_text())


def assert_same_tensors(actual: dict, expected: dict) -> None:
    """``actual`` has every tensor of ``expected``, bitwise the same."""

    for name, value in expected.items():
        assert torch.equal(actual[name], value), name


ALL_TERMS = on(*EXPERIMENTAL_TERMS)
