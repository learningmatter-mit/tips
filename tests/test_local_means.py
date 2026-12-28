"""Adapter inputs averaged over each atom's cutoff sphere (ModelConfig.experimental_local_means).

With experimental_local_rules and per-atom pressure requests, the experimental level is then a sum of local terms."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from adapter_utils import base_config, train, write_inputs
from ase import Atoms
from ase.build import bulk
from ase.neighborlist import neighbor_list
from test_local_rules import AU, FE, MG, NI, _fcc, _gibbs, _inputs, _models

from tips.checkpoint import load_model_bundle
from tips.fit.adapter.frozen_inputs import FrozenInputs
from tips.model import (
    EXPERIMENTAL_LOCAL_POOLING_TAPER_A,
    QUERY_MODE_QUANTUM_PHYSICAL,
    ThermoModel,
    balanced_composition,
    balanced_means,
    balanced_pooling,
    encode_regions,
    local_pooling,
    pooled_composition,
    pooled_means,
)

ATOMWISE = {"experimental_local_request": "atom"}  # local rules with the structure means
LOCAL = {**ATOMWISE, "experimental_local_means": True}
VARIANTS = pytest.mark.parametrize(("passes", "weights"), [(1, "pooling"), (2, "pooling"), (2, "balanced")])


def _options(passes: int, weights: str) -> dict:
    return {**LOCAL, "experimental_local_means_passes": passes, "experimental_local_means_weights": weights}


def _base(model: ThermoModel) -> ThermoModel:
    """The model below the adapter."""

    base = ThermoModel(base_config(num_layers=1)).eval()
    base.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("head.experimental.")})
    return base


def _stack(left: int, right: int, lattice: float = 3.8) -> Atoms:
    """``left`` conventional fcc cells of Ni and ``right`` of Au along [001]."""

    atoms = bulk("Ni", "fcc", a=lattice, cubic=True).repeat((1, 1, left + right))
    cells = np.floor(atoms.positions[:, 2] / lattice + 1e-6).astype(int)
    atoms.numbers[:] = np.where(cells < left, NI, AU)
    return atoms


def _own_gibbs(model: ThermoModel, cell: Atoms) -> tuple[float, torch.Tensor]:
    """The adapter's part of G (eV): of the cell, and of each atom."""

    high, high_shares = _gibbs(model, [cell])
    low, low_shares = _gibbs(model, [cell], mode=QUERY_MODE_QUANTUM_PHYSICAL)
    return float((high - low).double()) * len(cell), high_shares - low_shares


def test_pooled_means_weight_the_neighbors_by_the_taper() -> None:
    cell = bulk("NiO", "rocksalt", a=4.17, cubic=True)
    inputs = _inputs([cell], cutoff=6.0)
    pooling = local_pooling(inputs["edge_index"], inputs["edge_vectors"], 6.0)
    fractions = pooled_composition(pooling, inputs["atomic_numbers"], 101)
    i, j, d = neighbor_list("ijd", cell, 6.0)
    taper = EXPERIMENTAL_LOCAL_POOLING_TAPER_A
    weight = 0.5 * (1.0 + np.cos(np.pi * np.clip((d - (6.0 - taper)) / taper, 0.0, 1.0)))
    for atom, own in enumerate(cell.numbers):
        norm = 1.0 + weight[i == atom].sum()
        for z in (NI, 8):
            total = float(own == z) + weight[(i == atom) & (cell.numbers[j] == z)].sum()
            assert float(fractions[atom, z]) == pytest.approx(total / norm, rel=1e-5)
    one_hot = torch.nn.functional.one_hot(inputs["atomic_numbers"], 101).float()
    torch.testing.assert_close(pooled_means(one_hot, pooling), fractions)
    # a second pass moves the fractions toward the structure's 1/2
    second = pooled_means(fractions, pooling)
    assert float((second[:, 8] - 0.5).abs().max()) < 0.2 * float((fractions[:, 8] - 0.5).abs().min())


def test_balanced_weights_are_symmetric_and_converge_to_the_structure_mean() -> None:
    sites = [(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)]
    inputs = _inputs([Atoms("SrTiO3", scaled_positions=sites, cell=[3.905] * 3, pbc=True)], cutoff=6.0)
    numbers, n = inputs["atomic_numbers"], len(sites)
    pooling = local_pooling(inputs["edge_index"], inputs["edge_vectors"], 6.0)
    edges, diagonal = balanced_pooling(pooling, n)
    dense = torch.diag(diagonal.double())
    dense.index_put_((pooling.receiver, pooling.sender), edges.double(), accumulate=True)
    torch.testing.assert_close(dense.sum(1), torch.ones(n, dtype=torch.float64), rtol=0.0, atol=1e-6)
    torch.testing.assert_close(dense, dense.T, rtol=0.0, atol=1e-7)
    assert bool((diagonal > 0).all())
    one_hot = torch.nn.functional.one_hot(numbers, 101).float()
    plain, balanced = one_hot, one_hot
    for passes in range(8):
        plain, balanced = pooled_means(plain, pooling), balanced_means(balanced, pooling, edges, diagonal)
        if passes == 0:
            torch.testing.assert_close(balanced_composition(pooling, numbers, 101, edges, diagonal), balanced)
    # the plain passes converge to means weighted by the atoms' total weights
    assert float((balanced - one_hot.mean(0)).abs().sum(1).max()) < 1e-4
    assert float((plain - one_hot.mean(0)).abs().sum(1).max()) > 1e-3


@VARIANTS
def test_equivalent_atoms_get_the_structure_means(passes: int, weights: str) -> None:
    local, structure = _models(local=True, **_options(passes, weights)), _models(local=True, **ATOMWISE)
    for pure in (_fcc("Ni", 2), bulk("Fe", "bcc", a=2.87, cubic=True).repeat((2, 2, 2))):
        with torch.no_grad():
            a, b = (model.encode(**_inputs([pure])) for model in (local, structure))
        mean = a.local_mean_inputs.mean(dim=0, keepdim=True).expand_as(a.local_mean_inputs)
        torch.testing.assert_close(a.local_mean_inputs, mean, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(a.experimental, b.experimental, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(_gibbs(local, [pure])[0], _gibbs(structure, [pure])[0], rtol=1e-5, atol=1e-6)


@VARIANTS
def test_replicated_cells_keep_their_atoms_outputs(passes: int, weights: str) -> None:
    cell = bulk("NiO", "rocksalt", a=4.17, cubic=True)
    cell.numbers[0], cell.numbers[2] = MG, FE
    big = cell.repeat((2, 2, 2))
    model = _models(local=True, **_options(passes, weights))
    small_g, small_shares = _gibbs(model, [cell])
    big_g, big_shares = _gibbs(model, [big])
    torch.testing.assert_close(big_g, small_g, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(big_shares, small_shares.repeat(8), rtol=1e-4, atol=1e-5)
    with torch.no_grad():
        small, large = model.encode(**_inputs([cell])), model.encode(**_inputs([big]))
    for name in ("local_mean_inputs", "local_mean_composition", "experimental"):
        torch.testing.assert_close(
            getattr(large, name), getattr(small, name).repeat(8, 1), rtol=1e-5, atol=1e-5
        )


def test_a_substitution_does_not_reach_far_atoms() -> None:
    """Ni256 and Ni255Au with a 3 A graph. The reach is 9 A: the means of contexts whose logits pool the trunk."""

    pure, dilute = _fcc("Ni", 4), _fcc("Ni", 4, minority="Au")
    far = torch.as_tensor(dilute.get_distances(0, range(len(dilute)), mic=True) > 9.5)
    assert far.sum() >= 8

    def far_outputs(options: dict) -> list[list[torch.Tensor]]:
        model = _models(local=True, **options)
        with torch.no_grad():
            model.head.instability_gate_head[-1].weight.zero_()  # the base's gate depends on the whole structure
            encoded = [model.encode(**_inputs([cell])) for cell in (pure, dilute)]
            return [[c.experimental[far], model.head.experimental_pressure(c, atom=True)[far]] for c in encoded]

    torch.testing.assert_close(*far_outputs(LOCAL), rtol=1e-6, atol=1e-6)
    (before, _), (after, _) = far_outputs(ATOMWISE)
    assert not torch.allclose(after, before, rtol=1e-6, atol=1e-6)


@VARIANTS
def test_a_two_phase_cell_is_the_sum_of_its_phases(passes: int, weights: str) -> None:
    """Ni_m | Au_m stacks: atoms beyond the reach of the interface keep the outputs of their pure phase, and the
    adapter's part of G(Ni_m | Au_m) - G(Ni_m) - G(Au_m) does not depend on m."""

    def compare(model: ThermoModel, left: int, reach: float | None) -> float:
        stack, *pure = _stack(left, left), _stack(2 * left, 0), _stack(0, 2 * left)
        energies, shares = zip(*(_own_gibbs(model, cell) for cell in (stack, *pure)), strict=True)
        if reach is not None:
            z, length = stack.positions[:, 2], stack.cell[2, 2]
            interface = np.minimum.reduce([np.abs(z), np.abs(z - length / 2), np.abs(z - length)])
            far, is_ni = torch.as_tensor(interface > reach), torch.as_tensor(stack.numbers == NI)
            assert far.sum() >= 8
            with torch.no_grad():
                mixed, nickel, gold = (model.encode(**_inputs([cell])).experimental for cell in (stack, *pure))
            expected = torch.where(is_ni.unsqueeze(1), nickel, gold)
            torch.testing.assert_close(mixed[far], expected[far], rtol=1e-5, atol=1e-6)
            assert float((shares[0] - torch.where(is_ni, shares[1], shares[2]))[far].abs().max()) < 1e-5
        return energies[0] - 0.5 * (energies[1] + energies[2])

    small, large, reach = (8, 12, 10.0) if passes == 1 else (12, 16, 13.0)
    model = _models(local=True, **_options(passes, weights))
    assert abs(compare(model, large, reach) - compare(model, small, reach)) < 1e-4
    if passes == 1:  # the structure means give an error proportional to m
        structure = _models(local=True, **ATOMWISE)
        assert abs(compare(structure, large, None) - compare(structure, small, None)) > 1e-3


@VARIANTS
def test_frozen_base_computes_the_means_of_the_adapter(passes: int, weights: str) -> None:
    """ThermodynamicHead.coefficients(..., local_means=...) of a base without an adapter, used by the trainers."""

    model = _models(local=True, **_options(passes, weights))
    base = _base(model)
    inputs = _inputs([_stack(2, 2), bulk("NiO", "rocksalt", a=4.17, cubic=True)])
    numbers, *graph = [inputs[name] for name in ("atomic_numbers", "edge_index", "edge_vectors")]
    regions = encode_regions(model.config, numbers, *graph)
    with torch.no_grad():
        encoded = model.encode(**inputs)
        state = base.trunk(inputs["embeddings"], numbers, *graph, inputs["batch"])
        frozen = base.head.coefficients(
            state, inputs["batch"], inputs["reference_volume_A3"], numbers, **regions
        )
        raw = model.head.experimental_raw(state.scalar, frozen, numbers)
    torch.testing.assert_close(frozen.local_mean_composition, encoded.local_mean_composition)
    torch.testing.assert_close(frozen.local_mean_inputs, encoded.local_mean_inputs)
    torch.testing.assert_close(raw, encoded.experimental)


@VARIANTS
def test_adapter_fit_trains_and_saves_with_local_means(tmp_path: Path, passes: int, weights: str) -> None:
    write_inputs(tmp_path)
    folder = train(tmp_path, "run", f"""--terms pressure_shift,metal_offset,composition_offset --element-references
        --loss-terms cp,s,v,form --formation {tmp_path}/formation.parquet --local-rules --local-request atom
        --local-means --local-means-passes {passes} --local-means-weights {weights}""") / "adapter_final"
    loaded, _ = load_model_bundle(folder)
    fields = {"experimental_local_rules": True, **_options(passes, weights)}
    assert {name: getattr(loaded.config, name) for name in fields} == fields
    # the saved adapter gives the same outputs from the trainer's frozen inputs and from encode
    base, _ = load_model_bundle(tmp_path / "base")
    data = torch.load(tmp_path / "features.pt", weights_only=False)
    inputs = FrozenInputs(base, data, torch.device("cpu"), loaded.config)
    scalar, coefficients, numbers = inputs.subset(list(data["polymorph_id"]))
    batch = torch.repeat_interleave(torch.arange(len(data["polymorph_id"])), data["node_ptr"].diff())
    with torch.no_grad():
        raw = loaded.head.experimental_raw(scalar, coefficients, numbers)
        encoded = loaded.encode(
            data["embeddings"], data["atomic_numbers"].long(), data["edge_index"].long(), data["edge_vectors_A"],
            batch, reference_volume_A3=data["reference_volume_A3"],
        )  # fmt: skip
    torch.testing.assert_close(coefficients.local_mean_inputs, encoded.local_mean_inputs, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(raw, encoded.experimental, rtol=1e-5, atol=1e-6)


def cache_teacher(tmp_path: Path, stored: ThermoModel, structures, chunks: dict):
    """A TeacherSet of ``structures`` with the coefficients of the model ``stored``, and its cache.

    ``chunks`` maps chunk paths to structure indices. Returns the teacher set and the cache directories."""

    from tips.fit.level.teacher_set import TeacherSet

    sources = {name: tmp_path / name for name in ("cache", "layers", "l2")}
    stored_numbers, stored_reference, stored_zero, stored_eos = [], [], [], []
    frame = []
    with torch.no_grad():
        for path, members in chunks.items():
            inputs = _inputs([structures[k] for k in members])
            coefficients = stored.encode(**inputs)
            counts = torch.bincount(inputs["batch"]).numpy()
            node_ptr = np.concatenate([[0], np.cumsum(counts)])
            receivers = inputs["edge_index"][1].numpy()
            graph_of_edge = inputs["batch"].numpy()[receivers]
            order = np.argsort(graph_of_edge, kind="stable")
            edge_counts = np.bincount(graph_of_edge, minlength=len(members))
            edge_ptr = np.concatenate([[0], np.cumsum(edge_counts)])
            local_edges = inputs["edge_index"].numpy()[:, order] - node_ptr[graph_of_edge[order]][None, :]
            for directory in sources.values():
                (directory / path).mkdir(parents=True)
            cache = sources["cache"] / path
            np.save(cache / "node_ptr.npy", node_ptr)
            np.save(cache / "edge_ptr.npy", edge_ptr)
            np.save(cache / "edge_index.npy", local_edges)
            np.save(cache / "edge_vectors_A.npy", inputs["edge_vectors"].numpy()[order])
            np.save(cache / "atomic_numbers.npy", inputs["atomic_numbers"].numpy())
            embeddings = inputs["embeddings"].numpy()  # [atoms, 5, 128]: cache 4 x 64 + layers 4 x 64, l2 1 x 128
            np.save(cache / "node_embeddings.npy", embeddings[:, :4, :64])
            np.save(sources["layers"] / path / "node_embeddings_layers.npy", embeddings[:, :4, 64:])
            np.save(sources["l2"] / path / "node_embeddings_l2.npy", embeddings[:, 4:, :])
            stored_numbers.append(inputs["atomic_numbers"])
            stored_reference.append(inputs["reference_volume_A3"])
            stored_zero.append(coefficients.zero_pressure)
            stored_eos.append(coefficients.equation_of_state)
            frame += [(path, row) for row in range(len(members))]
    counts = torch.tensor([len(structures[k]) for members in chunks.values() for k in members])
    teacher = TeacherSet.__new__(TeacherSet)
    teacher.device = torch.device("cpu")
    teacher.frame = pd.DataFrame(frame, columns=["chunk_path", "chunk_row"])
    teacher.counts = counts
    teacher.node_ptr = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(counts, 0)])
    teacher.numbers = torch.cat(stored_numbers)
    teacher.reference = torch.cat(stored_reference)
    teacher.zero = torch.cat(stored_zero)
    teacher.eos = torch.cat(stored_eos)
    teacher.logit = torch.zeros(len(counts))
    teacher.features = torch.zeros(int(counts.sum()), 8)
    teacher.invariants = None
    return teacher, sources


@VARIANTS
def test_teacher_set_computes_the_means_from_the_cache(tmp_path: Path, passes: int, weights: str) -> None:
    model = _models(local=True, **_options(passes, weights))
    base = _base(model)
    structures = [_fcc("Ni", 1, minority="Au"), bulk("NiO", "rocksalt", a=4.17, cubic=True), _stack(1, 1),
                  bulk("Fe", "bcc", a=2.87, cubic=True)]
    chunks = {"rank-0/chunk-0": [0, 1], "rank-0/chunk-1": [2, 3]}
    teacher, sources = cache_teacher(tmp_path, base, structures, chunks)
    report = teacher.set_neighborhood_inputs(base, model.config, sources={k: str(v) for k, v in sources.items()})
    assert report["structures"] == 4 and report["chunks"] == 2 and report["max_dev_zero"] < 1e-4
    _, coefficients, numbers, _ = teacher.batch(np.array([3, 1]))
    inputs = _inputs([structures[3], structures[1]])
    with torch.no_grad():
        encoded = model.encode(**inputs)
    assert torch.equal(numbers, inputs["atomic_numbers"])
    for name in ("local_composition", "local_softness", "local_mean_composition", "local_mean_inputs",
                 "local_instability_logit"):
        torch.testing.assert_close(getattr(coefficients, name), getattr(encoded, name), rtol=1e-4, atol=1e-5)
