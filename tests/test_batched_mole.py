"""The batched MoLE layer against fairchem's layer, and uma-s-1p1 with it (skipped without the checkpoint)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from ase.build import bulk
from conftest import uma_available
from torch import nn

from tips import batched_mole
from tips.foundation import FOUNDATION_CHECKPOINT_ENVIRONMENT, FrozenFoundation

mole = pytest.importorskip("fairchem.core.models.uma.nn.mole")

SIZES = (3, 0, 5, 4, 9, 1, 7, 7, 2, 12)  # rows per structure


def _layer(*, bias: bool, dtype: torch.dtype, sizes=SIZES, experts: int = 4, seed: int = 0):
    torch.manual_seed(seed)
    tensors = mole.MOLEGlobals(expert_mixing_coefficients=None, mole_sizes=None)
    layer = mole.MOLE(experts, 8, 6, tensors, bias=bias).to(dtype)
    tensors.mole_sizes = torch.tensor(sizes, dtype=torch.int32)
    tensors.expert_mixing_coefficients = torch.softmax(torch.randn(len(sizes), experts, dtype=dtype), dim=1)
    return layer, tensors


def _forward_and_gradient(layer, x):
    x = x.detach().requires_grad_(True)
    y = layer(x)
    (gradient,) = torch.autograd.grad(y.square().sum(), x)
    return y.detach(), gradient


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("inner", [(), (2,), (3, 2)])
def test_batched_layer_reproduces_the_stock_layer(dtype, bias, inner, monkeypatch):
    layer, _ = _layer(bias=bias, dtype=dtype)
    x = torch.randn(sum(SIZES), *inner, 8, dtype=dtype)
    reference, reference_gradient = _forward_and_gradient(layer, x)
    holder = nn.ModuleList([layer])
    assert batched_mole.install(holder) == 1 and batched_mole.installed(holder)
    assert isinstance(layer, mole.MOLE) and type(layer) is batched_mole.batched_class()
    calls = []
    original = batched_mole._batched_forward

    def spy(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(batched_mole, "_batched_forward", spy)
    result, gradient = _forward_and_gradient(layer, x)
    assert calls, "the batched products did not run"
    assert result.shape == reference.shape == (sum(SIZES), *inner, 6)
    # only the summation order differs
    tolerance = {"rtol": 1e-12, "atol": 1e-12} if dtype == torch.float64 else {"rtol": 1e-5, "atol": 1e-6}
    torch.testing.assert_close(result, reference, **tolerance)
    torch.testing.assert_close(gradient, reference_gradient, **tolerance)
    assert batched_mole.uninstall(holder) == 1 and type(layer) is mole.MOLE
    assert torch.equal(layer(x), reference)


@pytest.mark.parametrize(
    "case", ["one_structure", "one_with_rows", "chunk", "short_sizes", "few_coefficients", "no_rows"]
)
def test_calls_outside_the_batched_path_run_the_stock_forward(case, monkeypatch):
    sizes = {"one_structure": (9,), "one_with_rows": (0, 9, 0)}.get(case, SIZES)
    layer, tensors = _layer(bias=True, dtype=torch.float64, sizes=sizes)
    rows = sum(sizes)
    if case == "chunk":  # a chunk of an activation checkpoint
        tensors.ac_start_idx, rows = 4, 16
    elif case == "short_sizes":  # sizes that do not cover the input
        rows += 3
    elif case == "few_coefficients":
        tensors.expert_mixing_coefficients = tensors.expert_mixing_coefficients[:1]
    elif case == "no_rows":
        tensors.mole_sizes = torch.zeros(len(sizes), dtype=torch.int32)
        rows = 0
    x = torch.randn(rows, 8, dtype=torch.float64)
    try:
        reference = mole.MOLE.forward(layer, x)
    except (IndexError, AssertionError, RuntimeError) as error:
        reference = error
    batched_mole.install(nn.ModuleList([layer]))
    monkeypatch.setattr(batched_mole, "_batched_forward", lambda *args: pytest.fail("the batched products ran"))
    if isinstance(reference, Exception):
        with pytest.raises(type(reference)):
            layer(x)
    else:
        assert torch.equal(layer(x), reference)


def test_the_plan_follows_the_sizes_of_every_call():
    layer, tensors = _layer(bias=True, dtype=torch.float64)
    batched_mole.install(nn.ModuleList([layer]))
    for sizes in (SIZES, (5, 5, 5), (1, 30, 2, 0, 4), SIZES):
        tensors.mole_sizes = torch.tensor(sizes, dtype=torch.int32)
        tensors.expert_mixing_coefficients = torch.softmax(torch.randn(len(sizes), 4, dtype=torch.float64), 1)
        x = torch.randn(sum(sizes), 2, 8, dtype=torch.float64)
        torch.testing.assert_close(layer(x), mole.MOLE.forward(layer, x), rtol=1e-12, atol=1e-12)
    # the same tensor with other values
    tensors.mole_sizes[0] += 2
    x = torch.randn(int(tensors.mole_sizes.sum()), 8, dtype=torch.float64)
    torch.testing.assert_close(layer(x), mole.MOLE.forward(layer, x), rtol=1e-12, atol=1e-12)


def test_plan_buckets_cover_every_row_once():
    sizes = np.array(SIZES)
    plan = batched_mole._build_plan(sizes, torch.device("cpu"), (b"", "cpu"))
    assert plan.usable and plan.rows == sizes.sum() and plan.systems == sizes.size
    gathered = []
    for bucket in plan.buckets:
        members = sizes[bucket.systems.numpy()]
        assert bucket.width == members.max() and members.max() <= batched_mole.SIZE_RATIO * members.min()
        gathered.append(bucket.gather.numpy()[bucket.select.numpy()])
    order = np.concatenate(gathered)
    assert sorted(order.tolist()) == list(range(sizes.sum()))
    assert np.array_equal(order[plan.inverse.numpy()], np.arange(sizes.sum()))
    assert not batched_mole._build_plan(np.array([0, 6, 0]), torch.device("cpu"), (b"", "cpu")).usable


def test_install_requires_a_supported_fairchem(monkeypatch):
    import fairchem.core

    layer, _ = _layer(bias=True, dtype=torch.float32)
    holder = nn.ModuleList([layer])
    state = {name: value.clone() for name, value in holder.state_dict().items()}
    assert batched_mole.compatibility() is None
    assert batched_mole.stock_digest() == batched_mole.SUPPORTED_FAIRCHEM[fairchem.core.__version__]

    monkeypatch.setattr(fairchem.core, "__version__", "0.0.0")
    assert "not a supported version" in batched_mole.compatibility()
    assert batched_mole.install(holder) == 0 and type(layer) is mole.MOLE
    monkeypatch.undo()

    stock = mole.MOLE.forward

    def changed(self, x):
        return stock(self, x)

    monkeypatch.setattr(mole.MOLE, "forward", changed)
    assert "not the supported source" in batched_mole.compatibility()
    assert batched_mole.install(holder) == 0 and type(layer) is mole.MOLE
    monkeypatch.undo()

    assert batched_mole.install(holder) == 1
    assert batched_mole.install(holder) == 0
    after = holder.state_dict()
    assert after.keys() == state.keys() and all(torch.equal(after[k], state[k]) for k in state)
    assert batched_mole.uninstall(holder) == 1 and not batched_mole.installed(holder)


@pytest.fixture(scope="module")
def foundation():
    if not uma_available():
        pytest.skip("uma-s-1p1 is not available offline")
    return FrozenFoundation(device="cpu", derivatives=False)


def _crystals():
    rattled = bulk("NaCl", "rocksalt", a=5.6, cubic=True)
    rattled.rattle(stdev=0.05, seed=3)
    return [bulk("Fe", "bcc", a=2.87), bulk("MgO", "rocksalt", a=4.21), rattled, bulk("Si", "diamond", a=5.43)]


def test_uma_predictor_runs_the_batched_layers_by_default(foundation):
    structures = _crystals()
    assert foundation.batched_mole
    layers = [m for m in foundation.model.modules() if isinstance(m, mole.MOLE)]
    assert len(layers) == 24 and all(type(m) is batched_mole.batched_class() for m in layers)
    batched = foundation.evaluate(structures)
    encoded = foundation.encode(structures, channels=9, blocks=(0, 1, 2))
    assert not foundation.set_batched_mole(False)
    try:
        stock = foundation.evaluate(structures)
        stock_encoded = foundation.encode(structures, channels=9, blocks=(0, 1, 2))
    finally:
        assert foundation.set_batched_mole(True)
    for (energy, forces, stress), (energy0, forces0, stress0), atoms in zip(batched, stock, structures, strict=True):
        assert forces.dtype == np.float32 and forces.shape == (len(atoms), 3) and stress.shape == (6,)
        assert abs(energy - energy0) / len(atoms) <= 1e-5
        np.testing.assert_allclose(forces, forces0, atol=1e-4)
        np.testing.assert_allclose(stress, stress0, atol=1e-5)
    torch.testing.assert_close(encoded.embeddings, stock_encoded.embeddings, rtol=0, atol=1e-4)
    for block, block0 in zip(encoded.block_embeddings, stock_encoded.block_embeddings, strict=True):
        torch.testing.assert_close(block, block0, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(encoded.static_energy_eV, stock_encoded.static_energy_eV, rtol=0, atol=1e-4)


def test_evaluate_returns_what_the_calculator_stores(foundation):
    """Same inputs and dtypes, and values within the run-to-run noise of the forward pass."""

    calculator = foundation.calculator()
    for atoms in _crystals()[:2]:
        probe = atoms.copy()
        probe.calc = calculator
        reference = calculator.a2g(atoms)
        batch = foundation._collate([foundation.calculator().a2g(atoms)], otf_graph=True)
        for key in ("pos", "cell", "atomic_numbers", "natoms", "pbc", "charge", "spin", "batch"):
            assert torch.equal(getattr(batch, key), getattr(reference, key)), key
        energy, forces, stress = foundation.evaluate([atoms])[0]
        assert abs(energy - probe.get_potential_energy()) <= 1e-6 * len(atoms)
        assert forces.dtype == calculator.results["forces"].dtype and forces.shape == (len(atoms), 3)
        assert stress.dtype == calculator.results["stress"].dtype and stress.shape == (6,)
        np.testing.assert_allclose(forces, calculator.results["forces"], rtol=0, atol=1e-5)
        np.testing.assert_allclose(stress, calculator.results["stress"], rtol=0, atol=1e-6)


def test_explicit_checkpoint_loads_the_same_foundation(foundation, monkeypatch):
    """A local checkpoint file gives the embeddings and energies of the registry's model, within the run-to-run noise."""

    from fairchem.core.calculate.pretrained_mlip import pretrained_checkpoint_path_from_name

    path = pretrained_checkpoint_path_from_name("uma-s-1p1")
    monkeypatch.setenv(FOUNDATION_CHECKPOINT_ENVIRONMENT, path)
    local = FrozenFoundation(device="cpu", derivatives=False)
    assert local.checkpoint == Path(path)
    structures = _crystals()
    expected = foundation.encode(structures, channels=9, blocks=(0, 1, 2))
    got = local.encode(structures, channels=9, blocks=(0, 1, 2))
    torch.testing.assert_close(got.embeddings, expected.embeddings, rtol=0, atol=1e-4)
    torch.testing.assert_close(got.static_energy_eV, expected.static_energy_eV, rtol=0, atol=1e-4)
