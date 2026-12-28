"""Spectral nodes: moments of the head, node selection, batches and losses."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from tips.data import (
    POLYMORPH_QHA_ANCHOR,
    POLYMORPH_QHA_PARTNER,
    SPECTRAL_TEMPERATURES_K,
    _spectral_node_batch,
)
from tips.fit.cache import build_spectral_nodes as nodes
from tips.thermo import (
    BOLTZMANN_EV_PER_K,
    GRUNEISEN_OFFSET,
    SpectralMoments,
    atomwise_spectral_moments,
    murnaghan_volume_and_integral,
    spectral_free_energy,
    spectral_parameters,
    static_parameters,
)
from tips.training import (
    TrainingConfig,
    spectral_node_l1_losses,
    spectral_pair_l1_losses,
)

SCALE = 4000.0


def _coefficients(atoms: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    zero = 0.5 * torch.randn(atoms, 8, generator=generator, dtype=torch.float64)
    zero[:, 6:8] = 0.0  # harmonic free energy only
    eos = 0.3 * torch.randn(atoms, 9, generator=generator, dtype=torch.float64)
    eos[:, 0] = torch.log(torch.full((atoms,), 12.0, dtype=torch.float64))
    eos[:, [1, 2, 4, 5]] = 0.0
    eos[:, 3] = 4.0
    eos[:, 6] = 1.5
    return zero, eos, torch.tensor([0, 0, 1, 1, 1][:atoms], dtype=torch.long)


def test_moments_and_entropy_at_zero_pressure() -> None:
    zero, eos, atom_to_graph = _coefficients(5)
    moments = atomwise_spectral_moments(
        zero,
        eos,
        atom_to_graph,
        torch.zeros(2, dtype=torch.float64),
        torch.tensor([0, 1]),
        SPECTRAL_TEMPERATURES_K,
        temperature_scale_K=SCALE,
    )
    theta, weights = spectral_parameters(zero)
    unit = BOLTZMANN_EV_PER_K * SCALE
    log_atom = (weights * (torch.log(theta) - torch.tensor([1 / 3, 0, 0]))).sum(1) + math.log(unit)
    square_atom = (weights * theta.square() * torch.tensor([0.6, 1, 1])).sum(1) * unit**2
    mean_atom = (weights * theta * torch.tensor([0.75, 1, 1])).sum(1) * unit
    for got, atom in (
        (moments.log_energy, log_atom),
        (moments.square_energy_eV2, square_atom),
        (moments.mean_energy_eV, mean_atom),
    ):
        expected = torch.stack((atom[:2].mean(), atom[2:].mean()))
        torch.testing.assert_close(got, expected)
    # S = -dF/dT of the spectral free energy
    for column, temperature in enumerate(SPECTRAL_TEMPERATURES_K):
        t = torch.full((5,), temperature, dtype=torch.float64, requires_grad=True)
        free = spectral_free_energy(zero, t, temperature_scale_K=SCALE, linear_correction=False)
        (gradient,) = torch.autograd.grad(free.sum(), t)
        entropy = -gradient
        expected = torch.stack((entropy[:2].mean(), entropy[2:].mean()))
        torch.testing.assert_close(moments.entropy_eV_per_atom_K[:, column], expected)


def test_moments_under_compression() -> None:
    zero, eos, atom_to_graph = _coefficients(5, seed=3)
    eos[:, 8] = 0.0  # q = 0: the log scale is -gamma ln(V / V0)
    pressure = torch.tensor([10.0, 25.0], dtype=torch.float64)
    nodes = torch.tensor([0, 1])
    compressed = atomwise_spectral_moments(zero, eos, atom_to_graph, pressure, nodes)
    at_zero = atomwise_spectral_moments(zero, eos, atom_to_graph, torch.zeros(2), nodes)
    volume0, bulk0, derivative = static_parameters(eos)
    _, volume, _ = murnaghan_volume_and_integral(
        volume0, bulk0, derivative, pressure.index_select(0, atom_to_graph)
    )
    gamma = torch.nn.functional.softplus(eos[:, 7] + GRUNEISEN_OFFSET)
    shift = -gamma * torch.log(volume / volume0)
    expected = torch.stack((shift[:2].mean(), shift[2:].mean()))
    torch.testing.assert_close(compressed.log_energy - at_zero.log_energy, expected)
    assert bool(compressed.entropy_eV_per_atom_K.shape == (2, 0))


def test_expanded_nodes_have_finite_gradients() -> None:
    zero, eos, atom_to_graph = _coefficients(5, seed=5)
    zero.requires_grad_(True)
    eos.requires_grad_(True)
    moments = atomwise_spectral_moments(
        zero,
        eos,
        atom_to_graph,
        torch.tensor([-50.0, -1.0, 0.0, 40.0], dtype=torch.float64),
        torch.tensor([0, 0, 1, 1]),
        SPECTRAL_TEMPERATURES_K,
        log_scale_bound=4.0,
    )
    total = sum(value.sum() for value in moments)
    assert torch.isfinite(total)
    total.backward()
    assert torch.isfinite(zero.grad).all() and torch.isfinite(eos.grad).all()
    assert zero.grad[:, :6].abs().sum() > 0 and eos.grad[:, 7].abs().sum() > 0


def _arrays(classes: list[int], pressure: list[float]) -> dict[str, np.ndarray]:
    n = len(classes)
    strain = 0.01 * (np.arange(n) - 2)  # center at index 2
    temperatures = np.arange(0.0, 4005.0, 5.0)
    entropy = np.tile(np.linspace(0.0, 1.0, temperatures.size)[:, None], (1, n)) * 1.0e-4
    return {
        "all_linear_strain": strain,
        "all_volume_A3_per_atom": 10.0 * (1.0 + strain) ** 3,
        "all_static_pressure_GPa": np.asarray(pressure, dtype=np.float64),
        "all_node_class": np.asarray(classes, dtype=np.int8),
        "all_zero_point_energy_ev_per_atom": np.full(n, 0.03),
        "all_integrated_mode_count_per_atom": np.full(n, 3.0),
        "all_log_mode_energy_sum_per_atom": np.full(n, 3.0 * math.log(0.02)),
        "all_mean_square_mode_energy_ev2": np.full(n, 5.0e-4),
        "all_entropy_ev_per_atom_K": entropy,
        "temperatures_K": temperatures,
        "relaxed_linear_strain": strain,
        "relaxed_in_center_connected_branch": np.ones(n, dtype=bool),
        "relaxed_phase_preserved": np.ones(n, dtype=bool),
        "relaxed_optimizer_converged": np.ones(n, dtype=bool),
    }


def test_node_selection() -> None:
    # Compression ends at the unstable node, and expansion where the pressure does not fall.
    arrays = _arrays([-1, 1, 1, 1, 1], [12.0, 6.0, 0.1, -3.0, -2.0])
    selected, record = nodes.select_spectral_nodes(arrays, 10.0)
    assert record["stop"] == "ok"
    np.testing.assert_allclose(selected["pressure"], [-3.0, 0.1, 6.0])
    np.testing.assert_array_equal(selected["center"], [False, True, False])
    np.testing.assert_allclose(selected["log_energy"], math.log(0.02))
    np.testing.assert_allclose(selected["mean_energy"], 0.02)
    assert selected["entropy"].shape == (3, len(SPECTRAL_TEMPERATURES_K))
    _, unstable = nodes.select_spectral_nodes(_arrays([1, 1, -1, 1, 1], [12, 6, 0, -3, -6]), 10.0)
    assert unstable["stop"] == "no_stable_center"
    _, mismatch = nodes.select_spectral_nodes(arrays, 11.0)
    assert mismatch["stop"] == "volume_mismatch"


def _sample(nodes: int, role: int = -1, key: int = -1, center: int = 0) -> dict:
    flags = np.zeros(nodes, dtype=bool)
    if nodes:
        flags[center] = True
    return {
        "spectral_node_pressure_GPa": torch.arange(nodes, dtype=torch.float64),
        "spectral_node_volume_A3_per_atom": torch.ones(nodes, dtype=torch.float64),
        "spectral_node_center": torch.as_tensor(flags),
        "spectral_node_log_energy": torch.full((nodes,), math.log(0.02), dtype=torch.float64),
        "spectral_node_mean_energy_eV": torch.full((nodes,), 0.02, dtype=torch.float64),
        "spectral_node_square_energy_eV2": torch.full((nodes,), 5.0e-4, dtype=torch.float64),
        "spectral_node_entropy_eV_per_atom_K": torch.zeros(
            (nodes, len(SPECTRAL_TEMPERATURES_K)), dtype=torch.float64
        ),
        "spectral_pair": torch.tensor([role, key]),
    }


def test_batch_maps_nodes_and_pairs() -> None:
    samples = [
        _sample(2),
        _sample(3, POLYMORPH_QHA_ANCHOR, 7, center=1),
        _sample(1, POLYMORPH_QHA_PARTNER, 7),
        _sample(0),
        _sample(2, POLYMORPH_QHA_ANCHOR, 9),  # its partner has no nodes
        _sample(0, POLYMORPH_QHA_PARTNER, 9),
    ]
    batch = _spectral_node_batch(samples)
    torch.testing.assert_close(
        batch["spectral_node_to_graph"], torch.tensor([0, 0, 1, 1, 1, 2, 4, 4])
    )
    torch.testing.assert_close(
        batch["spectral_node_anchor"],
        torch.tensor([True, True, False, False, False, False, False, False]),
    )
    torch.testing.assert_close(batch["spectral_pair_node_index"], torch.tensor([[3, 5]]))
    assert batch["spectral_node_entropy_eV_per_atom_K"].shape == (8, len(SPECTRAL_TEMPERATURES_K))


def test_losses() -> None:
    samples = [
        _sample(2),
        _sample(1, POLYMORPH_QHA_ANCHOR, 3),
        _sample(1, POLYMORPH_QHA_PARTNER, 3),
    ]
    batch = _spectral_node_batch(samples)
    batch["node_to_graph"] = torch.tensor([0, 1, 2])
    nodes = batch["spectral_node_pressure_GPa"].shape[0]
    exact = SpectralMoments(
        batch["spectral_node_log_energy"].double(),
        batch["spectral_node_mean_energy_eV"].double(),
        batch["spectral_node_square_energy_eV2"].double(),
        batch["spectral_node_entropy_eV_per_atom_K"].double(),
    )
    config = TrainingConfig(
        spectral_node_log_weight=1.0,
        spectral_node_mean_weight=1.0,
        spectral_node_square_weight=1.0,
        spectral_node_entropy_weight=1000.0,
        qha_pair_rate=0.1,
        spectral_pair_weight=2.0,
    )
    total, reported, count = spectral_node_l1_losses(exact, batch, config)
    assert count == 1 and float(total) == pytest.approx(0.0, abs=1e-6)
    shifted = exact._replace(log_energy=exact.log_energy + torch.tensor([0.1, 0.3, 0.0, 0.2]))
    total, reported, _ = spectral_node_l1_losses(shifted, batch, config)
    # The two nodes of the draw outside the pair count.
    assert float(reported["spectral_node_log"]) == pytest.approx(0.2, rel=1e-5)
    pair_total, pair_reported, pairs = spectral_pair_l1_losses(shifted, batch, config)
    assert pairs == 1
    assert float(pair_reported["spectral_pair_log"]) == pytest.approx(0.2, rel=1e-5)
    assert float(pair_total) == pytest.approx(0.4, rel=1e-5)
    assert nodes == 4
