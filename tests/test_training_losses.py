"""Losses, penalties and loss-weight schedules of tips.training on small hand-made batches."""

from __future__ import annotations

import dataclasses
import math

import pytest
import torch
import torch.nn.functional as F

from tips.data import CACHE_LABEL_FIELDS
from tips.thermo import (
    BOLTZMANN_EV_PER_K,
    StaticIsotherm,
    ThermoOutput,
    atomwise_thermodynamic_response,
)
from tips.training import (
    GIBBS_FIELD,
    LOSS_WEIGHT_GROUP_FIELDS,
    TrainingConfig,
    anharmonic_volume_exponent_terms,
    bounded_bulk_modulus_error,
    instability_gate_terms,
    instability_targets,
    loss_weight_multipliers,
    masked_l1_losses,
    md_pair_losses,
    md_polymorph_loss,
    mode_masked_l1_losses,
    physics_penalty,
    physics_queries,
    qha_pair_losses,
    scheduled_training_weights,
    static_node_l1_losses,
)
from tips.training.config import _default_loss_weights


def test_masked_l1_uses_independent_per_field_masks() -> None:
    predictions = ThermoOutput(*(torch.tensor([1.0, 4.0]) for _ in CACHE_LABEL_FIELDS))
    targets = torch.zeros((2, len(CACHE_LABEL_FIELDS)))
    valid = torch.ones_like(targets, dtype=torch.bool)
    valid[1, 0] = False
    valid[0, 1] = False
    weights = {name: 1.0 for name in CACHE_LABEL_FIELDS}
    loss, fields, counts = masked_l1_losses(predictions, targets, valid, weights)
    assert loss.item() == pytest.approx(15.0)
    assert fields[GIBBS_FIELD].item() == pytest.approx(1.0)
    assert fields[CACHE_LABEL_FIELDS[1]].item() == pytest.approx(4.0)
    assert counts[GIBBS_FIELD] == 1
    assert counts[CACHE_LABEL_FIELDS[1]] == 1
    assert all(counts[name] == 2 for name in CACHE_LABEL_FIELDS[2:])


@pytest.fixture
def grouped() -> dict:
    """Quantum (0), classical (1) and MD (2) queries with Gibbs errors 0.1 to 0.6. MD states have only a Gibbs label."""

    ones = torch.ones(6, dtype=torch.float64)
    gibbs = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=torch.float64)
    targets = torch.zeros(6, 6, dtype=torch.float64)
    targets[:, 1:] = 1.0
    valid = torch.ones(6, 6, dtype=torch.bool)
    valid[4:, 1:] = False
    return {
        "output": ThermoOutput(gibbs, ones, ones, ones, ones, ones),
        "targets": targets,
        "target_valid": valid,
        "query_mode": torch.tensor([0, 0, 0, 1, 2, 2]),
        "loss_weights": _default_loss_weights(),
        "training": TrainingConfig(classical_loss_weight=0.5, md_state_loss_weight=2.0),
    }


def test_mode_groups_have_their_own_errors_and_weights(grouped: dict) -> None:
    total, losses, counts = mode_masked_l1_losses(**grouped)
    assert float(losses["gibbs_residual_eV_per_atom"]) == pytest.approx(0.2)
    assert float(losses["classical_gibbs_residual_eV_per_atom"]) == pytest.approx(0.4)
    assert float(losses["md_state_gibbs_residual_eV_per_atom"]) == pytest.approx(0.55)
    assert counts["gibbs_residual_eV_per_atom"] == 3 and counts["md_state_gibbs_residual_eV_per_atom"] == 2
    assert "md_state_volume_A3_per_atom" not in losses
    assert float(total) == pytest.approx(0.2 + 0.5 * 0.4 + 2.0 * 0.55)

    # A scheduled quantum weight scales the quantum term and leaves the logged errors unweighted.
    scaled = mode_masked_l1_losses(**grouped, quantum_weight=0.25)
    assert float(scaled[0]) == pytest.approx(0.25 * 0.2 + 0.5 * 0.4 + 2.0 * 0.55)
    assert {key: float(value) for key, value in scaled[1].items()} == {k: float(v) for k, v in losses.items()}

    # With quantum queries only, the loss is that of masked_l1_losses.
    plain = mode_masked_l1_losses(**(grouped | {"query_mode": torch.zeros(6, dtype=torch.long)}))
    reference = masked_l1_losses(
        grouped["output"], grouped["targets"], grouped["target_valid"], grouped["loss_weights"]
    )
    assert float(plain[0]) == pytest.approx(float(reference[0]))


def test_bulk_modulus_bound_drops_breakdown_labels_and_collapsed_states() -> None:
    # Rows: a normal query, a breakdown label (5000 GPa), a prediction above the bound, a clamped
    # prediction (dV/dP >= 0 gives B = V x 1e12) and a collapsed (negative-volume) prediction.
    bulk = torch.tensor([120.0, 150.0, 2000.0, 1.0e13, 90.0], dtype=torch.float64)
    volume = torch.tensor([10.0, 10.0, 10.0, 10.0, -5.0], dtype=torch.float64)
    expansion = torch.full((5,), 3.0e-5, dtype=torch.float64)
    ones = torch.ones(5, dtype=torch.float64)
    bulk.requires_grad_(True)
    output = ThermoOutput(ones, volume, ones, ones, bulk, expansion)
    targets = torch.ones(5, len(CACHE_LABEL_FIELDS), dtype=torch.float64)
    targets[:, 1] = 10.0
    targets[:, 4] = torch.tensor([100.0, 5000.0, 300.0, 300.0, 100.0], dtype=torch.float64)
    targets[:, 5] = 2.0e-5
    valid = torch.ones(5, len(CACHE_LABEL_FIELDS), dtype=torch.bool)
    weights = _default_loss_weights()
    modes = torch.zeros(5, dtype=torch.long)

    plain = mode_masked_l1_losses(output, targets, valid, modes, weights, TrainingConfig())
    bounded = mode_masked_l1_losses(
        output, targets, valid, modes, weights, TrainingConfig(bulk_modulus_max_GPa=1000.0)
    )
    assert plain[2]["bulk_modulus_GPa"] == 5 and plain[2]["thermal_expansion_1_per_K"] == 5
    # The breakdown label and the collapsed state lose their bulk-modulus and expansion labels only.
    assert bounded[2]["bulk_modulus_GPa"] == 3 and bounded[2]["thermal_expansion_1_per_K"] == 3
    assert bounded[2]["volume_A3_per_atom"] == 5 and bounded[2]["gibbs_residual_eV_per_atom"] == 5
    # Reported values stay mean absolute errors over the kept rows.
    reported = (20.0 + 1700.0 + (1.0e13 - 300.0)) / 3.0
    assert float(bounded[1]["bulk_modulus_GPa"]) == pytest.approx(reported)
    expansion_key = "thermal_expansion_1_per_K"
    torch.testing.assert_close(bounded[1][expansion_key], plain[1][expansion_key])
    # Above the bound the error continues as (B_max - label) + B_max (1 - B_max / B).
    (gradient,) = torch.autograd.grad(bounded[0], bulk)
    scale = weights["bulk_modulus_GPa"] / 3.0
    expected = torch.tensor([1.0, 0.0, 0.25, 1.0e-20, 0.0], dtype=torch.float64) * scale
    torch.testing.assert_close(gradient, expected, rtol=1e-9, atol=1e-30)
    (plain_gradient,) = torch.autograd.grad(plain[0], bulk)
    signs = torch.tensor([1.0, -1.0, 1.0, 1.0, -1.0], dtype=torch.float64)
    torch.testing.assert_close(plain_gradient, signs * weights["bulk_modulus_GPa"] / 5.0)


def test_bounded_bulk_modulus_error_is_l1_then_linear_in_the_compliance() -> None:
    label = torch.tensor(300.0, dtype=torch.float64)
    mask = torch.tensor([True])

    def error(value: float) -> tuple[float, float]:
        prediction = torch.tensor([value], dtype=torch.float64, requires_grad=True)
        total = bounded_bulk_modulus_error(prediction, label.reshape(1), mask, 1000.0)
        (slope,) = torch.autograd.grad(total, prediction)
        return float(total.detach()), float(slope)

    assert error(250.0) == pytest.approx((50.0, -1.0))
    assert error(900.0) == pytest.approx((600.0, 1.0))
    below, above = error(1000.0 - 1.0e-6), error(1000.0 + 1.0e-6)  # value and slope continuous
    assert below[0] == pytest.approx(above[0], abs=1e-5)
    assert below[1] == pytest.approx(above[1], abs=1e-5)
    # Bounded by 2 B_max - label, with the slope -B_max^2 in the compliance 1 / B.
    for value in (2.0e3, 1.0e5, 1.0e13):
        total, slope = error(value)
        assert total == pytest.approx(700.0 + 1000.0 * (1.0 - 1000.0 / value))
        assert total < 1700.0
        assert -slope * value**2 == pytest.approx(-(1000.0**2))
    masked = bounded_bulk_modulus_error(
        torch.tensor([1.0e13]), torch.tensor([float("nan")]), torch.tensor([False]), 1000.0
    )
    assert float(masked) == 0.0


def _hot_soft_atom() -> tuple[torch.Tensor, torch.Tensor]:
    """Raw head coefficients (gruneisen form) of one atom whose dV/dP crosses zero as T grows.

    B0 200 GPa, B' 1.5, Grueneisen gamma 8 with volume exponent q -2.5 and a 100 K spectrum. Atoms like this one,
    trained on breakdown labels of 1e3-6e4 GPa, caused gradient spikes.
    """

    def inverse_softplus(value: float) -> float:
        return value + math.log(-math.expm1(-value))

    eos = torch.zeros(1, 9, dtype=torch.float64)
    eos[0, 3] = inverse_softplus(200.0 - 1.0e-3) - 100.0  # B0 above bulk_init_offset_GPa = 100
    eos[0, 6] = inverse_softplus(1.5 - 1.001)
    eos[0, 7] = inverse_softplus(8.0) - 1.2
    eos[0, 8] = 3.0 * math.atanh(-2.5 / 3.0)
    zero = torch.zeros(1, 10, dtype=torch.float64)
    offsets = torch.tensor((-2.39, -3.26, -1.82), dtype=torch.float64)
    zero[0, :3] = inverse_softplus(100.0 / 4000.0 - 1.0e-4) - offsets
    return zero, eos


def test_bulk_modulus_bound_keeps_the_gradient_of_a_pole_state_finite() -> None:
    zero, eos = _hot_soft_atom()
    eos.requires_grad_(True)
    temperature = torch.tensor([300.0, 2000.0, 3600.0, 3600.0], dtype=torch.float64)
    pressure = torch.tensor([10.0, 1.0, 10.0, 10.0], dtype=torch.float64)
    output = atomwise_thermodynamic_response(
        zero,
        eos,
        torch.zeros(1, dtype=torch.long),
        temperature,
        pressure,
        torch.zeros(4, dtype=torch.long),
        reference_volume_A3=torch.tensor([10.0], dtype=torch.float64),
        thermal_basis="spectral",
        eos_form="gruneisen",
        statistics="quantum_zp",
        anharmonic=True,
        anharmonic_bound_eV=3.0,
        linear_correction=False,
        gruneisen_log_scale_bound=4.0,
        bulk_init_offset_GPa=100.0,
        derivatives="reverse",
    )
    bulk = output.bulk_modulus_GPa.detach()
    assert 200.0 < float(bulk[0]) < 300.0 and 400.0 < float(bulk[1]) < 500.0  # stiffening
    assert bool((bulk[2:] > 1.0e12).all())  # past the pole: dV/dP >= 0, B = V x 1e12
    assert bool((output.volume_A3_per_atom > 0.0).all())
    targets = torch.full((4, len(CACHE_LABEL_FIELDS)), float("nan"), dtype=torch.float64)
    targets[:, 4] = torch.tensor([250.0, 400.0, 300.0, 5000.0], dtype=torch.float64)
    valid = torch.zeros(4, len(CACHE_LABEL_FIELDS), dtype=torch.bool)
    valid[:, 4] = True
    weights = _default_loss_weights()

    def gradient_norm(rows: list[int], bound: float | None) -> float:
        selected = torch.zeros_like(valid)
        selected[rows] = valid[rows]
        loss, _, _ = masked_l1_losses(
            output, targets, selected, weights, bulk_modulus_max_GPa=bound
        )
        (gradient,) = torch.autograd.grad(loss, eos, retain_graph=True)
        assert bool(torch.isfinite(gradient).all())
        return float(gradient.norm())

    normal = gradient_norm([0], None)
    assert gradient_norm([0], 1000.0) == pytest.approx(normal)  # unchanged below the bound
    assert gradient_norm([1], 1000.0) == pytest.approx(gradient_norm([1], None))
    # A clamped prediction trained with the plain L1 has a ~1e12-times larger gradient: the spike.
    for row in (2, 3):
        assert gradient_norm([row], None) > 1.0e9 * normal
        assert gradient_norm([row], 1000.0) < normal
    assert gradient_norm([0, 1, 2, 3], 1000.0) < 100.0 * normal


def test_static_node_losses_average_each_structure_before_the_batch() -> None:
    # structure 0: three nodes, structure 1: none, structure 2: one node
    static = StaticIsotherm(
        torch.tensor([0.010, 0.020, 0.030, 0.5], dtype=torch.float64, requires_grad=True),
        torch.tensor([10.0, 9.0, 8.0, 5.0], dtype=torch.float64),
    )
    batch = {
        "node_to_graph": torch.tensor([0, 0, 1, 2, 2]),
        "static_node_to_graph": torch.tensor([0, 0, 0, 2]),
        "static_node_enthalpy_eV_per_atom": torch.tensor([0.0, 0.0, 0.0, 0.4]),
        "static_node_volume_A3_per_atom": torch.tensor([10.0, 9.0, 8.3, 5.5]),
    }
    training = TrainingConfig(static_node_enthalpy_weight=2.0, static_node_volume_weight=0.5)
    total, reported, count = static_node_l1_losses(static, batch, training)
    assert count == 2
    enthalpy = (0.02 + 0.1) / 2  # structure means 0.02 and 0.1
    volume = (0.1 + 0.5) / 2
    assert float(reported["static_node_enthalpy_eV_per_atom"]) == pytest.approx(enthalpy)
    assert float(reported["static_node_volume_A3_per_atom"]) == pytest.approx(volume)
    assert float(total) == pytest.approx(2.0 * enthalpy + 0.5 * volume)
    total.backward()
    torch.testing.assert_close(
        static.enthalpy_eV_per_atom.grad,
        torch.tensor([1 / 3, 1 / 3, 1 / 3, 1.0], dtype=torch.float64) * 2.0 / 2,
    )


def test_anharmonic_volume_exponent_prior_averages_structures() -> None:
    exponent = torch.tensor([3.0, 5.0, 4.0, 1.0], dtype=torch.float64, requires_grad=True)
    terms = anharmonic_volume_exponent_terms(exponent, torch.tensor([0, 0, 1, 1]), 4.0)
    # Structures: mean (k - 4)^2 = (1 + 1) / 2 and (0 + 9) / 2. Structure k means 4.0 and 2.5.
    assert float(terms["anharmonic_volume_exponent_l2"]) == pytest.approx((1.0 + 4.5) / 2)
    assert float(terms["anharmonic_volume_exponent_mean"]) == pytest.approx(3.25)
    assert float(terms["anharmonic_volume_exponent_std"]) == pytest.approx(0.75)
    assert not terms["anharmonic_volume_exponent_mean"].requires_grad
    (gradient,) = torch.autograd.grad(terms["anharmonic_volume_exponent_l2"], exponent)
    # d/dk_i = 2 (k_i - prior) / (atoms of the structure * structures)
    torch.testing.assert_close(gradient, torch.tensor([-0.5, 0.5, 0.0, -1.5], dtype=torch.float64))


def test_instability_targets_follow_the_log_depth_ramp() -> None:
    frequency = torch.tensor([0.3, 0.0, -0.05, -0.1, -10.0**-0.5, -1.0, -6.0, math.nan])
    target = instability_targets(frequency, 0.1, 1.0)
    expected = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, math.nan])
    torch.testing.assert_close(target, expected, equal_nan=True)
    # Other thresholds: log-linear between -0.2 and -3.2 THz (half way at -0.8).
    torch.testing.assert_close(
        instability_targets(torch.tensor([-0.2, -0.8, -3.2]), 0.2, 3.2), torch.tensor([0.0, 0.5, 1.0])
    )


def test_instability_gate_terms_are_a_masked_bce_with_group_diagnostics() -> None:
    logit = torch.tensor([2.0, -1.0, 0.5, 3.0], requires_grad=True)
    target = torch.tensor([1.0, 0.0, 0.25, math.nan])
    offset = torch.tensor([-0.004, -0.002, 0.0, -0.001, -0.003, -0.006])
    graphs = torch.tensor([0, 0, 1, 2, 3, 3])
    terms = instability_gate_terms(logit, target, offset, graphs)
    expected = F.binary_cross_entropy_with_logits(logit[:3], target[:3])
    torch.testing.assert_close(terms["instability_gate_bce"], expected)
    gate = torch.sigmoid(logit.detach())
    torch.testing.assert_close(terms["instability_gate_unstable"], gate[0])
    torch.testing.assert_close(terms["instability_gate_stable"], gate[1:3].mean())
    torch.testing.assert_close(terms["instability_unstable_fraction"], torch.tensor(1.0 / 3.0))
    torch.testing.assert_close(terms["instability_offset_unstable"], torch.tensor(-0.003))
    torch.testing.assert_close(terms["instability_offset_stable"], torch.tensor(-0.0005))
    (gradient,) = torch.autograd.grad(terms["instability_gate_bce"], logit)
    torch.testing.assert_close(gradient[:3], (gate[:3] - target[:3]) / 3.0)
    assert float(gradient[3]) == 0.0  # unlabeled structures are left out
    for name, value in terms.items():
        assert value.requires_grad == (name == "instability_gate_bce")
    none = instability_gate_terms(logit, torch.full((4,), math.nan), offset, graphs)
    assert float(none["instability_gate_bce"]) == 0.0


def test_md_pair_losses_use_pressure_differences_and_volume_tolerance() -> None:
    gibbs = torch.tensor([0.10, 0.25, 0.30, 0.42], dtype=torch.float64)
    volume = torch.tensor([10.0, 9.0, 12.0, 11.0], dtype=torch.float64)
    ones = torch.ones(4, dtype=torch.float64)
    output = ThermoOutput(gibbs, volume, ones, ones, ones, ones)
    pairs = torch.tensor([[0, 1], [2, 3]])
    terms = md_pair_losses(
        output,
        pairs,
        torch.tensor([0.15, 0.10]),
        torch.tensor([10.0, 12.0]),
        torch.tensor([9.0, 11.0 * 1.02]),
        0.005,
    )
    assert float(terms["md_dg"]) == pytest.approx(0.01)  # second pair: 0.12 - 0.10
    expected = 0.25 * (abs(11.0 / (11.0 * 1.02) - 1.0) - 0.005)
    assert float(terms["md_volume_excess"]) == pytest.approx(expected, rel=1e-5)


def test_md_polymorph_loss_uses_partner_minus_anchor_on_valid_pairs() -> None:
    gibbs = torch.tensor([0.10, 0.25, 0.30, 0.42], dtype=torch.float64, requires_grad=True)
    ones = torch.ones(4, dtype=torch.float64)
    output = ThermoOutput(gibbs, ones, ones, ones, ones, ones)
    pairs = torch.tensor([[0, 1], [2, 3], [3, 0]])
    dg = torch.tensor([0.10, 0.12, float("nan")])  # errors 0.05, 0.0, masked
    loss = md_polymorph_loss(output, pairs, dg, torch.tensor([True, True, False]))
    assert float(loss) == pytest.approx(0.025)
    loss.backward()
    assert torch.isfinite(gibbs.grad).all()  # the masked NaN label does not leak
    assert float(md_polymorph_loss(output, pairs, dg, torch.zeros(3, dtype=torch.bool))) == 0.0


def test_qha_pair_losses_train_partner_minus_anchor_entropies() -> None:
    entropy = torch.tensor([1.0e-4, 1.2e-4, 2.0e-4, 2.1e-4], dtype=torch.float64, requires_grad=True)
    ones = torch.ones(4, dtype=torch.float64)
    output = ThermoOutput(ones, ones, entropy, ones, ones, ones)
    pairs = torch.tensor([[0, 1], [2, 3], [3, 0]])
    ds = torch.tensor([4.0e-5, 1.0e-5, float("nan")])  # predicted 2e-5, 1e-5: errors 2e-5, 0
    valid = torch.tensor([True, True, False])
    terms = qha_pair_losses(output, pairs, ds, valid)
    assert float(terms["qha_pair_ds"]) == pytest.approx(1.0e-5)
    # Slope: sum(prediction * label) / sum(label^2) over the valid rows.
    expected = (2.0e-5 * 4.0e-5 + 1.0e-5 * 1.0e-5) / (4.0e-5**2 + 1.0e-5**2)
    assert float(terms["qha_pair_ds_slope"]) == pytest.approx(expected)
    assert not terms["qha_pair_ds_slope"].requires_grad
    terms["qha_pair_ds"].backward()
    assert torch.isfinite(entropy.grad).all()  # the masked NaN label does not leak
    empty = qha_pair_losses(output, pairs, ds, torch.zeros(3, dtype=torch.bool))
    assert float(empty["qha_pair_ds"]) == 0.0 and math.isnan(float(empty["qha_pair_ds_slope"]))


def test_physics_queries_and_penalty() -> None:
    generator = torch.Generator().manual_seed(0)
    temperature, pressure, graph = physics_queries(
        3, 50, 40.0, device=torch.device("cpu"), generator=generator
    )
    assert temperature.shape == pressure.shape == graph.shape == (150,)
    assert float(temperature.min()) >= 5.0 and float(temperature.max()) <= 4000.0
    assert float(pressure.min()) >= 0.0 and float(pressure.max()) <= 40.0
    assert torch.equal(torch.bincount(graph), torch.full((3,), 50))

    ones = torch.ones(4, dtype=torch.float64)

    def output(entropy, heat):
        return ThermoOutput(ones, ones, entropy, heat, ones, ones)

    k = BOLTZMANN_EV_PER_K
    good = output(ones * k, ones * 2.0 * k)
    total, terms = physics_penalty(good, _default_loss_weights(), 1.0, 6.0)
    assert float(total) == 0.0
    bad = output(-ones * k, torch.tensor([-k, 7.0 * k, k, k], dtype=torch.float64))
    total, terms = physics_penalty(bad, _default_loss_weights(), 1.0, 6.0)
    assert float(terms["physics_negative_entropy"]) == pytest.approx(k)
    assert float(terms["physics_negative_cp"]) == pytest.approx(k / 4)
    assert float(terms["physics_excess_cp"]) == pytest.approx(k / 4)
    assert float(total) > 0.0


def test_loss_weight_multipliers_are_piecewise_linear_in_the_progress() -> None:
    schedules = {
        "qha": ((0.5, 1.0), (1.0, 0.25)),
        "polymorph": ((0.25, 1.0), (0.5, 2.0), (0.75, 2.0), (1.0, 0.0)),
        "physics": ((0.3, 0.5),),
    }
    expected = {
        0: (1.0, 1.0),
        20: (1.0, 1.0),  # progress 0.25: the first polymorph knot
        30: (1.0, 1.5),
        40: (1.0, 2.0),  # exactly the knot values
        50: (0.8125, 2.0),
        60: (0.625, 2.0),
        70: (0.4375, 1.0),
        80: (0.25, 0.0),
    }
    for step, (qha, polymorph) in expected.items():
        multipliers = loss_weight_multipliers(schedules, step, 80)
        assert multipliers == {
            "qha": pytest.approx(qha, abs=1.0e-15),
            "polymorph": pytest.approx(polymorph, abs=1.0e-15),
            "physics": 0.5,
        }, step


@pytest.mark.parametrize("group", LOSS_WEIGHT_GROUP_FIELDS)
def test_scheduled_training_weights_scale_exactly_their_group_fields(group: str) -> None:
    names = [name for fields in LOSS_WEIGHT_GROUP_FIELDS.values() for name in fields]
    base = TrainingConfig(**{name: 1.0 + 0.25 * index for index, name in enumerate(names)})
    fields = LOSS_WEIGHT_GROUP_FIELDS[group]
    expected = dataclasses.asdict(base) | {name: getattr(base, name) * 0.5 for name in fields}
    assert dataclasses.asdict(scheduled_training_weights(base, {group: 0.5})) == expected
