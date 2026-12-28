"""UMA invariants and the thermal correction from them (the thermal_uma_* options of ModelConfig)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from test_model import (
    REFERENCE_VOLUMES,
    _gated_config,
    _graph_inputs,
    _orthogonal,
    _queries,
)

from tips.model import (
    ModelConfig,
    ThermoModel,
    direct_head_inputs,
    uma_invariants,
)
from tips.thermo import SPECTRAL_ZERO_PRESSURE_COLUMNS
from tips.training import UMA_STATISTICS_STD_FLOOR, uma_invariant_statistics


def _encode(model: ThermoModel, inputs=None):
    return model.encode(*(inputs or _graph_inputs()), reference_volume_A3=REFERENCE_VOLUMES)


# UMA invariants


def test_uma_invariants_are_rotation_invariant() -> None:
    torch.manual_seed(2)
    embeddings = torch.randn(4, 9, 32)
    config = ModelConfig(embedding_dim=32, l2_features="norms")
    base = uma_invariants(embeddings, config)
    torch.testing.assert_close(base[:, :32], embeddings[:, 0])
    rotated = embeddings.clone()
    rotated[:, 1:4] = torch.einsum("ij,ajc->aic", _orthogonal(3), embeddings[:, 1:4])
    rotated[:, 4:9] = torch.einsum("ij,ajc->aic", _orthogonal(5), embeddings[:, 4:9])  # an l = 2 rotation is orthogonal
    torch.testing.assert_close(uma_invariants(rotated, config), base)
    without_l2 = uma_invariants(embeddings[:, :4], ModelConfig(embedding_dim=32))
    torch.testing.assert_close(without_l2, base[:, :64])


def test_uma_invariant_statistics_over_a_dataset() -> None:
    config = _gated_config(thermal_uma_features=True)
    torch.manual_seed(0)
    items = [{"node_embeddings": torch.randn(count, 5, 128).numpy()} for count in (3, 5, 2, 7)]
    mean, std, atoms = uma_invariant_statistics(items, config, structures=10)
    values = torch.cat([uma_invariants(torch.as_tensor(item["node_embeddings"]), config) for item in items])
    assert atoms == values.shape[0] == 17
    torch.testing.assert_close(mean, values.double().mean(0).float())
    torch.testing.assert_close(std, values.double().std(0).float())
    # a subsample is the same in every call
    first, second = (uma_invariant_statistics(items, config, structures=2) for _ in range(2))
    assert torch.equal(first[0], second[0]) and first[2] == second[2] < 17
    constant = [{"node_embeddings": np.full((4, 5, 128), 0.5, dtype=np.float32)}]
    floor = torch.full((256,), UMA_STATISTICS_STD_FLOOR)
    assert torch.equal(uma_invariant_statistics(constant, config)[1], floor)


# Thermal correction


def _thermal_model(seed: int = 0, **options) -> ThermoModel:
    settings = {"mass_prior": True, "anharmonic_volume_coupling": True, "anharmonic_volume_exponent_init": 4.0}
    torch.manual_seed(seed)
    return ThermoModel(_gated_config(**(settings | options)))


def _perturbed(model: ThermoModel) -> ThermoModel:
    """Give the thermal correction, zero at initialization, a nonzero output."""

    torch.manual_seed(11)
    with torch.no_grad():
        model.head.thermal_uma_head.network[-1].weight.normal_(0.0, 0.3)
    return model


def _set_statistics(model: ThermoModel) -> None:
    with torch.no_grad():
        model.head.thermal_uma_mean.normal_()
        model.head.thermal_uma_std.uniform_(0.5, 2.0)


def _outputs(model: ThermoModel):
    t, p, graphs, modes = _queries()
    return model(*_graph_inputs(), t, p, graphs, reference_volume_A3=REFERENCE_VOLUMES, query_mode=modes)


@pytest.mark.parametrize("options", [{}, {"thermal_uma_columns": "all", "thermal_uma_layers": 1}])
def test_thermal_correction_starts_at_the_plain_model(options: dict) -> None:
    plain = _thermal_model(5)
    corrected = _thermal_model(5, thermal_uma_features=True, **options)
    weights = {name: value for name, value in corrected.state_dict().items() if "thermal_uma" not in name}
    assert weights.keys() == plain.state_dict().keys()
    assert all(torch.equal(value, plain.state_dict()[name]) for name, value in weights.items())
    _set_statistics(corrected)
    assert all(torch.equal(*pair) for pair in zip(_outputs(plain), _outputs(corrected), strict=True))


@pytest.mark.parametrize("columns", ["harmonic", "all"])
def test_thermal_correction_moves_the_selected_columns(columns: str) -> None:
    plain = _thermal_model(2)
    model = _perturbed(_thermal_model(2, thermal_uma_features=True, thermal_uma_columns=columns))
    base, moved = _encode(plain), _encode(model)
    assert torch.equal(moved.equation_of_state, base.equation_of_state)
    changed = (moved.zero_pressure != base.zero_pressure).any(dim=0)
    count = SPECTRAL_ZERO_PRESSURE_COLUMNS if columns == "harmonic" else len(changed)
    assert changed.tolist() == [True] * count + [False] * (len(changed) - count)
    assert not any(torch.equal(*pair) for pair in zip(_outputs(plain), _outputs(model), strict=True))


def test_thermal_correction_uses_standardized_invariants() -> None:
    model = _perturbed(_thermal_model(3, thermal_uma_features=True))
    head, inputs = model.head, _graph_inputs()
    scalar, invariants = model.trunk(*inputs).scalar, uma_invariants(inputs[0], model.config)
    _set_statistics(model)
    expected = head.thermal_uma_correction(scalar, invariants)
    standardized = (invariants - head.thermal_uma_mean) / head.thermal_uma_std
    with torch.no_grad():
        head.thermal_uma_mean.zero_()
        head.thermal_uma_std.fill_(1.0)
    torch.testing.assert_close(head.thermal_uma_correction(scalar, standardized), expected)


def test_every_thermal_parameter_gets_a_gradient() -> None:
    model = _perturbed(_thermal_model(6, thermal_uma_features=True, thermal_uma_columns="all"))
    sum(value.mean() for value in _outputs(model)).backward()
    assert all(parameter.grad.abs().sum() > 0 for parameter in model.head.thermal_uma_head.parameters())


@pytest.mark.parametrize("options", [{}, {"thermal_uma_features": True}])
def test_direct_head_inputs_reproduce_encode(options: dict) -> None:
    model = _thermal_model(12, **options)
    if options:
        _perturbed(model)
    inputs, expected = _graph_inputs(), _encode(model)
    extra = direct_head_inputs(inputs[0], model.config)
    actual = model.head.coefficients(model.trunk(*inputs), inputs[-1], REFERENCE_VOLUMES, inputs[1], **extra)
    assert torch.equal(actual.zero_pressure, expected.zero_pressure)
    assert torch.equal(actual.equation_of_state, expected.equation_of_state)
