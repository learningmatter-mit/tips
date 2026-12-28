"""Anharmonic part of the head: the offset a0, the volume exponent k, the instability gate and the pooling."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from ase.build import bulk
from test_experimental import _base_config
from test_local_rules import _inputs
from test_model import (
    REFERENCE_VOLUMES,
    _gated_config,
    _graph_inputs,
    _physical_config,
    _queries,
    _replicate,
    _structure_mean,
)

from tips.model import (
    ANHARMONIC_OFFSET_COLUMN,
    QUERY_MODE_CLASSICAL_PHYSICAL,
    QUERY_MODE_QUANTUM,
    QUERY_MODE_QUANTUM_PHYSICAL,
    ForcedInstabilityGate,
    ThermoModel,
)
from tips.thermo import (
    ANHARMONIC_OFFSET_BOUND_EV,
    anharmonic_offset_eV,
)

WEIGHT = "head.zero_pressure_head.network.2.weight"
T, P, GRAPHS, MODES = _queries()
PHYSICAL = MODES >= 2


def _encode(model: ThermoModel):
    return model.encode(*_graph_inputs(), reference_volume_A3=REFERENCE_VOLUMES)


def _evaluate(model: ThermoModel, coefficients=None):
    return model.evaluate(_encode(model) if coefficients is None else coefficients, T, P, GRAPHS, MODES)


def _with_new_column(model: ThermoModel, option: str, column: int) -> ThermoModel:
    """The weights of ``model`` in a model with ``option``, whose zero-pressure head has one more output."""

    extended = ThermoModel(replace(model.config, **{option: True}))
    assert not bool(extended.head.zero_pressure_head.network[2].weight[column].any())
    state = model.state_dict()
    state[WEIGHT] = torch.cat((state[WEIGHT], torch.zeros(1, state[WEIGHT].shape[1])))
    extended.load_state_dict(state)
    return extended


def test_offset_starts_at_zero_and_moves_only_g_of_the_physical_modes() -> None:
    torch.manual_seed(0)
    plain = ThermoModel(_physical_config(anharmonic_offset=False))
    model = _with_new_column(plain, "anharmonic_offset", ANHARMONIC_OFFSET_COLUMN)
    base = _evaluate(plain)
    torch.testing.assert_close(_evaluate(model), base)
    with torch.no_grad():
        model.head.zero_pressure_head.network[2].weight[ANHARMONIC_OFFSET_COLUMN].fill_(0.01)
    moved = _evaluate(model)
    torch.testing.assert_close(moved[0][~PHYSICAL], base[0][~PHYSICAL])
    assert bool((moved[0] - base[0])[PHYSICAL].abs().min() > 1e-4)
    torch.testing.assert_close(moved.entropy_eV_per_atom_K, base.entropy_eV_per_atom_K)


def test_nonpositive_offset_starts_near_zero_and_stays_nonpositive() -> None:
    torch.manual_seed(0)
    model = ThermoModel(_physical_config(anharmonic_offset_sign="nonpositive"))
    signed = ThermoModel(_physical_config())
    signed.load_state_dict(model.state_dict())
    coefficients, plain = _encode(model), _encode(signed)
    offset = model.head.anharmonic_offset_eV(coefficients)
    torch.testing.assert_close(offset, torch.full_like(offset, -1.0e-4), rtol=1e-4, atol=0.0)
    assert not bool(signed.head.anharmonic_offset_eV(plain).any())
    # G of the physical modes shifts by the structure mean of a0
    shifted, base = _evaluate(model, coefficients), _evaluate(signed, plain)
    expected = torch.where(PHYSICAL, _structure_mean(offset, coefficients.atom_to_graph)[GRAPHS], 0.0)
    torch.testing.assert_close(shifted[0] - base[0], expected, rtol=0.0, atol=3e-7)
    offset.sum().backward()
    head = model.head.zero_pressure_head.network[2].weight
    assert float(head.grad[ANHARMONIC_OFFSET_COLUMN].abs().max()) > 0.0
    with torch.no_grad():
        head[ANHARMONIC_OFFSET_COLUMN].normal_(0.0, 50.0)
        large = model.head.anharmonic_offset_eV(_encode(model))
    assert bool((large <= 0.0).all() and (large >= -ANHARMONIC_OFFSET_BOUND_EV).all())
    assert float(large.min()) < -0.01


def test_volume_coupling_starts_uncoupled_and_moves_only_the_physical_modes() -> None:
    torch.manual_seed(1)
    plain = ThermoModel(_physical_config())
    coupled = _with_new_column(plain, "anharmonic_volume_coupling", -1)
    base = _evaluate(plain)
    for left, right in zip(base, _evaluate(coupled), strict=True):
        torch.testing.assert_close(right, left, rtol=1e-5, atol=1e-8)
    with torch.no_grad():
        coupled.head.zero_pressure_head.network[2].weight[-1].normal_(0.0, 2.0)
    moved = _evaluate(coupled)
    for left, right in zip(base, moved, strict=True):
        torch.testing.assert_close(right[~PHYSICAL], left[~PHYSICAL], rtol=1e-5, atol=1e-8)
    assert float((moved.volume_A3_per_atom - base.volume_A3_per_atom)[PHYSICAL].abs().min()) > 1e-5


def test_volume_exponent_starts_at_its_initial_value() -> None:
    torch.manual_seed(2)
    config = _physical_config(anharmonic_volume_coupling=True, anharmonic_volume_exponent_init=4.0)
    model = ThermoModel(config)
    zero = ThermoModel(replace(config, anharmonic_volume_exponent_init=0.0))
    zero.load_state_dict(model.state_dict())
    coefficients, plain = _encode(model), _encode(zero)
    exponent = model.head.anharmonic_volume_exponent(coefficients)
    torch.testing.assert_close(exponent, torch.full_like(exponent, 4.0), rtol=1e-6, atol=0.0)
    assert not bool(zero.head.anharmonic_volume_exponent(plain).any())
    assert torch.equal(coefficients.zero_pressure[:, :-1], plain.zero_pressure[:, :-1])
    exponent.sum().backward()
    assert float(model.head.zero_pressure_head.network[2].weight.grad[-1].abs().max()) > 0.0


# Instability gate


def test_gate_scales_the_offset() -> None:
    torch.manual_seed(0)
    plain = ThermoModel(_physical_config(anharmonic_offset_sign="nonpositive"))
    with torch.no_grad():
        plain.head.zero_pressure_head.network[2].weight[ANHARMONIC_OFFSET_COLUMN].normal_(0.0, 1.0)
    gated = ThermoModel(_gated_config())
    missing, unexpected = gated.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and all("instability_gate_head" in name for name in missing)
    ungated, coefficients = _encode(plain), _encode(gated)
    full = plain.head.anharmonic_offset_eV(ungated)
    torch.testing.assert_close(coefficients.instability_logit, torch.zeros(2))  # starts at gate 1/2
    torch.testing.assert_close(gated.head.anharmonic_offset_eV(coefficients), 0.5 * full, rtol=1e-3, atol=1e-9)
    base = _evaluate(plain, ungated)
    for bias, scale in ((30.0, 1.0), (-30.0, 0.0)):  # open and closed gates
        with torch.no_grad():
            gated.head.instability_gate_head[2].bias.fill_(bias)
        coefficients = _encode(gated)
        torch.testing.assert_close(gated.head.anharmonic_offset_eV(coefficients), scale * full, rtol=1e-5, atol=1e-12)
        output = _evaluate(gated, coefficients)
        shift = (scale - 1.0) * _structure_mean(full, ungated.atom_to_graph)[GRAPHS]
        torch.testing.assert_close(output[0] - base[0], torch.where(PHYSICAL, shift, 0.0), rtol=1e-4, atol=3e-7)
        torch.testing.assert_close(output.entropy_eV_per_atom_K, base.entropy_eV_per_atom_K)


@pytest.mark.parametrize("detach", [False, True])
def test_gate_gradients_follow_the_detach_options(detach: bool) -> None:
    torch.manual_seed(9)
    model = ThermoModel(_gated_config(instability_gate_detach=detach))
    with torch.no_grad():
        model.head.instability_gate_head[2].weight.normal_(0.0, 1.0)
    model.head.anharmonic_offset_eV(_encode(model)).sum().backward()
    gradients = [parameter.grad for parameter in model.head.instability_gate_head.parameters()]
    assert any(gradient is not None and bool(gradient.any()) for gradient in gradients) != detach
    # the logit always trains the gate and the trunk
    model.zero_grad()
    _encode(model).instability_logit.sum().backward()
    for weight in (model.head.instability_gate_head[2].weight, model.trunk.layers[0].message.radial.weight):
        assert weight.grad is not None and bool(weight.grad.any())


TEMPERATURES = (300.0, 1500.0)


@pytest.mark.parametrize("local", [False, True])
def test_forced_gate_moves_only_g_by_the_offset(local: bool) -> None:
    torch.manual_seed(11)
    model = ThermoModel(_base_config(instability_gate_local=local)).eval()
    with torch.no_grad():
        for parameter in model.head.instability_gate_head.parameters():
            parameter.normal_(0.0, 0.5)
        model.head.zero_pressure_head.network[-1].weight[ANHARMONIC_OFFSET_COLUMN].normal_(0.0, 3.0)
    dilute = bulk("Ni", "fcc", a=3.52, cubic=True).repeat((2, 2, 2))
    dilute.numbers[0] = 79
    structures = [bulk("NiO", "rocksalt", a=4.17, cubic=True), dilute, bulk("Si", "diamond", a=5.43)]

    @torch.no_grad()
    def encode():
        return model.encode(**_inputs(structures))

    @torch.no_grad()
    def outputs(coefficients, mode: int):
        temperature = torch.tensor(TEMPERATURES).repeat(len(structures))
        graphs = torch.arange(len(structures)).repeat_interleave(len(TEMPERATURES))
        modes = torch.full_like(graphs, mode)
        return model.evaluate(coefficients, temperature, torch.zeros_like(temperature), graphs, modes)

    plain, forced = encode(), {}
    for state in ("stable", "unstable", 0.5):
        with ForcedInstabilityGate([model], state):
            forced[state] = encode()
    column = ANHARMONIC_OFFSET_COLUMN
    assert torch.equal(encode().zero_pressure, plain.zero_pressure)  # the model's own gate is back

    free = forced["unstable"].zero_pressure[:, column]
    assert bool((free < 0.0).all()) and not bool(forced["stable"].zero_pressure[:, column].any())
    torch.testing.assert_close(forced[0.5].zero_pressure[:, column], 0.5 * free)
    gate = plain.zero_pressure[:, column] / free
    assert bool(((gate > 0.0) & (gate < 1.0)).all())
    if local:  # atoms of the dilute cell have different spheres
        assert float(gate[plain.atom_to_graph == 1].std()) > 1e-4
    a0 = anharmonic_offset_eV(plain.zero_pressure[:, column].double())
    for coefficients in forced.values():
        others = torch.arange(plain.zero_pressure.shape[1]) != column
        assert torch.equal(coefficients.zero_pressure[:, others], plain.zero_pressure[:, others])
        assert torch.equal(coefficients.instability_logit, plain.instability_logit)
        change = anharmonic_offset_eV(coefficients.zero_pressure[:, column].double()) - a0
        shift = _structure_mean(change, plain.atom_to_graph).repeat_interleave(len(TEMPERATURES))
        assert float(shift.abs().max()) > 1e-5
        for value, expected in zip(
            outputs(coefficients, QUERY_MODE_QUANTUM), outputs(plain, QUERY_MODE_QUANTUM), strict=True
        ):
            assert torch.equal(value, expected)
        for mode in (QUERY_MODE_CLASSICAL_PHYSICAL, QUERY_MODE_QUANTUM_PHYSICAL):
            moved, base = outputs(coefficients, mode), outputs(plain, mode)
            torch.testing.assert_close((moved[0] - base[0]).double(), shift, rtol=0.0, atol=2e-6)
            for value, expected in zip(moved[1:], base[1:], strict=True):
                torch.testing.assert_close(value, expected, rtol=1e-6, atol=1e-9)


def test_nested_forced_gates_restore_the_outer_one() -> None:
    models = [ThermoModel(_gated_config()), ThermoModel(_gated_config())]
    with ForcedInstabilityGate(models, "unstable"):
        with ForcedInstabilityGate(models[0], "stable"):
            assert [model.head.forced_instability_gate for model in models] == [0.0, 1.0]
        assert models[0].head.forced_instability_gate == 1.0
    assert all(model.head.forced_instability_gate is None for model in models)
    with pytest.raises(ValueError, match="instability gate"):
        ForcedInstabilityGate(ThermoModel(_physical_config()), "stable")


def test_gate_is_replication_invariant() -> None:
    torch.manual_seed(8)
    model = ThermoModel(_gated_config())
    with torch.no_grad():
        model.head.instability_gate_head[2].weight.normal_(0.0, 1.0)
    t, p, modes = torch.tensor([300.0, 1200.0, 800.0]), torch.tensor([0.0, 5.0, 0.0]), torch.tensor([2, 3, 1])
    outputs = []
    for copies in (1, 2):
        volumes = REFERENCE_VOLUMES[:4].repeat(copies)
        coefficients = model.encode(*_replicate(_graph_inputs(), copies), reference_volume_A3=volumes)
        outputs.append(model.evaluate(coefficients, t, p, torch.zeros(3, dtype=torch.long), modes))
    for one, two in zip(*outputs, strict=True):
        torch.testing.assert_close(two, one, rtol=2e-5, atol=1e-6)
