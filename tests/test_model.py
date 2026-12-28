"""The model from embeddings to responses: symmetries, gradients, query modes, execution options and extra outputs."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from ase.build import bulk
from ase.data import atomic_masses
from ase.neighborlist import neighbor_list

from tips.model import (
    MASS_PRIOR_REFERENCE_U,
    EquivariantRMSNorm,
    ESENTrunk,
    GaussianRBF,
    ModelConfig,
    ThermoModel,
)
from tips.thermo import (
    GPA_A3_TO_EV,
    ColdEquationOfState,
    StaticIsotherm,
    ThermoCoefficients,
    ThermoOutput,
    atomwise_static_isotherm,
    atomwise_thermodynamic_response,
)

REFERENCE_VOLUMES = torch.tensor([20.0, 14.0, 21.0, 9.0, 16.0, 13.0, 12.0])  # of the atoms of _graph_inputs


def _graph_inputs(dtype: torch.dtype = torch.float32, channels: int = 5):
    """Two chains of 4 and 3 atoms with random embeddings and bonds in both directions."""

    torch.manual_seed(17)
    embeddings = torch.randn(7, channels, 128, dtype=dtype)
    undirected = [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6)]
    directed = [(left, right) for left, right in undirected for _ in (0, 1)]
    directed[1::2] = [(right, left) for left, right in undirected]
    edge_index = torch.tensor(directed, dtype=torch.long).t().contiguous()
    positions = torch.randn(7, 3, dtype=dtype)
    edge_vectors = positions[edge_index[1]] - positions[edge_index[0]]
    batch = torch.tensor([0, 0, 0, 0, 1, 1, 1], dtype=torch.long)
    atomic_numbers = torch.tensor([14, 8, 14, 6, 13, 8, 8], dtype=torch.long)
    return embeddings, atomic_numbers, edge_index, edge_vectors, batch


def _replicate(inputs, copies: int):
    """``copies`` disconnected copies of the first structure of ``inputs`` in one structure."""

    embeddings, numbers, edges, vectors, batch = inputs
    first = batch == 0
    nodes, inside = int(first.sum()), first[edges[0]] & first[edges[1]]
    return (
        embeddings[first].repeat(copies, 1, 1),
        numbers[first].repeat(copies),
        torch.cat([edges[:, inside] + nodes * copy for copy in range(copies)], dim=1),
        vectors[inside].repeat(copies, 1),
        torch.zeros(copies * nodes, dtype=torch.long),
    )


def _small_config(**options) -> ModelConfig:
    return ModelConfig(**({"hidden_dim": 16, "num_rbf": 8, "num_layers": 2, "backend": "torch"} | options))


def _physical_config(**options) -> ModelConfig:
    """A small model with the released form of the head."""

    settings = {
        "thermal_basis": "spectral",
        "eos_form": "gruneisen",
        "zero_point": "include",
        "anharmonic": True,
        "anharmonic_offset": True,
        "anharmonic_bound_eV": 3.0,
        "gruneisen_log_scale_bound": 4.0,
        "spectral_linear_correction": False,
        "volume_anchor": "reference",
        "response_derivatives": "reverse",
        "fused_query_modes": True,
    }
    return _small_config(**(settings | options))


def _gated_config(**options) -> ModelConfig:
    return _physical_config(**({"anharmonic_offset_sign": "nonpositive", "instability_gate": "structure"} | options))


def _queries():
    """Eight states of the two structures that cover the query modes 0-3."""

    t = torch.tensor([300.0, 900.0, 1500.0, 600.0, 1200.0, 2000.0, 450.0, 1000.0])
    p = torch.tensor([0.5, 5.0, 20.0, 0.5, 10.0, 3.0, 30.0, 1.0])
    return t, p, torch.tensor([0, 1, 0, 1, 1, 0, 1, 0]), torch.tensor([0, 1, 2, 3, 0, 2, 1, 3])


def _orthogonal(size: int = 3, determinant: float = 1.0, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    matrix, _ = torch.linalg.qr(torch.randn(size, size, dtype=dtype))
    if torch.linalg.det(matrix).sign().item() != determinant:
        matrix[:, 0].neg_()
    return matrix


def _structure_mean(values: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    counts = torch.bincount(batch).to(values.dtype)
    return values.new_zeros(counts.shape[0]).index_add_(0, batch, values) / counts


def assert_contributions_average_to_the_outputs(model: ThermoModel, coefficients, *queries, atol=1e-10) -> None:
    """Over the atoms of each query, for G, S and V."""

    output = model.evaluate(coefficients, *queries)
    parts = model.atomwise_contributions(coefficients, *queries)
    for values, expected in (
        (parts.gibbs_residual_eV, output.gibbs_residual_eV_per_atom),
        (parts.entropy_eV_per_K, output.entropy_eV_per_atom_K),
        (parts.volume_A3, output.volume_A3_per_atom),
    ):
        torch.testing.assert_close(_structure_mean(values, parts.query_index), expected, rtol=2e-6, atol=atol)


# Trunk


def test_radial_basis_matches_reference_formulas() -> None:
    distance = torch.tensor([0.0, 3.0, 6.0, 7.0])
    radial, envelope = GaussianRBF(num_rbf=4, cutoff_A=6.0)(distance)
    centers, x = torch.linspace(0.0, 6.0, 4), distance / 6.0
    torch.testing.assert_close(radial, torch.exp(-0.5 * ((distance[:, None] - centers) / 2.0).square()))
    smooth = 1.0 - 21.0 * x**5 + 35.0 * x**6 - 15.0 * x**7
    torch.testing.assert_close(envelope, torch.where(x < 1.0, smooth, 0.0))


@pytest.mark.parametrize("determinant", [1.0, -1.0], ids=["rotation", "reflection"])
@pytest.mark.parametrize("l2", ["none", "norms"])
def test_coefficients_are_invariant_under_rotation_and_reflection(determinant: float, l2: str) -> None:
    embeddings, numbers, edges, vectors, batch = _graph_inputs(channels=9)
    torch.manual_seed(23)
    model = ThermoModel(_small_config(l2_features=l2)).eval()
    matrix = _orthogonal(determinant=determinant)
    transformed = embeddings.clone()
    transformed[:, 1:4] = torch.einsum("ij,njf->nif", matrix, embeddings[:, 1:4])
    # l = 2 enters through norms, which are invariant under any orthogonal map of its five components
    transformed[:, 4:9] = torch.einsum("ij,njf->nif", _orthogonal(5), embeddings[:, 4:9])
    base = model.encode(embeddings, numbers, edges, vectors, batch)
    turned = model.encode(transformed, numbers, edges, vectors @ matrix.T, batch)
    torch.testing.assert_close(base.zero_pressure, turned.zero_pressure, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(base.equation_of_state, turned.equation_of_state, rtol=1e-4, atol=1e-5)
    flat = embeddings.clone()
    flat[:, 4:9] = 0.0
    without = model.encode(flat, numbers, edges, vectors, batch).zero_pressure
    assert torch.allclose(base.zero_pressure, without) == (l2 == "none")


def test_esen_trunk_is_rotation_invariant() -> None:
    torch.manual_seed(3)
    config = ModelConfig(hidden_dim=128, num_layers=1, num_rbf=16, trunk="esen")
    source = ESENTrunk(config).double().eval()
    trunk = ThermoModel(replace(config, hidden_dim=32, num_layers=2)).double().eval()
    _, numbers, edges, vectors, batch = _graph_inputs(torch.float64)
    rotation = _orthogonal(dtype=torch.float64)
    close = {"rtol": 1e-4, "atol": 1e-5}  # fairchem's Wigner kernels run in float32
    seed = torch.zeros(7, 9, 128, dtype=torch.float64)
    with torch.no_grad():
        # an untrained block turns the element embeddings into equivariant l <= 2 features
        features = source.spherical(seed, numbers, edges, vectors)
        turned = source.spherical(seed, numbers, edges, vectors @ rotation.T)
        torch.testing.assert_close(features[:, 0], turned[:, 0], **close)
        torch.testing.assert_close(turned[:, 1:4], torch.einsum("ij,njc->nic", rotation, features[:, 1:4]), **close)
        base = trunk.encode(features, numbers, edges, vectors, batch)
        other = trunk.encode(turned, numbers, edges, vectors @ rotation.T, batch)
    torch.testing.assert_close(base.zero_pressure, other.zero_pressure, **close)
    torch.testing.assert_close(base.equation_of_state, other.equation_of_state, **close)


def test_coefficients_follow_a_permutation_of_the_atoms() -> None:
    model = ThermoModel(_small_config()).eval()
    embeddings, numbers, edges, vectors, batch = _graph_inputs()
    permutation = torch.tensor([2, 0, 3, 1, 6, 4, 5])
    base = model.encode(embeddings, numbers, edges, vectors, batch)
    permuted = model.encode(
        embeddings[permutation], numbers[permutation], permutation.argsort()[edges], vectors, batch[permutation]
    )
    torch.testing.assert_close(base.zero_pressure[permutation], permuted.zero_pressure)
    torch.testing.assert_close(base.equation_of_state[permutation], permuted.equation_of_state)


def test_joint_norm_matches_uma_and_is_equivariant() -> None:
    from fairchem.core.models.uma.nn.layer_norm import EquivariantRMSNormArraySphericalHarmonicsV2

    torch.manual_seed(1)
    norm = EquivariantRMSNorm(16, joint=True)
    uma = EquivariantRMSNormArraySphericalHarmonicsV2(lmax=1, num_channels=16, eps=norm.eps)
    with torch.no_grad():
        norm.scalar_weight.uniform_(0.5, 1.5)
        norm.vector_weight.uniform_(0.5, 1.5)
        norm.scalar_bias.normal_()
        uma.affine_weight.copy_(torch.stack((norm.scalar_weight, norm.vector_weight)))
        uma.affine_bias.copy_(norm.scalar_bias)
    scalar, vector = 3.0 * torch.randn(5, 16) + 1.0, 0.2 * torch.randn(5, 3, 16)
    out = norm(scalar, vector)
    expected = uma(torch.cat((scalar.unsqueeze(1), vector), dim=1))
    torch.testing.assert_close(out.scalar, expected[:, 0])
    torch.testing.assert_close(out.vector, expected[:, 1:])
    rotation = _orthogonal()
    turned = norm(scalar, torch.einsum("ij,njc->nic", rotation, vector))
    torch.testing.assert_close(turned.scalar, out.scalar)
    torch.testing.assert_close(turned.vector, torch.einsum("ij,njc->nic", rotation, out.vector))
    # the separate norm divides each block by its own RMS
    unit = EquivariantRMSNorm(16)(scalar, vector).vector.square().mean(dim=(1, 2))
    torch.testing.assert_close(unit, torch.ones(5), rtol=1e-4, atol=1e-4)


def test_joint_norm_keeps_rounding_noise_small() -> None:
    torch.manual_seed(2)
    scalar, noise, signal = torch.randn(4, 16), 1.0e-7 * torch.randn(4, 3, 16), torch.randn(4, 3, 16)
    joint, separate = EquivariantRMSNorm(16, joint=True), EquivariantRMSNorm(16)
    with torch.no_grad():
        assert float(separate(scalar, noise).vector.abs().max()) > 1.0e-5  # rescaled by 1 / eps
        assert float(joint(scalar, noise).vector.abs().max()) < 1.0e-4
        assert float(joint(scalar, noise).vector.abs().max()) < 1.0e-6
        moved = joint(scalar, noise + 1.0e-6 * signal)  # a small change of the vectors moves them linearly
        assert float((moved.vector - joint(scalar, noise).vector).abs().max()) < 1.0e-5


@pytest.mark.parametrize("trunk_norm", ["separate", "joint"])
def test_joint_norm_makes_a_bcc_cell_independent_of_edge_order_and_batch(trunk_norm: str) -> None:
    torch.manual_seed(3)
    model = ThermoModel(_small_config(num_layers=3, trunk_norm=trunk_norm)).eval()
    sender, receiver, distances = neighbor_list("ijD", bulk("Ti", "bcc", a=3.25), 6.0)
    edges = torch.tensor(np.stack((sender, receiver)), dtype=torch.long)
    vectors = torch.tensor(distances, dtype=torch.float32)
    embeddings = torch.zeros(1, 5, 128)
    embeddings[:, 0] = torch.randn(128)
    embeddings[:, 1:4] = 1.0e-7 * torch.randn(3, 128)  # l = 1 vanishes by symmetry up to rounding
    numbers, batch = torch.tensor([22]), torch.zeros(1, dtype=torch.long)
    sizes: list[float] = []
    hooks = [
        layer.update_norm.register_forward_hook(
            lambda _module, _inputs, out: sizes.append(float(out.vector.square().mean().sqrt()))
        )
        for layer in model.trunk.layers
    ]
    with torch.no_grad():
        alone = model.encode(embeddings, numbers, edges, vectors, batch)
    for hook in hooks:
        hook.remove()
    if trunk_norm == "separate":
        assert max(sizes) > 0.1  # the noise is rescaled to order 1
        return
    assert max(sizes) < 1.0e-5
    order = torch.randperm(edges.shape[1], generator=torch.Generator().manual_seed(0))
    others = _graph_inputs()
    with torch.no_grad():
        reordered = model.encode(embeddings, numbers, edges[:, order], vectors[order], batch)
        batched = model.encode(
            torch.cat((others[0], embeddings)),
            torch.cat((others[1], numbers)),
            torch.cat((others[2], edges + 7), dim=1),
            torch.cat((others[3], vectors)),
            torch.cat((others[4], batch + 2)),
        )
    for other in (reordered, batched):
        torch.testing.assert_close(other.zero_pressure[-1], alone.zero_pressure[0], rtol=0.0, atol=1.0e-5)
        torch.testing.assert_close(other.equation_of_state[-1], alone.equation_of_state[0], rtol=0.0, atol=1.0e-5)


# Head


@pytest.mark.parametrize(
    "options", [{}, {"thermal_basis": "spectral"}, {"trunk_norm": "joint"}], ids=["default", "spectral", "joint_norm"]
)
def test_every_parameter_gets_a_gradient(options: dict) -> None:
    model = ThermoModel(_small_config(**options))
    output = model(*_graph_inputs(), torch.tensor([5.0, 900.0]), torch.tensor([0.0, 30.0]))
    sum(value.mean() for value in output).backward()
    parameters = dict(model.named_parameters())
    assert [name for name, value in parameters.items() if value.requires_grad and value.grad is None] == []


def test_inference_mode_is_refused_and_no_grad_works() -> None:
    model = ThermoModel(_small_config()).eval()
    inputs = (*_graph_inputs(), torch.tensor([300.0, 900.0]), torch.tensor([0.0, 8.0]))
    with torch.inference_mode(), pytest.raises(RuntimeError, match="no_grad"):
        model(*inputs)
    with torch.no_grad():
        output = model(*inputs)
    assert bool((output.entropy_eV_per_atom_K != 0.0).all() and (output.volume_A3_per_atom != 0.0).all())


def test_anchored_model_starts_at_the_reference_volume() -> None:
    torch.manual_seed(0)
    model = ThermoModel(ModelConfig(volume_anchor="reference", backend="torch"))
    _, cold = model(
        *_graph_inputs(),
        torch.tensor([300.0, 1200.0]),
        torch.tensor([0.0, 15.0]),
        reference_volume_A3=REFERENCE_VOLUMES,
        return_cold_equation_of_state=True,
    )
    torch.testing.assert_close(cold.volume_A3_per_atom, _structure_mean(REFERENCE_VOLUMES, _graph_inputs()[4]))


def test_mass_prior_shifts_the_vibrational_temperatures() -> None:
    torch.manual_seed(0)
    plain = ThermoModel(ModelConfig(backend="torch", thermal_basis="spectral"))
    massive = ThermoModel(ModelConfig(backend="torch", thermal_basis="spectral", mass_prior=True))
    massive.load_state_dict(plain.state_dict())
    inputs = _graph_inputs()
    shift = massive.encode(*inputs).zero_pressure - plain.encode(*inputs).zero_pressure
    expected = [-0.5 * math.log(atomic_masses[z] / MASS_PRIOR_REFERENCE_U) for z in inputs[1].tolist()]
    torch.testing.assert_close(shift[:, :3], torch.tensor(expected)[:, None].expand(-1, 3), rtol=1e-4, atol=1e-5)
    assert not bool(shift[:, 3:].any())


# Responses


def test_query_modes_match_separate_evaluations() -> None:
    model = ThermoModel(_small_config(thermal_basis="spectral", zero_point="include", anharmonic=True))
    coefficients = model.encode(*_graph_inputs())
    t, p, graphs, modes = _queries()
    mixed = model.evaluate(coefficients, t.double(), p.double(), graphs, modes)
    assert all(value.dtype == torch.float32 for value in mixed)
    for index in range(t.shape[0]):
        single = model.evaluate(coefficients, *(value[index : index + 1] for value in (t, p, graphs, modes)))
        for full, part in zip(mixed, single, strict=True):
            torch.testing.assert_close(full[index : index + 1], part)
    polynomial = ThermoModel(_small_config())
    with pytest.raises(ValueError, match="spectral"):
        polynomial.evaluate(polynomial.encode(*_graph_inputs()), t, p, graphs, modes)


COUPLED = {"anharmonic_volume_coupling": True, "anharmonic_offset_sign": "nonpositive"}


@pytest.mark.parametrize(
    ("derivatives", "fused", "options"),
    [
        ("reverse", False, {}),
        ("jvp", True, {}),
        ("reverse", True, {}),
        ("reverse", False, {"thermal_relaxation": "exact"}),
        ("jvp", True, {"thermal_relaxation": "exact"}),
        ("reverse", True, {"thermal_relaxation": "exact"}),
        ("jvp", True, COUPLED),
        ("reverse", False, COUPLED),
        ("reverse", True, COUPLED),
    ],
)
def test_execution_options_keep_predictions_and_gradients(derivatives: str, fused: bool, options: dict) -> None:
    config = _physical_config(**options, response_derivatives="jvp", fused_query_modes=False)
    torch.manual_seed(3)
    reference = ThermoModel(config)
    if options is COUPLED:
        with torch.no_grad():
            reference.head.zero_pressure_head.network[2].weight[10:].normal_(0.0, 1.0)
    variant = ThermoModel(replace(config, response_derivatives=derivatives, fused_query_modes=fused))
    variant.load_state_dict(reference.state_dict())
    t, p, graphs, modes = _queries()

    def run(model: ThermoModel) -> tuple[ThermoOutput, list[torch.Tensor]]:
        output = model(*_graph_inputs(), t, p, graphs, reference_volume_A3=REFERENCE_VOLUMES, query_mode=modes)
        sum(value.abs().mean() for value in output).backward()
        return output, [parameter.grad for parameter in model.parameters() if parameter.grad is not None]

    (expected, expected_gradients), (actual, gradients) = run(reference), run(variant)
    for left, right in zip(expected, actual, strict=True):
        torch.testing.assert_close(right, left, rtol=2e-5, atol=1e-7)
    # third derivatives in float32, so the gradients are compared by norm
    for left, right in zip(expected_gradients, gradients, strict=True):
        assert float((right - left).norm()) <= 2.0e-3 * float(left.norm())


def test_fused_path_matches_the_response_function_in_float64() -> None:
    config = _physical_config(thermal_relaxation="exact")
    torch.manual_seed(3)
    model, plain = ThermoModel(config), ThermoModel(_physical_config())
    plain.load_state_dict(model.state_dict())
    coefficients = model.encode(*_graph_inputs(), reference_volume_A3=REFERENCE_VOLUMES)
    t, p, graphs, modes = _queries()
    output = model.evaluate(coefficients, t, p, graphs, modes)
    expected = atomwise_thermodynamic_response(
        coefficients.zero_pressure.double(),
        coefficients.equation_of_state.double(),
        coefficients.atom_to_graph,
        t.double(),
        p.double(),
        graphs,
        thermal_basis="spectral",
        eos_form="gruneisen",
        statistics="quantum_zp",
        anharmonic=True,
        anharmonic_offset=True,
        anharmonic_bound_eV=config.anharmonic_bound_eV,
        linear_correction=False,
        gruneisen_log_scale_bound=config.gruneisen_log_scale_bound,
        bulk_init_offset_GPa=config.bulk_init_offset_GPa,
        reference_volume_A3=REFERENCE_VOLUMES.double(),
        classical=(modes == 1) | (modes == 2),
        anharmonic_rows=modes >= 2,
        thermal_relaxation="exact",
    )
    for value, target in zip(output, expected, strict=True):
        torch.testing.assert_close(value.double(), target.detach(), rtol=3e-5, atol=0.0)
    change = output.gibbs_residual_eV_per_atom - plain.evaluate(coefficients, t, p, graphs, modes)[0]
    assert float(change.abs().max()) > 1.0e-4


def test_responses_are_derivatives_of_the_gibbs_energy() -> None:
    torch.manual_seed(3)
    model = ThermoModel(_physical_config(thermal_relaxation="exact"))
    t, p, graphs, modes = _queries()
    t_step, p_step = 4.0, 0.2  # above the float32 rounding of G
    with torch.no_grad():
        coefficients = model.encode(*_graph_inputs(), reference_volume_A3=REFERENCE_VOLUMES)

        def at(t_shift: float = 0.0, p_shift: float = 0.0) -> list[torch.Tensor]:
            output = model.evaluate(coefficients, t + t_shift, p + p_shift, graphs, modes)
            return [value.double() for value in output]

        _, volume, entropy, heat_capacity, bulk, expansion = at()
        hot, cold, high, low = at(t_step), at(-t_step), at(0.0, p_step), at(0.0, -p_step)
    for analytic, difference, tolerance in (
        (entropy, -(hot[0] - cold[0]) / (2 * t_step), 5e-4),
        (volume, (high[0] - low[0]) / (2 * p_step * GPA_A3_TO_EV), 1e-4),
        (heat_capacity, t * (hot[2] - cold[2]) / (2 * t_step), 1e-3),
        (bulk, -volume * 2 * p_step / (high[1] - low[1]), 1e-3),
        (expansion, (hot[1] - cold[1]) / (2 * t_step * volume), 3e-3),
    ):
        torch.testing.assert_close(analytic, difference, rtol=tolerance, atol=0.0)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"thermal_relaxation": "exact"},
        COUPLED,
        {**COUPLED, "thermal_relaxation": "exact"},
        {**COUPLED, "instability_gate": "structure"},
    ],
)
def test_atomwise_contributions_average_to_the_outputs(options: dict) -> None:
    torch.manual_seed(5)
    model = ThermoModel(_physical_config(**options))
    with torch.no_grad():
        model.head.zero_pressure_head.network[2].weight[10:].normal_(0.0, 1.0)
        if "instability_gate" in options:
            model.head.instability_gate_head[2].weight.normal_(0.0, 1.0)
    coefficients = model.encode(*_graph_inputs(), reference_volume_A3=REFERENCE_VOLUMES)
    t, p, graphs, modes = _queries()
    for query_mode in (modes, None):
        assert_contributions_average_to_the_outputs(model, coefficients, t, p, graphs, query_mode)


@pytest.mark.parametrize("coefficients", [False, True])
@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("cold", [False, True])
def test_forward_returns_the_requested_extras_in_order(cold: bool, static: bool, coefficients: bool) -> None:
    torch.manual_seed(6)
    model = ThermoModel(_physical_config(**COUPLED))
    queries, inputs = _queries(), _graph_inputs()
    nodes, node_graphs = torch.tensor([0.0, 12.0, 35.0, 8.0]), torch.tensor([0, 0, 0, 1])
    request: dict[str, object] = {"return_cold_equation_of_state": cold, "return_coefficients": coefficients}
    if static:
        request |= {"static_node_pressure_GPa": nodes, "static_node_to_graph": node_graphs}
    t, p, graphs, modes = queries
    result = model(*inputs, t, p, graphs, reference_volume_A3=REFERENCE_VOLUMES, query_mode=modes, **request)
    encoded = model.encode(*inputs, reference_volume_A3=REFERENCE_VOLUMES)
    expected: list[tuple] = [model.evaluate(encoded, *queries)]
    if cold:
        expected.append(model.head.cold_equation_of_state(encoded))
        assert isinstance(expected[-1], ColdEquationOfState)
    if static:
        isotherm = atomwise_static_isotherm(
            encoded.equation_of_state,
            encoded.atom_to_graph,
            nodes,
            node_graphs,
            bulk_init_offset_GPa=model.config.bulk_init_offset_GPa,
            reference_volume_A3=REFERENCE_VOLUMES,
        )
        assert isinstance(isotherm, StaticIsotherm)
        expected.append(isotherm)
    if coefficients:
        expected.append(encoded)
        assert isinstance(encoded, ThermoCoefficients)
    results = (result,) if isinstance(result, ThermoOutput) else result
    assert [type(item) for item in results] == [type(item) for item in expected]
    for actual, wanted in zip(results, expected, strict=True):
        for left, right in zip(actual, wanted, strict=True):
            assert left is right is None or torch.equal(left, right)
