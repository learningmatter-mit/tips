"""Negative Grueneisen parameters, one parameter per spectral component, and their use in the model."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch
from test_model import REFERENCE_VOLUMES, _graph_inputs, _physical_config
from thermo_cases import (
    CASES,
    COMPONENTS,
    COUPLED,
    GRUNEISEN,
    SIGNED,
    Atoms,
    assert_fields_close,
    close,
    float64,  # noqa: F401
    gibbs_from_equations,
    random_atoms,
    raw_gamma,
    static_state,
)

from tips.model import ThermoModel
from tips.thermo import (
    GRUNEISEN_OFFSET,
    atom_relaxation,
    atomwise_spectral_moments,
    atomwise_thermodynamic_response,
    gruneisen_parameter,
    gruneisen_parameters,
    spectral_component_energies,
    spectral_parameters,
    spectral_thermal_energy,
)
from tips.training import (
    ExperimentConfig,
    load_checkpoint,
    save_checkpoint,
)

BOUND = 2.0
parametrize = pytest.mark.parametrize


# ------------------------------------------------------------------------------------------------- parameters


@parametrize("bound", [0.5, 1.0, 2.0, 3.0])
def test_signed_parameter_is_bounded_monotone_and_keeps_its_start(bound: float) -> None:
    raw = torch.linspace(-60.0, 40.0, 2001, requires_grad=True)
    gamma = gruneisen_parameter(raw, bound)
    values = gamma.detach()
    assert (values >= -bound).all() and (values[raw > -25.0] > -bound).all()
    assert values.min() < -bound + 1e-12 and values.max() > 30.0
    (slope,) = torch.autograd.grad(gamma.sum(), raw)
    assert (slope > 0.0).all()
    unsigned_start = torch.tensor([math.log1p(math.exp(GRUNEISEN_OFFSET))])
    close(gruneisen_parameter(torch.zeros(1)), unsigned_start)
    close(gruneisen_parameter(torch.zeros(1), bound), unsigned_start)
    # softplus - m cancels near gamma = 0.
    single = torch.tensor([raw_gamma(0.01, bound)], dtype=torch.float32)
    close(gruneisen_parameter(single, bound).double(), torch.tensor([0.01]), rtol=0.0, atol=1e-6)


def test_component_energies_add_up_to_the_thermal_energy() -> None:
    atoms = random_atoms(GRUNEISEN, seed=7)
    reduced = torch.linspace(0.001, 0.8, 9)
    scale = torch.exp(0.3 * torch.randn(9, 3, generator=torch.Generator().manual_seed(7)))
    for statistics in ("quantum", "quantum_zp", "classical"):
        for classical in (None, torch.arange(9) % 3 == 0):
            options = {"statistics": statistics, "theta_scale": scale, "classical": classical}
            parts = spectral_component_energies(atoms.zero, reduced, **options)
            close(parts.sum(dim=1), spectral_thermal_energy(atoms.zero, reduced, **options), rtol=1e-14, atol=1e-16)


@parametrize(
    ("components", "shared"),
    [
        (COMPONENTS, SIGNED),
        (COMPONENTS | {"gruneisen_negative_bound": 0.0}, {}),
    ],
)
def test_zero_component_columns_give_the_shared_form(components: dict, shared: dict) -> None:
    atoms = random_atoms(COUPLED, seed=8)
    split = atoms.eos.clone()
    split[:, [2, 5]] = 0.0
    # The shared form ignores the component columns.
    assert_fields_close(atoms(**shared), atoms(eos=split, **components), rtol=1e-11, atol=1e-15)


@parametrize("components", [False, True])
def test_spectral_moments_follow_the_compression(components: bool) -> None:
    atoms = random_atoms(GRUNEISEN | (COMPONENTS if components else SIGNED), seed=11)
    zero, eos = atoms.zero, atoms.eos
    eos[:, 8] = 0.0  # q = 0: ln theta shifts by -gamma ln(V / V0)
    pressure = torch.tensor([10.0, 25.0, 3.0])

    def log_energy(nodes: torch.Tensor) -> torch.Tensor:
        options = {"negative_bound": BOUND, "spectral_components": components}
        moments = atomwise_spectral_moments(zero, eos, atoms.atom_to_graph, nodes, torch.arange(3), **options)
        return moments.log_energy

    (volume0, _, _), (_, volume, _) = static_state(eos, None, pressure[atoms.atom_to_graph])
    _, weights = spectral_parameters(zero)
    gamma = gruneisen_parameters(eos, BOUND, components).reshape(9, -1)
    assert (gamma < 0.0).any()
    shift = (weights * -gamma).sum(dim=1) * torch.log(volume / volume0)
    expected = torch.stack([shift[atoms.atom_to_graph == graph].mean() for graph in range(3)])
    close(log_energy(pressure) - log_energy(torch.zeros(3)), expected)


# ------------------------------------------------------------------------------------- sign of the expansion


def _harmonic(options: dict[str, object], seed: int) -> Atoms:
    atoms = random_atoms(GRUNEISEN | options, seed=seed)
    atoms.zero[:, 6:8] = 0.0
    return atoms


@parametrize("statistics", ["quantum_zp", "classical"])
def test_atoms_expand_with_the_sign_of_gamma(statistics: str) -> None:
    atoms = _harmonic(SIGNED | {"statistics": statistics}, seed=2)
    # Strains below 0.1, where gamma C_V / B decides the sign.
    atoms.eos[:, 3] += 50.0
    atoms = atoms.at([(50.0, 0.0), (300.0, 7.0), (900.0, 30.0)])
    out = atoms()
    gibbs, gamma = gibbs_from_equations(atoms)
    close(out.gibbs_residual_eV_per_atom, gibbs, rtol=1e-10, atol=1e-13)
    assert (gamma < 0.0).any() and (gamma > 0.0).any()
    assert torch.equal(torch.sign(out.thermal_expansion_1_per_K), torch.sign(gamma[:, 0]))
    assert (out.heat_capacity_cp_eV_per_atom_K > 0.0).all() and (out.bulk_modulus_GPa > 0.0).all()
    if statistics == "quantum_zp":  # classical entropies are negative below ~theta / e
        assert (out.entropy_eV_per_atom_K > 0.0).all()


def _two_component_atom(debye: tuple[float, float], einstein: tuple[float, float], bulk_GPa: float) -> Atoms:
    """One atom with ``(theta / K, gamma)`` of its Debye mode and of its first Einstein mode.

    The second Einstein mode is at 900 K with the gamma of the first.
    """

    zero, eos = torch.zeros(1, 8), torch.zeros(1, 9)
    for column, (theta, offset) in enumerate(((debye[0], -2.39), (einstein[0], -3.26), (900.0, -1.82))):
        zero[0, column] = math.log(math.expm1(theta / 4000.0)) - offset
    eos[0, 0], eos[0, 3], eos[0, 6] = 2.5, math.log(math.expm1(bulk_GPa - 1e-3)), 2.0
    eos[0, 7] = raw_gamma(debye[1])
    eos[0, 2] = eos[0, 5] = raw_gamma(einstein[1]) - raw_gamma(debye[1])
    single = torch.zeros(1, dtype=torch.long)
    return Atoms(zero, eos, single, torch.zeros(1), torch.zeros(1), single, GRUNEISEN | COMPONENTS)


def test_components_turn_the_expansion_negative_at_low_temperature_only() -> None:
    # As in silicon: alpha < 0 while the soft modes dominate C_V, alpha > 0 once the stiff ones are excited.
    atoms = _two_component_atom((80.0, -1.5), (600.0, 1.5), bulk_GPa=80.0)
    atoms = atoms.at([(t, 0.0) for t in (10.0, 30.0, 60.0, 300.0, 600.0, 1000.0)])
    out = atoms()
    alpha = out.thermal_expansion_1_per_K
    assert (alpha[:3] < 0).all() and (alpha[3:] > 0).all()
    assert (atoms(gruneisen_spectral_components=False).thermal_expansion_1_per_K < 0).all()
    assert (out.entropy_eV_per_atom_K > 0).all() and (out.heat_capacity_cp_eV_per_atom_K > 0).all()


# ----------------------------------------------------------------------------------------------- extreme states


def _extreme_atoms(seed: int, options: dict[str, object], dtype: torch.dtype, floor: bool = True) -> Atoms:
    """64 atoms in structures of four, at T from 5 to 4000 K and P from 0 to 40 GPa.

    They cover gamma at -m to rounding and large, |q| near 3, B' near 1, B0 from about 1e-2 to 280 GPa and spectrum
    temperatures from a few K to 4000 K.  With ``floor`` eight atoms are at the 1e-3 GPa floor of B0.
    """

    generator = torch.Generator().manual_seed(seed)
    zero = 0.8 * torch.randn(64, 12, generator=generator)
    zero[:, 0:3] += 4.0 * torch.rand(64, 3, generator=generator) - 2.0
    zero[:, 11] = 3.0 * torch.randn(64, generator=generator)
    eos = torch.randn(64, 9, generator=generator)
    eos[:, 0] = 0.3 * torch.randn(64, generator=generator)
    eos[:, 3] = 300.0 * torch.rand(64, generator=generator) - 120.0
    if floor:
        eos[:8, 3] = -150.0
    eos[:, 6] = 3.0 * torch.randn(64, generator=generator)
    eos[:, 7] = 6.0 * torch.randn(64, generator=generator) - 2.0
    eos[::4, 7] = -40.0
    eos[:, 8] = 4.0 * torch.randn(64, generator=generator)
    if options.get("gruneisen_spectral_components"):
        eos[:, [2, 5]] = 1.5 * torch.randn(64, 2, generator=generator)
        eos[::5, 2] = 30.0
        eos[1::5, 5] = -30.0
    else:
        eos[:, [2, 5]] = 0.0
    reference = 4.0 + 30.0 * torch.rand(64, generator=generator)
    t, p = torch.cartesian_prod(torch.logspace(math.log10(5.0), math.log10(4000.0), 14), torch.linspace(0, 40, 6)).T
    graphs = torch.arange(16).repeat_interleave(84)
    t, p, modes = t.repeat(16), p.repeat(16), torch.arange(16 * 84) % 4
    options = options | {"bulk_init_offset_GPa": 100.0, "reference_volume_A3": reference.to(dtype)}
    if options.get("anharmonic"):
        options |= {"classical": (modes == 1) | (modes == 2), "anharmonic_rows": modes >= 2}
    return Atoms(*(v.to(dtype) for v in (zero, eos)), torch.arange(64) // 4, t.to(dtype), p.to(dtype), graphs, options)


@parametrize("dtype", [torch.float64, torch.float32])
@parametrize("floor", [False, True])
@parametrize("name", ["signed", "components", "exact-components"])
def test_responses_and_gradients_stay_finite(name: str, floor: bool, dtype: torch.dtype) -> None:
    for seed in (11, 12):
        atoms = _extreme_atoms(seed, CASES[name], dtype, floor)
        eos = atoms.eos.clone().requires_grad_()
        fields = torch.stack(tuple(atoms(eos=eos)))
        assert fields.isfinite().all()
        if dtype == torch.float32 and floor:
            continue  # with B0 at its floor and B' near 1 the gradients overflow for any gamma
        (gradient,) = torch.autograd.grad(fields.sum(), eos)
        assert gradient.isfinite().all()


@parametrize("statistics", ["quantum_zp", "classical"])
@parametrize("bound", [0.0, BOUND])
def test_harmonic_atoms_keep_positive_entropy_and_heat_capacity(statistics: str, bound: float) -> None:
    options = GRUNEISEN | {"statistics": statistics, "gruneisen_negative_bound": bound}
    atoms = _extreme_atoms(13, options, torch.float64)
    atoms = replace(atoms, zero=atoms.zero[:, :8].clone())
    atoms.zero[:, 6:8] = 0.0
    atoms = atoms.at(torch.stack((atoms.t, atoms.p), dim=1)[:84].tolist())
    out = atoms()
    if statistics == "quantum_zp":
        assert (out.entropy_eV_per_atom_K >= 0.0).all()
    assert (out.heat_capacity_cp_eV_per_atom_K >= -1e-12).all()
    # The relaxation R adds to both: -dR/dT >= 0 and -T d2R/dT2 >= 0.
    t = atoms.t.clone().requires_grad_()
    terms, _ = atoms.terms(t=t)
    assert bound == 0.0 or (terms.gamma_energy_eV < 0.0).any()
    (slope,) = torch.autograd.grad(atom_relaxation(terms).sum(), t, create_graph=True)
    (curvature,) = torch.autograd.grad(slope.sum(), t)
    assert (slope <= 0.0).all() and (t * curvature <= 1e-15).all()


# ------------------------------------------------------------------------------------------ model and training


def _save(path, model: ThermoModel, step: int = 1) -> None:
    save_checkpoint(
        path,
        model,
        torch.optim.AdamW(model.parameters()),
        config=ExperimentConfig(model=model.config, sidecar_root=path.parent),
        step=step,
        epoch=0,
        best_validation_metrics={},
    )


QUERIES = (
    torch.tensor([300.0, 900.0, 1500.0, 600.0, 1200.0, 2000.0, 450.0, 1000.0], dtype=torch.float32),
    torch.tensor([0.5, 5.0, 20.0, 0.5, 10.0, 3.0, 30.0, 1.0], dtype=torch.float32),
    torch.tensor([0, 1, 0, 1, 1, 0, 1, 0]),
)
MODES = torch.tensor([0, 1, 2, 3, 0, 2, 1, 3])


@parametrize("changes", [SIGNED, COMPONENTS], ids=["signed", "components"])
def test_model_passes_the_options_to_the_response(changes: dict, tmp_path) -> None:
    torch.set_default_dtype(torch.float32)  # restored by the fixture
    config = _physical_config(anharmonic_volume_coupling=True, **changes)
    torch.manual_seed(3)
    model = ThermoModel(config)
    plain = ThermoModel(replace(config, **dict.fromkeys(changes, False) | {"gruneisen_negative_bound": 0.0}))
    plain.load_state_dict(model.state_dict())
    component_weights = model.head.equation_of_state_head.network[-1].weight[[2, 5]]
    assert not component_weights.any()  # the model starts at the shared form

    coefficients = model.encode(*_graph_inputs(), reference_volume_A3=REFERENCE_VOLUMES)
    eos = coefficients.equation_of_state.detach().clone()
    for atom, gamma in ((0, -1.5), (2, -0.4), (4, -1.9), (5, -0.8)):
        eos[atom, 7] = raw_gamma(gamma)
    eos[:, [2, 5]] = 1.5 * torch.randn(7, 2)
    coefficients = coefficients._replace(equation_of_state=eos)
    out = model.evaluate(coefficients, *QUERIES, MODES)
    options = COUPLED | {"anharmonic_bound_eV": config.anharmonic_bound_eV} | changes
    expected = atomwise_thermodynamic_response(
        coefficients.zero_pressure.double(),
        eos.double(),
        coefficients.atom_to_graph,
        QUERIES[0].double(),
        QUERIES[1].double(),
        QUERIES[2],
        bulk_init_offset_GPa=config.bulk_init_offset_GPa,
        reference_volume_A3=REFERENCE_VOLUMES.double(),
        classical=(MODES == 1) | (MODES == 2),
        anharmonic_rows=MODES >= 2,
        **options,
    )
    assert_fields_close(expected, [value.double() for value in out], rtol=3e-5, atol=0.0)
    change = out.thermal_expansion_1_per_K - plain.evaluate(coefficients, *QUERIES, MODES).thermal_expansion_1_per_K
    assert change.abs().max() > 1e-6

    parts = model.atomwise_contributions(coefficients, *QUERIES, MODES)
    counts = torch.bincount(parts.query_index)
    for values, field in (
        (parts.gibbs_residual_eV, out.gibbs_residual_eV_per_atom),
        (parts.volume_A3, out.volume_A3_per_atom),
    ):
        mean = values.new_zeros(8).index_add_(0, parts.query_index, values) / counts
        close(mean, field, rtol=2e-6, atol=1e-10)
    nodes = (torch.tensor([20.0, 20.0]), torch.tensor([0, 1]))
    moments = [network.head.spectral_moments(coefficients, *nodes).log_energy for network in (model, plain)]
    assert (moments[0] - moments[1]).abs().max() > 1e-4

    # A checkpoint loads only into a model with the same options.
    _save(tmp_path / "signed", model)
    load_checkpoint(tmp_path / "signed", ThermoModel(config))
    with pytest.raises(ValueError, match="configuration"):
        load_checkpoint(tmp_path / "signed", plain)
