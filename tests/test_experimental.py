"""Query mode 4: the experimental adapter (ModelConfig.experimental_*) and each of its terms."""

from __future__ import annotations

import json
import math

import pytest
import torch
from adapter_utils import (
    ALL_TERMS,
    BULK_MODULUS,
    ENTROPY,
    EXPANSION,
    GIBBS,
    HEAT_CAPACITY,
    QUERIES,
    UMA_STATIC,
    VOLUME,
    assert_close,
    assert_consistent,
    assert_equal,
    assert_other_modes_equal,
    base_config,
    decode,
    encode,
    evaluate,
    inputs_with,
    models,
    on,
    other_geometry,
    randomize,
    save_adapter,
    set_bias,
    set_constants,
    uma_models,
    variant,
)
from test_model import _graph_inputs

from tips.checkpoint import load_model_bundle, save_model_bundle
from tips.model import (
    BOLTZMANN_EV_PER_K,
    EXPERIMENTAL_DOS_TC_K,
    EXPERIMENTAL_ELECTRONIC_SCALE,
    EXPERIMENTAL_ELECTRONIC_START,
    EXPERIMENTAL_MAGNETIC_SCALE,
    EXPERIMENTAL_STATIC_BOUND_EV,
    EXPERIMENTAL_STATIC_SCALE_EV,
    EXPERIMENTAL_TERM_COLUMNS,
    EXPERIMENTAL_TERMS,
    MAGNETIC_FAMILIES,
    MAGNETIC_SITE_OFF_RAW,
    QUERY_MODE_EXPERIMENTAL,
    QUERY_MODE_QUANTUM_PHYSICAL,
    STATIC_SCALE_CLASSES,
    ThermoModel,
    electronic_dos_terms,
    experimental_thermal_terms,
    ihj_magnetic_terms,
    spectral_log_scale,
    uma_invariants,
)
from tips.thermo import spectral_parameters

# Imported from here by the tests of other modules.
_base_config, _models, _randomize, _set_bias = base_config, models, randomize, set_bias

OXIDE = STATIC_SCALE_CLASSES.index("oxide")
ATOM_GRAPH = _graph_inputs()[4]  # the structure of each atom of the test graphs


def spectrum(model: ThermoModel, zero_pressure: torch.Tensor) -> torch.Tensor:
    """The spectrum temperatures above their minimum (K)."""

    minimum = model.config.einstein_temperature_min
    return spectral_parameters(zero_pressure[:, :8], einstein_temperature_min=minimum)[0] - minimum


def anharmonic(model: ThermoModel, zero_pressure: torch.Tensor) -> torch.Tensor:
    """The decoded anharmonic coefficients a2 and a3 (eV)."""

    bound = model.config.anharmonic_bound_eV
    return bound * torch.tanh(zero_pressure[:, 8:10] / bound)


def saturated(raw: torch.Tensor | float, scale: float, bound: float) -> torch.Tensor:
    """An output in physical units, bounded by a tanh."""

    return bound * torch.tanh(scale * torch.as_tensor(raw) / bound)


# ----------------------------------------------------------------------------------- the mode as a whole
def test_mode_4_starts_at_mode_3() -> None:
    """V, B and alpha start at mode 3.  G, S and C_P differ by the starts of the positive terms: the electronic and DOS
    gammas at 1e-4 of their scale and a magnetic L of 1e-4."""

    base, adapted = models(**ALL_TERMS, experimental_element_references=True)
    coefficients = encode(adapted)
    raw = coefficients.experimental.clone()
    mask = adapted.head.experimental.columns["electronic_scale"].start + 1
    assert bool((raw[:, mask] == 1.0).all())  # the DOS term applies to both structures
    raw[:, mask] = 0.0
    assert not bool(raw.any())
    reference, start = evaluate(base, QUERY_MODE_QUANTUM_PHYSICAL), evaluate(adapted, coefficients=coefficients)
    for name in (VOLUME, BULK_MODULUS, EXPANSION):
        torch.testing.assert_close(getattr(start, name), getattr(reference, name), rtol=2e-6, atol=0.0)
    t = QUERIES[0]
    gamma = torch.full_like(t, EXPERIMENTAL_ELECTRONIC_SCALE * EXPERIMENTAL_ELECTRONIC_START)
    magnetic = torch.full_like(t, EXPERIMENTAL_MAGNETIC_SCALE * EXPERIMENTAL_ELECTRONIC_START)
    gibbs, entropy, _ = experimental_thermal_terms(t, gamma, gamma, gamma * (1.0 + 1.0 / 9.0), magnetic)
    torch.testing.assert_close(getattr(start, GIBBS) - getattr(reference, GIBBS), gibbs, rtol=0.05, atol=3e-7)
    torch.testing.assert_close(getattr(start, ENTROPY) - getattr(reference, ENTROPY), entropy, rtol=1e-3, atol=1e-10)

    positive = ("electronic", "electronic_dos", "electronic_scale", "magnetic", "magnetic_scale",
                "magnetic_tstar")
    base, adapted = models(**{name: True for name in ALL_TERMS if not name.endswith(positive)})
    assert_close(evaluate(adapted), evaluate(base, QUERY_MODE_QUANTUM_PHYSICAL), rtol=2e-6, atol=1e-9)


def test_modes_0_to_3_ignore_the_adapter() -> None:
    base, adapted = models(**ALL_TERMS, experimental_element_references=True)
    randomize(adapted, 2.0)
    assert_other_modes_equal(adapted, base)
    coefficients = encode(adapted)
    t, p, graphs = QUERIES
    alone = evaluate(adapted, coefficients=coefficients)
    for mode in range(4):  # mixed with mode 4 in one call
        modes = torch.tensor([mode, QUERY_MODE_EXPERIMENTAL] * 3)
        with torch.no_grad():
            mixed = adapted.evaluate(coefficients, t, p, graphs, modes)
        rows = modes == mode
        for value, reference, experimental in zip(mixed, evaluate(base, mode), alone, strict=True):
            torch.testing.assert_close(value, torch.where(rows, reference, experimental), rtol=1e-6, atol=1e-10)


def test_thermal_terms_are_exact_derivatives() -> None:
    f64 = torch.float64

    def check(terms, *coefficients) -> tuple:
        gibbs, entropy, heat = terms(temperature, *(torch.tensor(c, dtype=f64) for c in coefficients))
        (slope,) = torch.autograd.grad(gibbs.sum(), temperature, create_graph=True)
        (curvature,) = torch.autograd.grad(slope.sum(), temperature)
        torch.testing.assert_close(entropy, -slope)
        torch.testing.assert_close(heat, -temperature.detach() * curvature)
        return entropy.detach(), heat.detach()

    temperature = torch.tensor([50.0, 400.0, 1200.0, 3000.0], dtype=f64, requires_grad=True)
    entropy, heat = check(experimental_thermal_terms, [2e-8, 0.0, 5e-8, 1e-9])  # Sommerfeld gamma
    assert bool((entropy >= 0).all() and (heat >= 0).all())
    check(ihj_magnetic_terms, [1.2] * 4, [700.0] * 4)
    entropy, _ = check(electronic_dos_terms, [2e-8, 0.0, 5e-8, 1e-9], [2e-8, 4e-8, 5e-8 / 9.0, 3e-9])
    torch.testing.assert_close(entropy[0], torch.tensor(1e-6, dtype=f64))  # gamma0 = gamma1: gamma T


def test_electronic_dos_term_limits() -> None:
    """S = gamma0 T far below Tc and T (gamma0 + gamma1) / 2 at Tc; S and C_P stay nonnegative down to
    gamma1 = gamma0 / 9."""

    one = lambda value: torch.tensor([value], dtype=torch.float64)
    torch.testing.assert_close(electronic_dos_terms(one(10.0), one(1e-8), one(5e-8))[1], one(1e-7), rtol=1e-4, atol=0.0)
    torch.testing.assert_close(electronic_dos_terms(one(EXPERIMENTAL_DOS_TC_K), one(1e-8), one(3e-8))[1],
                               one(EXPERIMENTAL_DOS_TC_K * 2e-8))
    dense = torch.linspace(1.0, 6000.0, 600, dtype=torch.float64)
    _, entropy, heat = electronic_dos_terms(dense, one(1e-8).expand(600), one(1e-8 / 9.0).expand(600))
    assert bool((entropy >= 0).all() and (heat >= -1e-20).all())


def _all_terms() -> ThermoModel:
    _, model = models(**ALL_TERMS)
    randomize(model)
    set_bias(model, "electronic", 3.0)
    return model


def _local_spectrum() -> ThermoModel:
    _, model = uma_models(**on("pressure_shift", "spectral_local"))
    _uniform_spectral_scale(model, 2.0)
    return model


def _electronic_pressure() -> ThermoModel:
    _, model = models(**on("pressure_shift", "electronic"), experimental_electronic_pressure_exponent=1.5)
    randomize(model)
    set_bias(model, "electronic", 3.0)
    return model


@pytest.mark.parametrize(("build", "share_rtol"), [
    (_all_terms, 2e-6),
    (_electronic_pressure, 2e-6),
    (_local_spectrum, 1e-5),
], ids=["all", "electronic pressure", "local spectrum"])
def test_mode_4_is_thermodynamically_consistent(build, share_rtol: float, one_thread) -> None:
    model = build()
    assert_consistent(model, encode(model), share_rtol=share_rtol)


# ----------------------------------------------------------------------------------- static-energy terms
def test_element_references_follow_the_composition() -> None:
    _, adapted = models(experimental_element_references=True)
    adapter = adapted.head.experimental
    set_constants(adapter.element_reference_eV, {6: -1.0, 8: -2.0, 13: -3.0, 14: -4.0})
    adapter.element_reference_mask[[8, 13, 14]] = True
    values, known = adapted.element_reference_energy(_graph_inputs()[1], ATOM_GRAPH)
    # Structure 0 is Si, O, Si, C (C without a fitted reference), structure 1 Al, O, O.
    torch.testing.assert_close(values, torch.tensor([(-4.0 - 2.0 - 4.0 - 1.0) / 4, (-3.0 - 4.0) / 3]))
    assert known.tolist() == [False, True]


def test_energy_offsets_add_to_the_static_energy() -> None:
    _, adapted = models(**on("static_offset", "composition_offset", "hubbard_offset", "pressure_shift"),
                        experimental_static_width=24, experimental_static_layers=3)
    adapter = adapted.head.experimental
    randomize(adapted)
    set_constants(adapter.hubbard_offset_eV, {26: -2.5, 8: 7.0})  # Fe, and O, which is not a +U element
    inputs = inputs_with([26, 8, 26, 6, 26, 13, 13])  # Fe-O-C and Fe-Al (no O or F)
    terms = decode(adapted, inputs)
    torch.testing.assert_close(terms.hubbard_offset_eV, torch.tensor([-2.5, 0.0, -2.5, 0.0, 0.0, 0.0, 0.0]))
    torch.testing.assert_close(terms.static_offset_eV,
                               terms.structure_offset_eV + terms.composition_offset_eV + terms.hubbard_offset_eV)
    energies = adapted.head.experimental_energies(encode(adapted, inputs))
    assert list(energies) == ["static_offset", "composition_offset", "hubbard_offset"]
    other = decode(adapted, other_geometry(inputs))
    torch.testing.assert_close(other.composition_offset_eV, terms.composition_offset_eV)
    torch.testing.assert_close(other.hubbard_offset_eV, terms.hubbard_offset_eV)
    assert not torch.allclose(other.structure_offset_eV, terms.structure_offset_eV)
    before = evaluate(adapted, coefficients=encode(adapted, inputs))
    set_constants(adapter.hubbard_offset_eV, {26: -1.5})
    after = evaluate(adapted, coefficients=encode(adapted, inputs))
    shift = torch.where(QUERIES[2] == 0, 0.5, 0.0)  # +1 eV on two of four atoms
    torch.testing.assert_close(getattr(after, GIBBS) - getattr(before, GIBBS), shift, rtol=0, atol=2e-6)


@pytest.mark.parametrize(("term", "numbers", "constants", "atoms"), [
    ("hubbard_offset", [25, 9, 25, 25, 28, 8, 3], {25: -0.3, 28: 0.2, 9: 5.0}, [0, 2, 3, 4]),  # Mn-F, Li-Ni-O
    ("metal_offset", [28, 8, 28, 13, 13, 28, 28], {28: -0.3, 13: 0.2, 8: 5.0}, [0, 2, 3]),  # Al-Ni-O, Al-Ni
])
def test_element_constants_act_on_their_atoms_of_compounds(term, numbers, constants, atoms) -> None:
    """The offset (eV) is the constant on ``atoms`` and 0 elsewhere, and each atom has the weight 1 / N in G."""

    _, adapted = models(**on(term), experimental_element_references=True)
    inputs = inputs_with(numbers)
    assert not bool(encode(adapted, inputs).experimental.any())
    parameter = getattr(adapted.head.experimental, f"{term}_eV")
    set_constants(parameter, constants)
    terms = decode(adapted, inputs)
    expected = torch.tensor([constants[z] if k in atoms else 0.0 for k, z in enumerate(numbers)])
    torch.testing.assert_close(getattr(terms, f"{term}_eV"), expected)
    torch.testing.assert_close(terms.static_offset_eV, expected)
    t, p, graphs = QUERIES
    out = adapted.evaluate(encode(adapted, inputs), t, p, graphs, torch.full_like(graphs, QUERY_MODE_EXPERIMENTAL))
    getattr(out, GIBBS).sum().backward()
    gradient = torch.zeros_like(parameter)
    for k in atoms:
        gradient[numbers[k]] += 3 / (4 if k < 4 else 3)  # three queries of each structure
    torch.testing.assert_close(parameter.grad, gradient)


def test_static_offset_reads_each_atoms_uma_invariants() -> None:
    base, adapted = uma_models(**UMA_STATIC)
    assert_other_modes_equal(adapted, base)
    inputs = _graph_inputs()
    adapter = adapted.head.experimental
    coefficients = encode(adapted)
    scalar = adapted.trunk(*inputs).scalar
    invariants = uma_invariants(inputs[0], adapted.config)  # l = 0 and |l = 1|
    raw = adapted.head.experimental_raw(adapted.head.experimental_features(scalar, invariants), coefficients, inputs[1])
    assert torch.equal(raw, coefficients.experimental)
    own = adapter.static_inputs(torch.cat((scalar, invariants), dim=1), adapted.head.experimental_context(coefficients))
    standardized = (invariants - adapter.static_uma_mean) / adapter.static_uma_std
    torch.testing.assert_close(own[:, -standardized.shape[1]:], standardized)
    terms = decode(adapted)
    torch.testing.assert_close(terms.structure_offset_eV, saturated(
        adapter.networks["static"](own)[:, 0], EXPERIMENTAL_STATIC_SCALE_EV, EXPERIMENTAL_STATIC_BOUND_EV))
    _assert_local(adapted, "structure_offset_eV")


def _assert_local(model: ThermoModel, name: str) -> None:
    """New embeddings on structure 1 change its atoms' values and leave those of structure 0."""

    embeddings, *graph = _graph_inputs()
    embeddings = torch.cat((embeddings[:4], torch.randn_like(embeddings[4:])))
    value, moved = getattr(decode(model), name), getattr(decode(model, (embeddings, *graph)), name)
    torch.testing.assert_close(moved[:4], value[:4])
    assert not torch.allclose(moved[4:], value[4:])


# ----------------------------------------------------------------------------------- pressure terms
def test_pressure_shift_is_the_legendre_transform_of_a_static_tilt() -> None:
    """G4(T, P) = G3(T, P + p) - [G3(0, p) - G3(0, 0)], and the other outputs are mode 3 at P + p."""

    base, adapted = models(**on("pressure_shift"))
    set_bias(adapted, "pressure_shift", 1.5)
    coefficients = encode(adapted)
    shift = decode(adapted).pressure_GPa
    assert bool((shift > 2.0).all())
    t, p, graphs = QUERIES
    three, cold = torch.full_like(graphs, 3), torch.full((2,), 1.0e-3)
    with torch.no_grad():
        shifted = base.evaluate(coefficients, t, p + shift[graphs], graphs, three)
        level = getattr(base.evaluate(coefficients, cold, shift, torch.arange(2), three[:2]), GIBBS) \
            - getattr(base.evaluate(coefficients, cold, torch.zeros(2), torch.arange(2), three[:2]), GIBBS)
    out = evaluate(adapted, coefficients=coefficients)
    torch.testing.assert_close(getattr(out, GIBBS), getattr(shifted, GIBBS) - level[graphs], rtol=1e-6, atol=2e-7)
    for name in (VOLUME, ENTROPY, HEAT_CAPACITY, BULK_MODULUS):
        torch.testing.assert_close(getattr(out, name), getattr(shifted, name), rtol=1e-6, atol=1e-10)
    plain = evaluate(base, 3)
    torch.testing.assert_close(getattr(out, GIBBS)[0], getattr(plain, GIBBS)[0], atol=2e-7, rtol=0)
    assert bool((getattr(out, VOLUME) < getattr(plain, VOLUME)).all())


def test_pressure_shift_is_trainable_under_both_derivative_modes() -> None:
    _, adapted = models(**on("pressure_shift", "electronic"))
    randomize(adapted, 0.3)
    grads = []
    for derivatives in ("reverse", "jvp"):
        model = variant(adapted, response_derivatives=derivatives)
        t, p, graphs = QUERIES
        out = model.evaluate(encode(model), t, p, graphs, torch.full_like(graphs, QUERY_MODE_EXPERIMENTAL))
        thermal = getattr(out, ENTROPY).sum() + getattr(out, HEAT_CAPACITY).sum()
        (getattr(out, VOLUME).sum() + 1e3 * thermal).backward()
        layer, columns = model.head.experimental.output_layer("pressure_shift")
        grads.append(layer.bias.grad[columns])
    assert float(grads[0].abs().min()) > 0.0
    torch.testing.assert_close(grads[0], grads[1], rtol=1e-4, atol=1e-7)


def test_negative_pressure_shift_stays_inside_the_static_isotherms() -> None:
    base, adapted = models(**on("pressure_shift"))
    set_bias(adapted, "pressure_shift", -1.0e4)  # at the lower bound
    assert bool((decode(adapted).pressure_GPa < 0.0).all())
    out = evaluate(adapted)
    assert all(bool(torch.isfinite(value).all()) for value in out)
    assert bool((getattr(out, VOLUME) > getattr(evaluate(base, 3), VOLUME)).all())
    assert bool((getattr(out, ENTROPY)[1:] > 0).all() and (getattr(out, HEAT_CAPACITY)[1:] > 0).all())
    assert bool((getattr(out, BULK_MODULUS) > 0).all())


def test_electronic_pressure_expands_the_cell_with_the_electronic_free_energy() -> None:
    """experimental_electronic_pressure_exponent g: p_el = -g G_el / V_r, zero at T -> 0."""

    model = _electronic_pressure()
    off = variant(model, experimental_electronic_pressure_exponent=0.0)
    coefficients = encode(model)
    out, reference = (getattr(evaluate(m, coefficients=coefficients), VOLUME) for m in (model, off))
    assert bool((out[1:] > reference[1:]).all())
    torch.testing.assert_close(out[0], reference[0], rtol=1e-6, atol=1e-6)  # 5 K


# ----------------------------------------------------------------------------------- thermal terms
def test_anharmonic_scale_multiplies_the_anharmonic_coefficients() -> None:
    base, adapted = models(**on("anharmonic_scale"))
    before = encode(adapted).zero_pressure
    assert torch.equal(decode(adapted).zero_pressure, before)
    assert_close(evaluate(adapted), evaluate(base, QUERY_MODE_QUANTUM_PHYSICAL), rtol=2e-6, atol=1e-9)
    set_constants(adapted.head.experimental.anharmonic_scale_log, {-1: -0.2, OXIDE: 0.5})  # global and class
    after = decode(adapted).zero_pressure
    torch.testing.assert_close(anharmonic(adapted, after), math.exp(0.3) * anharmonic(adapted, before), rtol=1e-4,
                               atol=1e-8)
    assert torch.equal(after[:, :8], before[:, :8]) and torch.equal(after[:, 10:], before[:, 10:])


def test_electronic_dos_term_applies_by_composition() -> None:
    _, adapted = models(**on("electronic_dos", "electronic_scale"))
    cases = {  # no f electrons, no magnetic metal
        (29,): True, (23,): True, (11, 17): True, (22, 6): True, (26,): False, (26, 8): False, (58, 8): False,
        (23, 7): False, (92, 8): False, (28, 28, 28, 13): False}
    numbers = torch.tensor([z for elements in cases for z in elements])
    batch = torch.tensor([index for index, elements in enumerate(cases) for _ in elements])
    mask = adapted.head.experimental.electronic_dos_mask(numbers, batch, len(cases))
    assert mask.tolist() == [applies for elements, applies in cases.items() for _ in elements]


def test_physics_terms_take_class_and_family_scales() -> None:
    """gamma0 and gamma1 times exp(global + class) and L times exp(global + family); the magnetic term is -k T L in G
    and k L in S."""

    _, adapted = models(**on("electronic_dos", "electronic_scale", "magnetic", "magnetic_scale"))
    adapter = adapted.head.experimental
    set_bias(adapted, "electronic_dos", 3.0, column=0)
    set_bias(adapted, "electronic_dos", 2.5, column=1)
    set_bias(adapted, "magnetic", 2.0)
    inputs = inputs_with([14, 8, 14, 6, 26, 8, 8])  # an oxide with the DOS term and an iron oxide without it
    start = decode(adapted, inputs)
    set_constants(adapter.electronic_scale_log, {OXIDE: 0.3, -1: -0.1})
    set_constants(adapter.magnetic_scale_log, {MAGNETIC_FAMILIES.index("3d"): 0.2, -1: 0.05})
    terms = decode(adapted, inputs)
    assert bool((start.dos_gamma0_eV_per_K2[:4] > 1e-9).all()) and not bool(start.dos_gamma0_eV_per_K2[4:].any())
    assert bool((start.dos_gamma1_eV_per_K2 >= start.dos_gamma0_eV_per_K2 / 9.0).all())
    for name in ("dos_gamma0_eV_per_K2", "dos_gamma1_eV_per_K2"):
        torch.testing.assert_close(getattr(terms, name), getattr(start, name) * math.exp(0.2))
    factor = torch.exp(torch.tensor([0.05, 0.05, 0.05, 0.05, 0.25, 0.05, 0.05]))  # Fe
    torch.testing.assert_close(terms.magnetic_entropy_kB, start.magnetic_entropy_kB * factor)
    _, electronic = models(**on("electronic_dos", "electronic_scale"))
    electronic.load_state_dict(adapted.state_dict(), strict=False)
    both, alone = (evaluate(model, coefficients=encode(model, inputs)) for model in (adapted, electronic))
    L = terms.magnetic_entropy_kB
    entropy = BOLTZMANN_EV_PER_K * torch.stack((L[:4].mean(), L[4:].mean()))[QUERIES[2]]
    torch.testing.assert_close(getattr(both, ENTROPY) - getattr(alone, ENTROPY), entropy, rtol=1e-4, atol=1e-10)
    torch.testing.assert_close(getattr(both, GIBBS) - getattr(alone, GIBBS), -entropy * QUERIES[0], rtol=1e-4,
                               atol=1e-7)
    for name in (VOLUME, HEAT_CAPACITY, BULK_MODULUS):
        torch.testing.assert_close(getattr(both, name), getattr(alone, name), rtol=1e-6, atol=1e-10)


def test_magnetic_entropy_freezes_out_below_its_ordering_temperature() -> None:
    """The third-law IHJ form with T* = exp(raw) K: S(0) = 0 and the high-T limit k L far above T*."""

    _, adapted = models(**on("magnetic", "magnetic_tstar"))
    set_bias(adapted, "magnetic", 2.0)
    _, plain = models(**on("magnetic"))
    plain.load_state_dict(adapted.state_dict(), strict=False)
    start, limit = evaluate(adapted), evaluate(plain)  # T* = 1 K
    warm = slice(1, None)
    for name in (ENTROPY, HEAT_CAPACITY, VOLUME, BULK_MODULUS, EXPANSION):
        torch.testing.assert_close(getattr(start, name)[warm], getattr(limit, name)[warm], rtol=1e-5, atol=1e-8)
    # G keeps the disordering enthalpy at T* = 1 K, a constant of each structure of about 0.1 meV/atom
    offset = (getattr(start, GIBBS) - getattr(limit, GIBBS))[warm]
    assert bool((offset > 0).all()) and float(offset.max()) < 3e-4
    torch.testing.assert_close(offset[[0, 2]], offset[[2, 4]], rtol=2e-3, atol=1e-6)
    set_bias(adapted, "magnetic_tstar", math.log(1000.0))
    torch.testing.assert_close(decode(adapted).magnetic_tstar_K, torch.full((7,), 1000.0, dtype=torch.float64),
                               check_dtype=False)
    ordered = getattr(evaluate(adapted), ENTROPY)
    limit = getattr(limit, ENTROPY)
    assert float(ordered[1]) < float(limit[1]) - 1e-6  # 300 K
    torch.testing.assert_close(ordered[4], limit[4], rtol=2e-3, atol=1e-7)  # 2500 K
    f64 = torch.float64
    assert all(float(value) == 0.0 for value in ihj_magnetic_terms(
        torch.zeros(1, dtype=f64), torch.ones(1, dtype=f64), torch.full((1,), 700.0, dtype=f64)))


# ----------------------------------------------------------------------------------- the local spectral scale
def _uniform_spectral_scale(model: ThermoModel, raw: float) -> None:
    """Give every atom the same raw output of the local spectral scale."""

    layer, columns = model.head.experimental.output_layer("spectral_local")
    with torch.no_grad():
        layer.weight[columns] = 0.0
        layer.bias[columns] = raw


def test_spectral_local_scales_each_atoms_spectrum_from_its_own_invariants() -> None:
    """The spectrum temperatures of an atom times exp(dlntheta), dlntheta from an MLP on its standardized invariants."""

    base, start = models(**on("spectral_local"))
    reference = evaluate(base, QUERY_MODE_QUANTUM_PHYSICAL)
    assert_close(evaluate(start), reference, rtol=2e-6, atol=1e-9)
    base, adapted = uma_models(**on("spectral_local"))
    assert_other_modes_equal(adapted, base)
    adapter = adapted.head.experimental
    invariants = uma_invariants(_graph_inputs()[0], adapted.config)
    standardized = (invariants - adapter.static_uma_mean) / adapter.static_uma_std
    log_scale = spectral_log_scale(adapter.networks["spectral_local"](standardized)[:, 0])
    terms, before = decode(adapted), encode(adapted).zero_pressure
    torch.testing.assert_close(terms.spectral_local_log_scale, log_scale)
    assert bool((log_scale.abs() > 1e-3).all())
    torch.testing.assert_close(spectrum(adapted, terms.zero_pressure),
                               spectrum(adapted, before) * torch.exp(log_scale)[:, None], rtol=1e-5, atol=1e-9)
    assert torch.equal(terms.zero_pressure[:, 3:], before[:, 3:])
    _assert_local(adapted, "spectral_local_log_scale")
    _uniform_spectral_scale(adapted, -3.0)
    softer = evaluate(adapted)
    assert bool((getattr(softer, ENTROPY) > getattr(reference, ENTROPY)).all())
    assert bool((getattr(softer, GIBBS) < getattr(reference, GIBBS)).all())


def test_spectral_local_from_the_composition_is_the_same_for_every_polymorph() -> None:
    """Inputs "composition": the atom's element and its structure's atom fractions."""

    base, adapted = models(**on("pressure_shift", "spectral_local"), experimental_spectral_local_inputs="composition")
    assert_close(evaluate(adapted), evaluate(base, QUERY_MODE_QUANTUM_PHYSICAL), rtol=2e-6, atol=1e-9)
    randomize(adapted)
    adapter = adapted.head.experimental
    one_hot = torch.nn.functional.one_hot(_graph_inputs()[1], adapter.n_elements).float()
    fractions = torch.stack((one_hot[:4].mean(0), one_hot[4:].mean(0)))[ATOM_GRAPH]
    expected = spectral_log_scale(adapter.networks["spectral_local"](torch.cat((one_hot, fractions), dim=1))[:, 0])
    assert bool((expected.abs() > 1e-4).all())
    torch.testing.assert_close(decode(adapted).spectral_local_log_scale, expected)
    torch.testing.assert_close(decode(adapted, other_geometry()).spectral_local_log_scale, expected)
    # a UMA static offset beside it carries the invariants, which this term does not read
    _, both = uma_models(**UMA_STATIC, **on("spectral_local"), experimental_spectral_local_inputs="composition")
    assert both.head.experimental.static_uma_width > 0
    assert both.head.experimental.networks["spectral_local"][0].in_features == 2 * adapter.n_elements


# ----------------------------------------------------------------------------------- gates
def test_magnetic_site_gate_zeroes_the_magnetic_term_off_the_open_shell_sites() -> None:
    """L = 0 on every site outside Ti-Cu, Ce-Yb and Pa-Cm.  These sites pass no gradient, and all gradients are
    finite."""

    _, plain = models(**on("magnetic", "magnetic_scale", "magnetic_tstar", "pressure_shift"))
    randomize(plain)
    set_bias(plain, "magnetic", 2.0)
    set_bias(plain, "magnetic_tstar", math.log(400.0))
    gated = variant(plain, experimental_magnetic_site_gate="open_shell")
    inputs = inputs_with([26, 8, 40, 64, 29, 72, 22])  # Fe, O, Zr, Gd; Cu, Hf, Ti
    site = torch.tensor([True, False, False, True, True, False, True])
    a, b = encode(plain, inputs), encode(gated, inputs)
    expected = a.experimental.clone()
    expected[~site, gated.head.experimental.columns["magnetic"]] = MAGNETIC_SITE_OFF_RAW
    assert torch.equal(b.experimental, expected)
    free, held = decode(plain, inputs).magnetic_entropy_kB, decode(gated, inputs).magnetic_entropy_kB
    assert bool((free > 0.1).all()) and torch.equal(held, torch.where(site, free, 0.0))
    rows = experimental_thermal_terms(torch.tensor([10.0, 900.0]), torch.zeros(2), magnetic_entropy_kB=torch.zeros(2),
                                      magnetic_tstar_K=torch.tensor([50.0, 1500.0]))
    assert not any(bool(row.any()) for row in rows)
    assert_other_modes_equal(gated, plain, inputs)
    out_free, out_held = evaluate(plain, coefficients=a), evaluate(gated, coefficients=b)
    assert bool((getattr(out_held, ENTROPY) < getattr(out_free, ENTROPY)).all())
    network = gated.head.experimental.networks["magnetic"]
    for chosen in (~site, site):
        gated.zero_grad(set_to_none=True)
        gated.head.experimental_terms(encode(gated, inputs)).magnetic_entropy_kB[chosen].sum().backward()
        assert any(bool(parameter.grad.any()) for parameter in network.parameters()) == bool(chosen[0])
    gated.zero_grad(set_to_none=True)
    t, p, graphs = QUERIES
    out = gated.evaluate(encode(gated, inputs), t, p, graphs, torch.full_like(graphs, QUERY_MODE_EXPERIMENTAL))
    getattr(out, ENTROPY).sum().backward()
    grads = [p.grad for p in gated.head.experimental.parameters() if p.grad is not None]
    assert grads and all(bool(torch.isfinite(grad).all()) for grad in grads)


# ----------------------------------------------------------------------------------- saved adapters
def test_bundles_and_adapter_overlays(tmp_path) -> None:
    base, adapted = models(**ALL_TERMS, experimental_element_references=True)
    randomize(adapted)
    adapter = adapted.head.experimental
    with torch.no_grad():
        adapter.element_reference_eV.normal_()
        adapter.element_reference_mask[8] = True
    adapter_dir = save_adapter(tmp_path, adapted)
    # a bundle written before the experimental fields existed
    path = tmp_path / "base" / "config.json"
    payload = json.loads(path.read_text())
    payload["model"] = {k: v for k, v in payload["model"].items() if not k.startswith("experimental_")}
    path.write_text(json.dumps(payload))
    restored, _ = load_model_bundle(tmp_path / "base", backend="torch")
    assert restored.config == base.config and restored.head.experimental is None
    assert_equal(restored.state_dict().values(), base.state_dict().values())
    assert sorted(p.name for p in adapter_dir.iterdir()) == ["experimental_adapter.json",
                                                             "experimental_adapter.safetensors"]
    full_dir = save_model_bundle(tmp_path / "full", adapted)
    for folder in (adapter_dir, full_dir):
        loaded, _ = load_model_bundle(folder, backend="torch")
        assert loaded.config == adapted.config
        assert_equal(loaded.state_dict().values(), adapted.state_dict().values())
        assert_equal(evaluate(loaded), evaluate(adapted))


def test_columns_follow_the_enabled_terms(tmp_path) -> None:
    """The output columns are those of the enabled terms in the order of EXPERIMENTAL_TERMS, so a saved adapter keeps
    its layout when terms join the list."""

    offsets, spectral = on("metal_offset", "teacher_composition", "teacher_scale"), on("spectral_local")
    layouts = {}
    for name, terms in (("offsets", offsets), ("spectral", spectral), ("both", offsets | spectral)):
        base, adapted = uma_models(**UMA_STATIC, **terms, experimental_element_references=True)
        expected, start = {}, 0
        for term in EXPERIMENTAL_TERMS:
            if getattr(adapted.config, f"experimental_{term}"):
                expected[term] = slice(start, start := start + EXPERIMENTAL_TERM_COLUMNS[term])
        layouts[name] = adapted.head.experimental.columns
        assert layouts[name] == expected
    assert layouts["spectral"] == {"static_offset": slice(0, 1), "pressure_shift": slice(1, 2),
                                   "composition_offset": slice(2, 3), "spectral_local": slice(3, 4)}
    assert layouts["offsets"].items() <= layouts["both"].items()
    assert_other_modes_equal(adapted, base)
    adapter = adapted.head.experimental
    with torch.no_grad():
        adapter.metal_offset_eV.normal_(0.0, 0.1)
        adapter.teacher_scale[OXIDE] = 0.4
    loaded, _ = load_model_bundle(save_adapter(tmp_path, adapted))
    assert loaded.head.experimental.columns == layouts["both"]
    assert_equal(evaluate(loaded), evaluate(adapted))
