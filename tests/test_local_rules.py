"""Adapter rules on the first coordination shell of each atom (ModelConfig.experimental_local_rules)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from adapter_utils import (
    assert_same_tensors,
    base_config,
    crystal_graph,
    on,
    randomize,
    tensors,
    train,
    write_inputs,
)
from ase import Atoms
from ase.build import bulk

from tips.checkpoint import load_model_bundle
from tips.model import (
    EXPERIMENTAL_LOCAL_POOLING_TAPER_A,
    EXPERIMENTAL_LOCAL_SHELL,
    EXPERIMENTAL_LOCAL_SHELL_HALF_WIDTH,
    EXPERIMENTAL_PRESSURE_SCALE_GPA,
    EXPERIMENTAL_TERM_GROUPS,
    QUERY_MODE_EXPERIMENTAL,
    QUERY_MODE_QUANTUM_PHYSICAL,
    STATIC_SCALE_CLASSES,
    ThermoModel,
    _saturated_atom_pressure,
    local_pooling,
    local_shell,
    neighborhood_composition,
)

NI, AU, FE, MG = 28, 79, 26, 12
# every rule of the adapter that depends on composition
TERMS = {
    "experimental_static_offset": True, "experimental_composition_offset": True, "experimental_hubbard_offset": True,
    "experimental_metal_offset": True, "experimental_teacher_composition": True, "experimental_teacher_scale": True,
    "experimental_teacher_scope": "not_all_metal", "experimental_anharmonic_scale": True,
    "experimental_electronic_dos": True, "experimental_electronic_scale": True, "experimental_pressure_shift": True,
    "experimental_element_references": True,
}
CUTOFF = 3.0  # A, first neighbors only, so a distant substitution is outside the trunk's reach


def _models(local: bool, **overrides) -> ThermoModel:
    """A small model with TERMS and random parameters in all of them."""

    torch.manual_seed(4)
    base = ThermoModel(base_config(num_layers=1)).eval()
    with torch.no_grad():
        for parameter in base.head.instability_gate_head[-1].parameters():
            parameter.normal_(0.0, 0.5)
    config = replace(base.config, **TERMS, experimental_local_rules=local, **overrides)
    model = ThermoModel(config).eval()
    model.load_state_dict(base.state_dict(), strict=False)
    adapter = model.head.experimental
    torch.manual_seed(5)
    randomize(model, 0.3)
    with torch.no_grad():
        adapter.metal_offset_eV.normal_(0.0, 0.2)
        adapter.hubbard_offset_eV.normal_(0.0, 0.2)
        adapter.teacher_scale.normal_(0.0, 0.5)
        adapter.anharmonic_scale_log.normal_(0.0, 0.4)
        adapter.electronic_scale_log.normal_(0.0, 0.4)
    return model


def _inputs(structures: list[Atoms], cutoff: float = CUTOFF) -> dict[str, torch.Tensor]:
    """Keywords of ThermoModel.encode, with embeddings that depend on the element only."""

    return crystal_graph(structures, cutoff)


def _gibbs(model: ThermoModel, structures: list[Atoms], mode: int = QUERY_MODE_EXPERIMENTAL,
           temperature: float = 1000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """G residual of each structure and share of each atom at ``temperature`` and P = 0."""

    inputs = _inputs(structures)
    with torch.no_grad():
        coefficients = model.encode(**inputs)
        count = len(structures)
        T = torch.full((count,), temperature)
        P = torch.zeros(count)
        modes = torch.full((count,), mode, dtype=torch.long)
        graphs = torch.arange(count)
        output = model.evaluate(coefficients, T, P, graphs, modes)
        parts = model.atomwise_contributions(coefficients, T, P, graphs, modes)
    shares = torch.zeros(inputs["atomic_numbers"].shape[0])
    shares[parts.atom_index] = parts.gibbs_residual_eV.float()
    return output.gibbs_residual_eV_per_atom, shares


def _iron_with_carbon() -> Atoms:
    """bcc Fe16 with a C atom at an octahedral site."""

    atoms = bulk("Fe", "bcc", a=2.87, cubic=True).repeat((2, 2, 2))
    atoms.append("C")
    atoms.positions[-1] = [1.435, 1.435, 0.0]
    return atoms


def _fcc(symbol: str, repeat: int, minority: str | None = None) -> Atoms:
    atoms = bulk(symbol, "fcc", a={"Ni": 3.52, "Au": 4.08}[symbol], cubic=True).repeat((repeat,) * 3)
    if minority is not None:
        atoms.numbers[0] = {"Au": AU, "Ni": NI}[minority]
    return atoms


def test_shell_weights_and_composition() -> None:
    inputs = _inputs([_fcc("Ni", 1)], cutoff=4.0)  # with the second shell in the graph
    shell = local_shell(inputs["atomic_numbers"], inputs["edge_index"], inputs["edge_vectors"])
    assert torch.equal(shell.weight, torch.ones_like(shell.weight))
    assert torch.equal(torch.bincount(shell.receiver), torch.full((4,), 12))
    radius = 1.24  # covalent radius of Ni
    cut, half = EXPERIMENTAL_LOCAL_SHELL, EXPERIMENTAL_LOCAL_SHELL_HALF_WIDTH
    for factor, expected in ((cut - half - 1e-3, 1.0), (cut, 0.5), (cut + half + 1e-3, 0.0)):
        vector = torch.tensor([[factor * 2 * radius, 0.0, 0.0]])
        pair = local_shell(torch.tensor([NI, NI]), torch.tensor([[0], [1]]), vector)
        weight = float(pair.weight.sum()) if pair.weight.numel() else 0.0
        assert weight == pytest.approx(expected, abs=1e-5)
    inputs = _inputs([_fcc("Ni", 1, minority="Au")])  # L1_2 Ni3Au
    shell = local_shell(inputs["atomic_numbers"], inputs["edge_index"], inputs["edge_vectors"])
    composition = neighborhood_composition(shell, inputs["atomic_numbers"], 101)
    assert composition[:, [NI, AU]].tolist() == [[12.0, 1.0], *[[9.0, 4.0]] * 3]


def test_logit_is_pooled_over_the_cutoff_sphere() -> None:
    vectors = torch.tensor([[4.0, 0.0, 0.0], [5.5, 0.0, 0.0], [6.0, 0.0, 0.0]])
    pooled = local_pooling(torch.tensor([[0, 0, 0], [1, 2, 3]]), vectors, 6.0)
    taper = EXPERIMENTAL_LOCAL_POOLING_TAPER_A
    expected = 0.5 * (1.0 + np.cos(np.pi * (5.5 - (6.0 - taper)) / taper))
    np.testing.assert_allclose(pooled.weight.numpy(), [1.0, expected], rtol=1e-6)
    with torch.no_grad():
        coefficients = _models(local=True).encode(**_inputs([_fcc("Ni", 2)], cutoff=6.0))
    # a pure crystal has the structure's logit
    logit = coefficients.instability_logit.expand(32)
    torch.testing.assert_close(coefficients.local_instability_logit, logit, rtol=1e-5, atol=1e-5)


def test_saturated_pressure_shift_is_bounded_per_atom() -> None:
    pure, dilute = _fcc("Ni", 3), _fcc("Ni", 3, minority="Au")
    distances = dilute.get_distances(0, range(len(dilute)), mic=True)
    results = {}
    for local in (False, True):
        model = _models(local=local)
        layer, columns = model.head.experimental.output_layer("pressure_shift")
        with torch.no_grad():
            layer.weight[columns].zero_()
            layer.bias[columns] = -30.0  # a request of -60 GPa
        with torch.no_grad():
            per = {}
            for name, cell in (("pure", pure), ("dilute", dilute)):
                coefficients = model.encode(**_inputs([cell]))
                level = model.head._experimental_base(coefficients)
                per[name] = (model.head.experimental_pressure(coefficients, atom=True) if local else
                             model.head.experimental_pressure(coefficients).expand(len(cell)), level)
        results[local] = per
    structure, local = results[False], results[True]
    far = torch.as_tensor(distances > 5.5)  # beyond the reach of the Au atom
    torch.testing.assert_close(local["pure"][0], structure["pure"][0], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(local["dilute"][0][far], local["pure"][0][far], rtol=1e-6, atol=1e-6)
    # above -B0 / B' of each atom
    softness = _models(local=True).head._softness(_models(local=True).encode(**_inputs([dilute])))
    assert bool((local["dilute"][0] > -softness).all())
    g_structure, _ = _gibbs(_models(local=False), [pure])
    g_local, _ = _gibbs(_models(local=True), [pure])
    torch.testing.assert_close(g_local, g_structure, rtol=1e-5, atol=1e-5)


def test_pressure_bound_and_request() -> None:
    """Each atom's bound is the smallest softness in its shell, and request "atom" saturates its own request there."""

    pure, dilute = _fcc("Ni", 4), _fcc("Ni", 4, minority="Au")
    distances = dilute.get_distances(0, range(len(dilute)), mic=True)
    pure_inputs, dilute_inputs = _inputs([pure], cutoff=4.0), _inputs([dilute], cutoff=4.0)

    def shifted(model):
        adapter = model.head.experimental
        layer, columns = adapter.output_layer("pressure_shift")
        first = adapter.networks[EXPERIMENTAL_TERM_GROUPS["pressure_shift"]][0]
        with torch.no_grad():
            layer.bias[columns] -= 8.0  # near the negative bound, different for each atom
            first.weight[:, first.weight.shape[1] // 2:] = 0.0  # without the structure means of the inputs
        return model

    shell = local_shell(dilute_inputs["atomic_numbers"], dilute_inputs["edge_index"], dilute_inputs["edge_vectors"])
    variants = {}
    for request in ("structure", "atom"):
        model = shifted(_models(local=True, experimental_local_request=request))
        with torch.no_grad():
            a, b = model.encode(**pure_inputs), model.encode(**dilute_inputs)
            variants[request] = (model, b, model.head.experimental_pressure(a, atom=True),
                                 model.head.experimental_pressure(b, atom=True))
    model, b, pa_mean, pb_mean = variants["structure"]
    softness = model.head._softness(b)
    blended = shell.weight * softness.index_select(0, shell.sender) + (1.0 - shell.weight) * softness.index_select(
        0, shell.receiver)
    expected = softness.clone().scatter_reduce(0, shell.receiver, blended, reduce="amin", include_self=True)
    torch.testing.assert_close(b.local_softness, expected)
    model, b, pa, pb = variants["atom"]
    raw = model.head._experimental_columns(b)
    column = model.head.experimental.columns["pressure_shift"]
    level = model.head._experimental_base(b)
    offset = level.pressure_shift
    own = EXPERIMENTAL_PRESSURE_SCALE_GPA * raw[:, column][:, 0]
    torch.testing.assert_close(pb, _saturated_atom_pressure(
        own, b.local_softness, None if offset is None else offset.index_select(0, level.atom_to_graph)))
    # beyond the trunk and the logit's sphere (4 A each) the atom request is that of the pure host
    far = torch.as_tensor(distances > 8.5)
    assert far.any()
    torch.testing.assert_close(pb[far], pa[far], rtol=1e-6, atol=1e-6)
    assert not torch.allclose(pb_mean[far], pa_mean[far], rtol=1e-6, atol=1e-6)
    # identical atoms, up to the rounding of a mean over 256 of them
    torch.testing.assert_close(pa, pa_mean, rtol=1e-5, atol=1e-4)


def test_a_substitution_changes_the_rules_of_its_shell_only() -> None:
    pure, dilute = _fcc("Ni", 3), _fcc("Ni", 3, minority="Au")
    distances = dilute.get_distances(0, range(len(dilute)), mic=True)
    rule_terms = ("anharmonic_scale", "electronic_scale", "metal_offset", "hubbard_offset", "teacher_scale")
    for local in (True, False):
        model = _models(local=local)
        adapter = model.head.experimental
        columns = [c for term in rule_terms for c in range(adapter.columns[term].start, adapter.columns[term].stop)]
        with torch.no_grad():
            a = model.encode(**_inputs([pure]))
            b = model.encode(**_inputs([dilute]))
        far = torch.as_tensor(distances > 2.6)  # the first shell is at 2.49 A
        if local:
            assert torch.equal(a.experimental[far][:, columns], b.experimental[far][:, columns])
            assert torch.equal(a.local_composition[far], b.local_composition[far])
            beyond = torch.as_tensor(distances > 5.5)  # the trunk's reach and the logit's sphere
            torch.testing.assert_close(a.local_instability_logit[beyond], b.local_instability_logit[beyond])
            near = torch.as_tensor((distances > 0.1) & (distances < 2.6))
            assert not torch.equal(a.experimental[near][:, columns], b.experimental[near][:, columns])
        else:
            assert not torch.equal(a.experimental[far][:, columns], b.experimental[far][:, columns])


def test_a_dilute_atom_has_a_finite_energy() -> None:
    """The adapter's part of G(Ni_{N-1} Au) - G(Ni_N) becomes constant in N with the local rules."""

    def slope(model: ThermoModel) -> float:
        cells = [cell for n in (2, 3, 4) for cell in (_fcc("Ni", n), _fcc("Ni", n, minority="Au"))]
        counts = torch.tensor([len(cell) for cell in cells], dtype=torch.float64)
        g_exp, _ = _gibbs(model, cells)
        g_low, _ = _gibbs(model, cells, mode=QUERY_MODE_QUANTUM_PHYSICAL)
        own = (g_exp.double() - g_low.double()) * counts
        d1 = own[1::2] - own[0::2]
        n = counts[0::2]
        return float((d1[2] - d1[1]) / (n[2] - n[1]))

    structure = abs(slope(_models(local=False)))
    assert structure > 1e-4
    for options in ({}, {"local_request": "atom"}, {"local_request": "atom", "local_means": True}):
        model = _models(local=True, **{f"experimental_{name}": value for name, value in options.items()})
        assert abs(slope(model)) < 2e-2 * structure, options


def test_local_rules_equal_the_structure_rules_when_every_shell_has_all_elements() -> None:
    structure, local = _models(local=False), _models(local=True)
    adapter = local.head.experimental
    columns = [c for term in ("anharmonic_scale", "electronic_scale", "metal_offset", "hubbard_offset", "teacher_scale")
               for c in range(adapter.columns[term].start, adapter.columns[term].stop)]
    for cells in ([bulk("NiO", "rocksalt", a=4.17, cubic=True)], [_fcc("Ni", 1, minority="Au")], [_fcc("Ni", 1)]):
        with torch.no_grad():
            a = structure.encode(**_inputs(cells)).experimental[:, columns]
            b = local.encode(**_inputs(cells)).experimental[:, columns]
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)
    weights = adapter.local_class_weights(torch.tensor([NI, NI]), torch.zeros(2, 101).index_put_(
        (torch.tensor([0, 0, 1, 1]), torch.tensor([NI, AU, NI, NI])), torch.tensor([9.0, 4.0, 13.0, 0.0])))
    assert weights[0, STATIC_SCALE_CLASSES.index("intermetallic")] == 1.0
    assert weights[1, STATIC_SCALE_CLASSES.index("element")] == 1.0


def test_predictor_with_local_rules_and_means() -> None:
    from test_api import TOY_SPEC, FakeUMA, toy_members

    from tips.api import ThermoPredictor

    base = toy_members(1)[0]
    fields = on("metal_offset", "pressure_shift", "composition_offset", "element_references", "local_rules",
                "local_means")
    gates = {"experimental_offset_gates": "sphere", "experimental_hubbard_fraction": 0.05,
             "experimental_hubbard_nonmetal_start": 0.07, "experimental_hubbard_nonmetal_end": 0.11,
             "experimental_local_means_weights": "balanced"}
    model = ThermoModel(replace(base.config, **fields, **gates, experimental_local_request="atom")).eval()
    model.load_state_dict(base.state_dict(), strict=False)
    adapter = model.head.experimental
    torch.manual_seed(7)
    randomize(model, 0.3)
    with torch.no_grad():
        for z, value in {8: -2.0, 6: -1.5, 12: -1.0, 26: -0.9}.items():
            adapter.element_reference_eV[z] = value
            adapter.element_reference_mask[z] = True
        adapter.metal_offset_eV[12], adapter.metal_offset_eV[26] = 0.3, -0.4
    predictor = ThermoPredictor(model, FakeUMA(), device="cpu", metadata={}, feature_spec=TOY_SPEC)
    structures = [bulk("Fe", "bcc", a=2.87), bulk("MgO", "rocksalt", a=4.21), _iron_with_carbon()]
    states = {"level": "experimental", "temperature_K": [300.0, 1000.0], "pressure_GPa": [0.0]}
    together = predictor.predict(structures, **states)
    assert np.isfinite(together.gibbs_free_energy_eV_per_atom).all()
    assert np.asarray(together.validity.outside_compound_range).reshape(3, -1)[:, 0].tolist() == [False, False, True]
    # independent of the other structures in the request
    for index, structure in enumerate(structures):
        alone = np.asarray(predictor.predict([structure], **states).gibbs_free_energy_eV_per_atom)[0]
        np.testing.assert_allclose(
            np.asarray(together.gibbs_free_energy_eV_per_atom)[index], alone, rtol=1e-5, atol=1e-6
        )


def test_adapter_fit_can_switch_to_local_rules(tmp_path: Path) -> None:
    """--init-fold-adapters with --local-rules and --steps 0 keeps every tensor."""

    write_inputs(tmp_path)
    plain = train(tmp_path, "plain", "--terms pressure_shift,metal_offset") / "adapter_final"
    local = train(tmp_path, "local", f"--init-fold-adapters {tmp_path}/plain/adapter_{{fold}} --local-rules "
                                     "--local-request atom", steps=0) / "adapter_final"
    config = load_model_bundle(local)[0].config
    assert config.experimental_local_rules and config.experimental_local_request == "atom"
    assert tensors(local).keys() == tensors(plain).keys()
    assert_same_tensors(tensors(local), tensors(plain))
