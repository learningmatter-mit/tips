"""The fit of the experimental adapter (tips.fit.adapter): the starting adapter, targets and losses, element references,
penalties, parameter groups and the step guard.  Whole fits of one term are with the tests of that term."""

from __future__ import annotations

import itertools
import json
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from adapter_utils import (
    UMA_STATIC,
    assert_equal,
    decode,
    encode,
    evaluate,
    events,
    fit_args,
    inputs_with,
    models,
    on,
    save_adapter,
    set_bias,
    set_constants,
    tensors,
    train,
    uma_models,
    write_inputs,
)
from test_model import REFERENCE_VOLUMES, _graph_inputs

from tips.checkpoint import load_model_bundle
from tips.fit.adapter.frozen_inputs import FrozenInputs
from tips.fit.adapter.objective import Objective
from tips.fit.adapter.parameters import nonfinite_step, parameter_groups, set_learning_rates
from tips.fit.adapter.penalties import (
    pair_mean_square,
    pressure_pair_groups,
    pressure_pair_strength,
)
from tips.fit.adapter.references import (
    element_support,
    initialize_references,
    reference_classes,
    support_metadata,
    unidentified_metals,
)
from tips.fit.adapter.start import experimental_model
from tips.fit.adapter.targets import load_targets
from tips.model import STATIC_SCALE_CLASSES
from tips.thermo import ThermoOutput

IRON_OXIDE = inputs_with([26, 8, 26, 6, 26, 13, 13])
OUTPUTS = {"static_offset": "structure_offset_eV", "composition_offset": "composition_offset_eV",
           "hubbard_offset": "hubbard_offset_eV", "pressure_shift": "pressure_GPa",
           "electronic": "electronic_eV_per_K2"}


@pytest.mark.parametrize("options", ["--init-fold-adapters saved/adapter", "--loss-terms cp,pe", "--terms unknown",
                                     "--spectral-cache-l2 1"])
def test_fit_exits_on_incomplete_options(options: str) -> None:
    with pytest.raises(SystemExit):
        fit_args(f"--element-references {options}")


# ----------------------------------------------------------------------------------- the starting adapter
@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    """(base model, adapted model, folder of its saved adapter)."""

    base, adapted = uma_models(**UMA_STATIC, **on("hubbard_offset", "electronic"), experimental_element_references=True)
    set_constants(adapted.head.experimental.hubbard_offset_eV, {26: -2.0})
    set_constants(adapted.head.experimental.element_reference_eV, {8: -4.5})
    return base, adapted, save_adapter(tmp_path_factory.mktemp("saved"), adapted)


def _start(saved, options: str):
    base, _, folder = saved
    return experimental_model(base, fit_args(f"--init-adapter {folder} --element-references {options}")).eval()


@pytest.mark.parametrize(("options", "fields"), [
    ("--drop-terms static_offset", {"static_features": "head"}),
    ("--add-terms electronic_dos,electronic_scale --drop-terms electronic", {}),
    ("--add-terms metal_offset --drop-terms composition_offset", {}),
    ("--add-terms spectral_local --spectral-inputs composition", {"spectral_local_inputs": "composition"}),
])
def test_adding_and_dropping_terms_keeps_the_other_outputs(saved, options: str, fields: dict) -> None:
    """Kept terms of a saved adapter give the same outputs, and an added term starts at zero."""

    _, adapted, _ = saved
    model = _start(saved, options)
    args = fit_args(options)
    terms = set(model.config.experimental_terms)
    assert terms == (set(adapted.config.experimental_terms) | set(args.add_terms)) - set(args.drop_terms)
    assert {name: getattr(model.config, f"experimental_{name}") for name in fields} == fields
    out, reference = decode(model, IRON_OXIDE), decode(adapted, IRON_OXIDE)
    for term, name in OUTPUTS.items():
        if term in terms:
            torch.testing.assert_close(getattr(out, name), getattr(reference, name), rtol=1e-6, atol=0.0)
    if terms >= {"static_offset", "composition_offset"}:
        torch.testing.assert_close(out.static_offset_eV, reference.static_offset_eV, rtol=1e-6, atol=0.0)
    assert torch.equal(out.zero_pressure, reference.zero_pressure)
    assert torch.equal(model.head.experimental.element_reference_eV, adapted.head.experimental.element_reference_eV)


def test_a_term_can_be_dropped_again(saved, tmp_path) -> None:
    base, adapted, _ = saved
    model = _start(saved, "--add-terms spectral_local")
    set_bias(model, "spectral_local", 1.5)
    folder = save_adapter(tmp_path, model)
    loaded, _ = load_model_bundle(folder)
    assert_equal(evaluate(loaded), evaluate(model))
    dropped = _start((base, adapted, folder), "--drop-terms spectral_local")
    assert dropped.config == adapted.config
    assert_equal(evaluate(dropped), evaluate(adapted))


@pytest.mark.parametrize(("options", "fields"), [
    ("", {}),
    ("--electronic-pressure-exponent 1.5", {"electronic_pressure_exponent": 1.5}),
])
def test_options_set_the_fields_of_a_saved_adapter(saved, options: str, fields: dict) -> None:
    _, adapted, _ = saved
    model = _start(saved, options)
    changed = {name: value for name, value in model.config.to_dict().items()
               if value != adapted.config.to_dict()[name]}
    assert changed == {f"experimental_{name}": value for name, value in fields.items()}
    assert_equal(model.state_dict().values(), adapted.state_dict().values())


def test_teacher_composition_is_a_frozen_copy_with_class_factors(saved) -> None:
    """--teacher-composition: another adapter's composition MLP times a factor per composition class, 0 at the start."""

    _, donor, folder = saved
    model = _start(saved, f"--add-terms teacher_composition,teacher_scale --teacher-composition {folder}")
    adapter = model.head.experimental
    teacher = adapter.networks["teacher_composition"]
    assert_equal(teacher.state_dict().values(), donor.head.experimental.networks["composition"].state_dict().values())
    reference = decode(donor)
    assert torch.equal(decode(model).static_offset_eV, reference.static_offset_eV)
    set_constants(adapter.teacher_scale, {STATIC_SCALE_CLASSES.index("oxide"): -0.5})
    torch.testing.assert_close(decode(model).static_offset_eV - reference.static_offset_eV,
                               -0.5 * reference.composition_offset_eV)
    groups = parameter_groups(adapter, fit_args("--element-references"), frozen={"static"})
    assert "tscale" in [group["role"] for group in groups]
    trained = {id(p) for group in groups for p in group["params"]}
    assert not trained & {id(p) for p in teacher.parameters()}


def test_frozen_inputs_give_the_encoded_features(saved) -> None:
    base, adapted, _ = saved
    embeddings, numbers, edges, vectors, _ = _graph_inputs()
    features = {
        "polymorph_id": ["a", "b"], "embeddings": embeddings, "atomic_numbers": numbers, "edge_index": edges,
        "edge_vectors_A": vectors, "node_ptr": torch.tensor([0, 4, 7]), "edge_ptr": torch.tensor([0, 6, 10]),
        "static_energy_eV": torch.tensor([-4.0, -3.0], dtype=torch.float64), "reference_volume_A3": REFERENCE_VOLUMES,
    }
    scalar, coefficients, z = FrozenInputs(base, features, torch.device("cpu"), adapted.config).subset(["a", "b"])
    with torch.no_grad():
        raw = adapted.head.experimental_raw(scalar, coefficients, z)
    torch.testing.assert_close(raw, encode(adapted).experimental)
    plain = FrozenInputs(base, features, torch.device("cpu"))
    assert plain.subset(["a"])[0].shape[1] == adapted.head.experimental.input_width


# ----------------------------------------------------------------------------------- targets and losses
def test_poly_mean_weights_groups() -> None:
    values, weights = torch.tensor([1.0, 3.0, 10.0, 4.0]), torch.tensor([0.5, 0.5, 1.0, 1.0])
    group = torch.tensor([0, 0, 1, 2])
    torch.testing.assert_close(Objective.poly_mean(values, weights, group, 3), torch.tensor(16.0 / 3.0))
    weighted = Objective.poly_mean(values, weights, group, 3, torch.tensor([1.0, 0.5, 0.0]))
    torch.testing.assert_close(weighted, torch.tensor((2.0 * 1.0 + 10.0 * 0.5) / 1.5))


def test_polymorph_and_pair_weight_columns(tmp_path) -> None:
    """--poly-weight-column weights the polymorphs in the calorimetric terms.  --pair-weight-column 0 takes a pair row
    out of the loss and keeps its queries."""

    pids = ["A_sg1", "A_sg2", "B_sg1"]
    pd.DataFrame({"polymorph_id": pids, "n_elements": 1, "chemical_system": ["A", "A", "B"]}).to_parquet(
        tmp_path / "polymorphs.parquet")
    pd.DataFrame({"polymorph_id": ["A_sg1", "A_sg1", "A_sg2", "B_sg1"], "T": [298.15, 500.0, 298.15, 298.15],
                  "Cp_atom": [20.0, 24.0, 21.0, 22.0], "S_atom": [30.0, 40.0, 31.0, 32.0],
                  "H_atom": [0.0, 4.0, 0.1, 0.2], "H_inc_atom": [0.0, 4.0, 0.0, 0.0], "H_ref_T": 298.15,
                  "weight": [0.5, 0.5, 1.0, 1.0], "source": "s", "dataset_id": ["d1", "d1", "d2", "d3"],
                  "formation_row": True, "factor": [1.0, 1.0, 0.25, 0.0]}).to_parquet(tmp_path / "calorimetric.parquet")
    pd.DataFrame({"polymorph_id": ["A_sg1"], "T": [298.15], "P_GPa": [0.0001], "V_A3_atom": [10.0]}).to_parquet(
        tmp_path / "volume.parquet")
    pd.DataFrame({"source": "s", "composition": "A", "chemical_system": "A", "polymorph_a": "A_sg1",
                  "polymorph_b": "A_sg2", "kind": "competing_polymorphs", "T_transition": math.nan,
                  "T": [298.15, 500.0], "P_GPa": 0.0001, "dG_atom": [0.1, 0.2], "row_factor": [1.0, 0.0]}).to_parquet(
        tmp_path / "pairs.parquet")
    joule = 1.0 / 96485.33212331002  # 1 J/mol in eV

    def losses(options: str) -> tuple[dict, pd.DataFrame]:
        tables = load_targets(fit_args(f"--targets {tmp_path} {options}"), set(pids))
        objective = Objective(tables, pids, ("cp", "s298", "pair"), torch.device("cpu"), dict.fromkeys(pids, 0.0))
        full = lambda value: torch.full((len(objective.q),), value)
        out = ThermoOutput(gibbs_residual_eV_per_atom=full(0.0), entropy_eV_per_atom_K=full(35.0 * joule),
                           volume_A3_per_atom=full(10.0), heat_capacity_cp_eV_per_atom_K=full(23.0 * joule),
                           bulk_modulus_GPa=full(1.0), thermal_expansion_1_per_K=full(0.0))
        return {name: float(value) for name, value in objective.raw(out, None, torch.zeros(len(pids))).items()}, objective.q

    meV = 1.0e6 * joule  # 1 kJ/mol
    plain, queries = losses("")
    weighted, weighted_queries = losses("--poly-weight-column factor --pair-weight-column row_factor")
    # |C_P error| per polymorph 2, 2, 1; |S298 error| 5, 4, 3; |dG error| 0.1 and 0.2 kJ/mol
    assert plain == pytest.approx({"cp": 5.0 / 3.0, "s298": 4.0, "pair": 0.15 * meV}, rel=1e-5)
    assert weighted == pytest.approx({"cp": 2.5 / 1.25, "s298": 6.0 / 1.25, "pair": 0.1 * meV}, rel=1e-5)
    assert weighted_queries.equals(queries)


# ----------------------------------------------------------------------------------- element references
HG, BR, O, FE, LI = 80, 35, 8, 26, 3


def _composition(structures: dict[str, list[int]]) -> pd.DataFrame:
    """The atom fractions of structures given as lists of atomic numbers."""

    elements = sorted({z for numbers in structures.values() for z in numbers})
    return pd.DataFrame([[numbers.count(z) / len(numbers) for z in elements] for numbers in structures.values()],
                        index=list(structures), columns=elements)


def _formation_part(comp: pd.DataFrame, enthalpies) -> list:
    """An objective with a formation row of target 0 per structure, and outputs with its starting enthalpy (eV/atom)."""

    zero = torch.zeros(len(comp), dtype=torch.float64)
    rows = torch.arange(len(comp))
    objective = SimpleNamespace(terms={"form"}, pids=list(comp.index), T=zero, static=torch.as_tensor(enthalpies),
                                form={"q": rows, "h": zero, "w": zero + 1.0, "graph": rows})
    return [(objective, SimpleNamespace(gibbs_residual_eV_per_atom=zero, entropy_eV_per_atom_K=zero))]


UNIDENTIFIED = _composition({
    "HgBr2": [HG, BR, BR], "HgO": [HG, O], "FeO": [FE, O], "FeLi": [FE, LI], "LiBr": [LI, BR],
    "Fe2O3": [FE, FE, O, O, O], "Li2O": [LI, LI, O], "FeBr2": [FE, BR, BR], "LiFe3": [LI, FE, FE, FE], "Li": [LI],
    "Fe": [FE]})


def test_unidentified_metals_and_reference_support() -> None:
    rows = [*UNIDENTIFIED.index, "HgO"]
    classes = reference_classes(UNIDENTIFIED, rows, tied={LI, 95})
    assert classes[HG] == {"with_nonmetal": 2, "all_metal": 0, "tied": False}
    assert classes[FE] == {"with_nonmetal": 3, "all_metal": 3, "tied": False}
    assert classes[95] == {"with_nonmetal": 0, "all_metal": 0, "tied": True}  # tied without rows
    assert unidentified_metals(classes) == [HG]
    assert unidentified_metals(reference_classes(UNIDENTIFIED, rows, tied={HG, LI})) == []
    support = element_support(classes)
    assert support["all_metal"] == [LI, FE, 95] and support["with_nonmetal"] == [LI, O, FE, BR, HG]
    _, model = models(**on("metal_offset"))
    model.element_support, model.zeroed_metal_offsets = support, [HG]
    assert support_metadata(model, fit_args("--terms metal_offset")) == {
        "element_support": support, "unidentified_metal_offsets": {"zeroed": [HG]}}


@pytest.mark.parametrize("drop", [False, True])
def test_reference_fit_splits_or_keeps_an_unidentified_metal(drop: bool) -> None:
    """Hg occurs only beside nonmetals.  The ridge splits its true reference of -1 eV over the reference and the metal
    offset, or the reference takes all of it when the offset is held at zero."""

    truth = {HG: -1.0, BR: -2.0, O: -3.0, FE: -4.0, LI: -5.0}
    enthalpies = UNIDENTIFIED.to_numpy() @ np.array([truth[z] for z in UNIDENTIFIED.columns])
    _, model = models(**on("metal_offset"), experimental_element_references=True)
    initialize_references(model, _formation_part(UNIDENTIFIED, enthalpies), UNIDENTIFIED, 1e-8, metal=True,
                          drop_metals=[HG] if drop else [])
    adapter = model.head.experimental
    fitted = [constants[z].item() for z in (HG, FE) for constants in (adapter.element_reference_eV,
                                                                      adapter.metal_offset_eV)]
    assert fitted == pytest.approx([-1.0, 0.0, -4.0, 0.0] if drop else [-0.5, 0.5, -4.0, 0.0], abs=1e-3)


@pytest.mark.parametrize(("fields", "options"), [
    ({}, {}),
    ({}, {"fixed": {12: -1.5}}),
    (on("hubbard_offset"), {"hubbard": True}),
    (on("metal_offset"), {"metal": True}),
    (on("hubbard_offset", "metal_offset"), {"hubbard": True, "metal": True}),
], ids=["references", "fixed", "hubbard", "metal", "all"])
def test_reference_fit_recovers_known_references_and_offsets(fields: dict, options: dict) -> None:
    """The offsets' least-squares columns follow the rules of the adapter."""

    structures = [[26], [26, 8], [26, 26, 8, 8, 8], [26, 5], [26, 28, 13], [28], [28, 8], [28, 28, 17], [28, 7],
                  [28, 5, 5], [13], [13, 13, 8, 8, 8], [13, 7], [13, 5, 5], [12], [12, 8], [12, 12, 12, 7, 7],
                  [12, 17, 17], [5], [7], [8], [17], [5, 7], [5, 5, 8, 8, 8], [5, 17, 17, 17], [7, 8, 8], [8, 17, 17]]
    comp = _composition({str(k): numbers for k, numbers in enumerate(structures)})
    truth = {5: -2.0, 7: -3.0, 8: -2.5, 12: -1.5, 13: -3.5, 17: -1.0, 26: -4.0, 28: -5.0}
    constants = {"hubbard_offset": {26: -0.4, 28: 0.3}, "metal_offset": {12: 0.2, 13: -0.1, 26: 0.15, 28: -0.25}}
    _, model = models(**fields, experimental_element_references=True)
    adapter = model.head.experimental
    parameters = {name: getattr(adapter, f"{name}_eV") for name in constants if name in adapter.columns}
    for name, parameter in parameters.items():
        set_constants(parameter, constants[name])
    offsets = np.zeros(len(structures))
    if parameters:
        numbers = torch.tensor([z for structure in structures for z in structure])
        batch = torch.tensor([k for k, structure in enumerate(structures) for _ in structure])
        with torch.no_grad():
            raw = adapter(torch.zeros(len(batch), adapter.feature_width), torch.zeros(len(batch), 16), batch, numbers)
        offsets = np.array([float(raw[batch == k].sum(1).mean()) for k in range(len(structures))])
        assert np.any(offsets)
        for parameter in parameters.values():
            torch.nn.init.zeros_(parameter)
    enthalpies = comp.to_numpy() @ np.array([truth[z] for z in comp.columns]) - offsets
    count = initialize_references(model, _formation_part(comp, enthalpies), comp, 1e-10, **options)
    assert count == len(truth) and int(adapter.element_reference_mask.sum()) == count
    assert {z: adapter.element_reference_eV[z].item() for z in truth} == pytest.approx(truth, abs=1e-3)
    for name, parameter in parameters.items():
        assert {z: parameter[z].item() for z in constants[name]} == pytest.approx(constants[name], abs=1e-3), name


# ----------------------------------------------------------------------------------- penalties
def test_pressure_pair_penalty() -> None:
    """--pressure-pair-rel: the mean (p_i - p_j)^2 over pairs of polymorphs, relative to the cell-volume term."""

    values = torch.tensor([1.0, -2.0, 0.5, 3.0, 4.0], dtype=torch.float64)
    member = torch.tensor([0, 0, 1, 1, 1])
    pairs = [(values[i] - values[j]) ** 2 for i, j in itertools.combinations(range(5), 2) if member[i] == member[j]]
    torch.testing.assert_close(pair_mean_square(values, member, 2), torch.stack(pairs).mean())
    # a: Fe2O3, b: Fe4O6, c: b under another id (the same static energy), d: FeO, e: Ti, f: Ti2
    numbers = [[26] * 2 + [8] * 3, [26] * 4 + [8] * 6, [26] * 4 + [8] * 6, [26, 8], [22], [22, 22]]
    inputs = SimpleNamespace(atomic_numbers=torch.tensor([z for cell in numbers for z in cell]),
                             index={pid: i for i, pid in enumerate("abcdef")},
                             node_ptr=torch.tensor(np.cumsum([0, *map(len, numbers)])),
                             static_per_atom=np.array([-7.0, -7.1, -7.1, -6.5, -7.8, -7.75]))
    assert sorted(pressure_pair_groups(inputs, "abcdef")) == [["a", "b"], ["e", "f"]]
    assert pressure_pair_groups(inputs, "ad") == []
    weights = {"vcell": 2.0, "cp": 1.0}
    assert pressure_pair_strength(0.5, weights, 4.0, 0.25) == pytest.approx(0.5 * 2.0 / 4.0 / 0.25)
    assert pressure_pair_strength(0.5, weights, 4.0, 0.0, 2.0) == pytest.approx(0.5 * 2.0 / 4.0 / 2.0)


# ----------------------------------------------------------------------------------- parameter groups and steps
STATIC_ROLES = {"composition", "hubbard", "references", "metal"}


@pytest.mark.parametrize(("options", "stopped"), [("", set()), ("--energy-steps 3", STATIC_ROLES)])
def test_static_energy_groups_stop_early(options: str, stopped: set) -> None:
    _, model = models(**on("static_offset", "composition_offset", "hubbard_offset", "metal_offset", "pressure_shift"),
                      experimental_element_references=True)
    adapter = model.head.experimental
    args = fit_args(f"--element-references --warmup 2 {options}")
    groups = parameter_groups(adapter, args, frozen={"static"})
    assert {group["role"] for group in groups} == {"networks"} | STATIC_ROLES
    start = {group["role"]: group["lr"] for group in groups}
    for step, factor in ((1, 0.5), (3, 1.0), (4, 1.0)):
        set_learning_rates(groups, step, args)
        for group in groups:
            rate = 0.0 if step > 3 and group["role"] in stopped else factor * start[group["role"]]
            assert group["lr"] == pytest.approx(rate), (step, group["role"])
    names = {id(parameter): name for name, parameter in adapter.named_parameters()}
    trained = {group["role"]: {names[id(p)] for p in group["params"]} for group in groups}
    assert trained["composition"] == {name for name in names.values() if name.startswith("networks.composition.")}
    assert not any("networks.static." in name for group in trained.values() for name in group)


def test_nonfinite_step_names_terms_and_gradients() -> None:
    model = torch.nn.Linear(3, 2)
    model.weight.grad, model.bias.grad = torch.zeros(2, 3), torch.tensor([0.0, float("inf")])
    assert nonfinite_step({"cp": 1.0, "s": math.nan}, 2.0, model) == (["s"], ["bias"])
    model.bias.grad = torch.zeros(2)
    assert nonfinite_step({"cp": 1.0}, math.inf, model) == (["loss"], [])
    assert nonfinite_step({"cp": 1.0}, 1.0, model) == ([], [])


def test_step_guard_skips_a_nonfinite_step_and_stops_after_consecutive_ones(tmp_path, monkeypatch) -> None:
    write_inputs(tmp_path)
    original, calls, poisoned = Objective.raw, itertools.count(1), {4}

    def raw(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        return {**out, "cp": out["cp"] * math.nan} if next(calls) in poisoned else out

    monkeypatch.setattr(Objective, "raw", raw)
    # one call sets the scales, then there is one per step
    run = train(tmp_path, "skipped", "--terms static_offset,pressure_shift", steps=6)
    (skip,) = events(run, "skip")
    assert skip["step"] == 3 and skip["fold"] == "final" and "cp" in skip["terms"]
    assert json.loads((run / "metrics.json").read_text())["skipped_steps"] == 1
    assert all(bool(torch.isfinite(value).all()) for value in tensors(run / "adapter_final").values())
    calls = itertools.count(1)
    poisoned = set(range(2, 100))
    with pytest.raises(RuntimeError, match="3 consecutive steps"):
        train(tmp_path, "stopped", "--terms static_offset,pressure_shift --max-consecutive-skips 3", steps=6)
    assert [record["consecutive"] for record in events(tmp_path / "stopped", "skip")] == [1, 2, 3]
