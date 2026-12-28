"""The per-element Sommerfeld term of the experimental adapter (experimental_element_electronic), G = -gamma_Z T^2 / 2
on the atoms of all-metal structures: its rules and its table (--element-gamma-table)."""

from __future__ import annotations

import pandas as pd
import pytest
import torch
from adapter_utils import (
    BULK_MODULUS,
    ENTROPY,
    EXPANSION,
    GIBBS,
    HEAT_CAPACITY,
    METAL_AND_OXIDE,
    QUERIES,
    VOLUME,
    assert_consistent,
    assert_equal,
    assert_same_tensors,
    crystal_graph,
    decode,
    encode,
    evaluate,
    fit_args,
    inputs_with,
    models,
    on,
    randomize,
    save_adapter,
    saved_config,
    set_bias,
    tensors,
    train,
    variant,
    write_inputs,
)
from ase.build import bulk

from tips.checkpoint import load_model_bundle
from tips.fit.adapter import posthoc
from tips.fit.adapter.element_gamma import (
    ELEMENT_GAMMA_FLOOR_MJ,
    element_gamma_mJ,
    element_gamma_raw,
    load_gamma_table,
)
from tips.fit.adapter.start import experimental_model
from tips.model import (
    EXPERIMENTAL_ELECTRONIC_SCALE,
    EXPERIMENTAL_ELECTRONIC_START,
    QUERY_MODE_QUANTUM_PHYSICAL,
    ThermoModel,
)

MJ = 96_485.332_123_310_02 * 1.0e3  # mJ/(K^2 mol-atom) per eV/K^2 per atom
START = EXPERIMENTAL_ELECTRONIC_SCALE * EXPERIMENTAL_ELECTRONIC_START  # gamma of a zero raw constant (eV/K^2)
C, O, AL, FE, NI, CU, LA, GD, U = 6, 8, 13, 26, 28, 29, 57, 64, 92
NI3AL_AND_OXIDE = inputs_with([NI, NI, NI, AL, NI, O, CU])
ON_NI3AL = torch.tensor([True, True, True, False, False, False, False])


def _set_gamma(model: ThermoModel, values_mJ: dict[int, float]) -> None:
    with torch.no_grad():
        for z, value in values_mJ.items():
            model.head.experimental.element_gamma_raw[z] = float(element_gamma_raw(value))


# ----------------------------------------------------------------------------------- the term
def test_term_applies_in_all_metal_structures() -> None:
    """Weight 1 on the atoms of ELEMENT_ELECTRONIC_ELEMENTS of a structure without nonmetals, else 0."""

    _, model = models(**on("element_electronic"))
    cases = {
        (NI,): [1], (NI, O): [0, 0], (NI, NI, NI, AL): [1, 1, 1, 0], (CU,): [0], (GD,): [1], (U, C): [0, 0],
        (FE, 24): [1, 1], (LA, NI, NI): [0, 1, 1], (70,): [1], (71,): [0], (89, 96): [1, 1],
    }
    numbers = torch.tensor([z for elements in cases for z in elements])
    batch = torch.tensor([k for k, elements in enumerate(cases) for _ in elements])
    columns = model.head.experimental.element_electronic_columns(numbers, batch, len(cases))
    assert columns[:, 1].tolist() == [weight for weights in cases.values() for weight in weights]


def test_term_adds_the_sommerfeld_form_and_keeps_the_volume() -> None:
    base, adapted = models(**on("element_electronic"))
    _set_gamma(adapted, {NI: 7.0, GD: 4.5})
    gamma = torch.where(ON_NI3AL, 7.0 / MJ, 0.0)
    terms = decode(adapted, NI3AL_AND_OXIDE)
    torch.testing.assert_close(terms.element_electronic_eV_per_K2, gamma, rtol=1e-5, atol=0.0)
    torch.testing.assert_close(terms.electronic_eV_per_K2, gamma, rtol=1e-5, atol=0.0)
    out = evaluate(adapted, coefficients=encode(adapted, NI3AL_AND_OXIDE))
    reference = evaluate(base, QUERY_MODE_QUANTUM_PHYSICAL, encode(base, NI3AL_AND_OXIDE))
    t, _, graphs = QUERIES
    mean = torch.stack((gamma[:4].mean(), gamma[4:].mean()))[graphs]
    for name, expected, atol in ((GIBBS, -0.5 * mean * t * t, 2e-6), (ENTROPY, mean * t, 1e-9),
                                 (HEAT_CAPACITY, mean * t, 1e-9)):
        torch.testing.assert_close(getattr(out, name) - getattr(reference, name), expected, rtol=1e-4, atol=atol)
    for name in (VOLUME, BULK_MODULUS, EXPANSION):
        torch.testing.assert_close(getattr(out, name), getattr(reference, name), rtol=2e-6, atol=0.0)


def test_term_is_thermodynamically_consistent() -> None:
    _, adapted = models(**on("element_electronic", "pressure_shift"))
    randomize(adapted, 0.3)
    _set_gamma(adapted, {NI: 9.0})
    assert_consistent(adapted, encode(adapted, inputs_with([NI, NI, NI, AL, NI, AL, NI])))


def test_term_replaces_the_electronic_term_on_its_atoms() -> None:

    _, alone = models(**on("electronic"))
    set_bias(alone, "electronic", 3.0)
    adapted = variant(alone, strict=False, experimental_element_electronic=True)
    _set_gamma(adapted, {NI: 6.0})
    terms, free = decode(adapted, NI3AL_AND_OXIDE), decode(alone, NI3AL_AND_OXIDE)
    torch.testing.assert_close(terms.electronic_eV_per_K2[ON_NI3AL], torch.full((3,), 6.0 / MJ), rtol=1e-5, atol=0.0)
    assert torch.equal(terms.electronic_eV_per_K2[~ON_NI3AL], free.electronic_eV_per_K2[~ON_NI3AL])


def test_local_rules_read_each_atoms_neighborhood() -> None:
    """With experimental_local_rules only the Ni atoms next to an O atom lose the term, and without them every atom of
    the cell does."""

    cell = bulk("Ni", "fcc", a=3.52, cubic=True).repeat((2, 2, 2))
    cell.numbers[0] = O
    pure = bulk("Ni", "fcc", a=3.52, cubic=True)
    _, model = models(**on("element_electronic"))
    weights = []
    for local in (False, True):
        with torch.no_grad():
            raw = variant(model, experimental_local_rules=local).encode(**crystal_graph([cell, pure])).experimental
        weights.append(raw[:, model.head.experimental.columns["element_electronic"].start + 1].split([32, 4]))
    (by_structure, pure_by_structure), (by_atom, pure_by_atom) = weights
    assert not bool(by_structure.any()) and bool((pure_by_structure == 1.0).all()) and bool((pure_by_atom == 1.0).all())
    distance = torch.as_tensor(cell.get_distances(0, range(32), mic=True))
    near = (distance > 0.0) & (distance < 2.6)
    assert int(near.sum()) == 12 and float(by_atom[0]) == 0.0
    assert bool((by_atom[near] < 0.5).all()) and bool((by_atom[distance > 2.6] == 1.0).all())


def test_saved_adapters_round_trip_and_take_the_term_at_its_start(tmp_path) -> None:
    _, plain = models(**on("pressure_shift"))
    randomize(plain)
    adapted = variant(plain, strict=False, experimental_element_electronic=True)
    _set_gamma(adapted, {NI: 7.0, GD: 5.0})
    inputs = inputs_with([NI, NI, NI, AL, GD, GD, O])
    loaded, _ = load_model_bundle(save_adapter(tmp_path, adapted))
    assert loaded.config == adapted.config
    assert_equal(evaluate(loaded, coefficients=encode(loaded, inputs)),
                 evaluate(adapted, coefficients=encode(adapted, inputs)))
    base, _ = load_model_bundle(tmp_path / "base")
    folder = save_adapter(tmp_path, plain, "plain")
    model = experimental_model(base, fit_args(f"--init-adapter {folder} --add-terms element_electronic")).eval()
    terms = decode(model, inputs)
    assert torch.equal(terms.pressure_GPa, decode(plain, inputs).pressure_GPa)
    torch.testing.assert_close(terms.electronic_eV_per_K2, torch.where(ON_NI3AL, START, 0.0), rtol=1e-5, atol=0.0)


# ----------------------------------------------------------------------------------- the table
def test_gamma_values_convert_to_raw_constants() -> None:
    values = torch.tensor([0.0, 1.4, 7.0, 25.0], dtype=torch.float64)
    _, model = models(**on("element_electronic"))
    elements = [24, 25, 26, 27]
    with torch.no_grad():
        model.head.experimental.element_gamma_raw[elements] = element_gamma_raw(values).float()
    back = element_gamma_mJ(model.head.experimental)[elements]
    torch.testing.assert_close(back[1:], values[1:], rtol=1e-5, atol=0.0)
    assert float(back[0]) == pytest.approx(ELEMENT_GAMMA_FLOOR_MJ, rel=1e-4)


@pytest.fixture
def gamma_table(tmp_path):
    path = tmp_path / "gamma.csv"
    pd.DataFrame({"element": ["Ni", "26", "Pd", "Gd"], "gamma_mJ": [7.0, 5.0, 9.4, 4.5]}).to_csv(path, index=False)
    return path


def test_gamma_tables(tmp_path, gamma_table) -> None:
    assert load_gamma_table(gamma_table).Z.tolist() == [NI, FE, GD]  # without Pd, whose DOS term is reliable
    path = tmp_path / "element_gamma.parquet"  # the column name of the data pack
    pd.DataFrame({"element": ["Fe"], "gamma_mJ_per_K2_mol": [5.25]}).to_parquet(path)
    assert load_gamma_table(path).gamma_mJ.tolist() == [5.25]


def test_post_hoc_fit_sets_the_table(tmp_path, gamma_table) -> None:
    """tips.fit.adapter.posthoc adds the term with the constants of a table (--steps 0) and keeps the rest of the saved
    adapter, with its record of the identified element references."""

    write_inputs(tmp_path, METAL_AND_OXIDE)
    first = train(tmp_path, "first", "--terms pressure_shift,metal_offset --element-references --loss-terms cp,s,v,form "
                                     f"--formation {tmp_path}/formation.parquet")
    run = tmp_path / "later"
    posthoc.main([str(first), str(run), *"--folds final --steps 0 --eval-steps 0 --add-terms element_electronic "
                  f"--element-gamma-table {gamma_table} --device cpu".split()])
    before, after = tensors(first / "adapter_final"), tensors(run / "adapter_final")
    assert_same_tensors(after, before)
    assert set(after) - set(before) == {"element_gamma_raw"}
    source, record = (saved_config(folder / "adapter_final")["metadata"] for folder in (first, run))
    assert source["element_support"]["with_nonmetal"]
    for name in ("element_support", "unidentified_metal_offsets"):
        assert record[name] == source[name]
    gamma = record["element_gamma"]["gamma_mJ"]
    assert [gamma[name] for name in ("Ni", "Fe", "Gd", "Co")] == pytest.approx([7.0, 5.0, 4.5, 0.0], abs=1e-3)
