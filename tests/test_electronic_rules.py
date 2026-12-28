"""Where the electronic DOS term and the per-element Sommerfeld term apply: the rules "dos" and "mp_atom" of the DOS term
and the scope "atom_masked" of the per-element term, whose teacher is spin-polarized DFT."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from adapter_utils import base_config, models, randomize
from ase import Atoms
from ase.build import bulk
from test_element_electronic import _set_gamma
from test_local_rules import TERMS, _inputs
from test_model import REFERENCE_VOLUMES, _graph_inputs

from tips.model import (
    ELEMENT_ELECTRONIC_J_PER_MOL_EV,
    ModelConfig,
    ThermoModel,
    capped_electronic_terms,
)

H, B, C, O, S, AL, SI, TI, V, CR, MN = 1, 5, 6, 8, 16, 13, 14, 22, 23, 24, 25
FE, CO, NI, CU, GE, PD, SN, CE, ND, GD, IR, TH, U = 26, 27, 28, 29, 32, 46, 50, 58, 60, 64, 77, 90, 92
DOS = {"experimental_electronic_dos": True, "experimental_electronic_scale": True}
ATOM = {"experimental_electronic_dos_rule": "mp_atom"}
ATOM_MASKED = {"experimental_element_electronic": True, "experimental_element_electronic_scope": "atom_masked"}


def _adapted(local: bool = False, **fields) -> ThermoModel:
    torch.manual_seed(4)
    base = ThermoModel(models()[0].config).eval()
    fields = {**base.config.to_dict(), **TERMS, **DOS, "experimental_local_rules": local, **fields}
    model = ThermoModel(ModelConfig(**fields))
    model.load_state_dict(base.state_dict(), strict=False)
    return model.eval()


def _batch(compositions) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Atomic numbers and structure indices of structures given as tuples of elements."""

    numbers = torch.tensor([z for elements in compositions for z in elements])
    batch = torch.tensor([index for index, elements in enumerate(compositions) for _ in elements])
    return numbers, batch, len(compositions)


def _flat(rows) -> list[float]:
    return [float(value) for row in rows for value in row]


@torch.no_grad()
def _structure_columns(model: ThermoModel, compositions) -> tuple[list[float], list[float]]:
    """DOS mask and per-element weight of each atom by the composition of its structure."""

    adapter, batch = model.head.experimental, _batch(compositions)
    mask = adapter.electronic_scale_columns(*batch)[:, 1]
    return mask.tolist(), adapter.element_electronic_columns(*batch)[:, 1].tolist()


def _rule_columns(model: ThermoModel, raw: torch.Tensor) -> tuple[list[float], list[float]]:
    """The same two columns from the adapter's raw outputs."""

    columns = model.head.experimental.columns
    return tuple(raw[:, columns[term].start + 1].tolist() for term in ("electronic_scale", "element_electronic"))


@torch.no_grad()
def _raw(model: ThermoModel, cells: list[Atoms]) -> torch.Tensor:
    """The raw adapter outputs."""

    return model.encode(**_inputs(cells)).experimental


def _mnpd3() -> Atoms:
    sites = [(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)]
    return Atoms("MnPd3", scaled_positions=sites, cell=[3.9] * 3, pbc=True)


def _vanadium_hydride(*sites) -> Atoms:
    """bcc V16 with H atoms at ``sites`` (in units of the lattice constant)."""

    atoms = bulk("V", "bcc", a=3.03, cubic=True).repeat(2)
    for site in sites:
        atoms.append(Atoms("H", positions=[np.asarray(site) * 3.03])[0])
    return atoms


# composition -> does the DOS term apply with the rule "dos"
STRUCTURE_CASES = {
    (FE,): False,
    (CO, AL): False,
    (MN, SN): False,
    (ND,): False,
    (U, C): False,
    (FE, O): False,
    (FE, C): False,
    (NI, S, O): False,
    (CU, O): True,
    (CU,): True,
    (AL, O): True,
    (TI, S): True,
}


def test_structure_rule_masks_where_the_teacher_is_unreliable() -> None:
    _, model = models(**DOS)
    mask = model.head.experimental.electronic_dos_mask(*_batch(STRUCTURE_CASES))
    assert mask.tolist() == [applies for elements, applies in STRUCTURE_CASES.items() for _ in elements]


@pytest.mark.parametrize("local", [False, True])
def test_shell_and_structure_rules_agree_on_elements(local: bool) -> None:
    cells = [bulk("Fe", "bcc", a=2.87), bulk("Mn", "bcc", a=2.89), bulk("Cu", "fcc", a=3.61), bulk("Nd", "fcc", a=5.0)]
    model = _adapted(local)
    column = model.head.experimental.columns["electronic_scale"].start + 1
    assert _raw(model, cells)[:, column].tolist() == [0, 0, 1, 0]


# composition -> DOS mask and per-element weight of each atom with "mp_atom" and "atom_masked"
ATOM_CASES = {
    (MN, SN): ([0, 1], [1, 0]),
    (MN, PD, PD, PD): ([0, 1, 1, 1], [1, 0, 0, 0]),
    (CE, AL): ([0, 1], [1, 0]),
    (U, C): ([0, 1], [1, 0]),
    (CE, NI, GE): ([0, 1, 1], [1, 0, 0]),
    (FE, O): ([0, 1], [0, 0]),  # an ion: neither term
    (CU, O): ([0, 1], [0, 0]),
    (NI, S, O, O, O, O): ([0, 1, 1, 1, 1, 1], [0] * 6),
    (FE, FE, FE, C): ([1, 1, 1, 1], [0] * 4),
    (MN, B): ([1, 1], [0, 0]),  # a compound without an ionic partner
    (FE,): ([1], [0]),
    (MN,): ([0], [1]),
    (CE,): ([0], [1]),
    (GD, GD): ([0, 0], [1, 1]),
    (ND,): ([1], [0]),
    (AL, AL, O, O, O): ([1] * 5, [0] * 5),
    (V, H): ([0, 1], [0, 0]),
}


def test_atom_rule_masks_only_the_problem_atoms() -> None:
    mask, weight = _structure_columns(_adapted(**ATOM, **ATOM_MASKED), ATOM_CASES)
    assert mask == _flat(masks for masks, _ in ATOM_CASES.values())
    assert weight == _flat(weights for _, weights in ATOM_CASES.values())


def test_atom_rule_with_shells_keeps_the_neighbors_and_dilute_hosts() -> None:
    dilute = _vanadium_hydride((0.5, 0.25, 0.0))  # a single ionic partner in the shells of its V neighbors
    elements = [bulk("Fe", "bcc", a=2.87), bulk("Mn", "bcc", a=2.89), bulk("Cu", "fcc", a=3.61)]
    elements.append(bulk("Ce", "fcc", a=5.16))
    cells = [_mnpd3(), bulk("NiO", "rocksalt", a=4.17), dilute]
    model = _adapted(True, **ATOM, **ATOM_MASKED)
    mask, weight = _rule_columns(model, _raw(model, [*cells, *elements]))
    kept = len(dilute)
    assert mask == [0, 1, 1, 1, 0, 1, *[1] * kept, 1, 0, 1, 0]
    assert weight == [1, 0, 0, 0, 0, 0, *[0] * kept, 0, 1, 0, 1]


def test_ionic_environment_starts_beyond_one_partner() -> None:
    cell = _vanadium_hydride((0.5, 0.25, 0.0), (0.5, 0.75, 0.0))
    model = _adapted(True, **ATOM, **ATOM_MASKED)
    mask = np.array(_rule_columns(model, _raw(model, [cell]))[0])
    assert mask[cell.numbers == H].min() == 1.0 and mask[cell.numbers == V].min() == 0.0


def test_an_atom_never_has_both_electronic_terms() -> None:
    model = _adapted(True, **ATOM, **ATOM_MASKED)
    _set_gamma(model, {MN: 3.0, CE: 3.5, NI: 4.9})
    randomize(model, 0.3)
    with torch.no_grad():
        cells = [_mnpd3(), bulk("NiO", "rocksalt", a=4.17), bulk("Ce", "fcc", a=5.16)]
        terms = model.head.experimental_terms(model.encode(**_inputs(cells)))
    #                                                          Mn Pd Pd Pd Ni O  Ce
    assert (terms.dos_gamma0_eV_per_K2 > 0).tolist() == [False, True, True, True, False, True, False]
    assert (terms.element_electronic_eV_per_K2 > 0).tolist() == [True, False, False, False, False, False, True]


def test_capped_electronic_terms_saturate_and_are_consistent() -> None:
    gamma = torch.tensor([3.0e-8, 3.0e-8, 1.0e-7, 2.0e-8], dtype=torch.float64)
    cap = torch.tensor([4.0e-5, 4.0e-5, 4.0e-5, 0.0], dtype=torch.float64)
    t = torch.tensor([10.0, 1500.0, 1500.0, 1500.0], dtype=torch.float64)
    g, s, c = capped_electronic_terms(t, gamma, cap)
    torch.testing.assert_close(s[0], gamma[0] * t[0], rtol=1e-4, atol=0.0)
    torch.testing.assert_close(g[0], -0.5 * gamma[0] * t[0] ** 2, rtol=1e-4, atol=0.0)
    torch.testing.assert_close(s[1:3], cap[1:3] * torch.tanh(gamma[1:3] * t[1:3] / cap[1:3]))
    assert 0.99 * float(cap[2]) < float(s[2]) < float(cap[2])
    assert [float(value[3]) for value in (g, s, c)] == [0.0, 0.0, 0.0]
    h = 1.0e-3
    above, below = (capped_electronic_terms(t + step, gamma, cap) for step in (h, -h))
    torch.testing.assert_close(-(above[0] - below[0]) / (2 * h), s, rtol=1e-6, atol=1e-14)
    torch.testing.assert_close(t * (above[1] - below[1]) / (2 * h), c, rtol=1e-5, atol=1e-14)


@torch.no_grad()
def test_cap_option_moves_the_element_term_to_the_saturating_form() -> None:
    embeddings, _, *graph = _graph_inputs()
    numbers = torch.tensor([SI, O, SI, C, CE, AL, 30])
    terms = {}
    for cap in (0.0, 4.0):
        _, model = models(**DOS, **ATOM, **ATOM_MASKED, experimental_element_electronic_cap_J=cap)
        _set_gamma(model, {CE: 3.5})
        encoded = model.encode(embeddings, numbers, *graph, reference_volume_A3=REFERENCE_VOLUMES)
        terms[cap] = model.head.experimental_terms(encoded)
    plain, capped = terms[0.0], terms[4.0]
    ce = numbers == CE
    assert plain.capped_electronic_eV_per_K2 is None
    torch.testing.assert_close(plain.electronic_eV_per_K2[ce], plain.element_electronic_eV_per_K2[ce])
    assert not bool(capped.electronic_eV_per_K2[ce].any())
    assert torch.equal(capped.electronic_eV_per_K2[~ce], plain.electronic_eV_per_K2[~ce])
    torch.testing.assert_close(capped.capped_electronic_eV_per_K2, plain.element_electronic_eV_per_K2)
    expected = torch.where(ce, 4.0 / ELEMENT_ELECTRONIC_J_PER_MOL_EV, 0.0)
    torch.testing.assert_close(capped.capped_electronic_cap_eV_per_K, expected, check_dtype=False)


def test_atom_masked_scope_needs_its_rule() -> None:
    base_config(**DOS, **ATOM, **ATOM_MASKED)
    for fields in ({**DOS, **ATOM_MASKED}, ATOM_MASKED):
        with pytest.raises(ValueError, match="experimental_element_electronic_scope"):
            base_config(**fields)
