"""The validity flags of the API, dimensionality and melting temperatures."""

import pickle
import warnings
from dataclasses import replace

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk, graphene
from ase.data import chemical_symbols, covalent_radii
from sklearn.ensemble import HistGradientBoostingRegressor
from test_api import TOY_SPEC, FakeFoundation, FakeUMA, crystals, periodic_atom, toy_members
from test_experimental import _randomize
from test_levels import PRESSURE, _push, _shift

from tips import api, dimensionality
from tips.api import VALIDITY_STATE_FIELDS, EnsemblePredictor, ThermoPredictor
from tips.dimensionality import structure_dimensionality
from tips.melting import (
    ABOVE_MELTING_FACTOR,
    DEFAULT_MELTING_MODEL,
    LABEL_SOURCE,
    MODEL_SOURCE,
    ElementTable,
    MeltingTemperatureModel,
    composition_features,
    composition_of_numbers,
    melting_pressure_ratio,
    melting_temperature_for_formulas,
    parse_formula,
    reduced_formula,
)
from tips.model import ModelConfig, ThermoModel
from tips.thermo import atomwise_relaxation_root

# Cached training structures (UMA-relaxed): symbols, cell (A), fractional coordinates.
_STRUCTURES = {
    "MoS2": (
        "MoMoSSSS",
        [[3.1812, 0.0, 0.0], [1.5906, 2.755, -0.0], [-0.0, 0.0, 15.4199]],
        [
            [0.33333, 0.33333, 0.75], [0.66667, 0.66667, 0.25], [0.33333, 0.33333, 0.14879],
            [0.66667, 0.66667, 0.85121], [0.33333, 0.33333, 0.35121], [0.66667, 0.66667, 0.64879],
        ],
    ),
    "CdI2": (
        "CdII",
        [[4.3295, -0.0, 0.0], [-2.1647, 3.7494, -0.0], [-0.0, -0.0, 8.2741]],
        [[0.0, 0.0, 0.0], [0.33333, 0.66667, 0.2082], [0.66667, 0.33333, 0.7918]],
    ),
    "white P": (
        "PPPPPPPPPPPPPPPPPPPPPPPP",
        [[12.1802, -0.315, -0.9127], [-5.0025, 17.9073, -1.6999], [-5.7201, -3.6254, 19.402]],
        [
            [0.11157, 0.13414, 0.35543], [0.88843, 0.86586, 0.64457], [0.12931, 0.03878, 0.40332],
            [0.87069, 0.96122, 0.59668], [0.23233, 0.07177, 0.33661], [0.76767, 0.92823, 0.66339],
            [0.02546, 0.01082, 0.28433], [0.97454, 0.98918, 0.71567], [0.50409, 0.35462, 0.09363],
            [0.49591, 0.64538, 0.90637], [0.39411, 0.23048, 0.0758], [0.60589, 0.76952, 0.9242],
            [0.52758, 0.30823, 0.18717], [0.47242, 0.69177, 0.81283], [0.35158, 0.32548, 0.13064],
            [0.64842, 0.67452, 0.86936], [0.22579, 0.67613, 0.42768], [0.77421, 0.32387, 0.57232],
            [0.11156, 0.59095, 0.3171], [0.88844, 0.40905, 0.6829], [0.20761, 0.552, 0.40837],
            [0.79239, 0.448, 0.59163], [0.31873, 0.62901, 0.36492], [0.68127, 0.37099, 0.63508],
        ],
    ),
    "CO2": (
        "CCCCOOOOOOOO",
        [[6.1523, 0.0, 0.0], [-0.0, 6.1523, 0.0], [0.0, 0.0, 6.1523]],
        [
            [0.0, 0.0, 0.0], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.11034, 0.11034, 0.11034],
            [0.38966, 0.88966, 0.61034], [0.61034, 0.38966, 0.88966], [0.88966, 0.61034, 0.38966],
            [0.88966, 0.88966, 0.88966], [0.61034, 0.11034, 0.38966], [0.38966, 0.61034, 0.11034],
            [0.11034, 0.38966, 0.61034],
        ],
    ),
    "SnSe Pnma": (
        "SnSnSnSnSeSeSeSe",
        [[4.5479, 0.0, 0.0], [0.0, 4.1928, 0.0], [0.0, -0.0, 11.8766]],
        [
            [0.61029, 0.25, 0.3776], [0.11029, 0.75, 0.1224], [0.38971, 0.75, 0.6224], [0.88971, 0.25, 0.8776],
            [0.47746, 0.75, 0.8545], [0.02254, 0.75, 0.3545], [0.97746, 0.25, 0.6455], [0.52254, 0.25, 0.1455],
        ],
    ),
    "As": (
        "AsAs",
        [[4.1948, -0.0883, -0.0591], [2.5201, 3.3546, -0.0591], [2.5201, 1.2258, 3.1231]],
        [[0.22604, 0.22604, 0.22604], [0.77396, 0.77396, 0.77396]],
    ),
    "gibbsite": (
        "AlAlAlAlAlAlAlAlHHHHHHHHHHHHHHHHHHHHHHHHOOOOOOOOOOOOOOOOOOOOOOOO",
        [[5.1158, 0.0, 0.0], [0.0, 8.7995, -0.0131], [0.0, 8.4393, 9.7054]],
        [
            [0.47136, 0.33784, 0.49742], [0.97136, 0.66216, 0.00258], [0.52864, 0.66216, 0.50258],
            [0.02864, 0.33784, 0.99742], [0.964, 0.16934, 0.49758], [0.464, 0.83066, 0.00242],
            [0.036, 0.83066, 0.50242], [0.536, 0.16934, 0.99758], [0.34332, 0.01615, 0.29519],
            [0.84332, 0.98385, 0.20481], [0.65668, 0.98385, 0.70481], [0.15668, 0.01615, 0.79519],
            [0.77085, 0.50159, 0.29171], [0.27085, 0.49841, 0.20828], [0.22915, 0.49841, 0.70828],
            [0.72915, 0.50159, 0.79171], [0.31553, 0.93572, 0.61331], [0.81553, 0.06428, 0.88669],
            [0.39031, 0.70838, 0.29403], [0.89031, 0.29162, 0.20597], [0.60969, 0.29162, 0.70597],
            [0.10969, 0.70838, 0.79403], [0.95321, 0.68166, 0.39788], [0.45321, 0.31834, 0.10212],
            [0.04679, 0.31834, 0.60212], [0.54679, 0.68166, 0.89788], [0.35835, 0.20939, 0.37511],
            [0.85835, 0.79061, 0.12489], [0.64165, 0.79061, 0.62489], [0.14165, 0.20939, 0.87511],
            [0.68447, 0.06428, 0.38669], [0.18447, 0.93572, 0.11331], [0.7249, 0.40537, 0.89345],
            [0.2249, 0.59463, 0.60655], [0.2751, 0.59463, 0.10655], [0.7751, 0.40537, 0.39345],
            [0.14126, 0.92934, 0.89643], [0.64126, 0.07066, 0.60357], [0.85874, 0.07066, 0.10357],
            [0.35874, 0.92934, 0.39643], [0.13135, 0.91022, 0.60737], [0.63135, 0.08978, 0.89263],
            [0.36866, 0.60979, 0.39494], [0.86866, 0.39021, 0.10506], [0.63134, 0.39021, 0.60506],
            [0.13134, 0.60979, 0.89494], [0.85117, 0.77683, 0.39704], [0.35117, 0.22317, 0.10296],
            [0.14883, 0.22317, 0.60296], [0.64883, 0.77683, 0.89704], [0.2755, 0.2971, 0.38686],
            [0.7755, 0.7029, 0.11314], [0.7245, 0.7029, 0.61314], [0.2245, 0.2971, 0.88686],
            [0.86865, 0.08978, 0.39263], [0.36865, 0.91022, 0.10737],
        ],
    ),
    "Cs2BrCl6F": (
        "CsCsBrClClClClClClF",
        [[7.4094, -0.0, -0.0], [3.7047, 6.4167, -0.0], [3.7047, 2.1389, 6.0497]],
        [
            [0.25, 0.25, 0.25], [0.75, 0.75, 0.75], [1.0, 1.0, 0.0], [0.23706, 0.76294, 0.76294],
            [0.23706, 0.76294, 0.23706], [0.76294, 0.23706, 0.76294], [0.76294, 0.76294, 0.23706],
            [0.23706, 0.23706, 0.76294], [0.76294, 0.23706, 0.23706], [0.5, 0.5, 0.5],
        ],
    ),
}


def _structure(name: str) -> Atoms:
    symbols, cell, fractional = _STRUCTURES[name]
    return Atoms(symbols, scaled_positions=fractional, cell=cell, pbc=True)


def _graphite():
    layer = graphene(a=2.46, size=(1, 1, 1), vacuum=None)
    cell = layer.get_cell()
    cell[2] = [0.0, 0.0, 6.7]
    layers = layer.copy()
    shifted = layer.copy()
    shifted.translate([1.23, 0.71, 3.35])
    layers.extend(shifted)
    layers.set_cell(cell)
    layers.pbc = True
    return layers


def test_dimensionality_of_simple_solids() -> None:
    graphite = structure_dimensionality(_graphite())
    assert graphite.low_dimensional and graphite.dimtype == "2D" and graphite.fraction_3d == 0.0
    for atoms in (bulk("C", "diamond", a=3.567), bulk("NaCl", "rocksalt", a=5.64), bulk("Cu", "fcc", a=3.61)):
        value = structure_dimensionality(atoms)
        assert not value.low_dimensional and value.dimtype == "3D", atoms.get_chemical_formula()
        assert value.fraction_3d == 1.0
    isolated = structure_dimensionality(Atoms("He", cell=[10.0, 10.0, 10.0], pbc=True))
    assert isolated.low_dimensional and isolated.dimtype == "0D"


@pytest.mark.parametrize(
    ("name", "low_dimensional", "dimtype"),
    [
        ("MoS2", True, "2D"),
        ("CdI2", True, "2D"),
        ("white P", True, "0D"),
        ("CO2", True, "0D"),
        ("SnSe Pnma", False, "3D"),
        ("As", False, "3D"),
        ("gibbsite", False, "3D"),
        ("Cs2BrCl6F", False, "03D"),
    ],
)
def test_dimensionality_of_training_structures(name: str, low_dimensional: bool, dimtype: str) -> None:
    value = structure_dimensionality(_structure(name))
    assert value.low_dimensional == low_dimensional and value.dimtype == dimtype


def test_hydrogen_bonds_join_the_layers_of_gibbsite(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without hydrogen bonds the Al(OH)3 layers stay apart."""

    monkeypatch.setattr(dimensionality, "HBOND_ACCEPTOR_MIN_CHI", 10.0)
    value = structure_dimensionality(_structure("gibbsite"))
    assert value.low_dimensional and value.dimtype == "2D"


def test_framework_holding_most_atoms_counts_as_3d(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 3D framework with 90 % of the atoms around isolated ions counts as 3D."""

    value = structure_dimensionality(_structure("Cs2BrCl6F"))
    assert value.fraction_3d == pytest.approx(0.9) and not value.low_dimensional
    monkeypatch.setattr(dimensionality, "MAJORITY_3D_FRACTION", 1.0)
    assert structure_dimensionality(_structure("Cs2BrCl6F")).low_dimensional


def _same(first: dimensionality.Dimensionality, second: dimensionality.Dimensionality) -> bool:
    """Exact equality of two results, NaN equal to NaN."""

    return (
        first.low_dimensional == second.low_dimensional
        and first.dimtype == second.dimtype
        and np.float64(first.fraction_3d).tobytes() == np.float64(second.fraction_3d).tobytes()
    )


def _rocksalt_hf(half_A: float) -> Atoms:
    """Rock-salt HF with H...F distance ``half_A``, whose only contacts are hydrogen bonds."""

    return Atoms(
        "H4F4",
        scaled_positions=[
            [0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5],
            [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5], [0.5, 0.5, 0.5],
        ],
        cell=np.eye(3) * 2.0 * half_A,
        pbc=True,
    )


def _deferring(monkeypatch: pytest.MonkeyPatch) -> list[Atoms]:
    """Record the structures that the compiled kernel leaves to the reference code."""

    calls: list[Atoms] = []
    reference = dimensionality.reference_structure_dimensionality

    def recorded(atoms: Atoms) -> dimensionality.Dimensionality:
        calls.append(atoms)
        return reference(atoms)

    monkeypatch.setattr(dimensionality, "reference_structure_dimensionality", recorded)
    return calls


def test_compiled_dimensionality_matches_the_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    """Same result for rattled, strained, shifted, permuted and repeated copies of every structure. Structures the kernel
    cannot take (no atoms, a singular cell) go to the reference code."""

    if not dimensionality.ACCELERATED:
        pytest.skip("numba is not installed: every structure takes the reference code")
    structures = [_structure(name) for name in _STRUCTURES]
    structures += [_graphite(), bulk("C", "diamond", a=3.567), bulk("NaCl", "rocksalt", a=5.64), bulk("Cu", "fcc", a=3.61)]
    structures += [_rocksalt_hf(1.6), Atoms("He", cell=[10.0, 10.0, 10.0], pbc=True)]
    rng = np.random.default_rng(0)
    variants = []
    for atoms in structures[:12]:
        rattled = atoms.copy()
        rattled.rattle(stdev=0.05, seed=int(rng.integers(1000)))
        strained = atoms.copy()
        strained.set_cell(atoms.cell.array @ (np.eye(3) + rng.normal(0.0, 0.03, (3, 3))), scale_atoms=True)
        moved = atoms.copy()
        moved.positions += rng.integers(-2, 3, (len(atoms), 3)) @ atoms.cell.array
        permuted = atoms[rng.permutation(len(atoms))]
        variants += [rattled, strained, moved, permuted, atoms.repeat((2, 1, 1))]
    structures += variants
    calls = _deferring(monkeypatch)
    batched = dimensionality.structure_dimensionalities(structures)
    assert calls == []
    for atoms, value in zip(structures, batched, strict=True):
        expected = dimensionality.reference_structure_dimensionality(atoms)
        assert _same(value, expected), (atoms.get_chemical_formula(), value, expected)
        assert _same(dimensionality.structure_dimensionality(atoms), expected)
    assert {value.dimtype for value in batched} >= {"0D", "2D", "3D", "03D"}
    calls.clear()
    awkward = [
        Atoms(),
        Atoms("He", positions=[[0.0, 0.0, 0.0]], cell=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 0.0]], pbc=True),
        Atoms("He2", positions=[[0.0, 0.0, 0.0], [np.nan, 0.0, 0.0]], cell=np.eye(3) * 4.0, pbc=True),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # mean over no atoms
        values = dimensionality.structure_dimensionalities(awkward)
        assert len(calls) == len(awkward)
        for atoms, value in zip(awkward, values, strict=True):
            assert _same(value, dimensionality.reference_structure_dimensionality(atoms))
    assert values[2].dimtype == ""


def test_compiled_dimensionality_defers_borderline_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    """The reference code decides where a bond lies within THRESHOLD_BAND of K_GAP and where all contacts are hydrogen
    bonds beyond k = 2."""

    if not dimensionality.ACCELERATED:
        pytest.skip("numba is not installed: every structure takes the reference code")
    tie = Atoms("O", positions=[[0.0, 0.0, 0.0]], cell=np.eye(3) * (dimensionality.K_GAP * 2 * covalent_radii[8]), pbc=True)
    lone = _rocksalt_hf(2.0)
    calls = _deferring(monkeypatch)
    values = dimensionality.structure_dimensionalities([tie, lone])
    assert [id(atoms) for atoms in calls] == [id(tie), id(lone)]
    reference = [dimensionality.reference_structure_dimensionality(atoms) for atoms in (tie, lone)]
    assert all(_same(a, b) for a, b in zip(values, reference, strict=True))
    assert values[1] == (True, "0D", 0.0)  # no bond at all
    calls.clear()
    joined = dimensionality.structure_dimensionality(_rocksalt_hf(1.6))  # H...F at k = 1.82
    assert calls == [] and joined == (False, "3D", 1.0)


def test_predictor_caches_dimensionalities(monkeypatch: pytest.MonkeyPatch) -> None:
    """Structures that are not cached yet go into one batched call, each geometry once."""

    batches: list[int] = []
    compiled = api.predictor.structure_dimensionalities

    def counted(structures):
        items = list(structures)
        batches.append(len(items))
        return compiled(items)

    monkeypatch.setattr(api.predictor, "structure_dimensionalities", counted)
    predictor = ThermoPredictor(
        ThermoModel(ModelConfig(hidden_dim=8, num_rbf=4, num_layers=1)).eval(), FakeFoundation(), device="cpu", metadata={}
    )
    first = [_structure("MoS2"), _structure("As"), _structure("MoS2")]
    values = predictor.dimensionality(first)
    assert batches == [2] and values[0] is values[2] and values[0].dimtype == "2D" and values[1].dimtype == "3D"
    again = predictor.dimensionality([_structure("As"), _structure("CO2")])
    assert batches == [2, 1] and again[0] is values[1] and again[1].dimtype == "0D"
    assert predictor.dimensionality(_structure("CO2"))[0] is again[1] and batches == [2, 1]


def test_validity_flags_agree_with_the_values() -> None:
    model = ThermoModel(
        ModelConfig(hidden_dim=8, num_rbf=4, num_layers=1, thermal_basis="spectral", eos_form="gruneisen")
    ).eval()
    predictor = ThermoPredictor(model, FakeFoundation(), device="cpu", metadata={})
    result = predictor.predict(
        [periodic_atom("H"), periodic_atom("He")],
        temperature_K=[5.0, 300.0, 3000.0],
        pressure_GPa=[0.0, 40.0],
        properties="all",
    )
    flags = result.validity
    assert flags is not None
    for name in VALIDITY_STATE_FIELDS:
        value = getattr(flags, name)
        assert value.shape == (2, 3, 2) and value.dtype == bool
    np.testing.assert_array_equal(flags.volume_nonpositive, result.volume_A3_per_atom <= 0.0)
    np.testing.assert_array_equal(flags.heat_capacity_negative, result.heat_capacity_cp_J_per_mol_K < 0.0)
    assert flags.low_dimensional.shape == (2,) and flags.dimensionality.shape == (2,)
    assert flags.state.shape == (2, 3, 2)
    assert predictor.predict(periodic_atom("H"), temperature_K=300.0, validity=False).validity is None


def _experimental_models(stacked: bool) -> ThermoModel:
    """A small model with an experimental adapter on the base or (``stacked``) on an r2SCAN level with a pressure shift of
    about 6 GPa."""

    base = toy_members(1)[0]
    plain = ThermoModel(replace(base.config, **PRESSURE)).eval() if stacked else base
    if stacked:
        plain.load_state_dict(base.state_dict(), strict=False)
        torch.manual_seed(7)
        _shift(plain, scale=0.05, bias=1.5)
        _push(plain, 3.0, scale=0.3)
    adapter = {"experimental_static_offset": True, "experimental_pressure_shift": True, "experimental_electronic": True}
    model = ThermoModel(replace(plain.config, **adapter)).eval()
    model.load_state_dict(plain.state_dict(), strict=False)
    torch.manual_seed(11)
    _randomize(model, scale=0.3)
    return model


@pytest.mark.parametrize("stacked", [True, False])
def test_experimental_flags_come_from_the_experimental_response(stacked: bool, monkeypatch) -> None:
    """The flags of level "experimental" are those of query mode 4, which differ from the flags of the level that the
    adapter corrects. A large Grueneisen parameter puts states on the spinodal."""

    model = _experimental_models(stacked)
    encode = api._encode

    def spinodal(model, features, max_edges):  # large gamma and B' near its lower bound
        coefficients = encode(model, features, max_edges)
        eos = coefficients.equation_of_state.clone()
        eos[:, 7] += 4.0
        eos[:, 6] -= 3.0
        return coefficients._replace(equation_of_state=eos)

    monkeypatch.setattr(api, "_encode", spinodal)
    predictor = ThermoPredictor(model, FakeUMA(), device="cpu", metadata={}, feature_spec=TOY_SPEC)
    temperatures, structures = [300.0, 1000.0, 2000.0, 3000.0, 4000.0], crystals()
    result = predictor.predict(structures, temperature_K=temperatures, pressure_GPa=[0.0], level="experimental",
                               properties="all")
    flags = result.validity
    raw = spinodal(model, predictor.features(structures), predictor.max_trunk_edges)
    count = len(structures)
    t = torch.tensor(temperatures).repeat(count)
    p, graphs = torch.zeros_like(t), torch.arange(count).repeat_interleave(len(temperatures))
    with torch.no_grad():
        own, expected = model.head.query_validity(raw, t, p, graphs, torch.full_like(graphs, 4))
        corrected = model.head.level_coefficients(raw, "r2scan" if stacked else "pbe")
        _, below = model.head.query_validity(corrected, t, p, graphs, torch.full_like(graphs, 3))
        evaluated = model.evaluate(raw, t, p, graphs, torch.full_like(graphs, 4))
    for name in VALIDITY_STATE_FIELDS:
        np.testing.assert_array_equal(getattr(flags, name).reshape(-1), getattr(expected, name).numpy(), err_msg=name)
    for name, value in zip(own._fields, own, strict=True):
        torch.testing.assert_close(value, getattr(evaluated, name), rtol=0.0, atol=0.0)
    np.testing.assert_array_equal(flags.heat_capacity_negative, result.heat_capacity_cp_J_per_mol_K < 0.0)
    np.testing.assert_array_equal(flags.volume_nonpositive, result.volume_A3_per_atom <= 0.0)
    # no_minimum is the relaxation check of the corrected coefficients at the shifted pressures
    with torch.no_grad():
        setup = model.head._experimental_setup(raw, p, graphs)
        root = atomwise_relaxation_root(
            setup.zero_pressure, setup.coefficients.equation_of_state, setup.coefficients.atom_to_graph, t,
            setup.pressure_GPa, graphs, **setup.arguments, **setup.atom_shift)
    np.testing.assert_array_equal(flags.no_minimum.reshape(-1), ~root.valid.numpy())
    assert flags.no_minimum.any() and not flags.no_minimum.all()
    # the pressure shift of the stacked level moves the states without a minimum
    with torch.no_grad():
        _, base = model.head.query_validity(raw, t, p, graphs, torch.full_like(graphs, 3))
    assert stacked == (not np.array_equal(base.no_minimum.numpy(), below.no_minimum.numpy()))


def _toy_element_table():
    """An element table with the numeric properties Z and electronegativity and one kind."""

    symbols = tuple(chemical_symbols[1:])
    metal = {"Li", "Na", "K", "Mg", "Ca", "Fe", "Cu", "Al", "W"}
    values = np.array([[z, 0.7 + 0.03 * z, float(symbol in metal)] for z, symbol in enumerate(symbols, start=1)])
    return ElementTable(symbols, ("Z", "electronegativity"), ("is_metal",), values)


class _FakeCompositionRegressor:
    """ln(T_m / K) = 7 + 0.5 tanh(mean Z / 20 - 1), about 600-1800 K."""

    def predict(self, features: np.ndarray) -> np.ndarray:
        return 7.0 + 0.5 * np.tanh(np.asarray(features, dtype=np.float64)[:, 0] / 20.0 - 1.0)


def _toy_melting_model(labels: dict | None = None):
    labels = {"Fe": 1811.0, "ClNa": 1074.0} if labels is None else labels
    return MeltingTemperatureModel(_FakeCompositionRegressor(), labels, _toy_element_table(), {"note": "toy"})


def test_melting_flag_follows_the_melting_temperature(monkeypatch, tmp_path) -> None:
    """T_m(P) = T_m(0) r(P), with T_m(0) the label of the formula or the estimate of the regressor and r the Lindemann ratio.
    ``above_melting`` is T > 1.5 T_m(P). An ensemble flags where any member does and reports the mean T_m."""

    melting = _toy_melting_model()
    members = toy_members(2)
    predictor = ThermoPredictor(members[0], FakeUMA(), device="cpu", metadata={}, feature_spec=TOY_SPEC)
    predictor.melting_model = melting
    structures = crystals()  # Fe and NaCl have labels, MgO takes the regressor
    grid = {"temperature_K": [300.0, 1000.0, 1800.0, 3000.0, 4000.0], "pressure_GPa": [0.0, 10.0, 40.0],
            "properties": "all"}
    default = predictor.predict(structures, **grid)
    result = predictor.predict(structures, melting=True, **grid)
    assert default.validity.above_melting is None and default.validity.melting_temperature_K is None
    magnesia = melting.composition_estimate_K([composition_of_numbers(structures[1].numbers)])[0]
    zero = np.array([1811.0, magnesia, 1074.0])
    assert np.isfinite(magnesia) and 600.0 < magnesia < 1800.0
    features = predictor.features(structures)
    with torch.no_grad():
        coefficients = api._encode(members[0], features, predictor.max_trunk_edges)
    ratio = melting_pressure_ratio(members[0], coefficients, len(structures), grid["pressure_GPa"])
    assert np.all(np.isfinite(ratio)) and np.all((ratio >= 0.5) & (ratio <= 5.0))
    flags = result.validity
    np.testing.assert_array_equal(flags.melting_temperature_K, zero[:, None] * ratio)
    np.testing.assert_array_equal(flags.melting_temperature_K[:, 0], zero)  # r(0) = 1
    temperature = np.asarray(grid["temperature_K"])[None, :, None]
    np.testing.assert_array_equal(flags.above_melting, temperature > ABOVE_MELTING_FACTOR * flags.melting_temperature_K[:, None])
    assert flags.above_melting.any() and not flags.above_melting.all()
    np.testing.assert_array_equal(flags.state, default.validity.state | flags.above_melting)
    ensemble = EnsemblePredictor(members, FakeUMA(), device="cpu", feature_spec=TOY_SPEC)
    ensemble.melting_model = melting
    both = ensemble.predict(structures, melting=True, **grid).validity
    singles = []
    for member in members:
        single = ThermoPredictor(member, FakeUMA(), device="cpu", metadata={}, feature_spec=TOY_SPEC)
        single.melting_model = melting
        singles.append(single.predict(structures, melting=True, **grid).validity)
    np.testing.assert_array_equal(both.above_melting, singles[0].above_melting | singles[1].above_melting)
    np.testing.assert_allclose(both.melting_temperature_K, (singles[0].melting_temperature_K + singles[1].melting_temperature_K) / 2,
                               rtol=1e-14)
    np.testing.assert_array_equal(both.melting_temperature_K[:, 0], zero)
    np.testing.assert_array_equal(both.member_fraction["above_melting"],
                                  (singles[0].above_melting.astype(float) + singles[1].above_melting) / 2)
    # r = 1 without the spectral gruneisen head
    plain = ThermoPredictor(ThermoModel(ModelConfig(hidden_dim=8, num_rbf=4, num_layers=1)).eval(), FakeFoundation(),
                            device="cpu", metadata={})
    plain.melting_model = melting
    flat = plain.predict([periodic_atom("H"), periodic_atom("He")], melting=True, **grid).validity.melting_temperature_K
    np.testing.assert_array_equal(flat, np.repeat(flat[:, :1], 3, axis=1))
    monkeypatch.setattr(api.predictor, "DEFAULT_MELTING_MODEL", tmp_path / "missing.npz")
    fresh = ThermoPredictor(members[0], FakeUMA(), device="cpu", metadata={}, feature_spec=TOY_SPEC)
    with pytest.raises(FileNotFoundError, match="melting model"):
        fresh.predict(structures, melting=True, **grid)


def test_formulas_and_composition_features() -> None:
    """Equivalent formulas have one key and one feature row, with statistics weighted by the element fractions."""

    keys = {text: reduced_formula(parse_formula(text)) for text in
            ("NaCl", "Na4Cl4", "Cl Na", "Fe2O3", "O3Fe2", "Mg3(PO4)2", "Fe0.5Ni0.5", "Li2 Cr2 P4 O14")}
    assert keys == {"NaCl": "ClNa", "Na4Cl4": "ClNa", "Cl Na": "ClNa", "Fe2O3": "Fe2O3", "O3Fe2": "Fe2O3",
                    "Mg3(PO4)2": "Mg3O8P2", "Fe0.5Ni0.5": "FeNi", "Li2 Cr2 P4 O14": "CrLiO7P2"}
    assert reduced_formula({"Fe": 1.0, "Ni": 1.0 / 13.0}) is None  # no multiplier up to 12
    assert composition_of_numbers(np.array([11, 17, 17, 11])) == {"Na": 2, "Cl": 2}
    for bad in ("Xx2", "Fe2O3)", "2Fe", ""):
        with pytest.raises(ValueError):
            parse_formula(bad)
    table = _toy_element_table()
    names = table.feature_names
    values = composition_features([parse_formula(text) for text in ("NaCl", "Na4Cl4", "Fe2O3", "Fe")] + [{}], table)
    assert values.shape == (5, len(names)) and values.dtype == np.float32
    np.testing.assert_array_equal(values[0], values[1])
    column = {name: index for index, name in enumerate(names)}
    np.testing.assert_allclose(values[2, column["Z_mean"]], (2 * 26 + 3 * 8) / 5, rtol=1e-6)
    np.testing.assert_allclose(values[2, column["Z_range"]], 18.0)
    np.testing.assert_allclose(values[2, [column["x_Fe"], column["x_O"]]], [0.4, 0.6], rtol=1e-6)
    np.testing.assert_allclose(values[2, column["is_metal_fraction"]], 0.4, rtol=1e-6)
    assert values[2, column["elements"]] == 2 and values[2, column["atoms_per_formula"]] == 5
    assert values[3, column["Z_std"]] == 0.0 and values[3, column["ionic_character_max"]] == 0.0
    assert np.isnan(values[3, column["electronegativity_nonmetal_minus_metal"]])  # no nonmetal
    assert np.isnan(values[4]).all()


def test_melting_model_round_trip(tmp_path) -> None:
    """A saved model gives the same labels and exactly the predictions of the scikit-learn regressor, and so does a model
    converted from the older pickle format."""

    table = _toy_element_table()
    rng = np.random.default_rng(0)
    symbols = ["Li", "Na", "K", "Mg", "Ca", "O", "F", "Cl", "S", "Fe"]
    formulas = [f"{a}{rng.integers(1, 4)}{b}{rng.integers(1, 4)}" for a, b in rng.choice(symbols, size=(300, 2))]
    compositions = [parse_formula(text) for text in formulas]
    features = composition_features(compositions, table)
    target = 7.0 + 0.01 * np.nan_to_num(features[:, 0])
    regressor = HistGradientBoostingRegressor(max_iter=20).fit(features, target)
    model = MeltingTemperatureModel(regressor, {"ClNa": 1074.0, "MgO": 3098.0}, table, {"note": "toy"})
    loaded = MeltingTemperatureModel.load(model.save(tmp_path / "melting.npz"))
    np.testing.assert_array_equal(loaded.regressor.predict(features), regressor.predict(features))
    assert loaded.metadata == {"note": "toy"} and dict(loaded.labels) == {"ClNa": 1074.0, "MgO": 3098.0}
    np.testing.assert_array_equal(loaded.elements.values, table.values)
    probe = ["NaCl", "Na2Cl2", "MgO", "Mg2O2", "LiF", "K2S", "Fe3O4"]
    values, sources = loaded.melting_temperature_K([parse_formula(text) for text in probe], return_source=True)
    np.testing.assert_array_equal(values[:4], [1074.0, 1074.0, 3098.0, 3098.0])
    assert list(sources) == [LABEL_SOURCE] * 4 + [MODEL_SOURCE] * 3
    regression = model.composition_estimate_K([parse_formula(text) for text in probe[4:]])
    np.testing.assert_array_equal(values[4:], regression)
    assert np.all(np.isfinite(regression)) and np.all(regression > 0.0)
    helper, helper_sources = melting_temperature_for_formulas(probe, model=loaded, return_source=True)
    np.testing.assert_array_equal(helper, values)
    assert list(helper_sources) == list(sources)
    assert np.isnan(loaded.melting_temperature_K([{}])[0])
    elements = {"symbols": list(table.symbols), "numeric": list(table.numeric), "kinds": list(table.kinds),
                "values": [[None if np.isnan(v) else float(v) for v in row] for row in table.values]}
    legacy = tmp_path / "legacy.pkl"
    legacy.write_bytes(pickle.dumps({"format_version": 2, "regressor": regressor, "labels": dict(model.labels),
                                     "elements": elements, "feature_names": table.feature_names, "metadata": {}}))
    converted = MeltingTemperatureModel.from_pickle(legacy)
    np.testing.assert_array_equal(converted.melting_temperature_K([parse_formula(text) for text in probe]), values)


@pytest.mark.skipif(not DEFAULT_MELTING_MODEL.is_file(), reason="needs the model package")
def test_packaged_melting_model() -> None:
    """Labeled formulas return the label, others a plausible estimate."""

    shipped = MeltingTemperatureModel.load(DEFAULT_MELTING_MODEL)
    assert len(shipped.labels) > 80_000
    values, sources = shipped.melting_temperature_K(
        [parse_formula(text) for text in ("NaCl", "Na4Cl4", "MgO", "Na31Cl32", "Cs3Sb2I9Zr")], return_source=True
    )
    assert list(sources) == [LABEL_SOURCE] * 3 + [MODEL_SOURCE] * 2
    assert values[0] == values[1] == shipped.labels["ClNa"]
    assert np.all(np.isfinite(values)) and np.all(values > 0.0)
    assert 0.8 < values[3] / values[0] < 1.25  # NaCl with a vacancy is close to NaCl


def test_element_reference_support() -> None:
    """``element_reference_unsupported`` marks elements outside the adapter's record of its training elements."""

    structures = [bulk("Fe", "bcc", a=2.87), bulk("MgO", "rocksalt", a=4.21), bulk("NaCl", "rocksalt", a=5.64),
                  bulk("Cu", "fcc", a=3.61), bulk("FeO", "rocksalt", a=4.3), bulk("CuO", "rocksalt", a=4.2)]
    grid = {"temperature_K": [300.0, 1200.0], "pressure_GPa": [0.0, 5.0], "properties": "all"}
    config = replace(toy_members(1)[0].config, experimental_element_references=True)
    models = [ThermoModel(config).eval() for _ in range(2)]
    records = [{"experimental_adapter": {"metadata": {"element_support": support}}} for support in (
        {"all_metal": [12, 29], "with_nonmetal": [8, 12, 26]},
        {"all_metal": [12, 26, 29], "with_nonmetal": [8, 12, 26]},
    )]

    def flags(metadata, level="experimental"):
        predictor = ThermoPredictor(models[0], FakeUMA(), device="cpu", metadata=metadata, feature_spec=TOY_SPEC)
        return predictor.predict(structures, level=level, **grid).validity.element_reference_unsupported

    np.testing.assert_array_equal(flags(records[0]), [True, False, True, False, False, True])
    assert flags({}) is None and flags(records[0], level="pbe") is None
    ensemble = EnsemblePredictor(
        models, FakeUMA(), device="cpu", feature_spec=TOY_SPEC, metadata={"member_metadata": records}
    )
    validity = ensemble.predict(structures, level="experimental", **grid).validity
    np.testing.assert_array_equal(validity.element_reference_unsupported, [True, False, True, False, False, True])
    np.testing.assert_array_equal(
        validity.member_fraction["element_reference_unsupported"], [0.5, 0.0, 1.0, 0.0, 0.0, 1.0]
    )
