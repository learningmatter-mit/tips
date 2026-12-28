"""Where the fitted offsets of compounds (metal, +U, teacher composition, class scales) apply: the first-shell rule and
the sphere gates (experimental_offset_gates)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from adapter_utils import (
    assert_equal,
    base_config,
    crystal_graph,
    encode_crystals,
    on,
    randomize,
    train,
    write_inputs,
)
from ase.build import bulk

from tips.checkpoint import load_model_bundle
from tips.fit.adapter.references import sphere_gate_factors
from tips.model import (
    HUBBARD_ANIONS,
    HUBBARD_ELEMENTS,
    STATIC_SCALE_ANIONS,
    STATIC_SCALE_CLASSES,
    STATIC_SCALE_NONMETALS,
    ThermoModel,
    outside_compound_range,
)

O, NI = 8, 28
GATES = {"hubbard_fraction": 0.05, "hubbard_fraction_start": 0.025, "hubbard_nonmetal_start": 0.07,
         "hubbard_nonmetal_end": 0.11}
LOCAL = {"local_rules": True, "local_request": "atom", "local_means": True, "local_means_passes": 3,
         "local_means_weights": "balanced"}
OFFSETS = ("hubbard_offset", "metal_offset", "teacher_scale", "anharmonic_scale", "electronic_scale")
CUTOFF = 6.0  # A, wide enough for converged sphere means of these cells
NIO = bulk("NiO", "rocksalt", a=4.17, cubic=True)


def _model(rule: str, **fields) -> ThermoModel:
    """A toy model with nonzero fitted offsets under the first-shell rule or the sphere gates."""

    torch.manual_seed(4)
    fields = {**LOCAL, **(GATES if rule == "sphere" else {}), "offset_gates": rule, "teacher_scope": "not_all_metal",
              **fields}
    terms = on("static_offset", "composition_offset", "hubbard_offset", "metal_offset",
               "teacher_composition", "teacher_scale", "pressure_shift", "anharmonic_scale", "electronic_dos",
               "electronic_scale")
    model = ThermoModel(base_config(num_layers=1, **terms,
                                    **{f"experimental_{name}": value for name, value in fields.items()})).eval()
    torch.manual_seed(5)
    randomize(model, 0.3)
    adapter = model.head.experimental
    for constants in (adapter.metal_offset_eV, adapter.hubbard_offset_eV, adapter.teacher_scale, adapter.anharmonic_scale_log,
                      adapter.electronic_scale_log):
        torch.nn.init.normal_(constants, 0.0, 0.3)
    return model


def _columns(model: ThermoModel, coefficients) -> dict[str, torch.Tensor]:
    columns = model.head.experimental.columns
    return {name: coefficients.experimental[:, columns[name]][:, 0].double() for name in OFFSETS}


def _ramp(value: torch.Tensor, start: float, end: float) -> torch.Tensor:
    return ((value - start) / (end - start)).clamp(0.0, 1.0)


def _nickel_with_oxygen(repeat: int, oxygens: int):
    """fcc Ni (repeat^3 cubic cells) with ``oxygens`` sites taken by O, spread over the cell."""

    atoms = bulk("Ni", "fcc", a=3.52, cubic=True).repeat((repeat,) * 3)
    atoms.numbers[np.linspace(0, len(atoms) - 1, oxygens).round().astype(int)] = O
    return atoms


def test_sphere_gates_follow_the_sphere_composition_of_each_atom() -> None:
    """With x the O + F and y the nonmetal fraction of the atom's sphere, g_x = ramp(x, 0.025, 0.05) and
    g_y = ramp(y, 0.07, 0.11): the +U offset is times g_x g_y, the metal offset and the teacher factor are times g_y,
    and the class factors are means over the classes weighted by gates of their anion fractions.  The electronic class
    scale keeps the first-shell rule."""

    model = _model("sphere")
    adapter = model.head.experimental
    structures = [NIO, _nickel_with_oxygen(3, 1), _nickel_with_oxygen(2, 3), bulk("NiS", "zincblende", a=5.2)]
    coefficients = encode_crystals(model, structures, CUTOFF)
    numbers = torch.as_tensor(np.concatenate([atoms.numbers for atoms in structures]))
    sphere = coefficients.local_mean_composition.double()
    columns = _columns(model, coefficients)
    fraction = lambda elements: sphere[:, list(elements)].sum(dim=1)
    g_x = _ramp(fraction(HUBBARD_ANIONS), 0.025, 0.05)
    g_y = _ramp(fraction(STATIC_SCALE_NONMETALS), 0.07, 0.11)
    hubbard = torch.isin(numbers, torch.tensor(list(HUBBARD_ELEMENTS)))
    metal = ~torch.isin(numbers, torch.tensor(list(STATIC_SCALE_NONMETALS)))
    torch.testing.assert_close(columns["hubbard_offset"],
                               adapter.hubbard_offset_eV[numbers].double() * hubbard * g_x * g_y)
    torch.testing.assert_close(columns["metal_offset"], adapter.metal_offset_eV[numbers].double() * metal * g_y)
    # classes: the first anion group present, then another nonmetal, else intermetallic; "element" by the purity gate
    others = set(STATIC_SCALE_NONMETALS) - {z for group in STATIC_SCALE_ANIONS for z in group}
    classes = ("oxide", "halide", "chalcogenide", "pnictide", "other")
    weights = torch.zeros(len(numbers), len(STATIC_SCALE_CLASSES), dtype=torch.float64)
    mixed = _ramp(1.0 - sphere[torch.arange(len(numbers)), numbers], 0.025, 0.05)
    rest = mixed.clone()
    for name, group in zip(classes, (*STATIC_SCALE_ANIONS, others), strict=True):
        present = _ramp(fraction(group), 0.025, 0.05)
        weights[:, STATIC_SCALE_CLASSES.index(name)] = rest * present
        rest = rest * (1.0 - present)
    weights[:, STATIC_SCALE_CLASSES.index("intermetallic")] = rest
    weights[:, STATIC_SCALE_CLASSES.index("element")] = 1.0 - mixed
    torch.testing.assert_close(columns["teacher_scale"], (weights @ adapter.teacher_scale.double()) * g_y)
    anharmonic = adapter.anharmonic_scale_log.double()
    torch.testing.assert_close(columns["anharmonic_scale"], anharmonic[-1] + weights @ anharmonic[:-1])
    shell = _model("shell")
    shell.load_state_dict(model.state_dict())
    assert torch.equal(_columns(shell, encode_crystals(shell, structures, CUTOFF))["electronic_scale"],
                       columns["electronic_scale"])
    # full in NiO, zero for one O in 108 sites, partial for three O in 32 sites
    gate = columns["metal_offset"] / adapter.metal_offset_eV[NI].double()
    nickel = numbers == NI
    torch.testing.assert_close(gate[:8][nickel[:8]], torch.ones(4, dtype=torch.float64))
    for name in ("hubbard_offset", "metal_offset", "teacher_scale"):
        assert not bool(columns[name][8:116].any()), name
    partial = gate[116:148][nickel[116:148]]
    assert 0.0 < float(partial.min()) and float(partial.max()) < 1.0


def test_sphere_gates_give_every_bulk_polymorph_the_same_offsets() -> None:
    """Rocksalt NiO has six O in the first shell of Ni, and a stretched CsCl cell (Ni-O 2.77 A) none."""

    structures = [bulk("NiO", "rocksalt", a=4.17), bulk("NiO", "cesiumchloride", a=3.2)]
    for rule, same in (("shell", False), ("sphere", True)):
        model = _model(rule)
        columns = _columns(model, encode_crystals(model, structures, CUTOFF))
        for name in ("hubbard_offset", "metal_offset", "teacher_scale", "anharmonic_scale"):
            first, second = float(columns[name][:2].mean()), float(columns[name][2:].mean())
            assert (abs(first - second) < 1e-6) == same, (rule, name)


def test_validity_flag_follows_the_gates() -> None:
    structures = [NIO, _nickel_with_oxygen(3, 1), _nickel_with_oxygen(2, 3), bulk("Ni", "fcc", a=3.52, cubic=True)]
    graph = crystal_graph(structures, CUTOFF)
    pointer = torch.tensor(np.cumsum([0, *map(len, structures)]))
    flag = outside_compound_range(_model("sphere"), graph["atomic_numbers"], pointer, graph["edge_index"],
                                  graph["edge_vectors"])
    assert flag.tolist() == [False, True, True, False]


def test_fit_with_sphere_gates(tmp_path) -> None:
    """--offset-gates sphere, in the first fit and in a later one that starts from it."""

    write_inputs(tmp_path)
    gates = ("--hubbard-fraction 0.05 --hubbard-fraction-start 0.025 --hubbard-nonmetal 0.07,0.11 --offset-gates "
             "sphere")
    common = (f"--element-references --loss-terms cp,s,v,form --formation {tmp_path}/formation.parquet "
              "--local-rules --local-request atom --local-means --local-means-passes 6 "
              "--local-means-weights balanced")
    first = train(tmp_path, "first",
                  f"{common} {gates} --terms pressure_shift,metal_offset,hubbard_offset,composition_offset")
    again = train(tmp_path, "again", f"{common} --init-fold-adapters {first}/adapter_{{fold}} --keep-references",
                  steps=0)
    fitted, restarted = (load_model_bundle(run / "adapter_final")[0] for run in (first, again))
    assert fitted.config.experimental_offset_gates == "sphere"
    assert fitted.config.experimental_local_means_passes == 6
    for name, value in GATES.items():
        assert getattr(fitted.config, f"experimental_{name}") == value
    assert restarted.config == fitted.config
    assert_equal(restarted.state_dict().values(), fitted.state_dict().values())
    # the columns of the least-squares start: the same gates on the fractions of whole structures
    comp = pd.DataFrame({NI: [0.5, 0.94, 1.0, 0.91], O: [0.5, 0.06, 0.0, 0.09]})
    hubbard, metal = sphere_gate_factors(fitted.head.experimental, comp)
    np.testing.assert_allclose(metal, np.clip((comp[O] - 0.07) / 0.04, 0.0, 1.0))
    np.testing.assert_allclose(hubbard, np.clip((comp[O] - 0.025) / 0.025, 0.0, 1.0) * metal)
