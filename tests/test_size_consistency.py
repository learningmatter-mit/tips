"""Local forms of the structure-level rules of the base head and the r2SCAN overlay (the ``*_local`` options).

A crystal of one kind of site keeps the outputs of the structure rule, and an atom far from a solute keeps the terms of
the pure host, so one solute changes G by an amount independent of the cell size.  Also the smoothed norms of the UMA
invariants (``uma_invariant_smoothing``) and the unrounded block features (``layer_dtype``).
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from adapter_utils import write_inputs
from ase import Atoms
from ase.build import bulk
from test_api import TOY_SPEC, FakeUMA, crystals, toy_members
from test_experimental import _base_config
from test_levels import ELEMENTS, OVERLAY, _distilled
from test_local_means import cache_teacher
from test_local_rules import AU, _inputs

from tips.api import ThermoPredictor
from tips.checkpoint import (
    attach_static_component,
    attach_static_teacher_composition,
    load_model_bundle,
    overlay_digest,
    save_model_bundle,
    save_overlay,
)
from tips.features import extract_features
from tips.fit.adapter import post_train_experimental as post
from tips.fit.adapter.frozen_inputs import FrozenInputs
from tips.model import (
    ANHARMONIC_OFFSET_COLUMN,
    QUERY_MODE_EXPERIMENTAL,
    QUERY_MODE_QUANTUM_PHYSICAL,
    ModelConfig,
    ThermoModel,
    uma_invariants,
)
from tips.thermo import GPA_A3_TO_EV, anharmonic_offset_eV

SI, O = 14, 8
METAL_RULE = {
    "r2scan_metal_gate": "spectral",
    "r2scan_metal_rule": "composition",
    "r2scan_metal_spectral": "composition",
}
OVERLAY_PARTS = {
    **OVERLAY,
    "r2scan_pressure_shift": True,
    "r2scan_eos_shift": True,
    "r2scan_eos_volume": "kept",
    **METAL_RULE,
}
close = torch.testing.assert_close


def _ni(repeat: int, solute: int | None = None) -> Atoms:
    """fcc Ni (a = 3.52 A, 4 repeat^3 sites), optionally one solute at site 0."""

    atoms = bulk("Ni", "fcc", a=3.52, cubic=True).repeat((repeat,) * 3)
    if solute is not None:
        atoms.numbers[0] = solute
    return atoms


def _au_ni3() -> Atoms:
    """L1_2 AuNi3, 32 sites."""

    atoms = _ni(2)
    atoms.numbers[::4] = AU
    return atoms


def _nio() -> Atoms:
    return bulk("NiO", "rocksalt", a=4.17, cubic=True)


def _distances(atoms: Atoms) -> torch.Tensor:
    """Distance of each atom to site 0, A."""

    return torch.as_tensor(atoms.get_distances(0, list(range(len(atoms))), mic=True))


def _base() -> ThermoModel:
    torch.manual_seed(4)
    model = ThermoModel(_base_config(num_layers=1)).eval()
    with torch.no_grad():
        for parameter in model.head.instability_gate_head.parameters():
            parameter.normal_(0.0, 0.5)
    return model


def _variant(model: ThermoModel, strict: bool = True, **options) -> ThermoModel:
    """The same weights under other options."""

    other = ThermoModel(replace(model.config, **options)).eval()
    other.load_state_dict(model.state_dict(), strict=strict)
    return other


def _overlaid(base: ThermoModel) -> ThermoModel:
    """The base with an r2SCAN overlay that has all of OVERLAY_PARTS and random output layers."""

    model = _variant(base, strict=False, **OVERLAY_PARTS)
    torch.manual_seed(7)
    overlay = model.head.r2scan
    with torch.no_grad():
        for network in (overlay.network, overlay.pressure_network, overlay.eos_network):
            network[-1].weight.normal_(0.0, 0.3)
            network[-1].bias.normal_(0.0, 0.3)
        overlay.metal_element_shift.normal_(0.0, 0.05)
    return model


def _encode(model: ThermoModel, *structures: Atoms):
    with torch.no_grad():
        return model.encode(**_inputs(list(structures)))


def _level(model: ThermoModel, atoms: Atoms):
    return model.head.level_coefficients(_encode(model, atoms), "r2scan")


def _gibbs(model: ThermoModel, atoms: Atoms, mode: int, level: str | None = None) -> torch.Tensor:
    """G per atom at 900 K and 0 GPa."""

    coefficients = _encode(model, atoms) if level is None else _level(model, atoms)
    graphs = torch.zeros(1, dtype=torch.long)
    with torch.no_grad():
        output = model.evaluate(coefficients, torch.full((1,), 900.0), torch.zeros(1), graphs, graphs + mode)
    return output.gibbs_residual_eV_per_atom


def test_local_gate_keeps_far_atoms_and_pure_crystals() -> None:
    base = _base()
    local = _variant(base, instability_gate_local=True)
    dilute = _ni(3, solute=AU)

    def offset(model: ThermoModel, atoms: Atoms) -> torch.Tensor:
        return anharmonic_offset_eV(_encode(model, atoms).zero_pressure[:, ANHARMONIC_OFFSET_COLUMN])

    far = _distances(dilute) > 5.3  # three neighbor hops: one message-passing layer and one pooling hop
    assert far.sum() > 10
    # The structure gate pools over all atoms, so the solute moves every offset.
    assert not torch.allclose(offset(base, dilute)[far], offset(base, _ni(3))[far], rtol=1e-2, atol=0.0)
    close(offset(local, dilute)[far], offset(local, _ni(3))[far], rtol=1e-5, atol=0.0)
    close(offset(local, _ni(3)), offset(base, _ni(3)), rtol=1e-5, atol=0.0)
    gibbs = [_gibbs(model, _ni(2), QUERY_MODE_QUANTUM_PHYSICAL) for model in (local, base)]
    close(*gibbs, rtol=1e-5, atol=1e-7)


def test_local_metal_rule_keeps_far_atoms_metallic() -> None:
    plain = _overlaid(_base())
    local = _variant(plain, r2scan_metal_local=True)
    pure, dilute = _ni(3), _ni(3, solute=SI)
    for atoms in (pure, _nio()):
        a, b = _level(plain, atoms), _level(local, atoms)
        close(b.zero_pressure, a.zero_pressure, rtol=1e-6, atol=1e-6)
    column = local.head.r2scan.columns["metal_composition"].start
    metal = _encode(local, dilute).r2scan[:, column]
    shell = _distances(dilute) < 2.6
    assert (metal[shell] == 0.0).all() and (metal[~shell] == 1.0).all()
    assert not _encode(plain, dilute).r2scan[:, column].any()
    far = _distances(dilute) > 3.0  # two neighbor hops: one message-passing layer and the first-shell rule
    spectrum = slice(0, 3)  # the columns that the overlay scales
    diluted, host = _level(local, dilute), _level(local, pure)
    close(diluted.zero_pressure[far, spectrum], host.zero_pressure[far, spectrum], rtol=1e-5, atol=1e-6)


@pytest.fixture(scope="module")
def static_overlay(tmp_path_factory: pytest.TempPathFactory) -> ThermoModel:
    """The overlay with a static component like the released one.

    It has distilled static terms with the all-metal mask, the teacher composition fill and a 20 meV soft bound.
    """

    base = _base()
    _, adapter_dir = _distilled(tmp_path_factory.mktemp("static"), base)
    model = attach_static_component(_overlaid(base), adapter_dir, ELEMENTS).eval()
    model = attach_static_teacher_composition(model, adapter_dir)
    fields = {
        **json.loads(model.config.r2scan_static),
        "experimental_structure_mask": "all_metal",
        "experimental_structure_mask_fill": "teacher_composition",
        "experimental_structure_mask_bound_meV": 20.0,
    }
    model = _variant(model, r2scan_static=json.dumps(fields, sort_keys=True))
    with torch.no_grad():  # a teacher composition level away from the structure offset, so the bound acts
        model.head.r2scan.static.teacher_scale.normal_(0.0, 0.5)
        model.head.r2scan.static.networks["teacher_composition"][-1].bias.fill_(0.3)
    return model


def _static(model: ThermoModel, atoms: Atoms) -> torch.Tensor:
    return _encode(model, atoms).r2scan[:, -1]


def test_local_static_component_keeps_far_atoms(static_overlay: ThermoModel) -> None:
    local = _variant(static_overlay, r2scan_static_local=True)
    for atoms in (_ni(2), bulk("Au", "fcc", a=4.08, cubic=True)):
        close(_static(local, atoms), _static(static_overlay, atoms), rtol=1e-5, atol=1e-7)
    pure, dilute = _ni(4), _ni(4, solute=SI)
    far = _distances(dilute) > 3 * 2.6  # beyond the 3 passes of the 3 A test graph
    assert far.sum() > 20
    close(_static(local, dilute)[far], _static(local, pure)[far], rtol=1e-5, atol=1e-7)
    # The structure rule unmasks every Ni atom.
    assert not torch.allclose(_static(static_overlay, dilute)[far], _static(local, pure)[far], atol=1e-6)


def test_sphere_bound_keeps_bulk_static_energies(static_overlay: ThermoModel) -> None:
    """``r2scan_static_bound_sphere``: the soft bound acts on sphere means of the masked deviations."""

    atom = _variant(static_overlay, r2scan_static_local=True)
    sphere = _variant(static_overlay, r2scan_static_local=True, r2scan_static_bound_sphere=True)
    close(_static(sphere, _ni(2)), _static(static_overlay, _ni(2)), rtol=1e-5, atol=1e-7)
    # In the compound three passes leave (3/13)^3 = 1.2 % of the contrast between the sites.
    expected = _static(static_overlay, _au_ni3())
    change, atom_change = (_static(model, _au_ni3()) - expected for model in (sphere, atom))
    assert change.abs().max() < 0.2 * atom_change.abs().max()
    assert change.mean().abs() < 1e-6
    dilute = _ni(6, solute=SI)
    far = _distances(dilute) > 6 * 2.6  # 3 composition passes and 3 deviation passes
    assert far.any()
    close(_static(sphere, dilute)[far], _static(sphere, _ni(6))[far], rtol=1e-5, atol=1e-7)


def test_overlay_sphere_means_keep_bulk_phases() -> None:
    """``r2scan_local_means``: requests, B0 corrections and metal shifts averaged over spheres."""

    plain = _overlaid(_base())
    with torch.no_grad():  # requests and corrections that differ by element
        plain.head.r2scan.pressure_network[-1].weight.normal_(0.0, 2.0)
        plain.head.r2scan.eos_network[-1].weight.normal_(0.0, 2.0)
    means = _variant(plain, r2scan_local_means=True)
    atom = _variant(plain, r2scan_volume_local=True, r2scan_metal_local=True)
    sphere = _variant(atom, r2scan_local_means=True)
    for mode in (0, QUERY_MODE_QUANTUM_PHYSICAL):
        expected = _gibbs(plain, _au_ni3(), mode, "r2scan")
        close(_gibbs(means, _au_ni3(), mode, "r2scan"), expected, rtol=1e-5, atol=1e-6)
        change, atom_change = (_gibbs(model, _au_ni3(), mode, "r2scan") - expected for model in (sphere, atom))
        assert change.abs() < 0.1 * atom_change.abs()
    dilute = _ni(6, solute=AU)
    far = _distances(dilute) > 3 * 2.6 + 0.5
    shifts = [_level(sphere, atoms).atom_pressure_shift[far] for atoms in (dilute, _ni(6))]
    close(*shifts, rtol=1e-5, atol=1e-6)


def _plus_u(model: ThermoModel, atoms: Atoms) -> torch.Tensor:
    """The +U part of each atom's static energy with all +U constants at -3 eV."""

    model = _variant(model)
    offsets = model.head.r2scan.static.hubbard_offset_eV
    values = []
    with torch.no_grad():
        for value in (-3.0, 0.0):
            offsets.fill_(value)
            values.append(_static(model, atoms))
    return (values[0] - values[1]).double()


def test_hubbard_fraction_fades_plus_u(static_overlay: ThermoModel) -> None:
    """``r2scan_static_hubbard_fraction`` (x0): +U grows with the O + F fraction x of the sphere, up to x0."""

    local = {"r2scan_static_local": True}
    fraction = _variant(static_overlay, **local, r2scan_static_hubbard_fraction=0.4)
    assert (_plus_u(static_overlay, _nio()) - _plus_u(fraction, _nio())).abs().max() < 1e-3  # x = 1/2
    dilute = _ni(4, solute=O)
    share = _plus_u(fraction, dilute)
    assert -3.0 / 0.4 - 0.5 < share.sum() < 0.0  # at most U / x0 per O atom
    assert share[_distances(dilute) > 3 * 2.6 + 0.5].abs().max() < 1e-4


def test_hubbard_start_and_nonmetal_gate(static_overlay: ThermoModel) -> None:
    """No +U below ``fraction_start``, and a gate that opens between the nonmetal fractions 0.03 and 0.15."""

    options = {
        "r2scan_static_local": True,
        "r2scan_static_hubbard_fraction": 0.05,
        "r2scan_static_hubbard_fraction_start": 0.02,
    }
    gated = _variant(
        static_overlay, **options, r2scan_static_hubbard_nonmetal_start=0.03, r2scan_static_hubbard_nonmetal_end=0.15
    )
    close(_plus_u(gated, _nio()), _plus_u(static_overlay, _nio()), rtol=0.0, atol=1e-5)
    dilute = _ni(4, solute=O)  # one O in 256 sites
    assert _plus_u(gated, dilute).abs().max() < 1e-6
    assert _plus_u(_variant(static_overlay, **options), dilute).sum() < -1.0
    sulfide = bulk("NiS", "rocksalt", a=5.2, cubic=True)  # Ni 0-3, S 4-7
    low, high = sulfide.repeat((2, 2, 2)), sulfide.copy()
    low.numbers[4] = high.numbers[4] = O
    assert _plus_u(gated, low).abs().max() < 1e-6  # x = 1/64
    nickel = _plus_u(gated, high)[torch.as_tensor(high.numbers == 28)]  # x = 1/8
    close(nickel, torch.full_like(nickel, -3.0), rtol=0.0, atol=1e-4)
    suboxide = _ni(2)
    suboxide.numbers[[0, 13, 26]] = O  # nonmetal fraction 3/32
    share = _plus_u(gated, suboxide)[torch.as_tensor(suboxide.numbers == 28)].mean() / -3.0
    assert 0.2 < share < 0.9


def test_sphere_means_bound_the_volume_part_at_the_softest_atom() -> None:
    """The smallest B0 / B' of the sphere bounds a shift, as in the structure rule.  The atom rule uses its own."""

    plain = _overlaid(_base())
    with torch.no_grad():  # requests far beyond the bounds, no B0 correction
        for network, bias in ((plain.head.r2scan.pressure_network, -40.0), (plain.head.r2scan.eos_network, 0.0)):
            network[-1].weight.zero_()
            network[-1].bias.fill_(bias)
    structure = _level(plain, _au_ni3()).pressure_shift
    atom = _variant(plain, r2scan_volume_local=True)
    sphere = _variant(atom, r2scan_local_means=True)
    shift = _level(sphere, _au_ni3()).atom_pressure_shift
    spread = (_level(atom, _au_ni3()).atom_pressure_shift - structure).abs().max()
    assert structure.shape == (1,) and shift.shape == (32,)
    assert spread > 1e-3 and (shift - structure).abs().max() < 1e-3 * spread + 1e-6
    softness = plain.head._softness(_encode(plain, _au_ni3())._replace(r2scan=None))
    assert shift.min() >= -0.5 * softness.min() * (1.0 + 1e-5)


def test_local_volume_part_is_maxwell_consistent() -> None:
    plain = _overlaid(_base())
    local = _variant(plain, r2scan_volume_local=True)
    for mode in (0, QUERY_MODE_QUANTUM_PHYSICAL):
        close(_gibbs(local, _ni(2), mode, "r2scan"), _gibbs(plain, _ni(2), mode, "r2scan"), rtol=1e-5, atol=1e-6)
    dilute = _ni(3, solute=AU)
    level = _level(local, dilute)
    assert level.pressure_shift is None and level.atom_pressure_shift.shape == (len(dilute),)
    far = _distances(dilute) > 3.0
    close(level.atom_pressure_shift[far], _level(local, _ni(3)).atom_pressure_shift[far], rtol=1e-5, atol=1e-6)
    # An experimental adapter with atom pressure shifts of its own on top of the level.
    stacked = _variant(
        local,
        strict=False,
        experimental_pressure_shift=True,
        experimental_electronic=True,
        experimental_local_rules=True,
        experimental_local_request="atom",
    )
    with torch.no_grad():
        for parameter in stacked.head.experimental.networks["thermal"][-1].parameters():
            parameter.normal_(0.0, 0.3)
    dt, dp = 0.5, 0.01
    t = torch.tensor([700.0, 700.0 + dt, 700.0 - dt, 700.0, 700.0])
    p = torch.tensor([1.0, 1.0, 1.0, 1.0 + dp, 1.0 - dp])
    graphs = torch.zeros(5, dtype=torch.long)
    for model, mode, coefficients in (
        (local, QUERY_MODE_QUANTUM_PHYSICAL, level),
        (stacked, QUERY_MODE_EXPERIMENTAL, _encode(stacked, dilute)),
    ):
        with torch.no_grad():
            out = model.evaluate(coefficients, t, p, graphs, graphs + mode)
        g = out.gibbs_residual_eV_per_atom.double()
        entropy, volume = -(g[1] - g[2]) / (2 * dt), (g[3] - g[4]) / (2 * dp * GPA_A3_TO_EV)
        assert float(entropy) == pytest.approx(float(out.entropy_eV_per_atom_K[0]), rel=2e-3, abs=2e-7)
        assert float(volume) == pytest.approx(float(out.volume_A3_per_atom[0]), rel=2e-3)


# --------------------------------------------------------------------------------- the adapter fit on a local level

LOCAL_LEVEL = {
    "instability_gate_local": True,
    "r2scan_metal_local": True,
    "r2scan_volume_local": True,
    "r2scan_local_means": True,
}


def test_teacher_set_takes_the_local_level_from_the_cache_graphs(tmp_path: Path) -> None:
    """The stored adapter inputs hold no graphs, so the local level is computed from the graphs of the cache."""

    base = _base()
    local = _variant(_overlaid(base), **LOCAL_LEVEL)
    structures = [_ni(2, solute=SI), _nio(), _ni(1), bulk("Fe", "bcc", a=2.87, cubic=True)]
    teacher, sources = cache_teacher(tmp_path, base, structures, {"rank-0/chunk-0": [0, 1], "rank-0/chunk-1": [2, 3]})
    teacher.r2scan, teacher.level_pending = None, True  # as the constructor leaves it for this level
    with pytest.raises(ValueError, match="call set_neighborhood_inputs first"):
        teacher.batch(np.array([0]))
    sources = {name: str(path) for name, path in sources.items()}
    report = teacher.set_neighborhood_inputs(local, local.config, sources=sources)
    assert report["max_dev_zero"] < 1e-4 and report["max_gate_offset_change"] > 1e-6
    _, coefficients, _, _ = teacher.batch(np.array([0, 3]))
    encoded = _encode(local, structures[0], structures[3])
    close(coefficients.r2scan, encoded.r2scan, rtol=1e-5, atol=1e-6)
    close(coefficients.zero_pressure, encoded.zero_pressure, rtol=1e-5, atol=1e-6)


def test_adapter_fit_trains_on_a_local_level(tmp_path: Path) -> None:
    """The stacked fit needs --local-rules, and the saved bundle reproduces the outputs seen in training."""

    base_dir, features, targets = write_inputs(tmp_path)
    base, _ = load_model_bundle(base_dir, backend="torch")
    gated_dir = save_model_bundle(tmp_path / "base-local", _variant(base, instability_gate_local=True))
    level = _variant(_overlaid(base), **LOCAL_LEVEL)
    overlay_dir = save_overlay(tmp_path / "overlay-local", level, "r2scan", base_bundle=gated_dir)
    common = f"""--base {overlay_dir} --stack-level r2scan --features {features} --targets {targets} --folds final
        --warmup 0 --lr 1e-2 --device cpu --threads 1 --seed 1 --save-adapter --width 8 --layers 1
        --terms pressure_shift,metal_offset --element-references --loss-terms cp,s,v --steps 3 --eval-steps 3""".split()
    with pytest.raises(ValueError, match="experimental_local_rules"):
        post.main([*common, "--out", str(tmp_path / "refused")])
    out = tmp_path / "run"
    assert post.main([*common, "--out", str(out), "--local-rules", "--local-request", "atom"]) == 0
    log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    losses = [record["loss"] for record in log if record.get("event") == "train"]
    assert losses and all(math.isfinite(value) for value in losses)
    payload = json.loads((out / "adapter_final" / "experimental_adapter.json").read_text())
    assert payload["base_overlay_sha256"] == overlay_digest(overlay_dir)

    loaded, _ = load_model_bundle(out / "adapter_final", backend="torch")
    assert loaded.config.instability_gate_local and loaded.config.r2scan_volume_local
    frozen, _ = load_model_bundle(overlay_dir, backend="torch")
    data = torch.load(features, weights_only=False)
    inputs = FrozenInputs(frozen, data, torch.device("cpu"), loaded.config)
    count = len(data["polymorph_id"])
    scalar, coefficients, numbers = inputs.subset(list(data["polymorph_id"]))
    batch = torch.repeat_interleave(torch.arange(count), data["node_ptr"].diff())
    graph = (data["atomic_numbers"].long(), data["edge_index"].long(), data["edge_vectors_A"], batch)
    graphs = torch.arange(count)
    modes = torch.full_like(graphs, QUERY_MODE_EXPERIMENTAL)
    queries = (torch.full((count,), 900.0), torch.zeros(count), graphs, modes)
    with torch.no_grad():
        raw = loaded.head.experimental_raw(scalar, coefficients, numbers)
        encoded = loaded.encode(data["embeddings"], *graph, reference_volume_A3=data["reference_volume_A3"])
        trained = loaded.evaluate(coefficients._replace(experimental=raw), *queries)
        inferred = loaded.evaluate(encoded, *queries)
    close(coefficients.r2scan, encoded.r2scan, rtol=1e-5, atol=1e-6)
    close(coefficients.zero_pressure, encoded.zero_pressure, rtol=1e-5, atol=1e-6)
    close(raw, encoded.experimental, rtol=1e-5, atol=1e-6)
    for value, expected in zip(trained, inferred, strict=True):
        if isinstance(value, torch.Tensor):
            close(value, expected, rtol=1e-5, atol=1e-6)


# ------------------------------------------------------------------------------------------------- UMA features


@pytest.mark.parametrize("form", ["shifted", "ratio"])
def test_smoothed_invariants_are_analytic_where_the_channels_vanish(form: str) -> None:
    """Norms ``sqrt(|h|^2 + e0^2) - e0`` ("shifted") or ``|h|^2 / sqrt(|h|^2 + e0^2)`` ("ratio") of l = 1 and l = 2."""

    e0 = 1.0e-2
    config = ModelConfig(trunk="esen", backend="torch")
    smooth = replace(config, uma_invariant_smoothing=e0, uma_invariant_smoothing_form=form)
    width = config.embedding_dim
    torch.manual_seed(3)
    embeddings = torch.randn(5, 9, width)
    plain, values = uma_invariants(embeddings, config), uma_invariants(embeddings, smooth)
    norms = [torch.linalg.vector_norm(embeddings[:, columns], dim=1) for columns in (slice(1, 4), slice(4, 9))]
    assert torch.equal(plain[:, width:], torch.cat(norms, dim=1))
    square = plain[:, width:].double().square()
    root = torch.sqrt(square + e0**2)
    assert torch.equal(values[:, :width], plain[:, :width])  # l = 0
    close(values[:, width:].double(), root - e0 if form == "shifted" else square / root, rtol=1e-6, atol=1e-9)
    # A perturbation t of vanishing channels: even and quadratic in t, linear for the plain norm.
    direction = torch.randn(1, 9, width)
    direction[:, 0] = 0.0

    def response(options: ModelConfig, t: float) -> float:
        return float(uma_invariants(t * direction, options)[:, width:].double().sum())

    assert response(smooth, 1.0e-6) == pytest.approx(response(smooth, -1.0e-6), rel=1e-4)
    assert response(smooth, 2.0e-6) == pytest.approx(4.0 * response(smooth, 1.0e-6), rel=1e-3)
    assert response(config, 2.0e-6) == pytest.approx(2.0 * response(config, 1.0e-6), rel=1e-4)
    # e0 of the l = 1 norms alone
    only_l2 = uma_invariants(embeddings, replace(smooth, uma_invariant_smoothing_l1=0.0))
    assert torch.equal(only_l2, torch.cat((plain[:, : 2 * width], values[:, 2 * width :]), dim=1))
    only_l1 = uma_invariants(
        embeddings, replace(smooth, uma_invariant_smoothing=0.0, uma_invariant_smoothing_l1=e0)
    )
    assert torch.equal(only_l1, torch.cat((values[:, : 2 * width], plain[:, 2 * width :]), dim=1))


def test_block_features_are_rounded_to_float16_unless_asked() -> None:
    foundation, structures = FakeUMA(), crystals()
    rounded = extract_features(foundation, structures, TOY_SPEC)
    full = extract_features(foundation, structures, TOY_SPEC, layer_dtype=torch.float32)
    assert torch.equal(rounded.embeddings[:, :, :128], full.embeddings[:, :, :128])
    assert torch.equal(rounded.embeddings[:, :4, 128:], full.embeddings[:, :4, 128:].half().float())
    assert not torch.equal(rounded.embeddings, full.embeddings)
    predictor = ThermoPredictor(toy_members(1)[0], foundation, device="cpu", metadata={})
    assert torch.equal(predictor.features(structures).embeddings, rounded.embeddings)
    predictor.block_features_dtype = torch.float32
    assert torch.equal(predictor.features(structures).embeddings, full.embeddings)
