"""The fit tools of the r2SCAN level (tips.fit.level): the composition level of pet-omatpes-l, the metal table and its
element anchors, and the teacher term of the calibrators."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from ase.build import bulk
from ase.neighborlist import neighbor_list
from test_experimental import _base_config

from tips.fit.level import fit_metal_shift
from tips.fit.level.assemble_level import set_metal_shift
from tips.fit.level.calibrate import teacher_tables
from tips.fit.level.labels import HARMONIC, PET, UMA, LabelSet, interpolate_grid
from tips.model import ThermoModel, local_pooling
from tips.uncertainty import GAUSSIAN_Z, IntervalCalibrator, calibrated_interval, teacher_group

TEMPS = (100.0, 300.0, 1000.0)


# ------------------------------------------------------------------------------------------------ composition level
GRID = np.arange(50.0, 2050.0, 50.0)


def _harmonic_set(root: Path, rng: np.random.Generator) -> pd.DataFrame:
    """A label set with both teachers: TiO (uma-routed, train polymorphs a1 and a2, a3 pet-unstable, test polymorph a4),
    Al (b1, b2, pet-routed) and FeO (c1, uma-routed, pet-unstable)."""

    rows = [("a1", "8:0.5000 22:0.5000", UMA, "train", True), ("a2", "8:0.5000 22:0.5000", UMA, "train", True),
            ("a3", "8:0.5000 22:0.5000", UMA, "train", False), ("a4", "8:0.5000 22:0.5000", UMA, "test", True),
            ("b1", "13:1.0000", PET, "train", True), ("b2", "13:1.0000", PET, "train", True),
            ("c1", "8:0.4000 26:0.6000", UMA, "train", False)]
    n = len(rows)
    lab = pd.DataFrame({"material_id": [r[0] for r in rows], "comp_key": [r[1] for r in rows],
                        "teacher": [r[2] for r in rows], "split": [r[3] for r in rows]})
    pet_stable = np.array([r[4] for r in rows])
    arrays = {}
    for key in ("S_eV_K", "Cv_eV_K", "F_eV"):
        pbe = rng.normal(0.0, 1e-3, (n, len(GRID)))
        uma = pbe + rng.normal(2e-4, 1e-4, (n, len(GRID)))
        pet = pbe + rng.normal(-2e-4, 1e-4, (n, len(GRID)))
        pet[~pet_stable] = np.nan
        routed = np.where(lab.teacher.eq(PET).to_numpy()[:, None], pet, uma)
        arrays.update({f"pbe_{key}": pbe, f"pet_{key}": pet, f"uma_{key}": uma, f"r2_{key}": routed})
    for side, shift in (("pbe", 0.0), ("pet", -0.004), ("uma", 0.006)):
        lab[f"{side}_zpe_eV"] = 0.05 + shift + rng.normal(0.0, 1e-3, n)
        lab[f"{side}_volume_A3_per_atom"] = 12.0 * np.exp(rng.normal(0.0, 0.01, n) + (0.0 if side == "pbe" else -0.03))
        lab[f"{side}_log_energy"] = rng.normal(0.0, 0.01, n)
        lab[f"{side}_ok"] = True
        lab[f"{side}_stable"] = True
        lab[f"{side}_teacher_valid"] = True
    lab.loc[~pet_stable, "pet_stable"] = False
    lab.loc[~pet_stable, "pet_zpe_eV"] = np.nan
    lab.loc[lab.material_id.eq("c1"), "pet_ok"] = False
    routed = lab.teacher.eq(PET).to_numpy()
    for c in ("zpe_eV", "volume_A3_per_atom", "log_energy", "ok", "stable", "teacher_valid"):
        lab[f"r2_{c}"] = np.where(routed, lab[f"pet_{c}"], lab[f"uma_{c}"])
    (root / "arrays").mkdir(parents=True)
    np.save(root / "arrays" / "T_K.npy", GRID)
    for name, values in arrays.items():
        np.save(root / "arrays" / f"{name}.npy", values.astype(np.float32))
    lab.to_parquet(root / "labels.parquet", index=False)
    return lab.set_index("material_id")


def test_composition_level_combines_polymorph_differences_with_pets_mean(tmp_path: Path) -> None:
    lab = _harmonic_set(tmp_path, np.random.default_rng(0))
    labels = LabelSet(tmp_path)
    stored = labels.differences("r2", "pbe", TEMPS)
    targets, record = labels.targets(TEMPS)
    a1, a2, a3, a4, b1, b2, c1 = range(7)
    for name, (key, scale) in HARMONIC.items():
        teacher, pbe = (np.load(tmp_path / "arrays" / f"{s}_{key}.npy").astype(np.float64) for s in ("pet", "pbe"))
        new, old, pet = targets[name], stored[name], interpolate_grid((teacher - pbe) * scale, GRID, TEMPS)
        np.testing.assert_allclose(new[a1] - new[a2], old[a1] - old[a2], atol=1e-9)
        np.testing.assert_allclose(new[a3] - new[a1], old[a3] - old[a1], atol=1e-9)  # a3 has no pet label
        np.testing.assert_allclose((new[a1] + new[a2]) / 2, (pet[a1] + pet[a2]) / 2, atol=1e-9)
        np.testing.assert_allclose(new[a4], pet[a4], atol=1e-9)  # alone in its split
        np.testing.assert_array_equal(new[[b1, b2]], old[[b1, b2]])  # labeled by pet
        assert np.isnan(new[c1]).all()  # no polymorph with both labels
    zpe = (lab.pet_zpe_eV - lab.pbe_zpe_eV).to_numpy() * 1000.0
    np.testing.assert_allclose(targets["dZPE"][[a1, a2]].mean(), zpe[[a1, a2]].mean())
    lnv = np.log(lab.pet_volume_A3_per_atom / lab.pbe_volume_A3_per_atom).to_numpy()
    np.testing.assert_allclose(targets["dlnV"][[a1, a2, a3]].mean(), lnv[[a1, a2, a3]].mean())  # a3 relaxed with pet
    np.testing.assert_allclose(targets["dlnV"][a4], lnv[a4])
    assert np.isnan(targets["dlnV"][c1]) and targets["dlnV"][b1] == stored["dlnV"][b1]
    assert record == {"other_teacher": 5, "spectral": {"pairs": 3, "without_offset": 1},
                      "volume": {"pairs": 4, "without_offset": 1}}


def test_label_set_follows_the_given_ids(tmp_path: Path) -> None:
    _harmonic_set(tmp_path, np.random.default_rng(1))
    whole, labels = LabelSet(tmp_path), LabelSet(tmp_path, ["b1", "none", "a1"])
    values = labels.values("pet", "F_eV")
    np.testing.assert_array_equal(values[[0, 2]], whole.values("pet", "F_eV")[[4, 0]])
    assert np.isnan(values[1]).all() and labels.volume_rows().tolist() == [True, False, True]


# ------------------------------------------------------------------------------------------------ metal table
def _metal_set(root: Path) -> None:
    """pet-side labels of all-metal compositions: Al (two train polymorphs), Cu (one validation, one test), no elemental
    Au, and alloys in every split."""

    rows = [("al1", "13:1.0000", "train", 0.010), ("al2", "13:1.0000", "train", 0.014),
            ("cu1", "29:1.0000", "validation", 0.020), ("cu2", "29:1.0000", "test", 0.030),
            ("x1", "13:0.5000 29:0.5000", "train", 0.019), ("x2", "13:0.2500 29:0.7500", "train", 0.022),
            ("x3", "13:0.5000 79:0.5000", "train", 0.035), ("x4", "29:0.5000 79:0.5000", "train", 0.041),
            ("x5", "13:0.7500 79:0.2500", "train", 0.025), ("x6", "29:0.2500 79:0.7500", "train", 0.052),
            ("t1", "13:0.5000 29:0.5000", "test", 0.018), ("t2", "29:0.5000 79:0.5000", "test", 0.043),
            ("t3", "13:0.2500 79:0.7500", "test", 0.047), ("v1", "13:0.5000 79:0.5000", "validation", 0.034)]
    lab = pd.DataFrame({"material_id": [r[0] for r in rows], "comp_key": [r[1] for r in rows],
                        "split": [r[2] for r in rows]})
    lab["pbe_log_energy"] = 0.0
    lab["pet_log_energy"] = [r[3] for r in rows]
    lab["pbe_volume_A3_per_atom"], lab["pet_volume_A3_per_atom"] = 15.0, 14.7
    for side in ("pet", "pbe"):
        lab[f"{side}_ok"], lab[f"{side}_stable"], lab[f"{side}_teacher_valid"] = True, True, True
    lab["pbe_gruneisen"] = 2.0
    (root / "arrays").mkdir(parents=True)
    np.save(root / "arrays" / "T_K.npy", GRID)
    lab.to_parquet(root / "labels.parquet", index=False)


def test_metal_table_and_element_anchors(tmp_path: Path) -> None:
    """The change of ln(phonon energy) at the PBE cell: the label plus gamma ln(V_pet / V_pbe)."""

    _metal_set(tmp_path / "labels")
    out = tmp_path / "table.json"
    assert fit_metal_shift.main(["--labels", str(tmp_path / "labels"), "--out", str(out)]) == 0
    result, cell = json.loads(out.read_text()), 2.0 * np.log(14.7 / 15.0)
    assert result["errors"]["train"]["materials"] == 8
    assert all(result["table"][z] == pytest.approx(v + cell, abs=4e-3) for z, v in (("13", 0.012), ("29", 0.026),
                                                                                 ("79", 0.058)))
    # the mean of Al's train polymorphs, Cu's validation polymorph without its test one, and none for Au
    assert result["anchors"] == {"13": pytest.approx(0.012 + cell), "29": pytest.approx(0.020 + cell)}


def test_metal_table_fit_recovers_the_table() -> None:
    """The Huber weights keep an outlier from moving the table, and the ridge pulls it toward zero."""

    rng = np.random.default_rng(0)
    truth = np.array([-0.1, 0.05, 0.2, -0.03])
    X = rng.dirichlet(np.ones(4), size=400)
    y = X @ truth + rng.normal(0.0, 0.005, 400)
    y[7] += 3.0
    coef = fit_metal_shift.fit_table(X, y, 0.02, ridge=0.0)
    np.testing.assert_allclose(coef, truth, atol=0.01)
    assert np.abs(fit_metal_shift.fit_table(X, y, 0.02, ridge=10.0)).max() < np.abs(coef).max() / 5.0


# ------------------------------------------------------------------------------------------------ metal anchors
def _metal_config(**overrides):
    return _base_config(**{"r2scan_overlay": True, "r2scan_pressure_shift": True, "r2scan_metal_local": True,
                           "r2scan_metal_rule": "composition", "r2scan_metal_gate": "spectral", **overrides})


def _anchor_model(exponent: float) -> ThermoModel:
    return ThermoModel(_metal_config(r2scan_metal_spectral="composition", r2scan_local_means=True,
                                     r2scan_local_passes=6, r2scan_metal_anchor=exponent)).eval()


def _anchor_values(model: ThermoModel, atoms) -> np.ndarray:
    """ThermodynamicHead.metal_anchor_blend per atom of one structure."""

    i, j, d = neighbor_list("ijD", atoms, model.config.cutoff_A)
    pooling = local_pooling(torch.as_tensor(np.stack((j, i)), dtype=torch.long),
                            torch.as_tensor(-d, dtype=torch.float32), model.config.cutoff_A)
    numbers = torch.as_tensor(atoms.numbers, dtype=torch.long)
    table = model.head.r2scan.metal_element_shift.index_select(0, numbers)
    with torch.no_grad():
        return model.head.metal_anchor_blend(table, numbers, pooling).double().numpy()


def test_metal_anchor_blend_takes_the_anchor_in_elements_and_fades_in_alloys() -> None:
    """t + f^n (a - t), f the fraction of the atom's own element around it: 1 in elements, 1/2 in a B2 alloy."""

    model = _anchor_model(8.0)
    with torch.no_grad():
        model.head.r2scan.metal_element_shift[[13, 29, 49, 50]] = torch.tensor([0.02, -0.04, -0.02, 0.01])
        model.head.r2scan.metal_anchor_offset[[13, 49, 50]] = torch.tensor([0.01, -0.15, 0.12])  # a - t; Cu: none
    for atoms in (bulk("Al", "fcc", a=4.05, cubic=True), bulk("Al", "bcc", a=3.24, cubic=True).repeat((2, 1, 1)),
                  bulk("Al", "hcp", a=2.86, c=4.67)):
        np.testing.assert_allclose(_anchor_values(model, atoms), 0.03, rtol=0, atol=1e-7)
    b2 = _anchor_values(model, bulk("InSn", "cesiumchloride", a=3.6))
    np.testing.assert_allclose(b2, [-0.02 + 0.5**8 * (-0.17 + 0.02), 0.01 + 0.5**8 * (0.13 - 0.01)], atol=2e-5)
    assert _anchor_values(model, bulk("CuAl", "cesiumchloride", a=2.99))[0] == pytest.approx(-0.04)
    host = bulk("Al", "fcc", a=4.05, cubic=True).repeat((4, 4, 4))
    host.numbers[0] = 29  # one Cu in 256 sites
    values = _anchor_values(model, host)
    assert values[0] == pytest.approx(-0.04)
    distance = host.get_distances(0, range(1, len(host)), mic=True)
    al = values[1:]
    assert ((al > 0.02) & (al <= 0.03 + 1e-9)).all()
    assert al[distance < 3.0].max() < al[distance > 7.0].min()  # nearer the solute, nearer the table
    steeper = _anchor_model(16.0)
    steeper.load_state_dict(model.state_dict())
    assert (_anchor_values(steeper, host)[1:] <= al + 1e-12).all()


def test_assembly_sets_the_metal_table_and_its_anchors() -> None:
    model = _anchor_model(8.0)
    set_metal_shift(model, {"13": 0.02, "19": 0.01}, {"13": 0.03})
    overlay = model.head.r2scan
    assert overlay.metal_element_shift[[13, 19]].tolist() == pytest.approx([0.02, 0.01])
    offset = overlay.metal_anchor_offset
    assert offset[13] == pytest.approx(0.01) and int((offset == 0).sum()) == offset.numel() - 1


# ------------------------------------------------------------------------------------------------ teacher term
def _calibrator_json(**extra) -> dict:
    return {"method": "scale", "levels": [0.68, 0.95], "knots_spread": {"0.68": [1.0], "0.95": [1.0]},
            "knots_width": {"0.68": [1.0], "0.95": [2.0]}, "factor": {"0.68": 1.0, "0.95": 1.0}, **extra}


def test_teacher_group_from_the_composition() -> None:
    assert teacher_group([26, 26, 8, 8, 8]) == "oxide"
    assert teacher_group([58, 8, 8]) == "f-electron" and teacher_group([92]) == "f-electron"
    assert teacher_group([57, 8]) == "oxide"  # La holds no f electron
    assert teacher_group([29]) == "element" and teacher_group([29, 30]) == "intermetallic"
    assert teacher_group([11, 17]) == "halide" and teacher_group([22, 6]) == "other"


def test_teacher_table_adds_one_teachers_sigma_in_quadrature() -> None:
    """sigma per group (unknown groups: pooled) is linear in T between the nodes, constant below and extrapolated with a
    rising slope above; V's is relative to the predicted volume."""

    g = IntervalCalibrator.from_json(_calibrator_json(teacher={
        "kind": "absolute", "temperature_K": [300.0, 1000.0, 1500.0],
        "sigma": {"all": [1.0, 2.0, 3.0], "oxide": [0.5, 1.0, 2.0]}}))
    groups = np.array(["oxide", "oxide", "oxide", "oxide", "halide"], dtype=object)
    temperature = np.array([100.0, 650.0, 1500.0, 2000.0, 1000.0])
    sigma = g.teacher_sigma(groups, temperature)
    assert np.allclose(sigma, [0.5, 0.75, 2.0, 2.0 + (1.0 / 500.0) * 500.0, 2.0])
    spread = np.ones(5)
    width = g.half_width(spread, 0.95, temperature=temperature, group=groups)
    assert np.allclose(width, np.sqrt(2.0**2 + (GAUSSIAN_Z[0.95] * sigma) ** 2))
    v = IntervalCalibrator.from_json(_calibrator_json(teacher={"kind": "relative", "sigma": {"all": [0.01]}}))
    mean = np.array([20.0, 10.0])
    bounds = calibrated_interval({"r2scan_V": v}, "quantum_harmonic", "volume_A3_per_atom", mean, np.ones(2),
                                 temperature_K=300.0, pressure_GPa=0.0, theory_level="r2scan",
                                 teacher_group=np.array(["oxide", "element"], dtype=object))
    half = mean - bounds["lo95"]
    assert np.allclose(half, np.sqrt(4.0 + (GAUSSIAN_Z[0.95] * 0.01 * mean) ** 2))


def test_teacher_tables_hold_half_the_variance_between_the_teachers(tmp_path: Path) -> None:
    """A group with fewer than 30 pairs takes the pooled value. Structures without a stable label of both teachers do
    not count."""

    rng, n = np.random.default_rng(0), 100
    oxide = np.arange(n) < 80
    noise = rng.normal(0.0, np.where(oxide, 1.0, 3.0))
    table = pd.DataFrame({"material_id": [f"m{k}" for k in range(n)],
                          "comp_key": np.where(oxide, "8:0.5000 22:0.5000", "13:1.0000")})
    for side, sign in (("pet", 0.5), ("uma", -0.5)):
        for flag in ("ok", "stable", "teacher_valid"):
            table[f"{side}_{flag}"] = True
        table[f"{side}_volume_A3_per_atom"] = 12.0 * np.exp(sign * 0.01 * noise)
        values = np.repeat(sign * 1e-3 * noise[:, None], len(GRID), axis=1)
        (tmp_path / "arrays").mkdir(exist_ok=True)
        np.save(tmp_path / "arrays" / f"{side}_F_eV.npy", values)
        np.save(tmp_path / "arrays" / f"{side}_S_eV_K.npy", values)
    table.loc[0, "uma_stable"] = False
    np.save(tmp_path / "arrays" / "T_K.npy", GRID)
    table.to_parquet(tmp_path / "labels.parquet")
    tables = teacher_tables(LabelSet(tmp_path))
    g, s, v = (tables[q] for q in ("G", "S", "V"))
    assert g["temperature_K"] == [300.0, 1000.0, 1500.0] and s["temperature_K"] == [] and v["kind"] == "relative"
    assert g["pairs"]["all"] == 99 and g["pairs"]["oxide"] == 79
    assert "element" in g["fallback"] and g["sigma"]["element"] == g["sigma"]["all"]

    def spread(x: np.ndarray) -> float:
        return float(1.4826 * np.median(np.abs(x - np.median(x))) / np.sqrt(2.0))

    assert g["sigma"]["oxide"] == pytest.approx([spread(noise[1:80])] * 3)
    assert v["sigma"]["oxide"] == pytest.approx([0.01 * spread(noise[1:80])])
    calibrator = IntervalCalibrator.from_json(_calibrator_json(teacher=g))
    assert calibrator.teacher_sigma(np.array(["oxide"], dtype=object), np.array([300.0]))[0] == g["sigma"]["oxide"][0]
