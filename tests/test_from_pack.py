"""The stages of tips.fit.cache.from_pack on a synthetic data pack of three materials."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from ase.build import bulk

from tips import catalog
from tips.data import CachedQHADataset
from tips.fit.cache.files import sha256_file
from tips.fit.cache.from_pack import build_cache, build_labels, build_r2scan, finalize
from tips.fit.cache.pack_stages import folder as F
from tips.fit.cache.pack_stages.cache import (
    PackStructures,
    write_cache_chunk,
    write_sidecar_chunk,
)

QHA_GRID = np.arange(0.0, 4000.0 + 2.5, 5.0)
R2SCAN_GRID = np.arange(5.0, 4000.0 + 2.5, 5.0)
SPECTRAL_GRID = np.asarray([50.0, 100.0, 200.0, 300.0])


def _write(table, root, part, temperatures_K=None):
    """Write a table of the pack, with the temperature grid in the metadata."""

    path = root / F._PARTS[part]
    path.parent.mkdir(parents=True, exist_ok=True)
    if temperatures_K is not None:
        table = table.replace_schema_metadata({b"temperatures_K": ",".join(f"{t:g}" for t in temperatures_K).encode()})
    pq.write_table(table, path)


def _fixed(values, value_type=None):
    values = np.ascontiguousarray(values)
    return pa.FixedSizeListArray.from_arrays(pa.array(values.reshape(-1), type=value_type), values.shape[1])


def _ragged(values, offsets, value_type=None):
    return pa.ListArray.from_arrays(pa.array(np.asarray(offsets, dtype=np.int32)), pa.array(values, type=value_type))


def _manifest(root):
    """The manifest with the sha256 of every file."""

    files = sorted(p for p in root.rglob("*") if p.is_file())
    entries = [{"path": p.relative_to(root).as_posix(), "sha256": sha256_file(p)} for p in files]
    (root / "manifest.json").write_text(json.dumps({"schema_version": 1, "files": entries}))


# mp-1 has QHA nodes around zero strain, mp-10 only MD labels, and mp-2 QHA nodes at compression only. "mp-10" would
# read as "mp-1" if ids were cut to the width of the shorter ones.
IDS = ["mp-1", "mp-10", "mp-2"]
SPLITS = ["train", "test", "validation"]
NODES = {"mp-1": (np.array([-0.02, -0.01, 0.0, 0.01]), 11.8), "mp-2": (np.array([-0.06, -0.05, -0.04, -0.03]), 22.4)}


def _structures():
    atoms = [bulk("Cu", "fcc", a=3.61), bulk("Si", "diamond", a=5.43), bulk("NaCl", "rocksalt", a=5.64)]
    numbers = [a.numbers.astype(np.uint8) for a in atoms]
    ptr = np.concatenate([[0], np.cumsum([len(a) for a in atoms])])
    return atoms, pa.table({
        "material_id": IDS,
        "split": SPLITS,
        "cluster_id": ["mp-1", "mp-2", "mp-2"],
        "cluster_size": pa.array([1, 2, 2], pa.int32()),
        "distance_to_representative": [0.0, 0.1, 0.0],
        "atomic_numbers": _ragged(np.concatenate(numbers), ptr, pa.uint8()),
        "positions_A": _ragged(np.concatenate([a.positions.reshape(-1) for a in atoms]), ptr * 3),
        "cell_A": _fixed(np.stack([a.cell.array.reshape(9) for a in atoms])),
        "pbc": _fixed(np.ones((3, 3), bool)),
        "has_qha": [True, False, True],
    })


def _nodes():
    grid = QHA_GRID
    rows = {name: [] for name in ("material_id", "node", "linear_strain", "volume_A3_per_atom",
                                  "static_energy_eV_per_atom", "static_pressure_GPa", "minimum_frequency_THz")}
    free, entropy = [], []
    for material, (strains, v0) in NODES.items():
        volumes = v0 * (1.0 + strains) ** 3
        for k, (strain, volume) in enumerate(zip(strains, volumes, strict=True)):
            rows["material_id"].append(material)
            rows["node"].append(k)
            rows["linear_strain"].append(float(strain))
            rows["volume_A3_per_atom"].append(float(volume))
            rows["static_energy_eV_per_atom"].append(-3.7 + 0.004 * (volume - v0) ** 2 + 1e-9 * k)
            rows["static_pressure_GPa"].append(-1.3 * (volume - v0))
            rows["minimum_frequency_THz"].append(1.0)
            theta = 300.0 * (v0 / volume) ** 1.5
            free.append(0.0322 - 2.5e-4 * grid * np.log1p(grid / theta) * (1 + 1e-3 * k) + 1e-7 / 3)
            entropy.append(2.5e-4 * np.log1p(grid / theta) + 1e-9 / 3)
    table = pa.table({**{k: v for k, v in rows.items() if k != "node"},
                      "node": pa.array(rows["node"], pa.int16()),
                      "f_vib_eV_per_atom": _fixed(np.stack(free).astype(np.float32)),
                      "entropy_eV_per_atom_K": _fixed(np.stack(entropy).astype(np.float32))})
    return table.select(["material_id", "node", *[c for c in table.column_names if c not in ("material_id", "node")]])


def _materials():
    return pa.table({
        "material_id": IDS,
        "has_qha": [True, False, True],
        "fit_domain": pa.array(["centre", None, "off-centre"], pa.string()),
        "node_count": pa.array([4, 0, 4], pa.int16()),
        "reference_energy_eV_per_atom": [-3.7, -5.4, -3.69],  # mp-2 has no node at zero strain
        "center_class": ["stable", "unresolved", "unresolved"],
        "lowest_frequency_THz": [1.2, np.nan, -0.8],
        "melting_estimate_K": pa.array([1357.0, 1687.0, 1074.0], pa.float32()),
        "cold_volume_A3_per_atom": [11.8, np.nan, np.nan],
        "cold_bulk_modulus_GPa": [140.0, np.nan, np.nan],
        "cold_bulk_derivative": [5.0, np.nan, np.nan],
        "cold_eos_valid": [True, False, False],
        "compression_termination_GPa": pa.array([None, None, 12.5], pa.float64()),
        "md_upweighted": [False, True, True],
    })


def _write_pack(root):
    _, structures = _structures()
    _write(structures, root, "training/structures")
    _write(_materials(), root, "training/qha/materials")
    _write(_nodes(), root, "training/qha/nodes",
           temperatures_K=QHA_GRID)
    _write(pa.table({"material_id": ["mp-1", "mp-1", "mp-10"], "pressure_GPa": [0.1, 5.0, 0.0],
                     "volume_A3_per_atom": [11.8, 11.4, 20.0], "enthalpy_eV_per_atom": [0.0, 0.3, 0.0]}),
           root, "training/qha/static_nodes")
    _write(pa.table({
        "material_id": ["mp-1", "mp-2"], "pressure_GPa": [0.1, 3.0], "volume_A3_per_atom": [11.8, 21.0],
        "center": [True, False], "log_phonon_energy": [-4.0, -4.2], "mean_phonon_energy_eV": [0.02, 0.015],
        "mean_square_phonon_energy_eV2": [5e-4, 3e-4],
        "entropy_eV_per_atom_K": _fixed(np.array([[1e-4, 2e-4, 3e-4, 4e-4], [2e-4, 3e-4, 4e-4, 5e-4]])),
    }), root, "training/qha/spectral_nodes",
           temperatures_K=SPECTRAL_GRID)
    _write(pa.table({"a": ["mp-1"], "b": ["mp-2"], "near_degeneracy_meV": [3.0],
                     "valid_temperatures": pa.array([400], pa.int32())}),
           root, "training/qha/polymorph_pairs")
    states = pa.table({
        "material_id": ["mp-10", "mp-1", "mp-10", "mp-2"], "temperature_K": [300.0, 500.0, 900.0, 300.0],
        "pressure_GPa": [0.0, 0.0, 5.0, 0.0], "g_eV_per_atom": [-5.5, -3.8, -5.6, -3.75],
        "g_se_eV_per_atom": [1e-4] * 4, "v_A3_per_atom": [20.1, 12.0, 19.6, 22.5], "multi_state": [False] * 4,
        "split": ["test", "train", "test", "validation"], "weight": [1.0, 1.0, 0.5, 1.0],
    })
    _write(states, root, "training/md/states")
    _write(pa.table({"material_id": ["mp-10"], "temperature_K": [900.0], "pressure_GPa": [5.0],
                     "dg_eV_per_atom": [0.1], "dg_se_eV_per_atom": [1e-4], "v0_A3_per_atom": [20.1],
                     "v_A3_per_atom": [19.6], "multi_state": [False], "split": ["test"], "weight": [1.0]}),
           root, "training/md/pressure_pairs")
    _write(pa.table({"a": ["mp-1", "mp-10"], "b": ["mp-2", "mp-2"], "temperature_K": [300.0, 300.0],
                     "pressure_GPa": [0.0, 0.0], "g_a_eV_per_atom": [-3.8, -3.75],
                     "g_b_eV_per_atom": [-3.75, -3.75], "weight": [1.0, 1.0]}),
           root, "training/md/polymorph_pairs")
    targets = pa.table({"row": pa.array(np.arange(4), pa.int64()), "material_id": states.column("material_id"),
                        "temperature_K": states.column("temperature_K"), "pressure_GPa": states.column("pressure_GPa"),
                        "target_eV_per_atom": [np.nan, -0.002, np.nan, 0.001]})
    _write(targets, root, "training/md/anharmonic_targets")
    _write(pa.table({"material_id": ["mp-1", "mp-10"],
                     "retention": ["always kept", "re-entrant (lost cold, kept hot)"]}),
           root, "training/md/retention")
    _write_r2scan(root)
    _manifest(root)


# Order of the r2SCAN labels. The teacher of mp-2 and mp-10 is uma-s-1p2p1-ft-r2scan, that of mp-1 pet-omatpes-l.
# mp-2 has harmonic rows of both teachers, mp-10 none.
R2_ORDER = ["mp-2", "mp-1", "mp-10"]
HARMONIC_ROWS = [("mp-1", "pet-omatpes-l"), ("mp-1", "uma-s-1p1"), ("mp-2", "pet-omatpes-l"), ("mp-2", "uma-s-1p1"),
                 ("mp-2", "uma-s-1p2p1-ft-r2scan")]


def _write_r2scan(root):
    grid = R2SCAN_GRID
    _write(pa.table({
        "material_id": R2_ORDER, "composition_key": ["11:0.5000 17:0.5000", "29:1.0000", "14:1.0000"],
        "chemical_class": ["halide", "element", "element"], "group": ["halide", "element", "element"],
        "element": [False, True, True], "magnetic": [False, False, False], "f_block": [False, False, False],
        "teacher": ["uma-s-1p2p1-ft-r2scan", "pet-omatpes-l", "uma-s-1p2p1-ft-r2scan"],
        "teacher_reason": ["non_magnetic", "element", "non_magnetic"],
        "routed_teacher": ["uma-s-1p2p1-ft-r2scan", "pet-omatpes-l", "pet-omatpes-l"],
        "routed_reason": ["non_magnetic", "element", "magnetic_site"],
        "qha_main_run": [False, True, False], "pbe_gruneisen": [1.5, np.nan, 2.0],
    }), root, "r2scan/materials")
    n = len(HARMONIC_ROWS)
    rows = np.arange(n, dtype=float)
    teacher = np.array([model != "uma-s-1p1" for _, model in HARMONIC_ROWS])
    _write(pa.table({
        "material_id": [m for m, _ in HARMONIC_ROWS], "model": [model for _, model in HARMONIC_ROWS],
        "ok": [True] * n, "teacher_valid": [True, True, False, True, True], "stable": [True, True, True, True, False],
        "stable_loose": [True] * n, "volume_A3_per_atom": 10.0 + rows, "pressure_GPa": np.full(n, np.nan),
        "zero_point_energy_eV_per_atom": 0.01 * (1 + rows), "log_phonon_energy": -4.0 + 0.1 * rows,
        "modes_per_atom": np.full(n, 3.0), "minimum_frequency_THz": 0.1 + rows,
        "omitted_weight_fraction": pa.array([0.0 if t else None for t in teacher], pa.float64()),
        "imaginary_weight_fraction": pa.array([0.0 if t else None for t in teacher], pa.float64()),
        "f_vib_298_eV_per_atom": -0.04 + 0.001 * rows, "entropy_298_J_per_K_mol": 30.0 + rows,
        "heat_capacity_cv_298_J_per_K_mol": 20.0 + rows,
        **{name: _fixed((np.outer(1.0 + rows, grid) * scale).astype(np.float32))
           for name, scale in (("f_vib_eV_per_atom", -1e-4), ("entropy_eV_per_atom_K", 1e-6),
                               ("heat_capacity_cv_eV_per_atom_K", 2e-6))},
    }), root, "r2scan/harmonic", temperatures_K=grid)
    eos = {"material_id": ["mp-2", "mp-1"], "teacher": ["uma-s-1p2p1-ft-r2scan", "pet-omatpes-l"]}
    for k, name in enumerate(("r2scan_volume_A3_per_atom", "pbe_volume_A3_per_atom", "r2scan_bulk_modulus_GPa",
                              "pbe_bulk_modulus_GPa", "r2scan_bulk_derivative", "pbe_bulk_derivative",
                              "r2scan_fit_rms_meV", "pbe_fit_rms_meV")):
        eos[name] = [1.0 + k, 2.0 + k]
    eos["eos_ok"] = [True, False]
    for k, name in enumerate(("dln_bulk_modulus", "d_bulk_derivative", "dln_volume", "r2scan_gruneisen_log",
                              "pbe_gruneisen_log", "d_gruneisen_log")):
        eos[name] = [0.1 * k, -0.1 * k]
    _write(pa.table(eos), root, "r2scan/eos")
    targets = {"material_id": IDS}
    for k, name in enumerate(("pbe_energy_eV_per_atom", "energy_eV_per_atom", "reference_sum_eV", "pressure_GPa",
                              "max_force_eV_per_A", "relaxation_energy_eV_per_atom", "target_eV_per_atom",
                              "baseline_eV_per_atom", "baseline_elements_eV_per_atom", "target_delta_eV_per_atom",
                              "target_pressure_GPa", "gate_weight")):
        targets[name] = [k + 0.25, k + 0.5, k + 0.75]
    targets.update(hubbard=[False, False, True], valid=[True, False, True], gated=[False, False, False],
                   fit_excluded=[False, True, False])
    _write(pa.table(targets), root, "r2scan/static_targets")
    _write(pa.table({"atomic_number": pa.array([11, 14, 17, 29], pa.int16()), "element": ["Na", "Si", "Cl", "Cu"],
                     "baseline_eV_per_atom": [-2.3, -3.3, -4.5, -7.1],
                     "hubbard_eV_per_atom": pa.array([None, None, None, -1.25], pa.float64())}),
           root, "r2scan/static_baseline")
    _write(pa.table({"material_id": ["mp-10"]}), root, "experimental/electronic")


class _Extractor:
    """Constant features and a static energy of -3 eV/atom."""

    def extract(self, structures):
        return {"node_embeddings": [np.full((len(a), 4, 128), 0.5, np.float32) for a in structures],
                "static_energy_eV": np.array([-3.0 * len(a) for a in structures])}


@pytest.fixture
def pack_root(tmp_path, monkeypatch):
    package = tmp_path / "tip-0p1"
    for trunk in ("esen", "painn"):
        (package / trunk).mkdir(parents=True)
        np.savez(package / trunk / "risk_model.npz", weights=np.ones(3))
    np.savez(package / "melting_model.npz", weights=np.zeros(2))
    monkeypatch.setattr("tips.fit.cache.pack_stages.labels.MODEL_DIR", package)
    _write_pack(tmp_path / "pack")
    return tmp_path / "pack"


@pytest.fixture
def out(tmp_path):
    return tmp_path / "out"


@pytest.fixture
def chunk(pack_root, out):
    """The labels stage, then the cache and sidecar files of the only chunk, whose path is returned."""

    build_labels(pack_root, out)
    record, pack = F.Record.read(out), F._Pack(pack_root)
    (relative, ids), = F.read_layout(out)
    _, materials = F._materials(pack, ids)
    arguments = (out, record, pack, PackStructures(pack, ids), materials, relative, ids, _Extractor(), 2)
    assert write_cache_chunk(*arguments)
    assert not write_cache_chunk(*arguments)  # complete chunks are kept
    assert write_sidecar_chunk(out, materials, relative, ids)
    return relative


def test_labels_stage(pack_root, out):
    counts = build_labels(pack_root, out, chunk_size=2)
    assert counts["materials"] == 3 and counts["chunks"] == 2

    split = pq.read_table(F.dataset_path(out, F.CACHE) / "split_manifest.parquet").to_pydict()
    assert split["material_id"] == IDS and split["split"] == SPLITS
    assert split["representative_id"] == ["mp-1", "mp-2", "mp-2"] and split["has_qha"] == [True, False, True]
    assert split["chunk_path"] == ["chunks/chunk-000000", "chunks/chunk-000000", "chunks/chunk-000001"]
    assert split["chunk_row"] == [0, 1, 0]

    static = F.dataset_path(out, F.STATIC_NODES)
    assert np.load(static / "chunks/chunk-000000/static_node_ptr.npy").tolist() == [0, 2, 3]
    assert np.load(static / "chunks/chunk-000001/static_node_ptr.npy").tolist() == [0, 0]
    assert np.load(static / "chunks/chunk-000000/static_node_enthalpy_eV_per_atom.npy").tolist() == [0.0, 0.3, 0.0]
    spectral = F.dataset_path(out, F.SPECTRAL_NODES)
    assert np.load(spectral / "chunks/chunk-000000/spectral_node_ptr.npy").tolist() == [0, 1, 1]
    assert np.load(spectral / "chunks/chunk-000001/spectral_node_center.npy").tolist() == [False]
    entropy = np.load(spectral / "chunks/chunk-000001/spectral_node_entropy_eV_per_atom_K.npy")
    assert entropy.shape == (1, 4) and entropy[0, 3] == 5e-4
    assert json.loads((spectral / "manifest.json").read_text())["temperatures_K"] == [50.0, 100.0, 200.0, 300.0]

    pack = F._Pack(pack_root)
    for name, part in F.MD_TABLE_PARTS.items():
        assert pq.read_table(F.dataset_path(out, F.MD_TABLES) / name).equals(pack.table(part).replace_schema_metadata(None))
    manifest = json.loads((F.dataset_path(out, F.ANHARMONIC_TARGETS) / "manifest.json").read_text())
    assert manifest["md_states_sha256"] == sha256_file(F.dataset_path(out, F.MD_TABLES) / "md_states.parquet")
    assert manifest["md_states_rows"] == 4 and manifest["counts"]["targets"] == 2
    assert manifest["cache_configuration_digest"] == json.loads((out / F.RECORD).read_text())["configuration_digest"]

    labels = pq.read_table(out / F.NAMESPACE / F.INSTABILITY_LABELS).to_pydict()
    assert labels["center_min_freq_THz"][::2] == [1.2, -0.8] and np.isnan(labels["center_min_freq_THz"][1])
    assert (out / F.NAMESPACE / F.WEIGHT_MATERIALS).read_text().split() == ["mp-10", "mp-2"]
    assert pq.read_table(out / F.NAMESPACE / F.P_TERM).to_pydict() == {"material_id": ["mp-2"], "p_term_GPa": [12.5]}
    assert (out / F.NAMESPACE / F.RISK_MODEL).is_file() and (out / F.NAMESPACE / F.MELTING_MODEL).is_file()
    assert pd.read_parquet(out / F.NAMESPACE / F.NPT_CATEGORIES).index.tolist() == ["mp-1", "mp-10"]
    assert (out / F.NAMESPACE / F.REENTRANT).read_text().split() == ["mp-10"]
    assert counts["npt_categories"] == 2 and counts["reentrant_materials"] == 1


@pytest.fixture
def folder_catalog(out, monkeypatch):
    monkeypatch.setenv("TIPS_CATALOG", str(out / F.CATALOG))
    monkeypatch.delenv("TIPS_DATA_ROOT", raising=False)


def test_catalog_of_the_folder(pack_root, out, folder_catalog):
    build_labels(pack_root, out)
    assert catalog.resolve("tip-0p1/md-tables/md_pairs.parquet") == out / "tip-0p1/md-tables/md_pairs.parquet"
    assert catalog.resolve("tip-0p1/training-queries") == out / "tip-0p1/training-queries/s{seed}"
    assert catalog.resolve("tip-0p1/evaluation-cache-l2") == catalog.resolve("tip-0p1/training-cache-l2")
    assert catalog.resolve("tip-0p1/instability-labels").is_file()
    assert catalog.resolve("tip-0p1/risk-model").suffix == ".npz"
    assert catalog.resolve("tip-0p1/reentrant-materials").is_file() and catalog.resolve("tip-0p1/npt-categories").is_file()
    assert catalog.resolve("tip-0p1/risk-tables") == out / "tip-0p1" / "risk-tables"


def test_labels_of_some_materials(tmp_path, pack_root, out):
    (tmp_path / "ids.txt").write_text("mp-2\nmp-10\n")
    counts = build_labels(pack_root, out, materials_file=tmp_path / "ids.txt")
    assert counts["materials"] == 2
    states = pq.read_table(F.dataset_path(out, F.MD_TABLES) / "md_states.parquet").to_pydict()
    assert states["material_id"] == ["mp-10", "mp-10", "mp-2"]
    targets = pq.read_table(F.dataset_path(out, F.ANHARMONIC_TARGETS) / "md_anharmonic_targets.parquet").to_pydict()
    assert targets["row"] == [0, 1, 2] and targets["temperature_K"] == states["temperature_K"]
    assert targets["target_eV_per_atom"][2] == 0.001
    pairs = pq.read_table(F.dataset_path(out, F.MD_TABLES) / "polymorph_pairs.parquet").to_pydict()
    assert pairs["a"] == ["mp-10"] and pairs["b"] == ["mp-2"]
    assert pq.read_table(F.dataset_path(out, F.MD_TABLES) / "qha_pairs.parquet").num_rows == 0
    with pytest.raises(SystemExit):  # another material set in the same folder
        build_labels(pack_root, out)


def test_cache_chunk(pack_root, out, chunk):
    atoms, _ = _structures()
    pack, relative = F._Pack(pack_root), chunk
    chunk = {path.stem: np.load(path) for path in (F.dataset_path(out, F.CACHE) / relative).glob("*.npy")}
    assert chunk["material_ids"].tolist() == IDS
    assert np.array_equal(chunk["positions_A"], np.concatenate([a.positions for a in atoms]).astype(np.float32))
    assert chunk["qha_reference_energy_eV_per_atom"].tolist() == [-3.7, -5.4, -3.69]
    assert chunk["melting_point_K"].dtype == np.float32 and chunk["melting_point_K"][2] == np.float32(1074.0)
    assert chunk["qha_volume_ptr"].tolist() == [0, 4, 4, 8]
    nodes = pack.table("training/qha/nodes")
    stored = F._matrix(nodes.column("f_vib_eV_per_atom"))
    surface = chunk["qha_free_energy_eV_per_atom"]
    assert surface.dtype == np.float64
    assert np.array_equal(surface[: 4 * 801].reshape(801, 4), stored[:4].T.astype(np.float64))
    entropy = F._matrix(nodes.column("entropy_eV_per_atom_K"))
    assert np.array_equal(chunk["qha_entropy_eV_per_atom_K"][4 * 801:].reshape(801, 4), entropy[4:].T)
    assert np.array_equal(chunk["qha_energy_eV_per_atom"], nodes.column("static_energy_eV_per_atom").to_numpy())
    assert np.allclose(chunk["foundation_alignment_error_eV_per_atom"], [0.7, 2.4, 0.69])

    sidecar = F.dataset_path(out, F.SIDECAR) / relative
    cold = np.load(sidecar / "cold_eos.npy")
    assert cold[0].tolist() == [11.8, 140.0, 5.0] and np.isnan(cold[1:]).all()
    assert np.load(sidecar / "cold_eos_valid.npy").tolist() == [True, False, False]
    voronoi = np.load(sidecar / "voronoi_volume_A3.npy")
    pointer = chunk["node_ptr"]
    for row, structure in enumerate(atoms):
        assert np.isclose(voronoi[pointer[row]:pointer[row + 1]].sum(), structure.get_volume(), rtol=1e-5)


def test_r2scan_stage(pack_root, out, folder_catalog):
    build_labels(pack_root, out, chunk_size=2)
    assert "tip-0p1/r2scan-labels" not in (out / F.CATALOG).read_text()
    counts = build_r2scan(out)
    assert counts["labels"]["materials"] == 3 and counts["static_targets"]["excluded"] == 1

    root = F.dataset_path(out, F.R2SCAN_LABELS)
    assert json.loads((root / "manifest.json").read_text())["complete"] is True
    labels = pq.read_table(root / "labels.parquet").to_pandas()
    assert labels.material_id.tolist() == R2_ORDER
    assert labels.r2_volume_A3_per_atom.tolist()[:2] == [14.0, 10.0] and np.isnan(labels.r2_volume_A3_per_atom[2])
    assert labels.pbe_volume_A3_per_atom.tolist()[:2] == [13.0, 11.0]
    assert labels.pet_teacher_valid.tolist()[:2] == [0.0, 1.0] and np.isnan(labels.pet_teacher_valid[2])
    assert labels.teacher.tolist() == ["uma-s-1p2p1-ft-r2scan", "pet-omatpes-l", "pet-omatpes-l"]
    assert labels.pet_ok.tolist() == [True, True, False] and labels.uma_ok.tolist() == [True, False, False]
    assert labels.r2_ok.tolist() == [True, True, False] and labels.pbe_stable.tolist()[2] is False
    assert labels.has_qha.tolist() == [False, True, False] and labels.split.tolist() == ["validation", "train", "test"]
    assert labels.pbe_gruneisen[0] == 1.5 and np.isnan(labels.pbe_gruneisen[1])
    grid = np.load(root / "arrays" / "T_K.npy")
    assert grid.tolist() == R2SCAN_GRID.tolist()
    r2 = np.load(root / "arrays" / "r2_F_eV.npy")
    assert r2.dtype == np.float32 and r2.shape == (3, grid.size) and np.isnan(r2[2]).all()
    assert np.array_equal(r2[0], (-1e-4 * 5.0 * grid).astype(np.float32))
    uma = np.load(root / "arrays" / "uma_F_eV.npy")
    assert np.array_equal(uma[0], r2[0]) and np.isnan(uma[1]).all()

    targets = pq.read_table(F.dataset_path(out, F.STATIC_TARGETS) / "targets.parquet").to_pandas()
    assert targets.material_id.tolist() == IDS and targets.split.tolist() == SPLITS
    assert targets.y_eV_per_atom.tolist() == [6.25, 6.5, 6.75]
    baseline = json.loads((F.dataset_path(out, F.STATIC_TARGETS) / "baseline.json").read_text())
    assert baseline == {"element_baseline_eV": {"11": -2.3, "14": -3.3, "17": -4.5, "29": -7.1}, "hubbard_eV": {"29": -1.25}}
    assert F.dataset_path(out, F.EXCLUDE_IDS).read_text() == "mp-10\n"
    eos = pq.read_table(F.dataset_path(out, F.EOS_LABELS)).to_pandas()
    assert eos.material_id.tolist() == ["mp-2", "mp-1"] and eos.eos_ok.tolist() == [True, False]
    assert catalog.resolve("tip-0p1/static-targets/targets.parquet").is_file()
    assert catalog.resolve("tip-0p1/electronic").resolve() == (pack_root / "data/experimental/electronic.parquet").resolve()
    build_labels(pack_root, out, chunk_size=2)  # the catalog keeps the r2SCAN datasets
    assert catalog.resolve("tip-0p1/r2scan-eos-labels").is_file()


def test_r2scan_dry_run_with_the_catalog_of_the_folder(tmp_path, pack_root, out):
    repo = Path(__file__).resolve().parents[1]
    build_labels(pack_root, out)
    build_r2scan(out)
    package = tmp_path / "parent"
    for trunk in ("esen", "painn"):
        for b in range(5):
            (package / trunk / "base" / f"m{b}").mkdir(parents=True)
            (package / trunk / "base" / f"m{b}" / "config.json").write_text("{}")
        (package / trunk / "calibrators" / "pbe").mkdir(parents=True)
        (package / trunk / "calibrators" / "pbe" / "calibrators.json").write_text("{}")
        for seed in range(42, 47):
            run = tmp_path / "runs" / f"{trunk}-s{seed}"
            (run / "evaluation" / "validation").mkdir(parents=True)
            for name in ("config.json", "model.safetensors", "evaluation/validation/predictions.parquet"):
                (run / name).write_text("{}")
    (package / "manifest.json").write_text(json.dumps({"block_features_dtype": {"esen": "float32", "painn": "float32"}}))
    record = tmp_path / "record.json"
    record.write_text(json.dumps({"package": str(package), "runs": str(tmp_path / "runs" / "{trunk}-s{seed}")}))
    code = tmp_path / "snapshot"
    (code / "src/tips/fit").mkdir(parents=True)
    (code / "src/tips/fit/build.py").write_text("")
    (code / "COMMIT").write_text("test\n")
    env = {**os.environ, "PYTHONPATH": str(repo / "src"), "TIPS_CATALOG": str(out / F.CATALOG),
           "TIPS_DATA_ROOT": str(out)}
    argv = [sys.executable, "-m", "tips.fit.r2scan", "--parent", "tip-x", "--parent-record", str(record), "--recipe",
            str(repo / "configs/r2scan/tip-0p1.yaml"), "--name", "rfit-test", "--dry-run", "--code", str(code)]
    r = subprocess.run(argv, capture_output=True, text=True, env=env, cwd=tmp_path, check=False)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "rfit-static-esen" in r.stdout and "rfit-check" in r.stdout
    assert not (out / "runs").exists()  # a dry run writes nothing


@pytest.mark.requires_uma
def test_cache_and_finalize_stages(pack_root, out):
    build_labels(pack_root, out)
    counts = build_cache(out, device="cpu")
    assert counts == {"chunks": 1, "cache": 1, "sidecar": 1, "layers": 1, "l2": 1}
    assert build_cache(out, device="cpu") == {"chunks": 1, "cache": 0, "sidecar": 0, "layers": 0, "l2": 0}
    finalize(out)
    assert json.loads((F.dataset_path(out, F.LAYERS) / "manifest.json").read_text())["dtype"] == "float32"
    dataset = CachedQHADataset(
        F.dataset_path(out, F.CACHE), split="train", query_grid="raw", as_torch=False,
        sidecar_root=F.dataset_path(out, F.SIDECAR), layers_root=F.dataset_path(out, F.LAYERS),
        l2_root=F.dataset_path(out, F.L2), static_nodes_root=F.dataset_path(out, F.STATIC_NODES),
        spectral_nodes_root=F.dataset_path(out, F.SPECTRAL_NODES),
        instability_labels=out / F.NAMESPACE / F.INSTABILITY_LABELS)
    item = dataset[0]
    assert item["material_id"] == "mp-1"
    assert item["node_embeddings"].shape == (1, 9, 512)
    assert item["static_node_enthalpy_eV_per_atom"].tolist() == [0.0, 0.3]
    assert item["instability_min_frequency_THz"] == 1.2
    assert item["qha_primitives"].free_energy_eV_per_atom.shape == (801, 4)
