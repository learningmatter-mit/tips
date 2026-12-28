"""The QHA archive reader, the chunk files of a cache, and CachedQHADataset with its sidecars and collation."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from cached_data import (
    CHUNK,
    npz_bytes,
    write_archive,
    write_cache,
    write_chunk_sidecar,
    write_split,
)

from tips.data import (
    CACHE_FORMAT_VERSION,
    CACHE_LABEL_FIELDS,
    INSTABILITY_ITEM_FIELD,
    POLYMORPH_MD_ANCHOR,
    POLYMORPH_MD_PARTNER,
    CachedQHADataset,
    collate_cached_qha,
)
from tips.fit.cache import build_static_nodes
from tips.fit.cache.prepare_cache import _existing_chunk_matches, _write_chunk, finalize_cache
from tips.fit.cache.qha_source import (
    GPA_PER_EV_A3,
    CachedResponseProvider,
    QHADataset,
    VinetParameters,
    vinet_energy,
)


def write_archive_chunk(root: Path, cache: Path) -> list:
    """Cache id-a (with QHA labels) and id-b (without) of a new archive. Returns their structures."""

    write_archive(root)
    with QHADataset(root) as archive:
        qha_record = archive.records[0]
        (md_record,) = archive.structure_only_records(["id-b", "id-a", "missing"])
        assert md_record.material_id == "id-b" and not md_record.has_qha and qha_record.has_qha
        records = [qha_record, md_record]
        structures = [archive.read_center_structure(record) for record in records]
        qha = archive.read_qha(qha_record)
    (cache / CHUNK).parent.mkdir(parents=True)
    _write_chunk(
        chunk_path=cache / CHUNK,
        records=records,
        structures=structures,
        qha_values=[qha, None],
        embeddings=[np.zeros((len(s), 4, 128), dtype=np.float32) for s in structures],
        static_energy_eV=np.asarray([-5.0, -8.0]),
        cutoff_A=2.5,
        configuration_digest="config-a",
    )
    return structures


def test_archive_reader(tmp_path: Path) -> None:
    write_archive(tmp_path)
    with QHADataset(tmp_path) as archive:
        assert [record.material_id for record in archive.records] == ["id-a"]
        record = archive.records[0]
        qha = archive.read_qha(record)
        atoms = archive.read_center_structure(record)
    assert qha.free_energy_eV_per_atom.shape == (801, 7)
    assert atoms.get_chemical_symbols() == ["Si", "Si"]
    assert atoms.info == {"archive_label": "center_second", "material_id": "id-a"}


def test_chunk_of_materials_with_and_without_qha_labels(tmp_path: Path) -> None:
    structures = write_archive_chunk(tmp_path / "source", tmp_path)
    chunk = tmp_path / CHUNK
    assert _existing_chunk_matches(chunk, ["id-a", "id-b"], "config-a")
    assert not _existing_chunk_matches(chunk, ["id-a", "id-b"], "config-b")
    pointer = np.load(chunk / "qha_temperature_ptr.npy")
    assert pointer[1] > 0 and pointer[2] == pointer[1]  # no QHA arrays for id-b
    reference = np.load(chunk / "qha_reference_energy_eV_per_atom.npy")
    assert reference[1] == pytest.approx(-8.0 / len(structures[1]))
    alignment = np.load(chunk / "foundation_alignment_error_eV_per_atom.npy")
    assert abs(float(alignment[0])) > 0.001 and alignment[1] == 0.0


def test_finalize_keeps_every_material(tmp_path: Path) -> None:
    chunk = tmp_path / CHUNK
    chunk.mkdir(parents=True)
    names = [f"id-{index}" for index in range(6)]
    invariant = np.zeros((6, 128), dtype=np.float32)
    invariant[:, 0] = np.arange(6, dtype=np.float32)
    for name, value in {
        "material_ids": np.asarray(names),
        "invariant_embedding": invariant,
        "foundation_alignment_error_eV_per_atom": np.linspace(-0.5, 0.5, 6),
        "node_ptr": np.arange(7),
        "edge_ptr": np.arange(0, 13, 2),
        "maximum_neighbor_degree": np.full(6, 2),
    }.items():
        np.save(chunk / f"{name}.npy", value)
    rank = {
        "format_version": CACHE_FORMAT_VERSION,
        "configuration_digest": "config-a",
        "rank": 0,
        "world_size": 1,
        "record_count": 6,
        "chunks": [{"path": CHUNK, "record_count": 6}],
    }
    (chunk.parent / "manifest.json").write_text(json.dumps(rank))
    finalize_cache(SimpleNamespace(output_root=tmp_path, world_size=1, cluster_threshold=0.15))

    split = pq.read_table(tmp_path / "split_manifest.parquet").to_pydict()
    assert split["material_id"] == names
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["raw_record_count"] == manifest["record_count"] == 6
    assert manifest["excluded_record_count"] == 0
    assert manifest["graph_diagnostics"]["edge_count"]["maximum"] == 2
    assert manifest["query_specs"]["validation"]["temperature_K"][0] == 5.0
    assert len(manifest["query_specs"]["test"]["temperature_K"]) == 799


def test_items_and_batches(tmp_path: Path) -> None:
    write_cache(tmp_path)
    provider = CachedResponseProvider(
        train_queries_per_material=2, base_seed=3, classical_queries_per_material=1
    )
    dataset = CachedQHADataset(tmp_path, split="train", query_provider=provider)
    first, second = dataset[0], dataset[1]
    assert first["node_embeddings"].shape == (2, 4, 128)
    assert second["targets"].shape == second["target_valid"].shape == (3, len(CACHE_LABEL_FIELDS))
    batch = collate_cached_qha([first, second])
    assert batch["node_embeddings"].shape == (5, 4, 128)
    assert batch["node_to_graph"].tolist() == [0, 0, 1, 1, 1]
    assert batch["query_to_graph"].tolist() == [0, 0, 0, 1, 1, 1]
    assert batch["query_mode"].tolist() == [0, 0, 1, 0, 0, 1]
    assert batch["targets"].shape == batch["target_valid"].shape == (6, len(CACHE_LABEL_FIELDS))
    assert batch["edge_index"][:, 2:].min() >= 2


def test_require_qha(tmp_path: Path) -> None:
    write_cache(tmp_path)
    write_split(tmp_path, [{"has_qha": True}, {"has_qha": False}])
    assert len(CachedQHADataset(tmp_path, split="train", query_grid="raw")) == 2
    kept = CachedQHADataset(tmp_path, split="train", query_grid="raw", require_qha=True)
    assert [row["material_id"] for row in kept.rows] == ["id-a"]


def test_layer_and_l2_sidecars(tmp_path: Path) -> None:
    write_cache(tmp_path / "cache")
    layers = np.random.default_rng(0).normal(size=(5, 4, 256)).astype(np.float16)
    l2 = np.arange(5 * 5 * 128, dtype=np.float32).reshape(5, 5, 128)
    roots = {
        "layers_root": write_chunk_sidecar(tmp_path / "layers", {"node_embeddings_layers": layers}),
        "l2_root": write_chunk_sidecar(tmp_path / "l2", {"node_embeddings_l2": l2}),
    }

    def embeddings(*names: str) -> np.ndarray:
        dataset = CachedQHADataset(
            tmp_path / "cache", split="train", query_grid="raw", as_torch=False,
            **{name: roots[name] for name in names},
        )
        return dataset[1]["node_embeddings"]  # atoms 2 to 4, with zeros as the cached embeddings

    with_layers, with_l2 = embeddings("layers_root"), embeddings("l2_root")
    assert with_layers.shape == (3, 4, 384) and with_layers.dtype == np.float32
    np.testing.assert_array_equal(with_layers[:, :, 128:], layers[2:5].astype(np.float32))
    assert with_l2.shape == (3, 9, 128) and not with_l2[:, :4].any()
    np.testing.assert_array_equal(with_l2[:, 4:], l2[2:5])
    # The l = 2 channels are padded with zeros to the width of the layer features.
    both = embeddings("layers_root", "l2_root")
    assert both.shape == (3, 9, 384) and not both[:, 4:, 128:].any()
    np.testing.assert_array_equal(both[:, :4], with_layers)
    np.testing.assert_array_equal(both[:, 4:, :128], l2[2:5])

    other = write_chunk_sidecar(tmp_path / "other", {"node_embeddings_l2": l2}, digest="config-b")
    with pytest.raises(ValueError, match="different cache configuration"):
        CachedQHADataset(tmp_path / "cache", split="train", query_grid="raw", l2_root=other)


def test_instability_labels(tmp_path: Path) -> None:
    write_cache(tmp_path / "cache")
    labels = tmp_path / "instability_labels.parquet"
    pq.write_table(pa.table({"material_id": ["id-a", "other"], "center_min_freq_THz": [-2.5, 0.2]}), labels)
    provider = CachedResponseProvider(train_queries_per_material=2, base_seed=3)
    plain, labeled = (
        CachedQHADataset(tmp_path / "cache", split="train", query_provider=provider, **paths)
        for paths in ({}, {"instability_labels": labels})
    )
    reference = collate_cached_qha([plain[0], plain[1]])
    batch = collate_cached_qha([labeled[0], labeled[1]])
    # Materials without a label have NaN.
    assert INSTABILITY_ITEM_FIELD not in reference
    torch.testing.assert_close(batch[INSTABILITY_ITEM_FIELD], torch.tensor([-2.5, math.nan]), equal_nan=True)
    for name, value in reference.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(value, batch[name]), name


def relaxed_nodes(volume0: float) -> dict[str, np.ndarray]:
    """Relaxed strain nodes: seven on a Vinet curve, and the most compressed one on another branch."""

    strain = np.asarray([-0.15, -0.12, -0.09, -0.06, -0.03, 0.0, 0.03, 0.06])
    volume = volume0 * (1.0 + strain) ** 3
    parameters = VinetParameters(-7.0, volume0, 0.6, 4.5)
    energy = vinet_energy(volume, parameters)
    energy[0] += 0.5
    step = 1.0e-6 * volume
    pressure = vinet_energy(volume - step, parameters) - vinet_energy(volume + step, parameters)
    pressure *= GPA_PER_EV_A3 / (2.0 * step)
    return {
        "relaxed_linear_strain": strain,
        "relaxed_energy_ev_per_atom": energy,
        "relaxed_static_pressure_GPa": pressure,
        "relaxed_volume_A3_per_atom": volume,
        "relaxed_in_center_connected_branch": strain > -0.14,
        "relaxed_optimizer_converged": np.ones(strain.size, dtype=bool),
        "relaxed_phase_preserved": strain > -0.14,
    }


def test_static_nodes_follow_the_vinet_curve() -> None:
    volume0 = 10.0
    payload = relaxed_nodes(volume0)
    nodes, record = build_static_nodes.select_static_nodes(payload, volume0)
    # The nodes at 0, -3% and -6% strain. The one at -9% is above 40 GPa.
    assert record["stop"] == "pressure_cap" and record["nodes"] == 3
    assert record["compressed_nodes"] == 2
    assert np.all(np.diff(nodes["pressure"]) > 0.0) and nodes["pressure"][-1] <= 40.0
    parameters, volume = VinetParameters(-7.0, volume0, 0.6, 4.5), nodes["volume"]
    step = 1.0e-5 * volume
    pressure = (vinet_energy(volume - step, parameters) - vinet_energy(volume + step, parameters)) / (2.0 * step)
    np.testing.assert_allclose(nodes["pressure"], pressure * GPA_PER_EV_A3, rtol=1.0e-6, atol=1.0e-6)
    enthalpy = vinet_energy(volume, parameters) - vinet_energy(np.array([volume0]), parameters) + pressure * volume
    np.testing.assert_allclose(nodes["enthalpy"], enthalpy, rtol=1.0e-6, atol=1.0e-8)
    _, record = build_static_nodes.select_static_nodes(payload, volume0, maximum_pressure_GPa=100.0)
    assert record["nodes"] == 5 and record["stop"] == "unusable_node"


KINKED_ENERGY = float(relaxed_nodes(10.0)["relaxed_energy_ev_per_atom"][3]) + 0.2


@pytest.mark.parametrize(
    ("field", "index", "value", "stop", "count"),
    [  # index 3 is -6%, 4 is -3% and 5 is the center
        ("static_pressure_GPa", 3, 5.0, "pressure_not_rising", 2),
        ("energy_ev_per_atom", 3, KINKED_ENERGY, "secant_mismatch", 2),
        ("in_center_connected_branch", 4, False, "unusable_node", 1),
        ("static_pressure_GPa", 5, 2.0, "center_pressure", 0),
        ("optimizer_converged", 5, False, "no_center", 0),
        ("static_pressure_GPa", 5, -0.2, "pressure_cap", 2),  # a center at negative pressure is left out
    ],
)
def test_static_nodes_stop_at_an_inconsistent_node(
    field: str, index: int, value: float, stop: str, count: int
) -> None:
    payload = relaxed_nodes(10.0)
    payload[f"relaxed_{field}"][index] = value
    nodes, record = build_static_nodes.select_static_nodes(payload, 10.0)
    assert record["stop"] == stop and record["nodes"] == nodes["pressure"].size == count
    assert (nodes["pressure"] >= 0.0).all()


def test_static_nodes_from_the_archive_to_a_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "cache"
    structures = write_archive_chunk(tmp_path / "source", cache)
    write_split(cache, [{"has_qha": True}, {"has_qha": False}])
    train_spec = {
        "layout": "dynamic_paired",
        "temperature_source": "native_qha_interior",
        "pressure_range_GPa": [0.0, 40.0],
    }
    manifest = {
        "format_version": CACHE_FORMAT_VERSION,
        "configuration_digest": "config-a",
        "split_manifest": "split_manifest.parquet",
        "chunks": [{"path": CHUNK, "record_count": 2}],
        "query_specs": {"train": train_spec},
    }
    (cache / "manifest.json").write_text(json.dumps(manifest))
    # The relaxed nodes of id-a are at 1.5 times its volume, those of id-b match.
    volume0 = structures[1].get_volume() / len(structures[1])
    payloads = [npz_bytes(**relaxed_nodes(factor * volume0)) for factor in (1.5, 1.0)]
    archive = tmp_path / "relaxed"
    archive.mkdir()
    (archive / "qha.bin").write_bytes(b"".join(payloads))
    lengths = [len(payload) for payload in payloads]
    index = {"mpid": ["id-a", "id-b"], "qha_offset": [0, lengths[0]], "qha_length": lengths}
    pq.write_table(pa.table(index), archive / "records.parquet")

    output = tmp_path / "nodes"
    options = {"--cache-root": cache, "--dataset": archive, "--output": output, "--workers": 1}
    arguments = [str(value) for option in options.items() for value in option]
    monkeypatch.setattr(sys, "argv", ["build_static_nodes", *arguments])
    build_static_nodes.main()
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["cache_configuration_digest"] == "config-a"
    assert manifest["totals"]["structures_with_nodes"] == 1 and manifest["totals"]["nodes"] == 3
    rows = pq.read_table(output / "static_nodes.parquet").to_pylist()
    assert [row["stop"] for row in rows] == ["volume_mismatch", "pressure_cap"]

    dataset = CachedQHADataset(
        cache,
        split="train",
        query_provider=CachedResponseProvider(train_queries_per_material=1),
        static_nodes_root=output,
    )
    expected, _ = build_static_nodes.select_static_nodes(relaxed_nodes(volume0), volume0)
    np.testing.assert_allclose(dataset[1]["static_node_enthalpy_eV_per_atom"], expected["enthalpy"])
    # The items of a polymorph pair have no static nodes.
    for role in (POLYMORPH_MD_ANCHOR, POLYMORPH_MD_PARTNER):
        assert dataset[(1, 0, 0, role)]["static_node_pressure_GPa"].shape == (0,)
    batch = collate_cached_qha([dataset[0], dataset[1]])
    assert batch["static_node_to_graph"].tolist() == [1, 1, 1]
    assert batch["static_node_volume_A3_per_atom"].dtype == torch.float32
