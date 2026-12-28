"""Short training runs on a synthetic cache, one per kind of label or loss term."""

from __future__ import annotations

import json
import math
from itertools import pairwise
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from cached_data import (
    CHUNK,
    log_records,
    tiny_model,
    training_config,
    training_provider,
    write_cache,
    write_polymorph_pairs,
    write_split,
    write_static_nodes,
)
from safetensors.torch import load_file

from tips.data import CachedQHADataset, collate_cached_qha
from tips.fit.cache.qha_source import CachedResponseProvider
from tips.model import ModelConfig, ThermoModel, uma_invariants
from tips.training import (
    load_checkpoint,
    predict_batch,
    train,
)


@pytest.fixture
def cache(tmp_path: Path) -> Path:
    """One training and one validation material."""

    write_cache(tmp_path / "cache", ("train", "validation"))
    return tmp_path / "cache"


def trained_offset(
    run: Path, cache: Path, provider: CachedResponseProvider, config: ModelConfig
) -> tuple[torch.Tensor, object]:
    """The anharmonic offset (eV/atom) and coefficients of the training material after a run."""

    model = ThermoModel(config)
    load_checkpoint(run / "last", model)
    dataset = CachedQHADataset(cache, split="train", query_provider=provider)
    with torch.no_grad():
        _, coefficients = predict_batch(
            model, collate_cached_qha([dataset[0]]), return_coefficients=True
        )
    return model.head.anharmonic_offset_eV(coefficients), coefficients


def offset_model(**settings: object) -> ModelConfig:
    options = {"anharmonic_offset_sign": "nonpositive"} | settings
    return tiny_model(thermal_basis="spectral", anharmonic=True, anharmonic_offset=True, **options)


def test_static_nodes_polymorph_pairs_and_volume_coupling(tmp_path: Path) -> None:
    write_cache(tmp_path / "cache")
    validation = {"material_id": "id-v", "representative_id": "id-v", "split": "validation", "chunk_row": 0}
    write_split(tmp_path / "cache", [{}, {}, validation])
    write_polymorph_pairs(tmp_path / "polymorphs.parquet", -3.0)
    provider = training_provider(
        tmp_path,
        md_polymorph_pairs_path=tmp_path / "polymorphs.parquet",
        md_polymorph_states_per_pair=3,
    )
    model = tiny_model(
        thermal_basis="spectral",
        eos_form="gruneisen",
        anharmonic=True,
        anharmonic_volume_coupling=True,
        anharmonic_volume_exponent_init=4.0,
    )
    config = training_config(
        tmp_path / "cache",
        model=model,
        max_steps=3,
        data={"static_nodes_root": write_static_nodes(tmp_path / "nodes")},
        static_node_enthalpy_weight=1.0,
        static_node_volume_weight=0.1,
        md_polymorph_weight=1.0,
        md_polymorph_family_balance=1.0,
        md_polymorph_partner_scale_meV=5.0,
        anharmonic_volume_exponent_prior_weight=1.0,
        anharmonic_volume_exponent_prior=3.0,
    )
    train(config, run_dir=tmp_path / "run", query_provider=provider)
    steps = log_records(tmp_path / "run", "train")
    assert len(steps) == 3
    names = ("static_node_enthalpy_eV_per_atom", "static_node_volume_A3_per_atom", "md_polymorph_dg")
    for step in steps:
        for name in (*names, "anharmonic_volume_exponent_l2"):
            assert math.isfinite(step["field_l1"][name])
        assert step["valid_counts"]["static_nodes"] == 2
        assert step["valid_counts"]["md_polymorph"] == 6  # three states of a pair for each draw
        assert math.isfinite(step["weighted_training_objective"])
    means = [step["field_l1"]["anharmonic_volume_exponent_mean"] for step in steps]
    assert means[0] == pytest.approx(4.0, rel=1e-5) and means[-1] < means[0] - 1e-3
    (validation,) = log_records(tmp_path / "run", "validation")
    for name in ("static_node_enthalpy_mae_eV_per_atom", "static_node_volume_mae_A3_per_atom"):
        assert math.isfinite(validation["cluster_weighted_mae"][name])


@pytest.mark.parametrize("detach", [False, True])
def test_instability_gate(tmp_path: Path, cache: Path, detach: bool) -> None:
    labels = tmp_path / "instability.parquet"
    pq.write_table(pa.table({"material_id": ["id-a"], "center_min_freq_THz": [-3.0]}), labels)
    provider = training_provider(tmp_path)
    model = offset_model(instability_gate="structure", instability_gate_detach=detach)
    config = training_config(
        cache, model=model, max_steps=4, data={"instability_labels": labels}, instability_gate_weight=1.0
    )
    train(config, run_dir=tmp_path / "run", query_provider=provider)
    steps = [record["field_l1"] for record in log_records(tmp_path / "run", "train")]
    assert len(steps) == 4
    entropies = [step["instability_gate_bce"] for step in steps]
    gates = [step["instability_gate_unstable"] for step in steps]
    assert entropies[0] == pytest.approx(math.log(2.0), rel=1e-5)  # the gate starts at 1/2
    assert all(later < earlier for earlier, later in pairwise(entropies))
    assert all(later > earlier for earlier, later in pairwise(gates))
    assert all(step["instability_unstable_fraction"] == 1.0 for step in steps)
    assert all(step["instability_offset_unstable"] < 0.0 for step in steps)
    offset, coefficients = trained_offset(tmp_path / "run", cache, provider, model)
    assert float(torch.sigmoid(coefficients.instability_logit)) > 0.5
    assert (offset <= 0.0).all()


def test_thermal_uma_features(tmp_path: Path, cache: Path) -> None:
    embeddings = np.random.default_rng(0).normal(size=(5, 4, 128)).astype(np.float32)
    np.save(cache / CHUNK / "node_embeddings.npy", embeddings)
    provider = training_provider(tmp_path)
    model = tiny_model(thermal_uma_features=True)
    run = tmp_path / "run"

    def run_to(step: int, **resume: Path) -> dict[str, torch.Tensor]:
        config = training_config(cache, model=model, max_steps=step, validation_interval=2)
        train(config, run_dir=run, query_provider=provider, **resume)
        return load_file(run / "last.safetensors")

    # The features are standardized with the statistics of the training structure (two atoms).
    tensors = run_to(2)
    first = json.loads((run / "train.jsonl").read_text().splitlines()[0])
    assert first["thermal_uma_statistics"]["atoms"] == 2.0
    mean = uma_invariants(torch.from_numpy(embeddings[:2]), model).double().mean(0).float()
    torch.testing.assert_close(tensors["model.head.thermal_uma_mean"], mean)
    resumed = run_to(4, resume=run / "last")
    torch.testing.assert_close(resumed["model.head.thermal_uma_mean"], mean)
    assert json.loads((run / "last.json").read_text())["step"] == 4
