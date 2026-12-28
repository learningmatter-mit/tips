"""Model bundles and the model configuration recorded in training checkpoints."""

import json
from dataclasses import replace

import pytest
import torch
from test_model import _physical_config

from tips.checkpoint import load_model_bundle, save_model_bundle
from tips.model import ModelConfig, ThermoModel
from tips.training import ExperimentConfig, load_checkpoint, save_checkpoint

CONFIG = ModelConfig(hidden_dim=8, num_rbf=4, num_layers=1, backend="torch")


def test_model_bundle_round_trip(tmp_path):
    model = ThermoModel(CONFIG)
    metadata, metrics = {"training_step": 12}, {"validation_loss": 0.25}
    destination = save_model_bundle(tmp_path / "bundle", model, metadata=metadata, metrics=metrics)
    restored, payload = load_model_bundle(destination, backend="torch")
    assert restored.config == CONFIG
    assert payload["metadata"]["training_step"] == 12
    assert json.loads((destination / "metrics.json").read_text())["validation_loss"] == 0.25
    for name, value in restored.state_dict().items():
        assert torch.equal(value, model.state_dict()[name])


def test_missing_bundle_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="model bundle"):
        load_model_bundle(tmp_path / "missing")


def test_training_checkpoint_loads_only_into_the_same_physical_model(tmp_path):
    config = _physical_config(gruneisen_compression_cap=1.0)
    model = ThermoModel(config)
    save_checkpoint(
        tmp_path / "last",
        model,
        torch.optim.AdamW(model.parameters()),
        step=1,
        epoch=0,
        best_validation_metrics={},
        config=ExperimentConfig(model=config, sidecar_root=tmp_path),
    )

    def load(**changes) -> None:
        load_checkpoint(tmp_path / "last", ThermoModel(replace(config, **changes)))

    load(response_derivatives="jvp", fused_query_modes=False)  # execution options
    for changes in ({"hidden_dim": 8}, {"gruneisen_compression_cap": None}):
        with pytest.raises(ValueError, match="configuration"):
            load(**changes)
