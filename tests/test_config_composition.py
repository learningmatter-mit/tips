"""Experiment configs composed of included YAML files, and their run records (configs/README.md)."""

from __future__ import annotations

import importlib
import json
import os
import warnings
from pathlib import Path

import pytest
import torch
import yaml

from tips.training import (
    CONFIG_INCLUDE_KEY,
    GIBBS_FIELD,
    RESOLVED_CONFIG_FILENAME,
    ExperimentConfig,
    TrainingResult,
    merge_config_mappings,
    resolve_config,
    save_checkpoint,
    save_resolved_config,
)

ROOT = Path(__file__).resolve().parents[1]
# The base config (tips.fit.base): each member's flat experiment config, and the same composed from fragments.
BASE_CONFIG = ROOT / "configs" / "base" / "tip-0p1.yaml"
# Where the base config's dataset names resolve in these tests (TIPS_DATA_ROOT). Nothing is read there.
DATA_ROOT = Path("/tips-data")
TRUNKS = ("esen", "painn")


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path.resolve()


def test_merge_is_deep_and_later_values_win() -> None:
    base = {
        "seed": 1,
        "model": {"hidden_dim": 8, "num_layers": 2},
        "training": {"physics_query_modes": [0, 3], "loss_weight_schedules": {"qha": [[0.0, 1.0]]}},
        "provider": {"zero_point": "include"},
    }
    override = {
        "model": {"hidden_dim": 16},
        "training": {"physics_query_modes": [0], "loss_weight_schedules": {"gate": [[1.0, 2.0]]}},
        "provider": None,
        "loader": {"max_atoms": 4},
    }
    merged = merge_config_mappings(base, override)
    assert merged == {
        "seed": 1,
        "model": {"hidden_dim": 16, "num_layers": 2},
        "training": {
            "physics_query_modes": [0],
            "loss_weight_schedules": {"qha": [[0.0, 1.0]], "gate": [[1.0, 2.0]]},
        },
        "provider": None,
        "loader": {"max_atoms": 4},
    }
    assert merge_config_mappings({"a": 1}, {"a": {"b": 2}}) == {"a": {"b": 2}}
    assert merge_config_mappings({"a": {"b": 2}}, {"a": 3}) == {"a": 3}
    # The inputs are left unchanged and share nothing with the result.
    assert base["model"] == {"hidden_dim": 8, "num_layers": 2}
    merged["training"]["physics_query_modes"].append(5)
    merged["training"]["loss_weight_schedules"]["qha"][0][1] = 9.0
    assert override["training"]["physics_query_modes"] == [0]
    assert base["training"]["loss_weight_schedules"]["qha"] == [[0.0, 1.0]]


def test_includes_merge_in_order_and_the_files_own_keys_win(tmp_path: Path) -> None:
    first = write(tmp_path / "a.yaml", "seed: 1\nmodel:\n  hidden_dim: 8\n  num_layers: 2\n")
    second = write(tmp_path / "b.yaml", "seed: 2\nmodel:\n  hidden_dim: 16\n")
    top = write(
        tmp_path / "top.yaml", "include:\n  - a.yaml\n  - b.yaml\nmodel:\n  num_layers: 4\n"
    )
    resolved = resolve_config(top)
    assert resolved.mapping == {"seed": 2, "model": {"hidden_dim": 16, "num_layers": 4}}
    assert resolved.sources == (first, second, top)
    config = ExperimentConfig.from_yaml(top)
    assert (config.seed, config.model.hidden_dim, config.model.num_layers) == (2, 16, 4)
    single = write(tmp_path / "single.yaml", "include: a.yaml\nseed: 5\n")
    assert resolve_config(single).mapping == {
        "seed": 5,
        "model": {"hidden_dim": 8, "num_layers": 2},
    }
    empty = write(tmp_path / "empty_include.yaml", "include: []\nseed: 6\n")
    assert resolve_config(empty).mapping == {"seed": 6}


def test_nested_includes_resolve_relative_to_the_including_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(
        tmp_path / "shared" / "base.yaml", "seed: 1\nloader:\n  max_atoms: 100\n  num_workers: 0\n"
    )
    write(tmp_path / "recipes" / "parts" / "batch.yaml", "loader:\n  max_atoms: 200\n")
    recipe = write(
        tmp_path / "recipes" / "recipe.yaml",
        "include:\n  - ../shared/base.yaml\n  - parts/batch.yaml\nloader:\n  max_structures: 3\n",
    )
    top = write(tmp_path / "configs" / "top.yaml", "include: [../recipes/recipe.yaml]\nseed: 7\n")
    expected = {"seed": 7, "loader": {"max_atoms": 200, "num_workers": 0, "max_structures": 3}}
    # The working directory plays no part, also for a relative top-level path.
    monkeypatch.chdir(tmp_path / "shared")
    resolved = resolve_config(Path(os.path.relpath(top)))
    assert resolved.mapping == expected
    assert [path.name for path in resolved.sources] == [
        "base.yaml",
        "batch.yaml",
        "recipe.yaml",
        "top.yaml",
    ]
    config = ExperimentConfig.from_yaml(top)
    assert (config.seed, config.loader.max_atoms, config.loader.max_structures) == (7, 200, 3)
    # Absolute include paths work, and a symlinked file resolves includes from its target.
    elsewhere = write(tmp_path / "elsewhere" / "absolute.yaml", f"include: [{recipe}]\nseed: 7\n")
    assert resolve_config(elsewhere).mapping == expected
    link = tmp_path / "links" / "top.yaml"
    link.parent.mkdir()
    link.symlink_to(top)
    assert resolve_config(link).mapping == expected


def test_include_cycles_are_errors_and_shared_fragments_are_not(tmp_path: Path) -> None:
    write(tmp_path / "a.yaml", "include: [sub/b.yaml]\n")
    write(tmp_path / "sub" / "b.yaml", "include: [c.yaml]\n")
    write(tmp_path / "sub" / "c.yaml", "include: [../a.yaml]\n")
    with pytest.raises(ValueError, match=r"a\.yaml -> \S+b\.yaml -> \S+c\.yaml -> \S+a\.yaml$"):
        resolve_config(tmp_path / "a.yaml")
    # Two fragments may include one base. Each fragment is resolved before it is merged, so the later one applies the
    # values of the base again (hidden_dim 8 after the 16 of left.yaml).
    write(tmp_path / "base.yaml", "seed: 1\nmodel:\n  hidden_dim: 8\n")
    write(tmp_path / "left.yaml", "include: base.yaml\nmodel:\n  hidden_dim: 16\n")
    write(tmp_path / "right.yaml", "include: base.yaml\nseed: 3\n")
    diamond = write(tmp_path / "diamond.yaml", "include: [left.yaml, right.yaml]\n")
    resolved = resolve_config(diamond)
    assert resolved.mapping == {"seed": 3, "model": {"hidden_dim": 8}}
    assert [path.name for path in resolved.sources] == [
        "base.yaml",
        "left.yaml",
        "base.yaml",
        "right.yaml",
        "diamond.yaml",
    ]


def test_include_errors(tmp_path: Path) -> None:
    write(tmp_path / "missing.yaml", "include: [nowhere.yaml]\n")
    with pytest.raises(FileNotFoundError, match="nowhere.yaml"):
        resolve_config(tmp_path / "missing.yaml")
    write(tmp_path / "bad.yaml", "include: [[a.yaml]]\n")
    with pytest.raises(TypeError, match="include must be a path or a list of paths"):
        resolve_config(tmp_path / "bad.yaml")
    write(tmp_path / "empty.yaml", "")
    with pytest.raises(TypeError, match="mapping at its root"):
        ExperimentConfig.from_yaml(tmp_path / "empty.yaml")
    # include is a top-level key. Within a section it is an unknown key.
    write(tmp_path / "inner.yaml", "model:\n  include: list.yaml\n")
    with pytest.raises(ValueError, match="Unknown model keys"):
        ExperimentConfig.from_yaml(tmp_path / "inner.yaml")


def production(tmp_path: Path, trunk: str) -> tuple[Path, Path]:
    """The flat config of a base member (tips.fit.base), and the same config composed of a shared and a trunk
    fragment. Dataset names resolve under DATA_ROOT."""

    from tips.fit import base as fit_base

    with pytest.MonkeyPatch.context() as environment:
        environment.delenv("TIPS_CATALOG", raising=False)
        environment.setenv("TIPS_DATA_ROOT", str(DATA_ROOT))
        config = fit_base.load_config(BASE_CONFIG)
    flat = fit_base.member_config(config, trunk, 0, tmp_path / "runs")
    flat_path = write(tmp_path / f"flat_{trunk}.yaml", yaml.safe_dump(flat, sort_keys=False))
    write(tmp_path / "fragments" / "shared.yaml", yaml.safe_dump(fit_base.fill(config["experiment"], 42),
                                                                  sort_keys=False))
    for t in TRUNKS:
        write(tmp_path / "fragments" / f"{t}.yaml", yaml.safe_dump(config["trunks"][t]["experiment"], sort_keys=False))
    composed = write(tmp_path / f"composed_{trunk}.yaml",
                     f"include:\n  - fragments/shared.yaml\n  - fragments/{trunk}.yaml\nrun_root: {tmp_path / 'runs'}\n"
                     "seed: 42\n")
    return composed, flat_path


@pytest.mark.parametrize("trunk", TRUNKS)
def test_composed_configs_equal_their_flat_configs(trunk: str, tmp_path: Path) -> None:
    composed, flat = production(tmp_path, trunk)
    assert CONFIG_INCLUDE_KEY in yaml.safe_load(composed.read_text(encoding="utf-8"))
    new = ExperimentConfig.from_yaml(composed)
    old = ExperimentConfig.from_yaml(flat)
    assert new == old
    assert new.to_dict() == old.to_dict()
    # The checkpoint metadata is the same text.
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=old.optimizer.learning_rate)
    for label, config in (("composed", new), ("flat", old)):
        save_checkpoint(
            tmp_path / label,
            model,
            optimizer,
            step=0,
            epoch=0,
            best_validation_metrics={},
            config=config,
        )
    saved_text = (tmp_path / "composed.json").read_text(encoding="utf-8")
    assert saved_text == (tmp_path / "flat.json").read_text(encoding="utf-8")
    saved = json.loads(saved_text)["config"]
    assert saved == new.to_dict()
    assert ExperimentConfig.from_mapping(saved) == old
    # The run record is a flat config that loads as the same config.
    record = save_resolved_config(resolve_config(composed), tmp_path / "run")
    assert CONFIG_INCLUDE_KEY not in yaml.safe_load(record.read_text(encoding="utf-8"))
    assert ExperimentConfig.from_yaml(record) == old


def test_a_trunk_fragment_replaces_the_trunk_of_a_flat_config(tmp_path: Path) -> None:
    _, esen = production(tmp_path, "esen")
    _, painn = production(tmp_path / "p", "painn")
    mix = write(tmp_path / "esen_to_painn.yaml", f"include:\n  - {esen}\n  - {tmp_path / 'fragments' / 'painn.yaml'}\n"
                f"run_root: {tmp_path / 'p' / 'runs'}\n")
    assert ExperimentConfig.from_yaml(mix) == ExperimentConfig.from_yaml(painn)


def test_run_record_is_replaced_with_a_warning_when_the_config_changed(tmp_path: Path) -> None:
    fragment = write(tmp_path / "configs" / "fragment.yaml", "model:\n  hidden_dim: 8\n")
    top = write(tmp_path / "configs" / "top.yaml", "include: fragment.yaml\nseed: 3\n")
    run = tmp_path / "run"
    record = save_resolved_config(resolve_config(top), run)
    assert record == run / RESOLVED_CONFIG_FILENAME
    text = record.read_text(encoding="utf-8")
    assert f"#   {fragment}\n#   {top}\n" in text
    assert yaml.safe_load(text) == {"model": {"hidden_dim": 8}, "seed": 3}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        save_resolved_config(resolve_config(top), run)
    write(fragment, "model:\n  hidden_dim: 16\n")
    with pytest.warns(UserWarning, match="differs from the one recorded"):
        save_resolved_config(resolve_config(top), run)
    assert ExperimentConfig.from_yaml(record).model.hidden_dim == 16


def test_training_entrypoint_records_the_resolved_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train_pretrained = importlib.import_module("tips.fit.train.train_pretrained")
    trained = []

    def fake_train(config: ExperimentConfig, *, run_dir: Path, **_: object) -> TrainingResult:
        trained.append(config)
        return TrainingResult(Path(run_dir), 0, {GIBBS_FIELD: 0.0})

    class Provider:
        def diagnostics(self) -> dict[str, int]:
            return {}

    monkeypatch.setattr(train_pretrained, "train", fake_train)
    monkeypatch.setattr(train_pretrained, "build_provider", lambda config, attempts: Provider())
    monkeypatch.delenv("RANK", raising=False)
    run = tmp_path / "run"
    composed, flat = production(tmp_path, "esen")
    arguments = ["--config", str(composed), "--run-dir", str(run)]
    assert train_pretrained.main(arguments) == 0
    expected = ExperimentConfig.from_yaml(flat)
    assert trained == [expected]
    assert ExperimentConfig.from_yaml(run / RESOLVED_CONFIG_FILENAME) == expected
