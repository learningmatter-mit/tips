"""Configuration, checkpoints and small end-to-end runs of tips.training."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.distributed as dist

from tips.checkpoint import load_model_bundle
from tips.data import CACHE_FORMAT_VERSION, CACHE_LABEL_FIELDS
from tips.evaluation import evaluate
from tips.model import ModelConfig, ThermoModel
from tips.training import (
    GIBBS_FIELD,
    ExperimentConfig,
    GradientSpikeGuard,
    LoaderConfig,
    SpikeRecovery,
    TrainingConfig,
    learning_rate_at_step,
    load_checkpoint,
    loss_weight_multipliers,
    save_checkpoint,
    spike_guard_norm,
    train,
)


def _write_tiny_cache(root: Path, train: int = 4, validation: int = 2) -> Path:
    """A finalized cache of two-atom structures, enough for train() with a synthetic provider."""

    count = train + validation
    generator = np.random.default_rng(0)
    chunk = root / "rank-00000" / "chunk-000000"
    chunk.mkdir(parents=True)
    arrays = {
        "node_ptr": np.arange(0, 2 * count + 1, 2),
        "atomic_numbers": np.tile([14, 8], count),
        "node_embeddings": generator.normal(size=(2 * count, 4, 16)).astype(np.float32),
        "positions_A": np.zeros((2 * count, 3), dtype=np.float32),
        "cells_A": np.repeat(3.0 * np.eye(3, dtype=np.float32)[None], count, axis=0),
        "pbc": np.ones((count, 3), dtype=np.bool_),
        "edge_ptr": np.arange(0, 2 * count + 1, 2),
        "edge_index": np.tile([[0, 1], [1, 0]], count),  # local to each structure
        "edge_vectors_A": np.tile([[1.6, 0.2, 0.0], [-1.6, -0.2, 0.0]], (count, 1)).astype(
            np.float32
        ),
        "cell_offsets": np.zeros((2 * count, 3), dtype=np.int32),
        "static_energy_eV_per_atom": np.zeros(count, dtype=np.float32),
        "qha_reference_energy_eV_per_atom": np.zeros(count, dtype=np.float32),
        "foundation_alignment_error_eV_per_atom": np.zeros(count, dtype=np.float32),
        "melting_point_K": np.full(count, 1500.0, dtype=np.float32),
        "qha_temperature_ptr": np.arange(count + 1),
        "qha_volume_ptr": np.arange(count + 1),
        "qha_surface_ptr": np.arange(count + 1),
        "qha_temperatures_K": np.full(count, 300.0),
        "qha_volume_A3_per_atom": np.full(count, 10.0),
        "qha_energy_eV_per_atom": np.zeros(count),
        "qha_free_energy_eV_per_atom": np.zeros(count),
        "qha_entropy_eV_per_atom_K": np.zeros(count),
    }
    for name, value in arrays.items():
        with (chunk / f"{name}.npy").open("wb") as handle:
            np.save(handle, value, allow_pickle=False)
    rows = [
        {
            "material_id": f"m{index}",
            "representative_id": f"m{index}",
            "cluster_size": 1,
            "split": "train" if index < train else "validation",
            "chunk_path": "rank-00000/chunk-000000",
            "chunk_row": index,
        }
        for index in range(count)
    ]
    pq.write_table(pa.Table.from_pylist(rows), root / "split_manifest.parquet")
    manifest = {
        "format_version": CACHE_FORMAT_VERSION,
        "split_manifest": "split_manifest.parquet",
        "query_specs": {
            "train": {"layout": "dynamic_paired", "pressure_range_GPa": [0.0, 10.0]},
            "validation": {
                "layout": "fixed_cartesian",
                "temperature_K": [600.0],
                "pressure_GPa": [0.0],
            },
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


class _SyntheticProvider:
    """Deterministic labels (G and V) for every draw. ``draws`` lists the training draws."""

    def __init__(self) -> None:
        self.epoch = 0
        self.draws: list[tuple[int, int]] = []

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __call__(self, primitives, *, material_id, sample_index, draw_index, query_kind, **_):
        del primitives, sample_index
        index = int(str(material_id)[1:])
        if query_kind == "train":
            self.draws.append((self.epoch, int(draw_index)))
            temperature = np.asarray([300.0 + 100.0 * (int(draw_index) % 5), 1200.0])
            pressure = np.asarray([0.5 * (int(draw_index) % 3), 4.0])
        else:
            temperature, pressure = np.asarray([600.0]), np.asarray([0.0])
        targets = np.zeros((temperature.size, len(CACHE_LABEL_FIELDS)))
        targets[:, 0] = -1.0e-5 * (1.0 + index % 3) * temperature
        targets[:, 1] = 10.0 + 0.5 * (index % 2) + 1.0e-4 * temperature - 0.05 * pressure
        valid = np.zeros(targets.shape, dtype=np.bool_)
        valid[:, :2] = True
        return {
            "query_temperature_K": temperature,
            "query_pressure_GPa": pressure,
            "targets": targets,
            "target_valid": valid,
        }


class _FailingProvider(_SyntheticProvider):
    """A synthetic provider whose training draws fail after ``serve`` of them (a preempted job)."""

    def __init__(self, serve: int) -> None:
        super().__init__()
        self.serve = serve

    def __call__(self, primitives, *, query_kind, **kwargs):
        if query_kind == "train" and len(self.draws) >= self.serve:
            raise RuntimeError("preempted")
        return super().__call__(primitives, query_kind=query_kind, **kwargs)


def _tiny_experiment(cache: Path, **training: object) -> ExperimentConfig:
    defaults = {
        "max_steps": 30,
        "warmup_steps": 2,
        "validation_interval": 10,
        "log_interval": 1,
        "gradient_skip_factor": 50.0,
    }
    return ExperimentConfig(
        cache_root=cache,
        model=ModelConfig(embedding_dim=16, hidden_dim=8, num_rbf=4, num_layers=1, backend="torch"),
        loader=LoaderConfig(max_atoms=64, max_structures=1, num_workers=0, pin_memory=False),
        training=TrainingConfig(**(defaults | training)),
    )


def _events(run_dir: Path, name: str) -> list[dict]:
    return [
        record
        for record in map(json.loads, (run_dir / "train.jsonl").read_text().splitlines())
        if record["event"] == name
    ]


def _train_records(run_dir: Path) -> list[dict]:
    return [
        {key: value for key, value in record.items() if key != "time_unix"}
        for record in _events(run_dir, "train")
    ]


def _checkpoint_arguments(config: ExperimentConfig, metrics: dict[str, float], step: int) -> dict:
    return {
        "step": step,
        "epoch": 2,
        "best_validation_metrics": metrics,
        "config": config,
    }


def _stepped_model(config: ExperimentConfig) -> tuple[ThermoModel, torch.optim.Optimizer]:
    """A model after one optimizer step, so that the optimizer has state."""

    model = ThermoModel(config.model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.0e-4)
    sum(parameter.sum() for parameter in model.parameters()).backward()
    optimizer.step()
    return model, optimizer


def _assert_weights(module: torch.nn.Module, expected: dict[str, torch.Tensor]) -> None:
    for name, value in module.state_dict().items():
        torch.testing.assert_close(value, expected[name])


SMALL = ExperimentConfig(model=ModelConfig(hidden_dim=8, num_rbf=4, num_layers=1))


def test_experiment_config_from_yaml(tmp_path: Path) -> None:
    path = tmp_path / "pretrain.yaml"
    path.write_text(
        "seed: 9\ncache_root: cache\nmodel: {hidden_dim: 16}\nloader: {max_atoms: 32}\n"
        "optimizer: {weight_decay: 0.00001}\nprovider: {queries_per_material: 8}\ntraining:\n"
        "  physics_query_modes: [0, 3]\n"
        "  loss_weight_schedules: {polymorph: [[0.5, 1], [1, 2]], qha: [[0.5, 1.0], [1.0, 0.25]]}\n",
        encoding="utf-8",
    )
    config = ExperimentConfig.from_yaml(path)
    assert (config.seed, config.model.hidden_dim, config.loader.max_atoms) == (9, 16, 32)
    assert config.optimizer.weight_decay == pytest.approx(1.0e-5)
    assert config.provider["queries_per_material"] == 8
    assert config.training.physics_query_modes == (0, 3)
    # Schedules become tuples of floats in the order of LOSS_WEIGHT_GROUPS.
    schedules = {"qha": ((0.5, 1.0), (1.0, 0.25)), "polymorph": ((0.5, 1.0), (1.0, 2.0))}
    assert list(config.training.loss_weight_schedules.items()) == list(schedules.items())
    assert ExperimentConfig.from_mapping(json.loads(json.dumps(config.to_dict()))) == config


@pytest.mark.parametrize(
    "mapping, message",
    [
        ({"pilots": []}, "Unknown experiment"),
        ({"training": {"mixed_precision": "bfloat16"}}, "Unknown training"),
        ({"training": {"gradient_skip_factor": 0.5}}, "gradient_skip_factor"),
        ({"training": {"loss_weight_schedules": {"qha": [[0.5, 1.0], [0.5, 0.25]]}}}, "increase strictly"),
        ({"training": {"instability_gate_weight": 0.1}}, "instability_gate"),
    ],
)
def test_experiment_config_rejects_unknown_keys_and_bad_values(mapping: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ExperimentConfig.from_mapping(mapping)


def test_warmup_and_cosine_schedule_boundaries() -> None:
    values = [
        learning_rate_at_step(step, base_learning_rate=1.0, warmup_steps=2, max_steps=6)
        for step in range(7)
    ]
    assert values[0] == pytest.approx(0.5)
    assert values[1] == pytest.approx(1.0)
    assert values[2] == pytest.approx(1.0)
    assert values[6] == pytest.approx(0.0)
    assert values[2:] == sorted(values[2:], reverse=True)


def test_checkpoint_round_trip(tmp_path: Path) -> None:
    model, optimizer = _stepped_model(SMALL)
    expected = {name: value.clone() for name, value in model.state_dict().items()}
    metrics = {name: float(index + 1) / 100.0 for index, name in enumerate(CACHE_LABEL_FIELDS)}
    save_checkpoint(tmp_path / "best", model, optimizer, **_checkpoint_arguments(SMALL, metrics, 7))
    metadata = json.loads((tmp_path / "best.json").read_text(encoding="utf-8"))
    assert metadata["step"] == 7 and metadata["best_validation_metrics"] == pytest.approx(metrics)

    restored = ThermoModel(SMALL.model)
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1.0e-2)
    state = load_checkpoint(tmp_path / "best.json", restored, optimizer=restored_optimizer)
    assert (state.step, state.epoch) == (7, 2)
    assert state.learning_rate == pytest.approx(3.0e-4)
    assert state.best_validation_metrics == pytest.approx(metrics)
    _assert_weights(restored, expected)
    assert restored_optimizer.state_dict()["state"]



def test_train_and_evaluate_a_tiny_model(tmp_path: Path) -> None:
    cache = _write_tiny_cache(tmp_path / "cache")
    experiment = _tiny_experiment(cache, max_steps=60, validation_interval=20)
    provider, run_dir = _SyntheticProvider(), tmp_path / "run"
    result = train(experiment, run_dir=run_dir, query_provider=provider)
    assert result.step == 60
    assert len(provider.draws) == 60 and len(set(provider.draws)) == 60
    validations = [record["cluster_weighted_mae"][GIBBS_FIELD] for record in _events(run_dir, "validation")]
    assert len(validations) == 3 and validations[-1] < validations[0]

    # The evaluation of the best checkpoint gives its validation error, whatever the chunk size.
    tables = []
    for limit in (1, 1_000):
        evaluation = evaluate(
            experiment,
            checkpoint=run_dir / "best",
            output_dir=tmp_path / f"evaluation-{limit}",
            query_provider=_SyntheticProvider(),
            split="validation",
            max_structures_per_batch=2,
            max_expanded_atom_queries=limit,
        )
        fields = evaluation.metrics["fields"]
        assert fields[GIBBS_FIELD]["macro_cluster"]["mae"] == pytest.approx(1000.0 * min(validations), rel=1e-3)
        assert (evaluation.output_dir / "report.md").is_file()
        tables.append(pq.read_table(evaluation.output_dir / "predictions.parquet").to_pandas())
    pd.testing.assert_frame_equal(*tables, rtol=1e-6)


def test_a_run_writes_its_best_model_and_starts_from_a_checkpoint(tmp_path: Path) -> None:
    cache = _write_tiny_cache(tmp_path / "cache")
    experiment = _tiny_experiment(cache, max_steps=4, validation_interval=2)
    result = train(experiment, run_dir=tmp_path / "first", query_provider=_SyntheticProvider())
    best = ThermoModel(experiment.model)
    state = load_checkpoint(tmp_path / "first" / "best", best)
    bundled, payload = load_model_bundle(tmp_path / "first", backend="torch")
    assert payload["metadata"]["training_step"] == state.step
    metrics = json.loads((tmp_path / "first" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["validation_cluster_weighted_mae"] == pytest.approx(result.best_validation_metrics, nan_ok=True)
    _assert_weights(bundled, best.state_dict())

    # Without a learning rate the weights stay those of init_checkpoint.
    tuned = replace(
        experiment,
        init_checkpoint=tmp_path / "first" / "best",
        optimizer=replace(experiment.optimizer, learning_rate=1.0e-30, weight_decay=0.0),
    )
    train(tuned, run_dir=tmp_path / "second", query_provider=_SyntheticProvider())
    after = ThermoModel(experiment.model)
    load_checkpoint(tmp_path / "second" / "last", after)
    _assert_weights(after, best.state_dict())
    other = replace(tuned, model=replace(experiment.model, hidden_dim=16))
    with pytest.raises(ValueError, match="model configuration"):
        train(other, run_dir=tmp_path / "third", query_provider=_SyntheticProvider())


def test_resume_continues_the_schedule_and_the_optimizer(tmp_path: Path) -> None:
    """A run preempted after its validation at step 20 and resumed: same schedule, and the scheduled weights act."""

    cache = _write_tiny_cache(tmp_path / "cache")
    experiment = _tiny_experiment(cache, loss_weight_schedules={"qha": [[0.5, 1.0], [0.6, 0.0]]})
    train(_tiny_experiment(cache), run_dir=tmp_path / "off", query_provider=_SyntheticProvider())
    train(experiment, run_dir=tmp_path / "on", query_provider=_SyntheticProvider())
    off, on = _train_records(tmp_path / "off"), _train_records(tmp_path / "on")
    # Updates 0-15 (progress <= 0.5) have full weights, so the losses agree up to step index 16.
    for before, after in zip(off[:17], on[:17], strict=True):
        assert before["field_l1"] == after["field_l1"], before["step"]
    assert off[17]["field_l1"] != on[17]["field_l1"]

    run_dir = tmp_path / "resumed"
    with pytest.raises(RuntimeError, match="preempted"):
        train(experiment, run_dir=run_dir, query_provider=_FailingProvider(serve=20))
    assert json.loads((run_dir / "last.json").read_text())["step"] == 20
    train(experiment, run_dir=run_dir, resume=run_dir / "last", query_provider=_SyntheticProvider())
    resumed = _train_records(run_dir)
    assert [record["step"] for record in resumed] == list(range(1, 31))
    assert [event["step"] for event in _events(run_dir, "start")] == [0, 20]
    schedules = experiment.training.loss_weight_schedules
    for uninterrupted, again in zip(on, resumed, strict=True):  # a record follows the update of the step before
        expected = loss_weight_multipliers(schedules, again["step"] - 1, 30)
        assert again["loss_weight_multipliers"] == uninterrupted["loss_weight_multipliers"] == expected
        assert again["learning_rate"] == uninterrupted["learning_rate"]


def test_gradient_spike_guard_skips_non_finite_and_outlying_norms() -> None:
    guard = GradientSpikeGuard(50.0, window=10, warmup=5, max_consecutive=2)
    assert not any(guard.skip(norm) for norm in (100.0, 120.0, 90.0, 110.0, 105.0))
    assert guard.skip(float("inf")) and guard.skip(1.0e9)  # non-finite, then > 50 x median
    assert not guard.skip(300.0)  # 3 x median is a normal fluctuation
    assert guard.skipped == 2 and guard.consecutive == 0
    assert 1.0e9 not in guard.norms
    guard.skip(float("nan"))
    guard.skip(float("nan"))
    with pytest.raises(FloatingPointError, match="consecutive"):
        guard.skip(float("nan"))
    early = GradientSpikeGuard(50.0, warmup=5)
    assert not early.skip(1.0e6)  # no median yet: only non-finite norms are spikes


def test_spike_guard_norm_keeps_non_finite_norms_infinite_across_ranks(tmp_path: Path) -> None:
    assert spike_guard_norm(torch.tensor(3.5)) == 3.5
    assert math.isnan(spike_guard_norm(torch.tensor(math.nan)))
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1
    )
    try:
        assert spike_guard_norm(torch.tensor(3.5), synchronize=True) == 3.5
        # torch.nan_to_num would turn +inf into the largest finite float by default.
        for value in (math.inf, math.nan, -math.inf):
            assert spike_guard_norm(torch.tensor(value), synchronize=True) == math.inf
    finally:
        dist.destroy_process_group()


def test_spike_recovery_restores_the_newest_confirmed_snapshot() -> None:
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-2)
    guard = GradientSpikeGuard(50.0, window=10, warmup=3, max_consecutive=4)
    recovery = SpikeRecovery(2, 3, 2)
    states: dict[int, tuple] = {}
    recovery.start(0, model, optimizer)

    def state() -> tuple:
        return (
            {name: value.clone() for name, value in model.state_dict().items()},
            copy.deepcopy(optimizer.state_dict()["state"]),
        )

    def assert_state(expected: tuple) -> None:
        weights, moments = expected
        for name, value in model.state_dict().items():
            assert torch.equal(value, weights[name])
        for index, values in optimizer.state_dict()["state"].items():
            for key, value in values.items():
                assert torch.equal(value, moments[index][key])

    def run(step: int, norm: float) -> int | None:
        """One loop iteration as train() runs it. Returns the restored step, if any."""

        recovery.observe(step, model, optimizer, guard)
        states.setdefault(step, state())
        optimizer.zero_grad()
        model(torch.randn(4, 3)).square().sum().backward()
        if guard.skip(norm):
            recovery.skipped()
            return recovery.restore(model, optimizer, guard) if recovery.should_restore(guard) else None
        optimizer.step()
        return None

    for step in range(10):  # restore points at 0 (start), 3, 6, 9 (pending)
        assert run(step, 1.0) is None
    assert [point.step for point in recovery.points] == [3, 6]
    assert recovery.pending is not None and recovery.pending.step == 9
    assert run(10, math.inf) is None  # one skip drops the pending snapshot
    assert recovery.pending is None
    restored = run(11, 1.0e9)  # the second consecutive skip restores the newest point
    assert restored == 6 and recovery.restores == 1 and guard.consecutive == 0
    assert_state(states[6])
    # Resumed at step 6, a cascade before 3 clean steps confirmed the point anew falls back.
    assert run(6, 1.0) is None and run(7, 1.0) is None
    assert run(8, math.inf) is None
    assert run(9, math.inf) == 3 and recovery.restores == 2
    assert_state(states[3])
    assert [point.step for point in recovery.points] == [3]
    # The snapshot tensors are not shared with the live state: the restored point is unchanged.
    for step in range(3, 6):
        assert run(step, 1.0) is None
    assert torch.equal(recovery.points[-1].model["weight"], states[3][0]["weight"])
    # Past the restore limit the guard ends the run.
    for step in range(6, 10):
        assert run(step, math.inf) is None
    with pytest.raises(FloatingPointError, match="consecutive"):
        run(10, math.inf)


class _CascadeInjector:
    """The ``at``-th optimizer step shifts one weight. Gradient norms are infinite until the weight changes again."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, at: int | None) -> None:
        self.at = at
        self.calls = 0
        self.marker: tuple[torch.Tensor, float] | None = None
        original_step = torch.optim.AdamW.step
        original_clip = torch.nn.utils.clip_grad_norm_

        def step(optimizer, *args, **kwargs):
            result = original_step(optimizer, *args, **kwargs)
            self.calls += 1
            if self.calls == self.at:
                with torch.no_grad():
                    weight = optimizer.param_groups[0]["params"][0]
                    weight.view(-1)[17] += 0.25
                    self.marker = (weight, float(weight.view(-1)[17]))
            return result

        def clip(parameters, *args, **kwargs):
            norm = original_clip(parameters, *args, **kwargs)
            if self.marker is not None and float(self.marker[0].view(-1)[17]) == self.marker[1]:
                return torch.full_like(norm, math.inf)
            return norm

        monkeypatch.setattr(torch.optim.AdamW, "step", step)
        monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)


def test_spike_recovery_trains_through_a_synthetic_cascade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = _write_tiny_cache(tmp_path / "cache")
    injector = _CascadeInjector(monkeypatch, at=12)
    schedule = {"max_steps": 40}
    with pytest.raises(FloatingPointError, match="consecutive"):  # without recovery
        train(
            _tiny_experiment(cache, **schedule),
            run_dir=tmp_path / "off",
            query_provider=_SyntheticProvider(),
        )
    assert len(_events(tmp_path / "off", "skipped_step")) == 20  # the 21st raises

    injector.calls, injector.marker = 0, None
    provider = _SyntheticProvider()
    training = schedule | {"spike_recovery_consecutive": 3, "spike_recovery_interval": 4}
    result = train(
        _tiny_experiment(cache, **training), run_dir=tmp_path / "on", query_provider=provider
    )
    assert result.step == 40
    (event,) = _events(tmp_path / "on", "spike_recovery")
    # The 12th update (step 11) broke the weights. Steps 12-14 are skipped, and the third skip restores the newest point
    # confirmed by 4 clean steps, which was taken at step 8 and confirmed at 12, right before the cascade.
    assert event["cascade_start_step"] == 12 and event["step"] == 14
    assert event["restored_step"] == 8 and event["restores"] == 1
    skipped = [record["step"] for record in _events(tmp_path / "on", "skipped_step")]
    assert skipped == [12, 13, 14]
    # The step counter (and learning-rate schedule) went back while the data stream went on:
    # 40 training steps plus the 7 undone ones consumed 47 batches, none of them twice.
    steps = [record["step"] for record in _events(tmp_path / "on", "train")]
    assert steps == list(range(1, 15)) + list(range(9, 41))
    assert len(provider.draws) == 47 and len(set(provider.draws)) == 47
    assert json.loads((tmp_path / "on" / "last.json").read_text())["spike_recovery_restores"] == 1
    stop = _events(tmp_path / "on", "stop")[-1]
    assert stop["spike_recovery_restores"] == 1


def test_spike_recovery_counts_restores_across_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = _write_tiny_cache(tmp_path / "cache")
    injector = _CascadeInjector(monkeypatch, at=12)
    training = {
        "spike_recovery_consecutive": 3,
        "spike_recovery_interval": 4,
        "spike_recovery_max_restores": 1,
        "max_steps": 50,
    }
    first = _tiny_experiment(cache, **training)
    # Stop after step 20 (its validation saved last with one restore), as a preempted job would.
    stopped = _tiny_experiment(cache, **(training | {"max_steps": 20}))
    train(stopped, run_dir=tmp_path / "run", query_provider=_SyntheticProvider())
    metadata = json.loads((tmp_path / "run" / "last.json").read_text())
    assert metadata["step"] == 20 and metadata["spike_recovery_restores"] == 1
    state = load_checkpoint(tmp_path / "run" / "last", ThermoModel(first.model))
    assert state.spike_recovery_restores == 1
    # Resumed with the full schedule: a second cascade finds the restore budget spent.
    injector.calls, injector.marker, injector.at = 0, None, 3
    with pytest.raises(FloatingPointError, match="consecutive"):
        train(
            first,
            run_dir=tmp_path / "run",
            resume=tmp_path / "run" / "last",
            query_provider=_SyntheticProvider(),
        )
    assert len(_events(tmp_path / "run", "spike_recovery")) == 1
