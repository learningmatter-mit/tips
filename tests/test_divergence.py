"""Loss rollback and periodic checkpoints of small training runs."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from test_model import _physical_config
from test_training import _events, _SyntheticProvider, _write_tiny_cache

from tips.training import (
    ExperimentConfig,
    LoaderConfig,
    LossRollback,
    TrainingConfig,
    TrainingPaused,
    rollback,
    train,
)
from tips.training.rollback import GATE_GAP, KEY_TERMS


def _gated_experiment(root: Path, **training: object) -> ExperimentConfig:
    """Six steps on the tiny cache of a small model with a detached instability gate."""

    cache = root / "cache"
    if not cache.exists():
        _write_tiny_cache(cache)
    labels = root / "instability.parquet"
    if not labels.exists():
        pq.write_table(
            pa.table(
                {
                    "material_id": [f"m{i}" for i in range(6)],
                    "center_min_freq_THz": [-3.0, 0.5, -2.0, 0.2, -1.5, 0.3],
                }
            ),
            labels,
        )
    model = _physical_config(
        embedding_dim=16,
        volume_anchor="none",
        anharmonic_offset_sign="nonpositive",
        instability_gate="structure",
        instability_gate_detach=True,
    )
    defaults = {
        "max_steps": 6,
        "warmup_steps": 1,
        "validation_interval": 6,
        "log_interval": 1,
        "gradient_skip_factor": 50.0,
        "instability_gate_weight": 0.1,
    }
    return ExperimentConfig(
        cache_root=cache,
        model=model,
        loader=LoaderConfig(max_atoms=64, max_structures=2, num_workers=0, pin_memory=False),
        training=TrainingConfig(**(defaults | training)),
        instability_labels=labels,
    )


@pytest.fixture
def short_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rollback windows of a few steps."""

    constants = {
        "SNAPSHOT_INTERVAL": 10,
        "RECENT": 5,
        "BASELINE": 40,
        "PERSIST": 5,
        "MARGIN": 4,
        "GATE_MIN_STEP": 50,
    }
    for name, value in constants.items():
        monkeypatch.setattr(rollback, name, value)


def _values(rng: random.Random, scale: float = 1.0, gap: float = 0.85) -> dict[str, float]:
    """Loss terms of one step with 20% noise, times ``scale``."""

    levels = {
        "objective": 0.13,
        "instability_gate_bce": 0.09,
        "volume_A3_per_atom": 0.09,
        "gibbs_residual_eV_per_atom": 0.007,
    }
    return {name: level * scale * rng.uniform(0.8, 1.25) for name, level in levels.items()} | {GATE_GAP: gap}


@pytest.mark.usefixtures("short_windows")
def test_a_sustained_jump_triggers_a_rollback_and_noise_and_short_bursts_do_not() -> None:
    rng = random.Random(0)
    detector = LossRollback()
    for step in range(1, 200):
        scale = 5.0 if step % 50 in (0, 1, 2) else 1.0  # three bad steps in a row
        assert detector.observe(step, _values(rng, scale=scale)) is None
    triggers = [detector.observe(step, _values(rng, scale=5.0)) for step in range(210, 230)]
    first = next(trigger for trigger in triggers if trigger is not None)
    assert first["term"] in KEY_TERMS
    assert first["ratio"] >= 2.5 and 205 <= first["onset_step"] <= 215
    assert first["trigger_step"] - (first["onset_step"] + 5) >= 5  # held for ``persist`` steps


@pytest.mark.usefixtures("short_windows")
def test_gate_gap_triggers_only_after_its_minimum_step() -> None:
    rng = random.Random(2)
    detector = LossRollback()
    triggers = {step: detector.observe(step, _values(rng, gap=0.05)) for step in range(1, 120)}
    fired = [step for step, trigger in triggers.items() if trigger is not None]
    assert fired[0] == 55  # the condition holds from step 50 on, for 5 steps
    assert triggers[55]["term"] == GATE_GAP and triggers[55]["gap"] < 0.3


@pytest.mark.usefixtures("short_windows")
def test_snapshots_restore_points_and_restore() -> None:
    rng = random.Random(3)
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    detector = LossRollback()
    weights = {}
    for step in range(1, 51):
        model.weight.data.fill_(float(step))
        optimizer.zero_grad()
        model(torch.ones(1, 4)).sum().backward()
        optimizer.step()
        detector.observe(step, _values(rng))
        if detector.maybe_snapshot(step, model, optimizer, None):
            weights[step] = model.weight.detach().clone()
    assert [s.step for s in detector.snapshots] == [30, 40, 50]  # every 10 steps, the last 3 kept
    assert detector.restore_point(onset_step=45).step == 40  # newest at or before onset - margin
    assert detector.restore_point(onset_step=33) is None  # 30 > 33 - 4
    point = detector.restore_point(onset_step=44)
    model.weight.data.fill_(-1.0)
    restored = detector.restore(point, model, optimizer, None)
    assert restored == 40 and torch.equal(model.weight, weights[40])
    assert [s.step for s in detector.snapshots] == [30, 40] and detector.rollbacks == 1


@pytest.fixture
def jump(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Training settings of a run whose loss jumps after step 20, with rollback windows of a few steps."""

    constants = {"SNAPSHOT_INTERVAL": 5, "RECENT": 2, "BASELINE": 8, "RATIO": 1.5, "PERSIST": 2, "MARGIN": 1}
    for name, value in constants.items():
        monkeypatch.setattr(rollback, name, value)
    original, calls = torch.optim.AdamW.step, []

    def step(optimizer, *args, **kwargs):
        result = original(optimizer, *args, **kwargs)
        calls.append(None)
        if len(calls) == 20:
            generator = torch.Generator().manual_seed(0)
            with torch.no_grad():
                for parameter in optimizer.param_groups[0]["params"]:
                    noise = torch.randn(parameter.shape, generator=generator)
                    parameter.add_(3.0 * parameter.square().mean().sqrt() * noise.to(parameter))
        return result

    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    return {"max_steps": 40, "validation_interval": 40, "loss_rollback": True}


def test_rollback_restores_a_snapshot_and_the_data_stream_goes_on(tmp_path: Path, jump: dict[str, object]) -> None:
    provider = _SyntheticProvider()
    run_dir = tmp_path / "rollback"
    train(_gated_experiment(tmp_path, **jump), run_dir=run_dir, query_provider=provider)
    rollbacks = _events(run_dir, "loss_rollback")
    assert len(rollbacks) == 1
    event = rollbacks[0]
    assert event["restored_step"] <= 20 and event["step"] > 20 and event["rollbacks"] == 1
    # The undone steps were trained again on new batches of two structures.
    redone = event["step"] - event["restored_step"]
    assert len(provider.draws) == 2 * 40 + 2 * redone
    assert len(set(provider.draws)) == len(provider.draws)
    losses = {record["step"]: record["weighted_training_objective"] for record in _events(run_dir, "train")}
    assert losses[40] < 1.5 * losses[event["restored_step"]]
    assert json.loads((run_dir / "last.json").read_text())["loss_rollbacks"] == 1


def test_rollback_limit_pauses_the_run(
    tmp_path: Path, jump: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rollback, "MAX_ROLLBACKS", 0)
    run_dir = tmp_path / "pause"
    with pytest.raises(TrainingPaused) as paused:
        train(
            _gated_experiment(tmp_path, **jump), run_dir=run_dir, query_provider=_SyntheticProvider()
        )
    marker = json.loads((run_dir / "PAUSED").read_text())
    assert marker["step"] == paused.value.step and marker["checkpoint"] == paused.value.checkpoint
    assert Path(paused.value.checkpoint + ".safetensors").exists()
    assert len(_events(run_dir, "rollback_pause")) == 1 and not _events(run_dir, "loss_rollback")


def test_periodic_checkpoints_rotate(tmp_path: Path) -> None:
    run_dir = tmp_path / "periodic"
    train(
        _gated_experiment(
            tmp_path,
            max_steps=30,
            validation_interval=30,
            checkpoint_interval=5,
            checkpoint_keep=2,
        ),
        run_dir=run_dir,
        query_provider=_SyntheticProvider(),
    )
    assert {path.name for path in run_dir.glob("periodic-step*")} == {
        f"periodic-step{step:07d}{suffix}" for step in (25, 30) for suffix in (".json", ".safetensors")
    }
