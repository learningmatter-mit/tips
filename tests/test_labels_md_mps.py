from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tips.labels.md import mps


def test_a_running_daemon_is_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_MPS_PIPE_DIRECTORY", str(tmp_path))

    assert mps.run([sys.executable, "-c", "raise SystemExit(3)"]) == 3


def test_a_command_runs_under_its_own_daemon(tmp_path: Path) -> None:
    calls = tmp_path / "calls"
    control = tmp_path / "nvidia-cuda-mps-control"
    script = f'if [ "$1" = -d ]; then echo start >> {calls}; touch "$CUDA_MPS_PIPE_DIRECTORY/control"\n'
    control.write_text(f"#!/bin/sh\n{script}else cat >> {calls}; fi\n", encoding="utf-8")
    control.chmod(0o755)
    environment = {**os.environ, "MICROUMA_MPS_CONTROL": str(control), "CUDA_VISIBLE_DEVICES": "3"}
    environment.pop("CUDA_MPS_PIPE_DIRECTORY", None)
    code = "import os; print(os.environ['CUDA_VISIBLE_DEVICES'], os.path.isdir(os.environ['CUDA_MPS_PIPE_DIRECTORY']))"
    command = [sys.executable, "-m", "tips.labels.md", "mps", "--", sys.executable, "-c", code]

    result = subprocess.run(command, env=environment, capture_output=True, text=True, check=True)

    assert result.stdout == "0 True\n"
    assert calls.read_text(encoding="utf-8") == "start\nquit\n"


def test_a_daemon_needs_exactly_one_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CUDA_MPS_PIPE_DIRECTORY", raising=False)
    monkeypatch.setenv("MICROUMA_MPS_CONTROL", "/bin/true")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")

    with pytest.raises(SystemExit, match="exactly one GPU"):
        mps.run(["true"])
