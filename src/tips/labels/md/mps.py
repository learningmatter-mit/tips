"""Run a command under a private CUDA MPS daemon on the one GPU in ``CUDA_VISIBLE_DEVICES``.

    python -m tips.labels.md mps -- COMMAND [ARGS ...]

Frenkel-Ladd with ``replicas_per_gpu`` > 1 runs concurrent LAMMPS processes on one GPU, which needs
NVIDIA's Multi-Process Service. If ``CUDA_MPS_PIPE_DIRECTORY`` is set, a daemon is already running and
the command starts without a new one.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path


def run(command: Sequence[str]) -> int:
    """Run ``command`` under a private MPS daemon and return its exit status."""

    if not command:
        raise SystemExit("usage: python -m tips.labels.md mps -- COMMAND [ARGS ...]")
    if os.environ.get("CUDA_MPS_PIPE_DIRECTORY"):
        return subprocess.call(list(command))
    control = os.environ.get("MICROUMA_MPS_CONTROL") or shutil.which("nvidia-cuda-mps-control")
    if not control:
        raise SystemExit("nvidia-cuda-mps-control is required for concurrent replicas on one GPU")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible:
        raise SystemExit(f"CUDA MPS needs exactly one GPU in CUDA_VISIBLE_DEVICES, got {visible!r}")
    runtime = Path(tempfile.mkdtemp(prefix="microuma-mps."))
    environment = dict(os.environ)
    environment["CUDA_MPS_PIPE_DIRECTORY"] = str(runtime / "pipe")
    environment["CUDA_MPS_LOG_DIRECTORY"] = str(runtime / "log")
    for key in ("CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_LOG_DIRECTORY"):
        Path(environment[key]).mkdir(parents=True)
    child: subprocess.Popen | None = None
    started = False

    def forward(signum: int, frame) -> None:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signum)

    try:
        result = subprocess.run([control, "-d"], env=environment, capture_output=True, text=True, check=False)
        if result.returncode:
            raise SystemExit(f"failed to start CUDA MPS: {result.stdout}{result.stderr}")
        started = True
        for _ in range(100):
            if (runtime / "pipe" / "control").exists():
                break
            time.sleep(0.1)
        else:
            raise SystemExit("the CUDA MPS control daemon did not become ready")
        # MPS clients see the GPU of the daemon as device 0.
        environment["CUDA_VISIBLE_DEVICES"] = "0"
        child = subprocess.Popen(list(command), env=environment, start_new_session=True)
        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGUSR1):
            signal.signal(signum, forward)
        return child.wait()
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            child.wait()
        if started:
            subprocess.run([control], input="quit\n", env=environment, capture_output=True, text=True, check=False)
        shutil.rmtree(runtime, ignore_errors=True)


def main(argv: Sequence[str] | None = None) -> None:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "--":
        arguments = arguments[1:]
    raise SystemExit(run(arguments))


if __name__ == "__main__":
    main()
