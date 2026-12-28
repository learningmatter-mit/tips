"""Running the tasks of a campaign: one replica, one manifest entry, or a list of entries."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .ase_alchemical import run_alchemical
from .ase_frenkel_ladd import prepare_frenkel_ladd, run_frenkel_ladd
from .calculators import reusable_calculators
from .common import FORMAT, CampaignError
from .endpoint import prepare_endpoint
from .settings import _selected_endpoints, _workflow_mode, load_campaign


def run_replica(
    output_root: str | Path,
    *,
    system: str,
    replica: int,
    durations: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Run every stage of one replica, at all switching times or at *durations*."""

    root, config = load_campaign(output_root)
    mode = _workflow_mode(config)
    ids: dict[str, Any] = {"system": system, "replica": replica}
    switch, label = run_alchemical, {"kind": mode}
    if mode == "frenkel-ladd":
        switch = run_frenkel_ladd
        ids["endpoint"] = label["endpoint"] = _selected_endpoints(config)[0]
        prepare_endpoint(root, **ids)
        prepare_frenkel_ladd(root, **ids)
    completed = [
        {
            **label,
            "switching_ps": duration,
            "result": switch(root, **ids, switching_ps_value=float(duration)),
        }
        for duration in (config["switching_ps"] if durations is None else durations)
    ]
    return {"mode": mode, "system": system, "replica": replica, "completed": completed}


def _manifest_task(
    root: Path, config: Mapping[str, Any], manifest_path: str | Path, index: int
) -> Mapping[str, Any]:
    """Read one task and check that it belongs to this campaign."""

    manifest_file = Path(manifest_path).expanduser().resolve(strict=True)
    if not manifest_file.is_relative_to(root):
        raise CampaignError("task manifest must be inside the campaign root")
    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CampaignError(f"invalid task manifest: {manifest_file}") from error
    if (
        not isinstance(manifest, Mapping)
        or manifest.get("format") != FORMAT
        or manifest.get("mode") != config["mode"]
        or Path(str(manifest.get("root"))).resolve() != root
        or not isinstance(manifest.get("tasks"), list)
    ):
        raise CampaignError(f"invalid task manifest: {manifest_file}")
    tasks = manifest["tasks"]
    if not 0 <= index < len(tasks):
        raise CampaignError(f"task index {index} is outside the manifest")
    task = tasks[index]
    if not isinstance(task, Mapping) or task.get("array_index") != index:
        raise CampaignError(f"task manifest has an invalid entry {index}")
    mode = _workflow_mode(config)
    kinds = {"prepare-endpoint", mode}
    if mode == "frenkel-ladd":
        kinds.add("prepare-frenkel-ladd")
    if task.get("kind") not in kinds:
        raise CampaignError(f"unsupported task kind: {task.get('kind')!r}")
    allowed: dict[str, Any] = {
        "replica": range(int(config["replicas"])),
        "system": config["systems"],
    }
    if task["kind"] != "alchemical":
        allowed["endpoint"] = _selected_endpoints(config)
    if task["kind"] == mode:
        allowed["switching_ps"] = config["switching_ps"]
    for key, values in allowed.items():
        if task.get(key) not in values:
            raise CampaignError(f"task {key} is outside the campaign")
    return task


def run_task(output_root: str | Path, manifest_path: str | Path, index: int) -> dict[str, Any]:
    """Run the task at *index* of a campaign manifest."""

    root, config = load_campaign(output_root)
    task = _manifest_task(root, config, manifest_path, index)
    kind = task["kind"]
    ids = {"system": task["system"], "replica": task["replica"]}
    if kind == "alchemical":
        return run_alchemical(root, **ids, switching_ps_value=float(task["switching_ps"]))
    ids["endpoint"] = task["endpoint"]
    if kind == "prepare-endpoint":
        return prepare_endpoint(root, **ids)
    if kind == "prepare-frenkel-ladd":
        return prepare_frenkel_ladd(root, **ids)
    return run_frenkel_ladd(root, **ids, switching_ps_value=float(task["switching_ps"]))


def _read_task_entries(path: str | Path) -> list[tuple[str, str, int]]:
    """Parse a file of ``ROOT MANIFEST INDEX`` lines."""

    entries = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 3:
            raise CampaignError(f"{path}:{number}: expected 'ROOT MANIFEST INDEX'")
        try:
            index = int(fields[2])
        except ValueError as error:
            raise CampaignError(f"{path}:{number}: task index must be an integer") from error
        entries.append((fields[0], fields[1], index))
    return entries


@contextmanager
def _redirected_output(stdout_path: Path | None, stderr_path: Path | None):
    """Append file descriptors 1 and 2, including the output of native libraries, to task logs."""

    if stdout_path is None or stderr_path is None:
        yield
        return
    sys.stdout.flush()
    sys.stderr.flush()
    saved = (os.dup(1), os.dup(2))
    try:
        for descriptor, target in ((1, stdout_path), (2, stderr_path)):
            target.parent.mkdir(parents=True, exist_ok=True)
            handle = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o640)
            os.dup2(handle, descriptor)
            os.close(handle)
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        for descriptor, original in zip((1, 2), saved, strict=True):
            os.dup2(original, descriptor)
            os.close(original)


def _run_task_worker(
    entries: Sequence[tuple[str, str, int]], start: int, report_fd: int, log_tag: str | None
) -> int:
    """Run ``entries[start:]`` in order, reusing calculators, and report on ``report_fd``.

    A CampaignError ends its own task only. Any other exception stops the worker, since the CUDA
    context or a calculator may be unusable, and the supervisor starts a fresh process.
    """

    report = os.fdopen(report_fd, "w", encoding="utf-8", buffering=1)

    def send(record: Mapping[str, Any]) -> None:
        report.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")

    with reusable_calculators():
        for position in range(start, len(entries)):
            root, manifest, index = entries[position]
            stdout_path = stderr_path = None
            if log_tag is not None:
                logs = Path(root) / "logs"
                stdout_path = logs / f"run-task-{log_tag}-{index}.out"
                stderr_path = logs / f"run-task-{log_tag}-{index}.err"
            send({"event": "start", "position": position})
            started = time.time()
            fatal = False
            record: dict[str, Any] = {"event": "end", "position": position}
            with _redirected_output(stdout_path, stderr_path):
                try:
                    result = run_task(root, manifest, index)
                except CampaignError as error:
                    traceback.print_exc()
                    record.update(status="error", error=str(error))
                except Exception as error:  # noqa: BLE001 - reported, then the worker stops
                    traceback.print_exc()
                    record.update(status="error", error=f"{type(error).__name__}: {error}")
                    fatal = True
                else:
                    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
                    record["status"] = (
                        "rejected" if result.get("status") == "rejected" else "complete"
                    )
            record["seconds"] = time.time() - started
            send(record)
            if fatal:
                return 1
    return 0


@contextmanager
def _forwarded_signals(children: Sequence[subprocess.Popen]):
    """Pass SIGTERM and SIGINT on to the last child, wait up to 60 s for it, and exit."""

    def forward(signum: int, frame: Any) -> None:
        if children and children[-1].poll() is None:
            children[-1].send_signal(signum)
            try:
                children[-1].wait(timeout=60)
            except subprocess.TimeoutExpired:
                children[-1].kill()
        raise SystemExit(128 + signum)

    previous = {
        signum: signal.signal(signum, forward) for signum in (signal.SIGTERM, signal.SIGINT)
    }
    try:
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def run_tasks(task_file: str | Path, *, log_tag: str | None = None) -> list[dict[str, Any]]:
    """Run the listed tasks in file order in one worker process, and return their outcomes.

    When the worker dies or stops on an unexpected error, a fresh one continues after the failed
    task. Finished stages are loaded and unfinished ones resume, so the same file can be run again.
    """

    entries = _read_task_entries(task_file)
    outcomes: list[dict[str, Any]] = []
    children: list[subprocess.Popen] = []

    def add_outcome(position: int, record: Mapping[str, Any]) -> None:
        outcome = {"task": list(entries[position]), **record}
        outcomes.append(outcome)
        print(json.dumps(outcome, sort_keys=True), flush=True)

    start = 0
    with _forwarded_signals(children):
        while start < len(entries):
            read_fd, write_fd = os.pipe()
            command = [sys.executable, "-m", "tips.labels.md.free_energy.workflow", "run-tasks"]
            command += ["--tasks", str(task_file), "--worker-start", str(start)]
            command += ["--report-fd", str(write_fd)]
            if log_tag is not None:
                command += ["--log-tag", log_tag]
            child = subprocess.Popen(command, pass_fds=(write_fd,))
            children.append(child)
            os.close(write_fd)
            running = last = None
            with os.fdopen(read_fd, encoding="utf-8") as reports:
                for line in reports:
                    record = json.loads(line)
                    last = int(record["position"])
                    if record.pop("event") == "start":
                        running = last
                    else:
                        running = None
                        add_outcome(last, record)
            code = child.wait()
            if running is not None:
                error = f"worker exited with status {code} during the task"
                add_outcome(running, {"position": running, "status": "error", "error": error})
            if last is None or (code == 0 and last + 1 < len(entries)):
                raise CampaignError(f"task worker exited with status {code} without progress")
            start = last + 1
    return outcomes
