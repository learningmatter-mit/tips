"""Launching the jobs of a fit on a Slurm cluster (``--launcher slurm``, the default) or one after another on this
machine (``--launcher local``).

A ``Job`` is a command, run by a wrapper script of the build's code snapshot, with its resources, an optional array of
tasks and its dependencies on earlier jobs.  A profile (YAML; ``--profile`` or ``TIPS_SLURM_PROFILE``) adds what is
particular to a cluster; ``launch/slurm.example.yaml`` lists its keys.  The local launcher reads only ``python`` and
``env`` of it, runs array tasks one by one with ``SLURM_ARRAY_TASK_ID`` set, and skips a job whose dependency failed.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ENV_PROFILE = "TIPS_SLURM_PROFILE"
PROFILE_KEYS = {"account", "partition", "qos", "gres", "time", "extra", "gpu", "cpu", "python", "env", "gpu_cap"}
KIND_KEYS = {"account", "partition", "qos", "gres", "time", "extra"}


@dataclass
class Job:
    """One job of a fit."""

    label: str                       # the plan's step label
    name: str                        # the scheduler's job name
    command: list[str]               # run by the wrapper
    kind: str = "cpu"                # "cpu" or "gpu"
    gpus: int = 0
    cpus: int | None = None
    mem: str | None = None
    time: str | None = None
    array: list[str] | None = None   # task ids or ranges ("0-27")
    throttle: int | None = None      # at most this many array tasks at once
    after: dict[str, list[str]] = field(default_factory=dict)  # afterok, afterany, aftercorr (task by task) -> ids
    log: str = ""                    # the log path pattern: %x name, %j job, %A array job, %a task
    env: dict[str, str] = field(default_factory=dict)          # exported to the job
    wrapper: str | None = None       # a script of the code snapshot run instead of jobs/run.sh
    extra: list[str] = field(default_factory=list)             # further scheduler options of this job


def load_profile(path: str | os.PathLike[str] | None) -> dict[str, Any]:
    """The profile at ``path`` (or TIPS_SLURM_PROFILE), checked; {} without one."""

    path = path or os.environ.get(ENV_PROFILE)
    if not path:
        return {}
    data = yaml.safe_load(Path(path).expanduser().read_text()) or {}
    unknown = sorted(set(data) - PROFILE_KEYS)
    if unknown:
        raise SystemExit(f"{path}: unknown profile keys {unknown} (known: {sorted(PROFILE_KEYS)})")
    for kind in ("gpu", "cpu"):
        bad = sorted(set(data.get(kind) or {}) - KIND_KEYS)
        if bad:
            raise SystemExit(f"{path}: {kind}: unknown keys {bad} (known: {sorted(KIND_KEYS)})")
    for key, value in (data.get("env") or {}).items():
        if not isinstance(value, str) or "," in value:
            raise SystemExit(f"{path}: env {key}: a string without commas (exported through sbatch --export)")
    data["path"] = str(Path(path).expanduser())
    return data


def dependency_options(after: dict[str, list[str]]) -> list[str]:
    """sbatch's --dependency (afterok, afterany, aftercorr, in that order) and --kill-on-invalid-dep."""

    parts = [f"{kind}:{':'.join(ids)}" for kind in ("afterok", "afterany", "aftercorr")
             if (ids := [i for i in after.get(kind, []) if i])]
    return [f"--dependency={','.join(parts)}", "--kill-on-invalid-dep=yes"] if parts else []


class Launcher:
    """The profile, interpreter and job environment both launchers share."""

    kind = "base"

    def __init__(self, profile: dict[str, Any] | None = None, dry: bool = False, after: list[str] | None = None):
        self.profile = profile or {}
        self.dry = dry
        self.after = [a for a in (after or []) if a]  # jobs every job of this build waits for (afterany)

    @property
    def python(self) -> str:
        return str(self.profile.get("python") or sys.executable)

    def job_env(self, job: Job, code: Path) -> dict[str, str]:
        """The profile's variables, the code snapshot and interpreter, then the job's own variables."""

        return {**{k: str(v) for k, v in (self.profile.get("env") or {}).items()},
                "TIPS_FIT_CODE": str(code), "TIPS_FIT_PYTHON": self.python, **job.env}

    def wrapper(self, job: Job, code: Path) -> str:
        return str(code / (job.wrapper or "src/tips/fit/jobs/run.sh"))

    def gpu_count(self) -> int:
        return 0

    def gpu_cap(self) -> int | None:
        return None


class SlurmLauncher(Launcher):
    """sbatch with the profile's options.  A dry run prints the command and returns a placeholder id."""

    kind = "slurm"

    def options(self, job: Job) -> list[str]:
        p = self.profile
        k = {**{key: p.get(key) for key in KIND_KEYS}, **{key: v for key, v in (p.get(job.kind) or {}).items()}}
        out = [f"--{key}={k[key]}" for key in ("account", "partition", "qos") if k.get(key)]
        if job.kind == "gpu":
            out.append(f"--gres={str(k.get('gres') or 'gpu:{gpus}').format(gpus=job.gpus or 1)}")
        out += [str(x) for x in (k.get("extra") or [])]
        return out

    def command(self, job: Job, code: Path) -> list[str]:
        time = job.time or (self.profile.get(job.kind) or {}).get("time") or self.profile.get("time")
        array = []
        if job.array:
            spec = ",".join(map(str, job.array))
            array = [f"--array={spec}" + (f"%{job.throttle}" if job.throttle else "")]
        resources = [f"--cpus-per-task={job.cpus}"] if job.cpus else []
        resources += [f"--mem={job.mem}"] if job.mem else []
        resources += [f"--time={time}"] if time else []
        env = self.job_env(job, code)
        export = ",".join(["ALL", *[f"{key}={value}" for key, value in env.items()]])
        bad = [key for key, value in env.items() if "," in value]
        if bad:
            raise SystemExit(f"{job.label}: environment values with commas cannot be exported by sbatch: {bad}")
        after = {**job.after, "afterany": [*job.after.get("afterany", []), *self.after]} if self.after else job.after
        return ["sbatch", "--parsable", *self.options(job), "-J", job.name, *array, *resources,
                *dependency_options(after), *job.extra, f"--output={job.log}", f"--export={export}",
                self.wrapper(job, code), *job.command]

    def submit(self, job: Job, code: Path) -> str:
        cmd = self.command(job, code)
        if self.dry:
            print("  " + shlex.join(cmd))
            return f"dry-{job.label}"
        r = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if r.returncode:
            raise SystemExit(f"sbatch failed for {job.label}: {r.stderr.strip()}")
        return r.stdout.strip().split(";")[0]

    def gpu_cap(self) -> int | None:
        cap = self.profile.get("gpu_cap")
        return int(cap) if cap is not None else None

    def gpu_count(self) -> int:
        """The GPUs of your running jobs (squeue), -1 if the count fails."""

        r = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-t", "R", "-o", "%b|%D"],
                           capture_output=True, text=True, check=False)
        if r.returncode:
            return -1
        total = 0
        for line in r.stdout.split():
            tres, _, nodes = line.partition("|")
            count = tres.rsplit(":", 1)[-1] if "gpu" in tres else "0"
            total += int(count) * int(nodes or 1) if count.isdigit() else 0
        return total


class LocalLauncher(Launcher):
    """Runs each job on this machine when it is submitted (bash WRAPPER COMMAND).  A dry run prints the commands."""

    kind = "local"

    def __init__(self, profile: dict[str, Any] | None = None, dry: bool = False, after: list[str] | None = None):
        super().__init__(profile, dry, after)
        self.count = 0
        self.status: dict[str, dict[str, int]] = {}  # job id -> task -> exit status

    def submit(self, job: Job, code: Path) -> str:
        self.count += 1
        jid = f"local{self.count}"
        tasks = expand(job.array) if job.array else [""]
        env = {**os.environ, **self.job_env(job, code), "SLURM_JOB_NAME": job.name}
        self.status[jid] = {}
        for task in tasks:
            what = f" task {task}" if task else ""
            log = job.log.replace("%x", job.name).replace("%A", jid).replace("%j", jid).replace("%a", task)
            cmd = ["bash", self.wrapper(job, code), *job.command]
            if self.dry:
                print(f"  [local{what}] {shlex.join(cmd)} > {log}")
                self.status[jid][task] = 0
                continue
            blocked = self.blocked(job, task)
            if blocked:
                print(f"[local] {job.label}{what}: skipped ({blocked} failed)", flush=True)
                self.status[jid][task] = 1
                continue
            Path(log).parent.mkdir(parents=True, exist_ok=True)
            task_env = {k: v for k, v in env.items() if k != "SLURM_ARRAY_TASK_ID"}
            if task:
                task_env["SLURM_ARRAY_TASK_ID"] = task
            print(f"[local] {job.label}{what} -> {log}", flush=True)
            with open(log, "w") as handle:
                status = subprocess.run(cmd, env=task_env, stdout=handle, stderr=subprocess.STDOUT,
                                        check=False).returncode
            self.status[jid][task] = status
            if status:
                print(f"[local] {job.label}{what}: exit {status} (log {log})", flush=True)
        return jid

    def blocked(self, job: Job, task: str) -> str | None:
        for jid in job.after.get("afterok", []):
            if jid and any(self.status.get(jid, {}).values()):
                return jid
        for jid in job.after.get("aftercorr", []):
            if jid and self.status.get(jid, {}).get(task, 0):
                return f"{jid} task {task}"
        return None


def expand(array: list[str]) -> list[str]:
    """Array task ids from ids and ranges ("0-27")."""

    out: list[str] = []
    for item in array:
        for part in str(item).split(","):
            a, _, b = part.partition("-")
            out += [str(i) for i in range(int(a), int(b) + 1)] if b else [a]
    return out


# Command line --------------------------------------------------------------------------------------------------------


def with_command(argv: list[str] | None, default: str) -> list[str]:
    """The arguments of a fit command with its default subcommand filled in."""

    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0].startswith("-") and argv[0] not in ("-h", "--help"):
        argv = [default, *argv]
    return argv


def add_run_arguments(parser) -> None:
    parser.add_argument("--dry-run", action="store_true", help="print every job, write nothing")
    parser.add_argument("--code", default=None, help="a code snapshot (default: git archive of this checkout's HEAD)")
    parser.add_argument("--resume", action="store_true",
                        help="submit the steps of an existing plan that have no output and no queued or running job")


def add_build_arguments(parser, members: str, smoke: str) -> None:
    """The options that end every build command: --name to --after."""

    parser.add_argument("--name", required=True, help="the new model (runs and package names)")
    parser.add_argument("--trunks", default="esen,painn")
    parser.add_argument("--members", default=None, help=members)
    parser.add_argument("--smoke", action="store_true", help=smoke)
    add_run_arguments(parser)
    add_arguments(parser)


def add_arguments(parser) -> None:
    """--launcher, --profile and --after."""

    parser.add_argument("--launcher", default="slurm", choices=("slurm", "local"),
                        help="where the jobs run (default slurm)")
    parser.add_argument("--profile", default=None,
                        help=f"the Slurm profile YAML (default {ENV_PROFILE}; launch/slurm.example.yaml)")
    parser.add_argument("--after", default=None, metavar="JOBS",
                        help="Slurm job ids (comma-separated) every job of this build waits for (afterany)")


def make(kind: str, profile: str | None, dry: bool, after: str | None = None) -> Launcher:
    """The launcher of --launcher, --profile, --dry-run and --after."""

    loaded = load_profile(profile)
    waits = [a for a in (after or "").replace(":", ",").split(",") if a]
    return (SlurmLauncher if kind == "slurm" else LocalLauncher)(loaded, dry, waits)
