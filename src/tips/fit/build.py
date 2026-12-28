"""Shared steps of the four fit commands: their folders and names, config files, the code snapshot the jobs run, the
submission and resume of a plan's jobs, and the files and load check of the model package.

Folders (each an environment variable, else a catalog name, else below the working directory):
  runs           TIPS_RUNS_ROOT, catalog ``runs``                 a build's runs, plan and logs (RUNS/NAME)
  models         TIPS_MODELS_ROOT, catalog ``models``             the model packages (MODELS/NAME)
  code snapshots TIPS_SNAPSHOTS_ROOT, catalog ``code-snapshots``  the code the jobs run (a git archive of HEAD)
"""

from __future__ import annotations

import datetime as dt
import glob
import hashlib
import json
import os
import re
import subprocess
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from tips.fit import catalog
from tips.fit.launch import Job, Launcher, SlurmLauncher

REPO = Path(__file__).resolve().parents[3]  # the checkout
SEED0, BASES, MEMBERS = 42, 5, 10
TRUNKS = ("esen", "painn")
NAME = re.compile(r"^[a-z0-9][a-z0-9.-]*$")
RELEASE = re.compile(r"tip-(\d+(?:p\d+)*)")
# The files of a base member, an r2SCAN overlay, an experimental adapter and the calibrators in a package.
BASE_FILES = ("config.json", "model.safetensors", "best.json")
OVERLAY_FILES = ("r2scan_overlay.json", "r2scan_overlay.safetensors")
ADAPTER_FILES = ("experimental_adapter.json", "experimental_adapter.safetensors")
CALIBRATOR_FILES = ("calibrators.json", "uq_report.json")


def root(env: str, name: str, default: str) -> Path:
    """The folder of an environment variable, else of a catalog name, else ``default`` below the working directory."""

    if os.environ.get(env):
        return Path(os.environ[env]).expanduser()
    found = catalog.optional(name)
    return found if found is not None else Path.cwd() / default


RUNS_ROOT = root("TIPS_RUNS_ROOT", "runs", "runs")
MODELS_ROOT = root("TIPS_MODELS_ROOT", "models", "models")
SNAPSHOTS = root("TIPS_SNAPSHOTS_ROOT", "code-snapshots", "runs/code-snapshots")

# The launcher of this process, set by the command line of a fit.
LAUNCHER: Launcher = SlurmLauncher({}, dry=True)


def use(launcher: Launcher) -> None:
    global LAUNCHER
    LAUNCHER = launcher


def python() -> str:
    """The interpreter the jobs run (the launcher profile's ``python``, else this one)."""

    return LAUNCHER.python


# Command line --------------------------------------------------------------------------------------------------------


def check_name(name: str) -> None:
    if not NAME.fullmatch(name):
        raise SystemExit(f"--name {name!r}: lower-case letters, digits, '.' and '-'")


def parse_trunks(text: str) -> list[str]:
    trunks = [t for t in text.split(",") if t]
    if not trunks or set(trunks) - set(TRUNKS):
        raise SystemExit(f"--trunks: a subset of {','.join(TRUNKS)}")
    return trunks


def parse_indices(text: str, count: int = MEMBERS) -> list[int]:
    """The member indices of --members, e.g. 0-4 or 0,5."""

    out: set[int] = set()
    for part in text.split(","):
        a, _, b = part.partition("-")
        out |= set(range(int(a), int(b or a) + 1))
    if not out or min(out) < 0 or max(out) >= count:
        raise SystemExit(f"--members: indices 0..{count - 1}, got {text}")
    return sorted(out)


# Configs -------------------------------------------------------------------------------------------------------------


def read_config(path: str | Path, keys: set[str]) -> tuple[Path, dict, list[str]]:
    """A config with its includes merged (tips.training.resolve_config) and its top-level keys checked: its path,
    mapping and source files."""

    from tips.training import resolve_config

    path = Path(path).resolve()
    resolved = resolve_config(path)
    unknown = sorted(set(resolved.mapping) - keys)
    if unknown:
        raise SystemExit(f"{path}: unknown keys {unknown} (known: {sorted(keys)})")
    return path, dict(resolved.mapping), [str(s) for s in resolved.sources]


def fill_recipe(raw: dict) -> dict:
    """A recipe with ${name} replaced by its ``paths`` and the dataset names resolved."""

    paths = catalog.resolve_tree(dict(raw.get("paths") or {}))
    return {k: paths if k == "paths" else catalog.resolve_tree(substitute(v, paths)) for k, v in raw.items()}


def config_record(path: str | Path, config: dict) -> dict:
    """The plan's record of a config: its path, source files with their sha256, and the resolved values."""

    return {"path": str(Path(path).resolve()), "sources": config["sources"],
            "sha256": {s: sha256(Path(s)) for s in config["sources"]},
            "resolved": {k: v for k, v in config.items() if k not in ("path", "sources")}}


def substitute(value: Any, paths: dict) -> Any:
    """${name} -> paths[name] in every string of a recipe value."""

    if isinstance(value, str):
        def fill(match: re.Match) -> str:
            if match.group(1) not in paths:
                raise SystemExit(f"recipe: ${{{match.group(1)}}} is not a key of paths")
            return str(paths[match.group(1)])

        return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", fill, value)
    if isinstance(value, dict):
        return {k: substitute(v, paths) for k, v in value.items()}
    if isinstance(value, list):
        return [substitute(v, paths) for v in value]
    return value


def merge(base: dict, override: dict | None) -> dict:
    """Deep merge: mappings key by key, anything else replaced."""

    out = dict(base)
    for key, value in (override or {}).items():
        out[key] = merge(out[key], value) if isinstance(out.get(key), dict) and isinstance(value, dict) else value
    return out


NARGS = {"features"}  # options that take several tokens; every other list is comma-joined


def option_tokens(options: dict) -> list[str]:
    """Command-line tokens of a mapping of options (dashes as underscores): true is the flag alone, false and null are
    left out, a list is comma-joined (see NARGS) and a mapping becomes key=value pairs."""

    def text(value: Any) -> str:
        if isinstance(value, (bool, dict, list)) or value is None:
            raise SystemExit(f"recipe: {value!r} cannot be an element of an option value")
        return str(value)

    out: list[str] = []
    for key, value in options.items():
        flag = "--" + key.replace("_", "-")
        if value is None or value is False:
            continue
        if value is True:
            out.append(flag)
        elif isinstance(value, dict):
            out += [flag, ",".join(f"{k}={text(v)}" for k, v in value.items())]
        elif isinstance(value, (list, tuple)):
            if key in NARGS:
                if not value:
                    raise SystemExit(f"recipe: {key} needs at least one value")
                out += [flag, *map(text, value)]
            else:
                out += [flag, ",".join(map(text, value))]
        else:
            out += [flag, text(value)]
    return out


# Names ---------------------------------------------------------------------------------------------------------------


def display(name: str, trunk: str | None = None) -> str:
    """tip-1p2p3 -> TIP-1.2.3 (TIP-eSEN-1.2.3 with a trunk); another name stays as it is."""

    pretty = {"esen": "eSEN", "painn": "PaiNN"}
    if RELEASE.fullmatch(name):
        return f"TIP-{pretty[trunk]}-{version_of(name)}" if trunk else f"TIP-{version_of(name)}"
    return f"{name} ({pretty[trunk]})" if trunk else name


def model_name(name: str, trunk: str) -> str:
    m = RELEASE.fullmatch(name)
    return f"tip-{trunk}-{m.group(1)}" if m else f"{name}-{trunk}"


def version_of(name: str) -> str:
    m = RELEASE.fullmatch(name)
    return m.group(1).replace("p", ".") if m else name


def member_seed(k: int) -> int:
    return SEED0 + k


def base_seed(k: int) -> int:
    return SEED0 + k % BASES


# Files ---------------------------------------------------------------------------------------------------------------


def now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(tmp, path)


def copy_once(src: Path, dst: Path, rebase: str | None = None) -> None:
    """Copy a file, with ``rebase`` a JSON config whose base_bundle becomes ``rebase``.  An existing identical file is
    kept, a different one refused."""

    if rebase is None:
        data = src.read_bytes()
    else:
        payload = json.loads(src.read_text(encoding="utf-8"))
        payload["base_bundle"] = rebase
        data = (json.dumps(payload, indent=1) + "\n").encode("utf-8")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if dst.read_bytes() != data:
            raise SystemExit(f"{dst} exists and differs from {src}")
        return
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    if tmp.read_bytes() != data:
        raise SystemExit(f"copy of {src} differs")
    os.replace(tmp, dst)


def expect(files: Iterable[str | Path]) -> list[dict]:
    """The output record of a job that writes these files."""

    return [{"glob": str(f), "count": 1} for f in files]


def outputs_present(outputs: list[dict]) -> bool:
    return all(len([p for p in glob.glob(o["glob"]) if os.path.getsize(p) > 0]) >= o["count"] for o in outputs)


# Code snapshot and GPU cap -------------------------------------------------------------------------------------------


def snapshot(code: str | None, dry: bool, prefix: str) -> tuple[Path, str]:
    """The folder and commit of the code the jobs run: --code, else a git archive of this checkout's HEAD, which needs
    a clean tree, at SNAPSHOTS/<prefix>-<commit>."""

    if code:
        path = Path(code)
        if not (path / "COMMIT").is_file() or not (path / "src/tips/fit/build.py").is_file():
            raise SystemExit(f"--code {path}: a code snapshot with COMMIT and src/tips/fit")
        return path, (path / "COMMIT").read_text().strip()
    git = ["git", "-C", str(REPO)]
    probe = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    if probe.returncode:
        raise SystemExit(f"{REPO} is not a git checkout: give --code (a code snapshot with COMMIT)")
    commit = probe.stdout.strip()
    dirty = subprocess.run([*git, "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                           text=True, check=False).stdout.strip()
    if dirty and not dry:
        raise SystemExit(f"{REPO} has uncommitted changes: commit them (the jobs run HEAD) or give --code")
    dest = SNAPSHOTS / f"{prefix}-{commit[:7]}"
    if (dest / "COMMIT").is_file():
        if (dest / "COMMIT").read_text().strip() != commit:
            raise SystemExit(f"{dest}/COMMIT is not {commit}")
        return dest, commit
    if dry:
        print(f"[dry] code snapshot {dest} (git archive of {commit[:7]}) would be created")
        return dest, commit
    dest.mkdir(parents=True)
    archive = subprocess.run([*git, "archive", "HEAD"], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(dest)], input=archive, check=True)
    (dest / "COMMIT").write_text(commit + "\n")
    print(f"code snapshot {dest}")
    return dest, commit


def check_gpu_cap(peak: int, dry: bool, what: str = "build") -> None:
    """Refuse a build whose peak would take the GPUs you hold beyond the profile's gpu_cap."""

    cap = LAUNCHER.gpu_cap()
    if cap is None:
        return
    used = LAUNCHER.gpu_count()
    print(f"GPUs: {used} held now, this {what}'s peak {peak} (cap {cap})")
    if not dry and (used < 0 or used + peak > cap):
        raise SystemExit(f"GPU cap: {used} held + {peak} > {cap} (or the count failed): nothing submitted")


# Plans and jobs ------------------------------------------------------------------------------------------------------


def existing_plan(path: Path, resume: bool, what: str = "build") -> dict | None:
    """The plan to resume, or None for a new build."""

    if path.is_file():
        if not resume:
            raise SystemExit(f"{path} exists: --resume to submit the rest of that {what}, or another --name")
        return json.loads(path.read_text())
    if resume:
        raise SystemExit(f"--resume: no {path}")
    return None


def check_unused(package: Path, runs: Path) -> None:
    """The package and run folder of a new build must not hold anything yet."""

    if package.exists() or (runs.exists() and any(runs.iterdir())):
        raise SystemExit(f"{package} or {runs} exists already: pick another --name")


def check_unchanged(record: dict) -> None:
    """The config files of a plan (config_record) must be those it was made from."""

    changed = [s for s, h in record["sha256"].items() if not Path(s).is_file() or sha256(Path(s)) != h]
    if changed:
        raise SystemExit(f"--resume: config files changed since the plan: {changed}")


def code_note(code: Path, commit: str, dry: bool, *notes: str) -> str:
    """The end of the line that announces a build."""

    return (f"code {code} ({commit[:7]}){''.join(f', {n}' for n in notes if n)}"
            f"{' (dry run: nothing is written or submitted)' if dry else ''}")


def previous_jobs(plan: dict, step_key: Callable[[dict, str], str]) -> dict[str, dict]:
    """The last job of each step in a plan's submissions, with the key (step_key) of the step it was submitted for."""

    return {j["label"]: {"id": j["id"], "log": j["log"], "key": j.get("key") or step_key(plan, j["label"])}
            for j in plan.get("jobs", [])}


class Submitter:
    """Hands a build's jobs to the launcher in dependency order and records them for the plan.

    On a resume, :meth:`skip` leaves out a step whose outputs exist and :meth:`reuse` keeps the queued or running job
    of a step whose key (``step_key(plan, label)``, what the step depends on in the plan) has not changed.
    """

    def __init__(self, plan: dict, dry: bool, resume: bool = False, *, previous: dict | None = None,
                 step_key: Callable[[dict, str], str] | None = None):
        self.plan, self.dry, self.resume, self.jobs, self.gpus = plan, dry, resume, [], 0
        self.code = Path(plan["code"]["snapshot"])
        self.previous, self.step_key, self.skipped = previous or {}, step_key, []
        self.active = active_jobs() if resume and self.previous else set()

    def submit(self, label: str, *, name: str, command: list[str], outputs: list[dict], log: str | None = None,
               gpu: bool = False, gpus: int = 1, tasks: int = 1, cpus: int | None = None, mem: str | None = None,
               time: str | None = None, array: list | None = None, throttle: int | None = None,
               after: dict | None = None, env: dict | None = None, wrapper: str | None = None,
               extra: list[str] | None = None) -> str:
        log = log or f"{self.plan['roots']['logs']}/%x-{'%A_%a' if array else '%j'}.out"
        job = Job(label=label, name=name, command=[str(c) for c in command], kind="gpu" if gpu else "cpu",
                  gpus=gpus if gpu else 0, cpus=cpus, mem=mem, time=time,
                  array=[str(a) for a in array] if array else None, throttle=throttle,
                  after={k: [i for i in v if i] for k, v in (after or {}).items()}, log=log,
                  env={k: str(v) for k, v in (env or {}).items()}, wrapper=wrapper, extra=list(extra or []))
        jid = LAUNCHER.submit(job, self.code)
        record = (log.replace("%x", name).replace("%A_%a", "{id}_{task}").replace("%A", "{id}")
                  .replace("%j", "{id}").replace("%a", "{task}"))
        return self.record(label, jid, record, outputs, gpu, tasks)

    def record(self, label: str, job: str, log: str, outputs: list[dict], gpu: bool, tasks: int, **fields: Any) -> str:
        self.gpus += tasks if gpu else 0
        key = {"key": self.step_key(self.plan, label)} if self.step_key else {}
        self.jobs.append({"label": label, "id": job, "log": log, "outputs": outputs, "tasks": tasks, "gpu": gpu,
                          **fields, **key})
        return job

    def skip(self, label: str, outputs: list[dict]) -> bool:
        """Whether a resume finds the outputs of a step (then it is reported as skipped)."""

        present = self.resume and bool(outputs) and outputs_present(outputs)
        if present:
            self.skipped.append(label)
        return present

    def reuse(self, label: str, outputs: list[dict], gpu: bool = False, tasks: int = 1) -> str | None:
        """The id of a queued or running job of an unchanged step.  A changed step's job is cancelled."""

        job = self.previous.get(label)
        if not job or job["id"] not in self.active:
            return None
        key = self.step_key(self.plan, label)
        if job["key"] == key:
            print(f"resume: {label} keeps its job {job['id']} (queued or running)")
            return self.record(label, job["id"], job["log"], outputs, gpu, tasks, reused=True)
        if not self.dry:
            cancel(job["id"])
        print(f"resume: {label}: its job {job['id']} {'would be ' if self.dry else ''}cancelled (the step changed: "
              f"{job['key']} -> {key})")
        return None

    def report_skipped(self) -> None:
        if self.skipped:
            print(f"resume: outputs present, not submitted: {', '.join(self.skipped)}")


def submit_package(S: Submitter, prefix: str, command: list[str], after: dict) -> None:
    """The package and load-check jobs of the base and r2SCAN fits."""

    package = Path(S.plan["roots"]["package"])
    outputs, assemble = expect([package / "manifest.json"]), None
    if S.resume and package_current(S.plan):
        S.skipped.append("package")
    else:
        assemble = S.reuse("package", outputs) or S.submit(
            "package", name=f"{prefix}-package", command=[*command, "package"], cpus=4, mem="32G", time="01:00:00",
            after=after, outputs=outputs)
    outputs = expect([package / "check.json"])
    if S.resume and package_current(S.plan, check=True):
        S.skipped.append("check")
    else:
        S.reuse("check", outputs, True) or S.submit(
            "check", name=f"{prefix}-check", command=[*command, "check"], gpu=True, cpus=8, mem="64G",
            time="01:00:00", after={"afterok": [assemble]}, outputs=outputs)


def finish(plan: dict, S: Submitter, run: Path) -> int:
    """Record the submitted jobs in RUN/plan.json and RUN/jobs.tsv."""

    new = [j for j in S.jobs if not j.get("reused")]
    plan["jobs"] = plan.get("jobs", []) + new
    plan["submissions"] = [*plan.get("submissions", []),
                           {"time": now(), "code": plan["code"], "jobs": [j["id"] for j in new]}]
    write_json(run / "plan.json", plan)
    with (run / "jobs.tsv").open("a") as handle:
        for j in new:
            handle.write(f"{j['id']}\t{j['label']}\t{j['log'].replace('{id}', j['id'])}\n")
    print(f"plan {run / 'plan.json'}\njobs {run / 'jobs.tsv'} ({len(new)} submitted)")
    return 0


def module(name: str) -> list[str]:
    """The command of a module of the code snapshot: python -B -m NAME."""

    return [python(), "-B", "-m", name]


def active_jobs() -> set[str]:
    """The ids of your jobs that Slurm still lists (queued or running; an array while any task is)."""

    if LAUNCHER.kind != "slurm":
        return set()
    out = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i"], capture_output=True, text=True,
                         check=False).stdout.split()
    return {x.split("_")[0] for x in out}


def cancel(job: str) -> None:
    if LAUNCHER.kind == "slurm":
        subprocess.run(["scancel", job], check=False)


# Package -------------------------------------------------------------------------------------------------------------


def package_current(plan: dict, check: bool = False) -> bool:
    """Whether the package (with ``check`` also its load check) exists for the plan's members and trunks."""

    package = Path(plan["roots"]["package"])
    try:
        manifest = json.loads((package / "manifest.json").read_text())
        trunks = sorted(manifest["source_models"].values())
        if manifest.get("members") != plan["members"] or trunks != sorted(plan["trunks"]):
            return False
        return not check or json.loads((package / "check.json").read_text()).get("ok") is True
    except (OSError, ValueError, KeyError):
        return False


def put_file(src: Path, package: Path, rel: str, files: dict, rebase: str | None = None) -> None:
    """Copy a file into the package at ``rel`` (copy_once) and record its source and sha256 in ``files``."""

    copy_once(src, package / rel, rebase)
    files[rel] = {"source": str(src.resolve()), "sha256": sha256(package / rel)}
    if rebase is not None:
        files[rel].update(source_sha256=sha256(src), base_bundle=rebase)


def put_overlay(src: Path, package: Path, trunk: str, k: int, files: dict) -> None:
    """Copy the r2SCAN overlay of member k, its base path rewritten to the package's base member k mod 5."""

    from tips.checkpoint import overlay_digest

    rel = f"{trunk}/r2scan/m{k}"
    put_file(src / OVERLAY_FILES[1], package, f"{rel}/{OVERLAY_FILES[1]}", files)
    put_file(src / OVERLAY_FILES[0], package, f"{rel}/{OVERLAY_FILES[0]}", files, rebase=f"../../base/m{k % BASES}")
    if overlay_digest(package / rel) != overlay_digest(src):
        raise SystemExit(f"{rel}: the copy's content digest differs from {src}")


def put_start(member: dict, package: Path, trunk: str, k: int, files: dict) -> dict:
    """Copy the starting adapter and teacher composition of member k for a later experimental fit; their package
    paths."""

    out = {}
    for key, sub in (("init_adapter", "adapter"), ("teacher_composition", "teacher_composition")):
        out[key] = f"{trunk}/init/m{k}/{sub}"
        for name in ADAPTER_FILES:
            put_file(Path(member[key]) / name, package, f"{out[key]}/{name}", files,
                     rebase=f"../../../base/m{k % BASES}" if name == ADAPTER_FILES[0] else None)
    return out


# The package's classifier files: stem, module and class.
MODEL_FILES = {"risk": ("risk_model", "tips.uncertainty", "DSPRiskModel"),
               "melting": ("melting_model", "tips.melting", "MeltingTemperatureModel")}


def model_file(directory: Path, kind: str) -> Path:
    """A package's classifier file of ``kind`` (risk, melting): the arrays (.npz), else the pickle (.pkl)."""

    stem = MODEL_FILES[kind][0]
    arrays, pickled = (Path(directory) / f"{stem}{suffix}" for suffix in (".npz", ".pkl"))
    return pickled if pickled.is_file() and not arrays.is_file() else arrays


def put_model(src: Path, package: Path, rel_dir: str, kind: str, files: dict) -> str:
    """Copy a classifier into the package as arrays (REL_DIR/<stem>.npz, a pickle converted first) and record it in
    ``files``; its relative path."""

    import importlib

    stem, module, name = MODEL_FILES[kind]
    src = Path(src)
    rel = f"{rel_dir}/{stem}.npz" if rel_dir else f"{stem}.npz"
    if src.suffix == ".npz":
        put_file(src, package, rel, files)
        return rel
    dst = package / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.npz")
    written = getattr(importlib.import_module(module), name).from_pickle(src).save(tmp)
    os.replace(written if Path(written).is_file() else tmp, dst)
    files[rel] = {"source": str(src.resolve()), "source_sha256": sha256(src), "converted": f"{name}.from_pickle",
                  "sha256": sha256(dst)}
    return rel


# The load check predicts these crystals (lattice constants in A).
CHECK_CRYSTALS = (("Si", "diamond", 5.43), ("NaCl", "rocksalt", 5.64), ("Cu", "fcc", 3.61))


def check_model(entry: Any, levels: Iterable[str]) -> tuple[Any, dict[str, dict], list[str]]:
    """Load a package entry (tips.api.PretrainedEnsemble) and predict the check crystals at 300 and 1000 K: the
    predictor, each level's result and the warnings about files that were not found or skipped."""

    import warnings

    import numpy as np
    from ase.build import bulk

    from tips import api

    api.PRETRAINED_MODELS[entry.name] = entry  # in this process only
    structures = [bulk(name, lattice, a=a) for name, lattice, a in CHECK_CRYSTALS]
    results = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        predictor = api.load_pretrained(entry.name)
        for level in levels:
            pred = predictor.predict(structures, temperature_K=[300.0, 1000.0], pressure_GPa=0.0, level=level)
            g = np.asarray(pred.gibbs_free_energy_eV_per_atom, dtype=float)
            results[level] = {"shape": list(g.shape), "finite": bool(np.isfinite(g).all()),
                              "G_eV_per_atom": g[..., 0].tolist()}
    skipped = [str(w.message) for w in caught if "not found" in str(w.message) or "skipped" in str(w.message)]
    return predictor, results, skipped


def write_check(package: Path, trunks: dict[str, dict], ok: bool) -> int:
    """Write PACKAGE/check.json and return the job's exit status."""

    report = {"package": str(package), "loader": "tips.api.load_pretrained", "trunks": trunks, "ok": ok}
    write_json(package / "check.json", report)
    print(json.dumps(report, indent=1))
    return 0 if ok else 1
