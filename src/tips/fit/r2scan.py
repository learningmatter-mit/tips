"""Fit the r2SCAN level on a base and package both: static energy, vibrational and volume overlays, calibrators.

    python -m tips.fit.r2scan --parent NAME --recipe configs/r2scan/RECIPE.yaml --name NEW     plan and submit a build

--parent is a package built by tips.fit.base; --parent-record describes any other base (docs/training.md).  Each trunk
has five base members (b = 0-4) and ten level members (k = 0-9, seed 42 + k): member k sits on base member k mod 5, and
k = 5-9 combine the overlay of base member k - 5 with their own static energy.  The steps are tools of tips.fit.level.
The package MODELS/NEW holds the base, the overlays and calibrators, and the starting adapters of the experimental fit.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import Any

from tips.fit import build as B
from tips.fit import catalog, launch

RUNS_ROOT = B.RUNS_ROOT
MODELS_ROOT = B.MODELS_ROOT
SEED0, BASES, MEMBERS = B.SEED0, B.BASES, B.MEMBERS
OVERLAY_FILES, ADAPTER_FILES = B.OVERLAY_FILES, B.ADAPTER_FILES
BUILT_BY = "tips.fit.r2scan"
BASE_BUILDER = "tips.fit.base"
RECIPE_KEYS = {"name", "description", "paths", "labels", "inputs", "static", "fit", "eos", "calibrate", "smoke"}
# The keys of a parent record (docs/training.md).
RECORD_KEYS = {"package", "runs", "inputs", "invariants", "experimental_record"}
# The steps in submission order, each with (GPU, CPUs, memory, time limit).
SHAPE = {"inputs": (True, 8, "96G", "02:00:00"), "invariants": (False, 8, "96G", "01:00:00"),
         "metal_shift": (False, 8, "32G", "00:30:00"), "static": (True, 8, "160G", "01:30:00"),
         "fit": (True, 8, "128G", "03:00:00"), "assemble": (False, 8, "32G", "00:20:00"),
         "eos": (True, 8, "128G", "01:00:00"), "members": (False, 8, "64G", "00:30:00"),
         "calibrate": (True, 8, "160G", "03:00:00")}


# Recipe --------------------------------------------------------------------------------------------------------------


def load_recipe(path: str | Path) -> dict:
    """The recipe with its includes merged, dataset names resolved, ${paths} filled and the defaults set."""

    path, raw, sources = B.read_config(path, RECIPE_KEYS)
    recipe = B.fill_recipe(raw)
    recipe.setdefault("name", path.stem)
    for key in ("inputs", "static", "fit", "eos", "calibrate", "smoke"):
        recipe.setdefault(key, {})
    if not recipe.get("labels"):
        raise SystemExit(f"{path}: labels (the level's label set) is required")
    read = {"inputs", "invariants", "labels", "out"}
    owned = {"inputs": {"members", "out", "task", "device"}, "static": {"base", "inputs", "out", "seed"},
             "fit": {"member", *read}, "eos": {"base", "seed", *read}, "calibrate": {"overlays", *read}}
    for step, keys in owned.items():
        bad = sorted(keys & set(recipe[step].get("options") or {}))
        if bad:
            raise SystemExit(f"{path}: {step}.options sets {bad}, which the driver sets per member and build")
    recipe["sources"] = sources
    return recipe


def step_options(recipe: dict, step: str, smoke: bool) -> dict:
    """The options of a step, with ``smoke`` the recipe's smoke overrides merged over them."""

    options = dict(recipe[step].get("options") or {})
    return B.merge(options, (recipe["smoke"] or {}).get(step)) if smoke else options


# Parent --------------------------------------------------------------------------------------------------------------


def read_record(record: str | os.PathLike[str] | dict) -> dict:
    """A parent record: a JSON file (its data:NAME values resolved through the catalog) or a mapping."""

    data = catalog.resolve_tree(dict(record)) if isinstance(record, dict) else catalog.recorded(record)
    unknown = sorted(set(data) - RECORD_KEYS - {"_comment"})
    missing = sorted({"package", "runs"} - set(data))
    if unknown or missing:
        raise SystemExit(f"parent record: unknown keys {unknown}, missing {missing} (keys: {sorted(RECORD_KEYS)})")
    return data


def resolve_parent(name: str, trunks: list[str], record: str | os.PathLike[str] | dict | None = None) -> dict:
    """The base to fit on, from its package or ``record``.  Per trunk: the member runs, their seeds and the adapter
    inputs.  Shared: the frozen-UMA invariants and the experimental record.  The inputs and invariants are None when
    this build makes them."""

    out: dict[str, Any] = {"name": name, "trunks": {}}
    if record is None:
        package = MODELS_ROOT / name
        manifest = catalog.recorded(package / "manifest.json") if (package / "manifest.json").is_file() else None
        if not manifest or manifest.get("built_by") != BASE_BUILDER:
            raise SystemExit(f"parent {name!r}: no package built by tips.fit.base at {package} (or give "
                             "--parent-record)")
        out.update(package=str(package), source=f"package {package} (built by {manifest['built_by']})", invariants=None,
                   experimental_record=None, block_features_dtype=manifest.get("block_features_dtype") or {})
        for trunk in trunks:
            runs = manifest["runs"].get(trunk)
            if not runs or sorted(map(int, runs)) != list(range(BASES)):
                raise SystemExit(f"{package}: no five base members of {trunk}")
            out["trunks"][trunk] = {"runs": [runs[str(b)]["run"] for b in range(BASES)],
                                    "seeds": [int(runs[str(b)]["seed"]) for b in range(BASES)],
                                    "inputs": None}
        return out
    spec = read_record(record)
    package = Path(spec["package"])
    manifest = json.loads((package / "manifest.json").read_text())
    out.update(package=str(package), source=f"package {package} with a parent record",
               invariants=spec.get("invariants"), experimental_record=spec.get("experimental_record"),
               block_features_dtype=manifest.get("block_features_dtype") or {})
    for trunk in trunks:
        seeds = [SEED0 + b for b in range(BASES)]
        out["trunks"][trunk] = {"runs": [catalog.fill(spec["runs"], trunk=trunk, seed=s) for s in seeds],
                                "seeds": seeds, "inputs": spec.get("inputs")}
    return out


def check_parent(parent: dict, recipe: dict, trunks: list[str], bases: list[int]) -> list[str]:
    """The input files of a build that are missing."""

    missing = []
    for trunk in trunks:
        p = parent["trunks"][trunk]
        for b in bases:
            run = Path(p["runs"][b])
            for rel in ("config.json", "model.safetensors", "evaluation/validation/predictions.parquet"):
                if not (run / rel).is_file():
                    missing.append(str(run / rel))
            if p["inputs"] and not (Path(p["inputs"]) / Path(os.path.realpath(run)).name).is_dir():
                missing.append(str(Path(p["inputs"]) / Path(os.path.realpath(run)).name))
        package = Path(parent["package"]) / trunk
        for rel in (*(f"base/m{b}/config.json" for b in bases), "calibrators/pbe/calibrators.json"):
            if not (package / rel).is_file():
                missing.append(str(package / rel))
    if parent["invariants"] and not Path(parent["invariants"]).is_dir():
        missing.append(parent["invariants"])
    manifest = Path(recipe["labels"]) / "manifest.json"
    if not manifest.is_file() or json.loads(manifest.read_text()).get("complete") is not True:
        missing.append(f"{manifest} (complete=true)")
    return missing


# Plan ----------------------------------------------------------------------------------------------------------------


def parse_members(text: str | None, smoke: bool) -> list[int]:
    if not text:
        return [0, 1, 5] if smoke else list(range(MEMBERS))
    members = B.parse_indices(text)
    if len(base_members(members)) < 2:
        raise SystemExit("--members: at least two base members (the package's check loads them as an ensemble)")
    return members


def base_members(members: list[int]) -> list[int]:
    return sorted({k % BASES for k in members})


def step_key(plan: dict, label: str) -> str:
    """What a step depends on in the plan: its tasks, for the package and its check the member set."""

    if label in plan["steps"]:
        return ",".join(sorted(plan["steps"][label]["tasks"], key=int))
    return ",".join(map(str, plan["members"])) + "|" + ",".join(plan["trunks"])


class Layout:
    """Every path of a build under ``root``."""

    def __init__(self, root: Path, name: str, parent: dict, smoke: bool):
        self.root, self.name, self.parent = Path(root), name, parent
        self.level = self.root / "r2scan"
        self.package = self.root / "package" if smoke else MODELS_ROOT / name

    def run(self, trunk: str, b: int) -> str:
        return self.parent["trunks"][trunk]["runs"][b]

    def seed(self, trunk: str, b: int) -> int:
        return int(self.parent["trunks"][trunk]["seeds"][b])

    def inputs_root(self, trunk: str) -> Path:
        given = self.parent["trunks"][trunk]["inputs"]
        return Path(given) if given else self.level / "inputs" / trunk

    def inputs(self, trunk: str, b: int) -> Path:
        return self.inputs_root(trunk) / Path(os.path.realpath(self.run(trunk, b))).name

    def invariants(self) -> Path:
        return Path(self.parent["invariants"]) if self.parent["invariants"] else self.level / "invariants"

    def member(self, trunk: str, k: int) -> Path:
        return self.level / trunk / f"m{k}"

    def table(self) -> Path:
        return self.level / "metal_shift.json"


def task(argv: list, outputs: list) -> dict:
    return {"argv": [str(a) for a in argv], "outputs": [str(o) for o in outputs]}


def tool(name: str) -> list[str]:
    """The command of a level tool (a module of tips.fit.level) with the jobs' interpreter."""

    return [B.python(), "-m", f"tips.fit.level.{name}"]


def arguments(argv: list[str]) -> list[str]:
    """A command's arguments after its interpreter and module or script."""

    return argv[3:] if len(argv) > 2 and argv[1] == "-m" else argv[2:]


def read_options(L: Layout, recipe: dict, trunk: str, bases: list[int]) -> list:
    """The options of a step that reads the stored inputs of the base members ``bases`` and the labels."""

    return ["--inputs", *(L.inputs(trunk, b) for b in bases), "--invariants", L.invariants(), "--labels",
            recipe["labels"]]


def build_steps(L: Layout, recipe: dict, trunks: list[str], members: list[int], smoke: bool) -> dict[str, dict]:
    """Every step of the build with its tasks."""

    steps: dict[str, dict] = {}
    for trunk in trunks:
        if not L.parent["trunks"][trunk]["inputs"]:
            steps[f"inputs.{trunk}"] = {"step": "inputs", "trunk": trunk, "tasks": input_tasks(L, recipe, trunk)}
    if not L.parent["invariants"]:
        trunk = trunks[0]  # the invariants of the UMA features are the same for all members
        made = steps.get(f"inputs.{trunk}")
        ntasks = len(made["tasks"]) if made else len(list(L.inputs(trunk, 0).glob("task-*.pt")))
        argv = [*tool("fit_overlay"), "invariants", "--member", L.run(trunk, 0), "--inputs", L.inputs(trunk, 0),
                "--out", L.invariants(), "--tasks", "{task}"]
        steps["invariants"] = {"step": "invariants", "trunk": trunk,
                               "tasks": {str(t): task(argv, []) for t in range(ntasks)}}
    argv = [*tool("fit_metal_shift"), "--labels", recipe["labels"], "--out", L.table()]
    steps["metal_shift"] = {"step": "metal_shift", "trunk": None, "tasks": {"0": task(argv, [L.table()])}}
    for trunk in trunks:
        tasks = member_tasks(L, recipe, trunk, members, smoke)
        if not smoke and base_members(members) == list(range(BASES)):
            tasks["calibrate"] = {"0": calibration_task(L, recipe, trunk)}
        for name, step in tasks.items():
            steps[f"{name}.{trunk}"] = {"step": name, "trunk": trunk, "tasks": step}
    return steps


def input_tasks(L: Layout, recipe: dict, trunk: str) -> dict[str, dict]:
    """The adapter inputs of every base member (extract_adapter_inputs), split into tasks over the structures."""

    options = dict(recipe["inputs"].get("options") or {})
    ntasks = int(options.pop("ntasks", 20))
    runs = [L.run(trunk, b) for b in range(BASES)]
    argv = [*tool("extract_adapter_inputs"), "--task", "{task}", "--ntasks", ntasks, "--out", L.inputs_root(trunk),
            "--members", *runs, *B.option_tokens(options)]
    return {str(t): task(argv, [L.inputs(trunk, b) / f"task-{t:03d}.pt" for b in range(BASES)])
            for t in range(ntasks)}


def member_tasks(L: Layout, recipe: dict, trunk: str, members: list[int], smoke: bool) -> dict[str, dict]:
    """The steps that make the level members of a trunk: the static energy of every member, the fit, assembly and bulk
    modulus (eos) of the base members, and the overlays of the members above them."""

    options = {name: B.option_tokens(step_options(recipe, name, smoke)) for name in ("static", "fit", "eos")}
    weights = OVERLAY_FILES[1]
    tasks: dict[str, dict] = {name: {} for name in ("static", "fit", "assemble", "eos")}
    for k in members:
        b, out = k % BASES, L.member(trunk, k) / "static"
        argv = [*tool("distill_experimental"), "--base", L.run(trunk, b), "--inputs", L.inputs(trunk, b), "--out", out,
                "--seed", SEED0 + k, *options["static"]]
        adapters = [out / name / ADAPTER_FILES[1] for name in ("adapter_distilled", "adapter_composition_aux")]
        tasks["static"][str(k)] = task(argv, [out / "metrics.json", *adapters])
    for b in base_members(members):
        m, read = L.member(trunk, b), read_options(L, recipe, trunk, [b])
        for name, argv, out in (
            ("fit", [*tool("fit_overlay"), "fit", "--member", L.run(trunk, b), *read, *options["fit"]], m / "fit"),
            ("assemble", [*tool("assemble_level"), "--fit", m / "fit", "--static-run", m / "static", "--table",
                          L.table()], m / "assemble"),
            ("eos", [*tool("fit_eos"), "--base", m / "assemble", "--seed", L.seed(trunk, b), *read, *options["eos"]],
             m / "overlay"),
        ):
            tasks[name][str(b)] = task([*argv, "--out", out], [out / weights])
    stack = [k for k in members if k >= BASES]
    if stack:
        specs = [{"k": k, "seed": SEED0 + k, "base": k - BASES, "base_run": L.run(trunk, k - BASES),
                  "source": str(L.member(trunk, k - BASES) / "overlay"), "static": str(L.member(trunk, k) / "static"),
                  "out": str(L.member(trunk, k) / "overlay")} for k in stack]
        tasks["members"] = {"0": {"members": specs, "outputs": [f"{m['out']}/{weights}" for m in specs]}}
    return tasks


def calibration_task(L: Layout, recipe: dict, trunk: str) -> dict:
    """The interval calibrators of the level."""

    bases, out = list(range(BASES)), L.level / trunk / "calibrators"
    argv = [*tool("calibrate"), "--overlays", *(L.member(trunk, b) / "overlay" for b in bases),
            *read_options(L, recipe, trunk, bases), *B.option_tokens(recipe["calibrate"].get("options") or {}),
            "--out", out]
    return task(argv, [out / "calibrators.json"])


def make_plan(args, recipe: dict, parent: dict, code: Path, commit: str) -> dict:
    root = RUNS_ROOT / args.name
    L = Layout(root, args.name, parent, args.smoke)
    return {
        "name": args.name, "display": B.display(args.name), "created": B.now(), "built_by": BUILT_BY,
        "smoke": bool(args.smoke), "trunks": args.trunks, "members": args.members,
        "bases": base_members(args.members),
        "code": {"snapshot": str(code), "commit": commit},
        "recipe": B.config_record(args.recipe, recipe),
        "parent": parent,
        "roots": {"runs": str(root), "level": str(L.level), "package": str(L.package), "logs": str(root / "logs")},
        "steps": build_steps(L, recipe, args.trunks, args.members, args.smoke),
        "jobs": [], "submissions": [],
    }


def validate(plan: dict) -> None:
    """Parse every static command."""

    from tips.fit.level import distill_experimental

    for step in plan["steps"].values():
        if step["step"] == "static":
            for task in step["tasks"].values():
                distill_experimental.parse_args(arguments(task["argv"]))


# Submit --------------------------------------------------------------------------------------------------------------

# The steps each step waits for: all of them (afterok), or task b for task b (aftercorr).
AFTER = {"invariants": ("inputs",), "static": ("inputs",), "fit": ("inputs", "invariants"),
         "assemble": ("metal_shift",), "members": ("eos", "static"), "calibrate": ("eos",)}
AFTER_TASK = {"assemble": ("fit", "static"), "eos": ("assemble",)}
ARRAYS = ("static", "fit", "assemble", "eos")  # arrays even with one task


def submit(plan: dict, dry: bool, resume: bool, previous: dict | None = None) -> B.Submitter:
    S = B.Submitter(plan, dry, resume, previous=previous, step_key=step_key)
    job = [*B.module(BUILT_BY), "job", str(Path(plan["roots"]["runs"]) / "plan.json")]
    ids: dict[str, str | None] = {}

    def upstream(names: tuple[str, ...], trunk: str | None) -> list[str | None]:
        return [ids.get(name if name in ("invariants", "metal_shift") else f"{name}.{trunk}") for name in names]

    for name, (gpu, cpus, mem, time) in SHAPE.items():
        for label, step in plan["steps"].items():
            if step["step"] != name:
                continue
            outputs = B.expect(f for t in step["tasks"].values() for f in t["outputs"])
            if S.skip(label, outputs):
                continue
            trunk, tasks = step["trunk"], sorted(step["tasks"], key=int)
            array = tasks if len(tasks) > 1 or name in ARRAYS else None
            after = {"afterok": upstream(AFTER.get(name, ()), trunk),
                     "aftercorr": upstream(AFTER_TASK.get(name, ()), trunk)}
            ids[label] = S.reuse(label, outputs, gpu, len(tasks)) or S.submit(
                label, name=f"rfit-{name}" + (f"-{trunk}" if trunk else ""),
                command=[*job, label, *([] if array else ["--task", tasks[0]])], gpu=gpu, cpus=cpus, mem=mem, time=time,
                array=array, after=after, outputs=outputs, tasks=len(tasks))
    B.submit_package(S, "rfit", job, {"afterok": [ids.get(s) for s in plan["steps"]]})
    S.report_skipped()
    return S


def build(args) -> int:
    B.check_name(args.name)
    args.trunks = B.parse_trunks(args.trunks)
    members_text, args.members = args.members, parse_members(args.members, args.smoke)
    root = RUNS_ROOT / args.name
    plan_path = root / "plan.json"
    code, commit = B.snapshot(args.code, args.dry_run, "rfit")
    plan, previous = B.existing_plan(plan_path, args.resume), {}
    if plan:
        if plan.get("built_by") != BUILT_BY or Path(args.recipe).resolve() != Path(plan["recipe"]["path"]):
            raise SystemExit(f"--resume: {plan_path} was planned by {plan.get('built_by')} with another recipe")
        B.check_unchanged(plan["recipe"])
        previous = B.previous_jobs(plan, step_key)
        plan["code"] = {"snapshot": str(code), "commit": commit}
        members = parse_members(members_text, plan["smoke"]) if members_text or plan["smoke"] else plan["members"]
        members = sorted(set(members) | set(plan["members"]))
        if members != plan["members"]:  # the plan's steps again over all members; tasks with outputs end at once
            print(f"resume: members {plan['members']} -> {members}")
            L = Layout(root, plan["name"], plan["parent"], plan["smoke"])
            plan["members"], plan["bases"] = members, base_members(members)
            plan["steps"] = build_steps(L, plan["recipe"]["resolved"], plan["trunks"], members, plan["smoke"])
            validate(plan)
    else:
        B.check_unused(root / "package" if args.smoke else MODELS_ROOT / args.name, root)
        recipe = load_recipe(args.recipe)
        parent = resolve_parent(args.parent, args.trunks, args.parent_record)
        missing = check_parent(parent, recipe, args.trunks, base_members(args.members))
        if missing:
            raise SystemExit(f"parent {args.parent}: {len(missing)} inputs missing, e.g. {missing[:5]}")
        plan = make_plan(args, recipe, parent, code, commit)
        validate(plan)
    print(f"r2SCAN build {plan['name']}: parent {plan['parent']['name']} ({plan['parent']['source']}), recipe "
          f"{plan['recipe']['path']}, trunks {','.join(plan['trunks'])}, members {plan['members']}, "
          f"{B.code_note(code, commit, args.dry_run, 'smoke' if plan['smoke'] else '')}")
    # the static energies, fits and inputs can run at once
    peak = sum(len(s["tasks"]) for s in plan["steps"].values() if s["step"] in ("static", "fit", "inputs")) + 4
    B.check_gpu_cap(peak, args.dry_run)
    if not args.dry_run:
        Path(plan["roots"]["logs"]).mkdir(parents=True, exist_ok=True)
        B.write_json(plan_path, plan)  # before any job starts: the jobs read their step from it
    S = submit(plan, args.dry_run, args.resume, previous)
    print(f"GPU tasks in this build: {S.gpus}; jobs: {len(S.jobs)}")
    if args.dry_run:
        return 0
    return B.finish(plan, S, root)


# Jobs ----------------------------------------------------------------------------------------------------------------


def job(args) -> int:
    plan = json.loads(Path(args.plan).read_text())
    if args.step == "package":
        return run_package(plan)
    if args.step == "check":
        return run_check(plan)
    if args.step not in plan["steps"]:
        raise SystemExit(f"unknown step {args.step}")
    step = plan["steps"][args.step]
    k = os.environ.get("SLURM_ARRAY_TASK_ID") or args.task
    if k is None:
        raise SystemExit(f"{args.step}: a task (SLURM_ARRAY_TASK_ID or --task)")
    task = step["tasks"][str(k)]
    if task.get("outputs") and all(Path(p).is_file() and Path(p).stat().st_size > 0 for p in task["outputs"]):
        print(f"[rfit] {args.step} task {k}: outputs present, done already", flush=True)
        return 0
    if step["step"] == "members":
        return run_members(plan, task)
    argv = [a.replace("{task}", str(k)) for a in task["argv"]]
    print(f"[rfit] {shlex.join(argv)}", flush=True)
    return subprocess.run(argv, check=False).returncode


def build_member(source: Path, static_run: Path, out: Path, k: int, seed: int, base: int) -> None:
    """Write member k (5-9): the overlay ``source`` of base member k - 5 with member k's static energy."""

    from tips.checkpoint import load_model_bundle, save_overlay
    from tips.fit.level.assemble_level import with_static_energy

    model, meta = load_model_bundle(source, backend="torch")
    payload = meta["r2scan_overlay"]
    model, static = with_static_energy(model, static_run)
    metadata = {**payload["metadata"], "components": {**payload["metadata"]["components"], "static": static},
                "stack_member": {"member": k, "static_seed": seed, "base_member": base, "from": str(source)}}
    save_overlay(out, model.eval(), "r2scan", base_bundle=Path(payload["base_bundle"]), metadata=metadata)


def run_members(plan: dict, task: dict) -> int:
    for m in task["members"]:
        static_run = Path(m["static"])
        stage = catalog.recorded(static_run / "args.json")
        if os.path.realpath(stage["base"]) != os.path.realpath(m["base_run"]):
            raise SystemExit(f"{static_run} was distilled on {stage['base']}, not base member {m['base']} "
                             f"({m['base_run']})")
        build_member(Path(m["source"]), static_run, Path(m["out"]), m["k"], m["seed"], m["base"])
        print(f"[rfit] member {m['k']}: {m['source']} + static {static_run} -> {m['out']}", flush=True)
    return 0


# Package -------------------------------------------------------------------------------------------------------------


def run_package(plan: dict) -> int:
    """Copy the parent's base files, the overlays, the calibrators and the experimental fit's starting adapters into the
    package and write its manifest: every file's source and sha256, the recipe, the code and the experimental record."""

    package = Path(plan["roots"]["package"])
    parent, level = plan["parent"], Path(plan["roots"]["level"])
    source = Path(parent["package"])
    files: dict[str, dict] = {}

    def put_present(directory: Path, rel: str, names: tuple[str, ...]) -> None:
        for name in names:
            if (directory / name).is_file():
                B.put_file(directory / name, package, f"{rel}/{name}", files)

    record = experimental_record(plan) if plan["members"] == list(range(MEMBERS)) else None
    for trunk in plan["trunks"]:
        for b in plan["bases"]:
            put_present(source / trunk / "base" / f"m{b}", f"{trunk}/base/m{b}", B.BASE_FILES)
        for k in plan["members"]:
            B.put_overlay(level / trunk / f"m{k}" / "overlay", package, trunk, k, files)
        put_present(source / trunk / "calibrators/pbe", f"{trunk}/calibrators/pbe", B.CALIBRATOR_FILES)
        if f"calibrate.{trunk}" in plan["steps"]:
            put_present(level / trunk / "calibrators", f"{trunk}/calibrators/r2scan", B.CALIBRATOR_FILES)
        risk = B.model_file(source / trunk, "risk")
        if risk.is_file():
            B.put_model(risk, package, trunk, "risk", files)
        if record:
            for k, member in enumerate(record["trunks"][trunk]["members"]):
                member.update(B.put_start(member, package, trunk, k, files))
    melting = B.model_file(source, "melting")
    if melting.is_file():
        B.put_model(melting, package, "", "melting", files)
    if (source / "melting_model.json").is_file():
        B.put_file(source / "melting_model.json", package, "melting_model.json", files)
    manifest = {
        "version": B.version_of(plan["name"]), "created": B.now(), "built_by": BUILT_BY, "name": plan["name"],
        "levels": ["pbe", "r2scan"], "source_models": {B.model_name(plan["name"], t): t for t in plan["trunks"]},
        "block_features_dtype": {t: (parent.get("block_features_dtype") or {}).get(t, "float32")
                                 for t in plan["trunks"]},
        "members": plan["members"], "smoke": plan["smoke"], "code": plan["code"], "recipe": plan["recipe"],
        "parent": {"name": parent["name"], "source": parent["source"]},
        "runs": {"level": str(level)},
        "jobs": plan.get("jobs", []), "files": files,
    }
    if record:
        manifest["experimental_record"] = record
    B.write_json(package / "manifest.json", manifest)
    print(f"package {package}: {len(files)} files, manifest {package / 'manifest.json'}")
    return 0


def experimental_record(plan: dict) -> dict:
    """What tips.fit.experimental needs of this package beyond its model files: the parent's experimental record with
    each member's starting adapter, teacher composition and adapter inputs."""

    parent = plan["parent"]
    extra = parent.get("experimental_record") or {}
    level = Path(plan["roots"]["level"])
    L = Layout(Path(plan["roots"]["runs"]), plan["name"], parent, plan["smoke"])
    out = {k: v for k, v in extra.items() if k not in ("trunks", "package")}
    out["trunks"] = {}
    for trunk in plan["trunks"]:
        x = extra.get("trunks", {}).get(trunk, {})
        members = [{"init_adapter": str(level / trunk / f"m{k}" / "static" / "adapter_distilled"),
                    "teacher_composition": str(level / trunk / f"m{k}" / "static" / "adapter_composition_aux"),
                    "distill_inputs": str(L.inputs(trunk, k % BASES))} for k in range(MEMBERS)]
        out["trunks"][trunk] = {**{k: v for k, v in x.items() if k != "members"}, "members": members}
    return out


def run_check(plan: dict) -> int:
    """Load the package and predict three crystals at levels pbe and r2scan; load the members above the base."""

    from tips import api
    from tips.checkpoint import load_model_bundle
    from tips.uncertainty import load_calibrators

    package = Path(plan["roots"]["package"])
    manifest = json.loads((package / "manifest.json").read_text())
    trunks, ok = {}, True

    def present(path: Path) -> Path | None:
        return path if path.is_file() else None

    for trunk in plan["trunks"]:
        root = package / trunk
        entry = api.PretrainedEnsemble(
            name=f"rfit-{plan['name']}-{trunk}", members=tuple(root / "base" / f"m{b}" for b in plan["bases"]),
            feature_spec=api.MODEL_FEATURES, calibrators=present(root / "calibrators/pbe/calibrators.json"),
            risk_model=present(B.model_file(root, "risk")),
            overlays=tuple(root / "r2scan" / f"m{b}" for b in plan["bases"]),
            overlay_calibrators=present(root / "calibrators/r2scan/calibrators.json"),
            block_features_dtype=manifest["block_features_dtype"].get(trunk, "float32"))
        _, levels, skipped = B.check_model(entry, ("pbe", "r2scan"))
        stack = [k for k in plan["members"] if k >= BASES]
        for k in stack:
            load_model_bundle(root / "r2scan" / f"m{k}", backend="torch")
        trunks[trunk] = {"levels": levels, "stack_members": {str(k): "loads" for k in stack},
                         "skipped_artifacts": skipped,
                         "calibrators": sorted(load_calibrators(entry.overlay_calibrators))
                         if entry.overlay_calibrators else None}
        ok &= not skipped and all(level["finite"] for level in levels.values())
    return B.write_check(package, trunks, ok)


# Command line --------------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tips.fit.r2scan", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="plan and submit a build (the default command)")
    b.add_argument("--parent", required=True, help="the model whose base the level is fitted on")
    b.add_argument("--parent-record", default=None, metavar="RECORD.json",
                   help="the parent's record, for a base not built by tips.fit.base (docs/training.md)")
    b.add_argument("--recipe", required=True, help="the recipe YAML (configs/r2scan/)")
    launch.add_build_arguments(
        b, members="member indices, e.g. 0-9 or 0,1,5, on at least two base members (default 0-9, with --smoke 0,1,5); "
        "with --resume members to add", smoke="members 0, 1 and 5, short fits, no calibrators, the package under "
        "RUNS/NEW/package")
    j = sub.add_parser("job", help="one step of a plan (the build's jobs)")
    j.add_argument("plan")
    j.add_argument("step")
    j.add_argument("--task", default=None, help="the task of an array step outside Slurm (or of a single-task step)")
    args = ap.parse_args(launch.with_command(argv, "build"))
    if args.command == "build":
        B.use(launch.make(args.launcher, args.profile, args.dry_run, args.after))
        return build(args)
    return job(args)


if __name__ == "__main__":
    raise SystemExit(main())
