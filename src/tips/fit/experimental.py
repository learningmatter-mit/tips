"""Fit the experimental level on a package with an r2SCAN level and package the result.

    python -m tips.fit.experimental --parent NAME --recipe configs/experimental/RECIPE.yaml --name NEW

The fit reads tables of measured thermochemistry and phase transitions, which are not released
(docs/experimental_data.md).  --parent is a package built by tips.fit.r2scan or by this command; --parent-record
describes what any other package lacks (docs/training.md).

Each trunk has ten members (k = 0-9, seed 42 + k), each on the r2SCAN overlay of the same index.  The steps are the
distillation of the electronic and magnetic heads from computed labels, an adapter fit with held-out folds (cv) for the
calibrators, and one on all folds (all) for the package.  Each fit is followed by the recipe's
post-hoc steps.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

from tips.fit import build as B
from tips.fit import catalog, launch
from tips.fit.build import (
    ADAPTER_FILES,
    BASES,
    MEMBERS,
    SEED0,
    TRUNKS,
    merge,
    now,
    option_tokens,
    write_json,
)

RUNS_ROOT = B.RUNS_ROOT
MODELS_ROOT = B.MODELS_ROOT
FOLDS = {"cv": "cv,final", "all": "all"}
ADAPTER = {"cv": "adapter_final", "all": "adapter_all"}
RECIPE_KEYS = {"name", "description", "paths", "env", "distillation", "adapter", "posthoc", "calibrate",
               "smoke"}
# Options of the adapter fit that the driver sets per member and build, never the recipe.
DRIVER_KEYS = {"base", "physics_adapter", "init_adapter", "init_fold_adapters", "teacher_composition", "distill_inputs",
               "out", "seed", "folds"}
BUILT_BY = "tips.fit.experimental"
# The experimental record is what a build needs of its parent beyond the model files, stored in the manifest of a
# package built by one of PARENT_BUILDERS: the scoring tables, and per trunk the members' training inputs and the run
# folders.
RECORD_KEY = "experimental_record"
PARENT_BUILDERS = (BUILT_BY, "tips.fit.r2scan")


# Recipe --------------------------------------------------------------------------------------------------------------


def load_recipe(path: str | Path) -> dict:
    """The recipe with its includes merged, dataset names resolved, ${paths} filled and the defaults set."""

    path, raw, sources = B.read_config(path, RECIPE_KEYS)
    recipe = B.fill_recipe(raw)
    recipe.setdefault("name", path.stem)
    recipe.setdefault("env", {})
    recipe.setdefault("posthoc", [])
    recipe.setdefault("calibrate", {"view": "clean"})
    recipe.setdefault("smoke", {})
    if recipe.get("distillation"):
        missing = {"targets", "electronic", "magnetic", "exclusions"} - set(recipe["distillation"])
        if missing:
            raise SystemExit(f"{path}: missing distillation options {sorted(missing)}")
        for opts in (recipe["distillation"], recipe["smoke"].get("distillation", {})):
            owned = {"base", "inputs", "out", "seed"} & set(opts)
            if owned:
                raise SystemExit(f"{path}: the driver sets {sorted(owned)} for distillation")
    spec = recipe.get("adapter") or {}
    if set(spec) != {"options"}:
        raise SystemExit(f"{path}: adapter holds options")
    for where, options in [("adapter.options", spec["options"]),
                           ("smoke.adapter", (recipe["smoke"] or {}).get("adapter") or {})]:
        owned = sorted(DRIVER_KEYS & set(options or {}))
        if owned:
            raise SystemExit(f"{path}: {where} sets {owned}, which the driver sets per member (from the parent)")
    names = [step.get("name") for step in recipe["posthoc"]]
    valid = [n for n in names if n and re.fullmatch(r"[a-z][a-z0-9_]*", n) and n not in ("adapter", "distill")]
    if len(set(valid)) < len(names):
        raise SystemExit(f"{path}: post-hoc steps need distinct names [a-z][a-z0-9_]* other than adapter and "
                         f"distill: {names}")
    for step in recipe["posthoc"]:
        if set(step) - {"name", "options"}:
            raise SystemExit(f"{path}: post-hoc step {step['name']}: keys name and options only")
        owned = sorted(DRIVER_KEYS & set(step.get("options") or {}))
        if owned:
            raise SystemExit(f"{path}: post-hoc step {step['name']} sets {owned} (the driver's)")
    if recipe["calibrate"] is not False and set(recipe["calibrate"] or {}) - {"view"}:
        raise SystemExit(f"{path}: calibrate holds view (the label view of the calibrators' rows) or is false")
    for key, value in recipe["env"].items():
        if not isinstance(value, str) or "," in value:
            raise SystemExit(f"{path}: env {key} must be a string without commas (sbatch --export)")
    recipe["sources"] = sources
    return recipe


def distillation_options(recipe: dict, smoke: bool) -> dict:
    return merge(recipe["distillation"], recipe["smoke"].get("distillation") if smoke else None)


def adapter_options(recipe: dict, smoke: bool) -> dict:
    return merge(recipe["adapter"]["options"], recipe["smoke"].get("adapter") if smoke else None)


def adapter_argv(recipe: dict, member: dict, k: int, kind: str, out: str | Path, smoke: bool) -> list[str]:
    """Arguments of post_train_experimental for member k's adapter fit, with held-out folds (kind cv) or on all folds
    (kind all).  ``member`` holds its overlay, starting adapter, teacher composition and adapter inputs."""

    return ["--base", member["overlay"], "--init-adapter", member["init_adapter"],
            "--teacher-composition", member["teacher_composition"], "--distill-inputs", member["distill_inputs"],
            "--out", str(out), "--seed", str(SEED0 + k), "--folds", FOLDS[kind],
            *option_tokens(adapter_options(recipe, smoke))]


def posthoc_rest(step: dict, kind: str) -> list[str]:
    """The options of a post-hoc step."""

    return ["--folds", FOLDS[kind], *option_tokens(step.get("options") or {})]


# Parent --------------------------------------------------------------------------------------------------------------


def read_record(record: str | os.PathLike[str] | dict) -> dict:
    """An experimental record: a JSON file (its data:NAME values resolved through the catalog) or a mapping."""

    data = catalog.resolve_tree(dict(record)) if isinstance(record, dict) else catalog.recorded(record)
    if "trunks" not in data:
        raise SystemExit("experimental record: no trunks")
    return data


def package_parent(name: str, package: Path, manifest: dict, record: dict | None = None) -> dict:
    """A model package as a parent: its model files and its experimental record, or ``record`` merged over it."""

    package = Path(package)
    if record is not None:
        inherited = manifest.get(RECORD_KEY, {}) if manifest.get("built_by") in PARENT_BUILDERS else {}
        extra = merge(inherited, read_record(record))
        source = f"package {package} with the given experimental record"
    elif manifest.get("built_by") in PARENT_BUILDERS and RECORD_KEY in manifest:
        extra, source = manifest[RECORD_KEY], f"package {package} (built by {manifest['built_by']})"
    else:
        raise SystemExit(f"{package}: a package without an experimental record (built by {manifest.get('built_by')}):"
                         " give --parent-record")
    trunks = {}
    for trunk in TRUNKS:
        root = package / trunk
        if not root.is_dir() or trunk not in extra["trunks"]:
            continue
        x = extra["trunks"][trunk]
        if len(x.get("members", ())) != MEMBERS:
            raise SystemExit(f"{package}: {trunk} needs {MEMBERS} static starts, teacher compositions and input paths")
        built = sorted(int(d.name[1:]) for d in (root / "experimental").glob("m*") if d.is_dir())
        overlays = [str(root / "r2scan" / f"m{k}") for k in range(MEMBERS)]
        members = []
        for k in range(MEMBERS):
            inputs = {key: x["members"][k][key] for key in ("init_adapter", "teacher_composition", "distill_inputs")}
            for key in ("init_adapter", "teacher_composition"):  # relative to a package built by the fits
                if not inputs[key].startswith("/"):
                    inputs[key] = str(package / inputs[key])
            members.append({**inputs, "overlay": overlays[k], "adapter": str(root / "experimental" / f"m{k}")})
        trunks[trunk] = {
            "base": [str(root / "base" / f"m{b}") for b in range(BASES)], "r2scan": overlays, "members": members,
            "calibrators": {level: str(root / "calibrators" / level) for level in ("pbe", "r2scan", "experimental")},
            "risk_model": str(B.model_file(root, "risk")),
            "block_features_dtype": (manifest.get("block_features_dtype") or {}).get(trunk, "float32"),
            "built_members": built, "runs": x.get("runs")}
    return {"name": name, "source": source, "package": str(package), "tables": extra.get("tables"), "trunks": trunks}


def resolve_parent(name: str, record: str | os.PathLike[str] | dict | None = None) -> dict:
    """The parent of a build: the package MODELS_ROOT/<name>, or the one the record names (package_parent)."""

    data = read_record(record) if record is not None else None
    package = Path(data["package"]) if data and data.get("package") else MODELS_ROOT / name
    if not (package / "manifest.json").is_file():
        raise SystemExit(f"parent {name!r}: no {package}/manifest.json (a package of MODELS_ROOT, or the "
                         "parent record's package)")
    return package_parent(name, package, catalog.recorded(package / "manifest.json"), data)


def check_parent_inputs(parent: dict, recipe: dict, trunks: list[str], members: list[int]) -> list[str]:
    """The files of the parent that a build reads and that are missing."""

    missing = []

    def need(*paths: str | Path) -> None:
        missing.extend(str(path) for path in paths if not Path(path).exists())

    for trunk in trunks:
        p = parent["trunks"].get(trunk)
        if p is None:
            missing.append(f"{parent['name']}: no trunk {trunk}")
            continue
        for m in (p["members"][k] for k in members):
            need(f"{m['overlay']}/{B.OVERLAY_FILES[0]}", f"{m['init_adapter']}/{ADAPTER_FILES[0]}",
                 f"{m['teacher_composition']}/{ADAPTER_FILES[0]}", m["distill_inputs"])
        need(*(f"{base}/config.json" for base in p["base"]),
             *(f"{overlay}/{B.OVERLAY_FILES[0]}" for overlay in p["r2scan"][:BASES]),
             *(f"{p['calibrators'][level]}/calibrators.json" for level in ("pbe", "r2scan")), p["risk_model"])
    if recipe["calibrate"]:
        targets = (parent.get("tables") or {}).get("targets")
        if not targets or not Path(targets).is_dir():
            missing.append(f"scoring tables {targets}")
    return missing


# Plan ----------------------------------------------------------------------------------------------------------------


def parse_members(text: str | None, smoke: bool) -> list[int]:
    if not text:
        return [0, 1] if smoke else list(range(MEMBERS))
    return B.parse_indices(text)


def run_dir(root: Path, trunk: str, k: int, kind: str, step: str) -> Path:
    return root / "experimental" / trunk / f"m{k}" / kind / step


def done(run: str | Path) -> bool:
    log = Path(run) / "log.jsonl"
    return log.is_file() and '"event": "done"' in log.read_text()


def distillation_tasks(recipe: dict, parent: dict, trunk: str, members: list[int], root: Path, smoke: bool) -> dict:
    """The distillation of the electronic and magnetic heads, one task per base member."""

    options = option_tokens(distillation_options(recipe, smoke))
    p, tasks = parent["trunks"][trunk], {}
    for k in members:
        b = k % BASES
        inputs = p["members"][k]["distill_inputs"]
        if tasks.get(str(b), {"inputs": inputs})["inputs"] != inputs:
            raise ValueError(f"{trunk} base m{b}: its members must share the same adapter inputs")
        out = str(root / "experimental" / trunk / "physics" / f"m{b}")
        argv = ["--base", p["base"][b], "--inputs", inputs, "--out", out, "--seed", str(SEED0 + b), *options]
        tasks[str(b)] = {"out": out, "inputs": inputs, "argv": argv}
    return tasks


def make_plan(args, recipe: dict, parent: dict, code: Path, commit: str) -> dict:
    name = args.name
    root = RUNS_ROOT / name
    package = root / "package" if args.smoke else MODELS_ROOT / name
    chain = ["adapter", *[step["name"] for step in recipe["posthoc"]]]
    plan: dict[str, Any] = {
        "name": name, "display": B.display(name), "created": now(), "built_by": BUILT_BY, "smoke": bool(args.smoke),
        "trunks": args.trunks, "members": args.members,
        "code": {"snapshot": str(code), "commit": commit}, "recipe": B.config_record(args.recipe, recipe),
        "parent": parent, "env": dict(recipe["env"]), "chain": chain,
        "roots": {"runs": str(root), "package": str(package), "logs": str(root / "logs"),
                  "calibration": str(root / "calibration")},
        "steps": {}, "jobs": [], "submissions": [],
    }
    for trunk in args.trunks:
        heads = {}
        if recipe.get("distillation"):
            heads = distillation_tasks(recipe, parent, trunk, args.members, root, args.smoke)
            plan["steps"][f"distill.{trunk}"] = {"step": "distill", "trunk": trunk, "tasks": heads}
        for kind in ("cv", "all"):
            for i, step in enumerate(chain):
                tasks = {}
                for k in args.members:
                    run = run_dir(root, trunk, k, kind, step)
                    if step == "adapter":
                        argv = adapter_argv(recipe, parent["trunks"][trunk]["members"][k], k, kind, run, args.smoke)
                        if heads:
                            argv += ["--physics-adapter", heads[str(k % BASES)]["out"]]
                        tasks[str(k)] = {"run": str(run), "argv": argv}
                    else:
                        tasks[str(k)] = {"src": str(run_dir(root, trunk, k, kind, chain[i - 1])), "out": str(run),
                                         "rest": posthoc_rest(recipe["posthoc"][i - 1], kind)}
                plan["steps"][f"{step}.{kind}.{trunk}"] = {"step": step, "kind": kind, "trunk": trunk, "tasks": tasks}
    calibration = Path(plan["roots"]["calibration"])
    plan["calibrate"] = {
        "view": (recipe["calibrate"] or {}).get("view", "clean"),
        "rules": str(Path(adapter_options(recipe, False)["targets"]) / "rules"),
        "tables": str(calibration / "tables.json"),
        "trunks": {trunk: {"runs": [str(run_dir(root, trunk, k, "cv", chain[-1])) for k in args.members],
                           "members": str(calibration / trunk / "members"),
                           "calibrators": str(calibration / trunk / "calibrators.json")} for trunk in args.trunks}}
    return plan


def prepare_files(plan: dict) -> None:
    """Make the build's folders and the calibrators' table list."""

    for key in ("logs", "calibration"):
        Path(plan["roots"][key]).mkdir(parents=True, exist_ok=True)
    if plan["recipe"]["resolved"]["calibrate"]:
        write_json(Path(plan["calibrate"]["tables"]), plan["parent"]["tables"])


# Submit --------------------------------------------------------------------------------------------------------------


def submit(plan: dict, dry: bool, resume: bool) -> B.Submitter:
    S = B.Submitter(plan, dry, resume)
    runs, recipe, env = Path(plan["roots"]["runs"]), plan["recipe"]["resolved"], plan["env"]
    job = [*B.module(BUILT_BY), "job", str(runs / "plan.json")]
    members, n = plan["members"], len(plan["members"])
    last: dict[str, list] = {"cv": [], "all": []}  # the last job of each trunk's chains, None when skipped
    for trunk in plan["trunks"]:
        label, distill = f"distill.{trunk}", None
        if label in plan["steps"]:
            heads = plan["steps"][label]["tasks"]
            outputs = B.expect(f"{task['out']}/{name}" for task in heads.values() for name in ADAPTER_FILES)
            if not S.skip(label, outputs):
                distill = S.submit(label, name=f"xfit-distill-{trunk}", command=[*job, label], gpu=True,
                                   array=sorted(map(int, heads)), cpus=8, mem="96G", time="03:00:00", env=env,
                                   outputs=outputs, tasks=len(heads))
        for kind, adapter in ADAPTER.items():
            previous = None
            for step in plan["chain"]:
                label, fitting = f"{step}.{kind}.{trunk}", step == "adapter"
                pattern = str(run_dir(runs, trunk, 0, kind, step)).replace("/m0/", "/m*/")
                outputs = [{"glob": f"{pattern}/{adapter}/{ADAPTER_FILES[1]}", "count": n},
                           {"glob": f"{pattern}/log.jsonl", "count": n}]
                if S.skip(label, outputs):
                    previous = None
                    continue
                after = {"afterok": [distill]} if fitting else {"aftercorr": [previous]}
                previous = S.submit(label, name=f"xfit-{step}-{kind}-{trunk}", command=[*job, label], gpu=True,
                                    array=members, cpus=8, mem="96G" if fitting else "160G",
                                    time="02:30:00" if fitting else "01:00:00", after=after, env=env, outputs=outputs,
                                    tasks=n)
            last[kind].append(previous)

    def single(label: str, step: list[str], after: list[str | None], outputs: list[str | Path], **resources: Any):
        """Submit a job that is no array, unless its outputs exist."""

        outputs = B.expect(outputs)
        if S.skip(label, outputs):
            return None
        return S.submit(label, name="xfit-" + label.replace(".", "-"), command=[*job, *step], after={"afterok": after},
                        env=env, outputs=outputs, **resources)

    calibrate = None
    if recipe["calibrate"]:
        calibrators = [plan["calibrate"]["trunks"][t]["calibrators"] for t in plan["trunks"]]
        calibrate = single("calibrate", ["calibrate"], last["cv"], calibrators, cpus=16, mem="96G", time="06:00:00")
    package = Path(plan["roots"]["package"])
    assemble = single("assemble", ["assemble"], [*last["all"], calibrate], [package / "manifest.json"], cpus=4,
                      mem="32G", time="02:00:00")
    single("check", ["check"], [assemble], [package / "check.json"], gpu=True, cpus=8, mem="64G", time="01:00:00")
    S.report_skipped()
    return S


def build(args) -> int:
    B.check_name(args.name)
    args.trunks = B.parse_trunks(args.trunks)
    args.members = parse_members(args.members, args.smoke)
    root = RUNS_ROOT / args.name
    plan_path = root / "plan.json"
    code, commit = B.snapshot(args.code, args.dry_run, "xfit")
    plan = B.existing_plan(plan_path, args.resume)
    if plan:
        if Path(args.recipe).resolve() != Path(plan["recipe"]["path"]) or args.parent != plan["parent"]["name"]:
            raise SystemExit(f"--resume: {plan_path} was planned with {plan['recipe']['path']} on "
                             f"{plan['parent']['name']}")
        B.check_unchanged(plan["recipe"])
        plan["code"] = {"snapshot": str(code), "commit": commit}
    else:
        B.check_unused(root / "package" if args.smoke else MODELS_ROOT / args.name, root)
        recipe = load_recipe(args.recipe)
        parent = resolve_parent(args.parent, args.parent_record)
        missing = check_parent_inputs(parent, recipe, args.trunks, args.members)
        if missing:
            raise SystemExit(f"parent {args.parent}: {len(missing)} inputs missing, e.g. {missing[:5]}")
        if recipe.get("distillation") and not args.dry_run:
            options = distillation_options(recipe, args.smoke)
            sources = [Path(options[k]) for k in ("electronic", "magnetic", "exclusions")]
            sources.append(Path(options["targets"]) / "targets.parquet")
            if absent := [str(path) for path in sources if not path.is_file()]:
                raise SystemExit(f"missing computed inputs for experimental training: {absent}")
        plan = make_plan(args, recipe, parent, code, commit)
        validate(plan)
    print(f"build {plan['name']}: parent {plan['parent']['name']} ({plan['parent']['source']}), recipe "
          f"{plan['recipe']['path']}, trunks {','.join(plan['trunks'])}, members {plan['members']}, "
          f"{B.code_note(code, commit, args.dry_run, 'smoke' if plan['smoke'] else '')}")
    # one GPU per member and kind (task k of a step follows task k of the step before it), and the load check
    B.check_gpu_cap(2 * len(plan["trunks"]) * len(plan["members"]) + 1, args.dry_run)
    if not args.dry_run:
        prepare_files(plan)
        write_json(plan_path, plan)  # before any job starts: the jobs read their step from it
    S = submit(plan, args.dry_run, args.resume)
    print(f"GPU tasks in this build: {S.gpus}")
    counts = Counter(j["label"].rsplit(".", 1)[0] for j in S.jobs)
    print("jobs per step (array jobs count once; tasks = members): "
          + ", ".join(f"{k} {v}" for k, v in counts.items()))
    if args.dry_run:
        return 0
    return B.finish(plan, S, root)


def validate(plan: dict) -> None:
    """Parse the options of every planned distillation, fit and post-hoc step."""

    from tips.fit.adapter import posthoc
    from tips.fit.adapter.cli import parse_args as parse_fit
    from tips.fit.adapter.distill_physics import parse_args

    for step in plan["steps"].values():
        if step["step"] in ("distill", "adapter"):
            for task in step["tasks"].values():
                (parse_args if step["step"] == "distill" else parse_fit)(task["argv"])
            continue
        _, rest = posthoc.parse_args(["SRC", "OUT", *next(iter(step["tasks"].values()))["rest"]])
        parse_fit(["--base", "B", "--features", "F", "--targets", "T", "--out", "O", *rest])


# Jobs ----------------------------------------------------------------------------------------------------------------


def job(args) -> int:
    plan = json.loads(Path(args.plan).read_text())
    step = args.step
    if step in plan["steps"]:
        k = os.environ.get("SLURM_ARRAY_TASK_ID") or args.member
        if k is None:
            raise SystemExit(f"{step}: an array step (SLURM_ARRAY_TASK_ID or --member)")
        return run_task(plan, plan["steps"][step], plan["steps"][step]["tasks"][str(k)])
    if step == "calibrate":
        return run_calibrate(plan)
    if step == "assemble":
        return assemble(plan)
    if step == "check":
        return check(plan)
    raise SystemExit(f"unknown step {step}")


def run_module(plan: dict, name: str, argv: list[str], **env: str) -> int:
    """Run a module of the fit tools with the plan's environment and return its exit status."""

    cmd = [sys.executable, "-B", "-m", f"tips.fit.{name}", *argv]
    print("[xfit] " + shlex.join(cmd), flush=True)
    return subprocess.run(cmd, env={**os.environ, **plan["env"], **env}, check=False).returncode


def run_task(plan: dict, step: dict, task: dict) -> int:
    """One distillation, adapter fit or post-hoc step, unless it is done."""

    if step["step"] == "distill":
        if all((Path(task["out"]) / file).is_file() for file in ADAPTER_FILES):
            return 0
        return run_module(plan, "adapter.distill_physics", task["argv"])
    out = task["run"] if step["step"] == "adapter" else task["out"]
    if "src" in task and not done(task["src"]):
        raise SystemExit(f"{task['src']}: not done")
    if done(out):
        print(f"{out}: done already")
        return 0
    if step["step"] == "adapter":
        return run_module(plan, "adapter.post_train_experimental", task["argv"])
    return run_module(plan, "adapter.posthoc", [task["src"], out, *task["rest"]])


def run_calibrate(plan: dict) -> int:
    """The interval calibrators of each trunk, fitted on the held-out errors of its cv runs."""

    cal = plan["calibrate"]
    for t in (cal["trunks"][trunk] for trunk in plan["trunks"]):
        argv = ["--runs", *t["runs"], "--tables", cal["tables"], "--members", t["members"], "--out", t["calibrators"],
                "--view", cal["view"], "--exclusions", cal["rules"]]
        status = run_module(plan, "adapter.calibrate", argv, PYTHONDONTWRITEBYTECODE="1")
        if status:
            return status
        if not Path(t["calibrators"]).is_file():
            raise SystemExit(f"the calibration wrote no {t['calibrators']}")
    return 0


# Package -------------------------------------------------------------------------------------------------------------


def assemble(plan: dict) -> int:
    """Copy the parent's base, overlays, calibrators and risk model and this build's adapters and calibrators into the
    package and write its manifest: every file's source and sha256, the recipe, the code, the inputs and the
    experimental record, which makes the package a parent of the next build."""

    from tips.checkpoint import overlay_digest

    package = Path(plan["roots"]["package"])
    parent, recipe, steps = plan["parent"], plan["recipe"]["resolved"], plan["steps"]
    files: dict[str, dict] = {}

    def put(src: Path, rel: str, rebase: str | None = None) -> None:
        B.put_file(src, package, rel, files, rebase)

    record: dict[str, Any] = {"tables": parent.get("tables"), "trunks": {}}
    inputs: dict[str, Any] = {}
    for trunk in plan["trunks"]:
        pt = parent["trunks"][trunk]
        sources = [(Path(pt["base"][b]) / name, f"base/m{b}/{name}") for b in range(BASES) for name in B.BASE_FILES]
        for source, rel in sources:
            if source.is_file():
                put(source, f"{trunk}/{rel}")
        for k in sorted(set(range(BASES)) | set(plan["members"])):
            B.put_overlay(Path(pt["members"][k]["overlay"]), package, trunk, k, files)
        members = []
        for k in range(MEMBERS):
            m = pt["members"][k]
            if k not in plan["members"]:
                members.append({key: m[key] for key in ("init_adapter", "teacher_composition", "distill_inputs")})
                continue
            run = Path(steps[f"{plan['chain'][-1]}.all.{trunk}"]["tasks"][str(k)]["out"]) / ADAPTER["all"]
            rel = f"{trunk}/experimental/m{k}"
            put(run / ADAPTER_FILES[1], f"{rel}/{ADAPTER_FILES[1]}")
            put(run / ADAPTER_FILES[0], f"{rel}/{ADAPTER_FILES[0]}", rebase=f"../../r2scan/m{k}")
            pinned = json.loads((package / rel / ADAPTER_FILES[0]).read_text()).get("base_overlay_sha256")
            digest = overlay_digest(package / trunk / "r2scan" / f"m{k}")
            if pinned != digest:
                raise SystemExit(f"{rel} was fitted on the overlay {pinned}, r2scan/m{k} is {digest}")
            members.append({**B.put_start(m, package, trunk, k, files), "distill_inputs": m["distill_inputs"]})
        sources = [(Path(pt["calibrators"][level]) / name, f"calibrators/{level}/{name}")
                   for level in ("pbe", "r2scan") for name in B.CALIBRATOR_FILES]
        for source, rel in sources:
            if source.is_file():
                put(source, f"{trunk}/{rel}")
        if recipe["calibrate"]:
            put(Path(plan["calibrate"]["trunks"][trunk]["calibrators"]),
                f"{trunk}/calibrators/experimental/calibrators.json")
        B.put_model(Path(pt["risk_model"]), package, trunk, "risk", files)
        runs = {k: {kind: [task.get("run") or task["out"] for step in plan["chain"]
                           for task in [steps[f"{step}.{kind}.{trunk}"]["tasks"][str(k)]]] for kind in ADAPTER}
                for k in plan["members"]}
        pattern = {kind: [str(run_dir(Path(plan["roots"]["runs"]), trunk, 0, kind, step)).replace("/m0/", "/m{k}/")
                          for step in plan["chain"]] for kind in ADAPTER}
        record["trunks"][trunk] = {"members": members, "runs": pattern}
        inputs[trunk] = {"base": pt["base"],
                         "members": {str(k): {**pt["members"][k], "runs": runs[k]} for k in plan["members"]},
                         "calibrators": pt["calibrators"], "risk_model": pt["risk_model"]}
    manifest = {
        "version": B.version_of(plan["name"]), "created": now(),
        "source_models": {B.model_name(plan["name"], t): t for t in plan["trunks"]},
        "block_features_dtype": {t: parent["trunks"][t]["block_features_dtype"] for t in plan["trunks"]},
        "built_by": BUILT_BY, "name": plan["name"], "members": plan["members"], "smoke": plan["smoke"],
        "code": plan["code"], "recipe": plan["recipe"],
        "parent": {"name": parent["name"], "source": parent["source"]}, "inputs": inputs,
        "roots": plan["roots"], "chain": plan["chain"], "jobs": plan.get("jobs", []),
        RECORD_KEY: record, "files": files,
    }
    write_json(package / "manifest.json", manifest)
    print(f"package {package}: {len(files)} files, manifest {package / 'manifest.json'}")
    return 0


def package_entry(package: Path, trunk: str, manifest: dict):
    """The package's model as a tips.api.PretrainedEnsemble.  A package without every member (a smoke build) is read
    here, with the members and the calibrators it holds."""

    from tips import api

    root = package / trunk
    members = sorted(int(d.name[1:]) for d in (root / "experimental").glob("m*") if d.is_dir())
    if members == list(range(MEMBERS)):
        return api._packaged_model(package, trunk, manifest)
    cal = root / "calibrators"
    calibrators = cal / "experimental" / "calibrators.json"
    layer = api.ExperimentalLayer(adapters=tuple(root / "experimental" / f"m{k}" for k in members),
                                  overlays=tuple(root / "r2scan" / f"m{k}" for k in members),
                                  calibrators=calibrators if calibrators.is_file() else None)
    return api.PretrainedEnsemble(
        name=f"{manifest['name']}-{trunk}", members=tuple(root / "base" / f"m{b}" for b in range(BASES)),
        feature_spec=api.MODEL_FEATURES, calibrators=cal / "pbe" / "calibrators.json",
        risk_model=B.model_file(root, "risk"), overlays=tuple(root / "r2scan" / f"m{b}" for b in range(BASES)),
        overlay_calibrators=cal / "r2scan" / "calibrators.json", experimental=layer,
        block_features_dtype=(manifest.get("block_features_dtype") or {}).get(trunk, "float32"))


def check(plan: dict) -> int:
    """Load the package and its calibrators and predict three crystals at every level."""

    from tips.uncertainty import load_calibrators

    package = Path(plan["roots"]["package"])
    manifest = json.loads((package / "manifest.json").read_text())
    trunks, ok = {}, True
    for trunk in plan["trunks"]:
        entry = replace(package_entry(package, trunk, manifest), name=f"xfit-{plan['name']}-{trunk}")
        predictor, levels, skipped = B.check_model(entry, ("pbe", "r2scan", "experimental"))
        layer = entry.experimental
        full = len(layer.adapters) == MEMBERS
        trunks[trunk] = {
            "entry": {"members": [str(p) for p in entry.members], "overlays": [str(p) for p in entry.overlays],
                      "experimental": [str(p) for p in layer.adapters],
                      "via": "tips.api._packaged_model" if full else f"{BUILT_BY} package_entry"},
            "levels": {name: {"members": len(predictor.level_models(name)), **level} for name, level in levels.items()},
            "skipped_artifacts": skipped,
            "calibrators": sorted(load_calibrators(layer.calibrators)) if layer.calibrators else None}
        ok &= not skipped and all(level["finite"] for level in levels.values())
    return B.write_check(package, trunks, ok)


# Command line --------------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tips.fit.experimental", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="plan and submit a build (the default command)")
    b.add_argument("--parent", required=True,
                   help="the model the fit starts from (its base, r2SCAN level and starting adapters)")
    b.add_argument("--parent-record", default=None, metavar="RECORD.json",
                   help="the parent's experimental record, for a package without one (docs/training.md)")
    b.add_argument("--recipe", required=True, help="the recipe YAML (configs/experimental/)")
    launch.add_build_arguments(
        b, members="member indices, e.g. 0-9 or 0,1 (default 0-9, with --smoke 0,1)",
        smoke="members 0 and 1, the recipe's smoke overrides, the package under RUNS/NEW/package")
    j = sub.add_parser("job", help="one step of a plan (the build's jobs)")
    j.add_argument("plan")
    j.add_argument("step")
    j.add_argument("--member", default=None, help="the task of an array step outside Slurm")
    args = ap.parse_args(launch.with_command(argv, "build"))
    if args.command == "build":
        B.use(launch.make(args.launcher, args.profile, args.dry_run, args.after))
        return build(args)
    return job(args)


if __name__ == "__main__":
    raise SystemExit(main())
