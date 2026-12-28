"""Fit one member of the experimental level to the measured phase boundaries of a binary alloy.

    python -m tips.fit.alloy --alloy au-pt --trunk esen|painn --name NEW       plan and submit a fit
    python -m tips.fit.alloy --config FILE --trunk esen|painn --name NEW       the same for an alloy of your own

configs/alloys/<alloy>.yaml, or FILE, holds the alloy, its relaxed cells, the measured boundaries and the schedule
(docs/alloys.md).  The fit starts from the model tip-<trunk> of the installed package (TIPS_MODEL_DIR selects another).
The steps compute the starting loss of every member and fit the one with the lowest.  Free-energy tables and the phase
boundaries follow for the model before and after the fit, then a report.  Everything goes to RUNS/NEW/<alloy>/<trunk>,
RUNS being TIPS_RUNS_ROOT, the catalog's runs or ./runs (docs/training.md).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

from tips.fit import build as B
from tips.fit import catalog, launch
from tips.fit.build import MEMBERS, TRUNKS, now, sha256, write_json

RUNS_ROOT = B.RUNS_ROOT
CONFIGS = B.REPO / "configs" / "alloys"
CAL = "tips.alloys.calibration"  # the alloy calibration's modules
CONFIG_KEYS = {"description", "system", "fit", "diagrams", "measurements", "heldout", "boundaries", "loop"}
FIT_KEYS = {"cells", "T_K", "sigma", "size"}
BUILT_BY = "tips.fit.alloy"
# Step names in job names; the steps of the model before the fit get a "b".
SHORT = {"tables": "tab", "expansion": "ce", "solvus": "sol"}


# Config --------------------------------------------------------------------------------------------------------------


def load_config(path: str | Path) -> dict:
    """The config at ``path`` with its includes merged and checked."""

    from tips.alloys.calibration.common import System
    from tips.alloys.calibration.options import DEFAULT

    path, raw, sources = B.read_config(path, CONFIG_KEYS)
    try:
        system = System(**raw["system"])
    except (KeyError, TypeError, ValueError) as error:
        raise SystemExit(f"{path}: system: {error}") from None
    fit = raw.get("fit") or {}
    if set(fit) - FIT_KEYS or not fit.get("cells") or not fit.get("T_K"):
        raise SystemExit(f"{path}: fit needs cells and T_K (known keys: {sorted(FIT_KEYS)})")
    if bool(raw.get("diagrams")) == bool(raw.get("measurements")):
        raise SystemExit(f"{path}: one of diagrams and measurements")
    if system.phase is not None and raw.get("diagrams"):
        raise SystemExit(f"{path}: a dilute alloy (system.phase) needs measurements")
    loop = raw.get("loop") or {}
    if set(loop) - set(DEFAULT) or "recipe" in (loop.get("replay") or {}):
        raise SystemExit(f"{path}: loop has keys other than the options {sorted(DEFAULT)} (replay.recipe is the "
                         "package's)")
    return {**raw, "path": str(path), "sources": sources}


def temperatures(cfg: dict) -> list[float]:
    """The fitted and held-out temperatures."""

    return sorted({float(T) for T in (*cfg["fit"]["T_K"], *(cfg.get("heldout") or {}).get("T_K", []))})


def loop_config(cfg: dict, recipe: str, smoke: bool) -> dict:
    """The configuration of tips.alloys.calibration.loop: what is fitted and the loop options, with ``recipe`` (the
    member's own experimental-level run) for the replay."""

    loop = dict(cfg.get("loop") or {})
    loop["replay"] = {**(loop.get("replay") or {}), "recipe": recipe}
    if smoke:
        loop["rounds"] = 1
    return {**{k: cfg[k] for k in ("system", "fit", "diagrams", "measurements") if k in cfg}, **loop}


def check_data(cfg: dict) -> None:
    """The relaxed cells and the measured compositions of a config must exist."""

    from tips.alloys.calibration.common import System
    from tips.alloys.calibration.targets import measured

    try:
        missing = [f"{d}/{name}" for d in catalog.resolve_tree(cfg["fit"]["cells"])
                   for name in ("cells.npz", "features.pt") if not (Path(d) / name).is_file()]
        measured(cfg, System(**cfg["system"]), temperatures(cfg))
    except (LookupError, OSError, ValueError) as error:
        raise SystemExit(f"{cfg['path']}: {error}") from None
    if missing:
        raise SystemExit(f"{cfg['path']}: no {', '.join(missing)} (docs/alloys.md: how to make the cells)")


# Package -------------------------------------------------------------------------------------------------------------


def package_dir() -> Path:
    from tips.package import MODEL_DIR

    return Path(MODEL_DIR)


def package_record() -> dict:
    """The package the fit starts from: its directory, version and manifest checksum."""

    directory = package_dir()
    manifest = directory / "manifest.json"
    if not manifest.is_file():
        raise SystemExit(f"no model package at {directory} (manifest.json missing)")
    data = json.loads(manifest.read_text())
    return {"dir": str(directory), "version": str(data.get("version", "unknown")), "manifest_sha256": sha256(manifest)}


def adapter_recipe(trunk: str, record: str | Path | None = None) -> str:
    """The args.json pattern ({seed} = 42 + member, or {member}) of the runs that built the members' adapters, from an
    experimental record (tips.fit.experimental.read_record) or the package's own."""

    from tips.fit import experimental as fx

    if record is not None:
        extra = fx.read_record(record)
    else:
        manifest = catalog.recorded(package_dir() / "manifest.json")
        if fx.RECORD_KEY not in manifest:
            raise SystemExit(f"{package_dir()}: a package without an experimental record: give --parent-record")
        extra = manifest[fx.RECORD_KEY]
    run = extra["trunks"][trunk]["runs"]["all"][0]
    return run.replace("{q}", "{seed}").replace("{k}", "{member}") + "/args.json"


# Plan ----------------------------------------------------------------------------------------------------------------


def table_tasks(model: dict, cfg: dict, system) -> list[dict]:
    """The free-energy tables of a model: one per set of cells of a solid solution, at the default temperatures and
    those of the boundaries; one of a dilute alloy, at the fitted and held-out temperatures."""

    from tips.alloys.calibration.common import T_GRID

    cells = catalog.resolve_tree(cfg["fit"]["cells"])
    if system.phase is None:
        temps = sorted({*T_GRID, *boundaries(cfg)["binodal_T"], *boundaries(cfg)["tc_T"]})
        sets = [(f"{system.key}_r{k}", [d]) for k, d in enumerate(cells, 1)]
    else:
        temps, sets = temperatures(cfg), [(system.key, cells)]
    tasks = []
    for stem, dirs in sets:
        out = f"{model['dir']}/tables/{stem}_experimental.npz"
        tasks.append({"argv": [f"{CAL}.tipeval", "tables", "--model", model["file"], "--level", "experimental",
                               "--cells", *dirs, "--temps", *[f"{T:.10g}" for T in temps], "--out", out], "out": out})
    return tasks


def boundaries(cfg: dict) -> dict:
    """What is computed for a solid solution: the gap at ``binodal_T``, the critical temperature on the grid ``tc_T``
    (empty: not computed) and the Monte Carlo ``seeds``."""

    given = cfg.get("boundaries") or {}
    return {"binodal_T": [float(T) for T in given.get("binodal_T") or temperatures(cfg)],
            "tc_T": [float(T) for T in given.get("tc_T") or []], "seeds": [int(s) for s in given.get("seeds") or [11]]}


def baselines(command: str, model: dict, config: str) -> list[str]:
    return [f"{CAL}.baselines", command, "--system", config, "--level", "experimental", "--model-dir", model["dir"]]


def mc_tasks(model: dict, config: str, key: str, wanted: dict) -> list[dict]:
    """The miscibility gap and critical temperature with each Monte Carlo seed."""

    tasks = []
    for seed in wanted["seeds"]:
        for kind, temps in (("binodals", wanted["binodal_T"]), ("tc", wanted["tc_T"])):
            if temps:
                tag = f"_s{seed}"
                tasks.append({"argv": [*baselines(kind, model, config), "--temps", *[f"{T:.10g}" for T in temps],
                                       "--seed", str(seed), "--tag", tag, "--processes", "30"],
                              "out": f"{model['dir']}/results/mc/{kind}_{key}_experimental_mean{tag}.json"})
    return tasks


def make_plan(args, cfg: dict, code: Path, commit: str) -> dict:
    from tips.alloys.calibration.common import System

    system, trunk = System(**cfg["system"]), args.trunk
    alloy = args.alloy or system.name.lower()
    run = RUNS_ROOT / args.name / alloy / trunk
    recipe = adapter_recipe(trunk, args.parent_record)
    members = [args.member] if args.member is not None else ([0, 1] if args.smoke else list(range(MEMBERS)))
    roots = {"run": str(run), "logs": str(run / "logs"), "starts": str(run / "starts"), "fit": str(run / "fit"),
             "report": str(run / "report"), "loop": str(run / "loop.json"), "select": str(run / "select.json")}
    models = {which: {"name": f"{args.name}-{alloy}-{trunk}-{which}", "dir": str(run / which),
                      "file": str(run / which / "model.json")} for which in ("before", "fitted")}
    plan: dict[str, Any] = {
        "name": args.name, "alloy": alloy, "trunk": trunk, "model": f"tip-{trunk}", "created": now(),
        "built_by": BUILT_BY, "smoke": bool(args.smoke), "member": args.member, "members": members,
        "code": {"snapshot": str(code), "commit": commit}, "package": package_record(),
        "config": B.config_record(cfg["path"], cfg), "loop": loop_config(cfg, recipe, args.smoke),
        "boundaries": boundaries(cfg), "env": {"TIPS_MODEL_DIR": str(package_dir()), "OMP_NUM_THREADS": "2"},
        "roots": roots, "models": models, "steps": {}, "jobs": [], "submissions": [],
    }
    steps = plan["steps"]
    loop = roots["loop"]
    options = ["--config", loop, "--model", plan["model"]]
    if args.member is None:
        steps["starts"] = {"tasks": {str(k): {"argv": [f"{CAL}.loop", "start", "--member", str(k), *options,
                                                       "--out", f"{run}/starts/m{k}"],
                                              "out": f"{run}/starts/m{k}/start.json"} for k in members}}
    steps["select"] = {"starts": [f"{run}/starts/m{k}" for k in members] if args.member is None else [],
                       "out": roots["select"]}
    steps["fit"] = {"argv": [f"{CAL}.loop", "run", "--member", "{member}", *options, "--out", roots["fit"]],
                    "out": f"{roots['fit']}/adapter_final/experimental_adapter.safetensors"}
    for which, model in models.items():
        steps[f"tables.{which}"] = {"tasks": table_tasks(model, cfg, system)}
        if args.smoke:
            continue
        if system.phase is None:
            steps[f"expansion.{which}"] = {"argv": baselines("fit", model, loop),
                                           "out": f"{model['dir']}/results/ce/{system.key}_experimental.json"}
            steps[f"mc.{which}"] = {"tasks": mc_tasks(model, loop, system.key, plan["boundaries"])}
        else:
            steps[f"solvus.{which}"] = {"argv": [f"{CAL}.dilute", "score", "--system", loop, "--level", "experimental",
                                                 "--model-dir", model["dir"]],
                                        "out": f"{model['dir']}/results/dilute/{system.key}_experimental.json"}
    if not args.smoke:
        report = [f"{run}/report/report.md"] + ([f"{run}/report/fig_{system.key}.png"] if cfg.get("diagrams") else [])
        steps["report"] = {"argv": [f"{CAL}.report", str(run), "--markdown", report[0],
                                    *(["--figure", report[1]] if len(report) > 1 else [])], "outs": report}
    return plan


# Submit --------------------------------------------------------------------------------------------------------------


def fit_time(loop: dict) -> str:
    """The fit's time limit: 3 h for the default 96 boundary steps (rounds x obs_steps), in proportion for longer
    schedules, at most 12 h."""

    from tips.alloys.calibration.options import merged

    cfg = merged(loop)
    hours = min(12, math.ceil(3 * max(1.0, int(cfg["rounds"]) * int(cfg["obs_steps"]) / 96)))
    return f"{hours:02d}:00:00"


def step_outputs(plan: dict, step: str) -> list[dict]:
    s = plan["steps"][step]
    if step == "starts":
        return [{"glob": f"{plan['roots']['starts']}/m*/start.json", "count": len(s["tasks"])}]
    if step in ("select", "fit"):  # both also write a model.json
        return B.expect([s["out"], plan["models"]["before" if step == "select" else "fitted"]["file"]])
    if "tasks" in s:
        return B.expect(t["out"] for t in s["tasks"])
    return B.expect(s.get("outs") or [s["out"]])


def submit(plan: dict, dry: bool, resume: bool) -> B.Submitter:
    S = B.Submitter(plan, dry, resume)
    env = {**plan["env"], "TIPS_FIT_OMP": plan["env"]["OMP_NUM_THREADS"]}
    job = [*B.module(BUILT_BY), "job", f"{plan['roots']['run']}/plan.json"]
    steps = plan["steps"]
    ids: dict[str, str | None] = {}

    def sub(step: str, cpus: int, mem: str, time: str, after: list[str | None], *, gpu: bool = False,
            array: str | None = None) -> str | None:
        """Submit a step, ``array`` naming the tasks of an array job, unless a resume finds its outputs."""

        outputs = step_outputs(plan, step)
        if S.skip(step, outputs):
            return None
        kind, _, which = step.partition(".")
        name = f"afit-{'b' if which == 'before' else ''}{SHORT.get(kind, kind)}-{plan['alloy']}-{plan['trunk'][0]}"
        tasks = len(steps[step]["tasks"]) if array else 1
        ids[step] = S.submit(step, name=name, command=[*job, step], gpu=gpu, cpus=cpus, mem=mem, time=time,
                             array=[array] if array else None, throttle=tasks if array else None,
                             after={"afterok": after}, env=env, outputs=outputs, tasks=tasks,
                             log=f"{plan['roots']['logs']}/{name}-{'%A_%a' if array else '%j'}.out")
        return ids[step]

    def every(step: str) -> str:
        return f"0-{len(steps[step]['tasks']) - 1}"

    if "starts" in steps:  # the task of a start is its member
        sub("starts", 16, "128G", "01:00:00", [], gpu=True, array=",".join(sorted(steps["starts"]["tasks"], key=int)))
    select = sub("select", 4, "32G", "00:30:00", [ids.get("starts")])
    fit = sub("fit", 16, "128G", fit_time(plan["loop"]), [select], gpu=True)
    for which, after in (("before", select), ("fitted", fit)):
        tables, expansion, mc, solvus = (f"{kind}.{which}" for kind in ("tables", "expansion", "mc", "solvus"))
        done = sub(tables, 16, "128G", "01:00:00", [after], gpu=True, array=every(tables))
        if expansion in steps:
            done = sub(expansion, 8, "32G", "01:00:00", [done])
            sub(mc, 32, "64G", "04:00:00", [done], array=every(mc))
        if solvus in steps:
            sub(solvus, 4, "16G", "00:30:00", [done])
    if "report" in steps:
        sub("report", 4, "16G", "00:30:00", [ids.get(s) for s in steps if s.startswith(("mc.", "solvus."))] + [fit])
    S.report_skipped()
    return S


def build(args) -> int:
    B.check_name(args.name)
    if not (args.alloy or args.config):
        raise SystemExit("--alloy or --config")
    if args.member is not None and not 0 <= args.member < MEMBERS:
        raise SystemExit(f"--member: 0..{MEMBERS - 1}")
    path = Path(args.config or CONFIGS / f"{args.alloy}.yaml")
    if not path.is_file():
        raise SystemExit(f"no config {path} (known: {', '.join(sorted(p.stem for p in CONFIGS.glob('*.yaml')))})")
    cfg = load_config(path)
    run = RUNS_ROOT / args.name / (args.alloy or "-".join(cfg["system"]["elements"]).lower()) / args.trunk
    plan_path = run / "plan.json"
    code, commit = B.snapshot(args.code, args.dry_run, "afit")
    plan = B.existing_plan(plan_path, args.resume, "fit")
    if plan:
        if path.resolve() != Path(plan["config"]["path"]):
            raise SystemExit(f"{path}: the plan's config is {plan['config']['path']}")
        B.check_unchanged(plan["config"])
        if package_record()["manifest_sha256"] != plan["package"]["manifest_sha256"]:
            raise SystemExit(f"--resume: the package {package_dir()} is not the plan's ({plan['package']['dir']})")
        plan["code"] = {"snapshot": str(code), "commit": commit}
    else:
        if run.exists() and any(run.iterdir()):
            raise SystemExit(f"{run} exists already: pick another --name")
        if not args.dry_run:
            check_data(cfg)
        plan = make_plan(args, cfg, code, commit)
    member = f"member {plan['member']}" if plan["member"] is not None else f"members {plan['members']}"
    print(f"alloy fit {plan['name']}: {plan['alloy']} on tip-{plan['trunk']} of {plan['package']['dir']} (version "
          f"{plan['package']['version']}), config {plan['config']['path']}, {member}, "
          f"{B.code_note(code, commit, args.dry_run, 'smoke' if plan['smoke'] else '')}")
    steps = plan["steps"]
    later = 1 + sum(len(s["tasks"]) for k, s in steps.items() if k.startswith("tables."))  # the fit and the tables
    B.check_gpu_cap(max(len(steps.get("starts", {}).get("tasks", {})), later), args.dry_run, "fit")
    if not args.dry_run:
        Path(plan["roots"]["logs"]).mkdir(parents=True, exist_ok=True)
        write_json(Path(plan["roots"]["loop"]), plan["loop"])
        write_json(plan_path, plan)  # before any job starts: the jobs read their step from it
    S = submit(plan, args.dry_run, args.resume)
    print(f"jobs: {len(S.jobs)}, GPU tasks: {S.gpus}")
    if args.dry_run:
        return 0
    return B.finish(plan, S, run)


# Jobs ----------------------------------------------------------------------------------------------------------------


def run_module(argv: list[str], *outputs: str) -> int:
    """Run a calibration module.  Returns its exit status, or 1 when an output is missing, as after a task that found
    the lock of a failed run."""

    command = [sys.executable, "-B", "-m", *argv]
    print("[afit] " + shlex.join(command), flush=True)
    status = subprocess.run(command, check=False).returncode
    missing = [o for o in outputs if not is_done(o)]
    if status == 0 and missing:
        print(f"[afit] exited 0 without {', '.join(missing)}", flush=True)
        return 1
    return status


def is_done(path: str) -> bool:
    return Path(path).is_file() and Path(path).stat().st_size > 0


def chosen(plan: dict) -> int:
    path = Path(plan["roots"]["select"])
    if not path.is_file():
        raise SystemExit(f"{path}: the member choice has not run")
    return int(json.loads(path.read_text())["member"])


def write_model(plan: dict, which: str, member: int) -> None:
    """Write the model.json of a model (members.model_spec): the member of the package with its own adapter or, after
    the fit, the fitted one, and the mixing reset."""

    from tips.alloys.calibration.members import member_model, model_spec
    from tips.alloys.calibration.mixreset import plan as mixing_plan

    m, fit = plan["models"][which], Path(plan["roots"]["fit"])
    if which == "fitted":
        spec = member_model(m["name"], plan["model"], member, fit / "adapter_final")
        reset = json.loads((fit / "mixing_reset.json").read_text())
    else:
        spec = member_model(m["name"], plan["model"], member)
        loop = catalog.recorded(plan["roots"]["loop"])
        reset = mixing_plan(loop, member, model_spec(plan["model"])["experimental"][member])
    write_json(Path(m["file"]), {**spec, "mixing_reset": reset})
    print(json.dumps({"model": m["name"], "file": m["file"], "member": member,
                      "mixing_reset": {s: r["decision"] for s, r in reset["systems"].items()}}))


def job(args) -> int:
    plan = json.loads(Path(args.plan).read_text())
    os.environ.update(plan["env"])
    step = args.step
    if step not in plan["steps"]:
        raise SystemExit(f"unknown step {step} (plan steps: {', '.join(plan['steps'])})")
    s = plan["steps"][step]
    if step == "select":
        return run_select(plan)
    if step == "fit":
        member = chosen(plan)
        status = run_module([str(member) if a == "{member}" else a for a in s["argv"]], s["out"])
        if status == 0:
            write_model(plan, "fitted", member)
        return status
    if "tasks" in s:
        task = os.environ.get("SLURM_ARRAY_TASK_ID") or args.task
        if task is None:
            raise SystemExit(f"{step}: an array step (SLURM_ARRAY_TASK_ID or --task)")
        s = s["tasks"][str(int(task)) if step == "starts" else int(task)]
        if is_done(s["out"]):
            print(f"{s['out']}: done already")
            return 0
    return run_module(s["argv"], *(s.get("outs") or [s["out"]]))


def run_select(plan: dict) -> int:
    """Choose the member, the given one or the one with the lowest starting loss, and write the model before the fit."""

    out = Path(plan["roots"]["select"])
    if not out.is_file():
        if plan["member"] is not None:
            record = {"member": int(plan["member"]), "given": True, "ranking": []}
        else:
            from tips.alloys.calibration.records import select

            rows = select(plan["steps"]["select"]["starts"])
            record = {"member": int(rows[0]["member"]), "given": False,
                      "ranking": [{k: r[k] for k in ("member", "loss", "dir")} for r in rows]}
        write_json(out, record)
        print(json.dumps({k: v for k, v in record.items() if k != "ranking"}))
    write_model(plan, "before", chosen(plan))
    return 0


# Command line --------------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tips.fit.alloy", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("fit", help="plan and submit a fit (the default command)")
    b.add_argument("--alloy", default=None, help="a config of configs/alloys: au-pt, ag-cu, al-sc or your own")
    b.add_argument("--config", default=None, help="a config file elsewhere (instead of configs/alloys/<alloy>.yaml)")
    b.add_argument("--trunk", required=True, choices=TRUNKS)
    b.add_argument("--name", required=True, help="the fit's name (RUNS/NAME/<alloy>/<trunk>)")
    b.add_argument("--member", type=int, default=None, help="fit this member (default: the lowest starting loss)")
    b.add_argument("--smoke", action="store_true", help="one round and the free-energy tables only")
    b.add_argument("--parent-record", default=None, metavar="RECORD.json",
                   help="the package's experimental record, for a package without one (docs/training.md)")
    launch.add_run_arguments(b)
    launch.add_arguments(b)
    j = sub.add_parser("job", help="one step of a plan (the fit's jobs)")
    j.add_argument("plan")
    j.add_argument("step")
    j.add_argument("--task", default=None, help="the array task outside Slurm")
    args = ap.parse_args(launch.with_command(argv, "fit"))
    if args.command == "fit":
        B.use(launch.make(args.launcher, args.profile, args.dry_run, args.after))
        return build(args)
    return job(args)


if __name__ == "__main__":
    raise SystemExit(main())
