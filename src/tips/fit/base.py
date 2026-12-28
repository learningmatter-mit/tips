"""Fit the base (level pbe) of both trunks from one config and package it with its interval calibrators.

    python -m tips.fit.base --config configs/base/CONFIG.yaml --name NEW        plan and submit a build
    python -m tips.fit.base render --config CONFIG --trunk esen --member 0      print a member's experiment config

Each member is trained, evaluated on the test and validation splits and benchmarked, each trunk's calibrators are
fitted on its members' validation predictions, then the package is assembled at MODELS/NEW and loaded once as a check.
RUNS/NEW holds the runs, the plan with every command, and the logs (docs/training.md, tips.fit.build).
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from tips.fit import build as B
from tips.fit import catalog, launch

RUNS_ROOT = B.RUNS_ROOT
MODELS_ROOT = B.MODELS_ROOT
TRUNKS = B.TRUNKS
BASES = B.BASES
BUILT_BY = "tips.fit.base"
CONFIG_KEYS = {"name", "description", "seeds", "experiment", "trunks", "evaluation", "calibration", "package", "smoke"}
DRIVER_KEYS = {"seed", "run_root"}  # set per build and member, never by the config
JOBS = "src/tips/fit/jobs"
# A member's evaluations in order: what each writes in the run folder, its environment and its job script.
EVALUATIONS = (
    ("evaluation/test/metrics.json", {"TIPS_EVAL_OUTPUT_DIR": "{run}/evaluation/test", "TIPS_EVAL_SPLIT": "test"},
     f"{JOBS}/evaluate.sh"),
    ("evaluation/md_test.parquet", {"TIPS_MD_OUTPUT": "{run}/evaluation/md_test.parquet", "TIPS_MD_SPLIT": "test"},
     f"{JOBS}/evaluate_md.sh"),
    ("benchmark/report.md", {"TIPS_BENCHMARK_OUTPUT": "{run}/benchmark"}, f"{JOBS}/benchmark.sh"),
    ("evaluation/validation/metrics.json",
     {"TIPS_EVAL_OUTPUT_DIR": "{run}/evaluation/validation", "TIPS_EVAL_SPLIT": "validation"}, f"{JOBS}/evaluate.sh"),
    ("evaluation/md_validation.parquet",
     {"TIPS_MD_OUTPUT": "{run}/evaluation/md_validation.parquet", "TIPS_MD_SPLIT": "validation"},
     f"{JOBS}/evaluate_md.sh"),
)
# What tips.fit.train.uq reads of each member.
UQ_INPUTS = ("evaluation/validation/predictions.parquet", "evaluation/md_validation.parquet",
             "evaluation/md_validation_states.parquet", "evaluation/test/predictions.parquet",
             "evaluation/md_test.parquet", "evaluation/md_test_states.parquet")


# Config --------------------------------------------------------------------------------------------------------------


def load_config(path: str | Path) -> dict:
    """The config with its includes merged, checked, and its dataset names resolved."""

    path, raw, sources = B.read_config(path, CONFIG_KEYS)
    config = catalog.resolve_tree(raw)
    for key in ("seeds", "experiment", "trunks", "evaluation"):
        if key not in config:
            raise SystemExit(f"{path}: no {key}")
    if len(config["seeds"]) != BASES:
        raise SystemExit(f"{path}: seeds holds {BASES} seeds, one per base member")
    owned = sorted(DRIVER_KEYS & set(config["experiment"]))
    if owned:
        raise SystemExit(f"{path}: experiment sets {owned}, which the driver sets per member and build")
    for trunk, spec in config["trunks"].items():
        if trunk not in TRUNKS or set(spec) - {"experiment", "resources"}:
            raise SystemExit(f"{path}: trunks.{trunk}: a trunk of {TRUNKS} with experiment and resources")
        if DRIVER_KEYS & set(spec.get("experiment") or {}):
            raise SystemExit(f"{path}: trunks.{trunk}.experiment sets {sorted(DRIVER_KEYS)}")
    evaluation = config["evaluation"]
    if set(evaluation) - {"experiment", "resources", "benchmark_max_atom_queries"}:
        raise SystemExit(f"{path}: evaluation holds experiment, resources and benchmark_max_atom_queries")
    config.setdefault("name", path.stem)
    config.setdefault("calibration", {})
    config.setdefault("package", {})
    config.setdefault("smoke", {})
    config["sources"] = sources
    return config


def fill(value: Any, seed: int) -> Any:
    """{seed} -> the member's seed in every string of a config value."""

    if isinstance(value, str):
        return value.replace("{seed}", str(seed))
    if isinstance(value, dict):
        return {k: fill(v, seed) for k, v in value.items()}
    if isinstance(value, list):
        return [fill(v, seed) for v in value]
    return value


def member_config(config: dict, trunk: str, b: int, run_root: str | Path, smoke: bool = False,
                  evaluation: bool = False) -> dict:
    """The experiment config of member b of a trunk (training, or with ``evaluation`` its evaluation config)."""

    if trunk not in config["trunks"]:
        raise SystemExit(f"no trunk {trunk} in the config")
    seed = int(config["seeds"][b])
    mapping = B.merge(config["experiment"], (config["trunks"][trunk].get("experiment") or {}))
    if smoke:
        mapping = B.merge(mapping, (config["smoke"] or {}).get("experiment") or {})
    if evaluation:
        mapping = B.merge(mapping, config["evaluation"].get("experiment") or {})
    return {"run_root": str(run_root), **fill(mapping, seed), "seed": seed}


def write_config(path: Path, mapping: dict, comment: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump(mapping, sort_keys=False, default_flow_style=False, width=1_000_000)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(f"# {comment}\n" + body)
    os.replace(tmp, path)


def resources(config: dict, trunk: str, step: str) -> dict:
    """The GPUs, CPUs, memory and time limit of a step (train, evaluate or calibrate)."""

    if step == "train":
        given = config["trunks"][trunk].get("resources") or {}
        return {"gpus": 1, "cpus": 32, "mem": "96G", "time": "23:50:00", **given}
    if step == "evaluate":
        given = config["evaluation"].get("resources") or {}
        return {"gpus": 1, "cpus": 16, "mem": "96G", "time": "06:00:00", **given}
    return {"cpus": 16, "mem": "160G", "time": "04:00:00", **((config["calibration"] or {}).get("resources") or {})}


# Plan ----------------------------------------------------------------------------------------------------------------


def parse_members(text: str | None, smoke: bool) -> list[int]:
    if not text:
        return [0, 1] if smoke else list(range(BASES))
    members = B.parse_indices(text, BASES)
    if len(members) < 2:
        raise SystemExit("--members: at least two (the package's check loads them as an ensemble)")
    return members


def run_dir(root: Path, trunk: str, b: int) -> Path:
    return root / "base" / trunk / f"m{b}"


def make_plan(args, config: dict, code: Path, commit: str) -> dict:
    root = RUNS_ROOT / args.name
    package = root / "package" if args.smoke else MODELS_ROOT / args.name
    plan: dict[str, Any] = {
        "name": args.name, "display": B.display(args.name), "created": B.now(), "built_by": BUILT_BY,
        "smoke": bool(args.smoke), "trunks": args.trunks, "members": args.members,
        "code": {"snapshot": str(code), "commit": commit},
        "config": B.config_record(args.config, config),
        "roots": {"runs": str(root), "package": str(package), "logs": str(root / "logs"),
                  "configs": str(root / "configs")},
        "calibrate": len(args.members) >= 2,
        "members_runs": {}, "jobs": [], "submissions": [],
    }
    add_members(plan, config, args.members)
    return plan


def add_members(plan: dict, config: dict, members: list[int]) -> None:
    """Add members' runs and configs to the plan; those it already holds stay as they are."""

    root = Path(plan["roots"]["runs"])
    for trunk in plan["trunks"]:
        runs = plan["members_runs"].setdefault(trunk, {})
        for b in members:
            if str(b) in runs:
                continue
            run = run_dir(root, trunk, b)
            runs[str(b)] = {
                "run": str(run), "seed": int(config["seeds"][b]),
                "config": str(root / "configs" / f"{trunk}-m{b}.yaml"),
                "evaluation_config": str(root / "configs" / f"{trunk}-m{b}-eval.yaml"),
                "train": member_config(config, trunk, b, root / "base", plan["smoke"]),
                "evaluation": member_config(config, trunk, b, root / "base", plan["smoke"], evaluation=True)}
        plan["members_runs"][trunk] = {k: runs[k] for k in sorted(runs, key=int)}
    plan["members"] = sorted(set(plan["members"]) | set(members))
    plan["calibrate"] = len(plan["members"]) >= 2


def step_key(plan: dict, label: str) -> str:
    """What a step depends on in the plan: a training or evaluation on its member, the rest on the member set."""

    if label.startswith(("train.", "evaluate.")):
        return label
    return ",".join(map(str, plan["members"])) + "|" + ",".join(plan["trunks"])


def validate(plan: dict) -> None:
    """Parse every member config."""

    from tips.training import ExperimentConfig

    for runs in plan["members_runs"].values():
        for member in runs.values():
            ExperimentConfig.from_mapping(member["train"])
            ExperimentConfig.from_mapping(member["evaluation"])


def write_member_configs(plan: dict) -> None:
    for trunk, runs in plan["members_runs"].items():
        for b, member in runs.items():
            for kind, key, mapping in (("training", "config", "train"),
                                       ("evaluation", "evaluation_config", "evaluation")):
                write_config(Path(member[key]), member[mapping],
                             f"{plan['name']} base member {trunk} m{b} (seed {member['seed']}): {kind} config written "
                             f"by {BUILT_BY} from {plan['config']['path']}")


# Submit --------------------------------------------------------------------------------------------------------------


def submit(plan: dict, dry: bool, resume: bool, previous: dict | None = None) -> B.Submitter:
    S = B.Submitter(plan, dry, resume, previous=previous, step_key=step_key)
    config = plan["config"]["resolved"]
    runs = Path(plan["roots"]["runs"])
    job = [*B.module(BUILT_BY), "job", str(runs / "plan.json")]

    def gpu_job(label: str, res: dict, outputs: list[dict], **options: Any) -> str:
        gpus = res["gpus"]
        return S.reuse(label, outputs, True, gpus) or S.submit(
            label, name="bfit-" + label.replace(".", "-"), gpu=True, gpus=gpus, tasks=gpus, cpus=res["cpus"],
            mem=res["mem"], time=res["time"], outputs=outputs, **options)

    calibrations = []
    for trunk in plan["trunks"]:
        evaluations = []
        for b, member in plan["members_runs"][trunk].items():
            run, train = member["run"], None
            outputs = B.expect([f"{run}/model.safetensors", f"{run}/config.json"])
            if not S.skip(f"bfit-train-{trunk}-m{b}", outputs):
                res = resources(config, trunk, "train")
                train = gpu_job(f"train.{trunk}.m{b}", res, outputs, command=[], wrapper=f"{JOBS}/train.sh",
                                extra=["--nodes=1", "--ntasks-per-node=1", "--requeue"],
                                env={"TIPS_CONFIG": member["config"], "TIPS_RUN_DIR": run,
                                     "TIPS_FIT_GPUS": res["gpus"]})
            outputs = B.expect(f"{run}/{rel}" for rel, _, _ in EVALUATIONS)
            if not S.skip(f"bfit-evaluate-{trunk}-m{b}", outputs):
                res = resources(config, trunk, "evaluate")
                evaluations.append(gpu_job(
                    f"evaluate.{trunk}.m{b}", res, outputs, after={"afterok": [train]},
                    command=[*job, "evaluate", "--trunk", trunk, "--member", b], env={"TIPS_FIT_GPUS": res["gpus"]}))
        if not plan["calibrate"]:
            continue
        label = f"calibrate.{trunk}"
        outputs = B.expect([runs / "base" / trunk / "calibrators" / "calibrators.json"])
        same_members = S.previous.get(label, {}).get("key") == step_key(plan, label)
        if same_members and S.skip(f"bfit-calibrate-{trunk}", outputs):
            continue
        res = resources(config, trunk, "calibrate")
        calibrations.append(S.reuse(label, outputs) or S.submit(
            label, name=f"bfit-calibrate-{trunk}", command=[*job, "calibrate", "--trunk", trunk], cpus=res["cpus"],
            mem=res["mem"], time=res["time"], after={"afterok": evaluations}, outputs=outputs))
    members = [j["id"] for j in S.jobs if j["label"].startswith(("train.", "evaluate."))]
    B.submit_package(S, "bfit", job, {"afterok": members + calibrations})
    S.report_skipped()
    return S


def build(args) -> int:
    B.check_name(args.name)
    args.trunks = B.parse_trunks(args.trunks)
    members_text, args.members = args.members, parse_members(args.members, args.smoke)
    root = RUNS_ROOT / args.name
    plan_path = root / "plan.json"
    code, commit = B.snapshot(args.code, args.dry_run, "bfit")
    plan, previous = B.existing_plan(plan_path, args.resume), {}
    if plan:
        if plan.get("built_by") != BUILT_BY or Path(args.config).resolve() != Path(plan["config"]["path"]):
            raise SystemExit(f"--resume: {plan_path} was planned by {plan.get('built_by')} with "
                             f"{plan.get('config', {}).get('path')}")
        B.check_unchanged(plan["config"])
        previous = B.previous_jobs(plan, step_key)
        members = parse_members(members_text, plan["smoke"]) if members_text or plan["smoke"] else plan["members"]
        union = sorted(set(members) | set(plan["members"]))
        if union != plan["members"]:
            print(f"resume: members {plan['members']} -> {union}")
            add_members(plan, plan["config"]["resolved"], members)
            validate(plan)
        plan["code"] = {"snapshot": str(code), "commit": commit}
    else:
        B.check_unused(root / "package" if args.smoke else MODELS_ROOT / args.name, root)
        config = load_config(args.config)
        missing = sorted(set(args.trunks) - set(config["trunks"]))
        if missing:
            raise SystemExit(f"{args.config}: no trunk {missing}")
        plan = make_plan(args, config, code, commit)
        validate(plan)
    print(f"base build {plan['name']}: config {plan['config']['path']}, trunks {','.join(plan['trunks'])}, members "
          f"{plan['members']}, {B.code_note(code, commit, args.dry_run, 'smoke' if plan['smoke'] else '')}")
    config = plan["config"]["resolved"]
    peak = sum(resources(config, t, "train")["gpus"] for t in plan["trunks"]) * len(plan["members"]) + 1
    B.check_gpu_cap(peak, args.dry_run)
    if not args.dry_run:
        for key in ("logs", "configs"):
            Path(plan["roots"][key]).mkdir(parents=True, exist_ok=True)
        write_member_configs(plan)
        for runs in plan["members_runs"].values():
            for member in runs.values():
                Path(member["run"]).mkdir(parents=True, exist_ok=True)
        B.write_json(plan_path, plan)
    S = submit(plan, args.dry_run, args.resume, previous)
    print(f"GPUs in this build: {S.gpus}; jobs: {len(S.jobs)}")
    if args.dry_run:
        return 0
    return B.finish(plan, S, root)


# Jobs ----------------------------------------------------------------------------------------------------------------


def job(args) -> int:
    plan = json.loads(Path(args.plan).read_text())
    if args.step == "evaluate":
        return run_evaluate(plan, args.trunk, args.member)
    if args.step == "calibrate":
        return run_calibrate(plan, args.trunk)
    return run_package(plan) if args.step == "package" else run_check(plan)


def run_evaluate(plan: dict, trunk: str, b: str) -> int:
    """The member's evaluations from RUN/last, each skipped when its output exists."""

    code = Path(plan["code"]["snapshot"])
    member = plan["members_runs"][trunk][str(b)]
    run = member["run"]
    if not (Path(run) / "model.safetensors").is_file():
        raise SystemExit(f"no exported model in {run} (training not finished)")
    config = plan["config"]["resolved"]
    base_env = {**os.environ, "TIPS_FIT_CODE": str(code), "TIPS_CONFIG": member["evaluation_config"],
                "TIPS_CHECKPOINT": f"{run}/last",
                "TIPS_BENCHMARK_MAX_ATOM_QUERIES": str(config["evaluation"].get("benchmark_max_atom_queries", 600000))}
    for rel, env, script in EVALUATIONS:
        if (Path(run) / rel).is_file():
            print(f"[bfit] {run}/{rel} exists", flush=True)
            continue
        extra = {k: v.format(run=run) for k, v in env.items()}
        print(f"[bfit] {' '.join(f'{k}={v}' for k, v in extra.items())} bash {code / script}", flush=True)
        status = subprocess.run(["bash", str(code / script)], env={**base_env, **extra}, cwd=code,
                                check=False).returncode
        if status:
            return status
    return 0


def run_calibrate(plan: dict, trunk: str) -> int:
    """The interval calibrators of level pbe (tips.fit.train.uq) of a trunk."""

    runs = [m["run"] for m in plan["members_runs"][trunk].values()]
    missing = [f"{run}/{rel}" for run in runs for rel in UQ_INPUTS if not (Path(run) / rel).is_file()]
    if missing:
        raise SystemExit(f"missing evaluation outputs, e.g. {missing[:3]}")
    out = Path(plan["roots"]["runs"]) / "base" / trunk / "calibrators"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-B", "-m", "tips.fit.train.uq", "--runs", *runs, "--output", str(out)]
    print("[bfit] " + shlex.join(cmd), flush=True)
    with (out / "uq.log").open("w") as err, (out / "uq.stdout").open("w") as std:
        status = subprocess.run(cmd, stdout=std, stderr=err, check=False).returncode
    print((out / "uq.log").read_text()[-2000:])
    return status


def run_package(plan: dict) -> int:
    """Copy the members, calibrators and classifiers into the package and write its manifest: every file's source and
    sha256, the config, the code and the member runs, which the r2SCAN fit reads."""

    package = Path(plan["roots"]["package"])
    config = plan["config"]["resolved"]
    files: dict[str, dict] = {}
    runs: dict[str, dict] = {}
    for trunk in plan["trunks"]:
        runs[trunk] = {}
        for b, member in plan["members_runs"][trunk].items():
            for name in B.BASE_FILES:
                B.put_file(Path(member["run"]) / name, package, f"{trunk}/base/m{b}/{name}", files)
            runs[trunk][b] = {key: member[key] for key in ("run", "seed", "config", "evaluation_config")}
        if plan["calibrate"]:
            calibrators = Path(plan["roots"]["runs"]) / "base" / trunk / "calibrators"
            for name in B.CALIBRATOR_FILES:
                B.put_file(calibrators / name, package, f"{trunk}/calibrators/pbe/{name}", files)
        if config["package"].get("risk_model"):
            B.put_model(Path(config["package"]["risk_model"]), package, trunk, "risk", files)
    melting = config["package"].get("melting_model")
    if melting:
        B.put_model(Path(melting), package, "", "melting", files)
        record = Path(melting).with_suffix(".json")
        if record.is_file():
            B.put_file(record, package, "melting_model.json", files)
    dtype = config["package"].get("block_features_dtype", "float32")
    manifest = {
        "version": B.version_of(plan["name"]), "created": B.now(), "built_by": BUILT_BY, "name": plan["name"],
        "levels": ["pbe"], "source_models": {B.model_name(plan["name"], t): t for t in plan["trunks"]},
        "block_features_dtype": dict.fromkeys(plan["trunks"], dtype),
        "members": plan["members"], "smoke": plan["smoke"], "code": plan["code"], "config": plan["config"],
        "runs": runs, "jobs": plan.get("jobs", []), "files": files,
    }
    B.write_json(package / "manifest.json", manifest)
    print(f"package {package}: {len(files)} files, manifest {package / 'manifest.json'}")
    return 0


def run_check(plan: dict) -> int:
    """Load the package and predict three crystals at level pbe."""

    from tips import api

    package = Path(plan["roots"]["package"])
    manifest = json.loads((package / "manifest.json").read_text())
    trunks, ok = {}, True
    for trunk in plan["trunks"]:
        root = package / trunk
        calibrators = root / "calibrators" / "pbe" / "calibrators.json"
        risk = B.model_file(root, "risk")
        entry = api.PretrainedEnsemble(
            name=f"bfit-{plan['name']}-{trunk}", members=tuple(root / "base" / f"m{b}" for b in plan["members"]),
            feature_spec=api.MODEL_FEATURES, calibrators=calibrators if calibrators.is_file() else None,
            risk_model=risk if risk.is_file() else None,
            block_features_dtype=manifest["block_features_dtype"][trunk])
        _, levels, skipped = B.check_model(entry, ("pbe",))
        trunks[trunk] = {"members": len(entry.members), **levels["pbe"], "calibrators": calibrators.is_file(),
                         "skipped_artifacts": skipped}
        ok &= levels["pbe"]["finite"] and not skipped
    return B.write_check(package, trunks, ok)


def render(args) -> int:
    config = load_config(args.config)
    mapping = member_config(config, args.trunk, args.member, args.run_root, args.smoke, evaluation=args.evaluation)
    print(yaml.safe_dump(mapping, sort_keys=False, default_flow_style=False, width=1_000_000), end="")
    return 0


# Command line --------------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tips.fit.base", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="plan and submit a build (the default command)")
    b.add_argument("--config", required=True, help="the base config YAML (configs/base/)")
    launch.add_build_arguments(
        b, members="at least two base member indices, e.g. 0-4 or 0,1 (default 0-4, with --smoke 0,1); with --resume "
        "members to add", smoke="members 0 and 1, the config's smoke overrides, the package under RUNS/NEW/package")
    r = sub.add_parser("render", help="print a member's experiment config")
    r.add_argument("--config", required=True)
    r.add_argument("--trunk", required=True, choices=TRUNKS)
    r.add_argument("--member", type=int, required=True)
    r.add_argument("--evaluation", action="store_true")
    r.add_argument("--smoke", action="store_true")
    r.add_argument("--run-root", default=str(RUNS_ROOT / "NAME" / "base"))
    j = sub.add_parser("job", help="one step of a plan (the build's jobs)")
    j.add_argument("plan")
    j.add_argument("step", choices=("evaluate", "calibrate", "package", "check"))
    j.add_argument("--trunk", default=None)
    j.add_argument("--member", default=None)
    args = ap.parse_args(launch.with_command(argv, "build"))
    if args.command == "build":
        B.use(launch.make(args.launcher, args.profile, args.dry_run, args.after))
        return build(args)
    if args.command == "render":
        return render(args)
    return job(args)


if __name__ == "__main__":
    raise SystemExit(main())
