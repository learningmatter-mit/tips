"""The fit commands without data: dataset names, launchers, member configurations, plans and dry runs."""

from __future__ import annotations

import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
BASE_CONFIG = REPO / "configs" / "base" / "tip-0p1.yaml"


@pytest.fixture()
def catalog_env(tmp_path, monkeypatch):
    """A folder with a catalog that names every dataset of the base config."""

    names = set(re.findall(r"data:([\w.-]+/[\w.-]+)", BASE_CONFIG.read_text()))
    entries = {name: str(tmp_path / "data" / name.replace("/", "_")) for name in sorted(names)}
    entries["tip-0p1/training-queries"] = str(tmp_path / "data" / "queries-s{seed}")
    (tmp_path / "catalog.yaml").write_text(yaml.safe_dump(entries))
    monkeypatch.setenv("TIPS_CATALOG", str(tmp_path / "catalog.yaml"))
    monkeypatch.delenv("TIPS_DATA_ROOT", raising=False)
    return tmp_path


def dry_run(root: Path, fit: str, *options, **env) -> list[str]:
    """The sbatch commands that a fit prints with --dry-run, which must not write its build."""

    env = {**os.environ, "PYTHONPATH": str(REPO / "src"), "TIPS_RUNS_ROOT": str(root / "runs"),
           "TIPS_MODELS_ROOT": str(root / "models"), "TIPS_SNAPSHOTS_ROOT": str(root / "code"), **env}
    argv = [sys.executable, "-m", f"tips.fit.{fit}", *map(str, options), "--dry-run", "--code", str(snapshot(root))]
    r = subprocess.run(argv, check=False, capture_output=True, text=True, env=env, cwd=root)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert not (root / "runs").exists()
    return [line.strip() for line in r.stdout.splitlines() if line.strip().startswith("sbatch")]


def snapshot(root: Path) -> Path:
    """A minimal code snapshot for the dry runs."""

    code = root / "snapshot"
    (code / "src/tips/fit").mkdir(parents=True, exist_ok=True)
    (code / "src/tips/fit/build.py").write_text("")
    (code / "COMMIT").write_text("test\n")
    return code


def test_catalog_names(catalog_env, monkeypatch):
    from tips.fit import catalog

    root = catalog_env / "data"
    assert catalog.resolve("tip-0p1/md-tables") == root / "tip-0p1_md-tables"
    assert catalog.resolve_value("data:tip-0p1/md-tables/md_pairs.parquet") == str(root / "tip-0p1_md-tables"
                                                                                     / "md_pairs.parquet")
    assert catalog.resolve_value("/an/absolute/path") == "/an/absolute/path"
    assert catalog.path("tip-0p1/training-queries", seed=44) == root / "queries-s44"
    assert catalog.fill("a/{fold}/{seed}", seed=1) == "a/{fold}/1"
    assert catalog.optional("not/listed") is None
    assert str(catalog.at("not/listed")) == "data:not/listed"
    monkeypatch.setenv("TIPS_DATA_ROOT", str(catalog_env / "pack"))
    assert catalog.resolve("not/listed") == catalog_env / "pack" / "not" / "listed"


def test_recipe_helpers():
    from tips.fit import build as B

    tokens = B.option_tokens({"steps": 20, "flag": True, "off": False, "none": None, "terms": ["a", "b"],
                              "features": ["x.pt", "y.pt"], "weights": {"v": 2.0}})
    assert tokens == ["--steps", "20", "--flag", "--terms", "a,b", "--features", "x.pt", "y.pt", "--weights", "v=2.0"]
    assert B.substitute({"a": "${x}/t", "b": ["${x}"]}, {"x": "/p"}) == {"a": "/p/t", "b": ["/p"]}
    assert B.merge({"a": {"b": 1, "c": 2}}, {"a": {"c": 3}}) == {"a": {"b": 1, "c": 3}}
    assert (B.display("tip-1p2p3"), B.display("tip-1p2p3", "painn"), B.model_name("tip-1p2p3", "esen")) == (
        "TIP-1.2.3", "TIP-PaiNN-1.2.3", "tip-esen-1p2p3")
    assert B.version_of("tip-0p1") == "0.1" and (B.member_seed(7), B.base_seed(7)) == (49, 44)


def test_slurm_launcher_command(tmp_path):
    from tips.fit.launch import Job, SlurmLauncher, load_profile

    profile = tmp_path / "profile.yaml"
    profile.write_text(yaml.safe_dump({"account": "acct", "partition": "gpus", "gres": "gpu:example:{gpus}",
                                       "cpu": {"partition": "cpus", "extra": ["--requeue"]}, "python": "/env/python",
                                       "env": {"HF_HOME": "/cache/hf"}}))
    launcher = SlurmLauncher(load_profile(profile), dry=True, after=["7"])
    job = Job(label="train.esen.m0", name="bfit-train-esen-m0", command=["x"], kind="gpu", gpus=4, cpus=64, mem="192G",
              time="23:50:00", after={"afterok": ["1", "2"]}, log="/logs/%x-%j.out", env={"TIPS_CONFIG": "/c.yaml"})
    cmd = launcher.command(job, Path("/code"))
    options = dict(c[2:].split("=", 1) for c in cmd if c.startswith("--") and "=" in c)
    assert cmd[:2] == ["sbatch", "--parsable"] and cmd[cmd.index("-J") + 1] == "bfit-train-esen-m0"
    assert (options["account"], options["partition"], options["gres"]) == ("acct", "gpus", "gpu:example:4")
    assert options["dependency"] == "afterok:1:2,afterany:7" and options["kill-on-invalid-dep"] == "yes"
    export = next(c for c in cmd if c.startswith("--export="))
    assert "HF_HOME=/cache/hf" in export and "TIPS_FIT_CODE=/code" in export and "TIPS_CONFIG=/c.yaml" in export
    assert cmd[-2:] == ["/code/src/tips/fit/jobs/run.sh", "x"]
    cpu = launcher.command(Job(label="c", name="c", command=["y"], array=["0-3"], throttle=2, log="/l"), Path("/code"))
    assert "--partition=cpus" in cpu and "--requeue" in cpu and "--array=0-3%2" in cpu
    assert not any(c.startswith("--gres") for c in cpu)
    assert launcher.python == "/env/python"


def test_local_launcher_runs_and_skips(tmp_path):
    from tips.fit.launch import Job, LocalLauncher

    code = tmp_path / "code"
    (code / "src/tips/fit/jobs").mkdir(parents=True)
    (code / "src/tips/fit/jobs/run.sh").write_text((REPO / "src/tips/fit/jobs/run.sh").read_text())
    launcher = LocalLauncher({}, dry=False)
    ok = launcher.submit(Job(label="a", name="a", command=["bash", "-c", "echo task $SLURM_ARRAY_TASK_ID"],
                             array=["0-1"], log=str(tmp_path / "%x-%A_%a.out")), code)
    bad = launcher.submit(Job(label="b", name="b", command=["false"], log=str(tmp_path / "%x-%j.out")), code)
    skipped = launcher.submit(Job(label="c", name="c", command=["true"], after={"afterok": [bad]},
                                  log=str(tmp_path / "%x-%j.out")), code)
    assert "task 1" in (tmp_path / f"a-{ok}_1.out").read_text()
    assert launcher.status[ok] == {"0": 0, "1": 0} and launcher.status[bad][""] != 0
    assert launcher.status[skipped][""] == 1 and not (tmp_path / f"c-{skipped}.out").exists()


def test_base_member_configs(catalog_env):
    from tips.fit import base
    from tips.training import ExperimentConfig

    config = base.load_config(BASE_CONFIG)
    root = catalog_env / "data"
    esen = base.member_config(config, "esen", 2, catalog_env / "runs")
    painn = base.member_config(config, "painn", 2, catalog_env / "runs")
    assert esen["seed"] == painn["seed"] == 44
    assert esen["cache_root"] == str(root / "tip-0p1_training-cache")
    assert esen["provider"]["precomputed_queries"] == str(root / "queries-s44")
    assert esen["provider"]["md_pairs_path"] == str(root / "tip-0p1_md-tables" / "md_pairs.parquet")
    assert (esen["model"]["trunk"], esen["loader"]["max_structures"]) == ("esen", 64)
    assert (painn["model"]["trunk"], painn["loader"]["max_structures"]) == ("painn", 256)
    evaluation = base.member_config(config, "painn", 2, catalog_env / "runs", evaluation=True)
    assert evaluation["cache_root"] == str(root / "tip-0p1_evaluation-cache")
    smoke = base.member_config(config, "esen", 0, catalog_env / "runs", smoke=True)
    assert smoke["training"]["max_steps"] == 20
    assert base.parse_members(None, True) == [0, 1]
    assert ExperimentConfig.from_mapping(esen).model.trunk == "esen"


@pytest.mark.parametrize("smoke", [False, True])
def test_base_dry_run(catalog_env, smoke):
    lines = dry_run(catalog_env, "base", "--config", BASE_CONFIG, "--name", "bfit-test", *["--smoke"] * smoke)
    trains = [line for line in lines if "jobs/train.sh" in line]
    assert len(trains) == (4 if smoke else 10)
    assert all("--gres=gpu:4" in line for line in trains if "bfit-train-esen" in line)
    for step, count in (("calibrate-", 2), ("package ", 1), ("check ", 1)):
        assert sum(f" -J bfit-{step}" in line for line in lines) == count


@pytest.mark.parametrize("tool", ["base", "r2scan", "experimental", "alloy", "train.benchmark", "train.uq",
                                  "train.uq_risk", "train.train_pretrained"])
def test_help(tool, capsys):
    with pytest.raises(SystemExit) as stop:
        importlib.import_module(f"tips.fit.{tool}").main(["--help"])
    assert stop.value.code == 0 and "usage:" in capsys.readouterr().out


def test_benchmark_reference_table_is_optional(tmp_path, monkeypatch):
    from tips.fit.train import benchmark

    monkeypatch.delenv("TIPS_CATALOG", raising=False)
    monkeypatch.setenv("TIPS_DATA_ROOT", str(tmp_path))
    assert benchmark.reference_table() is None
    table = tmp_path / "experimental/transitions"
    table.parent.mkdir()
    table.write_text("transitions: []\n")
    assert benchmark.reference_table() == table


def test_recorded_dataset_names_resolve(catalog_env, monkeypatch):
    """Tools that read a recorded configuration or recorded arguments resolve the data:NAME entries in them."""

    from tips.alloys.calibration.recipe import recipe_args
    from tips.fit import catalog
    from tips.fit.adapter import posthoc
    from tips.fit.train import uq

    data = catalog_env / "data"
    cache, tables = str(data / "tip-0p1_training-cache"), data / "tip-0p1_md-tables"
    recorded = {"cache_root": "data:tip-0p1/training-cache", "sidecar_root": "data:tip-0p1/training-cache-sidecar",
                "provider": {"fixed_targets_root": "data:tip-0p1/training-cache/fixed",
                             "md_tables": ["data:tip-0p1/md-tables/a.parquet", "/an/absolute/b.parquet"]}}
    runs = []
    for seed in (42, 43):
        run = catalog_env / "runs" / f"m-s{seed}"
        for split in ("validation", "test"):
            (run / "evaluation" / split).mkdir(parents=True)
            (run / "evaluation" / split / "predictions.parquet").write_bytes(b"x")
        (run / "best.json").write_text(json.dumps({"config": recorded}))
        runs.append(run)
    record = catalog.recorded(runs[0] / "best.json")["config"]
    assert record["cache_root"] == cache and record["provider"]["fixed_targets_root"] == cache + "/fixed"
    assert record["provider"]["md_tables"] == [str(tables / "a.parquet"), "/an/absolute/b.parquet"]
    config = catalog.experiment_config(recorded)
    assert str(config.cache_root) == cache and str(config.sidecar_root) == str(data / "tip-0p1_training-cache-sidecar")
    assert config.provider["fixed_targets_root"] == cache + "/fixed"
    # the cache read by uq
    seen = []

    def context(cache_root, *args, **kwargs):
        seen.append(Path(cache_root))
        raise StopIteration

    monkeypatch.setattr(uq, "material_context", context)
    with pytest.raises(StopIteration):
        uq.run_uq(runs, catalog_env / "uq", uq.Settings(), log=lambda *a: None)
    assert seen == [Path(cache)]
    # the arguments and base bundle of a post-hoc run
    src = catalog_env / "src"
    (src / "adapter_final").mkdir(parents=True)
    (src / "adapter_final" / "experimental_adapter.json").write_text('{"base_bundle": "data:tip-0p1/md-tables/m0"}')
    arguments = {"features": str(["data:tip-0p1/md-tables/f0.pt", "/an/absolute/f1.pt"]),
                 "targets": "data:tip-0p1/md-tables/targets", "stack_level": "r2scan", "seed": "42"}
    (src / "args.json").write_text(json.dumps(arguments))
    command = posthoc.command(src, catalog_env / "out", "final", [])
    assert command[command.index("--base") + 1] == str(tables / "m0")
    first = command.index("--features") + 1
    assert command[first:first + 2] == [str(tables / "f0.pt"), "/an/absolute/f1.pt"]
    assert command[command.index("--targets") + 1] == str(tables / "targets")
    # the arguments of the alloy replay
    recipe = tables / "runs" / "s42" / "args.json"
    recipe.parent.mkdir(parents=True)
    recipe.write_text(json.dumps({**arguments, "steps": "20", "save_adapter": "True"}))
    args = recipe_args("data:tip-0p1/md-tables/runs/s{seed}/args.json", 0)
    assert args.features == [str(tables / "f0.pt"), "/an/absolute/f1.pt"] and args.targets == str(tables / "targets")
    assert args.steps == 20 and args.save_adapter is True


def fake_package(root: Path, trunks=("esen", "painn")) -> Path:
    """A package folder with the files that the checks of a parent look for."""

    package = root / "package"
    for trunk in trunks:
        for b in range(5):
            (package / trunk / "base" / f"m{b}").mkdir(parents=True)
            (package / trunk / "base" / f"m{b}" / "config.json").write_text("{}")
        for k in range(10):
            (package / trunk / "r2scan" / f"m{k}").mkdir(parents=True)
            (package / trunk / "r2scan" / f"m{k}" / "r2scan_overlay.json").write_text("{}")
        for level in ("pbe", "r2scan"):
            (package / trunk / "calibrators" / level).mkdir(parents=True)
            (package / trunk / "calibrators" / level / "calibrators.json").write_text("{}")
        (package / trunk / "risk_model.npz").write_bytes(b"x")
    (package / "manifest.json").write_text(json.dumps({"block_features_dtype": {t: "float32" for t in trunks}}))
    return package


def experimental_record(root: Path, trunks=("esen", "painn")) -> dict:
    """An experimental record whose every path exists below ``root``."""

    def folder(*parts: str) -> str:
        path = root.joinpath(*parts)
        path.mkdir(parents=True, exist_ok=True)
        return str(path)

    def adapter(*parts: str) -> str:
        path = folder(*parts)
        (Path(path) / "experimental_adapter.json").write_text("{}")
        return path

    record = {"package": str(fake_package(root, trunks)), "tables": {"targets": folder("tables", "targets")},
              "trunks": {}}
    for trunk in trunks:
        record["trunks"][trunk] = {
            "members": [{"init_adapter": adapter("init", trunk, f"m{k}"),
                         "teacher_composition": adapter("teacher", trunk, f"m{k}"),
                         "distill_inputs": folder("inputs", trunk, f"b{k % 5}")} for k in range(10)],
            "runs": {kind: [str(root / "runs" / f"{step}-{kind}-{trunk}-s{{q}}") for step in ("adapter", "range")]
                     for kind in ("cv", "all")}}
    return record


def test_experimental_parent_record_and_dry_run(tmp_path, monkeypatch):
    from tips.fit import experimental as X

    record = experimental_record(tmp_path / "parent")
    path = tmp_path / "record.json"
    path.write_text(json.dumps(record))
    parent = X.resolve_parent("tip-x", path)
    member = parent["trunks"]["painn"]["members"][7]
    assert member["overlay"] == str(Path(record["package"]) / "painn" / "r2scan" / "m7")
    assert member["init_adapter"] == record["trunks"]["painn"]["members"][7]["init_adapter"]
    assert parent["trunks"]["esen"]["runs"] == record["trunks"]["esen"]["runs"]
    monkeypatch.delenv("TIPS_CATALOG", raising=False)
    lines = dry_run(tmp_path, "experimental", "--parent", "tip-x", "--parent-record", path, "--name", "xfit-test",
                    "--recipe", REPO / "configs/experimental/tip-0p1.yaml", TIPS_DATA_ROOT=str(tmp_path / "data"))
    names = [line.split(" -J ")[1].split()[0] for line in lines]
    chain = []
    for trunk in ("esen", "painn"):
        chain.append(f"xfit-distill-{trunk}")
        chain.extend(f"xfit-{step}-{kind}-{trunk}" for kind in ("cv", "all")
                     for step in ("adapter", "electronic"))
    assert names == [*chain, "xfit-calibrate", "xfit-assemble", "xfit-check"]


def test_r2scan_parent_record_steps(tmp_path, monkeypatch):
    """A parent record with adapter inputs and invariants leaves the steps out that compute them."""

    from tips.fit import r2scan as R

    package = fake_package(tmp_path / "parent")
    record = {"package": str(package), "runs": str(tmp_path / "runs/{trunk}-s{seed}"), "inputs": str(tmp_path / "in"),
              "invariants": str(tmp_path / "inv"), "experimental_record": experimental_record(tmp_path / "x")}
    parent = R.resolve_parent("tip-x", ["esen", "painn"], record)
    assert parent["trunks"]["painn"]["runs"][3] == str(tmp_path / "runs/painn-s45")
    monkeypatch.delenv("TIPS_CATALOG", raising=False)
    monkeypatch.setenv("TIPS_DATA_ROOT", str(tmp_path))
    recipe = R.load_recipe(REPO / "configs/r2scan/tip-0p1.yaml")
    L = R.Layout(tmp_path / "build", "rfit-test", parent, False)
    steps = R.build_steps(L, recipe, ["esen", "painn"], list(range(10)), False)
    assert "invariants" not in steps and not any(s.startswith("inputs.") for s in steps)


def test_calibrators_on_synthetic_member_tables(tmp_path):
    """Per quantity the factors k_p, the p-quantile of |y - mu| / sigma, and knots of k_p sqrt(sigma^2 + s0^2)."""

    import numpy as np
    import pandas as pd

    from tips.fit.adapter import calibrate, heldout

    rng = np.random.default_rng(0)
    rows = []
    for p in range(60):
        for T in (298.15, 600.0, 1000.0, 1500.0):
            rows.append({"polymorph_id": f"p{p}", "dataset_id": f"d{p}", "source": "s", "entry": f"e{p}", "phase": "c",
                         "T": T, "H_ref_T": 298.15, "weight": 1.0, "S_atom": 30.0 + p * 0.1, "Cp_atom": 25.0,
                         "H_inc_meV": T / 10.0})
    cal = pd.DataFrame(rows)
    members = rng.normal(0.0, 1.0, (len(cal), 3))
    for col, target in (("S_pred", "S_atom"), ("Cp_pred", "Cp_atom"), ("H_inc_pred_meV", "H_inc_meV")):
        offset = rng.normal(0.0, 2.0, len(cal))
        for k in range(3):
            cal[f"{col}__m{k}"] = cal[target] + offset + members[:, k]
        cal[col] = cal[[f"{col}__m{k}" for k in range(3)]].mean(axis=1)
    folder = tmp_path / "members"
    folder.mkdir()
    cal.to_parquet(folder / "cv_cal.parquet", index=False)
    out = calibrate.calibrators(folder, heldout.Views("raw"))
    assert {"exp_S298", "exp_S298_scale", "exp_Cp", "exp_Gd1000_scale"} <= set(out)
    assert "exp_form" not in out and "exp_form_scale" not in out  # no formation rows
    scale = out["exp_S298_scale"]
    assert scale["method"] == "scale" and scale["levels"] == [0.68, 0.9, 0.95]
    s298 = calibrate.prepared(heldout.quantity_rows(folder, "cv")["S298"])
    k68 = heldout.weighted_quantile((s298.ae / s298.sigma).to_numpy(), s298.w.to_numpy(), 0.68)
    assert scale["knots_width"]["0.68"] == [pytest.approx(k68)]
    floor = out["exp_Cp"]
    assert floor["method"] == "isotonic" and len(floor["knots_spread"]["0.95"]) == 41


def test_experimental_distillation_shared_by_members_and_folds(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from tips.fit import experimental as X

    monkeypatch.delenv("TIPS_CATALOG", raising=False)
    monkeypatch.setenv("TIPS_DATA_ROOT", str(tmp_path))
    args = SimpleNamespace(recipe=REPO / "configs/experimental/tip-0p1.yaml", members=[2, 5, 7],
                           trunks=["esen"], smoke=True, name="smoke")
    parent = X.resolve_parent("tip-x", experimental_record(tmp_path / "parent"))
    plan = X.make_plan(args, X.load_recipe(args.recipe), parent, tmp_path, "test")
    heads = plan["steps"]["distill.esen"]["tasks"]
    assert set(heads) == {"0", "2"}
    for k in args.members:
        head = heads[str(k % 5)]
        assert head["argv"][head["argv"].index("--seed") + 1] == str(42 + k % 5)
        for kind in ("cv", "all"):
            argv = plan["steps"][f"adapter.{kind}.esen"]["tasks"][str(k)]["argv"]
            assert argv[argv.index("--physics-adapter") + 1] == head["out"]
            assert argv[argv.index("--init-adapter") + 1].endswith(f"/init/esen/m{k}")
            assert {"electronic_dos", "magnetic"} <= set(argv[argv.index("--freeze") + 1].split(","))


def test_static_record_uses_fresh_member_outputs(tmp_path, monkeypatch):
    from tips.fit import r2scan as R

    monkeypatch.delenv("TIPS_CATALOG", raising=False)
    monkeypatch.setenv("TIPS_DATA_ROOT", str(tmp_path))
    parent = R.resolve_parent("tip-x", ["esen"], {"package": str(fake_package(tmp_path / "parent")),
                                                  "runs": str(tmp_path / "runs/{trunk}-s{seed}")})
    plan = {"name": "x", "trunks": ["esen"], "parent": parent, "smoke": False,
            "roots": {"runs": str(tmp_path), "level": str(tmp_path / "r2scan")}}
    record = R.experimental_record(plan)
    a, b = (record["trunks"]["esen"]["members"][k] for k in (2, 7))
    assert a["distill_inputs"] == b["distill_inputs"]
    assert a["init_adapter"].endswith("m2/static/adapter_distilled")
    assert b["init_adapter"].endswith("m7/static/adapter_distilled")
    assert b["teacher_composition"].endswith("m7/static/adapter_composition_aux")
