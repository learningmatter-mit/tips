from __future__ import annotations

import json
import tarfile
from pathlib import Path

import pandas as pd
import pytest
from ase.build import bulk

from tips.fit.cache import build_md_pairs
from tips.labels.md import alchemy_lane, alchemy_prepare, assemble
from tips.labels.md.__main__ import main


def _states() -> list[dict]:
    def state(material: str, index: int, tasks: int, peak: float, atoms: int) -> dict:
        root = f"/runs/{material}-T{index:09d}mK"
        return {
            "root": root,
            "manifest": f"{root}/alchemical-tasks.json",
            "tasks": tasks,
            "material": material,
            "atoms": atoms,
            "timestep_fs": 2.0,
            "predicted_peak_gib": peak,
        }

    return [
        state("mp-1", 1, 3, 30.0, 2000),
        state("mp-1", 2, 3, 31.0, 2000),
        state("mp-2", 1, 3, 10.0, 600),
        state("mp-3", 1, 1, 150.0, 2400),
    ]


def test_lane_groups_hold_one_material_and_cover_every_task_once() -> None:
    states = _states()

    assigned = [alchemy_lane.groups_for_lane(states, lane=index, lanes=3, group_tasks=4) for index in range(3)]

    tasks = [task for groups in assigned for group in groups for task in group["tasks"]]
    assert len(tasks) == len(set(tasks)) == 10
    for groups in assigned:
        assert [group["cost"] for group in groups] == sorted((group["cost"] for group in groups), reverse=True)
        for group in groups:
            assert len(group["tasks"]) <= 4
            assert {task.split("/")[2].rsplit("-T", 1)[0] for task in group["tasks"]} == {group["material"]}
            assert {task.split()[0] for task in group["tasks"]} == set(group["roots"])
    # A state is never divided, even when it has more tasks than a group holds.
    roots = [root for groups in assigned for group in groups for root in group["roots"]]
    assert sorted(roots) == sorted(state["root"] for state in states)
    oversized = alchemy_lane.groups_for_lane(states, lane=0, lanes=1, group_tasks=2)
    assert [len(group["roots"]) for group in oversized] == [1, 1, 1, 1]
    assert sum(len(group["tasks"]) for group in oversized) == 10
    # All groups of a material use its largest predicted memory.
    first = [group for groups in assigned for group in groups if group["material"] == "mp-1"]
    assert {group["peak_gib"] for group in first} == {31.0}


def _alchemy_state(alchemy: Path, name: str, *, results: tuple[str, ...], reason=None) -> Path:
    root = alchemy / "states" / name
    resume_only = ("checkpoint.npz", "snapshot.npz", ".running.lock")
    files = {
        "config.json": "{}",
        "alchemical-tasks.json": json.dumps({"tasks": [{"system": "crystal", "replica": 0, "switching_ps": 2.0}]}),
        "logs/run-task-1-0-0-0.out": "{}",
        "runs/crystal/replica-00/endpoints/microUMA/result.json": "{}",
        **{f"runs/crystal/replica-00/endpoints/microUMA/{file}": "" for file in resume_only},
    }
    legs = "runs/crystal/replica-00/alchemical/2ps"
    for direction in results:
        files[f"{legs}/{direction}/result.json"] = json.dumps({"work_eV": 0.1})
        files.update({f"{legs}/{direction}/{file}": "" for file in resume_only})
    if reason is not None:
        files[f"{legs}/forward/site-identity-failure.json"] = json.dumps({"reason": reason})
    paths = {root / relative: text for relative, text in files.items()}
    paths[alchemy / "inputs" / f"{name}.extxyz"] = ""
    paths[alchemy / "specs" / f"{name}.json"] = "{}"
    for path, text in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def test_finished_states_are_packed_and_skipped(tmp_path: Path) -> None:
    alchemy = tmp_path / "alchemy"
    complete = _alchemy_state(alchemy, "mp-1-T000300000mK", results=("forward", "reverse"))
    rejected = _alchemy_state(alchemy, "mp-1-T000900000mK", results=(), reason="site-identity")
    running = _alchemy_state(alchemy, "mp-1-T001500000mK", results=("forward",))
    states = [
        {
            "root": str(root),
            "manifest": str(root / "alchemical-tasks.json"),
            "tasks": 1,
            "material": "mp-1",
            "atoms": 100,
            "timestep_fs": 2.0,
            "predicted_peak_gib": 10.0,
            "structure": str(alchemy / "inputs" / f"{root.name}.extxyz"),
            "spec": str(alchemy / "specs" / f"{root.name}.json"),
        }
        for root in (complete, rejected, running)
    ]
    inputs = {state["root"]: [Path(state["structure"]), Path(state["spec"])] for state in states}
    groups = alchemy_lane.groups_for_lane(states, lane=0, lanes=1, group_tasks=8)

    pending = alchemy_lane.pending_groups(groups, inputs)

    assert [group["roots"] for group in pending] == [[str(running)]]
    assert pending[0]["tasks"] == [f"{running} {running / 'alchemical-tasks.json'} 0"]
    legs = "runs/crystal/replica-00/alchemical/2ps"
    for root, record in (
        (complete, f"{legs}/reverse/result.json"),
        (rejected, f"{legs}/forward/site-identity-failure.json"),
    ):
        assert not root.exists()
        assert not (alchemy / "inputs" / f"{root.name}.extxyz").exists()
        assert not (alchemy / "specs" / f"{root.name}.json").exists()
        with tarfile.open(alchemy_lane.archive_path(root)) as bundle:
            names = set(bundle.getnames())
        assert {"config.json", "logs/run-task-1-0-0-0.out", record} <= names
        assert not any(name.endswith((".npz", ".lock")) for name in names)
    assert running.is_dir()
    assert (alchemy / "inputs" / f"{running.name}.extxyz").exists()
    assert not list((alchemy / "states").glob("*.partial"))

    # A lane that stopped between packing and deleting a state deletes it on the next run.
    (complete / "runs" / "crystal").mkdir(parents=True)
    assert alchemy_lane.pending_groups(groups, inputs) == pending
    assert not complete.exists()


def test_admission_limits_memory_and_concurrency_but_never_starves() -> None:

    assert alchemy_lane.admissible([], 150.0, budget=130.0, limit=5)
    assert alchemy_lane.admissible([30.0, 31.0], 30.0, budget=130.0, limit=5)
    assert not alchemy_lane.admissible([30.0, 31.0, 31.0, 30.0], 30.0, budget=130.0, limit=5)
    assert not alchemy_lane.admissible([10.0] * 5, 10.0, budget=130.0, limit=5)


@pytest.mark.parametrize(("timestep_fs", "steps_per_ps"), [(2.0, 500), (1.0, 1000)])
def test_specification_counts_steps_per_picosecond(tmp_path: Path, timestep_fs: float, steps_per_ps: int) -> None:
    atoms = bulk("MgO", "rocksalt", a=4.2, cubic=True).repeat(2)

    spec = alchemy_prepare.specification(
        tmp_path / "state.extxyz",
        atoms,
        microuma_weights=tmp_path / "weights.bin",
        microuma_library=tmp_path / "core.so",
        uma_checkpoint=tmp_path / "uma.pt",
        temperature_K=900.0,
        pressure_GPa=12.0,
        base_seed=7,
        timestep_fs=timestep_fs,
        outer_steps=2,
        switching_ps=2.0,
        replicas=3,
    )

    assert spec["timestep_fs"] == timestep_fs
    assert spec["checkpoint_interval_steps"] == steps_per_ps
    assert spec["guard_interval_steps"] == spec["npt"]["sample_interval"] == steps_per_ps // 10
    assert spec["npt"]["mts_outer_steps"] == spec["guards"]["site_check_interval_steps"] == 2
    assert (spec["switching_ps"], spec["replicas"]) == ([2.0], 3)


def test_assembly_joins_fl_and_alchemy_and_records_rejections(tmp_path: Path) -> None:
    campaign = tmp_path / "campaign"
    (campaign / "manifests").mkdir(parents=True)
    (campaign / "campaign.json").write_text(json.dumps({"selection": {"pressure_sampling": {"maximum_GPa": 40.0}}}))
    (campaign / "manifests" / "npt-tasks.jsonl").write_text(
        json.dumps({"mpid": "mp-1", "composition": "Si1 O2"}) + "\n"
    )
    states = [(300.0, 5.0, "passed"), (900.0, 12.0, "passed"), (1500.0, 30.0, "rejected")]
    (campaign / "npt-gate.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "mpid": "mp-1",
                    "temperature_K": temperature,
                    "pressure_GPa": pressure,
                    "status": status,
                    "averaged_cell_volume_A3": 1500.0,
                    "gate": {"failure_reasons": [] if status == "passed" else ["mean-site-shift"]},
                }
            )
            + "\n"
            for temperature, pressure, status in states
        )
    )
    gibbs = {"mean": -7.0, "standard_error": 1.0e-5, "sample_standard_deviation": 3.0e-4}
    (campaign / "fl-results.jsonl").write_text(
        json.dumps(
            {
                "mpid": "mp-1",
                "temperature_K": 300.0,
                "status": "complete",
                "atom_count": 100,
                "canonical_gibbs_eV_per_atom": gibbs,
                "dissipation_eV": {"mean": 0.02},
            }
        )
        + "\n"
        + json.dumps(
            {
                "mpid": "mp-1",
                "temperature_K": 900.0,
                "status": "rejected",
                "rejection": {"reason": "fl-dissipation"},
            }
        )
        + "\n"
    )
    root = tmp_path / "alchemy" / "states" / assemble.state_name("mp-1", 300.0)
    root.mkdir(parents=True)
    (root / "config.json").write_text(
        json.dumps(
            {
                "systems": {"crystal": {"atom_count": 100}},
                "reference_switching_ps": 2.0,
                "timestep_fs": 2.0,
                "replicas": 1,
                "convergence": {"dissipation_tolerance_meV_per_atom": 1.0},
            }
        )
    )
    (root / "alchemical-tasks.json").write_text(
        json.dumps({"tasks": [{"system": "crystal", "replica": 0, "switching_ps": 2.0}]})
    )
    for direction, work in (("forward", 0.35), ("reverse", -0.31)):
        leg = root / "runs/crystal/replica-00/alchemical/2ps" / direction
        leg.mkdir(parents=True)
        (leg / "result.json").write_text(json.dumps({"work_eV": work}))
        (leg / "checkpoint.npz").write_bytes(b"")

    rows = assemble.assemble(campaign, tmp_path / "alchemy")

    by_temperature = {row["temperature_K"]: row for row in rows}
    complete = by_temperature[300.0]
    assert complete["status"] == "complete"
    assert complete["leg"] == "sampled-pressure"
    assert complete["delta_g_uma_minus_microuma_eV_per_atom"] == pytest.approx(0.0033)
    assert complete["alchemy_dissipation_eV_per_atom"] == pytest.approx(0.0002)
    assert complete["g_uma_eV_per_atom"] == pytest.approx(-7.0 + 0.0033)
    assert complete["multi_state_candidate"] is True
    assert complete["npt_volume_A3_per_atom"] == 15.0
    assert (by_temperature[900.0]["status"], by_temperature[900.0]["reason"]) == (
        "fl-rejected",
        "fl-dissipation",
    )
    assert (by_temperature[1500.0]["status"], by_temperature[1500.0]["reason"]) == (
        "npt-rejected",
        "mean-site-shift",
    )
    # 0.2 meV/atom of dissipation passes the configured 1 meV/atom but not a 0.1 limit.
    strict = {row["temperature_K"]: row for row in assemble.assemble(campaign, tmp_path / "alchemy", 0.1)}
    assert (strict[300.0]["status"], strict[300.0]["reason"]) == (
        "alchemy-rejected",
        "alchemy-dissipation",
    )
    # A packed state reads the same.
    assert alchemy_lane.settle(root)
    assert not root.exists()
    assert assemble.assemble(campaign, tmp_path / "alchemy") == rows


def test_a_volume_guard_rejects_the_alchemy_state(tmp_path: Path) -> None:
    root = tmp_path / "states" / assemble.state_name("mp-1", 300.0)
    root.mkdir(parents=True)
    (root / "config.json").write_text(
        json.dumps(
            {
                "systems": {"crystal": {"atom_count": 100}},
                "reference_switching_ps": 2.0,
                "timestep_fs": 2.0,
                "replicas": 1,
                "convergence": {"dissipation_tolerance_meV_per_atom": 2.0},
            }
        )
    )
    legs = root / "runs/crystal/replica-00/alchemical/2ps"
    (legs / "forward").mkdir(parents=True)
    (legs / "forward" / "result.json").write_text(json.dumps({"work_eV": 0.3}))
    (legs / "reverse").mkdir(parents=True)
    (legs / "reverse" / "site-identity-failure.json").write_text(
        json.dumps({"status": "failed-volume-guard", "reason": "volume-guard"})
    )

    outcome = assemble.alchemy_outcome(root)

    assert (outcome["status"], outcome["reason"]) == ("alchemy-rejected", "volume-guard")


def _row(mpid: str, leg: str, temperature: float, correction_meV: float, gibbs: float, pressure=0.0):
    return {
        "mpid": mpid,
        "leg": leg,
        "status": "complete",
        "temperature_K": temperature,
        "pressure_GPa": pressure,
        "delta_g_uma_minus_microuma_eV_per_atom": correction_meV / 1000.0,
        "g_uma_eV_per_atom": gibbs,
    }


def test_outlier_flags_mark_correction_jumps_under_pressure(tmp_path: Path, capsys) -> None:
    zero = [_row("mp-1", "zero-pressure", t, 3.0, -5.0) for t in (200.0, 900.0)]
    # The correction of mp-2 is large at every pressure, so it is not an outlier.
    zero += [_row("mp-2", "zero-pressure", t, 160.0, -5.0) for t in (200.0, 500.0)]
    sampled = [
        _row("mp-1", "sampled-pressure", 200.0, 5.0, -4.0, 10.0),
        _row("mp-1", "sampled-pressure", 900.0, 290.0, -3.0, 38.0),
        # Compared with the median at zero pressure, which has no state at 1300 K.
        _row("mp-1", "sampled-pressure", 1300.0, 150.0, -3.0, 30.0),
        _row("mp-2", "sampled-pressure", 500.0, 170.0, -4.0, 20.0),
        # mp-4 has no zero-pressure state to compare with.
        _row("mp-4", "sampled-pressure", 300.0, 500.0, -4.0, 30.0),
        {"mpid": "mp-5", "leg": "zero-pressure", "status": "npt-rejected", "temperature_K": 300.0},
    ]
    leg_a, leg_b = tmp_path / "dataset-legA.jsonl", tmp_path / "dataset-legB.jsonl"
    leg_a.write_text("".join(json.dumps(row) + "\n" for row in zero))
    leg_b.write_text("".join(json.dumps(row) + "\n" for row in sampled))
    command = ["flag-outliers", str(leg_a), str(leg_b)]

    main(command)

    assert json.loads(capsys.readouterr().out)["flagged_states"] == 2
    rows = [json.loads(line) for path in (leg_a, leg_b) for line in path.read_text().splitlines()]
    flagged = {(row["mpid"], row["temperature_K"]): row["qc_reasons"] for row in rows if row.get("qc_outlier")}
    assert flagged == {("mp-1", 900.0): ["correction-jump"], ("mp-1", 1300.0): ["correction-jump"]}
    # Only complete states carry the fields.
    assert all("qc_outlier" in row for row in rows if row["status"] == "complete")
    assert "qc_outlier" not in rows[-1]
    # A second run gives the same files.
    main(command)
    assert [json.loads(line) for path in (leg_a, leg_b) for line in path.read_text().splitlines()] == rows


def test_training_tables_from_assembled_labels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [{**_row("mp-1", leg, 300.0, 1.0, gibbs, pressure), "g_microuma_standard_error_eV_per_atom": 1e-5,
             "multi_state_candidate": False, "npt_volume_A3_per_atom": volume}
            for leg, gibbs, pressure, volume in (("zero-pressure", -7.0, 0.0, 15.0), ("sampled-pressure", -6.5, 5.0, 14.0))]
    rows += [{**rows[1], "temperature_K": 600.0}, {**rows[0], "qc_outlier": True, "temperature_K": 600.0}]
    (tmp_path / "dataset.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (tmp_path / "manifest.json").write_text(json.dumps({"split_manifest": "splits.parquet"}))
    pd.DataFrame({"material_id": ["mp-1"], "split": ["train"]}).to_parquet(tmp_path / "splits.parquet")
    for name, options in (("states", ["--states"]), ("pairs", [])):
        command = ["build_md_pairs", tmp_path / f"{name}.parquet", "--labels", tmp_path / "dataset.jsonl",
                   "--cache-root", tmp_path, *options]
        monkeypatch.setattr("sys.argv", [str(word) for word in command])
        build_md_pairs.main()
    states = pd.read_parquet(tmp_path / "states.parquet")
    assert states.pressure_GPa.tolist() == [0.0, 5.0, 5.0] and states.v_A3_per_atom.tolist() == [15.0, 14.0, 14.0]
    (pair,) = pd.read_parquet(tmp_path / "pairs.parquet").to_dict("records")
    assert pair["dg_eV_per_atom"] == pytest.approx(0.5) and pair["v0_A3_per_atom"] == 15.0
