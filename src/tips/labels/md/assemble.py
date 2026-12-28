"""Join the Frenkel-Ladd and alchemy results of campaigns into one JSON line per state.

A line holds the microUMA Gibbs energy, the microUMA to UMA correction, their sum, the uncertainty
and dissipation of each stage, and the stage and reason of a rejection. Energies are in eV/atom.
``leg`` is ``sampled-pressure`` or ``zero-pressure``, by the campaign's pressure sampling.
"""

from __future__ import annotations

import argparse
import json
import statistics
import tarfile
from collections import Counter
from pathlib import Path

# A larger standard deviation of the FL replicas marks a state that may have several basins.
MULTI_STATE_FL_SPREAD_EV_PER_ATOM = 2.5e-4


def state_name(mpid: str, temperature_K: float) -> str:
    """Directory name of a state in an alchemy root."""

    return f"{mpid}-T{round(temperature_K * 1000.0):09d}mK"


def _duration_tag(duration_ps: float) -> str:
    return f"{duration_ps:g}".replace(".", "p") + "ps"


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _state_files(root: Path):
    """Function that reads a file of a state from its directory or packed archive, or None without either."""

    if (root / "config.json").exists():
        return lambda name: (root / name).read_bytes() if (root / name).is_file() else None
    archive = root.with_name(root.name + ".tar.gz")
    if not archive.exists():
        return None
    with tarfile.open(archive, "r:gz") as bundle:
        files = {member.name: bundle.extractfile(member).read() for member in bundle if member.isfile()}
    return files.get


def alchemy_outcome(root: Path, dissipation_limit_meV_per_atom: float | None = None) -> dict:
    """Status, correction, and dissipation of an alchemy state, averaged over its replicas."""

    read = _state_files(root)
    if read is None:
        return {"status": "alchemy-pending"}
    config = json.loads(read("config.json"))
    atoms = int(config["systems"]["crystal"]["atom_count"])
    tag = _duration_tag(float(config["reference_switching_ps"]))
    if dissipation_limit_meV_per_atom is None:
        dissipation_limit_meV_per_atom = float(config["convergence"]["dissipation_tolerance_meV_per_atom"])
    tolerance = dissipation_limit_meV_per_atom / 1000.0
    delta, dissipation, reasons = [], [], []
    for replica in range(int(config["replicas"])):
        base = f"runs/crystal/replica-{replica:02d}/alchemical/{tag}"
        work = {}
        for direction in ("forward", "reverse"):
            failure = read(f"{base}/{direction}/site-identity-failure.json")
            if failure is not None:
                reasons.append(json.loads(failure).get("reason"))
            result = read(f"{base}/{direction}/result.json")
            if result is not None:
                work[direction] = float(json.loads(result)["work_eV"])
        if len(work) == 2:
            delta.append((work["forward"] - work["reverse"]) / (2.0 * atoms))
            dissipation.append((work["forward"] + work["reverse"]) / (2.0 * atoms))
    record = {
        "alchemy_replicas": len(delta),
        "alchemy_switching_ps": float(config["reference_switching_ps"]),
        "alchemy_timestep_fs": float(config["timestep_fs"]),
    }
    if reasons:
        return {**record, "status": "alchemy-rejected", "reason": reasons[0] or "site-identity"}
    if len(delta) < int(config["replicas"]):
        return {**record, "status": "alchemy-pending"}
    mean_dissipation = statistics.fmean(dissipation)
    record.update(
        delta_g_uma_minus_microuma_eV_per_atom=statistics.fmean(delta),
        alchemy_dissipation_eV_per_atom=mean_dissipation,
    )
    if len(delta) > 1:
        record["alchemy_replica_sd_eV_per_atom"] = statistics.stdev(delta)
    if abs(mean_dissipation) > tolerance:
        return {**record, "status": "alchemy-rejected", "reason": "alchemy-dissipation"}
    return {**record, "status": "complete"}


def assemble(campaign: Path, alchemy: Path, dissipation_limit_meV_per_atom: float | None = None) -> list[dict]:
    """Records of all states of a campaign and its alchemy root."""

    manifest = json.loads((campaign / "campaign.json").read_text(encoding="utf-8"))
    leg = "sampled-pressure" if "pressure_sampling" in manifest["selection"] else "zero-pressure"
    tasks = _jsonl(campaign / "manifests" / "npt-tasks.jsonl")
    compositions = {task["mpid"]: task["composition"] for task in tasks}
    fl = {
        (record["mpid"], round(float(record["temperature_K"]), 6)): record
        for record in _jsonl(campaign / "fl-results.jsonl")
    }
    rows = []
    for gate in _jsonl(campaign / "npt-gate.jsonl"):
        mpid, temperature = gate["mpid"], float(gate["temperature_K"])
        row = {
            "mpid": mpid,
            "composition": compositions.get(mpid),
            "temperature_K": temperature,
            "pressure_GPa": float(gate.get("pressure_GPa", 0.0)),
            "leg": leg,
            "campaign": str(campaign),
        }
        rows.append(row)
        if gate["status"] != "passed":
            reasons = (gate.get("gate") or {}).get("failure_reasons") or [
                (gate.get("rejection") or {}).get("reason", gate["status"])
            ]
            row.update(status=f"npt-{gate['status']}", reason=",".join(map(str, reasons)))
            continue
        record = fl.get((mpid, round(temperature, 6)))
        if record is None or record["status"] != "complete":
            status = "pending" if record is None else record["status"]
            row.update(status=f"fl-{status}")
            if record is not None and record.get("rejection"):
                row["reason"] = record["rejection"].get("reason")
            continue
        gibbs = record["canonical_gibbs_eV_per_atom"]
        atoms = int(record["atom_count"])
        row.update(
            atom_count=atoms,
            g_microuma_eV_per_atom=float(gibbs["mean"]),
            g_microuma_standard_error_eV_per_atom=float(gibbs["standard_error"]),
            fl_replica_sd_eV_per_atom=float(gibbs["sample_standard_deviation"]),
            fl_dissipation_eV_per_atom=float(record["dissipation_eV"]["mean"]) / atoms,
            multi_state_candidate=float(gibbs["sample_standard_deviation"]) > MULTI_STATE_FL_SPREAD_EV_PER_ATOM,
        )
        if "averaged_cell_volume_A3" in gate:
            row["npt_volume_A3_per_atom"] = float(gate["averaged_cell_volume_A3"]) / atoms
        outcome = alchemy_outcome(alchemy / "states" / state_name(mpid, temperature), dissipation_limit_meV_per_atom)
        row.update(outcome)
        if outcome["status"] == "complete":
            correction = outcome["delta_g_uma_minus_microuma_eV_per_atom"]
            row["g_uma_eV_per_atom"] = row["g_microuma_eV_per_atom"] + correction
    return rows


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--campaign", type=Path, action="append", required=True)
    parser.add_argument("--alchemy", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True, help="JSON-lines dataset")
    parser.add_argument(
        "--alchemy-dissipation-limit",
        type=float,
        help="largest accepted absolute mean alchemy dissipation in meV/atom (default: the tolerance in each "
        "alchemy state's config)",
    )


def run(args: argparse.Namespace) -> dict:
    if len(args.campaign) != len(args.alchemy):
        raise SystemExit("give one --alchemy root per --campaign")
    rows = []
    for campaign, alchemy in zip(args.campaign, args.alchemy, strict=True):
        rows += assemble(campaign.resolve(), alchemy.resolve(), args.alchemy_dissipation_limit)
    args.output.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    return {
        "alchemy_dissipation_limit_meV_per_atom": args.alchemy_dissipation_limit,
        "states": len(rows),
        "status": dict(Counter(row["status"] for row in rows)),
        "reasons": dict(Counter(row["reason"] for row in rows if row.get("reason"))),
        "complete_by_leg": dict(Counter(row["leg"] for row in rows if row["status"] == "complete")),
        "multi_state_candidates": sum(
            bool(row.get("multi_state_candidate")) for row in rows if row["status"] == "complete"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_arguments(parser)
    print(json.dumps(run(parser.parse_args()), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
