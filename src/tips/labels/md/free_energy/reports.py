"""Collection of the finished legs into ``analysis/summary.json`` and ``analysis/summary.csv``."""

from __future__ import annotations

import csv
import io
import os
import time
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from .ase_alchemical import SITE_IDENTITY_REJECTION_FILE, _leg_directory, recorded_round_trip
from .ase_frenkel_ladd import recorded_free_energy
from .common import FORMAT, _temporary_sibling, atomic_write_json
from .endpoint import _load_endpoint_result
from .estimators import (
    bidirectional_estimate,
    dissipation_convergence,
    first_converged_tail,
    paired_convergence,
    sample_statistics,
    switching_steps,
)
from .settings import _endpoint_ids, _selected_endpoints, _workflow_mode, load_campaign

# Values of one replica at one switching time, or None while a stage is missing. A rejected round
# trip gives {"rejection": ...}.
_ReadReplica = Callable[[str, int, float], dict[str, Any] | None]


def _read_alchemical(
    root: Path, config: Mapping[str, Any], system: str, replica: int, duration: float
) -> dict[str, Any] | None:
    """Return ``delta_g_eV`` and ``dissipation_eV`` of one round trip, or its rejection."""

    if not any(
        (_leg_directory(root, system, replica, duration, direction) / name).is_file()
        for direction in ("forward", "reverse")
        for name in ("result.json", SITE_IDENTITY_REJECTION_FILE)
    ):
        return None
    source, _ = _endpoint_ids(config)
    recorded = recorded_round_trip(
        root,
        config,
        system=system,
        replica=replica,
        duration_ps=duration,
        source_result=_load_endpoint_result(
            root, config, system=system, replica=replica, endpoint=source
        ),
    )
    if recorded["rejection"] is not None:
        return {"rejection": recorded["rejection"]}
    if recorded["reverse"] is None:
        return None
    estimate = bidirectional_estimate(
        recorded["forward"]["work_eV"], recorded["reverse"]["work_eV"]
    )
    return {
        "delta_g_eV": estimate["delta_free_energy_A_to_B_eV"],
        "dissipation_eV": estimate["mean_dissipation_eV"],
    }


def _read_frenkel_ladd(
    root: Path, config: Mapping[str, Any], system: str, replica: int, duration: float
) -> dict[str, Any] | None:
    """Return ``helmholtz_eV``, ``gibbs_eV`` and ``dissipation_eV`` of one replica."""

    value = recorded_free_energy(
        root,
        config,
        system=system,
        replica=replica,
        endpoint=_selected_endpoints(config)[0],
        duration_ps=duration,
    )
    if value is None:
        return None
    return {
        "helmholtz_eV": value["helmholtz_fixed_volume_eV"],
        "gibbs_eV": value["gibbs_saddle_eV"],
        "dissipation_eV": value["mean_dissipation_eV"],
    }


def _system_rows(
    config: Mapping[str, Any], system: str, read: _ReadReplica, free_energies: Sequence[str]
) -> list[dict[str, Any]]:
    """One row per switching time: statistics over replicas and convergence tests.

    *free_energies* names the values that must agree with the reference switching time.
    """

    atom_count = int(config["systems"][system]["atom_count"])
    replicas = int(config["replicas"])
    quantities = (*free_energies, "dissipation")
    rows: list[dict[str, Any]] = []
    values: list[dict[str, dict[int, float]]] = []  # by row, quantity and replica
    for duration in map(float, config["switching_ps"]):
        per_replica: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        for replica in range(replicas):
            value = read(system, replica, duration)
            if value is not None and "rejection" in value:
                rejection = {k: v for k, v in value["rejection"].items() if k != "status"}
                rejected.append({"replica": replica, **rejection})
            elif value is not None:
                per_replica.append({"replica": replica, **value})
        row = {
            "system": system,
            "switching_ps": duration,
            "switching_steps": switching_steps(duration, float(config["timestep_fs"])),
            "atom_count": atom_count,
            "matched_replicas": [item["replica"] for item in per_replica],
            "per_replica": per_replica,
        }
        if config["mode"] == "alchemical":
            row["rejected_replicas"] = rejected
        for name in quantities:
            sample = [item[f"{name}_eV"] / atom_count for item in per_replica]
            row[f"{name}_eV_per_atom"] = sample_statistics(sample) if sample else None
        rows.append(row)
        values.append(
            {q: {item["replica"]: item[f"{q}_eV"] for item in per_replica} for q in quantities}
        )

    reference = values[
        [row["switching_ps"] for row in rows].index(float(config["reference_switching_ps"]))
    ]
    tolerances = config["convergence"]
    common = {"atom_count": atom_count, "required_replicas": replicas}
    for row, value in zip(rows, values, strict=True):
        passes = []
        for name in free_energies:
            check = row[f"{name}_convergence"] = paired_convergence(
                value[name],
                reference[name],
                tolerance_meV_per_atom=float(tolerances["free_energy_tolerance_meV_per_atom"]),
                **common,
            )
            passes.append(check["equivalent_within_tolerance"])
        check = row["dissipation_convergence"] = dissipation_convergence(
            value["dissipation"],
            tolerance_meV_per_atom=float(tolerances["dissipation_tolerance_meV_per_atom"]),
            **common,
        )
        row["converged_vs_reference"] = all(passes) and check["passes"]
    return rows


def _alchemical_acceptance(
    rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any]
) -> dict[str, Any]:
    """Judge one system at the reference switching time.

    A rejected replica rejects the system. With every replica complete, so does a mean dissipation
    beyond the tolerance.
    """

    reference = float(config["reference_switching_ps"])
    row = next(item for item in rows if float(item["switching_ps"]) == reference)
    tolerance = float(config["convergence"]["dissipation_tolerance_meV_per_atom"])
    dissipation = _mean(row["dissipation_eV_per_atom"], 1000.0)
    if row["rejected_replicas"]:
        status = "rejected"
        reasons = sorted({item["reason"] for item in row["rejected_replicas"]})
    elif dissipation is None or len(row["matched_replicas"]) < int(config["replicas"]):
        status, reasons = "pending", []
    elif abs(dissipation) > tolerance:
        status, reasons = "rejected", ["dissipation"]
    else:
        status, reasons = "accepted", []
    return {
        "status": status,
        "reasons": reasons,
        "switching_ps": reference,
        "dissipation_meV_per_atom": dissipation,
        "dissipation_tolerance_meV_per_atom": tolerance,
    }


def _mean(statistics: Mapping[str, Any] | None, scale: float = 1.0) -> float | None:
    return None if statistics is None else scale * float(statistics["mean"])


def _write_analysis(root: Path, summary: Mapping[str, Any]) -> None:
    analysis = root / "analysis"
    atomic_write_json(analysis / "summary.json", summary)
    # Column, field of the row, and scale of its mean.
    columns = [("dissipation_meV_per_atom", "dissipation_eV_per_atom", 1000.0)]
    if summary["mode"] == "alchemical":
        columns.insert(0, ("delta_g_meV_per_atom", "delta_g_eV_per_atom", 1000.0))
    else:
        columns[:0] = [(name, name, 1.0) for name in ("helmholtz_eV_per_atom", "gibbs_eV_per_atom")]
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        ["system", "switching_ps", "switching_steps", "matched_replicas"]
        + [column for column, _, _ in columns]
        + ["converged_vs_reference"]
    )
    for rows in summary["systems"].values():
        for row in rows:
            writer.writerow(
                [row["system"], row["switching_ps"], row["switching_steps"]]
                + [len(row["matched_replicas"])]
                + [_mean(row[name], scale) for _, name, scale in columns]
                + [row["converged_vs_reference"]]
            )
    csv_path = analysis / "summary.csv"
    temporary = _temporary_sibling(csv_path, "tmp")
    temporary.write_text(buffer.getvalue(), encoding="utf-8")
    os.replace(temporary, csv_path)


def aggregate_campaign(output_root: str | Path) -> dict[str, Any]:
    """Write the summary of every system and switching time of a campaign, and return it."""

    root, config = load_campaign(output_root)
    mode = _workflow_mode(config)
    alchemical = mode == "alchemical"
    read = partial(_read_alchemical if alchemical else _read_frenkel_ladd, root, config)
    free_energies = ("delta_g",) if alchemical else ("helmholtz", "gibbs")
    systems = {
        system: _system_rows(config, system, read, free_energies) for system in config["systems"]
    }
    all_rows = [row for rows in systems.values() for row in rows]
    replicas = int(config["replicas"])
    missing = [replicas - len(row["matched_replicas"]) for row in all_rows]
    status = "partial" if any(missing) else "complete"
    if alchemical:
        # Rejections are final, so a campaign whose missing replicas were all rejected is finished.
        rejected = [len(row["rejected_replicas"]) for row in all_rows]
        if any(rejected) and missing == rejected:
            status = "rejected"
    summary = {
        "format": FORMAT,
        "mode": mode,
        "status": status,
        "generated_unix_s": time.time(),
        "temperature_K": config["temperature_K"],
        "pressure_GPa": config["pressure_GPa"],
        "timestep_fs": config["timestep_fs"],
        "ensemble_convention": config["ensemble_convention"],
        "reference_switching_ps": config["reference_switching_ps"],
        "recommended_switching_ps": {
            system: first_converged_tail(rows, "converged_vs_reference")
            for system, rows in systems.items()
        },
        "systems": systems,
    }
    if alchemical:
        source, target = _endpoint_ids(config)
        summary["source_endpoint"], summary["target_endpoint"] = source, target
        summary["endpoints"] = {name: config["endpoints"][name] for name in (source, target)}
        summary["acceptance"] = {
            system: _alchemical_acceptance(rows, config) for system, rows in systems.items()
        }
    else:
        summary["endpoint"] = _selected_endpoints(config)[0]
        summary["endpoint_specification"] = config["endpoints"][summary["endpoint"]]
    _write_analysis(root, summary)
    return summary
