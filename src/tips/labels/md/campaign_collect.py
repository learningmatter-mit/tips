"""Collect the NPT and Frenkel-Ladd outcomes of a campaign into ledgers, manifests, and summaries."""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .campaign_gates import _current_fl_gate, assess_npt
from .campaign_settings import (
    CAMPAIGN_FORMAT,
    DatasetCampaignError,
    _calibration_tolerance,
    _npt_gate_settings,
)
from .campaign_states import _task_npt_mode
from .campaign_store import (
    _bundle_metadata,
    _bundle_path,
    _condition_state,
    _iter_indexed_records,
    _json_line,
    _load_campaign,
    _write_indexed_jsonl,
)
from .fl_records import _atomic_json, _atomic_path
from .retention import RetentionError, drop_state_records, temperature_key

GATE_FORMAT = "microuma-frenkel-ladd-npt-gate"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _state_record(task: Mapping[str, Any], condition: Mapping[str, Any], *fields: str) -> dict[str, Any]:
    """Ledger entries that identify a state."""

    record = {"mpid": task["mpid"], **{name: task[name] for name in fields}}
    for name in ("temperature_K", "relative_directory", "pressure_GPa"):
        if name in condition:
            record[name] = condition[name]
    return record


def _unbundled_npt_outcome(
    root: Path, campaign: Mapping[str, Any], task: Mapping[str, Any], condition: Mapping[str, Any]
) -> dict[str, Any]:
    """Outcome of an NPT run in the campaign directory that has no bundle record."""

    state = root / str(condition["relative_directory"])
    directory = state / "run" / "01-npt"
    stage = _read_json(directory / "stage.json") or {}
    result = _read_json(directory / "result.json")
    status = stage.get("status")
    if status == "complete" and result is not None and stage.get("result") == result:
        gate = assess_npt(
            result,
            directory / "cell_samples.dat",
            mode=_task_npt_mode(campaign, task),
            **_npt_gate_settings(campaign),
        )
        return {"status": "passed" if gate["passed"] else "rejected", "gate": gate}
    error = _read_json(state / "npt-error.json")
    if error is None and status in {"failed", "running"}:
        message = f"terminal NPT task left stage status {status!r}"
        error = {"error_type": "IncompleteNPTStage", "message": message}
    return {"status": "pending"} if error is None else {"status": "failed", "error": error}


def _npt_outcome(
    root: Path,
    campaign: Mapping[str, Any],
    task: Mapping[str, Any],
    condition: Mapping[str, Any],
    metadata: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Status of a state's NPT stage, with its gate or error."""

    retained = (_condition_state(metadata, condition) or {}).get("npt")
    if retained is None:
        return _unbundled_npt_outcome(root, campaign, task, condition)
    outcome = {"status": retained["status"], "bundle": str(_bundle_path(root, task).relative_to(root))}
    if "averaged_cell_A" in retained:
        outcome["averaged_cell_volume_A3"] = float(abs(np.linalg.det(retained["averaged_cell_A"])))
    detail = "error" if outcome["status"] == "failed" else "gate"
    return {**outcome, detail: retained.get(detail)}


def collect_npt(root: str | os.PathLike[str], *, allow_failed: bool = False) -> dict[str, Any]:
    """Gate all NPT states and write the FL task manifest of the accepted ones.

    Pending or failed states block the manifest. With ``allow_failed``, FL leaves out the failed
    states and only pending ones block.
    """

    campaign_root, campaign = _load_campaign(root)
    counts: Counter[str] = Counter()
    accepted: list[list[Mapping[str, Any]]] = []
    with _atomic_path(campaign_root / "npt-gate.jsonl") as temporary, temporary.open("xb") as ledger:
        for task in _iter_indexed_records(campaign_root, "npt"):
            metadata = _bundle_metadata(campaign_root, task)
            accepted.append([])
            for condition in task["conditions"]:
                outcome = _npt_outcome(campaign_root, campaign, task, condition, metadata)
                counts[outcome["status"]] += 1
                if outcome["status"] == "passed":
                    accepted[-1].append(condition)
                ledger.write(_json_line({**_state_record(task, condition), **outcome}))
    summary = {
        "format": GATE_FORMAT,
        "total_states": counts.total(),
        "passed_states": counts["passed"],
        "rejected_states": counts["rejected"],
        "failed_states": counts["failed"],
        "pending_states": counts["pending"],
        "fl_material_tasks": sum(bool(conditions) for conditions in accepted),
        "gate": _npt_gate_settings(campaign),
        "allow_failed": bool(allow_failed),
    }
    _atomic_json(campaign_root / "npt-summary.json", summary)
    if counts["pending"] or (counts["failed"] and not allow_failed):
        raise DatasetCampaignError(
            f"NPT campaign has {counts['pending']} pending and {counts['failed']} failed states; "
            "no downstream manifest was written"
        )
    tasks = zip(_iter_indexed_records(campaign_root, "npt"), accepted, strict=True)
    downstream = ({**task, "conditions": conditions} for task, conditions in tasks if conditions)
    _write_indexed_jsonl(campaign_root, "fl", downstream)
    return summary


def _fl_outcome(
    root: Path,
    campaign: Mapping[str, Any],
    task: Mapping[str, Any],
    condition: Mapping[str, Any],
    metadata: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Status of a state's FL stage, with its free energy, rejection, or error."""

    retained = (_condition_state(metadata, condition) or {}).get("fl")
    if retained is not None:
        source = {"bundle": str(_bundle_path(root, task).relative_to(root))}
        result = _current_fl_gate(campaign, retained)
    else:
        state = root / str(condition["relative_directory"])
        path = state / "run" / "result.json"
        source = {"result": str(path)}
        result = _read_json(path)
        if result is None:
            error = _read_json(state / "fl-error.json")
            result = {"status": "pending"} if error is None else {"status": "failed", "error": error}
    status = result["status"]
    if status == "complete":
        return {
            "status": status,
            **source,
            "atom_count": result["atom_count"],
            "canonical_gibbs_eV_per_atom": result["free_energy"]["canonical_gibbs_eV_per_atom"],
            "dissipation_eV": result["work"]["dissipation_eV"],
        }
    if status == "rejected":
        return {"status": status, **source, "rejection": result.get("rejection")}
    if status == "failed":
        return {"status": status, "error": result.get("error")}
    return {"status": "pending"}


def collect_fl(root: str | os.PathLike[str]) -> dict[str, Any]:
    """Write the free energies of the FL states, judged by the campaign's current dissipation limit."""

    campaign_root, campaign = _load_campaign(root)
    counts: Counter[str] = Counter()
    with _atomic_path(campaign_root / "fl-results.jsonl") as temporary, temporary.open("xb") as ledger:
        for task in _iter_indexed_records(campaign_root, "fl"):
            metadata = _bundle_metadata(campaign_root, task)
            for condition in task["conditions"]:
                outcome = _fl_outcome(campaign_root, campaign, task, condition, metadata)
                counts[outcome["status"]] += 1
                ledger.write(_json_line({**_state_record(task, condition, "composition"), **outcome}))
    summary = {
        "format": CAMPAIGN_FORMAT,
        "complete_states": counts["complete"],
        "rejected_states": counts["rejected"],
        "failed_states": counts["failed"],
        "pending_states": counts["pending"],
        "total_states": counts.total(),
        "fl_gate": campaign["settings"].get("fl_gate"),
    }
    _atomic_json(campaign_root / "fl-summary.json", summary)
    return summary


def _within_tolerance(fl: Mapping[str, Any], tolerance: Mapping[str, Any]) -> bool:
    """Whether a calibration rejection meets the shifted-atom tolerance and lost no site."""

    rejection = fl.get("rejection") or {}
    if fl.get("status") != "rejected" or rejection.get("reason") != "calibration-site-instability":
        return False
    diagnostics = rejection.get("diagnostics") or {}
    try:
        return (
            int(diagnostics["site_identity_lost_atom_count"]) == 0
            and int(diagnostics["shifted_atom_count"]) <= tolerance["tolerated_shifted_atoms"]
            and float(diagnostics["maximum_mean_site_displacement_A"])
            <= tolerance["tolerated_mean_site_displacement_A"]
        )
    except KeyError:
        return False


def reopen_fl(root: str | os.PathLike[str]) -> dict[str, Any]:
    """Remove the FL calibration rejections that the campaign's current tolerance accepts.

    The next ``run-task`` or ``run-shard --stage fl`` runs these states again from their NPT
    structure. Call this only while no FL job of the campaign is active.
    """

    campaign_root, campaign = _load_campaign(root)
    tolerance = _calibration_tolerance(campaign)
    if not tolerance:
        raise DatasetCampaignError("the campaign's fl_gate tolerates no shifted calibration atoms")
    reopened = []
    for task in _iter_indexed_records(campaign_root, "fl"):
        metadata = _bundle_metadata(campaign_root, task)
        keys = [
            temperature_key(float(condition["temperature_K"]))
            for condition in task["conditions"]
            if _within_tolerance((_condition_state(metadata, condition) or {}).get("fl") or {}, tolerance)
        ]
        if keys:
            try:
                drop_state_records(_bundle_path(campaign_root, task), keys, "fl")
            except RetentionError as error:
                raise DatasetCampaignError(str(error)) from error
            reopened.append(len(keys))
    return {
        "format": CAMPAIGN_FORMAT,
        "reopened_states": sum(reopened),
        "reopened_material_tasks": len(reopened),
        "calibration_tolerance": tolerance,
    }
