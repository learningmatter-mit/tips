"""Run the NPT or Frenkel-Ladd states of a campaign and record each outcome in the material bundle.

A state ends as passed or complete, rejected (terminal, a property of the material), or failed (run
again by the next call).
"""

from __future__ import annotations

import contextlib
import logging
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .campaign_gates import _judge_fl
from .campaign_relaxation import _ensure_pre_npt_relaxation
from .campaign_settings import DatasetCampaignError, _contains_hydrogen, _stage_timestep_fs
from .campaign_states import (
    _common_npt_supercell_matrix,
    _compact_fl_result,
    _materialize_fl_handoff,
    _materialize_state,
    _persist_npt_handoff,
    _put_bundle_state,
)
from .campaign_store import (
    _bundle_metadata,
    _bundle_payloads,
    _condition_state,
    _load_campaign,
    _put_material_record,
    _read_archive,
    _read_indexed_records,
    manifest_count,
)
from .fl_config import FLScientificRejection, NPTScientificRejection
from .fl_workflow import run_frenkel_ladd
from .relaxation import RelaxationConvergenceError
from .retention import temperature_key

logger = logging.getLogger(__name__)

_TERMINAL_STATUS = {"npt": {"passed", "rejected"}, "fl": {"complete", "rejected"}}


def _runtime_parent(root: Path) -> Path:
    """Directory of the temporary run directories: ``MICROUMA_RUNTIME_ROOT`` or the campaign's ``tmp``."""

    configured = os.environ.get("MICROUMA_RUNTIME_ROOT")
    parent = Path(configured).expanduser().resolve() if configured else root / "tmp"
    parent.mkdir(parents=True, exist_ok=True)
    return parent


def _is_open(root: Path, task: Mapping[str, Any], condition: Mapping[str, Any], stage: str) -> bool:
    """Whether a state has no terminal record of the stage."""

    record = (_condition_state(_bundle_metadata(root, task), condition) or {}).get(stage) or {}
    return record.get("status") not in _TERMINAL_STATUS[stage]


def _npt_rejection(reason: str, rejection: Mapping[str, Any]) -> dict[str, Any]:
    gate = {"passed": False, "failure_reasons": [reason]}
    return {"npt": {"status": "rejected", "gate": gate, "rejection": rejection}}


def _prepare_npt(
    root: Path, campaign: Mapping[str, Any], task: Mapping[str, Any]
) -> tuple[tuple[Any, ...] | None, list[dict[str, str]]]:
    """Relax a material and plan its NPT cell.

    Returns the inputs that :func:`_materialize_state` needs, or None and the failed states. A
    relaxation that does not converge rejects every state of the material.
    """

    source = task["source"]
    structures = _read_archive(
        Path(campaign["dataset"]["path"]),
        "structures",
        int(source["structures_offset"]),
        int(source["structures_length"]),
    )
    step = "pre-npt-relaxation"
    try:
        references = _ensure_pre_npt_relaxation(root, campaign, task, structures)
        step = "npt-supercell-plan"
        return (structures, references, _common_npt_supercell_matrix(campaign, task)), []
    except RelaxationConvergenceError as error:
        reason = "pre-npt-relaxation-nonconvergence"
        rejection = {
            "reason": reason,
            "message": str(error),
            "label": error.label,
            "diagnostics": error.diagnostics,
        }
        _put_material_record(root, task, "pre_npt_relaxation", {"status": "rejected", "rejection": rejection})
        for condition in task["conditions"]:
            if _is_open(root, task, condition, "npt"):
                _put_bundle_state(root, campaign, task, condition, _npt_rejection(reason, rejection))
        return None, []
    except Exception as error:
        logger.debug("Task failed for %s", task["mpid"], exc_info=True)
        failure = _failure(step, task, "material", error)
        with _log_errors(task):
            _put_material_record(root, task, step.replace("-", "_"), {"status": "failed", "error": failure})
        failures = []
        for condition in task["conditions"]:
            if _is_open(root, task, condition, "npt"):
                failures.append({**failure, "temperature_K": str(condition["temperature_K"])})
                _record_failure(root, campaign, task, condition, "npt", failures[-1])
        return None, failures


def _failure(stage: str, task: Mapping[str, Any], temperature_K: Any, error: Exception) -> dict[str, str]:
    return {
        "stage": stage,
        "mpid": str(task["mpid"]),
        "temperature_K": str(temperature_K),
        "error_type": type(error).__name__,
        "message": str(error),
    }


@contextlib.contextmanager
def _log_errors(task: Mapping[str, Any]):
    """Log an error while recording a failure, so that the batch goes on."""

    try:
        yield
    except Exception:
        logger.exception("Could not record the failure for %s", task["mpid"])


def _record_failure(
    root: Path,
    campaign: Mapping[str, Any],
    task: Mapping[str, Any],
    condition: Mapping[str, Any],
    stage: str,
    failure: Mapping[str, str],
) -> None:
    with _log_errors(task):
        _put_bundle_state(root, campaign, task, condition, {stage: {"status": "failed", "error": failure}})


def _unbundled_fl_config(
    root: Path, campaign: Mapping[str, Any], task: Mapping[str, Any], condition: Mapping[str, Any]
) -> Path:
    """Configuration of an NPT run in the campaign directory that was gated without a bundle record."""

    hydrogen = _contains_hydrogen(task)
    npt, fl = (_stage_timestep_fs(campaign["settings"], stage, hydrogen=hydrogen) for stage in ("npt", "fl"))
    if npt != fl:
        raise DatasetCampaignError("separate NPT and FL timesteps require an NPT record in the bundle")
    config_path = root / str(condition["relative_directory"]) / "config.json"
    if not config_path.is_file():
        raise DatasetCampaignError(f"gated NPT state has no configuration: {config_path}")
    return config_path


def _run_state(
    root: Path,
    campaign: Mapping[str, Any],
    task: Mapping[str, Any],
    condition: Mapping[str, Any],
    stage: str,
    npt_inputs: tuple[Any, ...],
) -> None:
    """Run one state in a temporary directory, or in the campaign if no runtime root is set for NPT."""

    bundle_state = _condition_state(_bundle_metadata(root, task), condition) if stage == "fl" else None
    if os.environ.get("MICROUMA_RUNTIME_ROOT") or bundle_state is not None:
        prefix = f"{stage}-{task['mpid']}-{temperature_key(condition['temperature_K'])}-"
        workspace = tempfile.TemporaryDirectory(prefix=prefix, dir=_runtime_parent(root))
    else:
        workspace = contextlib.nullcontext(str(root))
    with workspace as directory:
        work = Path(directory)
        if stage == "npt":
            config_path = _materialize_state(work, campaign, task, condition, *npt_inputs)
            result = run_frenkel_ladd(config_path, stop_after="npt")
            state = work / str(condition["relative_directory"])
            _persist_npt_handoff(root, campaign, task, condition, state, result["npt"])
            return
        if bundle_state is None:
            config_path = _unbundled_fl_config(root, campaign, task, condition)
        else:
            payloads = _bundle_payloads(root, task)
            config_path = _materialize_fl_handoff(work, campaign, task, condition, bundle_state, payloads)
        compact = _compact_fl_result(run_frenkel_ladd(config_path))
        _put_bundle_state(root, campaign, task, condition, {"fl": _judge_fl(campaign, compact)})


def run_task(
    root: str | os.PathLike[str],
    stage: str,
    index: int,
    *,
    batch_size: int = 1,
) -> dict[str, Any]:
    """Run the open states of ``batch_size`` material tasks from ``index``."""

    campaign_root, campaign = _load_campaign(root)
    tasks = _read_indexed_records(campaign_root, stage, int(index), batch_size)
    failures: list[dict[str, str]] = []
    for task in tasks:
        npt_inputs: tuple[Any, ...] | None = ()
        if stage == "npt":
            npt_inputs, preparation_failures = _prepare_npt(campaign_root, campaign, task)
            failures += preparation_failures
        if npt_inputs is None:
            continue
        for condition in task["conditions"]:
            if not _is_open(campaign_root, task, condition, stage):
                continue
            try:
                _run_state(campaign_root, campaign, task, condition, stage, npt_inputs)
            except NPTScientificRejection as error:
                record = _npt_rejection(error.reason, error.to_dict())
                _put_bundle_state(campaign_root, campaign, task, condition, record)
            except FLScientificRejection as error:
                record = {"fl": {"status": "rejected", "rejection": error.to_dict()}}
                _put_bundle_state(campaign_root, campaign, task, condition, record)
            except Exception as error:
                logger.debug("Task failed for %s", task["mpid"], exc_info=True)
                failures.append(_failure(stage, task, condition["temperature_K"], error))
                _record_failure(campaign_root, campaign, task, condition, stage, failures[-1])
    return {
        "stage": stage,
        "material_tasks": len(tasks),
        "completed_states": sum(len(task["conditions"]) for task in tasks) - len(failures),
        "failed_states": len(failures),
        "failures": failures,
    }


def run_shard(root: str | os.PathLike[str], stage: str, shard: int, shards: int) -> dict[str, Any]:
    """Run every material task of ``stage`` whose index is ``shard`` modulo ``shards``."""

    if shards < 1 or not 0 <= shard < shards:
        raise DatasetCampaignError("run-shard needs 0 <= shard < shards")
    count = manifest_count(root, stage)
    summary: dict[str, Any] = {
        "stage": stage,
        "shard": shard,
        "shards": shards,
        "material_tasks": 0,
        "completed_states": 0,
        "failed_states": 0,
        "failures": [],
    }
    for index in range(shard, count, shards):
        result = run_task(root, stage, index)
        for key in ("material_tasks", "completed_states", "failed_states", "failures"):
            summary[key] += result[key]
    return summary
