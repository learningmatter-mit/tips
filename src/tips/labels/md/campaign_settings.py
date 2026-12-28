"""Settings, defaults, and stage timesteps of a Frenkel-Ladd campaign."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import asdict
from typing import Any

from .fl_config import ConfigurationError, _positive_float
from .fl_config import _positive_int as _positive_integer
from .relaxation import RelaxationSettings

CAMPAIGN_FORMAT = "microuma-frenkel-ladd-dataset"

DEFAULT_TEMPERATURE_COUNT = 5
DEFAULT_TEMPERATURE_MINIMUM_K = 100.0
DEFAULT_MELTING_POINT_OFFSET_K = 500.0
DEFAULT_MAXIMUM_SUPERCELL_ATOMS = 2400
DEFAULT_NPT_GATE_SETTINGS = {
    "maximum_volume_block_difference_fraction": 0.005,
    "maximum_strain_block_difference": 2.0e-3,
    "maximum_mean_site_displacement_A": 0.3,
}
# The calibration tolerates a few atoms just past the NPT mean-site limit, because sampling noise
# alone can move them there in a short window.
DEFAULT_FL_GATE_SETTINGS = {
    "maximum_dissipation_meV_per_atom": 2.0,
    "calibration_tolerated_shifted_atoms": 2,
    "calibration_tolerated_mean_site_displacement_A": 0.35,
}


class DatasetCampaignError(RuntimeError):
    """An inconsistent campaign, task, or setting."""


def _default_pre_npt_relaxation() -> dict[str, Any]:
    settings = asdict(RelaxationSettings())
    settings.pop("symmetry_symprec_A")
    return {"enabled": True, "symmetry_tolerance": "spring-group-selection", **settings}


def _npt_gate_settings(campaign: Mapping[str, Any]) -> dict[str, float]:
    configured = campaign["settings"]["npt_gate"]
    return {name: float(configured[name]) for name in DEFAULT_NPT_GATE_SETTINGS}


def _calibration_tolerance(campaign: Mapping[str, Any]) -> dict[str, Any]:
    """Shifted-atom tolerance of the spring calibration, empty if the FL gate sets none."""

    configured = campaign["settings"].get("fl_gate") or {}
    atoms = int(configured.get("calibration_tolerated_shifted_atoms", 0))
    if not atoms:
        return {}
    displacement = float(configured["calibration_tolerated_mean_site_displacement_A"])
    return {"tolerated_shifted_atoms": atoms, "tolerated_mean_site_displacement_A": displacement}


def _positive(value: Any, name: str) -> float:
    try:
        return _positive_float(value, name)
    except ConfigurationError as error:
        raise DatasetCampaignError(str(error)) from error


def _positive_int(value: Any, name: str) -> int:
    try:
        return _positive_integer(value, name)
    except ConfigurationError as error:
        raise DatasetCampaignError(str(error)) from error


def _steps(duration_ps: float, timestep_fs: float) -> int:
    """Number of timesteps in a duration, which must be a whole number."""

    value = duration_ps * 1000.0 / timestep_fs
    rounded = round(value)
    if not math.isclose(value, rounded, rel_tol=0.0, abs_tol=1.0e-9):
        raise DatasetCampaignError("duration must contain an integer number of timesteps")
    return int(rounded)


def _contains_hydrogen(task: Mapping[str, Any]) -> bool:
    return "H" in re.findall(r"([A-Z][a-z]?)\d*", str(task["composition"]))


def _stage_timestep_fs(settings: Mapping[str, Any], stage: str, *, hydrogen: bool = False) -> float:
    """Timestep of the ``npt`` or ``fl`` stage, capped for materials with hydrogen."""

    timestep = float(settings["timestep_fs"])
    if stage == "npt":
        timestep = float(settings.get("npt_timestep_fs", timestep))
    cap = settings.get("hydrogen_timestep_fs")
    if hydrogen and cap is not None:
        timestep = min(timestep, float(cap))
    return timestep


def _stage_sample_stride(settings: Mapping[str, Any], timestep_fs: float) -> int:
    """Sample stride with the configured spacing in time, so that site blocks last 1 ps."""

    spacing_fs = int(settings["npt_sample_stride"]) * float(settings["timestep_fs"])
    return _steps(spacing_fs / 1000.0, timestep_fs)


def _validate_stage_timesteps(settings: Mapping[str, Any]) -> None:
    """Check that every duration is a whole number of steps at every stage timestep."""

    durations = (
        "npt_equilibration_ps",
        "npt_sampling_ps",
        "calibration_equilibration_ps",
        "calibration_sampling_ps",
        "endpoint_equilibration_ps",
        "switching_ps",
    )
    for hydrogen in (False, True):
        for stage in ("npt", "fl"):
            timestep = _stage_timestep_fs(settings, stage, hydrogen=hydrogen)
            _stage_sample_stride(settings, timestep)
            for key in durations:
                _steps(float(settings[key]), timestep)
