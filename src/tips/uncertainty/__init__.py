"""Calibrated intervals and the risk flag of ensemble predictions.

- :class:`IntervalCalibrator` turns the member spread into the half-width of a 68 % or 95 % interval
  (``calibrators.json``, fitted by :mod:`tips.fit.train.uq` and the level fits);
- :class:`DSPRiskModel` classifies structures that look like dynamically stabilized phases (``risk_model.npz``,
  fitted by :mod:`tips.fit.train.uq_risk`).
"""

from __future__ import annotations

from .intervals import (
    CALIBRATED_FIELDS,
    GAUSSIAN_Z,
    INTERVAL_LEVELS,
    TEACHER_GROUPS,
    IntervalCalibrator,
    calibrated_interval,
    chemistry_class,
    level_tag,
    load_calibrators,
    teacher_group,
)
from .risk import DEFAULT_FLAG_THRESHOLD, DSPRiskModel, _save_arrays, pooled_risk_features  # noqa: F401

__all__ = [
    "CALIBRATED_FIELDS",
    "DEFAULT_FLAG_THRESHOLD",
    "GAUSSIAN_Z",
    "INTERVAL_LEVELS",
    "TEACHER_GROUPS",
    "DSPRiskModel",
    "IntervalCalibrator",
    "calibrated_interval",
    "chemistry_class",
    "level_tag",
    "load_calibrators",
    "pooled_risk_features",
    "teacher_group",
]
