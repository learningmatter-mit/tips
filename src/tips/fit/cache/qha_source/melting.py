"""Melting point at pressure from Lindemann's law, used to cap the temperatures of the QHA training queries."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import numpy.typing as npt

from .archive import QHAData, _node_log_mean_phonon_temperature
from .settings import GPA_PER_EV_A3

MELTING_PRESSURE_RATIO_BOUNDS = (0.5, 5.0)
# If the nodes do not bracket zero pressure, the end node is the zero-pressure reference when its static pressure is
# within this distance of zero (GPa).
MELTING_ZERO_PRESSURE_TOLERANCE_GPA = 3.0
# Draws of the tapered temperature sampling before it falls back to the cap.
MELTING_TAPER_PROPOSALS = 64


def melting_pressure_scaling(
    qha: QHAData,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None:
    """``(pressures, T_m(P) / T_m(0))`` on the label nodes in order of rising pressure, or None without a monotonic
    static isotherm through zero pressure.

    Lindemann's law gives ``T_m(V) / T_m(V0) = (V / V0)^(2/3) (theta(V) / theta(V0))^2``, with ``theta`` the log-mean
    phonon temperature of the node. ``V(P)`` follows from finite differences of the static energy. The ratio is clipped
    to MELTING_PRESSURE_RATIO_BOUNDS.
    """

    volume = np.asarray(qha.volume_A3_per_atom, dtype=np.float64)
    if volume.size < 3:
        return None
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        pressure = -np.gradient(qha.energy_eV_per_atom, volume) * GPA_PER_EV_A3
        log_theta = _node_log_mean_phonon_temperature(qha)
        log_volume = np.log(volume)
    if not (np.all(np.isfinite(pressure)) and np.all(np.isfinite(log_theta))):
        return None
    # Volumes rise along the nodes, so the pressures must fall. Keep the monotonic run around the node nearest zero
    # pressure.
    nearest = int(np.argmin(np.abs(pressure)))
    start = nearest
    while start > 0 and pressure[start - 1] > pressure[start]:
        start -= 1
    stop = nearest + 1
    while stop < volume.size and pressure[stop] < pressure[stop - 1]:
        stop += 1
    pressure, log_theta, log_volume = (
        values[start:stop][::-1] for values in (pressure, log_theta, log_volume)
    )
    if pressure.size < 2 or not (
        pressure[0] - MELTING_ZERO_PRESSURE_TOLERANCE_GPA
        <= 0.0
        <= pressure[-1] + MELTING_ZERO_PRESSURE_TOLERANCE_GPA
    ):
        return None
    zero_volume = float(np.interp(0.0, pressure, log_volume))
    zero_theta = float(np.interp(0.0, pressure, log_theta))
    ratio = np.exp(2.0 / 3.0 * (log_volume - zero_volume) + 2.0 * (log_theta - zero_theta))
    return pressure, np.clip(ratio, *MELTING_PRESSURE_RATIO_BOUNDS)


def cache_melting_points(cache_root: str | os.PathLike[str]) -> dict[str, float]:
    """Finite, positive melting estimates (K) of the cached materials (``melting_point_K`` of the chunks)."""

    root = Path(cache_root)
    with (root / "manifest.json").open(encoding="utf-8") as handle:
        chunks = [str(entry["path"]) for entry in json.load(handle)["chunks"]]
    melting: dict[str, float] = {}
    for chunk in chunks:
        identifiers = np.load(root / chunk / "material_ids.npy", allow_pickle=False)
        values = np.load(root / chunk / "melting_point_K.npy", allow_pickle=False)
        for material, value in zip(identifiers.tolist(), values.tolist(), strict=True):
            if math.isfinite(value) and value > 0.0:
                melting[str(material)] = float(value)
    return melting
