"""Spectral-node sidecar of a cache: harmonic phonon moments of the stable nodes of every structure.

The QHA archive holds the phonon moments and harmonic tables of every analyzed strain node (``all_*`` in ``qha.bin``).
For each cached structure this keeps the center (zero strain) and the runs of compressed and expanded nodes next to
it, up to the first node that is not stable with a complete set of modes, did not converge on the branch of the
center, does not change the pressure in the expected direction, or leaves the pressure range. The pressure, volume,
moments and entropy at SPECTRAL_TEMPERATURES_K of these nodes go to OUTPUT/<chunk>/spectral_node_*.npy, and
spectral_nodes.parquet has the node counts of each structure.

    python -m tips.fit.cache.build_spectral_nodes --cache-root CACHE --dataset ARCHIVE --output NEW [--workers N]
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from tips.data import SPECTRAL_TEMPERATURES_K
from tips.fit.cache import node_sidecar

STABLE_NODE_CLASS = 1
NODE_ARRAYS = (
    "all_linear_strain",
    "all_volume_A3_per_atom",
    "all_static_pressure_GPa",
    "all_node_class",
    "all_zero_point_energy_ev_per_atom",
    "all_integrated_mode_count_per_atom",
    "all_log_mode_energy_sum_per_atom",
    "all_mean_square_mode_energy_ev2",
    "all_entropy_ev_per_atom_K",
    "temperatures_K",
)
RELAXED_ARRAYS = (
    "relaxed_linear_strain",
    "relaxed_in_center_connected_branch",
    "relaxed_phase_preserved",
    "relaxed_optimizer_converged",
)
DEFAULTS = {
    "maximum_pressure_GPa": 45.0,
    "minimum_pressure_GPa": -5.0,
    # Structures whose center exceeds these keep no nodes. The mismatch is relative to the cached input volume.
    "maximum_center_pressure_GPa": 1.0,
    "maximum_volume_mismatch": 0.02,
    # Largest deviation of the integrated modes per atom from 3.
    "mode_count_tolerance": 1.0e-3,
}
ARRAYS = {
    "spectral_node_ptr": "per-structure offsets into the node arrays [structures + 1]",
    "spectral_node_pressure_GPa": "static (stress) pressure of the node",
    "spectral_node_volume_A3_per_atom": "volume per atom of the node",
    "spectral_node_center": "the zero-strain (relaxed input) node",
    "spectral_node_log_energy": "<ln(hbar w / eV)> over the node's modes",
    "spectral_node_mean_energy_eV": "<hbar w> = 2 ZPE / modes per atom",
    "spectral_node_square_energy_eV2": "<(hbar w)^2> over the node's modes",
    "spectral_node_entropy_eV_per_atom_K": "fixed-volume harmonic entropy at temperatures_K [nodes, temperatures]",
}
FIELDS = ("pressure", "volume", "center", "log_energy", "mean_energy", "square_energy", "entropy")
NAMES = dict(zip(FIELDS, list(ARRAYS)[1:], strict=True))
EMPTY = {
    **{name: np.zeros(0, dtype=np.float64) for name in FIELDS},
    "center": np.zeros(0, dtype=np.bool_),
    "entropy": np.zeros((0, len(SPECTRAL_TEMPERATURES_K)), dtype=np.float64),
}


def select_spectral_nodes(
    arrays: dict[str, np.ndarray],
    input_volume_A3_per_atom: float,
    *,
    maximum_pressure_GPa: float = DEFAULTS["maximum_pressure_GPa"],
    minimum_pressure_GPa: float = DEFAULTS["minimum_pressure_GPa"],
    maximum_center_pressure_GPa: float = DEFAULTS["maximum_center_pressure_GPa"],
    maximum_volume_mismatch: float = DEFAULTS["maximum_volume_mismatch"],
    mode_count_tolerance: float = DEFAULTS["mode_count_tolerance"],
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """The kept nodes by falling volume, and a record."""

    strain = np.asarray(arrays["all_linear_strain"], dtype=np.float64)
    volume = np.asarray(arrays["all_volume_A3_per_atom"], dtype=np.float64)
    pressure = np.asarray(arrays["all_static_pressure_GPa"], dtype=np.float64)
    count = np.asarray(arrays["all_integrated_mode_count_per_atom"], dtype=np.float64)
    log_sum = np.asarray(arrays["all_log_mode_energy_sum_per_atom"], dtype=np.float64)
    square = np.asarray(arrays["all_mean_square_mode_energy_ev2"], dtype=np.float64)
    zero_point = np.asarray(arrays["all_zero_point_energy_ev_per_atom"], dtype=np.float64)
    entropy_table = np.asarray(arrays["all_entropy_ev_per_atom_K"], dtype=np.float64)
    temperatures = np.asarray(arrays["temperatures_K"], dtype=np.float64)
    record: dict[str, object] = {
        "analysed_nodes": int(strain.size),
        "nodes": 0,
        "compressed_nodes": 0,
        "expanded_nodes": 0,
        "center_pressure_GPa": math.nan,
        "minimum_pressure_GPa": math.nan,
        "maximum_pressure_GPa": math.nan,
        "stop": "",
    }
    # The analyzed nodes are a subset of the relaxed ones.
    relaxed_strain = np.asarray(arrays["relaxed_linear_strain"], dtype=np.float64)
    flags = node_sidecar.relaxed_flags(arrays)
    relaxed_ok = np.zeros(strain.size, dtype=bool)
    for index, value in enumerate(strain):
        match = np.flatnonzero(np.abs(relaxed_strain - value) < 1.0e-9)
        relaxed_ok[index] = match.size == 1 and bool(flags[match[0]])
    with np.errstate(invalid="ignore", divide="ignore"):
        usable = (
            (np.asarray(arrays["all_node_class"]) == STABLE_NODE_CLASS)
            & relaxed_ok
            & np.isfinite(volume)
            & (volume > 0.0)
            & np.isfinite(pressure)
            & np.isfinite(log_sum)
            & np.isfinite(square)
            & (square > 0.0)
            & np.isfinite(zero_point)
            & (zero_point > 0.0)
            & (np.abs(count - 3.0) <= mode_count_tolerance)
        )
    center = node_sidecar.find_center(
        record,
        strain,
        volume,
        pressure,
        usable,
        input_volume_A3_per_atom,
        maximum_pressure_GPa=maximum_center_pressure_GPa,
        maximum_volume_mismatch=maximum_volume_mismatch,
        missing="no_stable_center",
    )
    if center is None:
        return EMPTY, record
    order = np.argsort(volume, kind="stable")
    position = int(np.flatnonzero(order == center)[0])

    def walk(indices: np.ndarray, rising: bool) -> list[int]:
        kept: list[int] = []
        current = center
        for index in indices:
            index = int(index)
            if not usable[index]:
                break
            step = pressure[index] - pressure[current]
            if (step <= 0.0) if rising else (step >= 0.0):
                break
            if not minimum_pressure_GPa <= pressure[index] <= maximum_pressure_GPa:
                break
            kept.append(index)
            current = index
        return kept

    compressed = walk(order[:position][::-1], rising=True)
    expanded = walk(order[position + 1 :], rising=False)
    nodes = np.asarray([*expanded[::-1], center, *compressed], dtype=np.int64)
    columns = [int(np.argmin(np.abs(temperatures - value))) for value in SPECTRAL_TEMPERATURES_K]
    if not np.allclose(temperatures[columns], SPECTRAL_TEMPERATURES_K, atol=1.0e-6):
        raise ValueError("the entropy table lacks a spectral temperature")
    selected = {
        "pressure": pressure[nodes],
        "volume": volume[nodes],
        "center": nodes == center,
        "log_energy": log_sum[nodes] / count[nodes],
        "mean_energy": 2.0 * zero_point[nodes] / count[nodes],
        "square_energy": square[nodes],
        "entropy": entropy_table[np.ix_(columns, nodes)].T.copy(),
    }
    record.update(
        nodes=int(nodes.size),
        compressed_nodes=len(compressed),
        expanded_nodes=len(expanded),
        minimum_pressure_GPa=float(pressure[nodes].min()),
        maximum_pressure_GPa=float(pressure[nodes].max()),
        stop="ok",
    )
    return selected, record


def _select(
    job: Mapping[str, Any], descriptor: int, material_id: str, input_volume: float
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    names = NODE_ARRAYS + RELAXED_ARRAYS
    offset, length = job["locations"][material_id]
    arrays = node_sidecar.read_payload(descriptor, offset, length, names)
    if "temperatures_K" not in arrays:
        return EMPTY, {"nodes": 0, "compressed_nodes": 0, "expanded_nodes": 0, "stop": "no_thermal"}
    node_sidecar.require_arrays(arrays, names, offset)
    return select_spectral_nodes(arrays, input_volume, **job["selection"])


def build_chunk(job: dict[str, Any]) -> list[dict[str, Any]]:
    absent = {"nodes": 0, "compressed_nodes": 0, "expanded_nodes": 0}
    return node_sidecar.build_chunk(job, _select, NAMES, EMPTY, "spectral_node_ptr", absent)


def main() -> None:
    arguments = node_sidecar.node_parser(__doc__, DEFAULTS).parse_args()
    node_sidecar.run(
        arguments,
        build_chunk,
        {name: float(getattr(arguments, name)) for name in DEFAULTS},
        table="spectral_nodes.parquet",
        counted=("structures_with_several_nodes", "nodes", 2),
        details={"temperatures_K": list(SPECTRAL_TEMPERATURES_K), "arrays": ARRAYS},
    )


if __name__ == "__main__":
    main()
