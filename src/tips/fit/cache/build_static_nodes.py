"""Static-node sidecar of a cache: relaxed nodes on the compression branch of every structure.

The QHA archive holds the energy, volume and pressure of every relaxed strain node (``relaxed_*`` in ``qha.bin``).
For each cached structure this keeps the center (zero strain) and the compressed nodes after it, up to the first one
that did not converge on the branch of the center, does not raise the pressure, or disagrees with the secant pressure
``-dE/dV`` of its step. The center is left out if its pressure is negative. The pressures, volumes and static
enthalpies ``E + P V - E_center`` go to OUTPUT/<chunk>/static_node_*.npy, and static_nodes.parquet has the node count
and the reason for the end of the run of each structure.

    python -m tips.fit.cache.build_static_nodes --cache-root CACHE --dataset ARCHIVE --output NEW [--workers N]
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from tips.fit.cache import node_sidecar
from tips.fit.cache.qha_source import EV_A3_PER_GPA, GPA_PER_EV_A3

RELAXED_ARRAYS = (
    "relaxed_linear_strain",
    "relaxed_volume_A3_per_atom",
    "relaxed_energy_ev_per_atom",
    "relaxed_static_pressure_GPa",
    "relaxed_in_center_connected_branch",
    "relaxed_phase_preserved",
    "relaxed_optimizer_converged",
)
DEFAULTS = {
    "maximum_pressure_GPa": 40.0,
    # The secant pressure of a step may leave the range of its two pressures by the larger of these, the second in
    # units of the pressure step.
    "secant_slack_GPa": 0.5,
    "secant_relative_slack": 0.25,
    # Structures whose center exceeds these keep no nodes. The mismatch is relative to the cached input volume.
    "maximum_center_pressure_GPa": 1.0,
    "maximum_volume_mismatch": 0.02,
}
ARRAYS = {
    "static_node_ptr": "per-structure offsets into the node arrays [structures + 1]",
    "static_node_pressure_GPa": "static (stress) pressure of the relaxed node",
    "static_node_volume_A3_per_atom": "volume per atom of the relaxed node",
    "static_node_enthalpy_eV_per_atom": "E + P V - E_center of the relaxed node, int_0^P V dP of the static isotherm",
}
NAMES = dict(zip(("pressure", "volume", "enthalpy"), list(ARRAYS)[1:], strict=True))
EMPTY = {name: np.zeros(0, dtype=np.float64) for name in NAMES}


def select_static_nodes(
    arrays: dict[str, np.ndarray],
    input_volume_A3_per_atom: float,
    *,
    maximum_pressure_GPa: float = DEFAULTS["maximum_pressure_GPa"],
    secant_slack_GPa: float = DEFAULTS["secant_slack_GPa"],
    secant_relative_slack: float = DEFAULTS["secant_relative_slack"],
    maximum_center_pressure_GPa: float = DEFAULTS["maximum_center_pressure_GPa"],
    maximum_volume_mismatch: float = DEFAULTS["maximum_volume_mismatch"],
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """The kept nodes (pressure, volume and enthalpy by rising pressure, the center first) and a record."""

    strain, volume, energy, pressure = (np.asarray(arrays[name], dtype=np.float64) for name in RELAXED_ARRAYS[:4])
    usable = (
        node_sidecar.relaxed_flags(arrays)
        & np.isfinite(volume)
        & np.isfinite(energy)
        & np.isfinite(pressure)
        & (volume > 0.0)
    )
    record: dict[str, object] = {
        "relaxed_nodes": int(strain.size),
        "nodes": 0,
        "compressed_nodes": 0,
        "center_pressure_GPa": math.nan,
        "maximum_pressure_GPa": math.nan,
        "stop": "",
    }
    center = node_sidecar.find_center(
        record,
        strain,
        volume,
        pressure,
        usable,
        input_volume_A3_per_atom,
        maximum_pressure_GPa=maximum_center_pressure_GPa,
        maximum_volume_mismatch=maximum_volume_mismatch,
        missing="no_center",
    )
    if center is None:
        return EMPTY, record
    order = np.argsort(volume, kind="stable")
    position = int(np.flatnonzero(order == center)[0])
    kept = [center]
    current = center
    record["stop"] = "branch_end"
    for index in order[:position][::-1]:
        index = int(index)
        if not usable[index]:
            record["stop"] = "unusable_node"
            break
        step = pressure[index] - pressure[current]
        if step <= 0.0:
            record["stop"] = "pressure_not_rising"
            break
        secant = (energy[index] - energy[current]) / (volume[current] - volume[index])
        secant *= GPA_PER_EV_A3
        slack = max(secant_slack_GPa, secant_relative_slack * step)
        if not pressure[current] - slack <= secant <= pressure[index] + slack:
            record["stop"] = "secant_mismatch"
            break
        if pressure[index] > maximum_pressure_GPa:
            record["stop"] = "pressure_cap"
            break
        kept.append(index)
        current = index
    if pressure[center] < 0.0:
        kept = kept[1:]
    nodes = np.asarray(kept, dtype=np.int64)
    selected = {
        "pressure": pressure[nodes],
        "volume": volume[nodes],
        "enthalpy": (
            energy[nodes] + pressure[nodes] * volume[nodes] * EV_A3_PER_GPA - energy[center]
        ),
    }
    record["nodes"] = int(nodes.size)
    record["compressed_nodes"] = int(len(kept) - (1 if kept and kept[0] == center else 0))
    record["maximum_pressure_GPa"] = float(pressure[nodes].max()) if nodes.size else math.nan
    return selected, record


def _select(
    job: Mapping[str, Any], descriptor: int, material_id: str, input_volume: float
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    offset, length = job["locations"][material_id]
    relaxed = node_sidecar.read_payload(descriptor, offset, length, RELAXED_ARRAYS)
    node_sidecar.require_arrays(relaxed, RELAXED_ARRAYS, offset)
    return select_static_nodes(relaxed, input_volume, **job["selection"])


def build_chunk(job: dict[str, Any]) -> list[dict[str, Any]]:
    absent = {"nodes": 0, "compressed_nodes": 0}
    return node_sidecar.build_chunk(job, _select, NAMES, EMPTY, "static_node_ptr", absent)


def main() -> None:
    arguments = node_sidecar.node_parser(__doc__, DEFAULTS).parse_args()
    node_sidecar.run(
        arguments,
        build_chunk,
        {name: float(getattr(arguments, name)) for name in DEFAULTS},
        table="static_nodes.parquet",
        counted=("structures_with_compressed_nodes", "compressed_nodes", 1),
        details={"arrays": ARRAYS},
    )


if __name__ == "__main__":
    main()
