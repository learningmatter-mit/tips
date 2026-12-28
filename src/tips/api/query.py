"""The arguments of ``predict``: properties, statistics, level of theory and the temperature-pressure grid."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Literal

import numpy as np

from ..model import QUERY_MODE_EXPERIMENTAL, ThermoModel

PropertyName = Literal[
    "gibbs_free_energy",
    "volume",
    "entropy",
    "heat_capacity_cp",
    "bulk_modulus",
    "thermal_expansion",
]
ALL_PROPERTIES: tuple[PropertyName, ...] = (
    "gibbs_free_energy",
    "volume",
    "entropy",
    "heat_capacity_cp",
    "bulk_modulus",
    "thermal_expansion",
)
# Statistics and the query mode of ThermoModel. "quantum" and "classical" add the learned anharmonic term to the
# harmonic statistics. "quantum_harmonic" corresponds to quasi-harmonic (QHA) labels, "classical" to classical MD.
StatisticsName = Literal["quantum_harmonic", "classical_harmonic", "classical", "quantum"]
STATISTICS: dict[str, int] = {
    "quantum_harmonic": 0,
    "classical_harmonic": 1,
    "classical": 2,
    "quantum": 3,
}
DEFAULT_STATISTICS: StatisticsName = "quantum_harmonic"
# Levels of theory. "pbe": the base model, trained on free energies of the UMA potential. "r2scan": r2SCAN corrections
# on the base model. "experimental": corrections fitted to measured thermochemistry on the r2SCAN level, for "quantum"
# statistics only.
LevelName = Literal["pbe", "r2scan", "experimental"]
LEVELS: tuple[LevelName, ...] = ("pbe", "r2scan", "experimental")
DEFAULT_LEVEL: LevelName = "pbe"


def _as_grid(value: float | Sequence[float] | np.ndarray, *, name: str, maximum: float) -> np.ndarray:
    """``value`` as a float32 vector, checked against the trained range ``[0, maximum]``."""

    array = np.asarray(value, dtype=np.float32).reshape(-1)
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain at least one finite value")
    if array.min() < 0.0 or array.max() > maximum:
        raise ValueError(f"{name} lies outside the trained range [0, {maximum:g}]")
    return array


def _normalize_properties(
    properties: Literal["all"] | PropertyName | Iterable[PropertyName],
) -> frozenset[PropertyName]:
    """The requested properties as a set. The Gibbs free energy is always included."""

    if properties == "all":
        return frozenset(ALL_PROPERTIES)
    requested = frozenset((properties,) if isinstance(properties, str) else properties)
    unknown = requested.difference(ALL_PROPERTIES)
    if unknown:
        raise ValueError(f"unknown thermodynamic properties: {sorted(unknown)}")
    return requested.union(("gibbs_free_energy",))


def _query(
    statistics: StatisticsName | int | None, level: LevelName, models: Sequence[ThermoModel]
) -> tuple[str, str, int]:
    """The statistics name, level name and query mode of a request that every model in ``models`` supports.

    ``statistics`` may be a query mode. None selects "quantum" at level "experimental", else DEFAULT_STATISTICS."""

    if isinstance(statistics, (int, np.integer)) and not isinstance(statistics, bool):
        names = {mode: name for name, mode in STATISTICS.items()}
        if int(statistics) not in names:
            raise ValueError(f"query mode must be one of {sorted(names)}, got {statistics}")
        statistics = names[int(statistics)]
    elif statistics is not None and statistics not in STATISTICS:
        raise ValueError(f"statistics must be one of {sorted(STATISTICS)}, got {statistics!r}")
    if level not in LEVELS:
        raise ValueError(f"level must be one of {list(LEVELS)}, got {level!r}")
    if statistics is None:
        statistics = "quantum" if level == "experimental" else DEFAULT_STATISTICS
    if level == "experimental" and statistics != "quantum":
        raise ValueError(f"the level 'experimental' has statistics 'quantum' only, got {statistics!r}")
    mode = QUERY_MODE_EXPERIMENTAL if level == "experimental" else STATISTICS[statistics]
    for model in models:
        if level not in model.config.levels:
            needs = "an experimental adapter" if level == "experimental" else f"an {level} overlay"
            raise ValueError(
                f"this model has no {level!r} level (levels {list(model.config.levels)}): it needs {needs}"
            )
        try:
            model.head.mode_settings(mode)
        except ValueError as error:
            raise ValueError(f"this model has no {statistics!r} statistics: {error}") from error
    return statistics, level, mode
