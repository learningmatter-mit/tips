"""Choose the temperatures, pressures, and warm-start structures of a campaign's states."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .campaign_settings import (
    DEFAULT_MELTING_POINT_OFFSET_K,
    DEFAULT_TEMPERATURE_COUNT,
    DEFAULT_TEMPERATURE_MINIMUM_K,
    DatasetCampaignError,
    _positive,
)
from .fl_thermodynamics import GPA_ANGSTROM3_TO_EV


def _strain_label(strain: float) -> str:
    """Label of a strained structure in the QHA dataset, resolved to 1e-4."""

    if abs(strain) < 5.0e-8:
        return "center_second"
    sign = "p" if strain > 0.0 else "m"
    return f"forward_strain_{sign}{round(abs(strain) * 10_000.0):04d}_second"


def _pressure_label(pressure_GPa: float) -> str:
    return f"center_p{round(pressure_GPa * 1000.0):06d}MPa"


def _center_warm_start(pressure_GPa: float, source: str) -> dict[str, Any]:
    """Start from the relaxed center, or from the center relaxed at the state pressure."""

    if not pressure_GPa:
        return {"source": source, "selected_linear_strain": 0.0, "selected_structure_label": "center_second"}
    return {
        "source": f"{source}-at-pressure",
        "selected_linear_strain": None,
        "selected_reference_pressure_GPa": pressure_GPa,
        "selected_structure_label": _pressure_label(pressure_GPa),
    }


def _warm_start(
    qha: Mapping[str, np.ndarray] | None, temperature_K: float, pressure_GPa: float = 0.0
) -> dict[str, Any]:
    """Choose the strain that minimizes the QHA free energy F(V, T) + PV at the nearest grid temperature.

    Without a QHA fit, or with the minimum at the edge of the strain grid, the state starts from the center.
    """

    if qha is None:
        return {
            "qha_temperature_K": None,
            "qha_discrete_minimum_linear_strain": None,
            **_center_warm_start(pressure_GPa, "relaxed-center"),
        }
    temperatures = np.asarray(qha["temperatures_K"], dtype=np.float64)
    strains = np.asarray(qha["linear_strain"], dtype=np.float64)
    temperature_index = int(np.argmin(np.abs(temperatures - temperature_K)))
    free_energy = np.asarray(qha["energy_ev_per_atom"], dtype=np.float64) + np.asarray(
        qha["free_energy_ev_per_atom"][temperature_index], dtype=np.float64
    )
    if pressure_GPa:
        volume = np.asarray(qha["volume_A3_per_atom"], dtype=np.float64)
        free_energy = free_energy + pressure_GPa * GPA_ANGSTROM3_TO_EV * volume
    if free_energy.shape != strains.shape or not np.isfinite(free_energy).any():
        raise DatasetCampaignError("QHA free-energy row is incompatible with its strain grid")
    minimum = int(np.nanargmin(free_energy))
    strain = float(strains[minimum])
    if minimum in {0, len(strains) - 1}:
        selected = _center_warm_start(pressure_GPa, "qha-boundary-fallback-center")
    else:
        selected = {
            "source": "qha",
            "selected_linear_strain": strain,
            "selected_structure_label": _strain_label(strain),
        }
    return {
        "qha_temperature_K": float(temperatures[temperature_index]),
        "qha_discrete_minimum_linear_strain": strain,
        **selected,
    }


def _reduced_formula(composition: str) -> str:
    """Reduced formula of a composition such as ``Al1 Co3 C1``, elements sorted."""

    counts: dict[str, int] = {}
    for element, count in re.findall(r"([A-Z][a-z]?)(\d*)", str(composition)):
        counts[element] = counts.get(element, 0) + int(count or 1)
    if not counts:
        raise DatasetCampaignError(f"cannot parse composition {composition!r}")
    divisor = math.gcd(*counts.values())
    return "".join(
        element + (str(count // divisor) if count // divisor > 1 else "") for element, count in sorted(counts.items())
    )


def _draw_label(row: Mapping[str, Any], seed_by_formula: bool) -> str:
    return _reduced_formula(str(row["composition"])) if seed_by_formula else str(row["mpid"])


def _formula_shard(formula: str, count: int) -> int:
    return int(hashlib.sha256(formula.encode("utf-8")).hexdigest(), 16) % count


def _pressure_values(
    row: Mapping[str, Any],
    count: int,
    pressure_range_GPa: Sequence[float],
    base_seed: int,
    *,
    seed_by_formula: bool = False,
) -> tuple[float, ...]:
    """Draw one stratified pressure per state, randomly paired with sorted temperatures."""

    lower, upper = (float(value) for value in pressure_range_GPa)
    edges = np.linspace(lower, upper, count + 1, dtype=np.float64)
    label = _draw_label(row, seed_by_formula)
    seed = np.random.SeedSequence([base_seed, *label.encode("utf-8")], spawn_key=(1,))
    random = np.random.Generator(np.random.PCG64(seed))
    values = edges[:-1] + random.random(count) * np.diff(edges)
    return tuple(round(float(value), 3) for value in values[random.permutation(count)])


def _temperature_values(
    row: Mapping[str, Any],
    *,
    temperatures_K: Sequence[float] | None,
    temperature_fractions: Sequence[float] | None,
    base_seed: int,
    melting_point_factor: float | None = None,
    seed_by_formula: bool = False,
) -> tuple[float, ...]:
    """Sorted temperatures of a material: given, given as fractions of Tm, or one draw per stratum."""

    if temperatures_K is not None:
        values = tuple(_positive(value, "temperature") for value in temperatures_K)
    else:
        melting = _positive(row.get("melting_point_value"), "melting_point_value")
        if temperature_fractions is not None:
            values = tuple(melting * _positive(value, "temperature_fraction") for value in temperature_fractions)
        else:
            if melting_point_factor is None:
                upper = melting + DEFAULT_MELTING_POINT_OFFSET_K
            else:
                upper = melting * melting_point_factor
            edges = np.linspace(DEFAULT_TEMPERATURE_MINIMUM_K, upper, DEFAULT_TEMPERATURE_COUNT + 1, dtype=np.float64)
            label = _draw_label(row, seed_by_formula)
            seed = np.random.SeedSequence([base_seed, *label.encode("utf-8")])
            random = np.random.Generator(np.random.PCG64(seed)).random(DEFAULT_TEMPERATURE_COUNT)
            values = tuple((edges[:-1] + random * np.diff(edges)).tolist())
    if len(values) == 0 or len({round(value, 9) for value in values}) != len(values):
        raise DatasetCampaignError("temperature grid must be nonempty and unique")
    return tuple(sorted(values))


def load_state_list(
    path: str | os.PathLike[str],
) -> tuple[dict[str, list[tuple[float, float | None]]], dict[str, Any]]:
    """Read explicit states: the (T, P) pairs of each material, and a summary that identifies the file.

    Each JSON line holds ``mpid``, ``temperature_K``, and either on every line or on none
    ``pressure_GPa``. The temperatures of a material must differ in millikelvin, the resolution of
    the state directories.
    """

    source = Path(path).expanduser().resolve(strict=True)
    payload = source.read_bytes()
    states: dict[str, list[tuple[float, float | None]]] = {}
    pressures: list[float | None] = []
    for number, line in enumerate(payload.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
            mpid = str(entry["mpid"])
            temperature = _positive(entry["temperature_K"], "temperature_K")
        except (json.JSONDecodeError, KeyError, TypeError) as error:
            raise DatasetCampaignError(f"invalid state-list line {number}: {source}") from error
        pressure = entry.get("pressure_GPa")
        if pressure is not None:
            pressure = float(pressure)
            if not math.isfinite(pressure) or pressure < 0.0:
                raise DatasetCampaignError(f"state-list line {number}: pressure must be >= 0")
        pressures.append(pressure)
        states.setdefault(mpid, []).append((temperature, pressure))
    if not states:
        raise DatasetCampaignError(f"state list is empty: {source}")
    with_pressure = pressures[0] is not None
    if any((pressure is not None) != with_pressure for pressure in pressures):
        raise DatasetCampaignError("give pressure_GPa on every state-list line or on none")
    for mpid, entries in states.items():
        if len({round(temperature * 1000.0) for temperature, _ in entries}) != len(entries):
            raise DatasetCampaignError(f"state list repeats a temperature of {mpid}")
        entries.sort()
    summary: dict[str, Any] = {
        "path": str(source),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "materials": len(states),
        "states": len(pressures),
        "pressure": with_pressure,
    }
    if with_pressure:
        summary["minimum_GPa"] = min(pressures)
        summary["maximum_GPa"] = max(pressures)
    return states, summary


@dataclass(frozen=True)
class StateSampling:
    """How a campaign chooses the (T, P) states of each material."""

    base_seed: int
    temperatures_K: Sequence[float] | None = None
    temperature_fractions: Sequence[float] | None = None
    melting_point_factor: float | None = None
    pressure_range_GPa: Sequence[float] | None = None
    seed_by_formula: bool = False
    # States and summary of load_state_list, which replace all sampling.
    listed: Mapping[str, Sequence[tuple[float, float | None]]] | None = None
    listed_summary: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.melting_point_factor is not None:
            object.__setattr__(
                self, "melting_point_factor", _positive(self.melting_point_factor, "melting_point_factor")
            )
        if self.pressure_range_GPa is not None:
            try:
                lower, upper = (float(value) for value in self.pressure_range_GPa)
            except (TypeError, ValueError) as error:
                raise DatasetCampaignError("pressure_range_GPa must be two numbers") from error
            if not 0.0 <= lower < upper < math.inf:
                raise DatasetCampaignError("pressure_range_GPa must satisfy 0 <= minimum < maximum")
            object.__setattr__(self, "pressure_range_GPa", (lower, upper))

    @property
    def draws_temperatures(self) -> bool:
        """Whether temperatures are drawn between 100 K and a bound set by the melting point."""

        return self.temperatures_K is None and self.temperature_fractions is None and self.listed is None

    @property
    def samples_pressure(self) -> bool:
        return self.pressure_range_GPa is not None or bool(self.listed_summary and self.listed_summary["pressure"])

    def includes(self, row: Mapping[str, Any]) -> bool:
        """Whether a material has states. A range scaled by Tm needs Tm above its lower bound."""

        if self.listed is not None:
            return str(row["mpid"]) in self.listed
        if self.melting_point_factor is None or not self.draws_temperatures:
            return True
        return float(row["melting_point_value"]) > DEFAULT_TEMPERATURE_MINIMUM_K

    def states(self, row: Mapping[str, Any]) -> list[tuple[float, float]]:
        """(temperature in K, pressure in GPa) of each state of a dataset row."""

        if self.listed is not None:
            return [(temperature, pressure or 0.0) for temperature, pressure in self.listed[str(row["mpid"])]]
        temperatures = _temperature_values(
            row,
            temperatures_K=self.temperatures_K,
            temperature_fractions=self.temperature_fractions,
            base_seed=self.base_seed,
            melting_point_factor=self.melting_point_factor,
            seed_by_formula=self.seed_by_formula,
        )
        if self.pressure_range_GPa is None:
            return [(temperature, 0.0) for temperature in temperatures]
        pressures = _pressure_values(
            row, len(temperatures), self.pressure_range_GPa, self.base_seed, seed_by_formula=self.seed_by_formula
        )
        return list(zip(temperatures, pressures, strict=True))

    def record(self) -> dict[str, Any]:
        """Entries of the campaign's ``selection`` record."""

        seed_key = "base_seed + reduced formula" if self.seed_by_formula else "base_seed + mpid"
        fractions = self.temperature_fractions
        selection: dict[str, Any] = {
            "temperatures_K": None if self.temperatures_K is None else list(self.temperatures_K),
            "temperature_fractions": None if fractions is None else list(fractions),
            "temperature_sampling": None,
        }
        if self.draws_temperatures:
            if self.melting_point_factor is None:
                upper = {"melting_point_offset_K": DEFAULT_MELTING_POINT_OFFSET_K}
            else:
                upper = {
                    "melting_point_factor": self.melting_point_factor,
                    "excluded": "melting point at or below minimum_K",
                }
            selection["temperature_sampling"] = {
                "mode": "stratified-random",
                "count": DEFAULT_TEMPERATURE_COUNT,
                "minimum_K": DEFAULT_TEMPERATURE_MINIMUM_K,
                **upper,
                "seed_key": seed_key,
            }
        # tips.labels.md.assemble labels a campaign with pressure sampling "sampled-pressure".
        if self.pressure_range_GPa is not None:
            selection["pressure_sampling"] = {
                "mode": "stratified-random-randomly-paired-with-temperature",
                "minimum_GPa": self.pressure_range_GPa[0],
                "maximum_GPa": self.pressure_range_GPa[1],
                "resolution_GPa": 0.001,
                "seed_key": f"{seed_key}, spawn key 1",
            }
        if self.listed_summary is not None:
            summary = self.listed_summary
            selection["state_list"] = {key: summary[key] for key in ("path", "sha256", "materials", "states")}
            if summary["pressure"]:
                selection["pressure_sampling"] = {
                    "mode": "explicit-state-list",
                    "minimum_GPa": summary["minimum_GPa"],
                    "maximum_GPa": summary["maximum_GPa"],
                }
        return selection

    def state_count(self, materials: int) -> int:
        """Number of states of a campaign with this many materials."""

        if self.listed_summary is not None:
            return int(self.listed_summary["states"])
        given = self.temperatures_K if self.temperatures_K is not None else self.temperature_fractions
        return materials * (DEFAULT_TEMPERATURE_COUNT if given is None else len(given))
