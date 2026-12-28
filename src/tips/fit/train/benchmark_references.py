"""The measured phase transitions of the benchmark.

A table (the dataset experimental/transitions, docs/experimental_data.md) lists for each transition the phases stable
below and above it with their Materials Project ids, the measured temperature or pressure, its source, confidence levels
for the value and for the assignment of the phases to structures, and a flag where PBE-level UMA is expected to fail for
lack of magnetism or strong correlation.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import pandas as pd

from tips.fit import catalog
from tips.fit.train.benchmark_data import formula_key, parse_formula

KINDS = ("temperature", "pressure")
CONFIDENCE = ("high", "medium", "low")
REQUIRED = (
    "id",
    "formula",
    "kind",
    "low",
    "high",
    "transition_type",
    "source",
    "value_confidence",
    "mapping_confidence",
    "pbe_failure_expected",
)
PHASE_FIELDS = ("name", "structure", "spacegroup", "mp_id")


def default_table() -> Path:
    """The dataset experimental/transitions."""

    return catalog.at("experimental/transitions")


def file_digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_transitions(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The validated table, one row per transition, and its header fields.  The phase fields have the suffixes ``_low``
    and ``_high``."""

    import yaml

    document = yaml.safe_load(Path(path).read_text())
    if not isinstance(document, dict) or not isinstance(document.get("transitions"), list):
        raise TypeError(f"{path}: expected a mapping with a 'transitions' list")
    header = {k: v for k, v in document.items() if k != "transitions"}
    rows, seen = [], set()
    for number, entry in enumerate(document["transitions"]):
        where = f"{path}: transition {number} ({entry.get('id', '?') if isinstance(entry, dict) else '?'})"
        if not isinstance(entry, dict):
            raise TypeError(f"{where}: not a mapping")
        missing = [field for field in REQUIRED if field not in entry]
        if missing:
            raise ValueError(f"{where}: missing {missing}")
        if entry["id"] in seen:
            raise ValueError(f"{where}: duplicate id")
        seen.add(entry["id"])
        if entry["kind"] not in KINDS:
            raise ValueError(f"{where}: kind must be one of {KINDS}")
        for field in ("value_confidence", "mapping_confidence"):
            if entry[field] not in CONFIDENCE:
                raise ValueError(f"{where}: {field} must be one of {CONFIDENCE}")
        if not isinstance(entry["pbe_failure_expected"], bool):
            raise TypeError(f"{where}: pbe_failure_expected must be true or false")
        if entry["pbe_failure_expected"] and not entry.get("failure_reason"):
            raise ValueError(f"{where}: a flagged failure needs failure_reason")
        temperature = float(entry.get("T_K", 300.0 if entry["kind"] == "pressure" else math.nan))
        pressure = float(entry.get("P_GPa", 0.0))
        if not (math.isfinite(temperature) and 0.0 < temperature <= 4000.0):
            raise ValueError(f"{where}: T_K must lie in (0, 4000]")
        if not (math.isfinite(pressure) and 0.0 <= pressure <= 40.0):
            raise ValueError(f"{where}: P_GPa must lie in [0, 40] (the model's pressure domain)")
        row = {
            "id": str(entry["id"]),
            "formula": str(entry["formula"]),
            "formula_key": formula_key(parse_formula(entry["formula"])),
            "kind": entry["kind"],
            "T_exp_K": temperature,
            "P_exp_GPa": pressure,
            "uncertainty": float(entry.get("uncertainty", math.nan)),
            "transition_type": str(entry["transition_type"]),
            "source": " ".join(str(entry["source"]).split()),
            "value_confidence": entry["value_confidence"],
            "mapping_confidence": entry["mapping_confidence"],
            "pbe_failure_expected": bool(entry["pbe_failure_expected"]),
            "failure_reason": " ".join(str(entry.get("failure_reason") or "").split()),
            "notes": " ".join(str(entry.get("notes") or "").split()),
        }
        for side in ("low", "high"):
            phase = entry[side]
            if not isinstance(phase, dict) or any(f not in phase for f in PHASE_FIELDS):
                raise ValueError(f"{where}: {side} phase needs {PHASE_FIELDS}")
            if not str(phase["mp_id"]).startswith(("mp-", "mvc-")):
                raise ValueError(f"{where}: {side} mp_id must be a Materials Project id")
            for field in PHASE_FIELDS:
                value = phase[field]
                row[f"{field}_{side}"] = int(value) if field == "spacegroup" else str(value)
        if row["mp_id_low"] == row["mp_id_high"]:
            raise ValueError(f"{where}: both phases map to the same material")
        rows.append(row)
    return pd.DataFrame(rows), header


def attach_cache(table: pd.DataFrame, index: pd.DataFrame) -> pd.DataFrame:
    """Add the split, QHA flag, formula check and static energy of both phases from a cache index."""

    info = index.set_index("material_id")
    out = table.copy()
    for side in ("low", "high"):
        ids = out[f"mp_id_{side}"]
        present = ids.isin(info.index)
        out[f"cached_{side}"] = present
        out[f"split_{side}"] = ids.map(info["split"]).fillna("missing")
        out[f"has_qha_{side}"] = ids.map(info["has_qha"]).fillna(False).astype(bool)
        out[f"formula_ok_{side}"] = ids.map(info["formula_key"]).eq(out["formula_key"]) | ~present
        out[f"E_static_{side}"] = ids.map(info["static_energy_eV_per_atom"])
        out[f"n_atoms_{side}"] = ids.map(info["n_atoms"])
    out["dE_static_meV"] = 1e3 * (out["E_static_high"] - out["E_static_low"])
    return out
