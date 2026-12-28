"""Copy MD label tables without the rows above the pressure at which a material leaves its compression branch.

Runs above this pressure start from another structure. The rows of md_states, md_pairs and polymorph_pairs above it
are dropped, and qha_pairs is copied. The other rows keep their order. The anharmonic targets have to be built from the
new state table.

    python -m tips.fit.cache.cap_md_tables --tables DIR --p-term P_TERM.parquet --output OUT [--drop-multi-state]
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from tips.fit.cache.files import sha256_file

TABLES = ("md_states.parquet", "md_pairs.parquet", "polymorph_pairs.parquet")
COPIED = ("qha_pairs.parquet",)
# Recorded in the manifest.
P_TERM_RULE = "rows_at_positive_pressure_above_the_compression_branch_termination_pressure_dropped_v1"


def load_p_term(path: Path) -> pd.Series:
    """Pressure (GPa) at which the compression branch of a material ends."""

    table = pd.read_parquet(path, columns=["material_id", "p_term_GPa"])
    if table.material_id.duplicated().any():
        raise ValueError(f"{path} lists a material more than once.")
    return table.set_index("material_id")["p_term_GPa"].astype(np.float64)


def above_termination(
    pressure: pd.Series, *materials: pd.Series, p_term: pd.Series
) -> np.ndarray:
    """Rows with ``P > 0`` above the lowest ``P_term`` of their materials. A material without one has no cap."""

    if not materials:
        raise ValueError("above_termination needs at least one material column.")
    cap = np.full(len(pressure), np.inf)
    for material in materials:
        cap = np.minimum(cap, material.map(p_term).astype(np.float64).fillna(np.inf).to_numpy())
    p = pressure.to_numpy(dtype=np.float64)
    return (p > 0.0) & (p > cap)


def apply_termination_cap(
    states: pd.DataFrame, pairs: pd.DataFrame, polymorph: pd.DataFrame, p_term_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """The three MD tables without the rows of :func:`above_termination`, and a record for the manifest."""

    p_term = load_p_term(p_term_path)
    drop_states = above_termination(states.pressure_GPa, states.material_id, p_term=p_term)
    drop_pairs = above_termination(pairs.pressure_GPa, pairs.material_id, p_term=p_term)
    drop_polymorph = above_termination(polymorph.pressure_GPa, polymorph.a, polymorph.b, p_term=p_term)

    def by_split(frame: pd.DataFrame, drop: np.ndarray) -> dict[str, int]:
        if "split" not in frame:
            return {}
        return {str(k): int(v) for k, v in frame.split[drop].value_counts().sort_index().items()}

    record = {
        "path": str(p_term_path),
        "sha256": sha256_file(p_term_path),
        "rule": P_TERM_RULE,
        "terminated_materials": len(p_term),
        "dropped_states": int(drop_states.sum()),
        "dropped_states_by_split": by_split(states, drop_states),
        "dropped_state_materials": int(states.material_id[drop_states].nunique()),
        "dropped_pairs": int(drop_pairs.sum()),
        "dropped_pairs_by_split": by_split(pairs, drop_pairs),
        "dropped_polymorph_states": int(drop_polymorph.sum()),
    }
    # Row order is kept.
    states = states[~drop_states].reset_index(drop=True)
    pairs = pairs[~drop_pairs].reset_index(drop=True)
    polymorph = polymorph[~drop_polymorph]
    return states, pairs, polymorph, record


def drop_multi_state(
    states: pd.DataFrame, pairs: pd.DataFrame, polymorph: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """The tables without states that visit several basins, and without the pairs that contain such a state."""

    def key(frame: pd.DataFrame, material: str) -> pd.Series:
        t = (frame.temperature_K * 1000.0).round().astype("int64").astype(str)
        p = (frame.pressure_GPa * 1000.0).round().astype("int64").astype(str)
        return frame[material].astype(str) + "|" + t + "|" + p

    flagged = set(key(states[states.multi_state.astype(bool)], "material_id"))
    keep_states = ~states.multi_state.astype(bool)
    keep_pairs = ~pairs.multi_state.astype(bool)
    keep_polymorph = ~(key(polymorph, "a").isin(flagged) | key(polymorph, "b").isin(flagged))
    record = {
        "rule": "multi_state MD states, pressure pairs and polymorph shared states with a flagged phase dropped",
        "dropped": {
            "md_states": int((~keep_states).sum()),
            "md_pairs": int((~keep_pairs).sum()),
            "polymorph_pairs": int((~keep_polymorph).sum()),
        },
        "dropped_train": {
            "md_states": int((~keep_states & states.split.eq("train")).sum()),
            "md_pairs": int((~keep_pairs & pairs.split.eq("train")).sum()),
        },
    }
    return states[keep_states], pairs[keep_pairs], polymorph[keep_polymorph], record


def cap_tables(source: Path, p_term: Path, output: Path, multi_state: bool = False) -> dict:
    """Write the capped copy of ``source`` to ``output`` and return its manifest."""

    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} exists and is not empty")
    if output.resolve() == source.resolve():
        raise ValueError("The capped variant must not overwrite its source.")
    missing = [name for name in (*TABLES, *COPIED) if not (source / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{source} lacks {missing}")
    states, pairs, polymorph = (pd.read_parquet(source / name) for name in TABLES)
    states, pairs, polymorph, record = apply_termination_cap(states, pairs, polymorph, p_term)
    multi_record = None
    if multi_state:
        states, pairs, polymorph, multi_record = drop_multi_state(states, pairs, polymorph)
    output.mkdir(parents=True, exist_ok=True)
    states.to_parquet(output / "md_states.parquet")
    pairs.to_parquet(output / "md_pairs.parquet")
    polymorph.to_parquet(output / "polymorph_pairs.parquet")
    for name in COPIED:
        shutil.copyfile(source / name, output / name)
    source_manifest = source / "manifest.json"
    manifest = {
        "source": str(source),
        "source_manifest": json.loads(source_manifest.read_text())
        if source_manifest.is_file()
        else None,
        "source_sha256": {name: sha256_file(source / name) for name in (*TABLES, *COPIED)},
        "p_term": record,
        "rule": P_TERM_RULE,
        "multi_state": multi_record,
        "rows": {
            "md_states": len(states),
            "md_pairs": len(pairs),
            "polymorph_pairs": len(polymorph),
        },
        "train_rows": {
            "md_states": int((states.split == "train").sum()),
            "md_pairs": int((pairs.split == "train").sum()),
        },
        "sha256": {name: sha256_file(output / name) for name in (*TABLES, *COPIED)},
        "builder": "tips.fit.cache.cap_md_tables",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--tables", type=Path, required=True, help="source table directory (read only)"
    )
    parser.add_argument("--p-term", type=Path, required=True, help="table (material_id, p_term_GPa) of the pressures")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--drop-multi-state",
        action="store_true",
        help="also drop the states that visit several basins and their pairs",
    )
    arguments = parser.parse_args(argv)
    manifest = cap_tables(
        arguments.tables, arguments.p_term, arguments.output, arguments.drop_multi_state
    )
    print(
        json.dumps(
            {
                "p_term": manifest["p_term"],
                "multi_state": manifest["multi_state"],
                "rows": manifest["rows"],
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
