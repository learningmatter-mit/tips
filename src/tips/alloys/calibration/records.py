"""The records of a fit (history.jsonl, start.json): the member choice and the errors of the experimental level."""

from __future__ import annotations

import json
from pathlib import Path

# The errors of the experimental level that history.jsonl records.
HEADLINE = ("all.Cp_mae", "all.S_mae", "all.S298_mae", "all.H_inc_meV_mae", "all.G_SER_mae_meV", "volume.V_mae_pct",
            "cell_volume.V_mae_pct", "pairs.dG_mae_meV", "formation.H_mae_meV", "f298_compounds_clean.mae_meV",
            "f298_phases_all.mae_meV", "gibbs_compounds_clean.mae_meV", "transitions.median_abs_dG_Ttr_meV",
            "transitions_repo.median_abs_dG_Ttr_meV", "transition_entropy.dS_mae", "transitions.mae_K_found",
            "transitions.recall_100K", "transitions.recall_200K", "transitions_repo.mae_K_found",
            "transitions_repo.recall_100K")


def flatten(d: dict, prefix: str = "") -> dict:
    """The numbers of nested dictionaries by dotted key."""

    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[key] = float(v)
    return out


def headline(metrics: dict) -> dict:
    """The rounded HEADLINE errors of Replay.metrics."""

    flat = flatten(metrics)
    return {k: round(flat[k], 4) for k in HEADLINE if k in flat}


def select(dirs) -> list[dict]:
    """The start.json records of ``dirs`` by loss, lowest first."""

    rows = [{**json.loads((Path(d) / "start.json").read_text()), "dir": str(Path(d))} for d in dirs]
    return sorted(rows, key=lambda r: r["loss"])
