"""Table of the lowest phonon frequency of every cached material at its relaxed structure.

The frequency comes from the decision that the QHA archive stores for the center node (``result_json`` of its
records). It is negative for an imaginary mode, and NaN without a decision. Training derives the targets of the
instability gate from it (TrainingConfig.instability_gate_weight).

    python -m tips.fit.cache.build_instability_labels --cache-root CACHE \\
        --records ARCHIVE/records.parquet --output OUT.parquet
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import orjson
import pandas as pd
import pyarrow.parquet as pq

RECORD_COLUMNS = ["mpid", "qha_available", "qha_unavailable_reason", "result_json"]


def center_decision(result_json: str | None) -> tuple[str | None, float, float, float]:
    """``(center_class, minimum frequency THz, negative modes, omitted weight)`` of a record."""

    missing = (None, math.nan, math.nan, math.nan)
    if not result_json:
        return missing
    try:
        result = orjson.loads(result_json)
    except orjson.JSONDecodeError:
        return missing
    center_class = (result.get("fit_domain") or {}).get("center_class")
    nodes = result.get("nodes") or []
    center = [node for node in nodes if node.get("node_id") == "center"] or [
        node for node in nodes if node.get("linear_strain") == 0.0
    ]
    if not center:
        return (center_class, math.nan, math.nan, math.nan)
    decision = center[0].get("decision") or {}
    soft = decision.get("soft_mode_thermodynamics") or {}

    def number(value: object) -> float:
        return math.nan if value is None else float(value)

    return (
        center_class,
        number(decision.get("minimum_frequency_thz")),
        number(soft.get("negative_mode_count_after_gamma_removal")),
        number(soft.get("omitted_weight_fraction_after_gamma_removal")),
    )


def build(cache_root: Path, records: Path) -> pd.DataFrame:
    manifest = json.loads((cache_root / "manifest.json").read_text())
    split = pq.read_table(
        cache_root / manifest["split_manifest"], columns=["material_id", "split", "has_qha"]
    ).to_pandas()
    rows = []
    for batch in pq.ParquetFile(records).iter_batches(batch_size=4000, columns=RECORD_COLUMNS):
        values = batch.to_pydict()
        for index, material in enumerate(values["mpid"]):
            rows.append(
                (
                    material,
                    values["qha_available"][index],
                    values["qha_unavailable_reason"][index],
                    *center_decision(values["result_json"][index]),
                )
            )
    decisions = pd.DataFrame(
        rows,
        columns=[
            "material_id",
            "qha_available",
            "qha_unavailable_reason",
            "center_class",
            "center_min_freq_THz",
            "center_negative_modes",
            "center_omitted_weight",
        ],
    ).drop_duplicates("material_id")
    table = split.merge(decisions, on="material_id", how="left")
    return table.sort_values("material_id").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    table = build(arguments.cache_root, arguments.records)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(arguments.output, index=False)
    frequency = table.center_min_freq_THz
    print(
        f"{len(table)} materials; center frequency known {int(frequency.notna().sum())}; "
        f"f < -1 THz {int((frequency < -1.0).sum())}, -1 <= f < -0.1 "
        f"{int(((frequency >= -1.0) & (frequency < -0.1)).sum())}, f >= -0.1 "
        f"{int((frequency >= -0.1).sum())}; QHA {int(table.has_qha.sum())}"
    )


if __name__ == "__main__":
    main()
