"""Tables of the MD free energies of the cached materials: pressure pairs, or with ``--states`` single states.

The input is the output of ``python -m tips.labels.md assemble``. A pair joins the state (T, P) with the state (T, 0)
of the same material and holds ``dG = G(T, P) - G(T, 0)`` and the two NPT volumes. States with ``qc_outlier`` are
dropped, and ``multi_state_candidate`` becomes the column ``multi_state``. The state table holds the Gibbs energies and
volumes of all complete states.

    python -m tips.fit.cache.build_md_pairs OUT.parquet --labels DATASET.jsonl --cache-root CACHE [--states]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

COLUMNS = {
    "mpid": "material_id",
    "temperature_K": "temperature_K",
    "pressure_GPa": "pressure_GPa",
    "g_uma_eV_per_atom": "g",
    "g_microuma_standard_error_eV_per_atom": "g_se",
    "multi_state_candidate": "multi",
    "npt_volume_A3_per_atom": "v",
}


def load_labels(paths: Sequence[Path]) -> pd.DataFrame:
    """The complete states of assembled datasets without the flagged ones."""

    rows = []
    for path in paths:
        with path.open() as handle:
            for line in handle:
                record = json.loads(line)
                if record["status"] == "complete" and not record.get("qc_outlier"):
                    rows.append([record[name] for name in COLUMNS])
    return pd.DataFrame(rows, columns=list(COLUMNS.values()))


def write_states(frame: pd.DataFrame, splits: pd.DataFrame, output: Path) -> None:
    out = pd.DataFrame(
        {
            "material_id": frame.material_id,
            "temperature_K": frame.temperature_K.astype(np.float64),
            "pressure_GPa": frame.pressure_GPa.astype(np.float64),
            "g_eV_per_atom": frame.g.astype(np.float64),
            "g_se_eV_per_atom": frame.g_se.astype(np.float64),
            "v_A3_per_atom": frame.v.astype(np.float64),
            "multi_state": frame.multi.astype(bool),
        }
    ).merge(splits, on="material_id")
    out = out.sort_values(["material_id", "temperature_K", "pressure_GPa"]).reset_index(drop=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output)
    print(
        json.dumps(
            {
                "states": len(out),
                "materials": int(out.material_id.nunique()),
                "by_split": out.groupby("split").material_id.agg(["size", "nunique"]).to_dict(),
                "zero_pressure_fraction": float((out.pressure_GPa == 0.0).mean()),
                "multi_state_fraction": float(out.multi_state.mean()),
            },
            indent=1,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--labels", type=Path, nargs="+", required=True,
                        help="JSON-lines datasets of python -m tips.labels.md assemble")
    parser.add_argument("--cache-root", type=Path, required=True, help="the cache whose materials and split it uses")
    parser.add_argument("--states", action="store_true", help="write single states, not pairs")
    args = parser.parse_args()

    manifest = json.loads((args.cache_root / "manifest.json").read_text())
    splits = pq.read_table(
        args.cache_root / manifest["split_manifest"], columns=["material_id", "split"]
    ).to_pandas()
    frame = load_labels(args.labels)
    frame = frame[frame.material_id.isin(set(splits.material_id))]
    if args.states:
        write_states(frame, splits, args.output)
        return
    frame["t_mK"] = np.rint(frame.temperature_K * 1000).astype(np.int64)
    zero = frame.loc[frame.pressure_GPa == 0.0, ["material_id", "t_mK", "g", "g_se", "multi", "v"]].rename(
        columns={"g": "g0", "g_se": "g0_se", "multi": "multi0", "v": "v0"}
    )
    pairs = frame[frame.pressure_GPa > 0.0].merge(zero, on=["material_id", "t_mK"], how="inner")
    out = pd.DataFrame(
        {
            "material_id": pairs.material_id,
            "temperature_K": pairs.temperature_K.astype(np.float64),
            "pressure_GPa": pairs.pressure_GPa.astype(np.float64),
            "dg_eV_per_atom": (pairs.g - pairs.g0).astype(np.float64),
            "dg_se_eV_per_atom": np.hypot(pairs.g_se, pairs.g0_se),
            "v0_A3_per_atom": pairs.v0.astype(np.float64),
            "v_A3_per_atom": pairs.v.astype(np.float64),
            "multi_state": (pairs.multi | pairs.multi0).astype(bool),
        }
    ).merge(splits, on="material_id")
    out = out.sort_values(["material_id", "temperature_K"]).reset_index(drop=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.output)
    print(
        json.dumps(
            {
                "pairs": len(out),
                "materials": int(out.material_id.nunique()),
                "by_split": out.groupby("split").material_id.agg(["size", "nunique"]).to_dict(),
                "multi_state_fraction": float(out.multi_state.mean()),
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
