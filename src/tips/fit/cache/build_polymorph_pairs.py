"""Tables of polymorph pairs: training materials of one formula with labels at the same states.

By default the table lists the MD states (T, P) that both materials share, with their Gibbs energies (provider
``md_polymorph_pairs_path``). ``--qha`` lists the pairs with QHA labels on both sides (provider
``qha_pair_table_path``), and a manifest next to the table names the caches it comes from. With
``--degeneracy-config`` it adds ``near_degeneracy_meV``, from which training weights the pairs: the smallest
``|G_b - G_a|`` at zero pressure over ``--degeneracy-temperatures``, or 0 if the difference changes sign. The Gibbs
energies are the training labels of that config's cache, and ``valid_temperatures`` counts the temperatures used.

    python -m tips.fit.cache.build_polymorph_pairs OUT.parquet --md-states MD_STATES.parquet --cache-root CACHE
    python -m tips.fit.cache.build_polymorph_pairs OUT.parquet --qha --cache-root CACHE --degeneracy-config CONFIG
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
from pathlib import Path
from typing import Any

import numpy as np

from tips.fit.train.benchmark_data import cache_index, load_md_states
from tips.fit.train.benchmark_metrics import polymorph_pair_states

COLUMNS = ("a", "b", "temperature_K", "pressure_GPa", "g_a_eV_per_atom", "g_b_eV_per_atom")


_WORKER: dict[str, Any] = {}


def zero_pressure_gibbs(
    config_path: Path, materials: list[str], temperatures: np.ndarray, workers: int
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Gibbs energy (eV/atom) of each training material at zero pressure, as training labels it, and its validity."""

    from tips.data import CachedQHADataset
    from tips.fit import catalog
    from tips.fit.cache.qha_source import CachedResponseProvider

    cache_root = catalog.experiment_config(config_path).cache_root
    dataset = CachedQHADataset(cache_root, split="train", query_grid="raw")
    _WORKER.update(
        provider=CachedResponseProvider(),
        dataset=dataset,
        rows={str(row["material_id"]): row for row in dataset.rows},
        temperatures=temperatures,
    )
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        results = pool.map(_zero_pressure_gibbs_of, materials, chunksize=64)
    return dict(zip(materials, results, strict=True))


def _zero_pressure_gibbs_of(material: str) -> tuple[np.ndarray, np.ndarray]:
    provider, dataset, temperatures = (_WORKER[name] for name in ("provider", "dataset", "temperatures"))
    row = _WORKER["rows"][material]
    primitives = dataset._primitives(dataset._chunk(str(row["chunk_path"])), int(row["chunk_row"]))
    gibbs = np.full(temperatures.shape, np.nan)
    valid = np.zeros(temperatures.shape, dtype=np.bool_)
    on_grid = np.isin(temperatures, np.asarray(primitives.temperatures_K, dtype=np.float64))
    if not on_grid.any():
        return gibbs, valid
    reference = float(primitives.reference_energy_eV_per_atom)
    try:
        response = provider._labels(
            provider._source_qha(primitives),
            temperatures[on_grid],
            np.zeros(int(on_grid.sum())),
            reference,
        )
    except (ValueError, FloatingPointError, OverflowError):
        return gibbs, valid
    residual = np.asarray(response.gibbs_residual_eV_per_atom, dtype=np.float64)
    gibbs[on_grid] = residual + reference
    valid[on_grid] = np.asarray(response.valid)[:, 0] & np.isfinite(residual)
    return gibbs, valid


def near_degeneracy(
    pairs, gibbs: dict[str, tuple[np.ndarray, np.ndarray]]
) -> tuple[np.ndarray, np.ndarray]:
    """Near-degeneracy of each pair in meV/atom, and its number of temperatures with valid labels on both sides."""

    degeneracy = np.full(len(pairs), np.inf)
    counts = np.zeros(len(pairs), dtype=np.int64)
    for index, (a, b) in enumerate(zip(pairs.a, pairs.b, strict=True)):
        (g_a, valid_a), (g_b, valid_b) = gibbs[a], gibbs[b]
        both = valid_a & valid_b
        counts[index] = int(both.sum())
        if not both.any():
            continue
        dg = 1000.0 * (g_b[both] - g_a[both])
        degeneracy[index] = 0.0 if dg.min() <= 0.0 <= dg.max() else float(np.abs(dg).min())
    return degeneracy, counts


def qha_pair_list(index, max_energy_gap_eV: float = 0.1):
    """Training pairs ``a < b`` of one formula with QHA labels whose static energies differ by at most the gap."""

    keep = index[(index.split == "train") & index.has_qha]
    keep = keep[["material_id", "formula_key", "qha_reference_energy_eV_per_atom"]]
    pairs = keep.merge(keep, on="formula_key", suffixes=("_a", "_b"))
    pairs = pairs[pairs.material_id_a < pairs.material_id_b]
    gap = (
        pairs.qha_reference_energy_eV_per_atom_b - pairs.qha_reference_energy_eV_per_atom_a
    ).abs()
    pairs = pairs[gap <= max_energy_gap_eV]
    out = pairs.rename(columns={"material_id_a": "a", "material_id_b": "b"})[["a", "b"]]
    return out.sort_values(["a", "b"]).reset_index(drop=True)


def qha_pairs_manifest_path(output: Path) -> Path:
    return output.with_name(f"{output.stem}.manifest.json")


def write_qha_pairs(
    index,
    output: Path,
    max_energy_gap_eV: float,
    degeneracy_config: Path | None = None,
    temperatures: np.ndarray | None = None,
    workers: int = 1,
    provenance: dict | None = None,
) -> None:
    """Write the ``--qha`` table, and with ``provenance`` its manifest."""

    out = qha_pair_list(index, max_energy_gap_eV)
    materials = np.union1d(out.a.unique(), out.b.unique())
    summary: dict[str, float] = {"pairs": len(out), "materials": int(materials.size)}
    if degeneracy_config is not None:
        gibbs = zero_pressure_gibbs(degeneracy_config, materials.tolist(), temperatures, workers)
        degeneracy, counts = near_degeneracy(out, gibbs)
        out = out.assign(near_degeneracy_meV=degeneracy, valid_temperatures=counts)
        finite = degeneracy[np.isfinite(degeneracy)]
        summary.update(
            {
                "pairs_without_valid_temperature": int((~np.isfinite(degeneracy)).sum()),
                "crossing_pairs": int((degeneracy == 0.0).sum()),
                "near_degeneracy_meV_median": float(np.median(finite)) if finite.size else math.nan,
                "pairs_within_5_meV": int((degeneracy <= 5.0).sum()),
            }
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output)
    if provenance is not None:
        record = {**provenance, "max_energy_gap_eV": max_energy_gap_eV, **summary}
        if temperatures is not None and degeneracy_config is not None:
            record["degeneracy_temperatures_K"] = [float(t) for t in temperatures]
        qha_pairs_manifest_path(output).write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


def qha_pairs_provenance(cache_root: Path, degeneracy_config: Path | None) -> dict:
    """The caches of the pair list and of the near-degeneracies, with their configuration digests."""

    from tips.fit.train.benchmark_data import read_manifest

    record = {
        "cache_root": str(cache_root),
        "cache_configuration_digest": read_manifest(Path(cache_root)).get("configuration_digest"),
    }
    if degeneracy_config is not None:
        from tips.fit import catalog

        labels = Path(catalog.experiment_config(degeneracy_config).cache_root)
        record.update(
            {
                "degeneracy_config": str(degeneracy_config),
                "degeneracy_cache_root": str(labels),
                "degeneracy_cache_configuration_digest": read_manifest(labels).get(
                    "configuration_digest"
                ),
            }
        )
    return record


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--md-states", type=Path)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--include-multi-state", action="store_true", help="keep states that visit several basins")
    parser.add_argument("--qha", action="store_true", help="pairs with QHA labels, without MD states")
    parser.add_argument("--max-energy-gap-eV", type=float, default=0.1, help="with --qha: per atom")
    parser.add_argument(
        "--degeneracy-config", type=Path, help="with --qha: experiment config whose labels give near_degeneracy_meV"
    )
    parser.add_argument(
        "--degeneracy-temperatures",
        type=float,
        nargs="+",
        default=[300.0 + 100.0 * step for step in range(13)],
        help="native temperatures (K) of the near-degeneracy (default 300-1500 K)",
    )
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    if args.degeneracy_config is not None and not args.qha:
        parser.error("--degeneracy-config needs --qha")

    index = cache_index(args.cache_root)
    if args.qha:
        write_qha_pairs(
            index,
            args.output,
            args.max_energy_gap_eV,
            args.degeneracy_config,
            np.asarray(args.degeneracy_temperatures, dtype=np.float64),
            args.workers,
            provenance=qha_pairs_provenance(args.cache_root, args.degeneracy_config),
        )
        return
    states = load_md_states(args.md_states, index)
    pairs = polymorph_pair_states(states[states.split == "train"])
    if not args.include_multi_state:
        pairs = pairs[~pairs.multi]
    out = pairs.rename(columns={"g_a": "g_a_eV_per_atom", "g_b": "g_b_eV_per_atom"})[list(COLUMNS)]
    out = out.sort_values(["a", "b", "temperature_K", "pressure_GPa"]).reset_index(drop=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.output)
    materials = np.union1d(out.a.unique(), out.b.unique())
    print(
        json.dumps(
            {
                "pair_states": len(out),
                "pairs": int(out.groupby(["a", "b"]).ngroups),
                "materials": int(materials.size),
                "zero_pressure_fraction": float((out.pressure_GPa == 0.0).mean()),
                "states_per_pair_median": float(out.groupby(["a", "b"]).size().median()),
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
