"""Flag complete states whose microUMA to UMA correction jumps under pressure.

    python -m tips.labels.md flag-outliers dataset-zero-pressure.jsonl dataset-sampled-pressure.jsonl

The correction of a sampled-pressure state is compared with the zero-pressure correction of the
same material at the same temperature, or else with the median of its zero-pressure corrections.
A jump often means that the magnetic or valence state changed in UMA. A large correction that all
states of a material share is not flagged.

The files are rewritten in place: complete states gain ``qc_outlier`` and ``qc_reasons``.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from collections import defaultdict
from pathlib import Path


def _key(row: dict) -> tuple[str, float]:
    return str(row["mpid"]), round(float(row["temperature_K"]), 6)


def correction_jumps(rows: list[dict], jump_meV: float) -> set[int]:
    """Indices of the sampled-pressure rows whose correction jumps by more than ``jump_meV`` per atom."""

    zero_twin, zero_by_material = {}, defaultdict(list)
    for row in rows:
        if row["status"] == "complete" and row["leg"] == "zero-pressure":
            correction = 1000.0 * float(row["delta_g_uma_minus_microuma_eV_per_atom"])
            zero_twin[_key(row)] = correction
            zero_by_material[str(row["mpid"])].append(correction)
    flagged = set()
    for index, row in enumerate(rows):
        if row["status"] != "complete" or row["leg"] != "sampled-pressure":
            continue
        reference = zero_twin.get(_key(row))
        if reference is None and zero_by_material.get(str(row["mpid"])):
            reference = statistics.median(zero_by_material[str(row["mpid"])])
        correction = 1000.0 * float(row["delta_g_uma_minus_microuma_eV_per_atom"])
        if reference is not None and abs(correction - reference) > jump_meV:
            flagged.add(index)
    return flagged


def _write(path: Path, rows: list[dict]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    temporary.replace(path)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("datasets", type=Path, nargs="+", help="assembled JSON-lines datasets")
    parser.add_argument("--jump-meV", type=float, default=100.0, help="flagged jump in meV/atom (default 100)")


def run(args: argparse.Namespace) -> dict:
    files = [
        (path, [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line])
        for path in args.datasets
    ]
    rows = [row for _, items in files for row in items]
    jumps = correction_jumps(rows, args.jump_meV)
    for index, row in enumerate(rows):
        row.pop("qc_outlier", None)
        row.pop("qc_reasons", None)
        if row["status"] == "complete":
            row["qc_outlier"] = index in jumps
            row["qc_reasons"] = ["correction-jump"] if index in jumps else []
    for path, items in files:
        _write(path, items)
    by_reason = {"correction-jump": len(jumps)} if jumps else {}
    return {"flagged_states": len(jumps), "by_reason": by_reason, "jump_meV": args.jump_meV}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_arguments(parser)
    print(json.dumps(run(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()
