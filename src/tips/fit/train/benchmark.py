"""TIPS benchmark: how a checkpoint compares with experiment, MD and QHA references.

    python -m tips.fit.train.benchmark --config CFG --checkpoint RUN/best --output RUN/benchmark/

Sections: experimental (measured transitions, needs the dataset experimental/transitions), md_polymorphs (same-formula
MD pairs), qha and md_test (the test split; on a GPU, a missing RUN/evaluation/test is computed first), focus (Ti/Zr
and rare-earth pairs) and static (the static isotherm).
Pairs are split by whether both materials are in the run's training split ("trained"), neither ("held-out") or one
("mixed").  OUTPUT gets report.md, report.json, one CSV table per section, and the predictions, which a second run
with the same checkpoint and queries reuses.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tips.fit import catalog
from tips.fit.train.benchmark_data import cache_index, load_md_states, load_p_term, md_states_path
from tips.fit.train.benchmark_polymorphs import (
    crossing_grid_queries,
    md_polymorph_section,
    model_crossings,
    polymorph_queries,
)
from tips.fit.train.benchmark_queries import (
    CATEGORIES,
    Predictions,
    code_version,
    jsonable,
    log,
    predict_cached,
    query_modes,
)
from tips.fit.train.benchmark_references import file_digest
from tips.fit.train.benchmark_report import HEADLINE_SPLITS, fmt, headline, render_markdown
from tips.fit.train.benchmark_scorecard import (
    QHA_COLUMNS,
    QHA_SECTION_FIELDS,
    md_test_files,
    md_test_queries,
    md_test_section,
    qha_frame_section,
    qha_predictions,
    qha_section,
    qha_section_columns,
    run_qha_evaluation,
    run_static_section,
    static_section,
)
from tips.fit.train.benchmark_transitions import (
    experimental_queries,
    experimental_section,
    focus_pairs,
    focus_queries,
    focus_section,
    reference_table,
    reference_transitions,
    transition_modes,
)

SECTIONS = ("experimental", "md_polymorphs", "qha", "md_test", "focus", "static")
__all__ = [
    "CATEGORIES",
    "HEADLINE_SPLITS",
    "QHA_COLUMNS",
    "QHA_SECTION_FIELDS",
    "SECTIONS",
    "Predictions",
    "code_version",
    "crossing_grid_queries",
    "experimental_section",
    "fmt",
    "focus_pairs",
    "focus_section",
    "headline",
    "jsonable",
    "main",
    "md_polymorph_section",
    "model_crossings",
    "qha_frame_section",
    "qha_predictions",
    "qha_section_columns",
    "reference_table",
    "reference_transitions",
    "render_markdown",
    "run_static_section",
    "static_section",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="RUN/best (with or without suffix)")
    parser.add_argument("--output", type=Path, help="default: RUN/benchmark")
    parser.add_argument(
        "--sections",
        help=f"comma-separated subset of {SECTIONS} (default: all, but 'static' only on a GPU: it takes several "
        "minutes on CPUs)",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, help="torch CPU threads (default: available CPUs, at most 32)")
    parser.add_argument("--workers", type=int, help="data-loader workers (default: min(8, CPUs - 2))")
    parser.add_argument("--max-atom-queries", type=int, help="atoms times states per call of the model (default: by "
                        "device, 600000 for the released models on a GPU)")
    parser.add_argument("--force", action="store_true", help="recompute predictions even if cached")
    return parser.parse_args(argv)


def available_cpus() -> int:
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def requested_sections(argument: str | None, device_type: str) -> list[str]:
    if argument is None:
        return [s for s in SECTIONS if s != "static" or device_type != "cpu"]
    sections = [s.strip() for s in argument.split(",") if s.strip()]
    unknown = sorted(set(sections) - set(SECTIONS))
    if unknown:
        raise SystemExit(f"unknown sections {unknown}; choose from {SECTIONS}")
    return sections


def read_md_states(config: Any, index: pd.DataFrame, p_term: pd.Series):
    """The MD state table and its path, or an empty table and None without MD data."""

    try:
        path = md_states_path(config)
        return load_md_states(path, index, p_term), path
    except (FileNotFoundError, KeyError, ValueError) as error:
        log(f"no MD states ({error}); skipping md_polymorphs and md_test")
    columns = {"material_id": str, "formula_key": str, "split": str, "temperature_K": float}
    columns |= {"pressure_GPa": float, "g_eV_per_atom": float, "multi_state": bool}
    columns |= {"above_p_term": bool, "t_mK": np.int64, "p_mGPa": np.int64}
    return pd.DataFrame({name: pd.Series(dtype=kind) for name, kind in columns.items()}), None


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.time()

    import torch

    from tips.fit.train.benchmark_predict import CachePredictor, checkpoint_base

    on_gpu = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    device, cpu = torch.device("cuda" if on_gpu else "cpu"), torch.device("cpu")
    sections = requested_sections(args.sections, device.type)
    config = catalog.experiment_config(args.config)
    checkpoint = checkpoint_base(args.checkpoint)
    run_dir = checkpoint.parent
    output = args.output or run_dir / "benchmark"
    output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads(checkpoint.with_suffix(".json").read_text())
    modes = query_modes(metadata["config"]["model"])
    threads = args.threads or min(available_cpus(), 32)
    torch.set_num_threads(threads)
    log(f"run {run_dir.name}: device {device}, {threads} threads, modes {modes}, sections {sections}")

    index = cache_index(config.cache_root)
    p_term = load_p_term()
    states, states_path = read_md_states(config, index, p_term)
    if states_path is None:
        sections = [s for s in sections if s not in ("md_polymorphs", "md_test")]
    log(
        f"cache {Path(config.cache_root).name}: {len(index)} materials; "
        f"MD states {len(states)} from {states_path}"
    )
    table_path = reference_table()
    if table_path is None:
        log("no experimental transitions (the dataset experimental/transitions); skipping experimental")
        table, header = None, {}
        sections = [s for s in sections if s != "experimental"]
    else:
        table, header = reference_transitions(table_path, index)

    # The experimental and Ti/Zr sections always use the CPU torch backend: transition temperatures of
    # near-degenerate pairs move by up to ~100 K between it and the GPU (triton) backend, since high-symmetry cells
    # amplify rounding noise.
    requests: list[pd.DataFrame] = []
    cpu_requests: list[pd.DataFrame] = []
    if "experimental" in sections:
        cpu_requests.append(experimental_queries(table, transition_modes(modes), states, modes["md"]))
    if "md_polymorphs" in sections:
        pairs, grids, frames = polymorph_queries(states, modes["md"])
        requests += frames
    focus, focus_modes = focus_pairs(), list(dict.fromkeys([modes["md"], modes["physical"]]))
    if "focus" in sections:
        cpu_requests.append(focus_queries(focus, states, focus_modes, index))
    md_test_tables = None
    if "md_test" in sections and not all(path.exists() for path in md_test_files(run_dir)):
        frame, *md_test_tables = md_test_queries(config, states_path, modes["md"])
        requests.append(frame)

    groups = {"predictions": (device, requests), "predictions-cpu": (cpu, cpu_requests)}
    if device.type == "cpu":
        groups = {"predictions": (cpu, requests + cpu_requests)}
    lookups: dict[str, Predictions] = {}
    for name, (where, parts) in groups.items():
        parts = [r for r in parts if len(r)]
        if not parts:
            continue
        queries = pd.concat(parts, ignore_index=True)
        queries["mode"] = queries["mode"].astype(np.int64)
        lookups[name] = Predictions(
            predict_cached(
                lambda where=where: CachePredictor(
                    config, checkpoint, device=where, index=index, max_atom_queries=args.max_atom_queries,
                    num_workers=args.workers
                ),
                queries,
                output,
                checkpoint,
                args.force,
                name=name,
                device=where.type,
            )
        )
    lookup = lookups.get("predictions")
    lookup_cpu = lookups.get("predictions-cpu", lookup)
    predicted_at = time.time()

    report: dict[str, Any] = {}
    exp_rows = focus_table = None
    if "experimental" in sections:
        exp_rows, exp_summary = experimental_section(table, lookup_cpu, states, modes)
        exp_rows.to_csv(output / "exp_transitions.csv", index=False)
        report["experimental"] = {
            "table": str(table_path),
            "table_sha256": file_digest(table_path),
            "transitions": len(exp_rows),
            "headline_transitions": int(exp_rows.headline.sum()),
            "by_category": exp_rows.category.value_counts().to_dict(),
            "summary": exp_summary,
        }
        log(f"experimental: {len(exp_rows)} transitions")
    if "md_polymorphs" in sections:
        report["md_polymorphs"], tables = md_polymorph_section(pairs, states, lookup, grids, modes["md"])
        tables["summary"].to_csv(output / "md_polymorph_summary.csv", index=False)
        tables["bins"].to_csv(output / "md_polymorph_bins.csv", index=False)
        tables["crossings"].to_csv(output / "md_crossings.csv", index=False)
        log("md polymorphs done")
    if "qha" in sections:
        if device.type == "cuda" and qha_predictions(run_dir, output) is None:
            run_qha_evaluation(Path(args.config), checkpoint, output)
        report["qha"] = qha_section(run_dir, index, output)
        log(f"qha: {report['qha'].get('status')}")
    if "md_test" in sections:
        reference = index.set_index("material_id").qha_reference_energy_eV_per_atom
        report["md_test"] = md_test_section(
            run_dir, output, md_test_tables, lookup, modes["md"], p_term, reference
        )
        log(f"md test: {report['md_test'].get('status')}")
    if "focus" in sections:
        focus_table = focus_section(focus, states, lookup_cpu, focus_modes, index)
        focus_table.to_csv(output / "transitions_focus.csv", index=False)
        report["focus"] = focus_table.to_dict(orient="records")
    if "static" in sections:
        report["static"] = run_static_section(
            config, checkpoint, index, output, device, args.force, args.workers, args.max_atom_queries
        )
        log(f"static: {report['static'].get('status')}")

    scorecard = {k: v for name in ("qha", "md_test") for k, v in report.get(name, {}).get("scorecard", {}).items()}
    if scorecard:
        pd.Series(scorecard, name=run_dir.name).to_csv(output / "scorecard.csv")
    finished = time.time()
    meta = {
        "run": run_dir.name,
        "checkpoint": str(checkpoint),
        "step": metadata.get("step") or metadata.get("training_step"),
        "config": str(Path(args.config).resolve()),
        "cache_view": str(config.cache_root),
        "md_states": str(states_path),
        "p_term": str(catalog.at("tip-0p1/compression-branch-p-term")),
        "reference_table_version": header.get("version"),
        "modes": modes,
        "device": str(device),
        "device_experimental_focus": "cpu (torch backend)",
        "threads": threads,
        "created": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "code_version": code_version(),
        "runtime_s": finished - started,
        "prediction_s": predicted_at - started,
        "sections": sections,
    }
    report = {"meta": meta, "summary": headline(report, modes), **report}
    (output / "report.json").write_text(json.dumps(jsonable(report), indent=1))
    (output / "report.md").write_text(render_markdown(report, exp_rows, focus_table, modes))
    log(f"wrote {output}/report.md and report.json in {finished - started:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
