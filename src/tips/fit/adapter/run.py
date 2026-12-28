"""One run: load the frozen model and the tables, fit every fold plan, and save the results."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from tips.checkpoint import load_model_bundle

from .fold_fit import FoldFit
from .frozen_inputs import FrozenInputs, cache_structures
from .options import fold_options
from .start import experimental_model
from .targets import CV_FOLDS, composition_table, drop_energy_artifacts, load_targets, plan_folds


def load_features(paths, limit: int = 0) -> dict:
    """The concatenated tips.features inputs of the files ``paths`` (the first ``limit`` structures when above 0)."""

    features = {}
    for path in paths:
        part = torch.load(path, weights_only=False)
        if not features:
            features = part
            continue
        shift_n, shift_e = int(features["node_ptr"][-1]), int(features["edge_ptr"][-1])
        joined = {key: torch.cat((features[key], part[key])) for key in
                  ("embeddings", "atomic_numbers", "edge_vectors_A", "static_energy_eV", "reference_volume_A3")}
        features = {
            **joined,
            "polymorph_id": features["polymorph_id"] + part["polymorph_id"],
            "edge_index": torch.cat((features["edge_index"], part["edge_index"] + shift_n), dim=1),
            "node_ptr": torch.cat((features["node_ptr"], part["node_ptr"][1:] + shift_n)),
            "edge_ptr": torch.cat((features["edge_ptr"], part["edge_ptr"][1:] + shift_e)),
        }
    if limit:
        features = {**features, "polymorph_id": features["polymorph_id"][:limit],
                    "node_ptr": features["node_ptr"][:limit + 1], "edge_ptr": features["edge_ptr"][:limit + 1]}
    return features


def train(args) -> int:
    """Fit the adapter on every fold plan of ``args.folds`` and write the outputs to ``args.out``."""

    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = {k: str(sorted(v) if isinstance(v, set) else v) for k, v in vars(args).items()}
    (out_dir / "args.json").write_text(json.dumps(settings, indent=1))
    log_path = out_dir / "log.jsonl"
    log_path.unlink(missing_ok=True)
    t_start = time.time()

    def log(record):
        record = {"time": round(time.time() - t_start, 1), **record}
        with log_path.open("a") as handle:
            handle.write(json.dumps(record, default=float) + "\n")
        print(json.dumps(record, default=float)[:1500], flush=True)

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cpu":
        torch.set_num_threads(args.threads)
    base, _ = load_model_bundle(args.base, device=device, backend="torch")
    base.eval()
    levels = ("pbe", "r2scan") if args.stack_level == "r2scan" else ("pbe",)
    if base.config.levels != levels:
        raise ValueError(f"--base provides the levels {list(base.config.levels)}, and --stack-level {args.stack_level} "
                         f"needs {list(levels)}")
    labels = [f"cv{k}" for k in CV_FOLDS] if "cv" in args.folds else []
    labels += [label for label in ("final", "all") if label in args.folds]
    config = experimental_model(base, fold_options(args, labels[-1])).config
    features = load_features(args.features, args.limit)
    t0 = time.time()
    inputs = FrozenInputs(base, features, device, config)
    log({"event": "inputs", "structures": len(inputs.ids), "atoms": int(inputs.counts.sum()),
         "seconds": round(time.time() - t0, 1), "device": str(device)})
    comp = composition_table({**features, "atomic_numbers": inputs.atomic_numbers})
    t = load_targets(args, set(inputs.ids))
    static = dict(zip(inputs.ids, inputs.static_per_atom))
    log({"event": "energy_artifacts", "polymorphs": sorted(drop_energy_artifacts(t, static))})
    fold_of = dict(zip(t["pol"].polymorph_id, t["pol"].fold))
    if args.save_predictions:
        (out_dir / "predictions").mkdir(exist_ok=True)
    teacher = None
    if args.spectral_cache_l2 > 0:
        t0 = time.time()
        teacher = cache_structures(base, args, config, device)
        log({"event": "teacher", "structures": len(teacher), "seconds": round(time.time() - t0, 1)})
    summary = {"args": settings, "folds": {}, "skipped_steps": 0}
    for label in labels:
        train_folds, held_folds = plan_folds(label)
        train_pids, held_pids = ({p for p, f in fold_of.items() if f in folds} for folds in (train_folds, held_folds))
        if label == "all":
            train_pids = set(fold_of)
        fit = FoldFit(base, fold_options(args, label), inputs, t, comp, train_pids, held_pids, log, label, out_dir,
                      teacher)
        fit.train()
        summary["folds"][label] = {"results": fit.results, "scale": fit.scale, "skipped_steps": fit.skipped}
        summary["skipped_steps"] += fit.skipped
        if label in ("final", "all") and args.save_adapter:
            fit.save_adapter(args.steps)
        (out_dir / "metrics.json").write_text(json.dumps(summary, indent=1, default=float))
    log({"event": "done", "seconds": round(time.time() - t_start, 1)})
    return 0
