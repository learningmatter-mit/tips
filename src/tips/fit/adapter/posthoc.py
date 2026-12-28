"""Fit one more term on a saved adapter fit.

    python -m tips.fit.adapter.posthoc SRC_RUN OUT_RUN --folds cv,final|all [--alias-step N] [fit options ...]

Runs post_train_experimental with the data options and seed of SRC_RUN (its args.json), each fold plan starting from
SRC_RUN's adapter of that plan.  The appended options choose what is added, e.g. --add-terms element_electronic
--element-gamma-table FILE.  --alias-step N copies the step-0 predictions to step N (evaluation-only runs).
"""

from __future__ import annotations

import argparse
import ast
import json
import shutil
from pathlib import Path

from tips.fit import catalog

from . import post_train_experimental

# Options taken over from the source run.
PASS_VALUE = ("targets", "structures", "formation", "form_weights", "cell_volumes", "eval_formation", "eval_gibbs",
              "eval_transitions", "relax_flags", "poly_weight_column", "s_weight_column", "pair_weight_column",
              "tie_references", "tie_every", "tie_l2", "distill_inputs", "distill_targets", "stack_level", "chunks",
              "seed")


def parse_args(argv=None) -> tuple[argparse.Namespace, list[str]]:
    """The options of this command and the appended ones of the fit."""

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--folds", required=True)
    p.add_argument("--alias-step", type=int)
    return p.parse_known_args(argv)


def command(src: Path, out: Path, folds: str, rest: list[str]) -> list[str]:
    """The arguments of post_train_experimental for the post-hoc run ``src`` -> ``out``."""

    raw = catalog.recorded(src / "args.json")
    adapter = src / ("adapter_all" if "all" in folds else "adapter_final")
    base = catalog.resolve_value(json.loads((adapter / "experimental_adapter.json").read_text())["base_bundle"])
    cmd = ["--base", base, "--out", str(out), "--folds", folds, "--init-fold-adapters", str(src / "adapter_{fold}"),
           "--features", *map(catalog.resolve_value, ast.literal_eval(raw["features"])), "--element-references",
           "--keep-references", "--save-predictions", "--save-adapter"]
    for key in PASS_VALUE:
        if raw.get(key, "None") not in ("None", ""):
            cmd += ["--" + key.replace("_", "-"), raw[key]]
    return cmd + rest


def main(argv=None) -> int:
    args, rest = parse_args(argv)
    cmd = command(args.src, args.out, args.folds, rest)
    print("post_train_experimental " + " ".join(cmd), flush=True)
    status = post_train_experimental.main(cmd)
    if args.alias_step is not None:
        for path in sorted((args.out / "predictions").glob("*_step00000*.parquet")):
            target = path.with_name(path.name.replace("_step00000", f"_step{args.alias_step:05d}"))
            shutil.copyfile(path, target)
            print("alias", target.name, flush=True)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
