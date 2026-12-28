"""The options of post_train_experimental."""

from __future__ import annotations

import argparse

from tips.model import EXPERIMENTAL_TERMS, STATIC_SCALE_CLASSES

from .targets import TERMS_ALL

DESCRIPTION = """Fit the experimental adapter of a frozen TIPS model to measured thermochemistry (query mode 4).

--folds: cv trains on three of the folds 1-4 and scores the fourth, for each; final trains on folds 1-4 and scores fold
0; all trains on every fold.

The module docstring of post_train_experimental lists the target tables, the loss and the outputs."""


def _names(text: str) -> tuple[str, ...]:
    return tuple(x for x in text.split(",") if x)


def _bounds(text: str) -> tuple[float, ...]:
    return tuple(float(x) for x in text.split(","))


def _add_model_and_tables(parser) -> None:
    add = parser.add_argument_group("model and target tables").add_argument
    add("--base", required=True, help="model bundle directory (frozen), or an r2SCAN overlay directory with "
                                      "--stack-level r2scan")
    add("--stack-level", choices=("none", "r2scan"), default="none",
        help="r2scan: fit on the r2scan level of the overlay --base; the adapter holds deltas on that level")
    add("--features", required=True, nargs="+", help="cached tips.features inputs (torch.save dicts)")
    add("--targets", required=True, help="directory of the target tables")
    add("--cell-volumes", default=None, help="measured cell volumes (polymorph_id, T, V_A3_atom)")
    add("--formation", default=None, help="extra SER-referenced enthalpies (polymorph_id, T, H_atom[, weight])")
    add("--form-weights", default=None,
        help="formation row factors (polymorph_id, factor[, source: tables or formation]); 0 drops the rows")
    add("--poly-weight-column", default=None,
        help="column of calorimetric.parquet that weights each polymorph in the terms cp, s, h, s298")
    add("--s-weight-column", default=None,
        help="column of calorimetric.parquet that weights each polymorph in s and s298 only (0 drops it)")
    add("--pair-weight-column", default=None, help="column of pairs.parquet with row weights of the pair term")
    add("--relax-flags", default=None, help="CSV with polymorph_id, relax_group (metric groups)")
    add("--structures", default=None, help="structures of the extra tables (columns of polymorphs.parquet)")
    add("--distill-inputs", default=None,
        help="adapter inputs of the cache structures of --spectral-cache-l2 (directory)")
    add("--distill-targets", default=None, help="teacher targets of those structures (directory)")
    add("--out", required=True, help="output directory")


def _add_training(parser) -> None:
    add = parser.add_argument_group("optimization").add_argument
    add("--loss-terms", default="cp,s,h,v,vcell,pair,form", help=f"loss terms of {TERMS_ALL}")
    add("--weights", default="", help="relative term weights, e.g. form=2,pair=2")
    add("--folds", default="cv,final", help="cv, final and/or all")
    add("--steps", type=int, default=2000)
    add("--eval-steps", default="100,250,500,1000,1500,2000")
    add("--energy-steps", type=int, default=0,
        help="stop every static-energy parameter after this many steps (0: never)")
    add("--lr", type=float, default=3e-4)
    add("--reference-lr", type=float, default=1e-3, help="learning rate of the constants per element or class")
    add("--scale-lr", type=float, default=0.0, help="learning rate of the teacher scale (0: --reference-lr)")
    add("--warmup", type=int, default=100)
    add("--weight-decay", type=float, default=1e-2)
    add("--grad-clip", type=float, default=10.0)
    add("--max-consecutive-skips", type=int, default=5,
        help="stop after this many steps in a row with a non-finite loss or gradient, which are skipped")
    add("--chunks", type=int, default=1, help="parts of the training batch (limits the memory)")
    add("--seed", type=int, default=0)
    add("--device", default="auto")
    add("--threads", type=int, default=16)
    add("--limit", type=int, default=0, help="first N structures only (smoke tests)")


def _add_adapter(parser) -> None:
    add = parser.add_argument_group("terms and starting adapter").add_argument
    add("--terms", default="static_offset,pressure_shift,electronic",
        help=f"terms of a new adapter, comma-separated, of {EXPERIMENTAL_TERMS}")
    add("--width", type=int, default=64, help="width of a new adapter")
    add("--layers", type=int, default=2, help="hidden layers of a new adapter")
    add("--init-adapter", default=None, help="start from this saved adapter")
    add("--init-fold-adapters", default=None,
        help="starting adapter of each fold plan, {fold} replaced by cv1..cv4, final or all (overrides --init-adapter)")
    add("--physics-adapter", help="electronic and magnetic heads fitted by distill_physics")
    add("--add-terms", default="", help="terms added to the starting adapter (zero-initialized)")
    add("--drop-terms", default="", help="terms removed from the starting adapter")
    add("--freeze", default="",
        help="fixed parts, comma-separated: static, composition, thermal, spectral_local, electronic_dos, magnetic, "
             "hubbard, references, metal, tscale, escale, mscale, ascale")
    add("--teacher-composition", default=None,
        help="adapter whose composition MLP is copied (frozen) for --add-terms teacher_composition,teacher_scale")
    add("--scale-fixed", default="", help=f"classes with a teacher scale of 1, of {STATIC_SCALE_CLASSES}")
    add("--spectral-inputs", choices=("uma", "composition"), default="uma",
        help="inputs of a new local spectral scale: UMA invariants, or the element and the composition")
    add("--tstar-network-folds", default=None,
        help="safetensors weights of the ordering-temperature MLP (magnetic_tstar), kept frozen; {fold} is replaced by "
             "the fold plan")
    add("--tstar-inputs", default=None, choices=("composition", "lattice"),
        help="inputs of that MLP: composition, or also each atom's lattice type (default: the starting adapter's)")
    add("--electronic-pressure-exponent", type=float, help="electronic thermal pressure exponent")
    add("--element-gamma-table", default=None,
        help="parquet or CSV (element, gamma_mJ in mJ/(K^2 mol-atom)) of the fixed term element_electronic")
    add("--element-electronic-scope", choices=("metallic", "atom_masked"), help="sites with that term")
    add("--element-electronic-cap", type=float, help="its entropy cap in J/(K mol-atom)")


def _add_references(parser) -> None:
    add = parser.add_argument_group("element references").add_argument
    add("--element-references", action="store_true", help="learn per-element reference energies")
    add("--keep-references", action="store_true", help="keep the starting adapter's element references")
    add("--ridge", type=float, default=1e-4, help="ridge of the element-reference least squares")
    add("--fit-hubbard-init", action="store_true", help="fit the +U constants with the element-reference least squares")
    add("--tie-references", default=None,
        help="table (Z, polymorph_id): references pulled to the model's H(298.15 K) of these standard states")
    add("--tie-every", type=int, default=1, help="steps between updates of those enthalpies")
    add("--tie-l2", type=float, default=1.0, help="ridge toward them (units of 0.1 eV/atom)")


def _add_penalties(parser) -> None:
    add = parser.add_argument_group("penalties").add_argument
    add("--spectral-l2", type=float, default=0.0, help="ridge of dln(theta) over the training atoms (units of 0.1)")
    add("--spectral-cache-l2", type=float, default=0.0, help="the same ridge over random cache structures")
    add("--electronic-scale-l2", type=float, default=0.0, help="ridge of the electronic DOS log-scales")
    add("--magnetic-scale-l2", type=float, default=0.0, help="ridge of the magnetic log-scales")
    add("--anharmonic-scale-l2", type=float, default=0.0, help="ridge of the anharmonic log-scales")
    add("--composition-l2", type=float, default=0.0, help="ridge of the composition offset (units of 0.1 eV)")
    add("--pressure-pair-rel", type=float, default=0.0,
        help="penalty on (p_i - p_j)^2 of training polymorph pairs, as a fraction of the vcell term at the start")
    add("--pressure-pair-ref", type=float, default=0.0,
        help="mean (p_i - p_j)^2 (GPa^2) used for that fraction (0: the value at the start)")


def _add_local_rules(parser) -> None:
    add = parser.add_argument_group("local rules and gates").add_argument
    add("--local-rules", action="store_true",
        help="composition rules and instability logit by each atom's neighborhood (the atom and its first shell)")
    add("--local-request", choices=("structure", "atom"), default="structure",
        help="pressure request: the structure mean or each atom's own")
    add("--local-means", action="store_true",
        help="MLP inputs averaged over each atom's cutoff sphere (needs --local-rules and --local-request atom)")
    add("--local-means-passes", type=int, default=1, help="passes of that average")
    add("--local-means-weights", choices=("pooling", "balanced"), default="pooling",
        help="its weights: the logit's pooling weights or the symmetric (Metropolis-Hastings) ones")
    add("--hubbard-fraction", type=float, default=0.0,
        help="x_b of the +U factor clip((x - x_a) / (x_b - x_a)), x the O + F fraction of the atom's sphere "
             "(needs --local-means)")
    add("--hubbard-fraction-start", type=float, default=0.0, help="x_a of that factor")
    add("--hubbard-nonmetal", type=_bounds, default=None,
        help="y_a,y_b of the nonmetal factor clip((y - y_a) / (y_b - y_a)), y the sphere's nonmetal fraction")
    add("--offset-gates", choices=("shell", "sphere"), default=None,
        help="sphere: these gates also apply to the metal offset, the teacher-composition term and its scale's class "
             "(needs --local-means, balanced weights)")
    add("--magnetic-site-gate", choices=("none", "open_shell"), default="none",
        help="open_shell: magnetic term on Ti-Cu, Ce-Yb and Pa-Cm only")


def _add_outputs(parser) -> None:
    add = parser.add_argument_group("evaluation and outputs").add_argument
    add("--eval-transitions", default=None,
        help="evaluation-only transitions (source, polymorph_a, polymorph_b, T_transition) at P = 0")
    add("--eval-formation", default=None, help="evaluation-only H(298) table")
    add("--eval-gibbs", default=None, help="evaluation-only G(T) table")
    add("--save-predictions", action="store_true")
    add("--save-adapter", action="store_true")
    add("--save-cv-step", type=int, default=0,
        help="save each cv adapter at this eval step (adapter_cvK; needs --save-predictions)")
    add("--save-start-adapters", action="store_true", help="save each cv adapter before the first step")


def _check(p: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Exit on unknown names and on options that lack the ones they need."""

    unknown = {*args.terms, *args.add_terms, *args.drop_terms} - set(EXPERIMENTAL_TERMS)
    checks = (
        (unknown, f"unknown terms {sorted(unknown)} in --terms, --add-terms or --drop-terms"),
        (set(args.loss_terms) - set(TERMS_ALL), f"--loss-terms: loss terms of {TERMS_ALL}"),
        (set(args.scale_fixed) - set(STATIC_SCALE_CLASSES), f"--scale-fixed: classes of {STATIC_SCALE_CLASSES}"),
        (args.spectral_cache_l2 > 0 and not (args.distill_inputs and args.distill_targets),
         "--spectral-cache-l2 needs --distill-inputs and --distill-targets"),
        (args.init_fold_adapters and "{fold}" not in args.init_fold_adapters,
         "--init-fold-adapters needs a {fold} placeholder"),
        (args.physics_adapter and (not args.init_adapter or args.init_fold_adapters),
         "--physics-adapter needs --init-adapter without --init-fold-adapters"),
        (not args.terms and not args.element_references and not (args.init_adapter or args.init_fold_adapters),
         "nothing to train: give --terms and/or --element-references"),
    )
    for wrong, message in checks:
        if wrong:
            p.error(message)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    for add_options in (_add_model_and_tables, _add_training, _add_adapter, _add_references, _add_penalties,
                        _add_local_rules, _add_outputs):
        add_options(p)
    args = p.parse_args(argv)
    for name in ("terms", "loss_terms", "freeze", "add_terms", "drop_terms", "scale_fixed"):
        setattr(args, name, _names(getattr(args, name)))
    args.weights = {k: float(v) for k, v in (item.split("=") for item in args.weights.split(",") if item)}
    args.eval_steps = sorted({int(s) for s in args.eval_steps.split(",") if s} | {args.steps})
    args.folds = set(args.folds.split(","))
    _check(p, args)
    return args
