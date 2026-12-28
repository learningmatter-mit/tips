"""Headline metrics and the markdown report of the benchmark."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from tips.fit.train.benchmark_metrics import ONSET_DG_MEV
from tips.fit.train.benchmark_queries import CATEGORIES

HEADLINE_SPLITS = CATEGORIES
Put = Callable[[str, str, Any], None]


def fmt(value: Any, digits: int = 2) -> str:
    """A float with ``digits`` decimals, "-" for a missing one, any other value as text."""

    if value is None:
        return "-"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}" if math.isfinite(float(value)) else "-"
    return str(value)


def markdown_table(frame: pd.DataFrame) -> str:
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    rule = "|" + "---|" * len(frame.columns)
    body = [
        "| " + " | ".join(fmt(v, 1).replace("|", "/") for v in row) + " |" for row in frame.itertuples(index=False)
    ]
    return "\n".join([header, rule, *body])


# Headline ------------------------------------------------------------------------------------------------------------


def _headline_experimental(put: Put, exp: dict[str, Any], modes: dict[str, int]) -> None:
    m, md_mode = modes["physical"], modes["md"]
    physical = exp["summary"]["modes"].get(str(m), {})
    for kind, unit in (("temperature", "K"), ("pressure", "GPa")):
        for category in HEADLINE_SPLITS:
            s = physical.get(f"headline/{kind}", {}).get(category, {})
            if not s.get("n"):
                continue
            put(f"exp {kind}: transitions", category, s["n"])
            put(f"exp {kind}: crossing found (mode {m})", category, s["found_fraction"])
            put(f"exp {kind}: within 25% (mode {m})", category, s["within_25pct"])
            put(f"exp {kind}: median |error| {unit} (found, mode {m})", category, s["median_abs_error"])
            put(f"exp {kind}: median dG(exp) meV (mode {m})", category, s["dg_at_exp_median_meV"])
    md = exp["summary"].get("md_vs_experiment")
    if md:
        at = "exp temperature:"
        put(f"{at} pairs with an MD crossing (of {exp['transitions']})", "all", md["n"])
        put(f"{at} MD crossing - experiment MAE K (UMA PES error)", "all", md["mae_K"])
        error, found = md.get(f"mode{md_mode}_vs_md_mae_K"), md.get(f"mode{md_mode}_found_fraction")
        put(f"{at} mode {md_mode} crossing - MD crossing MAE K (found)", "all", error)
        put(f"{at} mode {md_mode} crossing found where MD crosses", "all", found)
    # merging pairs (displacive phases, polytypes) are scored at the onset of |dG| < 1 meV
    for category in HEADLINE_SPLITS:
        s = physical.get("onset_rule/headline/temperature", {}).get(category, {})
        if not s.get("n"):
            continue
        for name, value in (
            ("merging pairs (onset rule)", s.get("merging", 0)),
            (f"crossing or onset found (mode {m})", s["found_fraction"]),
            (f"within 25%, onset rule (mode {m})", s["within_25pct"]),
            (f"median |error| K (found, onset rule, mode {m})", s["median_abs_error"]),
            (f"onset found, merging pairs (mode {m})", s.get("merging_found_fraction")),
            (f"onset median |error| K (merging pairs, mode {m})", s.get("merging_median_abs_error")),
        ):
            put(f"exp temperature: {name}", category, value)


def _headline_md(put: Put, md: dict[str, Any]) -> None:
    table = pd.DataFrame(md["table"])
    for pressure in ("P=0", "P>0"):
        for category in HEADLINE_SPLITS:
            sel = table[(table.subset == "clean") & (table.pressure == pressure) & (table.category == category)]
            if len(sel) and sel.pair_states.iloc[0]:
                r = sel.iloc[0]
                put(f"MD pairs {pressure}: sign accuracy (|dG|>=1 meV)", category, r.sign_accuracy)
                put(f"MD pairs {pressure}: sign accuracy 1-10 meV", category, r.sign_accuracy_close)
                put(f"MD pairs {pressure}: dG MAE meV", category, r.dg_mae_meV)
    for category in HEADLINE_SPLITS:
        c = md["crossings"].get(category, {})
        if c.get("md_crossing_pairs"):
            names = {
                "pairs": "md_crossing_pairs",
                "recall": "recall",
                "false-crossing rate": "false_crossing_rate",
                "T MAE K (found)": "T_mae_K",
                "recall (formula-balanced)": "recall_formula_balanced",
                "T MAE K (found, formula-balanced)": "T_mae_formula_balanced_K",
            }
            for t in (100, 50):
                if f"within_{t}K_all" in c:
                    names[f"within {t} K (all)"] = f"within_{t}K_all"
                    names[f"within {t} K (all, formula-balanced)"] = f"within_{t}K_all_formula_balanced"
            for name, key in names.items():
                put(f"MD crossings: {name}", category, c.get(key))
        g = md["ground_state"].get(category, {})
        if g.get("states"):
            put("MD ground-state polymorph accuracy", category, g.get("accuracy"))


def _headline_scorecard(put: Put, report: dict[str, Any]) -> None:
    """The QHA test, MD test and static rows (test split, under "all")."""

    qha = report.get("qha", {}).get("scorecard")
    if qha:
        for key in ("G", "S", "Cp", "V", "B", "a"):
            put(f"QHA test {key} interp<Tm", "all", qha.get(f"{key} interp<Tm"))
        for key in ("G all", "% mat Cp<0"):
            put(f"QHA test {key}", "all", qha.get(key))
    polymorphs = report.get("qha", {}).get("polymorphs")
    if polymorphs:
        put("QHA test polymorph dG MAE meV 1000K", "all", polymorphs.get("dG MAE 1000K"))
    if qha and "G near-grid" in qha:
        for key in ("G near-grid<Tm", "G near-grid", "V near-grid<Tm", "B near-grid<Tm", "G compressed-edge"):
            put(f"QHA test {key}", "all", qha.get(key))
    md = report.get("md_test", {}).get("scorecard")
    if md:
        for key in ("MD dG MAE clean", "MD G MAE P=0", "MD G MAE P>0 clean"):
            put(f"MD test {key}", "all", md.get(key))
    static = report.get("static", {}).get("metrics")
    if static:
        for population in ("QHA", "MD-only"):
            if static.get(f"{population} nodes"):
                put(f"static test: H MAE meV ({population})", "all", static.get(f"{population} H MAE meV"))
                put(f"static test: V MAE % ({population})", "all", static.get(f"{population} V MAE %"))
                high = static.get(f"{population} H MAE meV 20-40GPa")
                put(f"static test: H MAE meV 20-40 GPa ({population})", "all", high)


def headline(report: dict[str, Any], modes: dict[str, int]) -> dict[str, dict[str, Any]]:
    """Key metrics as {metric: {split category: value}}."""

    out: dict[str, dict[str, Any]] = {}

    def put(metric: str, category: str, value: Any) -> None:
        out.setdefault(metric, {})[category] = value

    if report.get("experimental"):
        _headline_experimental(put, report["experimental"], modes)
    if report.get("md_polymorphs"):
        _headline_md(put, report["md_polymorphs"])
    _headline_scorecard(put, report)
    return out


# Markdown ------------------------------------------------------------------------------------------------------------


def _row(*cells: Any) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def _experimental_lines(rows: pd.DataFrame, m: int) -> list[str]:
    lines = [
        "",
        f"## Experimental transitions (mode {m}; T in K, P in GPa)",
        "",
        ("Headline subset: not flagged as an expected PBE failure, value and mapping confidence at least medium.  "
        "Status: found / below_range (high phase stable on the whole grid) / above_range / inverted."),
        "",
        "| id | split | exp | pred | status | dG(exp) meV | MD crossing | conf. | flag |",
        "|---|---|---:|---:|---|---:|---:|---|---|",
    ]
    for r in rows.itertuples():
        digits = 2 if r.unit == "GPa" else 0
        lines.append(
            _row(
                r.id,
                r.category,
                fmt(r.x_exp, digits),
                fmt(getattr(r, f"m{m}_x_pred"), digits),
                getattr(r, f"m{m}_status"),
                fmt(getattr(r, f"m{m}_dg_at_exp_meV"), 1),
                fmt(getattr(r, "T_md", math.nan), 0),
                f"{r.value_confidence[0]}/{r.mapping_confidence[0]}",
                "PBE" if r.pbe_failure_expected else "",
            )
        )
    if f"m{m}_merging" not in rows:
        return lines
    lines += [
        "",
        (f"Onset rule (mode {m}): temperature pairs whose reference merges instead of crossing "
        f"(clean MD |dG| <= {ONSET_DG_MEV:g} meV/atom at and above the experimental T, or at the "
        f"highest MD T below it; without clean MD states, a predicted dG that never falls below "
        f"-{ONSET_DG_MEV:g} meV/atom once below +{ONSET_DG_MEV:g}) are scored at the onset, the first T "
        f"where the predicted dG falls below {ONSET_DG_MEV:g} meV/atom; the others keep their crossing."),
        "",
        "| id | split | headline | basis | exp | onset | onset status | crossing |",
        "|---|---|---|---|---:|---:|---|---:|",
    ]
    for r in rows[rows[f"m{m}_merging"].eq(True)].itertuples():
        basis = "MD" if r.md_merging in (True, False) else "predicted"
        onset, status = fmt(getattr(r, f"m{m}_onset_x"), 0), getattr(r, f"m{m}_onset_status")
        crossing = fmt(getattr(r, f"m{m}_x_pred"), 0)
        lines.append(
            _row(r.id, r.category, "yes" if r.headline else "", basis, fmt(r.x_exp, 0), onset, status, crossing)
        )
    return lines


def _md_lines(md: dict[str, Any]) -> list[str]:
    lines = [
        "",
        f"## MD polymorph pairs (mode {md['mode']}, clean states)",
        "",
        "| P | split | pair states | pairs | sign acc | close sign acc (1-10 meV) | dG MAE | dG median |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    table = pd.DataFrame(md["table"])
    for r in table[table.subset == "clean"].itertuples():
        if r.pair_states:
            signs = fmt(r.sign_accuracy, 3), fmt(r.sign_accuracy_close, 3)
            errors = fmt(r.dg_mae_meV), fmt(r.dg_median_error_meV)
            lines.append(_row(r.pressure, r.category, r.pair_states, fmt(r.pairs, 0), *signs, *errors))
    lines += [
        "",
        "| crossings | split | MD-crossing pairs | recall | false-crossing rate | T MAE (found) K | median signed K |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for category, c in md["crossings"].items():
        if c.get("pairs"):
            rates = fmt(c.get("recall"), 3), fmt(c.get("false_crossing_rate"), 3)
            errors = fmt(c.get("T_mae_K"), 0), fmt(c.get("T_median_signed_error_K"), 0)
            lines.append(_row("zero P", category, c.get("md_crossing_pairs"), *rates, *errors))
    within = {k: c for k, c in md["crossings"].items() if "within_100K_all" in c}
    if within:
        lines += [
            "",
            "Model crossing within 100 / 50 K of the MD crossing, over ALL MD-crossing pairs (misses fail; "
            "pair-weighted, formula-balanced): "
            + "; ".join(
                f"{k} {fmt(c['within_100K_all'], 3)} / {fmt(c['within_50K_all'], 3)}, "
                f"{fmt(c['within_100K_all_formula_balanced'], 3)} / {fmt(c['within_50K_all_formula_balanced'], 3)}"
                for k, c in within.items()
            ),
        ]
    ground = (f"{k} {fmt(v.get('accuracy'), 3)} ({v.get('states')})" for k, v in md["ground_state"].items())
    return [*lines, "", "Ground-state polymorph identified (zero P, MD margin >= 1 meV/atom): " + ", ".join(ground)]


def _values(scores: dict[str, Any], keys: Any = None) -> str:
    return ", ".join(f"{k} {fmt(scores.get(k), 3)}" for k in (scores if keys is None else keys))


def _qha_lines(qha: dict[str, Any]) -> list[str]:
    s = qha["scorecard"]
    fields = {"G": "meV", "V": "A3", "S": "J/mol/K", "Cp": "J/mol/K", "B": "GPa", "a": "1e-5/K"}

    def rows(names: Any, columns: tuple[str, ...]) -> list[str]:
        return [_row(f"{k} ({fields[k]})", *(fmt(s.get(f"{k} {c}"), 3) for c in columns)) for k in names]

    lines = [
        "",
        "## QHA test scorecard (volume window of the run's cache)",
        "",
        "| field | all | interp | interp<Tm |",
        "|---|---:|---:|---:|",
        *rows(fields, ("all", "interp", "interp<Tm")),
    ]
    extra = [f"G interp<Tm@{p}GPa" for p in (0, 20, 40)]
    extra += ["Cp ratio 10K", "% mat Cp<0", "% mat S<0", "V bias 1000K %", "V bias 2000K %"]
    lines += ["", _values(s, extra)]
    if "G near-grid" in s:
        lines += [
            "",
            ("Near the volume grid (grid position u = (V - vmin) / (vmax - vmin); near-grid: "
            "-0.2 <= u <= 1, compressed-edge: -0.2 <= u < 0):"),
            "",
            "| field | near-grid | near-grid<Tm | compressed-edge | compressed-edge<Tm |",
            "|---|---:|---:|---:|---:|",
            *rows("GVB", ("near-grid", "near-grid<Tm", "compressed-edge", "compressed-edge<Tm")),
            "",
            _values(s, ("near-grid state share", "compressed-edge state share")),
        ]
    if qha.get("polymorphs"):
        lines += ["", "QHA test polymorph pairs (P = 0): " + _values(qha["polymorphs"])]
    return lines


def _static_lines(static: dict[str, Any]) -> list[str]:
    s = static["metrics"]
    lines = [
        "",
        "## Static isotherm vs UMA relaxed nodes (test materials)",
        "",
        (f"Nodes of `{static['nodes_root']}`: H = E + PV - E_center and V at the node pressures (0-40 GPa) "
        "against the model's static isotherm; node-weighted; bands exclude the center node."),
        "",
        ("| population | materials | nodes | H MAE meV | H 0.5-20 GPa | H 20-40 GPa | H bias "
        "| V MAE % | V 0.5-20 GPa | V 20-40 GPa | V bias % |"),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for population in ("QHA", "MD-only", "all"):
        if s.get(f"{population} nodes"):
            values = [
                fmt(s.get(f"{population} {quantity} {name}"), digits)
                for quantity, unit, digits in (("H", "meV", 2), ("V", "%", 3))
                for name in (f"MAE {unit}", f"MAE {unit} 0.5-20GPa", f"MAE {unit} 20-40GPa", f"bias {unit}")
            ]
            lines.append(_row(population, s[f"{population} materials"], s[f"{population} nodes"], *values))
    return lines


def render_markdown(
    report: dict[str, Any],
    exp_rows: pd.DataFrame | None,
    focus: pd.DataFrame | None,
    modes: dict[str, int],
) -> str:
    """The report as markdown: ``report`` as written to report.json with its experimental and Ti/Zr tables."""

    meta = report["meta"]
    lines = [
        f"# TIPS benchmark: {meta['run']}",
        "",
        (f"Checkpoint `{meta['checkpoint']}` (step {meta.get('step')}); config `{meta['config']}`; "
        f"cache view `{meta['cache_view']}`.  {meta['created']} on {meta['device']}, {meta['runtime_s']:.0f} s; "
        f"code {meta['code_version']}; reference table v{meta['reference_table_version']}."),
        "",
        ("Splits: *trained* = every material of the pair is in the run's training split, *held-out* = none is, "
        "*mixed* = one is."),
        "",
        ("Experimental and Ti/Zr sections use the CPU torch backend (crossings of near-degenerate pairs move "
        "by up to ~100 K between backends); MD sections use the device above; QHA/MD-test rows come from "
        "RUN/evaluation."),
        "",
        "## Headline",
        "",
        "| metric | " + " | ".join(HEADLINE_SPLITS) + " |",
        "|---|" + "---:|" * len(HEADLINE_SPLITS),
    ]
    lines += [_row(key, *(fmt(v.get(c), 3) for c in HEADLINE_SPLITS)) for key, v in report["summary"].items()]
    if exp_rows is not None and len(exp_rows):
        lines += _experimental_lines(exp_rows, modes["physical"])
    if report.get("md_polymorphs"):
        lines += _md_lines(report["md_polymorphs"])
    if report.get("qha", {}).get("scorecard"):
        lines += _qha_lines(report["qha"])
    if report.get("md_test", {}).get("scorecard"):
        lines += ["", "## MD test states and pressure pairs", "", _values(report["md_test"]["scorecard"])]
    if report.get("static", {}).get("metrics"):
        lines += _static_lines(report["static"])
    if focus is not None and len(focus):
        lines += ["", "## Ti/Zr and rare-earth pairs", "", markdown_table(focus)]
    return "\n".join([*lines, ""])
