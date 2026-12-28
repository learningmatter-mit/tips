"""The report of an alloy fit (tips.fit.alloy): the alloy before and after the fit against the measured data (fitted and
held out), the member choice, the fit's course and its mixing reset, and the replayed errors of the experimental level
before and after; for an alloy with phase diagrams also a figure of the gap.

    python -m tips.alloys.calibration.report RUN [--markdown FILE] [--figure FILE]

RUN is a fit's directory RUNS/NAME/<alloy>/<trunk> (its plan.json).  A quantity whose output is missing shows as
"pending".
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from .common import KB_EV, System
from .records import flatten
from .targets import BRANCHES, critical_target, diagram_targets, diagram_temperatures, measured

TRUNK = {"esen": "TIP-eSEN", "painn": "TIP-PaiNN"}
INK = "#262626"
MODELS = (("before", "before fitting"), ("fitted", "fitted"))
ADAPTER_METRICS = (("all.G_SER_mae_meV", "G [meV/atom]"), ("all.Cp_mae", "C_P [J/(K mol-atom)]"),
                   ("all.S_mae", "S [J/(K mol-atom)]"), ("all.S298_mae", "S_298 [J/(K mol-atom)]"))


def load(path: Path):
    return json.loads(Path(path).read_text()) if Path(path).is_file() else None


class Run:
    """One fit: its plan, member choice and the two models' results."""

    def __init__(self, directory: str | Path):
        self.dir = Path(directory)
        self.plan = load(self.dir / "plan.json")
        if self.plan is None:
            raise SystemExit(f"{self.dir}: no plan.json (a fit's directory RUNS/NAME/<alloy>/<trunk>)")
        self.trunk = self.plan["trunk"]
        self.cfg = self.plan["config"]["resolved"]
        self.system = System(**self.cfg["system"])
        self.fitted_T = [float(T) for T in self.cfg["fit"]["T_K"]]
        self.held_T = [float(T) for T in (self.cfg.get("heldout") or {}).get("T_K", [])]
        self.select = load(self.dir / "select.json")
        self.member = self.select["member"] if self.select else self.plan["member"]
        self.fit = Path(self.plan["roots"]["fit"])

    def results(self, which: str) -> Path:
        return Path(self.plan["models"][which]["dir"]) / "results"

    @property
    def title(self) -> str:
        member = "member pending" if self.member is None else f"member {self.member}"
        return f"{'–'.join(self.system.elements)}, {TRUNK[self.trunk]} {member}"

    @property
    def seeds(self) -> list[int]:
        return [int(s) for s in self.plan["boundaries"]["seeds"]]

    def monte_carlo(self, which: str, kind: str, seed: int) -> dict | None:
        """The output of ``baselines`` ``kind`` with one seed."""

        return load(self.results(which) / "mc" / f"{kind}_{self.system.key}_experimental_mean_s{seed}.json")


# ---- the miscibility gap against phase diagrams


def gap(run: Run, which: str, seed: int) -> dict | None:
    """{T: (x_lo, x_hi) or None (one phase)} of one Monte Carlo seed."""

    d = run.monte_carlo(which, "binodals", seed)
    if d is None:
        return None
    return {float(r["T_K"]): (tuple(r["x"]) if r["status"] == "two-phase" else None) for r in d["rows"]}


def critical(run: Run, which: str, seed: int, gaps: dict | None) -> dict | None:
    """One seed's critical point: "T_c", the crossing of the cumulants of two lattice sizes or None, "T_max", the grid's
    top, and "x_c", the mean composition at T_c (at the top without a crossing).  When the seed's binodals ``gaps`` are
    one phase already at the grid's bottom, "below" is the bracket (highest two-phase T or None, lowest one-phase T)."""

    d = run.monte_carlo(which, "tc", seed)
    if not d:
        return None
    rows, cross = d["rows"], d.get("crossings") or []
    t_c = float(cross[0]["T_K"]) if cross else None
    t_max = max(r["T_K"] for r in rows)
    below = None
    if t_c is None and gaps:
        one = sorted(T for T, x in gaps.items() if x is None)
        if one and one[0] <= min(r["T_K"] for r in rows):
            below = (max([T for T, x in gaps.items() if x is not None and T < one[0]], default=None), one[0])
    xs = []
    for size in sorted({r["L"] for r in rows}):
        pts = sorted((r["T_K"], r["x_mean"]) for r in rows if r["L"] == size)
        xs.append(np.interp(t_c if t_c is not None else pts[-1][0], [p[0] for p in pts], [p[1] for p in pts]))
    return {"T_c": t_c, "T_max": float(t_max), "below": below, "x_c": float(np.mean(xs))}


def seeded(run: Run, which: str) -> tuple[dict, list]:
    """({T: (mean[2], sd[2], number of two-phase seeds, number of seeds)}, with mean None when no seed has two phases,
    and [critical or None] per seed)."""

    gaps = {seed: gap(run, which, seed) for seed in run.seeds}
    rows = {}
    for T in sorted({T for g in gaps.values() if g for T in g}):
        done = [g[T] for g in gaps.values() if g and T in g]
        xs = np.array([x for x in done if x])
        if len(xs):
            rows[T] = (xs.mean(axis=0), xs.std(axis=0, ddof=1) if len(xs) > 1 else np.full(2, np.nan), len(xs),
                       len(done))
        else:
            rows[T] = (None, None, 0, len(done))
    return rows, [critical(run, which, seed, gaps[seed]) for seed in run.seeds]


def fmt_gap(v) -> str:
    if v is None:
        return "pending"
    mean, sd, n, seeds = v
    if mean is None:
        return "one phase"
    s = f"{100 * mean[0]:.1f}–{100 * mean[1]:.1f}"
    if n > 1 and np.all(np.isfinite(sd)):
        s += f" (±{100 * sd[0]:.2f}/{100 * sd[1]:.2f})"
    if n < seeds:
        s += f", {n} of {seeds} seeds two-phase"
    return s


def fmt_one(c: dict) -> str:
    """One seed's T_c, or its bracket below the grid ("1300–1400", "< 1400") or above it ("> T_max")."""

    if c["T_c"] is not None:
        return f"{c['T_c']:.0f}"
    if c.get("below"):
        lo, hi = c["below"]
        return f"{lo:.0f}–{hi:.0f}" if lo is not None else f"< {hi:.0f}"
    return f"> {c['T_max']:.0f}"


def fmt_tc(crit: list) -> str:
    """The mean and standard deviation of T_c over the seeds, and each seed's."""

    done = [c for c in crit if c is not None]
    if not done:
        return "pending"
    per = ", ".join(fmt_one(c) for c in done)
    crossed = [c["T_c"] for c in done if c["T_c"] is not None]
    if len(crossed) == len(done) and len(crossed) > 1:
        return f"{np.mean(crossed):.0f} ± {np.std(crossed, ddof=1):.0f} (seeds: {per})"
    return f"{crossed[0]:.0f}" if len(crossed) == len(done) else f"seeds: {per}"


def gap_errors(rows: dict, crit: list, target: dict, parts, T_c: float | None) -> str:
    """One model's mean absolute error over the temperatures of each part (name, temperatures), and its T_c error."""

    out = []
    for name, temps in parts:
        two = [T for T in temps if T in rows and rows[T][0] is not None]
        errs = [abs(rows[T][0][i] - target[T][branch][0]) for T in two for i, branch in enumerate(BRANCHES)]
        if errs:
            out.append(f"{name} MAE {100 * np.mean(errs):.1f} at.% over {len(errs)} points")
        one = [f"{T:.0f}" for T in temps if T in rows and rows[T][0] is None]
        if one:
            out.append(f"one phase at {', '.join(one)} K ({name}; measured two-phase)")
    done = [c for c in crit if c is not None]
    crossed = [c["T_c"] for c in done if c["T_c"] is not None]
    if T_c is None or not done:
        pass
    elif len(crossed) == len(done):
        out.append(f"T_c error {np.mean(crossed) - T_c:+.0f} K")
    elif all(c["below"] for c in done):
        his = [c["below"][1] for c in done]
        los = [c["below"][0] for c in done if c["below"][0] is not None]
        span = (f"between {min(los) - T_c:+.0f} and {max(his) - T_c:+.0f} K" if len(los) == len(done) else
                f"below {max(his) - T_c:+.0f} K")
        out.append(f"T_c error {span} (the gap closes below the T_c grid)")
    return "; ".join(out) if out else "pending"


def gap_section(run: Run) -> list[str]:
    """The two compositions of the gap (at.% of the second element) and T_c against the measured diagrams, mean and
    spread over the seeds."""

    diagrams = run.cfg["diagrams"]
    target = {T: diagram_targets(diagrams, T) for T in sorted({*run.fitted_T, *run.held_T})}
    cols = [seeded(run, which) for which, _ in MODELS]
    lines = [(f"Boundaries in at.% {run.system.elements[1]} (* fitted; the others held out); the models: mean (± sd) "
              f"over {len(run.seeds)} Monte Carlo seeds."), "",
             "| T [K] | measured: mean (spread) | before fitting | fitted |", "|---|---|---|---|"]
    for T, branches in target.items():
        (x_lo, s_lo), (x_hi, s_hi) = (branches[b] for b in BRANCHES)
        lines.append(f"| {T:.0f}{'*' if T in run.fitted_T else ''} | {100 * x_lo:.1f}–{100 * x_hi:.1f} "
                     f"({100 * s_lo:.1f}/{100 * s_hi:.1f}) | " + " | ".join(fmt_gap(rows.get(T)) for rows, _ in cols)
                     + " |")
    crit = critical_target(diagrams)
    if crit:
        lines.append(f"| T_c [K] | {crit['T_K']:.0f} (± {crit['spread_K']:.0f}) | "
                     + " | ".join(fmt_tc(tcs) for _, tcs in cols) + " |")
    lines.append("")
    parts = (("held out", run.held_T), ("fitted", run.fitted_T))
    lines += [f"- {label}: " + gap_errors(rows, tcs, target, parts, crit["T_K"] if crit else None)
              for (_, label), (rows, tcs) in zip(MODELS, cols, strict=True)]
    return lines + [""]


# ---- measured compositions of a table


def model_points(run: Run, which: str) -> dict | None:
    """{(T, branch): x or None (one phase)} of one model."""

    if run.system.phase is None:
        rows, _ = seeded(run, which)
        return {(T, branch): None if v[0] is None else float(v[0][i]) for T, v in rows.items()
                for i, branch in enumerate(BRANCHES)} or None
    d = load(run.results(which) / "dilute" / f"{run.system.key}_experimental.json")
    if d is None:
        return None
    log10_x = d["sizes"][str(run.cfg["fit"].get("size", min(map(int, d["sizes"]))))]["log10_x"]
    return {(T, "lo"): 10.0 ** x for T, x in zip(d["T_K"], log10_x, strict=True)}


def vant_hoff(T, log10_x) -> tuple[float, float]:
    """(solution enthalpy, its standard error) [eV], -k_B ln(10) times the least-squares slope of log10 x on 1/T."""

    T, y = np.asarray(T, float), np.asarray(log10_x, float)
    X = np.column_stack([np.ones_like(T), 1.0 / T])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    s2 = float(np.sum((y - X @ coef) ** 2)) / max(len(T) - 2, 1)
    se = float(np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1]))
    f = -KB_EV * np.log(10.0)
    return float(f * coef[1]), float(abs(f) * se)


def points_errors(run: Run, points: dict | None, targets: list) -> str:
    """One model's mean |log10 error| of the held-out and fitted compositions, and the solution enthalpy of a dilute
    alloy."""

    if not points:
        return "pending"
    done = [t for t in targets if points.get((t.T_K, t.branch)) is not None]
    text = []
    for name, temps in (("held out", run.held_T), ("fitted", run.fitted_T)):
        errors = [abs(np.log10(points[t.T_K, t.branch] / t.x)) for t in done if t.T_K in temps]
        if errors:
            text.append(f"{name} mean |log10 error| {np.mean(errors):.2f} (a factor {10 ** np.mean(errors):.2f}) over "
                        f"{len(errors)} compositions")
    if run.system.phase is not None and len(done) > 1:
        T = [t.T_K for t in done]
        dh, se = vant_hoff(T, [np.log10(points[t.T_K, t.branch]) for t in done])
        mh, mse = vant_hoff(T, [np.log10(t.x) for t in done])
        text.append(f"solution enthalpy {dh:.2f} ± {se:.2f} eV (measured {mh:.2f} ± {mse:.2f} eV, "
                    f"{min(T):.0f}–{max(T):.0f} K)")
    return "; ".join(text) if text else "one phase at every temperature"


def points_section(run: Run) -> list[str]:
    targets = sorted(measured(run.cfg, run.system, [*run.fitted_T, *run.held_T]), key=lambda t: (t.T_K, t.branch))
    cols = [model_points(run, which) for which, _ in MODELS]
    lines = ["log10(model / measured) of each composition (* fitted; the others held out).", "",
             f"| T [K] | solution | measured x_{run.system.elements[1]} | before fitting | fitted |", "|---" * 5 + "|"]
    for t in targets:
        cells = ["pending" if not c or (t.T_K, t.branch) not in c else "one phase" if c[t.T_K, t.branch] is None
                 else f"{np.log10(c[t.T_K, t.branch] / t.x):+.2f}" for c in cols]
        lines.append(f"| {t.T_K:.0f}{'*' if t.T_K in run.fitted_T else ''} | "
                     f"{run.system.elements[BRANCHES.index(t.branch)]}-rich | {t.x:.3g} | " + " | ".join(cells) + " |")
    lines.append("")
    lines += [f"- {label}: " + points_errors(run, points, targets)
              for (_, label), points in zip(MODELS, cols, strict=True)]
    return lines + [""]


# ---- the fit


def fit_course(run: Run) -> list[str]:
    """The member choice, the fit's rounds and stop, its wall time and the mixing reset."""

    lines = []
    if run.select is None:
        lines.append("- member choice: pending")
    elif run.select.get("given"):
        lines.append(f"- member {run.member}: given (--member)")
    else:
        ranked = ", ".join(f"{r['member']} ({r['loss']:.3g})" for r in run.select["ranking"])
        lines.append(f"- member {run.member}: the lowest starting loss; members by starting loss: {ranked}")
    history = run.fit / "history.jsonl"
    if not history.is_file():
        return lines + ["- fit: pending", ""]
    first = last = final = None
    accepted = steps = 0
    for line in history.read_text().splitlines():
        r = json.loads(line)
        t = datetime.strptime(r["time"], "%Y-%m-%d %H:%M:%S")
        first = first or t
        if r["event"] == "obs_step":
            steps += 1
            accepted += r.get("accepted") is not None
        if r["event"] == "final":
            final, last = r, t
    if final is None:
        return lines + [f"- fit: running ({steps} boundary steps so far)", ""]
    if final.get("stopped") is not None:
        how = f"stopped at round {final['stopped']}, the adapter of round {final['best_round']} kept"
    else:
        how = f"every round ran ({final['round']}), the last adapter kept"
    lines.append(f"- fit: {how}; loss {final['loss']:.3g} at the fitted data; {accepted} of {steps} boundary steps "
                 f"accepted; {(last - first).total_seconds() / 60:.0f} min")
    mixing = load(run.fit / "mixing_reset.json")
    for record in (mixing or {}).get("systems", {}).values():
        note = f"{record['decision']}, {record['reason']}"
        for pair, shift in mixing.get("shifts", {}).items():
            if "shift_meV_per_atom" in shift:
                lo, hi = (shift["shift_meV_per_atom"][k] for k in ("min", "max"))
                note += f"; shift {lo:+.1f} to {hi:+.1f} meV/atom over the {shift['cells']} {pair} cells"
        lines.append(f"- mixing reset: {note}")
    return lines + [""]


def replay_section(run: Run) -> list[str]:
    """The experimental level's errors on the member's training data before and after the fit."""

    start, final = load(run.fit / "experimental_start.json"), load(run.fit / "experimental_final.json")
    if start is None or final is None:
        return ["Replayed errors of the experimental level: pending", ""]
    a, b = flatten(start), flatten(final)
    lines = ["Replayed errors of the experimental level on the member's training data.", "",
             "| mean absolute error | starting adapter | fitted | change |", "|---|---|---|---|"]
    lines += [f"| {label} | {a[k]:.4g} | {b[k]:.4g} | {b[k] - a[k]:+.4f} |" for k, label in ADAPTER_METRICS
              if k in a and k in b]
    return lines + [""]


# ---- the figure of the gap


def _plot_model(ax, rows: dict, crit: list, top: float, label: str, color, ms: float, order: int,
                n_arrows: int) -> bool:
    """One model's gap and critical point.  A T_c above the plotted range (up to ``top``) or the grid is an arrow with
    its value (then True); one below the grid has no marker."""

    rows = {T: v for T, v in rows.items() if v[0] is not None}
    if not rows:
        return False
    T = sorted(rows)
    for i in (0, 1):
        ax.plot([rows[t][0][i] for t in T], T, color=color, lw=1.0, marker="o", ms=2.5,
                label=label if i == 0 else None, zorder=3)
    done = [c for c in crit if c is not None]
    crossed = [c for c in done if c["T_c"] is not None]
    all_crossed = bool(done) and len(crossed) == len(done)
    if all_crossed and np.mean([c["T_c"] for c in crossed]) <= top - 10:
        ax.plot([c["x_c"] for c in crossed], [c["T_c"] for c in crossed], ls="none", marker="o", ms=1.5,
                color=color, mec=INK, mew=0.3, zorder=5 + order)
        ax.plot([np.mean([c["x_c"] for c in crossed])], [np.mean([c["T_c"] for c in crossed])], ls="none",
                marker="D", ms=ms, color=color, mec=INK, mew=0.5, zorder=5 + order)
    elif done and not all(c["below"] for c in done):
        x_c = float(np.mean([c["x_c"] for c in done]))
        text = (f"$T_c$ = {np.mean([c['T_c'] for c in crossed]):.0f} K" if all_crossed
                else f"$T_c$ > {max(c['T_max'] for c in done):.0f} K")
        ax.annotate("", xy=(x_c, top - 5), xytext=(x_c, top - 85),
                    arrowprops={"arrowstyle": "->", "color": color, "lw": 0.8})
        ax.text(x_c + 0.015, top - 45 - 55 * n_arrows, text, ha="left", va="center", color=color)
        return True
    return False


def _plot_measured(ax, diagrams: dict) -> None:
    """The measured mean and sigma, the measured critical point and its lower bound."""

    for k, T in enumerate(diagram_temperatures(diagrams)):
        for i, (x, sigma) in enumerate(diagram_targets(diagrams, T).values()):
            ax.errorbar(x, T, xerr=sigma, fmt="s", ms=3, color=INK, mfc="white", elinewidth=0.8,
                        capsize=1.5, zorder=4, label="measured mean ± σ" if i == k == 0 else None)
    crit = critical_target(diagrams)
    if crit is None:
        return
    ax.errorbar([crit["x"]], [crit["T_K"]], yerr=[crit["spread_K"]], fmt="*", ms=7, color=INK, mfc="white",
                elinewidth=0.8, capsize=1.5, zorder=6, label="measured $T_c$ ± spread")
    if crit["lower_bound"]:
        T, x = crit["lower_bound"]
        ax.plot([x - 0.03, x + 0.03], [T, T], color=INK, lw=0.8, zorder=6, label=f"lower bound: $T_c$ ≥ {T:.0f} K")
        ax.annotate("", xy=(x, T + 45), xytext=(x, T), arrowprops={"arrowstyle": "->", "color": INK, "lw": 0.6})


def figure(run: Run, path: Path) -> None:
    """The gap before fitting and fitted, with each seed's T_c (dots) and their mean (diamond)."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.colors
    import matplotlib.pyplot as plt

    from . import canvas

    temps = [*run.plan["boundaries"]["binodal_T"], *run.plan["boundaries"]["tc_T"]]
    top = max(temps) + 50
    light = tuple(1.0 - 0.55 * (1.0 - np.array(matplotlib.colors.to_rgb("C5"))))  # C5 mixed with white
    fig, ax = plt.subplots(figsize=(4.2, 3.0), layout="constrained")
    n_arrows = 0
    for order, ((which, label), (color, ms)) in enumerate(zip(MODELS, ((light, 4.5), ("C3", 5.5)), strict=True)):
        n_arrows += _plot_model(ax, *seeded(run, which), top, label, color, ms, order, n_arrows)
    _plot_measured(ax, run.cfg["diagrams"])
    ax.set_title(f"{TRUNK[run.trunk]}, member {run.member}", loc="left")
    ax.set_xlabel(f"$x_{{\\mathrm{{{run.system.elements[1]}}}}}$")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(min(temps) - 50, top)
    ax.set_ylabel("T [K]")
    ax.plot([], [], ls="none", marker="D", ms=4, color="white", mec=INK, mew=0.5, label="model $T_c$ (seeds: dots)")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside right center", frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(fig, path)
    plt.close(fig)


def report(run: Run) -> str:
    config, package = Path(run.plan["config"]["path"]).name, run.plan["package"]["dir"]
    lines = [f"# {run.title}", "", f"Fit {run.plan['name']} ({run.dir}), config {config}, package {package}.", ""]
    lines += fit_course(run)
    lines += gap_section(run) if run.cfg.get("diagrams") else points_section(run)
    lines += replay_section(run)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", help="the fit's directory RUNS/NAME/<alloy>/<trunk>")
    parser.add_argument("--markdown", type=Path, default=None, help="write the report to this file too")
    parser.add_argument("--figure", type=Path, default=None, help="the figure (PNG or PDF) of an alloy with diagrams")
    args = parser.parse_args()
    run = Run(args.run)
    text = report(run)
    print(text)
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(text + "\n")
    if args.figure:
        if not run.cfg.get("diagrams"):
            raise SystemExit("--figure: the config has no diagrams")
        figure(run, args.figure)
        print(json.dumps({"figure": str(args.figure)}))


if __name__ == "__main__":
    main()
