"""The alloy calibration's driver: fine-tune one experimental adapter member on alloy phase boundaries (GPU + CPU).

    python -m tips.alloys.calibration.loop run --member 0 --config CONFIG.json --out DIR
    python -m tips.alloys.calibration.loop start --member 0 --config CONFIG.json --out DIR   (the starting loss only)

CONFIG holds the keys described in options, whose DEFAULT it updates.  Each round samples the alloy's expansion at the
current adapter (boundary_loss), takes up to ``obs_steps`` boundary steps with exact gradients and replays the
experimental level's loss (replay).  DIR gets history.jsonl, an adapter per round and adapter_final.  tips.fit.alloy
runs these commands as the jobs of a fit.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

from tips.fit import catalog

from .boundary_loss import BoundaryLoss
from .common import claim, jsonable
from .fit_data import load
from .members import adapter_member, model_spec
from .mixreset import apply_plan
from .options import group_of, group_scales, merged, select_parameters
from .records import headline

BETA2, EPS = 0.999, 1e-8  # Adam of the boundary steps


class ConvergenceStop:
    """The option ``stop``, applied to the loss at the start of each round.

    A round that does not lower the best loss by the fraction ``rel`` is a stall.  The fit ends after ``patience``
    stalls in a row (once ``min_rounds`` rounds have run), or at a loss of at most ``floor``."""

    def __init__(self, options: dict):
        self.options = options
        self.best, self.best_round, self.stall = math.inf, -1, 0

    def update(self, round_index: int, loss: float) -> dict:
        """The round's record; "stop" ends the fit, whose final adapter is that of ``best_round``."""

        o = self.options
        finite = math.isfinite(loss)
        self.stall = 0 if finite and loss < self.best * (1.0 - float(o["rel"])) else self.stall + 1
        if finite and loss < self.best:
            self.best, self.best_round = loss, round_index
        done = (finite and loss <= float(o["floor"])) or \
            (self.stall >= int(o["patience"]) and round_index >= int(o["min_rounds"]))
        return {"loss": loss, "best": self.best, "best_round": self.best_round, "stall": self.stall, "stop": done}


class AlloyFit:
    """One fit of one experimental member: ``start`` (the starting loss) or ``run`` (the fit)."""

    def __init__(self, config: dict, member_index: int, out: Path, model: str = "tip-esen", device: str = "cuda"):
        import torch

        self.cfg = merged(config)
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.log_file = open(self.out / "history.jsonl", "a", buffering=1)  # noqa: SIM115
        self.device = torch.device(device)
        self.member_index = member_index
        self.adapter_dir, self.overlay_dir = model_spec(model)["experimental"][member_index]
        self.member = adapter_member(self.adapter_dir, self.overlay_dir, device, label=f"member{member_index}")
        self.model = self.member.model
        self.params = select_parameters(self.model)
        self.lr_scales = group_scales(self.params, self.cfg["obs_lr_groups"])
        for _, p in self.params:
            p.requires_grad_(True)
        self.cells, data = load(self.cfg, self.member, self.device)
        self.temperatures = data.temperatures
        self.mixing = apply_plan(self.cfg, member_index, (self.adapter_dir, self.overlay_dir), self.cells.inputs,
                                 self.model)
        (self.out / "mixing_reset.json").write_text(json.dumps(self.mixing, indent=1, default=jsonable))
        self.boundaries = BoundaryLoss(self.cfg, data)
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        processes = max(1, min(int(self.cfg["mc"]["processes"]), cpus))
        self.pool = mp.get_context("spawn").Pool(processes)
        self.record({"event": "setup", "member": member_index, "adapter": self.adapter_dir, "processes": processes,
                     "overlay": self.overlay_dir, "parameters": int(sum(p.numel() for _, p in self.params)),
                     "cells": len(self.cells.ids), "mixing_reset": self.mixing_decision(), "config": self.cfg})

    def _load_replay(self) -> None:
        from .recipe import recipe_args
        from .replay import Replay

        options = self.cfg["replay"]
        saved = json.loads((Path(self.adapter_dir) / "experimental_adapter.json").read_text()).get("metadata", {})
        self.replay = Replay(self.model, recipe_args(options["recipe"], self.member_index), self.device,
                             trainable=[p for _, p in self.params], lr_scale=options["lr_scale"],
                             zeroed_metals=(saved.get("unidentified_metal_offsets") or {}).get("zeroed", []))
        self.replay_opt = self.replay.make_optimizer()

    # ---- utilities

    def mixing_decision(self) -> str:
        return self.mixing["systems"][self.boundaries.data.system.key]["decision"]

    def record(self, rec: dict) -> None:
        """Append to history.jsonl and print (without the configuration, at most 3000 characters)."""

        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}
        self.log_file.write(json.dumps(rec, default=jsonable) + "\n")
        print(json.dumps({k: v for k, v in rec.items() if k != "config"}, default=jsonable)[:3000])

    def theta(self) -> dict:
        return {n: p.detach().clone() for n, p in self.params}

    def set_theta(self, values: dict) -> None:
        import torch

        with torch.no_grad():
            for n, p in self.params:
                p.copy_(values[n])

    def evaluate(self) -> dict:
        """{T: G [cells]} at the fitted temperatures and the current adapter."""

        return self.cells.free_energies(self.temperatures)

    def vjp(self, grads: dict) -> None:
        """Accumulate sum over T of grads[T] . G_T(theta) into the parameters' .grad."""

        import torch

        temps, inputs = self.temperatures, self.cells.inputs
        pos = 0
        for chunk in inputs.chunks(self.cells.index, len(temps)):
            G = inputs.fields_torch(chunk, temps)["G"]
            w = np.stack([grads[T][pos:pos + len(chunk)] for T in temps], axis=1)
            (torch.as_tensor(w, dtype=torch.float64, device=self.device) * G).sum().backward()
            pos += len(chunk)

    # ---- Monte Carlo refresh

    def refresh(self, round_index: int, final: bool = False) -> tuple[float, dict]:
        """New Monte Carlo samples at the current adapter; the loss and its terms from them."""

        t0 = time.time()
        G = self.evaluate()
        steps = int(self.cfg["mc"]["steps" if final else "steps_fit"])
        summary = self.boundaries.sample(G, steps, round_index, self.pool)
        self.record({"event": "refresh", "round": round_index, "seconds": round(time.time() - t0), "steps": steps,
                     "final": final, "mc": summary})
        loss, terms, _ = self.boundaries(G)
        return float(loss), terms

    # ---- boundary steps

    def gradient(self) -> tuple:
        """(loss, terms, effective sample sizes), with the loss's gradient in the parameters' .grad."""

        import torch

        leaves = {T: torch.tensor(v, dtype=torch.float64, requires_grad=True) for T, v in self.evaluate().items()}
        loss, terms, ess = self.boundaries(leaves)
        loss.backward()
        for _, p in self.params:
            p.grad = None
        self.vjp({T: v.grad.numpy() for T, v in leaves.items()})
        return float(loss.detach()), terms, ess

    def _direction(self) -> tuple[dict, dict]:
        """(the step at scale 1 per parameter, record) from the gradient in .grad: Adam without momentum, scaled per
        group.  Parameters that the boundary loss never reached stay fixed."""

        import torch

        self.t += 1
        lr, square, step = float(self.cfg["obs_lr"]), 0.0, {}
        groups: dict = {}  # group -> (squared norm of its step, its first-order change of the loss)
        for n, p in self.params:
            g = p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
            p.grad = None
            square += float(g.double().square().sum())
            self.v[n].mul_(BETA2).add_((1 - BETA2) * g * g)
            preconditioner = 1.0 / ((self.v[n] / (1 - BETA2**self.t)).sqrt() + EPS)
            preconditioner = torch.where(self.v[n] > 0, preconditioner, torch.zeros_like(preconditioner))
            step[n] = d = -lr * g * preconditioner * self.lr_scales[n]
            norm2, change = groups.get(group_of(n), (0.0, 0.0))
            groups[group_of(n)] = (norm2 + float(d.double().square().sum()),
                                   change + float((g.double() * d.double()).sum()))
        return step, {"grad_norm": math.sqrt(square), "groups": {
            g: {"step_norm": math.sqrt(norm2), "first_order": change} for g, (norm2, change) in groups.items()}}

    def obs_step(self, round_index: int, step: int) -> bool:
        """One boundary step at the first scale of ``alphas`` that lowers the loss with enough effective samples; False
        when none does."""

        loss0, terms0, ess0 = self.gradient()
        direction, record = self._direction()
        start = self.theta()
        accepted, trials = None, []
        for alpha in self.cfg["alphas"]:
            self.set_theta({n: start[n] + alpha * direction[n] for n in start})
            loss, terms, ess = self.boundaries(self.evaluate())
            loss, ess_min = float(loss), min(ess.values(), default=1.0)
            trials.append({"alpha": alpha, "loss": round(loss, 4), "ess_min": round(ess_min, 3)})
            if ess_min >= self.cfg["ess_gate"] and loss < loss0:
                accepted = {"alpha": alpha, "loss": loss, "terms": terms, "ess": ess}
                break
        if accepted is None:
            self.set_theta(start)
        self.record({"event": "obs_step", "round": round_index, "step": step, "loss0": loss0, "terms0": terms0,
                     "ess0": ess0, **record, "trials": trials, "accepted": accepted})
        return accepted is not None

    # ---- replay

    def replay_phase(self, round_index: int) -> None:
        """Replay blocks until the replay loss is back at its start.  Replaying it further would fit the training rows
        beyond the starting adapter."""

        before = after = self.replay.loss_terms()
        logs, blocks = [], 0
        while after["total"] > 1.0 and blocks < int(self.cfg["replay_blocks"]):
            blocks += 1
            for _ in range(int(self.cfg["replay_steps"])):
                logs.append(self.replay.step(self.replay_opt, len(logs) + 1))
            after = self.replay.loss_terms()
        loss, terms, ess = self.boundaries(self.evaluate())
        self.record({"event": "replay", "round": round_index, "blocks": blocks, "steps": len(logs), "before": before,
                     "after": after, "loss_after": float(loss), "terms_after": terms, "ess_after": ess})

    def experimental_errors(self, tag: str) -> dict:
        """Write the experimental level's errors on the training data to experimental_<tag>.json."""

        errors = self.replay.metrics()
        (self.out / f"experimental_{tag}.json").write_text(json.dumps(errors, indent=1, default=float))
        return headline(errors)

    # ---- commands

    def save(self, tag: str) -> Path:
        """Write the current adapter to adapter_<tag>.  With a mixing reset the fitted model is this adapter plus the
        shifts of the reset's record, which the metadata names."""

        from tips.checkpoint import save_experimental_adapter

        meta = dict(json.loads((Path(self.adapter_dir) / "experimental_adapter.json").read_text()).get("metadata", {}))
        meta["alloy_calibration"] = {"tag": tag, "member": self.member_index, "start_adapter": self.adapter_dir,
                                     "system": self.cfg["system"], "fit": self.cfg["fit"],
                                     "mixing_reset": {"pairs": self.mixing["pairs"],
                                                      "record": str(self.out / "mixing_reset.json")}}
        path = self.out / f"adapter_{tag}"
        save_experimental_adapter(path, self.model, base_bundle=self.overlay_dir, metadata=meta)
        return path

    def start(self) -> None:
        """Write the loss at the starting adapter to start.json, without any step."""

        loss, terms = self.refresh(0)
        rec = {"member": self.member_index, "loss": loss, "terms": terms, "mixing_reset": self.mixing_decision()}
        (self.out / "start.json").write_text(json.dumps(rec, indent=1, default=jsonable))
        self.record({"event": "start", **rec})
        self.pool.close()

    def run(self) -> None:
        """The fit: rounds until ``rounds`` or the convergence stop, then the adapter with the lowest starting loss."""

        import torch

        self._load_replay()
        self.experimental_errors("start")
        self.v = {n: torch.zeros_like(p) for n, p in self.params}  # the boundary steps' Adam state
        self.t = 0
        rounds = int(self.cfg["rounds"])
        stop = ConvergenceStop(self.cfg["stop"])
        stopped, best_theta = None, None
        for r in range(rounds):
            rec = stop.update(r, self.refresh(r)[0])
            if stop.best_round == r:
                best_theta = self.theta()
            self.record({"event": "round_start", "round": r, **rec})
            if rec["stop"]:
                stopped = r
                break
            for k in range(int(self.cfg["obs_steps"])):
                if not self.obs_step(r, k):
                    break
            self.replay_phase(r)
            errors = self.experimental_errors(f"round{r}") if (r + 1) % int(self.cfg["experimental_every"]) == 0 \
                else None
            self.record({"event": "round_end", "round": r, "adapter": str(self.save(f"round{r}")),
                         "experimental": errors})
        if stopped is not None and stop.best_round != stopped:
            self.set_theta(best_theta)
        loss, terms = self.refresh(rounds, final=True)
        self.record({"event": "final", "round": rounds if stopped is None else stopped, "stopped": stopped,
                     "best_round": stop.best_round, "loss": loss, "terms": terms,
                     "experimental": self.experimental_errors("final")})
        self.save("final")
        self.pool.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, about in (("run", "the fit"), ("start", "the loss at the starting adapter")):
        p = sub.add_parser(name, help=about)
        p.add_argument("--member", type=int, required=True)
        p.add_argument("--config", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--model", default="tip-esen", help="the package model whose member is fitted")
        p.add_argument("--device", default="cuda")
    args = parser.parse_args()
    out = Path(args.out)
    done = (out / "start.json").is_file() if args.command == "start" else \
        (out / "adapter_final").is_dir() or not claim(out, stale_hours=12.0)
    if done:
        print(json.dumps({"out": args.out, "skipped": "finished or claimed by another task"}))
        return
    fit = AlloyFit(catalog.recorded(args.config), args.member, out, args.model, args.device)
    getattr(fit, args.command)()
    if args.command == "run":
        (out / "running.lock").rmdir()


if __name__ == "__main__":
    main()
