"""What the fits of the overlay's networks share: the options, the fitted structures on the device, and the training
loop."""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch

from tips.fit.level.cache_inputs import structure_atoms, structure_graph
from tips.fit.level.labels import LABELS, log
from tips.fit.level.stored import Batch, Inputs


def add_input_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--inputs", required=True, help="adapter inputs of the base member (extract_adapter_inputs)")
    parser.add_argument("--invariants", required=True, help="output folder of fit_overlay invariants")
    parser.add_argument("--labels", default=str(LABELS), help="folder of the harmonic label set (labels.py)")


def add_training_options(parser: argparse.ArgumentParser, steps: int) -> None:
    parser.add_argument("--steps", type=int, default=steps)
    parser.add_argument("--every", type=int, default=200, help="validate every EVERY steps")
    parser.add_argument("--batch", type=int, default=512, help="structures per step")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="use only the first LIMIT structures")


class Rows:
    """The structures ``rows`` (input rows) on the device: the stored columns and invariants of their atoms, and the
    per-structure ``values`` (given for every input row)."""

    def __init__(self, inputs: Inputs, rows: np.ndarray, device, **values):
        self.rows = rows
        self.device = device
        self.stored = inputs.batch(rows, device)
        self.counts = inputs.counts[rows]
        self.ptr = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(self.counts, 0)])
        self.values = {k: torch.as_tensor(np.asarray(v)[rows], device=device) for k, v in values.items()}

    def __len__(self) -> int:
        return len(self.rows)

    def batch(self, idx: np.ndarray) -> tuple[torch.Tensor, Batch]:
        """The atoms of the members ``idx`` in this set, and their stored columns."""

        atoms = structure_atoms(self.ptr, idx).to(self.device)
        graph = structure_graph(self.counts[torch.as_tensor(idx, dtype=torch.long)]).to(self.device)
        columns = (getattr(self.stored, name)[atoms] for name in ("zero", "eos", "reference", "z", "x", "local_logit"))
        return atoms, Batch(self.rows[idx], graph, *columns)

    def value(self, name: str, idx: np.ndarray) -> torch.Tensor:
        return self.values[name][torch.as_tensor(idx, device=self.device)]


def chunked(n: int, size: int = 2048):
    for lo in range(0, n, size):
        yield np.arange(lo, min(lo + size, n))


def structure_sum(values: torch.Tensor, graph: torch.Tensor, n: int) -> torch.Tensor:
    return values.new_zeros((n, *values.shape[1:])).index_add_(0, graph, values)


def standardized(overlay, x: torch.Tensor) -> torch.Tensor:
    return (x.float() - overlay.uma_mean) / overlay.uma_std


def train_network(name: str, network: torch.nn.Module, step, validate, args, rng, n_train: int,
                  steps: int) -> tuple[float, int, list[dict]]:
    """AdamW with OneCycle on ``step(batch indices)``, validated every args.every steps by ``validate()`` -> (loss,
    record). Leaves the best validated parameters of ``network`` in place; returns (best loss, its step, history)."""

    parameters = list(network.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=steps, pct_start=0.05,
                                                   final_div_factor=100.0)
    best, best_step, history, kept = math.inf, 0, [], None
    t0 = time.time()
    for count in range(1, steps + 1):
        loss = step(rng.choice(n_train, size=min(args.batch, n_train), replace=False))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 10.0)
        optimizer.step()
        schedule.step()
        if count % args.every == 0 or count == steps:
            value, record = validate()
            history.append({"step": count, "train": float(loss.detach()), "validation": value, **record,
                            "seconds": time.time() - t0})
            log(name, json.dumps(history[-1]))
            if value < best:
                best, best_step, kept = value, count, [p.detach().clone() for p in parameters]
    with torch.no_grad():
        for parameter, value in zip(parameters, kept, strict=True):
            parameter.copy_(value)
    return best, best_step, history


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
