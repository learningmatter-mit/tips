"""Fit the electronic DOS and magnetic heads of the experimental adapter to computed labels, for one base member.

The two heads have separate optimizers and use the training split and the sphere means of the experimental adapter.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

from tips.checkpoint import load_model_bundle, save_experimental_adapter
from tips.fit.level.teacher_set import TeacherSet
from tips.model import ThermoModel, electronic_dos_terms

FIT_T = (100, 200, 300, 500, 700, 1000, 1300, 1600, 2000, 2500, 3000, 3500)
J_PER_MOL_EV = 96_485.332_123_310_02


def training_indices(frame, exclusions):
    """Rows of the base training split outside the exclusions, whether or not their static energy is valid."""

    fit = np.flatnonzero(frame.split.eq("train") & ~frame.material_id.isin(exclusions))
    if not len(fit):
        raise ValueError("no eligible training structures")
    return fit


def electronic_labels(path, ids):
    """``[ids, FIT_T]`` electronic entropies (J/(K mol-atom)), which rows have them, and which curves are zero on the
    whole temperature grid of the file."""

    metadata = pq.read_schema(path).metadata or {}
    if b"temperatures_K" not in metadata:
        raise ValueError("missing electronic temperature grid")
    grid = [float(t) for t in metadata[b"temperatures_K"].decode().split(",")]
    if len(set(grid)) != len(grid) or not set(FIT_T).issubset(grid):
        raise ValueError("electronic temperature grid must contain each fit temperature once")
    rows = pd.read_parquet(path).set_index("material_id")
    if not rows.index.is_unique:
        raise ValueError("duplicate electronic material IDs")
    rows = rows.reindex(ids)
    have = rows.supported.eq(True).fillna(False).to_numpy(bool)
    values = np.zeros((len(ids), len(FIT_T)), np.float32)
    zero = np.zeros(len(ids), bool)
    if have.any():
        curves = np.stack(rows.electronic_entropy_J_per_K_mol[have])
        if curves.shape[1:] != (len(grid),) or not np.isfinite(curves).all():
            raise ValueError("invalid or incomplete supported electronic entropy curve")
        values[have] = curves[:, [grid.index(t) for t in FIT_T]]
        zero[have] = (curves == 0).all(axis=1)
    return values, have, zero


def magnetic_labels(path, teacher):
    """log(1 + moment in Bohr magnetons) of every atom of the cache, in its order."""

    ids = pd.Index(teacher.frame.material_id)
    columns = ["material_id", "site", "atomic_number", "moment_muB"]
    sites = pd.read_parquet(path, columns=columns)
    sites["row"] = ids.get_indexer(sites.material_id)
    sites = sites[sites.row >= 0].sort_values(["row", "site"])
    counts = teacher.counts.numpy()
    if not np.array_equal(np.bincount(sites.row, minlength=len(ids)), counts):
        raise ValueError("missing or extra magnetic sites for a cache structure")
    order = np.arange(len(sites)) - np.repeat(teacher.node_ptr[:-1].numpy(), counts)
    if not np.array_equal(sites.site, order) or not np.array_equal(sites.atomic_number, teacher.numbers.cpu().numpy()):
        raise ValueError("magnetic site indices or atomic numbers disagree with the cache")
    beta = sites.moment_muB.to_numpy(dtype=float)
    if np.any(beta < 0) or np.isinf(beta).any():
        raise ValueError("magnetic moments must be nonnegative and finite where available")
    return np.log1p(beta).astype(np.float32)


@torch.no_grad()
def trusted_curves(teacher, adapter, have, zero):
    """The structures whose curve can supervise the DOS head: no atom masked by the DOS rule, or a zero curve (the share
    of masked atoms in any other curve is unknown)."""

    keep = np.zeros(len(teacher), bool)
    for start in range(0, len(teacher), 4096):
        part = np.arange(start, min(start + 4096, len(teacher)))
        _, c, numbers, _ = teacher.batch(part)
        graph = c.atom_to_graph
        mask = adapter.electronic_scale_columns(numbers, graph, len(part), c.local_composition)[:, 1].double()
        low = mask.new_full((len(part),), math.inf).scatter_reduce_(0, graph, mask, "amin")
        mean = mask.new_zeros(len(part)).index_add_(0, graph, mask) / torch.bincount(graph)
        keep[part] = (low >= 1 - 1e-6).cpu().numpy() | (zero[part] & (mean > 1e-6).cpu().numpy())
    return keep & have


def entropy(terms, graph, n):
    """``[n, FIT_T]`` electronic entropy per atom (J/(K mol-atom))."""

    t = terms.dos_gamma0_eV_per_K2.new_tensor(FIT_T)
    _, s, _ = electronic_dos_terms(t, terms.dos_gamma0_eV_per_K2[:, None], terms.dos_gamma1_eV_per_K2[:, None])
    total = s.new_zeros((n, len(FIT_T))).index_add_(0, graph, s * J_PER_MOL_EV)
    return total / torch.bincount(graph)[:, None]


def fit_head(model, teacher, fit, name, target, args):
    """Fit one head with a Huber loss, in units of 0.02 J/(K mol-atom) or 0.05 in log(1 + moment); returns the number of
    steps with labels."""

    model.requires_grad_(False)
    network = model.head.experimental.networks[name].requires_grad_(True)
    optimizer = torch.optim.AdamW(network.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(args.seed)
    electronic = name == "electronic_dos"
    unit = 0.02 if electronic else 0.05
    steps = 0
    for step in range(1, args.steps + 1):
        factor = min(1, step / 200) * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        optimizer.param_groups[0]["lr"] = args.lr * max(factor, 0.01)
        index = rng.choice(fit, size=min(args.batch, len(fit)), replace=False)
        rows = torch.as_tensor(index, device=teacher.device) if electronic else teacher.atom_indices(index)
        goal = target.index_select(0, rows)
        mask = torch.isfinite(goal)
        if not mask.any():
            continue
        features, c, numbers, _ = teacher.batch(index)
        raw = model.head.experimental_raw(features, c, numbers)
        terms = model.head.experimental_terms(c._replace(experimental=raw))
        pred = entropy(terms, c.atom_to_graph, len(index)) if electronic else terms.magnetic_entropy_kB
        loss = F.huber_loss((pred[mask] - goal[mask]) / unit, torch.zeros_like(goal[mask]), delta=2.0)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 10.0, error_if_nonfinite=True)
        optimizer.step()
        steps += 1
        if steps == 1 or step % 1000 == 0 or step == args.steps:
            print(json.dumps({"head": name, "step": step, "loss": float(loss.detach())}), flush=True)
    if not steps:
        raise ValueError(f"no usable training labels sampled for {name}")
    return steps


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key, text in (("base", "frozen PBE model bundle"), ("inputs", "adapter inputs of the cache structures"),
                      ("targets", "teacher targets of the cache structures (their split)"),
                      ("electronic", "electronic entropy curves (parquet)"), ("magnetic", "site moments (parquet)"),
                      ("exclusions", "table of excluded material_id"), ("out", "adapter directory to write")):
        p.add_argument(f"--{key}", required=True, type=Path, help=text)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=8000, help="optimizer steps per head")
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    if min(args.batch, args.steps) < 1 or not 0 < args.lr < math.inf:
        p.error("steps, batch and lr must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    base, _ = load_model_bundle(args.base, device=device, backend="torch")
    base.eval()
    torch.manual_seed(args.seed)
    config = replace(base.config, experimental_electronic_dos=True, experimental_electronic_scale=True,
                     experimental_magnetic=True, experimental_magnetic_scale=True,
                     experimental_electronic_dos_rule="mp_atom", experimental_local_rules=True,
                     experimental_local_request="atom", experimental_local_means=True,
                     experimental_local_means_passes=6, experimental_local_means_weights="balanced")
    model = ThermoModel(config)
    missing, extra = model.load_state_dict(base.state_dict(), strict=False)
    if extra or any(not name.startswith("head.experimental.") for name in missing):
        raise ValueError("distillation requires a PBE base member")
    model.to(device).eval()
    teacher = TeacherSet(args.inputs, args.targets, device, splits=("train",))
    excluded = pd.read_parquet(args.exclusions, columns=["material_id"]).material_id
    fit = training_indices(teacher.frame, excluded)
    teacher.set_neighborhood_inputs(base, model.config)
    values, have, zero = electronic_labels(args.electronic, teacher.frame.material_id)
    keep = trusted_curves(teacher, model.head.experimental, have, zero)
    values[~keep] = np.nan
    moments = magnetic_labels(args.magnetic, teacher)
    report = {"seed": args.seed, "structures": len(fit), "curves": int(keep[fit].sum()),
              "sites": int(np.isfinite(moments[teacher.atom_indices(fit).cpu().numpy()]).sum())}
    print(json.dumps(report), flush=True)
    if not report["curves"] or not report["sites"]:
        raise ValueError("distillation needs eligible training labels for both heads")
    for name, labels in (("electronic_dos", values), ("magnetic", moments)):
        report[name] = fit_head(model, teacher, fit, name, torch.as_tensor(labels, device=device), args)
    save_experimental_adapter(args.out, model, base_bundle=args.base, metadata=report)


if __name__ == "__main__":
    main()
