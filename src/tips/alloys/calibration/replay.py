"""Replay of the experimental level's tables with the experimental level's loss
(tips.fit.adapter.post_train_experimental).

The loss is that of the run that fitted the member's adapter (recipe): its targets, objective, regularizers, parameter
groups and learning rates, restricted to the parameters the calibration trains.  Every term is divided by its starting
value, so each starts near 1.  The optimizer (AdamW) is separate from that of the boundary steps.  ``metrics`` scores
the adapter as the run does, on the training and the evaluation-only rows.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from tips.alloys.features import concat_features
from tips.fit.adapter.frozen_inputs import cache_structures
from tips.fit.adapter.metrics import all_metrics, element_references, evaluate_queries, scored_rows
from tips.fit.adapter.objective import Objective
from tips.fit.adapter.parameters import PHYSICS_SCALES, parameter_groups, physics_scales
from tips.fit.adapter.penalties import (
    SPECTRAL_CACHE_BATCH,
    pair_mean_square,
    pressure_pair_groups,
    pressure_pair_strength,
    spectral_shift,
)
from tips.fit.adapter.references import tied_reference_values
from tips.fit.adapter.targets import drop_energy_artifacts, load_targets, query_table, system_chunks
from tips.model import QUERY_MODE_EXPERIMENTAL, STATIC_SCALE_CLASSES

from .members import frozen_inputs, without_adapter


class Replay:
    """The experimental level's loss of one adapter model (``model``: the adapter on its overlay, trained in
    place)."""

    def __init__(self, model, args: argparse.Namespace, device, *, trainable, lr_scale: float = 1.0, zeroed_metals=(),
                 log=print):
        import torch

        self.model, self.args, self.device = model, args, device
        t0, parts = time.time(), {}

        def mark(name):  # setup time by part (seconds)
            parts[name] = round(time.time() - t0 - sum(parts.values()), 1)

        adapter = model.head.experimental
        features = concat_features([torch.load(path, weights_only=False) for path in args.features])
        self.inputs = frozen_inputs(model, features, device)
        mark("frozen_inputs")
        self._load_targets()
        self._build_objectives()
        self.mode = torch.tensor(QUERY_MODE_EXPERIMENTAL, device=device)
        self.spectral_column = adapter.columns.get("spectral_local")
        self._tie_references()
        self._parameter_groups(trainable, lr_scale)
        # metals whose reference the run's rows leave unidentified keep zero offsets
        self.zero_index = torch.as_tensor(list(zeroed_metals), dtype=torch.long, device=device)
        self.scale = {k: max(v, 1e-6) for k, v in self._raw_terms().items()}
        self._pressure_pairs()
        mark("targets_objectives")
        self.teacher = None
        if self.spectral_column is not None and getattr(args, "spectral_cache_l2", 0.0) > 0:
            with without_adapter(model):  # the computed structures of the spectral ridge
                self.teacher = cache_structures(model, args, model.config, device)
            mark("teacher")
        self.cache_rng = np.random.default_rng(int(args.seed) + 31)
        log(json.dumps({"event": "replay_setup", "structures": len(self.inputs.ids),
                        "train": len(self.train_pids), "terms": self.n_total, "scales": self.scale,
                        "parameters": int(sum(p.numel() for p in self.parameters)),
                        "teacher": None if self.teacher is None else len(self.teacher),
                        "seconds": round(time.time() - t0, 1), "seconds_by_part": parts}))

    def _load_targets(self) -> None:
        inputs = self.inputs
        self.t = load_targets(self.args, set(inputs.ids))
        drop_energy_artifacts(self.t, dict(zip(inputs.ids, inputs.static_per_atom)))
        self.train_pids = sorted(set(self.t["pol"].polymorph_id))
        self.static = {p: inputs.static_per_atom[inputs.index[p]] for p in inputs.ids}

    def _build_objectives(self) -> None:
        args, inputs = self.args, self.inputs
        counts = {p: int(inputs.counts[inputs.index[p]]) for p in inputs.ids}
        self.objectives = [Objective(self.t, chunk, args.loss_terms, self.device, self.static)
                           for chunk in system_chunks(self.train_pids, self.t["pol"], counts, args.chunks)]
        self.subsets = [inputs.subset(o.pids) for o in self.objectives]
        self.n_total = {}
        for o in self.objectives:
            for k, v in o.terms.items():
                self.n_total[k] = self.n_total.get(k, 0) + v
        self.weights = {k: args.weights.get(k, 1.0) for k in self.n_total}
        self.denominator = sum(self.weights.values())

    def _tie_references(self) -> None:
        """The soft tie: a ridge of the element references toward the model's elemental standard states."""

        import torch

        args = self.args
        self.tie = {}
        if args.element_references and getattr(args, "tie_references", None):
            import pandas as pd

            table = pd.read_parquet(args.tie_references)
            self.tie = {int(z): p for z, p in zip(table.Z, table.polymorph_id) if p in self.inputs.index}
        self.tied = torch.as_tensor(sorted(self.tie), dtype=torch.long, device=self.device)
        self.soft = bool(self.tie) and getattr(args, "tie_l2", 0.0) > 0
        self.tie_target = torch.zeros_like(self.model.head.experimental.element_reference_eV)
        if self.soft:
            self._update_tie()

    def _update_tie(self) -> None:
        import torch

        with torch.no_grad():
            for element, value in tied_reference_values(self.model, self.inputs, self.tie).items():
                self.tie_target[element] = value

    def _parameter_groups(self, trainable, lr_scale: float) -> None:
        """The run's parameter groups, restricted to the parameters ``trainable``."""

        import torch

        args, adapter = self.args, self.model.head.experimental
        frozen = set(args.freeze)
        groups = parameter_groups(adapter, args, frozen)
        self.physics_scales = [(parameter, getattr(args, PHYSICS_SCALES[name]))
                               for name, parameter in physics_scales(adapter, frozen).items()]
        trainable = {id(p) for p in trainable}
        self.groups = []
        for group in groups:
            params = [p for p in group["params"] if id(p) in trainable]
            if params:
                self.groups.append({**group, "params": params, "lr": group["lr"] * lr_scale})
        self.parameters = [p for g in self.groups for p in g["params"]]
        self.scale_fixed = None  # the teacher-scale classes that the run held fixed
        if "teacher_scale" in adapter.columns and getattr(args, "scale_fixed", ()):
            self.scale_fixed = torch.as_tensor([STATIC_SCALE_CLASSES.index(c) for c in args.scale_fixed],
                                               device=self.device)

    def _pressure_pairs(self) -> None:
        """The polymorph consistency of the pressure shift over the training structures."""

        import torch

        args = self.args
        self.pair_groups, self.pair_strength = None, 0.0
        if getattr(args, "pressure_pair_rel", 0.0) > 0:
            self.pair_groups = pressure_pair_groups(self.inputs, self.train_pids)
            with torch.no_grad():
                start = float(self._pair_penalty())
            self.pair_strength = pressure_pair_strength(args.pressure_pair_rel, self.weights, self.denominator,
                                                        start, float(getattr(args, "pressure_pair_ref", 0.0)))

    def _forward(self, o, subset, grad: bool):
        """(head output, element references, raw adapter outputs, energy offset per atom) of one objective."""

        import torch

        model = self.model
        scalar, coefficients, numbers = subset
        with torch.set_grad_enabled(grad):
            raw = model.head.experimental_raw(scalar, coefficients, numbers)
            coefficients = coefficients._replace(experimental=raw)
            out = model.head(coefficients, o.T, o.P, o.graph, self.mode.expand(o.T.shape[0]))
            reference, _ = model.element_reference_energy(numbers, coefficients.atom_to_graph)
            batch = coefficients.atom_to_graph
            offset = torch.zeros(len(o.pids), device=self.device)
            adapter = model.head.experimental
            if adapter.energy_terms:
                atoms = sum(model.head.experimental_energies(coefficients).values())
                n = torch.bincount(batch, minlength=len(o.pids)).to(atoms.dtype)
                offset = offset.index_add(0, batch, atoms) / n
        return out, reference, raw, offset

    def _raw_terms(self) -> dict:
        raw = {}
        for o, s in zip(self.objectives, self.subsets):
            out, reference, _, offset = self._forward(o, s, False)
            for k, v in o.raw(out, reference, offset).items():
                raw[k] = raw.get(k, 0.0) + float(v) * o.terms[k] / self.n_total[k]
        return raw

    def _pair_penalty(self):
        import torch

        groups = self.pair_groups
        pids = [pid for group in groups for pid in group]
        member = torch.as_tensor(np.concatenate([np.full(len(g), j) for j, g in enumerate(groups)]),
                                 device=self.device)
        scalar, coefficients, numbers = self.inputs.subset(pids)
        raw = self.model.head.experimental_raw(scalar, coefficients, numbers)
        p = self.model.head.experimental_pressure(coefficients._replace(experimental=raw))
        return pair_mean_square(p, member, len(groups))

    def backward(self) -> tuple[float, dict]:
        """Accumulate the replay loss's gradient into the parameters; (loss, raw terms)."""

        args, adapter = self.args, self.model.head.experimental
        total, raw_terms = 0.0, {}
        n_train = len(self.train_pids)
        for o, s in zip(self.objectives, self.subsets):
            out, reference, raw, offset = self._forward(o, s, True)
            part = o.raw(out, reference, offset)
            loss = sum(self.weights[k] * part[k] * o.terms[k] / self.n_total[k] / self.scale[k] for k in part)
            loss = loss / self.denominator
            share = len(o.pids) / n_train
            if self.spectral_column is not None and getattr(args, "spectral_l2", 0.0) > 0:
                shift = spectral_shift(raw, self.spectral_column)
                loss = loss + args.spectral_l2 * shift.square().mean() * share
            if self.soft:
                drift = (adapter.element_reference_eV.index_select(0, self.tied)
                         - self.tie_target.index_select(0, self.tied)) / 0.1
                loss = loss + args.tie_l2 * drift.square().mean() * share
            for parameter, strength in self.physics_scales:
                if strength > 0:
                    loss = loss + strength * parameter.square().sum() * share
            loss.backward()
            total += float(loss.detach())
            for k, v in part.items():
                raw_terms[k] = raw_terms.get(k, 0.0) + float(v.detach()) * o.terms[k] / self.n_total[k]
        if self.teacher is not None:
            index = self.cache_rng.choice(len(self.teacher), size=min(SPECTRAL_CACHE_BATCH, len(self.teacher)),
                                          replace=False)
            features, coefficients, numbers, _ = self.teacher.batch(index)
            raw = self.model.head.experimental_raw(features, coefficients, numbers)
            penalty = spectral_shift(raw, self.spectral_column).square().mean()
            (args.spectral_cache_l2 * penalty).backward()
            raw_terms["spectral_cache"] = float(penalty.detach())
        if self.pair_groups:
            penalty = self._pair_penalty()
            (self.pair_strength * penalty).backward()
            raw_terms["pressure_pair_GPa2"] = float(penalty.detach())
        return total, raw_terms

    def make_optimizer(self):
        import torch

        return torch.optim.AdamW([{**g} for g in self.groups], lr=self.args.lr)

    def step(self, optimizer, step_index: int = 0) -> dict:
        """One replay step; a step with a nonfinite loss or term is skipped."""

        import torch

        adapter = self.model.head.experimental
        optimizer.zero_grad(set_to_none=True)
        total, raw = self.backward()
        if not np.isfinite(total) or any(not np.isfinite(v) for v in raw.values()):
            optimizer.zero_grad(set_to_none=True)
            return {"skipped": True, "loss": total, "raw": raw}
        if len(self.zero_index) and adapter.metal_offset_eV.grad is not None:
            adapter.metal_offset_eV.grad[self.zero_index] = 0.0
        if self.scale_fixed is not None and getattr(adapter, "teacher_scale", None) is not None \
                and adapter.teacher_scale.grad is not None:
            adapter.teacher_scale.grad[self.scale_fixed] = 0.0
        for group in optimizer.param_groups:
            torch.nn.utils.clip_grad_norm_(group["params"], self.args.grad_clip)
        optimizer.step()
        if len(self.zero_index):
            with torch.no_grad():
                adapter.metal_offset_eV[self.zero_index] = 0.0
        if self.soft and step_index % max(1, getattr(self.args, "tie_every", 1)) == 0:
            self._update_tie()
        optimizer.zero_grad(set_to_none=True)
        return {"loss": total, "raw": raw}

    def loss_terms(self) -> dict:
        """The raw loss terms (no gradient) and the normalized total."""

        import torch

        with torch.no_grad():
            raw = self._raw_terms()
        total = sum(self.weights[k] * raw[k] / self.scale[k] for k in raw) / self.denominator
        return {"total": float(total), "raw": raw, "normalized": {k: raw[k] / self.scale[k] for k in raw}}

    def metrics(self) -> dict:
        """The run's scores of the adapter on its training structures."""

        pids = set(self.train_pids)
        q = query_table(self.t, pids, dense=True)
        pred = evaluate_queries(self.model, self.inputs, q)
        reference = element_references(self.model, self.inputs, sorted(pids))
        return all_metrics(scored_rows(pred, self.t, self.static, reference), self.t["pol"], pids)
