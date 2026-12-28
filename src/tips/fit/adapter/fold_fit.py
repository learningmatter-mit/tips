"""The fit of one adapter on one fold plan."""

from __future__ import annotations

import time
from typing import NamedTuple

import pandas as pd
import torch

from tips.checkpoint import save_experimental_adapter
from tips.model import QUERY_MODE_EXPERIMENTAL, STATIC_SCALE_CLASSES
from tips.thermo import ThermoOutput

from .element_gamma import set_element_gamma
from .metrics import all_metrics, element_references, evaluate_queries, scored_rows
from .objective import Objective
from .parameters import (
    PHYSICS_SCALES,
    nonfinite_step,
    parameter_groups,
    physics_scales,
    set_learning_rates,
    set_trainable,
)
from .penalties import fold_penalties, group_mean, spectral_shift
from .references import (
    element_support,
    formation_training_pids,
    initialize_references,
    reference_classes,
    support_metadata,
    tied_reference_values,
    unidentified_metals,
)
from .start import experimental_model
from .targets import J_PER_EV, query_table, system_chunks


class Forward(NamedTuple):
    """One evaluation of an objective's queries."""

    out: ThermoOutput
    reference: torch.Tensor | None  # element reference of each structure (eV/atom)
    raw: torch.Tensor | None  # raw adapter outputs
    offset: torch.Tensor  # each structure's mean static offset (eV/atom)


class FoldFit:
    """The model, objectives, penalties and optimizer of one fold plan: one adapter on ``train_pids``, scored on
    ``held_pids``.  ``teacher`` (TeacherSet) holds the cache structures of --spectral-cache-l2.  After ``train``,
    ``results`` has the metrics of every eval step and ``scale`` the starting value of each loss term."""

    def __init__(self, base, args, inputs, t, comp, train_pids, held_pids, log, label, out_dir, teacher=None):
        self.args, self.inputs, self.t, self.comp, self.log, self.label = args, inputs, t, comp, log, label
        self.out_dir, self.teacher = out_dir, teacher
        self.train_pids, self.held_pids = train_pids, held_pids
        self.device = inputs.device
        self.frozen = set(args.freeze)
        self.static = {p: inputs.static_per_atom[inputs.index[p]] for p in inputs.ids}
        self.model = experimental_model(base, args).to(self.device)
        self.model.eval()
        self.adapter = self.model.head.experimental
        self.mode = torch.tensor(QUERY_MODE_EXPERIMENTAL, device=self.device)
        self.spectral_column = self.adapter.columns.get("spectral_local")
        self.scale_fixed = None
        if args.scale_fixed and "teacher_scale" in self.adapter.columns:
            self.scale_fixed = torch.as_tensor([STATIC_SCALE_CLASSES.index(c) for c in args.scale_fixed],
                                               device=self.device)

        set_trainable(self.model, self.frozen)
        if args.element_gamma_table:
            set_element_gamma(self.adapter, args.element_gamma_table)
        self._build_objectives()
        self._set_invariant_statistics()
        self._start_references()
        self._set_scales()
        self.groups = parameter_groups(self.adapter, args, self.frozen)
        self.optimizer = torch.optim.AdamW(self.groups, lr=args.lr)
        self.scale_ridges = [(parameter, getattr(args, PHYSICS_SCALES[name]))
                             for name, parameter in physics_scales(self.adapter, self.frozen).items()]
        self.denominator = sum(self.weights.values())
        self.penalties = fold_penalties(self)
        self.held_queries = query_table(t, set(self.held_pids), dense=True) if self.held_pids else None
        self.results = []

    # ------------------------------------------------------------------------------- setup
    def _build_objectives(self) -> None:
        """The objectives of the training chunks."""

        args, t, inputs = self.args, self.t, self.inputs
        counts = {p: int(inputs.counts[inputs.index[p]]) for p in inputs.ids}
        self.chunks = system_chunks(self.train_pids, t["pol"], counts, args.chunks)
        self.objectives = [Objective(t, chunk, args.loss_terms, self.device, self.static) for chunk in self.chunks]
        self.subsets = [inputs.subset(o.pids) for o in self.objectives]
        self.n_total = {}
        for o in self.objectives:
            for k, v in o.terms.items():
                self.n_total[k] = self.n_total.get(k, 0) + v
        self.weights = {k: args.weights.get(k, 1.0) for k in self.n_total}

    def _set_invariant_statistics(self) -> None:
        """The mean and std of the UMA invariants of a new local spectral scale, from the training atoms."""

        adapter = self.adapter
        if not adapter.static_uma_width or adapter.static_reads_uma or bool(adapter.static_uma_mean.any()):
            return
        with torch.no_grad():
            values = torch.cat([subset[0][:, adapter.input_width:] for subset in self.subsets]).float()
            adapter.static_uma_mean.copy_(values.mean(0))
            adapter.static_uma_std.copy_(values.std(0).clamp_min(1e-3))

    def _start_references(self) -> None:
        """Fit the element references (with the offsets that share their least squares) to the starting enthalpies, and
        record which references the training rows identify."""

        args, adapter, model, frozen = self.args, self.adapter, self.model, self.frozen
        columns = adapter.columns
        self.tie = {}  # atomic number -> the standard-state structure whose H(298.15 K) its reference is pulled to
        if args.element_references and args.tie_references:
            table = pd.read_parquet(args.tie_references)
            self.tie = {int(z): p for z, p in zip(table.Z, table.polymorph_id) if p in self.inputs.index}
        self.tied = torch.as_tensor(sorted(self.tie), dtype=torch.long, device=self.device)
        self.tie_target = torch.zeros_like(adapter.element_reference_eV) if self.tie else None
        fitted = args.element_references and "form" in self.n_total and not args.keep_references
        fit_metals = "metal_offset" in columns and "metal" not in frozen

        classes = reference_classes(self.comp, formation_training_pids(self.objectives), set(self.tie))
        model.element_support = element_support(classes) if args.element_references else None
        zero = unidentified_metals(classes) if fitted and fit_metals else []
        self.zero_metals = torch.as_tensor(zero, dtype=torch.long, device=self.device)
        model.zeroed_metal_offsets = zero
        saved = getattr(model, "init_metadata", {})
        if args.keep_references and "element_support" in saved:
            model.element_support = saved["element_support"]
            model.zeroed_metal_offsets = list((saved.get("unidentified_metal_offsets") or {}).get("zeroed", []))
        if zero:
            self.log({"event": "unidentified_metal_offsets", "fold": self.label, "elements": zero})
            with torch.no_grad():
                adapter.metal_offset_eV[self.zero_metals] = 0.0
        start = tied_reference_values(model, self.inputs, self.tie)
        self._set_tie_target(start)
        self.n_references = 0
        if not fitted:
            return
        parts = [(o, self.forward(o, s, False).out) for o, s in zip(self.objectives, self.subsets)]
        self.n_references = initialize_references(
            model, parts, self.comp, args.ridge, fixed=start, metal=fit_metals, drop_metals=zero,
            hubbard=args.fit_hubbard_init and "hubbard_offset" in columns and "hubbard" not in frozen)

    def _set_tie_target(self, values: dict) -> None:
        with torch.no_grad():
            for element, value in values.items():
                self.tie_target[element] = value

    def _set_scales(self) -> None:
        """The starting value of each loss term, which divides it."""

        start = {}
        for o, s in zip(self.objectives, self.subsets):
            f = self.forward(o, s, False)
            for k, v in o.raw(f.out, f.reference, f.offset).items():
                start[k] = start.get(k, 0.0) + float(v) * o.terms[k] / self.n_total[k]
        self.scale = {k: max(v, 1e-6) for k, v in start.items()}
        self.log({"event": "fold_setup", "fold": self.label, "train_polymorphs": len(self.train_pids),
                  "held_polymorphs": len(self.held_pids), "chunks": len(self.chunks),
                  "queries": sum(len(o.q) for o in self.objectives), "terms": self.n_total, "scales": self.scale,
                  "elements": self.n_references})

    # ------------------------------------------------------------------------------- model evaluation
    def forward(self, objective: Objective, subset, grad: bool) -> Forward:
        """Evaluate the queries of ``objective``."""

        head, adapter = self.model.head, self.adapter
        scalar, coefficients, numbers = subset
        raw = reference = None
        with torch.set_grad_enabled(grad):
            if adapter.n_outputs:
                raw = head.experimental_raw(scalar, coefficients, numbers)
                coefficients = coefficients._replace(experimental=raw)
            out = head(coefficients, objective.T, objective.P, objective.graph, self.mode.expand(objective.T.shape[0]))
            graph, n = coefficients.atom_to_graph, len(objective.pids)
            if self.args.element_references:
                reference, _ = self.model.element_reference_energy(numbers, graph)
            offset = torch.zeros(n, device=self.device)
            if adapter.energy_terms:
                offset = group_mean(sum(head.experimental_energies(coefficients).values()), graph, n)
        return Forward(out, reference, raw, offset)

    # ------------------------------------------------------------------------------- evaluation and records
    def evaluate(self, step: int) -> dict:
        """Score the held-out structures and write the predictions of --save-predictions."""

        t0 = time.time()
        record = {"fold": self.label, "step": step}
        if self.held_queries is not None:
            pred = evaluate_queries(self.model, self.inputs, self.held_queries)
            reference = element_references(self.model, self.inputs, sorted(self.held_pids))
            rows = scored_rows(pred, self.t, self.static, reference)
            record["held"] = all_metrics(rows, self.t["pol"], set(self.held_pids))
            if self.args.save_predictions:
                pred = pred.assign(ref=pred.polymorph_id.map(reference), static=pred.polymorph_id.map(self.static))
                pred.astype(dict.fromkeys(("G", "S", "Cp", "V"), "float32")).to_parquet(
                    self.out_dir / "predictions" / f"{self.label}_step{step:05d}.parquet")
        record["eval_seconds"] = round(time.time() - t0, 1)
        return record

    def save_adapter(self, step: int) -> None:
        """Save the adapter to adapter_<fold plan> of the output directory."""

        metadata = {"fold": self.label, "steps": step, "loss_terms": list(self.args.loss_terms),
                    **support_metadata(self.model, self.args)}
        save_experimental_adapter(self.out_dir / f"adapter_{self.label}", self.model, base_bundle=self.args.base,
                                  metadata=metadata)

    def _term_record(self) -> dict:
        """Quantiles over the atoms of the first chunk, and the constants, of the adapter's physical terms."""

        adapter, head = self.adapter, self.model.head
        low, high = (0.05, 0.5, 0.95), (0.5, 0.9, 0.99)

        def quantiles(values, levels, digits: int = 3, *factors) -> list[float]:
            q = values.quantile(torch.tensor(levels, device=self.device))
            for factor in factors:
                q = q * factor
            return [round(float(x), digits) for x in q]

        with torch.no_grad():
            scalar, coefficients, numbers = self.subsets[0]
            raw = head.experimental_raw(scalar, coefficients, numbers)
            terms = head.experimental_terms(coefficients._replace(experimental=raw))
            record = {"dE_meV": quantiles(terms.static_offset_eV, low, 2, 1e3),
                      "p_GPa": quantiles(terms.pressure_GPa, low),
                      "gamma_mJ": quantiles(terms.electronic_eV_per_K2, low, 3, J_PER_EV, 1e3)}
            if terms.dos_gamma1_eV_per_K2 is not None:
                record["dos_gamma1_mJ"] = quantiles(terms.dos_gamma1_eV_per_K2, high, 3, J_PER_EV, 1e3)
            if terms.magnetic_entropy_kB is not None:
                record["magnetic_L"] = quantiles(terms.magnetic_entropy_kB, high)
            if terms.spectral_local_log_scale is not None:
                record["dlntheta"] = quantiles(terms.spectral_local_log_scale, low, 4)
            for name in PHYSICS_SCALES:
                if hasattr(adapter, name):
                    record[name] = [round(float(x), 3) for x in getattr(adapter, name)]
        return record

    # ------------------------------------------------------------------------------- training
    def _objective_loss(self, o: Objective, subset) -> tuple[torch.Tensor, dict]:
        """The scaled loss of one objective with the ridges of the training structures, and its unscaled terms."""

        args, adapter, head = self.args, self.adapter, self.model.head
        f = self.forward(o, subset, True)
        part = o.raw(f.out, f.reference, f.offset)
        loss = sum(self.weights[k] * part[k] * o.terms[k] / self.n_total[k] / self.scale[k] for k in part) \
            / self.denominator
        n, total = len(o.pids), len(self.train_pids)
        if self.spectral_column is not None and args.spectral_l2 > 0:
            loss = loss + args.spectral_l2 * spectral_shift(f.raw, self.spectral_column).square().mean() * n / total
        if self.tie:  # units of 0.1 eV/atom
            drift = adapter.element_reference_eV.index_select(0, self.tied) - self.tie_target.index_select(0, self.tied)
            loss = loss + args.tie_l2 * (drift / 0.1).square().mean() * n / total
        if args.composition_l2 > 0 and "composition_offset" in adapter.columns:  # units of 0.1 eV
            composition = head.experimental_energies(subset[1]._replace(experimental=f.raw))["composition_offset"]
            loss = loss + args.composition_l2 * (composition / 0.1).square().mean() * n / total
        for parameter, strength in self.scale_ridges:
            if strength > 0:
                loss = loss + strength * parameter.square().sum() * n / total
        return loss, part

    def _apply_step(self, step: int) -> None:
        """The optimizer step, with the constants that are held at zero kept so."""

        args, adapter = self.args, self.adapter
        if len(self.zero_metals) and adapter.metal_offset_eV.grad is not None:
            adapter.metal_offset_eV.grad[self.zero_metals] = 0.0
        if self.scale_fixed is not None and adapter.teacher_scale.grad is not None:
            adapter.teacher_scale.grad[self.scale_fixed] = 0.0
        for group in self.groups:
            torch.nn.utils.clip_grad_norm_(group["params"], args.grad_clip)
        self.optimizer.step()
        if len(self.zero_metals):  # weight decay and the moment estimates would move them
            with torch.no_grad():
                adapter.metal_offset_eV[self.zero_metals] = 0.0
        if self.tie and step % args.tie_every == 0:
            self._set_tie_target(tied_reference_values(self.model, self.inputs, self.tie))

    def train(self) -> None:
        """Run --steps steps, with an evaluation at the start and at every --eval-steps step."""

        args, log, label = self.args, self.log, self.label
        self.results.append(self.evaluate(0))
        log({"event": "eval", **self.results[-1]})
        if args.save_start_adapters and label.startswith("cv"):
            self.save_adapter(0)
        start = time.time()
        self.skipped = consecutive = 0
        for step in range(1, args.steps + 1):
            set_learning_rates(self.optimizer.param_groups, step, args)
            self.optimizer.zero_grad(set_to_none=True)
            total, raw_terms = 0.0, {}
            for o, subset in zip(self.objectives, self.subsets):
                loss, part = self._objective_loss(o, subset)
                loss.backward()
                total += float(loss.detach())
                for k, v in part.items():
                    raw_terms[k] = raw_terms.get(k, 0.0) + float(v.detach()) * o.terms[k] / self.n_total[k]
            for penalty in self.penalties:
                raw_terms[penalty.name] = penalty.backward()
            bad_terms, bad_gradients = nonfinite_step(raw_terms, total, self.model)
            if bad_terms or bad_gradients:
                self.optimizer.zero_grad(set_to_none=True)
                self.skipped += 1
                consecutive += 1
                log({"event": "skip", "fold": label, "step": step, "terms": bad_terms, "gradients": bad_gradients[:20],
                     "consecutive": consecutive})
                if consecutive >= args.max_consecutive_skips:
                    raise RuntimeError(f"fold {label}: {consecutive} consecutive steps with non-finite losses or "
                                       f"gradients (the last at step {step}); stopped")
            else:
                consecutive = 0
                self._apply_step(step)
            if step % 50 == 0 or step == 1:
                record = {"event": "train", "fold": label, "step": step, "loss": round(total, 5),
                          "raw": {k: round(v, 4) for k, v in raw_terms.items()}}
                if self.adapter.n_outputs:
                    record["terms"] = self._term_record()
                log(record)
            if step in args.eval_steps:
                record = {**self.evaluate(step), "train_seconds": round(time.time() - start, 1), "train_raw": raw_terms}
                self.results.append(record)
                log({"event": "eval", **record})
                if args.save_cv_step == step and label.startswith("cv"):
                    self.save_adapter(step)
