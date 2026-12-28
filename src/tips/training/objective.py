"""Forward pass and loss terms of a training step."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor, nn

from ..data import CACHE_LABEL_FIELDS, INSTABILITY_ITEM_FIELD, SPECTRAL_TEMPERATURES_K
from ..model import ThermoModel
from ..thermo import ResponseDiagnostics, StaticIsotherm, ThermoCoefficients, ThermoOutput
from .config import ExperimentConfig, TrainingConfig
from .losses import (
    STATIC_NODE_TERMS,
    mode_masked_l1_losses,
    spectral_node_l1_losses,
    spectral_pair_l1_losses,
    static_node_l1_losses,
)
from .pair_losses import (
    md_anharmonic_target_losses,
    md_anharmonic_target_rows,
    md_pair_losses,
    md_polymorph_loss,
    qha_pair_losses,
    with_md_anharmonic_companions,
)
from .penalties import (
    anharmonic_cubic_ridge,
    anharmonic_volume_exponent_terms,
    instability_gate_terms,
    instability_targets,
    unlabeled_penalties,
    unlabeled_queries,
)
from .runtime import _split_output, predict_batch
from .schedules import loss_weight_multipliers, scheduled_training_weights


@dataclass
class ModelOutputs:
    """Model outputs of a step by the queries that asked for them."""

    # At the labeled queries, at the unlabeled queries, and at the companions of the anharmonic targets.
    labeled: ThermoOutput
    coefficients: ThermoCoefficients
    unlabeled: ThermoOutput | None = None
    companion: ThermoOutput | None = None
    static: StaticIsotherm | None = None
    # At the unlabeled queries.
    diagnostics: ResponseDiagnostics | None = None


@dataclass
class StepLosses:
    """Total loss of a step, with the terms, label counts and tensors that the log needs."""

    batch: Mapping[str, Any]
    # The batch with the queries added in this step.
    model_batch: Mapping[str, Any]
    outputs: ModelOutputs
    # Schedule multipliers of the loss groups, and the training configuration with the scheduled weights.
    multipliers: dict[str, float]
    weights: TrainingConfig
    loss: Tensor
    terms: dict[str, Tensor] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    def add(self, loss: Tensor, terms: Mapping[str, Tensor] | None = None, **counts: int) -> None:
        self.loss = self.loss + loss
        self.terms.update(terms or {})
        self.counts.update(counts)


class Objective:
    """The training loss of a batch, as configured by TrainingConfig."""

    def __init__(self, config: ExperimentConfig, model: ThermoModel, device: torch.device, rank: int) -> None:
        self.config = config
        self.model = model
        self.rank = rank
        # Draws the unlabeled queries. Every step seeds it again.
        self.generator = torch.Generator(device=device)

    def __call__(self, network: nn.Module, batch: Mapping[str, Any], step: int) -> StepLosses:
        """Evaluate ``network`` (the model, or its DDP wrapper) at the queries of ``step`` and sum the loss terms."""

        training = self.config.training
        multipliers = loss_weight_multipliers(training.loss_weight_schedules, step, training.max_steps)
        weights = scheduled_training_weights(training, multipliers)
        self.generator.manual_seed(self.config.seed + 1_000_003 * step + self.rank)
        parts = unlabeled_queries(training, batch, self.generator)
        model_batch = self._append_queries(batch, parts)
        targeted: tuple[Tensor, Tensor] | None = None
        if training.md_anharmonic_target_weight > 0.0:
            targeted = md_anharmonic_target_rows(batch)
            if targeted[0].numel():
                model_batch = with_md_anharmonic_companions(model_batch, batch, targeted[0])
        companions = 0 if targeted is None else int(targeted[0].numel())
        outputs = self._forward(network, batch, model_batch, bool(parts), companions)

        loss, terms, counts = mode_masked_l1_losses(
            outputs.labeled,
            batch["targets"],
            batch["target_valid"],
            batch["query_mode"],
            self.config.loss_weights,
            weights,
            quantum_weight=multipliers.get("qha"),
        )
        losses = StepLosses(batch, model_batch, outputs, multipliers, weights, loss, terms, counts)
        if outputs.static is not None:
            loss, terms, count = static_node_l1_losses(outputs.static, batch, weights)
            losses.add(loss, terms, static_nodes=count)
        self._add_spectral_terms(losses)
        if outputs.unlabeled is not None:
            classical = torch.cat([torch.full_like(part[2], part[4], dtype=torch.bool) for part in parts])
            losses.add(
                *unlabeled_penalties(
                    outputs.unlabeled, outputs.diagnostics, classical, self.config, weights.physics_penalty_weight
                )
            )
        self._add_md_pressure_pairs(losses)
        self._add_polymorph_pairs(losses)
        self._add_qha_pairs(losses)
        if targeted is not None:
            loss, terms, count = md_anharmonic_target_losses(outputs.labeled, outputs.companion, *targeted)
            losses.add(weights.md_anharmonic_target_weight * loss, terms, md_anh=count)
        self._add_coefficient_terms(losses)
        return losses

    def reported(self, terms: Mapping[str, Tensor]) -> Tensor:
        """The objective of the log: label and static-node terms at their base weights."""

        config = self.config
        labels = sum(terms[name] * float(config.loss_weights[name]) for name in CACHE_LABEL_FIELDS)
        static = sum(
            terms[name] * float(getattr(config.training, weight))
            for name, _, weight in STATIC_NODE_TERMS
            if name in terms
        )
        return labels + static

    @staticmethod
    def _append_queries(
        batch: Mapping[str, Any], parts: list[tuple[Tensor, Tensor, Tensor, Tensor, bool]]
    ) -> Mapping[str, Any]:
        if not parts:
            return batch
        temperature, pressure, graph, mode, _ = zip(*parts, strict=True)
        added = {
            "query_temperature_K": temperature,
            "query_pressure_GPa": pressure,
            "query_to_graph": graph,
            "query_mode": mode,
        }
        return {
            **batch,
            **{
                name: torch.cat([batch[name], *(value.to(batch[name].dtype) for value in values)])
                for name, values in added.items()
            },
        }

    def _forward(
        self,
        network: nn.Module,
        batch: Mapping[str, Any],
        model_batch: Mapping[str, Any],
        unlabeled: bool,
        companions: int,
    ) -> ModelOutputs:
        with_static = self.config.training.uses_static_nodes
        output, *extras = predict_batch(
            network,
            model_batch,
            return_static_isotherm=with_static,
            return_coefficients=True,
            return_response_diagnostics=unlabeled,
        )
        static = extras.pop(0) if with_static else None
        outputs = ModelOutputs(output, extras.pop(0), static=static)
        # The rows are the labeled queries, the unlabeled queries, and the companions.
        labeled = batch["query_temperature_K"].shape[0]
        kept = int(output.gibbs_residual_eV_per_atom.shape[0]) - companions
        if companions:
            outputs.labeled, outputs.companion = _split_output(outputs.labeled, kept)
        if unlabeled:
            outputs.labeled, outputs.unlabeled = _split_output(outputs.labeled, labeled)
            outputs.diagnostics = ResponseDiagnostics(
                *(None if values is None else values[labeled:kept] for values in extras.pop(0))
            )
        return outputs

    def _add_spectral_terms(self, losses: StepLosses) -> None:
        batch, training = losses.batch, self.config.training
        if not training.uses_spectral_nodes:
            return
        moments = self.model.head.spectral_moments(
            losses.outputs.coefficients,
            batch["spectral_node_pressure_GPa"],
            batch["spectral_node_to_graph"],
            SPECTRAL_TEMPERATURES_K,
        )
        loss, terms, count = spectral_node_l1_losses(moments, batch, losses.weights)
        losses.add(loss.to(losses.loss.dtype), terms, spectral_nodes=count)
        if training.spectral_pair_weight > 0.0:
            loss, terms, count = spectral_pair_l1_losses(moments, batch, losses.weights)
            losses.add(loss.to(losses.loss.dtype), terms, spectral_pairs=count)

    def _add_md_pressure_pairs(self, losses: StepLosses) -> None:
        batch, training = losses.batch, self.config.training
        pairs = batch.get("md_pair_query_index")
        used = training.md_dg_weight > 0.0 or training.md_volume_weight > 0.0
        if not used or pairs is None or int(pairs.shape[0]) == 0:
            return
        terms = md_pair_losses(
            losses.outputs.labeled,
            pairs,
            batch["md_dg"],
            batch["md_v0"],
            batch["md_v"],
            training.md_volume_tolerance,
        )
        losses.add(losses.weights.md_dg_weight * terms["md_dg"], terms)
        losses.add(losses.weights.md_volume_weight * terms["md_volume_excess"])

    def _add_polymorph_pairs(self, losses: StepLosses) -> None:
        batch, pairs = losses.batch, losses.batch.get("polymorph_pair_query_index")
        if self.config.training.md_polymorph_weight <= 0.0 or pairs is None or int(pairs.shape[0]) == 0:
            return
        # The rows of the QHA pair stream belong to _add_qha_pairs.
        md_stream = ~batch["polymorph_qha_stream"]
        term = md_polymorph_loss(
            losses.outputs.labeled, pairs, batch["polymorph_dg"], batch["polymorph_valid"] & md_stream
        )
        losses.add(
            losses.weights.md_polymorph_weight * term, {"md_polymorph_dg": term}, md_polymorph=int(md_stream.sum())
        )

    def _add_qha_pairs(self, losses: StepLosses) -> None:
        batch, stream = losses.batch, losses.batch.get("polymorph_qha_stream")
        if not self.config.training.uses_qha_pairs or stream is None or not bool(stream.any()):
            return
        valid = batch["polymorph_ds_valid"] & stream
        terms = qha_pair_losses(
            losses.outputs.labeled, batch["polymorph_pair_query_index"], batch["polymorph_ds"], valid
        )
        losses.add(
            losses.weights.qha_pair_ds_weight * terms["qha_pair_ds"],
            terms,
            qha_pair=int(stream.sum()),
            qha_pair_ds=int(valid.sum()),
        )

    def _add_coefficient_terms(self, losses: StepLosses) -> None:
        """Priors on the anharmonic coefficients, and the loss of the instability gate."""

        training, head, coefficients = self.config.training, self.model.head, losses.outputs.coefficients
        graphs = coefficients.atom_to_graph
        weight = training.anharmonic_volume_exponent_prior_weight
        if weight > 0.0:
            exponent = head.anharmonic_volume_exponent(coefficients)
            terms = anharmonic_volume_exponent_terms(exponent, graphs, training.anharmonic_volume_exponent_prior)
            losses.add(weight * terms["anharmonic_volume_exponent_l2"], terms)
        weight = training.anharmonic_cubic_ridge_weight
        if weight > 0.0:
            terms = anharmonic_cubic_ridge(coefficients.zero_pressure[:, 9], self.config.model.anharmonic_bound_eV)
            losses.add(weight * terms["anharmonic_cubic_l2"], terms)
        if training.instability_gate_weight > 0.0:
            targets = instability_targets(
                losses.batch[INSTABILITY_ITEM_FIELD], training.instability_stable_THz, training.instability_unstable_THz
            )
            offset = head.anharmonic_offset_eV(coefficients)
            terms = instability_gate_terms(coefficients.instability_logit, targets, offset, graphs)
            losses.add(losses.weights.instability_gate_weight * terms["instability_gate_bce"], terms)
