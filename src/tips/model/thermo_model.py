"""ThermoModel, a trunk with the thermodynamic head, and ForcedInstabilityGate for evaluation."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import Tensor, nn

from ..accelerated import AcceleratedMessageContext
from ..thermo import (
    AtomContributions,
    ColdEquationOfState,
    ResponseDiagnostics,
    StaticIsotherm,
    ThermoCoefficients,
    ThermoOutput,
)
from .config import ModelConfig
from .esen import ESENTrunk
from .head import ThermodynamicHead
from .inputs import direct_head_inputs, uma_invariants
from .lattice import encode_regions
from .layers import graph_count, structure_means
from .painn import PaiNNTrunk


class ThermoModel(nn.Module):
    """Trunk on frozen UMA embeddings with an analytic thermodynamic head."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        config = ModelConfig() if config is None else config
        self.config = config
        self.trunk = ESENTrunk(config) if config.trunk == "esen" else PaiNNTrunk(config)
        self.head = ThermodynamicHead(config)

    def encode(
        self,
        embeddings: Tensor,
        atomic_numbers: Tensor,
        edge_index: Tensor,
        edge_vectors: Tensor,
        batch: Tensor,
        *,
        accelerated_context: AcceleratedMessageContext | None = None,
        reference_volume_A3: Tensor | None = None,
    ) -> ThermoCoefficients:
        """Encode structures once, for any number of (T, P) states.

        ``reference_volume_A3`` has the volume of each atom, such as its Voronoi volume in the relaxed input. Only
        models with volume_anchor "reference" use it."""

        config, head = self.config, self.head
        state = self.trunk(
            embeddings, atomic_numbers, edge_index, edge_vectors, batch, accelerated_context=accelerated_context
        )
        reference = None
        if config.volume_anchor == "reference":
            reference = self._reference_volumes(reference_volume_A3, atomic_numbers, embeddings.device)
        inputs = direct_head_inputs(embeddings, config)
        if head.experimental is not None and head.experimental.static_uma_width:
            inputs["static_inputs"] = uma_invariants(embeddings, config)
        return head.coefficients(
            state,
            batch,
            reference,
            atomic_numbers,
            **inputs,
            **encode_regions(config, atomic_numbers, edge_index, edge_vectors),
        )

    @staticmethod
    def _reference_volumes(volumes: Tensor | None, atomic_numbers: Tensor, device: torch.device) -> Tensor:
        if volumes is None:
            raise ValueError("this model anchors volumes and needs reference_volume_A3")
        if volumes.shape != atomic_numbers.shape:
            raise ValueError("reference_volume_A3 must have one entry per atom")
        volumes = volumes.to(device=device, dtype=torch.float32)
        if bool((~torch.isfinite(volumes) | (volumes <= 0.0)).any()):
            raise ValueError("reference volumes must be finite and positive")
        return volumes

    def evaluate(
        self,
        coefficients: ThermoCoefficients,
        temperature_K: Tensor,
        pressure_GPa: Tensor,
        query_to_graph: Tensor | None = None,
        query_mode: Tensor | None = None,
    ) -> ThermoOutput:
        """Outputs at temperatures (K) and pressures (GPa), see ResponseMixin for the queries."""

        return self.head(coefficients, temperature_K, pressure_GPa, query_to_graph, query_mode)

    def atomwise_contributions(
        self,
        coefficients: ThermoCoefficients,
        temperature_K: Tensor,
        pressure_GPa: Tensor,
        query_to_graph: Tensor | None = None,
        query_mode: Tensor | None = None,
    ) -> AtomContributions:
        """Per-atom shares of G, S and V, whose means over each query's atoms are the values of ``evaluate``."""

        return self.head.contributions(coefficients, temperature_K, pressure_GPa, query_to_graph, query_mode)

    def element_reference_energy(self, atomic_numbers: Tensor, batch: Tensor) -> tuple[Tensor, Tensor]:
        """``sum_el x_el mu_el`` (eV/atom) of each structure, and whether all its elements have a trained mu_el.

        In the experimental mode G minus this energy is ``G - H_SER`` of the thermochemical tables."""

        adapter = self.head.experimental
        if adapter is None or not self.config.experimental_element_references:
            raise ValueError("this model has no per-element reference energies")
        numbers = atomic_numbers.to(device=adapter.element_reference_eV.device)
        graphs = batch.to(device=numbers.device)
        n_graphs = graph_count(batch)
        reference = structure_means(adapter.element_reference_eV.index_select(0, numbers), graphs, n_graphs)
        missing = (~adapter.element_reference_mask.index_select(0, numbers)).long()
        unknown = torch.zeros(n_graphs, dtype=torch.long, device=numbers.device).index_add_(0, graphs, missing)
        return reference, unknown == 0

    def forward(
        self,
        embeddings: Tensor,
        atomic_numbers: Tensor,
        edge_index: Tensor,
        edge_vectors: Tensor,
        batch: Tensor,
        temperature_K: Tensor,
        pressure_GPa: Tensor,
        query_to_graph: Tensor | None = None,
        reference_volume_A3: Tensor | None = None,
        return_cold_equation_of_state: bool = False,
        query_mode: Tensor | None = None,
        static_node_pressure_GPa: Tensor | None = None,
        static_node_to_graph: Tensor | None = None,
        return_coefficients: bool = False,
        return_response_diagnostics: bool = False,
    ) -> (
        ThermoOutput
        | tuple[ThermoOutput | ColdEquationOfState | StaticIsotherm | ThermoCoefficients | ResponseDiagnostics, ...]
    ):
        """Encode and evaluate. Returns the outputs, or a tuple of them and the extras asked for.

        The order of the extras is the cold equation of state, the static isotherm (at ``static_node_pressure_GPa`` of
        the structures ``static_node_to_graph``), the coefficients and the response diagnostics."""

        coefficients = self.encode(
            embeddings, atomic_numbers, edge_index, edge_vectors, batch, reference_volume_A3=reference_volume_A3
        )
        queries = (temperature_K, pressure_GPa, query_to_graph, query_mode)
        diagnostics = None
        if return_response_diagnostics:
            output, diagnostics = self.head.respond_with_diagnostics(coefficients, *queries)
        else:
            output = self.evaluate(coefficients, *queries)
        results: list[object] = [output]
        if return_cold_equation_of_state:
            results.append(self.head.cold_equation_of_state(coefficients))
        if static_node_pressure_GPa is not None:
            if static_node_to_graph is None:
                raise ValueError("static_node_pressure_GPa needs static_node_to_graph")
            results.append(self.head.static_isotherm(coefficients, static_node_pressure_GPa, static_node_to_graph))
        if return_coefficients:
            results.append(coefficients)
        if diagnostics is not None:
            results.append(diagnostics)
        return output if len(results) == 1 else tuple(results)


FORCED_INSTABILITY_CLASSES = {"stable": 0.0, "unstable": 1.0}  # gate value of each class


class ForcedInstabilityGate:
    """Context in which every structure is encoded with a fixed instability gate, for evaluation.

    ``state`` is "stable" (gate 0, no anharmonic offset a0), "unstable" (gate 1) or a value in [0, 1]. Only a0 changes,
    which shifts G of the physical query modes. The instability logits, which other terms use, stay the model's own::

        with ForcedInstabilityGate(predictor.models, "stable"):
            forced = predictor.predict(structures, temperature_K=..., statistics="quantum")
    """

    def __init__(self, models: ThermoModel | Iterable[ThermoModel], state: str | float) -> None:
        self.models = [models] if isinstance(models, ThermoModel) else list(models)
        if isinstance(state, str):
            if state not in FORCED_INSTABILITY_CLASSES:
                raise ValueError(f"state must be one of {sorted(FORCED_INSTABILITY_CLASSES)} or a gate in [0, 1]")
            state = FORCED_INSTABILITY_CLASSES[state]
        self.value = float(state)
        if not 0.0 <= self.value <= 1.0:
            raise ValueError(f"a forced gate must lie in [0, 1], got {self.value}")
        if any(model.config.instability_gate == "none" for model in self.models):
            raise ValueError("ForcedInstabilityGate needs models with an instability gate (instability_gate)")
        self.saved: list[float | None] = []

    def __enter__(self) -> ForcedInstabilityGate:  # noqa: PYI034
        self.saved = [model.head.forced_instability_gate for model in self.models]
        for model in self.models:
            model.head.forced_instability_gate = self.value
        return self

    def __exit__(self, *exc: object) -> None:
        for model, value in zip(self.models, self.saved, strict=True):
            model.head.forced_instability_gate = value
