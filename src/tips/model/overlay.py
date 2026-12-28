"""The r2SCAN overlay: networks and an element table whose raw outputs move the base coefficients to the r2SCAN level.

``ThermodynamicHead.level_coefficients`` applies the outputs.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import torch
from torch import Tensor, nn

from .adapter import ExperimentalAdapter
from .config import ModelConfig, static_component_config
from .inputs import uma_invariant_count
from .layers import zero_output_mlp


class OverlayComponent(NamedTuple):
    """One component of the overlay."""

    switch: str  # the ModelConfig field that enables it ("": always on)
    columns: int  # raw output columns
    source: str  # "invariants": an MLP of the UMA invariants, "features": filled in from the trunk features
    module: str  # LevelOverlay attribute


# In column order: the invariant components first. The order and the names are recorded in overlay bundles.
R2SCAN_COMPONENTS: dict[str, OverlayComponent] = {
    # MLPs of the invariants: ln of the spectrum scale, pressure shift, (dlnB0, dB')
    "spectral": OverlayComponent("", 1, "invariants", "network"),
    "volume": OverlayComponent("r2scan_pressure_shift", 1, "invariants", "pressure_network"),
    "eos": OverlayComponent("r2scan_eos_shift", 2, "invariants", "eos_network"),
    # P(metal), the spectral shift of each element in all-metal structures, and the static energy
    "metal_composition": OverlayComponent("r2scan_metal_rule", 1, "features", ""),
    "metal_shift": OverlayComponent("r2scan_metal_spectral", 1, "features", "metal_element_shift"),
    "static": OverlayComponent("r2scan_static", 1, "features", "static"),
}


class LevelOverlay(nn.Module):
    """The enabled components of the overlay (``components``, with their raw output ``columns``).

    Networks have a zero output layer and the table starts at zero, so the overlay starts as the identity.
    """

    def __init__(self, config: ModelConfig, head_width: int) -> None:
        super().__init__()
        self.input_width = config.embedding_dim * uma_invariant_count(config)
        self.components = tuple(
            name for name, part in R2SCAN_COMPONENTS.items() if not part.switch or getattr(config, part.switch)
        )
        self.columns: dict[str, slice] = {}
        self.raw_width = 0
        for name in self.components:
            self.columns[name] = slice(self.raw_width, self.raw_width + R2SCAN_COMPONENTS[name].columns)
            self.raw_width += R2SCAN_COMPONENTS[name].columns

        self.register_buffer("uma_mean", torch.zeros(self.input_width))  # standardization, set by the fit
        self.register_buffer("uma_std", torch.ones(self.input_width))
        for name, part in R2SCAN_COMPONENTS.items():
            if part.source != "invariants":
                continue
            network = None
            if name in self.components:
                width, depth = config.r2scan_overlay_width, config.r2scan_overlay_layers
                network = zero_output_mlp(self.input_width, width, depth, part.columns)
            setattr(self, part.module, network)

        n_elements = config.max_atomic_number + 1
        if "metal_shift" in self.components:
            self.register_buffer("metal_element_shift", torch.zeros(n_elements))
            if config.r2scan_metal_anchor:
                self.register_buffer("metal_anchor_offset", torch.zeros(n_elements))  # anchor minus table entry
        self.static: ExperimentalAdapter | None = None
        if "static" in self.components:
            self.static = ExperimentalAdapter(static_component_config(config), head_width)
            self.register_buffer("element_offset_eV", torch.zeros(n_elements))

    def layout(self) -> list[dict[str, Any]]:
        """Names and raw output columns of the enabled components, as recorded in overlay bundles."""

        return [{"name": name, "columns": [part.start, part.stop]} for name, part in self.columns.items()]

    def forward(self, invariants: Tensor) -> Tensor:
        """Raw outputs ``[atoms, columns]`` of the invariant components from the invariants ``[atoms, input_width]``."""

        if invariants.ndim != 2 or invariants.shape[1] != self.input_width:
            shape = tuple(invariants.shape)
            raise ValueError(f"the r2scan overlay needs {self.input_width} invariant columns, got {shape}")
        standardized = (invariants.to(self.uma_mean.dtype) - self.uma_mean) / self.uma_std
        parts = [R2SCAN_COMPONENTS[name] for name in self.components]
        outputs = [getattr(self, part.module)(standardized) for part in parts if part.source == "invariants"]
        return torch.cat(outputs, dim=1)
