"""eSEN trunk: fairchem's eSCN-MD blocks (UMA) on frozen l <= 2 embeddings."""

from __future__ import annotations

import inspect

import torch
from torch import Tensor, nn

from ..accelerated import AcceleratedMessageContext
from .config import ModelConfig
from .painn import LatentState

ESEN_LMAX = 2
ESEN_EDGE_CHANNELS = 64


class ESENTrunk(nn.Module):
    """Equivariant trunk with lmax = mmax = 2.

    The 9 spherical-harmonic channels of the frozen embedding use UMA's harmonics and Wigner conventions. They are
    projected per degree to ``hidden_dim`` channels, and an element embedding is added to l = 0. Edges follow fairchem:
    ``edge_index[0]`` sends to ``edge_index[1]``, and rotations are built from ``pos[sender] - pos[receiver]``."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        from fairchem.core.models.uma.common.quaternion.quaternion_wigner_utils import (
            create_wigner_data_module,
        )
        from fairchem.core.models.uma.common.so3 import CoefficientMapping, SO3_Grid
        from fairchem.core.models.uma.escn_md_block import eSCNMD_Block
        from fairchem.core.models.uma.nn.execution_backends import get_execution_backend
        from fairchem.core.models.uma.nn.layer_norm import get_normalization_layer
        from fairchem.core.models.uma.nn.radial import GaussianSmearing, PolynomialEnvelope
        from fairchem.core.models.uma.nn.so3_layers import SO3_Linear

        self.config = config
        channels = config.hidden_dim
        self.backend_impl = get_execution_backend("general")
        self.mapping = CoefficientMapping(ESEN_LMAX, ESEN_LMAX)
        self.grid = nn.ModuleDict(
            {
                "lmax_lmax": SO3_Grid(ESEN_LMAX, ESEN_LMAX, resolution=None, rescale=True),
                "lmax_mmax": SO3_Grid(ESEN_LMAX, ESEN_LMAX, resolution=None, rescale=True),
            }
        )
        self.wigner_data = create_wigner_data_module(lmax=ESEN_LMAX, lmin=5)
        self.input_projection = SO3_Linear(config.embedding_dim, channels, lmax=ESEN_LMAX)
        self.element_embedding = nn.Embedding(config.max_atomic_number + 1, channels)
        self.distance_expansion = GaussianSmearing(0.0, config.cutoff_A, config.num_rbf, 2.0)
        self.source_embedding = nn.Embedding(config.max_atomic_number + 1, ESEN_EDGE_CHANNELS)
        self.target_embedding = nn.Embedding(config.max_atomic_number + 1, ESEN_EDGE_CHANNELS)
        nn.init.uniform_(self.source_embedding.weight, -0.001, 0.001)
        nn.init.uniform_(self.target_embedding.weight, -0.001, 0.001)
        edge_channels = [
            config.num_rbf + 2 * ESEN_EDGE_CHANNELS,
            ESEN_EDGE_CHANNELS,
            ESEN_EDGE_CHANNELS,
        ]
        self.envelope = PolynomialEnvelope(exponent=5)
        self.blocks = nn.ModuleList(
            eSCNMD_Block(
                channels,
                channels,
                ESEN_LMAX,
                ESEN_LMAX,
                self.mapping,
                self.grid,
                edge_channels,
                config.cutoff_A,
                "rms_norm_sh",
                "gate",
                "grid",
                activation_checkpoint_chunk_size=None,
                backend=self.backend_impl,
            )
            for _ in range(config.num_layers)
        )
        self.norm = get_normalization_layer("rms_norm_sh", lmax=ESEN_LMAX, num_channels=channels)
        # Blocks of fairchem >= 2.24 take the target atoms of the edge messages as an argument.
        self.block_takes_scatter_target = "scatter_target" in inspect.signature(eSCNMD_Block.forward).parameters

    def forward(
        self,
        embeddings: Tensor,
        atomic_numbers: Tensor,
        edge_index: Tensor,
        edge_vectors: Tensor,
        batch: Tensor,
        *,
        accelerated_context: AcceleratedMessageContext | None = None,
    ) -> LatentState:
        del batch, accelerated_context
        x = self.spherical(embeddings, atomic_numbers, edge_index, edge_vectors)
        return LatentState(x[:, 0, :], x[:, 1:4, :])

    def spherical(
        self, embeddings: Tensor, atomic_numbers: Tensor, edge_index: Tensor, edge_vectors: Tensor
    ) -> Tensor:
        """Final ``[atoms, 9, hidden_dim]`` spherical-harmonic node features."""

        from fairchem.core.models.uma.common.quaternion.wigner_d_hybrid import (
            axis_angle_wigner_hybrid,
        )

        if embeddings.ndim != 3 or embeddings.shape[1] < (ESEN_LMAX + 1) ** 2:
            raise ValueError("the eSEN trunk needs embeddings of shape [atoms, at least 9, dim]")
        x = self.input_projection(embeddings[:, : (ESEN_LMAX + 1) ** 2].detach())
        element = self.element_embedding(atomic_numbers).unsqueeze(1)
        x = torch.cat((x[:, :1] + element, x[:, 1:]), dim=1)
        if edge_index.shape[1] > 0:
            sender_to_receiver = -edge_vectors.to(x.dtype)
            distance = torch.linalg.vector_norm(sender_to_receiver, dim=1)
            wigner, wigner_inv = axis_angle_wigner_hybrid(
                sender_to_receiver,
                ESEN_LMAX,
                coeffs=self.wigner_data.coeffs,
                U_blocks=self.wigner_data.U_blocks,
                custom_kernels=self.wigner_data.custom_kernels,
            )
            wigner, wigner_inv = self.backend_impl.prepare_wigner(
                wigner, wigner_inv, self.mapping, None
            )
            envelope = self.envelope(distance / self.config.cutoff_A).reshape(-1, 1, 1)
            x_edge = torch.cat(
                (
                    self.distance_expansion(distance),
                    self.source_embedding(atomic_numbers[edge_index[0]]),
                    self.target_embedding(atomic_numbers[edge_index[1]]),
                ),
                dim=1,
            )
            wigner_inv_envelope = wigner_inv * envelope
            scatter = {"scatter_target": edge_index[1]} if self.block_takes_scatter_target else {}
            for block in self.blocks:
                x = block(
                    x,
                    x_edge,
                    edge_index,
                    wigner,
                    wigner_inv_envelope,
                    total_atoms_across_gp_ranks=x.shape[0],
                    **scatter,
                )
        return self.norm(x)
