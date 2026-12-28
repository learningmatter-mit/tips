"""PaiNN trunk: equivariant message passing on frozen UMA embeddings."""

from __future__ import annotations

from typing import Literal, NamedTuple

import torch
from torch import Tensor, nn

from ..accelerated import (
    AcceleratedMessageContext,
    AccelerationUnavailable,
    BackendName,
    accelerated_message,
    build_accelerated_context,
    resolve_backend,
)
from .config import ModelConfig

# Added to squared norms: in the RMS normalization and the update, and in the norms of the l = 2 input channels.
NORM_EPS = 1.0e-6
L2_NORM_EPS = 1.0e-8


class LatentState(NamedTuple):
    """Scalar ``[atoms, C]`` and Cartesian vector ``[atoms, 3, C]`` node features."""

    scalar: Tensor
    vector: Tensor


class GaussianRBF(nn.Module):
    """Gaussian distance expansion with a smooth polynomial cutoff."""

    def __init__(self, num_rbf: int = 16, cutoff_A: float = 6.0) -> None:
        super().__init__()
        if num_rbf < 2 or cutoff_A <= 0.0:
            raise ValueError("num_rbf must be at least 2 and cutoff_A must be positive")
        self.num_rbf = int(num_rbf)
        self.cutoff_A = float(cutoff_A)
        self.width = self.cutoff_A / (self.num_rbf - 1)
        self.register_buffer("centers", torch.linspace(0.0, self.cutoff_A, self.num_rbf))

    def forward(self, distance_A: Tensor) -> tuple[Tensor, Tensor]:
        centers = self.centers.to(dtype=distance_A.dtype)
        radial = torch.exp(-0.5 * ((distance_A.unsqueeze(-1) - centers) / self.width).square())
        reduced = distance_A / self.cutoff_A
        envelope_value = 1.0 - 21.0 * reduced**5 + 35.0 * reduced**6 - 15.0 * reduced**7
        envelope = torch.where(reduced < 1.0, envelope_value, torch.zeros_like(reduced))
        return radial, envelope


class PaiNNMessage(nn.Module):
    """Equivariant message block, with a torch and an accelerated implementation."""

    def __init__(self, hidden_dim: int, num_rbf: int) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.phi = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3 * hidden_dim),
        )
        self.radial = nn.Linear(num_rbf, 3 * hidden_dim)

    def forward_torch(
        self,
        scalar: Tensor,
        vector: Tensor,
        radial_features: Tensor,
        envelope: Tensor,
        directions: Tensor,
        edge_index: Tensor,
    ) -> LatentState:
        sender, receiver = edge_index
        node_terms = self.phi(scalar).index_select(0, sender)
        radial_terms = self.radial(radial_features) * envelope.unsqueeze(1)
        scalar_message, vector_gate, direction_gate = (node_terms * radial_terms).split(
            self.hidden_dim, dim=1
        )

        delta_scalar = torch.zeros_like(scalar).index_add(0, receiver, scalar_message)
        vector_message = vector.index_select(0, sender) * vector_gate.unsqueeze(
            1
        ) + directions.unsqueeze(2) * direction_gate.unsqueeze(1)
        delta_vector = torch.zeros_like(vector).index_add(0, receiver, vector_message)
        return LatentState(scalar + delta_scalar, vector + delta_vector)

    def forward_accelerated(
        self,
        scalar: Tensor,
        vector: Tensor,
        context: AcceleratedMessageContext,
    ) -> LatentState:
        delta_scalar, delta_vector = accelerated_message(
            self.phi(scalar), vector, self.radial, context
        )
        return LatentState(scalar + delta_scalar, vector + delta_vector)


class PaiNNUpdate(nn.Module):
    """Equivariant node update from vector norms and inner products."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.vector_mix = nn.Linear(hidden_dim, 2 * hidden_dim, bias=False)
        self.scalar_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3 * hidden_dim),
        )

    def forward(self, scalar: Tensor, vector: Tensor) -> LatentState:
        mixed_u, mixed_v = self.vector_mix(vector).split(self.hidden_dim, dim=2)
        vector_norm = torch.sqrt(mixed_v.square().sum(dim=1) + NORM_EPS)
        vector_scale, scalar_vector_scale, scalar_shift = self.scalar_mlp(
            torch.cat((scalar, vector_norm), dim=1)
        ).split(self.hidden_dim, dim=1)
        inner_product = (mixed_u * mixed_v).sum(dim=1)
        scalar = scalar + scalar_shift + scalar_vector_scale * inner_product
        vector = vector + vector_scale.unsqueeze(1) * mixed_u
        return LatentState(scalar, vector)


class EquivariantRMSNorm(nn.Module):
    """RMS normalization of scalar ``[atoms, C]`` and vector ``[atoms, 3, C]`` channels.

    By default the centered scalars and the vectors are divided by their own per-atom RMS. With ``joint`` one factor
    ``rsqrt(mean(scalar^2) / 2 + mean(vector^2) / 2 + eps)`` multiplies both, as UMA's
    ``EquivariantRMSNormArraySphericalHarmonicsV2``, so vectors that vanish by symmetry stay at rounding level."""

    def __init__(self, hidden_dim: int, eps: float = NORM_EPS, joint: bool = False) -> None:
        super().__init__()
        self.eps = float(eps)
        self.joint = bool(joint)
        self.scalar_weight = nn.Parameter(torch.ones(hidden_dim))
        self.scalar_bias = nn.Parameter(torch.zeros(hidden_dim))
        self.vector_weight = nn.Parameter(torch.ones(hidden_dim))

    def forward(self, scalar: Tensor, vector: Tensor) -> LatentState:
        centered = scalar - scalar.mean(dim=1, keepdim=True)
        if self.joint:
            scalar_square = centered.square().mean(dim=1, keepdim=True)
            vector_square = vector.square().mean(dim=(1, 2)).unsqueeze(1)
            factor = torch.rsqrt(0.5 * scalar_square + 0.5 * vector_square + self.eps)
            scalar = centered * factor
            vector = vector * factor.unsqueeze(1)
        else:
            scalar = centered * torch.rsqrt(centered.square().mean(dim=1, keepdim=True) + self.eps)
            vector = vector * torch.rsqrt(vector.square().mean(dim=(1, 2), keepdim=True) + self.eps)
        scalar = scalar * self.scalar_weight + self.scalar_bias
        vector = vector * self.vector_weight
        return LatentState(scalar, vector)


class PaiNNLayer(nn.Module):
    """Message, normalization, update, normalization."""

    def __init__(self, hidden_dim: int, num_rbf: int, joint_norm: bool = False) -> None:
        super().__init__()
        self.message = PaiNNMessage(hidden_dim, num_rbf)
        self.message_norm = EquivariantRMSNorm(hidden_dim, joint=joint_norm)
        self.update = PaiNNUpdate(hidden_dim)
        self.update_norm = EquivariantRMSNorm(hidden_dim, joint=joint_norm)

    def forward_torch(
        self,
        state: LatentState,
        radial_features: Tensor,
        envelope: Tensor,
        directions: Tensor,
        edge_index: Tensor,
    ) -> LatentState:
        state = self.message.forward_torch(
            state.scalar,
            state.vector,
            radial_features,
            envelope,
            directions,
            edge_index,
        )
        state = self.message_norm(*state)
        state = self.update(*state)
        return self.update_norm(*state)

    def forward_accelerated(
        self, state: LatentState, context: AcceleratedMessageContext
    ) -> LatentState:
        state = self.message.forward_accelerated(state.scalar, state.vector, context)
        state = self.message_norm(*state)
        state = self.update(*state)
        return self.update_norm(*state)


class PaiNNTrunk(nn.Module):
    """Atomistic encoder, independent of temperature and pressure.

    ``embeddings`` is ``[atoms, channels, embedding_dim]`` and is detached. Channel 0 is invariant, channels 1-3 form a
    Cartesian vector, and channels 4-8 (l = 2) enter through their norms with ``l2_features`` "norms". ``edge_vectors``
    ``[edges, 3]`` point from the sender ``edge_index[0]`` to the receiver ``edge_index[1]``."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        if config is None:
            config = ModelConfig()
        self.config = config
        self.backend: BackendName = config.backend
        hidden = config.hidden_dim
        self.element_embedding = nn.Embedding(
            config.max_atomic_number + 1,
            hidden,
            padding_idx=0,
        )
        self.element_projection = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.scalar_projection = nn.Linear(config.embedding_dim, hidden)
        self.vector_projection = nn.Linear(config.embedding_dim, hidden, bias=False)
        if config.l2_features == "norms":
            self.l2_mix = nn.Linear(config.embedding_dim, hidden, bias=False)
            self.l2_projection = nn.Linear(hidden, hidden)
        self.radial_basis = GaussianRBF(config.num_rbf, config.cutoff_A)
        self.layers = nn.ModuleList(
            PaiNNLayer(hidden, config.num_rbf, config.trunk_norm == "joint") for _ in range(config.num_layers)
        )
        # The heads use the final scalars only, so the last vector weight gets no gradient (an error under DDP).
        self.layers[-1].update_norm.vector_weight.requires_grad_(False)

    def _validate_inputs(
        self,
        embeddings: Tensor,
        atomic_numbers: Tensor,
        edge_index: Tensor,
        edge_vectors: Tensor,
        batch: Tensor,
    ) -> None:
        channels = 9 if self.config.l2_features != "none" else 4
        if embeddings.ndim != 3 or embeddings.shape[1] < channels:
            raise ValueError(
                f"embeddings must have shape [atoms, at least {channels}, embedding_dim]"
            )
        if embeddings.shape[2] != self.config.embedding_dim:
            raise ValueError(
                f"embedding width must be {self.config.embedding_dim}, got {embeddings.shape[2]}"
            )
        for name, value in (("atomic_numbers", atomic_numbers), ("edge_index", edge_index), ("batch", batch)):
            if value.dtype != torch.long:
                raise ValueError(f"{name} must use torch.long indices")
            if name != "edge_index" and value.shape != embeddings.shape[:1]:
                raise ValueError(f"{name} must have one entry per atom")
        if bool(((atomic_numbers < 1) | (atomic_numbers > self.config.max_atomic_number)).any()):
            raise ValueError(f"atomic_numbers must lie in [1, {self.config.max_atomic_number}]")
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape [2, edges]")
        if edge_vectors.shape != (edge_index.shape[1], 3):
            raise ValueError("edge_vectors must have shape [edges, 3]")
        if len({value.device for value in (embeddings, atomic_numbers, edge_index, edge_vectors, batch)}) != 1:
            raise ValueError("all atomistic input tensors must be on the same device")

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
        self._validate_inputs(embeddings, atomic_numbers, edge_index, edge_vectors, batch)
        frozen = embeddings.detach()
        element_features = self.element_projection(self.element_embedding(atomic_numbers))
        scalar = element_features + self.scalar_projection(frozen[:, 0, :])
        if self.config.l2_features == "norms":
            mixed = self.l2_mix(frozen[:, 4:9, :])
            norms = torch.sqrt(mixed.square().sum(dim=1) + L2_NORM_EPS)
            scalar = scalar + self.l2_projection(norms)
        vector = self.vector_projection(frozen[:, 1:4, :])
        state = LatentState(scalar, vector)

        distance = torch.linalg.vector_norm(edge_vectors, dim=1)
        direction = edge_vectors / distance.clamp_min(1.0e-12).unsqueeze(1)
        radial_features, envelope = self.radial_basis(distance)

        selected: Literal["torch", "triton"] = "torch"
        if edge_index.shape[1] > 0:
            selected = resolve_backend(self.backend, embeddings.device)
        context = accelerated_context
        if selected == "triton" and context is None:
            try:
                context = build_accelerated_context(
                    edge_index,
                    edge_vectors,
                    embeddings.shape[0],
                    self.radial_basis,
                    cutoff=self.config.cutoff_A,
                    table_bins=self.config.radial_table_bins,
                    dtype=scalar.dtype,
                )
            except (AccelerationUnavailable, RuntimeError):
                if self.backend != "auto":
                    raise
                selected = "torch"

        for layer in self.layers:
            if selected == "triton":
                assert context is not None
                state = layer.forward_accelerated(state, context)
            else:
                state = layer.forward_torch(state, radial_features, envelope, direction, edge_index)
        return state
