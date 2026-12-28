"""The fused PaiNN message kernel and the selection of the backend."""

from __future__ import annotations

import pytest
import torch

from tips import accelerated
from tips.model import GaussianRBF, PaiNNMessage


def test_backend_selection_on_the_cpu() -> None:
    assert accelerated.resolve_backend("auto", "cpu") == "torch"
    with pytest.raises(accelerated.AccelerationUnavailable):
        accelerated.resolve_backend("triton", "cpu")


@pytest.mark.skipif(not accelerated.accelerated_available("cuda"), reason="the fused kernel needs CUDA and Triton")
def test_fused_message_matches_the_pytorch_message_and_its_gradients() -> None:
    torch.manual_seed(0)
    hidden, num_rbf, cutoff, nodes, degree = 64, 16, 6.0, 300, 40
    edges = nodes * degree
    with torch.device("cuda"):
        message, basis = PaiNNMessage(hidden, num_rbf), GaussianRBF(num_rbf, cutoff)
        senders = torch.randint(0, nodes, (edges,))
        edge_index = torch.stack((senders, torch.arange(nodes).repeat_interleave(degree)))
        directions = torch.nn.functional.normalize(torch.randn(edges, 3), dim=1)
        vectors = directions * (0.8 + 5.0 * torch.rand(edges, 1))
        scalar = torch.randn(nodes, hidden, requires_grad=True)
        vector = torch.randn(nodes, 3, hidden, requires_grad=True)

    def run(fused: bool) -> list[torch.Tensor]:
        if fused:
            context = accelerated.build_accelerated_context(edge_index, vectors, nodes, basis, cutoff=cutoff)
            state = message.forward_accelerated(scalar, vector, context)
        else:
            distance = vectors.norm(dim=1)
            radial, envelope = basis(distance)
            state = message.forward_torch(scalar, vector, radial, envelope, vectors / distance[:, None], edge_index)
        loss = state.scalar.square().sum() + state.vector.square().sum()
        return [state.scalar, state.vector, *torch.autograd.grad(loss, (scalar, vector, message.radial.weight))]

    for fused, expected in zip(run(True), run(False), strict=True):
        assert float((fused - expected).norm() / expected.norm()) < 1.0e-4
