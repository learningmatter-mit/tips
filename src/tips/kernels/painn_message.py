"""PaiNN message step as one fused Triton kernel, without ``[edges, features]`` tensors in the forward pass.

A program handles one node and one block of features and accumulates the messages over the node's edges. The radial
filter ``gate(d) = W rbf(d) env(d) + b env(d)`` is tabulated on a uniform grid of distances and interpolated linearly.
The interpolated filter is linear in W and b, so their gradients are exact for the interpolated radial features. The
interpolation is the only difference from PaiNNMessage.forward_torch, a relative error of about 1e-5 for 1024 bins over
6 A. The edge vectors are constants, without gradients.

Shapes: E edges, N nodes, F features, B bins, ``phi [N, 3 F]`` with the factors of the scalar message, of the sender's
vectors and of the edge direction, ``v [N, 3, F]``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


def _row_pointers(index: torch.Tensor, n_nodes: int) -> torch.Tensor:
    """``[N + 1]`` offsets of the rows of a sorted index."""

    pointers = torch.zeros(n_nodes + 1, dtype=torch.int32, device=index.device)
    pointers[1:] = torch.cumsum(torch.bincount(index, minlength=n_nodes), 0).to(torch.int32)
    return pointers


class EdgeLayout:
    """Edges of a graph by receiver for the forward pass, and by sender for the backward pass (``build_csc``).

    ``edge_index`` (sender, receiver) must be sorted by receiver. ``tables`` are those of build_radial_tables."""

    def __init__(
        self,
        edge_index: torch.Tensor,
        directions: torch.Tensor,
        distances: torch.Tensor,
        n_nodes: int,
        cutoff: float,
        nbins: int,
        *,
        build_csc: bool,
        tables: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        sender, receiver = edge_index[0].contiguous(), edge_index[1].contiguous()
        self.E, self.N = sender.numel(), int(n_nodes)
        # position on the distance grid, kept below the last bin
        position = (distances.float() / float(cutoff)) * (nbins - 1)
        self.tpos = position.clamp_(0.0, float(nbins - 1) - 1e-4).contiguous()
        pointers = _row_pointers(receiver, self.N)
        self.lo, self.hi = pointers[:-1], pointers[1:]
        self.col = sender.to(torch.int32)
        self.u = directions.float().contiguous()
        # The backward view is built here because changing the layout during backward breaks the torch.compile graph.
        self.radial = None
        if build_csc:
            order = torch.argsort(sender)
            pointers = _row_pointers(sender, self.N)
            self.bwd_lo, self.bwd_hi = pointers[:-1], pointers[1:]
            self.bwd_col = receiver[order].to(torch.int32)
            self.bwd_u, self.bwd_tpos = self.u[order].contiguous(), self.tpos[order].contiguous()
            self.radial = self._radial_features(*tables)

    def _radial_features(self, rbf_table: torch.Tensor, env_table: torch.Tensor) -> torch.Tensor:
        """``[E, num_rbf + 1]`` interpolated ``rbf env`` and ``env`` in the backward order."""

        b0 = self.bwd_tpos.to(torch.int32).long()
        fr = (self.bwd_tpos - b0.to(self.bwd_tpos.dtype)).unsqueeze(-1)
        r0, r1 = rbf_table[b0], rbf_table[b0 + 1]
        e0, e1 = env_table[b0].unsqueeze(-1), env_table[b0 + 1].unsqueeze(-1)
        return torch.cat([r0 + fr * (r1 - r0), e0 + fr * (e1 - e0)], dim=-1).to(torch.float32).contiguous()


def build_radial_tables(rbf_module, cutoff: float, nbins: int, device, dtype=torch.float32):
    """``rbf(d) env(d)`` ``[B, num_rbf]`` and ``env(d)`` ``[B]`` on a uniform grid of distances."""

    distance = torch.linspace(0.0, float(cutoff), nbins, device=device, dtype=torch.float32)
    rbf, env = rbf_module(distance)
    return (rbf * env.unsqueeze(-1)).to(dtype).contiguous(), env.to(dtype).contiguous()


@triton.jit
def _msg_fwd(
    lo_ptr, hi_ptr, col, u_ptr, tpos_ptr, phi_ptr, v_ptr, tab_ptr,
    out_s, out_v,
    F: tl.constexpr, BF: tl.constexpr, BE: tl.constexpr,
):  # fmt: skip
    pid_n = tl.program_id(0)
    pid_f = tl.program_id(1)
    off = pid_f * BF + tl.arange(0, BF)
    mf = off < F
    lo = tl.load(lo_ptr + pid_n)
    hi = tl.load(hi_ptr + pid_n)

    acc_s = tl.zeros([BF], dtype=tl.float32)
    acc_x = tl.zeros([BF], dtype=tl.float32)
    acc_y = tl.zeros([BF], dtype=tl.float32)
    acc_z = tl.zeros([BF], dtype=tl.float32)

    for e0 in range(lo, hi, BE):
        eo = e0 + tl.arange(0, BE)
        me = eo < hi
        src = tl.load(col + eo, mask=me, other=0).to(tl.int32)
        t = tl.load(tpos_ptr + eo, mask=me, other=0.0)
        b0 = t.to(tl.int32)
        fr = (t - b0.to(tl.float32))[:, None]
        ux = tl.load(u_ptr + eo * 3 + 0, mask=me, other=0.0)[:, None]
        uy = tl.load(u_ptr + eo * 3 + 1, mask=me, other=0.0)[:, None]
        uz = tl.load(u_ptr + eo * 3 + 2, mask=me, other=0.0)[:, None]

        m2 = me[:, None] & mf[None, :]
        pb = phi_ptr + src[:, None].to(tl.int64) * (3 * F) + off[None, :]
        t0 = tab_ptr + b0[:, None].to(tl.int64) * (3 * F) + off[None, :]
        t1 = t0 + 3 * F
        vb = v_ptr + src[:, None].to(tl.int64) * (3 * F) + off[None, :]

        a = tl.load(t0, mask=m2, other=0.0).to(tl.float32)
        g0 = a + fr * (tl.load(t1, mask=m2, other=0.0).to(tl.float32) - a)
        a = tl.load(t0 + F, mask=m2, other=0.0).to(tl.float32)
        g1 = a + fr * (tl.load(t1 + F, mask=m2, other=0.0).to(tl.float32) - a)
        a = tl.load(t0 + 2 * F, mask=m2, other=0.0).to(tl.float32)
        g2 = a + fr * (tl.load(t1 + 2 * F, mask=m2, other=0.0).to(tl.float32) - a)

        xs = tl.load(pb, mask=m2, other=0.0).to(tl.float32) * g0
        xvv = tl.load(pb + F, mask=m2, other=0.0).to(tl.float32) * g1
        xvs = tl.load(pb + 2 * F, mask=m2, other=0.0).to(tl.float32) * g2

        vx = tl.load(vb, mask=m2, other=0.0).to(tl.float32)
        vy = tl.load(vb + F, mask=m2, other=0.0).to(tl.float32)
        vz = tl.load(vb + 2 * F, mask=m2, other=0.0).to(tl.float32)

        acc_s += tl.sum(xs, axis=0)
        acc_x += tl.sum(xvv * vx + xvs * ux, axis=0)
        acc_y += tl.sum(xvv * vy + xvs * uy, axis=0)
        acc_z += tl.sum(xvv * vz + xvs * uz, axis=0)

    ob = pid_n.to(tl.int64)
    tl.store(out_s + ob * F + off, acc_s, mask=mf)
    tl.store(out_v + ob * 3 * F + off, acc_x, mask=mf)
    tl.store(out_v + ob * 3 * F + F + off, acc_y, mask=mf)
    tl.store(out_v + ob * 3 * F + 2 * F + off, acc_z, mask=mf)


# One program per sender, so the gradients of phi and v need no atomic additions.
@triton.jit
def _msg_bwd(
    lo_ptr, hi_ptr, row, u_ptr, tpos_ptr, phi_ptr, v_ptr, tab_ptr,
    gs_ptr, gv_ptr,
    gphi_ptr, gv_out, ggate_ptr,
    F: tl.constexpr, BF: tl.constexpr, BE: tl.constexpr, WGRAD: tl.constexpr,
):  # fmt: skip
    pid_n = tl.program_id(0)
    pid_f = tl.program_id(1)
    off = pid_f * BF + tl.arange(0, BF)
    mf = off < F
    lo = tl.load(lo_ptr + pid_n)
    hi = tl.load(hi_ptr + pid_n)

    nb = pid_n.to(tl.int64) * (3 * F)
    p0 = tl.load(phi_ptr + nb + off, mask=mf, other=0.0).to(tl.float32)
    p1 = tl.load(phi_ptr + nb + F + off, mask=mf, other=0.0).to(tl.float32)
    p2 = tl.load(phi_ptr + nb + 2 * F + off, mask=mf, other=0.0).to(tl.float32)
    vx = tl.load(v_ptr + nb + off, mask=mf, other=0.0).to(tl.float32)
    vy = tl.load(v_ptr + nb + F + off, mask=mf, other=0.0).to(tl.float32)
    vz = tl.load(v_ptr + nb + 2 * F + off, mask=mf, other=0.0).to(tl.float32)

    ap0 = tl.zeros([BF], dtype=tl.float32)
    ap1 = tl.zeros([BF], dtype=tl.float32)
    ap2 = tl.zeros([BF], dtype=tl.float32)
    avx = tl.zeros([BF], dtype=tl.float32)
    avy = tl.zeros([BF], dtype=tl.float32)
    avz = tl.zeros([BF], dtype=tl.float32)

    for e0 in range(lo, hi, BE):
        eo = e0 + tl.arange(0, BE)
        me = eo < hi
        dstn = tl.load(row + eo, mask=me, other=0).to(tl.int32)
        t = tl.load(tpos_ptr + eo, mask=me, other=0.0)
        b0 = t.to(tl.int32)
        fr = (t - b0.to(tl.float32))[:, None]
        ux = tl.load(u_ptr + eo * 3 + 0, mask=me, other=0.0)[:, None]
        uy = tl.load(u_ptr + eo * 3 + 1, mask=me, other=0.0)[:, None]
        uz = tl.load(u_ptr + eo * 3 + 2, mask=me, other=0.0)[:, None]

        m2 = me[:, None] & mf[None, :]
        t0 = tab_ptr + b0[:, None].to(tl.int64) * (3 * F) + off[None, :]
        t1 = t0 + 3 * F
        gb = gv_ptr + dstn[:, None].to(tl.int64) * (3 * F) + off[None, :]

        a = tl.load(t0, mask=m2, other=0.0).to(tl.float32)
        g0 = a + fr * (tl.load(t1, mask=m2, other=0.0).to(tl.float32) - a)
        a = tl.load(t0 + F, mask=m2, other=0.0).to(tl.float32)
        g1 = a + fr * (tl.load(t1 + F, mask=m2, other=0.0).to(tl.float32) - a)
        a = tl.load(t0 + 2 * F, mask=m2, other=0.0).to(tl.float32)
        g2 = a + fr * (tl.load(t1 + 2 * F, mask=m2, other=0.0).to(tl.float32) - a)

        gxs = tl.load(gs_ptr + dstn[:, None].to(tl.int64) * F + off[None, :], mask=m2, other=0.0)
        gvx = tl.load(gb, mask=m2, other=0.0)
        gvy = tl.load(gb + F, mask=m2, other=0.0)
        gvz = tl.load(gb + 2 * F, mask=m2, other=0.0)
        gxvv = gvx * vx[None, :] + gvy * vy[None, :] + gvz * vz[None, :]
        gxvs = gvx * ux + gvy * uy + gvz * uz

        ap0 += tl.sum(gxs * g0, axis=0)
        ap1 += tl.sum(gxvv * g1, axis=0)
        ap2 += tl.sum(gxvs * g2, axis=0)

        xvv = p1[None, :] * g1
        avx += tl.sum(xvv * gvx, axis=0)
        avy += tl.sum(xvv * gvy, axis=0)
        avz += tl.sum(xvv * gvz, axis=0)

        if WGRAD:
            eb = ggate_ptr + eo[:, None].to(tl.int64) * (3 * F) + off[None, :]
            tl.store(eb, gxs * p0[None, :], mask=m2)
            tl.store(eb + F, gxvv * p1[None, :], mask=m2)
            tl.store(eb + 2 * F, gxvs * p2[None, :], mask=m2)

    tl.store(gphi_ptr + nb + off, ap0, mask=mf)
    tl.store(gphi_ptr + nb + F + off, ap1, mask=mf)
    tl.store(gphi_ptr + nb + 2 * F + off, ap2, mask=mf)
    tl.store(gv_out + nb + off, avx, mask=mf)
    tl.store(gv_out + nb + F + off, avy, mask=mf)
    tl.store(gv_out + nb + 2 * F + off, avz, mask=mf)


def _launch_options(features: int, degree: float) -> dict[str, int]:
    return {
        "F": features,
        "BF": 64 if features >= 64 else 32,
        "BE": 16 if degree >= 16 else 8,
        "num_warps": 4,
    }


def _filter_table(weight, bias, rbf_table, env_table) -> torch.Tensor:
    """``[B, 3 F]`` radial filter at the grid distances."""

    return torch.addmm(env_table.unsqueeze(-1) * bias, rbf_table, weight.t()).contiguous()


class FusedMessage(torch.autograd.Function):
    """``(phi, v, weight [3 F, num_rbf], bias [3 F]) -> (ds [N, F], dv [N, 3, F])``.

    With a separate setup_context torch.compile does not break the graph at each message block, so the filter table is
    computed twice."""

    @staticmethod
    def forward(phi, v, weight, bias, layout: EdgeLayout, rbf_table, env_table):
        N, F = v.shape[0], v.shape[2]
        phi, v = phi.contiguous(), v.contiguous()
        table = _filter_table(weight, bias, rbf_table, env_table)
        options = _launch_options(F, layout.E / max(N, 1))
        ds = torch.empty(N, F, device=v.device, dtype=torch.float32)
        dv = torch.empty(N, 3, F, device=v.device, dtype=torch.float32)
        edges = (layout.lo, layout.hi, layout.col, layout.u, layout.tpos)
        _msg_fwd[(N, triton.cdiv(F, options["BF"]))](*edges, phi, v, table, ds, dv, **options)
        return ds, dv

    @staticmethod
    def setup_context(ctx, inputs, output):
        phi, v, weight, bias, layout, rbf_table, env_table = inputs
        ctx.save_for_backward(phi.contiguous(), v.contiguous(), _filter_table(weight, bias, rbf_table, env_table))
        ctx.layout = layout
        ctx.needs_wgrad = weight.requires_grad or bias.requires_grad

    @staticmethod
    def backward(ctx, gs, gv):
        phi, v, table = ctx.saved_tensors
        layout = ctx.layout
        if layout.radial is None:
            raise RuntimeError("layout has no backward view (build EdgeLayout with build_csc=True)")
        N, F = v.shape[0], v.shape[2]
        gs, gv = gs.contiguous().float(), gv.contiguous().float()
        options = _launch_options(F, layout.E / max(N, 1))
        gphi = torch.zeros(N, 3 * F, device=v.device, dtype=torch.float32)
        gvo = torch.empty(N, 3, F, device=v.device, dtype=torch.float32)
        # gradient of the filter of each edge, only for those of weight and bias
        gate_shape = (layout.E, 3 * F) if ctx.needs_wgrad else (0,)
        ggate = torch.empty(gate_shape, device=v.device, dtype=torch.float32)
        edges = (layout.bwd_lo, layout.bwd_hi, layout.bwd_col, layout.bwd_u, layout.bwd_tpos)
        _msg_bwd[(N, triton.cdiv(F, options["BF"]))](
            *edges, phi, v, table, gs, gv, gphi, gvo, ggate, WGRAD=ctx.needs_wgrad, **options
        )
        gweight = gbias = None
        if ctx.needs_wgrad:
            gradient = (ggate.t() @ layout.radial).float()
            gweight, gbias = gradient[:, :-1].contiguous(), gradient[:, -1].contiguous()
        return gphi, gvo, gweight, gbias, None, None, None


def fused_message(phi, v, w_linear, layout, rbf_table, env_table):
    """Scalar and vector messages ``(ds, dv)`` of a PaiNN block with the radial layer ``w_linear``."""

    return FusedMessage.apply(phi, v, w_linear.weight, w_linear.bias, layout, rbf_table, env_table)


__all__ = ["EdgeLayout", "FusedMessage", "build_radial_tables", "fused_message"]
