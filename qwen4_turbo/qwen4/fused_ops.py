"""Triton fusions and runtime tuning hooks for Qwen4-Exp (Qwen4-35B-A3B).

Provides four idempotent, updatable monkey-patches plus ``apply_qwen4_fused_ops()``:
- ``apply_qwen4_fused_gdn_norm(enabled=True)``
- ``apply_qwen4_fused_gated_residual(enabled=True)``
- ``apply_qwen4_selective_full_recompute(skip_qsa=False, skip_layers="", mlp_only_on_skip=False)``
- ``apply_qwen4_bijective_gdn_a2a(enabled=True)``
"""

from __future__ import annotations

import logging
import threading
import weakref
from contextlib import nullcontext
from typing import Iterable, List, Optional, Set, Tuple, Union

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor

import triton
import triton.language as tl


logger = logging.getLogger(__name__)

_base_gdn_norm_patched = False
_gdn_norm_patched = False
_gdn_norm_enabled = True
_gr_patched = False
_gr_enabled = True
_GR_TLS = threading.local()
_tp_random_is_checkpointing = None
_mcore_is_activation_recomputing = None
_selective_recompute_patched = False
_recompute_skip_qsa = False
_recompute_skip_layers: Set[int] = set()
_recompute_mlp_only_on_skip = False
_gdn_cp_a2a_patched = False
_gdn_cp_a2a_enabled = True
_gdn_cp_partition_mode = "zigzag"
_GDN_CP_TILE_CACHE: dict = {}


def _parse_layer_set(spec: str) -> Set[int]:
    """Parse 1-indexed comma-separated layer IDs and inclusive ranges (e.g. '36,37-40')."""
    layers: Set[int] = set()
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if hi < lo:
                raise ValueError(f"Invalid layer range {tok!r}")
            layers.update(range(lo, hi + 1))
        else:
            layers.add(int(tok))
    return layers


# =============================================================================
# 1. Fused GDN Output RMSNorm + Sigmoid/SiLU Gate (Triton fwd + bwd)
# =============================================================================


@triton.jit
def _gdn_row_offset(
    row,
    seq_len,
    HEADS: tl.constexpr,
    stride_b,
    stride_s,
    stride_h,
    FLAT_TOKENS: tl.constexpr,
):
    token = row // HEADS
    if FLAT_TOKENS:
        offset = token * stride_s
    else:
        offset = (token // seq_len) * stride_b + (token % seq_len) * stride_s
    return offset + (row % HEADS) * stride_h


@triton.jit
def _gdn_gated_norm_fwd_kernel(
    x_ptr,
    gate_ptr,
    weight_ptr,
    out_ptr,
    rstd_ptr,
    rows,
    seq_len,
    x_stride_b,
    x_stride_s,
    x_stride_h,
    x_stride_d,
    g_stride_b,
    g_stride_s,
    g_stride_h,
    g_stride_d,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    X_CONTIG: tl.constexpr,
    G_CONTIG: tl.constexpr,
    X_FLAT_TOKENS: tl.constexpr,
    G_FLAT_TOKENS: tl.constexpr,
    X_STRIDE_D_IS_1: tl.constexpr,
    G_STRIDE_D_IS_1: tl.constexpr,
    EPS: tl.constexpr,
    ZERO_CENTERED: tl.constexpr,
    USE_SIGMOID: tl.constexpr,
    BT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    row_mask = row < rows
    mask = row_mask[:, None]
    d = tl.arange(0, D)
    off = row[:, None] * D + d[None, :]

    if X_CONTIG:
        xoff = off
    else:
        xrow = _gdn_row_offset(row, seq_len, HEADS, x_stride_b, x_stride_s, x_stride_h, X_FLAT_TOKENS)
        if X_STRIDE_D_IS_1:
            xoff = xrow[:, None] + d[None, :]
        else:
            xoff = xrow[:, None] + d.to(tl.int64)[None, :] * x_stride_d

    xv = tl.load(x_ptr + xoff, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(weight_ptr + d).to(tl.float32)
    if ZERO_CENTERED:
        w = w + 1.0
    inv = tl.rsqrt(tl.sum(xv * xv, axis=1) / D + EPS)
    # Match TE RMSNorm's activation-dtype boundary before FP32 gating.
    norm = (xv * inv[:, None] * w[None, :]).to(x_ptr.dtype.element_ty).to(tl.float32)

    if G_CONTIG:
        goff = off
    else:
        grow = _gdn_row_offset(row, seq_len, HEADS, g_stride_b, g_stride_s, g_stride_h, G_FLAT_TOKENS)
        if G_STRIDE_D_IS_1:
            goff = grow[:, None] + d[None, :]
        else:
            goff = grow[:, None] + d.to(tl.int64)[None, :] * g_stride_d

    gv = tl.load(gate_ptr + goff, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(gv)
    if USE_SIGMOID:
        act = sig
    else:
        act = gv * sig

    result = (norm * act).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + off, result, mask=mask)
    tl.store(rstd_ptr + row, inv, mask=row_mask)


@triton.jit
def _gdn_gated_norm_bwd_kernel(
    x_ptr,
    gate_ptr,
    weight_ptr,
    rstd_ptr,
    dy_ptr,
    dx_ptr,
    dgate_ptr,
    dw_partial_ptr,
    rows,
    seq_len,
    x_stride_b,
    x_stride_s,
    x_stride_h,
    x_stride_d,
    g_stride_b,
    g_stride_s,
    g_stride_h,
    g_stride_d,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    X_CONTIG: tl.constexpr,
    G_CONTIG: tl.constexpr,
    X_FLAT_TOKENS: tl.constexpr,
    G_FLAT_TOKENS: tl.constexpr,
    X_STRIDE_D_IS_1: tl.constexpr,
    G_STRIDE_D_IS_1: tl.constexpr,
    ZERO_CENTERED: tl.constexpr,
    USE_SIGMOID: tl.constexpr,
    BT: tl.constexpr,
):
    tile = tl.program_id(0).to(tl.int64)
    row = tile * BT + tl.arange(0, BT)
    row_mask = row < rows
    mask = row_mask[:, None]
    d = tl.arange(0, D)
    off = row[:, None] * D + d[None, :]

    if X_CONTIG:
        xoff = off
    else:
        xrow = _gdn_row_offset(row, seq_len, HEADS, x_stride_b, x_stride_s, x_stride_h, X_FLAT_TOKENS)
        if X_STRIDE_D_IS_1:
            xoff = xrow[:, None] + d[None, :]
        else:
            xoff = xrow[:, None] + d.to(tl.int64)[None, :] * x_stride_d

    xv = tl.load(x_ptr + xoff, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(weight_ptr + d).to(tl.float32)
    if ZERO_CENTERED:
        w = w + 1.0
    inv = tl.load(rstd_ptr + row, mask=row_mask, other=0.0)
    xn = xv * inv[:, None]
    norm = (xn * w[None, :]).to(x_ptr.dtype.element_ty).to(tl.float32)
    grad = tl.load(dy_ptr + off, mask=mask, other=0.0).to(tl.float32)

    if G_CONTIG:
        goff = off
    else:
        grow = _gdn_row_offset(row, seq_len, HEADS, g_stride_b, g_stride_s, g_stride_h, G_FLAT_TOKENS)
        if G_STRIDE_D_IS_1:
            goff = grow[:, None] + d[None, :]
        else:
            goff = grow[:, None] + d.to(tl.int64)[None, :] * g_stride_d

    gv = tl.load(gate_ptr + goff, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(gv)
    if USE_SIGMOID:
        act = sig
        d_act = sig * (1.0 - sig)
    else:
        act = gv * sig
        d_act = sig * (1.0 + gv * (1.0 - sig))

    grad_norm = (grad * act).to(x_ptr.dtype.element_ty).to(tl.float32)
    grad_gate = (grad * norm) * d_act
    weighted_grad = grad_norm * w[None, :]
    dot = tl.sum(weighted_grad * xn, axis=1) / D
    grad_x = (weighted_grad - xn * dot[:, None]) * inv[:, None]

    tl.store(dx_ptr + off, grad_x.to(dx_ptr.dtype.element_ty), mask=mask)
    tl.store(dgate_ptr + off, grad_gate.to(dgate_ptr.dtype.element_ty), mask=mask)
    dw = tl.sum(tl.where(mask, grad_norm * xn, 0.0), axis=0)
    tl.store(dw_partial_ptr + tile * D + d, dw)


def _normalize_4d_layout(t: Tensor) -> Tuple[int, int, int, int, Tuple[int, int, int, int]]:
    if t.ndim == 2:
        r, d = t.shape
        return 1, r, 1, d, (0, t.stride(0), 0, t.stride(1))
    if t.ndim == 3:
        b, s, d = t.shape
        return b, s, 1, d, (t.stride(0), t.stride(1), 0, t.stride(2))
    if t.ndim == 4:
        b, s, h, d = t.shape
        return b, s, h, d, t.stride()
    raise ValueError(f"Expected 2D, 3D, or 4D tensor, got {t.ndim}D")


def _gdn_norm_fwd_impl(
    x: Tensor,
    gate: Tensor,
    weight: Tensor,
    eps: float,
    zero_centered: bool,
    use_sigmoid: bool,
) -> Tuple[Tensor, Tensor]:
    batch, seq_len, heads, d, x_strides = _normalize_4d_layout(x)
    _, _, _, _, g_strides = _normalize_4d_layout(gate)
    rows = batch * seq_len * heads
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    rstd = torch.empty((rows,), device=x.device, dtype=torch.float32)
    bt = 4 if d <= 256 else 1
    warps = 2 if d <= 128 else 4
    with torch.cuda.device(x.device):
        _gdn_gated_norm_fwd_kernel[(triton.cdiv(rows, bt),)](
            x,
            gate,
            weight,
            out,
            rstd,
            rows,
            seq_len,
            x_strides[0],
            x_strides[1],
            x_strides[2],
            x_strides[3],
            g_strides[0],
            g_strides[1],
            g_strides[2],
            g_strides[3],
            HEADS=heads,
            D=d,
            X_CONTIG=x.is_contiguous(),
            G_CONTIG=gate.is_contiguous(),
            X_FLAT_TOKENS=(batch == 1 or x_strides[0] == seq_len * x_strides[1]),
            G_FLAT_TOKENS=(batch == 1 or g_strides[0] == seq_len * g_strides[1]),
            X_STRIDE_D_IS_1=(x_strides[3] == 1),
            G_STRIDE_D_IS_1=(g_strides[3] == 1),
            EPS=eps,
            ZERO_CENTERED=zero_centered,
            USE_SIGMOID=use_sigmoid,
            BT=bt,
            num_warps=warps,
            enable_fp_fusion=True,
        )
    return out, rstd


def _gdn_norm_bwd_impl(
    x: Tensor,
    gate: Tensor,
    weight: Tensor,
    rstd: Tensor,
    dy: Tensor,
    zero_centered: bool,
    use_sigmoid: bool,
) -> Tuple[Tensor, Tensor, Tensor]:
    dy = dy.contiguous()
    batch, seq_len, heads, d, x_strides = _normalize_4d_layout(x)
    _, _, _, _, g_strides = _normalize_4d_layout(gate)
    rows = batch * seq_len * heads
    dx = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    dgate = torch.empty(gate.shape, device=gate.device, dtype=gate.dtype)
    bt = 16 if d <= 128 else (8 if d <= 256 else 2)
    warps = 2 if d <= 128 else 4
    num_tiles = triton.cdiv(rows, bt)
    dw_partial = torch.empty((num_tiles, d), device=x.device, dtype=torch.float32)
    with torch.cuda.device(x.device):
        _gdn_gated_norm_bwd_kernel[(num_tiles,)](
            x,
            gate,
            weight,
            rstd,
            dy,
            dx,
            dgate,
            dw_partial,
            rows,
            seq_len,
            x_strides[0],
            x_strides[1],
            x_strides[2],
            x_strides[3],
            g_strides[0],
            g_strides[1],
            g_strides[2],
            g_strides[3],
            HEADS=heads,
            D=d,
            X_CONTIG=x.is_contiguous(),
            G_CONTIG=gate.is_contiguous(),
            X_FLAT_TOKENS=(batch == 1 or x_strides[0] == seq_len * x_strides[1]),
            G_FLAT_TOKENS=(batch == 1 or g_strides[0] == seq_len * g_strides[1]),
            X_STRIDE_D_IS_1=(x_strides[3] == 1),
            G_STRIDE_D_IS_1=(g_strides[3] == 1),
            ZERO_CENTERED=zero_centered,
            USE_SIGMOID=use_sigmoid,
            BT=bt,
            num_warps=warps,
            enable_fp_fusion=True,
        )
    return dx, dgate, dw_partial.sum(0).to(weight.dtype)


class _FusedGDNGatedNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, gate: Tensor, weight: Tensor, eps: float, zero_centered: bool, use_sigmoid: bool):
        out, rstd = _gdn_norm_fwd_impl(x, gate, weight, eps, zero_centered, use_sigmoid)
        ctx.save_for_backward(x, gate, weight, rstd)
        ctx.zero_centered = zero_centered
        ctx.use_sigmoid = use_sigmoid
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy: Tensor):
        x, gate, weight, rstd = ctx.saved_tensors
        dx, dgate, dw = _gdn_norm_bwd_impl(x, gate, weight, rstd, dy, ctx.zero_centered, ctx.use_sigmoid)
        return dx, dgate, dw, None, None, None


@torch.compiler.disable
def fused_gdn_gated_norm(
    x: Tensor,
    gate: Tensor,
    weight: Tensor,
    eps: float,
    zero_centered: bool = False,
    activation: str = "sigmoid",
) -> Tensor:
    """Fused RMSNorm + sigmoid/silu output gate supporting arbitrary 2D/3D/4D strided inputs."""
    if activation == "sigmoid":
        use_sigmoid = True
    elif activation in ("silu", "swish"):
        use_sigmoid = False
    else:
        raise ValueError(f"Unsupported GDN gate activation: {activation!r}")
    return _FusedGDNGatedNorm.apply(x, gate, weight, float(eps), bool(zero_centered), use_sigmoid)


def _can_use_fused_gdn_norm(module, x: Tensor, gate: Tensor) -> Optional[str]:
    if getattr(module.config, "deterministic_mode", False):
        return None
    out_norm = getattr(module, "out_norm", None)
    if (
        out_norm is None
        or "RMSNorm" not in type(out_norm).__name__
        or getattr(out_norm, "bias", None) is not None
        or not hasattr(out_norm, "weight")
        or not hasattr(out_norm, "eps")
    ):
        return None
    act = getattr(module.config, "linear_attention_output_gate_activation", None)
    if act is None:
        act = getattr(module, "activation", None)
    if act not in ("sigmoid", "silu", "swish"):
        return None
    if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16) or x.numel() == 0:
        return None
    if x.ndim not in (2, 3, 4) or gate.shape != x.shape:
        return None
    if not gate.is_cuda or gate.device != x.device or gate.dtype not in (x.dtype, torch.float32):
        return None
    d = x.shape[-1]
    if d <= 0 or (d & (d - 1)) != 0 or d > 1024:
        return None
    weight = out_norm.weight
    if (
        weight.device != x.device
        or weight.shape != (d,)
        or not weight.is_contiguous()
        or weight.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return None
    return "sigmoid" if act == "sigmoid" else "silu"


def _make_fused_gdn_norm_wrapper(orig_apply):
    def _apply_gated_norm(self, x: Tensor, gate: Tensor) -> Tensor:
        if not _gdn_norm_enabled:
            return orig_apply(self, x, gate)
        activation = _can_use_fused_gdn_norm(self, x, gate)
        if activation is None:
            return orig_apply(self, x, gate)
        out = fused_gdn_gated_norm(
            x,
            gate,
            self.out_norm.weight,
            self.out_norm.eps,
            zero_centered=bool(getattr(self.out_norm, "zero_centered_gamma", False)),
            activation=activation,
        )
        return out.reshape(-1, x.shape[-1])

    return _apply_gated_norm


def apply_gdn_fused_norm(enabled: bool = True) -> bool:
    """Patch Megatron-Core GatedDeltaNet._apply_gated_norm to use fused Triton RMSNorm+gate (idempotent)."""
    global _base_gdn_norm_patched, _gdn_norm_enabled
    _gdn_norm_enabled = bool(enabled)
    if _base_gdn_norm_patched or not _gdn_norm_enabled:
        return _gdn_norm_enabled
    from megatron.core.ssm.gated_delta_net import GatedDeltaNet

    orig_apply = getattr(GatedDeltaNet, "_apply_gated_norm", None)
    if orig_apply is None:
        return False
    # fixed upstream
    GatedDeltaNet._apply_gated_norm = _make_fused_gdn_norm_wrapper(orig_apply)
    _base_gdn_norm_patched = True
    logger.info("[gdn-fused-ops] patched GatedDeltaNet._apply_gated_norm (Triton sigmoid/silu RMSNorm)")
    return True


def apply_qwen4_fused_gdn_norm(enabled: bool = True) -> bool:
    """Patch Qwen4ExpGatedDeltaNet._apply_gated_norm to use fused Triton RMSNorm+gate (idempotent, updatable)."""
    global _gdn_norm_patched, _gdn_norm_enabled
    _gdn_norm_enabled = bool(enabled)
    if _gdn_norm_patched or not _gdn_norm_enabled:
        return _gdn_norm_enabled
    from megatron.bridge.models.qwen.qwen4_exp.modeling.model import Qwen4ExpGatedDeltaNet

    # fixed upstream
    Qwen4ExpGatedDeltaNet._apply_gated_norm = _make_fused_gdn_norm_wrapper(Qwen4ExpGatedDeltaNet._apply_gated_norm)
    _gdn_norm_patched = True
    logger.info("[qwen4-fused-ops] patched Qwen4ExpGatedDeltaNet._apply_gated_norm (Triton sigmoid/silu RMSNorm)")
    return True


# =============================================================================
# 2. Fused Gated Residual mix_residual_streams & _inject (Triton fwd + bwd)
# =============================================================================


@triton.jit
def _gr_mix_fwd_kernel(
    up_ptr,
    xn_ptr,
    out_ptr,
    C: tl.constexpr,
    N: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    base_nc = row * (N * C)
    dtype = out_ptr.dtype.element_ty
    acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    for s in tl.static_range(N):
        ptr_off = base_nc + s * C + offs_c
        u = tl.load(up_ptr + ptr_off, mask=mask_c, other=0.0).to(tl.float32)
        x = tl.load(xn_ptr + ptr_off, mask=mask_c, other=0.0).to(tl.float32)
        g = tl.sigmoid(u).to(dtype).to(tl.float32)
        p = (g * x).to(dtype).to(tl.float32)
        acc += p
    out = (acc * (1.0 / N)).to(dtype)
    tl.store(out_ptr + row * C + offs_c, out, mask=mask_c)


@triton.jit
def _gr_mix_bwd_kernel(
    up_ptr,
    xn_ptr,
    dout_ptr,
    dup_ptr,
    dxn_ptr,
    C: tl.constexpr,
    N: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    dtype = up_ptr.dtype.element_ty
    dout = tl.load(dout_ptr + row * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    d_prod = (dout * (1.0 / N)).to(dtype).to(tl.float32)
    base_nc = row * (N * C)
    for s in tl.static_range(N):
        ptr_off = base_nc + s * C + offs_c
        u = tl.load(up_ptr + ptr_off, mask=mask_c, other=0.0).to(tl.float32)
        x = tl.load(xn_ptr + ptr_off, mask=mask_c, other=0.0).to(tl.float32)
        g = tl.sigmoid(u).to(dtype).to(tl.float32)
        dxn = (d_prod * g).to(dtype)
        dg = (d_prod * x).to(dtype).to(tl.float32)
        dup = (dg * g * (1.0 - g)).to(dtype)
        tl.store(dxn_ptr + ptr_off, dxn, mask=mask_c)
        tl.store(dup_ptr + ptr_off, dup, mask=mask_c)


@triton.jit
def _gr_inject_fwd_kernel(
    res_ptr,
    inject_ptr,
    x_ptr,
    x2_ptr,
    y_ptr,
    C: tl.constexpr,
    N: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_X2: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    dtype = y_ptr.dtype.element_ty
    xv = tl.load(x_ptr + row * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    if HAS_X2:
        x2v = tl.load(x2_ptr + row * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        xv = (xv + x2v).to(dtype).to(tl.float32)
    base_nc = row * (N * C)
    base_inj = row * N
    for s in tl.static_range(N):
        inj = tl.load(inject_ptr + base_inj + s).to(tl.float32)
        ptr_off = base_nc + s * C + offs_c
        res = tl.load(res_ptr + ptr_off, mask=mask_c, other=0.0).to(tl.float32)
        upd = (inj * xv).to(dtype).to(tl.float32)
        y = (res + upd).to(dtype)
        tl.store(y_ptr + ptr_off, y, mask=mask_c)


@triton.jit
def _gr_inject_and_norm_fwd_1cta_kernel(
    res_ptr,
    inj_ptr,
    x_ptr,
    x2_ptr,
    w_norm_ptr,
    y_ptr,
    xn_ptr,
    rstd_ptr,
    eps,
    GROUPS: tl.constexpr,
    CHANNELS: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_X2: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    offs_c = tl.arange(0, BLOCK)
    mask = offs_c < CHANNELS
    width: tl.constexpr = GROUPS * CHANNELS
    dtype = y_ptr.dtype.element_ty

    xv = tl.load(x_ptr + row * CHANNELS + offs_c, mask=mask, other=0.0).to(tl.float32)
    if HAS_X2:
        x2v = tl.load(x2_ptr + row * CHANNELS + offs_c, mask=mask, other=0.0).to(tl.float32)
        xv = (xv + x2v).to(dtype).to(tl.float32)

    base_nc = row * width
    base_inj = row * GROUPS
    for s in tl.static_range(GROUPS):
        cols = s * CHANNELS + offs_c
        offsets = base_nc + cols
        inj = tl.load(inj_ptr + base_inj + s).to(tl.float32)
        res = tl.load(res_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        upd = (inj * xv).to(dtype).to(tl.float32)
        y_bf = (res + upd).to(dtype)
        tl.store(y_ptr + offsets, y_bf, mask=mask)

        yv = y_bf.to(tl.float32)
        gain = tl.load(w_norm_ptr + cols, mask=mask, other=0.0).to(tl.float32) + 1.0
        rstd = tl.rsqrt(tl.sum(yv * yv, axis=0) * (1.0 / CHANNELS) + eps)
        tl.store(rstd_ptr + base_inj + s, rstd)
        xn = (yv * rstd * gain).to(xn_ptr.dtype.element_ty)
        tl.store(xn_ptr + offsets, xn, mask=mask)


@triton.jit
def _gr_norm_1pass_fwd_kernel(
    x_ptr,
    w_ptr,
    xn_ptr,
    rstd_ptr,
    eps,
    GROUPS: tl.constexpr,
    CHANNELS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1).to(tl.int64)
    channels = tl.arange(0, BLOCK)
    mask = channels < CHANNELS
    width: tl.constexpr = GROUPS * CHANNELS
    columns = group * CHANNELS + channels
    offsets = row * width + columns
    xv = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    gain = tl.load(w_ptr + columns, mask=mask, other=0.0).to(tl.float32) + 1.0
    rstd = tl.rsqrt(tl.sum(xv * xv, axis=0) * (1.0 / CHANNELS) + eps)
    tl.store(rstd_ptr + row * GROUPS + group, rstd)
    xn = (xv * rstd * gain).to(xn_ptr.dtype.element_ty)
    tl.store(xn_ptr + offsets, xn, mask=mask)


@triton.jit
def _gr_fwd_act_proj_kernel(
    proj_ptr,
    down_scaled_ptr,
    down_ptr,
    inj_sig_ptr,
    inject_ptr,
    PROJ_STRIDE: tl.constexpr,
    R: tl.constexpr,
    N: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_INJ: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    dtype = down_ptr.dtype.element_ty
    inv_n = 1.0 / N
    offs_r = tl.arange(0, BLOCK_R)
    mask_r = offs_r < R
    raw_r = tl.load(proj_ptr + row * PROJ_STRIDE + offs_r, mask=mask_r, other=0.0).to(tl.float32)
    scaled_r = (raw_r * inv_n).to(dtype)
    tl.store(down_scaled_ptr + row * R + offs_r, scaled_r, mask=mask_r)
    s_f = scaled_r.to(tl.float32)
    down_r = (s_f * tl.sigmoid(s_f)).to(dtype)
    tl.store(down_ptr + row * R + offs_r, down_r, mask=mask_r)
    if HAS_INJ:
        offs_n = tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        raw_n = tl.load(proj_ptr + row * PROJ_STRIDE + R + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        scaled_n = (raw_n * inv_n).to(dtype).to(tl.float32)
        sig_n = tl.sigmoid(scaled_n).to(dtype)
        inj_n = (2.0 * sig_n.to(tl.float32)).to(dtype)
        tl.store(inj_sig_ptr + row * N + offs_n, sig_n, mask=mask_n)
        tl.store(inject_ptr + row * N + offs_n, inj_n, mask=mask_n)


@triton.jit
def _gr_mix_bwd_dup_only_kernel(
    up_ptr,
    xn_ptr,
    dout_ptr,
    dup_ptr,
    C: tl.constexpr,
    N: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    dtype = up_ptr.dtype.element_ty
    dout = tl.load(dout_ptr + row * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    d_prod = (dout * (1.0 / N)).to(dtype).to(tl.float32)
    base_nc = row * (N * C)
    for s in tl.static_range(N):
        ptr_off = base_nc + s * C + offs_c
        u = tl.load(up_ptr + ptr_off, mask=mask_c, other=0.0).to(tl.float32)
        x = tl.load(xn_ptr + ptr_off, mask=mask_c, other=0.0).to(tl.float32)
        g = tl.sigmoid(u).to(dtype).to(tl.float32)
        dg = (d_prod * x).to(dtype).to(tl.float32)
        dup = (dg * g * (1.0 - g)).to(dtype)
        tl.store(dup_ptr + ptr_off, dup, mask=mask_c)


@triton.jit
def _gr_bwd_prep_dproj_kernel(
    d_down_ptr,
    down_scaled_ptr,
    d_inj_ptr,
    inj_sig_ptr,
    d_proj_ptr,
    d_inj_raw_ptr,
    PROJ_STRIDE: tl.constexpr,
    R: tl.constexpr,
    N: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_INJ: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    dtype = d_proj_ptr.dtype.element_ty
    inv_n = 1.0 / N
    offs_r = tl.arange(0, BLOCK_R)
    mask_r = offs_r < R
    dd = tl.load(d_down_ptr + row * R + offs_r, mask=mask_r, other=0.0).to(tl.float32)
    ds = tl.load(down_scaled_ptr + row * R + offs_r, mask=mask_r, other=0.0).to(tl.float32)
    sig = tl.sigmoid(ds)
    d_scaled = (dd * (sig * (1.0 + ds * (1.0 - sig)))).to(dtype).to(tl.float32)
    d_down_raw = (d_scaled * inv_n).to(dtype)
    tl.store(d_proj_ptr + row * PROJ_STRIDE + offs_r, d_down_raw, mask=mask_r)
    if HAS_INJ:
        offs_n = tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        di = tl.load(d_inj_ptr + row * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        isig = tl.load(inj_sig_ptr + row * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        d_inj_raw = ((2.0 * inv_n) * di * isig * (1.0 - isig)).to(dtype)
        tl.store(d_proj_ptr + row * PROJ_STRIDE + R + offs_n, d_inj_raw, mask=mask_n)
        tl.store(d_inj_raw_ptr + row * N + offs_n, d_inj_raw, mask=mask_n)
        if PROJ_STRIDE > R + N:
            pad_len: tl.constexpr = PROJ_STRIDE - R - N
            offs_p = tl.arange(0, 32)
            mask_p = offs_p < pad_len
            tl.store(
                d_proj_ptr + row * PROJ_STRIDE + R + N + offs_p,
                tl.zeros([32], dtype=dtype),
                mask=mask_p,
            )


@triton.jit
def _gr_mega_norm_bwd_kernel(
    x_ptr,
    w_norm_ptr,
    rstd_ptr,
    dxn_down_ptr,
    up_ptr,
    dout_ptr,
    d_inj_raw_ptr,
    w_inj_ptr,
    d_res_ptr,
    dx_ptr,
    dw_norm_part_ptr,
    rows_count,
    GROUPS: tl.constexpr,
    CHANNELS: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_INJ: tl.constexpr,
    HAS_DRES: tl.constexpr,
):
    partition = tl.program_id(0)
    partitions = tl.num_programs(0)
    group = tl.program_id(1)
    channels = tl.arange(0, BLOCK)
    mask = channels < CHANNELS
    width: tl.constexpr = GROUPS * CHANNELS
    columns = group * CHANNELS + channels
    dtype = dx_ptr.dtype.element_ty

    gain = tl.load(w_norm_ptr + columns, mask=mask, other=0.0).to(tl.float32) + 1.0
    dw_norm_acc = tl.zeros([BLOCK], dtype=tl.float32)

    rows_per_split = tl.cdiv(rows_count, partitions)
    row_begin = partition * rows_per_split
    row_end = tl.minimum(row_begin + rows_per_split, rows_count)
    for row in range(row_begin, row_end):
        row64 = row.to(tl.int64)
        offsets = row64 * width + columns
        values = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row64 * GROUPS + group)
        normalized = values * rstd
        dxn = tl.load(dxn_down_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        dout_v = tl.load(dout_ptr + row64 * CHANNELS + channels, mask=mask, other=0.0).to(tl.float32)
        d_prod = (dout_v * (1.0 / GROUPS)).to(dtype).to(tl.float32)
        g_sig = tl.sigmoid(u).to(dtype).to(tl.float32)
        dxn = dxn + (d_prod * g_sig).to(dtype).to(tl.float32)
        if HAS_INJ:
            ib = row64 * GROUPS
            dxn_inj = tl.zeros([BLOCK], dtype=tl.float32)
            for j in tl.static_range(GROUPS):
                dj = tl.load(d_inj_raw_ptr + ib + j).to(tl.float32)
                wj = tl.load(w_inj_ptr + j * width + columns, mask=mask, other=0.0).to(tl.float32)
                dxn_inj += dj * wj
            dxn = dxn + dxn_inj.to(dtype).to(tl.float32)
        scaled = dxn * gain
        projection = tl.sum(scaled * normalized, axis=0) * (1.0 / CHANNELS)
        dx_val = (rstd * (scaled - normalized * projection)).to(dtype)
        if HAS_DRES:
            dres = tl.load(d_res_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            dx_val = (dx_val.to(tl.float32) + dres).to(dtype)
        tl.store(dx_ptr + offsets, dx_val, mask=mask)
        dw_norm_acc += dxn * normalized
    tl.store(dw_norm_part_ptr + partition.to(tl.int64) * width + columns, dw_norm_acc, mask=mask)


@triton.jit
def _gr_dw_norm_reduce_kernel(
    partial_ptr,
    dw_ptr,
    partitions,
    width,
    BLOCK: tl.constexpr,
):
    columns = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = columns < width
    total = tl.zeros([BLOCK], dtype=tl.float32)
    for p in range(partitions):
        total += tl.load(partial_ptr + p.to(tl.int64) * width + columns, mask=mask, other=0.0)
    tl.store(dw_ptr + columns, total.to(dw_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _gr_inject_bwd_single_kernel(
    dy_ptr,
    inject_ptr,
    x_ptr,
    x2_ptr,
    dx_ptr,
    dinject_ptr,
    C: tl.constexpr,
    N: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_X2: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    xv = tl.load(x_ptr + row * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    if HAS_X2:
        x2v = tl.load(x2_ptr + row * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        xv = (xv + x2v).to(dy_ptr.dtype.element_ty).to(tl.float32)
    base_nc = row * (N * C)
    base_inj = row * N
    dx_c = tl.zeros([BLOCK_C], dtype=tl.float32)
    for s in tl.static_range(N):
        inj_s = tl.load(inject_ptr + base_inj + s).to(tl.float32)
        dy_s = tl.load(dy_ptr + base_nc + s * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        dx_c += dy_s * inj_s
        dinj_s = tl.sum(dy_s * xv, axis=0)
        tl.store(dinject_ptr + base_inj + s, dinj_s.to(dinject_ptr.dtype.element_ty))
    tl.store(dx_ptr + row * C + offs_c, dx_c.to(dx_ptr.dtype.element_ty), mask=mask_c)


@triton.jit
def _gr_inject_bwd_kernel(
    dy_ptr,
    inject_ptr,
    x_ptr,
    x2_ptr,
    dx_ptr,
    dinject_ptr,
    C: tl.constexpr,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_X2: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    offs_s = tl.arange(0, N_PAD)
    mask_s = offs_s < N
    inj = tl.load(inject_ptr + row * N + offs_s, mask=mask_s, other=0.0).to(tl.float32)
    acc_dinj = tl.zeros([N_PAD, BLOCK_C], dtype=tl.float32)
    base_nc = row * (N * C)
    base_c = row * C
    for c_start in range(0, C, BLOCK_C):
        offs_c = c_start + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        xv = tl.load(x_ptr + base_c + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        if HAS_X2:
            x2v = tl.load(x2_ptr + base_c + offs_c, mask=mask_c, other=0.0).to(tl.float32)
            xv = (xv + x2v).to(dy_ptr.dtype.element_ty).to(tl.float32)
        mask_sc = mask_s[:, None] & mask_c[None, :]
        dy_sc = tl.load(
            dy_ptr + base_nc + offs_s[:, None] * C + offs_c[None, :],
            mask=mask_sc,
            other=0.0,
        ).to(tl.float32)
        dx_c = tl.sum(dy_sc * inj[:, None], axis=0)
        tl.store(dx_ptr + base_c + offs_c, dx_c.to(dx_ptr.dtype.element_ty), mask=mask_c)
        acc_dinj += dy_sc * xv[None, :]
    dinj = tl.sum(acc_dinj, axis=1)
    tl.store(dinject_ptr + row * N + offs_s, dinj.to(dinject_ptr.dtype.element_ty), mask=mask_s)


class _FusedGRMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, up: Tensor, normalized: Tensor, streams: int) -> Tensor:
        up_c = up.contiguous()
        xn_c = normalized.contiguous()
        c = up_c.shape[-1] // streams
        rows = up_c.numel() // up_c.shape[-1]
        out = torch.empty((*up_c.shape[:-1], c), device=up_c.device, dtype=up_c.dtype)
        block_c = max(16, min(2048, triton.next_power_of_2(c)))
        warps = 8 if block_c >= 1024 else 4
        with torch.cuda.device(up_c.device):
            _gr_mix_fwd_kernel[(rows, triton.cdiv(c, block_c))](
                up_c,
                xn_c,
                out,
                C=c,
                N=streams,
                BLOCK_C=block_c,
                num_warps=warps,
            )
        ctx.save_for_backward(up_c, xn_c)
        ctx.streams = streams
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dout: Tensor):
        up_c, xn_c = ctx.saved_tensors
        streams = ctx.streams
        dout_c = dout.contiguous()
        c = up_c.shape[-1] // streams
        rows = up_c.numel() // up_c.shape[-1]
        d_up = torch.empty_like(up_c)
        d_xn = torch.empty_like(xn_c)
        block_c = max(16, min(512, triton.next_power_of_2(c)))
        with torch.cuda.device(up_c.device):
            _gr_mix_bwd_kernel[(rows, triton.cdiv(c, block_c))](
                up_c,
                xn_c,
                dout_c,
                d_up,
                d_xn,
                C=c,
                N=streams,
                BLOCK_C=block_c,
                num_warps=4,
            )
        return d_up, d_xn, None


def _clear_gr_norm_stash() -> None:
    _GR_TLS.norm_stash = None


def _set_gr_norm_stash(
    y: Tensor,
    w_norm: Tensor,
    eps: float,
    streams: int,
    xn_2d: Tensor,
    rstd: Tensor,
) -> None:
    _GR_TLS.norm_stash = (
        weakref.ref(y),
        y._version,
        weakref.ref(w_norm),
        w_norm._version,
        float(eps),
        int(streams),
        xn_2d.detach(),
        rstd.detach(),
    )


def _pop_gr_norm_stash(
    x: Tensor,
    w_norm: Tensor,
    streams: int,
    eps: float,
    rows: int,
    width: int,
) -> Optional[Tuple[Tensor, Tensor]]:
    entry = getattr(_GR_TLS, "norm_stash", None)
    _GR_TLS.norm_stash = None
    if entry is None:
        return None
    y_ref, y_ver, w_ref, w_ver, st_eps, st_streams, xn_2d, rstd = entry
    y_obj = y_ref()
    w_obj = w_ref()
    if (
        y_obj is not x
        or x._version != y_ver
        or w_obj is not w_norm
        or w_norm._version != w_ver
        or st_streams != streams
        or st_eps != float(eps)
        or xn_2d.shape != (rows, width)
        or rstd.shape != (rows, streams)
        or xn_2d.dtype != x.dtype
        or xn_2d.device != x.device
        or rstd.device != x.device
    ):
        return None
    return xn_2d, rstd


def _pop_gr_deferred_shared(x: Tensor) -> Optional[Tensor]:
    entry = getattr(_GR_TLS, "deferred_shared", None)
    _GR_TLS.deferred_shared = None
    if entry is None:
        return None
    out_ref, out_ver, shared_out = entry
    if out_ref() is x and x._version == out_ver:
        return shared_out
    raise RuntimeError(
        "Deferred MoE shared_expert_output did not match GatedResidual BDA input tensor; "
        "refusing to silently drop shared expert branch."
    )


def try_defer_gr_shared(out: Tensor, shared_out: Optional[Tensor]) -> bool:
    """Stash shared_expert_output for fusion inside _FusedGRInject when GR deferral is armed."""
    if (
        _gr_enabled
        and getattr(_GR_TLS, "defer_moe_shared_for_id", None) is not None
        and shared_out is not None
        and _can_use_gr_x2(out, shared_out)
    ):
        _GR_TLS.defer_moe_shared_for_id = None
        _GR_TLS.deferred_shared = (weakref.ref(out), out._version, shared_out)
        return True
    return False


def _can_use_gr_x2(x: Tensor, x2: Tensor) -> bool:
    return (
        x2.is_cuda
        and x2.device == x.device
        and x2.dtype == x.dtype
        and x2.dtype in (torch.bfloat16, torch.float16)
        and x2.shape == x.shape
        and x2.is_contiguous()
        and x.is_contiguous()
    )


def _get_fused_next_hc_norm(
    next_hc: object,
    n: int,
    c: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Optional[Tuple[Tensor, float]]:
    if next_hc is None or c > 2048:
        return None
    cfg = getattr(next_hc, "config", None)
    if cfg is not None and getattr(cfg, "deterministic_mode", False):
        return None
    if getattr(next_hc, "n", 0) != n or getattr(next_hc, "hidden_size", 0) != c:
        return None
    hc_norm = getattr(next_hc, "hc_norm", None)
    if hc_norm is None:
        return None
    w_norm = getattr(hc_norm, "weight", None)
    if (
        w_norm is None
        or not w_norm.is_cuda
        or w_norm.device != device
        or w_norm.dtype not in (dtype, torch.float32)
        or w_norm.shape != (n * c,)
        or not w_norm.is_contiguous()
    ):
        return None
    norm_eps = getattr(next_hc, "norm_eps", None)
    if norm_eps is None:
        return None
    return w_norm, float(norm_eps)


def _is_recomputing_checkpoint() -> bool:
    if _mcore_is_activation_recomputing is not None:
        return bool(_mcore_is_activation_recomputing())
    if not torch.is_grad_enabled() or _tp_random_is_checkpointing is None:
        return False
    return bool(_tp_random_is_checkpointing())


def _resolve_next_gr_hc(hc_mod: object) -> Optional[object]:
    ref = getattr(hc_mod, "_gr_next_hc", None)
    if ref is not None:
        return ref()
    cross_ref = getattr(hc_mod, "_gr_next_cross_layer_hc", None)
    if cross_ref is not None:
        if _is_recomputing_checkpoint():
            return None
        return cross_ref()
    return None


def _wire_gr_stack_cross_layer_lookahead(stack: object, gr_cls: type) -> None:
    layers = getattr(stack, "layers", None)
    if not layers:
        return
    num_layers = len(layers)
    for i, layer in enumerate(layers):
        cur_mlp_hc = getattr(layer, "mlp_hyper_connection", None)
        if not isinstance(cur_mlp_hc, gr_cls):
            continue
        if i + 1 < num_layers:
            nxt_layer = layers[i + 1]
            if getattr(nxt_layer, "per_layer_embedding", None) is not None:
                continue
            nxt_attn_hc = getattr(nxt_layer, "self_attention_hyper_connection", None)
            if isinstance(nxt_attn_hc, gr_cls):
                cur_mlp_hc._gr_next_cross_layer_hc = weakref.ref(nxt_attn_hc)
        else:
            final_norm = getattr(stack, "final_norm", None)
            pp_size = getattr(getattr(stack, "config", None), "pipeline_model_parallel_size", 1)
            if getattr(stack, "post_process", False) and pp_size == 1 and isinstance(final_norm, gr_cls):
                cur_mlp_hc._gr_next_cross_layer_hc = weakref.ref(final_norm)


class _FusedGRInject(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: Tensor,
        inject: Tensor,
        x: Tensor,
        n: int,
        x2: Optional[Tensor] = None,
        next_hc: object = None,
    ) -> Tensor:
        res_c = residual.contiguous()
        inj_c = inject.contiguous()
        x_c = x.contiguous()
        has_x2 = x2 is not None
        x2_c = x2.contiguous() if has_x2 else x_c
        c = x_c.shape[-1]
        rows = x_c.numel() // c
        y = torch.empty_like(res_c)
        next_norm = _get_fused_next_hc_norm(next_hc, n, c, y.dtype, y.device)
        _clear_gr_norm_stash()
        with torch.cuda.device(res_c.device):
            if next_norm is not None:
                w_norm_next, eps_next = next_norm
                width = n * c
                xn_next = torch.empty((rows, width), device=y.device, dtype=y.dtype)
                rstd_next = torch.empty((rows, n), device=y.device, dtype=torch.float32)
                block_c = max(16, triton.next_power_of_2(c))
                warps = 8 if block_c >= 1024 else 4
                _gr_inject_and_norm_fwd_1cta_kernel[(rows,)](
                    res_c,
                    inj_c,
                    x_c,
                    x2_c,
                    w_norm_next,
                    y,
                    xn_next,
                    rstd_next,
                    eps_next,
                    GROUPS=n,
                    CHANNELS=c,
                    BLOCK=block_c,
                    HAS_X2=has_x2,
                    num_warps=warps,
                )
                _set_gr_norm_stash(y, w_norm_next, eps_next, n, xn_next, rstd_next)
            else:
                block_c = max(16, min(2048, triton.next_power_of_2(c)))
                warps = 8 if block_c >= 1024 else 4
                _gr_inject_fwd_kernel[(rows, triton.cdiv(c, block_c))](
                    res_c,
                    inj_c,
                    x_c,
                    x2_c,
                    y,
                    C=c,
                    N=n,
                    BLOCK_C=block_c,
                    HAS_X2=has_x2,
                    num_warps=warps,
                )
        ctx.save_for_backward(inj_c, x_c, x2_c if has_x2 else x_c.new_empty(0))
        ctx.n = n
        ctx.has_x2 = has_x2
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy: Tensor):
        inj_c, x_c, x2_saved = ctx.saved_tensors
        n = ctx.n
        has_x2 = ctx.has_x2
        d_res = dy if ctx.needs_input_grad[0] else None
        need_dinj = ctx.needs_input_grad[1]
        need_dx = ctx.needs_input_grad[2]
        need_dx2 = has_x2 and ctx.needs_input_grad[4]
        if not need_dinj and not need_dx and not need_dx2:
            return d_res, None, None, None, None, None
        dy_c = dy.contiguous()
        c = x_c.shape[-1]
        rows = x_c.numel() // c
        dx = torch.empty_like(x_c)
        dinject = torch.empty_like(inj_c)
        x2_ptr = x2_saved if has_x2 else x_c
        with torch.cuda.device(dy_c.device):
            if c <= 2048:
                block_c = max(16, triton.next_power_of_2(c))
                warps = 8 if block_c >= 1024 else 4
                _gr_inject_bwd_single_kernel[(rows,)](
                    dy_c,
                    inj_c,
                    x_c,
                    x2_ptr,
                    dx,
                    dinject,
                    C=c,
                    N=n,
                    BLOCK_C=block_c,
                    HAS_X2=has_x2,
                    num_warps=warps,
                )
            else:
                n_pad = max(2, triton.next_power_of_2(n))
                block_c = max(16, min(2048 // n_pad, 512, triton.next_power_of_2(c)))
                _gr_inject_bwd_kernel[(rows,)](
                    dy_c,
                    inj_c,
                    x_c,
                    x2_ptr,
                    dx,
                    dinject,
                    C=c,
                    N=n,
                    N_PAD=n_pad,
                    BLOCK_C=block_c,
                    HAS_X2=has_x2,
                    num_warps=4,
                )
        return (
            d_res,
            dinject if need_dinj else None,
            dx if need_dx else None,
            None,
            dx if need_dx2 else None,
            None,
        )


class _FusedGRFullMix(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        w_norm: Tensor,
        w_down: Tensor,
        w_up: Tensor,
        w_inj: Optional[Tensor],
        streams: int,
        eps: float,
        return_residual: bool,
    ):
        x_c = x.contiguous()
        w_norm_c = w_norm.contiguous()
        w_down_c = w_down.contiguous()
        w_up_c = w_up.contiguous()
        w_inj_c = w_inj.contiguous() if w_inj is not None else None

        lead_shape = x_c.shape[:-1]
        width = x_c.shape[-1]
        c = width // streams
        rows = x_c.numel() // width
        r = w_down_c.shape[0]
        has_inj = w_inj_c is not None

        x_2d = x_c.view(rows, width)
        block_c = max(16, triton.next_power_of_2(c))
        stashed = _pop_gr_norm_stash(x, w_norm, streams, eps, rows, width)

        with torch.cuda.device(x_c.device):
            if stashed is not None:
                xn_2d, rstd = stashed
            else:
                xn_2d = torch.empty_like(x_2d)
                rstd = torch.empty((rows, streams), device=x_c.device, dtype=torch.float32)
                norm_warps = 8 if block_c >= 1024 else 4
                _gr_norm_1pass_fwd_kernel[(rows, streams)](
                    x_2d,
                    w_norm_c,
                    xn_2d,
                    rstd,
                    eps,
                    GROUPS=streams,
                    CHANNELS=c,
                    BLOCK=block_c,
                    num_warps=norm_warps,
                )

            if has_inj:
                pad_k = ((r + streams + 31) // 32) * 32
                w_proj = torch.empty((pad_k, width), device=x_c.device, dtype=x_c.dtype)
                w_proj[:r].copy_(w_down_c)
                w_proj[r : r + streams].copy_(w_inj_c)
                if pad_k > r + streams:
                    w_proj[r + streams :].zero_()
                proj = F.linear(xn_2d, w_proj)
                del w_proj
                proj_stride = pad_k
                inj_sig = torch.empty((rows, streams), device=x_c.device, dtype=x_c.dtype)
                inject = torch.empty((rows, streams), device=x_c.device, dtype=x_c.dtype)
            else:
                proj = F.linear(xn_2d, w_down_c)
                proj_stride = r
                inj_sig = x_2d.new_empty(0)
                inject = x_2d.new_empty(0)

            down_scaled = torch.empty((rows, r), device=x_c.device, dtype=x_c.dtype)
            down = torch.empty((rows, r), device=x_c.device, dtype=x_c.dtype)
            block_r = max(16, triton.next_power_of_2(r))
            block_n = max(16, triton.next_power_of_2(streams))
            _gr_fwd_act_proj_kernel[(rows,)](
                proj,
                down_scaled,
                down,
                inj_sig,
                inject,
                PROJ_STRIDE=proj_stride,
                R=r,
                N=streams,
                BLOCK_R=block_r,
                BLOCK_N=block_n,
                HAS_INJ=has_inj,
                num_warps=4,
            )
            del proj

            up_2d = F.linear(down, w_up_c)
            out_2d = torch.empty((rows, c), device=x_c.device, dtype=x_c.dtype)
            mix_block_c = max(16, min(2048, block_c))
            mix_warps = 8 if mix_block_c >= 1024 else 4
            _gr_mix_fwd_kernel[(rows, triton.cdiv(c, mix_block_c))](
                up_2d,
                xn_2d,
                out_2d,
                C=c,
                N=streams,
                BLOCK_C=mix_block_c,
                num_warps=mix_warps,
            )

        ctx.save_for_backward(
            x_c,
            w_norm_c,
            w_down_c,
            w_up_c,
            w_inj_c if has_inj else x_2d.new_empty(0),
            xn_2d,
            rstd,
            down_scaled,
            down,
            up_2d,
            inj_sig,
        )
        ctx.streams = streams
        ctx.has_inj = has_inj
        ctx.return_residual = return_residual

        out = out_2d.view(*lead_shape, c)
        inject_out = inject.view(*lead_shape, streams) if has_inj else None
        res_out = x.view_as(x) if return_residual else None
        return out, inject_out, res_out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dout: Optional[Tensor], d_inj: Optional[Tensor], d_res: Optional[Tensor]):
        (
            x_c,
            w_norm_c,
            w_down_c,
            w_up_c,
            w_inj_saved,
            xn_2d,
            rstd,
            down_scaled,
            down,
            up_2d,
            inj_sig,
        ) = ctx.saved_tensors
        streams = ctx.streams
        has_inj = ctx.has_inj
        w_inj_c = w_inj_saved if has_inj else None

        width = x_c.shape[-1]
        c = width // streams
        rows = x_c.numel() // width
        r = w_down_c.shape[0]
        x_2d = x_c.view(rows, width)

        if dout is None and d_inj is None:
            dx = d_res.contiguous().view_as(x_c) if (d_res is not None and ctx.needs_input_grad[0]) else None
            dw_norm = torch.zeros_like(w_norm_c) if ctx.needs_input_grad[1] else None
            dw_down = torch.zeros_like(w_down_c) if ctx.needs_input_grad[2] else None
            dw_up = torch.zeros_like(w_up_c) if ctx.needs_input_grad[3] else None
            dw_inj = torch.zeros_like(w_inj_c) if (has_inj and ctx.needs_input_grad[4]) else None
            return dx, dw_norm, dw_down, dw_up, dw_inj, None, None, None

        dout_2d = (
            dout.contiguous().view(rows, c)
            if dout is not None
            else torch.zeros((rows, c), device=x_c.device, dtype=x_c.dtype)
        )
        use_dinj = has_inj and (d_inj is not None)
        d_inj_2d = d_inj.contiguous().view(rows, streams) if use_dinj else x_2d.new_empty(0)
        has_dres = d_res is not None
        d_res_2d = d_res.contiguous().view(rows, width) if has_dres else x_2d

        block_c = max(16, triton.next_power_of_2(c))
        mix_block_c = max(16, min(2048, block_c))
        mix_warps = 8 if mix_block_c >= 1024 else 4

        with torch.cuda.device(x_c.device):
            d_up = torch.empty_like(up_2d)
            _gr_mix_bwd_dup_only_kernel[(rows, triton.cdiv(c, mix_block_c))](
                up_2d,
                xn_2d,
                dout_2d,
                d_up,
                C=c,
                N=streams,
                BLOCK_C=mix_block_c,
                num_warps=mix_warps,
            )

            d_down = torch.matmul(d_up, w_up_c)
            dw_up = torch.matmul(d_up.t(), down) if ctx.needs_input_grad[3] else None
            del d_up

            if use_dinj:
                pad_k = ((r + streams + 31) // 32) * 32
                proj_stride = pad_k
                d_proj = torch.empty((rows, pad_k), device=x_c.device, dtype=x_c.dtype)
                d_inj_raw = torch.empty((rows, streams), device=x_c.device, dtype=x_c.dtype)
            else:
                proj_stride = r
                d_proj = torch.empty((rows, r), device=x_c.device, dtype=x_c.dtype)
                d_inj_raw = x_2d.new_empty(0)

            block_r = max(16, triton.next_power_of_2(r))
            block_n = max(16, triton.next_power_of_2(streams))
            _gr_bwd_prep_dproj_kernel[(rows,)](
                d_down,
                down_scaled,
                d_inj_2d,
                inj_sig,
                d_proj,
                d_inj_raw,
                PROJ_STRIDE=proj_stride,
                R=r,
                N=streams,
                BLOCK_R=block_r,
                BLOCK_N=block_n,
                HAS_INJ=use_dinj,
                num_warps=4,
            )
            del d_down

            need_dw_down = ctx.needs_input_grad[2]
            need_dw_inj = has_inj and ctx.needs_input_grad[4]
            if need_dw_down or (use_dinj and need_dw_inj):
                dw_proj = torch.matmul(d_proj.t(), xn_2d)
                dw_down = dw_proj[:r].contiguous() if need_dw_down else None
                if use_dinj and need_dw_inj:
                    dw_inj = dw_proj[r : r + streams].contiguous()
                elif need_dw_inj:
                    dw_inj = torch.zeros_like(w_inj_c)
                else:
                    dw_inj = None
                del dw_proj
            else:
                dw_down = None
                dw_inj = torch.zeros_like(w_inj_c) if need_dw_inj else None

            dxn_down = torch.matmul(d_proj[:, :r], w_down_c)
            del d_proj

            dx_2d = torch.empty_like(x_2d)
            num_sms = torch.cuda.get_device_properties(x_c.device).multi_processor_count
            partitions = min(rows, num_sms)
            dw_norm_part = torch.empty((partitions, width), device=x_c.device, dtype=torch.float32)
            mega_warps = 4 if (block_c >= 2048 or block_c <= 256) else 8
            _gr_mega_norm_bwd_kernel[(partitions, streams)](
                x_2d,
                w_norm_c,
                rstd,
                dxn_down,
                up_2d,
                dout_2d,
                d_inj_raw if use_dinj else x_2d,
                w_inj_c if use_dinj else w_norm_c,
                d_res_2d,
                dx_2d,
                dw_norm_part,
                rows,
                GROUPS=streams,
                CHANNELS=c,
                BLOCK=block_c,
                HAS_INJ=use_dinj,
                HAS_DRES=has_dres,
                num_warps=mega_warps,
            )
            del dxn_down

            if ctx.needs_input_grad[1]:
                dw_norm = torch.empty_like(w_norm_c)
                _gr_dw_norm_reduce_kernel[(triton.cdiv(width, 256),)](
                    dw_norm_part,
                    dw_norm,
                    partitions,
                    width,
                    BLOCK=256,
                    num_warps=8,
                )
            else:
                dw_norm = None
            del dw_norm_part

        dx_out = dx_2d.view_as(x_c) if ctx.needs_input_grad[0] else None
        return dx_out, dw_norm, dw_down, dw_up, dw_inj, None, None, None


@torch.compiler.disable
def fused_gr_full_mix(
    x: Tensor,
    w_norm: Tensor,
    w_down: Tensor,
    w_up: Tensor,
    w_inj: Optional[Tensor],
    streams: int,
    eps: float,
    *,
    return_residual: bool = False,
) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor]]:
    """Fused GatedResidualHyperConnection read/write gate computation (cuBLAS + Triton)."""
    return _FusedGRFullMix.apply(x, w_norm, w_down, w_up, w_inj, int(streams), float(eps), bool(return_residual))


@torch.compiler.disable
def fused_gr_mix(up: Tensor, normalized: Tensor, streams: int) -> Tensor:
    """Fused sigmoid-gated stream mean over ``n`` residual streams."""
    return _FusedGRMix.apply(up, normalized, streams)


@torch.compiler.disable
def fused_gr_inject(
    residual: Tensor,
    inject: Tensor,
    x: Tensor,
    n: int,
    *,
    x2: Optional[Tensor] = None,
    next_hc: object = None,
) -> Tensor:
    """Fused residual stream write: ``residual + inject * (x + x2)`` across ``n`` streams,
    optionally fusing the next GatedResidualHyperConnection grouped RMSNorm in-register."""
    return _FusedGRInject.apply(residual, inject, x, n, x2, next_hc)


def _can_use_gr_mix(up: Tensor, normalized: Tensor, streams: int) -> bool:
    return (
        up.is_cuda
        and normalized.is_cuda
        and up.device == normalized.device
        and up.dtype == normalized.dtype
        and up.dtype in (torch.bfloat16, torch.float16)
        and up.shape == normalized.shape
        and up.numel() > 0
        and 1 <= streams <= 16
        and up.shape[-1] > 0
        and up.shape[-1] % streams == 0
    )


def _can_use_gr_inject(residual: Tensor, inject: Tensor, x: Tensor, bias: Optional[Tensor], n: int) -> bool:
    return (
        bias is None
        and residual.is_cuda
        and inject.is_cuda
        and x.is_cuda
        and residual.device == inject.device == x.device
        and residual.dtype == inject.dtype == x.dtype
        and residual.dtype in (torch.bfloat16, torch.float16)
        and residual.numel() > 0
        and 1 <= n <= 16
        and residual.ndim >= 2
        and inject.ndim == residual.ndim
        and x.ndim == residual.ndim
        and residual.shape[:-1] == inject.shape[:-1] == x.shape[:-1]
        and inject.shape[-1] == n
        and x.shape[-1] > 0
        and residual.shape[-1] == n * x.shape[-1]
    )


def _can_use_fused_gr_full(module, x: Tensor) -> bool:
    if getattr(module.config, "deterministic_mode", False):
        return False
    if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16) or x.numel() == 0:
        return False
    if x.ndim < 2:
        return False
    n = getattr(module, "n", 0)
    c = getattr(module, "hidden_size", 0)
    r = getattr(module, "rank", 0)
    width = n * c
    if not (1 <= n <= 16) or c <= 0 or c > 4096 or r <= 0 or r > 2048 or x.shape[-1] != width:
        return False
    hc_norm = getattr(module, "hc_norm", None)
    w_down_mod = getattr(module, "input_mix_weight_down", None)
    w_up_mod = getattr(module, "input_mix_weight_up", None)
    w_inj_mod = getattr(module, "block_inject_weight", None)
    if hc_norm is None or w_down_mod is None or w_up_mod is None:
        return False
    w_norm = getattr(hc_norm, "weight", None)
    w_down = getattr(w_down_mod, "weight", None)
    w_up = getattr(w_up_mod, "weight", None)
    if getattr(w_down_mod, "bias", None) is not None or getattr(w_up_mod, "bias", None) is not None:
        return False
    if w_norm is None or w_down is None or w_up is None:
        return False
    if (
        w_norm.device != x.device
        or w_down.device != x.device
        or w_up.device != x.device
        or w_norm.dtype not in (x.dtype, torch.float32)
        or w_down.dtype != x.dtype
        or w_up.dtype != x.dtype
        or w_norm.shape != (width,)
        or w_down.shape != (r, width)
        or w_up.shape != (width, r)
    ):
        return False
    if w_inj_mod is not None:
        w_inj = getattr(w_inj_mod, "weight", None)
        if (
            getattr(w_inj_mod, "bias", None) is not None
            or w_inj is None
            or w_inj.device != x.device
            or w_inj.dtype != x.dtype
            or w_inj.shape != (n, width)
        ):
            return False
    return True


def apply_qwen4_fused_gated_residual(enabled: bool = True) -> bool:
    """Patch GatedResidualHyperConnection forward/_mix/mix_residual_streams/_inject and
    full-chain lookahead/HAS_DRES/MoE-shared fusion with Triton kernels."""
    global _gr_patched, _gr_enabled, _tp_random_is_checkpointing, _mcore_is_activation_recomputing
    _gr_enabled = bool(enabled)
    if _gr_patched or not _gr_enabled:
        return _gr_enabled
    import megatron.bridge.models.qwen.qwen4_exp.modeling.gated_residual as gr_mod
    import megatron.bridge.models.qwen.qwen4_exp.modeling.gated_residual_math as gr_math_mod
    import megatron.bridge.models.qwen.qwen4_exp.modeling.model as q4_model_mod
    import megatron.core.tensor_parallel.random as tp_random
    import megatron.core.transformer.hyper_connection as hc_mod
    import megatron.core.transformer.hyper_connection_transformer_layer as hctl_mod
    import megatron.core.transformer.moe.moe_layer as moe_layer_mod

    apply_module = hc_mod.apply_module

    from megatron.core.activation_policy.recompute.checkpointing import is_activation_recomputing

    _tp_random_is_checkpointing = tp_random.is_checkpointing
    _mcore_is_activation_recomputing = is_activation_recomputing

    orig_mix = gr_math_mod.mix_residual_streams
    orig_inject = gr_mod.GatedResidualHyperConnection._inject
    orig_gr_mix = gr_mod.GatedResidualHyperConnection._mix
    orig_gr_forward = gr_mod.GatedResidualHyperConnection.forward
    orig_gr_bda = gr_mod.GatedResidualHyperConnection.fused_h_res_h_post_bda
    orig_hc_read_from_owner = hc_mod.HyperConnectionResidualConnection._read_from_owner
    orig_hctl_init = hctl_mod.HyperConnectionTransformerLayer.__init__
    orig_hctl_forward_mlp = hctl_mod.HyperConnectionTransformerLayer._forward_mlp
    orig_moe_postprocess = moe_layer_mod.MoELayer.postprocess
    orig_q4_stack_init = q4_model_mod.Qwen4ExpHybridStack.__init__

    def _patched_mix(up: Tensor, normalized: Tensor, streams: int) -> Tensor:
        if _gr_enabled and _can_use_gr_mix(up, normalized, streams):
            return fused_gr_mix(up, normalized, streams)
        return orig_mix(up, normalized, streams)

    def _patched_inject(residual: Tensor, inject: Tensor, x: Tensor, bias: Optional[Tensor], n: int) -> Tensor:
        if _gr_enabled and _can_use_gr_inject(residual, inject, x, bias, n):
            return fused_gr_inject(residual, inject, x, n)
        return orig_inject(residual, inject, x, bias, n)

    def _patched_gr_mix(self, hidden_states: Tensor) -> Tuple[Tensor, Optional[Tensor]]:
        if _gr_enabled and _can_use_fused_gr_full(self, hidden_states):
            w_inj = self.block_inject_weight.weight if self.block_inject_weight is not None else None
            block_input, inject, _ = fused_gr_full_mix(
                hidden_states,
                self.hc_norm.weight,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                w_inj,
                self.n,
                self.norm_eps,
                return_residual=False,
            )
            return block_input, inject
        return orig_gr_mix(self, hidden_states)

    def _patched_gr_forward(
        self,
        hidden_states: Tensor,
        mhc_recompute_manager: object | None = None,
        return_residual: bool = False,
        *,
        mhc_state: object | None = None,
        checkpoint_fn: object | None = None,
    ):
        if mhc_state is not None:
            raise NotImplementedError(
                "Qwen4-Exp GatedResidualHyperConnection manages its own streams; generic mhc_state must be None."
            )
        if mhc_recompute_manager is not None or checkpoint_fn is not None:
            raise NotImplementedError("Qwen4-Exp gated residual recomputation is not supported.")
        if _gr_enabled and _can_use_fused_gr_full(self, hidden_states):
            w_inj = self.block_inject_weight.weight if self.block_inject_weight is not None else None
            block_input, inject, residual = fused_gr_full_mix(
                hidden_states,
                self.hc_norm.weight,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                w_inj,
                self.n,
                self.norm_eps,
                return_residual=return_residual,
            )
            h_res = hidden_states.new_empty(0)
            if return_residual:
                return block_input, h_res, inject, residual
            return block_input, h_res, inject
        return orig_gr_forward(
            self,
            hidden_states,
            mhc_recompute_manager,
            return_residual,
            checkpoint_fn=checkpoint_fn,
        )

    def _patched_hc_read_from_owner(self, hidden_states, execution_context, *, checkpoint_fn):
        if (
            _gr_enabled
            and self.use_input_residual
            and checkpoint_fn is None
            and getattr(execution_context, "mhc_state", None) is None
            and isinstance(execution_context.owner, gr_mod.GatedResidualHyperConnection)
            and not execution_context.owner._forward_hooks
            and _can_use_fused_gr_full(execution_context.owner, hidden_states)
        ):
            branch_input, h_res, h_post, residual = apply_module(execution_context.owner)(
                hidden_states,
                return_residual=True,
                checkpoint_fn=None,
            )
            return branch_input, (residual, h_res, h_post)
        return orig_hc_read_from_owner(self, hidden_states, execution_context, checkpoint_fn=checkpoint_fn)

    def _patched_gr_bda(
        self,
        h_res: Optional[Tensor],
        original_residual: Tensor,
        h_post: Tensor,
        layer_output_with_bias: Tuple[Tensor, Optional[Tensor]],
        dropout_prob: float,
        training: bool,
        fused: bool,
        manager: object | None = None,
        *,
        checkpoint_fn: object | None = None,
    ) -> Tensor:
        if manager is not None or checkpoint_fn is not None:
            raise NotImplementedError("Qwen4-Exp gated residual recomputation is not supported.")
        x, bias = layer_output_with_bias
        x2 = _pop_gr_deferred_shared(x)
        if (
            _gr_enabled
            and (dropout_prob == 0.0 or not training)
            and _can_use_gr_inject(original_residual, h_post, x, bias, self.n)
        ):
            if x2 is not None and not _can_use_gr_x2(x, x2):
                x = x + x2
                x2 = None
            next_hc = _resolve_next_gr_hc(self)
            return fused_gr_inject(original_residual, h_post, x, self.n, x2=x2, next_hc=next_hc)
        if x2 is not None:
            x = x + x2
        return orig_gr_bda(
            self,
            h_res,
            original_residual,
            h_post,
            (x, bias),
            dropout_prob,
            training,
            fused,
            manager=manager,
            checkpoint_fn=checkpoint_fn,
        )

    def _patched_hctl_init(self, *args, **kwargs):
        orig_hctl_init(self, *args, **kwargs)
        attn_hc = getattr(self, "self_attention_hyper_connection", None)
        mlp_hc = getattr(self, "mlp_hyper_connection", None)
        if isinstance(attn_hc, gr_mod.GatedResidualHyperConnection) and isinstance(
            mlp_hc, gr_mod.GatedResidualHyperConnection
        ):
            attn_hc._gr_next_hc = weakref.ref(mlp_hc)

    def _can_defer_moe_shared(layer, hidden_states: Tensor, packed_seq_params) -> bool:
        if not _gr_enabled:
            return False
        if not isinstance(getattr(layer, "mlp_hyper_connection", None), gr_mod.GatedResidualHyperConnection):
            return False
        mlp = getattr(layer, "mlp", None)
        if not isinstance(mlp, moe_layer_mod.MoELayer):
            return False
        cfg = layer.config
        if (
            getattr(cfg, "deterministic_mode", False)
            or getattr(cfg, "hidden_dropout", 0.0) != 0.0
            or getattr(layer, "hidden_dropout", 0.0) != 0.0
            or getattr(cfg, "recompute_mlp", False)
            or getattr(mlp, "moe_layer_recompute", False)
            or getattr(layer, "offload_mlp", False)
            or bool(getattr(mlp, "_forward_hooks", None))
            or getattr(cfg, "moe_latent_size", None)
            or getattr(cfg, "moe_training_matches_inference", False)
            or getattr(cfg, "cuda_graph_impl", "none") == "transformer_engine"
            or getattr(layer, "_mhc_recompute_context", None) is not None
        ):
            return False
        if packed_seq_params is not None:
            tps = getattr(packed_seq_params, "tokens_per_sample", None)
            if tps is not None and hidden_states.shape[0] // tps > 1:
                return False
        return True

    def _patched_hctl_forward_mlp(
        self,
        hidden_states: Tensor,
        *args,
        **kwargs,
    ):
        packed_seq_params = kwargs.get("packed_seq_params", None)
        residual_stream_recompute_context = kwargs.get("residual_stream_recompute_context", None)
        if residual_stream_recompute_context is None and _can_defer_moe_shared(self, hidden_states, packed_seq_params):
            _GR_TLS.defer_moe_shared_for_id = id(self.mlp)
            _GR_TLS.deferred_shared = None
            try:
                out = orig_hctl_forward_mlp(self, hidden_states, *args, **kwargs)
                if getattr(_GR_TLS, "deferred_shared", None) is not None:
                    raise RuntimeError(
                        "Deferred MoE shared_expert_output was not consumed by GatedResidual BDA; "
                        "refusing to silently drop shared expert branch."
                    )
                return out
            finally:
                _GR_TLS.defer_moe_shared_for_id = None
                _GR_TLS.deferred_shared = None
        return orig_hctl_forward_mlp(self, hidden_states, *args, **kwargs)

    def _patched_moe_postprocess(self, output: Tensor, shared_expert_output: Optional[Tensor]):
        if (
            _gr_enabled
            and getattr(_GR_TLS, "defer_moe_shared_for_id", None) == id(self)
            and shared_expert_output is not None
            and getattr(self, "_latent_shared_expert_output", None) is None
        ):
            _GR_TLS.defer_moe_shared_for_id = None
            out = orig_moe_postprocess(self, output, None)
            if _can_use_gr_x2(out, shared_expert_output):
                _GR_TLS.deferred_shared = (weakref.ref(out), out._version, shared_expert_output)
                return out
            return out + shared_expert_output
        return orig_moe_postprocess(self, output, shared_expert_output)

    def _patched_q4_stack_init(self, *args, **kwargs):
        orig_q4_stack_init(self, *args, **kwargs)
        _wire_gr_stack_cross_layer_lookahead(self, gr_mod.GatedResidualHyperConnection)

    # gated_residual.py binds mix_residual_streams via `from ... import`, so patch both modules.
    gr_math_mod.mix_residual_streams = _patched_mix
    gr_mod.mix_residual_streams = _patched_mix
    gr_mod.GatedResidualHyperConnection._inject = staticmethod(_patched_inject)
    gr_mod.GatedResidualHyperConnection._mix = _patched_gr_mix
    gr_mod.GatedResidualHyperConnection.forward = _patched_gr_forward
    gr_mod.GatedResidualHyperConnection.fused_h_res_h_post_bda = _patched_gr_bda
    hc_mod.HyperConnectionResidualConnection._read_from_owner = _patched_hc_read_from_owner
    hctl_mod.HyperConnectionTransformerLayer.__init__ = _patched_hctl_init
    hctl_mod.HyperConnectionTransformerLayer._forward_mlp = _patched_hctl_forward_mlp
    moe_layer_mod.MoELayer.postprocess = _patched_moe_postprocess
    q4_model_mod.Qwen4ExpHybridStack.__init__ = _patched_q4_stack_init
    _gr_patched = True
    logger.info(
        "[qwen4-fused-ops] patched GatedResidual full-chain fusion "
        "(HAS_DRES=True + 1-CTA inject+hc_norm lookahead + deferred MoE shared add)"
    )
    return True


# =============================================================================
# 3. Layer-Selective Full Activation Recompute
# =============================================================================


def _is_qsa_layer(layer: torch.nn.Module) -> bool:
    inner = getattr(layer, "inner_layer", layer)
    attn = getattr(inner, "self_attention", None)
    if attn is None:
        return False
    return type(attn).__name__ == "QwenSparseSelfAttention" or hasattr(attn, "indexer")


def _layer_global_number(layer: torch.nn.Module, local_idx: int, layer_offset: int) -> int:
    inner = getattr(layer, "inner_layer", layer)
    num = getattr(inner, "layer_number", None)
    return int(num) if num is not None else local_idx + 1 + layer_offset


def _should_skip_recompute(
    layer: torch.nn.Module,
    local_idx: int,
    layer_offset: int,
    skip_qsa: bool,
    skip_layers: Set[int],
) -> bool:
    if skip_qsa and _is_qsa_layer(layer):
        return True
    if skip_layers and _layer_global_number(layer, local_idx, layer_offset) in skip_layers:
        return True
    return False


def apply_qwen4_selective_full_recompute(
    *,
    skip_qsa: bool = False,
    skip_layers: Optional[Union[str, Iterable[int]]] = None,
    mlp_only_on_skip: bool = False,
) -> bool:
    """Allow skipping full-recompute checkpointing on QSA layers or specific 1-indexed layers."""
    global _selective_recompute_patched, _recompute_skip_qsa, _recompute_skip_layers, _recompute_mlp_only_on_skip
    _recompute_skip_qsa = bool(skip_qsa)
    _recompute_mlp_only_on_skip = bool(mlp_only_on_skip)
    if skip_layers is None:
        _recompute_skip_layers = set()
    elif isinstance(skip_layers, str):
        _recompute_skip_layers = _parse_layer_set(skip_layers)
    else:
        _recompute_skip_layers = {int(i) for i in skip_layers}

    active = _recompute_skip_qsa or bool(_recompute_skip_layers)
    if _selective_recompute_patched:
        return active
    if not active:
        return False

    import megatron.core.models.hybrid.hybrid_block as hybrid_block_mod
    import megatron.core.recompute as recompute_mod
    import megatron.core.transformer.transformer_block as transformer_block_mod
    from megatron.core.fp4_utils import get_fp4_context
    from megatron.core.fp8_utils import get_fp8_context
    from megatron.core.models.hybrid.layers import utils as hybrid_layer_utils
    from megatron.core.ssm.mamba_layer_config import MambaLayerConfig
    from megatron.core.tensor_observation import observe_layer_residuals
    from megatron.core.transformer.transformer_layer import TransformerLayer
    from megatron.core.transformer.utils import precision_aware_checkpoint
    from megatron.core.utils import make_viewless_tensor

    orig_checkpointed_forward = recompute_mod.checkpointed_forward
    logged_stacks: Set[int] = set()

    def selective_checkpointed_forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor,
        context: Optional[Tensor],
        context_mask: Optional[Tensor],
        rotary_pos_emb: Tensor,
        attention_bias: Optional[Tensor],
        packed_seq_params,
        use_inner_quantization_context: bool,
        padding_mask: Optional[Tensor] = None,
        padding_mask_by_layout=None,
        extract_layer_indices: Optional[Set[int]] = None,
        layer_offset: int = 0,
        cp_layout_state=None,
        packed_sequence_cp_metadata=None,
        input_ids: Optional[Tensor] = None,
    ) -> Union[Tensor, Tuple[Tensor, List[Tensor]]]:
        num_layers = self.num_layers_per_pipeline_rank
        skip_mask = [
            _should_skip_recompute(self.layers[i], i, layer_offset, _recompute_skip_qsa, _recompute_skip_layers)
            for i in range(num_layers)
        ]
        if not any(skip_mask):
            return orig_checkpointed_forward(
                self,
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                context=context,
                context_mask=context_mask,
                rotary_pos_emb=rotary_pos_emb,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
                use_inner_quantization_context=use_inner_quantization_context,
                padding_mask=padding_mask,
                padding_mask_by_layout=padding_mask_by_layout,
                extract_layer_indices=extract_layer_indices,
                layer_offset=layer_offset,
                cp_layout_state=cp_layout_state,
                packed_sequence_cp_metadata=packed_sequence_cp_metadata,
                input_ids=input_ids,
            )

        if _recompute_mlp_only_on_skip:
            for i, is_skipped in enumerate(skip_mask):
                if not is_skipped:
                    continue
                layer = self.layers[i]
                if getattr(layer, "_qwen4_mlp_ckpt_wrapped", False):
                    continue
                orig_fwd_mlp = getattr(layer, "_forward_mlp", None)
                if orig_fwd_mlp is None:
                    continue

                def _make_ckpt_mlp(fn, cfg, tp_pg):
                    def _ckpt_forward_mlp(hs, *m_args, **m_kwargs):
                        if (
                            not _recompute_mlp_only_on_skip
                            or not torch.is_grad_enabled()
                            or not torch.is_tensor(hs)
                            or not hs.requires_grad
                        ):
                            return fn(hs, *m_args, **m_kwargs)
                        if cfg.enable_mhc_connections:
                            hs = make_viewless_tensor(inp=hs, requires_grad=True, keep_graph=True)

                        def _run_mlp_only(x):
                            return fn(x, *m_args, **m_kwargs)

                        return precision_aware_checkpoint(
                            _run_mlp_only,
                            cfg,
                            tp_pg,
                            hs,
                            distribute_saved_activations=cfg.distribute_saved_activations,
                        )

                    return _ckpt_forward_mlp

                layer._forward_mlp = _make_ckpt_mlp(orig_fwd_mlp, self.config, self.pg_collection.tp)
                layer._qwen4_mlp_ckpt_wrapped = True

        if id(self) not in logged_stacks:
            logged_stacks.add(id(self))
            skipped_nums = [
                _layer_global_number(self.layers[i], i, layer_offset) for i in range(num_layers) if skip_mask[i]
            ]
            logger.info(
                "[qwen4-selective-recompute] skipping %s checkpoint on %d/%d layers: %s",
                "attention-only (MLP checkpointed)" if _recompute_mlp_only_on_skip else "full",
                len(skipped_nums),
                num_layers,
                skipped_nums,
            )

        if extract_layer_indices is None:
            extract_layer_indices = set()
        intermediate_hidden_states: List[Tensor] = []

        dsa_index_share_carrier = None
        dsa_index_share_carrier_scope = None
        if (
            packed_seq_params is None
            and getattr(self.config, "experimental_attention_variant", None) == "dsa"
            and (getattr(self.config, "dsa_indexer_topk_freq", 1) or 1) > 1
        ):
            from megatron.core.transformer.experimental_attention_variant.dsa import (
                _DSAIndexShareCarrier,
                _dsa_index_share_carrier_scope,
            )

            dsa_index_share_carrier = _DSAIndexShareCarrier()
            dsa_index_share_carrier_scope = _dsa_index_share_carrier_scope

        is_dual_rope = isinstance(rotary_pos_emb, (tuple, list))
        assert not is_dual_rope or len(rotary_pos_emb) == 2, "Dual RoPE input length is not equal to 2"
        rotary_pos_emb_pair = rotary_pos_emb if is_dual_rope else (None, rotary_pos_emb)

        def custom(start: int, end: int):
            def custom_forward(
                hidden_states,
                attention_mask,
                context,
                context_mask,
                rotary_pos_emb_local,
                rotary_pos_emb_global,
                padding_mask=None,
                input_ids=None,
            ):
                rope = (rotary_pos_emb_local, rotary_pos_emb_global) if is_dual_rope else rotary_pos_emb_global
                for index in range(start, end):
                    layer = self.layers[index]
                    layer_packed_seq_params = packed_seq_params
                    if cp_layout_state is not None:
                        hidden_states, layer_packed_seq_params = cp_layout_state.prepare_layer(index, hidden_states)
                    residual_accumulator = hidden_states
                    layer_padding_mask = padding_mask
                    if cp_layout_state is not None:
                        layer_padding_mask = cp_layout_state.get_layer_padding_mask(
                            index, padding_mask, padding_mask_by_layout
                        )

                    if use_inner_quantization_context:
                        if self.config.fp8:
                            inner_quant_ctx = get_fp8_context(self.config, layer.layer_number - 1)
                        elif self.config.fp4:
                            inner_quant_ctx = get_fp4_context(self.config, layer.layer_number - 1)
                        else:
                            inner_quant_ctx = nullcontext()
                    else:
                        inner_quant_ctx = nullcontext()

                    layer_kwargs = dict(
                        attention_mask=attention_mask,
                        context=context,
                        context_mask=context_mask,
                        rotary_pos_emb=rope,
                        attention_bias=attention_bias,
                        inference_context=None,
                        packed_seq_params=layer_packed_seq_params,
                        padding_mask=layer_padding_mask,
                    )
                    inner_layer = getattr(layer, "inner_layer", layer)
                    router = getattr(getattr(inner_layer, "mlp", None), "router", None)
                    is_custom_layer = (
                        hybrid_layer_utils.get_custom_layer_type(getattr(layer, "config", None)) is not None
                    )
                    layer_input_ids = input_ids
                    if is_custom_layer and cp_layout_state is not None:
                        layer_input_ids = cp_layout_state.get_layer_input_ids(index, input_ids)
                    if input_ids is not None and (is_custom_layer or getattr(router, "is_hash_layer", False)):
                        layer_kwargs["input_ids"] = layer_input_ids

                    with inner_quant_ctx:
                        if is_custom_layer and not getattr(layer, "supports_hybrid_recompute_kwargs", False):
                            hidden_states = hybrid_layer_utils.invoke_custom_layer(
                                layer,
                                hidden_states,
                                attention_mask=attention_mask,
                                rotary_pos_emb=rope,
                                packed_seq_params=layer_packed_seq_params,
                                padding_mask=layer_padding_mask,
                                input_ids=layer_input_ids,
                            )
                        elif isinstance(layer, TransformerLayer):
                            hidden_states, context = layer(hidden_states, **layer_kwargs)
                        elif getattr(layer, "supports_hybrid_recompute_kwargs", False):
                            for k in ("context", "context_mask", "attention_bias"):
                                layer_kwargs.pop(k, None)
                            if packed_sequence_cp_metadata is not None:
                                layer_kwargs["packed_sequence_cp_metadata"] = packed_sequence_cp_metadata
                            hidden_states, context = layer(hidden_states, **layer_kwargs)
                        else:
                            for k in ("context", "context_mask", "attention_bias", "padding_mask", "input_ids"):
                                layer_kwargs.pop(k, None)
                            if (
                                packed_sequence_cp_metadata is not None
                                and type(layer.config) is MambaLayerConfig
                                and layer.config.linear_cp_mode == "chunkwise"
                            ):
                                layer_kwargs["packed_sequence_cp_metadata"] = packed_sequence_cp_metadata
                            hidden_states = layer(hidden_states, **layer_kwargs)
                            context = None

                    if isinstance(hidden_states, tuple):
                        hidden_states = hidden_states[0]
                    observe_layer_residuals(layer, residual_accumulator, hidden_states)
                    if cp_layout_state is not None:
                        hidden_states = cp_layout_state.finalize_layer(index, hidden_states)
                return hidden_states, context

            if dsa_index_share_carrier_scope is None:
                return custom_forward

            def carrier_scoped_forward(*args):
                with dsa_index_share_carrier_scope(dsa_index_share_carrier):
                    return custom_forward(*args)

            return carrier_scoped_forward

        def chunk_runner(start: int, end: int, use_checkpoint: bool):
            nonlocal hidden_states, context
            cf = custom(start, end)
            if use_checkpoint and self.config.enable_mhc_connections:
                hidden_states = make_viewless_tensor(inp=hidden_states, requires_grad=True, keep_graph=True)
            args = (
                hidden_states,
                attention_mask,
                context,
                context_mask,
                *rotary_pos_emb_pair,
                padding_mask,
                input_ids,
            )
            if use_checkpoint:
                hidden_states, context = precision_aware_checkpoint(
                    cf,
                    self.config,
                    self.pg_collection.tp,
                    *args,
                    distribute_saved_activations=self.config.distribute_saved_activations,
                )
            else:
                hidden_states, context = cf(*args)

            if self.config.recompute_method == "uniform":
                if (end - 1 + layer_offset) in extract_layer_indices:
                    intermediate_hidden_states.append(hidden_states)
            else:
                if (start + layer_offset) in extract_layer_indices:
                    intermediate_hidden_states.append(hidden_states)

        if self.config.recompute_method == "uniform":
            layer_idx = 0
            chunk_size = self.config.recompute_num_layers
            while layer_idx < num_layers:
                if skip_mask[layer_idx]:
                    chunk_runner(layer_idx, layer_idx + 1, False)
                    layer_idx += 1
                else:
                    chunk_end = layer_idx + 1
                    limit = min(layer_idx + chunk_size, num_layers)
                    while chunk_end < limit and not skip_mask[chunk_end]:
                        chunk_end += 1
                    chunk_runner(layer_idx, chunk_end, True)
                    layer_idx = chunk_end
        elif self.config.recompute_method == "block":
            recompute_skip_num_layers = 0
            for layer_idx in range(num_layers):
                if (self.config.fp8 or self.config.fp4) and not hidden_states.requires_grad:
                    recompute_skip_num_layers += 1
                use_checkpoint = (
                    not skip_mask[layer_idx]
                    and layer_idx >= recompute_skip_num_layers
                    and layer_idx < self.config.recompute_num_layers + recompute_skip_num_layers
                )
                chunk_runner(layer_idx, layer_idx + 1, use_checkpoint)
        else:
            raise ValueError("Invalid activation recompute method.")

        if len(extract_layer_indices) > 0:
            return hidden_states, intermediate_hidden_states
        return hidden_states

    # hybrid_block and transformer_block bind checkpointed_forward via `from ... import`.
    recompute_mod.checkpointed_forward = selective_checkpointed_forward
    hybrid_block_mod.checkpointed_forward = selective_checkpointed_forward
    transformer_block_mod.checkpointed_forward = selective_checkpointed_forward
    _selective_recompute_patched = True
    logger.info(
        "[qwen4-fused-ops] patched checkpointed_forward for selective full recompute "
        "(skip_qsa=%s skip_layers=%s mlp_only_on_skip=%s)",
        _recompute_skip_qsa,
        sorted(_recompute_skip_layers),
        _recompute_mlp_only_on_skip,
    )
    return True


# =============================================================================
# 4. Bijective & Fused GDN CP All-to-All (Eliminate Double CatArray + Atomic Add)
# =============================================================================


@triton.jit
def _gdn_cp_pack_tiled_kernel(
    src_ptr,
    dst_ptr,
    tile_src0_ptr,
    tile_rstride_ptr,
    tile_dst0_ptr,
    tile_w_ptr,
    N_rows,
    H_in,
    H_cp,
    IS_UNPACK: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_t = tl.program_id(0)
    tid = tl.program_id(1)
    r = tl.program_id(2)
    src0 = tl.load(tile_src0_ptr + tid) + r * tl.load(tile_rstride_ptr + tid)
    dst0 = tl.load(tile_dst0_ptr + tid)
    w = tl.load(tile_w_ptr + tid)
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    d_offs = tl.arange(0, BLOCK_D)
    mask = (t_offs[:, None] < N_rows) & (d_offs[None, :] < w)
    s_ptrs = src_ptr + t_offs[:, None].to(tl.int64) * H_in + (src0 + d_offs[None, :]).to(tl.int64)
    d_ptrs = (
        dst_ptr
        + (r.to(tl.int64) * N_rows + t_offs[:, None].to(tl.int64)) * H_cp
        + (dst0 + d_offs[None, :]).to(tl.int64)
    )
    if IS_UNPACK:
        vals = tl.load(d_ptrs, mask=mask, other=0.0)
        tl.store(s_ptrs, vals, mask=mask)
    else:
        vals = tl.load(s_ptrs, mask=mask, other=0.0)
        tl.store(d_ptrs, vals, mask=mask)


def _get_gdn_cp_tile_plan(split_sections: Tuple[int, ...], cp_size: int, device: torch.device):
    key = (split_sections, cp_size, device.index if device.index is not None else -1)
    plan = _GDN_CP_TILE_CACHE.get(key)
    if plan is not None:
        return plan
    wide_block_d = 512
    small_block_d = 32
    ws0, wrs, wd0, ww = [], [], [], []
    ss0, srs, sd0, sw = [], [], [], []
    s_cur = 0
    d_cur = 0
    for sec in split_sections:
        per_r = sec // cp_size
        if per_r < 64:
            for off in range(0, per_r, small_block_d):
                w = min(small_block_d, per_r - off)
                ss0.append(s_cur + off)
                srs.append(per_r)
                sd0.append(d_cur + off)
                sw.append(w)
        else:
            for off in range(0, per_r, wide_block_d):
                w = min(wide_block_d, per_r - off)
                ws0.append(s_cur + off)
                wrs.append(per_r)
                wd0.append(d_cur + off)
                ww.append(w)
        s_cur += sec
        d_cur += per_r
    wide_tensors = (
        tuple(torch.tensor(a, dtype=torch.int32, device=device) for a in (ws0, wrs, wd0, ww)) if ws0 else None
    )
    small_tensors = (
        tuple(torch.tensor(a, dtype=torch.int32, device=device) for a in (ss0, srs, sd0, sw)) if ss0 else None
    )
    plan = (wide_tensors, len(ws0), wide_block_d, small_tensors, len(ss0), small_block_d)
    _GDN_CP_TILE_CACHE[key] = plan
    return plan


def _launch_gdn_cp_pack_unpack(
    x_2d: Tensor,
    out_2d: Tensor,
    split_sections: Tuple[int, ...],
    cp_size: int,
    *,
    is_unpack: bool,
) -> None:
    # x_2d: (N_rows, H_in), out_2d: (cp_size * N_rows, H_cp)
    N_rows, H_in = x_2d.shape
    H_cp = H_in // cp_size
    wide_t, n_wide, wide_bd, small_t, n_small, small_bd = _get_gdn_cp_tile_plan(split_sections, cp_size, x_2d.device)
    if wide_t is not None:
        block_t = 8
        grid = (triton.cdiv(N_rows, block_t), n_wide, cp_size)
        _gdn_cp_pack_tiled_kernel[grid](
            x_2d,
            out_2d,
            *wide_t,
            N_rows,
            H_in,
            H_cp,
            IS_UNPACK=is_unpack,
            BLOCK_T=block_t,
            BLOCK_D=wide_bd,
            num_warps=4,
        )
    if small_t is not None:
        block_t = 256
        grid = (triton.cdiv(N_rows, block_t), n_small, cp_size)
        _gdn_cp_pack_tiled_kernel[grid](
            x_2d,
            out_2d,
            *small_t,
            N_rows,
            H_in,
            H_cp,
            IS_UNPACK=is_unpack,
            BLOCK_T=block_t,
            BLOCK_D=small_bd,
            num_warps=4,
        )


class _FusedGDNCpPack(torch.autograd.Function):
    """Fused section-permute + CP split-cat into [CP * N_rows, H_in // CP] for all_to_all."""

    @staticmethod
    def forward(ctx, x: Tensor, split_sections: Tuple[int, ...], cp_size: int) -> Tensor:
        x_contig = x if x.is_contiguous() else x.contiguous()
        H_in = x_contig.shape[-1]
        N_rows = x_contig.numel() // H_in
        x_2d = x_contig.view(N_rows, H_in)
        out_2d = torch.empty((cp_size * N_rows, H_in // cp_size), dtype=x_contig.dtype, device=x_contig.device)
        _launch_gdn_cp_pack_unpack(x_2d, out_2d, split_sections, cp_size, is_unpack=False)
        ctx.split_sections = split_sections
        ctx.cp_size = cp_size
        ctx.orig_shape = x.shape
        return out_2d

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        grad_contig = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        orig_shape = ctx.orig_shape
        H_in = orig_shape[-1]
        N_rows = grad_contig.numel() // H_in
        grad_x = torch.empty((N_rows, H_in), dtype=grad_contig.dtype, device=grad_contig.device)
        _launch_gdn_cp_pack_unpack(
            grad_x,
            grad_contig.view(ctx.cp_size * N_rows, H_in // ctx.cp_size),
            ctx.split_sections,
            ctx.cp_size,
            is_unpack=True,
        )
        return grad_x.view(orig_shape), None, None


class _BijectiveIndexSelectDim0(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, idx: Tensor, inv_idx: Tensor) -> Tensor:
        ctx.save_for_backward(inv_idx)
        return x.index_select(0, idx)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        (inv_idx,) = ctx.saved_tensors
        return grad_out.index_select(0, inv_idx), None, None


def _permute_sections_for_cp(x: Tensor, split_sections: Tuple[int, ...], cp_size: int) -> Tensor:
    # Bit-exact equivalent of x.index_select(-1, _build_head_perm_for_split_sections(...)),
    # avoiding PyTorch's atomic index_add_ backward on the contiguous last dimension.
    parts = x.split(split_sections, dim=-1)
    prefix = x.shape[:-1]
    return torch.cat([p.view(*prefix, cp_size, -1) for p in parts], dim=-1).reshape_as(x)


def _get_cached_thd_cp_a2a_perm(gdn_common, packed_seq_params, cu_seqlens_q: Tensor, cp_size: int, seq_len: int):
    cache = getattr(packed_seq_params, "_qwen4_gdn_cp_perm_cache", None)
    key = (tuple(cu_seqlens_q.shape), cp_size, seq_len)
    if cache is not None and key in cache:
        ref, ver, idx, inv = cache[key]
        if ref() is cu_seqlens_q and ver == cu_seqlens_q._version:
            return idx, inv
    idx, inv = gdn_common._build_thd_cp_a2a_perm(cu_seqlens_q, cp_size, seq_len)
    inv._qwen4_fwd_idx = idx
    if cache is None:
        cache = {}
        try:
            packed_seq_params._qwen4_gdn_cp_perm_cache = cache
        except Exception:
            return idx, inv
    cache[key] = (weakref.ref(cu_seqlens_q), cu_seqlens_q._version, idx, inv)
    return idx, inv


def apply_qwen4_bijective_gdn_a2a(enabled: bool = True, cp_partition_mode: str = "zigzag") -> bool:
    """Fused Triton GDN CP A2A pack/unpack + cached THD bijective gathers (or zero-permute contiguous CP)."""
    global _gdn_cp_a2a_patched, _gdn_cp_a2a_enabled, _gdn_cp_partition_mode
    _gdn_cp_a2a_enabled = bool(enabled)
    _gdn_cp_partition_mode = str(cp_partition_mode or "zigzag")
    if _gdn_cp_a2a_patched or not _gdn_cp_a2a_enabled:
        return _gdn_cp_a2a_enabled

    from megatron.core.ssm.gated_delta_net import common as gdn_common
    from megatron.core.ssm.gated_delta_net import gdn as gdn_mod
    from megatron.core.ssm.mamba_context_parallel import _undo_attention_load_balancing
    from megatron.core.tensor_parallel.mappings import all_to_all

    orig_cp_to_hp = gdn_common.a2a_cp_to_hp
    orig_hp_to_cp = gdn_common.a2a_hp_to_cp

    def fast_a2a_cp_to_hp(
        qkvzba: Tensor,
        in_proj_split_sections: Tuple[int, ...],
        cp_size: int,
        cp_group,
        cu_seqlens_q: Optional[Tensor],
        seq_len: int,
        packed_seq_params,
    ):
        if not _gdn_cp_a2a_enabled:
            return orig_cp_to_hp(
                qkvzba, in_proj_split_sections, cp_size, cp_group, cu_seqlens_q, seq_len, packed_seq_params
            )

        sections = tuple(in_proj_split_sections)
        can_fuse_pack = (
            cp_size > 1
            and qkvzba.is_cuda
            and qkvzba.dim() == 3
            and sum(sections) == qkvzba.shape[-1]
            and all(s % cp_size == 0 for s in sections)
        )

        thd_cp_a2a_inv = None
        is_contiguous = _gdn_cp_partition_mode == "contiguous"
        is_striped = _gdn_cp_partition_mode == "striped_zigzag"
        is_thd = packed_seq_params is not None and packed_seq_params.qkv_format == "thd"
        if cp_size > 1 and (is_contiguous or is_striped) and not is_thd:
            raise NotImplementedError(
                f"cp_partition_mode={_gdn_cp_partition_mode!r} only supports packed THD (qkv_format='thd'); "
                "unpacked SBHD is unsupported in GDN CP A2A. Use cp_partition_mode='zigzag' for SBHD."
            )
        if can_fuse_pack:
            s_in, b_in, h_in = qkvzba.shape
            packed = _FusedGDNCpPack.apply(qkvzba, sections, cp_size)
            qkvzba = all_to_all(cp_group, packed).reshape(s_in * cp_size, b_in, h_in // cp_size)
            if is_striped:
                from qwen4_turbo.qwen4.qsa_cp import _StripedBlockPermute, get_striped_zigzag_perm

                st_unperm, st_reperm, st_sz = get_striped_zigzag_perm(qkvzba.shape[0], cp_size, qkvzba.device)
                qkvzba = _StripedBlockPermute.apply(qkvzba, st_unperm, st_reperm, st_sz)
            elif not is_contiguous:
                if packed_seq_params is not None and packed_seq_params.qkv_format == "thd":
                    thd_cp_a2a_idx, thd_cp_a2a_inv = _get_cached_thd_cp_a2a_perm(
                        gdn_common, packed_seq_params, cu_seqlens_q, cp_size, seq_len
                    )
                    qkvzba = _BijectiveIndexSelectDim0.apply(qkvzba, thd_cp_a2a_idx, thd_cp_a2a_inv)
                else:
                    qkvzba = _undo_attention_load_balancing(qkvzba, cp_size, packed_seq_params)
            return qkvzba, thd_cp_a2a_inv

        if cp_size > 1:
            qkvzba = _permute_sections_for_cp(qkvzba, sections, cp_size)

        if packed_seq_params is not None and packed_seq_params.qkv_format == "thd":
            qkvzba = gdn_common.tensor_a2a_cp2hp(
                qkvzba, seq_dim=0, head_dim=-1, cp_group=cp_group, undo_attention_load_balancing=False
            )
            if cp_size > 1 and is_striped:
                from qwen4_turbo.qwen4.qsa_cp import _StripedBlockPermute, get_striped_zigzag_perm

                st_unperm, st_reperm, st_sz = get_striped_zigzag_perm(qkvzba.shape[0], cp_size, qkvzba.device)
                qkvzba = _StripedBlockPermute.apply(qkvzba, st_unperm, st_reperm, st_sz)
            elif cp_size > 1 and not is_contiguous:
                thd_cp_a2a_idx, thd_cp_a2a_inv = _get_cached_thd_cp_a2a_perm(
                    gdn_common, packed_seq_params, cu_seqlens_q, cp_size, seq_len
                )
                qkvzba = _BijectiveIndexSelectDim0.apply(qkvzba, thd_cp_a2a_idx, thd_cp_a2a_inv)
        else:
            qkvzba = gdn_common.tensor_a2a_cp2hp(
                qkvzba,
                seq_dim=0,
                head_dim=-1,
                cp_group=cp_group,
                undo_attention_load_balancing=(not is_contiguous and not is_striped),
            )
            if cp_size > 1 and is_striped:
                from qwen4_turbo.qwen4.qsa_cp import _StripedBlockPermute, get_striped_zigzag_perm

                st_unperm, st_reperm, st_sz = get_striped_zigzag_perm(qkvzba.shape[0], cp_size, qkvzba.device)
                qkvzba = _StripedBlockPermute.apply(qkvzba, st_unperm, st_reperm, st_sz)
        return qkvzba, thd_cp_a2a_inv

    def fast_a2a_hp_to_cp(
        norm_out: Tensor,
        cp_size: int,
        cp_group,
        packed_seq_params,
        thd_cp_a2a_inv: Optional[Tensor],
    ):
        if not _gdn_cp_a2a_enabled:
            return orig_hp_to_cp(norm_out, cp_size, cp_group, packed_seq_params, thd_cp_a2a_inv)
        is_contiguous = _gdn_cp_partition_mode == "contiguous"
        is_striped = _gdn_cp_partition_mode == "striped_zigzag"
        is_thd = packed_seq_params is not None and packed_seq_params.qkv_format == "thd"
        if cp_size > 1 and (is_contiguous or is_striped) and not is_thd:
            raise NotImplementedError(
                f"cp_partition_mode={_gdn_cp_partition_mode!r} only supports packed THD (qkv_format='thd'); "
                "unpacked SBHD is unsupported in GDN CP A2A. Use cp_partition_mode='zigzag' for SBHD."
            )
        if is_thd:
            if cp_size > 1 and is_striped:
                from qwen4_turbo.qwen4.qsa_cp import _StripedBlockPermute, get_striped_zigzag_perm

                st_unperm, st_reperm, st_sz = get_striped_zigzag_perm(norm_out.shape[0], cp_size, norm_out.device)
                norm_out = _StripedBlockPermute.apply(norm_out, st_reperm, st_unperm, st_sz)
            elif cp_size > 1 and not is_contiguous:
                assert thd_cp_a2a_inv is not None
                fwd_idx = getattr(thd_cp_a2a_inv, "_qwen4_fwd_idx", None)
                if fwd_idx is not None:
                    norm_out = _BijectiveIndexSelectDim0.apply(norm_out, thd_cp_a2a_inv, fwd_idx)
                else:
                    norm_out = norm_out.index_select(0, thd_cp_a2a_inv)
            norm_out = gdn_common.tensor_a2a_hp2cp(
                norm_out, seq_dim=0, head_dim=-1, cp_group=cp_group, redo_attention_load_balancing=False
            )
        else:
            if cp_size > 1 and is_striped:
                from qwen4_turbo.qwen4.qsa_cp import _StripedBlockPermute, get_striped_zigzag_perm

                st_unperm, st_reperm, st_sz = get_striped_zigzag_perm(norm_out.shape[0], cp_size, norm_out.device)
                norm_out = _StripedBlockPermute.apply(norm_out, st_reperm, st_unperm, st_sz)
            norm_out = gdn_common.tensor_a2a_hp2cp(
                norm_out,
                seq_dim=0,
                head_dim=-1,
                cp_group=cp_group,
                redo_attention_load_balancing=(not is_contiguous and not is_striped),
            )
        return norm_out

    gdn_common.a2a_cp_to_hp = fast_a2a_cp_to_hp
    gdn_common.a2a_hp_to_cp = fast_a2a_hp_to_cp
    gdn_mod.a2a_cp_to_hp = fast_a2a_cp_to_hp
    gdn_mod.a2a_hp_to_cp = fast_a2a_hp_to_cp
    _gdn_cp_a2a_patched = True
    logger.info(
        "[qwen4-fused-ops] patched GDN CP A2A with fused BF16 bijective pack/unpack (mode=%s)",
        _gdn_cp_partition_mode,
    )
    return True


def apply_gdn_fused_ops(*, enabled: bool = True, cp_partition_mode: str = "zigzag") -> None:
    """Install model-agnostic GatedDeltaNet Triton norm+gate and bijective CP A2A hooks (idempotent)."""
    apply_gdn_fused_norm(enabled=enabled)
    apply_qwen4_bijective_gdn_a2a(enabled=enabled, cp_partition_mode=cp_partition_mode)


def apply_qwen4_fused_ops(
    *,
    fused_ops: bool = True,
    recompute_skip_layers: Union[str, Iterable[int]] = "",
    recompute_mlp_only_on_skip: bool = False,
    cp_partition_mode: str = "zigzag",
    gdn_zlocal_fp8_a2a: bool = False,
    gdn_fast_kernels: bool = True,
) -> None:
    """Install Qwen4 Triton fusions and selective recompute hooks (idempotent, updatable)."""
    from qwen4_turbo.qwen4.gdn_fast_kernels import (
        apply_qwen4_fast_gdn_kernels,
        apply_qwen4_gdn_recompute_state_reuse,
    )
    from qwen4_turbo.qwen4.gdn_zlocal_fp8 import apply_qwen4_gdn_zlocal_fp8_a2a

    apply_gdn_fused_ops(enabled=fused_ops, cp_partition_mode=cp_partition_mode)
    apply_qwen4_fused_gdn_norm(enabled=fused_ops)
    apply_qwen4_fused_gated_residual(enabled=fused_ops)
    apply_qwen4_selective_full_recompute(
        skip_layers=recompute_skip_layers,
        mlp_only_on_skip=recompute_mlp_only_on_skip,
    )
    apply_qwen4_gdn_recompute_state_reuse(enabled=bool(fused_ops and gdn_fast_kernels))
    apply_qwen4_fast_gdn_kernels(enabled=bool(fused_ops and gdn_fast_kernels))
    apply_qwen4_gdn_zlocal_fp8_a2a(
        enabled=bool(fused_ops and gdn_zlocal_fp8_a2a),
        cp_partition_mode=cp_partition_mode,
    )
