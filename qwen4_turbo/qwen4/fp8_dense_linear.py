"""Zero-VRAM Hopper SM90 single-pass delayed-amax FP8 E4M3 patch for large dense TELinear layers.

Accelerates large BF16 TP=1 dense projections (e.g. GDN in_proj/out_proj, QSA linear_qkv/linear_proj)
using fused 1D/2D Triton delayed-amax quantization + transpose and Hopper SM90 ``torch._scaled_mm``
(``use_fast_accum=True``), with zero persistent FP8 weight buffers and zero cross-rank amax sync.
"""

from __future__ import annotations

import logging
import os
import weakref
from typing import Optional

import torch
from torch import Tensor

from qwen4_turbo.registry import record
from qwen4_turbo.cuda_utils import is_hopper_or_newer

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except ImportError:  # pragma: no cover
    triton = None
    tl = None
    _HAVE_TRITON = False


from transformer_engine.pytorch.distributed_weight import is_distributed_weight


logger = logging.getLogger(__name__)

_PATCH_NAME = "fp8_dense_linear"
_PATCH_APPLIED = False
_FP8_DENSE_ENABLED = False
_LOGGED_MODULES: set[tuple[int, int, int]] = set()
_LOGGED_GTP_BYPASS = False

_FP8_E4M3_MAX = 448.0
_DELAYED_MARGIN = 1.125
_AMAX_DECAY = 0.95
_MIN_M = 4096
_MIN_WEIGHT_ELEMS = 8_000_000


if _HAVE_TRITON:

    @triton.jit
    def _absmax_1d_kernel(x_ptr, amax_ptr, N, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        val = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.atomic_max(amax_ptr, tl.max(tl.abs(val), axis=0))

    @triton.jit
    def _update_scale_and_reset_kernel(
        amax_ptr,
        hist_ptr,
        sc_out_ptr,
        MARGIN: tl.constexpr,
        DECAY: tl.constexpr,
    ):
        prev_amax = tl.load(amax_ptr)
        hist_amax = tl.load(hist_ptr)
        eff = tl.maximum(prev_amax, hist_amax * DECAY)
        eff = tl.where(eff > 1e-12, eff, 1e-12)
        sc = (eff * MARGIN) / 448.0
        tl.store(hist_ptr, eff)
        tl.store(sc_out_ptr, sc)
        tl.store(amax_ptr, 0.0)

    @triton.jit
    def _quant_1d_delayed_fp8_kernel(x_ptr, q_ptr, sc_ptr, amax_ptr, N, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        sc = tl.load(sc_ptr)
        inv_sc = 1.0 / sc
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.atomic_max(amax_ptr, tl.max(tl.abs(x), axis=0))
        q = tl.clamp(x * inv_sc, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(q_ptr + offs, q, mask=mask)

    @triton.jit
    def _quant_2d_trans_delayed_fp8_kernel(
        x_ptr,
        q_ptr,
        qt_ptr,
        sc_ptr,
        amax_ptr,
        M,
        K,
        BM: tl.constexpr,
        BK: tl.constexpr,
    ):
        pm = tl.program_id(0).to(tl.int64)
        pk = tl.program_id(1).to(tl.int64)
        sc = tl.load(sc_ptr)
        inv_sc = 1.0 / sc
        rm = pm * BM + tl.arange(0, BM)
        rk = pk * BK + tl.arange(0, BK)
        mask = (rm[:, None] < M) & (rk[None, :] < K)
        x = tl.load(x_ptr + rm[:, None] * K + rk[None, :], mask=mask, other=0.0).to(tl.float32)
        tl.atomic_max(amax_ptr, tl.max(tl.abs(x)))
        q = tl.clamp(x * inv_sc, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(q_ptr + rm[:, None] * K + rk[None, :], q, mask=mask)
        tl.store(qt_ptr + rk[:, None] * M + rm[None, :], tl.trans(q), mask=tl.trans(mask))


    @triton.jit
    def _quant_1d_fixed_fp8_kernel(x_ptr, q_ptr, sc_ptr, N, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        sc = tl.load(sc_ptr)
        inv_sc = 1.0 / sc
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        q = tl.clamp(x * inv_sc, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(q_ptr + offs, q, mask=mask)

    @triton.jit
    def _quant_2d_trans_fixed_fp8_kernel(
        x_ptr,
        q_ptr,
        qt_ptr,
        sc_ptr,
        M,
        K,
        BM: tl.constexpr,
        BK: tl.constexpr,
    ):
        pm = tl.program_id(0).to(tl.int64)
        pk = tl.program_id(1).to(tl.int64)
        sc = tl.load(sc_ptr)
        inv_sc = 1.0 / sc
        rm = pm * BM + tl.arange(0, BM)
        rk = pk * BK + tl.arange(0, BK)
        mask = (rm[:, None] < M) & (rk[None, :] < K)
        x = tl.load(x_ptr + rm[:, None] * K + rk[None, :], mask=mask, other=0.0).to(tl.float32)
        q = tl.clamp(x * inv_sc, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(q_ptr + rm[:, None] * K + rk[None, :], q, mask=mask)
        tl.store(qt_ptr + rk[:, None] * M + rm[None, :], tl.trans(q), mask=tl.trans(mask))


class _OperandScaleState:
    """Per-operand GPU-resident delayed-amax state (8 bytes persistent VRAM)."""

    __slots__ = ("amax", "hist", "initialized", "last_scale")

    def __init__(self, device: torch.device):
        self.amax = torch.zeros((1,), dtype=torch.float32, device=device)
        self.hist = torch.zeros((1,), dtype=torch.float32, device=device)
        self.initialized = False
        self.last_scale: Optional[Tensor] = None

    def next_scale(self, x_2d: Tensor) -> Tensor:
        if self.amax.device != x_2d.device:
            self.amax = torch.zeros((1,), dtype=torch.float32, device=x_2d.device)
            self.hist = torch.zeros((1,), dtype=torch.float32, device=x_2d.device)
            self.initialized = False
            self.last_scale = None
        if not self.initialized:
            n = x_2d.numel()
            self.amax.zero_()
            if n > 0:
                _absmax_1d_kernel[(triton.cdiv(n, 4096),)](
                    x_2d.view(-1), self.amax, n, BLOCK=4096, num_warps=8
                )
            self.initialized = True
        sc = torch.empty((1,), dtype=torch.float32, device=x_2d.device)
        _update_scale_and_reset_kernel[(1,)](
            self.amax,
            self.hist,
            sc,
            MARGIN=_DELAYED_MARGIN,
            DECAY=_AMAX_DECAY,
            num_warps=1,
        )
        self.last_scale = sc
        return sc


class _ModuleFP8State:
    __slots__ = ("x", "w", "dy")

    def __init__(self, device: torch.device):
        self.x = _OperandScaleState(device)
        self.w = _OperandScaleState(device)
        self.dy = _OperandScaleState(device)


def _quant_1d_delayed(x_2d: Tensor, op_state: _OperandScaleState) -> tuple[Tensor, Tensor]:
    sc = op_state.next_scale(x_2d)
    q = torch.empty(x_2d.shape, dtype=torch.float8_e4m3fn, device=x_2d.device)
    n = x_2d.numel()
    _quant_1d_delayed_fp8_kernel[(triton.cdiv(n, 4096),)](
        x_2d.view(-1), q.view(-1), sc, op_state.amax, n, BLOCK=4096, num_warps=8
    )
    return q, sc


def _quant_2d_delayed(x_2d: Tensor, op_state: _OperandScaleState) -> tuple[Tensor, Tensor, Tensor]:
    sc = op_state.next_scale(x_2d)
    m, k = x_2d.shape
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x_2d.device)
    qt = torch.empty((k, m), dtype=torch.float8_e4m3fn, device=x_2d.device)
    bm, bk = 64, 128
    _quant_2d_trans_delayed_fp8_kernel[(triton.cdiv(m, bm), triton.cdiv(k, bk))](
        x_2d, q, qt, sc, op_state.amax, m, k, BM=bm, BK=bk, num_warps=4
    )
    return q, qt, sc


def _quant_1d_fixed(x_2d: Tensor, sc: Tensor) -> tuple[Tensor, Tensor]:
    q = torch.empty(x_2d.shape, dtype=torch.float8_e4m3fn, device=x_2d.device)
    n = x_2d.numel()
    _quant_1d_fixed_fp8_kernel[(triton.cdiv(n, 4096),)](
        x_2d.view(-1), q.view(-1), sc, n, BLOCK=4096, num_warps=8
    )
    return q, sc


def _quant_2d_fixed(x_2d: Tensor, sc: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    m, k = x_2d.shape
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x_2d.device)
    qt = torch.empty((k, m), dtype=torch.float8_e4m3fn, device=x_2d.device)
    bm, bk = 64, 128
    _quant_2d_trans_fixed_fp8_kernel[(triton.cdiv(m, bm), triton.cdiv(k, bk))](
        x_2d, q, qt, sc, m, k, BM=bm, BK=bk, num_warps=4
    )
    return q, qt, sc


def _ensure_checkpoint_scale_tracking() -> None:
    try:
        from qwen4_turbo.qwen4 import qsa_cp

        qsa_cp._patch_checkpoint_function()
    except Exception:
        pass


def _get_ckpt_state():
    try:
        from qwen4_turbo.qwen4 import qsa_cp

        return qsa_cp.get_ckpt_state()
    except Exception:
        return None


def _is_in_recompute() -> bool:
    try:
        from megatron.core.tensor_parallel.random import is_checkpointing

        return bool(is_checkpointing())
    except Exception:
        return False


def _fp8_forward_nograd(x_2d: Tensor, weight: Tensor, state: _ModuleFP8State) -> tuple[Tensor, Tensor, Tensor]:
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    qx, sx = _quant_1d_delayed(x_2d, state.x)
    qw, sw = _quant_1d_delayed(w_c, state.w)
    out = torch._scaled_mm(
        qx,
        qw.t(),
        scale_a=sx,
        scale_b=sw,
        out_dtype=torch.bfloat16,
        use_fast_accum=True,
    )
    return out, sx, sw


def _fp8_forward_nograd_fixed(x_2d: Tensor, weight: Tensor, fixed_sx: Tensor, fixed_sw: Tensor) -> Tensor:
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    qx, sx = _quant_1d_fixed(x_2d, fixed_sx)
    qw, sw = _quant_1d_fixed(w_c, fixed_sw)
    return torch._scaled_mm(
        qx,
        qw.t(),
        scale_a=sx,
        scale_b=sw,
        out_dtype=torch.bfloat16,
        use_fast_accum=True,
    )


class _FP8DelayedLinearFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_2d: Tensor,
        weight: Tensor,
        state: _ModuleFP8State,
        fixed_sx: Optional[Tensor] = None,
        fixed_sw: Optional[Tensor] = None,
    ) -> Tensor:
        w_c = weight if weight.is_contiguous() else weight.contiguous()
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]

        if fixed_sx is not None:
            if need_dw:
                qx, qxt, sx = _quant_2d_fixed(x_2d, fixed_sx)
            else:
                qx, sx = _quant_1d_fixed(x_2d, fixed_sx)
                qxt = None
        else:
            if need_dw:
                qx, qxt, sx = _quant_2d_delayed(x_2d, state.x)
            else:
                qx, sx = _quant_1d_delayed(x_2d, state.x)
                qxt = None

        if fixed_sw is not None:
            if need_dx:
                qw, qwt, sw = _quant_2d_fixed(w_c, fixed_sw)
            else:
                qw, sw = _quant_1d_fixed(w_c, fixed_sw)
                qwt = None
        else:
            if need_dx:
                qw, qwt, sw = _quant_2d_delayed(w_c, state.w)
            else:
                qw, sw = _quant_1d_delayed(w_c, state.w)
                qwt = None

        out = torch._scaled_mm(
            qx,
            qw.t(),
            scale_a=sx,
            scale_b=sw,
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
        )
        del qx, qw
        ctx.save_for_backward(qxt, qwt, sx, sw)
        ctx.state = state
        ctx.weight_ref = weakref.ref(weight) if need_dw else None
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        qxt, qwt, sx, sw = ctx.saved_tensors
        state: _ModuleFP8State = ctx.state
        weight_ref = ctx.weight_ref
        ctx.weight_ref = None
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        if not need_dx and not need_dw:
            return None, None, None, None, None

        dy_2d = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        if need_dx and need_dw:
            qdy, qdyt, sdy = _quant_2d_delayed(dy_2d, state.dy)
        elif need_dx:
            qdy, sdy = _quant_1d_delayed(dy_2d, state.dy)
            qdyt = None
        else:
            _, qdyt, sdy = _quant_2d_delayed(dy_2d, state.dy)
            qdy = None

        dx = None
        if need_dx:
            dx = torch._scaled_mm(
                qdy,
                qwt.t(),
                scale_a=sdy,
                scale_b=sw,
                out_dtype=torch.bfloat16,
                use_fast_accum=True,
            )
            del qdy

        dw = None
        if need_dw:
            dw = torch._scaled_mm(
                qdyt,
                qxt.t(),
                scale_a=sdy,
                scale_b=sx,
                out_dtype=torch.bfloat16,
                use_fast_accum=True,
            )
            del qdyt
            # Ensure Megatron DDP's backward post-hook accumulates `dw` into `main_grad`
            # even if an earlier microbatch in the same step took the TE fallback (which
            # sets `grad_added_to_main_grad = True` under gradient_accumulation_fusion).
            w_obj = weight_ref() if weight_ref is not None else None
            if w_obj is not None and hasattr(w_obj, "grad_added_to_main_grad"):
                w_obj.grad_added_to_main_grad = False

        return dx, dw, None, None, None


def _can_use_fp8_dense_linear(module, x: Tensor) -> bool:
    global _LOGGED_GTP_BYPASS
    if not _FP8_DENSE_ENABLED or os.environ.get("DISABLE_FP8_DENSE_LINEAR") == "1":
        return False
    if not module.training:
        return False
    cfg = getattr(module, "config", None)
    if cfg is None:
        return False
    if (
        getattr(cfg, "deterministic_mode", False)
        or getattr(cfg, "fp8", None)
        or getattr(cfg, "fp4", None)
        or getattr(cfg, "delay_wgrad_compute", False)
        or getattr(module, "te_quant_params", None) is not None
    ):
        return False
    if getattr(module, "tp_size", 1) != 1 or getattr(module, "sequence_parallel", False):
        return False
    if getattr(module, "is_expert", False):
        return False
    bias = getattr(module, "bias", None)
    if bias is not None and bias.numel() > 0:
        return False
    weight = getattr(module, "weight", None)
    if weight is None or getattr(weight, "zero_out_wgrad", False):
        return False
    if is_distributed_weight(weight):
        if not _LOGGED_GTP_BYPASS:
            _LOGGED_GTP_BYPASS = True
            logger.info(
                "[fp8_dense_linear] GTP-sharded TELinear weight detected; bypassing to TE orig_forward "
                "to preserve DistributedWeight prefetch/RS chain"
            )
        return False
    if not x.is_cuda or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return False
    if not is_hopper_or_newer(x.device):
        return False
    n, k = weight.shape
    if (k & 63) != 0 or (n & 63) != 0 or (k * n) < _MIN_WEIGHT_ELEMS:
        return False
    m = x.numel() // k
    if m < _MIN_M or (m & 15) != 0:
        return False
    return True


def apply_fp8_dense_linear(enabled: bool = False) -> bool:
    """Opt-in patch for TELinear.forward: single-pass delayed-amax FP8 on large TP=1 projections.

    Idempotent and updatable. Disabled by default so non-opted-in models are never modified.
    """
    global _PATCH_APPLIED, _FP8_DENSE_ENABLED
    if os.environ.get("DISABLE_FP8_DENSE_LINEAR") == "1":
        _FP8_DENSE_ENABLED = False
        record(_PATCH_NAME, skipped="disabled via DISABLE_FP8_DENSE_LINEAR=1")
        return False
    _FP8_DENSE_ENABLED = bool(enabled)
    if not _FP8_DENSE_ENABLED:
        return False
    if _PATCH_APPLIED:
        _ensure_checkpoint_scale_tracking()
        return True
    if not _HAVE_TRITON:
        _FP8_DENSE_ENABLED = False
        record(_PATCH_NAME, skipped="triton not available")
        return False
    if not hasattr(torch, "_scaled_mm"):
        _FP8_DENSE_ENABLED = False
        record(_PATCH_NAME, skipped="torch._scaled_mm not available")
        return False

    try:
        from megatron.core.extensions.transformer_engine import TELinear
    except Exception as exc:  # pragma: no cover
        _FP8_DENSE_ENABLED = False
        record(_PATCH_NAME, skipped=f"import failed: {exc}")
        return False

    orig_forward = TELinear.forward

    def fp8_te_linear_forward(self, x: Tensor) -> tuple[Tensor, Optional[Tensor]]:
        if not _can_use_fp8_dense_linear(self, x):
            return orig_forward(self, x)

        weight = self.weight
        n, k = weight.shape
        x_shape = x.shape
        x_2d = x.reshape(-1, k)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()

        state = getattr(self, "_fp8_dense_state", None)
        if state is None:
            state = _ModuleFP8State(x_2d.device)
            self._fp8_dense_state = state

        shape_key = (x_2d.shape[0], k, n)
        if shape_key not in _LOGGED_MODULES:
            _LOGGED_MODULES.add(shape_key)
            logger.info(
                "[fp8_dense_linear] ACTIVE: M=%d K=%d N=%d (single-pass delayed-amax FP8 E4M3 _scaled_mm)",
                x_2d.shape[0],
                k,
                n,
            )

        ckpt_state = _get_ckpt_state()
        if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
            fixed_sx = None
            fixed_sw = None
            if ckpt_state is not None and ckpt_state[0] == "bwd":
                scale_cache = getattr(ckpt_state[1], "_fp8_dense_scales", None)
                if scale_cache is not None:
                    saved_q = scale_cache.get(id(self))
                    if saved_q:
                        fixed_sx, fixed_sw = saved_q.pop(0)
            elif ckpt_state is None and _is_in_recompute() and state.x.last_scale is not None and state.w.last_scale is not None:
                fixed_sx = state.x.last_scale
                fixed_sw = state.w.last_scale
            out_2d = _FP8DelayedLinearFunc.apply(x_2d, weight, state, fixed_sx, fixed_sw)
        elif ckpt_state is not None and ckpt_state[0] == "fwd":
            out_2d, sx, sw = _fp8_forward_nograd(x_2d, weight, state)
            scale_cache = getattr(ckpt_state[1], "_fp8_dense_scales", None)
            if scale_cache is not None:
                scale_cache.setdefault(id(self), []).append((sx, sw))
        elif torch.is_grad_enabled() and ckpt_state is not None and ckpt_state[0] == "bwd":
            # Frozen layer (neither x nor weight requires grad) inside CheckpointFunction recompute:
            # pop and reuse the saved forward scale so recompute matches forward bit-for-bit and
            # FIFO order stays aligned for any subsequent call to the same shared module.
            scale_cache = getattr(ckpt_state[1], "_fp8_dense_scales", None)
            saved_q = scale_cache.get(id(self)) if scale_cache is not None else None
            if saved_q:
                fixed_sx, fixed_sw = saved_q.pop(0)
                out_2d = _fp8_forward_nograd_fixed(x_2d, weight, fixed_sx, fixed_sw)
            else:
                return orig_forward(self, x)
        else:
            # Outside CheckpointFunction with grad disabled (or frozen inputs/weights),
            # fall back to orig_forward so eval/no_grad never mutates delayed-amax history.
            return orig_forward(self, x)

        self.is_first_microbatch = False
        return out_2d.reshape(*x_shape[:-1], n), None

    _ensure_checkpoint_scale_tracking()
    TELinear.forward = fp8_te_linear_forward
    _PATCH_APPLIED = True
    record(_PATCH_NAME, bound=["TELinear.forward"])
    return True
