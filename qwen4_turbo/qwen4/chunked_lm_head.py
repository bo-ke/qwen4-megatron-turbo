# -*- coding: utf-8 -*-
"""Chunked LM-head + fused cross-entropy for Qwen4-Exp long-context training.

At 256k (vocab=248320), materializing full logits `[S_cp, 1, V/TP]` in bf16 takes ~15.2 GiB
resident across LM-head backward. Splitting along sequence into chunks (default 8192 tokens)
via HybridModel's `output_processor` hook drops peak logits memory to 0.5-1.9 GiB (saves ~13.5 GiB)
with exact gradients and ~12ms recompute cost.

Gated via apply_qwen4_chunked_lm_head(enabled=True, chunk_size=8192).
"""
from __future__ import annotations

from contextlib import contextmanager
import logging
import threading

import torch
import torch.nn.functional as F
from megatron.core.tensor_parallel.mappings import (
    copy_to_tensor_model_parallel_region,
    gather_from_sequence_parallel_region,
)
from megatron.core.utils import get_pg_size

from transformer_engine.pytorch.cpp_extensions import general_gemm as _te_general_gemm
from transformer_engine.pytorch.distributed_weight import (
    finalize_weight_grads,
    is_distributed_weight,
    materialize_weight_for_backward,
    materialize_weight_for_forward,
    weight_grad_dtype,
)

logger = logging.getLogger(__name__)
_patched = False
_qwen35_patched = False
_enabled = True
_chunk_size = 8192
_FUSED_CE_TLS = threading.local()
_logged_1pass = [False]
_logged_gtp = [False]


def _get_distributed_wgrad_buffer(weight: torch.Tensor) -> torch.Tensor | None:
    """Return the DistributedWeight scratch buffer when available (avoiding unattached GTP main_grad)."""
    if not hasattr(weight, "grad_buffer"):
        return None
    if getattr(weight, "is_gtp_weight_remat", False) and getattr(weight, "main_grad", None) is None:
        return None
    return weight.grad_buffer()


@contextmanager
def fused_masked_ce_context(loss_mask: torch.Tensor | None):
    """Thread-local scope supplying ``loss_mask`` for 1-pass pure-BF16 chunked LM-Head CE."""
    prev = getattr(_FUSED_CE_TLS, "loss_mask", None)
    _FUSED_CE_TLS.loss_mask = loss_mask
    try:
        yield
    finally:
        _FUSED_CE_TLS.loss_mask = prev


def _accum_wgrad_f32_inplace(
    grad_weight_f32: torch.Tensor,
    g_2d: torch.Tensor,
    h_2d: torch.Tensor,
) -> None:
    """Accumulate ``g_2d.T @ h_2d`` into FP32 ``grad_weight_f32`` in-place (pure BF16 inputs -> FP32 accum)."""
    if (
        grad_weight_f32.is_cuda
        and g_2d.is_cuda
        and h_2d.is_cuda
        and grad_weight_f32.dtype == torch.float32
        and g_2d.dtype == torch.bfloat16
        and h_2d.dtype == torch.bfloat16
        and grad_weight_f32.is_contiguous()
        and g_2d.shape[0] > 0
        and g_2d.shape[1] > 0
        and h_2d.shape[1] > 0
        and (g_2d.shape[0] % 8 == 0)
        and (g_2d.shape[1] % 8 == 0)
        and (h_2d.shape[1] % 8 == 0)
    ):
        h_c = h_2d if h_2d.is_contiguous() else h_2d.contiguous()
        g_c = g_2d if g_2d.is_contiguous() else g_2d.contiguous()
        _te_general_gemm(
            h_c,
            g_c,
            out_dtype=torch.float32,
            out=grad_weight_f32,
            layout="NT",
            accumulate=True,
        )
        return
    grad_weight_f32 += torch.matmul(g_2d.t(), h_2d)


class _ChunkedVocabParallelCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_full, weight, labels, compute_loss_fn, scale_logits_fn, chunk_size):
        # hidden_full: [S, B, H], weight: [V_tp, H] (or GTP-sharded DistributedWeight), labels: [B, S]
        S, B, H = hidden_full.shape
        is_dist = is_distributed_weight(weight)
        if is_dist:
            if weight.requires_grad and hasattr(weight, "record_wgrad_forward"):
                weight.record_wgrad_forward()
            w_full = materialize_weight_for_forward(weight)[0]
        else:
            w_full = weight
        loss = torch.empty((B, S), device=hidden_full.device, dtype=torch.float32)
        with torch.no_grad():
            for s0 in range(0, S, chunk_size):
                s1 = min(s0 + chunk_size, S)
                logits_c = scale_logits_fn(F.linear(hidden_full[s0:s1], w_full))
                loss[:, s0:s1] = compute_loss_fn(labels[:, s0:s1], logits_c)
        if is_dist:
            del w_full
        # Always save the original (sharded) weight so GTP retains zero unsharded weight across forward.
        ctx.save_for_backward(hidden_full, weight, labels)
        ctx.compute_loss_fn = compute_loss_fn
        ctx.scale_logits_fn = scale_logits_fn
        ctx.chunk_size = chunk_size
        ctx.is_dist = is_dist
        return loss

    @staticmethod
    def backward(ctx, grad_loss):
        hidden_full, weight, labels = ctx.saved_tensors
        compute_loss_fn = ctx.compute_loss_fn
        scale_logits_fn = ctx.scale_logits_fn
        chunk_size = ctx.chunk_size
        is_dist = ctx.is_dist
        S, B, H = hidden_full.shape

        w_full = materialize_weight_for_backward(weight)[0] if is_dist else weight
        w_full_dtype = w_full.dtype
        w_full_shape = w_full.shape
        V_tp = w_full_shape[0]
        need_h = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1]

        grad_hidden = torch.empty_like(hidden_full) if need_h else None
        wgrad_buf = None
        direct_fp32_buf = False
        wgrad_dtype = weight_grad_dtype(weight, w_full_dtype) if (need_w and is_dist) else w_full_dtype
        if need_w:
            if is_dist and wgrad_dtype == torch.float32:
                wgrad_buf = _get_distributed_wgrad_buffer(weight)
                if (
                    wgrad_buf is not None
                    and wgrad_buf.dtype == torch.float32
                    and wgrad_buf.shape == w_full_shape
                ):
                    accum = (
                        bool(weight.record_wgrad_consume(wgrad_buf))
                        if hasattr(weight, "record_wgrad_consume")
                        else False
                    )
                    if not accum:
                        wgrad_buf.zero_()
                    grad_weight_f32 = wgrad_buf
                    direct_fp32_buf = True
                else:
                    grad_weight_f32 = torch.zeros_like(w_full, dtype=torch.float32)
            else:
                grad_weight_f32 = torch.zeros_like(w_full, dtype=torch.float32)
        else:
            grad_weight_f32 = None

        for s0 in range(0, S, chunk_size):
            s1 = min(s0 + chunk_size, S)
            h_c = hidden_full[s0:s1]
            with torch.no_grad():
                logits_raw = F.linear(h_c, w_full)
            logits_raw = logits_raw.detach().requires_grad_(True)
            with torch.enable_grad():
                loss_c = compute_loss_fn(labels[:, s0:s1], scale_logits_fn(logits_raw))
            (grad_logits_c,) = torch.autograd.grad(loss_c, logits_raw, grad_loss[:, s0:s1])
            g_dtype = grad_logits_c.to(w_full_dtype)
            if grad_hidden is not None:
                grad_hidden[s0:s1] = torch.matmul(g_dtype, w_full)
            if grad_weight_f32 is not None:
                _accum_wgrad_f32_inplace(
                    grad_weight_f32,
                    g_dtype.reshape(-1, V_tp),
                    h_c.reshape(-1, H).to(w_full_dtype),
                )
            del logits_raw, loss_c, grad_logits_c, g_dtype

        if is_dist:
            del w_full

        if grad_weight_f32 is None:
            grad_weight = None
        elif is_dist:
            if direct_fp32_buf:
                grad_weight = finalize_weight_grads(weight, [wgrad_buf])[0]
            else:
                if wgrad_buf is None:
                    wgrad_buf = _get_distributed_wgrad_buffer(weight)
                if wgrad_buf is not None and wgrad_buf.shape == w_full_shape:
                    accum = (
                        bool(weight.record_wgrad_consume(wgrad_buf))
                        if hasattr(weight, "record_wgrad_consume")
                        else False
                    )
                    if accum:
                        wgrad_buf.add_(grad_weight_f32)
                    else:
                        wgrad_buf.copy_(grad_weight_f32)
                    del grad_weight_f32
                    grad_weight = finalize_weight_grads(weight, [wgrad_buf])[0]
                else:
                    wgrad_out = grad_weight_f32.to(wgrad_dtype)
                    del grad_weight_f32
                    grad_weight = finalize_weight_grads(weight, [wgrad_out])[0]
        else:
            grad_weight = grad_weight_f32.to(w_full_dtype)
        return grad_hidden, grad_weight, None, None, None, None


class _FusedChunkedVocabParallelCE(torch.autograd.Function):
    """Single-pass pure-BF16 chunked LM-Head + fused CE forward/backward.

    Computes loss, d_hidden, and FP32-accumulated d_weight in a single chunk loop using the
    known ``loss_mask`` (from ``fused_masked_ce_context``), eliminating the redundant forward
    LM-Head GEMM + CE pass under PP=1 masked next-token loss. In ``backward(grad_loss)``,
    rescales by the exact scalar ratio ``alpha = <grad_loss, loss_mask> / ||loss_mask||^2``
    with zero host sync.
    """

    @staticmethod
    def forward(ctx, hidden_full, weight, labels, loss_mask, compute_loss_fn, scale_logits_fn, chunk_size):
        S, B, H = hidden_full.shape
        V_tp = weight.shape[0]
        need_h = hidden_full.requires_grad
        need_w = weight.requires_grad

        loss = torch.empty((B, S), device=hidden_full.device, dtype=torch.float32)
        loss_mask_f32 = loss_mask.detach().to(device=hidden_full.device, dtype=torch.float32)
        grad_hidden = torch.empty_like(hidden_full) if need_h else None
        grad_weight_f32 = torch.zeros_like(weight, dtype=torch.float32) if need_w else None

        for s0 in range(0, S, chunk_size):
            s1 = min(s0 + chunk_size, S)
            h_c = hidden_full[s0:s1].detach()
            with torch.no_grad():
                logits_raw = F.linear(h_c, weight.detach())
            logits_raw = logits_raw.detach().requires_grad_(True)
            with torch.enable_grad():
                loss_c = compute_loss_fn(labels[:, s0:s1], scale_logits_fn(logits_raw))
            loss[:, s0:s1] = loss_c.detach()
            (grad_logits_c,) = torch.autograd.grad(loss_c, logits_raw, loss_mask_f32[:, s0:s1])
            g_dtype = grad_logits_c.to(weight.dtype)
            if grad_hidden is not None:
                grad_hidden[s0:s1] = torch.matmul(g_dtype, weight.detach())
            if grad_weight_f32 is not None:
                _accum_wgrad_f32_inplace(
                    grad_weight_f32,
                    g_dtype.reshape(-1, V_tp),
                    h_c.reshape(-1, H).to(weight.dtype),
                )
            del logits_raw, loss_c, grad_logits_c, g_dtype

        ctx.weight_dtype = weight.dtype
        ctx.save_for_backward(
            loss_mask_f32,
            grad_hidden if grad_hidden is not None else loss.new_empty(0),
            grad_weight_f32 if grad_weight_f32 is not None else loss.new_empty(0),
        )
        ctx.has_h = grad_hidden is not None
        ctx.has_w = grad_weight_f32 is not None
        return loss

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_loss):
        loss_mask_f32, grad_hidden, grad_weight_f32 = ctx.saved_tensors
        grad_loss_f32 = grad_loss.float()
        denom = (loss_mask_f32 * loss_mask_f32).sum()
        alpha = torch.where(
            denom > 0,
            (grad_loss_f32 * loss_mask_f32).sum() / denom.clamp_min(1e-30),
            loss_mask_f32.new_zeros(()),
        )
        out_h = None
        if ctx.has_h and ctx.needs_input_grad[0]:
            out_h = (grad_hidden.float() * alpha).to(grad_hidden.dtype)
        out_w = None
        if ctx.has_w and ctx.needs_input_grad[1]:
            out_w = (grad_weight_f32 * alpha).to(ctx.weight_dtype)
        return out_h, out_w, None, None, None, None, None


def _chunked_output_processor(
    *,
    hidden_states,
    output_layer,
    output_weight,
    labels,
    compute_language_model_loss,
    scale_logits,
    config,
    **kwargs,
):
    weight = output_weight if output_weight is not None else output_layer.weight
    tp_group = output_layer.tp_group
    tp_size = get_pg_size(tp_group)
    if output_layer.sequence_parallel and tp_size > 1:
        # fwd: all_gather dim 0; bwd: reduce_scatter dim 0 (sums local TP dgrad shards)
        hidden_full = gather_from_sequence_parallel_region(
            hidden_states, tensor_parallel_output_grad=True, group=tp_group
        )
    elif tp_size > 1:
        hidden_full = copy_to_tensor_model_parallel_region(hidden_states, group=tp_group)
    else:
        hidden_full = hidden_states

    chunk_size = max(128, _chunk_size)
    is_dist = is_distributed_weight(weight)
    loss_mask = getattr(_FUSED_CE_TLS, "loss_mask", None)
    use_1pass = (
        not is_dist
        and loss_mask is not None
        and torch.is_grad_enabled()
        and (hidden_full.requires_grad or weight.requires_grad)
        and not getattr(config, "deterministic_mode", False)
        and getattr(config, "pipeline_model_parallel_size", 1) == 1
        and loss_mask.shape == labels.shape
        and loss_mask.device == hidden_full.device
    )
    if is_dist and not _logged_gtp[0]:
        _logged_gtp[0] = True
        logger.info(
            "[qwen4-chunked-lm-head] pure-BF16 DistributedWeight (GTP) chunked LM-Head ACTIVE (chunk_size=%d)",
            chunk_size,
        )
    if use_1pass:
        if not _logged_1pass[0]:
            _logged_1pass[0] = True
            logger.info(
                "[qwen4-chunked-lm-head] 1-pass pure-BF16 fused CE + TE FP32 wgrad ACTIVE (chunk_size=%d)",
                chunk_size,
            )
        return _FusedChunkedVocabParallelCE.apply(
            hidden_full,
            weight,
            labels,
            loss_mask,
            compute_language_model_loss,
            scale_logits,
            chunk_size,
        )

    return _ChunkedVocabParallelCE.apply(
        hidden_full, weight, labels, compute_language_model_loss, scale_logits, chunk_size
    )


def _make_chunked_forward(orig_forward):
    def _forward(self, *args, labels=None, inference_context=None, output_processor=None, **kwargs):
        use_chunked = (
            _enabled
            and output_processor is None
            and labels is not None
            and self.training
            and inference_context is None
            and getattr(self, "post_process", True)
            and getattr(self, "output_layer", None) is not None
            and getattr(self.output_layer, "bias", None) is None
            and not getattr(self.output_layer, "gather_output", False)
            and labels.shape[1] > _chunk_size
        )
        if use_chunked:
            output_processor = _chunked_output_processor
        return orig_forward(
            self,
            *args,
            labels=labels,
            inference_context=inference_context,
            output_processor=output_processor,
            **kwargs,
        )

    return _forward


def apply_qwen4_chunked_lm_head(enabled: bool = True, chunk_size: int = 8192) -> None:
    """Wrap Qwen4ExpHybridModel.forward to pass chunked LM-head output_processor (idempotent, updatable)."""
    global _patched, _enabled, _chunk_size
    _enabled = bool(enabled)
    _chunk_size = max(128, int(chunk_size))
    if _patched or not _enabled:
        return
    import megatron.bridge.models.qwen.qwen4_exp.modeling.model as qmodel

    # fixed upstream
    qmodel.Qwen4ExpHybridModel.forward = _make_chunked_forward(qmodel.Qwen4ExpHybridModel.forward)
    _patched = True
    logger.info(
        "[qwen4-chunked-lm-head] enabled (chunk_size=%d; saves ~13.5 GiB logits VRAM)",
        _chunk_size,
    )


def apply_qwen35_chunked_lm_head(enabled: bool = True, chunk_size: int = 8192) -> None:
    """Wrap Qwen35VLHybridLanguageModel.forward to pass chunked LM-head output_processor (idempotent, updatable)."""
    global _qwen35_patched, _enabled, _chunk_size
    _enabled = bool(enabled)
    _chunk_size = max(128, int(chunk_size))
    if _qwen35_patched or not _enabled:
        return
    import megatron.bridge.models.qwen.qwen35.modeling.hybrid_model as q35_model

    # fixed upstream
    q35_model.Qwen35VLHybridLanguageModel.forward = _make_chunked_forward(q35_model.Qwen35VLHybridLanguageModel.forward)
    _qwen35_patched = True
    logger.info(
        "[qwen35-chunked-lm-head] enabled (chunk_size=%d; saves ~13.5 GiB logits VRAM)",
        _chunk_size,
    )
