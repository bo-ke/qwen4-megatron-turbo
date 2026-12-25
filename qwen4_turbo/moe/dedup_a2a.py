"""EP-rank deduplicated MoE All-to-All token dispatcher for Megatron-Core.

When `num_local_experts > 1` (e.g., Qwen4-35B-A3B: 256 experts, EP=8 -> 32 local experts,
top-8 routing), a token frequently routes to multiple experts residing on the same EP rank.
Stock `MoEAlltoAllTokenDispatcher` expands tokens by `top_k` BEFORE All-to-All, sending
duplicate copies of the same hidden state to the same destination EP rank (8.0x token volume)
and then paying for 256-expert `make_row_id_map`, `make_chunk_sort_map`, and two passes of
`sort_chunks_by_idxs` on the full `T * top_k` buffer.

Under uniform routing (EP=8, top_k=8), each token visits on average only
`8 * (1 - (7/8)^8) = 5.25` distinct EP ranks — a 34.4% reduction in All-to-All payload in
both dispatch and combine (forward, recompute, and backward), and even higher under skewed
routing.

This patch monkey-patches `MoEAlltoAllTokenDispatcher` (for `ep_size > 1`, `tp_size == 1`,
`2 <= num_local_experts <= 32`, dropless, non-CUDA-graph) to:
1. Compress per-(token, rank) local expert assignments into a `uint32` bitmask on the sender,
   gather each unique `(token, dst_rank)` once (`~5.25 * T` rows instead of `8 * T`), and
   pack active router probabilities in ascending `(dst_rank, token, local_expert)` order.
2. Dispatch unique hidden states (~34.4% smaller NCCL All-to-All), `int32` bitmasks (~0.7 MB),
   and active probabilities (~0.5 MB).
3. On the receiver, build direct local-expert-sorted gather/reduce tables from the `uint32`
   bitmask in two coalesced Triton passes, completely eliminating 256-column `make_row_id_map`,
   `make_chunk_sort_map`, and both `sort_chunks_by_idxs` passes.
4. Locally reduce expert outputs per received unique token BEFORE combine All-to-All (again
   cutting combine NVLink traffic by ~34.4%), then reduce across visited EP ranks on the sender
   with zero atomics and exact FP32 accumulation.

Mathematically equivalent to stock `MoEAlltoAllTokenDispatcher` in BF16 mode.
On Ada/Hopper+ GPUs (`sm89+`), optional 1x128 block-scaled FP8 E4M3 All-to-All payload
quantization halves NVLink traffic (lossy; opt-in via ``apply_dedup_moe_a2a(enabled=True,
fp8_a2a=True)``). Both BF16 dedup and FP8 A2A are opt-in and disabled by default globally.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist

from qwen4_turbo.registry import record
from qwen4_turbo.cuda_utils import is_ada_or_newer, numa_pin_scope

logger = logging.getLogger(__name__)

_PATCH_NAME = "dedup_moe_a2a"
_PATCH_APPLIED = False
_DEDUP_ENABLED = False
_FP8_A2A_ENABLED = False
_FP8_BLOCK_SIZE = 128
_FP8_E4M3_MAX = 448.0
_FP8_MIN_AMAX = 1e-30


@dataclass(slots=True)
class DedupSonicMeta:
    """Typed handshake passed from dedup_a2a to SonicExpertsForward for zero-gather execution."""

    exp_src_m: torch.Tensor
    recv_dst_slots: torch.Tensor
    m_recv: int
    max_local_k: int
    fp8_a2a_h: int = 0
    skip_fc2_combine: bool = False
    embed_mask: bool = False
    reverse_experts: bool = False
    exp_src_p: Optional[torch.Tensor] = None
    bwd_box: Optional["_DedupBwdA2ABox"] = None
    cu_seqlens_gpu: Optional[torch.Tensor] = None


class _DedupBwdA2ABox:
    """Async backward A2A coordinator enabling SonicMoE dw2/dw1 overlap with dx & grad_probs A2A."""

    __slots__ = (
        "ep_group",
        "input_splits",
        "output_splits",
        "probs_in_splits",
        "probs_out_splits",
        "dx_handle",
        "dx_recv",
        "dx_send_ref",
        "probs_handle",
        "probs_recv",
        "probs_send_ref",
        "probs_launched",
    )

    def __init__(self, ep_group, input_splits, output_splits, probs_in_splits, probs_out_splits):
        self.ep_group = ep_group
        self.input_splits = input_splits
        self.output_splits = output_splits
        self.probs_in_splits = probs_in_splits
        self.probs_out_splits = probs_out_splits
        self.dx_handle = None
        self.dx_recv = None
        self.dx_send_ref = None
        self.probs_handle = None
        self.probs_recv = None
        self.probs_send_ref = None
        self.probs_launched = False

    def launch_probs_bwd(self, grad_recv_probs: torch.Tensor) -> None:
        if self.ep_group.size() <= 1 or self.probs_launched:
            return
        send_c = grad_recv_probs if grad_recv_probs.is_contiguous() else grad_recv_probs.contiguous()
        recv = send_c.new_empty((sum(self.probs_in_splits), *send_c.shape[1:]))
        self.probs_send_ref = send_c
        self.probs_recv = recv
        self.probs_handle = dist.all_to_all_single(
            recv,
            send_c,
            output_split_sizes=self.probs_in_splits,
            input_split_sizes=self.probs_out_splits,
            group=self.ep_group,
            async_op=True,
        )
        self.probs_launched = True

    def launch_dx_bwd(self, grad_recv_tokens: torch.Tensor) -> None:
        if self.ep_group.size() <= 1 or self.dx_handle is not None:
            return
        send_c = grad_recv_tokens if grad_recv_tokens.is_contiguous() else grad_recv_tokens.contiguous()
        recv = send_c.new_empty((sum(self.input_splits), *send_c.shape[1:]))
        self.dx_send_ref = send_c
        self.dx_recv = recv
        self.dx_handle = dist.all_to_all_single(
            recv,
            send_c,
            output_split_sizes=self.input_splits,
            input_split_sizes=self.output_splits,
            group=self.ep_group,
            async_op=True,
        )

    def wait_dx(self) -> Optional[torch.Tensor]:
        if self.dx_handle is None:
            return None
        self.dx_handle.wait()
        out = self.dx_recv
        self.dx_handle = None
        self.dx_recv = None
        self.dx_send_ref = None
        return out

    def wait_probs(self) -> Optional[torch.Tensor]:
        if self.probs_handle is None:
            return None
        self.probs_handle.wait()
        out = self.probs_recv
        self.probs_handle = None
        self.probs_recv = None
        self.probs_send_ref = None
        return out


def _try_defer_gr_shared(out: torch.Tensor, shared_out: torch.Tensor) -> bool:
    from qwen4_turbo.qwen4.fused_ops import try_defer_gr_shared

    return try_defer_gr_shared(out, shared_out)


def _ensure_checkpoint_tracking() -> None:
    from qwen4_turbo.qwen4 import qsa_cp

    qsa_cp._patch_checkpoint_function()


def _get_ckpt_state():
    from qwen4_turbo.qwen4 import qsa_cp

    return qsa_cp.get_ckpt_state()


def _get_recomp_cache(ckpt_state, name: str) -> Optional[dict]:
    if ckpt_state is None:
        return None
    caches = getattr(ckpt_state[1], "_recomp_caches", None)
    if caches is None:
        return None
    return caches.setdefault(name, {})

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except ImportError:  # pragma: no cover
    _HAVE_TRITON = False


if _HAVE_TRITON:

    @triton.jit
    def _uva_copy_i64_kernel(src_ptr, host_dst_ptr, N, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        mask = offs < N
        v = tl.load(src_ptr + offs, mask=mask)
        tl.store(host_dst_ptr + offs, v, mask=mask)

    @triton.jit
    def _dedup_sender_count_kernel(
        rm_ptr,
        tok_rank_mask_ptr,
        blk_rank_cnt_ptr,
        blk_prob_cnt_ptr,
        blk_exp_cnt_ptr,
        T,
        s_rm_t,
        s_rm_e,
        EP: tl.constexpr,
        E_LOC: tl.constexpr,
        E_LOC_PAD: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid_tb = tl.program_id(0)
        r = tl.program_id(1)

        t_offs = pid_tb * BLOCK_T + tl.arange(0, BLOCK_T)
        e_offs = tl.arange(0, E_LOC_PAD)
        t_mask = t_offs < T
        e_mask = e_offs < E_LOC

        rm_ptrs = (
            rm_ptr
            + t_offs[:, None].to(tl.int64) * s_rm_t
            + (r * E_LOC + e_offs[None, :]).to(tl.int64) * s_rm_e
        )
        rm_vals = tl.load(rm_ptrs, mask=t_mask[:, None] & e_mask[None, :], other=0)
        act = rm_vals != 0

        bits = act.to(tl.int64) << e_offs[None, :].to(tl.int64)
        mask_u32 = tl.sum(bits, axis=1).to(tl.uint32)
        mask_i32 = mask_u32.to(tl.int32, bitcast=True)

        tl.store(
            tok_rank_mask_ptr + t_offs.to(tl.int64) * EP + r,
            mask_i32,
            mask=t_mask,
        )

        rank_cnt = tl.sum((mask_u32 != 0).to(tl.int32), axis=0)
        tl.store(blk_rank_cnt_ptr + pid_tb.to(tl.int64) * EP + r, rank_cnt)

        exp_cnt = tl.sum(act.to(tl.int32), axis=0)
        tl.store(
            blk_exp_cnt_ptr + pid_tb.to(tl.int64) * (EP * E_LOC) + r * E_LOC + e_offs,
            exp_cnt,
            mask=e_mask,
        )
        prob_cnt = tl.sum(exp_cnt, axis=0)
        tl.store(blk_prob_cnt_ptr + pid_tb.to(tl.int64) * EP + r, prob_cnt)

    @triton.jit
    def _dedup_sender_scatter_kernel(
        tok_rank_mask_ptr,
        blk_rank_base_ptr,
        blk_prob_base_ptr,
        send_src_tok_ptr,
        send_mask_ptr,
        send_inv_pos_ptr,
        send_prob_src_idx_ptr,
        T,
        EP: tl.constexpr,
        E_LOC: tl.constexpr,
        E_LOC_PAD: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid_tb = tl.program_id(0)
        r = tl.program_id(1)
        E_TOT: tl.constexpr = EP * E_LOC

        t_offs = pid_tb * BLOCK_T + tl.arange(0, BLOCK_T)
        e_offs = tl.arange(0, E_LOC_PAD)
        t_mask = t_offs < T
        e_mask = e_offs < E_LOC

        mask_i32 = tl.load(
            tok_rank_mask_ptr + t_offs.to(tl.int64) * EP + r,
            mask=t_mask,
            other=0,
        )
        mask_u32 = mask_i32.to(tl.uint32, bitcast=True)
        is_act = t_mask & (mask_u32 != 0)

        u_base = tl.load(blk_rank_base_ptr + pid_tb.to(tl.int64) * EP + r)
        u_pos = u_base + tl.cumsum(is_act.to(tl.int32), axis=0) - 1

        tl.store(send_src_tok_ptr + u_pos.to(tl.int64), t_offs.to(tl.int32), mask=is_act)
        tl.store(send_mask_ptr + u_pos.to(tl.int64), mask_i32, mask=is_act)
        tl.store(
            send_inv_pos_ptr + t_offs.to(tl.int64) * EP + r,
            tl.where(is_act, u_pos, -1),
            mask=t_mask,
        )

        bit_set = (
            t_mask[:, None]
            & e_mask[None, :]
            & (((mask_u32[:, None] >> e_offs[None, :].to(tl.uint32)) & 1) != 0)
        )
        row_cnt = tl.sum(bit_set.to(tl.int32), axis=1)
        p_base = tl.load(blk_prob_base_ptr + pid_tb.to(tl.int64) * EP + r)
        row_p_base = p_base + tl.cumsum(row_cnt, axis=0) - row_cnt
        in_row_off = tl.cumsum(bit_set.to(tl.int32), axis=1) - 1
        p_pos = row_p_base[:, None] + in_row_off

        src_flat = t_offs[:, None].to(tl.int32) * E_TOT + (r * E_LOC + e_offs[None, :]).to(tl.int32)
        tl.store(send_prob_src_idx_ptr + p_pos.to(tl.int64), src_flat, mask=bit_set)

    @triton.jit
    def _dedup_recv_count_kernel(
        recv_mask_ptr,
        blk_e_cnt_ptr,
        blk_p_cnt_ptr,
        M_recv,
        MASK_STRIDE_I32: tl.constexpr,
        E_LOC: tl.constexpr,
        E_LOC_PAD: tl.constexpr,
        BLOCK_M: tl.constexpr,
        REVERSE_EXPERTS: tl.constexpr = False,
    ):
        pid_mb = tl.program_id(0)
        m_offs = pid_mb * BLOCK_M + tl.arange(0, BLOCK_M)
        e_offs = tl.arange(0, E_LOC_PAD)
        m_mask = m_offs < M_recv
        e_mask = e_offs < E_LOC

        mask_u32 = tl.load(
            recv_mask_ptr + m_offs.to(tl.int64) * MASK_STRIDE_I32, mask=m_mask, other=0
        ).to(tl.uint32, bitcast=True)
        bit_set = (
            m_mask[:, None]
            & e_mask[None, :]
            & (((mask_u32[:, None] >> e_offs[None, :].to(tl.uint32)) & 1) != 0)
        )
        exp_cnt = tl.sum(bit_set.to(tl.int32), axis=0)
        dst_e = (E_LOC - 1 - e_offs) if REVERSE_EXPERTS else e_offs
        tl.store(blk_e_cnt_ptr + pid_mb.to(tl.int64) * E_LOC + dst_e, exp_cnt, mask=e_mask)
        tl.store(blk_p_cnt_ptr + pid_mb.to(tl.int64), tl.sum(exp_cnt, axis=0))

    @triton.jit
    def _dedup_recv_scatter_kernel(
        recv_mask_ptr,
        blk_e_base_ptr,
        blk_p_base_ptr,
        exp_src_m_ptr,
        exp_src_p_ptr,
        recv_dst_slots_ptr,
        M_recv,
        MASK_STRIDE_I32: tl.constexpr,
        E_LOC: tl.constexpr,
        E_LOC_PAD: tl.constexpr,
        MAX_K: tl.constexpr,
        K_PAD: tl.constexpr,
        BLOCK_M: tl.constexpr,
        REVERSE_EXPERTS: tl.constexpr = False,
    ):
        pid_mb = tl.program_id(0)
        m_offs = pid_mb * BLOCK_M + tl.arange(0, BLOCK_M)
        e_offs = tl.arange(0, E_LOC_PAD)
        m_mask = m_offs < M_recv
        e_mask = e_offs < E_LOC

        mask_u32 = tl.load(
            recv_mask_ptr + m_offs.to(tl.int64) * MASK_STRIDE_I32, mask=m_mask, other=0
        ).to(tl.uint32, bitcast=True)
        bit_set = (
            m_mask[:, None]
            & e_mask[None, :]
            & (((mask_u32[:, None] >> e_offs[None, :].to(tl.uint32)) & 1) != 0)
        )

        dst_e = (E_LOC - 1 - e_offs) if REVERSE_EXPERTS else e_offs
        e_base = tl.load(blk_e_base_ptr + pid_mb.to(tl.int64) * E_LOC + dst_e, mask=e_mask, other=0)
        e_in_blk = tl.cumsum(bit_set.to(tl.int32), axis=0) - 1
        dst = e_base[None, :] + e_in_blk

        row_cnt = tl.sum(bit_set.to(tl.int32), axis=1)
        p_base = tl.load(blk_p_base_ptr + pid_mb.to(tl.int64))
        row_p_base = p_base + tl.cumsum(row_cnt, axis=0) - row_cnt
        in_row_k = tl.cumsum(bit_set.to(tl.int32), axis=1) - 1
        p_src = row_p_base[:, None] + in_row_k

        tl.store(exp_src_m_ptr + dst.to(tl.int64), m_offs[:, None].to(tl.int32), mask=bit_set)
        tl.store(exp_src_p_ptr + dst.to(tl.int64), p_src.to(tl.int32), mask=bit_set)

        slot_mask = bit_set & (in_row_k < MAX_K)
        tl.store(
            recv_dst_slots_ptr + m_offs[:, None].to(tl.int64) * MAX_K + in_row_k.to(tl.int64),
            dst.to(tl.int32),
            mask=slot_mask,
        )

        # Fill remaining unused slots [row_cnt[m], MAX_K) with -1 (disjoint from slot_mask).
        k_offs = tl.arange(0, K_PAD)
        pad_mask = m_mask[:, None] & (k_offs[None, :] < MAX_K) & (k_offs[None, :] >= row_cnt[:, None])
        tl.store(
            recv_dst_slots_ptr + m_offs[:, None].to(tl.int64) * MAX_K + k_offs[None, :].to(tl.int64),
            -1,
            mask=pad_mask,
        )

    @triton.jit
    def _gather_rows_kernel(
        src_ptr,
        idx_ptr,
        dst_ptr,
        N_out,
        H,
        stride_s,
        stride_d,
        BLOCK_H: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        src_row = tl.load(idx_ptr + pid_m).to(tl.int64)
        vals = tl.load(src_ptr + src_row * stride_s + h_offs, mask=h_mask, other=0.0)
        tl.store(dst_ptr + pid_m * stride_d + h_offs, vals, mask=h_mask)

    @triton.jit
    def _reduce_rows_kernel(
        src_ptr,
        slots_ptr,
        dst_ptr,
        N_out,
        H,
        stride_s,
        stride_d,
        K_SLOTS: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        slot_base = slots_ptr + pid_m * K_SLOTS

        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for k in tl.static_range(0, K_SLOTS):
            idx = tl.load(slot_base + k)
            if idx >= 0:
                val = tl.load(src_ptr + idx.to(tl.int64) * stride_s + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                acc += val

        tl.store(dst_ptr + pid_m * stride_d + h_offs, acc.to(dst_ptr.dtype.element_ty), mask=h_mask)

    @triton.jit
    def _gather_1d_kernel(src_ptr, idx_ptr, dst_ptr, N, BLOCK_N: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < N
        src_i = tl.load(idx_ptr + offs, mask=mask, other=0).to(tl.int64)
        val = tl.load(src_ptr + src_i, mask=mask, other=0.0)
        tl.store(dst_ptr + offs, val, mask=mask)

    @triton.jit
    def _scatter_1d_kernel(src_ptr, idx_ptr, dst_ptr, N, BLOCK_N: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < N
        dst_i = tl.load(idx_ptr + offs, mask=mask, other=0).to(tl.int64)
        val = tl.load(src_ptr + offs, mask=mask, other=0.0)
        tl.store(dst_ptr + dst_i, val, mask=mask)

    @triton.jit
    def _gather_rows_fp8_pack_kernel(
        src_ptr,
        idx_ptr,
        send_mask_ptr,
        dst_u8_ptr,
        M,
        stride_s,
        H: tl.constexpr,
        G: tl.constexpr,
        ROW_BYTES: tl.constexpr,
        EMBED_MASK: tl.constexpr = False,
    ):
        """Gather BF16 rows and pack 1x128 blockwise FP8 E4M3 + FP32 scale_inv (+ optional int32 mask)."""
        m = tl.program_id(0).to(tl.int64)
        if m >= M:
            return
        src_row = tl.load(idx_ptr + m).to(tl.int64)
        offs_h = tl.arange(0, H)
        x = tl.load(src_ptr + src_row * stride_s + offs_h).to(tl.float32)
        x2d = tl.reshape(x, (G, 128))
        amax = tl.max(tl.abs(x2d), axis=1)
        nz = amax > 1e-30
        amax_safe = tl.where(nz, amax, 1.0)
        scale_inv = tl.where(nz, amax * (1.0 / 448.0), 0.0)
        scale = tl.where(nz, 448.0 / amax_safe, 0.0)
        q = tl.clamp(x2d * scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
        q_u8 = tl.reshape(q.to(tl.uint8, bitcast=True), (H,))
        rb = dst_u8_ptr + m * ROW_BYTES
        tl.store(rb + offs_h, q_u8)
        offs_g = tl.arange(0, G)
        tl.store((rb + H).to(tl.pointer_type(tl.float32)) + offs_g, scale_inv)
        if EMBED_MASK:
            mask_val = tl.load(send_mask_ptr + m)
            tl.store((rb + H + 4 * G).to(tl.pointer_type(tl.int32)), mask_val)

    @triton.jit
    def _unpack_fp8_to_bf16_kernel(
        src_u8_ptr,
        dst_ptr,
        M,
        H: tl.constexpr,
        G: tl.constexpr,
        ROW_BYTES: tl.constexpr,
    ):
        """Unpack 1x128 blockwise FP8 E4M3 + FP32 scale_inv rows back to contiguous BF16 [M, H]."""
        m = tl.program_id(0).to(tl.int64)
        if m >= M:
            return
        rb = src_u8_ptr + m * ROW_BYTES
        offs_h = tl.arange(0, H)
        offs_g = tl.arange(0, G)
        q = tl.load(rb + offs_h).to(tl.float8e4nv, bitcast=True).to(tl.float32)
        sc = tl.load((rb + H).to(tl.pointer_type(tl.float32)) + offs_g)
        y = tl.reshape(tl.reshape(q, (G, 128)) * sc[:, None], (H,)).to(tl.bfloat16)
        tl.store(dst_ptr + m * H + offs_h, y)

    @triton.jit
    def _reduce_rows_fp8_pack_kernel(
        src_ptr,
        slots_ptr,
        dst_u8_ptr,
        N_OUT,
        stride_s,
        K_SLOTS: tl.constexpr,
        H: tl.constexpr,
        G: tl.constexpr,
        ROW_BYTES: tl.constexpr,
    ):
        """Reduce K_SLOTS BF16 rows in FP32 registers and pack 1x128 FP8 E4M3 + FP32 scale_inv."""
        row = tl.program_id(0).to(tl.int64)
        if row >= N_OUT:
            return
        offs_h = tl.arange(0, H)
        acc = tl.zeros((H,), dtype=tl.float32)
        slot_base = slots_ptr + row * K_SLOTS
        for k in tl.static_range(0, K_SLOTS):
            s = tl.load(slot_base + k)
            if s >= 0:
                acc += tl.load(src_ptr + s.to(tl.int64) * stride_s + offs_h).to(tl.float32)
        x2d = tl.reshape(acc, (G, 128))
        amax = tl.max(tl.abs(x2d), axis=1)
        nz = amax > 1e-30
        amax_safe = tl.where(nz, amax, 1.0)
        scale_inv = tl.where(nz, amax * (1.0 / 448.0), 0.0)
        scale = tl.where(nz, 448.0 / amax_safe, 0.0)
        q = tl.clamp(x2d * scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
        q_u8 = tl.reshape(q.to(tl.uint8, bitcast=True), (H,))
        rb = dst_u8_ptr + row * ROW_BYTES
        tl.store(rb + offs_h, q_u8)
        offs_g = tl.arange(0, G)
        tl.store((rb + H).to(tl.pointer_type(tl.float32)) + offs_g, scale_inv)

    @triton.jit
    def _reduce_rows_fp8_unpack_kernel(
        src_u8_ptr,
        slots_ptr,
        dst_ptr,
        N_OUT,
        K_SLOTS: tl.constexpr,
        H: tl.constexpr,
        G: tl.constexpr,
        ROW_BYTES: tl.constexpr,
    ):
        """Unpack 1x128 FP8 E4M3 rows on the fly and reduce K_SLOTS rows in FP32 to BF16 [N_OUT, H]."""
        row = tl.program_id(0).to(tl.int64)
        if row >= N_OUT:
            return
        offs_h = tl.arange(0, H)
        offs_g = tl.arange(0, G)
        acc = tl.zeros((G, 128), dtype=tl.float32)
        slot_base = slots_ptr + row * K_SLOTS
        for k in tl.static_range(0, K_SLOTS):
            s = tl.load(slot_base + k)
            if s >= 0:
                rb = src_u8_ptr + s.to(tl.int64) * ROW_BYTES
                q = tl.load(rb + offs_h).to(tl.float8e4nv, bitcast=True).to(tl.float32)
                sc = tl.load((rb + H).to(tl.pointer_type(tl.float32)) + offs_g)
                acc += tl.reshape(q, (G, 128)) * sc[:, None]
        tl.store(dst_ptr + row * H + offs_h, tl.reshape(acc, (H,)).to(tl.bfloat16))


def _gather_rows(src: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    src_c = src if src.is_contiguous() else src.contiguous()
    N_out = idx.numel()
    H = src_c.shape[-1]
    dst = torch.empty((N_out, H), dtype=src_c.dtype, device=src_c.device)
    if N_out == 0 or H == 0:
        return dst
    block_h = min(2048, triton.next_power_of_2(H))
    warps = 8 if block_h >= 1024 else 4
    grid = (N_out, triton.cdiv(H, block_h))
    _gather_rows_kernel[grid](
        src_c,
        idx,
        dst,
        N_out,
        H,
        src_c.stride(0),
        dst.stride(0),
        BLOCK_H=block_h,
        num_warps=warps,
    )
    return dst


def _reduce_rows(src: torch.Tensor, slots: torch.Tensor, n_out: int, k_slots: int) -> torch.Tensor:
    src_c = src if src.is_contiguous() else src.contiguous()
    H = src_c.shape[-1]
    dst = torch.empty((n_out, H), dtype=src_c.dtype, device=src_c.device)
    if n_out == 0 or H == 0:
        return dst
    if src_c.shape[0] == 0:
        dst.zero_()
        return dst
    block_h = min(2048, triton.next_power_of_2(H))
    warps = 8 if block_h >= 1024 else 4
    grid = (n_out, triton.cdiv(H, block_h))
    _reduce_rows_kernel[grid](
        src_c,
        slots,
        dst,
        n_out,
        H,
        src_c.stride(0),
        dst.stride(0),
        K_SLOTS=k_slots,
        BLOCK_H=block_h,
        num_warps=warps,
    )
    return dst


def _fp8_packed_row_bytes(H: int, embed_mask: bool = False) -> int:
    base = H + (H // _FP8_BLOCK_SIZE) * 4
    return base + 16 if embed_mask else base


def _fp8_packed_bf16_cols(H: int, embed_mask: bool = False) -> int:
    return _fp8_packed_row_bytes(H, embed_mask=embed_mask) // 2


def _gather_rows_fp8_pack(
    src: torch.Tensor,
    idx: torch.Tensor,
    send_mask: Optional[torch.Tensor] = None,
    *,
    embed_mask: bool = False,
) -> torch.Tensor:
    src_c = src if src.is_contiguous() else src.contiguous()
    M = idx.numel()
    H = src_c.shape[-1]
    write_mask = send_mask is not None
    pad_mask = bool(embed_mask or write_mask)
    row_bytes = _fp8_packed_row_bytes(H, embed_mask=pad_mask)
    dst = torch.empty((M, row_bytes // 2), dtype=torch.bfloat16, device=src_c.device)
    if M == 0 or H == 0:
        return dst
    warps = 8 if H >= 1024 else 4
    mask_arg = send_mask if write_mask else idx
    _gather_rows_fp8_pack_kernel[(M,)](
        src_c,
        idx,
        mask_arg,
        dst.view(torch.uint8),
        M,
        src_c.stride(0),
        H=H,
        G=H // _FP8_BLOCK_SIZE,
        ROW_BYTES=row_bytes,
        EMBED_MASK=write_mask,
        num_warps=warps,
    )
    return dst


def _unpack_fp8_to_bf16(src_packed: torch.Tensor, H: int, embed_mask: bool = False) -> torch.Tensor:
    src_c = src_packed if src_packed.is_contiguous() else src_packed.contiguous()
    M = src_c.shape[0]
    dst = torch.empty((M, H), dtype=torch.bfloat16, device=src_c.device)
    if M == 0 or H == 0:
        return dst
    row_bytes = _fp8_packed_row_bytes(H, embed_mask=embed_mask)
    warps = 8 if H >= 1024 else 4
    _unpack_fp8_to_bf16_kernel[(M,)](
        src_c.view(torch.uint8),
        dst,
        M,
        H=H,
        G=H // _FP8_BLOCK_SIZE,
        ROW_BYTES=row_bytes,
        num_warps=warps,
    )
    return dst


def _reduce_rows_fp8_pack(
    src: torch.Tensor, slots: torch.Tensor, n_out: int, k_slots: int, embed_mask: bool = False
) -> torch.Tensor:
    src_c = src if src.is_contiguous() else src.contiguous()
    H = src_c.shape[-1]
    row_bytes = _fp8_packed_row_bytes(H, embed_mask=embed_mask)
    dst = torch.empty((n_out, row_bytes // 2), dtype=torch.bfloat16, device=src_c.device)
    if n_out == 0 or H == 0:
        return dst
    if src_c.shape[0] == 0:
        dst.zero_()
        return dst
    warps = 8 if H >= 1024 else 4
    _reduce_rows_fp8_pack_kernel[(n_out,)](
        src_c,
        slots,
        dst.view(torch.uint8),
        n_out,
        src_c.stride(0),
        K_SLOTS=k_slots,
        H=H,
        G=H // _FP8_BLOCK_SIZE,
        ROW_BYTES=row_bytes,
        num_warps=warps,
    )
    return dst


def _reduce_rows_fp8_unpack(
    src_packed: torch.Tensor, slots: torch.Tensor, n_out: int, k_slots: int, H: int, embed_mask: bool = False
) -> torch.Tensor:
    src_c = src_packed if src_packed.is_contiguous() else src_packed.contiguous()
    dst = torch.empty((n_out, H), dtype=torch.bfloat16, device=src_c.device)
    if n_out == 0 or H == 0:
        return dst
    if src_c.shape[0] == 0:
        dst.zero_()
        return dst
    row_bytes = _fp8_packed_row_bytes(H, embed_mask=embed_mask)
    warps = 8 if H >= 1024 else 4
    _reduce_rows_fp8_unpack_kernel[(n_out,)](
        src_c.view(torch.uint8),
        slots,
        dst,
        n_out,
        K_SLOTS=k_slots,
        H=H,
        G=H // _FP8_BLOCK_SIZE,
        ROW_BYTES=row_bytes,
        num_warps=warps,
    )
    return dst


def _gather_1d(src: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    src_c = src if src.is_contiguous() else src.contiguous()
    N = idx.numel()
    dst = torch.empty((N,), dtype=src_c.dtype, device=src_c.device)
    if N == 0:
        return dst
    BLOCK_N = 1024
    _gather_1d_kernel[(triton.cdiv(N, BLOCK_N),)](src_c, idx, dst, N, BLOCK_N=BLOCK_N, num_warps=4)
    return dst


def _scatter_1d_bijective(src: torch.Tensor, idx: torch.Tensor, out_numel: int) -> torch.Tensor:
    src_c = src if src.is_contiguous() else src.contiguous()
    N = idx.numel()
    dst = torch.empty((out_numel,), dtype=src_c.dtype, device=src_c.device)
    if N == 0:
        return dst
    BLOCK_N = 1024
    _scatter_1d_kernel[(triton.cdiv(N, BLOCK_N),)](src_c, idx, dst, N, BLOCK_N=BLOCK_N, num_warps=4)
    return dst


def _scatter_1d_zeros(src: torch.Tensor, idx: torch.Tensor, out_shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    src_c = src if src.is_contiguous() else src.contiguous()
    dst = torch.zeros(out_shape, dtype=dtype, device=src_c.device)
    N = idx.numel()
    if N == 0:
        return dst
    BLOCK_N = 1024
    _scatter_1d_kernel[(triton.cdiv(N, BLOCK_N),)](src_c, idx, dst.view(-1), N, BLOCK_N=BLOCK_N, num_warps=4)
    return dst


class _DedupSenderGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor, send_src_tok: torch.Tensor, send_inv_pos: torch.Tensor, ep_size: int):
        ctx.save_for_backward(send_inv_pos)
        ctx.T = hidden_states.shape[0]
        ctx.ep_size = ep_size
        return _gather_rows(hidden_states, send_src_tok)

    @staticmethod
    def backward(ctx, grad_send: torch.Tensor):
        (send_inv_pos,) = ctx.saved_tensors
        grad_hidden = _reduce_rows(grad_send, send_inv_pos, ctx.T, ctx.ep_size)
        return grad_hidden, None, None, None


class _DedupSenderGatherFP8(torch.autograd.Function):
    """Fused sender gather + 1x128 FP8 E4M3 pack (+ optional embedded mask) and fused unpack+reduce bwd."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        send_src_tok: torch.Tensor,
        send_inv_pos: torch.Tensor,
        ep_size: int,
        send_mask: Optional[torch.Tensor] = None,
        embed_mask: bool = False,
    ):
        ctx.save_for_backward(send_inv_pos)
        ctx.T = hidden_states.shape[0]
        ctx.H = hidden_states.shape[-1]
        ctx.ep_size = ep_size
        pad_mask = bool(embed_mask or send_mask is not None)
        ctx.embed_mask = pad_mask
        return _gather_rows_fp8_pack(hidden_states, send_src_tok, send_mask=send_mask, embed_mask=pad_mask)

    @staticmethod
    def backward(ctx, grad_send_packed: torch.Tensor):
        (send_inv_pos,) = ctx.saved_tensors
        grad_hidden = _reduce_rows_fp8_unpack(
            grad_send_packed, send_inv_pos, ctx.T, ctx.ep_size, ctx.H, embed_mask=ctx.embed_mask
        )
        return grad_hidden, None, None, None, None, None


class _AllToAllAsyncBwd(torch.autograd.Function):
    """Wrap an already-issued async forward A2A and consume SonicMoE's early async backward A2A."""

    @staticmethod
    def forward(
        ctx,
        group,
        input_: torch.Tensor,
        output_split_sizes,
        input_split_sizes,
        pre_recv: torch.Tensor,
        bwd_box: Optional[_DedupBwdA2ABox],
        is_probs: bool,
    ):
        ctx.group = group
        ctx.output_split_sizes = output_split_sizes
        ctx.input_split_sizes = input_split_sizes
        ctx.bwd_box = bwd_box
        ctx.is_probs = is_probs
        return pre_recv

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        bwd_box: Optional[_DedupBwdA2ABox] = ctx.bwd_box
        if bwd_box is not None:
            early = bwd_box.wait_probs() if ctx.is_probs else bwd_box.wait_dx()
            if early is not None:
                return None, early, None, None, None, None, None
        group = ctx.group
        if group.size() == 1:
            return None, grad_output, None, None, None, None, None
        grad_c = grad_output if grad_output.is_contiguous() else grad_output.contiguous()
        out_splits = ctx.input_split_sizes
        in_splits = ctx.output_split_sizes
        recv = (
            grad_c.new_empty((sum(out_splits), *grad_c.shape[1:]))
            if out_splits is not None
            else torch.empty_like(grad_c)
        )
        dist.all_to_all_single(
            recv,
            grad_c,
            output_split_sizes=out_splits,
            input_split_sizes=in_splits,
            group=group,
        )
        return None, recv, None, None, None, None, None


class _DedupPackProbs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, probs: torch.Tensor, send_prob_src_idx: torch.Tensor):
        ctx.save_for_backward(send_prob_src_idx)
        ctx.probs_shape = probs.shape
        ctx.probs_dtype = probs.dtype
        return _gather_1d(probs.reshape(-1), send_prob_src_idx)

    @staticmethod
    def backward(ctx, grad_send_probs: torch.Tensor):
        (send_prob_src_idx,) = ctx.saved_tensors
        grad_probs = _scatter_1d_zeros(grad_send_probs, send_prob_src_idx, ctx.probs_shape, ctx.probs_dtype)
        return grad_probs, None


class _DedupRecvPackProbs(torch.autograd.Function):
    """Pack per-expert routing probabilities without expanding deduplicated token rows."""

    @staticmethod
    def forward(
        ctx,
        recv_probs: torch.Tensor,
        exp_src_p: torch.Tensor,
        bwd_box: Optional[_DedupBwdA2ABox] = None,
    ):
        ctx.save_for_backward(exp_src_p)
        ctx.n_recv = exp_src_p.numel()
        ctx.bwd_box = bwd_box
        return _gather_1d(recv_probs, exp_src_p)

    @staticmethod
    def backward(ctx, grad_expert_probs: Optional[torch.Tensor]):
        if grad_expert_probs is None:
            return None, None, None
        bwd_box: Optional[_DedupBwdA2ABox] = ctx.bwd_box
        if bwd_box is not None and bwd_box.probs_launched:
            # Already scattered & launched asynchronously inside SonicMoE.backward; return zero-cost dummy.
            dummy = (
                grad_expert_probs.new_zeros((1,)).expand(ctx.n_recv)
                if ctx.n_recv > 0
                else grad_expert_probs.new_empty((0,))
            )
            return dummy, None, None
        (exp_src_p,) = ctx.saved_tensors
        grad_recv_probs = _scatter_1d_bijective(grad_expert_probs, exp_src_p, ctx.n_recv)
        return grad_recv_probs, None, None


class _DedupRecvExpand(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        recv_tokens: torch.Tensor,
        recv_probs: torch.Tensor,
        exp_src_m: torch.Tensor,
        exp_src_p: torch.Tensor,
        recv_dst_slots: torch.Tensor,
        m_recv: int,
        max_local_k: int,
    ):
        ctx.save_for_backward(recv_dst_slots, exp_src_p)
        ctx.m_recv = m_recv
        ctx.max_local_k = max_local_k
        ctx.n_recv = exp_src_p.numel()
        expert_tokens = _gather_rows(recv_tokens, exp_src_m)
        expert_probs = _gather_1d(recv_probs, exp_src_p)
        return expert_tokens, expert_probs

    @staticmethod
    def backward(ctx, grad_expert_tokens: Optional[torch.Tensor], grad_expert_probs: Optional[torch.Tensor]):
        recv_dst_slots, exp_src_p = ctx.saved_tensors
        grad_recv_tokens = (
            _reduce_rows(grad_expert_tokens, recv_dst_slots, ctx.m_recv, ctx.max_local_k)
            if grad_expert_tokens is not None
            else None
        )
        grad_recv_probs = (
            _scatter_1d_bijective(grad_expert_probs, exp_src_p, ctx.n_recv)
            if grad_expert_probs is not None
            else None
        )
        return grad_recv_tokens, grad_recv_probs, None, None, None, None, None


class _DedupRecvReduce(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        expert_out: torch.Tensor,
        recv_dst_slots: torch.Tensor,
        exp_src_m: torch.Tensor,
        m_recv: int,
        max_local_k: int,
    ):
        ctx.save_for_backward(exp_src_m)
        return _reduce_rows(expert_out, recv_dst_slots, m_recv, max_local_k)

    @staticmethod
    def backward(ctx, grad_reduced: torch.Tensor):
        (exp_src_m,) = ctx.saved_tensors
        return _gather_rows(grad_reduced, exp_src_m), None, None, None, None


class _DedupSenderReduce(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        combined_tokens: torch.Tensor,
        send_inv_pos: torch.Tensor,
        send_src_tok: torch.Tensor,
        t_len: int,
        ep_size: int,
    ):
        ctx.save_for_backward(send_src_tok)
        return _reduce_rows(combined_tokens, send_inv_pos, t_len, ep_size)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (send_src_tok,) = ctx.saved_tensors
        return _gather_rows(grad_out, send_src_tok), None, None, None, None


class _DedupSenderReduceFP8(torch.autograd.Function):
    """Fused 1x128 FP8 unpack + EP reduce (fwd) and fused gather + 1x128 FP8 pack (bwd)."""

    @staticmethod
    def forward(
        ctx,
        combined_packed: torch.Tensor,
        send_inv_pos: torch.Tensor,
        send_src_tok: torch.Tensor,
        t_len: int,
        ep_size: int,
        H: int,
    ):
        ctx.save_for_backward(send_src_tok)
        return _reduce_rows_fp8_unpack(combined_packed, send_inv_pos, t_len, ep_size, H)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (send_src_tok,) = ctx.saved_tensors
        return _gather_rows_fp8_pack(grad_out, send_src_tok), None, None, None, None, None


class _AllToAllBypassFwd(torch.autograd.Function):
    """Bypass forward combine AllToAll during checkpoint recompute while preserving exact backward A2A."""

    @staticmethod
    def forward(ctx, group, input_, output_split_sizes, input_split_sizes, use_nccl_stream=False):
        ctx.group = group
        ctx.output_split_sizes = output_split_sizes
        ctx.input_split_sizes = input_split_sizes
        ctx.use_nccl_stream = use_nccl_stream
        if group.size() == 1:
            return input_
        out_rows = sum(output_split_sizes) if output_split_sizes is not None else input_.size(0)
        if out_rows > 0:
            return input_.new_zeros((1,)).expand(out_rows, *input_.shape[1:])
        return input_.new_empty((0, *input_.shape[1:]))

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        group = ctx.group
        if group.size() == 1:
            return None, grad_output, None, None, None
        grad_c = grad_output if grad_output.is_contiguous() else grad_output.contiguous()
        out_splits = ctx.input_split_sizes
        in_splits = ctx.output_split_sizes
        if out_splits is None:
            recv = torch.empty_like(grad_c)
        else:
            recv = grad_c.new_empty((sum(out_splits), *grad_c.shape[1:]))
        if ctx.use_nccl_stream:
            handle = dist.all_to_all_single(
                recv,
                grad_c,
                output_split_sizes=out_splits,
                input_split_sizes=in_splits,
                group=group,
                async_op=True,
            )
            handle.wait()
        else:
            dist.all_to_all_single(
                recv,
                grad_c,
                output_split_sizes=out_splits,
                input_split_sizes=in_splits,
                group=group,
            )
        return None, recv, None, None, None


class _DedupSenderReduceBypassFwd(torch.autograd.Function):
    """Return cached BF16 routed output during checkpoint recompute with exact BF16 backward gather."""

    @staticmethod
    def forward(ctx, dummy_combined: torch.Tensor, send_src_tok: torch.Tensor, cached_routed: torch.Tensor):
        ctx.save_for_backward(send_src_tok)
        return cached_routed.view_as(cached_routed)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (send_src_tok,) = ctx.saved_tensors
        grad_2d = grad_out.reshape(-1, grad_out.shape[-1])
        return _gather_rows(grad_2d, send_src_tok), None, None


_UVA_META_HOST_BUFS: dict[int, torch.Tensor] = {}


def _read_i64_via_uva(src_gpu: torch.Tensor) -> torch.Tensor:
    """Read a tiny 1D int64 GPU tensor to host via SM UVA posted writes, bypassing the D2H Copy Engine."""
    n = int(src_gpu.numel())
    if not _HAVE_TRITON or not src_gpu.is_cuda or src_gpu.dtype != torch.int64 or n <= 0 or n > 1024:
        return src_gpu.cpu()
    dev = src_gpu.device
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    host_buf = _UVA_META_HOST_BUFS.get(idx)
    if host_buf is None or host_buf.numel() < n:
        cap = max(256, triton.next_power_of_2(n))
        with numa_pin_scope(dev):
            host_buf = torch.empty((cap,), dtype=torch.int64, pin_memory=True)
        if not host_buf.is_pinned():
            return src_gpu.cpu()
        _UVA_META_HOST_BUFS[idx] = host_buf
    src_c = src_gpu if src_gpu.is_contiguous() else src_gpu.contiguous()
    block = triton.next_power_of_2(n)
    with torch.cuda.device(dev):
        _uva_copy_i64_kernel[(1,)](src_c, host_buf, n, BLOCK=block, num_warps=1)
        evt = torch.cuda.Event()
        evt.record(torch.cuda.current_stream(dev))
        evt.synchronize()
    return host_buf[:n].clone()


class _DedupPackProbsBypassFwd(torch.autograd.Function):
    """Bypass forward probs gather during checkpoint recompute with exact scatter-zeros backward."""

    @staticmethod
    def forward(ctx, probs: torch.Tensor, send_prob_src_idx: torch.Tensor, n_send: int):
        ctx.save_for_backward(send_prob_src_idx)
        ctx.probs_shape = probs.shape
        ctx.probs_dtype = probs.dtype
        if n_send > 0:
            return probs.new_zeros((1,)).expand(n_send)
        return probs.new_empty((0,))

    @staticmethod
    def backward(ctx, grad_send_probs: torch.Tensor):
        (send_prob_src_idx,) = ctx.saved_tensors
        grad_probs = _scatter_1d_zeros(grad_send_probs, send_prob_src_idx, ctx.probs_shape, ctx.probs_dtype)
        return grad_probs, None, None


class _DedupRecvPackProbsBypassFwd(torch.autograd.Function):
    """Return cached expert_probs during recompute while preserving exact SonicMoE async probs bwd."""

    @staticmethod
    def forward(
        ctx,
        dummy_recv_probs: torch.Tensor,
        exp_src_p: torch.Tensor,
        cached_expert_probs: torch.Tensor,
        bwd_box: Optional[_DedupBwdA2ABox] = None,
    ):
        ctx.save_for_backward(exp_src_p)
        ctx.n_recv = exp_src_p.numel()
        ctx.bwd_box = bwd_box
        return cached_expert_probs.view_as(cached_expert_probs)

    @staticmethod
    def backward(ctx, grad_expert_probs: Optional[torch.Tensor]):
        if grad_expert_probs is None:
            return None, None, None, None
        bwd_box: Optional[_DedupBwdA2ABox] = ctx.bwd_box
        if bwd_box is not None and bwd_box.probs_launched:
            dummy = (
                grad_expert_probs.new_zeros((1,)).expand(ctx.n_recv)
                if ctx.n_recv > 0
                else grad_expert_probs.new_empty((0,))
            )
            return dummy, None, None, None
        (exp_src_p,) = ctx.saved_tensors
        grad_recv_probs = _scatter_1d_bijective(grad_expert_probs, exp_src_p, ctx.n_recv)
        return grad_recv_probs, None, None, None


class _DedupSenderReduceFP8BypassFwd(torch.autograd.Function):
    """Return cached BF16 routed output during checkpoint recompute with exact FP8 backward gather+pack."""

    @staticmethod
    def forward(ctx, dummy_combined: torch.Tensor, send_src_tok: torch.Tensor, cached_routed: torch.Tensor):
        ctx.save_for_backward(send_src_tok)
        return cached_routed.view_as(cached_routed)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (send_src_tok,) = ctx.saved_tensors
        grad_2d = grad_out.reshape(-1, grad_out.shape[-1])
        return _gather_rows_fp8_pack(grad_2d, send_src_tok), None, None


def _recomp_cache_config_ok(cfg) -> bool:
    if cfg is None:
        return False
    if getattr(cfg, "recompute_granularity", None) != "full":
        return False
    if getattr(cfg, "pipeline_model_parallel_size", 1) != 1:
        return False
    if getattr(cfg, "moe_latent_size", None) is not None:
        return False
    if getattr(cfg, "deterministic_mode", False):
        return False
    if getattr(cfg, "hidden_dropout", 0.0) != 0.0:
        return False
    if getattr(cfg, "attention_dropout", 0.0) != 0.0:
        return False
    if getattr(cfg, "moe_router_jitter", None) not in (None, 0, 0.0):
        return False
    return True


def _can_use_moe_recomp_cache(dispatcher) -> bool:
    if not getattr(dispatcher, "_sonic_zero_gather_enabled", False):
        return False
    return _recomp_cache_config_ok(getattr(dispatcher, "config", None))


def _can_use_moe_recomp_bypass(dispatcher, routed_out: torch.Tensor) -> bool:
    return _can_use_moe_recomp_cache(dispatcher) and routed_out.is_cuda


def _can_use_fp8_a2a(dispatcher, hidden_2d: torch.Tensor) -> bool:
    if not _FP8_A2A_ENABLED:
        return False
    if not _HAVE_TRITON or not getattr(dispatcher, "_sonic_zero_gather_enabled", False):
        return False
    if not hidden_2d.is_cuda or hidden_2d.dtype != torch.bfloat16:
        return False
    H = hidden_2d.shape[-1]
    if H < _FP8_BLOCK_SIZE or H > 4096 or (H & (H - 1)) != 0:
        return False
    return is_ada_or_newer(hidden_2d.device)


def _can_use_dedup(dispatcher, routing_map: torch.Tensor, probs: torch.Tensor) -> bool:
    if not _DEDUP_ENABLED:
        return False
    if not _HAVE_TRITON:
        return False
    if dispatcher.ep_size <= 1 or dispatcher.tp_size != 1:
        return False
    if dispatcher.num_local_experts <= 1 or dispatcher.num_local_experts > 32:
        return False
    if dispatcher.drop_and_pad:
        return False
    if dispatcher.config.moe_expert_capacity_factor is not None:
        return False
    if dispatcher.config.moe_router_padding_for_quantization:
        return False
    if dispatcher.config.batch_invariant_mode:
        return False
    if getattr(dispatcher.config, "cuda_graph_impl", "none") != "none":
        return False
    if not routing_map.is_cuda or routing_map.dtype != torch.bool or routing_map.dim() != 2:
        return False
    if not probs.is_cuda or probs.dim() != 2 or probs.shape != routing_map.shape:
        return False
    return True


def _clear_dedup_state(dispatcher) -> None:
    dispatcher._dedup_active = False
    dispatcher._dedup_send_src_tok = None
    dispatcher._dedup_send_inv_pos = None
    dispatcher._dedup_send_mask = None
    dispatcher._dedup_recv_mask = None
    dispatcher._dedup_probs_in_splits = None
    dispatcher._dedup_probs_out_splits = None
    dispatcher._dedup_exp_src_m = None
    dispatcher._dedup_recv_dst_slots = None
    dispatcher._dedup_m_recv = 0
    dispatcher._dedup_max_local_k = 0
    dispatcher._dedup_tokens_per_expert = None
    dispatcher._dedup_sonic_meta = None
    dispatcher._dedup_sonic_bypass_reduce = False
    dispatcher._dedup_recomp_bypass = False
    dispatcher._dedup_fp8_active = False
    dispatcher._dedup_fp8_h = 0
    dispatcher._dedup_embed_mask = False
    dispatcher._dedup_tok_handle = None
    dispatcher._dedup_tok_send_ref = None
    dispatcher._dedup_probs_handle = None
    dispatcher._dedup_probs_send_ref = None
    dispatcher._dedup_comb_handle = None
    dispatcher._dedup_comb_send_ref = None
    dispatcher._dedup_bwd_box = None
    dispatcher._dedup_recomp_full_meta = None
    dispatcher._dedup_fwd_meta_entry = None


def apply_dedup_moe_a2a(enabled: bool = False, *, fp8_a2a: bool = False) -> bool:
    """Opt-in patch for MoEAlltoAllTokenDispatcher: EP-rank deduplicated A2A (+ optional FP8).

    Idempotent and updatable. Disabled by default so non-opted-in models are never modified.
    """
    global _PATCH_APPLIED, _DEDUP_ENABLED, _FP8_A2A_ENABLED
    if os.environ.get("DISABLE_DEDUP_MOE_A2A") == "1":
        _DEDUP_ENABLED = False
        _FP8_A2A_ENABLED = False
        record(_PATCH_NAME, skipped="disabled via DISABLE_DEDUP_MOE_A2A=1")
        return False
    _DEDUP_ENABLED = bool(enabled)
    _FP8_A2A_ENABLED = bool(
        enabled
        and fp8_a2a
        and os.environ.get("DISABLE_MOE_FP8_A2A", "0") != "1"
        and os.environ.get("DISABLE_FP8_MOE_A2A", "0") != "1"
    )
    if not _DEDUP_ENABLED:
        return False
    if _PATCH_APPLIED:
        return True
    if not _HAVE_TRITON:
        _DEDUP_ENABLED = False
        _FP8_A2A_ENABLED = False
        record(_PATCH_NAME, skipped="triton not available")
        return False

    try:
        from megatron.core.tensor_parallel import all_to_all
        from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
    except Exception as exc:  # pragma: no cover
        _DEDUP_ENABLED = False
        _FP8_A2A_ENABLED = False
        record(_PATCH_NAME, skipped=f"import failed: {exc}")
        return False

    orig_dispatch_preprocess = MoEAlltoAllTokenDispatcher.dispatch_preprocess
    orig_token_dispatch = MoEAlltoAllTokenDispatcher.token_dispatch
    orig_dispatch_postprocess = MoEAlltoAllTokenDispatcher.dispatch_postprocess
    orig_combine_preprocess = MoEAlltoAllTokenDispatcher.combine_preprocess
    orig_token_combine = MoEAlltoAllTokenDispatcher.token_combine
    orig_combine_postprocess = MoEAlltoAllTokenDispatcher.combine_postprocess

    _logged_active = [False]
    _logged_recomp_bypass = [False]

    def dedup_dispatch_preprocess(self, hidden_states: torch.Tensor, routing_map: torch.Tensor, probs: torch.Tensor):
        _clear_dedup_state(self)
        if not _can_use_dedup(self, routing_map, probs):
            return orig_dispatch_preprocess(self, hidden_states, routing_map, probs)

        self._dedup_active = True
        self.hidden_shape = hidden_states.shape
        self.probs = probs
        self.routing_map = routing_map
        hidden_2d = hidden_states.view(-1, self.hidden_shape[-1])
        self.hidden_shape_before_permute = hidden_2d.shape

        T = hidden_2d.shape[0]
        EP = self.ep_size
        E_loc = self.num_local_experts
        E_tot = self.num_experts
        E_loc_pad = triton.next_power_of_2(E_loc)
        dev = hidden_2d.device

        BLOCK_T = 128
        num_tb = max(1, triton.cdiv(T, BLOCK_T))

        ckpt_state = _get_ckpt_state()
        cached_meta = None
        if ckpt_state is not None and ckpt_state[0] == "bwd" and torch.is_grad_enabled():
            meta_cache = _get_recomp_cache(ckpt_state, "moe_meta")
            if meta_cache is not None:
                meta_q = meta_cache.get(id(self))
                if meta_q:
                    cand = meta_q.pop(0)
                    if (
                        isinstance(cand, dict)
                        and cand.get("exp_src_m") is not None
                        and cand["T"] == T
                        and cand["EP"] == EP
                        and cand["device"] == dev
                    ):
                        cached_meta = cand

        if cached_meta is not None:
            # Fast recompute path: skip sender_count, all_gather, metadata sync, sender_scatter,
            # probs pack, probs A2A, recv_count, cumsum, recv_scatter, and recv probs pack!
            self._dedup_recomp_full_meta = cached_meta
            self.input_splits = cached_meta["in_splits"]
            self.output_splits = cached_meta["out_splits"]
            self._dedup_probs_in_splits = cached_meta["probs_in_splits"]
            self._dedup_probs_out_splits = cached_meta["probs_out_splits"]
            self._dedup_m_recv = cached_meta["m_recv"]
            self._dedup_tokens_per_expert = cached_meta["tokens_per_expert_cpu"]
            self._dedup_send_src_tok = cached_meta["send_src_tok"]
            self._dedup_send_inv_pos = cached_meta["send_inv_pos"]
            self._dedup_send_mask = None
            use_fp8 = cached_meta["use_fp8"]
            embed_mask = cached_meta["embed_mask"]
            self._dedup_fp8_active = use_fp8
            self._dedup_fp8_h = cached_meta["fp8_h"]
            self._dedup_embed_mask = embed_mask
            if self.shared_experts is not None:
                self.shared_experts.pre_forward_comm(hidden_states)
            if use_fp8:
                # Re-pack FP8 tokens with matching row width without reading/writing send_mask
                # (recv_mask is unused on recompute since receiver tables are cached).
                send_tokens = _DedupSenderGatherFP8.apply(
                    hidden_2d,
                    cached_meta["send_src_tok"],
                    cached_meta["send_inv_pos"],
                    EP,
                    None,
                    embed_mask,
                )
            else:
                send_tokens = _DedupSenderGather.apply(
                    hidden_2d, cached_meta["send_src_tok"], cached_meta["send_inv_pos"], EP
                )
            n_send = sum(cached_meta["probs_in_splits"])
            send_probs = _DedupPackProbsBypassFwd.apply(probs, cached_meta["send_prob_src_idx"], n_send)
            return send_tokens, send_probs

        with torch.no_grad():
            tok_rank_mask = torch.empty((T, EP), dtype=torch.int32, device=dev)
            blk_rank_cnt = torch.empty((num_tb, EP), dtype=torch.int32, device=dev)
            blk_prob_cnt = torch.empty((num_tb, EP), dtype=torch.int32, device=dev)
            blk_exp_cnt = torch.empty((num_tb, E_tot), dtype=torch.int32, device=dev)

            if T > 0:
                _dedup_sender_count_kernel[(num_tb, EP)](
                    routing_map,
                    tok_rank_mask,
                    blk_rank_cnt,
                    blk_prob_cnt,
                    blk_exp_cnt,
                    T,
                    routing_map.stride(0),
                    routing_map.stride(1),
                    EP=EP,
                    E_LOC=E_loc,
                    E_LOC_PAD=E_loc_pad,
                    BLOCK_T=BLOCK_T,
                    num_warps=4,
                )
            else:
                blk_rank_cnt.zero_()
                blk_prob_cnt.zero_()
                blk_exp_cnt.zero_()

            # Per-rank totals & block prefix bases (small tensors on GPU).
            rank_totals_i32 = blk_rank_cnt.sum(dim=0, dtype=torch.int32)
            prob_totals_i32 = blk_prob_cnt.sum(dim=0, dtype=torch.int32)
            exp_totals = blk_exp_cnt.sum(dim=0, dtype=torch.int64)

            rank_starts = torch.cumsum(rank_totals_i32, dim=0, dtype=torch.int32) - rank_totals_i32
            prob_starts = torch.cumsum(prob_totals_i32, dim=0, dtype=torch.int32) - prob_totals_i32
            blk_rank_base = rank_starts.unsqueeze(0) + (
                torch.cumsum(blk_rank_cnt, dim=0, dtype=torch.int32) - blk_rank_cnt
            )
            blk_prob_base = prob_starts.unsqueeze(0) + (
                torch.cumsum(blk_prob_cnt, dim=0, dtype=torch.int32) - blk_prob_cnt
            )

            # Single tiny all-gather (2*EP + E_tot int64s = ~2 KB) across EP group.
            meta_local = torch.cat(
                [rank_totals_i32.to(torch.int64), prob_totals_i32.to(torch.int64), exp_totals],
                dim=0,
            )
            meta_global = torch.empty((EP, 2 * EP + E_tot), dtype=torch.int64, device=dev)
            dist.all_gather_into_tensor(meta_global, meta_local, group=self.ep_group)

            ep_rank = self.ep_rank
            out_splits_gpu = meta_global[:, ep_rank]
            probs_out_splits_gpu = meta_global[:, EP + ep_rank]
            e0 = self.local_expert_indices[0]
            e1 = self.local_expert_indices[-1] + 1
            tokens_per_expert_gpu = meta_global[:, 2 * EP + e0 : 2 * EP + e1].sum(dim=0)

            cpu_pack_gpu = torch.cat(
                [
                    rank_totals_i32.to(torch.int64),
                    out_splits_gpu,
                    prob_totals_i32.to(torch.int64),
                    probs_out_splits_gpu,
                    tokens_per_expert_gpu,
                ],
                dim=0,
            )

        # Overlap shared_experts pre_forward_comm (AllGather on side stream) with metadata sync + gather.
        if self.shared_experts is not None:
            self.shared_experts.pre_forward_comm(hidden_states)

        # Single 512-byte metadata sync via SM UVA posted writes (bypasses hardware D2H Copy Engine).
        cpu_pack = _read_i64_via_uva(cpu_pack_gpu)
        in_splits = cpu_pack[0:EP].tolist()
        out_splits = cpu_pack[EP : 2 * EP].tolist()
        probs_in_splits = cpu_pack[2 * EP : 3 * EP].tolist()
        probs_out_splits = cpu_pack[3 * EP : 4 * EP].tolist()
        tokens_per_expert_cpu = cpu_pack[4 * EP : 4 * EP + E_loc].clone().contiguous()

        if (
            ckpt_state is not None
            and ckpt_state[0] == "fwd"
            and not torch.is_grad_enabled()
            and _can_use_moe_recomp_cache(self)
        ):
            meta_cache = _get_recomp_cache(ckpt_state, "moe_meta")
            if meta_cache is not None:
                entry = {
                    "T": T,
                    "EP": EP,
                    "device": dev,
                    "in_splits": in_splits,
                    "out_splits": out_splits,
                    "probs_in_splits": probs_in_splits,
                    "probs_out_splits": probs_out_splits,
                    "tokens_per_expert_cpu": tokens_per_expert_cpu,
                    "m_recv": sum(out_splits),
                    "send_src_tok": None,
                    "send_inv_pos": None,
                    "send_prob_src_idx": None,
                    "use_fp8": False,
                    "fp8_h": 0,
                    "embed_mask": False,
                    "exp_src_m": None,
                    "exp_src_p": None,
                    "recv_dst_slots": None,
                    "expert_probs": None,
                    "n_recv": 0,
                    "max_local_k": 0,
                    "reverse_experts": False,
                    "cu_seqlens_gpu": None,
                }
                meta_cache.setdefault(id(self), []).append(entry)
                self._dedup_fwd_meta_entry = entry

        m_send = sum(in_splits)
        n_send = sum(probs_in_splits)
        m_recv = sum(out_splits)

        self.input_splits = in_splits
        self.output_splits = out_splits
        self._dedup_probs_in_splits = probs_in_splits
        self._dedup_probs_out_splits = probs_out_splits
        self._dedup_m_recv = m_recv
        self._dedup_tokens_per_expert = tokens_per_expert_cpu

        with torch.no_grad():
            send_src_tok = torch.empty((m_send,), dtype=torch.int32, device=dev)
            send_mask = torch.empty((m_send,), dtype=torch.int32, device=dev)
            send_inv_pos = torch.empty((T, EP), dtype=torch.int32, device=dev)
            send_prob_src_idx = torch.empty((n_send,), dtype=torch.int32, device=dev)

            if T > 0:
                _dedup_sender_scatter_kernel[(num_tb, EP)](
                    tok_rank_mask,
                    blk_rank_base,
                    blk_prob_base,
                    send_src_tok,
                    send_mask,
                    send_inv_pos,
                    send_prob_src_idx,
                    T,
                    EP=EP,
                    E_LOC=E_loc,
                    E_LOC_PAD=E_loc_pad,
                    BLOCK_T=BLOCK_T,
                    num_warps=4,
                )

        self._dedup_send_src_tok = send_src_tok
        self._dedup_send_inv_pos = send_inv_pos
        self._dedup_send_mask = send_mask

        use_fp8 = _can_use_fp8_a2a(self, hidden_2d)
        embed_mask = bool(use_fp8)
        self._dedup_fp8_active = use_fp8
        self._dedup_fp8_h = hidden_2d.shape[-1] if use_fp8 else 0
        self._dedup_embed_mask = embed_mask

        if not _logged_active[0]:
            _logged_active[0] = True
            ratio = (m_send / max(1, n_send)) if n_send > 0 else 1.0
            logger.info(
                "[dedup_moe_a2a] ACTIVE: T=%d EP=%d E_loc=%d m_send=%d vs n_send=%d (%.1f%% A2A volume, use_nccl_stream=%s, fp8_1x128=%s, embed_mask=%s)",
                T,
                EP,
                E_loc,
                m_send,
                n_send,
                ratio * 100.0,
                self.use_nccl_stream,
                use_fp8,
                embed_mask,
            )

        fwd_meta_entry = getattr(self, "_dedup_fwd_meta_entry", None)
        if fwd_meta_entry is not None:
            fwd_meta_entry["send_src_tok"] = send_src_tok
            fwd_meta_entry["send_inv_pos"] = send_inv_pos
            fwd_meta_entry["send_prob_src_idx"] = send_prob_src_idx
            fwd_meta_entry["use_fp8"] = use_fp8
            fwd_meta_entry["fp8_h"] = self._dedup_fp8_h
            fwd_meta_entry["embed_mask"] = embed_mask

        if use_fp8:
            send_tokens = _DedupSenderGatherFP8.apply(
                hidden_2d, send_src_tok, send_inv_pos, EP, send_mask if embed_mask else None, embed_mask
            )
            if embed_mask:
                self._dedup_send_mask = None
        else:
            send_tokens = _DedupSenderGather.apply(hidden_2d, send_src_tok, send_inv_pos, EP)
        send_probs = _DedupPackProbs.apply(probs, send_prob_src_idx)
        return send_tokens, send_probs

    def dedup_token_dispatch(self, permutated_local_input_tokens, permuted_probs):
        if not getattr(self, "_dedup_active", False):
            return orig_token_dispatch(self, permutated_local_input_tokens, permuted_probs)

        if self.shared_experts is not None:
            self.shared_experts.wait_current_stream()

        bwd_box = (
            _DedupBwdA2ABox(
                self.ep_group,
                self.input_splits,
                self.output_splits,
                self._dedup_probs_in_splits,
                self._dedup_probs_out_splits,
            )
            if (
                torch.is_grad_enabled()
                and getattr(self, "_sonic_zero_gather_enabled", False)
                and self.ep_size > 1
            )
            else None
        )
        self._dedup_bwd_box = bwd_box

        # Launch token and probs A2As asynchronously so shared_experts FC1 overlaps.
        tok_send_c = (
            permutated_local_input_tokens
            if permutated_local_input_tokens.is_contiguous()
            else permutated_local_input_tokens.contiguous()
        )
        recv_tok_raw = tok_send_c.new_empty((self._dedup_m_recv, *tok_send_c.shape[1:]))
        tok_handle = dist.all_to_all_single(
            recv_tok_raw,
            tok_send_c,
            output_split_sizes=self.output_splits,
            input_split_sizes=self.input_splits,
            group=self.ep_group,
            async_op=True,
        )
        self._dedup_tok_handle = tok_handle
        self._dedup_tok_send_ref = tok_send_c
        recv_tokens = _AllToAllAsyncBwd.apply(
            self.ep_group,
            permutated_local_input_tokens,
            self.output_splits,
            self.input_splits,
            recv_tok_raw,
            bwd_box,
            False,
        )

        # Overlap shared_experts FC1 on its side stream with in-flight token/probs A2A.
        if self.shared_experts is not None:
            self.shared_experts.linear_fc1_forward_and_act(recv_tokens)

        full_meta = getattr(self, "_dedup_recomp_full_meta", None)
        if full_meta is not None:
            # Recompute fast path: probs A2A bypassed (expert_probs already cached in GPU metadata).
            self._dedup_probs_handle = None
            self._dedup_probs_send_ref = None
            n_recv = full_meta["n_recv"]
            dummy_recv_probs = (
                permuted_probs.new_zeros((1,)).expand(n_recv)
                if n_recv > 0
                else permuted_probs.new_empty((0,))
            )
            recv_probs = _AllToAllAsyncBwd.apply(
                self.ep_group,
                permuted_probs,
                self._dedup_probs_out_splits,
                self._dedup_probs_in_splits,
                dummy_recv_probs,
                bwd_box,
                True,
            )
            self._dedup_recv_mask = None
            self._dedup_send_mask = None
            return recv_tokens, recv_probs

        probs_send_c = permuted_probs if permuted_probs.is_contiguous() else permuted_probs.contiguous()
        recv_probs_raw = probs_send_c.new_empty((sum(self._dedup_probs_out_splits), *probs_send_c.shape[1:]))
        probs_handle = dist.all_to_all_single(
            recv_probs_raw,
            probs_send_c,
            output_split_sizes=self._dedup_probs_out_splits,
            input_split_sizes=self._dedup_probs_in_splits,
            group=self.ep_group,
            async_op=True,
        )
        self._dedup_probs_handle = probs_handle
        self._dedup_probs_send_ref = probs_send_c
        recv_probs = _AllToAllAsyncBwd.apply(
            self.ep_group,
            permuted_probs,
            self._dedup_probs_out_splits,
            self._dedup_probs_in_splits,
            recv_probs_raw,
            bwd_box,
            True,
        )

        if getattr(self, "_dedup_embed_mask", False):
            self._dedup_recv_mask = None
            self._dedup_send_mask = None
        else:
            with torch.no_grad():
                send_mask = self._dedup_send_mask
                recv_mask = torch.empty((self._dedup_m_recv,), dtype=torch.int32, device=send_mask.device)
                mask_handle = dist.all_to_all_single(
                    recv_mask,
                    send_mask,
                    output_split_sizes=self.output_splits,
                    input_split_sizes=self.input_splits,
                    group=self.ep_group,
                    async_op=True,
                )
                mask_handle.wait()
                self._dedup_recv_mask = recv_mask
                self._dedup_send_mask = None

        return recv_tokens, recv_probs

    def dedup_dispatch_postprocess(self, global_input_tokens, global_probs):
        if not getattr(self, "_dedup_active", False):
            return orig_dispatch_postprocess(self, global_input_tokens, global_probs)

        tok_handle = getattr(self, "_dedup_tok_handle", None)
        if tok_handle is not None:
            tok_handle.wait()
            self._dedup_tok_handle = None
            self._dedup_tok_send_ref = None

        full_meta = getattr(self, "_dedup_recomp_full_meta", None)
        if full_meta is not None and getattr(self, "_sonic_zero_gather_enabled", False):
            bwd_box = getattr(self, "_dedup_bwd_box", None)
            self._dedup_bwd_box = None
            exp_src_m = full_meta["exp_src_m"]
            exp_src_p = full_meta["exp_src_p"]
            recv_dst_slots = full_meta["recv_dst_slots"]
            m_recv = full_meta["m_recv"]
            max_local_k = full_meta["max_local_k"]
            reverse_experts = full_meta["reverse_experts"]
            self._dedup_exp_src_m = exp_src_m
            self._dedup_recv_dst_slots = recv_dst_slots
            self._dedup_max_local_k = max_local_k
            expert_probs = _DedupRecvPackProbsBypassFwd.apply(
                global_probs, exp_src_p, full_meta["expert_probs"], bwd_box
            )
            fp8_h = self._dedup_fp8_h if getattr(self, "_dedup_fp8_active", False) else 0
            ckpt_state = _get_ckpt_state()
            skip_fc2_combine = False
            if ckpt_state is not None and ckpt_state[0] == "bwd" and torch.is_grad_enabled():
                y_cache = _get_recomp_cache(ckpt_state, "moe_y")
                if y_cache is not None and y_cache.get(id(self)):
                    skip_fc2_combine = True
            self._dedup_recomp_bypass = skip_fc2_combine
            self._dedup_sonic_meta = DedupSonicMeta(
                exp_src_m=exp_src_m,
                recv_dst_slots=recv_dst_slots,
                m_recv=m_recv,
                max_local_k=max_local_k,
                fp8_a2a_h=fp8_h,
                skip_fc2_combine=skip_fc2_combine,
                embed_mask=full_meta["embed_mask"],
                reverse_experts=reverse_experts,
                exp_src_p=exp_src_p if bwd_box is not None else None,
                bwd_box=bwd_box,
                cu_seqlens_gpu=full_meta.get("cu_seqlens_gpu"),
            )
            self._dedup_sonic_bypass_reduce = False
            tokens_per_expert = self._dedup_tokens_per_expert
            self._dedup_tokens_per_expert = None
            if reverse_experts and tokens_per_expert is not None:
                tokens_per_expert = tokens_per_expert.flip(0).contiguous()
            return global_input_tokens, tokens_per_expert, expert_probs

        embed_mask = getattr(self, "_dedup_embed_mask", False)
        if embed_mask:
            H_fp8 = self._dedup_fp8_h
            row_bytes = _fp8_packed_row_bytes(H_fp8, embed_mask=True)
            mask_i32_off = (H_fp8 + (H_fp8 // _FP8_BLOCK_SIZE) * 4) // 4
            mask_stride_i32 = row_bytes // 4
            recv_mask = global_input_tokens.view(torch.int32)[:, mask_i32_off]
        else:
            recv_mask = self._dedup_recv_mask
            self._dedup_recv_mask = None
            mask_stride_i32 = 1

        m_recv = self._dedup_m_recv
        n_recv = global_probs.numel()
        E_loc = self.num_local_experts
        E_loc_pad = triton.next_power_of_2(E_loc)
        max_local_k = min(int(self.config.moe_router_topk), E_loc)
        k_pad = triton.next_power_of_2(max_local_k)
        dev = global_input_tokens.device
        reverse_experts = bool(getattr(self, "_sonic_reverse_experts", False))

        BLOCK_M = 128
        num_mb = max(1, triton.cdiv(m_recv, BLOCK_M))

        with torch.no_grad():
            exp_src_m = torch.empty((n_recv,), dtype=torch.int32, device=dev)
            exp_src_p = torch.empty((n_recv,), dtype=torch.int32, device=dev)
            recv_dst_slots = torch.empty((m_recv, max_local_k), dtype=torch.int32, device=dev)

            if m_recv > 0:
                blk_e_cnt = torch.empty((num_mb, E_loc), dtype=torch.int32, device=dev)
                blk_p_cnt = torch.empty((num_mb,), dtype=torch.int32, device=dev)
                _dedup_recv_count_kernel[(num_mb,)](
                    recv_mask,
                    blk_e_cnt,
                    blk_p_cnt,
                    m_recv,
                    MASK_STRIDE_I32=mask_stride_i32,
                    E_LOC=E_loc,
                    E_LOC_PAD=E_loc_pad,
                    BLOCK_M=BLOCK_M,
                    REVERSE_EXPERTS=reverse_experts,
                    num_warps=4,
                )
                e_totals = blk_e_cnt.sum(dim=0, dtype=torch.int32)
                cu_seqlens_gpu = torch.zeros(E_loc + 1, dtype=torch.int32, device=dev)
                torch.cumsum(e_totals, dim=0, out=cu_seqlens_gpu[1:])
                e_starts = cu_seqlens_gpu[:-1]
                blk_e_base = e_starts.unsqueeze(0) + (
                    torch.cumsum(blk_e_cnt, dim=0, dtype=torch.int32) - blk_e_cnt
                )
                blk_p_base = torch.cumsum(blk_p_cnt, dim=0, dtype=torch.int32) - blk_p_cnt

                _dedup_recv_scatter_kernel[(num_mb,)](
                    recv_mask,
                    blk_e_base,
                    blk_p_base,
                    exp_src_m,
                    exp_src_p,
                    recv_dst_slots,
                    m_recv,
                    MASK_STRIDE_I32=mask_stride_i32,
                    E_LOC=E_loc,
                    E_LOC_PAD=E_loc_pad,
                    MAX_K=max_local_k,
                    K_PAD=k_pad,
                    BLOCK_M=BLOCK_M,
                    REVERSE_EXPERTS=reverse_experts,
                    num_warps=4,
                )
            else:
                cu_seqlens_gpu = torch.zeros(E_loc + 1, dtype=torch.int32, device=dev)

        # Wait on probs A2A right after recv_count/scatter (overlapping both!).
        probs_handle = getattr(self, "_dedup_probs_handle", None)
        if probs_handle is not None:
            probs_handle.wait()
            self._dedup_probs_handle = None
            self._dedup_probs_send_ref = None

        self._dedup_exp_src_m = exp_src_m
        self._dedup_recv_dst_slots = recv_dst_slots
        self._dedup_max_local_k = max_local_k

        if getattr(self, "_sonic_zero_gather_enabled", False):
            bwd_box = getattr(self, "_dedup_bwd_box", None)
            self._dedup_bwd_box = None
            expert_probs = _DedupRecvPackProbs.apply(global_probs, exp_src_p, bwd_box)
            fwd_meta_entry = getattr(self, "_dedup_fwd_meta_entry", None)
            if fwd_meta_entry is not None:
                fwd_meta_entry["exp_src_m"] = exp_src_m
                fwd_meta_entry["exp_src_p"] = exp_src_p
                fwd_meta_entry["recv_dst_slots"] = recv_dst_slots
                fwd_meta_entry["expert_probs"] = expert_probs.detach()
                fwd_meta_entry["n_recv"] = n_recv
                fwd_meta_entry["max_local_k"] = max_local_k
                fwd_meta_entry["reverse_experts"] = reverse_experts
                fwd_meta_entry["cu_seqlens_gpu"] = cu_seqlens_gpu
                self._dedup_fwd_meta_entry = None
            fp8_h = self._dedup_fp8_h if getattr(self, "_dedup_fp8_active", False) else 0
            ckpt_state = _get_ckpt_state()
            skip_fc2_combine = False
            if ckpt_state is not None and ckpt_state[0] == "bwd" and torch.is_grad_enabled():
                y_cache = _get_recomp_cache(ckpt_state, "moe_y")
                if y_cache is not None and y_cache.get(id(self)):
                    skip_fc2_combine = True
            self._dedup_recomp_bypass = skip_fc2_combine
            self._dedup_sonic_meta = DedupSonicMeta(
                exp_src_m=exp_src_m,
                recv_dst_slots=recv_dst_slots,
                m_recv=m_recv,
                max_local_k=max_local_k,
                fp8_a2a_h=fp8_h,
                skip_fc2_combine=skip_fc2_combine,
                embed_mask=embed_mask,
                reverse_experts=reverse_experts,
                exp_src_p=exp_src_p if bwd_box is not None else None,
                bwd_box=bwd_box,
                cu_seqlens_gpu=cu_seqlens_gpu,
            )
            self._dedup_sonic_bypass_reduce = False
            tokens_per_expert = self._dedup_tokens_per_expert
            self._dedup_tokens_per_expert = None
            if reverse_experts and tokens_per_expert is not None:
                tokens_per_expert = tokens_per_expert.flip(0).contiguous()
            return global_input_tokens, tokens_per_expert, expert_probs

        expert_tokens, expert_probs = _DedupRecvExpand.apply(
            global_input_tokens,
            global_probs,
            exp_src_m,
            exp_src_p,
            recv_dst_slots,
            m_recv,
            max_local_k,
        )
        tokens_per_expert = self._dedup_tokens_per_expert
        self._dedup_tokens_per_expert = None
        return expert_tokens, tokens_per_expert, expert_probs

    def dedup_combine_preprocess(self, hidden_states):
        if not getattr(self, "_dedup_active", False):
            return orig_combine_preprocess(self, hidden_states)

        if getattr(self, "_dedup_sonic_bypass_reduce", False):
            self._dedup_sonic_bypass_reduce = False
            self._dedup_recv_dst_slots = None
            self._dedup_exp_src_m = None
            return hidden_states

        reduced_recv = _DedupRecvReduce.apply(
            hidden_states,
            self._dedup_recv_dst_slots,
            self._dedup_exp_src_m,
            self._dedup_m_recv,
            self._dedup_max_local_k,
        )
        self._dedup_recv_dst_slots = None
        self._dedup_exp_src_m = None
        return reduced_recv

    def dedup_token_combine(self, hidden_states, async_finish: bool = True, allocate_on_comm_stream: bool = True):
        if not getattr(self, "_dedup_active", False):
            return orig_token_combine(self, hidden_states, async_finish, allocate_on_comm_stream)

        if self.shared_experts is not None:
            self.shared_experts.wait_current_stream()

        if getattr(self, "_dedup_recomp_bypass", False):
            combined_tokens = _AllToAllBypassFwd.apply(
                self.ep_group,
                hidden_states,
                self.input_splits,
                self.output_splits,
                self.use_nccl_stream,
            )
            if self.shared_experts is not None:
                self.shared_experts.linear_fc2_forward(combined_tokens)
                self.shared_experts.post_forward_comm()
            return combined_tokens

        send_c = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
        comb_raw = send_c.new_empty((sum(self.input_splits), *send_c.shape[1:]))
        comb_handle = dist.all_to_all_single(
            comb_raw,
            send_c,
            output_split_sizes=self.input_splits,
            input_split_sizes=self.output_splits,
            group=self.ep_group,
            async_op=True,
        )
        self._dedup_comb_handle = comb_handle
        self._dedup_comb_send_ref = send_c
        combined_tokens = _AllToAllAsyncBwd.apply(
            self.ep_group,
            hidden_states,
            self.input_splits,
            self.output_splits,
            comb_raw,
            None,
            False,
        )
        if self.shared_experts is not None:
            self.shared_experts.linear_fc2_forward(combined_tokens)
            self.shared_experts.post_forward_comm()
        return combined_tokens

    def dedup_combine_postprocess(self, permutated_local_input_tokens):
        if not getattr(self, "_dedup_active", False):
            return orig_combine_postprocess(self, permutated_local_input_tokens)

        comb_handle = getattr(self, "_dedup_comb_handle", None)
        if comb_handle is not None:
            comb_handle.wait()
            self._dedup_comb_handle = None
            self._dedup_comb_send_ref = None

        t_len = self.hidden_shape_before_permute[0]
        ckpt_state = _get_ckpt_state()
        if getattr(self, "_dedup_recomp_bypass", False):
            y_cache = _get_recomp_cache(ckpt_state, "moe_y")
            cached_q = y_cache.get(id(self)) if y_cache is not None else None
            cached_routed = cached_q.pop(0) if cached_q else None
            if cached_routed is None:
                raise RuntimeError("[dedup_moe_a2a] recompute bypass active without cached routed output")
            if not _logged_recomp_bypass[0]:
                _logged_recomp_bypass[0] = True
                logger.info(
                    "[dedup_moe_a2a] recompute FC2+SwiGLU+Combine-A2A bypass ACTIVE (shape=%s, fp8=%s)",
                    tuple(cached_routed.shape),
                    getattr(self, "_dedup_fp8_active", False),
                )
            if getattr(self, "_dedup_fp8_active", False):
                output = _DedupSenderReduceFP8BypassFwd.apply(
                    permutated_local_input_tokens,
                    self._dedup_send_src_tok,
                    cached_routed,
                )
            else:
                output = _DedupSenderReduceBypassFwd.apply(
                    permutated_local_input_tokens,
                    self._dedup_send_src_tok,
                    cached_routed,
                )
        else:
            if getattr(self, "_dedup_fp8_active", False):
                output = _DedupSenderReduceFP8.apply(
                    permutated_local_input_tokens,
                    self._dedup_send_inv_pos,
                    self._dedup_send_src_tok,
                    t_len,
                    self.ep_size,
                    self._dedup_fp8_h,
                )
            else:
                output = _DedupSenderReduce.apply(
                    permutated_local_input_tokens,
                    self._dedup_send_inv_pos,
                    self._dedup_send_src_tok,
                    t_len,
                    self.ep_size,
                )
            output = output.view(self.hidden_shape)
            if (
                ckpt_state is not None
                and ckpt_state[0] == "fwd"
                and not torch.is_grad_enabled()
                and _can_use_moe_recomp_bypass(self, output)
            ):
                y_cache = _get_recomp_cache(ckpt_state, "moe_y")
                if y_cache is not None:
                    y_cache.setdefault(id(self), []).append(output.detach())

        if self.shared_experts is not None:
            shared_out = self.shared_experts.get_output()
            if not _try_defer_gr_shared(output, shared_out):
                output = output + shared_out

        self.probs = None
        self.routing_map = None
        _clear_dedup_state(self)
        return output

    from megatron.core.transformer.moe.moe_utils import (
        get_tokens_per_expert_and_token_count,
        switch_load_balancing_loss_func,
    )
    from megatron.core.transformer.moe.router import TopKRouter

    bound_list = [
        "MoEAlltoAllTokenDispatcher.dispatch_preprocess",
        "MoEAlltoAllTokenDispatcher.token_dispatch",
        "MoEAlltoAllTokenDispatcher.dispatch_postprocess",
        "MoEAlltoAllTokenDispatcher.combine_preprocess",
        "MoEAlltoAllTokenDispatcher.token_combine",
        "MoEAlltoAllTokenDispatcher.combine_postprocess",
    ]

    if hasattr(TopKRouter, "_apply_seq_aux_loss"):
        orig_apply_seq_aux_loss = TopKRouter._apply_seq_aux_loss

        def _fast_apply_seq_aux_loss(
            self,
            probs: torch.Tensor,
            scores_for_aux_loss: torch.Tensor,
            routing_map: Optional[torch.Tensor],
            seq_length: int,
            bsz: int,
            with_padding_mask: bool = False,
            packed_seq_params=None,
            local_tokens_per_expert: Optional[torch.Tensor] = None,
        ):
            if (
                not _DEDUP_ENABLED
                or getattr(self.config, "deterministic_mode", False)
                or getattr(self.config, "moe_expert_capacity_factor", None) is not None
                or getattr(self.config, "moe_token_dispatcher_type", None) != "alltoall"
            ):
                return orig_apply_seq_aux_loss(
                    self,
                    probs,
                    scores_for_aux_loss,
                    routing_map,
                    seq_length,
                    bsz,
                    with_padding_mask=with_padding_mask,
                    packed_seq_params=packed_seq_params,
                    local_tokens_per_expert=local_tokens_per_expert,
                )

            seq_aux_loss_coeff = self.get_aux_loss_coeff("seq_aux_loss")
            if seq_aux_loss_coeff == 0:
                return probs

            scores_for_aux_loss = scores_for_aux_loss.reshape(seq_length, -1)
            if routing_map is not None:
                routing_map = routing_map.reshape(seq_length, -1)
            else:
                assert bsz == 1, "precomputed tokens per expert need bsz == 1 for the seq aux loss"

            aux_loss_groups = self._get_aux_loss_groups(packed_seq_params)
            can_recomp_cache = _recomp_cache_config_ok(self.config)
            ckpt_state = _get_ckpt_state()
            cached_entry = None
            if can_recomp_cache and ckpt_state is not None and ckpt_state[0] == "bwd" and torch.is_grad_enabled():
                sa_cache = _get_recomp_cache(ckpt_state, "moe_seq_aux")
                if sa_cache is not None:
                    sa_q = sa_cache.get(id(self))
                    if sa_q:
                        cand = sa_q.pop(0)
                        if (
                            cand[3] == seq_length
                            and cand[4] == bsz
                            and cand[5] == bool(with_padding_mask)
                            and cand[0].device == probs.device
                        ):
                            cached_entry = cand

            if cached_entry is not None:
                global_tokens_per_expert, total_num_tokens, scale_num_tokens = (
                    cached_entry[0],
                    cached_entry[1],
                    cached_entry[2],
                )
                num_valid_tokens = (
                    routing_map.sum() // self.topk if (with_padding_mask and scale_num_tokens is None) else seq_length * bsz
                )
            else:
                global_tokens_per_expert, _local_num_tokens, total_num_tokens = (
                    get_tokens_per_expert_and_token_count(
                        routing_map=routing_map,
                        reduce_group=aux_loss_groups.loss_reduce_groups,
                        with_padding_mask=with_padding_mask,
                        topk=self.topk * bsz,
                        local_tokens_per_expert=local_tokens_per_expert,
                        num_local_tokens=seq_length,
                    )
                )
                if not with_padding_mask:
                    # Exact global valid-token count across loss_reduce_groups (avoids redundant AllReduce_Sum_u64).
                    scale_num_tokens = total_num_tokens * bsz
                    num_valid_tokens = seq_length * bsz
                elif bsz == 1:
                    # Dropless (capacity_factor is None) + bsz==1: every unpadded token has exact topk ones,
                    # so total_num_tokens (global_tokens_per_expert.sum() // topk) is the exact valid count.
                    scale_num_tokens = total_num_tokens.to(torch.int64) if torch.is_tensor(total_num_tokens) else total_num_tokens
                    num_valid_tokens = scale_num_tokens
                else:
                    scale_num_tokens = None
                    num_valid_tokens = routing_map.sum() // self.topk

                if can_recomp_cache and ckpt_state is not None and ckpt_state[0] == "fwd" and not torch.is_grad_enabled():
                    sa_cache = _get_recomp_cache(ckpt_state, "moe_seq_aux")
                    if sa_cache is not None:
                        sa_cache.setdefault(id(self), []).append(
                            (
                                global_tokens_per_expert.detach(),
                                total_num_tokens,
                                scale_num_tokens.detach() if torch.is_tensor(scale_num_tokens) else scale_num_tokens,
                                seq_length,
                                bsz,
                                bool(with_padding_mask),
                            )
                        )

            aux_loss = (
                switch_load_balancing_loss_func(
                    probs=scores_for_aux_loss,
                    tokens_per_expert=global_tokens_per_expert,
                    total_num_tokens=total_num_tokens,
                    topk=self.topk,
                    num_experts=self.config.num_moe_experts,
                    moe_aux_loss_coeff=seq_aux_loss_coeff,
                    fused=self.config.moe_router_aux_loss_fusion,
                    deterministic=self.config.deterministic_mode,
                )
                / bsz
            )

            probs = self.attach_and_log_load_balancing_loss(
                probs,
                seq_aux_loss_coeff,
                aux_loss,
                "seq_load_balancing_loss",
                aux_loss_groups.metric_reduce_group,
                avg_group=aux_loss_groups.metric_avg_group,
                needs_dp_avg=aux_loss_groups.metric_needs_dp_avg,
                valid_token_count=num_valid_tokens,
                aux_loss_logging_reduce_groups=aux_loss_groups.metric_pre_reduce_groups,
                aux_loss_scale_reduce_groups=aux_loss_groups.loss_reduce_groups,
                aux_loss_scale_num_tokens=scale_num_tokens,
            )
            return probs

        TopKRouter._apply_seq_aux_loss = _fast_apply_seq_aux_loss
        bound_list.append("TopKRouter._apply_seq_aux_loss")

    _ensure_checkpoint_tracking()
    MoEAlltoAllTokenDispatcher.dispatch_preprocess = dedup_dispatch_preprocess
    MoEAlltoAllTokenDispatcher.token_dispatch = dedup_token_dispatch
    MoEAlltoAllTokenDispatcher.dispatch_postprocess = dedup_dispatch_postprocess
    MoEAlltoAllTokenDispatcher.combine_preprocess = dedup_combine_preprocess
    MoEAlltoAllTokenDispatcher.token_combine = dedup_token_combine
    MoEAlltoAllTokenDispatcher.combine_postprocess = dedup_combine_postprocess

    record(
        _PATCH_NAME,
        bound=tuple(bound_list),
    )
    _PATCH_APPLIED = True
    logger.info(
        "[dedup_moe_a2a] EP-rank deduplicated MoE All-to-All dispatcher installed (fp8_a2a=%s)",
        _FP8_A2A_ENABLED,
    )
    return True


# Public aliases for SonicExpertsForward integration (no private cross-module imports).
fp8_packed_bf16_cols = _fp8_packed_bf16_cols
reduce_rows = _reduce_rows
reduce_rows_fp8_pack = _reduce_rows_fp8_pack
scatter_1d_bijective = _scatter_1d_bijective
unpack_fp8_to_bf16 = _unpack_fp8_to_bf16
