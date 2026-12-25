"""Block-level BF16 Tensor Core GQAK forward & 2-pass L2-wave CSR/atomic backward for Qwen4 QSA."""

from __future__ import annotations

import logging

import torch
from torch import Tensor

logger = logging.getLogger(__name__)
_wired = False
_use_gqak = True
_bwd_mode = "csr"

_GQAK_BLOCK_B = 8
_GQAK_NUM_WARPS = 4
_GQAK_NUM_STAGES = 2
_CSR_Q_WAVE = 4096
_CSR_CHUNK_Q = 512
_CSR_TARGET_M = 64
_CSR_MAX_TRITON_K = 1024
_LOG2E = 1.4426950408889634

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except Exception:  # pragma: no cover
    _HAVE_TRITON = False


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


if _HAVE_TRITON:

    @triton.jit
    def _gqa_delta_kernel(
        do_ptr,
        out_ptr,
        delta_ptr,
        S_q,
        B,
        H,
        do_sm,
        do_sb,
        do_sh,
        do_sd: tl.constexpr,
        o_sm,
        o_sb,
        o_sh,
        o_sd: tl.constexpr,
        dl_sb,
        dl_sm,
        dl_sh,
        VALUE_DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_DV: tl.constexpr,
    ):
        q_idx = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        h_blk = tl.program_id(2).to(tl.int64)
        offs_h = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
        offs_dv = tl.arange(0, BLOCK_DV)
        h_mask = offs_h < H
        dv_mask = offs_dv < VALUE_DIM
        mask = h_mask[:, None] & dv_mask[None, :]

        do = tl.load(
            do_ptr + q_idx * do_sm + b * do_sb + offs_h[:, None] * do_sh + offs_dv[None, :] * do_sd,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        o = tl.load(
            out_ptr + q_idx * o_sm + b * o_sb + offs_h[:, None] * o_sh + offs_dv[None, :] * o_sd,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        d = tl.sum(do * o, axis=1)
        tl.store(delta_ptr + b * dl_sb + q_idx * dl_sm + offs_h * dl_sh, d, mask=h_mask)

    @triton.jit
    def _gqa_fwd_v2_kernel(
        query_ptr,
        key_ptr,
        value_ptr,
        sel_ptr,
        n_valid_ptr,
        doc_start_ptr,
        tail_base_ptr,
        q_pos_ptr,
        out_ptr,
        lse_ptr,
        softmax_scale_log2,
        S_kv,
        q_sm,
        q_sb,
        q_sh,
        q_sd: tl.constexpr,
        k_ss,
        k_sb,
        k_sg,
        k_sd: tl.constexpr,
        v_ss,
        v_sb,
        v_sg,
        v_sd: tl.constexpr,
        sel_sb,
        sel_sm,
        sel_sk: tl.constexpr,
        nv_sb,
        nv_sm,
        ds_sb,
        ds_sm,
        tb_sb,
        tb_sm,
        qp_sb,
        qp_sm,
        o_sm,
        o_sb,
        o_sh,
        o_sd: tl.constexpr,
        l_sb,
        l_sm,
        l_sh,
        R: tl.constexpr,
        C: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        VALUE_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_DV: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_K: tl.constexpr,
        TAIL_N: tl.constexpr,
        MMA_ROWS: tl.constexpr,
        BLK_IS_U16: tl.constexpr,
        INPUT_PREC: tl.constexpr,
    ):
        q_idx = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        g = tl.program_id(2).to(tl.int64)
        h0 = g * R
        LN2: tl.constexpr = 0.6931471805599453

        offs_r = tl.arange(0, MMA_ROWS)
        offs_d = tl.arange(0, BLOCK_D)
        offs_dv = tl.arange(0, BLOCK_DV)
        r_valid = offs_r < R
        d_mask = offs_d < HEAD_DIM
        dv_mask = offs_dv < VALUE_DIM

        n_blk = tl.load(n_valid_ptr + b * nv_sb + q_idx * nv_sm)
        d_start = tl.load(doc_start_ptr + b * ds_sb + q_idx * ds_sm)
        t_base = tl.load(tail_base_ptr + b * tb_sb + q_idx * tb_sm)
        qpos = tl.load(q_pos_ptr + b * qp_sb + q_idx * qp_sm)

        q = tl.load(
            query_ptr + q_idx * q_sm + b * q_sb + (h0 + offs_r)[:, None] * q_sh + offs_d[None, :] * q_sd,
            mask=r_valid[:, None] & d_mask[None, :],
            other=0.0,
        )

        m_i = tl.full((MMA_ROWS,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((MMA_ROWS,), dtype=tl.float32)
        acc = tl.zeros((MMA_ROWS, BLOCK_DV), dtype=tl.float32)

        # Peeled tail prologue covers pos=0..C-2 and partial current blocks outside main loop.
        if (t_base <= qpos) & (t_base >= 0) & (t_base < S_kv):
            offs_t = tl.arange(0, TAIL_N)
            t_tok = t_base + offs_t
            t_valid = (offs_t < C) & (t_tok < S_kv) & (t_tok <= qpos)
            t_tok64 = t_tok.to(tl.int64)
            k_t = tl.load(
                key_ptr + t_tok64[:, None] * k_ss + b * k_sb + g * k_sg + offs_d[None, :] * k_sd,
                mask=t_valid[:, None] & d_mask[None, :],
                other=0.0,
            )
            s_t = tl.dot(q, tl.trans(k_t), input_precision=INPUT_PREC, out_dtype=tl.float32) * softmax_scale_log2
            s_t = tl.where(t_valid[None, :], s_t, -float("inf"))
            m_t = tl.max(s_t, axis=1)
            m_t_safe = tl.where(m_t > -float("inf"), m_t, 0.0)
            p_t = tl.where(t_valid[None, :], tl.math.exp2(s_t - m_t_safe[:, None]), 0.0)
            l_i = tl.sum(p_t, axis=1)
            m_i = m_t
            v_t = tl.load(
                value_ptr + t_tok64[:, None] * v_ss + b * v_sb + g * v_sg + offs_dv[None, :] * v_sd,
                mask=t_valid[:, None] & dv_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(p_t.to(v_t.dtype), v_t, input_precision=INPUT_PREC, out_dtype=tl.float32)

        offs_c = tl.arange(0, C)
        sel_row_ptr = sel_ptr + b * sel_sb + q_idx * sel_sm
        for b0 in range(0, n_blk, BLOCK_B):
            offs_b = b0 + tl.arange(0, BLOCK_B)
            b_mask = offs_b < n_blk
            blk_raw = tl.load(sel_row_ptr + offs_b * sel_sk, mask=b_mask, other=0)
            blk = (blk_raw.to(tl.int32) & 0xFFFF) if BLK_IS_U16 else blk_raw.to(tl.int32)
            tok_2d = d_start + blk[:, None] * C + offs_c[None, :]
            valid_2d = b_mask[:, None] & (tok_2d >= 0) & (tok_2d < S_kv) & (tok_2d <= qpos)
            tok = tl.reshape(tok_2d, (BLOCK_K,))
            valid = tl.reshape(valid_2d, (BLOCK_K,))
            tok64 = tok.to(tl.int64)

            k = tl.load(
                key_ptr + tok64[:, None] * k_ss + b * k_sb + g * k_sg + offs_d[None, :] * k_sd,
                mask=valid[:, None] & d_mask[None, :],
                other=0.0,
            )
            s = tl.dot(q, tl.trans(k), input_precision=INPUT_PREC, out_dtype=tl.float32) * softmax_scale_log2
            s = tl.where(valid[None, :], s, -float("inf"))

            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            m_new_safe = tl.where(m_new > -float("inf"), m_new, 0.0)
            alpha = tl.where(m_i > -float("inf"), tl.math.exp2(m_i - m_new_safe), 0.0)
            p = tl.where(valid[None, :], tl.math.exp2(s - m_new_safe[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            m_i = m_new

            v = tl.load(
                value_ptr + tok64[:, None] * v_ss + b * v_sb + g * v_sg + offs_dv[None, :] * v_sd,
                mask=valid[:, None] & dv_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(p.to(v.dtype), v, acc=acc, input_precision=INPUT_PREC, out_dtype=tl.float32)

        has_valid = l_i > 0.0
        denom = tl.where(has_valid, l_i, 1.0)
        out = tl.where(has_valid[:, None], acc / denom[:, None], 0.0)
        # Store +inf on empty rows so backward exp(s - lse) evaluates cleanly to 0.0.
        lse = tl.where(has_valid, m_i * LN2 + tl.log(denom), float("inf"))

        tl.store(
            out_ptr + q_idx * o_sm + b * o_sb + (h0 + offs_r)[:, None] * o_sh + offs_dv[None, :] * o_sd,
            out.to(out_ptr.dtype.element_ty),
            mask=r_valid[:, None] & dv_mask[None, :],
        )
        tl.store(lse_ptr + b * l_sb + q_idx * l_sm + (h0 + offs_r) * l_sh, lse, mask=r_valid)

    @triton.jit
    def _gqa_bwd_v2_atomic_kernel(
        query_ptr,
        key_ptr,
        value_ptr,
        sel_ptr,
        n_valid_ptr,
        doc_start_ptr,
        tail_base_ptr,
        q_pos_ptr,
        do_ptr,
        delta_ptr,
        lse_ptr,
        gq_ptr,
        gk_ptr,
        gv_ptr,
        softmax_scale,
        softmax_scale_log2,
        S_kv,
        q_sm,
        q_sb,
        q_sh,
        q_sd: tl.constexpr,
        k_ss,
        k_sb,
        k_sg,
        k_sd: tl.constexpr,
        v_ss,
        v_sb,
        v_sg,
        v_sd: tl.constexpr,
        sel_sb,
        sel_sm,
        sel_sk: tl.constexpr,
        nv_sb,
        nv_sm,
        ds_sb,
        ds_sm,
        tb_sb,
        tb_sm,
        qp_sb,
        qp_sm,
        do_sm,
        do_sb,
        do_sh,
        do_sd: tl.constexpr,
        dl_sb,
        dl_sm,
        dl_sh,
        l_sb,
        l_sm,
        l_sh,
        gq_sm,
        gq_sb,
        gq_sh,
        gq_sd: tl.constexpr,
        gk_ss,
        gk_sb,
        gk_sg,
        gk_sd: tl.constexpr,
        gv_ss,
        gv_sb,
        gv_sg,
        gv_sd: tl.constexpr,
        R: tl.constexpr,
        C: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        VALUE_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_DV: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_K: tl.constexpr,
        TAIL_N: tl.constexpr,
        MMA_ROWS: tl.constexpr,
        BLK_IS_U16: tl.constexpr,
        INPUT_PREC: tl.constexpr,
    ):
        q_idx = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        g = tl.program_id(2).to(tl.int64)
        h0 = g * R
        LOG2E: tl.constexpr = 1.4426950408889634

        offs_r = tl.arange(0, MMA_ROWS)
        offs_d = tl.arange(0, BLOCK_D)
        offs_dv = tl.arange(0, BLOCK_DV)
        r_valid = offs_r < R
        d_mask = offs_d < HEAD_DIM
        dv_mask = offs_dv < VALUE_DIM
        rd_mask = r_valid[:, None] & d_mask[None, :]
        rdv_mask = r_valid[:, None] & dv_mask[None, :]

        n_blk = tl.load(n_valid_ptr + b * nv_sb + q_idx * nv_sm)
        d_start = tl.load(doc_start_ptr + b * ds_sb + q_idx * ds_sm)
        t_base = tl.load(tail_base_ptr + b * tb_sb + q_idx * tb_sm)
        qpos = tl.load(q_pos_ptr + b * qp_sb + q_idx * qp_sm)

        q = tl.load(
            query_ptr + q_idx * q_sm + b * q_sb + (h0 + offs_r)[:, None] * q_sh + offs_d[None, :] * q_sd,
            mask=rd_mask,
            other=0.0,
        )
        do = tl.load(
            do_ptr + q_idx * do_sm + b * do_sb + (h0 + offs_r)[:, None] * do_sh + offs_dv[None, :] * do_sd,
            mask=rdv_mask,
            other=0.0,
        )
        lse = (
            tl.load(
                lse_ptr + b * l_sb + q_idx * l_sm + (h0 + offs_r) * l_sh,
                mask=r_valid,
                other=float("inf"),
            )
            * LOG2E
        )
        delta = tl.load(
            delta_ptr + b * dl_sb + q_idx * dl_sm + (h0 + offs_r) * dl_sh,
            mask=r_valid,
            other=0.0,
        )

        dq = tl.zeros((MMA_ROWS, BLOCK_D), dtype=tl.float32)

        if (t_base <= qpos) & (t_base >= 0) & (t_base < S_kv):
            offs_t = tl.arange(0, TAIL_N)
            t_tok = t_base + offs_t
            t_valid = (offs_t < C) & (t_tok < S_kv) & (t_tok <= qpos)
            t_tok64 = t_tok.to(tl.int64)
            k_t = tl.load(
                key_ptr + t_tok64[:, None] * k_ss + b * k_sb + g * k_sg + offs_d[None, :] * k_sd,
                mask=t_valid[:, None] & d_mask[None, :],
                other=0.0,
            )
            v_t = tl.load(
                value_ptr + t_tok64[:, None] * v_ss + b * v_sb + g * v_sg + offs_dv[None, :] * v_sd,
                mask=t_valid[:, None] & dv_mask[None, :],
                other=0.0,
            )
            s_t = tl.dot(q, tl.trans(k_t), input_precision=INPUT_PREC, out_dtype=tl.float32) * softmax_scale_log2
            p_t = tl.where(r_valid[:, None] & t_valid[None, :], tl.math.exp2(s_t - lse[:, None]), 0.0)
            dp_t = tl.dot(do, tl.trans(v_t), input_precision=INPUT_PREC, out_dtype=tl.float32)
            ds_t = tl.where(r_valid[:, None] & t_valid[None, :], p_t * (dp_t - delta[:, None]) * softmax_scale, 0.0)
            dq = tl.dot(ds_t.to(k_t.dtype), k_t, acc=dq, input_precision=INPUT_PREC, out_dtype=tl.float32)
            dv_t = tl.dot(tl.trans(p_t).to(do.dtype), do, input_precision=INPUT_PREC, out_dtype=tl.float32)
            dk_t = tl.dot(tl.trans(ds_t).to(q.dtype), q, input_precision=INPUT_PREC, out_dtype=tl.float32)
            tl.atomic_add(
                gv_ptr + t_tok64[:, None] * gv_ss + b * gv_sb + g * gv_sg + offs_dv[None, :] * gv_sd,
                dv_t,
                mask=t_valid[:, None] & dv_mask[None, :],
                sem="relaxed",
            )
            tl.atomic_add(
                gk_ptr + t_tok64[:, None] * gk_ss + b * gk_sb + g * gk_sg + offs_d[None, :] * gk_sd,
                dk_t,
                mask=t_valid[:, None] & d_mask[None, :],
                sem="relaxed",
            )

        offs_c = tl.arange(0, C)
        sel_row_ptr = sel_ptr + b * sel_sb + q_idx * sel_sm
        for b0 in range(0, n_blk, BLOCK_B):
            offs_b = b0 + tl.arange(0, BLOCK_B)
            b_mask = offs_b < n_blk
            blk_raw = tl.load(sel_row_ptr + offs_b * sel_sk, mask=b_mask, other=0)
            blk = (blk_raw.to(tl.int32) & 0xFFFF) if BLK_IS_U16 else blk_raw.to(tl.int32)
            tok_2d = d_start + blk[:, None] * C + offs_c[None, :]
            valid_2d = b_mask[:, None] & (tok_2d >= 0) & (tok_2d < S_kv) & (tok_2d <= qpos)
            tok = tl.reshape(tok_2d, (BLOCK_K,))
            valid = tl.reshape(valid_2d, (BLOCK_K,))
            tok64 = tok.to(tl.int64)

            k = tl.load(
                key_ptr + tok64[:, None] * k_ss + b * k_sb + g * k_sg + offs_d[None, :] * k_sd,
                mask=valid[:, None] & d_mask[None, :],
                other=0.0,
            )
            v = tl.load(
                value_ptr + tok64[:, None] * v_ss + b * v_sb + g * v_sg + offs_dv[None, :] * v_sd,
                mask=valid[:, None] & dv_mask[None, :],
                other=0.0,
            )
            s = tl.dot(q, tl.trans(k), input_precision=INPUT_PREC, out_dtype=tl.float32) * softmax_scale_log2
            p = tl.where(r_valid[:, None] & valid[None, :], tl.math.exp2(s - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PREC, out_dtype=tl.float32)
            ds = tl.where(r_valid[:, None] & valid[None, :], p * (dp - delta[:, None]) * softmax_scale, 0.0)
            dq = tl.dot(ds.to(k.dtype), k, acc=dq, input_precision=INPUT_PREC, out_dtype=tl.float32)
            dv_blk = tl.dot(tl.trans(p).to(do.dtype), do, input_precision=INPUT_PREC, out_dtype=tl.float32)
            dk_blk = tl.dot(tl.trans(ds).to(q.dtype), q, input_precision=INPUT_PREC, out_dtype=tl.float32)
            tl.atomic_add(
                gv_ptr + tok64[:, None] * gv_ss + b * gv_sb + g * gv_sg + offs_dv[None, :] * gv_sd,
                dv_blk,
                mask=valid[:, None] & dv_mask[None, :],
                sem="relaxed",
            )
            tl.atomic_add(
                gk_ptr + tok64[:, None] * gk_ss + b * gk_sb + g * gk_sg + offs_d[None, :] * gk_sd,
                dk_blk,
                mask=valid[:, None] & d_mask[None, :],
                sem="relaxed",
            )

        tl.store(
            gq_ptr + q_idx * gq_sm + b * gq_sb + (h0 + offs_r)[:, None] * gq_sh + offs_d[None, :] * gq_sd,
            dq.to(gq_ptr.dtype.element_ty),
            mask=rd_mask,
        )

    @triton.jit
    def _gqa_bwd_dq_kernel(
        query_ptr,
        key_ptr,
        value_ptr,
        sel_ptr,
        n_valid_ptr,
        doc_start_ptr,
        tail_base_ptr,
        q_pos_ptr,
        do_ptr,
        delta_ptr,
        lse_ptr,
        gq_ptr,
        gk_ptr,
        gv_ptr,
        softmax_scale,
        softmax_scale_log2,
        S_kv,
        q_sm,
        q_sb,
        q_sh,
        q_sd: tl.constexpr,
        k_ss,
        k_sb,
        k_sg,
        k_sd: tl.constexpr,
        v_ss,
        v_sb,
        v_sg,
        v_sd: tl.constexpr,
        sel_sb,
        sel_sm,
        sel_sk: tl.constexpr,
        nv_sb,
        nv_sm,
        ds_sb,
        ds_sm,
        tb_sb,
        tb_sm,
        qp_sb,
        qp_sm,
        do_sm,
        do_sb,
        do_sh,
        do_sd: tl.constexpr,
        dl_sb,
        dl_sm,
        dl_sh,
        l_sb,
        l_sm,
        l_sh,
        gq_sm,
        gq_sb,
        gq_sh,
        gq_sd: tl.constexpr,
        gk_ss,
        gk_sb,
        gk_sg,
        gk_sd: tl.constexpr,
        gv_ss,
        gv_sb,
        gv_sg,
        gv_sd: tl.constexpr,
        R: tl.constexpr,
        C: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        VALUE_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_DV: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_K: tl.constexpr,
        TAIL_N: tl.constexpr,
        MMA_ROWS: tl.constexpr,
        BLK_IS_U16: tl.constexpr,
        INPUT_PREC: tl.constexpr,
    ):
        q_idx = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        g = tl.program_id(2).to(tl.int64)
        h0 = g * R
        LOG2E: tl.constexpr = 1.4426950408889634

        offs_r = tl.arange(0, MMA_ROWS)
        offs_d = tl.arange(0, BLOCK_D)
        offs_dv = tl.arange(0, BLOCK_DV)
        r_valid = offs_r < R
        d_mask = offs_d < HEAD_DIM
        dv_mask = offs_dv < VALUE_DIM
        rd_mask = r_valid[:, None] & d_mask[None, :]
        rdv_mask = r_valid[:, None] & dv_mask[None, :]

        n_blk = tl.load(n_valid_ptr + b * nv_sb + q_idx * nv_sm)
        d_start = tl.load(doc_start_ptr + b * ds_sb + q_idx * ds_sm)
        t_base = tl.load(tail_base_ptr + b * tb_sb + q_idx * tb_sm)
        qpos = tl.load(q_pos_ptr + b * qp_sb + q_idx * qp_sm)

        q = tl.load(
            query_ptr + q_idx * q_sm + b * q_sb + (h0 + offs_r)[:, None] * q_sh + offs_d[None, :] * q_sd,
            mask=rd_mask,
            other=0.0,
        )
        do = tl.load(
            do_ptr + q_idx * do_sm + b * do_sb + (h0 + offs_r)[:, None] * do_sh + offs_dv[None, :] * do_sd,
            mask=rdv_mask,
            other=0.0,
        )
        lse = (
            tl.load(
                lse_ptr + b * l_sb + q_idx * l_sm + (h0 + offs_r) * l_sh,
                mask=r_valid,
                other=float("inf"),
            )
            * LOG2E
        )
        delta = tl.load(
            delta_ptr + b * dl_sb + q_idx * dl_sm + (h0 + offs_r) * dl_sh,
            mask=r_valid,
            other=0.0,
        )

        dq = tl.zeros((MMA_ROWS, BLOCK_D), dtype=tl.float32)

        # Tail dK/dV has max contention C-1 (<=3) and avoids inserting partial tail blocks into CSR.
        if (t_base <= qpos) & (t_base >= 0) & (t_base < S_kv):
            offs_t = tl.arange(0, TAIL_N)
            t_tok = t_base + offs_t
            t_valid = (offs_t < C) & (t_tok < S_kv) & (t_tok <= qpos)
            t_tok64 = t_tok.to(tl.int64)
            k_t = tl.load(
                key_ptr + t_tok64[:, None] * k_ss + b * k_sb + g * k_sg + offs_d[None, :] * k_sd,
                mask=t_valid[:, None] & d_mask[None, :],
                other=0.0,
            )
            v_t = tl.load(
                value_ptr + t_tok64[:, None] * v_ss + b * v_sb + g * v_sg + offs_dv[None, :] * v_sd,
                mask=t_valid[:, None] & dv_mask[None, :],
                other=0.0,
            )
            s_t = tl.dot(q, tl.trans(k_t), input_precision=INPUT_PREC, out_dtype=tl.float32) * softmax_scale_log2
            p_t = tl.where(r_valid[:, None] & t_valid[None, :], tl.math.exp2(s_t - lse[:, None]), 0.0)
            dp_t = tl.dot(do, tl.trans(v_t), input_precision=INPUT_PREC, out_dtype=tl.float32)
            ds_t = tl.where(r_valid[:, None] & t_valid[None, :], p_t * (dp_t - delta[:, None]) * softmax_scale, 0.0)
            dq = tl.dot(ds_t.to(k_t.dtype), k_t, acc=dq, input_precision=INPUT_PREC, out_dtype=tl.float32)
            dv_t = tl.dot(tl.trans(p_t).to(do.dtype), do, input_precision=INPUT_PREC, out_dtype=tl.float32)
            dk_t = tl.dot(tl.trans(ds_t).to(q.dtype), q, input_precision=INPUT_PREC, out_dtype=tl.float32)
            tl.atomic_add(
                gv_ptr + t_tok64[:, None] * gv_ss + b * gv_sb + g * gv_sg + offs_dv[None, :] * gv_sd,
                dv_t,
                mask=t_valid[:, None] & dv_mask[None, :],
                sem="relaxed",
            )
            tl.atomic_add(
                gk_ptr + t_tok64[:, None] * gk_ss + b * gk_sb + g * gk_sg + offs_d[None, :] * gk_sd,
                dk_t,
                mask=t_valid[:, None] & d_mask[None, :],
                sem="relaxed",
            )

        offs_c = tl.arange(0, C)
        sel_row_ptr = sel_ptr + b * sel_sb + q_idx * sel_sm
        for b0 in range(0, n_blk, BLOCK_B):
            offs_b = b0 + tl.arange(0, BLOCK_B)
            b_mask = offs_b < n_blk
            blk_raw = tl.load(sel_row_ptr + offs_b * sel_sk, mask=b_mask, other=0)
            blk = (blk_raw.to(tl.int32) & 0xFFFF) if BLK_IS_U16 else blk_raw.to(tl.int32)
            tok_2d = d_start + blk[:, None] * C + offs_c[None, :]
            valid_2d = b_mask[:, None] & (tok_2d >= 0) & (tok_2d < S_kv) & (tok_2d <= qpos)
            tok = tl.reshape(tok_2d, (BLOCK_K,))
            valid = tl.reshape(valid_2d, (BLOCK_K,))
            tok64 = tok.to(tl.int64)

            k = tl.load(
                key_ptr + tok64[:, None] * k_ss + b * k_sb + g * k_sg + offs_d[None, :] * k_sd,
                mask=valid[:, None] & d_mask[None, :],
                other=0.0,
            )
            s = tl.dot(q, tl.trans(k), input_precision=INPUT_PREC, out_dtype=tl.float32) * softmax_scale_log2
            p = tl.where(r_valid[:, None] & valid[None, :], tl.math.exp2(s - lse[:, None]), 0.0)
            v = tl.load(
                value_ptr + tok64[:, None] * v_ss + b * v_sb + g * v_sg + offs_dv[None, :] * v_sd,
                mask=valid[:, None] & dv_mask[None, :],
                other=0.0,
            )
            dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PREC, out_dtype=tl.float32)
            ds = tl.where(r_valid[:, None] & valid[None, :], p * (dp - delta[:, None]) * softmax_scale, 0.0)
            dq = tl.dot(ds.to(k.dtype), k, acc=dq, input_precision=INPUT_PREC, out_dtype=tl.float32)

        tl.store(
            gq_ptr + q_idx * gq_sm + b * gq_sb + (h0 + offs_r)[:, None] * gq_sh + offs_d[None, :] * gq_sd,
            dq.to(gq_ptr.dtype.element_ty),
            mask=rd_mask,
        )

    @triton.jit
    def _gqa_bwd_dkv_superblk_kernel(
        query_ptr,
        key_ptr,
        value_ptr,
        do_ptr,
        delta_ptr,
        lse_ptr,
        q_pos_ptr,
        task_sb_ptr,
        task_start_ptr,
        task_end_ptr,
        csr_q_ptr,
        csr_mask_ptr,
        gk_ptr,
        gv_ptr,
        softmax_scale,
        S_kv,
        b_idx,
        q_w0,
        q_sm,
        q_sb,
        q_sh,
        q_sd: tl.constexpr,
        k_ss,
        k_sb_s,
        k_sg,
        k_sd: tl.constexpr,
        v_ss,
        v_sb_s,
        v_sg,
        v_sd: tl.constexpr,
        do_sm,
        do_sb,
        do_sh,
        do_sd: tl.constexpr,
        dl_sb,
        dl_sm,
        dl_sh,
        l_sb,
        l_sm,
        l_sh,
        qp_sb,
        qp_sm,
        gk_ss,
        gk_sb,
        gk_sg,
        gk_sd: tl.constexpr,
        gv_ss,
        gv_sb,
        gv_sg,
        gv_sd: tl.constexpr,
        R: tl.constexpr,
        R_PAD: tl.constexpr,
        C: tl.constexpr,
        SB_TOKENS: tl.constexpr,
        BQ: tl.constexpr,
        M_ROWS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        VALUE_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_DV: tl.constexpr,
        INPUT_PREC: tl.constexpr,
    ):
        task_id = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        b64 = tl.cast(b_idx, tl.int64)
        h0 = g * R

        sb_start = tl.load(task_sb_ptr + task_id)
        t_start = tl.load(task_start_ptr + task_id)
        t_end = tl.load(task_end_ptr + task_id)

        offs_k = tl.arange(0, SB_TOKENS)
        offs_d = tl.arange(0, BLOCK_D)
        offs_dv = tl.arange(0, BLOCK_DV)
        d_mask = offs_d < HEAD_DIM
        dv_mask = offs_dv < VALUE_DIM

        tok_k = sb_start + offs_k
        k_in_bounds = (tok_k >= 0) & (tok_k < S_kv)
        tok_k64 = tok_k.to(tl.int64)
        sub_bit_of_k = (1 << (offs_k // C)).to(tl.int32)

        k_sb = tl.load(
            key_ptr + tok_k64[:, None] * k_ss + b64 * k_sb_s + g * k_sg + offs_d[None, :] * k_sd,
            mask=k_in_bounds[:, None] & d_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )
        v_sb = tl.load(
            value_ptr + tok_k64[:, None] * v_ss + b64 * v_sb_s + g * v_sg + offs_dv[None, :] * v_sd,
            mask=k_in_bounds[:, None] & dv_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )

        dk_acc = tl.zeros((SB_TOKENS, BLOCK_D), dtype=tl.float32)
        dv_acc = tl.zeros((SB_TOKENS, BLOCK_DV), dtype=tl.float32)
        used_k = tl.zeros((SB_TOKENS,), dtype=tl.int32)

        offs_m = tl.arange(0, M_ROWS)
        iq = offs_m // R_PAD
        ir = offs_m % R_PAD
        r_ok = ir < R

        for e0 in range(t_start, t_end, BQ):
            e_idx = e0 + iq
            e_in_range = e_idx < t_end
            m_valid = e_in_range & r_ok

            q_loc = tl.load(csr_q_ptr + e_idx, mask=e_in_range, other=0, eviction_policy="evict_first")
            q_glob = q_w0 + q_loc
            q_glob64 = q_glob.to(tl.int64)

            # Stage 1: Q load + S dot + softmax P (minimal live range to avoid register spills).
            q_tile = tl.load(
                query_ptr + q_glob64[:, None] * q_sm + b64 * q_sb + (h0 + ir)[:, None] * q_sh + offs_d[None, :] * q_sd,
                mask=m_valid[:, None] & d_mask[None, :],
                other=0.0,
                eviction_policy="evict_last",
            )
            s = tl.dot(q_tile, tl.trans(k_sb), input_precision=INPUT_PREC, out_dtype=tl.float32) * softmax_scale
            lse_m = tl.load(
                lse_ptr + b64 * l_sb + q_glob64 * l_sm + (h0 + ir) * l_sh,
                mask=m_valid,
                other=float("inf"),
                eviction_policy="evict_first",
            )
            smask = tl.load(csr_mask_ptr + e_idx, mask=e_in_range, other=0, eviction_policy="evict_first")
            qpos_m = tl.load(
                q_pos_ptr + b64 * qp_sb + q_glob64 * qp_sm,
                mask=m_valid,
                other=-1,
                eviction_policy="evict_first",
            )
            pair_valid = (
                m_valid[:, None]
                & k_in_bounds[None, :]
                & ((smask[:, None] & sub_bit_of_k[None, :]) != 0)
                & (tok_k[None, :] <= qpos_m[:, None])
            )
            used_k += tl.sum(pair_valid.to(tl.int32), axis=0)
            p = tl.where(pair_valid, tl.exp(s - lse_m[:, None]), 0.0)

            # Stage 2: dO load + dP dot + eager dtype cast + dV/dK accumulation.
            do_tile = tl.load(
                do_ptr
                + q_glob64[:, None] * do_sm
                + b64 * do_sb
                + (h0 + ir)[:, None] * do_sh
                + offs_dv[None, :] * do_sd,
                mask=m_valid[:, None] & dv_mask[None, :],
                other=0.0,
                eviction_policy="evict_last",
            )
            dp = tl.dot(do_tile, tl.trans(v_sb), input_precision=INPUT_PREC, out_dtype=tl.float32)
            delta_m = tl.load(
                delta_ptr + b64 * dl_sb + q_glob64 * dl_sm + (h0 + ir) * dl_sh,
                mask=m_valid,
                other=0.0,
                eviction_policy="evict_first",
            )
            ds = tl.where(p != 0.0, p * (dp - delta_m[:, None]) * softmax_scale, 0.0).to(q_tile.dtype)
            p_cast = p.to(do_tile.dtype)

            dv_acc = tl.dot(
                tl.trans(p_cast),
                do_tile,
                acc=dv_acc,
                input_precision=INPUT_PREC,
                out_dtype=tl.float32,
            )
            dk_acc = tl.dot(
                tl.trans(ds),
                q_tile,
                acc=dk_acc,
                input_precision=INPUT_PREC,
                out_dtype=tl.float32,
            )

        w_mask = k_in_bounds & (used_k > 0)
        tl.atomic_add(
            gv_ptr + tok_k64[:, None] * gv_ss + b64 * gv_sb + g * gv_sg + offs_dv[None, :] * gv_sd,
            dv_acc,
            mask=w_mask[:, None] & dv_mask[None, :],
            sem="relaxed",
        )
        tl.atomic_add(
            gk_ptr + tok_k64[:, None] * gk_ss + b64 * gk_sb + g * gk_sg + offs_d[None, :] * gk_sd,
            dk_acc,
            mask=w_mask[:, None] & d_mask[None, :],
            sem="relaxed",
        )

    @triton.jit
    def _seg_or_combine(mask_a, flag_a, mask_b, flag_b):
        """Associative segmented prefix-OR for merging consecutive blocks in the same superblock."""
        return tl.where(flag_b != 0, mask_b, mask_a | mask_b), flag_a | flag_b

    @triton.jit
    def _csr_hist_kernel(
        sel_ptr,
        nv_ptr,
        ds_ptr,
        sb_counts_ptr,
        q_w0,
        w_q,
        b_idx,
        S_kv,
        N_SB,
        sel_sb,
        sel_sm,
        sel_sk: tl.constexpr,
        nv_sb,
        nv_sm,
        ds_sb,
        ds_sm,
        C: tl.constexpr,
        SB_TOKENS: tl.constexpr,
        K_PAD: tl.constexpr,
        BLK_IS_U16: tl.constexpr,
    ):
        q_loc = tl.program_id(0).to(tl.int64)
        if q_loc >= w_q:
            return
        q_glob = q_w0 + q_loc
        b64 = tl.cast(b_idx, tl.int64)
        nv = tl.load(nv_ptr + b64 * nv_sb + q_glob * nv_sm)
        if nv <= 0:
            return
        ds = tl.load(ds_ptr + b64 * ds_sb + q_glob * ds_sm)
        row_ptr = sel_ptr + b64 * sel_sb + q_glob * sel_sm

        offs = tl.arange(0, K_PAD)
        valid = offs < nv
        blk_raw = tl.load(row_ptr + offs * sel_sk, mask=valid, other=0)
        blk = (blk_raw.to(tl.int32) & 0xFFFF) if BLK_IS_U16 else blk_raw.to(tl.int32)
        tok0 = ds + blk * C
        tok_ok = valid & (tok0 >= 0) & (tok0 < S_kv)
        sb = tl.where(tok_ok, tok0 // SB_TOKENS, -1)

        next_offs = offs + 1
        next_valid = next_offs < nv
        next_raw = tl.load(row_ptr + next_offs * sel_sk, mask=next_valid, other=0)
        next_blk = (next_raw.to(tl.int32) & 0xFFFF) if BLK_IS_U16 else next_raw.to(tl.int32)
        next_tok0 = ds + next_blk * C
        next_ok = next_valid & (next_tok0 >= 0) & (next_tok0 < S_kv)
        next_sb = tl.where(next_ok, next_tok0 // SB_TOKENS, -2)

        is_end = tok_ok & (sb != next_sb) & (sb >= 0) & (sb < N_SB)
        tl.atomic_add(sb_counts_ptr + sb, 1, mask=is_end, sem="relaxed")

    @triton.jit
    def _csr_scatter_kernel(
        sel_ptr,
        nv_ptr,
        ds_ptr,
        sb_write_ptr,
        csr_q_ptr,
        csr_mask_ptr,
        q_w0,
        w_q,
        b_idx,
        S_kv,
        N_SB,
        sel_sb,
        sel_sm,
        sel_sk: tl.constexpr,
        nv_sb,
        nv_sm,
        ds_sb,
        ds_sm,
        C: tl.constexpr,
        SB_TOKENS: tl.constexpr,
        K_PAD: tl.constexpr,
        BLK_IS_U16: tl.constexpr,
    ):
        q_loc = tl.program_id(0).to(tl.int64)
        if q_loc >= w_q:
            return
        q_glob = q_w0 + q_loc
        b64 = tl.cast(b_idx, tl.int64)
        nv = tl.load(nv_ptr + b64 * nv_sb + q_glob * nv_sm)
        if nv <= 0:
            return
        ds = tl.load(ds_ptr + b64 * ds_sb + q_glob * ds_sm)
        row_ptr = sel_ptr + b64 * sel_sb + q_glob * sel_sm

        offs = tl.arange(0, K_PAD)
        valid = offs < nv
        blk_raw = tl.load(row_ptr + offs * sel_sk, mask=valid, other=0)
        blk = (blk_raw.to(tl.int32) & 0xFFFF) if BLK_IS_U16 else blk_raw.to(tl.int32)
        tok0 = ds + blk * C
        tok_ok = valid & (tok0 >= 0) & (tok0 < S_kv)
        sb = tl.where(tok_ok, tok0 // SB_TOKENS, -1)
        sub_bit = tl.where(tok_ok, (1 << ((tok0 % SB_TOKENS) // C)).to(tl.int32), 0)

        prev_offs = tl.maximum(offs - 1, 0)
        prev_valid = (offs > 0) & valid
        prev_raw = tl.load(row_ptr + prev_offs * sel_sk, mask=prev_valid, other=0)
        prev_blk = (prev_raw.to(tl.int32) & 0xFFFF) if BLK_IS_U16 else prev_raw.to(tl.int32)
        prev_tok0 = ds + prev_blk * C
        prev_ok = prev_valid & (prev_tok0 >= 0) & (prev_tok0 < S_kv)
        prev_sb = tl.where(prev_ok, prev_tok0 // SB_TOKENS, -2)
        seg_start = ((offs == 0) | (sb != prev_sb)).to(tl.int32)

        merged_mask, _ = tl.associative_scan((sub_bit, seg_start), axis=0, combine_fn=_seg_or_combine)

        next_offs = offs + 1
        next_valid = next_offs < nv
        next_raw = tl.load(row_ptr + next_offs * sel_sk, mask=next_valid, other=0)
        next_blk = (next_raw.to(tl.int32) & 0xFFFF) if BLK_IS_U16 else next_raw.to(tl.int32)
        next_tok0 = ds + next_blk * C
        next_ok = next_valid & (next_tok0 >= 0) & (next_tok0 < S_kv)
        next_sb = tl.where(next_ok, next_tok0 // SB_TOKENS, -2)

        is_end = tok_ok & (sb != next_sb) & (sb >= 0) & (sb < N_SB)
        pos = tl.atomic_add(sb_write_ptr + sb, 1, mask=is_end, sem="relaxed")
        tl.store(csr_q_ptr + pos, q_loc.to(tl.int32), mask=is_end)
        tl.store(csr_mask_ptr + pos, merged_mask, mask=is_end)

    @triton.jit
    def _csr_build_tasks_kernel(
        sb_counts_ptr,
        sb_offsets_ptr,
        task_offsets_ptr,
        task_sb_ptr,
        task_start_ptr,
        task_end_ptr,
        N_SB,
        SB_TOKENS: tl.constexpr,
        CHUNK_Q: tl.constexpr,
        BLOCK_SB: tl.constexpr,
    ):
        pid = tl.program_id(0)
        sb_id = pid * BLOCK_SB + tl.arange(0, BLOCK_SB)
        mask = sb_id < N_SB
        cnt = tl.load(sb_counts_ptr + sb_id, mask=mask, other=0)
        off = tl.load(sb_offsets_ptr + sb_id, mask=mask, other=0)
        t_off = tl.load(task_offsets_ptr + sb_id, mask=mask, other=0)
        n_chk = (cnt + (CHUNK_Q - 1)) // CHUNK_Q

        has_1 = mask & (n_chk >= 1)
        tl.store(task_sb_ptr + t_off, sb_id * SB_TOKENS, mask=has_1)
        tl.store(task_start_ptr + t_off, off, mask=has_1)
        tl.store(task_end_ptr + t_off, tl.minimum(off + CHUNK_Q, off + cnt), mask=has_1)

        max_chk = tl.max(tl.where(mask, n_chk, 0), axis=0)
        for c in range(1, max_chk):
            has_c = mask & (c < n_chk)
            tc = t_off + c
            ts = off + c * CHUNK_Q
            te = tl.minimum(ts + CHUNK_Q, off + cnt)
            tl.store(task_sb_ptr + tc, sb_id * SB_TOKENS, mask=has_c)
            tl.store(task_start_ptr + tc, ts, mask=has_c)
            tl.store(task_end_ptr + tc, te, mask=has_c)

    @triton.jit
    def _gqa_bwd_dkv_superblk_fast_kernel(
        query_ptr,
        key_ptr,
        value_ptr,
        do_ptr,
        delta_ptr,
        lse_ptr,
        q_pos_ptr,
        task_sb_ptr,
        task_start_ptr,
        task_end_ptr,
        num_tasks_ptr,
        csr_q_ptr,
        csr_mask_ptr,
        gk_ptr,
        gv_ptr,
        softmax_scale,
        softmax_scale_log2,
        S_kv,
        b_idx,
        q_w0,
        q_sm,
        q_sb,
        q_sh,
        q_sd: tl.constexpr,
        k_ss,
        k_sb_s,
        k_sg,
        k_sd: tl.constexpr,
        v_ss,
        v_sb_s,
        v_sg,
        v_sd: tl.constexpr,
        do_sm,
        do_sb,
        do_sh,
        do_sd: tl.constexpr,
        dl_sb,
        dl_sm,
        dl_sh,
        l_sb,
        l_sm,
        l_sh,
        qp_sb,
        qp_sm,
        gk_ss,
        gk_sb,
        gk_sg,
        gk_sd: tl.constexpr,
        gv_ss,
        gv_sb,
        gv_sg,
        gv_sd: tl.constexpr,
        R: tl.constexpr,
        R_PAD: tl.constexpr,
        C: tl.constexpr,
        SB_TOKENS: tl.constexpr,
        BQ: tl.constexpr,
        M_ROWS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        VALUE_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_DV: tl.constexpr,
        INPUT_PREC: tl.constexpr,
    ):
        task_id = tl.program_id(0).to(tl.int64)
        num_tasks = tl.load(num_tasks_ptr).to(tl.int64)
        if task_id >= num_tasks:
            return
        g = tl.program_id(1).to(tl.int64)
        b64 = tl.cast(b_idx, tl.int64)
        h0 = g * R
        LOG2E: tl.constexpr = 1.4426950408889634

        sb_start = tl.load(task_sb_ptr + task_id)
        t_start = tl.load(task_start_ptr + task_id)
        t_end = tl.load(task_end_ptr + task_id)

        offs_k = tl.arange(0, SB_TOKENS)
        offs_d = tl.arange(0, BLOCK_D)
        offs_dv = tl.arange(0, BLOCK_DV)
        d_mask = offs_d < HEAD_DIM
        dv_mask = offs_dv < VALUE_DIM

        tok_k = sb_start + offs_k
        k_in_bounds = (tok_k >= 0) & (tok_k < S_kv)
        tok_k64 = tok_k.to(tl.int64)
        sub_bit_of_k = (1 << (offs_k // C)).to(tl.int32)

        k_sb = tl.load(
            key_ptr + tok_k64[:, None] * k_ss + b64 * k_sb_s + g * k_sg + offs_d[None, :] * k_sd,
            mask=k_in_bounds[:, None] & d_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )
        v_sb = tl.load(
            value_ptr + tok_k64[:, None] * v_ss + b64 * v_sb_s + g * v_sg + offs_dv[None, :] * v_sd,
            mask=k_in_bounds[:, None] & dv_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )

        dk_acc = tl.zeros((SB_TOKENS, BLOCK_D), dtype=tl.float32)
        dv_acc = tl.zeros((SB_TOKENS, BLOCK_DV), dtype=tl.float32)

        offs_m = tl.arange(0, M_ROWS)
        iq = offs_m // R_PAD
        ir = offs_m % R_PAD
        r_ok = ir < R

        for e0 in range(t_start, t_end, BQ):
            e_idx = e0 + iq
            e_in_range = e_idx < t_end
            m_valid = e_in_range & r_ok

            q_loc = tl.load(csr_q_ptr + e_idx, mask=e_in_range, other=0, eviction_policy="evict_first")
            q_glob = q_w0 + q_loc
            q_glob64 = q_glob.to(tl.int64)

            # Stage 1: Q load + S dot + softmax P (splits live ranges to eliminate 110B/thread register spills).
            q_tile = tl.load(
                query_ptr + q_glob64[:, None] * q_sm + b64 * q_sb + (h0 + ir)[:, None] * q_sh + offs_d[None, :] * q_sd,
                mask=m_valid[:, None] & d_mask[None, :],
                other=0.0,
                eviction_policy="evict_last",
            )
            s = tl.dot(q_tile, tl.trans(k_sb), input_precision=INPUT_PREC, out_dtype=tl.float32) * softmax_scale_log2
            lse_m = (
                tl.load(
                    lse_ptr + b64 * l_sb + q_glob64 * l_sm + (h0 + ir) * l_sh,
                    mask=m_valid,
                    other=float("inf"),
                    eviction_policy="evict_first",
                )
                * LOG2E
            )
            smask = tl.load(csr_mask_ptr + e_idx, mask=e_in_range, other=0, eviction_policy="evict_first")
            qpos_m = tl.load(
                q_pos_ptr + b64 * qp_sb + q_glob64 * qp_sm,
                mask=m_valid,
                other=-1,
                eviction_policy="evict_first",
            )
            pair_valid = (
                m_valid[:, None]
                & k_in_bounds[None, :]
                & ((smask[:, None] & sub_bit_of_k[None, :]) != 0)
                & (tok_k[None, :] <= qpos_m[:, None])
            )
            p = tl.where(pair_valid, tl.math.exp2(s - lse_m[:, None]), 0.0)

            # Stage 2: dO load + dP dot + NaN-safe p!=0 mask + eager dtype cast + dV/dK accumulation.
            do_tile = tl.load(
                do_ptr
                + q_glob64[:, None] * do_sm
                + b64 * do_sb
                + (h0 + ir)[:, None] * do_sh
                + offs_dv[None, :] * do_sd,
                mask=m_valid[:, None] & dv_mask[None, :],
                other=0.0,
                eviction_policy="evict_last",
            )
            dp = tl.dot(do_tile, tl.trans(v_sb), input_precision=INPUT_PREC, out_dtype=tl.float32)
            delta_m = tl.load(
                delta_ptr + b64 * dl_sb + q_glob64 * dl_sm + (h0 + ir) * dl_sh,
                mask=m_valid,
                other=0.0,
                eviction_policy="evict_first",
            )
            ds = tl.where(p != 0.0, p * (dp - delta_m[:, None]) * softmax_scale, 0.0).to(q_tile.dtype)
            p_cast = p.to(do_tile.dtype)

            dv_acc = tl.dot(
                tl.trans(p_cast),
                do_tile,
                acc=dv_acc,
                input_precision=INPUT_PREC,
                out_dtype=tl.float32,
            )
            dk_acc = tl.dot(
                tl.trans(ds),
                q_tile,
                acc=dk_acc,
                input_precision=INPUT_PREC,
                out_dtype=tl.float32,
            )

        tl.atomic_add(
            gv_ptr + tok_k64[:, None] * gv_ss + b64 * gv_sb + g * gv_sg + offs_dv[None, :] * gv_sd,
            dv_acc,
            mask=k_in_bounds[:, None] & dv_mask[None, :],
            sem="relaxed",
        )
        tl.atomic_add(
            gk_ptr + tok_k64[:, None] * gk_ss + b64 * gk_sb + g * gk_sg + offs_d[None, :] * gk_sd,
            dk_acc,
            mask=k_in_bounds[:, None] & d_mask[None, :],
            sem="relaxed",
        )


def _compute_delta(grad_output: Tensor, out: Tensor) -> Tensor:
    """Fused delta[B, S_q, H] = sum_d(do * out) in fp32 without [S_q, B, H, DV] fp32 temp."""
    S_q, B, H, DV = out.shape
    delta = torch.empty((B, S_q, H), device=out.device, dtype=torch.float32)
    if _HAVE_TRITON and out.is_cuda:
        block_h = 16
        block_dv = max(16, _next_pow2(DV))
        grid = (S_q, B, triton.cdiv(H, block_h))
        _gqa_delta_kernel[grid](
            grad_output,
            out,
            delta,
            S_q,
            B,
            H,
            grad_output.stride(0),
            grad_output.stride(1),
            grad_output.stride(2),
            grad_output.stride(3),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            delta.stride(0),
            delta.stride(1),
            delta.stride(2),
            VALUE_DIM=DV,
            BLOCK_H=block_h,
            BLOCK_DV=block_dv,
            num_warps=4,
        )
        return delta
    return (grad_output.float() * out.float()).sum(-1).transpose(0, 1).contiguous()


def _resolve_block_b(default_bb: int, compress_ratio: int) -> tuple[int, int]:
    # tl.dot requires N >= 16 and power-of-2 tile shape.
    min_bb = max(1, (16 + compress_ratio - 1) // compress_ratio)
    bb = _next_pow2(max(default_bb, min_bb))
    bk = bb * compress_ratio
    if bk & (bk - 1) != 0:
        raise ValueError(f"compress_ratio={compress_ratio} must be a power of 2 for block-level GQAK")
    return bb, bk


def gqa_block_sparse_attention_forward(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    selected_blocks: Tensor,
    n_valid_blks: Tensor,
    doc_start: Tensor,
    tail_base: Tensor,
    q_pos: Tensor,
    S_kv: int,
    compress_ratio: int,
    blk_is_u16: bool,
    softmax_scale: float,
) -> tuple[Tensor, Tensor]:
    """Block-level BF16 GQA forward. Returns (out [S_q,B,H,DV], lse [B,S_q,H])."""
    assert _HAVE_TRITON, "triton unavailable"
    S_q, B, H, D = query.shape
    G, DV = key.shape[2], value.shape[3]
    R = H // G
    out = torch.empty((S_q, B, H, DV), device=query.device, dtype=query.dtype)
    lse = torch.empty((B, S_q, H), device=query.device, dtype=torch.float32)
    if S_q == 0 or B == 0:
        return out, lse

    block_d = max(16, _next_pow2(D))
    block_dv = max(16, _next_pow2(DV))
    block_b, block_k = _resolve_block_b(_GQAK_BLOCK_B, compress_ratio)
    tail_n = max(16, _next_pow2(compress_ratio))
    mma_rows = max(16, _next_pow2(R))
    input_prec = "ieee" if query.dtype == torch.float32 else "tf32"
    fwd_warps = 2 if (D >= 256 and R <= 8 and query.dtype != torch.float32) else _GQAK_NUM_WARPS

    grid = (S_q, B, G)
    _gqa_fwd_v2_kernel[grid](
        query,
        key,
        value,
        selected_blocks,
        n_valid_blks,
        doc_start,
        tail_base,
        q_pos,
        out,
        lse,
        float(softmax_scale * _LOG2E),
        int(S_kv),
        query.stride(0),
        query.stride(1),
        query.stride(2),
        query.stride(3),
        key.stride(0),
        key.stride(1),
        key.stride(2),
        key.stride(3),
        value.stride(0),
        value.stride(1),
        value.stride(2),
        value.stride(3),
        selected_blocks.stride(0),
        selected_blocks.stride(1),
        selected_blocks.stride(2),
        n_valid_blks.stride(0),
        n_valid_blks.stride(1),
        doc_start.stride(0),
        doc_start.stride(1),
        tail_base.stride(0),
        tail_base.stride(1),
        q_pos.stride(0),
        q_pos.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        lse.stride(0),
        lse.stride(1),
        lse.stride(2),
        R=R,
        C=compress_ratio,
        HEAD_DIM=D,
        VALUE_DIM=DV,
        BLOCK_D=block_d,
        BLOCK_DV=block_dv,
        BLOCK_B=block_b,
        BLOCK_K=block_k,
        TAIL_N=tail_n,
        MMA_ROWS=mma_rows,
        BLK_IS_U16=blk_is_u16,
        INPUT_PREC=input_prec,
        num_warps=fwd_warps,
        num_stages=_GQAK_NUM_STAGES,
    )
    return out, lse


def _gqa_bwd_dkv_csr_waves_triton(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    selected_blocks: Tensor,
    n_valid_blks: Tensor,
    doc_start: Tensor,
    q_pos: Tensor,
    grad_output: Tensor,
    delta: Tensor,
    lse: Tensor,
    gk: Tensor,
    gv: Tensor,
    S_kv: int,
    compress_ratio: int,
    blk_is_u16: bool,
    softmax_scale: float,
) -> None:
    """Zero-sync Triton counting-sort inverted-CSR dK/dV pass for C-aligned doc starts."""
    S_q, B, H, D = query.shape
    G, DV = key.shape[2], value.shape[3]
    R = H // G
    K_blk = selected_blocks.shape[2]
    dev = query.device

    sb_tokens = max(16, _next_pow2(compress_ratio))
    q_wave = _CSR_Q_WAVE
    chunk_q = _CSR_CHUNK_Q
    n_sb = (S_kv + sb_tokens - 1) // sb_tokens
    k_pad = max(16, _next_pow2(K_blk))

    r_pad = _next_pow2(R)
    bq = _next_pow2(max(1, max(16, _CSR_TARGET_M) // r_pad))
    m_rows = bq * r_pad

    block_d = max(16, _next_pow2(D))
    block_dv = max(16, _next_pow2(DV))
    input_prec = "ieee" if query.dtype == torch.float32 else "tf32"
    softmax_scale_log2 = float(softmax_scale * _LOG2E)

    w_q_max = min(S_q, q_wave)
    max_edges = w_q_max * K_blk
    max_tasks = n_sb + (max_edges // chunk_q) + 1

    sb_counts = torch.empty((n_sb,), dtype=torch.int32, device=dev)
    sb_offsets = torch.empty((n_sb,), dtype=torch.int32, device=dev)
    sb_write = torch.empty((n_sb,), dtype=torch.int32, device=dev)
    task_offsets = torch.empty((n_sb + 1,), dtype=torch.int32, device=dev)
    task_sb = torch.empty((max_tasks,), dtype=torch.int32, device=dev)
    task_start = torch.empty((max_tasks,), dtype=torch.int32, device=dev)
    task_end = torch.empty((max_tasks,), dtype=torch.int32, device=dev)
    csr_q = torch.empty((max_edges,), dtype=torch.int32, device=dev)
    csr_mask = torch.empty((max_edges,), dtype=torch.int32, device=dev)
    num_tasks_t = task_offsets[n_sb:]
    build_grid = (triton.cdiv(n_sb, 256),)

    for b in range(B):
        for q_w0 in range(0, S_q, q_wave):
            q_w1 = min(q_w0 + q_wave, S_q)
            w_q = q_w1 - q_w0

            sb_counts.zero_()
            _csr_hist_kernel[(w_q,)](
                selected_blocks,
                n_valid_blks,
                doc_start,
                sb_counts,
                int(q_w0),
                int(w_q),
                int(b),
                int(S_kv),
                int(n_sb),
                selected_blocks.stride(0),
                selected_blocks.stride(1),
                selected_blocks.stride(2),
                n_valid_blks.stride(0),
                n_valid_blks.stride(1),
                doc_start.stride(0),
                doc_start.stride(1),
                C=compress_ratio,
                SB_TOKENS=sb_tokens,
                K_PAD=k_pad,
                BLK_IS_U16=blk_is_u16,
                num_warps=4,
            )

            torch.cumsum(sb_counts, dim=0, out=sb_offsets)
            sb_offsets_ex = sb_offsets - sb_counts
            sb_write.copy_(sb_offsets_ex)

            n_chunks = (sb_counts + (chunk_q - 1)) // chunk_q
            task_offsets[0].zero_()
            torch.cumsum(n_chunks, dim=0, out=task_offsets[1:])

            _csr_build_tasks_kernel[build_grid](
                sb_counts,
                sb_offsets_ex,
                task_offsets,
                task_sb,
                task_start,
                task_end,
                int(n_sb),
                SB_TOKENS=sb_tokens,
                CHUNK_Q=chunk_q,
                BLOCK_SB=256,
                num_warps=4,
            )

            _csr_scatter_kernel[(w_q,)](
                selected_blocks,
                n_valid_blks,
                doc_start,
                sb_write,
                csr_q,
                csr_mask,
                int(q_w0),
                int(w_q),
                int(b),
                int(S_kv),
                int(n_sb),
                selected_blocks.stride(0),
                selected_blocks.stride(1),
                selected_blocks.stride(2),
                n_valid_blks.stride(0),
                n_valid_blks.stride(1),
                doc_start.stride(0),
                doc_start.stride(1),
                C=compress_ratio,
                SB_TOKENS=sb_tokens,
                K_PAD=k_pad,
                BLK_IS_U16=blk_is_u16,
                num_warps=4,
            )

            _gqa_bwd_dkv_superblk_fast_kernel[(max_tasks, G)](
                query,
                key,
                value,
                grad_output,
                delta,
                lse,
                q_pos,
                task_sb,
                task_start,
                task_end,
                num_tasks_t,
                csr_q,
                csr_mask,
                gk,
                gv,
                float(softmax_scale),
                softmax_scale_log2,
                int(S_kv),
                int(b),
                int(q_w0),
                query.stride(0),
                query.stride(1),
                query.stride(2),
                query.stride(3),
                key.stride(0),
                key.stride(1),
                key.stride(2),
                key.stride(3),
                value.stride(0),
                value.stride(1),
                value.stride(2),
                value.stride(3),
                grad_output.stride(0),
                grad_output.stride(1),
                grad_output.stride(2),
                grad_output.stride(3),
                delta.stride(0),
                delta.stride(1),
                delta.stride(2),
                lse.stride(0),
                lse.stride(1),
                lse.stride(2),
                q_pos.stride(0),
                q_pos.stride(1),
                gk.stride(0),
                gk.stride(1),
                gk.stride(2),
                gk.stride(3),
                gv.stride(0),
                gv.stride(1),
                gv.stride(2),
                gv.stride(3),
                R=R,
                R_PAD=r_pad,
                C=compress_ratio,
                SB_TOKENS=sb_tokens,
                BQ=bq,
                M_ROWS=m_rows,
                HEAD_DIM=D,
                VALUE_DIM=DV,
                BLOCK_D=block_d,
                BLOCK_DV=block_dv,
                INPUT_PREC=input_prec,
                num_warps=_GQAK_NUM_WARPS,
                num_stages=_GQAK_NUM_STAGES,
            )


def _gqa_bwd_dkv_csr_waves(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    selected_blocks: Tensor,
    n_valid_blks: Tensor,
    doc_start: Tensor,
    q_pos: Tensor,
    grad_output: Tensor,
    delta: Tensor,
    lse: Tensor,
    gk: Tensor,
    gv: Tensor,
    S_kv: int,
    compress_ratio: int,
    blk_is_u16: bool,
    softmax_scale: float,
    doc_start_aligned: bool | None = None,
) -> None:
    """L2-wave-tiled SUPER_BLK=4 inverted-CSR dK/dV pass (zero-sync Triton fast path + doc-aligned fallback)."""
    K_blk = selected_blocks.shape[2]
    if K_blk == 0 or S_kv <= 0:
        return
    if _HAVE_TRITON and query.is_cuda and K_blk <= _CSR_MAX_TRITON_K and (compress_ratio & (compress_ratio - 1)) == 0:
        aligned = doc_start_aligned
        if aligned is None:
            aligned = bool(((doc_start & (compress_ratio - 1)) == 0).all().item())
        if aligned:
            _gqa_bwd_dkv_csr_waves_triton(
                query,
                key,
                value,
                selected_blocks,
                n_valid_blks,
                doc_start,
                q_pos,
                grad_output,
                delta,
                lse,
                gk,
                gv,
                S_kv,
                compress_ratio,
                blk_is_u16,
                softmax_scale,
            )
            return

    S_q, B, H, D = query.shape
    G, DV = key.shape[2], value.shape[3]
    R = H // G
    dev = query.device

    sb_tokens = max(16, _next_pow2(compress_ratio))
    super_blk = sb_tokens // compress_ratio
    q_wave = _CSR_Q_WAVE
    chunk_q = _CSR_CHUNK_Q

    r_pad = _next_pow2(R)
    bq = _next_pow2(max(1, max(16, _CSR_TARGET_M) // r_pad))
    m_rows = bq * r_pad

    block_d = max(16, _next_pow2(D))
    block_dv = max(16, _next_pow2(DV))
    input_prec = "ieee" if query.dtype == torch.float32 else "tf32"

    for b in range(B):
        for q_w0 in range(0, S_q, q_wave):
            q_w1 = min(q_w0 + q_wave, S_q)
            w_q = q_w1 - q_w0
            nv_w = n_valid_blks[b, q_w0:q_w1]
            max_nv = int(nv_w.max().item())
            if max_nv == 0:
                continue

            sel_w = selected_blocks[b, q_w0:q_w1, :max_nv]
            blk_w = (sel_w.to(torch.int32) & 0xFFFF) if blk_is_u16 else sel_w.to(torch.int32)
            ds_w = doc_start[b, q_w0:q_w1]
            q_local = torch.arange(w_q, device=dev, dtype=torch.int32).unsqueeze(1).expand(w_q, max_nv)
            min_nv = int(nv_w.min().item())
            if min_nv == max_nv:
                q_e = q_local.reshape(-1)
                blk_e = blk_w.reshape(-1)
                ds_e = ds_w.unsqueeze(1).expand(w_q, max_nv).reshape(-1)
            else:
                valid_e = torch.arange(max_nv, device=dev, dtype=torch.int32).unsqueeze(0) < nv_w.unsqueeze(1)
                q_e = q_local[valid_e]
                blk_e = blk_w[valid_e]
                ds_e = ds_w.unsqueeze(1).expand(w_q, max_nv)[valid_e]

            if q_e.numel() == 0:
                continue

            sb_tok = ds_e + (blk_e // super_blk) * sb_tokens
            sub_bit = (1 << (blk_e % super_blk)).to(torch.int32)

            q_bits = max(1, (w_q - 1).bit_length())
            q_mask = (1 << q_bits) - 1
            if S_kv <= (1 << (31 - q_bits)):
                pair_key = (sb_tok << q_bits) | q_e
            else:
                pair_key = (sb_tok.to(torch.int64) << q_bits) | q_e.to(torch.int64)

            sorted_keys, perm = torch.sort(pair_key)
            sorted_sub = sub_bit[perm]

            is_new = torch.ones_like(sorted_keys, dtype=torch.bool)
            if sorted_keys.numel() > 1:
                is_new[1:] = sorted_keys[1:] != sorted_keys[:-1]
            uniq_id = torch.cumsum(is_new, dim=0) - 1
            u_cnt = int(uniq_id[-1].item()) + 1
            if u_cnt == sorted_keys.numel():
                uniq_keys = sorted_keys
                uniq_mask = sorted_sub.contiguous()
            else:
                uniq_keys = sorted_keys[is_new]
                # Selected blocks per query are distinct, so sum of sub-block bits equals bitwise OR.
                uniq_mask = torch.zeros(u_cnt, dtype=torch.int32, device=dev)
                uniq_mask.scatter_add_(0, uniq_id, sorted_sub)

            uniq_sb = (uniq_keys >> q_bits).to(torch.int32)
            csr_q = (uniq_keys & q_mask).to(torch.int32).contiguous()

            sb_vals, sb_counts = torch.unique_consecutive(uniq_sb, return_counts=True)
            n_sb = sb_vals.numel()
            sb_offsets = torch.zeros(n_sb + 1, dtype=torch.int32, device=dev)
            sb_offsets[1:] = torch.cumsum(sb_counts, dim=0).to(torch.int32)

            n_chunks = (sb_counts + chunk_q - 1) // chunk_q
            if int(n_chunks.max().item()) == 1:
                task_sb = sb_vals.contiguous()
                task_start = sb_offsets[:-1].contiguous()
                task_end = sb_offsets[1:].contiguous()
            else:
                sb_idx = torch.repeat_interleave(torch.arange(n_sb, device=dev, dtype=torch.int64), n_chunks)
                chunk_offsets = torch.zeros(n_sb, dtype=torch.int64, device=dev)
                if n_sb > 1:
                    chunk_offsets[1:] = torch.cumsum(n_chunks[:-1], dim=0)
                local_chunk = torch.arange(sb_idx.numel(), device=dev, dtype=torch.int64) - chunk_offsets[sb_idx]
                task_sb = sb_vals[sb_idx].contiguous()
                base_off = sb_offsets[:-1][sb_idx]
                end_off = sb_offsets[1:][sb_idx]
                task_start = (base_off + local_chunk.to(torch.int32) * chunk_q).contiguous()
                task_end = torch.minimum(task_start + chunk_q, end_off).contiguous()

            # Schedule all tasks for one KV group together so its Q/dO wave stays hot in L2.
            grid = (task_sb.numel(), G)
            _gqa_bwd_dkv_superblk_kernel[grid](
                query,
                key,
                value,
                grad_output,
                delta,
                lse,
                q_pos,
                task_sb,
                task_start,
                task_end,
                csr_q,
                uniq_mask,
                gk,
                gv,
                float(softmax_scale),
                int(S_kv),
                int(b),
                int(q_w0),
                query.stride(0),
                query.stride(1),
                query.stride(2),
                query.stride(3),
                key.stride(0),
                key.stride(1),
                key.stride(2),
                key.stride(3),
                value.stride(0),
                value.stride(1),
                value.stride(2),
                value.stride(3),
                grad_output.stride(0),
                grad_output.stride(1),
                grad_output.stride(2),
                grad_output.stride(3),
                delta.stride(0),
                delta.stride(1),
                delta.stride(2),
                lse.stride(0),
                lse.stride(1),
                lse.stride(2),
                q_pos.stride(0),
                q_pos.stride(1),
                gk.stride(0),
                gk.stride(1),
                gk.stride(2),
                gk.stride(3),
                gv.stride(0),
                gv.stride(1),
                gv.stride(2),
                gv.stride(3),
                R=R,
                R_PAD=r_pad,
                C=compress_ratio,
                SB_TOKENS=sb_tokens,
                BQ=bq,
                M_ROWS=m_rows,
                HEAD_DIM=D,
                VALUE_DIM=DV,
                BLOCK_D=block_d,
                BLOCK_DV=block_dv,
                INPUT_PREC=input_prec,
                num_warps=_GQAK_NUM_WARPS,
                num_stages=_GQAK_NUM_STAGES,
            )


def gqa_block_sparse_attention_backward(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    selected_blocks: Tensor,
    n_valid_blks: Tensor,
    doc_start: Tensor,
    tail_base: Tensor,
    q_pos: Tensor,
    S_kv: int,
    compress_ratio: int,
    blk_is_u16: bool,
    grad_output: Tensor,
    out: Tensor,
    lse: Tensor,
    softmax_scale: float,
    bwd_mode: str = "csr",
    doc_start_aligned: bool | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Block-level BF16 GQA backward. Returns (gq [query.dtype], gk [fp32], gv [fp32])."""
    assert _HAVE_TRITON, "triton unavailable"
    S_q, B, H, D = query.shape
    G, DV = key.shape[2], value.shape[3]
    R = H // G

    grad_output = grad_output.to(query.dtype).contiguous()
    gq = torch.empty_like(query)
    gk = torch.zeros_like(key, dtype=torch.float32)
    gv = torch.zeros_like(value, dtype=torch.float32)
    if S_q == 0 or B == 0:
        return gq, gk, gv
    delta = _compute_delta(grad_output, out)

    block_d = max(16, _next_pow2(D))
    block_dv = max(16, _next_pow2(DV))
    block_b, block_k = _resolve_block_b(_GQAK_BLOCK_B, compress_ratio)
    tail_n = max(16, _next_pow2(compress_ratio))
    mma_rows = max(16, _next_pow2(R))
    input_prec = "ieee" if query.dtype == torch.float32 else "tf32"
    dq_warps = 2 if (D >= 256 and R <= 8 and query.dtype != torch.float32) else _GQAK_NUM_WARPS
    grid = (S_q, B, G)

    if bwd_mode == "csr":
        _gqa_bwd_dq_kernel[grid](
            query,
            key,
            value,
            selected_blocks,
            n_valid_blks,
            doc_start,
            tail_base,
            q_pos,
            grad_output,
            delta,
            lse,
            gq,
            gk,
            gv,
            float(softmax_scale),
            float(softmax_scale * _LOG2E),
            int(S_kv),
            query.stride(0),
            query.stride(1),
            query.stride(2),
            query.stride(3),
            key.stride(0),
            key.stride(1),
            key.stride(2),
            key.stride(3),
            value.stride(0),
            value.stride(1),
            value.stride(2),
            value.stride(3),
            selected_blocks.stride(0),
            selected_blocks.stride(1),
            selected_blocks.stride(2),
            n_valid_blks.stride(0),
            n_valid_blks.stride(1),
            doc_start.stride(0),
            doc_start.stride(1),
            tail_base.stride(0),
            tail_base.stride(1),
            q_pos.stride(0),
            q_pos.stride(1),
            grad_output.stride(0),
            grad_output.stride(1),
            grad_output.stride(2),
            grad_output.stride(3),
            delta.stride(0),
            delta.stride(1),
            delta.stride(2),
            lse.stride(0),
            lse.stride(1),
            lse.stride(2),
            gq.stride(0),
            gq.stride(1),
            gq.stride(2),
            gq.stride(3),
            gk.stride(0),
            gk.stride(1),
            gk.stride(2),
            gk.stride(3),
            gv.stride(0),
            gv.stride(1),
            gv.stride(2),
            gv.stride(3),
            R=R,
            C=compress_ratio,
            HEAD_DIM=D,
            VALUE_DIM=DV,
            BLOCK_D=block_d,
            BLOCK_DV=block_dv,
            BLOCK_B=block_b,
            BLOCK_K=block_k,
            TAIL_N=tail_n,
            MMA_ROWS=mma_rows,
            BLK_IS_U16=blk_is_u16,
            INPUT_PREC=input_prec,
            num_warps=dq_warps,
            num_stages=_GQAK_NUM_STAGES,
        )
        _gqa_bwd_dkv_csr_waves(
            query,
            key,
            value,
            selected_blocks,
            n_valid_blks,
            doc_start,
            q_pos,
            grad_output,
            delta,
            lse,
            gk,
            gv,
            S_kv,
            compress_ratio,
            blk_is_u16,
            softmax_scale,
            doc_start_aligned=doc_start_aligned,
        )
        return gq, gk, gv

    if bwd_mode != "atomic":
        raise ValueError(f"Unknown bwd_mode={bwd_mode!r}; expected 'atomic' or 'csr'")

    _gqa_bwd_v2_atomic_kernel[grid](
        query,
        key,
        value,
        selected_blocks,
        n_valid_blks,
        doc_start,
        tail_base,
        q_pos,
        grad_output,
        delta,
        lse,
        gq,
        gk,
        gv,
        float(softmax_scale),
        float(softmax_scale * _LOG2E),
        int(S_kv),
        query.stride(0),
        query.stride(1),
        query.stride(2),
        query.stride(3),
        key.stride(0),
        key.stride(1),
        key.stride(2),
        key.stride(3),
        value.stride(0),
        value.stride(1),
        value.stride(2),
        value.stride(3),
        selected_blocks.stride(0),
        selected_blocks.stride(1),
        selected_blocks.stride(2),
        n_valid_blks.stride(0),
        n_valid_blks.stride(1),
        doc_start.stride(0),
        doc_start.stride(1),
        tail_base.stride(0),
        tail_base.stride(1),
        q_pos.stride(0),
        q_pos.stride(1),
        grad_output.stride(0),
        grad_output.stride(1),
        grad_output.stride(2),
        grad_output.stride(3),
        delta.stride(0),
        delta.stride(1),
        delta.stride(2),
        lse.stride(0),
        lse.stride(1),
        lse.stride(2),
        gq.stride(0),
        gq.stride(1),
        gq.stride(2),
        gq.stride(3),
        gk.stride(0),
        gk.stride(1),
        gk.stride(2),
        gk.stride(3),
        gv.stride(0),
        gv.stride(1),
        gv.stride(2),
        gv.stride(3),
        R=R,
        C=compress_ratio,
        HEAD_DIM=D,
        VALUE_DIM=DV,
        BLOCK_D=block_d,
        BLOCK_DV=block_dv,
        BLOCK_B=block_b,
        BLOCK_K=block_k,
        TAIL_N=tail_n,
        MMA_ROWS=mma_rows,
        BLK_IS_U16=blk_is_u16,
        INPUT_PREC=input_prec,
        num_warps=_GQAK_NUM_WARPS,
        num_stages=_GQAK_NUM_STAGES,
    )
    return gq, gk, gv


class _GQABlockSparseAttn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query,
        key,
        value,
        selected_blocks,
        n_valid_blks,
        doc_start,
        tail_base,
        q_pos,
        S_kv,
        compress_ratio,
        blk_is_u16,
        softmax_scale,
        bwd_mode,
        cache_key=None,
        doc_start_aligned=None,
    ):
        from qwen4_turbo.qwen4.qsa_cp import _cache_recompute_enabled, _get_ckpt_state

        ckpt_state = _get_ckpt_state() if cache_key is not None else None
        out = None
        lse = None
        if ckpt_state is not None and ckpt_state[0] == "bwd":
            out_cache = getattr(ckpt_state[1], "_qsa_out_cache", None)
            if out_cache is not None:
                cached = out_cache.pop(cache_key, None)
                if cached is not None:
                    cached_out, cached_lse = cached
                    out = cached_out.view_as(cached_out)
                    lse = cached_lse

        if out is None:
            out, lse = gqa_block_sparse_attention_forward(
                query,
                key,
                value,
                selected_blocks,
                n_valid_blks,
                doc_start,
                tail_base,
                q_pos,
                S_kv,
                compress_ratio,
                blk_is_u16,
                softmax_scale,
            )
            if ckpt_state is not None and ckpt_state[0] == "fwd" and _cache_recompute_enabled():
                out_cache = getattr(ckpt_state[1], "_qsa_out_cache", None)
                if out_cache is not None:
                    out_cache[cache_key] = (out.detach(), lse.detach())

        ctx.save_for_backward(query, key, value, selected_blocks, n_valid_blks, doc_start, tail_base, q_pos, out, lse)
        ctx.S_kv = S_kv
        ctx.compress_ratio = compress_ratio
        ctx.blk_is_u16 = blk_is_u16
        ctx.softmax_scale = softmax_scale
        ctx.bwd_mode = bwd_mode
        ctx.doc_start_aligned = doc_start_aligned
        return out

    @staticmethod
    def backward(ctx, grad_output):
        query, key, value, selected_blocks, n_valid_blks, doc_start, tail_base, q_pos, out, lse = ctx.saved_tensors
        gq, gk, gv = gqa_block_sparse_attention_backward(
            query,
            key,
            value,
            selected_blocks,
            n_valid_blks,
            doc_start,
            tail_base,
            q_pos,
            ctx.S_kv,
            ctx.compress_ratio,
            ctx.blk_is_u16,
            grad_output,
            out,
            lse,
            ctx.softmax_scale,
            bwd_mode=ctx.bwd_mode,
            doc_start_aligned=ctx.doc_start_aligned,
        )
        return (
            gq,
            gk.to(key.dtype),
            gv.to(value.dtype),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def apply_qsa_gqa_path(enabled: bool = True, bwd_mode: str = "csr") -> None:
    """Patch QSACoreAttention._flex_forward to run block-level BF16 GQAK (idempotent, updatable)."""
    global _wired, _use_gqak, _bwd_mode
    if bwd_mode not in ("csr", "atomic"):
        raise ValueError(f"Unknown bwd_mode={bwd_mode!r}; expected 'atomic' or 'csr'")
    _use_gqak = bool(enabled)
    _bwd_mode = bwd_mode
    if _wired:
        return
    from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa import QSACoreAttention
    from qwen4_turbo.qwen4.qsa_indexer import _QSA_COMPACT_STASH

    orig_flex = QSACoreAttention._flex_forward

    def _flex_forward(self, query, key, value, selection, is_thd):
        if not _use_gqak:
            if selection.selected_bits.numel() == 0 and getattr(selection, "compact", None) is not None:
                return self._dense_masked_forward(query, key, value, selection, is_thd)
            return orig_flex(self, query, key, value, selection, is_thd)
        if is_thd:
            q, k, v = query.unsqueeze(1), key.unsqueeze(1), value.unsqueeze(1)
        else:
            q, k, v = query, key, value
        S_q, B = q.shape[0], q.shape[1]
        S_kv = k.shape[0]

        compact = getattr(selection, "compact", None)
        if compact is None:
            stashed = _QSA_COMPACT_STASH.get("compact")
            _QSA_COMPACT_STASH["compact"] = None
            if stashed is not None and stashed.selected_blocks.shape[:2] == (B, S_q) and stashed.S_kv == S_kv:
                compact = stashed
                try:
                    selection.compact = compact
                except Exception:
                    pass
        else:
            _QSA_COMPACT_STASH["compact"] = None

        if compact is None:
            raise RuntimeError("GQAK requires QSACompactSelection; ensure apply_qsa_indexer() is active.")

        cache_key = (
            getattr(self, "layer_number", id(self))
            if getattr(getattr(self, "config", None), "recompute_granularity", None) == "full"
            else None
        )
        out = _GQABlockSparseAttn.apply(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            compact.selected_blocks,
            compact.n_valid_blks,
            compact.doc_start,
            compact.tail_base,
            compact.q_pos,
            compact.S_kv,
            compact.compress_ratio,
            compact.blk_is_u16,
            self.softmax_scale,
            _bwd_mode,
            cache_key,
            compact.doc_start_aligned,
        )
        hq, dv = out.shape[2], out.shape[3]
        if is_thd:
            return out[:, 0].reshape(S_q, hq * dv)
        return out.reshape(S_q, B, hq * dv)

    QSACoreAttention._flex_forward = _flex_forward
    if hasattr(QSACoreAttention, "_triton_forward"):
        QSACoreAttention._triton_forward = _flex_forward
    _wired = True
    logger.info(
        "[qwen4-qsa-attn] QSACoreAttention._flex_forward wired (enabled=%s, bwd_mode=%s)",
        _use_gqak,
        _bwd_mode,
    )


apply_qwen4_gqa_path = apply_qsa_gqa_path
