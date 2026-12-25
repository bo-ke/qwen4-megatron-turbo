"""Opt-in Z-Local deferred gated RMSNorm + 1x128 FP8 E4M3 striped GDN CP All-to-All for Qwen4.

Keeps the 4096-channel output gate ``z`` local on each CP rank (deferring shared-weight gated
RMSNorm to post-HP2CP) and quantizes CP<->HP All-to-All payloads in 1x128 block-scaled FP8 E4M3.
Disabled by default globally; opt-in via ``apply_qwen4_gdn_zlocal_fp8_a2a(enabled=True, ...)``.
"""

from __future__ import annotations

import logging
import os
from typing import Optional
import weakref

import torch
import torch.distributed as dist
from torch import Tensor

from qwen4_turbo.qwen4.qsa_cp import get_striped_zigzag_perm
from qwen4_turbo.cuda_utils import is_hopper_or_newer

import triton
import triton.language as tl


logger = logging.getLogger(__name__)

_gdn_zlocal_a2a_patched = False
_gdn_zlocal_a2a_enabled = False
_gdn_zlocal_cp_partition_mode = "zigzag"
_GDN_FP8_BLOCK = 128
_GDN_FP8_LOGGED = [False]
_GDN_CU_SEQLENS_VALIDATED: list[tuple] = []
_GDN_CU_SEQLENS_CACHE_MAX = 8


def _resolve_and_validate_thd_cu_seqlens(
    mod,
    packed_seq_params,
    seq_len: int,
    cp_size: int,
) -> Tensor:
    """Resolve and validate THD cu_seqlens_q == cu_seqlens_kv with weakref+_version caching.

    Eliminates ~1,180 redundant GPU->CPU host syncs per step across 30 GDN layers x 4 mbs x (fwd+recomp)
    while immediately revalidating whenever any cu_seqlens tensor is mutated in-place or replaced.
    """
    cu_q_pad = packed_seq_params.cu_seqlens_q_padded
    cu_q = packed_seq_params.cu_seqlens_q
    cu_kv_pad = packed_seq_params.cu_seqlens_kv_padded
    cu_kv = packed_seq_params.cu_seqlens_kv
    q_ref_t = cu_q_pad if cu_q_pad is not None else cu_q
    kv_ref_t = cu_kv_pad if cu_kv_pad is not None else cu_kv

    if q_ref_t is not None and kv_ref_t is not None:
        q_ver = q_ref_t._version
        kv_ver = kv_ref_t._version
        alive = []
        hit = None
        for entry in _GDN_CU_SEQLENS_VALIDATED:
            qr, kvr, qv, kvv, sl, cps, res = entry
            qo = qr()
            kvo = kvr()
            if qo is not None and kvo is not None:
                alive.append(entry)
                if qo is q_ref_t and kvo is kv_ref_t and qv == q_ver and kvv == kv_ver and sl == seq_len and cps == cp_size:
                    hit = qo if res is None else res
        _GDN_CU_SEQLENS_VALIDATED[:] = alive[-_GDN_CU_SEQLENS_CACHE_MAX:]
        if hit is not None:
            return hit

    cu_seqlens_q = mod._resolve_cu_seqlens(
        cu_q_pad,
        cu_q,
        seq_len,
        "cu_seqlens_q",
        cp_size=cp_size,
    )
    cu_seqlens_kv = mod._resolve_cu_seqlens(
        cu_kv_pad,
        cu_kv,
        seq_len,
        "cu_seqlens_kv",
        cp_size=cp_size,
    )
    assert torch.equal(cu_seqlens_q, cu_seqlens_kv)
    assert cu_seqlens_q.shape[0] - 1 > 0
    cu_seqlens_q = cu_seqlens_q.contiguous()

    if q_ref_t is not None and kv_ref_t is not None:
        # Avoid strong self-reference cycle: when cu_seqlens_q IS q_ref_t (the contiguous
        # common case), store None so weakref.ref(q_ref_t) can expire normally on GC.
        cached_res = None if cu_seqlens_q is q_ref_t else cu_seqlens_q
        _GDN_CU_SEQLENS_VALIDATED.append(
            (
                weakref.ref(q_ref_t),
                weakref.ref(kv_ref_t),
                q_ref_t._version,
                kv_ref_t._version,
                seq_len,
                cp_size,
                cached_res,
            )
        )
        if len(_GDN_CU_SEQLENS_VALIDATED) > _GDN_CU_SEQLENS_CACHE_MAX:
            _GDN_CU_SEQLENS_VALIDATED.pop(0)
    return cu_seqlens_q


# =============================================================================
# 4b. Z-Local Gated Output Norm + Fused 1x128 FP8 E4M3 Striped GDN CP All-to-All
# =============================================================================


def _gdn_fp8_a2a_disabled_by_env() -> bool:
    return (
        os.environ.get("DISABLE_GDN_ZLOCAL_FP8_A2A", "0") == "1"
        or os.environ.get("DISABLE_GDN_ZLOCAL_A2A", "0") == "1"
        or os.environ.get("DISABLE_GDN_FP8_A2A", "0") == "1"
    )


def _gdn_fp8_a2a_supported(device: torch.device) -> bool:
    if _gdn_fp8_a2a_disabled_by_env():
        return False
    return is_hopper_or_newer(device)


def _gdn_cp2hp_fp8_row_bytes(conv_r: int, ba_tot_r: int) -> int:
    raw = conv_r + (conv_r // _GDN_FP8_BLOCK) * 4 + ba_tot_r * 2
    return ((raw + 63) // 64) * 64


def _gdn_hp2cp_fp8_row_bytes(v_r: int) -> int:
    raw = v_r + (v_r // _GDN_FP8_BLOCK) * 4
    return ((raw + 15) // 16) * 16


@triton.jit
def _gdn_quant_1x128_e4m3(x_2d):
    amax = tl.max(tl.abs(x_2d), axis=1)
    nz = amax > 1e-30
    amax_safe = tl.where(nz, amax, 1.0)
    scale_inv = tl.where(nz, amax * (1.0 / 448.0), 0.0)
    scale = tl.where(nz, 448.0 / amax_safe, 0.0)
    q = tl.clamp(x_2d * scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
    return q.to(tl.uint8, bitcast=True), scale_inv


@triton.jit
def _gdn_cp2hp_pack_fp8_zlocal_kernel(
    qkvzba_ptr,
    send_u8_ptr,
    z_local_ptr,
    S_cp,
    H_in,
    QK_TOT: tl.constexpr,
    V_TOT: tl.constexpr,
    BA_TOT: tl.constexpr,
    QK_R: tl.constexpr,
    V_R: tl.constexpr,
    BA_R: tl.constexpr,
    BA_R_PAD: tl.constexpr,
    G_QK: tl.constexpr,
    G_V: tl.constexpr,
    ROW_BYTES: tl.constexpr,
):
    """Pack (q,k,v) as 1x128 FP8 E4M3 + (b,a) as BF16 per CP rank and copy local z contiguously."""
    t = tl.program_id(0).to(tl.int64)
    r = tl.program_id(1).to(tl.int64)
    if t >= S_cp:
        return

    CONV_R: tl.constexpr = 2 * QK_R + V_R
    G_CONV: tl.constexpr = 2 * G_QK + G_V

    src_row = qkvzba_ptr + t * H_in
    rb = send_u8_ptr + (r * S_cp + t) * ROW_BYTES
    sc_ptr = (rb + CONV_R).to(tl.pointer_type(tl.float32))
    ba_ptr = (rb + CONV_R + 4 * G_CONV).to(tl.pointer_type(tl.bfloat16))

    offs_qk = tl.arange(0, QK_R)
    offs_gqk = tl.arange(0, G_QK)
    q_val = tl.load(src_row + r * QK_R + offs_qk).to(tl.float32)
    q_u8, q_sc = _gdn_quant_1x128_e4m3(tl.reshape(q_val, (G_QK, 128)))
    tl.store(rb + offs_qk, tl.reshape(q_u8, (QK_R,)))
    tl.store(sc_ptr + offs_gqk, q_sc)

    k_val = tl.load(src_row + QK_TOT + r * QK_R + offs_qk).to(tl.float32)
    k_u8, k_sc = _gdn_quant_1x128_e4m3(tl.reshape(k_val, (G_QK, 128)))
    tl.store(rb + QK_R + offs_qk, tl.reshape(k_u8, (QK_R,)))
    tl.store(sc_ptr + G_QK + offs_gqk, k_sc)

    offs_v = tl.arange(0, V_R)
    offs_gv = tl.arange(0, G_V)
    v_val = tl.load(src_row + 2 * QK_TOT + r * V_R + offs_v).to(tl.float32)
    v_u8, v_sc = _gdn_quant_1x128_e4m3(tl.reshape(v_val, (G_V, 128)))
    tl.store(rb + 2 * QK_R + offs_v, tl.reshape(v_u8, (V_R,)))
    tl.store(sc_ptr + 2 * G_QK + offs_gv, v_sc)

    # Keep z local on this CP rank in contiguous [S_cp, V_TOT] layout.
    z_val = tl.load(src_row + 2 * QK_TOT + V_TOT + r * V_R + offs_v)
    tl.store(z_local_ptr + t * V_TOT + r * V_R + offs_v, z_val)

    # Copy beta & alpha in exact BF16.
    offs_ba = tl.arange(0, BA_R_PAD)
    ba_mask = offs_ba < BA_R
    b_val = tl.load(src_row + 2 * QK_TOT + 2 * V_TOT + r * BA_R + offs_ba, mask=ba_mask, other=0.0)
    a_val = tl.load(src_row + 2 * QK_TOT + 2 * V_TOT + BA_TOT + r * BA_R + offs_ba, mask=ba_mask, other=0.0)
    tl.store(ba_ptr + offs_ba, b_val, mask=ba_mask)
    tl.store(ba_ptr + BA_R + offs_ba, a_val, mask=ba_mask)


@triton.jit
def _gdn_cp2hp_bwd_unpack_fp8_zlocal_kernel(
    recv_u8_ptr,
    dz_local_ptr,
    dqkvzba_ptr,
    S_cp,
    H_in,
    QK_TOT: tl.constexpr,
    V_TOT: tl.constexpr,
    BA_TOT: tl.constexpr,
    QK_R: tl.constexpr,
    V_R: tl.constexpr,
    BA_R: tl.constexpr,
    BA_R_PAD: tl.constexpr,
    G_QK: tl.constexpr,
    G_V: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    HAS_DZ: tl.constexpr,
):
    """Unpack 1x128 FP8 (dq,dk,dv) + BF16 (db,da) and merge local dz directly into d_qkvzba."""
    t = tl.program_id(0).to(tl.int64)
    r = tl.program_id(1).to(tl.int64)
    if t >= S_cp:
        return

    CONV_R: tl.constexpr = 2 * QK_R + V_R
    G_CONV: tl.constexpr = 2 * G_QK + G_V

    dst_row = dqkvzba_ptr + t * H_in
    rb = recv_u8_ptr + (r * S_cp + t) * ROW_BYTES
    sc_ptr = (rb + CONV_R).to(tl.pointer_type(tl.float32))
    ba_ptr = (rb + CONV_R + 4 * G_CONV).to(tl.pointer_type(tl.bfloat16))

    offs_qk = tl.arange(0, QK_R)
    offs_gqk = tl.arange(0, G_QK)
    dq_f = tl.load(rb + offs_qk).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    dq_sc = tl.load(sc_ptr + offs_gqk)
    dq = tl.reshape(tl.reshape(dq_f, (G_QK, 128)) * dq_sc[:, None], (QK_R,)).to(tl.bfloat16)
    tl.store(dst_row + r * QK_R + offs_qk, dq)

    dk_f = tl.load(rb + QK_R + offs_qk).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    dk_sc = tl.load(sc_ptr + G_QK + offs_gqk)
    dk = tl.reshape(tl.reshape(dk_f, (G_QK, 128)) * dk_sc[:, None], (QK_R,)).to(tl.bfloat16)
    tl.store(dst_row + QK_TOT + r * QK_R + offs_qk, dk)

    offs_v = tl.arange(0, V_R)
    offs_gv = tl.arange(0, G_V)
    dv_f = tl.load(rb + 2 * QK_R + offs_v).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    dv_sc = tl.load(sc_ptr + 2 * G_QK + offs_gv)
    dv = tl.reshape(tl.reshape(dv_f, (G_V, 128)) * dv_sc[:, None], (V_R,)).to(tl.bfloat16)
    tl.store(dst_row + 2 * QK_TOT + r * V_R + offs_v, dv)

    if HAS_DZ:
        dz_val = tl.load(dz_local_ptr + t * V_TOT + r * V_R + offs_v)
    else:
        dz_val = tl.zeros((V_R,), dtype=tl.bfloat16)
    tl.store(dst_row + 2 * QK_TOT + V_TOT + r * V_R + offs_v, dz_val)

    offs_ba = tl.arange(0, BA_R_PAD)
    ba_mask = offs_ba < BA_R
    db_val = tl.load(ba_ptr + offs_ba, mask=ba_mask, other=0.0)
    da_val = tl.load(ba_ptr + BA_R + offs_ba, mask=ba_mask, other=0.0)
    tl.store(dst_row + 2 * QK_TOT + 2 * V_TOT + r * BA_R + offs_ba, db_val, mask=ba_mask)
    tl.store(dst_row + 2 * QK_TOT + 2 * V_TOT + BA_TOT + r * BA_R + offs_ba, da_val, mask=ba_mask)


@triton.jit
def _gdn_fp8_striped_unpack_kernel(
    src_u8_ptr,
    dst_ptr,
    perm_ptr,
    S_full,
    H_out,
    STRIPE_SIZE,
    CONV_R: tl.constexpr,
    G_CONV: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    HAS_PERM: tl.constexpr,
    HAS_BA: tl.constexpr,
    BA_TOT_R: tl.constexpr,
    BA_TOT_PAD: tl.constexpr,
):
    """Fused block-stripe permutation + 1x128 FP8 E4M3 dequant (+ optional BF16 b,a unpack)."""
    dst_row = tl.program_id(0).to(tl.int64)
    if dst_row >= S_full:
        return
    if HAS_PERM:
        s_id = dst_row // STRIPE_SIZE
        off = dst_row - s_id * STRIPE_SIZE
        src_row = tl.load(perm_ptr + s_id).to(tl.int64) * STRIPE_SIZE + off
    else:
        src_row = dst_row

    rb = src_u8_ptr + src_row * ROW_BYTES
    offs_c = tl.arange(0, CONV_R)
    offs_g = tl.arange(0, G_CONV)
    q_f = tl.load(rb + offs_c).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    sc = tl.load((rb + CONV_R).to(tl.pointer_type(tl.float32)) + offs_g)
    y = tl.reshape(tl.reshape(q_f, (G_CONV, 128)) * sc[:, None], (CONV_R,)).to(tl.bfloat16)
    out_base = dst_ptr + dst_row * H_out
    tl.store(out_base + offs_c, y)

    if HAS_BA:
        offs_ba = tl.arange(0, BA_TOT_PAD)
        ba_mask = offs_ba < BA_TOT_R
        ba_ptr = (rb + CONV_R + 4 * G_CONV).to(tl.pointer_type(tl.bfloat16))
        ba_val = tl.load(ba_ptr + offs_ba, mask=ba_mask, other=0.0)
        tl.store(out_base + CONV_R + offs_ba, ba_val, mask=ba_mask)


@triton.jit
def _gdn_fp8_striped_pack_kernel(
    src_ptr,
    dst_u8_ptr,
    perm_ptr,
    S_full,
    H_in,
    STRIPE_SIZE,
    CONV_R: tl.constexpr,
    G_CONV: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    HAS_PERM: tl.constexpr,
    HAS_BA: tl.constexpr,
    BA_TOT_R: tl.constexpr,
    BA_TOT_PAD: tl.constexpr,
):
    """Fused block-stripe permutation + 1x128 FP8 E4M3 quant (+ optional BF16 b,a pack)."""
    dst_row = tl.program_id(0).to(tl.int64)
    if dst_row >= S_full:
        return
    if HAS_PERM:
        s_id = dst_row // STRIPE_SIZE
        off = dst_row - s_id * STRIPE_SIZE
        src_row = tl.load(perm_ptr + s_id).to(tl.int64) * STRIPE_SIZE + off
    else:
        src_row = dst_row

    in_base = src_ptr + src_row * H_in
    offs_c = tl.arange(0, CONV_R)
    offs_g = tl.arange(0, G_CONV)
    x = tl.load(in_base + offs_c).to(tl.float32)
    q_u8, sc = _gdn_quant_1x128_e4m3(tl.reshape(x, (G_CONV, 128)))
    rb = dst_u8_ptr + dst_row * ROW_BYTES
    tl.store(rb + offs_c, tl.reshape(q_u8, (CONV_R,)))
    tl.store((rb + CONV_R).to(tl.pointer_type(tl.float32)) + offs_g, sc)

    if HAS_BA:
        offs_ba = tl.arange(0, BA_TOT_PAD)
        ba_mask = offs_ba < BA_TOT_R
        ba_val = tl.load(in_base + CONV_R + offs_ba, mask=ba_mask, other=0.0)
        ba_ptr = (rb + CONV_R + 4 * G_CONV).to(tl.pointer_type(tl.bfloat16))
        tl.store(ba_ptr + offs_ba, ba_val, mask=ba_mask)


@triton.jit
def _gdn_hp2cp_unpack_fp8_kernel(
    recv_u8_ptr,
    dst_ptr,
    S_cp,
    V_TOT: tl.constexpr,
    V_R: tl.constexpr,
    G_V: tl.constexpr,
    ROW_BYTES: tl.constexpr,
):
    """Unpack 1x128 FP8 E4M3 [CP, S_cp, ROW_BYTES] -> contiguous [S_cp, CP * V_R] BF16."""
    t = tl.program_id(0).to(tl.int64)
    r = tl.program_id(1).to(tl.int64)
    if t >= S_cp:
        return
    rb = recv_u8_ptr + (r * S_cp + t) * ROW_BYTES
    offs_v = tl.arange(0, V_R)
    offs_g = tl.arange(0, G_V)
    q_f = tl.load(rb + offs_v).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    sc = tl.load((rb + V_R).to(tl.pointer_type(tl.float32)) + offs_g)
    y = tl.reshape(tl.reshape(q_f, (G_V, 128)) * sc[:, None], (V_R,)).to(tl.bfloat16)
    tl.store(dst_ptr + t * V_TOT + r * V_R + offs_v, y)


@triton.jit
def _gdn_hp2cp_bwd_pack_fp8_kernel(
    src_ptr,
    send_u8_ptr,
    S_cp,
    V_TOT: tl.constexpr,
    V_R: tl.constexpr,
    G_V: tl.constexpr,
    ROW_BYTES: tl.constexpr,
):
    """Pack [S_cp, CP * V_R] BF16 -> 1x128 FP8 E4M3 [CP, S_cp, ROW_BYTES]."""
    t = tl.program_id(0).to(tl.int64)
    r = tl.program_id(1).to(tl.int64)
    if t >= S_cp:
        return
    offs_v = tl.arange(0, V_R)
    offs_g = tl.arange(0, G_V)
    x = tl.load(src_ptr + t * V_TOT + r * V_R + offs_v).to(tl.float32)
    q_u8, sc = _gdn_quant_1x128_e4m3(tl.reshape(x, (G_V, 128)))
    rb = send_u8_ptr + (r * S_cp + t) * ROW_BYTES
    tl.store(rb + offs_v, tl.reshape(q_u8, (V_R,)))
    tl.store((rb + V_R).to(tl.pointer_type(tl.float32)) + offs_g, sc)


class _GDNCpToHpZLocalFP8(torch.autograd.Function):
    """Z-local GDN CP->HP All-to-All with fused 1x128 FP8 E4M3 quant/dequant and striped permute."""

    @staticmethod
    def forward(
        ctx,
        qkvzba: Tensor,
        qk_tot: int,
        v_tot: int,
        ba_tot: int,
        cp_size: int,
        cp_group,
        st_unperm: Optional[Tensor],
        st_reperm: Optional[Tensor],
        st_sz: int,
    ):
        # qkvzba: [S_cp, 1, 2*qk_tot + 2*v_tot + 2*ba_tot] bf16
        qkvzba_c = qkvzba if qkvzba.is_contiguous() else qkvzba.contiguous()
        s_cp, b_in, h_in = qkvzba_c.shape
        if b_in != 1:
            raise ValueError(f"_GDNCpToHpZLocalFP8 requires batch_size=1, got {b_in}")
        s_full = s_cp * cp_size
        qk_r = qk_tot // cp_size
        v_r = v_tot // cp_size
        ba_r = ba_tot // cp_size
        conv_r = 2 * qk_r + v_r
        ba_tot_r = 2 * ba_r
        h_hp = conv_r + ba_tot_r
        row_bytes = _gdn_cp2hp_fp8_row_bytes(conv_r, ba_tot_r)

        send_buf = torch.empty((s_full, row_bytes // 2), dtype=torch.bfloat16, device=qkvzba_c.device)
        z_local = torch.empty((s_cp, v_tot), dtype=torch.bfloat16, device=qkvzba_c.device)

        ba_r_pad = max(1, 1 << (ba_r - 1).bit_length())
        _gdn_cp2hp_pack_fp8_zlocal_kernel[(s_cp, cp_size)](
            qkvzba_c.view(s_cp, h_in),
            send_buf.view(torch.uint8),
            z_local,
            s_cp,
            h_in,
            QK_TOT=qk_tot,
            V_TOT=v_tot,
            BA_TOT=ba_tot,
            QK_R=qk_r,
            V_R=v_r,
            BA_R=ba_r,
            BA_R_PAD=ba_r_pad,
            G_QK=qk_r // _GDN_FP8_BLOCK,
            G_V=v_r // _GDN_FP8_BLOCK,
            ROW_BYTES=row_bytes,
            num_warps=4,
        )

        recv_buf = torch.empty_like(send_buf)
        dist.all_to_all_single(recv_buf, send_buf, group=cp_group)
        del send_buf

        qkvba_hp = torch.empty((s_full, h_hp), dtype=torch.bfloat16, device=qkvzba_c.device)
        has_perm = st_unperm is not None
        perm_arg = st_unperm if has_perm else qkvba_hp  # dummy unused pointer when HAS_PERM=False
        ba_tot_pad = max(1, 1 << (ba_tot_r - 1).bit_length())
        _gdn_fp8_striped_unpack_kernel[(s_full,)](
            recv_buf.view(torch.uint8),
            qkvba_hp,
            perm_arg,
            s_full,
            h_hp,
            int(st_sz) if has_perm else 1,
            CONV_R=conv_r,
            G_CONV=conv_r // _GDN_FP8_BLOCK,
            ROW_BYTES=row_bytes,
            HAS_PERM=has_perm,
            HAS_BA=True,
            BA_TOT_R=ba_tot_r,
            BA_TOT_PAD=ba_tot_pad,
            num_warps=4,
        )
        del recv_buf

        ctx.cp_size = cp_size
        ctx.cp_group = cp_group
        ctx.qk_tot = qk_tot
        ctx.v_tot = v_tot
        ctx.ba_tot = ba_tot
        ctx.s_cp = s_cp
        ctx.b_in = b_in
        ctx.h_in = h_in
        ctx.st_sz = int(st_sz)
        ctx.has_perm = has_perm
        if has_perm:
            ctx.save_for_backward(st_reperm)

        return qkvba_hp.view(s_full, b_in, h_hp), z_local

    @staticmethod
    def backward(ctx, d_qkvba_hp: Tensor, d_z_local: Optional[Tensor]):
        cp_size = ctx.cp_size
        cp_group = ctx.cp_group
        qk_tot = ctx.qk_tot
        v_tot = ctx.v_tot
        ba_tot = ctx.ba_tot
        s_cp = ctx.s_cp
        b_in = ctx.b_in
        h_in = ctx.h_in
        s_full = s_cp * cp_size

        qk_r = qk_tot // cp_size
        v_r = v_tot // cp_size
        ba_r = ba_tot // cp_size
        conv_r = 2 * qk_r + v_r
        ba_tot_r = 2 * ba_r
        h_hp = conv_r + ba_tot_r
        row_bytes = _gdn_cp2hp_fp8_row_bytes(conv_r, ba_tot_r)

        dq_c = d_qkvba_hp if d_qkvba_hp.is_contiguous() else d_qkvba_hp.contiguous()
        send_buf = torch.empty((s_full, row_bytes // 2), dtype=torch.bfloat16, device=dq_c.device)
        has_perm = ctx.has_perm
        perm_arg = ctx.saved_tensors[0] if has_perm else dq_c
        ba_tot_pad = max(1, 1 << (ba_tot_r - 1).bit_length())
        _gdn_fp8_striped_pack_kernel[(s_full,)](
            dq_c.view(s_full, h_hp),
            send_buf.view(torch.uint8),
            perm_arg,
            s_full,
            h_hp,
            ctx.st_sz if has_perm else 1,
            CONV_R=conv_r,
            G_CONV=conv_r // _GDN_FP8_BLOCK,
            ROW_BYTES=row_bytes,
            HAS_PERM=has_perm,
            HAS_BA=True,
            BA_TOT_R=ba_tot_r,
            BA_TOT_PAD=ba_tot_pad,
            num_warps=4,
        )

        recv_buf = torch.empty_like(send_buf)
        dist.all_to_all_single(recv_buf, send_buf, group=cp_group)
        del send_buf

        d_qkvzba = torch.empty((s_cp, h_in), dtype=torch.bfloat16, device=dq_c.device)
        has_dz = d_z_local is not None
        dz_c = (
            (d_z_local if d_z_local.is_contiguous() else d_z_local.contiguous()).view(s_cp, v_tot)
            if has_dz
            else d_qkvzba
        )
        ba_r_pad = max(1, 1 << (ba_r - 1).bit_length())
        _gdn_cp2hp_bwd_unpack_fp8_zlocal_kernel[(s_cp, cp_size)](
            recv_buf.view(torch.uint8),
            dz_c,
            d_qkvzba,
            s_cp,
            h_in,
            QK_TOT=qk_tot,
            V_TOT=v_tot,
            BA_TOT=ba_tot,
            QK_R=qk_r,
            V_R=v_r,
            BA_R=ba_r,
            BA_R_PAD=ba_r_pad,
            G_QK=qk_r // _GDN_FP8_BLOCK,
            G_V=v_r // _GDN_FP8_BLOCK,
            ROW_BYTES=row_bytes,
            HAS_DZ=has_dz,
            num_warps=4,
        )
        del recv_buf

        return d_qkvzba.view(s_cp, b_in, h_in), None, None, None, None, None, None, None, None


class _GDNHpToCpFP8(torch.autograd.Function):
    """GDN HP->CP All-to-All with fused striped permute, 1x128 FP8 E4M3 quant/dequant, and transpose."""

    @staticmethod
    def forward(
        ctx,
        core_attn_out: Tensor,
        cp_size: int,
        cp_group,
        st_unperm: Optional[Tensor],
        st_reperm: Optional[Tensor],
        st_sz: int,
    ) -> Tensor:
        # core_attn_out: [1, S_full, H_v_hp, D_v] bf16
        x_c = core_attn_out if core_attn_out.is_contiguous() else core_attn_out.contiguous()
        b_in, s_full, h_v_hp, d_v = x_c.shape
        if b_in != 1:
            raise ValueError(f"_GDNHpToCpFP8 requires batch_size=1, got {b_in}")
        v_r = h_v_hp * d_v
        s_cp = s_full // cp_size
        v_tot = v_r * cp_size
        row_bytes = _gdn_hp2cp_fp8_row_bytes(v_r)

        send_buf = torch.empty((s_full, row_bytes // 2), dtype=torch.bfloat16, device=x_c.device)
        has_perm = st_reperm is not None
        perm_arg = st_reperm if has_perm else x_c
        _gdn_fp8_striped_pack_kernel[(s_full,)](
            x_c.view(s_full, v_r),
            send_buf.view(torch.uint8),
            perm_arg,
            s_full,
            v_r,
            int(st_sz) if has_perm else 1,
            CONV_R=v_r,
            G_CONV=v_r // _GDN_FP8_BLOCK,
            ROW_BYTES=row_bytes,
            HAS_PERM=has_perm,
            HAS_BA=False,
            BA_TOT_R=0,
            BA_TOT_PAD=1,
            num_warps=4,
        )

        recv_buf = torch.empty_like(send_buf)
        dist.all_to_all_single(recv_buf, send_buf, group=cp_group)
        del send_buf

        out_cp = torch.empty((s_cp, v_tot), dtype=torch.bfloat16, device=x_c.device)
        _gdn_hp2cp_unpack_fp8_kernel[(s_cp, cp_size)](
            recv_buf.view(torch.uint8),
            out_cp,
            s_cp,
            V_TOT=v_tot,
            V_R=v_r,
            G_V=v_r // _GDN_FP8_BLOCK,
            ROW_BYTES=row_bytes,
            num_warps=4,
        )
        del recv_buf

        ctx.cp_size = cp_size
        ctx.cp_group = cp_group
        ctx.b_in = b_in
        ctx.s_full = s_full
        ctx.h_v_hp = h_v_hp
        ctx.d_v = d_v
        ctx.st_sz = int(st_sz)
        ctx.has_perm = has_perm
        if has_perm:
            ctx.save_for_backward(st_unperm)

        return out_cp.view(b_in, s_cp, h_v_hp * cp_size, d_v)

    @staticmethod
    def backward(ctx, d_out_cp: Tensor):
        cp_size = ctx.cp_size
        cp_group = ctx.cp_group
        b_in = ctx.b_in
        s_full = ctx.s_full
        h_v_hp = ctx.h_v_hp
        d_v = ctx.d_v
        v_r = h_v_hp * d_v
        s_cp = s_full // cp_size
        v_tot = v_r * cp_size
        row_bytes = _gdn_hp2cp_fp8_row_bytes(v_r)

        do_c = d_out_cp if d_out_cp.is_contiguous() else d_out_cp.contiguous()
        send_buf = torch.empty((s_full, row_bytes // 2), dtype=torch.bfloat16, device=do_c.device)
        _gdn_hp2cp_bwd_pack_fp8_kernel[(s_cp, cp_size)](
            do_c.view(s_cp, v_tot),
            send_buf.view(torch.uint8),
            s_cp,
            V_TOT=v_tot,
            V_R=v_r,
            G_V=v_r // _GDN_FP8_BLOCK,
            ROW_BYTES=row_bytes,
            num_warps=4,
        )

        recv_buf = torch.empty_like(send_buf)
        dist.all_to_all_single(recv_buf, send_buf, group=cp_group)
        del send_buf

        d_core = torch.empty((s_full, v_r), dtype=torch.bfloat16, device=do_c.device)
        has_perm = ctx.has_perm
        perm_arg = ctx.saved_tensors[0] if has_perm else d_core
        _gdn_fp8_striped_unpack_kernel[(s_full,)](
            recv_buf.view(torch.uint8),
            d_core,
            perm_arg,
            s_full,
            v_r,
            ctx.st_sz if has_perm else 1,
            CONV_R=v_r,
            G_CONV=v_r // _GDN_FP8_BLOCK,
            ROW_BYTES=row_bytes,
            HAS_PERM=has_perm,
            HAS_BA=False,
            BA_TOT_R=0,
            BA_TOT_PAD=1,
            num_warps=4,
        )
        del recv_buf

        return d_core.view(b_in, s_full, h_v_hp, d_v), None, None, None, None, None


@triton.jit
def _pre_gdn_find_doc_bounds(cu_ptr, pos, num_seqs):
    """Binary search cu_seqlens[0..num_seqs] for [start, end) containing scalar pos."""
    lo = 0
    hi = num_seqs
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        val = tl.load(cu_ptr + mid).to(tl.int32)
        go_right = val <= pos
        lo = tl.where(go_right, mid, lo)
        hi = tl.where(go_right, hi, mid)
    return tl.load(cu_ptr + lo).to(tl.int32), tl.load(cu_ptr + lo + 1).to(tl.int32)


@triton.jit
def _pre_gdn_phys_row(s, perm_ptr, stripe_size, HAS_PERM: tl.constexpr):
    if HAS_PERM:
        s_id = s // stripe_size
        off = s - s_id * stripe_size
        return tl.load(perm_ptr + s_id).to(tl.int64) * stripe_size + off
    return s.to(tl.int64)


@triton.jit
def _pre_gdn_load_fp8_head(recv_u8_ptr, phys_s, h_slot, chan_off, CONV_R: tl.constexpr, ROW_BYTES: tl.constexpr):
    rb = recv_u8_ptr + phys_s * ROW_BYTES
    q_f = tl.load(rb + h_slot * 128 + chan_off).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    sc = tl.load((rb + CONV_R).to(tl.pointer_type(tl.float32)) + h_slot)
    return (q_f * sc).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _pre_gdn_store_fp8_head(
    send_u8_ptr, phys_s, h_slot, chan_off, val_f32, CONV_R: tl.constexpr, ROW_BYTES: tl.constexpr
):
    dx_f = val_f32.to(tl.bfloat16).to(tl.float32)
    amax = tl.max(tl.abs(dx_f), axis=0)
    nz = amax > 1e-30
    amax_safe = tl.where(nz, amax, 1.0)
    scale_inv = tl.where(nz, amax * (1.0 / 448.0), 0.0)
    scale = tl.where(nz, 448.0 / amax_safe, 0.0)
    q_u8 = tl.clamp(dx_f * scale, -448.0, 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    rb = send_u8_ptr + phys_s * ROW_BYTES
    tl.store(rb + h_slot * 128 + chan_off, q_u8)
    tl.store((rb + CONV_R).to(tl.pointer_type(tl.float32)) + h_slot, scale_inv)


@triton.jit
def _fused_pre_gdn_fwd_qk_fp8_kernel(
    recv_u8_ptr,
    w_ptr,
    q_out_ptr,
    k_out_ptr,
    perm_ptr,
    cu_seqlens_ptr,
    seq_len,
    num_seqs,
    stripe_size,
    w_sc,
    w_sw,
    q_ss,
    q_sh,
    k_ss,
    k_sh,
    eps,
    N_KH: tl.constexpr,
    REPEAT: tl.constexpr,
    CONV_R: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    HAS_PERM: tl.constexpr,
    IS_PACKED: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """FP8-native striped-unperm + shift-register conv1d + SiLU + L2Norm + repeat for Q and K."""
    h_slot = tl.program_id(0)
    pid_s = tl.program_id(1)
    is_q = h_slot < N_KH
    kh = tl.where(is_q, h_slot, h_slot - N_KH)

    chan_off = tl.arange(0, 128)
    chan = h_slot * 128 + chan_off
    w0 = tl.load(w_ptr + chan * w_sc + 0 * w_sw).to(tl.float32)
    w1 = tl.load(w_ptr + chan * w_sc + 1 * w_sw).to(tl.float32)
    w2 = tl.load(w_ptr + chan * w_sc + 2 * w_sw).to(tl.float32)
    w3 = tl.load(w_ptr + chan * w_sc + 3 * w_sw).to(tl.float32)

    s0 = pid_s * BLOCK_S
    if s0 >= seq_len:
        return
    if IS_PACKED:
        d_start, d_end = _pre_gdn_find_doc_bounds(cu_seqlens_ptr, s0, num_seqs)
        same_doc = (s0 - 3 >= d_start) & (s0 + BLOCK_S <= d_end)
    else:
        d_start = 0
        d_end = seq_len
        same_doc = (s0 >= 3) & (s0 + BLOCK_S <= seq_len)

    same_stripe = (not HAS_PERM) or ((s0 // stripe_size) == ((s0 + BLOCK_S - 1) // stripe_size))
    fast_path = same_doc & same_stripe

    out_ptr = tl.where(is_q, q_out_ptr, k_out_ptr)
    out_ss = tl.where(is_q, q_ss, k_ss)
    out_sh = tl.where(is_q, q_sh, k_sh)

    if fast_path:
        xm3 = _pre_gdn_load_fp8_head(
            recv_u8_ptr, _pre_gdn_phys_row(s0 - 3, perm_ptr, stripe_size, HAS_PERM), h_slot, chan_off, CONV_R, ROW_BYTES
        )
        xm2 = _pre_gdn_load_fp8_head(
            recv_u8_ptr, _pre_gdn_phys_row(s0 - 2, perm_ptr, stripe_size, HAS_PERM), h_slot, chan_off, CONV_R, ROW_BYTES
        )
        xm1 = _pre_gdn_load_fp8_head(
            recv_u8_ptr, _pre_gdn_phys_row(s0 - 1, perm_ptr, stripe_size, HAS_PERM), h_slot, chan_off, CONV_R, ROW_BYTES
        )
        phys_s0 = _pre_gdn_phys_row(s0, perm_ptr, stripe_size, HAS_PERM)
        for off in range(0, BLOCK_S):
            s64 = (s0 + off).to(tl.int64)
            x0 = _pre_gdn_load_fp8_head(recv_u8_ptr, phys_s0 + off, h_slot, chan_off, CONV_R, ROW_BYTES)
            conv = (w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * x0).to(tl.bfloat16).to(tl.float32)
            silu_bf = (conv * tl.sigmoid(conv)).to(tl.bfloat16).to(tl.float32)
            rstd = 1.0 / tl.sqrt(tl.sum(silu_bf * silu_bf, axis=0) + eps)
            out_v = (silu_bf * rstd).to(tl.bfloat16)
            for r in tl.static_range(REPEAT):
                vh = kh * REPEAT + r
                tl.store(out_ptr + s64 * out_ss + vh * out_sh + chan_off, out_v)
            xm3 = xm2
            xm2 = xm1
            xm1 = x0
    else:
        xm3 = (
            _pre_gdn_load_fp8_head(
                recv_u8_ptr,
                _pre_gdn_phys_row(s0 - 3, perm_ptr, stripe_size, HAS_PERM),
                h_slot,
                chan_off,
                CONV_R,
                ROW_BYTES,
            )
            if s0 - 3 >= d_start
            else tl.zeros([128], dtype=tl.float32)
        )
        xm2 = (
            _pre_gdn_load_fp8_head(
                recv_u8_ptr,
                _pre_gdn_phys_row(s0 - 2, perm_ptr, stripe_size, HAS_PERM),
                h_slot,
                chan_off,
                CONV_R,
                ROW_BYTES,
            )
            if s0 - 2 >= d_start
            else tl.zeros([128], dtype=tl.float32)
        )
        xm1 = (
            _pre_gdn_load_fp8_head(
                recv_u8_ptr,
                _pre_gdn_phys_row(s0 - 1, perm_ptr, stripe_size, HAS_PERM),
                h_slot,
                chan_off,
                CONV_R,
                ROW_BYTES,
            )
            if s0 - 1 >= d_start
            else tl.zeros([128], dtype=tl.float32)
        )
        cur_end = d_end
        s_end = tl.minimum(s0 + BLOCK_S, seq_len)
        for s in range(s0, s_end):
            s64 = s.to(tl.int64)
            if IS_PACKED:
                if s >= cur_end:
                    xm3 = tl.zeros([128], dtype=tl.float32)
                    xm2 = tl.zeros([128], dtype=tl.float32)
                    xm1 = tl.zeros([128], dtype=tl.float32)
                    _, cur_end = _pre_gdn_find_doc_bounds(cu_seqlens_ptr, s, num_seqs)
            x0 = _pre_gdn_load_fp8_head(
                recv_u8_ptr, _pre_gdn_phys_row(s, perm_ptr, stripe_size, HAS_PERM), h_slot, chan_off, CONV_R, ROW_BYTES
            )
            conv = (w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * x0).to(tl.bfloat16).to(tl.float32)
            silu_bf = (conv * tl.sigmoid(conv)).to(tl.bfloat16).to(tl.float32)
            rstd = 1.0 / tl.sqrt(tl.sum(silu_bf * silu_bf, axis=0) + eps)
            out_v = (silu_bf * rstd).to(tl.bfloat16)
            for r in tl.static_range(REPEAT):
                vh = kh * REPEAT + r
                tl.store(out_ptr + s64 * out_ss + vh * out_sh + chan_off, out_v)
            xm3 = xm2
            xm2 = xm1
            xm1 = x0


@triton.jit
def _fused_pre_gdn_fwd_v_fp8_kernel(
    recv_u8_ptr,
    w_ptr,
    v_out_ptr,
    perm_ptr,
    cu_seqlens_ptr,
    seq_len,
    num_seqs,
    stripe_size,
    w_sc,
    w_sw,
    v_ss,
    v_sh,
    V_HEAD_OFF: tl.constexpr,
    CONV_R: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    HAS_PERM: tl.constexpr,
    IS_PACKED: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """FP8-native striped-unperm + shift-register conv1d + SiLU for V."""
    vh = tl.program_id(0)
    pid_s = tl.program_id(1)
    h_slot = V_HEAD_OFF + vh

    chan_off = tl.arange(0, 128)
    chan = h_slot * 128 + chan_off
    w0 = tl.load(w_ptr + chan * w_sc + 0 * w_sw).to(tl.float32)
    w1 = tl.load(w_ptr + chan * w_sc + 1 * w_sw).to(tl.float32)
    w2 = tl.load(w_ptr + chan * w_sc + 2 * w_sw).to(tl.float32)
    w3 = tl.load(w_ptr + chan * w_sc + 3 * w_sw).to(tl.float32)

    s0 = pid_s * BLOCK_S
    if s0 >= seq_len:
        return
    if IS_PACKED:
        d_start, d_end = _pre_gdn_find_doc_bounds(cu_seqlens_ptr, s0, num_seqs)
        same_doc = (s0 - 3 >= d_start) & (s0 + BLOCK_S <= d_end)
    else:
        d_start = 0
        d_end = seq_len
        same_doc = (s0 >= 3) & (s0 + BLOCK_S <= seq_len)

    same_stripe = (not HAS_PERM) or ((s0 // stripe_size) == ((s0 + BLOCK_S - 1) // stripe_size))
    fast_path = same_doc & same_stripe
    out_base = vh * v_sh + chan_off

    if fast_path:
        xm3 = _pre_gdn_load_fp8_head(
            recv_u8_ptr, _pre_gdn_phys_row(s0 - 3, perm_ptr, stripe_size, HAS_PERM), h_slot, chan_off, CONV_R, ROW_BYTES
        )
        xm2 = _pre_gdn_load_fp8_head(
            recv_u8_ptr, _pre_gdn_phys_row(s0 - 2, perm_ptr, stripe_size, HAS_PERM), h_slot, chan_off, CONV_R, ROW_BYTES
        )
        xm1 = _pre_gdn_load_fp8_head(
            recv_u8_ptr, _pre_gdn_phys_row(s0 - 1, perm_ptr, stripe_size, HAS_PERM), h_slot, chan_off, CONV_R, ROW_BYTES
        )
        phys_s0 = _pre_gdn_phys_row(s0, perm_ptr, stripe_size, HAS_PERM)
        for off in range(0, BLOCK_S):
            s64 = (s0 + off).to(tl.int64)
            x0 = _pre_gdn_load_fp8_head(recv_u8_ptr, phys_s0 + off, h_slot, chan_off, CONV_R, ROW_BYTES)
            conv = (w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * x0).to(tl.bfloat16).to(tl.float32)
            out_v = (conv * tl.sigmoid(conv)).to(tl.bfloat16)
            tl.store(v_out_ptr + s64 * v_ss + out_base, out_v)
            xm3 = xm2
            xm2 = xm1
            xm1 = x0
    else:
        xm3 = (
            _pre_gdn_load_fp8_head(
                recv_u8_ptr,
                _pre_gdn_phys_row(s0 - 3, perm_ptr, stripe_size, HAS_PERM),
                h_slot,
                chan_off,
                CONV_R,
                ROW_BYTES,
            )
            if s0 - 3 >= d_start
            else tl.zeros([128], dtype=tl.float32)
        )
        xm2 = (
            _pre_gdn_load_fp8_head(
                recv_u8_ptr,
                _pre_gdn_phys_row(s0 - 2, perm_ptr, stripe_size, HAS_PERM),
                h_slot,
                chan_off,
                CONV_R,
                ROW_BYTES,
            )
            if s0 - 2 >= d_start
            else tl.zeros([128], dtype=tl.float32)
        )
        xm1 = (
            _pre_gdn_load_fp8_head(
                recv_u8_ptr,
                _pre_gdn_phys_row(s0 - 1, perm_ptr, stripe_size, HAS_PERM),
                h_slot,
                chan_off,
                CONV_R,
                ROW_BYTES,
            )
            if s0 - 1 >= d_start
            else tl.zeros([128], dtype=tl.float32)
        )
        cur_end = d_end
        s_end = tl.minimum(s0 + BLOCK_S, seq_len)
        for s in range(s0, s_end):
            s64 = s.to(tl.int64)
            if IS_PACKED:
                if s >= cur_end:
                    xm3 = tl.zeros([128], dtype=tl.float32)
                    xm2 = tl.zeros([128], dtype=tl.float32)
                    xm1 = tl.zeros([128], dtype=tl.float32)
                    _, cur_end = _pre_gdn_find_doc_bounds(cu_seqlens_ptr, s, num_seqs)
            x0 = _pre_gdn_load_fp8_head(
                recv_u8_ptr, _pre_gdn_phys_row(s, perm_ptr, stripe_size, HAS_PERM), h_slot, chan_off, CONV_R, ROW_BYTES
            )
            conv = (w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * x0).to(tl.bfloat16).to(tl.float32)
            out_v = (conv * tl.sigmoid(conv)).to(tl.bfloat16)
            tl.store(v_out_ptr + s64 * v_ss + out_base, out_v)
            xm3 = xm2
            xm2 = xm1
            xm1 = x0


@triton.jit
def _fused_pre_gdn_g_beta_fwd_fp8_kernel(
    recv_u8_ptr,
    A_log_ptr,
    dt_bias_ptr,
    g_out_ptr,
    beta_out_ptr,
    perm_ptr,
    seq_len,
    stripe_size,
    g_ss,
    beta_ss,
    N_VH: tl.constexpr,
    N_VH_PAD: tl.constexpr,
    BA_BYTE_OFF: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    HAS_PERM: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid_s = tl.program_id(0)
    s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    s_mask = s_offs < seq_len
    h_offs = tl.arange(0, N_VH_PAD)
    h_mask = h_offs < N_VH
    mask = s_mask[:, None] & h_mask[None, :]

    if HAS_PERM:
        s_id = tl.minimum(s_offs, seq_len - 1) // stripe_size
        off = s_offs - s_id * stripe_size
        phys_s = tl.load(perm_ptr + s_id, mask=s_mask, other=0).to(tl.int64) * stripe_size + off
    else:
        phys_s = s_offs.to(tl.int64)

    ba_base = (recv_u8_ptr + phys_s[:, None] * ROW_BYTES + BA_BYTE_OFF).to(tl.pointer_type(tl.bfloat16))
    beta_raw = tl.load(ba_base + h_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    alpha_raw = tl.load(ba_base + N_VH + h_offs[None, :], mask=mask, other=0.0).to(tl.float32)

    A_log = tl.load(A_log_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)

    pre = alpha_raw + dt_bias[None, :]
    sp = tl.where(pre > 20.0, pre, tl.log(1.0 + tl.exp(tl.minimum(pre, 20.0))))
    g_val = -tl.exp(A_log)[None, :] * sp
    b_val = tl.sigmoid(beta_raw)

    tl.store(g_out_ptr + s_offs.to(tl.int64)[:, None] * g_ss + h_offs[None, :], g_val, mask=mask)
    tl.store(beta_out_ptr + s_offs.to(tl.int64)[:, None] * beta_ss + h_offs[None, :], b_val, mask=mask)


@triton.jit
def _fused_pre_gdn_bwd_qk_fp8_kernel(
    recv_u8_ptr,
    w_ptr,
    dq_ptr,
    dk_ptr,
    send_u8_ptr,
    dw_fp32_ptr,
    perm_ptr,
    cu_seqlens_ptr,
    seq_len,
    num_seqs,
    stripe_size,
    w_sc,
    w_sw,
    dq_ss,
    dq_sh,
    dk_ss,
    dk_sh,
    eps,
    N_KH: tl.constexpr,
    REPEAT: tl.constexpr,
    CONV_R: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    HAS_PERM: tl.constexpr,
    IS_PACKED: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """FP8-native Q/K backward: dequant recv_u8 -> conv/SiLU/L2Norm bwd -> quant directly into send_u8."""
    h_slot = tl.program_id(0)
    pid_s = tl.program_id(1)
    is_q = h_slot < N_KH
    kh = tl.where(is_q, h_slot, h_slot - N_KH)

    chan_off = tl.arange(0, 128)
    chan = h_slot * 128 + chan_off
    s_begin = pid_s * BLOCK_S
    if s_begin >= seq_len:
        return
    s_end = tl.minimum(s_begin + BLOCK_S, seq_len)

    w0 = tl.load(w_ptr + chan * w_sc + 0 * w_sw).to(tl.float32)
    w1 = tl.load(w_ptr + chan * w_sc + 1 * w_sw).to(tl.float32)
    w2 = tl.load(w_ptr + chan * w_sc + 2 * w_sw).to(tl.float32)
    w3 = tl.load(w_ptr + chan * w_sc + 3 * w_sw).to(tl.float32)

    dw0 = tl.zeros([128], dtype=tl.float32)
    dw1 = tl.zeros([128], dtype=tl.float32)
    dw2 = tl.zeros([128], dtype=tl.float32)
    dw3 = tl.zeros([128], dtype=tl.float32)

    if IS_PACKED:
        cur_start, cur_end = _pre_gdn_find_doc_bounds(cu_seqlens_ptr, s_begin, num_seqs)
        same_doc = (s_begin - 3 >= cur_start) & (s_begin + BLOCK_S + 3 <= cur_end)
    else:
        cur_start = 0
        cur_end = seq_len
        same_doc = (s_begin >= 3) & (s_begin + BLOCK_S + 3 <= seq_len)

    same_stripe = (not HAS_PERM) or ((s_begin // stripe_size) == ((s_begin + BLOCK_S - 1) // stripe_size))
    fast_path = same_doc & same_stripe

    g_ptr = tl.where(is_q, dq_ptr, dk_ptr)
    g_ss = tl.where(is_q, dq_ss, dk_ss)
    g_sh = tl.where(is_q, dq_sh, dk_sh)

    if fast_path:
        xm3 = _pre_gdn_load_fp8_head(
            recv_u8_ptr,
            _pre_gdn_phys_row(s_begin - 3, perm_ptr, stripe_size, HAS_PERM),
            h_slot,
            chan_off,
            CONV_R,
            ROW_BYTES,
        )
        xm2 = _pre_gdn_load_fp8_head(
            recv_u8_ptr,
            _pre_gdn_phys_row(s_begin - 2, perm_ptr, stripe_size, HAS_PERM),
            h_slot,
            chan_off,
            CONV_R,
            ROW_BYTES,
        )
        xm1 = _pre_gdn_load_fp8_head(
            recv_u8_ptr,
            _pre_gdn_phys_row(s_begin - 1, perm_ptr, stripe_size, HAS_PERM),
            h_slot,
            chan_off,
            CONV_R,
            ROW_BYTES,
        )
        phys_s0 = _pre_gdn_phys_row(s_begin, perm_ptr, stripe_size, HAS_PERM)
        dx_m3 = tl.zeros([128], dtype=tl.float32)
        dx_m2 = tl.zeros([128], dtype=tl.float32)
        dx_m1 = tl.zeros([128], dtype=tl.float32)

        for off in tl.static_range(3):
            s64 = (s_begin + off).to(tl.int64)
            x0 = _pre_gdn_load_fp8_head(recv_u8_ptr, phys_s0 + off, h_slot, chan_off, CONV_R, ROW_BYTES)
            conv = w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * x0
            conv_bf = conv.to(tl.bfloat16).to(tl.float32)
            sig = tl.sigmoid(conv)
            silu_bf = (conv_bf * tl.sigmoid(conv_bf)).to(tl.bfloat16).to(tl.float32)
            g_sum = tl.zeros([128], dtype=tl.float32)
            for r in tl.static_range(REPEAT):
                g_sum += tl.load(g_ptr + s64 * g_ss + (kh * REPEAT + r) * g_sh + chan_off).to(tl.float32)
            inv_n = 1.0 / tl.sqrt(tl.sum(silu_bf * silu_bf, axis=0) + eps)
            dot = tl.sum(g_sum * silu_bf, axis=0)
            d_silu = (g_sum * inv_n - silu_bf * (dot * (inv_n * inv_n * inv_n))).to(tl.bfloat16).to(tl.float32)
            d_conv = d_silu * sig * (1.0 + conv * (1.0 - sig))
            dw0 += d_conv * xm3
            dw1 += d_conv * xm2
            dw2 += d_conv * xm1
            dw3 += d_conv * x0
            dx_m3 = dx_m2 + w1 * d_conv
            dx_m2 = dx_m1 + w2 * d_conv
            dx_m1 = w3 * d_conv
            xm3 = xm2
            xm2 = xm1
            xm1 = x0

        for off in range(3, BLOCK_S):
            s64 = (s_begin + off).to(tl.int64)
            x0 = _pre_gdn_load_fp8_head(recv_u8_ptr, phys_s0 + off, h_slot, chan_off, CONV_R, ROW_BYTES)
            conv = w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * x0
            conv_bf = conv.to(tl.bfloat16).to(tl.float32)
            sig = tl.sigmoid(conv)
            silu_bf = (conv_bf * tl.sigmoid(conv_bf)).to(tl.bfloat16).to(tl.float32)
            g_sum = tl.zeros([128], dtype=tl.float32)
            for r in tl.static_range(REPEAT):
                g_sum += tl.load(g_ptr + s64 * g_ss + (kh * REPEAT + r) * g_sh + chan_off).to(tl.float32)
            inv_n = 1.0 / tl.sqrt(tl.sum(silu_bf * silu_bf, axis=0) + eps)
            dot = tl.sum(g_sum * silu_bf, axis=0)
            d_silu = (g_sum * inv_n - silu_bf * (dot * (inv_n * inv_n * inv_n))).to(tl.bfloat16).to(tl.float32)
            d_conv = d_silu * sig * (1.0 + conv * (1.0 - sig))
            dw0 += d_conv * xm3
            dw1 += d_conv * xm2
            dw2 += d_conv * xm1
            dw3 += d_conv * x0
            _pre_gdn_store_fp8_head(
                send_u8_ptr, phys_s0 + off - 3, h_slot, chan_off, dx_m3 + w0 * d_conv, CONV_R, ROW_BYTES
            )
            dx_m3 = dx_m2 + w1 * d_conv
            dx_m2 = dx_m1 + w2 * d_conv
            dx_m1 = w3 * d_conv
            xm3 = xm2
            xm2 = xm1
            xm1 = x0

        for off in tl.static_range(3):
            s = s_begin + BLOCK_S + off
            s64 = s.to(tl.int64)
            x0 = _pre_gdn_load_fp8_head(
                recv_u8_ptr, _pre_gdn_phys_row(s, perm_ptr, stripe_size, HAS_PERM), h_slot, chan_off, CONV_R, ROW_BYTES
            )
            conv = w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * x0
            conv_bf = conv.to(tl.bfloat16).to(tl.float32)
            sig = tl.sigmoid(conv)
            silu_bf = (conv_bf * tl.sigmoid(conv_bf)).to(tl.bfloat16).to(tl.float32)
            g_sum = tl.zeros([128], dtype=tl.float32)
            for r in tl.static_range(REPEAT):
                g_sum += tl.load(g_ptr + s64 * g_ss + (kh * REPEAT + r) * g_sh + chan_off).to(tl.float32)
            inv_n = 1.0 / tl.sqrt(tl.sum(silu_bf * silu_bf, axis=0) + eps)
            dot = tl.sum(g_sum * silu_bf, axis=0)
            d_silu = (g_sum * inv_n - silu_bf * (dot * (inv_n * inv_n * inv_n))).to(tl.bfloat16).to(tl.float32)
            d_conv = d_silu * sig * (1.0 + conv * (1.0 - sig))
            _pre_gdn_store_fp8_head(
                send_u8_ptr, phys_s0 + BLOCK_S + off - 3, h_slot, chan_off, dx_m3 + w0 * d_conv, CONV_R, ROW_BYTES
            )
            dx_m3 = dx_m2 + w1 * d_conv
            dx_m2 = dx_m1 + w2 * d_conv
            dx_m1 = w3 * d_conv
            xm3 = xm2
            xm2 = xm1
            xm1 = x0
    else:
        xm3 = (
            _pre_gdn_load_fp8_head(
                recv_u8_ptr,
                _pre_gdn_phys_row(s_begin - 3, perm_ptr, stripe_size, HAS_PERM),
                h_slot,
                chan_off,
                CONV_R,
                ROW_BYTES,
            )
            if s_begin - 3 >= cur_start
            else tl.zeros([128], dtype=tl.float32)
        )
        xm2 = (
            _pre_gdn_load_fp8_head(
                recv_u8_ptr,
                _pre_gdn_phys_row(s_begin - 2, perm_ptr, stripe_size, HAS_PERM),
                h_slot,
                chan_off,
                CONV_R,
                ROW_BYTES,
            )
            if s_begin - 2 >= cur_start
            else tl.zeros([128], dtype=tl.float32)
        )
        xm1 = (
            _pre_gdn_load_fp8_head(
                recv_u8_ptr,
                _pre_gdn_phys_row(s_begin - 1, perm_ptr, stripe_size, HAS_PERM),
                h_slot,
                chan_off,
                CONV_R,
                ROW_BYTES,
            )
            if s_begin - 1 >= cur_start
            else tl.zeros([128], dtype=tl.float32)
        )
        dx_m3 = tl.zeros([128], dtype=tl.float32)
        dx_m2 = tl.zeros([128], dtype=tl.float32)
        dx_m1 = tl.zeros([128], dtype=tl.float32)
        age = s_begin - cur_start
        loop_end = tl.minimum(s_end + 3, seq_len)
        for s in range(s_begin, loop_end):
            s64 = s.to(tl.int64)
            if IS_PACKED:
                if s >= cur_end:
                    cur_start, cur_end = _pre_gdn_find_doc_bounds(cu_seqlens_ptr, s, num_seqs)
                    xm3 = tl.zeros([128], dtype=tl.float32)
                    xm2 = tl.zeros([128], dtype=tl.float32)
                    xm1 = tl.zeros([128], dtype=tl.float32)
                    age = 0
            x0 = _pre_gdn_load_fp8_head(
                recv_u8_ptr, _pre_gdn_phys_row(s, perm_ptr, stripe_size, HAS_PERM), h_slot, chan_off, CONV_R, ROW_BYTES
            )
            conv = w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * x0
            conv_bf = conv.to(tl.bfloat16).to(tl.float32)
            sig = tl.sigmoid(conv)
            silu_bf = (conv_bf * tl.sigmoid(conv_bf)).to(tl.bfloat16).to(tl.float32)
            g_sum = tl.zeros([128], dtype=tl.float32)
            for r in tl.static_range(REPEAT):
                g_sum += tl.load(g_ptr + s64 * g_ss + (kh * REPEAT + r) * g_sh + chan_off).to(tl.float32)
            inv_n = 1.0 / tl.sqrt(tl.sum(silu_bf * silu_bf, axis=0) + eps)
            dot = tl.sum(g_sum * silu_bf, axis=0)
            d_silu = (g_sum * inv_n - silu_bf * (dot * (inv_n * inv_n * inv_n))).to(tl.bfloat16).to(tl.float32)
            d_conv = d_silu * sig * (1.0 + conv * (1.0 - sig))
            if s < s_end:
                dw0 += d_conv * xm3
                dw1 += d_conv * xm2
                dw2 += d_conv * xm1
                dw3 += d_conv * x0
            if age >= 3:
                dx_m3 += w0 * d_conv
            if age >= 2:
                dx_m2 += w1 * d_conv
            if age >= 1:
                dx_m1 += w2 * d_conv
            dx_0 = w3 * d_conv
            emit_s = s - 3
            if emit_s >= s_begin:
                _pre_gdn_store_fp8_head(
                    send_u8_ptr,
                    _pre_gdn_phys_row(emit_s, perm_ptr, stripe_size, HAS_PERM),
                    h_slot,
                    chan_off,
                    dx_m3,
                    CONV_R,
                    ROW_BYTES,
                )
            dx_m3 = dx_m2
            dx_m2 = dx_m1
            dx_m1 = dx_0
            xm3 = xm2
            xm2 = xm1
            xm1 = x0
            age += 1
        for rem in tl.static_range(3):
            emit_s = loop_end - 3 + rem
            if (emit_s >= s_begin) & (emit_s < s_end):
                val = dx_m3 if rem == 0 else (dx_m2 if rem == 1 else dx_m1)
                _pre_gdn_store_fp8_head(
                    send_u8_ptr,
                    _pre_gdn_phys_row(emit_s, perm_ptr, stripe_size, HAS_PERM),
                    h_slot,
                    chan_off,
                    val,
                    CONV_R,
                    ROW_BYTES,
                )

    base_dw = chan.to(tl.int64) * 4
    tl.atomic_add(dw_fp32_ptr + base_dw + 0, dw0, sem="relaxed")
    tl.atomic_add(dw_fp32_ptr + base_dw + 1, dw1, sem="relaxed")
    tl.atomic_add(dw_fp32_ptr + base_dw + 2, dw2, sem="relaxed")
    tl.atomic_add(dw_fp32_ptr + base_dw + 3, dw3, sem="relaxed")


@triton.jit
def _fused_pre_gdn_bwd_v_fp8_kernel(
    recv_u8_ptr,
    w_ptr,
    dv_ptr,
    send_u8_ptr,
    dw_fp32_ptr,
    perm_ptr,
    cu_seqlens_ptr,
    seq_len,
    num_seqs,
    stripe_size,
    w_sc,
    w_sw,
    dv_ss,
    dv_sh,
    V_HEAD_OFF: tl.constexpr,
    CONV_R: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    HAS_PERM: tl.constexpr,
    IS_PACKED: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """FP8-native V backward: dequant recv_u8 -> conv/SiLU bwd -> quant directly into send_u8."""
    vh = tl.program_id(0)
    pid_s = tl.program_id(1)
    h_slot = V_HEAD_OFF + vh

    chan_off = tl.arange(0, 128)
    chan = h_slot * 128 + chan_off
    s_begin = pid_s * BLOCK_S
    if s_begin >= seq_len:
        return
    s_end = tl.minimum(s_begin + BLOCK_S, seq_len)

    w0 = tl.load(w_ptr + chan * w_sc + 0 * w_sw).to(tl.float32)
    w1 = tl.load(w_ptr + chan * w_sc + 1 * w_sw).to(tl.float32)
    w2 = tl.load(w_ptr + chan * w_sc + 2 * w_sw).to(tl.float32)
    w3 = tl.load(w_ptr + chan * w_sc + 3 * w_sw).to(tl.float32)

    dw0 = tl.zeros([128], dtype=tl.float32)
    dw1 = tl.zeros([128], dtype=tl.float32)
    dw2 = tl.zeros([128], dtype=tl.float32)
    dw3 = tl.zeros([128], dtype=tl.float32)

    if IS_PACKED:
        cur_start, cur_end = _pre_gdn_find_doc_bounds(cu_seqlens_ptr, s_begin, num_seqs)
        same_doc = (s_begin - 3 >= cur_start) & (s_begin + BLOCK_S + 3 <= cur_end)
    else:
        cur_start = 0
        cur_end = seq_len
        same_doc = (s_begin >= 3) & (s_begin + BLOCK_S + 3 <= seq_len)

    same_stripe = (not HAS_PERM) or ((s_begin // stripe_size) == ((s_begin + BLOCK_S - 1) // stripe_size))
    fast_path = same_doc & same_stripe
    dv_base = vh * dv_sh + chan_off

    if fast_path:
        xm3 = _pre_gdn_load_fp8_head(
            recv_u8_ptr,
            _pre_gdn_phys_row(s_begin - 3, perm_ptr, stripe_size, HAS_PERM),
            h_slot,
            chan_off,
            CONV_R,
            ROW_BYTES,
        )
        xm2 = _pre_gdn_load_fp8_head(
            recv_u8_ptr,
            _pre_gdn_phys_row(s_begin - 2, perm_ptr, stripe_size, HAS_PERM),
            h_slot,
            chan_off,
            CONV_R,
            ROW_BYTES,
        )
        xm1 = _pre_gdn_load_fp8_head(
            recv_u8_ptr,
            _pre_gdn_phys_row(s_begin - 1, perm_ptr, stripe_size, HAS_PERM),
            h_slot,
            chan_off,
            CONV_R,
            ROW_BYTES,
        )
        phys_s0 = _pre_gdn_phys_row(s_begin, perm_ptr, stripe_size, HAS_PERM)
        dx_m3 = tl.zeros([128], dtype=tl.float32)
        dx_m2 = tl.zeros([128], dtype=tl.float32)
        dx_m1 = tl.zeros([128], dtype=tl.float32)

        for off in tl.static_range(3):
            s64 = (s_begin + off).to(tl.int64)
            x0 = _pre_gdn_load_fp8_head(recv_u8_ptr, phys_s0 + off, h_slot, chan_off, CONV_R, ROW_BYTES)
            conv = w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * x0
            sig = tl.sigmoid(conv)
            d_silu = tl.load(dv_ptr + s64 * dv_ss + dv_base).to(tl.float32)
            d_conv = d_silu * sig * (1.0 + conv * (1.0 - sig))
            dw0 += d_conv * xm3
            dw1 += d_conv * xm2
            dw2 += d_conv * xm1
            dw3 += d_conv * x0
            dx_m3 = dx_m2 + w1 * d_conv
            dx_m2 = dx_m1 + w2 * d_conv
            dx_m1 = w3 * d_conv
            xm3 = xm2
            xm2 = xm1
            xm1 = x0

        for off in range(3, BLOCK_S):
            s64 = (s_begin + off).to(tl.int64)
            x0 = _pre_gdn_load_fp8_head(recv_u8_ptr, phys_s0 + off, h_slot, chan_off, CONV_R, ROW_BYTES)
            conv = w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * x0
            sig = tl.sigmoid(conv)
            d_silu = tl.load(dv_ptr + s64 * dv_ss + dv_base).to(tl.float32)
            d_conv = d_silu * sig * (1.0 + conv * (1.0 - sig))
            dw0 += d_conv * xm3
            dw1 += d_conv * xm2
            dw2 += d_conv * xm1
            dw3 += d_conv * x0
            _pre_gdn_store_fp8_head(
                send_u8_ptr, phys_s0 + off - 3, h_slot, chan_off, dx_m3 + w0 * d_conv, CONV_R, ROW_BYTES
            )
            dx_m3 = dx_m2 + w1 * d_conv
            dx_m2 = dx_m1 + w2 * d_conv
            dx_m1 = w3 * d_conv
            xm3 = xm2
            xm2 = xm1
            xm1 = x0

        for off in tl.static_range(3):
            s = s_begin + BLOCK_S + off
            s64 = s.to(tl.int64)
            x0 = _pre_gdn_load_fp8_head(
                recv_u8_ptr, _pre_gdn_phys_row(s, perm_ptr, stripe_size, HAS_PERM), h_slot, chan_off, CONV_R, ROW_BYTES
            )
            conv = w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * x0
            sig = tl.sigmoid(conv)
            d_silu = tl.load(dv_ptr + s64 * dv_ss + dv_base).to(tl.float32)
            d_conv = d_silu * sig * (1.0 + conv * (1.0 - sig))
            _pre_gdn_store_fp8_head(
                send_u8_ptr, phys_s0 + BLOCK_S + off - 3, h_slot, chan_off, dx_m3 + w0 * d_conv, CONV_R, ROW_BYTES
            )
            dx_m3 = dx_m2 + w1 * d_conv
            dx_m2 = dx_m1 + w2 * d_conv
            dx_m1 = w3 * d_conv
            xm3 = xm2
            xm2 = xm1
            xm1 = x0
    else:
        xm3 = (
            _pre_gdn_load_fp8_head(
                recv_u8_ptr,
                _pre_gdn_phys_row(s_begin - 3, perm_ptr, stripe_size, HAS_PERM),
                h_slot,
                chan_off,
                CONV_R,
                ROW_BYTES,
            )
            if s_begin - 3 >= cur_start
            else tl.zeros([128], dtype=tl.float32)
        )
        xm2 = (
            _pre_gdn_load_fp8_head(
                recv_u8_ptr,
                _pre_gdn_phys_row(s_begin - 2, perm_ptr, stripe_size, HAS_PERM),
                h_slot,
                chan_off,
                CONV_R,
                ROW_BYTES,
            )
            if s_begin - 2 >= cur_start
            else tl.zeros([128], dtype=tl.float32)
        )
        xm1 = (
            _pre_gdn_load_fp8_head(
                recv_u8_ptr,
                _pre_gdn_phys_row(s_begin - 1, perm_ptr, stripe_size, HAS_PERM),
                h_slot,
                chan_off,
                CONV_R,
                ROW_BYTES,
            )
            if s_begin - 1 >= cur_start
            else tl.zeros([128], dtype=tl.float32)
        )
        dx_m3 = tl.zeros([128], dtype=tl.float32)
        dx_m2 = tl.zeros([128], dtype=tl.float32)
        dx_m1 = tl.zeros([128], dtype=tl.float32)
        age = s_begin - cur_start
        loop_end = tl.minimum(s_end + 3, seq_len)
        for s in range(s_begin, loop_end):
            s64 = s.to(tl.int64)
            if IS_PACKED:
                if s >= cur_end:
                    cur_start, cur_end = _pre_gdn_find_doc_bounds(cu_seqlens_ptr, s, num_seqs)
                    xm3 = tl.zeros([128], dtype=tl.float32)
                    xm2 = tl.zeros([128], dtype=tl.float32)
                    xm1 = tl.zeros([128], dtype=tl.float32)
                    age = 0
            x0 = _pre_gdn_load_fp8_head(
                recv_u8_ptr, _pre_gdn_phys_row(s, perm_ptr, stripe_size, HAS_PERM), h_slot, chan_off, CONV_R, ROW_BYTES
            )
            conv = w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * x0
            sig = tl.sigmoid(conv)
            d_silu = tl.load(dv_ptr + s64 * dv_ss + dv_base).to(tl.float32)
            d_conv = d_silu * sig * (1.0 + conv * (1.0 - sig))
            if s < s_end:
                dw0 += d_conv * xm3
                dw1 += d_conv * xm2
                dw2 += d_conv * xm1
                dw3 += d_conv * x0
            if age >= 3:
                dx_m3 += w0 * d_conv
            if age >= 2:
                dx_m2 += w1 * d_conv
            if age >= 1:
                dx_m1 += w2 * d_conv
            dx_0 = w3 * d_conv
            emit_s = s - 3
            if emit_s >= s_begin:
                _pre_gdn_store_fp8_head(
                    send_u8_ptr,
                    _pre_gdn_phys_row(emit_s, perm_ptr, stripe_size, HAS_PERM),
                    h_slot,
                    chan_off,
                    dx_m3,
                    CONV_R,
                    ROW_BYTES,
                )
            dx_m3 = dx_m2
            dx_m2 = dx_m1
            dx_m1 = dx_0
            xm3 = xm2
            xm2 = xm1
            xm1 = x0
            age += 1
        for rem in tl.static_range(3):
            emit_s = loop_end - 3 + rem
            if (emit_s >= s_begin) & (emit_s < s_end):
                val = dx_m3 if rem == 0 else (dx_m2 if rem == 1 else dx_m1)
                _pre_gdn_store_fp8_head(
                    send_u8_ptr,
                    _pre_gdn_phys_row(emit_s, perm_ptr, stripe_size, HAS_PERM),
                    h_slot,
                    chan_off,
                    val,
                    CONV_R,
                    ROW_BYTES,
                )

    base_dw = chan.to(tl.int64) * 4
    tl.atomic_add(dw_fp32_ptr + base_dw + 0, dw0, sem="relaxed")
    tl.atomic_add(dw_fp32_ptr + base_dw + 1, dw1, sem="relaxed")
    tl.atomic_add(dw_fp32_ptr + base_dw + 2, dw2, sem="relaxed")
    tl.atomic_add(dw_fp32_ptr + base_dw + 3, dw3, sem="relaxed")


@triton.jit
def _fused_pre_gdn_g_beta_bwd_fp8_kernel(
    recv_u8_ptr,
    A_log_ptr,
    dt_bias_ptr,
    dg_ptr,
    dbeta_ptr,
    send_u8_ptr,
    d_A_log_ptr,
    d_dt_bias_ptr,
    perm_ptr,
    seq_len,
    stripe_size,
    dg_ss,
    db_ss,
    N_VH: tl.constexpr,
    N_VH_PAD: tl.constexpr,
    BA_BYTE_OFF: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    HAS_PERM: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid_s = tl.program_id(0)
    s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    s_mask = s_offs < seq_len
    h_offs = tl.arange(0, N_VH_PAD)
    h_mask = h_offs < N_VH
    mask = s_mask[:, None] & h_mask[None, :]

    if HAS_PERM:
        s_id = tl.minimum(s_offs, seq_len - 1) // stripe_size
        off = s_offs - s_id * stripe_size
        phys_s = tl.load(perm_ptr + s_id, mask=s_mask, other=0).to(tl.int64) * stripe_size + off
    else:
        phys_s = s_offs.to(tl.int64)

    ba_in = (recv_u8_ptr + phys_s[:, None] * ROW_BYTES + BA_BYTE_OFF).to(tl.pointer_type(tl.bfloat16))
    beta_raw = tl.load(ba_in + h_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    alpha_raw = tl.load(ba_in + N_VH + h_offs[None, :], mask=mask, other=0.0).to(tl.float32)

    A_log = tl.load(A_log_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    dg = tl.load(dg_ptr + s_offs.to(tl.int64)[:, None] * dg_ss + h_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    db_out = tl.load(dbeta_ptr + s_offs.to(tl.int64)[:, None] * db_ss + h_offs[None, :], mask=mask, other=0.0).to(
        tl.float32
    )

    exp_A = tl.exp(A_log)[None, :]
    pre = alpha_raw + dt_bias[None, :]
    sp = tl.where(pre > 20.0, pre, tl.log(1.0 + tl.exp(tl.minimum(pre, 20.0))))
    g_val = -exp_A * sp
    d_alpha = dg * (-exp_A * tl.sigmoid(pre))
    b_sig = tl.sigmoid(beta_raw)
    d_beta = db_out * b_sig * (1.0 - b_sig)

    ba_out = (send_u8_ptr + phys_s[:, None] * ROW_BYTES + BA_BYTE_OFF).to(tl.pointer_type(tl.bfloat16))
    tl.store(ba_out + h_offs[None, :], d_beta.to(tl.bfloat16), mask=mask)
    tl.store(ba_out + N_VH + h_offs[None, :], d_alpha.to(tl.bfloat16), mask=mask)

    d_A_part = tl.sum(tl.where(mask, dg * g_val, 0.0), axis=0)
    d_dt_part = tl.sum(tl.where(mask, d_alpha, 0.0), axis=0)
    tl.atomic_add(d_A_log_ptr + h_offs, d_A_part, mask=h_mask, sem="relaxed")
    tl.atomic_add(d_dt_bias_ptr + h_offs, d_dt_part, mask=h_mask, sem="relaxed")


class _GDNCpToHpFusedPreGDN(torch.autograd.Function):
    """Fused Z-local FP8 CP->HP A2A + zero-materialization shift-register Pre-GDN (D=128, K_W=4)."""

    @staticmethod
    def forward(
        ctx,
        qkvzba: Tensor,
        conv1d_weight: Tensor,
        A_log: Tensor,
        dt_bias: Tensor,
        cu_seqlens: Optional[Tensor],
        qk_tot: int,
        v_tot: int,
        ba_tot: int,
        num_key_heads: int,
        num_value_heads: int,
        cp_size: int,
        cp_group,
        st_unperm: Optional[Tensor],
        st_sz: int,
    ):
        from megatron.core.fusions import fused_pre_gated_delta_rule as fpgdr

        qkvzba_c = qkvzba if qkvzba.is_contiguous() else qkvzba.contiguous()
        s_cp, b_in, h_in = qkvzba_c.shape
        if b_in != 1:
            raise ValueError(f"_GDNCpToHpFusedPreGDN requires batch_size=1, got {b_in}")
        s_full = s_cp * cp_size
        qk_r = qk_tot // cp_size
        v_r = v_tot // cp_size
        ba_r = ba_tot // cp_size
        conv_r = 2 * qk_r + v_r
        ba_tot_r = 2 * ba_r
        g_conv = conv_r // _GDN_FP8_BLOCK
        row_bytes = _gdn_cp2hp_fp8_row_bytes(conv_r, ba_tot_r)
        ba_byte_off = conv_r + 4 * g_conv
        device = qkvzba_c.device

        send_buf = torch.empty((s_full, row_bytes // 2), dtype=torch.bfloat16, device=device)
        z_local = torch.empty((s_cp, v_tot), dtype=torch.bfloat16, device=device)
        ba_r_pad = max(1, 1 << (ba_r - 1).bit_length())
        _gdn_cp2hp_pack_fp8_zlocal_kernel[(s_cp, cp_size)](
            qkvzba_c.view(s_cp, h_in),
            send_buf.view(torch.uint8),
            z_local,
            s_cp,
            h_in,
            QK_TOT=qk_tot,
            V_TOT=v_tot,
            BA_TOT=ba_tot,
            QK_R=qk_r,
            V_R=v_r,
            BA_R=ba_r,
            BA_R_PAD=ba_r_pad,
            G_QK=qk_r // _GDN_FP8_BLOCK,
            G_V=v_r // _GDN_FP8_BLOCK,
            ROW_BYTES=row_bytes,
            num_warps=4,
        )

        if cp_size > 1:
            recv_buf = torch.empty_like(send_buf)
            dist.all_to_all_single(recv_buf, send_buf, group=cp_group)
            del send_buf
        else:
            recv_buf = send_buf

        query = torch.empty((1, s_full, num_value_heads, _GDN_FP8_BLOCK), dtype=torch.bfloat16, device=device)
        key = torch.empty((1, s_full, num_value_heads, _GDN_FP8_BLOCK), dtype=torch.bfloat16, device=device)
        value = torch.empty((1, s_full, num_value_heads, _GDN_FP8_BLOCK), dtype=torch.bfloat16, device=device)
        g = torch.empty((1, s_full, num_value_heads), dtype=torch.float32, device=device)
        beta = torch.empty((1, s_full, num_value_heads), dtype=torch.float32, device=device)

        has_perm = st_unperm is not None
        is_packed = cu_seqlens is not None
        num_seqs = cu_seqlens.shape[0] - 1 if is_packed else 0
        cu_c = cu_seqlens.contiguous() if is_packed else None
        perm_arg = st_unperm if has_perm else recv_buf
        cu_arg = cu_c if is_packed else recv_buf
        weight_2d = conv1d_weight.view(conv1d_weight.shape[0], 4)
        repeat_factor = num_value_heads // num_key_heads
        recv_u8 = recv_buf.view(torch.uint8)

        if s_full > 0:
            block_s_fwd = 128
            _fused_pre_gdn_fwd_qk_fp8_kernel[(2 * num_key_heads, triton.cdiv(s_full, block_s_fwd))](
                recv_u8,
                weight_2d,
                query,
                key,
                perm_arg,
                cu_arg,
                s_full,
                num_seqs,
                int(st_sz) if has_perm else 1,
                weight_2d.stride(0),
                weight_2d.stride(1),
                query.stride(1),
                query.stride(2),
                key.stride(1),
                key.stride(2),
                fpgdr._L2NORM_EPS,
                N_KH=num_key_heads,
                REPEAT=repeat_factor,
                CONV_R=conv_r,
                ROW_BYTES=row_bytes,
                HAS_PERM=has_perm,
                IS_PACKED=is_packed,
                BLOCK_S=block_s_fwd,
                num_warps=1,
            )
            _fused_pre_gdn_fwd_v_fp8_kernel[(num_value_heads, triton.cdiv(s_full, block_s_fwd))](
                recv_u8,
                weight_2d,
                value,
                perm_arg,
                cu_arg,
                s_full,
                num_seqs,
                int(st_sz) if has_perm else 1,
                weight_2d.stride(0),
                weight_2d.stride(1),
                value.stride(1),
                value.stride(2),
                V_HEAD_OFF=2 * num_key_heads,
                CONV_R=conv_r,
                ROW_BYTES=row_bytes,
                HAS_PERM=has_perm,
                IS_PACKED=is_packed,
                BLOCK_S=block_s_fwd,
                num_warps=1,
            )
            n_vh_pad = max(1, 1 << (num_value_heads - 1).bit_length())
            _fused_pre_gdn_g_beta_fwd_fp8_kernel[(triton.cdiv(s_full, 256),)](
                recv_u8,
                A_log,
                dt_bias,
                g,
                beta,
                perm_arg,
                s_full,
                int(st_sz) if has_perm else 1,
                g.stride(1),
                beta.stride(1),
                N_VH=num_value_heads,
                N_VH_PAD=n_vh_pad,
                BA_BYTE_OFF=ba_byte_off,
                ROW_BYTES=row_bytes,
                HAS_PERM=has_perm,
                BLOCK_S=256,
                num_warps=4,
            )

        ctx.cp_size = cp_size
        ctx.cp_group = cp_group
        ctx.qk_tot = qk_tot
        ctx.v_tot = v_tot
        ctx.ba_tot = ba_tot
        ctx.num_key_heads = num_key_heads
        ctx.num_value_heads = num_value_heads
        ctx.s_cp = s_cp
        ctx.h_in = h_in
        ctx.st_sz = int(st_sz)
        ctx.has_perm = has_perm
        ctx.is_packed = is_packed
        saved = [recv_buf, conv1d_weight, A_log, dt_bias]
        if has_perm:
            saved.append(st_unperm)
        if is_packed:
            saved.append(cu_c)
        ctx.save_for_backward(*saved)
        return query, key, value, beta, g, z_local

    @staticmethod
    def backward(
        ctx,
        dq: Tensor,
        dk: Tensor,
        dv: Tensor,
        dbeta: Tensor,
        dg: Tensor,
        d_z_local: Optional[Tensor],
    ):
        from megatron.core.fusions import fused_pre_gated_delta_rule as fpgdr

        saved = list(ctx.saved_tensors)
        recv_buf, conv1d_weight, A_log, dt_bias = saved[0], saved[1], saved[2], saved[3]
        idx = 4
        st_unperm = saved[idx] if ctx.has_perm else None
        if ctx.has_perm:
            idx += 1
        cu_seqlens = saved[idx] if ctx.is_packed else None

        cp_size = ctx.cp_size
        cp_group = ctx.cp_group
        qk_tot = ctx.qk_tot
        v_tot = ctx.v_tot
        ba_tot = ctx.ba_tot
        num_key_heads = ctx.num_key_heads
        num_value_heads = ctx.num_value_heads
        s_cp = ctx.s_cp
        h_in = ctx.h_in
        s_full = s_cp * cp_size

        qk_r = qk_tot // cp_size
        v_r = v_tot // cp_size
        ba_r = ba_tot // cp_size
        conv_r = 2 * qk_r + v_r
        ba_tot_r = 2 * ba_r
        g_conv = conv_r // _GDN_FP8_BLOCK
        row_bytes = _gdn_cp2hp_fp8_row_bytes(conv_r, ba_tot_r)
        ba_byte_off = conv_r + 4 * g_conv
        device = recv_buf.device

        dq = dq if dq.stride(-1) == 1 else dq.contiguous()
        dk = dk if dk.stride(-1) == 1 else dk.contiguous()
        dv = dv if dv.stride(-1) == 1 else dv.contiguous()
        dg = dg if dg.stride(-1) == 1 else dg.contiguous()
        dbeta = dbeta if dbeta.stride(-1) == 1 else dbeta.contiguous()
        weight_2d = conv1d_weight.view(conv1d_weight.shape[0], 4)
        repeat_factor = num_value_heads // num_key_heads

        send_buf = torch.empty((s_full, row_bytes // 2), dtype=torch.bfloat16, device=device)
        dw_fp32 = torch.zeros((conv_r, 4), dtype=torch.float32, device=device)
        d_param_grads = torch.zeros((2, num_value_heads), dtype=torch.float32, device=device)
        d_A_log_fp32 = d_param_grads[0]
        d_dt_bias_fp32 = d_param_grads[1]

        has_perm = ctx.has_perm
        is_packed = ctx.is_packed
        num_seqs = cu_seqlens.shape[0] - 1 if is_packed else 0
        perm_arg = st_unperm if has_perm else recv_buf
        cu_arg = cu_seqlens if is_packed else recv_buf
        recv_u8 = recv_buf.view(torch.uint8)
        send_u8 = send_buf.view(torch.uint8)

        if s_full > 0:
            block_s_bwd = 256
            _fused_pre_gdn_bwd_qk_fp8_kernel[(2 * num_key_heads, triton.cdiv(s_full, block_s_bwd))](
                recv_u8,
                weight_2d,
                dq,
                dk,
                send_u8,
                dw_fp32,
                perm_arg,
                cu_arg,
                s_full,
                num_seqs,
                ctx.st_sz if has_perm else 1,
                weight_2d.stride(0),
                weight_2d.stride(1),
                dq.stride(1),
                dq.stride(2),
                dk.stride(1),
                dk.stride(2),
                fpgdr._L2NORM_EPS,
                N_KH=num_key_heads,
                REPEAT=repeat_factor,
                CONV_R=conv_r,
                ROW_BYTES=row_bytes,
                HAS_PERM=has_perm,
                IS_PACKED=is_packed,
                BLOCK_S=block_s_bwd,
                num_warps=1,
            )
            _fused_pre_gdn_bwd_v_fp8_kernel[(num_value_heads, triton.cdiv(s_full, block_s_bwd))](
                recv_u8,
                weight_2d,
                dv,
                send_u8,
                dw_fp32,
                perm_arg,
                cu_arg,
                s_full,
                num_seqs,
                ctx.st_sz if has_perm else 1,
                weight_2d.stride(0),
                weight_2d.stride(1),
                dv.stride(1),
                dv.stride(2),
                V_HEAD_OFF=2 * num_key_heads,
                CONV_R=conv_r,
                ROW_BYTES=row_bytes,
                HAS_PERM=has_perm,
                IS_PACKED=is_packed,
                BLOCK_S=block_s_bwd,
                num_warps=1,
            )
            n_vh_pad = max(1, 1 << (num_value_heads - 1).bit_length())
            _fused_pre_gdn_g_beta_bwd_fp8_kernel[(triton.cdiv(s_full, 256),)](
                recv_u8,
                A_log,
                dt_bias,
                dg,
                dbeta,
                send_u8,
                d_A_log_fp32,
                d_dt_bias_fp32,
                perm_arg,
                s_full,
                ctx.st_sz if has_perm else 1,
                dg.stride(1),
                dbeta.stride(1),
                N_VH=num_value_heads,
                N_VH_PAD=n_vh_pad,
                BA_BYTE_OFF=ba_byte_off,
                ROW_BYTES=row_bytes,
                HAS_PERM=has_perm,
                BLOCK_S=256,
                num_warps=4,
            )

        if cp_size > 1:
            recv_bwd = torch.empty_like(send_buf)
            dist.all_to_all_single(recv_bwd, send_buf, group=cp_group)
            del send_buf
        else:
            recv_bwd = send_buf

        d_qkvzba = torch.empty((s_cp, h_in), dtype=torch.bfloat16, device=device)
        has_dz = d_z_local is not None
        dz_c = (
            (d_z_local if d_z_local.is_contiguous() else d_z_local.contiguous()).view(s_cp, v_tot)
            if has_dz
            else d_qkvzba
        )
        ba_r_pad = max(1, 1 << (ba_r - 1).bit_length())
        _gdn_cp2hp_bwd_unpack_fp8_zlocal_kernel[(s_cp, cp_size)](
            recv_bwd.view(torch.uint8),
            dz_c,
            d_qkvzba,
            s_cp,
            h_in,
            QK_TOT=qk_tot,
            V_TOT=v_tot,
            BA_TOT=ba_tot,
            QK_R=qk_r,
            V_R=v_r,
            BA_R=ba_r,
            BA_R_PAD=ba_r_pad,
            G_QK=qk_r // _GDN_FP8_BLOCK,
            G_V=v_r // _GDN_FP8_BLOCK,
            ROW_BYTES=row_bytes,
            HAS_DZ=has_dz,
            num_warps=4,
        )
        del recv_bwd

        d_weight = dw_fp32.view(*conv1d_weight.shape).to(conv1d_weight.dtype)
        d_A_log = d_A_log_fp32.to(A_log.dtype)
        d_dt_bias = d_dt_bias_fp32.to(dt_bias.dtype)
        return (
            d_qkvzba.view(s_cp, 1, h_in),
            d_weight,
            d_A_log,
            d_dt_bias,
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


def _can_use_shift_pre_gdn(
    qkvba: Tensor,
    k_w: int,
    num_key_heads: int,
    num_value_heads: int,
    key_head_dim: int,
    value_head_dim: int,
) -> bool:
    return (
        os.environ.get("DISABLE_PRE_GDN_SHIFT_FUSED", "0") != "1"
        and not torch.are_deterministic_algorithms_enabled()
        and qkvba.is_cuda
        and qkvba.dtype in (torch.bfloat16, torch.float16)
        and k_w == 4
        and num_key_heads > 0
        and num_value_heads > 0
        and num_value_heads % num_key_heads == 0
        and key_head_dim == value_head_dim
        and key_head_dim > 0
        and key_head_dim <= 256
        and (key_head_dim & (key_head_dim - 1)) == 0
    )


class _FusedPreGatedDeltaRuleNoZFunction(torch.autograd.Function):
    """Streamed fused pre-GDR on Z-free qkvba [S, B, 2*qk + v + 2*H_v], skipping Z backward work."""

    @staticmethod
    def forward(
        ctx,
        qkvba: Tensor,
        conv1d_weight: Tensor,
        A_log: Tensor,
        dt_bias: Tensor,
        cu_seqlens: Optional[Tensor],
        seq_idx: Optional[Tensor],
        num_key_heads: int,
        num_value_heads: int,
        key_head_dim: int,
        value_head_dim: int,
    ):
        from megatron.core.fusions import fused_pre_gated_delta_rule as fpgdr

        if qkvba.stride(-1) != 1:
            qkvba = qkvba.contiguous()
        seq_len, batch, total_channels = qkvba.shape
        is_packed_thd = cu_seqlens is not None
        num_packed_seqs = cu_seqlens.shape[0] - 1 if is_packed_thd else 0
        qk_channels = num_key_heads * key_head_dim
        v_channels = num_value_heads * value_head_dim
        repeat_factor = num_value_heads // num_key_heads
        k_w = conv1d_weight.shape[-1]
        expected_channels = 2 * qk_channels + v_channels + 2 * num_value_heads
        assert total_channels == expected_channels, f"qkvba mismatch: {total_channels} != {expected_channels}"

        out_dtype = qkvba.dtype
        device = qkvba.device
        qk_out = torch.empty(2, batch, seq_len, num_value_heads, key_head_dim, dtype=out_dtype, device=device)
        query, key = qk_out[0], qk_out[1]
        value = torch.empty(batch, seq_len, num_value_heads, value_head_dim, dtype=out_dtype, device=device)
        g = torch.empty(batch, seq_len, num_value_heads, dtype=torch.float32, device=device)
        beta = torch.empty(batch, seq_len, num_value_heads, dtype=torch.float32, device=device)

        weight_2d = conv1d_weight.view(conv1d_weight.shape[0], k_w)
        silu_qk_save = torch.empty((batch, seq_len, 2 * qk_channels), dtype=out_dtype, device=device).permute(0, 2, 1)

        main_stream = torch.cuda.current_stream(device=device)
        qk_stream = fpgdr._get_side_stream(device, slot=fpgdr._QK_STREAM_SLOT)
        v_stream = fpgdr._get_side_stream(device, slot=fpgdr._V_STREAM_SLOT)
        g_beta_stream = fpgdr._get_side_stream(device, slot=fpgdr._G_BETA_STREAM_SLOT)
        for stream in (qk_stream, v_stream, g_beta_stream):
            stream.wait_stream(main_stream)
        for t in (qkvba, weight_2d, qk_out, silu_qk_save):
            t.record_stream(qk_stream)
        for t in (qkvba, weight_2d, value):
            t.record_stream(v_stream)
        if cu_seqlens is not None:
            cu_seqlens.record_stream(qk_stream)
            cu_seqlens.record_stream(v_stream)
        for t in (qkvba, A_log, dt_bias, g, beta):
            t.record_stream(g_beta_stream)

        def qk_grid(meta):
            return (batch * 2 * num_key_heads, triton.cdiv(seq_len, meta["BLOCK_S"]))

        with torch.cuda.stream(qk_stream):
            if is_packed_thd:
                fpgdr._conv_silu_project_thd_kernel[qk_grid](
                    qkvba,
                    weight_2d,
                    qkvba,
                    qk_out,
                    silu_qk_save,
                    cu_seqlens,
                    seq_len,
                    num_packed_seqs,
                    num_key_heads,
                    0,
                    qk_channels,
                    0,
                    qk_channels,
                    qkvba.stride(0),
                    qkvba.stride(1),
                    qkvba.stride(2),
                    weight_2d.stride(0),
                    weight_2d.stride(1),
                    0,
                    qk_out.stride(0),
                    qk_out.stride(1),
                    qk_out.stride(2),
                    qk_out.stride(3),
                    silu_qk_save.stride(0),
                    silu_qk_save.stride(1),
                    silu_qk_save.stride(2),
                    fpgdr._L2NORM_EPS,
                    HEAD_DIM=key_head_dim,
                    K_W=k_w,
                    REPEAT=repeat_factor,
                    NUM_GROUPS=2,
                    HAS_BIAS=False,
                    SAVE_SILU=True,
                    APPLY_L2=True,
                )
            else:
                fpgdr._conv_silu_project_kernel[qk_grid](
                    qkvba,
                    weight_2d,
                    qkvba,
                    qk_out,
                    silu_qk_save,
                    seq_len,
                    num_key_heads,
                    0,
                    qk_channels,
                    0,
                    qk_channels,
                    qkvba.stride(0),
                    qkvba.stride(1),
                    qkvba.stride(2),
                    weight_2d.stride(0),
                    weight_2d.stride(1),
                    0,
                    qk_out.stride(0),
                    qk_out.stride(1),
                    qk_out.stride(2),
                    qk_out.stride(3),
                    silu_qk_save.stride(0),
                    silu_qk_save.stride(1),
                    silu_qk_save.stride(2),
                    fpgdr._L2NORM_EPS,
                    HEAD_DIM=key_head_dim,
                    K_W=k_w,
                    REPEAT=repeat_factor,
                    NUM_GROUPS=2,
                    HAS_BIAS=False,
                    SAVE_SILU=True,
                    APPLY_L2=True,
                )

        v_channel_offset = 2 * qk_channels

        def v_grid(meta):
            return (batch * num_value_heads, triton.cdiv(seq_len, meta["BLOCK_S"]))

        with torch.cuda.stream(v_stream):
            if is_packed_thd:
                fpgdr._conv_silu_project_thd_kernel[v_grid](
                    qkvba,
                    weight_2d,
                    qkvba,
                    value,
                    qkvba,
                    cu_seqlens,
                    seq_len,
                    num_packed_seqs,
                    num_value_heads,
                    v_channel_offset,
                    0,
                    0,
                    0,
                    qkvba.stride(0),
                    qkvba.stride(1),
                    qkvba.stride(2),
                    weight_2d.stride(0),
                    weight_2d.stride(1),
                    0,
                    0,
                    value.stride(0),
                    value.stride(1),
                    value.stride(2),
                    0,
                    0,
                    0,
                    fpgdr._L2NORM_EPS,
                    HEAD_DIM=value_head_dim,
                    K_W=k_w,
                    REPEAT=1,
                    NUM_GROUPS=1,
                    HAS_BIAS=False,
                    SAVE_SILU=False,
                    APPLY_L2=False,
                )
            else:
                fpgdr._conv_silu_project_kernel[v_grid](
                    qkvba,
                    weight_2d,
                    qkvba,
                    value,
                    qkvba,
                    seq_len,
                    num_value_heads,
                    v_channel_offset,
                    0,
                    0,
                    0,
                    qkvba.stride(0),
                    qkvba.stride(1),
                    qkvba.stride(2),
                    weight_2d.stride(0),
                    weight_2d.stride(1),
                    0,
                    0,
                    value.stride(0),
                    value.stride(1),
                    value.stride(2),
                    0,
                    0,
                    0,
                    fpgdr._L2NORM_EPS,
                    HEAD_DIM=value_head_dim,
                    K_W=k_w,
                    REPEAT=1,
                    NUM_GROUPS=1,
                    HAS_BIAS=False,
                    SAVE_SILU=False,
                    APPLY_L2=False,
                )

        beta_channel_offset = 2 * qk_channels + v_channels
        alpha_channel_offset = beta_channel_offset + num_value_heads

        def g_beta_grid(meta):
            return (
                batch,
                triton.cdiv(seq_len, meta["BLOCK_S"]),
                triton.cdiv(num_value_heads, meta["BLOCK_H"]),
            )

        with torch.cuda.stream(g_beta_stream):
            fpgdr._compute_g_and_beta_kernel[g_beta_grid](
                qkvba,
                A_log,
                dt_bias,
                g,
                beta,
                seq_len,
                num_value_heads,
                beta_channel_offset,
                alpha_channel_offset,
                qkvba.stride(0),
                qkvba.stride(1),
                qkvba.stride(2),
                g.stride(0),
                g.stride(1),
                g.stride(2),
                beta.stride(0),
                beta.stride(1),
                beta.stride(2),
            )

        fpgdr._wait_for_streams(main_stream, qk_stream, v_stream, g_beta_stream)

        ctx.num_key_heads = num_key_heads
        ctx.num_value_heads = num_value_heads
        ctx.key_head_dim = key_head_dim
        ctx.value_head_dim = value_head_dim
        ctx.has_seq_idx = seq_idx is not None
        if ctx.has_seq_idx:
            ctx.save_for_backward(qkvba, conv1d_weight, A_log, dt_bias, silu_qk_save, seq_idx)
        else:
            ctx.save_for_backward(qkvba, conv1d_weight, A_log, dt_bias, silu_qk_save)
        return query, key, value, beta, g

    @staticmethod
    def backward(ctx, dq: Tensor, dk: Tensor, dv: Tensor, dbeta: Tensor, dg: Tensor):
        from megatron.core.fusions import fused_pre_gated_delta_rule as fpgdr

        if ctx.has_seq_idx:
            qkvba, conv1d_weight, A_log, dt_bias, silu_qk_save, seq_idx = ctx.saved_tensors
        else:
            qkvba, conv1d_weight, A_log, dt_bias, silu_qk_save = ctx.saved_tensors
            seq_idx = None

        num_key_heads = ctx.num_key_heads
        num_value_heads = ctx.num_value_heads
        key_head_dim = ctx.key_head_dim
        value_head_dim = ctx.value_head_dim
        seq_len, batch, _ = qkvba.shape
        qk_channels = num_key_heads * key_head_dim
        v_channels = num_value_heads * value_head_dim
        conv_dim = 2 * qk_channels + v_channels
        k_w = conv1d_weight.shape[-1]
        device = qkvba.device

        qkvba = qkvba if qkvba.is_contiguous() else qkvba.contiguous()
        dq = dq if dq.stride(-1) == 1 else dq.contiguous()
        dk = dk if dk.stride(-1) == 1 else dk.contiguous()
        dv = dv if dv.stride(-1) == 1 else dv.contiguous()
        qkvba_conv = qkvba[:, :, :conv_dim].permute(1, 2, 0)
        weight_2d = conv1d_weight.view(conv1d_weight.shape[0], k_w)
        d_silu_conv = torch.empty((batch, seq_len, conv_dim), dtype=qkvba.dtype, device=device).permute(0, 2, 1)

        default_stream = torch.cuda.current_stream(device)
        qk_stream = fpgdr._get_side_stream(device, slot=fpgdr._QK_STREAM_SLOT)
        v_stream = fpgdr._get_side_stream(device, slot=fpgdr._V_STREAM_SLOT)
        g_beta_stream = fpgdr._get_side_stream(device, slot=fpgdr._G_BETA_STREAM_SLOT)

        for t in (dq, dk, silu_qk_save, d_silu_conv):
            t.record_stream(qk_stream)
        fpgdr._triton_qk_l2norm_repeat_backward(
            dq,
            dk,
            silu_qk_save,
            d_silu_conv,
            num_key_heads=num_key_heads,
            num_value_heads=num_value_heads,
            key_head_dim=key_head_dim,
            stream=qk_stream,
        )
        for t in (dv, d_silu_conv):
            t.record_stream(v_stream)
        fpgdr._triton_v_layout_to_conv(
            dv,
            d_silu_conv,
            v_channel_offset=2 * qk_channels,
            num_value_heads=num_value_heads,
            value_head_dim=value_head_dim,
            stream=v_stream,
        )

        # Allocate contiguous d_qkvba and d_param_grads on default_stream before launching
        # g_beta_stream so cross-stream lifetimes and stride(-1)==1 are strictly valid.
        d_qkvba = torch.empty(qkvba.shape, dtype=qkvba.dtype, device=device)
        d_param_grads = torch.zeros((2, num_value_heads), dtype=torch.float32, device=device)
        d_A_log_fp32 = d_param_grads[0]
        d_dt_bias_fp32 = d_param_grads[1]
        for t in (qkvba, A_log, dt_bias, dg, dbeta, d_qkvba, d_param_grads):
            t.record_stream(g_beta_stream)

        beta_channel_offset = 2 * qk_channels + v_channels
        alpha_channel_offset = beta_channel_offset + num_value_heads

        def g_beta_grid(meta):
            return (
                batch,
                triton.cdiv(seq_len, meta["BLOCK_S"]),
                triton.cdiv(num_value_heads, meta["BLOCK_H"]),
            )

        with fpgdr._launch_context(device, g_beta_stream):
            fpgdr._g_beta_backward_kernel[g_beta_grid](
                qkvba,
                A_log,
                dt_bias,
                dg,
                dbeta,
                d_qkvba,
                d_A_log_fp32,
                d_dt_bias_fp32,
                seq_len,
                num_value_heads,
                beta_channel_offset,
                alpha_channel_offset,
                qkvba.stride(0),
                qkvba.stride(1),
                qkvba.stride(2),
                dg.stride(0),
                dg.stride(1),
                dg.stride(2),
                dbeta.stride(0),
                dbeta.stride(1),
                dbeta.stride(2),
            )

        fpgdr._wait_for_streams(default_stream, qk_stream, v_stream)

        assert d_qkvba.stride(2) == 1
        d_x_conv_view = d_qkvba.as_strided(
            (batch, conv_dim, seq_len), (d_qkvba.stride(1), d_qkvba.stride(2), d_qkvba.stride(0))
        )
        assert fpgdr.causal_conv1d_bwd_function is not None
        _, d_weight_fp32, _, _ = fpgdr.causal_conv1d_bwd_function(
            qkvba_conv, weight_2d, None, d_silu_conv, seq_idx, None, None, d_x_conv_view, False, True
        )

        d_weight = d_weight_fp32.view(*conv1d_weight.shape).to(conv1d_weight.dtype)
        default_stream.wait_stream(g_beta_stream)
        d_A_log = d_A_log_fp32.to(A_log.dtype)
        d_dt_bias = d_dt_bias_fp32.to(dt_bias.dtype)
        return d_qkvba, d_weight, d_A_log, d_dt_bias, None, None, None, None, None, None


def _can_use_gdn_zlocal_fp8(self, hidden_states: Tensor, cp_size: int) -> bool:
    if not _gdn_zlocal_a2a_enabled or _gdn_fp8_a2a_disabled_by_env():
        return False
    if cp_size <= 1 or getattr(self, "sp_size", 1) != 1 or not _gdn_fp8_a2a_supported(hidden_states.device):
        return False
    if _gdn_zlocal_cp_partition_mode not in ("striped_zigzag", "contiguous"):
        return False
    if (
        not self.gdn_pre_gated_delta_rule_fusion
        or self.config.deterministic_mode
        or self.recompute_norm_out
        or self.conv_bias
        or not self.use_qk_l2norm
    ):
        return False
    if hidden_states.dtype != torch.bfloat16 or hidden_states.dim() != 3 or hidden_states.shape[1] != 1:
        return False
    out_norm = getattr(self, "out_norm", None)
    if out_norm is None or not hasattr(out_norm, "weight") or out_norm.weight.shape != (self.value_head_dim,):
        return False
    qk_tot = self.qk_dim_local_tp
    v_tot = self.v_dim_local_tp
    ba_tot = self.num_value_heads // self.tp_size
    if qk_tot % (cp_size * _GDN_FP8_BLOCK) != 0 or v_tot % (cp_size * _GDN_FP8_BLOCK) != 0 or ba_tot % cp_size != 0:
        return False
    qk_r = qk_tot // cp_size
    v_r = v_tot // cp_size
    ba_r = ba_tot // cp_size
    conv_r = 2 * qk_r + v_r
    g_conv = conv_r // _GDN_FP8_BLOCK
    if (
        qk_r <= 0
        or v_r <= 0
        or (qk_r & (qk_r - 1)) != 0
        or (v_r & (v_r - 1)) != 0
        or (conv_r & (conv_r - 1)) != 0
        or g_conv <= 0
        or (g_conv & (g_conv - 1)) != 0
    ):
        return False
    if (conv_r + 2 * ba_r) % 8 != 0:
        return False
    return True


def apply_qwen4_gdn_zlocal_fp8_a2a(enabled: bool = False, *, cp_partition_mode: str = "zigzag") -> bool:
    """Opt-in patch for Qwen4ExpGatedDeltaNet: Z-local deferred norm + 1x128 FP8 striped CP A2A.

    Idempotent and updatable. Disabled by default so non-opted-in models are never modified.
    """
    global _gdn_zlocal_a2a_patched, _gdn_zlocal_a2a_enabled, _gdn_zlocal_cp_partition_mode
    if _gdn_fp8_a2a_disabled_by_env():
        _gdn_zlocal_a2a_enabled = False
        return False
    _gdn_zlocal_a2a_enabled = bool(enabled)
    _gdn_zlocal_cp_partition_mode = str(cp_partition_mode or "zigzag")
    if not _gdn_zlocal_a2a_enabled:
        return False
    if _gdn_zlocal_a2a_patched:
        return True

    from megatron.bridge.models.qwen.qwen4_exp.modeling.model import Qwen4ExpGatedDeltaNet
    from megatron.core.fusions import fused_pre_gated_delta_rule as fpgdr
    from megatron.core.packed_seq_params import resolve_cp_group
    from megatron.core.ssm.gated_delta_net import gdn as gdn_mod
    from megatron.core.utils import get_pg_size, nvtx_range_pop, nvtx_range_push

    orig_fwd = Qwen4ExpGatedDeltaNet.forward_pre_attn_and_core_attn

    def _fast_forward_pre_attn_and_core_attn(
        self,
        hidden_states: Tensor,
        *args,
        inference_context=None,
        packed_seq_params=None,
        **kwargs,
    ) -> Tensor:
        cp_group = resolve_cp_group(self.pg_collection.cp, packed_seq_params)
        cp_size = get_pg_size(cp_group)
        if (
            inference_context is not None
            or kwargs.get("inference_params") is not None
            or kwargs.get("packed_sequence_cp_metadata") is not None
            or not _can_use_gdn_zlocal_fp8(self, hidden_states, cp_size)
        ):
            return orig_fwd(
                self,
                hidden_states,
                *args,
                inference_context=inference_context,
                packed_seq_params=packed_seq_params,
                **kwargs,
            )

        s_cp, batch, _ = hidden_states.shape
        seq_len = s_cp * cp_size

        if packed_seq_params is not None and packed_seq_params.qkv_format == "thd":
            cu_seqlens_q = _resolve_and_validate_thd_cu_seqlens(self, packed_seq_params, seq_len, cp_size)
            seq_idx = packed_seq_params.seq_idx
        else:
            if cp_size > 1 and _gdn_zlocal_cp_partition_mode in ("striped_zigzag", "contiguous"):
                raise NotImplementedError(
                    f"cp_partition_mode={_gdn_zlocal_cp_partition_mode!r} only supports packed THD "
                    "(qkv_format='thd'); unpacked SBHD is unsupported in GDN Z-local FP8 A2A."
                )
            cu_seqlens_q = None
            seq_idx = None

        if not _GDN_FP8_LOGGED[0]:
            _GDN_FP8_LOGGED[0] = True
            logger.info(
                "[qwen4-gdn-zlocal-fp8] ACTIVE: mode=%s cp=%d s_cp=%d qk=%d v=%d ba=%d (Z local + 1x128 FP8 A2A)",
                _gdn_zlocal_cp_partition_mode,
                cp_size,
                s_cp,
                self.qk_dim_local_tp,
                self.v_dim_local_tp,
                self.num_value_heads // self.tp_size,
            )

        nvtx_range_push(suffix="in_proj")
        qkvzba, _ = self.in_proj(hidden_states)
        nvtx_range_pop(suffix="in_proj")

        if _gdn_zlocal_cp_partition_mode == "striped_zigzag":
            st_unperm, st_reperm, st_sz = get_striped_zigzag_perm(seq_len, cp_size, qkvzba.device)
        else:
            st_unperm, st_reperm, st_sz = None, None, 1

        qk_tot = self.qk_dim_local_tp
        v_tot = self.v_dim_local_tp
        ba_tot = self.num_value_heads // self.tp_size
        qkv_split = [qk_tot, qk_tot, v_tot]
        conv1d_weight = gdn_mod.get_parameter_local_cp_headwise(
            self.conv1d.weight, dim=0, cp_group=cp_group, split_sections=qkv_split
        )
        A_log = gdn_mod.get_parameter_local_cp_headwise(self.A_log, dim=0, cp_group=cp_group)
        dt_bias = gdn_mod.get_parameter_local_cp_headwise(self.dt_bias, dim=0, cp_group=cp_group)
        num_key_heads = qk_tot // self.key_head_dim // cp_size
        num_value_heads = v_tot // self.value_head_dim // cp_size

        use_fp8_fused_pre_gdn = (
            self.key_head_dim == _GDN_FP8_BLOCK
            and self.value_head_dim == _GDN_FP8_BLOCK
            and qkvzba.dtype == torch.bfloat16
            and _can_use_shift_pre_gdn(
                qkvzba,
                conv1d_weight.shape[-1],
                num_key_heads,
                num_value_heads,
                self.key_head_dim,
                self.value_head_dim,
            )
        )
        if use_fp8_fused_pre_gdn:
            nvtx_range_push(suffix="fused_streamed_pre_gated_delta_rule")
            if cu_seqlens_q is not None:
                cu_seqlens_q = cu_seqlens_q.contiguous()
            query, key, value, beta, g, z_local = _GDNCpToHpFusedPreGDN.apply(
                qkvzba,
                conv1d_weight,
                A_log,
                dt_bias,
                cu_seqlens_q,
                qk_tot,
                v_tot,
                ba_tot,
                num_key_heads,
                num_value_heads,
                cp_size,
                cp_group,
                st_unperm,
                st_sz,
            )
            nvtx_range_pop(suffix="fused_streamed_pre_gated_delta_rule")
        else:
            qkvba_hp, z_local = _GDNCpToHpZLocalFP8.apply(
                qkvzba, qk_tot, v_tot, ba_tot, cp_size, cp_group, st_unperm, st_reperm, st_sz
            )

            nvtx_range_push(suffix="fused_streamed_pre_gated_delta_rule")
            if cu_seqlens_q is not None:
                cu_seqlens_q = cu_seqlens_q.contiguous()
                seq_idx = fpgdr._resolve_packed_seq_idx(cu_seqlens_q, seq_idx, qkvba_hp.shape[0])
            query, key, value, beta, g = _FusedPreGatedDeltaRuleNoZFunction.apply(
                qkvba_hp,
                conv1d_weight,
                A_log,
                dt_bias,
                cu_seqlens_q,
                seq_idx,
                num_key_heads,
                num_value_heads,
                self.key_head_dim,
                self.value_head_dim,
            )
            nvtx_range_pop(suffix="fused_streamed_pre_gated_delta_rule")

        nvtx_range_push(suffix="gated_delta_rule")
        core_attn_out, _ = self.gated_delta_rule(
            q=query,
            k=key,
            v=value,
            g=g,
            beta=beta,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=False,
            cu_seqlens=cu_seqlens_q,
        )
        nvtx_range_pop(suffix="gated_delta_rule")

        core_attn_cp = _GDNHpToCpFP8.apply(core_attn_out, cp_size, cp_group, st_unperm, st_reperm, st_sz)

        nvtx_range_push(suffix="gated_norm")
        z_local_4d = z_local.view(batch, s_cp, v_tot // self.value_head_dim, self.value_head_dim)
        norm_out = self._apply_gated_norm(core_attn_cp, z_local_4d)
        nvtx_range_pop(suffix="gated_norm")

        return norm_out.view(s_cp, batch, v_tot)

    Qwen4ExpGatedDeltaNet.forward_pre_attn_and_core_attn = _fast_forward_pre_attn_and_core_attn
    _gdn_zlocal_a2a_patched = True
    return True
