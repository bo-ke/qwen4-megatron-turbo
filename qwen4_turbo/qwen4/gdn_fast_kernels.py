"""Hopper-optimized Triton kernels for Qwen4 GDN (`fla.ops.gated_delta_rule.chunk`).

Addresses four structural bottlenecks in upstream FLA 0.4.2 under Qwen4-35B-A3B's
TP=1 x CP=8 x EP=8 (H_v=4, K=V=128, BT=64, 256k packed varlen) configuration:

1. `chunk_gated_delta_rule_fwd_h`:
   - Unifies K=128 into a single `[128, BV]` WGMMA state tile (eliminating split-64
     double loads/dots/stores) with hardware `exp2(g * LOG2E)`.
   - Adaptively selects `BV=16` for long/skewed documents (`max_doc_len > 32768` or
     `N <= 4`) to launch 4x more CTAs on 132-SM Hopper GPUs (`BV=32` for short uniform docs).
   - Schedules documents in Longest-Processing-Time-First (LPT) order so long straggler
     documents launch in Wave 0 instead of stalling behind waves of short documents.

2. `chunk_gated_delta_rule_bwd_dhu`:
   - Fixes upstream FLA's FP32-dot precision promotion bug (`b_q = b_q * b_g_exp;
     tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype))` forced slow TF32/FP32 matmul instead
     of BF16 WGMMA) by folding `exp2(g) * scale` into the smaller `[BT, BV]` `b_do` tile
     in BF16 and accumulating `tl.dot(b_w, (-b_dv).to(bf16), b_dh)` in-place.
   - Applies the same unified K=128 WGMMA tile, `exp2`, adaptive `BV=16/32`, and LPT
     document scheduling.

3. `chunk_bwd_dqkwg`:
   - Eliminates upstream FLA's Hopper `BK=128, BV=128` register spilling (switching to
     `BK=64, BV=64, num_warps=4, num_stages=3`), removes the mid-kernel `tl.debug_barrier()`,
     and replaces `exp()` (including on 64x64 matrices) with hardware `exp2()`.

4. `prepare_wy_repr_bwd`:
   - Removes the mid-kernel `tl.debug_barrier()`, replaces `exp()` with `exp2()`, and uses
     Hopper-tuned `(BK=64, BV=64, num_warps=4, num_stages=3)`.

All unsupported shapes/modes transparently fall back to upstream FLA.
"""

from __future__ import annotations

import logging
import weakref
from typing import NamedTuple, Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from qwen4_turbo.cuda_utils import is_hopper_or_newer

import triton
import triton.language as tl


logger = logging.getLogger(__name__)

_fast_gdn_patched = False
_fast_gdn_enabled = True
_fast_gdn_logged = False
_gdn_recomp_reuse_patched = False
_gdn_recomp_reuse_enabled = True
_VARLEN_META_CACHE: list[tuple[weakref.ref, int, tuple, tuple]] = []
_PAR_SEG_PLAN_CACHE: list[tuple[weakref.ref, int, tuple, Optional["_ParSegPlan"]]] = []
_MAX_META_CACHE = 8

# 2-level parallel segmented scan parameters for long packed documents (>48k tokens).
_PAR_SCAN_MAX_SEG_CHUNKS = 128
_PAR_SCAN_MIN_DOC_CHUNKS = 768


class _ParSegPlan(NamedTuple):
    seg_doc: Tensor
    seg_c0: Tensor
    seg_c1: Tensor
    seg_is_first: Tensor
    seg_is_last: Tensor
    p1b_segs: Tensor
    p1c_segs: Tensor
    mid_segs: Tensor
    nonfirst_segs: Tensor
    nonlast_segs: Tensor
    doc_seg_start: Tensor
    doc_seg_cnt: Tensor
    n_segs: int
    n_docs: int
    n_p1b: int
    n_p1c: int
    n_mid: int
    n_nf: int
    n_nl: int


def _get_par_seg_plan(
    cu_seqlens: Tensor,
    cu_seqlens_cpu: Optional[Tensor],
    chunk_size: int = 64,
    max_seg_chunks: Optional[int] = None,
    min_doc_chunks: Optional[int] = None,
) -> Optional[_ParSegPlan]:
    """Return weakref+version-cached 2-level parallel segment plan for long documents, or None."""
    max_seg = _PAR_SCAN_MAX_SEG_CHUNKS if max_seg_chunks is None else int(max_seg_chunks)
    min_doc = _PAR_SCAN_MIN_DOC_CHUNKS if min_doc_chunks is None else int(min_doc_chunks)
    key = (cu_seqlens.device, int(chunk_size), max_seg, min_doc)
    ver = cu_seqlens._version
    alive = []
    hit_found = False
    hit_val: Optional[_ParSegPlan] = None
    for ref, cached_ver, cached_key, cached_val in _PAR_SEG_PLAN_CACHE:
        obj = ref()
        if obj is not None:
            alive.append((ref, cached_ver, cached_key, cached_val))
            if obj is cu_seqlens and cached_ver == ver and cached_key == key:
                hit_found = True
                hit_val = cached_val
    _PAR_SEG_PLAN_CACHE[:] = alive[-_MAX_META_CACHE:]
    if hit_found:
        return hit_val

    if cu_seqlens_cpu is not None:
        doc_lens = (cu_seqlens_cpu[1:] - cu_seqlens_cpu[:-1]).tolist()
    else:
        doc_lens = (cu_seqlens[1:] - cu_seqlens[:-1]).cpu().tolist()

    n_docs = len(doc_lens)
    max_nt = 0
    doc_nts: list[int] = []
    for dl in doc_lens:
        nt = (int(dl) + chunk_size - 1) // chunk_size if dl > 0 else 0
        doc_nts.append(nt)
        if nt > max_nt:
            max_nt = nt

    if max_nt <= min_doc or max_nt <= max_seg:
        plan: Optional[_ParSegPlan] = None
    else:
        seg_doc: list[int] = []
        seg_c0: list[int] = []
        seg_c1: list[int] = []
        seg_first: list[int] = []
        seg_last: list[int] = []
        p1b_segs: list[int] = []
        p1c_segs: list[int] = []
        mid_segs: list[int] = []
        nonfirst_segs: list[int] = []
        nonlast_segs: list[int] = []
        doc_seg_start: list[int] = []
        doc_seg_cnt: list[int] = []

        for d, nt in enumerate(doc_nts):
            doc_seg_start.append(len(seg_doc))
            if nt <= 0:
                doc_seg_cnt.append(0)
            elif nt <= max_seg:
                sid = len(seg_doc)
                seg_doc.append(d)
                seg_c0.append(0)
                seg_c1.append(nt)
                seg_first.append(1)
                seg_last.append(1)
                p1b_segs.append(sid)
                p1c_segs.append(sid)
                doc_seg_cnt.append(1)
            else:
                n_seg = (nt + max_seg - 1) // max_seg
                for s in range(n_seg):
                    sid = len(seg_doc)
                    c0 = (nt * s) // n_seg
                    c1 = (nt * (s + 1)) // n_seg
                    seg_doc.append(d)
                    seg_c0.append(c0)
                    seg_c1.append(c1)
                    seg_first.append(1 if s == 0 else 0)
                    seg_last.append(1 if s == n_seg - 1 else 0)
                    if s < n_seg - 1:
                        p1b_segs.append(sid)
                        nonlast_segs.append(sid)
                    if s > 0:
                        p1c_segs.append(sid)
                        nonfirst_segs.append(sid)
                    if 0 < s < n_seg - 1:
                        mid_segs.append(sid)
                doc_seg_cnt.append(n_seg)

        seg_lens = [c1 - c0 for c0, c1 in zip(seg_c0, seg_c1)]
        p1b_segs.sort(key=lambda s: -seg_lens[s])
        p1c_segs.sort(key=lambda s: -seg_lens[s])
        mid_segs.sort(key=lambda s: -seg_lens[s])
        nonfirst_segs.sort(key=lambda s: -seg_lens[s])
        nonlast_segs.sort(key=lambda s: -seg_lens[s])

        dev = cu_seqlens.device

        def _i32(lst):
            return torch.tensor(lst, dtype=torch.int32, device=dev)

        plan = _ParSegPlan(
            seg_doc=_i32(seg_doc),
            seg_c0=_i32(seg_c0),
            seg_c1=_i32(seg_c1),
            seg_is_first=_i32(seg_first),
            seg_is_last=_i32(seg_last),
            p1b_segs=_i32(p1b_segs),
            p1c_segs=_i32(p1c_segs),
            mid_segs=_i32(mid_segs),
            nonfirst_segs=_i32(nonfirst_segs),
            nonlast_segs=_i32(nonlast_segs),
            doc_seg_start=_i32(doc_seg_start),
            doc_seg_cnt=_i32(doc_seg_cnt),
            n_segs=len(seg_doc),
            n_docs=n_docs,
            n_p1b=len(p1b_segs),
            n_p1c=len(p1c_segs),
            n_mid=len(mid_segs),
            n_nf=len(nonfirst_segs),
            n_nl=len(nonlast_segs),
        )

    _PAR_SEG_PLAN_CACHE.append((weakref.ref(cu_seqlens), ver, key, plan))
    if len(_PAR_SEG_PLAN_CACHE) > _MAX_META_CACHE:
        _PAR_SEG_PLAN_CACHE.pop(0)
    return plan


def _get_varlen_meta(
    cu_seqlens: Tensor,
    cu_seqlens_cpu: Optional[Tensor],
    chunk_size: int = 64,
) -> tuple[Tensor, Tensor, bool]:
    """Return weakref+version-cached `(chunk_offsets, doc_order_lpt_i32, use_bv16)` for `cu_seqlens`."""
    key = (cu_seqlens.device, int(chunk_size))
    ver = cu_seqlens._version
    alive = []
    hit = None
    for ref, cached_ver, cached_key, cached_val in _VARLEN_META_CACHE:
        obj = ref()
        if obj is not None:
            alive.append((ref, cached_ver, cached_key, cached_val))
            if obj is cu_seqlens and cached_ver == ver and cached_key == key:
                hit = cached_val
    _VARLEN_META_CACHE[:] = alive[-_MAX_META_CACHE:]
    if hit is not None:
        return hit

    doc_lens = cu_seqlens[1:] - cu_seqlens[:-1]
    n_chunks = (doc_lens + (chunk_size - 1)) // chunk_size
    chunk_offsets = F.pad(n_chunks, (1, 0), value=0).cumsum(-1)
    doc_order = torch.argsort(doc_lens, descending=True).to(torch.int32).contiguous()

    n_docs = int(cu_seqlens.numel()) - 1
    if cu_seqlens_cpu is not None:
        max_len = int((cu_seqlens_cpu[1:] - cu_seqlens_cpu[:-1]).max().item()) if n_docs > 0 else 0
        use_bv16 = (max_len > 32768) or (n_docs <= 4)
    elif n_docs <= 6:
        # Zero-sync fast path: <=6 docs in a 256k packed sequence guarantees avg_doc_len >= 43k.
        use_bv16 = True
    else:
        max_len = int(doc_lens.max().item()) if n_docs > 0 else 0
        use_bv16 = max_len > 32768

    val = (chunk_offsets, doc_order, use_bv16)
    _VARLEN_META_CACHE.append((weakref.ref(cu_seqlens), ver, key, val))
    if len(_VARLEN_META_CACHE) > _MAX_META_CACHE:
        _VARLEN_META_CACHE.pop(0)
    return val


@triton.jit(do_not_specialize=["T"])
def _gdn_fast_fwd_h_k128_kernel(
    k,
    v,
    w,
    v_new,
    g,
    h,
    cu_seqlens,
    chunk_offsets,
    doc_order,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    USE_EXP2_INPUT: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n_raw, i_h = i_nh // H, i_nh % H
    i_n = tl.load(doc_order + i_n_raw).to(tl.int32)
    bos = tl.load(cu_seqlens + i_n).to(tl.int32)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
    T_doc = eos - bos
    NT = tl.cdiv(T_doc, BT)
    boh = tl.load(chunk_offsets + i_n).to(tl.int32)

    b_h = tl.zeros([K, BV], dtype=tl.float32)

    h += (boh * H + i_h).to(tl.int64) * (K * V)
    v += (bos * H + i_h).to(tl.int64) * V
    k += (bos * H + i_h).to(tl.int64) * K
    w += (bos * H + i_h).to(tl.int64) * K
    if SAVE_NEW_VALUE:
        v_new += (bos * H + i_h).to(tl.int64) * V
    g_base = g + (bos * H + i_h).to(tl.int64)

    LOG2E: tl.constexpr = 1.4426950408889634
    o_bt = tl.arange(0, BT)

    for i_t in range(NT):
        i_t64 = i_t.to(tl.int64)
        b_h_bf = b_h.to(k.dtype.element_ty)
        p_h = tl.make_block_ptr(h + i_t64 * (H * K * V), (K, V), (V, 1), (0, i_v * BV), (K, BV), (1, 0))
        tl.store(p_h, b_h_bf, boundary_check=(0, 1))

        p_w = tl.make_block_ptr(w, (T_doc, K), (H * K, 1), (i_t * BT, 0), (BT, K), (1, 0))
        b_w = tl.load(p_w, boundary_check=(0, 1), padding_option="zero")
        b_v = tl.dot(b_w, b_h_bf)

        p_v = tl.make_block_ptr(v, (T_doc, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        b_v = tl.load(p_v, boundary_check=(0, 1), padding_option="zero") - b_v
        if SAVE_NEW_VALUE:
            p_vn = tl.make_block_ptr(v_new, (T_doc, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
            tl.store(p_vn, b_v.to(p_vn.dtype.element_ty), boundary_check=(0, 1))

        last_idx = min((i_t + 1) * BT, T_doc) - 1
        m_t = (i_t * BT + o_bt) < T_doc
        b_g_last = tl.load(g_base + last_idx.to(tl.int64) * H).to(tl.float32)
        p_g = tl.make_block_ptr(g_base, (T_doc,), (H,), (i_t * BT,), (BT,), (0,))
        b_g = tl.load(p_g, boundary_check=(0,), padding_option="zero").to(tl.float32)
        if not USE_EXP2_INPUT:
            b_g_last = b_g_last * LOG2E
            b_g = b_g * LOG2E

        b_v_bf16 = (b_v * tl.where(m_t, tl.math.exp2(b_g_last - b_g), 0.0)[:, None]).to(k.dtype.element_ty)
        b_h *= tl.math.exp2(b_g_last)

        p_k = tl.make_block_ptr(k, (K, T_doc), (1, H * K), (0, i_t * BT), (K, BT), (0, 1))
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
        b_h = tl.dot(b_k, b_v_bf16, b_h)


@triton.jit(do_not_specialize=["T"])
def _gdn_fast_bwd_dhu_k128_kernel(
    q,
    k,
    w,
    g,
    do,
    dh,
    dv,
    dv2,
    cu_seqlens,
    chunk_offsets,
    doc_order,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_EXP2_INPUT: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n_raw, i_h = i_nh // H, i_nh % H
    i_n = tl.load(doc_order + i_n_raw).to(tl.int32)
    bos = tl.load(cu_seqlens + i_n).to(tl.int32)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
    T_doc = eos - bos
    NT = tl.cdiv(T_doc, BT)
    boh = tl.load(chunk_offsets + i_n).to(tl.int32)

    b_dh = tl.zeros([K, BV], dtype=tl.float32)

    dh += (boh * H + i_h).to(tl.int64) * (K * V)
    dv += (bos * H + i_h).to(tl.int64) * V
    dv2 += (bos * H + i_h).to(tl.int64) * V
    q += (bos * H + i_h).to(tl.int64) * K
    k += (bos * H + i_h).to(tl.int64) * K
    w += (bos * H + i_h).to(tl.int64) * K
    do += (bos * H + i_h).to(tl.int64) * V
    g_base = g + (bos * H + i_h).to(tl.int64)

    LOG2E: tl.constexpr = 1.4426950408889634
    o_bt = tl.arange(0, BT)

    for i_t in range(NT - 1, -1, -1):
        i_t64 = i_t.to(tl.int64)
        b_dh_bf = b_dh.to(k.dtype.element_ty)
        p_dh = tl.make_block_ptr(dh + i_t64 * (H * K * V), (K, V), (V, 1), (0, i_v * BV), (K, BV), (1, 0))
        tl.store(p_dh, b_dh_bf, boundary_check=(0, 1))

        last_idx = min((i_t + 1) * BT, T_doc) - 1
        bg_last = tl.load(g_base + last_idx.to(tl.int64) * H).to(tl.float32)
        p_g = tl.make_block_ptr(g_base, (T_doc,), (H,), (i_t * BT,), (BT,), (0,))
        b_g = tl.load(p_g, boundary_check=(0,), padding_option="zero").to(tl.float32)
        if not USE_EXP2_INPUT:
            bg_last = bg_last * LOG2E
            b_g = b_g * LOG2E

        p_dv = tl.make_block_ptr(dv, (T_doc, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_dv2 = tl.make_block_ptr(dv2, (T_doc, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_do = tl.make_block_ptr(do, (T_doc, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        b_do = tl.load(p_do, boundary_check=(0, 1), padding_option="zero")

        p_k = tl.make_block_ptr(k, (T_doc, K), (H * K, 1), (i_t * BT, 0), (BT, K), (1, 0))
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
        b_dv = tl.dot(b_k, b_dh_bf)

        m_t = (i_t * BT + o_bt) < T_doc
        b_dv *= tl.where(m_t, tl.math.exp2(bg_last - b_g), 0.0)[:, None]
        b_dv += tl.load(p_dv, boundary_check=(0, 1), padding_option="zero")
        tl.store(p_dv2, b_dv.to(p_dv2.dtype.element_ty), boundary_check=(0, 1))

        # Fold exp2(g) * scale into [BT, BV] b_do in BF16 (fixes upstream FLA FP32-dot bug).
        b_do_scaled = (b_do * tl.where(m_t, tl.math.exp2(b_g) * scale, 0.0)[:, None]).to(q.dtype.element_ty)
        b_neg_dv = tl.where(m_t[:, None], -b_dv, 0.0).to(w.dtype.element_ty)

        b_dh *= tl.math.exp2(bg_last)
        p_q = tl.make_block_ptr(q, (K, T_doc), (1, H * K), (0, i_t * BT), (K, BT), (0, 1))
        p_w = tl.make_block_ptr(w, (K, T_doc), (1, H * K), (0, i_t * BT), (K, BT), (0, 1))
        b_q = tl.load(p_q, boundary_check=(0, 1), padding_option="zero")
        b_w = tl.load(p_w, boundary_check=(0, 1), padding_option="zero")
        b_dh = tl.dot(b_q, b_do_scaled, b_dh)
        b_dh = tl.dot(b_w, b_neg_dv, b_dh)


@triton.jit(do_not_specialize=["T"])
def _gdn_fast_bwd_dqkwg_kernel(
    q,
    k,
    v,
    g,
    h,
    do,
    dh,
    dq,
    dk,
    dw,
    dv,
    dg,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_EXP2_INPUT: tl.constexpr = True,
):
    i_k, i_t, i_h = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_tg = i_t
    i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
    i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
    bos = tl.load(cu_seqlens + i_n).to(tl.int32)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
    T_doc = eos - bos

    v += (bos * H + i_h).to(tl.int64) * V
    do += (bos * H + i_h).to(tl.int64) * V
    h += (i_tg * H + i_h).to(tl.int64) * (K * V)
    dh += (i_tg * H + i_h).to(tl.int64) * (K * V)
    q += (bos * H + i_h).to(tl.int64) * K
    k += (bos * H + i_h).to(tl.int64) * K
    dq += (bos * H + i_h).to(tl.int64) * K
    dk += (bos * H + i_h).to(tl.int64) * K
    dw += (bos * H + i_h).to(tl.int64) * K
    dv += (bos * H + i_h).to(tl.int64) * V
    g += (bos * H + i_h).to(tl.int64)
    dg += (i_k.to(tl.int64) * T * H) + (bos * H + i_h).to(tl.int64)

    b_dq = tl.zeros([BT, BK], dtype=tl.float32)
    b_dk = tl.zeros([BT, BK], dtype=tl.float32)
    b_ds = tl.zeros([BT, BT], dtype=tl.float32)
    b_dw = tl.zeros([BT, BK], dtype=tl.float32)
    b_dg_last = 0.0

    for i_v in range(tl.cdiv(V, BV)):
        p_v = tl.make_block_ptr(v, (T_doc, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_do = tl.make_block_ptr(do, (T_doc, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_dv = tl.make_block_ptr(dv, (T_doc, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_h = tl.make_block_ptr(h, (V, K), (1, V), (i_v * BV, i_k * BK), (BV, BK), (0, 1))
        p_dh = tl.make_block_ptr(dh, (V, K), (1, V), (i_v * BV, i_k * BK), (BV, BK), (0, 1))
        b_v = tl.load(p_v, boundary_check=(0, 1), padding_option="zero")
        b_do = tl.load(p_do, boundary_check=(0, 1), padding_option="zero")
        b_h = tl.load(p_h, boundary_check=(0, 1), padding_option="zero")
        b_dh = tl.load(p_dh, boundary_check=(0, 1), padding_option="zero")
        b_dv = tl.load(p_dv, boundary_check=(0, 1), padding_option="zero")

        b_dg_last += tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32))
        b_ds = tl.dot(b_do, tl.trans(b_v), b_ds)
        b_dq = tl.dot(b_do, b_h.to(b_do.dtype), b_dq)
        b_dk = tl.dot(b_v, b_dh.to(b_v.dtype), b_dk)
        b_dw = tl.dot(b_dv.to(b_v.dtype), b_h.to(b_v.dtype), b_dw)

    p_dw = tl.make_block_ptr(dw, (T_doc, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
    tl.store(p_dw, (-b_dw).to(p_dw.dtype.element_ty), boundary_check=(0, 1))

    p_q = tl.make_block_ptr(q, (T_doc, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
    p_k = tl.make_block_ptr(k, (T_doc, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
    b_q = tl.load(p_q, boundary_check=(0, 1), padding_option="zero")
    b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")

    LOG2E: tl.constexpr = 1.4426950408889634
    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T_doc
    m_A = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t[None, :])

    p_g = tl.make_block_ptr(g, (T_doc,), (H,), (i_t * BT,), (BT,), (0,))
    b_g = tl.load(p_g, boundary_check=(0,), padding_option="zero").to(tl.float32)
    last_t = min(i_t * BT + BT, T_doc) - 1
    b_g_last = tl.load(g + last_t.to(tl.int64) * H).to(tl.float32)
    if not USE_EXP2_INPUT:
        b_g = b_g * LOG2E
        b_g_last = b_g_last * LOG2E
    b_dg_last *= tl.math.exp2(b_g_last)

    b_dq = b_dq * tl.math.exp2(b_g)[:, None] * scale
    b_dg = tl.sum(b_dq * b_q.to(tl.float32), axis=1)

    b_dk = b_dk * tl.where(m_t, tl.math.exp2(b_g_last - b_g), 0.0)[:, None]
    b_dk_k = tl.sum(b_k.to(tl.float32) * b_dk, axis=1)
    b_dg -= b_dk_k
    b_dg_last += tl.sum(b_dk_k)

    b_ds = tl.where(m_A, b_ds * tl.math.exp2(b_g[:, None] - b_g[None, :]), 0.0) * scale
    b_ds2 = b_ds * tl.dot(b_q, tl.trans(b_k))
    b_dg += tl.sum(b_ds2, axis=1) - tl.sum(b_ds2, axis=0)

    b_ds_bf = b_ds.to(b_k.dtype)
    b_dq = tl.dot(b_ds_bf, b_k, b_dq)
    b_dk = tl.dot(tl.trans(b_ds_bf), b_q, b_dk)

    b_dg = tl.where(o_t < last_t, b_dg, b_dg + b_dg_last)
    p_dq = tl.make_block_ptr(dq, (T_doc, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
    p_dk = tl.make_block_ptr(dk, (T_doc, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
    p_dg = tl.make_block_ptr(dg, (T_doc,), (H,), (i_t * BT,), (BT,), (0,))
    tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), boundary_check=(0, 1))
    tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), boundary_check=(0, 1))
    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), boundary_check=(0,))


@triton.jit(do_not_specialize=["T"])
def _gdn_fast_prepare_wy_repr_bwd_kernel(
    k,
    v,
    beta,
    g,
    A,
    dw,
    du,
    dk,
    dv,
    db,
    dg,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_EXP2_INPUT: tl.constexpr = True,
):
    i_t, i_h = tl.program_id(0), tl.program_id(1)
    i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
    i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
    bos = tl.load(cu_seqlens + i_n).to(tl.int32)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
    T_doc = eos - bos

    off_h = (bos * H + i_h).to(tl.int64)
    p_b = tl.make_block_ptr(beta + off_h, (T_doc,), (H,), (i_t * BT,), (BT,), (0,))
    p_db = tl.make_block_ptr(db + off_h, (T_doc,), (H,), (i_t * BT,), (BT,), (0,))
    p_A = tl.make_block_ptr(A + off_h * BT, (BT, T_doc), (1, H * BT), (0, i_t * BT), (BT, BT), (0, 1))
    p_g = tl.make_block_ptr(g + off_h, (T_doc,), (H,), (i_t * BT,), (BT,), (0,))

    LOG2E: tl.constexpr = 1.4426950408889634
    b_b = tl.load(p_b, boundary_check=(0,), padding_option="zero").to(tl.float32)
    b_db = tl.zeros([BT], dtype=tl.float32)
    b_A = tl.load(p_A, boundary_check=(0, 1), padding_option="zero")
    b_dA = tl.zeros([BT, BT], dtype=tl.float32)
    b_g = tl.load(p_g, boundary_check=(0,), padding_option="zero").to(tl.float32)
    if not USE_EXP2_INPUT:
        b_g = b_g * LOG2E
    b_g_exp = tl.math.exp2(b_g)
    b_bg = b_b * b_g_exp
    b_dg = tl.zeros([BT], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        p_k = tl.make_block_ptr(k + off_h * K, (T_doc, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        p_dk = tl.make_block_ptr(dk + off_h * K, (T_doc, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        p_dw = tl.make_block_ptr(dw + off_h * K, (T_doc, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
        b_kbg = (b_k * b_bg[:, None]).to(b_k.dtype)
        b_dw = tl.load(p_dw, boundary_check=(0, 1), padding_option="zero")
        b_dA = tl.dot(b_dw, tl.trans(b_kbg), b_dA)
        b_dkbg = tl.dot(b_A, b_dw)
        b_dk = b_dkbg * b_bg[:, None]
        b_dkbg_k = tl.sum(b_dkbg * b_k.to(tl.float32), axis=1)
        b_db += b_dkbg_k * b_g_exp
        b_dg += b_dkbg_k * b_bg
        tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), boundary_check=(0, 1))

    for i_v in range(tl.cdiv(V, BV)):
        p_v = tl.make_block_ptr(v + off_h * V, (T_doc, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_dv = tl.make_block_ptr(dv + off_h * V, (T_doc, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_du = tl.make_block_ptr(du + off_h * V, (T_doc, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        b_v = tl.load(p_v, boundary_check=(0, 1), padding_option="zero")
        b_vb = (b_v * b_b[:, None]).to(b_v.dtype)
        b_du = tl.load(p_du, boundary_check=(0, 1), padding_option="zero")
        b_dA = tl.dot(b_du, tl.trans(b_vb), b_dA)
        b_dvb = tl.dot(b_A, b_du)
        b_dv = b_dvb * b_b[:, None]
        b_db += tl.sum(b_dvb * b_v.to(tl.float32), axis=1)
        tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), boundary_check=(0, 1))

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T_doc
    m_A = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    b_dA = tl.where(m_A, b_dA, 0.0)
    b_dA = tl.dot(b_dA.to(b_A.dtype), b_A)
    b_dA = tl.dot(b_A, b_dA.to(b_A.dtype))
    b_dA = tl.where(m_A, -b_dA * tl.math.exp2(b_g[:, None] - b_g[None, :]), 0.0)
    b_dA_bf = b_dA.to(k.dtype.element_ty)

    b_A_kkt = tl.zeros([BT, BT], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        p_k = tl.make_block_ptr(k + off_h * K, (T_doc, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        p_dk = tl.make_block_ptr(dk + off_h * K, (T_doc, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
        b_kb = (b_k * b_b[:, None]).to(b_dA_bf.dtype)
        b_A_kkt = tl.dot(b_k, tl.trans(b_k), b_A_kkt)
        b_dkb = tl.dot(b_dA_bf, b_k)
        b_db += tl.sum(b_dkb * b_k.to(tl.float32), axis=1)
        b_dk = (
            b_dkb * b_b[:, None]
            + tl.dot(tl.trans(b_dA_bf), b_kb)
            + tl.load(p_dk, boundary_check=(0, 1), padding_option="zero")
        )
        tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), boundary_check=(0, 1))

    tl.store(p_db, b_db.to(p_db.dtype.element_ty), boundary_check=(0,))
    b_AdA = b_dA_bf.to(tl.float32) * (b_A_kkt * b_b[:, None])
    b_dg += tl.sum(b_AdA, axis=1) - tl.sum(b_AdA, axis=0)
    p_dg = tl.make_block_ptr(dg + off_h, (T_doc,), (H,), (i_t * BT,), (BT,), (0,))
    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), boundary_check=(0,))


@triton.jit(do_not_specialize=["T"])
def _gdn_par_fwd_p1b_kernel(
    k,
    v,
    w,
    v_new,
    g,
    h,
    seg_B,
    p1b_seg_ids,
    seg_doc,
    seg_c0,
    seg_c1,
    seg_is_first,
    cu_seqlens,
    chunk_offsets,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    USE_EXP2_INPUT: tl.constexpr,
):
    """Pass 1B of 2-level segmented GDN fwd_h (first/unsplit write h & v_new directly; last skipped)."""
    i_v, i_sh = tl.program_id(0), tl.program_id(1)
    i_idx = i_sh // H
    i_h = i_sh % H
    i_seg = tl.load(p1b_seg_ids + i_idx)
    is_first = tl.load(seg_is_first + i_seg)
    i_n = tl.load(seg_doc + i_seg)
    c0 = tl.load(seg_c0 + i_seg)
    c1 = tl.load(seg_c1 + i_seg)
    bos = tl.load(cu_seqlens + i_n).to(tl.int32)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
    T_doc = eos - bos
    boh = tl.load(chunk_offsets + i_n).to(tl.int32)

    b_h = tl.zeros([K, BV], dtype=tl.float32)
    h += (boh * H + i_h).to(tl.int64) * (K * V)
    v += (bos * H + i_h).to(tl.int64) * V
    k += (bos * H + i_h).to(tl.int64) * K
    w += (bos * H + i_h).to(tl.int64) * K
    if SAVE_NEW_VALUE:
        v_new += (bos * H + i_h).to(tl.int64) * V
    g_base = g + (bos * H + i_h).to(tl.int64)
    LOG2E: tl.constexpr = 1.4426950408889634
    o_bt = tl.arange(0, BT)

    for i_t in range(c0, c1):
        i_t64 = i_t.to(tl.int64)
        b_h_bf = b_h.to(k.dtype.element_ty)
        if is_first != 0:
            p_h = tl.make_block_ptr(h + i_t64 * (H * K * V), (K, V), (V, 1), (0, i_v * BV), (K, BV), (1, 0))
            tl.store(p_h, b_h_bf, boundary_check=(0, 1))

        p_w = tl.make_block_ptr(w, (T_doc, K), (H * K, 1), (i_t * BT, 0), (BT, K), (1, 0))
        b_w = tl.load(p_w, boundary_check=(0, 1), padding_option="zero")
        b_v = tl.dot(b_w, b_h_bf)

        p_v = tl.make_block_ptr(v, (T_doc, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        b_v = tl.load(p_v, boundary_check=(0, 1), padding_option="zero") - b_v
        if SAVE_NEW_VALUE and is_first != 0:
            p_vn = tl.make_block_ptr(v_new, (T_doc, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
            tl.store(p_vn, b_v.to(p_vn.dtype.element_ty), boundary_check=(0, 1))

        last_idx = min((i_t + 1) * BT, T_doc) - 1
        m_t = (i_t * BT + o_bt) < T_doc
        b_g_last = tl.load(g_base + last_idx.to(tl.int64) * H).to(tl.float32)
        p_g = tl.make_block_ptr(g_base, (T_doc,), (H,), (i_t * BT,), (BT,), (0,))
        b_g = tl.load(p_g, boundary_check=(0,), padding_option="zero").to(tl.float32)
        if not USE_EXP2_INPUT:
            b_g_last = b_g_last * LOG2E
            b_g = b_g * LOG2E

        b_v_bf16 = (b_v * tl.where(m_t, tl.math.exp2(b_g_last - b_g), 0.0)[:, None]).to(k.dtype.element_ty)
        b_h *= tl.math.exp2(b_g_last)

        p_k = tl.make_block_ptr(k, (K, T_doc), (1, H * K), (0, i_t * BT), (K, BT), (0, 1))
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
        b_h = tl.dot(b_k, b_v_bf16, b_h)

    p_B = tl.make_block_ptr(
        seg_B + (i_seg.to(tl.int64) * H + i_h) * (K * V),
        (K, V),
        (V, 1),
        (0, i_v * BV),
        (K, BV),
        (1, 0),
    )
    tl.store(p_B, b_h, boundary_check=(0, 1))


@triton.jit(do_not_specialize=["T"])
def _gdn_par_fwd_p1a_kernel(
    k,
    w,
    g,
    seg_A,
    mid_seg_ids,
    seg_doc,
    seg_c0,
    seg_c1,
    cu_seqlens,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_EXP2_INPUT: tl.constexpr,
):
    """Pass 1A: compute FP32 [K, K] affine transition operator A_s for middle segments (0 < s < n_seg-1)."""
    i_k, i_mh = tl.program_id(0), tl.program_id(1)
    i_m = i_mh // H
    i_h = i_mh % H
    i_seg = tl.load(mid_seg_ids + i_m)
    i_n = tl.load(seg_doc + i_seg)
    c0 = tl.load(seg_c0 + i_seg)
    c1 = tl.load(seg_c1 + i_seg)
    bos = tl.load(cu_seqlens + i_n).to(tl.int32)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
    T_doc = eos - bos

    k += (bos * H + i_h).to(tl.int64) * K
    w += (bos * H + i_h).to(tl.int64) * K
    g_base = g + (bos * H + i_h).to(tl.int64)
    LOG2E: tl.constexpr = 1.4426950408889634
    o_bt = tl.arange(0, BT)

    offs_r = tl.arange(0, K)[:, None]
    offs_c = (i_k * BV + tl.arange(0, BV))[None, :]
    b_a = tl.where(offs_r == offs_c, 1.0, 0.0).to(tl.float32)

    for i_t in range(c0, c1):
        b_a_bf = b_a.to(k.dtype.element_ty)
        p_w = tl.make_block_ptr(w, (T_doc, K), (H * K, 1), (i_t * BT, 0), (BT, K), (1, 0))
        b_w = tl.load(p_w, boundary_check=(0, 1), padding_option="zero")
        b_wa = tl.dot(b_w, b_a_bf)

        last_idx = min((i_t + 1) * BT, T_doc) - 1
        m_t = (i_t * BT + o_bt) < T_doc
        b_g_last = tl.load(g_base + last_idx.to(tl.int64) * H).to(tl.float32)
        p_g = tl.make_block_ptr(g_base, (T_doc,), (H,), (i_t * BT,), (BT,), (0,))
        b_g = tl.load(p_g, boundary_check=(0,), padding_option="zero").to(tl.float32)
        if not USE_EXP2_INPUT:
            b_g_last = b_g_last * LOG2E
            b_g = b_g * LOG2E

        b_neg_wa_bf = (-b_wa * tl.where(m_t, tl.math.exp2(b_g_last - b_g), 0.0)[:, None]).to(k.dtype.element_ty)
        b_a *= tl.math.exp2(b_g_last)

        p_k = tl.make_block_ptr(k, (K, T_doc), (1, H * K), (0, i_t * BT), (K, BT), (0, 1))
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
        b_a = tl.dot(b_k, b_neg_wa_bf, b_a)

    p_A = tl.make_block_ptr(
        seg_A + (i_seg.to(tl.int64) * H + i_h) * (K * K),
        (K, K),
        (K, 1),
        (0, i_k * BV),
        (K, BV),
        (1, 0),
    )
    tl.store(p_A, b_a, boundary_check=(0, 1))


@triton.jit
def _gdn_seg_scan_ieee_kernel(
    seg_A,
    seg_BC,
    seg_out,
    doc_seg_start,
    doc_seg_cnt,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    REVERSE: tl.constexpr,
):
    """Pure IEEE-754 FP32 K-tiled inter-segment scan (forward: A_s @ H + B_s; reverse: A_s^T @ dH + C_s)."""
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n = i_nh // H
    i_h = i_nh % H
    s0 = tl.load(doc_seg_start + i_n)
    cnt = tl.load(doc_seg_cnt + i_n)
    if cnt <= 1:
        return

    offs_m = tl.arange(0, K)
    offs_n = i_v * BN + tl.arange(0, BN)

    if not REVERSE:
        p_init = tl.make_block_ptr(
            seg_BC + (s0.to(tl.int64) * H + i_h) * (K * V),
            (K, V),
            (V, 1),
            (0, i_v * BN),
            (K, BN),
            (1, 0),
        )
        cur = tl.load(p_init, boundary_check=(0, 1))
        p_dst0 = tl.make_block_ptr(
            seg_out + ((s0 + 1).to(tl.int64) * H + i_h) * (K * V),
            (K, V),
            (V, 1),
            (0, i_v * BN),
            (K, BN),
            (1, 0),
        )
        tl.store(p_dst0, cur, boundary_check=(0, 1))

        for step in range(1, cnt - 1):
            s = s0 + step
            base_A = seg_A + (s.to(tl.int64) * H + i_h) * (K * K)
            base_H = seg_out + (s.to(tl.int64) * H + i_h) * (K * V)
            p_Bs = tl.make_block_ptr(
                seg_BC + (s.to(tl.int64) * H + i_h) * (K * V),
                (K, V),
                (V, 1),
                (0, i_v * BN),
                (K, BN),
                (1, 0),
            )
            acc = tl.load(p_Bs, boundary_check=(0, 1))
            for k0 in range(0, K, BK):
                offs_k = k0 + tl.arange(0, BK)
                a_tile = tl.load(base_A + offs_m[:, None] * K + offs_k[None, :])
                h_tile = tl.load(base_H + offs_k[:, None] * V + offs_n[None, :])
                acc = tl.dot(a_tile, h_tile, acc=acc, input_precision="ieee")
            p_dst = tl.make_block_ptr(
                seg_out + ((s + 1).to(tl.int64) * H + i_h) * (K * V),
                (K, V),
                (V, 1),
                (0, i_v * BN),
                (K, BN),
                (1, 0),
            )
            tl.store(p_dst, acc, boundary_check=(0, 1))
    else:
        s_last = s0 + cnt - 1
        p_init = tl.make_block_ptr(
            seg_BC + (s_last.to(tl.int64) * H + i_h) * (K * V),
            (K, V),
            (V, 1),
            (0, i_v * BN),
            (K, BN),
            (1, 0),
        )
        cur = tl.load(p_init, boundary_check=(0, 1))
        p_dst0 = tl.make_block_ptr(
            seg_out + ((s_last - 1).to(tl.int64) * H + i_h) * (K * V),
            (K, V),
            (V, 1),
            (0, i_v * BN),
            (K, BN),
            (1, 0),
        )
        tl.store(p_dst0, cur, boundary_check=(0, 1))

        for step in range(cnt - 2, 0, -1):
            s = s0 + step
            base_A = seg_A + (s.to(tl.int64) * H + i_h) * (K * K)
            base_dH = seg_out + (s.to(tl.int64) * H + i_h) * (K * V)
            p_Cs = tl.make_block_ptr(
                seg_BC + (s.to(tl.int64) * H + i_h) * (K * V),
                (K, V),
                (V, 1),
                (0, i_v * BN),
                (K, BN),
                (1, 0),
            )
            acc = tl.load(p_Cs, boundary_check=(0, 1))
            for k0 in range(0, K, BK):
                offs_k = k0 + tl.arange(0, BK)
                # Read A_s transposed without mutating seg_A: A_s^T[m, k] = A_s[k, m].
                at_tile = tl.load(base_A + offs_k[None, :] * K + offs_m[:, None])
                dh_tile = tl.load(base_dH + offs_k[:, None] * V + offs_n[None, :])
                acc = tl.dot(at_tile, dh_tile, acc=acc, input_precision="ieee")
            p_dst = tl.make_block_ptr(
                seg_out + ((s - 1).to(tl.int64) * H + i_h) * (K * V),
                (K, V),
                (V, 1),
                (0, i_v * BN),
                (K, BN),
                (1, 0),
            )
            tl.store(p_dst, acc, boundary_check=(0, 1))


@triton.jit(do_not_specialize=["T"])
def _gdn_par_fwd_p2_kernel(
    k,
    v,
    w,
    v_new,
    g,
    h,
    seg_H0,
    nonfirst_seg_ids,
    seg_doc,
    seg_c0,
    seg_c1,
    cu_seqlens,
    chunk_offsets,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    USE_EXP2_INPUT: tl.constexpr,
):
    """Pass 2 of 2-level segmented GDN fwd_h: run non-first segments in parallel from exact seg_H0."""
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_nf = i_nh // H
    i_h = i_nh % H
    i_seg = tl.load(nonfirst_seg_ids + i_nf)
    i_n = tl.load(seg_doc + i_seg)
    c0 = tl.load(seg_c0 + i_seg)
    c1 = tl.load(seg_c1 + i_seg)
    bos = tl.load(cu_seqlens + i_n).to(tl.int32)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
    T_doc = eos - bos
    boh = tl.load(chunk_offsets + i_n).to(tl.int32)

    p_h0 = tl.make_block_ptr(
        seg_H0 + (i_seg.to(tl.int64) * H + i_h) * (K * V),
        (K, V),
        (V, 1),
        (0, i_v * BV),
        (K, BV),
        (1, 0),
    )
    b_h = tl.load(p_h0, boundary_check=(0, 1))

    h += (boh * H + i_h).to(tl.int64) * (K * V)
    v += (bos * H + i_h).to(tl.int64) * V
    k += (bos * H + i_h).to(tl.int64) * K
    w += (bos * H + i_h).to(tl.int64) * K
    if SAVE_NEW_VALUE:
        v_new += (bos * H + i_h).to(tl.int64) * V
    g_base = g + (bos * H + i_h).to(tl.int64)
    LOG2E: tl.constexpr = 1.4426950408889634
    o_bt = tl.arange(0, BT)

    for i_t in range(c0, c1):
        i_t64 = i_t.to(tl.int64)
        b_h_bf = b_h.to(k.dtype.element_ty)
        p_h = tl.make_block_ptr(h + i_t64 * (H * K * V), (K, V), (V, 1), (0, i_v * BV), (K, BV), (1, 0))
        tl.store(p_h, b_h_bf, boundary_check=(0, 1))

        p_w = tl.make_block_ptr(w, (T_doc, K), (H * K, 1), (i_t * BT, 0), (BT, K), (1, 0))
        b_w = tl.load(p_w, boundary_check=(0, 1), padding_option="zero")
        b_v = tl.dot(b_w, b_h_bf)

        p_v = tl.make_block_ptr(v, (T_doc, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        b_v = tl.load(p_v, boundary_check=(0, 1), padding_option="zero") - b_v
        if SAVE_NEW_VALUE:
            p_vn = tl.make_block_ptr(v_new, (T_doc, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
            tl.store(p_vn, b_v.to(p_vn.dtype.element_ty), boundary_check=(0, 1))

        last_idx = min((i_t + 1) * BT, T_doc) - 1
        m_t = (i_t * BT + o_bt) < T_doc
        b_g_last = tl.load(g_base + last_idx.to(tl.int64) * H).to(tl.float32)
        p_g = tl.make_block_ptr(g_base, (T_doc,), (H,), (i_t * BT,), (BT,), (0,))
        b_g = tl.load(p_g, boundary_check=(0,), padding_option="zero").to(tl.float32)
        if not USE_EXP2_INPUT:
            b_g_last = b_g_last * LOG2E
            b_g = b_g * LOG2E

        b_v_bf16 = (b_v * tl.where(m_t, tl.math.exp2(b_g_last - b_g), 0.0)[:, None]).to(k.dtype.element_ty)
        b_h *= tl.math.exp2(b_g_last)

        p_k = tl.make_block_ptr(k, (K, T_doc), (1, H * K), (0, i_t * BT), (K, BT), (0, 1))
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
        b_h = tl.dot(b_k, b_v_bf16, b_h)


@triton.jit(do_not_specialize=["T"])
def _gdn_par_bwd_p1c_kernel(
    q,
    k,
    w,
    g,
    do,
    dh,
    dv,
    dv2,
    seg_C,
    p1c_seg_ids,
    seg_doc,
    seg_c0,
    seg_c1,
    seg_is_last,
    cu_seqlens,
    chunk_offsets,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_EXP2_INPUT: tl.constexpr,
):
    """Pass 1C of 2-level segmented GDN bwd_dhu (last/unsplit write dh & dv2 directly; first skipped)."""
    i_v, i_sh = tl.program_id(0), tl.program_id(1)
    i_idx = i_sh // H
    i_h = i_sh % H
    i_seg = tl.load(p1c_seg_ids + i_idx)
    is_last = tl.load(seg_is_last + i_seg)
    i_n = tl.load(seg_doc + i_seg)
    c0 = tl.load(seg_c0 + i_seg)
    c1 = tl.load(seg_c1 + i_seg)
    bos = tl.load(cu_seqlens + i_n).to(tl.int32)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
    T_doc = eos - bos
    boh = tl.load(chunk_offsets + i_n).to(tl.int32)

    b_dh = tl.zeros([K, BV], dtype=tl.float32)
    dh += (boh * H + i_h).to(tl.int64) * (K * V)
    dv += (bos * H + i_h).to(tl.int64) * V
    dv2 += (bos * H + i_h).to(tl.int64) * V
    q += (bos * H + i_h).to(tl.int64) * K
    k += (bos * H + i_h).to(tl.int64) * K
    w += (bos * H + i_h).to(tl.int64) * K
    do += (bos * H + i_h).to(tl.int64) * V
    g_base = g + (bos * H + i_h).to(tl.int64)
    LOG2E: tl.constexpr = 1.4426950408889634
    o_bt = tl.arange(0, BT)

    for i_t in range(c1 - 1, c0 - 1, -1):
        i_t64 = i_t.to(tl.int64)
        b_dh_bf = b_dh.to(k.dtype.element_ty)
        if is_last != 0:
            p_dh = tl.make_block_ptr(dh + i_t64 * (H * K * V), (K, V), (V, 1), (0, i_v * BV), (K, BV), (1, 0))
            tl.store(p_dh, b_dh_bf, boundary_check=(0, 1))

        last_idx = min((i_t + 1) * BT, T_doc) - 1
        bg_last = tl.load(g_base + last_idx.to(tl.int64) * H).to(tl.float32)
        p_g = tl.make_block_ptr(g_base, (T_doc,), (H,), (i_t * BT,), (BT,), (0,))
        b_g = tl.load(p_g, boundary_check=(0,), padding_option="zero").to(tl.float32)
        if not USE_EXP2_INPUT:
            bg_last = bg_last * LOG2E
            b_g = b_g * LOG2E

        p_dv = tl.make_block_ptr(dv, (T_doc, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_do = tl.make_block_ptr(do, (T_doc, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        b_do = tl.load(p_do, boundary_check=(0, 1), padding_option="zero")

        p_k = tl.make_block_ptr(k, (T_doc, K), (H * K, 1), (i_t * BT, 0), (BT, K), (1, 0))
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
        b_dv = tl.dot(b_k, b_dh_bf)

        m_t = (i_t * BT + o_bt) < T_doc
        b_dv *= tl.where(m_t, tl.math.exp2(bg_last - b_g), 0.0)[:, None]
        b_dv += tl.load(p_dv, boundary_check=(0, 1), padding_option="zero")
        if is_last != 0:
            p_dv2 = tl.make_block_ptr(dv2, (T_doc, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
            tl.store(p_dv2, b_dv.to(p_dv2.dtype.element_ty), boundary_check=(0, 1))

        b_do_scaled = (b_do * tl.where(m_t, tl.math.exp2(b_g) * scale, 0.0)[:, None]).to(q.dtype.element_ty)
        b_neg_dv = tl.where(m_t[:, None], -b_dv, 0.0).to(w.dtype.element_ty)

        b_dh *= tl.math.exp2(bg_last)
        p_q = tl.make_block_ptr(q, (K, T_doc), (1, H * K), (0, i_t * BT), (K, BT), (0, 1))
        p_w = tl.make_block_ptr(w, (K, T_doc), (1, H * K), (0, i_t * BT), (K, BT), (0, 1))
        b_q = tl.load(p_q, boundary_check=(0, 1), padding_option="zero")
        b_w = tl.load(p_w, boundary_check=(0, 1), padding_option="zero")
        b_dh = tl.dot(b_q, b_do_scaled, b_dh)
        b_dh = tl.dot(b_w, b_neg_dv, b_dh)

    p_C = tl.make_block_ptr(
        seg_C + (i_seg.to(tl.int64) * H + i_h) * (K * V),
        (K, V),
        (V, 1),
        (0, i_v * BV),
        (K, BV),
        (1, 0),
    )
    tl.store(p_C, b_dh, boundary_check=(0, 1))


@triton.jit(do_not_specialize=["T"])
def _gdn_par_bwd_p2_kernel(
    q,
    k,
    w,
    g,
    do,
    dh,
    dv,
    dv2,
    seg_dH1,
    nonlast_seg_ids,
    seg_doc,
    seg_c0,
    seg_c1,
    cu_seqlens,
    chunk_offsets,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_EXP2_INPUT: tl.constexpr,
):
    """Pass 2 of 2-level segmented GDN bwd_dhu: run non-last segments in parallel from exact seg_dH1."""
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_nl = i_nh // H
    i_h = i_nh % H
    i_seg = tl.load(nonlast_seg_ids + i_nl)
    i_n = tl.load(seg_doc + i_seg)
    c0 = tl.load(seg_c0 + i_seg)
    c1 = tl.load(seg_c1 + i_seg)
    bos = tl.load(cu_seqlens + i_n).to(tl.int32)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
    T_doc = eos - bos
    boh = tl.load(chunk_offsets + i_n).to(tl.int32)

    p_dh1 = tl.make_block_ptr(
        seg_dH1 + (i_seg.to(tl.int64) * H + i_h) * (K * V),
        (K, V),
        (V, 1),
        (0, i_v * BV),
        (K, BV),
        (1, 0),
    )
    b_dh = tl.load(p_dh1, boundary_check=(0, 1))

    dh += (boh * H + i_h).to(tl.int64) * (K * V)
    dv += (bos * H + i_h).to(tl.int64) * V
    dv2 += (bos * H + i_h).to(tl.int64) * V
    q += (bos * H + i_h).to(tl.int64) * K
    k += (bos * H + i_h).to(tl.int64) * K
    w += (bos * H + i_h).to(tl.int64) * K
    do += (bos * H + i_h).to(tl.int64) * V
    g_base = g + (bos * H + i_h).to(tl.int64)
    LOG2E: tl.constexpr = 1.4426950408889634
    o_bt = tl.arange(0, BT)

    for i_t in range(c1 - 1, c0 - 1, -1):
        i_t64 = i_t.to(tl.int64)
        b_dh_bf = b_dh.to(k.dtype.element_ty)
        p_dh = tl.make_block_ptr(dh + i_t64 * (H * K * V), (K, V), (V, 1), (0, i_v * BV), (K, BV), (1, 0))
        tl.store(p_dh, b_dh_bf, boundary_check=(0, 1))

        last_idx = min((i_t + 1) * BT, T_doc) - 1
        bg_last = tl.load(g_base + last_idx.to(tl.int64) * H).to(tl.float32)
        p_g = tl.make_block_ptr(g_base, (T_doc,), (H,), (i_t * BT,), (BT,), (0,))
        b_g = tl.load(p_g, boundary_check=(0,), padding_option="zero").to(tl.float32)
        if not USE_EXP2_INPUT:
            bg_last = bg_last * LOG2E
            b_g = b_g * LOG2E

        p_dv = tl.make_block_ptr(dv, (T_doc, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_dv2 = tl.make_block_ptr(dv2, (T_doc, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_do = tl.make_block_ptr(do, (T_doc, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        b_do = tl.load(p_do, boundary_check=(0, 1), padding_option="zero")

        p_k = tl.make_block_ptr(k, (T_doc, K), (H * K, 1), (i_t * BT, 0), (BT, K), (1, 0))
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
        b_dv = tl.dot(b_k, b_dh_bf)

        m_t = (i_t * BT + o_bt) < T_doc
        b_dv *= tl.where(m_t, tl.math.exp2(bg_last - b_g), 0.0)[:, None]
        b_dv += tl.load(p_dv, boundary_check=(0, 1), padding_option="zero")
        tl.store(p_dv2, b_dv.to(p_dv2.dtype.element_ty), boundary_check=(0, 1))

        b_do_scaled = (b_do * tl.where(m_t, tl.math.exp2(b_g) * scale, 0.0)[:, None]).to(q.dtype.element_ty)
        b_neg_dv = tl.where(m_t[:, None], -b_dv, 0.0).to(w.dtype.element_ty)

        b_dh *= tl.math.exp2(bg_last)
        p_q = tl.make_block_ptr(q, (K, T_doc), (1, H * K), (0, i_t * BT), (K, BT), (0, 1))
        p_w = tl.make_block_ptr(w, (K, T_doc), (1, H * K), (0, i_t * BT), (K, BT), (0, 1))
        b_q = tl.load(p_q, boundary_check=(0, 1), padding_option="zero")
        b_w = tl.load(p_w, boundary_check=(0, 1), padding_option="zero")
        b_dh = tl.dot(b_q, b_do_scaled, b_dh)
        b_dh = tl.dot(b_w, b_neg_dv, b_dh)


def apply_qwen4_fast_gdn_kernels(enabled: bool = True) -> bool:
    """Patch `fla.ops.gated_delta_rule.chunk` hot kernels with Hopper-tuned Triton implementations."""
    global _fast_gdn_patched, _fast_gdn_enabled
    _fast_gdn_enabled = bool(enabled)
    if _fast_gdn_patched or not _fast_gdn_enabled:
        return _fast_gdn_enabled

    try:
        import fla.ops.gated_delta_rule.chunk as fla_chunk
        from fla.ops.utils.index import prepare_chunk_indices
    except ImportError:
        logger.warning("[qwen4-gdn-fast] fla.ops.gated_delta_rule.chunk unavailable; skipping")
        return False

    orig_fwd_h = fla_chunk.chunk_gated_delta_rule_fwd_h
    orig_bwd_dhu = fla_chunk.chunk_gated_delta_rule_bwd_dhu
    orig_bwd_dqkwg = fla_chunk.chunk_bwd_dqkwg
    orig_prepare_wy_repr_bwd = fla_chunk.prepare_wy_repr_bwd

    # FLA >= 0.6.0 pre-scales `g` by RCP_LN2 (base-2) in chunk_local_cumsum and uses
    # `state_v_first` instead of `transpose_state_layout` (removing `use_exp2`).
    fla_base2_g = hasattr(fla_chunk, "RCP_LN2")

    def _log_once(H: int, K: int, V: int, bv: int, n_docs: int) -> None:
        global _fast_gdn_logged
        if not _fast_gdn_logged:
            _fast_gdn_logged = True
            logger.info(
                "[qwen4-gdn-fast] ACTIVE: Hopper K=128 WGMMA+LPT fwd_h/bwd_dhu (BV=%d, H=%d, N=%d) + "
                "spill-free BK=64/BV=64 bwd_dqkwg + exp2 prepare_wy_repr_bwd (base2_g=%s)",
                bv,
                H,
                n_docs,
                fla_base2_g,
            )

    def _fast_fwd_h(
        k: Tensor,
        w: Tensor,
        u: Tensor,
        g: Optional[Tensor] = None,
        gk: Optional[Tensor] = None,
        initial_state: Optional[Tensor] = None,
        output_final_state: bool = False,
        chunk_size: int = 64,
        save_new_value: bool = True,
        state_v_first: bool = False,
        cu_seqlens: Optional[Tensor] = None,
        cu_seqlens_cpu: Optional[Tensor] = None,
        chunk_indices: Optional[Tensor] = None,
        chunk_offsets: Optional[Tensor] = None,
        use_exp2: Optional[bool] = None,
        transpose_state_layout: bool = False,
        _par_cache_out: Optional[list] = None,
    ):
        v_first = state_v_first or transpose_state_layout
        exp2_input = fla_base2_g if use_exp2 is None else bool(use_exp2)
        if (
            not _fast_gdn_enabled
            or cu_seqlens is None
            or g is None
            or gk is not None
            or initial_state is not None
            or output_final_state
            or v_first
            or chunk_size != 64
            or not is_hopper_or_newer(k.device)
            or not (k.is_contiguous() and w.is_contiguous() and u.is_contiguous() and g.is_contiguous())
            or k.dtype not in (torch.bfloat16, torch.float16)
            or w.dtype != k.dtype
            or u.dtype != k.dtype
            or k.shape[0] != 1
            or k.shape[2] != u.shape[2]
            or k.shape[-1] != 128
            or u.shape[-1] != 128
            or cu_seqlens.numel() < 2
        ):
            if fla_base2_g:
                return orig_fwd_h(
                    k=k,
                    w=w,
                    u=u,
                    g=g,
                    gk=gk,
                    initial_state=initial_state,
                    output_final_state=output_final_state,
                    chunk_size=chunk_size,
                    save_new_value=save_new_value,
                    state_v_first=v_first,
                    cu_seqlens=cu_seqlens,
                    cu_seqlens_cpu=cu_seqlens_cpu,
                    chunk_indices=chunk_indices,
                    chunk_offsets=chunk_offsets,
                )
            return orig_fwd_h(
                k=k,
                w=w,
                u=u,
                g=g,
                gk=gk,
                initial_state=initial_state,
                output_final_state=output_final_state,
                chunk_size=chunk_size,
                save_new_value=save_new_value,
                cu_seqlens=cu_seqlens,
                cu_seqlens_cpu=cu_seqlens_cpu,
                chunk_indices=chunk_indices,
                use_exp2=exp2_input,
                transpose_state_layout=v_first,
            )

        B, T, H, K = k.shape
        V = u.shape[-1]
        if chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, 64, cu_seqlens_cpu=cu_seqlens_cpu)
        chunk_offsets, doc_order, use_bv16 = _get_varlen_meta(cu_seqlens, cu_seqlens_cpu, 64)
        N = int(cu_seqlens.numel()) - 1
        NT = len(chunk_indices)
        h = k.new_empty(B, NT, H, K, V)
        v_new = torch.empty_like(u) if save_new_value else None

        plan = _get_par_seg_plan(cu_seqlens, cu_seqlens_cpu, 64)
        if plan is not None:
            _log_once(H, K, V, 64, N)
            v_new_arg = v_new if save_new_value else u
            bv_par = 64
            with torch.cuda.device(k.device):
                seg_B = torch.empty((plan.n_segs, H, K, V), dtype=torch.float32, device=k.device)
                seg_H0 = torch.empty((plan.n_segs, H, K, V), dtype=torch.float32, device=k.device)
                if plan.n_p1b > 0:
                    _gdn_par_fwd_p1b_kernel[(V // bv_par, plan.n_p1b * H)](
                        k=k,
                        v=u,
                        w=w,
                        v_new=v_new_arg,
                        g=g,
                        h=h,
                        seg_B=seg_B,
                        p1b_seg_ids=plan.p1b_segs,
                        seg_doc=plan.seg_doc,
                        seg_c0=plan.seg_c0,
                        seg_c1=plan.seg_c1,
                        seg_is_first=plan.seg_is_first,
                        cu_seqlens=cu_seqlens,
                        chunk_offsets=chunk_offsets,
                        T=T,
                        H=H,
                        K=K,
                        V=V,
                        BT=64,
                        BV=bv_par,
                        SAVE_NEW_VALUE=save_new_value,
                        USE_EXP2_INPUT=exp2_input,
                        num_warps=4,
                        num_stages=3,
                    )
                if plan.n_mid > 0:
                    seg_A = torch.empty((plan.n_segs, H, K, K), dtype=torch.float32, device=k.device)
                    _gdn_par_fwd_p1a_kernel[(K // bv_par, plan.n_mid * H)](
                        k=k,
                        w=w,
                        g=g,
                        seg_A=seg_A,
                        mid_seg_ids=plan.mid_segs,
                        seg_doc=plan.seg_doc,
                        seg_c0=plan.seg_c0,
                        seg_c1=plan.seg_c1,
                        cu_seqlens=cu_seqlens,
                        T=T,
                        H=H,
                        K=K,
                        BT=64,
                        BV=bv_par,
                        USE_EXP2_INPUT=exp2_input,
                        num_warps=4,
                        num_stages=3,
                    )
                else:
                    seg_A = torch.empty((1, H, K, K), dtype=torch.float32, device=k.device)
                _gdn_seg_scan_ieee_kernel[(V // 16, plan.n_docs * H)](
                    seg_A=seg_A,
                    seg_BC=seg_B,
                    seg_out=seg_H0,
                    doc_seg_start=plan.doc_seg_start,
                    doc_seg_cnt=plan.doc_seg_cnt,
                    H=H,
                    K=K,
                    V=V,
                    BN=16,
                    BK=32,
                    REVERSE=False,
                    num_warps=4,
                    num_stages=2,
                )
                del seg_B
                if plan.n_nf > 0:
                    _gdn_par_fwd_p2_kernel[(V // bv_par, plan.n_nf * H)](
                        k=k,
                        v=u,
                        w=w,
                        v_new=v_new_arg,
                        g=g,
                        h=h,
                        seg_H0=seg_H0,
                        nonfirst_seg_ids=plan.nonfirst_segs,
                        seg_doc=plan.seg_doc,
                        seg_c0=plan.seg_c0,
                        seg_c1=plan.seg_c1,
                        cu_seqlens=cu_seqlens,
                        chunk_offsets=chunk_offsets,
                        T=T,
                        H=H,
                        K=K,
                        V=V,
                        BT=64,
                        BV=bv_par,
                        SAVE_NEW_VALUE=save_new_value,
                        USE_EXP2_INPUT=exp2_input,
                        num_warps=4,
                        num_stages=3,
                    )
                del seg_H0
                if _par_cache_out is not None:
                    _par_cache_out.append((plan, seg_A, bool(exp2_input)))
            return h, v_new, None

        bv = 16 if use_bv16 else 32
        _log_once(H, K, V, bv, N)
        grid = (V // bv, N * H)
        with torch.cuda.device(k.device):
            _gdn_fast_fwd_h_k128_kernel[grid](
                k=k,
                v=u,
                w=w,
                v_new=v_new,
                g=g,
                h=h,
                cu_seqlens=cu_seqlens,
                chunk_offsets=chunk_offsets,
                doc_order=doc_order,
                T=T,
                H=H,
                K=K,
                V=V,
                BT=64,
                BV=bv,
                SAVE_NEW_VALUE=save_new_value,
                USE_EXP2_INPUT=exp2_input,
                num_warps=4,
                num_stages=3,
            )
        return h, v_new, None

    _fast_fwd_h._supports_par_cache = True  # type: ignore[attr-defined]

    def _fast_bwd_dhu(
        q: Tensor,
        k: Tensor,
        w: Tensor,
        do: Tensor,
        dv: Tensor,
        g: Optional[Tensor] = None,
        gk: Optional[Tensor] = None,
        h0: Optional[Tensor] = None,
        dht: Optional[Tensor] = None,
        scale: Optional[float] = None,
        state_v_first: bool = False,
        cu_seqlens: Optional[Tensor] = None,
        chunk_size: int = 64,
        chunk_indices: Optional[Tensor] = None,
        chunk_offsets: Optional[Tensor] = None,
        use_graph: bool = False,
        use_exp2: Optional[bool] = None,
        transpose_state_layout: bool = False,
        _cached_par_seg: Optional[tuple] = None,
    ):
        v_first = state_v_first or transpose_state_layout
        exp2_input = fla_base2_g if use_exp2 is None else bool(use_exp2)
        if (
            not _fast_gdn_enabled
            or cu_seqlens is None
            or g is None
            or gk is not None
            or h0 is not None
            or dht is not None
            or scale is None
            or v_first
            or use_graph
            or chunk_size != 64
            or not is_hopper_or_newer(q.device)
            or not (
                q.is_contiguous()
                and k.is_contiguous()
                and w.is_contiguous()
                and do.is_contiguous()
                and dv.is_contiguous()
                and g.is_contiguous()
            )
            or q.dtype not in (torch.bfloat16, torch.float16)
            or k.dtype != q.dtype
            or w.dtype != q.dtype
            or do.dtype != q.dtype
            or q.shape[0] != 1
            or q.shape[2] != do.shape[2]
            or q.shape[-1] != 128
            or do.shape[-1] != 128
            or cu_seqlens.numel() < 2
        ):
            if fla_base2_g:
                return orig_bwd_dhu(
                    q=q,
                    k=k,
                    w=w,
                    do=do,
                    dv=dv,
                    g=g,
                    gk=gk,
                    h0=h0,
                    dht=dht,
                    scale=scale,
                    state_v_first=v_first,
                    cu_seqlens=cu_seqlens,
                    chunk_size=chunk_size,
                    chunk_indices=chunk_indices,
                    chunk_offsets=chunk_offsets,
                    use_graph=use_graph,
                )
            return orig_bwd_dhu(
                q=q,
                k=k,
                w=w,
                do=do,
                dv=dv,
                g=g,
                gk=gk,
                h0=h0,
                dht=dht,
                scale=scale,
                cu_seqlens=cu_seqlens,
                chunk_size=chunk_size,
                chunk_indices=chunk_indices,
                use_exp2=exp2_input,
                transpose_state_layout=v_first,
            )

        B, T, H, K = q.shape
        V = do.shape[-1]
        if chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, 64)
        chunk_offsets, doc_order, use_bv16 = _get_varlen_meta(cu_seqlens, None, 64)
        N = int(cu_seqlens.numel()) - 1
        NT = len(chunk_indices)
        dh = q.new_empty(B, NT, H, K, V)
        dv2 = torch.empty_like(dv)

        plan = _get_par_seg_plan(cu_seqlens, None, 64)
        if plan is not None:
            bv_par = 64
            seg_A: Optional[Tensor] = None
            if _cached_par_seg is not None:
                c_plan, c_seg_a, c_exp2 = _cached_par_seg
                if (
                    c_plan is plan
                    and c_exp2 == bool(exp2_input)
                    and c_seg_a.device == q.device
                    and c_seg_a.shape[1:] == (H, K, K)
                    and (plan.n_mid == 0 or c_seg_a.shape[0] >= plan.n_segs)
                ):
                    seg_A = c_seg_a
            with torch.cuda.device(q.device):
                if seg_A is None:
                    if plan.n_mid > 0:
                        seg_A = torch.empty((plan.n_segs, H, K, K), dtype=torch.float32, device=q.device)
                        _gdn_par_fwd_p1a_kernel[(K // bv_par, plan.n_mid * H)](
                            k=k,
                            w=w,
                            g=g,
                            seg_A=seg_A,
                            mid_seg_ids=plan.mid_segs,
                            seg_doc=plan.seg_doc,
                            seg_c0=plan.seg_c0,
                            seg_c1=plan.seg_c1,
                            cu_seqlens=cu_seqlens,
                            T=T,
                            H=H,
                            K=K,
                            BT=64,
                            BV=bv_par,
                            USE_EXP2_INPUT=exp2_input,
                            num_warps=4,
                            num_stages=3,
                        )
                    else:
                        seg_A = torch.empty((1, H, K, K), dtype=torch.float32, device=q.device)

                seg_C = torch.empty((plan.n_segs, H, K, V), dtype=torch.float32, device=q.device)
                seg_dH1 = torch.empty((plan.n_segs, H, K, V), dtype=torch.float32, device=q.device)
                if plan.n_p1c > 0:
                    _gdn_par_bwd_p1c_kernel[(V // bv_par, plan.n_p1c * H)](
                        q=q,
                        k=k,
                        w=w,
                        g=g,
                        do=do,
                        dh=dh,
                        dv=dv,
                        dv2=dv2,
                        seg_C=seg_C,
                        p1c_seg_ids=plan.p1c_segs,
                        seg_doc=plan.seg_doc,
                        seg_c0=plan.seg_c0,
                        seg_c1=plan.seg_c1,
                        seg_is_last=plan.seg_is_last,
                        cu_seqlens=cu_seqlens,
                        chunk_offsets=chunk_offsets,
                        scale=scale,
                        T=T,
                        H=H,
                        K=K,
                        V=V,
                        BT=64,
                        BV=bv_par,
                        USE_EXP2_INPUT=exp2_input,
                        num_warps=4,
                        num_stages=3,
                    )
                _gdn_seg_scan_ieee_kernel[(V // 16, plan.n_docs * H)](
                    seg_A=seg_A,
                    seg_BC=seg_C,
                    seg_out=seg_dH1,
                    doc_seg_start=plan.doc_seg_start,
                    doc_seg_cnt=plan.doc_seg_cnt,
                    H=H,
                    K=K,
                    V=V,
                    BN=16,
                    BK=32,
                    REVERSE=True,
                    num_warps=4,
                    num_stages=2,
                )
                del seg_C
                if plan.n_nl > 0:
                    _gdn_par_bwd_p2_kernel[(V // bv_par, plan.n_nl * H)](
                        q=q,
                        k=k,
                        w=w,
                        g=g,
                        do=do,
                        dh=dh,
                        dv=dv,
                        dv2=dv2,
                        seg_dH1=seg_dH1,
                        nonlast_seg_ids=plan.nonlast_segs,
                        seg_doc=plan.seg_doc,
                        seg_c0=plan.seg_c0,
                        seg_c1=plan.seg_c1,
                        cu_seqlens=cu_seqlens,
                        chunk_offsets=chunk_offsets,
                        scale=scale,
                        T=T,
                        H=H,
                        K=K,
                        V=V,
                        BT=64,
                        BV=bv_par,
                        USE_EXP2_INPUT=exp2_input,
                        num_warps=4,
                        num_stages=3,
                    )
                del seg_dH1
            return dh, None, dv2

        bv = 16 if use_bv16 else 32
        grid = (V // bv, N * H)
        with torch.cuda.device(q.device):
            _gdn_fast_bwd_dhu_k128_kernel[grid](
                q=q,
                k=k,
                w=w,
                g=g,
                do=do,
                dh=dh,
                dv=dv,
                dv2=dv2,
                cu_seqlens=cu_seqlens,
                chunk_offsets=chunk_offsets,
                doc_order=doc_order,
                scale=scale,
                T=T,
                H=H,
                K=K,
                V=V,
                BT=64,
                BV=bv,
                USE_EXP2_INPUT=exp2_input,
                num_warps=4,
                num_stages=3,
            )
        return dh, None, dv2

    _fast_bwd_dhu._supports_par_cache = True  # type: ignore[attr-defined]

    def _fast_bwd_dqkwg(
        q: Tensor,
        k: Tensor,
        v: Tensor,
        do: Tensor,
        h: Tensor,
        dh: Tensor,
        w: Optional[Tensor] = None,
        g: Optional[Tensor] = None,
        g_gamma: Optional[Tensor] = None,
        dv: Optional[Tensor] = None,
        scale: Optional[float] = None,
        state_v_first: bool = False,
        cu_seqlens: Optional[Tensor] = None,
        chunk_size: int = 64,
        chunk_indices: Optional[Tensor] = None,
        transpose_state_layout: bool = False,
    ):
        v_first = state_v_first or transpose_state_layout
        if (
            not _fast_gdn_enabled
            or cu_seqlens is None
            or g is None
            or g_gamma is not None
            or w is None
            or dv is None
            or scale is None
            or v_first
            or chunk_size != 64
            or not is_hopper_or_newer(q.device)
            or not (
                q.is_contiguous()
                and k.is_contiguous()
                and v.is_contiguous()
                and do.is_contiguous()
                and h.is_contiguous()
                and dh.is_contiguous()
                and w.is_contiguous()
                and dv.is_contiguous()
                and g.is_contiguous()
            )
            or q.dtype not in (torch.bfloat16, torch.float16)
            or k.dtype != q.dtype
            or v.dtype != q.dtype
            or do.dtype != q.dtype
            or q.shape[0] != 1
            or q.shape[2] != v.shape[2]
            or q.shape[-1] != 128
            or v.shape[-1] != 128
            or cu_seqlens.numel() < 2
        ):
            if fla_base2_g:
                return orig_bwd_dqkwg(
                    q=q,
                    k=k,
                    v=v,
                    do=do,
                    h=h,
                    dh=dh,
                    w=w,
                    g=g,
                    g_gamma=g_gamma,
                    dv=dv,
                    scale=scale,
                    state_v_first=v_first,
                    cu_seqlens=cu_seqlens,
                    chunk_size=chunk_size,
                    chunk_indices=chunk_indices,
                )
            return orig_bwd_dqkwg(
                q=q,
                k=k,
                v=v,
                do=do,
                h=h,
                dh=dh,
                w=w,
                g=g,
                g_gamma=g_gamma,
                dv=dv,
                scale=scale,
                cu_seqlens=cu_seqlens,
                chunk_size=chunk_size,
                chunk_indices=chunk_indices,
                transpose_state_layout=v_first,
            )

        B, T, H, K = k.shape
        V = v.shape[-1]
        if chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, 64)
        NT = len(chunk_indices)
        BK = 64
        BV = 64
        NK = K // BK

        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dw = torch.empty_like(w)
        dg_buf = torch.empty((NK, *g.shape), dtype=torch.float32, device=g.device)
        grid = (NK, NT, H)
        with torch.cuda.device(q.device):
            _gdn_fast_bwd_dqkwg_kernel[grid](
                q=q,
                k=k,
                v=v,
                g=g,
                h=h,
                do=do,
                dh=dh,
                dq=dq,
                dk=dk,
                dw=dw,
                dv=dv,
                dg=dg_buf,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                scale=scale,
                T=T,
                H=H,
                K=K,
                V=V,
                BT=64,
                BK=BK,
                BV=BV,
                USE_EXP2_INPUT=fla_base2_g,
                num_warps=4,
                num_stages=3,
            )
        dg = dg_buf.sum(0)
        return dq, dk, dw, dg

    def _fast_prepare_wy_repr_bwd(
        k: Tensor,
        v: Tensor,
        beta: Tensor,
        A: Tensor,
        dw: Tensor,
        du: Tensor,
        g: Optional[Tensor] = None,
        cu_seqlens: Optional[Tensor] = None,
        chunk_indices: Optional[Tensor] = None,
    ):
        if (
            not _fast_gdn_enabled
            or cu_seqlens is None
            or g is None
            or not is_hopper_or_newer(k.device)
            or not (
                k.is_contiguous()
                and v.is_contiguous()
                and beta.is_contiguous()
                and A.is_contiguous()
                and dw.is_contiguous()
                and du.is_contiguous()
                and g.is_contiguous()
            )
            or k.dtype not in (torch.bfloat16, torch.float16)
            or v.dtype != k.dtype
            or dw.dtype != k.dtype
            or du.dtype != k.dtype
            or k.shape[0] != 1
            or k.shape[2] != v.shape[2]
            or k.shape[-1] != 128
            or v.shape[-1] != 128
            or A.shape[-1] != 64
            or cu_seqlens.numel() < 2
        ):
            return orig_prepare_wy_repr_bwd(
                k=k,
                v=v,
                beta=beta,
                A=A,
                dw=dw,
                du=du,
                g=g,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
            )

        B, T, H, K = k.shape
        V = v.shape[-1]
        if chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, 64)
        NT = len(chunk_indices)

        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        db = torch.empty_like(beta)
        dg = torch.empty_like(g)
        grid = (NT, H)
        with torch.cuda.device(k.device):
            _gdn_fast_prepare_wy_repr_bwd_kernel[grid](
                k=k,
                v=v,
                beta=beta,
                g=g,
                A=A,
                dw=dw,
                du=du,
                dk=dk,
                dv=dv,
                db=db,
                dg=dg,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                T=T,
                H=H,
                K=K,
                V=V,
                BT=64,
                BK=64,
                BV=64,
                USE_EXP2_INPUT=fla_base2_g,
                num_warps=4,
                num_stages=3,
            )
        return dk, dv, db, dg

    fla_chunk.chunk_gated_delta_rule_fwd_h = _fast_fwd_h
    fla_chunk.chunk_gated_delta_rule_bwd_dhu = _fast_bwd_dhu
    fla_chunk.chunk_bwd_dqkwg = _fast_bwd_dqkwg
    fla_chunk.prepare_wy_repr_bwd = _fast_prepare_wy_repr_bwd
    _fast_gdn_patched = True
    logger.info("[qwen4-gdn-fast] installed Hopper GDN chunk_gated_delta_rule kernel suite")
    return True


# =============================================================================
# 5. GDN Recompute->Backward State Reuse (Skip 3rd fwd_h & recompute_w_u_fwd)
# =============================================================================


def apply_qwen4_gdn_recompute_state_reuse(enabled: bool = True) -> bool:
    """Reuse (h, w, v_new) from CheckpointFunction recompute forward in immediate GDN backward.

    Under full activation checkpointing, ChunkGatedDeltaRuleFunction.forward runs with
    `is_checkpointing() and torch.is_grad_enabled()` ONLY during a single layer's
    CheckpointFunction.backward recomputation, immediately followed (~5ms later) by
    ChunkGatedDeltaRuleFunction.backward for that exact layer. Retaining (h, w, v_new)
    on `ctx` strictly during this single-layer window eliminates 120/360 redundant calls
    to `chunk_gated_delta_rule_fwd_h` and `recompute_w_u_fwd` with zero cross-layer VRAM.
    """
    global _gdn_recomp_reuse_patched, _gdn_recomp_reuse_enabled
    _gdn_recomp_reuse_enabled = bool(enabled)
    if _gdn_recomp_reuse_patched or not _gdn_recomp_reuse_enabled:
        return _gdn_recomp_reuse_enabled

    try:
        import fla.ops.gated_delta_rule.chunk as fla_chunk
        import megatron.core.tensor_parallel.random as tp_random
    except ImportError:
        logger.warning("[qwen4-fused-ops] fla chunk_gated_delta_rule unavailable; skipping GDN state reuse")
        return False

    orig_cls = fla_chunk.ChunkGatedDeltaRuleFunction

    class _RecomputeReuseChunkGatedDeltaRuleFunction(torch.autograd.Function):
        @staticmethod
        @fla_chunk.input_guard
        @fla_chunk.autocast_custom_fwd
        def forward(
            ctx,
            q: Tensor,
            k: Tensor,
            v: Tensor,
            g: Tensor,
            beta: Tensor,
            scale: float,
            initial_state: Optional[Tensor],
            output_final_state: bool,
            state_v_first: bool = False,
            cu_seqlens: Optional[torch.LongTensor] = None,
            cu_seqlens_cpu: Optional[torch.LongTensor] = None,
            chunk_indices: Optional[torch.LongTensor] = None,
            use_qk_l2norm_in_kernel: bool = False,
            use_gate_in_kernel: bool = False,
            A_log: Optional[Tensor] = None,
            dt_bias: Optional[Tensor] = None,
            use_beta_sigmoid_in_kernel: bool = False,
            allow_neg_eigval: bool = False,
            cp_context=None,
            chunk_size: int = 64,
        ):
            q_rstd, k_rstd = None, None
            if use_qk_l2norm_in_kernel:
                q, q_rstd = fla_chunk.l2norm_fwd(q)
                k, k_rstd = fla_chunk.l2norm_fwd(k)

            beta_raw = beta
            if use_beta_sigmoid_in_kernel:
                beta = fla_chunk.fused_beta_sigmoid(beta_raw, scale=2.0 if allow_neg_eigval else 1.0)

            if chunk_indices is None and cu_seqlens is not None:
                chunk_indices = fla_chunk.prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)

            retain_for_immediate_bwd = (
                _gdn_recomp_reuse_enabled
                and tp_random.is_checkpointing()
                and any(ctx.needs_input_grad[:5])
                and cp_context is None
            )

            if retain_for_immediate_bwd:
                g_input = g if use_gate_in_kernel else None
                if use_gate_in_kernel:
                    g = fla_chunk.gdn_gate_chunk_cumsum(
                        g=g,
                        A_log=A_log,
                        chunk_size=chunk_size,
                        scale=fla_chunk.RCP_LN2,
                        dt_bias=dt_bias,
                        cu_seqlens=cu_seqlens,
                        chunk_indices=chunk_indices,
                    )
                else:
                    g = fla_chunk.chunk_local_cumsum(
                        g,
                        chunk_size=chunk_size,
                        scale=fla_chunk.RCP_LN2,
                        cu_seqlens=cu_seqlens,
                        chunk_indices=chunk_indices,
                    )
                w, u, A = fla_chunk.chunk_gated_delta_rule_fwd_intra(
                    k=k,
                    v=v,
                    g=g,
                    beta=beta,
                    cu_seqlens=cu_seqlens,
                    chunk_indices=chunk_indices,
                    chunk_size=chunk_size,
                )
                par_cache_box: list = []
                fwd_h_kwargs = dict(
                    k=k,
                    w=w,
                    u=u,
                    g=g,
                    initial_state=initial_state,
                    output_final_state=output_final_state,
                    cu_seqlens=cu_seqlens,
                    cu_seqlens_cpu=cu_seqlens_cpu,
                    chunk_indices=chunk_indices,
                    state_v_first=state_v_first,
                    chunk_size=chunk_size,
                )
                if getattr(fla_chunk.chunk_gated_delta_rule_fwd_h, "_supports_par_cache", False):
                    fwd_h_kwargs["_par_cache_out"] = par_cache_box
                h, v_new, final_state = fla_chunk.chunk_gated_delta_rule_fwd_h(**fwd_h_kwargs)
                del u
                o = fla_chunk.chunk_fwd_o(
                    q=q,
                    k=k,
                    v=v_new,
                    h=h,
                    g=g,
                    scale=scale,
                    cu_seqlens=cu_seqlens,
                    chunk_indices=chunk_indices,
                    state_v_first=state_v_first,
                    chunk_size=chunk_size,
                )
                par_seg_cache = par_cache_box[0] if par_cache_box else None
                ctx._qwen4_recomp_hwv = (h, w, v_new, par_seg_cache)
            else:
                g, o, A, final_state, initial_state, g_input = fla_chunk.chunk_gated_delta_rule_fwd(
                    q=q,
                    k=k,
                    v=v,
                    g=g,
                    beta=beta,
                    scale=scale,
                    initial_state=initial_state,
                    output_final_state=output_final_state,
                    cu_seqlens=cu_seqlens,
                    cp_context=cp_context,
                    chunk_indices=chunk_indices,
                    state_v_first=state_v_first,
                    use_gate_in_kernel=use_gate_in_kernel,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    chunk_size=chunk_size,
                )
                ctx._qwen4_recomp_hwv = None

            ctx.save_for_backward(
                q,
                q_rstd,
                k,
                k_rstd,
                v,
                g,
                beta_raw,
                beta,
                A,
                initial_state,
                cu_seqlens,
                chunk_indices,
                g_input,
                A_log,
                dt_bias,
            )
            ctx.scale = scale
            ctx.chunk_size = chunk_size
            ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
            ctx.use_beta_sigmoid_in_kernel = use_beta_sigmoid_in_kernel
            ctx.allow_neg_eigval = allow_neg_eigval
            ctx.cp_context = cp_context
            ctx.state_v_first = state_v_first
            ctx.use_gate_in_kernel = use_gate_in_kernel
            return o.to(q.dtype), final_state

        @staticmethod
        @fla_chunk.input_guard
        @fla_chunk.autocast_custom_bwd
        def backward(ctx, do: Tensor, dht: Optional[Tensor]):
            (
                q,
                q_rstd,
                k,
                k_rstd,
                v,
                g,
                beta_raw,
                beta,
                A,
                initial_state,
                cu_seqlens,
                chunk_indices,
                g_input,
                A_log,
                dt_bias,
            ) = ctx.saved_tensors
            cached = getattr(ctx, "_qwen4_recomp_hwv", None)
            ctx._qwen4_recomp_hwv = None
            try:
                if cached is not None and ctx.cp_context is None:
                    h, w, v_new, par_seg_cache = cached
                    cached = None
                    dv = fla_chunk.chunk_bwd_dv_local(
                        q=q,
                        k=k,
                        g=g,
                        do=do,
                        scale=ctx.scale,
                        cu_seqlens=cu_seqlens,
                        chunk_indices=chunk_indices,
                        chunk_size=ctx.chunk_size,
                    )
                    bwd_dhu_kwargs = dict(
                        q=q,
                        k=k,
                        w=w,
                        g=g,
                        h0=initial_state,
                        dht=dht,
                        do=do,
                        dv=dv,
                        scale=ctx.scale,
                        cu_seqlens=cu_seqlens,
                        chunk_indices=chunk_indices,
                        state_v_first=ctx.state_v_first,
                        chunk_size=ctx.chunk_size,
                    )
                    if par_seg_cache is not None and getattr(
                        fla_chunk.chunk_gated_delta_rule_bwd_dhu, "_supports_par_cache", False
                    ):
                        bwd_dhu_kwargs["_cached_par_seg"] = par_seg_cache
                    par_seg_cache = None
                    dh, dh0, dv = fla_chunk.chunk_gated_delta_rule_bwd_dhu(**bwd_dhu_kwargs)
                    bwd_dhu_kwargs.clear()
                    dq, dk, dw, dg = fla_chunk.chunk_bwd_dqkwg(
                        q=q,
                        k=k,
                        v=v_new,
                        w=w,
                        g=g,
                        h=h,
                        dv=dv,
                        do=do,
                        dh=dh,
                        scale=ctx.scale,
                        cu_seqlens=cu_seqlens,
                        chunk_indices=chunk_indices,
                        state_v_first=ctx.state_v_first,
                        chunk_size=ctx.chunk_size,
                    )
                    del h, w, v_new, dh
                    dk2, dv, db, dg2 = fla_chunk.prepare_wy_repr_bwd(
                        k=k,
                        v=v,
                        beta=beta,
                        g=g,
                        A=A,
                        dw=dw,
                        du=dv,
                        cu_seqlens=cu_seqlens,
                        chunk_indices=chunk_indices,
                    )
                    dk.add_(dk2)
                    dg.add_(dg2)
                    dg = fla_chunk.chunk_local_cumsum(
                        dg,
                        chunk_size=ctx.chunk_size,
                        reverse=True,
                        cu_seqlens=cu_seqlens,
                        chunk_indices=chunk_indices,
                    )
                    dA_log, ddt_bias = None, None
                    if ctx.use_gate_in_kernel:
                        dg, dA_log, ddt_bias = fla_chunk.gdn_gate_bwd(g=g_input, A_log=A_log, dt_bias=dt_bias, dyg=dg)
                else:
                    dq, dk, dv, db, dg, dh0, dA_log, ddt_bias = fla_chunk.chunk_gated_delta_rule_bwd(
                        q=q,
                        k=k,
                        v=v,
                        g=g,
                        beta=beta,
                        A=A,
                        scale=ctx.scale,
                        initial_state=initial_state,
                        do=do,
                        dht=dht,
                        cu_seqlens=cu_seqlens,
                        cp_context=ctx.cp_context,
                        chunk_indices=chunk_indices,
                        state_v_first=ctx.state_v_first,
                        use_gate_in_kernel=ctx.use_gate_in_kernel,
                        g_input=g_input,
                        A_log=A_log,
                        dt_bias=dt_bias,
                        chunk_size=ctx.chunk_size,
                    )
            finally:
                ctx._qwen4_recomp_hwv = None
                cached = None
            if ctx.use_qk_l2norm_in_kernel:
                dq = fla_chunk.l2norm_bwd(q, q_rstd, dq)
                dk = fla_chunk.l2norm_bwd(k, k_rstd, dk)
            if ctx.use_beta_sigmoid_in_kernel:
                db = fla_chunk.fused_beta_sigmoid_bwd(beta_raw, db, scale=2.0 if ctx.allow_neg_eigval else 1.0)
            return (
                dq.to(q),
                dk.to(k),
                dv.to(v),
                dg.to(g),
                db.to(beta_raw),
                None,
                dh0,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                dA_log,
                ddt_bias,
                None,
                None,
                None,
                None,
            )

    fla_chunk.ChunkGatedDeltaRuleFunction = _RecomputeReuseChunkGatedDeltaRuleFunction
    _gdn_recomp_reuse_patched = True
    logger.info(
        "[qwen4-fused-ops] patched ChunkGatedDeltaRuleFunction for checkpoint-recompute (h, w, v_new) reuse "
        "(replaces %s)",
        orig_cls.__name__,
    )
    return True
