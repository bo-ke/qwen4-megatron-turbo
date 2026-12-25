"""QSA block-selection indexer: compact int16/int32 selection, fused BF16 scorer, and vectorized Radix TopK."""

from __future__ import annotations

from dataclasses import dataclass
import fcntl
import hashlib
import importlib.util
import logging
import os
import shutil
import tempfile
import weakref

import torch
from torch import Tensor

logger = logging.getLogger(__name__)
_patched = False
_use_radix = True
_IDX_CHUNK_CAP = 4096
_MAX_PLAN_CACHE = 8

import triton
import triton.language as tl


@dataclass
class QSACompactSelection:
    selected_blocks: Tensor  # [B, S_q, K_blk] int16 (u16 bitcast if blk_is_u16) or int32, packed valid-first
    n_valid_blks: Tensor  # [B, S_q] int32, valid block count in [0, K_blk]
    doc_start: Tensor  # [B, S_q] int32, global flat KV start token idx of query's doc
    tail_base: Tensor  # [B, S_q] int32, global flat KV start idx of query's tail block
    q_pos: Tensor  # [B, S_q] int32, global flat KV index of each local query (-1 for pad)
    S_kv: int  # full KV sequence length
    compress_ratio: int  # C = 4
    blk_is_u16: bool  # True if selected_blocks is int16 bitcast uint16
    doc_start_aligned: bool | None = None  # True if all doc_start entries are multiples of compress_ratio


@dataclass
class _IndexerSmallBatch:
    doc_id: int
    sel_rows: Tensor  # [nq] int64 on target device
    vis_c: Tensor  # [nq] int32 on target device
    nq: int
    max_vis: int


@dataclass
class _IndexerLargeChunk:
    doc_id: int
    sel_rows: Tensor  # [nq] int64 on target device
    vis_c: Tensor  # [nq] int32 on target device
    nq: int
    max_vis: int
    score_stride: int  # 4-padded row stride for 16B float4 alignment


@dataclass
class _IndexerChunkPlan:
    all_selected_from_vis: bool
    small_batches: list[_IndexerSmallBatch]
    large_chunks: list[_IndexerLargeChunk]
    max_score_elems: int
    max_large_nq: int


_QSA_COMPACT_STASH: dict = {"compact": None}
_INDEXER_PLAN_CACHE: list[tuple] = []
_CUDA_RADIX_EXT = None
_CUDA_RADIX_TRIED = False


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _anchor_tensor(t: Tensor) -> Tensor:
    """Return the underlying storage owner tensor so ephemeral reshape views share cache lifetime."""
    base = getattr(t, "_base", None)
    return base if base is not None else t


def _tensor_cache_sig(t: Tensor) -> tuple:
    anchor = _anchor_tensor(t)
    return (
        weakref.ref(anchor),
        anchor._version,
        t.data_ptr(),
        tuple(t.shape),
        tuple(t.stride()),
        t.dtype,
        t.device,
    )


def _tensor_sig_matches(sig: tuple, t: Tensor) -> bool:
    ref, ver, ptr, shape, stride, dtype, dev = sig
    anchor = _anchor_tensor(t)
    return (
        ref() is anchor
        and anchor._version == ver
        and t.data_ptr() == ptr
        and tuple(t.shape) == shape
        and tuple(t.stride()) == stride
        and t.dtype == dtype
        and t.device == dev
    )


# -----------------------------------------------------------------------------
# Optional 4-banked float4 + warp-ballot CUDA Radix TopK extension (fail-open)
# -----------------------------------------------------------------------------

_QSA_RADIX_CUDA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc", "qsa_radix_topk.cu")

_QSA_RADIX_CPP_SRC = """
void qsa_radix_topk_cuda(
    torch::Tensor scores, torch::Tensor vis, torch::Tensor out_idx, torch::Tensor out_nv,
    torch::Tensor cand_val, torch::Tensor cand_idx, torch::Tensor row_map,
    int64_t n_keys, int64_t k_take, int64_t cand_cap,
    bool has_row_map, bool blk_is_u16, bool has_vis);
"""


def _get_qsa_radix_cuda_ext():
    """Lazily build/load the 4-banked CUDA Radix TopK extension with multi-rank flock safety."""
    global _CUDA_RADIX_EXT, _CUDA_RADIX_TRIED
    if os.environ.get("QSA_INDEXER_DISABLE_CUDA_EXT") == "1":
        return None
    if _CUDA_RADIX_TRIED:
        return _CUDA_RADIX_EXT
    _CUDA_RADIX_TRIED = True
    if not torch.cuda.is_available():
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        major, minor = torch.cuda.get_device_capability()
        sm_tag = f"sm{major}{minor}"
        with open(_QSA_RADIX_CUDA_PATH, "r", encoding="utf-8") as _cf:
            cuda_src = _cf.read()
        src_hash = hashlib.sha256((cuda_src + _QSA_RADIX_CPP_SRC).encode("utf-8")).hexdigest()[:12]
        cache_base = os.environ.get("TRITON_CACHE_DIR") or os.path.join(tempfile.gettempdir(), "qsa_indexer_cuda")
        ext_name = f"qsa_radix_topk_{sm_tag}_{src_hash}"
        root_dir = os.path.join(cache_base, "cuda_ext")
        os.makedirs(root_dir, exist_ok=True)
        so_path = os.path.join(root_dir, f"{ext_name}.so")
        lock_path = os.path.join(root_dir, f"{ext_name}.lock")

        def _load_so(path: str):
            spec = importlib.util.spec_from_file_location(ext_name, path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Unable to load extension spec from {path}")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod

        with open(lock_path, "w", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                if os.path.isfile(so_path):
                    ext = _load_so(so_path)
                else:
                    tmp_build = os.path.join(root_dir, f".tmp_{ext_name}_{os.getpid()}")
                    os.makedirs(tmp_build, exist_ok=True)
                    try:
                        ext = load_inline(
                            name=ext_name,
                            cpp_sources=_QSA_RADIX_CPP_SRC,
                            cuda_sources=cuda_src,
                            functions=["qsa_radix_topk_cuda"],
                            extra_cuda_cflags=["-O3", "--use_fast_math"],
                            build_directory=tmp_build,
                            verbose=False,
                        )
                        built_so = os.path.join(tmp_build, f"{ext_name}.so")
                        if os.path.isfile(built_so):
                            tmp_dst = os.path.join(root_dir, f".{ext_name}.{os.getpid()}.so")
                            shutil.copy2(built_so, tmp_dst)
                            os.replace(tmp_dst, so_path)
                    finally:
                        shutil.rmtree(tmp_build, ignore_errors=True)
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        _CUDA_RADIX_EXT = ext
        logger.info("[qwen4-qsa-indexer] loaded vectorized CUDA Radix TopK extension (%s)", ext_name)
    except Exception as exc:  # pragma: no cover - fail-open to Triton fallback
        logger.warning("[qwen4-qsa-indexer] CUDA Radix TopK unavailable (%s); falling back to Triton", exc)
        _CUDA_RADIX_EXT = None
    return _CUDA_RADIX_EXT


@triton.jit
def _qsa_emit_all_valid_kernel(
    bvalid_ptr,
    vis_ptr,
    row_map_ptr,
    out_idx_ptr,
    out_nv_ptr,
    Q_LEN,
    MAX_VIS,
    K_BLK,
    o_sq,
    o_sk,
    HAS_ROW_MAP: tl.constexpr,
    BLK_IS_U16: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Zero-sync compaction of valid blocks in [0, vis[row]) when max_vis <= block_topk."""
    row = tl.program_id(0).to(tl.int64)
    if row >= Q_LEN:
        return
    out_row = tl.load(row_map_ptr + row).to(tl.int64) if HAS_ROW_MAP else row
    n_lim = tl.minimum(tl.load(vis_ptr + row).to(tl.int32), tl.cast(MAX_VIS, tl.int32))
    k_lim = tl.cast(K_BLK, tl.int32)
    if n_lim <= 0 or k_lim <= 0:
        tl.store(out_nv_ptr + out_row, tl.zeros((), dtype=tl.int32))
        return
    row_o_ptr = out_idx_ptr + out_row * o_sq
    cur = tl.zeros((), dtype=tl.int32)
    for n0 in range(0, n_lim, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        n_mask = offs_n < n_lim
        bv = tl.load(bvalid_ptr + offs_n, mask=n_mask, other=0).to(tl.int1)
        valid = n_mask & bv
        n_v = tl.sum(valid.to(tl.int32), axis=0)
        if n_v > 0:
            pos = cur + tl.cumsum(valid.to(tl.int32), axis=0) - 1
            keep = valid & (pos < k_lim)
            val = offs_n.to(tl.int16) if BLK_IS_U16 else offs_n.to(tl.int32)
            tl.store(row_o_ptr + pos * o_sk, val, mask=keep)
            cur = tl.minimum(cur + n_v, k_lim)
    tl.store(out_nv_ptr + out_row, cur)


@triton.jit
def _qsa_indexer_score_kernel(
    q_ptr,
    k_ptr,
    vis_ptr,
    bvalid_ptr,
    out_ptr,
    row_map_ptr,
    Q_LEN,
    N_KEYS,
    q_sq,
    q_sh,
    q_sd,
    k_sn,
    k_sd,
    o_sq,
    o_sn,
    H_IDX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    D_TILES: tl.constexpr,
    INPUT_PREC: tl.constexpr,
    HAS_ROW_MAP: tl.constexpr = False,
    SKIP_OOB_STORE: tl.constexpr = False,
):
    pid_q = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    q_start = pid_q * BLOCK_Q
    n_start = pid_n * BLOCK_N
    offs_q = q_start + tl.arange(0, BLOCK_Q)
    offs_n = n_start + tl.arange(0, BLOCK_N)
    q_mask = offs_q < Q_LEN
    n_mask = offs_n < N_KEYS

    vis = tl.load(vis_ptr + offs_q, mask=q_mask, other=0)
    tile_max_vis = tl.max(vis, axis=0)
    if n_start >= tile_max_vis:
        if not SKIP_OOB_STORE:
            out_ptrs = out_ptr + offs_q[:, None] * o_sq + offs_n[None, :] * o_sn
            out_mask = q_mask[:, None] & n_mask[None, :]
            tl.store(out_ptrs, tl.full((BLOCK_Q, BLOCK_N), -float("inf"), dtype=tl.float32), mask=out_mask)
        return

    q_rows = tl.load(row_map_ptr + offs_q, mask=q_mask, other=0).to(tl.int64) if HAS_ROW_MAP else offs_q
    bv = tl.load(bvalid_ptr + offs_n, mask=n_mask, other=0).to(tl.int1)
    acc = tl.zeros((BLOCK_Q, BLOCK_N), dtype=tl.float32)

    if D_TILES == 1:
        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < HEAD_DIM
        k_tile = tl.load(
            k_ptr + offs_n[:, None] * k_sn + offs_d[None, :] * k_sd,
            mask=n_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        kt = tl.trans(k_tile)
        for h in tl.static_range(0, H_IDX):
            q_tile = tl.load(
                q_ptr + q_rows[:, None] * q_sq + h * q_sh + offs_d[None, :] * q_sd,
                mask=q_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            dot = tl.dot(q_tile, kt, input_precision=INPUT_PREC, out_dtype=tl.float32)
            acc += tl.maximum(dot, 0.0)
    else:
        for h in tl.static_range(0, H_IDX):
            dot = tl.zeros((BLOCK_Q, BLOCK_N), dtype=tl.float32)
            for dt in tl.static_range(0, D_TILES):
                offs_d = dt * BLOCK_D + tl.arange(0, BLOCK_D)
                d_mask = offs_d < HEAD_DIM
                k_tile = tl.load(
                    k_ptr + offs_n[:, None] * k_sn + offs_d[None, :] * k_sd,
                    mask=n_mask[:, None] & d_mask[None, :],
                    other=0.0,
                )
                q_tile = tl.load(
                    q_ptr + q_rows[:, None] * q_sq + h * q_sh + offs_d[None, :] * q_sd,
                    mask=q_mask[:, None] & d_mask[None, :],
                    other=0.0,
                )
                dot = tl.dot(q_tile, tl.trans(k_tile), acc=dot, input_precision=INPUT_PREC, out_dtype=tl.float32)
            acc += tl.maximum(dot, 0.0)

    valid = (offs_n[None, :] < vis[:, None]) & bv[None, :]
    acc = tl.where(valid, acc, -float("inf"))
    out_ptrs = out_ptr + offs_q[:, None] * o_sq + offs_n[None, :] * o_sn
    out_mask = q_mask[:, None] & n_mask[None, :]
    tl.store(out_ptrs, acc, mask=out_mask)


@triton.jit
def _qsa_radix_topk_kernel(
    scores_ptr,
    out_idx_ptr,
    out_nv_ptr,
    cand_val_ptr,
    cand_idx_ptr,
    row_map_ptr,
    N_KEYS,
    K_TAKE,
    CAND_CAP,
    s_sq,
    s_sn,
    o_sq,
    o_sk,
    c_sq,
    HAS_ROW_MAP: tl.constexpr = False,
    BLK_IS_U16: tl.constexpr = False,
    BLOCK_N: tl.constexpr = 2048,
    vis_ptr=None,
    HAS_VIS: tl.constexpr = False,
):
    """2-scan exact FP32 Top-K for non-negative scores (invalid = -inf) using 256-bin histograms.

    Scan 1 maps non-negative FP32 (u >> 20) into 256 bins:
      bin 0       : exp < 120  (scores < 2^-7, incl. 0.0)
      bins 1..248 : exp in [120..150] x top 3 mantissa bits (11-bit resolution over [2^-7, 2^24))
      bin 249     : exp >= 151 (scores >= 2^24)
    When the threshold lands in bins 1..248 with cnt_star <= CAND_CAP (99.9%+ of rows), Scan 2
    simultaneously emits all bin > b_star and compacts bin == b_star into cand_val/cand_idx,
    refining the remaining 20 bits strictly inside L1 without further HBM scans of scores.
    Falls back to exact 4-pass 256-bin radix when needed so output is bit-exact for all inputs.
    """
    row = tl.program_id(0).to(tl.int64)
    out_row = tl.load(row_map_ptr + row).to(tl.int64) if HAS_ROW_MAP else row
    row_s_ptr = scores_ptr + row * s_sq
    row_o_ptr = out_idx_ptr + out_row * o_sq

    n_lim = (
        tl.minimum(tl.load(vis_ptr + row).to(tl.int32), tl.cast(N_KEYS, tl.int32))
        if HAS_VIS
        else tl.cast(N_KEYS, tl.int32)
    )
    bins = tl.arange(0, 256)
    max_valid_u32 = tl.full((), 0x7F800000, dtype=tl.uint32)
    mask_ff = tl.full((), 0xFF, dtype=tl.uint32)
    k_take_i32 = tl.cast(K_TAKE, tl.int32)
    if k_take_i32 <= 0 or n_lim <= 0:
        tl.store(out_nv_ptr + out_row, tl.zeros((), dtype=tl.int32))
        return
    LO_Q: tl.constexpr = 960  # 120 << 3
    HI_Q: tl.constexpr = 1208  # 151 << 3

    # Scan 1: 256-bin non-uniform 11-bit histogram
    hist0 = tl.zeros((256,), dtype=tl.int32)
    for n0 in range(0, n_lim, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        n_mask = offs_n < n_lim
        x = tl.load(row_s_ptr + offs_n * s_sn, mask=n_mask, other=-float("inf"))
        x = x + 0.0
        u = x.to(tl.uint32, bitcast=True)
        active = n_mask & (u <= max_valid_u32)
        q11 = (u >> 20).to(tl.int32)
        b_idx = tl.where(q11 < LO_Q, 0, tl.where(q11 >= HI_Q, 249, q11 - (LO_Q - 1)))
        hist0 += tl.histogram(b_idx, 256, mask=active)

    tot = tl.sum(hist0, axis=0)
    if tot <= k_take_i32:
        tl.store(out_nv_ptr + out_row, tot)
        if tot == 0:
            return
        cur = tl.zeros((), dtype=tl.int32)
        for n0 in range(0, n_lim, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            n_mask = offs_n < n_lim
            x = tl.load(row_s_ptr + offs_n * s_sn, mask=n_mask, other=-float("inf"))
            x = x + 0.0
            u = x.to(tl.uint32, bitcast=True)
            valid = n_mask & (u <= max_valid_u32)
            n_v = tl.sum(valid.to(tl.int32), axis=0)
            if n_v > 0:
                pos = cur + tl.cumsum(valid.to(tl.int32), axis=0) - 1
                val = offs_n.to(tl.int16) if BLK_IS_U16 else offs_n.to(tl.int32)
                tl.store(row_o_ptr + pos * o_sk, val, mask=valid)
                cur = cur + n_v
        return

    le0 = tl.cumsum(hist0, axis=0)
    gt0 = tot - le0
    ge0 = gt0 + hist0
    is_s0 = (gt0 < k_take_i32) & (ge0 >= k_take_i32)
    b_star = tl.sum(tl.where(is_s0, bins, 0), axis=0)
    gt_star = tl.sum(tl.where(is_s0, gt0, 0), axis=0)
    cnt_star = tl.sum(tl.where(is_s0, hist0, 0), axis=0)
    rem = k_take_i32 - gt_star

    tl.store(out_nv_ptr + out_row, k_take_i32)

    in_fine = (b_star >= 1) & (b_star <= 248)
    if (rem == cnt_star) | (in_fine & (cnt_star <= CAND_CAP)):
        row_cv_ptr = cand_val_ptr + row * c_sq
        row_ci_ptr = cand_idx_ptr + row * c_sq
        gt_cur = tl.zeros((), dtype=tl.int32)
        c_cur = tl.zeros((), dtype=tl.int32)
        emit_all_star = rem == cnt_star
        q_star = (b_star + (LO_Q - 1)).to(tl.uint32)
        mask_20 = tl.full((), 0xFFFFF, dtype=tl.uint32)

        for n0 in range(0, n_lim, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            n_mask = offs_n < n_lim
            x = tl.load(row_s_ptr + offs_n * s_sn, mask=n_mask, other=-float("inf"), eviction_policy="evict_first")
            x = x + 0.0
            u = x.to(tl.uint32, bitcast=True)
            valid = n_mask & (u <= max_valid_u32)

            if in_fine:
                q11_u = u >> 20
                is_gt = valid & (q11_u >= q_star if emit_all_star else (q11_u > q_star))
                is_c = valid & (q11_u == q_star)
            else:
                q11 = (u >> 20).to(tl.int32)
                b_idx = tl.where(q11 < LO_Q, 0, tl.where(q11 >= HI_Q, 249, q11 - (LO_Q - 1)))
                is_gt = valid & (b_idx >= b_star)
                is_c = valid & (b_idx < 0)

            n_gt = tl.sum(is_gt.to(tl.int32), axis=0)
            if n_gt > 0:
                pos_gt = gt_cur + tl.cumsum(is_gt.to(tl.int32), axis=0) - 1
                val_gt = offs_n.to(tl.int16) if BLK_IS_U16 else offs_n.to(tl.int32)
                tl.store(row_o_ptr + pos_gt * o_sk, val_gt, mask=is_gt)
                gt_cur = gt_cur + n_gt

            if not emit_all_star:
                n_c = tl.sum(is_c.to(tl.int32), axis=0)
                if n_c > 0:
                    pos_c = c_cur + tl.cumsum(is_c.to(tl.int32), axis=0) - 1
                    tl.store(row_cv_ptr + pos_c, (u & mask_20).to(tl.int32), mask=is_c)
                    tl.store(row_ci_ptr + pos_c, offs_n.to(tl.int32), mask=is_c)
                    c_cur = c_cur + n_c

        if emit_all_star:
            return

        C_BLK: tl.constexpr = 512
        prefix20 = tl.zeros((), dtype=tl.uint32)
        c_gt_tot = tl.zeros((), dtype=tl.int32)
        c_rem = rem
        thresh20 = tl.zeros((), dtype=tl.uint32)
        ge_mode20 = tl.zeros((), dtype=tl.int32)
        eq_rem20 = tl.zeros((), dtype=tl.int32)
        c_done = tl.zeros((), dtype=tl.int32)

        for p in tl.static_range(0, 3):
            shift = 12 if p == 0 else (4 if p == 1 else 0)
            hi_shift = 20 if p == 0 else (12 if p == 1 else 4)
            dmask = mask_ff if p < 2 else tl.full((), 0xF, dtype=tl.uint32)
            if c_done == 0:
                hc = tl.zeros((256,), dtype=tl.int32)
                for c0 in range(0, cnt_star, C_BLK):
                    oc = c0 + tl.arange(0, C_BLK)
                    cm = oc < cnt_star
                    cv = tl.load(row_cv_ptr + oc, mask=cm, other=0).to(tl.uint32)
                    act = cm if p == 0 else (cm & ((cv >> hi_shift) == (prefix20 >> hi_shift)))
                    dg = ((cv >> shift) & dmask).to(tl.int32)
                    hc += tl.histogram(dg, 256, mask=act)
                tc = tl.sum(hc, axis=0)
                lec = tl.cumsum(hc, axis=0)
                gtc = tc - lec
                gec = gtc + hc
                is_sc = (gtc < c_rem) & (gec >= c_rem)
                bsc = tl.sum(tl.where(is_sc, bins, 0), axis=0)
                gtsc = tl.sum(tl.where(is_sc, gtc, 0), axis=0)
                cntsc = tl.sum(tl.where(is_sc, hc, 0), axis=0)
                c_gt_tot = c_gt_tot + gtsc
                c_rem = c_rem - gtsc
                prefix20 = prefix20 | (bsc.to(tl.uint32) << shift)
                if c_rem == cntsc:
                    thresh20 = prefix20
                    ge_mode20 = tl.full((), 1, dtype=tl.int32)
                    c_gt_tot = rem
                    eq_rem20 = tl.zeros((), dtype=tl.int32)
                    c_done = tl.full((), 1, dtype=tl.int32)
                elif p == 2:
                    thresh20 = prefix20
                    eq_rem20 = c_rem
                    c_done = tl.full((), 1, dtype=tl.int32)

        o_gt_cur = gt_star
        o_eq_cur = gt_star + c_gt_tot
        eq_left = eq_rem20
        for c0 in range(0, cnt_star, C_BLK):
            oc = c0 + tl.arange(0, C_BLK)
            cm = oc < cnt_star
            cv = tl.load(row_cv_ptr + oc, mask=cm, other=0).to(tl.uint32)
            ci = tl.load(row_ci_ptr + oc, mask=cm, other=0)

            is_g = cm & tl.where(ge_mode20 != 0, cv >= thresh20, cv > thresh20)
            ng = tl.sum(is_g.to(tl.int32), axis=0)
            if ng > 0:
                pg = o_gt_cur + tl.cumsum(is_g.to(tl.int32), axis=0) - 1
                vg = ci.to(tl.int16) if BLK_IS_U16 else ci
                tl.store(row_o_ptr + pg * o_sk, vg, mask=is_g)
                o_gt_cur = o_gt_cur + ng

            if eq_left > 0:
                is_e = cm & (cv == thresh20)
                re = tl.cumsum(is_e.to(tl.int32), axis=0) - 1
                te = is_e & (re < eq_left)
                nt = tl.sum(te.to(tl.int32), axis=0)
                if nt > 0:
                    ve = ci.to(tl.int16) if BLK_IS_U16 else ci
                    tl.store(row_o_ptr + (o_eq_cur + re) * o_sk, ve, mask=te)
                    o_eq_cur = o_eq_cur + nt
                    eq_left = eq_left - nt
        return

    # General fallback (bin 0, bin 249, or cnt_star > CAND_CAP): exact 4-pass 256-bin radix
    prefix = tl.zeros((), dtype=tl.uint32)
    f_rem = k_take_i32
    f_gt = tl.zeros((), dtype=tl.int32)
    thresh = tl.zeros((), dtype=tl.uint32)
    ge_mode = tl.zeros((), dtype=tl.int32)
    eq_rem = tl.zeros((), dtype=tl.int32)
    done = tl.zeros((), dtype=tl.int32)
    for p in tl.static_range(0, 4):
        shift = 24 - 8 * p
        if done == 0:
            hf = tl.zeros((256,), dtype=tl.int32)
            for n0 in range(0, n_lim, BLOCK_N):
                offs_n = n0 + tl.arange(0, BLOCK_N)
                n_mask = offs_n < n_lim
                x = tl.load(row_s_ptr + offs_n * s_sn, mask=n_mask, other=-float("inf"))
                x = x + 0.0
                u = x.to(tl.uint32, bitcast=True)
                act = n_mask & (u <= max_valid_u32)
                if p > 0:
                    hi_s = shift + 8
                    act = act & ((u >> hi_s) == (prefix >> hi_s))
                dg = ((u >> shift) & mask_ff).to(tl.int32)
                hf += tl.histogram(dg, 256, mask=act)
            tf = tl.sum(hf, axis=0)
            lef = tl.cumsum(hf, axis=0)
            gtf = tf - lef
            gef = gtf + hf
            is_sf = (gtf < f_rem) & (gef >= f_rem)
            bsf = tl.sum(tl.where(is_sf, bins, 0), axis=0)
            gtsf = tl.sum(tl.where(is_sf, gtf, 0), axis=0)
            cntsf = tl.sum(tl.where(is_sf, hf, 0), axis=0)
            f_gt = f_gt + gtsf
            f_rem = f_rem - gtsf
            prefix = prefix | (bsf.to(tl.uint32) << shift)
            if f_rem == cntsf:
                thresh = prefix
                ge_mode = tl.full((), 1, dtype=tl.int32)
                f_gt = k_take_i32
                eq_rem = tl.zeros((), dtype=tl.int32)
                done = tl.full((), 1, dtype=tl.int32)
            elif p == 3:
                thresh = prefix
                eq_rem = f_rem
                done = tl.full((), 1, dtype=tl.int32)

    gt_cur = tl.zeros((), dtype=tl.int32)
    eq_cur = f_gt
    eq_left = eq_rem
    for n0 in range(0, n_lim, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        n_mask = offs_n < n_lim
        x = tl.load(row_s_ptr + offs_n * s_sn, mask=n_mask, other=-float("inf"))
        x = x + 0.0
        u = x.to(tl.uint32, bitcast=True)
        valid = n_mask & (u <= max_valid_u32)

        is_gt = valid & tl.where(ge_mode != 0, u >= thresh, u > thresh)
        n_gt = tl.sum(is_gt.to(tl.int32), axis=0)
        if n_gt > 0:
            pos_gt = gt_cur + tl.cumsum(is_gt.to(tl.int32), axis=0) - 1
            val_gt = offs_n.to(tl.int16) if BLK_IS_U16 else offs_n.to(tl.int32)
            tl.store(row_o_ptr + pos_gt * o_sk, val_gt, mask=is_gt)
            gt_cur = gt_cur + n_gt

        if eq_left > 0:
            is_eq = valid & (u == thresh)
            rank_eq = tl.cumsum(is_eq.to(tl.int32), axis=0) - 1
            take_eq = is_eq & (rank_eq < eq_left)
            n_take = tl.sum(take_eq.to(tl.int32), axis=0)
            if n_take > 0:
                val_eq = offs_n.to(tl.int16) if BLK_IS_U16 else offs_n.to(tl.int32)
                tl.store(row_o_ptr + (eq_cur + rank_eq) * o_sk, val_eq, mask=take_eq)
                eq_cur = eq_cur + n_take
                eq_left = eq_left - n_take


def _run_indexer_scores(
    q_src: Tensor,
    keys: Tensor,
    vis_chunk: Tensor,
    bvalid_doc: Tensor,
    out_scores: Tensor,
    *,
    row_map: Tensor | None = None,
    skip_oob_store: bool = False,
) -> None:
    nq = int(vis_chunk.shape[0])
    h_idx, dim = q_src.shape[1], q_src.shape[2]
    n_keys = keys.shape[0]
    q_bf16 = q_src if q_src.dtype == torch.bfloat16 else q_src.to(torch.bfloat16)
    k_bf16 = keys if keys.dtype == torch.bfloat16 else keys.to(torch.bfloat16)
    if q_src.is_cuda:
        vis_i32 = (
            vis_chunk
            if (vis_chunk.dtype == torch.int32 and vis_chunk.is_contiguous())
            else vis_chunk.to(torch.int32).contiguous()
        )
        bv_u8 = (
            bvalid_doc
            if (bvalid_doc.dtype == torch.uint8 and bvalid_doc.is_contiguous())
            else bvalid_doc.to(torch.uint8).contiguous()
        )
        has_rm = row_map is not None
        rm_arg = row_map if has_rm else vis_i32
        block_q = 64
        block_d = max(16, min(128, _next_pow2(dim)))
        d_tiles = (dim + block_d - 1) // block_d
        if d_tiles == 1:
            block_n = 128
            num_stages = 3
        else:
            block_n = 64
            num_stages = 2
        grid = (triton.cdiv(nq, block_q), triton.cdiv(n_keys, block_n))
        _qsa_indexer_score_kernel[grid](
            q_bf16,
            k_bf16,
            vis_i32,
            bv_u8,
            out_scores,
            rm_arg,
            nq,
            n_keys,
            q_bf16.stride(0),
            q_bf16.stride(1),
            q_bf16.stride(2),
            k_bf16.stride(0),
            k_bf16.stride(1),
            out_scores.stride(0),
            out_scores.stride(1),
            H_IDX=h_idx,
            HEAD_DIM=dim,
            BLOCK_Q=block_q,
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            D_TILES=d_tiles,
            INPUT_PREC="tf32",
            HAS_ROW_MAP=has_rm,
            SKIP_OOB_STORE=bool(skip_oob_store),
            num_warps=4,
            num_stages=num_stages,
        )
        return
    q_c = q_bf16[row_map] if row_map is not None else q_bf16
    sc = torch.einsum("thd,nd->thn", q_c, k_bf16).float()
    sc.relu_()
    sc = sc.sum(dim=1)
    n_ids = torch.arange(n_keys, device=q_src.device)
    valid = (n_ids.unsqueeze(0) < vis_chunk.unsqueeze(1)) & bvalid_doc.unsqueeze(0)
    sc.masked_fill_(~valid, float("-inf"))
    out_scores.copy_(sc)


def _pack_valid_blocks(mask: Tensor, block_ids: Tensor, k_blk: int, out_dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """Pack True positions of ``mask`` [nq, W] valid-first into [nq, k_blk] + n_valid [nq]."""
    nq, w = mask.shape
    n_valid = mask.sum(dim=-1, dtype=torch.int32).clamp_max(k_blk)
    sel_out = torch.zeros((nq, k_blk), dtype=out_dtype, device=mask.device)
    if w == 0 or k_blk == 0:
        return sel_out, n_valid
    if w == 1 or not bool(((~mask[:, :-1]) & mask[:, 1:]).any().item()):
        copy_w = min(w, k_blk)
        sel_out[:, :copy_w] = block_ids[:copy_w].to(out_dtype).unsqueeze(0)
        return sel_out, n_valid
    order = (~mask).to(torch.int8).argsort(dim=-1, stable=True)
    copy_w = min(w, k_blk)
    sel_out[:, :copy_w] = block_ids[order[:, :copy_w]].to(out_dtype)
    return sel_out, n_valid


def _get_indexer_chunk_plan(
    doc_ids: Tensor,
    positions: Tensor,
    visible_i32: Tensor,
    global_qpos: Tensor | None,
    *,
    tokens: int,
    n_docs: int,
    blocks: int,
    compress_ratio: int,
    block_topk: int,
    workspace_bytes: int,
    unpacked_sequence_length: int | None,
    device: torch.device,
) -> _IndexerChunkPlan:
    """Build or reuse a zero-sync, vis-sorted per-doc chunk plan cached by weakref+version."""
    scalar_key = (
        int(tokens),
        int(n_docs),
        int(blocks),
        int(compress_ratio),
        int(block_topk),
        int(workspace_bytes),
        None if unpacked_sequence_length is None else int(unpacked_sequence_length),
        device,
    )
    alive: list[tuple] = []
    hit: _IndexerChunkPlan | None = None
    for entry in _INDEXER_PLAN_CACHE:
        d_sig, p_sig, g_sig, sk, plan = entry
        if d_sig[0]() is not None and p_sig[0]() is not None and (g_sig is None or g_sig[0]() is not None):
            alive.append(entry)
            if (
                hit is None
                and sk == scalar_key
                and _tensor_sig_matches(d_sig, doc_ids)
                and _tensor_sig_matches(p_sig, positions)
                and (
                    (global_qpos is None and g_sig is None)
                    or (global_qpos is not None and g_sig is not None and _tensor_sig_matches(g_sig, global_qpos))
                )
            ):
                hit = plan
    _INDEXER_PLAN_CACHE[:] = alive[-_MAX_PLAN_CACHE:]
    if hit is not None:
        return hit

    # Single bulk D2H transfer (once per microbatch across all 10 QSA layers).
    vis_cpu = visible_i32.detach().cpu()
    max_vis_global = int(vis_cpu.max().item()) if vis_cpu.numel() > 0 else 0
    all_selected_from_vis = max_vis_global <= block_topk

    small_batches: list[_IndexerSmallBatch] = []
    large_chunks: list[_IndexerLargeChunk] = []
    max_score_elems = 0
    max_large_nq = 0

    if max_vis_global > 0:
        if unpacked_sequence_length is not None:
            s_q = int(unpacked_sequence_length)
            doc_groups: list[tuple[int, Tensor]] = [
                (d, torch.arange(d * s_q, (d + 1) * s_q, dtype=torch.int64)) for d in range(n_docs)
            ]
        else:
            doc_cpu = doc_ids.detach().cpu().reshape(-1)
            uniq_docs = doc_cpu.unique(sorted=True).tolist()
            if len(uniq_docs) == 1:
                doc_groups = [(int(uniq_docs[0]), torch.arange(tokens, dtype=torch.int64))]
            else:
                # Vectorized grouping via stable sort on doc_id, then split by doc counts
                order_doc = torch.argsort(doc_cpu, stable=True)
                sorted_doc = doc_cpu[order_doc]
                counts = (
                    torch.bincount(sorted_doc.to(torch.int64)).tolist() if (uniq_docs and min(uniq_docs) >= 0) else []
                )
                doc_groups = []
                offset = 0
                for d_id in uniq_docs:
                    d_i = int(d_id)
                    if d_i < len(counts) and counts[d_i] > 0:
                        cnt = counts[d_i]
                        doc_groups.append((d_i, order_doc[offset : offset + cnt].to(torch.int64)))
                        offset += cnt
                    else:
                        rows_d = torch.nonzero(doc_cpu == d_i, as_tuple=True)[0].to(torch.int64)
                        if rows_d.numel() > 0:
                            doc_groups.append((d_i, rows_d))

        max_ws_floats = max(1, workspace_bytes // 4)
        for d_id, rows_d in doc_groups:
            if rows_d.numel() == 0:
                continue
            v_d = vis_cpu[rows_d]
            # Sort rows within this doc by vis ascending so chunks have tight max_vis (eliminates
            # striped_zigzag early/late stripe mixing) and zero load skew inside each chunk!
            sort_ord = torch.argsort(v_d, stable=True)
            rows_s = rows_d[sort_ord]
            vis_s = v_d[sort_ord]

            # Partition into: vis == 0 (skip), 0 < vis <= block_topk (small), vis > block_topk (large)
            nz_start = int(torch.searchsorted(vis_s, 1, right=False).item())
            if nz_start >= vis_s.numel():
                continue
            lg_start = int(torch.searchsorted(vis_s, block_topk + 1, right=False).item())

            if lg_start > nz_start:
                sm_rows = rows_s[nz_start:lg_start].to(device=device, dtype=torch.int64, non_blocking=True).contiguous()
                sm_vis = vis_s[nz_start:lg_start].to(device=device, dtype=torch.int32, non_blocking=True).contiguous()
                sm_max = int(vis_s[lg_start - 1].item())
                small_batches.append(
                    _IndexerSmallBatch(
                        doc_id=d_id,
                        sel_rows=sm_rows,
                        vis_c=sm_vis,
                        nq=int(sm_rows.numel()),
                        max_vis=sm_max,
                    )
                )

            n_lg = vis_s.numel() - lg_start
            if n_lg > 0:
                vis_lg_list = vis_s[lg_start:].tolist()
                pos = 0
                while pos < n_lg:
                    # Grow chunk dynamically within [_IDX_CHUNK_CAP, workspace_bytes] using tight chunk max_vis
                    hi = min(pos + _IDX_CHUNK_CAP, n_lg)
                    while hi > pos + 1:
                        mv = int(vis_lg_list[hi - 1])
                        stride4 = ((mv + 3) // 4) * 4
                        if (hi - pos) * stride4 <= max_ws_floats:
                            break
                        # Shrink hi directly to fit workspace budget for current mv
                        fit = max(1, max_ws_floats // max(1, stride4))
                        hi = min(hi - 1, pos + fit)
                    mv = int(vis_lg_list[hi - 1])
                    stride4 = ((mv + 3) // 4) * 4
                    nq_c = hi - pos
                    c_rows = (
                        rows_s[lg_start + pos : lg_start + hi]
                        .to(device=device, dtype=torch.int64, non_blocking=True)
                        .contiguous()
                    )
                    c_vis = (
                        vis_s[lg_start + pos : lg_start + hi]
                        .to(device=device, dtype=torch.int32, non_blocking=True)
                        .contiguous()
                    )
                    large_chunks.append(
                        _IndexerLargeChunk(
                            doc_id=d_id,
                            sel_rows=c_rows,
                            vis_c=c_vis,
                            nq=nq_c,
                            max_vis=mv,
                            score_stride=stride4,
                        )
                    )
                    max_score_elems = max(max_score_elems, nq_c * stride4)
                    max_large_nq = max(max_large_nq, nq_c)
                    pos = hi

    plan = _IndexerChunkPlan(
        all_selected_from_vis=all_selected_from_vis,
        small_batches=small_batches,
        large_chunks=large_chunks,
        max_score_elems=max_score_elems,
        max_large_nq=max_large_nq,
    )
    entry = (
        _tensor_cache_sig(doc_ids),
        _tensor_cache_sig(positions),
        _tensor_cache_sig(global_qpos) if global_qpos is not None else None,
        scalar_key,
        plan,
    )
    _INDEXER_PLAN_CACHE.append(entry)
    if len(_INDEXER_PLAN_CACHE) > _MAX_PLAN_CACHE:
        _INDEXER_PLAN_CACHE.pop(0)
    return plan


def build_dense_mask_from_compact(compact: QSACompactSelection) -> Tensor:
    """Materialize [B, S_q, S_kv] boolean attention mask from QSACompactSelection."""
    B, S_q, K_blk = compact.selected_blocks.shape
    S_kv = compact.S_kv
    C = compact.compress_ratio
    dev = compact.selected_blocks.device
    mask = torch.zeros((B, S_q, S_kv), dtype=torch.bool, device=dev)
    off = torch.arange(C, device=dev, dtype=torch.int32)

    if K_blk > 0:
        blk = (
            (compact.selected_blocks.to(torch.int32) & 0xFFFF)
            if compact.blk_is_u16
            else compact.selected_blocks.to(torch.int32)
        )
        valid_b = torch.arange(K_blk, device=dev, dtype=torch.int32).view(1, 1, K_blk) < compact.n_valid_blks.unsqueeze(
            -1
        )
        toks = compact.doc_start.unsqueeze(-1).unsqueeze(-1) + blk.unsqueeze(-1) * C + off.view(1, 1, 1, C)
        toks = toks.reshape(B, S_q, K_blk * C)
        valid_t = (
            valid_b.unsqueeze(-1).expand(B, S_q, K_blk, C).reshape(B, S_q, K_blk * C)
            & (toks >= 0)
            & (toks < S_kv)
            & (toks <= compact.q_pos.unsqueeze(-1))
        )
        safe_toks = toks.clamp(0, max(0, S_kv - 1)).long()
        mask_cnt = torch.zeros((B, S_q, S_kv), dtype=torch.int32, device=dev)
        mask_cnt.scatter_add_(2, safe_toks, valid_t.to(torch.int32))
        mask |= mask_cnt > 0

    tail_toks = compact.tail_base.unsqueeze(-1) + off.view(1, 1, C)
    tail_valid = (
        (compact.tail_base.unsqueeze(-1) >= 0)
        & (tail_toks >= 0)
        & (tail_toks < S_kv)
        & (tail_toks <= compact.q_pos.unsqueeze(-1))
    )
    safe_tail = tail_toks.clamp(0, max(0, S_kv - 1)).long()
    mask.scatter_(2, safe_tail, mask.gather(2, safe_tail) | tail_valid)
    return mask


@torch.no_grad()
def select_document_blocks_compact(
    q: Tensor,
    pooled_keys: Tensor,
    block_valid: Tensor,
    doc_ids: Tensor,
    positions: Tensor,
    *,
    compress_ratio: int,
    block_topk: int,
    workspace_bytes: int = 256 << 20,
    unpacked_sequence_length: int | None = None,
    doc_starts: Tensor | None = None,
    global_qpos: Tensor | None = None,
    kv_seq_len: int | None = None,
    global_max_doc_len: int | None = None,
    use_radix: bool | None = None,
    doc_start_aligned: bool | None = None,
) -> tuple[Tensor, bool]:
    tokens, heads, dim = q.shape
    blocks = pooled_keys.shape[1]
    R = compress_ratio
    device = q.device
    pos_l = positions.long()

    if unpacked_sequence_length is None:
        B = 1
        S_q = tokens
        S_kv = int(kv_seq_len) if kv_seq_len is not None else tokens
        if doc_starts is not None:
            ds_flat = doc_starts.reshape(-1).to(device=device, dtype=torch.int32)
            doc_start_vec = ds_flat if ds_flat.numel() == tokens else ds_flat[doc_ids.long()]
        else:
            doc_start_vec = (torch.arange(tokens, device=device, dtype=torch.long) - pos_l).to(torch.int32)
        q_pos_vec = (
            global_qpos.reshape(tokens).to(device=device, dtype=torch.int32)
            if global_qpos is not None
            else torch.arange(tokens, device=device, dtype=torch.int32)
        )
    else:
        S_q = unpacked_sequence_length
        S_kv = int(kv_seq_len) if kv_seq_len is not None else S_q
        if S_q <= 0 or tokens % S_q != 0 or pooled_keys.shape[0] != tokens // S_q or blocks != S_kv // R:
            raise ValueError("Unpacked QSA metadata does not match the query and pooled-key shapes")
        B = tokens // S_q
        if doc_starts is not None:
            ds_flat = doc_starts.reshape(-1).to(device=device, dtype=torch.int32)
            doc_start_vec = ds_flat if ds_flat.numel() == tokens else ds_flat[doc_ids.long()]
        else:
            doc_start_vec = torch.zeros(tokens, device=device, dtype=torch.int32)
            if doc_start_aligned is None:
                doc_start_aligned = True
        q_pos_vec = (
            global_qpos.reshape(tokens).to(device=device, dtype=torch.int32)
            if global_qpos is not None
            else positions.to(device=device, dtype=torch.int32)
        )

    visible = ((pos_l + 1) // R).clamp(min=0, max=blocks)
    if global_qpos is not None:
        visible = torch.where(q_pos_vec >= 0, visible, torch.zeros_like(visible))
    visible_i32 = visible.to(torch.int32)
    tail_base_vec = doc_start_vec + (((pos_l + 1) // R) * R).to(torch.int32)

    blk_is_u16 = blocks <= 65536
    sel_dtype = torch.int16 if blk_is_u16 else torch.int32
    k_blk = min(block_topk, blocks)
    empty_bits = torch.empty((0, 0), dtype=torch.uint8, device=device)

    if blocks == 0 or k_blk == 0:
        compact = QSACompactSelection(
            selected_blocks=torch.empty((B, S_q, 0), dtype=sel_dtype, device=device),
            n_valid_blks=torch.zeros((B, S_q), dtype=torch.int32, device=device),
            doc_start=doc_start_vec.view(B, S_q).contiguous(),
            tail_base=tail_base_vec.view(B, S_q).contiguous(),
            q_pos=q_pos_vec.view(B, S_q).contiguous(),
            S_kv=S_kv,
            compress_ratio=R,
            blk_is_u16=blk_is_u16,
            doc_start_aligned=doc_start_aligned,
        )
        _QSA_COMPACT_STASH["compact"] = compact
        return empty_bits, True

    if global_max_doc_len is not None:
        all_selected = (global_max_doc_len // R) <= block_topk
        plan: _IndexerChunkPlan | None = None
    elif unpacked_sequence_length is not None:
        all_selected = blocks <= block_topk
        plan = None
    else:
        plan = _get_indexer_chunk_plan(
            doc_ids,
            positions,
            visible_i32,
            global_qpos,
            tokens=tokens,
            n_docs=int(pooled_keys.shape[0]),
            blocks=blocks,
            compress_ratio=R,
            block_topk=block_topk,
            workspace_bytes=workspace_bytes,
            unpacked_sequence_length=unpacked_sequence_length,
            device=device,
        )
        all_selected = plan.all_selected_from_vis

    if all_selected:
        w = min(blocks, block_topk)
        b_ids = torch.arange(w, device=device, dtype=torch.int32)
        mask = (b_ids.unsqueeze(0) < visible.unsqueeze(1)) & block_valid[doc_ids.long(), :w]
        sel_flat, nv_flat = _pack_valid_blocks(mask, b_ids, k_blk, sel_dtype)
        compact = QSACompactSelection(
            selected_blocks=sel_flat.view(B, S_q, k_blk).contiguous(),
            n_valid_blks=nv_flat.view(B, S_q).contiguous(),
            doc_start=doc_start_vec.view(B, S_q).contiguous(),
            tail_base=tail_base_vec.view(B, S_q).contiguous(),
            q_pos=q_pos_vec.view(B, S_q).contiguous(),
            S_kv=S_kv,
            compress_ratio=R,
            blk_is_u16=blk_is_u16,
            doc_start_aligned=doc_start_aligned,
        )
        _QSA_COMPACT_STASH["compact"] = compact
        return empty_bits, True

    if plan is None:
        plan = _get_indexer_chunk_plan(
            doc_ids,
            positions,
            visible_i32,
            global_qpos,
            tokens=tokens,
            n_docs=int(pooled_keys.shape[0]),
            blocks=blocks,
            compress_ratio=R,
            block_topk=block_topk,
            workspace_bytes=workspace_bytes,
            unpacked_sequence_length=unpacked_sequence_length,
            device=device,
        )

    sel_flat = torch.zeros((tokens, k_blk), dtype=sel_dtype, device=device)
    nv_flat = torch.zeros((tokens,), dtype=torch.int32, device=device)
    radix_enabled = _use_radix if use_radix is None else bool(use_radix)
    run_radix = radix_enabled and q.is_cuda
    cuda_ext = _get_qsa_radix_cuda_ext() if run_radix else None

    # 1. Small-vis batches (0 < vis <= block_topk): zero-sync Triton compaction (or CPU/PyTorch fallback).
    for sb in plan.small_batches:
        doc_bv = block_valid[sb.doc_id]
        if q.is_cuda:
            bv_u8 = doc_bv[: sb.max_vis].to(torch.uint8).contiguous()
            _qsa_emit_all_valid_kernel[(sb.nq,)](
                bv_u8,
                sb.vis_c,
                sb.sel_rows,
                sel_flat,
                nv_flat,
                sb.nq,
                sb.max_vis,
                k_blk,
                sel_flat.stride(0),
                sel_flat.stride(1),
                HAS_ROW_MAP=True,
                BLK_IS_U16=blk_is_u16,
                BLOCK_N=1024,
                num_warps=4,
            )
        else:
            b_ids = torch.arange(sb.max_vis, device=device, dtype=torch.int32)
            bv_slice = doc_bv[: sb.max_vis]
            mask = (b_ids.unsqueeze(0) < sb.vis_c.to(torch.int64).unsqueeze(1)) & bv_slice.unsqueeze(0)
            sel_c, nv_c = _pack_valid_blocks(mask, b_ids, k_blk, sel_dtype)
            sel_flat[sb.sel_rows] = sel_c
            nv_flat[sb.sel_rows] = nv_c

    # 2. Large-vis chunks (vis > block_topk): fused-rowmap score + vectorized CUDA (or Triton) Radix TopK.
    if plan.large_chunks:
        ws_buf = torch.empty((plan.max_score_elems,), dtype=torch.float32, device=device)
        cand_cap = 2048
        cand_val_buf: Tensor | None = None
        cand_idx_buf: Tensor | None = None
        if run_radix:
            cand_val_buf = torch.empty((plan.max_large_nq * cand_cap,), dtype=torch.int32, device=device)
            cand_idx_buf = torch.empty((plan.max_large_nq * cand_cap,), dtype=torch.int32, device=device)

        q_bf16 = q if q.dtype == torch.bfloat16 else q.to(torch.bfloat16)

        for lc in plan.large_chunks:
            doc_keys = pooled_keys[lc.doc_id]
            doc_bv = block_valid[lc.doc_id]
            scores_full = ws_buf[: lc.nq * lc.score_stride].view(lc.nq, lc.score_stride)
            scores = scores_full[:, : lc.max_vis]
            bv_slice = doc_bv[: lc.max_vis]

            _run_indexer_scores(
                q_bf16,
                doc_keys[: lc.max_vis],
                lc.vis_c,
                bv_slice,
                scores,
                row_map=lc.sel_rows,
                skip_oob_store=run_radix,
            )

            k_take = min(block_topk, lc.max_vis)
            if run_radix:
                assert cand_val_buf is not None and cand_idx_buf is not None
                cand_v = cand_val_buf[: lc.nq * cand_cap].view(lc.nq, cand_cap)
                cand_i = cand_idx_buf[: lc.nq * cand_cap].view(lc.nq, cand_cap)
                if cuda_ext is not None:
                    cuda_ext.qsa_radix_topk_cuda(
                        scores,
                        lc.vis_c,
                        sel_flat,
                        nv_flat,
                        cand_v,
                        cand_i,
                        lc.sel_rows,
                        lc.max_vis,
                        k_take,
                        cand_cap,
                        True,
                        blk_is_u16,
                        True,
                    )
                else:
                    _qsa_radix_topk_kernel[(lc.nq,)](
                        scores,
                        sel_flat,
                        nv_flat,
                        cand_v,
                        cand_i,
                        lc.sel_rows,
                        lc.max_vis,
                        k_take,
                        cand_cap,
                        scores.stride(0),
                        scores.stride(1),
                        sel_flat.stride(0),
                        sel_flat.stride(1),
                        cand_v.stride(0),
                        HAS_ROW_MAP=True,
                        BLK_IS_U16=blk_is_u16,
                        BLOCK_N=2048,
                        vis_ptr=lc.vis_c,
                        HAS_VIS=True,
                        num_warps=4,
                    )
            else:
                vals, sel_idx = torch.topk(scores, k=k_take, dim=-1, sorted=True)
                keep = torch.isfinite(vals)
                nv_c = keep.sum(dim=-1, dtype=torch.int32)
                sel_cast = sel_idx.masked_fill(~keep, 0).to(sel_dtype)
                sel_flat[lc.sel_rows, :k_take] = sel_cast
                nv_flat[lc.sel_rows] = nv_c

    compact = QSACompactSelection(
        selected_blocks=sel_flat.view(B, S_q, k_blk).contiguous(),
        n_valid_blks=nv_flat.view(B, S_q).contiguous(),
        doc_start=doc_start_vec.view(B, S_q).contiguous(),
        tail_base=tail_base_vec.view(B, S_q).contiguous(),
        q_pos=q_pos_vec.view(B, S_q).contiguous(),
        S_kv=S_kv,
        compress_ratio=R,
        blk_is_u16=blk_is_u16,
        doc_start_aligned=doc_start_aligned,
    )
    _QSA_COMPACT_STASH["compact"] = compact
    return empty_bits, False


def apply_qsa_indexer(use_radix: bool = True) -> None:
    """Replace select_document_blocks with the compact BF16 + Radix TopK indexer (idempotent, updatable)."""
    global _patched, _use_radix
    _use_radix = bool(use_radix)
    if _patched:
        return
    from megatron.bridge.models.qwen.qwen4_exp.modeling import qsa, qsa_selection

    qsa_selection.select_document_blocks = select_document_blocks_compact
    if hasattr(qsa, "select_document_blocks"):
        qsa.select_document_blocks = select_document_blocks_compact
    _patched = True
    logger.info("[qwen4-qsa-indexer] compact BF16 + Radix TopK indexer wired (use_radix=%s)", _use_radix)
