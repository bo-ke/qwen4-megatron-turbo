"""CP-sharded QSA (KV-only gather), CP-sharded PLE (halo conv), and recompute cache for Qwen4-Exp."""

from __future__ import annotations

import inspect
import logging
import math
import threading
import weakref
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor

from megatron.core.models.common.embeddings import rope_utils as _rope_utils_mod
from megatron.core.packed_seq_params import resolve_cp_group
from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region
from megatron.core.utils import get_pg_rank, get_pg_size

from qwen4_turbo.qwen4.qsa_indexer import _QSA_COMPACT_STASH, build_dense_mask_from_compact

logger = logging.getLogger(__name__)
_patched = False
_cache_recompute = True
_cp_partition_mode = "zigzag"
_custom_cp_patched = False
_DEFAULT_STRIPE_SIZE = 1024

_CKPT_TLS = threading.local()
_THD_META_CACHE: list[tuple[weakref.ref, tuple, "_CPZigzagMeta"]] = []
_SBHD_META_CACHE: dict[tuple, "_CPZigzagMeta"] = {}
_GRID_MAP_CACHE: dict[tuple, tuple[int, ...]] = {}
_STRIPE_PERM_CACHE: dict[tuple, tuple[Tensor, Tensor, int]] = {}
_STRIPE_L2G_CACHE: dict[tuple, Tensor] = {}
_MAX_META_CACHE = 8

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except Exception:  # pragma: no cover
    _HAVE_TRITON = False


def _cache_recompute_enabled() -> bool:
    return _cache_recompute


def _is_contiguous_cp() -> bool:
    return _cp_partition_mode == "contiguous"


def _is_striped_zigzag_cp() -> bool:
    return _cp_partition_mode == "striped_zigzag"


def _uses_custom_cp_runtime() -> bool:
    return _cp_partition_mode in ("contiguous", "striped_zigzag")


def get_ckpt_state():
    """Return current CheckpointFunction TLS state ('fwd'|'bwd', ctx) or None."""
    return getattr(_CKPT_TLS, "state", None)


def _assert_custom_cp_thd(is_thd: bool, cp_size: int, context: str) -> None:
    if cp_size > 1 and _uses_custom_cp_runtime() and not is_thd:
        raise NotImplementedError(
            f"cp_partition_mode={_cp_partition_mode!r} only supports packed THD (qkv_format='thd'); "
            f"unpacked SBHD is unsupported in {context} (tokens/labels/RoPE remain zigzag-sliced). "
            "Use cp_partition_mode='zigzag' for SBHD."
        )


def _resolve_stripe_size(s_full: int, cp_size: int, target_stripe: int = _DEFAULT_STRIPE_SIZE) -> int:
    if s_full <= 0 or s_full % (2 * cp_size) != 0:
        raise ValueError(
            f"striped_zigzag CP requires positive s_full ({s_full}) divisible by 2*cp_size ({2 * cp_size})"
        )
    max_stripe = s_full // (2 * cp_size)
    eff = min(int(target_stripe), max_stripe)
    while eff > 1 and (max_stripe % eff) != 0:
        eff //= 2
    return eff


def get_striped_zigzag_perm(
    s_full: int,
    cp_size: int,
    device: torch.device,
    target_stripe: int = _DEFAULT_STRIPE_SIZE,
) -> tuple[Tensor, Tensor, int]:
    """Return cached (stripe_unperm_i32, stripe_reperm_i32, stripe_size) for zigzag-striped CP.

    Partitions [0, s_full) into n_cycles zigzag cycles of 2*cp_size contiguous stripes of length
    stripe_size: rank r owns stripes (2*c*cp + r) and (2*c*cp + 2*cp - 1 - r) for each cycle c.
    - stripe_unperm[phys_s] = rm_s  (rank-major -> physical order)
    - stripe_reperm[rm_s]   = phys_s (physical -> rank-major order)
    """
    key = (int(s_full), int(cp_size), int(target_stripe), device)
    cached = _STRIPE_PERM_CACHE.get(key)
    if cached is not None:
        return cached
    eff_stripe = _resolve_stripe_size(s_full, cp_size, target_stripe)
    n_stripes = s_full // eff_stripe
    n_cycles = n_stripes // (2 * cp_size)
    k_per_rank = 2 * n_cycles
    reperm = [0] * n_stripes
    unperm = [0] * n_stripes
    for r in range(cp_size):
        base_rm = r * k_per_rank
        for c in range(n_cycles):
            base_p = c * (2 * cp_size)
            p0 = base_p + r
            p1 = base_p + (2 * cp_size - 1 - r)
            rm0 = base_rm + 2 * c
            rm1 = rm0 + 1
            reperm[rm0] = p0
            reperm[rm1] = p1
            unperm[p0] = rm0
            unperm[p1] = rm1
    stripe_unperm = torch.tensor(unperm, dtype=torch.int32, device=device)
    stripe_reperm = torch.tensor(reperm, dtype=torch.int32, device=device)
    res = (stripe_unperm, stripe_reperm, eff_stripe)
    if len(_STRIPE_PERM_CACHE) >= 32:
        _STRIPE_PERM_CACHE.pop(next(iter(_STRIPE_PERM_CACHE)))
    _STRIPE_PERM_CACHE[key] = res
    return res


def _get_striped_local_to_global(
    s_full: int,
    cp_size: int,
    cp_rank: int,
    device: torch.device,
    target_stripe: int = _DEFAULT_STRIPE_SIZE,
) -> Tensor:
    key = (int(s_full), int(cp_size), int(cp_rank), int(target_stripe), device)
    cached = _STRIPE_L2G_CACHE.get(key)
    if cached is not None:
        return cached
    _, stripe_reperm, eff_stripe = get_striped_zigzag_perm(s_full, cp_size, device, target_stripe)
    k_per_rank = (s_full // eff_stripe) // cp_size
    rank_stripes = stripe_reperm[cp_rank * k_per_rank : (cp_rank + 1) * k_per_rank].to(torch.int64)
    offs = torch.arange(eff_stripe, device=device, dtype=torch.int64)
    l2g = (rank_stripes[:, None] * eff_stripe + offs[None, :]).reshape(-1).contiguous()
    if len(_STRIPE_L2G_CACHE) >= 32:
        _STRIPE_L2G_CACHE.pop(next(iter(_STRIPE_L2G_CACHE)))
    _STRIPE_L2G_CACHE[key] = l2g
    return l2g


def get_custom_cp_partition_indices(
    total_tokens: int,
    cp_size: int,
    cp_rank: int,
    device: torch.device,
) -> Optional[Tensor]:
    """Return CP local->global token indices for custom CP modes, or None for stock zigzag."""
    if cp_size <= 1 or not _uses_custom_cp_runtime():
        return None
    if not (0 <= cp_rank < cp_size):
        raise ValueError(f"cp_rank ({cp_rank}) must be in [0, {cp_size})")
    if total_tokens <= 0:
        raise ValueError(f"custom CP requires total_tokens > 0, got {total_tokens}")
    if _is_contiguous_cp():
        if total_tokens % cp_size != 0:
            raise ValueError(f"contiguous CP requires total_tokens ({total_tokens}) divisible by cp_size ({cp_size})")
        s_local = total_tokens // cp_size
        lo = cp_rank * s_local
        return torch.arange(lo, lo + s_local, device=device, dtype=torch.int64)
    return _get_striped_local_to_global(total_tokens, cp_size, cp_rank, device)


if _HAVE_TRITON:

    @triton.jit
    def _striped_block_permute_kernel(
        src_ptr,
        dst_ptr,
        perm_ptr,
        stripe_elems,
        BLOCK_N: tl.constexpr,
    ):
        dst_s = tl.program_id(0).to(tl.int64)
        n_blk = tl.program_id(1).to(tl.int64)
        src_s = tl.load(perm_ptr + dst_s).to(tl.int64)

        offs = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < stripe_elems
        vals = tl.load(src_ptr + src_s * stripe_elems + offs, mask=mask)
        tl.store(dst_ptr + dst_s * stripe_elems + offs, vals, mask=mask)

    @triton.jit
    def _striped_block_permute_split_kv_kernel(
        src_ptr,
        k_ptr,
        v_ptr,
        perm_ptr,
        stripe_rows,
        ROW_E: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        dst_s = tl.program_id(0).to(tl.int64)
        r_blk = tl.program_id(1).to(tl.int64)
        src_s = tl.load(perm_ptr + dst_s).to(tl.int64)
        r_off = r_blk * BLOCK_R + tl.arange(0, BLOCK_R)
        r_mask = r_off < stripe_rows
        c_off = tl.arange(0, ROW_E)
        src_row = src_s * stripe_rows + r_off
        dst_row = dst_s * stripe_rows + r_off
        k_vals = tl.load(src_ptr + src_row[:, None] * (2 * ROW_E) + c_off[None, :], mask=r_mask[:, None])
        v_vals = tl.load(src_ptr + src_row[:, None] * (2 * ROW_E) + ROW_E + c_off[None, :], mask=r_mask[:, None])
        tl.store(k_ptr + dst_row[:, None] * ROW_E + c_off[None, :], k_vals, mask=r_mask[:, None])
        tl.store(v_ptr + dst_row[:, None] * ROW_E + c_off[None, :], v_vals, mask=r_mask[:, None])

    @triton.jit
    def _striped_block_permute_cat_kv_kernel(
        k_ptr,
        v_ptr,
        dst_ptr,
        perm_ptr,
        stripe_rows,
        ROW_E: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        dst_s = tl.program_id(0).to(tl.int64)
        r_blk = tl.program_id(1).to(tl.int64)
        src_s = tl.load(perm_ptr + dst_s).to(tl.int64)
        r_off = r_blk * BLOCK_R + tl.arange(0, BLOCK_R)
        r_mask = r_off < stripe_rows
        c_off = tl.arange(0, ROW_E)
        src_row = src_s * stripe_rows + r_off
        dst_row = dst_s * stripe_rows + r_off
        k_vals = tl.load(k_ptr + src_row[:, None] * ROW_E + c_off[None, :], mask=r_mask[:, None])
        v_vals = tl.load(v_ptr + src_row[:, None] * ROW_E + c_off[None, :], mask=r_mask[:, None])
        tl.store(dst_ptr + dst_row[:, None] * (2 * ROW_E) + c_off[None, :], k_vals, mask=r_mask[:, None])
        tl.store(dst_ptr + dst_row[:, None] * (2 * ROW_E) + ROW_E + c_off[None, :], v_vals, mask=r_mask[:, None])


def striped_block_permute(x: Tensor, stripe_perm: Tensor, stripe_size: int) -> Tensor:
    """Coalesced 1D-flat block-stripe permutation along dim 0: dst[s] = src[stripe_perm[s]]."""
    x_c = x if x.is_contiguous() else x.contiguous()
    s_full = x_c.shape[0]
    if stripe_size <= 0 or (s_full % stripe_size) != 0:
        raise ValueError(f"striped_block_permute requires s_full ({s_full}) divisible by stripe_size ({stripe_size})")
    n_stripes = s_full // stripe_size
    if stripe_perm.numel() != n_stripes:
        raise ValueError(
            f"striped_block_permute expected stripe_perm.numel() == {n_stripes}, got {stripe_perm.numel()}"
        )
    stripe_elems = x_c.numel() // n_stripes
    if _HAVE_TRITON and x_c.is_cuda and stripe_elems >= 256 and stripe_perm.is_cuda:
        out = torch.empty_like(x_c)
        block_n = 4096
        grid = (n_stripes, triton.cdiv(stripe_elems, block_n))
        _striped_block_permute_kernel[grid](
            x_c,
            out,
            stripe_perm,
            int(stripe_elems),
            BLOCK_N=block_n,
            num_warps=8,
        )
        return out
    return (
        x_c.view(n_stripes, stripe_size, *x_c.shape[1:])
        .index_select(0, stripe_perm.to(torch.int64))
        .reshape_as(x_c)
        .contiguous()
    )


class _StripedBlockPermute(torch.autograd.Function):
    """Differentiable bijective block-stripe permutation along dim 0 (zero atomic backward)."""

    @staticmethod
    def forward(ctx, x: Tensor, stripe_perm: Tensor, inv_stripe_perm: Tensor, stripe_size: int) -> Tensor:
        ctx.save_for_backward(inv_stripe_perm)
        ctx.stripe_size = int(stripe_size)
        return striped_block_permute(x, stripe_perm, ctx.stripe_size)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        if grad_out is None:
            return None, None, None, None
        (inv_stripe_perm,) = ctx.saved_tensors
        return striped_block_permute(grad_out, inv_stripe_perm, ctx.stripe_size), None, None, None


def _get_ckpt_state():
    return getattr(_CKPT_TLS, "state", None)


def _fallback_build_thd_cp_a2a_perm(cu_seqlens: Tensor, cp_size: int, t_global: int) -> tuple[Tensor, Tensor]:
    cu = cu_seqlens.to(dtype=torch.long)
    t_local = t_global // cp_size
    positions = torch.arange(t_global, device=cu.device)
    seq_idx = torch.bucketize(positions, cu[1:], right=True)
    seq_lens = torch.diff(cu)
    halves = seq_lens // (2 * cp_size)
    local_starts = cu[:-1] // cp_size
    global_starts = cu[:-1]
    half_i = halves[seq_idx]
    pos_in_seq = positions - global_starts[seq_idx]
    natural_chunk = pos_in_seq // half_i
    offset = pos_in_seq - natural_chunk * half_i
    lb_chunk = torch.where(natural_chunk < cp_size, 2 * natural_chunk, 4 * cp_size - 2 * natural_chunk - 1)
    rank = lb_chunk // 2
    half_within_rank = lb_chunk - 2 * rank
    k = half_within_rank * half_i + offset
    idx = rank * t_local + local_starts[seq_idx] + k
    inv = torch.empty_like(idx)
    inv[idx] = positions
    return idx, inv


try:
    from megatron.core.ssm.gated_delta_net.common import _build_thd_cp_a2a_perm as _mcore_thd_cp_perm
except Exception:  # pragma: no cover
    _mcore_thd_cp_perm = _fallback_build_thd_cp_a2a_perm


@dataclass
class _CPZigzagMeta:
    is_thd: bool
    s_local: int
    s_full: int
    batch_size: int
    cp_size: int
    cp_rank: int
    idx_unzigzag: Tensor
    idx_rezigzag: Tensor
    local_to_global: Tensor
    doc_local: Tensor
    pos_local: Tensor
    doc_starts_local: Tensor
    global_qpos_local: Tensor
    doc_full: Tensor
    pos_full: Tensor
    max_doc_len: int
    cu_phys: Optional[Tensor] = None
    cu_phys_mod4_aligned: bool = False
    is_contiguous: bool = False
    stripe_size: int = 0
    stripe_unperm: Optional[Tensor] = None
    stripe_reperm: Optional[Tensor] = None
    halo_plans: dict = field(default_factory=dict, repr=False)
    doc_starts_full: Optional[Tensor] = None
    mrope_cache: Optional[tuple] = None
    rope_cache: dict = field(default_factory=dict, repr=False)


def _get_cp_zigzag_meta_from_cu(
    s_local: int,
    batch_size: int,
    cu_orig: Optional[Tensor],
    cp_group,
    device: torch.device,
) -> _CPZigzagMeta:
    cp_size = get_pg_size(cp_group)
    cp_rank = get_pg_rank(cp_group)
    s_full = s_local * cp_size
    mode = _cp_partition_mode
    contiguous = mode == "contiguous"
    striped = mode == "striped_zigzag"

    if cu_orig is not None:
        assert batch_size == 1, "THD packing flattens the batch into a single row"
        key = (s_local, cp_size, cp_rank, device, mode)
        alive = []
        hit = None
        for ref, cached_key, cached_meta in _THD_META_CACHE:
            obj = ref()
            if obj is not None:
                alive.append((ref, cached_key, cached_meta))
                if obj is cu_orig and cached_key == key:
                    hit = cached_meta
        _THD_META_CACHE[:] = alive[-_MAX_META_CACHE:]
        if hit is not None:
            return hit

        cu_phys = cu_orig.to(device=device, dtype=torch.int64)
        positions_full = torch.arange(s_full, device=device, dtype=torch.int64)
        doc_full_1d = torch.bucketize(positions_full, cu_phys[1:], right=True).clamp(0, cu_phys.numel() - 2)
        doc_starts_full = cu_phys[doc_full_1d]
        pos_full_1d = positions_full - doc_starts_full
        max_doc_len = int((cu_phys[1:] - cu_phys[:-1]).max().item())
        cu_phys_mod4_aligned = bool(((cu_phys & 3) == 0).all().item())

        stripe_size = 0
        stripe_unperm = None
        stripe_reperm = None
        if contiguous:
            idx_unzigzag = positions_full
            idx_rezigzag = positions_full
            lo = cp_rank * s_local
            hi = lo + s_local
            local_to_global = positions_full[lo:hi].contiguous()
            doc_local_1d = doc_full_1d[lo:hi].contiguous()
            pos_local_1d = pos_full_1d[lo:hi].contiguous()
            doc_starts_local = doc_starts_full[lo:hi].contiguous()
        elif striped:
            stripe_unperm, stripe_reperm, stripe_size = get_striped_zigzag_perm(s_full, cp_size, device)
            offs = torch.arange(stripe_size, device=device, dtype=torch.int64)
            idx_unzigzag = (stripe_unperm.to(torch.int64)[:, None] * stripe_size + offs[None, :]).reshape(-1)
            idx_rezigzag = (stripe_reperm.to(torch.int64)[:, None] * stripe_size + offs[None, :]).reshape(-1)
            local_to_global = idx_rezigzag[cp_rank * s_local : (cp_rank + 1) * s_local].contiguous()
            doc_local_1d = doc_full_1d.index_select(0, local_to_global)
            pos_local_1d = pos_full_1d.index_select(0, local_to_global)
            doc_starts_local = doc_starts_full.index_select(0, local_to_global)
        else:
            idx_unzigzag, idx_rezigzag = _mcore_thd_cp_perm(cu_phys, cp_size, s_full)
            local_to_global = idx_rezigzag[cp_rank * s_local : (cp_rank + 1) * s_local].contiguous()
            doc_local_1d = doc_full_1d.index_select(0, local_to_global)
            pos_local_1d = pos_full_1d.index_select(0, local_to_global)
            doc_starts_local = doc_starts_full.index_select(0, local_to_global)
        global_qpos_local = doc_starts_local + pos_local_1d

        meta = _CPZigzagMeta(
            is_thd=True,
            s_local=s_local,
            s_full=s_full,
            batch_size=1,
            cp_size=cp_size,
            cp_rank=cp_rank,
            idx_unzigzag=idx_unzigzag,
            idx_rezigzag=idx_rezigzag,
            local_to_global=local_to_global,
            doc_local=doc_local_1d.unsqueeze(0).to(torch.int32),
            pos_local=pos_local_1d.unsqueeze(0).to(torch.int32),
            doc_starts_local=doc_starts_local,
            global_qpos_local=global_qpos_local,
            doc_full=doc_full_1d.unsqueeze(0).to(torch.int32),
            pos_full=pos_full_1d.unsqueeze(0).to(torch.int32),
            max_doc_len=max_doc_len,
            cu_phys=cu_phys,
            cu_phys_mod4_aligned=cu_phys_mod4_aligned,
            is_contiguous=contiguous,
            stripe_size=stripe_size,
            stripe_unperm=stripe_unperm,
            stripe_reperm=stripe_reperm,
        )
        _THD_META_CACHE.append((weakref.ref(cu_orig), key, meta))
        if len(_THD_META_CACHE) > _MAX_META_CACHE:
            _THD_META_CACHE.pop(0)
        return meta

    if cp_size > 1 and (contiguous or striped):
        raise NotImplementedError(
            f"cp_partition_mode={mode!r} only supports packed THD (qkv_format='thd'); "
            "unpacked SBHD is unsupported in QSA/PLE CP metadata. Use cp_partition_mode='zigzag' for SBHD."
        )

    sbhd_key = (s_local, batch_size, cp_size, cp_rank, device, mode)
    cached = _SBHD_META_CACHE.get(sbhd_key)
    if cached is not None:
        return cached

    stripe_size = 0
    stripe_unperm = None
    stripe_reperm = None
    if contiguous:
        positions_full = torch.arange(s_full, device=device, dtype=torch.int64)
        idx_unzigzag = positions_full
        idx_rezigzag = positions_full
        local_to_global = positions_full[cp_rank * s_local : (cp_rank + 1) * s_local].contiguous()
    elif striped:
        stripe_unperm, stripe_reperm, stripe_size = get_striped_zigzag_perm(s_full, cp_size, device)
        offs = torch.arange(stripe_size, device=device, dtype=torch.int64)
        idx_unzigzag = (stripe_unperm.to(torch.int64)[:, None] * stripe_size + offs[None, :]).reshape(-1)
        idx_rezigzag = (stripe_reperm.to(torch.int64)[:, None] * stripe_size + offs[None, :]).reshape(-1)
        local_to_global = idx_rezigzag[cp_rank * s_local : (cp_rank + 1) * s_local].contiguous()
    else:
        cu_sbhd = torch.tensor([0, s_full], device=device, dtype=torch.int64)
        idx_unzigzag, idx_rezigzag = _mcore_thd_cp_perm(cu_sbhd, cp_size, s_full)
        local_to_global = idx_rezigzag[cp_rank * s_local : (cp_rank + 1) * s_local].contiguous()

    doc_full = (
        torch.arange(batch_size, device=device, dtype=torch.int32).unsqueeze(1).expand(batch_size, s_full).contiguous()
    )
    pos_full = (
        torch.arange(s_full, device=device, dtype=torch.int32).unsqueeze(0).expand(batch_size, s_full).contiguous()
    )
    doc_local = (
        torch.arange(batch_size, device=device, dtype=torch.int32).unsqueeze(1).expand(batch_size, s_local).contiguous()
    )
    pos_local = local_to_global.to(torch.int32).unsqueeze(0).expand(batch_size, s_local).contiguous()
    # SBHD indexes key[:, b, :, :] per batch row, so each row starts at offset 0.
    doc_starts_local = torch.zeros(batch_size * s_local, device=device, dtype=torch.int64)
    global_qpos_local = pos_local.reshape(-1).to(torch.int64)

    meta = _CPZigzagMeta(
        is_thd=False,
        s_local=s_local,
        s_full=s_full,
        batch_size=batch_size,
        cp_size=cp_size,
        cp_rank=cp_rank,
        idx_unzigzag=idx_unzigzag,
        idx_rezigzag=idx_rezigzag,
        local_to_global=local_to_global,
        doc_local=doc_local,
        pos_local=pos_local,
        doc_starts_local=doc_starts_local,
        global_qpos_local=global_qpos_local,
        doc_full=doc_full,
        pos_full=pos_full,
        max_doc_len=s_full,
        cu_phys=None,
        cu_phys_mod4_aligned=True,
        is_contiguous=contiguous,
        stripe_size=stripe_size,
        stripe_unperm=stripe_unperm,
        stripe_reperm=stripe_reperm,
    )
    if len(_SBHD_META_CACHE) >= _MAX_META_CACHE:
        _SBHD_META_CACHE.pop(next(iter(_SBHD_META_CACHE)))
    _SBHD_META_CACHE[sbhd_key] = meta
    return meta


def _get_cp_zigzag_meta(
    s_local: int, batch_size: int, packed_seq_params, cp_group, device: torch.device
) -> _CPZigzagMeta:
    cu_orig = None
    if packed_seq_params is not None and packed_seq_params.qkv_format == "thd":
        cu_orig = (
            packed_seq_params.cu_seqlens_q_padded
            if packed_seq_params.cu_seqlens_q_padded is not None
            else packed_seq_params.cu_seqlens_q
        )
    return _get_cp_zigzag_meta_from_cu(s_local, batch_size, cu_orig, cp_group, device)


class _CPGatherUnzigzag(torch.autograd.Function):
    """Differentiable CP all_gather (+ optional un-zigzag or striped block permute) along dim 0."""

    @staticmethod
    def forward(
        ctx,
        x_local: Tensor,
        cp_group,
        idx_unzigzag: Optional[Tensor],
        idx_rezigzag: Optional[Tensor],
        stripe_size: int = 0,
    ) -> Tensor:
        cp_size = cp_group.size()
        s_local = x_local.shape[0]
        x_contig = x_local.contiguous()
        gathered = torch.empty(
            (cp_size * s_local, *x_contig.shape[1:]),
            dtype=x_contig.dtype,
            device=x_contig.device,
        )
        dist.all_gather_into_tensor(gathered, x_contig, group=cp_group)
        ctx.cp_group = cp_group
        ctx.s_local = s_local
        ctx.stripe_size = int(stripe_size)
        ctx.has_perm = idx_rezigzag is not None
        if idx_rezigzag is not None:
            ctx.save_for_backward(idx_rezigzag)
        if idx_unzigzag is None:
            return gathered
        if ctx.stripe_size > 0:
            return striped_block_permute(gathered, idx_unzigzag, ctx.stripe_size)
        return gathered.index_select(0, idx_unzigzag)

    @staticmethod
    def backward(ctx, grad_full: Tensor):
        if grad_full is None:
            return None, None, None, None, None
        if ctx.has_perm:
            (idx_rezigzag,) = ctx.saved_tensors
            if ctx.stripe_size > 0:
                grad_reordered = striped_block_permute(grad_full, idx_rezigzag, ctx.stripe_size)
            else:
                grad_reordered = grad_full.index_select(0, idx_rezigzag).contiguous()
        else:
            grad_reordered = grad_full.contiguous()
        grad_local = torch.empty(
            (ctx.s_local, *grad_reordered.shape[1:]),
            dtype=grad_reordered.dtype,
            device=grad_reordered.device,
        )
        dist.reduce_scatter_tensor(grad_local, grad_reordered, op=dist.ReduceOp.SUM, group=ctx.cp_group)
        return grad_local, None, None, None, None


class _QsaFwdAllGatherBox:
    """Zero-copy coordinator for overlapping QSA KV AllGather behind indexer/RoPE."""

    __slots__ = ("handle", "gathered", "kv_local")

    def __init__(self, handle, gathered: Tensor, kv_local: Tensor):
        self.handle = handle
        self.gathered = gathered
        self.kv_local = kv_local

    def wait(self) -> Tensor:
        if self.handle is not None:
            self.handle.wait()
            self.handle = None
        out = self.gathered
        self.gathered = None
        self.kv_local = None
        return out

    def discard(self) -> None:
        if self.handle is not None:
            self.handle.wait()
            self.handle = None
        self.gathered = None
        self.kv_local = None


def _launch_qsa_kv_allgather(k_local: Tensor, v_local: Tensor, cp_group) -> _QsaFwdAllGatherBox:
    cp_size = cp_group.size()
    s_local = k_local.shape[0]
    s_full = cp_size * s_local
    kv_local = torch.cat([k_local.detach(), v_local.detach()], dim=-2).contiguous()
    gathered = torch.empty((s_full, *kv_local.shape[1:]), dtype=kv_local.dtype, device=kv_local.device)
    handle = dist.all_gather_into_tensor(gathered, kv_local, group=cp_group, async_op=True)
    return _QsaFwdAllGatherBox(handle, gathered, kv_local)


class _CPGatherUnzigzagKV(torch.autograd.Function):
    """Fused CP all_gather + striped block permute + split K/V (contiguous K/V fwd, fused cat+permute bwd)."""

    @staticmethod
    def forward(
        ctx,
        k_local: Tensor,
        v_local: Tensor,
        cp_group,
        idx_unzigzag: Tensor,
        idx_rezigzag: Tensor,
        stripe_size: int,
        ag_box: Optional[_QsaFwdAllGatherBox] = None,
    ) -> tuple[Tensor, Tensor]:
        cp_size = cp_group.size()
        s_local = k_local.shape[0]
        s_full = cp_size * s_local
        if ag_box is not None:
            gathered = ag_box.wait()
        else:
            kv_local = torch.cat([k_local, v_local], dim=-2).contiguous()
            gathered = torch.empty(
                (s_full, *kv_local.shape[1:]),
                dtype=kv_local.dtype,
                device=kv_local.device,
            )
            dist.all_gather_into_tensor(gathered, kv_local, group=cp_group)
            del kv_local
        row_e = k_local.numel() // s_local
        k_full = torch.empty((s_full, *k_local.shape[1:]), dtype=k_local.dtype, device=k_local.device)
        v_full = torch.empty((s_full, *v_local.shape[1:]), dtype=v_local.dtype, device=v_local.device)
        n_stripes = s_full // stripe_size
        block_r = 8
        with torch.cuda.device(k_local.device):
            _striped_block_permute_split_kv_kernel[(n_stripes, triton.cdiv(stripe_size, block_r))](
                gathered,
                k_full,
                v_full,
                idx_unzigzag,
                int(stripe_size),
                ROW_E=int(row_e),
                BLOCK_R=block_r,
                num_warps=8,
            )
        del gathered
        ctx.cp_group = cp_group
        ctx.s_local = s_local
        ctx.s_full = s_full
        ctx.stripe_size = int(stripe_size)
        ctx.row_e = int(row_e)
        ctx.g_k = int(k_local.shape[-2])
        ctx.g_v = int(v_local.shape[-2])
        ctx.kv_tail_shape = tuple(k_local.shape[1:-2]) + (ctx.g_k + ctx.g_v, k_local.shape[-1])
        ctx.k_shape_full = (s_full, *k_local.shape[1:])
        ctx.save_for_backward(idx_rezigzag)
        return k_full, v_full

    @staticmethod
    def backward(ctx, grad_k: Optional[Tensor], grad_v: Optional[Tensor]):
        if grad_k is None and grad_v is None:
            return None, None, None, None, None, None, None
        (idx_rezigzag,) = ctx.saved_tensors
        ref = grad_k if grad_k is not None else grad_v
        gk_c = grad_k.contiguous() if grad_k is not None else torch.zeros(ctx.k_shape_full, dtype=ref.dtype, device=ref.device)
        gv_c = grad_v.contiguous() if grad_v is not None else torch.zeros(ctx.k_shape_full, dtype=ref.dtype, device=ref.device)
        grad_reordered = torch.empty(
            (ctx.s_full, *ctx.kv_tail_shape),
            dtype=ref.dtype,
            device=ref.device,
        )
        n_stripes = ctx.s_full // ctx.stripe_size
        block_r = 8
        with torch.cuda.device(ref.device):
            _striped_block_permute_cat_kv_kernel[(n_stripes, triton.cdiv(ctx.stripe_size, block_r))](
                gk_c,
                gv_c,
                grad_reordered,
                idx_rezigzag,
                ctx.stripe_size,
                ROW_E=ctx.row_e,
                BLOCK_R=block_r,
                num_warps=8,
            )
        grad_local = torch.empty(
            (ctx.s_local, *ctx.kv_tail_shape),
            dtype=ref.dtype,
            device=ref.device,
        )
        dist.reduce_scatter_tensor(grad_local, grad_reordered, op=dist.ReduceOp.SUM, group=ctx.cp_group)
        dk_local, dv_local = torch.split(grad_local, [ctx.g_k, ctx.g_v], dim=-2)
        return dk_local, dv_local, None, None, None, None, None


class _AllToAllHalo(torch.autograd.Function):
    """Differentiable unequal-split all_to_all_single for sparse PLE conv halos."""

    @staticmethod
    def forward(
        ctx,
        group,
        send_buf: Tensor,
        recv_splits: list[int],
        send_splits: list[int],
    ) -> Tensor:
        ctx.group = group
        ctx.recv_splits = recv_splits
        ctx.send_splits = send_splits
        if group.size() == 1:
            return send_buf
        send_contig = send_buf.contiguous()
        recv_buf = send_contig.new_empty((sum(recv_splits), *send_contig.shape[1:]))
        dist.all_to_all_single(
            recv_buf,
            send_contig,
            output_split_sizes=recv_splits,
            input_split_sizes=send_splits,
            group=group,
        )
        return recv_buf

    @staticmethod
    def backward(ctx, grad_recv: Tensor):
        if ctx.group.size() == 1:
            return None, grad_recv, None, None
        grad_contig = grad_recv.contiguous()
        grad_send = grad_contig.new_empty((sum(ctx.send_splits), *grad_contig.shape[1:]))
        dist.all_to_all_single(
            grad_send,
            grad_contig,
            output_split_sizes=ctx.send_splits,
            input_split_sizes=ctx.recv_splits,
            group=ctx.group,
        )
        return None, grad_send, None, None


def _pop_compact_stash():
    compact = _QSA_COMPACT_STASH.get("compact")
    _QSA_COMPACT_STASH["compact"] = None
    return compact


def _call_select_document_blocks(
    select_fn,
    q: Tensor,
    pooled_keys: Tensor,
    block_valid: Tensor,
    doc_ids: Tensor,
    positions: Tensor,
    *,
    compress_ratio: int,
    block_topk: int,
    unpacked_sequence_length: Optional[int],
    doc_starts: Optional[Tensor],
    global_qpos: Optional[Tensor],
    kv_seq_len: Optional[int],
    global_max_doc_len: Optional[int],
    doc_start_aligned: Optional[bool] = None,
):
    params = inspect.signature(select_fn).parameters
    if (
        "kv_seq_len" not in params
        and unpacked_sequence_length is not None
        and kv_seq_len is not None
        and kv_seq_len != unpacked_sequence_length
    ):
        unpacked_sequence_length = None
    kwargs = {
        "compress_ratio": compress_ratio,
        "block_topk": block_topk,
        "unpacked_sequence_length": unpacked_sequence_length,
    }
    if "doc_starts" in params:
        kwargs["doc_starts"] = doc_starts
    if "global_qpos" in params:
        kwargs["global_qpos"] = global_qpos
    if "kv_seq_len" in params:
        kwargs["kv_seq_len"] = kv_seq_len
    if "global_max_doc_len" in params:
        kwargs["global_max_doc_len"] = global_max_doc_len
    if "doc_start_aligned" in params:
        kwargs["doc_start_aligned"] = doc_start_aligned
    return select_fn(q, pooled_keys, block_valid, doc_ids, positions, **kwargs)


def _gather_unzigzag_nograd(
    x_local: Tensor,
    cp_group,
    idx_unzigzag: Optional[Tensor],
    stripe_size: int = 0,
) -> Tensor:
    x_contig = x_local.detach().contiguous()
    gathered = torch.empty(
        (cp_group.size() * x_contig.shape[0], *x_contig.shape[1:]),
        dtype=x_contig.dtype,
        device=x_contig.device,
    )
    dist.all_gather_into_tensor(gathered, x_contig, group=cp_group)
    if idx_unzigzag is None:
        return gathered
    if stripe_size > 0:
        return striped_block_permute(gathered, idx_unzigzag, stripe_size)
    return gathered.index_select(0, idx_unzigzag)


# ------------------------------------------------------------------ PLE CP halo


@dataclass
class _PLEHaloPlan:
    total_edges: int
    send_local_idx: Tensor
    send_splits: list[int]
    recv_splits: list[int]
    tap_pool_idx: tuple[Optional[Tensor], ...]
    tap_valid: tuple[Optional[Tensor], ...]
    fwd_idx: Optional[Tensor] = None
    bwd_idx: Optional[Tensor] = None


if _HAVE_TRITON:

    @triton.jit
    def _ple_conv_gather_mul_sum_kernel(
        src_ptr,
        w_kd_ptr,
        idx_ptr,
        out_ptr,
        S_out,
        B,
        D,
        K: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        r = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        pid_d = tl.program_id(2).to(tl.int64)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        idx_base = idx_ptr + r * K
        bd_stride = B * D
        b_off = b * D
        for k in tl.static_range(0, K):
            src_r = tl.load(idx_base + k).to(tl.int64)
            if src_r >= 0:
                x_val = tl.load(src_ptr + src_r * bd_stride + b_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                w_val = tl.load(w_kd_ptr + k * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                acc += x_val * w_val
        tl.store(out_ptr + r * bd_stride + b_off + d_offs, acc.to(out_ptr.dtype.element_ty), mask=d_mask)

    @triton.jit
    def _ple_conv_dw_partial_kernel(
        x_pool_ptr,
        dy_ptr,
        fwd_idx_ptr,
        part_dw_ptr,
        S_out,
        B,
        D,
        CHUNK_T,
        K: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_s = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        k = tl.program_id(2).to(tl.int64)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        t_start = pid_s * CHUNK_T
        t_end = tl.minimum(t_start + CHUNK_T, S_out)
        bd_stride = B * D

        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for t in range(t_start, t_end):
            src_r = tl.load(fwd_idx_ptr + t * K + k).to(tl.int64)
            if src_r >= 0:
                for b in range(0, B):
                    b_off = b * D
                    dy_val = tl.load(dy_ptr + t * bd_stride + b_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                    x_val = tl.load(x_pool_ptr + src_r * bd_stride + b_off + d_offs, mask=d_mask, other=0.0).to(
                        tl.float32
                    )
                    acc += dy_val * x_val
        tl.store(part_dw_ptr + (pid_s * K + k) * D + d_offs, acc, mask=d_mask)


class _FusedPLEHaloConvFn(torch.autograd.Function):
    """Fused zero-intermediate Triton forward + zero-atomic backward for CP PLE causal dilated conv."""

    @staticmethod
    def forward(ctx, x_pool: Tensor, weight_dk: Tensor, fwd_idx: Tensor, bwd_idx: Tensor, kernel_size: int):
        x_pool_c = x_pool if x_pool.is_contiguous() else x_pool.contiguous()
        w_kd = weight_dk.transpose(0, 1).contiguous()
        s_out = int(fwd_idx.shape[0])
        b_sz = int(x_pool_c.shape[1])
        d_sz = int(x_pool_c.shape[2])
        out = torch.empty((s_out, b_sz, d_sz), dtype=x_pool_c.dtype, device=x_pool_c.device)
        if s_out > 0 and b_sz > 0 and d_sz > 0:
            block_d = min(1024, triton.next_power_of_2(d_sz))
            warps = 8 if block_d >= 512 else 4
            grid = (s_out, b_sz, triton.cdiv(d_sz, block_d))
            with torch.cuda.device(x_pool_c.device):
                _ple_conv_gather_mul_sum_kernel[grid](
                    x_pool_c,
                    w_kd,
                    fwd_idx,
                    out,
                    s_out,
                    b_sz,
                    d_sz,
                    K=kernel_size,
                    BLOCK_D=block_d,
                    num_warps=warps,
                )
        ctx.save_for_backward(x_pool_c, w_kd, fwd_idx, bwd_idx)
        ctx.kernel_size = kernel_size
        ctx.weight_dtype = weight_dk.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x_pool_c, w_kd, fwd_idx, bwd_idx = ctx.saved_tensors
        kernel_size = ctx.kernel_size
        dy_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        s_out, b_sz, d_sz = dy_c.shape
        s_pool = int(x_pool_c.shape[0])

        dx_pool = None
        if ctx.needs_input_grad[0]:
            dx_pool = torch.empty((s_pool, b_sz, d_sz), dtype=x_pool_c.dtype, device=x_pool_c.device)
            if s_pool > 0 and b_sz > 0 and d_sz > 0:
                block_d = min(1024, triton.next_power_of_2(d_sz))
                warps = 8 if block_d >= 512 else 4
                grid = (s_pool, b_sz, triton.cdiv(d_sz, block_d))
                with torch.cuda.device(x_pool_c.device):
                    _ple_conv_gather_mul_sum_kernel[grid](
                        dy_c,
                        w_kd,
                        bwd_idx,
                        dx_pool,
                        s_pool,
                        b_sz,
                        d_sz,
                        K=kernel_size,
                        BLOCK_D=block_d,
                        num_warps=warps,
                    )

        dw = None
        if ctx.needs_input_grad[1]:
            if s_out > 0 and b_sz > 0 and d_sz > 0:
                block_d = min(256, triton.next_power_of_2(d_sz))
                warps = 4 if block_d >= 128 else 2
                num_splits = min(64, max(1, triton.cdiv(s_out, 128)))
                chunk_t = triton.cdiv(s_out, num_splits)
                part_dw = torch.empty((num_splits, kernel_size, d_sz), dtype=torch.float32, device=x_pool_c.device)
                grid_dw = (num_splits, triton.cdiv(d_sz, block_d), kernel_size)
                with torch.cuda.device(x_pool_c.device):
                    _ple_conv_dw_partial_kernel[grid_dw](
                        x_pool_c,
                        dy_c,
                        fwd_idx,
                        part_dw,
                        s_out,
                        b_sz,
                        d_sz,
                        chunk_t,
                        K=kernel_size,
                        BLOCK_D=block_d,
                        num_warps=warps,
                    )
                dw = part_dw.sum(dim=0).transpose(0, 1).to(ctx.weight_dtype)
            else:
                dw = torch.zeros((d_sz, kernel_size), dtype=ctx.weight_dtype, device=x_pool_c.device)

        return dx_pool, dw, None, None, None


def _resolve_ple_comm_context(ple, cp_group, device: torch.device):
    """Return (comm_group, tp_eff, tp_rank_eff, logical_to_group_tuple)."""
    cp_size = get_pg_size(cp_group)
    use_sp = bool(ple.config.sequence_parallel) and get_pg_size(ple.tp_group) > 1
    if not use_sp:
        return cp_group, 1, 0, tuple(range(cp_size))

    tp_group = ple.tp_group
    tp_size = get_pg_size(tp_group)
    tp_rank = get_pg_rank(tp_group)
    tp_cp_group = getattr(ple, "_ple_tp_cp_group", None)
    if tp_cp_group is None:
        from megatron.core import parallel_state

        tp_cp_group = parallel_state.get_tensor_and_context_parallel_group(check_initialized=False)
    if tp_cp_group is None:
        raise RuntimeError("CP+SP PLE requires pg_collection.tp_cp or initialized tp_cp_group.")

    cache_key = (id(cp_group), id(tp_group), id(tp_cp_group))
    cached = _GRID_MAP_CACHE.get(cache_key)
    if cached is not None:
        return tp_cp_group, tp_size, tp_rank, cached

    try:
        from megatron.core.context_parallel.layout import _get_layout_parallel_context

        ctx = _get_layout_parallel_context(cp_group, True, tp_group, tp_cp_group)
        mapping = ctx.group_rank_by_logical_rank
    except Exception:
        group_size = tp_cp_group.size()
        local_coord = torch.tensor([get_pg_rank(cp_group), tp_rank], dtype=torch.int64, device=device)
        all_coords = torch.empty((group_size, 2), dtype=torch.int64, device=device)
        dist.all_gather_into_tensor(all_coords, local_coord, group=tp_cp_group)
        table = [0] * (cp_size * tp_size)
        for g_rank, (c_r, t_r) in enumerate(all_coords.tolist()):
            table[c_r * tp_size + t_r] = g_rank
        mapping = tuple(table)

    _GRID_MAP_CACHE[cache_key] = mapping
    return tp_cp_group, tp_size, tp_rank, mapping


@torch.no_grad()
def _get_ple_halo_plan(
    meta: _CPZigzagMeta,
    kernel_size: int,
    dilation: int,
    s_sp: int,
    tp_eff: int,
    tp_rank_eff: int,
    logical_to_group: tuple[int, ...],
) -> _PLEHaloPlan:
    plan_key = (kernel_size, dilation, s_sp, tp_eff, tp_rank_eff, logical_to_group)
    cached = meta.halo_plans.get(plan_key)
    if cached is not None:
        return cached

    device = meta.idx_unzigzag.device
    s_full = meta.s_full
    group_size = meta.cp_size * tp_eff
    my_logical = meta.cp_rank * tp_eff + tp_rank_eff

    owner_logical = torch.div(meta.idx_unzigzag, s_sp, rounding_mode="floor")
    owner_local = meta.idx_unzigzag - owner_logical * s_sp
    pos_full_1d = meta.pos_full[0].to(torch.int64)
    l2g = torch.tensor(logical_to_group, dtype=torch.int64, device=device)

    edge_chunks = []
    for tap in range(kernel_size - 1):
        offset = (kernel_size - 1 - tap) * dilation
        if offset <= 0 or offset >= s_full:
            continue
        dst_l = owner_logical[offset:]
        src_l = owner_logical[:-offset]
        need = (pos_full_1d[offset:] >= offset) & (src_l != dst_l)
        if need.any():
            src_g = torch.nonzero(need, as_tuple=False).flatten()
            edge_chunks.append(dst_l[need] * s_full + src_g)

    if edge_chunks:
        edges = torch.unique(torch.cat(edge_chunks, dim=0), sorted=True)
    else:
        edges = torch.empty(0, dtype=torch.int64, device=device)

    total_edges = int(edges.numel())
    if total_edges > 0:
        edge_dst_l = torch.div(edges, s_full, rounding_mode="floor")
        edge_src_g = edges - edge_dst_l * s_full
        edge_src_l = owner_logical.index_select(0, edge_src_g)

        send_mask = edge_src_l == my_logical
        if send_mask.any():
            s_dst_g = l2g.index_select(0, edge_dst_l[send_mask])
            s_src_g = edge_src_g[send_mask]
            s_order = torch.argsort(s_dst_g * s_full + s_src_g)
            s_dst_g = s_dst_g.index_select(0, s_order)
            s_src_g = s_src_g.index_select(0, s_order)
            send_local_idx = owner_local.index_select(0, s_src_g)
            send_splits = torch.bincount(s_dst_g, minlength=group_size).tolist()
        else:
            send_local_idx = torch.empty(0, dtype=torch.int64, device=device)
            send_splits = [0] * group_size

        recv_mask = edge_dst_l == my_logical
        if recv_mask.any():
            r_src_grp = l2g.index_select(0, edge_src_l[recv_mask])
            r_src_g = edge_src_g[recv_mask]
            r_order = torch.argsort(r_src_grp * s_full + r_src_g)
            r_src_grp = r_src_grp.index_select(0, r_order)
            recv_src_g = r_src_g.index_select(0, r_order)
            recv_splits = torch.bincount(r_src_grp, minlength=group_size).tolist()
            recv_g_sorted, recv_sort_perm = torch.sort(recv_src_g)
        else:
            recv_splits = [0] * group_size
            recv_g_sorted = torch.empty(0, dtype=torch.int64, device=device)
            recv_sort_perm = torch.empty(0, dtype=torch.int64, device=device)
    else:
        send_local_idx = torch.empty(0, dtype=torch.int64, device=device)
        send_splits = [0] * group_size
        recv_splits = [0] * group_size
        recv_g_sorted = torch.empty(0, dtype=torch.int64, device=device)
        recv_sort_perm = torch.empty(0, dtype=torch.int64, device=device)

    sp_start = tp_rank_eff * s_sp
    my_global = meta.local_to_global[sp_start : sp_start + s_sp]
    my_pos = pos_full_1d.index_select(0, my_global)

    tap_pool_idx: list[Optional[Tensor]] = []
    tap_valid: list[Optional[Tensor]] = []
    for tap in range(kernel_size):
        offset = (kernel_size - 1 - tap) * dilation
        if offset == 0:
            tap_pool_idx.append(None)
            tap_valid.append(None)
            continue
        valid = my_pos >= offset
        src_g = (my_global - offset).clamp_min(0)
        src_l = owner_logical.index_select(0, src_g)
        is_local = src_l == my_logical
        pool_idx = torch.zeros(s_sp, dtype=torch.int64, device=device)
        local_valid = valid & is_local
        if local_valid.any():
            pool_idx[local_valid] = owner_local.index_select(0, src_g[local_valid])
        remote_valid = valid & (~is_local)
        if remote_valid.any():
            r_pos = torch.searchsorted(recv_g_sorted, src_g[remote_valid])
            pool_idx[remote_valid] = s_sp + recv_sort_perm.index_select(0, r_pos)
        tap_pool_idx.append(pool_idx)
        tap_valid.append(valid)

    n_recv = sum(recv_splits) if total_edges > 0 else 0
    s_pool = s_sp + n_recv
    fwd_idx = torch.full((s_sp, kernel_size), -1, dtype=torch.int32, device=device)
    bwd_idx = torch.full((s_pool, kernel_size), -1, dtype=torch.int32, device=device)
    t_arange = torch.arange(s_sp, dtype=torch.int32, device=device)
    for tap in range(kernel_size):
        p_idx = tap_pool_idx[tap]
        if p_idx is None:
            fwd_idx[:, tap] = t_arange
            bwd_idx[:s_sp, tap] = t_arange
        else:
            valid = tap_valid[tap]
            p_i32 = p_idx.to(torch.int32)
            fwd_idx[:, tap] = torch.where(valid, p_i32, -1)
            if valid.any():
                bwd_idx[p_idx[valid], tap] = t_arange[valid]

    plan = _PLEHaloPlan(
        total_edges=total_edges,
        send_local_idx=send_local_idx,
        send_splits=send_splits,
        recv_splits=recv_splits,
        tap_pool_idx=tuple(tap_pool_idx),
        tap_valid=tuple(tap_valid),
        fwd_idx=fwd_idx,
        bwd_idx=bwd_idx,
    )
    meta.halo_plans[plan_key] = plan
    return plan


def _cp_causal_dilated_conv(ple, x: Tensor, positions: Tensor) -> Tensor:
    del positions
    s_sp = x.shape[0]
    meta = ple._cp_ple_meta
    kernel_size, dilation = ple.conv_kernel_size, ple.conv_dilation
    weight = ple.conv1d.weight.squeeze(1).to(x.dtype)  # [D, K]

    if ple.halo == 0:
        out = torch.zeros_like(x, dtype=torch.float32)
        for tap in range(kernel_size):
            out = out + x.float() * weight[:, tap].float()
        return out.to(x.dtype)

    comm_group, tp_eff, tp_rank_eff, logical_to_group = _resolve_ple_comm_context(ple, ple.cp_group, x.device)
    plan = _get_ple_halo_plan(meta, kernel_size, dilation, s_sp, tp_eff, tp_rank_eff, logical_to_group)

    if plan.total_edges > 0:
        send_buf = x.index_select(0, plan.send_local_idx)
        recv_buf = _AllToAllHalo.apply(comm_group, send_buf, plan.recv_splits, plan.send_splits)
        x_pool = torch.cat([x, recv_buf], dim=0)
    else:
        x_pool = x

    if (
        _HAVE_TRITON
        and x_pool.is_cuda
        and plan.fwd_idx is not None
        and plan.bwd_idx is not None
        and 1 <= kernel_size <= 8
    ):
        return _FusedPLEHaloConvFn.apply(x_pool, weight, plan.fwd_idx, plan.bwd_idx, kernel_size)

    out = torch.zeros_like(x, dtype=torch.float32)
    for tap in range(kernel_size):
        pool_idx = plan.tap_pool_idx[tap]
        if pool_idx is None:
            out = out + x.float() * weight[:, tap].float()
        else:
            src = x_pool.index_select(0, pool_idx)
            valid = plan.tap_valid[tap].view(-1, 1, 1)
            out = out + torch.where(valid, src.float(), 0.0) * weight[:, tap].float()
    return out.to(x.dtype)


def _is_ple_embedding_frozen(ple) -> bool:
    emb = getattr(ple.ple_embedding, "ngram_embedding", None)
    weight = getattr(emb, "weight", None)
    if weight is not None:
        return not weight.requires_grad
    return bool(getattr(ple.config, "ple_freeze_ngram_embeddings", False))


def _lookup_ple_embeddings_cached(ple, dtype: torch.dtype) -> Tensor:
    ckpt_state = _get_ckpt_state()
    frozen = _is_ple_embedding_frozen(ple)
    if ckpt_state is not None and ckpt_state[0] == "bwd" and frozen:
        cached = ckpt_state[1]._ple_emb_cache.pop(ple.layer_number, None)
        if cached is not None:
            return cached
    embeddings = ple.ple_embedding(ple._ngram_ids).to(dtype)
    if ckpt_state is not None and ckpt_state[0] == "fwd" and _cache_recompute_enabled() and frozen:
        ckpt_state[1]._ple_emb_cache[ple.layer_number] = embeddings.detach()
    return embeddings


@torch.no_grad()
def _prepare_ple_cp_deferred(ple) -> None:
    tok_local = getattr(ple, "_cp_token_ids", None)
    if tok_local is None:
        raise RuntimeError("PerLayerEmbedding.prepare() must be called before forward().")
    cp_group = ple.cp_group
    batch_size, s_local = tok_local.shape
    cu_seqlens = ple._cp_cu_seqlens
    meta = _get_cp_zigzag_meta_from_cu(s_local, batch_size, cu_seqlens, cp_group, tok_local.device)

    tok_sb = tok_local.transpose(0, 1).contiguous()
    if getattr(meta, "is_contiguous", False):
        full_tok = _gather_unzigzag_nograd(tok_sb, cp_group, None).transpose(0, 1).contiguous()
    elif getattr(meta, "stripe_size", 0) > 0:
        full_tok = (
            _gather_unzigzag_nograd(tok_sb, cp_group, meta.stripe_unperm, meta.stripe_size).transpose(0, 1).contiguous()
        )
    else:
        full_tok = _gather_unzigzag_nograd(tok_sb, cp_group, meta.idx_unzigzag).transpose(0, 1).contiguous()
    full_ngram_ids = ple.ple_embedding.compute_ngram_ids(full_tok, cu_seqlens)
    if getattr(meta, "is_contiguous", False):
        lo = meta.cp_rank * s_local
        ple._ngram_ids = full_ngram_ids[:, lo : lo + s_local].contiguous()
    else:
        ple._ngram_ids = full_ngram_ids.index_select(1, meta.local_to_global).contiguous()
    ple._position_in_sequence = meta.pos_local.to(torch.long).contiguous()
    ple._cp_ple_meta = meta
    ple._cp_prepared = True


# ------------------------------------------------------------------ patches


def _patch_checkpoint_function() -> None:
    import megatron.core.tensor_parallel.random as tp_random

    ckpt_cls = tp_random.CheckpointFunction
    if getattr(ckpt_cls, "_qwen4_recompute_cache_patched", False):
        return
    orig_fwd = ckpt_cls.forward
    orig_bwd = ckpt_cls.backward

    def _ckpt_forward(ctx, run_function, distribute_saved_activations, *args):
        prev = getattr(_CKPT_TLS, "state", None)
        ctx._qsa_sel_cache = {}
        ctx._qsa_out_cache = {}
        ctx._ple_emb_cache = {}
        ctx._fp8_dense_scales = {}
        ctx._recomp_caches = {}
        _CKPT_TLS.state = ("fwd", ctx)
        try:
            return orig_fwd(ctx, run_function, distribute_saved_activations, *args)
        finally:
            _CKPT_TLS.state = prev

    def _ckpt_backward(ctx, *args):
        prev = getattr(_CKPT_TLS, "state", None)
        _CKPT_TLS.state = ("bwd", ctx)
        try:
            return orig_bwd(ctx, *args)
        finally:
            if hasattr(ctx, "_qsa_sel_cache"):
                ctx._qsa_sel_cache.clear()
            if hasattr(ctx, "_qsa_out_cache"):
                ctx._qsa_out_cache.clear()
            if hasattr(ctx, "_ple_emb_cache"):
                ctx._ple_emb_cache.clear()
            if hasattr(ctx, "_fp8_dense_scales"):
                ctx._fp8_dense_scales.clear()
            if hasattr(ctx, "_recomp_caches"):
                ctx._recomp_caches.clear()
            _CKPT_TLS.state = prev

    ckpt_cls.forward = staticmethod(_ckpt_forward)
    ckpt_cls.backward = staticmethod(_ckpt_backward)
    ckpt_cls._qwen4_recompute_cache_patched = True


_CUSTOM_CP_SKIP_KEYS = {
    "cu_seqlens",
    "cu_seqlens_padded",
    "cu_seqlens_unpadded",
    "cu_seqlens_argmin",
    "cu_seqlens_unpadded_argmin",
    "max_seqlen",
    "cu_seqlens_q",
    "cu_seqlens_kv",
    "cu_seqlens_q_padded",
    "cu_seqlens_kv_padded",
    "max_seqlen_q",
    "max_seqlen_kv",
    "pad_between_seqs",
    "token_count",
    "attention_mask",
}


def partition_packed_batch_for_custom_cp(
    batch: dict[str, Tensor], cp_group: dist.ProcessGroup
) -> dict[str, Tensor]:
    """Slice packed-THD batch tensors along dim 1 using contiguous or striped_zigzag CP."""
    if not _uses_custom_cp_runtime():
        return batch
    cp_size = cp_group.size()
    cp_rank = cp_group.rank()
    if cp_size <= 1:
        return batch
    contiguous = _is_contiguous_cp()
    for key, val in batch.items():
        if val is None or key in _CUSTOM_CP_SKIP_KEYS or not torch.is_tensor(val) or val.dim() < 2:
            continue
        s_full = val.size(1)
        if contiguous:
            if s_full % cp_size != 0:
                raise ValueError(
                    f"contiguous CP requires batch[{key!r}].size(1) ({s_full}) divisible by cp_size ({cp_size})"
                )
            s_local = s_full // cp_size
            lo = cp_rank * s_local
            batch[key] = val[:, lo : lo + s_local].contiguous()
        else:
            l2g = _get_striped_local_to_global(s_full, cp_size, cp_rank, val.device)
            batch[key] = val.index_select(1, l2g).contiguous()
    return batch


def slice_padding_mask_for_custom_cp(
    padding_mask: Tensor, packed_seq_params, cp_group: dist.ProcessGroup
) -> Tensor:
    """Slice a full-sequence ``[B, S_full]`` padding mask using custom CP partitioning."""
    if not _uses_custom_cp_runtime():
        return padding_mask
    cp_size = cp_group.size()
    if cp_size <= 1:
        return padding_mask
    is_thd = packed_seq_params is not None and getattr(packed_seq_params, "qkv_format", None) == "thd"
    _assert_custom_cp_thd(is_thd, cp_size, "slice_padding_mask_for_custom_cp")
    cu = getattr(packed_seq_params, "cu_seqlens_q_padded", None)
    if cu is None:
        cu = getattr(packed_seq_params, "cu_seqlens_q", None)
    if cu is None:
        raise ValueError("packed_seq_params has qkv_format='thd' without cu_seqlens_q")
    total_tokens = padding_mask.size(1)
    if int(cu[-1].item()) != total_tokens:
        return padding_mask
    idx = get_custom_cp_partition_indices(total_tokens, cp_size, cp_group.rank(), padding_mask.device)
    assert idx is not None
    return padding_mask.index_select(1, idx).contiguous()


def _patch_custom_cp_runtime() -> None:
    """Patch THD RoPE for contiguous and striped_zigzag CP modes."""
    global _custom_cp_patched
    if _custom_cp_patched:
        return

    import megatron.bridge.models.qwen.qwen4_exp.modeling.qsa as qsa_mod
    import megatron.core.models.common.embeddings as embeddings_mod
    import megatron.core.models.common.embeddings.rope_utils as rope_utils_mod
    import megatron.core.models.common.embeddings.rotary_pos_embedding as rotary_pos_emb_mod
    import megatron.core.transformer.attention as attention_mod

    orig_apply_rope = rope_utils_mod.apply_rotary_pos_emb

    def _apply_rotary_pos_emb_dispatch(
        t: Tensor,
        freqs: Tensor,
        config,
        cu_seqlens: Optional[Tensor] = None,
        mscale: float = 1.0,
        cp_group=None,
        mla_rotary_interleaved: bool = False,
        inverse: bool = False,
        mla_output_remove_interleaving: bool = False,
        max_seqlen: Optional[int] = None,
    ):
        if _uses_custom_cp_runtime():
            eff_cp = cp_group
            if eff_cp is None:
                from megatron.core import parallel_state

                eff_cp = parallel_state.get_context_parallel_group(check_initialized=False)
            eff_cp_size = get_pg_size(eff_cp)
            if eff_cp_size > 1:
                if cu_seqlens is None:
                    _assert_custom_cp_thd(False, eff_cp_size, "apply_rotary_pos_emb")
                s_local = t.shape[0]
                meta = _get_cp_zigzag_meta_from_cu(s_local, 1, cu_seqlens, eff_cp, t.device)
                if max_seqlen is None:
                    exact_packed = freqs.dim() >= 1 and freqs.size(0) == meta.s_full
                else:
                    exact_packed = freqs.dim() >= 1 and freqs.size(0) > max_seqlen
                cache_key = (tuple(freqs.shape), freqs.dtype, bool(exact_packed))
                cached = meta.rope_cache.get(cache_key)
                if cached is not None and cached[0]() is freqs and cached[1] == freqs._version:
                    freqs_local = cached[2]
                else:
                    pos_1d = meta.local_to_global if exact_packed else meta.pos_local[0].to(torch.int64)
                    freqs_local = freqs.index_select(0, pos_1d.clamp(0, freqs.shape[0] - 1)).contiguous()
                    meta.rope_cache[cache_key] = (weakref.ref(freqs), freqs._version, freqs_local)
                if mla_rotary_interleaved is None:
                    mla_rotary_interleaved = getattr(config, "multi_latent_attention", False)
                use_fused = (
                    getattr(config, "apply_rope_fusion", False)
                    and t.is_cuda
                    and rope_utils_mod.fused_apply_rotary_pos_emb is not None
                    and mscale == 1.0
                    and not inverse
                    and not mla_rotary_interleaved
                    and (getattr(config, "mrope_section", None) is None or freqs_local.shape[1] <= 1)
                )
                if use_fused:
                    return rope_utils_mod.fused_apply_rotary_pos_emb(
                        t.unsqueeze(1), freqs_local, interleaved=config.rotary_interleaved
                    ).squeeze(1)
                return rope_utils_mod._apply_rotary_pos_emb_bshd(
                    t.unsqueeze(1),
                    freqs_local,
                    rotary_interleaved=config.rotary_interleaved,
                    mla_rotary_interleaved=mla_rotary_interleaved,
                    mscale=mscale,
                    inverse=inverse,
                    mla_output_remove_interleaving=mla_output_remove_interleaving,
                ).squeeze(1)
        return orig_apply_rope(
            t,
            freqs,
            config,
            cu_seqlens=cu_seqlens,
            mscale=mscale,
            cp_group=cp_group,
            mla_rotary_interleaved=mla_rotary_interleaved,
            inverse=inverse,
            mla_output_remove_interleaving=mla_output_remove_interleaving,
            max_seqlen=max_seqlen,
        )

    rope_utils_mod.apply_rotary_pos_emb = _apply_rotary_pos_emb_dispatch
    embeddings_mod.apply_rotary_pos_emb = _apply_rotary_pos_emb_dispatch
    rotary_pos_emb_mod.apply_rotary_pos_emb = _apply_rotary_pos_emb_dispatch
    attention_mod.apply_rotary_pos_emb = _apply_rotary_pos_emb_dispatch
    qsa_mod.apply_rotary_pos_emb = _apply_rotary_pos_emb_dispatch

    _custom_cp_patched = True
    logger.info(
        "[qwen4-qsa-cp] installed custom CP packed-batch slicer and THD RoPE dispatcher (mode=%s)",
        _cp_partition_mode,
    )


def apply_qsa_ple_cp(cache_recompute: bool = True, cp_partition_mode: str = "zigzag") -> None:
    """Install CP-sharded QSA, CP-sharded PLE, and recompute caching (idempotent, updatable)."""
    global _patched, _cache_recompute, _cp_partition_mode
    _cache_recompute = bool(cache_recompute)
    _cp_partition_mode = str(cp_partition_mode or "zigzag")
    if _cp_partition_mode not in ("zigzag", "striped_zigzag", "contiguous"):
        raise ValueError(
            f"Unsupported cp_partition_mode={_cp_partition_mode!r}; "
            "expected 'zigzag', 'striped_zigzag', or 'contiguous'."
        )
    if _uses_custom_cp_runtime():
        _patch_custom_cp_runtime()
    if _patched:
        return

    import megatron.bridge.models.qwen.qwen4_exp.modeling.per_layer_embedding as ple_mod
    import megatron.bridge.models.qwen.qwen4_exp.modeling.qsa as qsa
    from megatron.bridge.models.qwen.qwen4_exp.modeling.gated_residual import (
        gated_residual_group_rmsnorm,
    )
    from megatron.bridge.models.qwen.qwen3.modeling.rope import apply_rotary_pos_emb_absolute

    _patch_checkpoint_function()

    # 1) QSAIndexer.__init__: relax cp==1 assertion while preserving pg_collection.cp.
    orig_indexer_init = qsa.QSAIndexer.__init__

    def _indexer_init(self, *args, **kwargs):
        pgc = kwargs.get("pg_collection") if "pg_collection" in kwargs else (args[3] if len(args) > 3 else None)
        if pgc is not None and get_pg_size(pgc.cp) != 1:
            saved = pgc.cp
            pgc.cp = None
            try:
                orig_indexer_init(self, *args, **kwargs)
            finally:
                pgc.cp = saved
        else:
            orig_indexer_init(self, *args, **kwargs)

    qsa.QSAIndexer.__init__ = _indexer_init

    # 2) QwenSparseSelfAttention._can_skip_indexer: account for CP sharding.
    def _can_skip_indexer(self, hidden_states: Tensor, packed_seq_params=None) -> bool:
        if self.config.qsa_force_sparse:
            return False
        sequence_length = hidden_states.shape[0]
        if self.config.sequence_parallel:
            sequence_length *= get_pg_size(self.pg_collection.tp)
        cp_group = resolve_cp_group(self.pg_collection.cp, packed_seq_params)
        sequence_length *= get_pg_size(cp_group)
        limit = self.indexer.block_topk * self.indexer.compress_ratio + self.indexer.compress_ratio - 1
        return 0 < sequence_length <= limit

    qsa.QwenSparseSelfAttention._can_skip_indexer = _can_skip_indexer

    # 3) QSAIndexer.forward: CP-sharded queries, raw_keys-only CP gather, recompute cache.
    def _indexer_forward(self, hidden_states, rotary_pos_emb, packed_seq_params=None):
        ckpt_state = _get_ckpt_state()
        if ckpt_state is not None and ckpt_state[0] == "bwd":
            cached = ckpt_state[1]._qsa_sel_cache.pop(self.layer_number, None)
            if cached is not None:
                return cached

        assert rotary_pos_emb is not None, "QSA requires rotary position embeddings"
        if isinstance(rotary_pos_emb, tuple):
            rotary_pos_emb = rotary_pos_emb[0]
        if self.config.sequence_parallel and get_pg_size(self.pg_collection.tp) > 1:
            hidden_states = gather_from_sequence_parallel_region(hidden_states, group=self.pg_collection.tp)
        is_thd = packed_seq_params is not None and packed_seq_params.qkv_format == "thd"
        s_local, b, _ = hidden_states.shape
        cp_group = resolve_cp_group(self.pg_collection.cp, packed_seq_params)
        cp_size = get_pg_size(cp_group)
        meta = (
            _get_cp_zigzag_meta(s_local, b, packed_seq_params, cp_group, hidden_states.device) if cp_size > 1 else None
        )

        qk, _ = self.index_qk_proj(hidden_states)
        q, raw_keys = torch.split(qk, [self.n_heads * self.head_dim, self.kv_heads * self.head_dim], dim=-1)
        q = self.q_layernorm(q.reshape(s_local, b, self.n_heads, self.head_dim).reshape(-1, self.head_dim))
        q = q.view(s_local, b, self.n_heads, self.head_dim)

        cu_rope = None
        if is_thd:
            assert packed_seq_params is not None
            cu_rope = (
                packed_seq_params.cu_seqlens_q_padded
                if packed_seq_params.cu_seqlens_q_padded is not None
                else packed_seq_params.cu_seqlens_q
            )

        use_mrope = getattr(self.config, "qwen4_mrope", False)
        if use_mrope:
            mrope_q_freqs = rotary_pos_emb
            if (
                meta is not None
                and rotary_pos_emb.shape[0] >= meta.s_full
                and getattr(meta, "local_to_global", None) is not None
            ):
                mrope_q_freqs = rotary_pos_emb.index_select(0, meta.local_to_global)
            elif meta is None and rotary_pos_emb.shape[0] > s_local:
                mrope_q_freqs = rotary_pos_emb[:s_local]
            if is_thd:
                q = apply_rotary_pos_emb_absolute(
                    q.squeeze(1), mrope_q_freqs, self.config, cu_seqlens=cu_rope
                ).unsqueeze(1)
            else:
                q = apply_rotary_pos_emb_absolute(q, mrope_q_freqs, self.config)
        elif is_thd:
            rope_max_q = packed_seq_params.max_seqlen_q
            rope_max_kv = packed_seq_params.max_seqlen_kv
            rope_freqs_max = (
                max(rope_max_q, rope_max_kv)
                if (rope_max_q is not None and rope_max_kv is not None)
                else (rope_max_q if rope_max_q is not None else rope_max_kv)
            )
            q = _rope_utils_mod.apply_rotary_pos_emb(
                q.squeeze(1),
                rotary_pos_emb,
                config=self.config,
                cu_seqlens=cu_rope,
                cp_group=cp_group,
                max_seqlen=rope_freqs_max,
            ).unsqueeze(1)
        else:
            q_freqs = rotary_pos_emb
            if (
                meta is not None
                and rotary_pos_emb.shape[0] >= meta.s_full
                and getattr(meta, "local_to_global", None) is not None
            ):
                q_freqs = rotary_pos_emb.index_select(0, meta.local_to_global)
            elif meta is None and rotary_pos_emb.shape[0] > s_local:
                q_freqs = rotary_pos_emb[:s_local]
            q = _rope_utils_mod.apply_rotary_pos_emb(q, q_freqs, config=self.config, cp_group=cp_group)

        q_flat = q.transpose(0, 1).reshape(b * s_local, self.n_heads, self.head_dim)

        with torch.no_grad():
            if cp_size == 1:
                doc_ids, positions, max_doc_len = qsa._sequence_layout(
                    b, s_local, packed_seq_params, hidden_states.device
                )
                keys_flat = raw_keys.transpose(0, 1).reshape(b * s_local, self.head_dim)
                doc_flat = doc_ids.reshape(-1)
                pos_flat = positions.reshape(-1)
                pooled, block_positions, block_valid = self._pool_keys(
                    keys_flat.detach(), doc_flat, pos_flat, max_doc_len, num_docs=None if is_thd else b
                )
                n_docs, n_blocks_max, D = pooled.shape
                if n_blocks_max > 0:
                    pooled = self.k_layernorm(pooled.reshape(-1, D))
                    if use_mrope:
                        token_freqs = rotary_pos_emb[:s_local].squeeze(2).transpose(0, 1).reshape(b * s_local, -1)
                        if is_thd and cu_rope is not None:
                            doc_starts_m = cu_rope[:n_docs].to(device=pooled.device, dtype=torch.int64)
                        else:
                            doc_starts_m = (
                                torch.arange(n_docs, device=pooled.device, dtype=torch.int64) * s_local
                            )
                        block_indices = (doc_starts_m[:, None] + block_positions).clamp(0, b * s_local - 1)
                        block_freqs = token_freqs[block_indices.reshape(-1)].unsqueeze(1).unsqueeze(1)
                        pooled = self._rope_at_positions(
                            pooled, block_freqs, torch.arange(pooled.shape[0], device=pooled.device)
                        )
                    else:
                        key_pos = block_positions.reshape(-1).clamp(0, rotary_pos_emb.shape[0] - 1)
                        pooled = self._rope_at_positions(pooled, rotary_pos_emb, key_pos)
                    pooled = pooled.view(n_docs, n_blocks_max, D)
                doc_starts_arg = (
                    None if is_thd else torch.zeros(b * s_local, device=hidden_states.device, dtype=torch.int64)
                )
                global_qpos_arg = None if is_thd else pos_flat.to(torch.int64)
                selected_bits, all_selected = _call_select_document_blocks(
                    qsa.select_document_blocks,
                    q_flat.detach(),
                    pooled,
                    block_valid,
                    doc_flat,
                    pos_flat,
                    compress_ratio=self.compress_ratio,
                    block_topk=self.block_topk,
                    unpacked_sequence_length=None if is_thd else s_local,
                    doc_starts=doc_starts_arg,
                    global_qpos=global_qpos_arg,
                    kv_seq_len=b * s_local if is_thd else s_local,
                    global_max_doc_len=max_doc_len,
                )
            else:
                assert meta is not None
                if getattr(meta, "is_contiguous", False):
                    rk_full = _gather_unzigzag_nograd(raw_keys, cp_group, None)
                elif getattr(meta, "stripe_size", 0) > 0:
                    rk_full = _gather_unzigzag_nograd(raw_keys, cp_group, meta.stripe_unperm, meta.stripe_size)
                else:
                    rk_full = _gather_unzigzag_nograd(raw_keys, cp_group, meta.idx_unzigzag)
                after_rk_cb = getattr(self, "_qsa_after_rk_gather_cb", None)
                if after_rk_cb is not None:
                    self._qsa_after_rk_gather_cb = None
                    after_rk_cb()
                rk_full_flat = rk_full.transpose(0, 1).reshape(b * meta.s_full, self.head_dim)
                doc_full_flat = meta.doc_full.reshape(-1)
                pos_full_flat = meta.pos_full.reshape(-1)
                pooled, block_positions, block_valid = self._pool_keys(
                    rk_full_flat,
                    doc_full_flat,
                    pos_full_flat,
                    meta.max_doc_len,
                    num_docs=None if is_thd else b,
                )
                n_docs, n_blocks_max, D = pooled.shape
                if n_blocks_max > 0:
                    pooled = self.k_layernorm(pooled.reshape(-1, D))
                    freqs_for_keys = rotary_pos_emb
                    if (use_mrope or not is_thd) and rotary_pos_emb.shape[0] < meta.s_full:
                        cached = getattr(meta, "mrope_cache", None)
                        if (
                            cached is not None
                            and cached[0]() is rotary_pos_emb
                            and cached[1] == rotary_pos_emb._version
                        ):
                            freqs_for_keys = cached[2]
                        else:
                            if getattr(meta, "is_contiguous", False):
                                freqs_for_keys = _gather_unzigzag_nograd(rotary_pos_emb, cp_group, None)
                            elif getattr(meta, "stripe_size", 0) > 0:
                                freqs_for_keys = _gather_unzigzag_nograd(
                                    rotary_pos_emb, cp_group, meta.stripe_unperm, meta.stripe_size
                                )
                            else:
                                freqs_for_keys = _gather_unzigzag_nograd(rotary_pos_emb, cp_group, meta.idx_unzigzag)
                            meta.mrope_cache = (weakref.ref(rotary_pos_emb), rotary_pos_emb._version, freqs_for_keys)
                    if use_mrope:
                        token_freqs = (
                            freqs_for_keys[: meta.s_full].squeeze(2).transpose(0, 1).reshape(b * meta.s_full, -1)
                        )
                        doc_starts_m = getattr(meta, "doc_starts_full", None)
                        if doc_starts_m is None or doc_starts_m.numel() != n_docs:
                            cu_full = getattr(meta, "cu_phys", None)
                            if is_thd and cu_full is not None:
                                doc_starts_m = cu_full[:n_docs].to(device=pooled.device, dtype=torch.int64)
                            elif not is_thd:
                                doc_starts_m = (
                                    torch.arange(n_docs, device=pooled.device, dtype=torch.int64) * meta.s_full
                                )
                            else:
                                doc_starts_m = torch.nonzero(pos_full_flat == 0, as_tuple=False).flatten()
                            meta.doc_starts_full = doc_starts_m
                        block_indices = (doc_starts_m[:, None] + block_positions).clamp(0, b * meta.s_full - 1)
                        block_freqs = token_freqs[block_indices.reshape(-1)].unsqueeze(1).unsqueeze(1)
                        pooled = self._rope_at_positions(
                            pooled, block_freqs, torch.arange(pooled.shape[0], device=pooled.device)
                        )
                    else:
                        key_pos = block_positions.reshape(-1).clamp(0, freqs_for_keys.shape[0] - 1)
                        pooled = self._rope_at_positions(pooled, freqs_for_keys, key_pos)
                    pooled = pooled.view(n_docs, n_blocks_max, D)
                doc_local_flat = meta.doc_local.reshape(-1)
                pos_local_flat = meta.pos_local.reshape(-1)
                selected_bits, _ = _call_select_document_blocks(
                    qsa.select_document_blocks,
                    q_flat.detach(),
                    pooled,
                    block_valid,
                    doc_local_flat,
                    pos_local_flat,
                    compress_ratio=self.compress_ratio,
                    block_topk=self.block_topk,
                    unpacked_sequence_length=None if is_thd else s_local,
                    doc_starts=meta.doc_starts_local,
                    global_qpos=meta.global_qpos_local,
                    kv_seq_len=meta.s_full,
                    global_max_doc_len=meta.max_doc_len,
                    doc_start_aligned=(
                        getattr(meta, "cu_phys_mod4_aligned", None) if self.compress_ratio == 4 else None
                    ),
                )
                # Global agreement on dense vs sparse prevents CP rank collective mismatch.
                all_selected = bool(n_blocks_max <= self.block_topk)
                doc_ids = meta.doc_local
                positions = meta.pos_local

        nbytes = selected_bits.shape[1]
        selection = qsa.QSASelection(
            doc_ids=doc_ids,
            positions=positions,
            selected_bits=selected_bits.reshape(-1).contiguous(),
            bits_per_row=nbytes,
            bits_per_row_t=torch.tensor(nbytes, device=selected_bits.device, dtype=torch.int64),
            compress_ratio=self.compress_ratio,
            all_selected=all_selected,
        )
        if meta is not None:
            selection._cp_meta = meta
        compact = _pop_compact_stash()
        if compact is not None:
            selection.compact = compact
        if (
            ckpt_state is not None
            and ckpt_state[0] == "fwd"
            and _cache_recompute_enabled()
            and getattr(selection, "compact", None) is not None
        ):
            ckpt_state[1]._qsa_sel_cache[self.layer_number] = selection
        return selection

    qsa.QSAIndexer.forward = _indexer_forward

    # 4) QSACoreAttention: stash cp_group and gather+unzigzag K/V on the sparse CP path.
    orig_core_init = qsa.QSACoreAttention.__init__

    def _core_init(self, *args, **kwargs):
        orig_core_init(self, *args, **kwargs)
        pgc = kwargs.get("pg_collection") if "pg_collection" in kwargs else (args[7] if len(args) > 7 else None)
        self._qsa_cp_group = pgc.cp if pgc is not None else None

    qsa.QSACoreAttention.__init__ = _core_init

    orig_core_fwd = qsa.QSACoreAttention.forward

    def _core_forward(
        self,
        query,
        key,
        value,
        attention_mask,
        attn_mask_type=None,
        attention_bias=None,
        packed_seq_params=None,
    ):
        cp_group = getattr(self, "_qsa_cp_group", None)
        if cp_group is None and packed_seq_params is not None:
            cp_group = getattr(packed_seq_params, "cp_group", None)
        selection = self._selection
        is_sparse = (
            selection is not None
            and not isinstance(selection, qsa._DenseQSASelection)
            and not (selection.all_selected and not self.config.qsa_force_sparse)
        )
        ag_box = getattr(self, "_pending_kv_ag_box", None)
        self._pending_kv_ag_box = None
        if get_pg_size(cp_group) > 1 and is_sparse:
            is_thd = packed_seq_params is not None and packed_seq_params.qkv_format == "thd"
            meta = getattr(selection, "_cp_meta", None)
            if meta is None:
                s_local = key.shape[0]
                b = 1 if is_thd else key.shape[1]
                meta = _get_cp_zigzag_meta(s_local, b, packed_seq_params, cp_group, key.device)
                selection._cp_meta = meta
            if getattr(meta, "is_contiguous", False):
                idx_u, idx_r, st_sz = None, None, 0
            elif getattr(meta, "stripe_size", 0) > 0:
                idx_u, idx_r, st_sz = meta.stripe_unperm, meta.stripe_reperm, meta.stripe_size
            else:
                idx_u, idx_r, st_sz = meta.idx_unzigzag, meta.idx_rezigzag, 0
            if key.shape[-1] == value.shape[-1]:
                row_e = (key.numel() // key.shape[0]) if key.shape[0] > 0 else 0
                if (
                    _HAVE_TRITON
                    and key.is_cuda
                    and key.shape == value.shape
                    and (key.ndim == 3 or (key.ndim == 4 and key.shape[1] == 1))
                    and st_sz > 0
                    and idx_u is not None
                    and idx_r is not None
                    and idx_u.is_cuda
                    and idx_r.is_cuda
                    and row_e > 0
                    and row_e <= 2048
                    and (row_e & (row_e - 1)) == 0
                ):
                    k_full, v_full = _CPGatherUnzigzagKV.apply(key, value, cp_group, idx_u, idx_r, st_sz, ag_box)
                    ag_box = None
                else:
                    if ag_box is not None:
                        ag_box.discard()
                        ag_box = None
                    kv_local = torch.cat([key, value], dim=-2)
                    kv_full = _CPGatherUnzigzag.apply(kv_local, cp_group, idx_u, idx_r, st_sz)
                    k_full, v_full = torch.split(kv_full, [key.shape[-2], value.shape[-2]], dim=-2)
            else:
                if ag_box is not None:
                    ag_box.discard()
                    ag_box = None
                k_full = _CPGatherUnzigzag.apply(key, cp_group, idx_u, idx_r, st_sz)
                v_full = _CPGatherUnzigzag.apply(value, cp_group, idx_u, idx_r, st_sz)
            # Neutralize native PR 2 CPGatherUnzigzag inside orig_core_fwd when running on
            # Megatron-LM main + PR 2 (we already gathered k_full, v_full above).
            had_native_cp = hasattr(self, "_cp_group")
            saved_native_cp = getattr(self, "_cp_group", None)
            fwd_packed = packed_seq_params
            if had_native_cp:
                self._cp_group = None
            if (
                fwd_packed is not None
                and getattr(fwd_packed, "local_cp_size", None) is not None
            ):
                from dataclasses import replace as _dc_replace

                fwd_packed = _dc_replace(fwd_packed, local_cp_size=None, cp_group=None)
            try:
                return orig_core_fwd(
                    self,
                    query,
                    k_full,
                    v_full,
                    attention_mask,
                    attn_mask_type=attn_mask_type,
                    attention_bias=attention_bias,
                    packed_seq_params=fwd_packed,
                )
            finally:
                if had_native_cp:
                    self._cp_group = saved_native_cp
        if ag_box is not None:
            ag_box.discard()
        if get_pg_size(cp_group) > 1 and not is_sparse and _uses_custom_cp_runtime():
            raise RuntimeError(
                f"Dense QSA fallback under cp_partition_mode={_cp_partition_mode!r} with cp_size={get_pg_size(cp_group)} "
                "is unsupported because stock TE CP attention assumes 2-chunk zigzag partitioning; "
                "set qsa_force_sparse=True or cp_partition_mode='zigzag'."
            )
        return orig_core_fwd(
            self,
            query,
            key,
            value,
            attention_mask,
            attn_mask_type=attn_mask_type,
            attention_bias=attention_bias,
            packed_seq_params=packed_seq_params,
        )

    qsa.QSACoreAttention.forward = _core_forward

    # 4b) QwenSparseSelfAttention.forward: overlap 512 MiB KV AllGather behind indexer Radix TopK + Q norm/RoPE.
    from megatron.core.typed_torch import apply_module

    orig_qsa_fwd = qsa.QwenSparseSelfAttention.forward

    def _overlapped_qsa_forward(
        self,
        hidden_states,
        attention_mask,
        key_value_states=None,
        inference_context=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        rotary_pos_cos_sin=None,
        attention_bias=None,
        packed_seq_params=None,
        sequence_len_offset=None,
        *,
        inference_params=None,
    ):
        cp_group = resolve_cp_group(self.pg_collection.cp, packed_seq_params)
        cp_size = get_pg_size(cp_group)
        no_rope = self.config.no_rope_freq[self.layer_number - 1] if self.config.no_rope_freq else False
        kv_row_e = self.num_query_groups_per_partition * self.hidden_size_per_attention_head
        can_overlap = (
            _HAVE_TRITON
            and cp_size > 1
            and _is_striped_zigzag_cp()
            and 0 < kv_row_e <= 2048
            and (kv_row_e & (kv_row_e - 1)) == 0
            and inference_context is None
            and inference_params is None
            and rotary_pos_emb is not None
            and rotary_pos_cos is None
            and rotary_pos_sin is None
            and rotary_pos_cos_sin is None
            and not no_rope
            and not getattr(self.config, "qwen4_mrope", False)
            and not getattr(self.config, "fused_single_qkv_rope", False)
            and not getattr(self.config, "flash_decode", False)
            and not getattr(self.config, "test_mode", False)
            and not getattr(self, "offload_qkv_linear", False)
            and not getattr(self, "offload_core_attention", False)
            and not getattr(self, "checkpoint_core_attention", False)
            and self.config.num_query_groups >= self.world_size
            and packed_seq_params is not None
            and packed_seq_params.qkv_format == "thd"
            and hidden_states.is_cuda
            and hidden_states.shape[1] == 1
            and not self._can_skip_indexer(hidden_states, packed_seq_params)
        )
        if not can_overlap:
            return orig_qsa_fwd(
                self,
                hidden_states,
                attention_mask,
                key_value_states=key_value_states,
                inference_context=inference_context,
                rotary_pos_emb=rotary_pos_emb,
                rotary_pos_cos=rotary_pos_cos,
                rotary_pos_sin=rotary_pos_sin,
                rotary_pos_cos_sin=rotary_pos_cos_sin,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
                sequence_len_offset=sequence_len_offset,
                inference_params=inference_params,
            )

        # 1) Run linear_qkv + zero-copy split + K norm + K RoPE early so KV AllGather can launch ASAP.
        mixed_qkv, _ = apply_module(self.linear_qkv)(hidden_states)
        num_q_per_g = self.config.num_attention_heads // self.config.num_query_groups
        output_gate = bool(self.config.attention_output_gate)
        num_qkv_per_g = (2 * num_q_per_g + 2) if output_gate else (num_q_per_g + 2)
        hn = self.hidden_size_per_attention_head
        mixed_qkv = mixed_qkv.view(
            *mixed_qkv.size()[:-1],
            self.num_query_groups_per_partition,
            num_qkv_per_g * hn,
        )
        if output_gate:
            w_q = num_q_per_g * hn
            query, gate, key, value = torch.split(mixed_qkv, [w_q, w_q, hn, hn], dim=3)
            gate = gate.reshape(*gate.shape[:2], -1, hn)
        else:
            query, key, value = torch.split(mixed_qkv, [num_q_per_g * hn, hn, hn], dim=3)
            gate = None
        query = query.reshape(query.size(0), query.size(1), -1, hn)

        if self.k_layernorm is not None:
            key = apply_module(self.k_layernorm)(key)

        key_thd = key.squeeze(1)
        value_thd = value.squeeze(1)
        q_pos_emb, k_pos_emb = (
            rotary_pos_emb if isinstance(rotary_pos_emb, tuple) else (rotary_pos_emb, rotary_pos_emb)
        )
        cu_q = (
            packed_seq_params.cu_seqlens_q_padded
            if packed_seq_params.cu_seqlens_q_padded is not None
            else packed_seq_params.cu_seqlens_q
        )
        cu_kv = (
            packed_seq_params.cu_seqlens_kv_padded
            if packed_seq_params.cu_seqlens_kv_padded is not None
            else packed_seq_params.cu_seqlens_kv
        )
        rope_max_q = packed_seq_params.max_seqlen_q
        rope_max_kv = packed_seq_params.max_seqlen_kv
        rope_freqs_max = max(rope_max_q, rope_max_kv) if (rope_max_q is not None and rope_max_kv is not None) else None

        if k_pos_emb is not None:
            # Dispatch through _rope_utils_mod so _patch_custom_cp_runtime()'s patched
            # striped_zigzag/contiguous RoPE is used instead of a stale module-load import.
            key_thd = _rope_utils_mod.apply_rotary_pos_emb(
                key_thd,
                k_pos_emb,
                config=self.config,
                cu_seqlens=cu_kv,
                mscale=self._yarn_concentration_factor,
                cp_group=cp_group,
                max_seqlen=rope_freqs_max,
            )

        # 2) Launch 512 MiB KV AllGather asynchronously right after raw_keys AG (fwd) or immediately (recomp).
        ag_box_holder: list[Optional[_QsaFwdAllGatherBox]] = [None]
        ckpt_state = _get_ckpt_state()
        has_cached_sel = (
            ckpt_state is not None
            and ckpt_state[0] == "bwd"
            and self.indexer.layer_number in getattr(ckpt_state[1], "_qsa_sel_cache", {})
        )

        def _start_kv_ag():
            if ag_box_holder[0] is None:
                ag_box_holder[0] = _launch_qsa_kv_allgather(key_thd, value_thd, cp_group)

        try:
            if has_cached_sel:
                _start_kv_ag()
                selection = self.indexer(hidden_states, rotary_pos_emb, packed_seq_params)
            else:
                self.indexer._qsa_after_rk_gather_cb = _start_kv_ag
                try:
                    selection = self.indexer(hidden_states, rotary_pos_emb, packed_seq_params)
                finally:
                    self.indexer._qsa_after_rk_gather_cb = None
                _start_kv_ag()

            # 3) Overlap Q layernorm + Q RoPE behind in-flight KV AllGather.
            if self.q_layernorm is not None:
                query = apply_module(self.q_layernorm)(query)
            query_thd = query.squeeze(1)
            if q_pos_emb is not None:
                # Dispatch through _rope_utils_mod (see K RoPE above).
                query_thd = _rope_utils_mod.apply_rotary_pos_emb(
                    query_thd,
                    q_pos_emb,
                    config=self.config,
                    cu_seqlens=cu_q,
                    mscale=self._yarn_concentration_factor,
                    cp_group=cp_group,
                    max_seqlen=rope_freqs_max,
                )

            self.core_attention.set_selection(selection)
            self.core_attention._pending_kv_ag_box = ag_box_holder[0]
            ag_box_holder[0] = None
            core_attn_extra_kwargs = self._get_core_attention_extra_kwargs(
                hidden_states=hidden_states,
                query=query_thd,
                key=key_thd,
                value=value_thd,
                attention_mask=attention_mask,
                inference_context=None,
                rotary_pos_emb=(q_pos_emb, k_pos_emb),
                rotary_pos_cos=None,
                rotary_pos_sin=None,
                rotary_pos_cos_sin=None,
                attn_mask_type=self.attn_mask_type,
                packed_seq_params=packed_seq_params,
            )
            core_attn_out = apply_module(self.core_attention)(
                query_thd,
                key_thd,
                value_thd,
                attention_mask,
                attn_mask_type=self.attn_mask_type,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
                **core_attn_extra_kwargs,
            )
        finally:
            if ag_box_holder[0] is not None:
                ag_box_holder[0].discard()
                ag_box_holder[0] = None
            pending = getattr(self.core_attention, "_pending_kv_ag_box", None)
            if pending is not None:
                self.core_attention._pending_kv_ag_box = None
                pending.discard()

        core_attn_out = core_attn_out.reshape(core_attn_out.size(0), 1, -1)
        if gate is not None:
            core_attn_out = self._apply_output_gate(core_attn_out, gate)
        return self.forward_post_core_attn(core_attn_out)

    qsa.QwenSparseSelfAttention.forward = _overlapped_qsa_forward

    # Reference dense_masked backend driven directly from QSACompactSelection (works for CP=1 & CP>1).
    orig_dense_masked = qsa.QSACoreAttention._dense_masked_forward

    def _dense_masked_forward(self, query, key, value, selection, is_thd):
        compact = getattr(selection, "compact", None)
        if compact is None:
            return orig_dense_masked(self, query, key, value, selection, is_thd)
        if is_thd:
            q = query.unsqueeze(0).transpose(1, 2)
            k = key.unsqueeze(0).transpose(1, 2)
            v = value.unsqueeze(0).transpose(1, 2)
        else:
            q = query.permute(1, 2, 0, 3)
            k = key.permute(1, 2, 0, 3)
            v = value.permute(1, 2, 0, 3)
        b, hq, s_q, d = q.shape
        mask = build_dense_mask_from_compact(compact)
        rep = hq // k.shape[1]
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.unsqueeze(1), scale=self.softmax_scale)
        if is_thd:
            return out.transpose(1, 2).squeeze(0).reshape(s_q, hq * d)
        return out.permute(2, 0, 1, 3).reshape(s_q, b, hq * d)

    qsa.QSACoreAttention._dense_masked_forward = _dense_masked_forward

    # 5) PerLayerEmbedding: deferred token gather under CP>1, recompute cache, halo conv.
    orig_ple_init = ple_mod.PerLayerEmbedding.__init__

    def _ple_init(self, config, layer_number, *, pg_collection):
        orig_ple_init(self, config, layer_number, pg_collection=pg_collection)
        self._ple_tp_cp_group = getattr(pg_collection, "tp_cp", None)
        self._cp_prepared = False
        self._cp_token_ids = None
        self._cp_cu_seqlens = None
        self._cp_ple_meta = None

    ple_mod.PerLayerEmbedding.__init__ = _ple_init

    orig_prepare = ple_mod.PerLayerEmbedding.prepare

    def _ple_prepare(self, token_ids, cu_seqlens=None):
        if get_pg_size(self.cp_group) > 1:
            self._cp_token_ids = token_ids
            self._cp_cu_seqlens = cu_seqlens
            self._cp_prepared = False
            self._ngram_ids = None
            self._position_in_sequence = None
            self._cp_ple_meta = None
            return
        orig_prepare(self, token_ids, cu_seqlens)

    ple_mod.PerLayerEmbedding.prepare = _ple_prepare

    def _ple_forward(self, hidden_states: Tensor) -> Tensor:
        cp_size = get_pg_size(self.cp_group)
        if cp_size > 1 and not getattr(self, "_cp_prepared", False):
            _prepare_ple_cp_deferred(self)
        if self._ngram_ids is None:
            raise RuntimeError("PerLayerEmbedding.prepare() must be called before forward().")

        s_local, batch_size, hc_hidden_size = hidden_states.shape
        n, C = self.n, self.hidden_size
        dtype = hidden_states.dtype

        embeddings = _lookup_ple_embeddings_cached(self, dtype)
        assert (
            embeddings.shape[0] == s_local
        ), f"PLE embeddings cover {embeddings.shape[0]} tokens but the layer input has {s_local}"
        key = gated_residual_group_rmsnorm(self.key_proj(embeddings), self.norm_key.weight, n, self.norm_eps)
        value = self.value_proj(embeddings)
        query = gated_residual_group_rmsnorm(hidden_states, self.norm_query.weight, n, self.norm_eps)

        gate = (key.view(s_local, batch_size, n, C) * query.view(s_local, batch_size, n, C)).sum(
            dim=-1, keepdim=True
        ) / math.sqrt(C)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_value = (torch.sigmoid(gate) * value.unsqueeze(-2)).to(dtype)
        gated_value = gated_value.view(s_local, batch_size, hc_hidden_size)
        gated_value_normed = gated_residual_group_rmsnorm(gated_value, self.norm_conv.weight, n, self.norm_eps)
        positions = self._local_positions(s_local)
        if cp_size > 1:
            conv_out = _cp_causal_dilated_conv(self, gated_value_normed, positions)
        else:
            conv_out = self._causal_dilated_conv(gated_value_normed, positions)
        return gated_value + F.silu(conv_out)

    ple_mod.PerLayerEmbedding.forward = _ple_forward

    _patched = True
    logger.info(
        "[qwen4-qsa-cp] CP-sharded QSA (KV-only gather) + CP-sharded PLE (halo conv) "
        "+ recompute cache (cache_recompute=%s)",
        _cache_recompute,
    )


apply_qsa_cp = apply_qsa_ple_cp
