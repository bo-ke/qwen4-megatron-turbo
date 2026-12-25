"""Batched Newton-Schulz + foreach elementwise step for GPU-resident TensorParallelMuon.

In MoE models (e.g. 512 experts, EP=8 -> 768 identically shaped expert matrices per rank),
the default OrthogonalizedOptimizer.step runs a Python loop over every 2D parameter:
  - per-param weight decay / momentum lerp_ / nesterov lerp / param add_
  - per-param newton_schulz_tp -> even at TP=1/ETP=1, TE sets partition_dim != None,
    triggering hundreds of no-op single-rank torch.distributed.all_gather calls per step
  - per-param 2D addmm/mm (5 NS steps * 3 GEMMs * 780 params = ~11,700 tiny GEMMs)

This patch preserves exact Muon math, two-step rounding (`orth.mul_(scale).mul_(extra_scale)`),
and recipe semantics (split-QKV, GTP remat, TP>1 modes, custom pre/post update hooks such as
Muon-Hyperball) while:
  1. Leaving TensorParallelMuon.__init__ completely untouched so `inspect.signature` and
     `_kwargs_from_config` reflection remain 100% intact; NS hyperparameters are read once
     from `self.scaled_orthogonalize_fn`'s closure, with automatic fallback to
     `OrthogonalizedOptimizer.step` whenever `scaled_orthogonalize_fn` or `orthogonalize`
     has been customized or deterministic algorithms are enabled.
  2. Skipping no-op single-rank TP all_gather when tp_group size <= 1.
  3. Vectorizing per-group weight decay, momentum EMA, Nesterov lerp, and param updates
     with torch._foreach_* kernels.
  4. Bucketing same-shape 2D matrices into 3D (B, M, N) batches and invoking
     emerging_optimizers' built-in batched_newton_schulz_step (torch.baddbmm).
"""

from __future__ import annotations

from contextlib import contextmanager
import inspect
import logging
from typing import Any, Callable, Iterator, NamedTuple, Optional

import torch

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from megatron.core.optimizer.emerging_optimizers import TensorParallelMuon
from megatron.core.process_groups_config import resolve_gtp_remat_group
from megatron.core.utils import get_pg_rank, get_pg_size, is_emerging_optimizers_min_version


logger = logging.getLogger(__name__)

try:
    from emerging_optimizers import mixin as opt_mixin
    from emerging_optimizers import utils as emerging_utils
    from emerging_optimizers.orthogonalized_optimizers import (
        OrthogonalizedOptimizer,
        get_muon_scale_factor,
    )
    from emerging_optimizers.orthogonalized_optimizers import muon_utils as eo_muon_utils
    from emerging_optimizers.orthogonalized_optimizers.muon_utils import newton_schulz

    _HAVE_BATCHED_NS = hasattr(eo_muon_utils, "batched_newton_schulz_step")
    _HAVE_BATCHED_SYRK = is_emerging_optimizers_min_version("0.5.0a0")
    _HAVE_EO = True
except ImportError:
    opt_mixin = None  # type: ignore[assignment]
    _HAVE_EO = False
    _HAVE_BATCHED_NS = False
    _HAVE_BATCHED_SYRK = False

# Transient memory cap per batched Newton-Schulz chunk (matches CpuOffloadTensorParallelMuon).
MAX_BATCH_BYTES = 2 * 1024**3

_PATCH_APPLIED = False
_ORIG_STEP: Optional[Callable[..., Any]] = None

_EXPECTED_ORTH_QUALNAME = "TensorParallelMuon.__init__.<locals>.scaled_orthogonalize_fn"
_REQUIRED_CLOSURE_KEYS = (
    "coefficient_type",
    "scale_mode",
    "extra_scale_factor",
    "num_ns_steps",
    "use_syrk",
)


class _NSParams(NamedTuple):
    coefficient_type: str
    scale_mode: str
    extra_scale_factor: float
    num_ns_steps: int
    use_syrk: bool


class _BucketMeta(NamedTuple):
    tp_group: Optional[torch.distributed.ProcessGroup]
    partition_dim: Optional[int]
    tp_size: int
    pad_length: int = 0


_NO_TP = _BucketMeta(None, None, 1, 0)


@contextmanager
def unpatched_step() -> Iterator[None]:
    """Temporarily restore upstream TensorParallelMuon.step (for parity tests)."""
    if not _PATCH_APPLIED or _ORIG_STEP is None:
        yield
        return
    from megatron.core.optimizer.emerging_optimizers import TensorParallelMuon

    cur_step = TensorParallelMuon.step
    TensorParallelMuon.step = _ORIG_STEP
    try:
        yield
    finally:
        TensorParallelMuon.step = cur_step


def _resolve_ns_params(opt: TensorParallelMuon) -> Optional[_NSParams]:
    """Read NS hyperparams from `opt.scaled_orthogonalize_fn`'s closure without patching `__init__`.

    Returns None if `scaled_orthogonalize_fn` is not the standard TensorParallelMuon closure,
    signaling the caller to fall back cleanly to `OrthogonalizedOptimizer.step`.
    """
    fn = getattr(opt, "scaled_orthogonalize_fn", None)
    if fn is None:
        return None

    fn_id = id(fn)
    cached = getattr(opt, "_batched_ns_params_cache", None)
    if cached is not None and cached[0] == fn_id:
        return cached[1]

    params: Optional[_NSParams] = None
    if getattr(fn, "__qualname__", "") == _EXPECTED_ORTH_QUALNAME:
        try:
            nonlocals = inspect.getclosurevars(fn).nonlocals
        except TypeError:
            nonlocals = {}
        if all(k in nonlocals for k in _REQUIRED_CLOSURE_KEYS):
            params = _NSParams(
                coefficient_type=nonlocals["coefficient_type"],
                scale_mode=nonlocals["scale_mode"],
                extra_scale_factor=float(nonlocals["extra_scale_factor"]),
                num_ns_steps=int(nonlocals["num_ns_steps"]),
                use_syrk=bool(nonlocals["use_syrk"]),
            )

    opt._batched_ns_params_cache = (fn_id, params)
    return params


def _chunk_size_for_shape(
    m: int,
    n: int,
    meta: _BucketMeta,
    fp32_matmul_prec: str,
    max_bytes: int,
) -> int:
    """Compute max matrices per batched NS call within the transient memory budget."""
    m_full = m * meta.tp_size if meta.partition_dim == 0 else m
    n_full = n * meta.tp_size if meta.partition_dim == 1 else n
    base = m_full * n_full * 4  # fp32 matrix
    min_dim = min(m_full, n_full)
    gram_elem = 2 if fp32_matmul_prec == "medium" else 4
    # Transient buffers: x_batch (fp32) + normalized (fp32) + bf16/output + Gram A & B
    est_per_param = max(1, 3 * base + 2 * min_dim * min_dim * gram_elem)
    return max(1, max_bytes // est_per_param)


def _apply_foreach_weight_decay(
    params: list[torch.Tensor],
    grads: list[torch.Tensor],
    lr: float,
    weight_decay: float,
    weight_decay_method: str,
) -> None:
    if weight_decay == 0.0 or not params:
        return
    if weight_decay_method == "decoupled":
        torch._foreach_add_(params, params, alpha=(-weight_decay * lr))
    elif weight_decay_method == "independent":
        torch._foreach_add_(params, params, alpha=-weight_decay)
    elif weight_decay_method == "l2":
        torch._foreach_add_(grads, params, alpha=weight_decay)
    elif weight_decay_method == "palm":
        torch._foreach_add_(params, params, alpha=(-(weight_decay * lr * lr)))
    else:
        raise ValueError(f"Invalid weight decay method: {weight_decay_method}")


def _update_momentum_and_wd(
    opt: TensorParallelMuon,
    active_params: list[torch.Tensor],
    *,
    lr: Any,
    momentum: Any,
    weight_decay: Any,
    wd_method: str,
    custom_wd: bool,
    scalar_hparams: bool,
) -> list[torch.Tensor]:
    """Vectorized per-(device, dtype) weight decay, momentum EMA, and optional Nesterov lerp."""
    dev_groups: dict[tuple, list[int]] = {}
    for idx, p in enumerate(active_params):
        g = p.grad
        m = opt.state[p]["momentum_buffer"]
        if (
            scalar_hparams
            and not custom_wd
            and p.is_cuda
            and g.is_cuda
            and m.is_cuda
            and p.device == g.device == m.device
            and p.dtype == g.dtype == m.dtype
            and p.shape == g.shape == m.shape
        ):
            key: tuple = (p.device, p.dtype)
        else:
            key = ("fallback", idx)
        dev_groups.setdefault(key, []).append(idx)

    ns_inputs: list[Optional[torch.Tensor]] = [None] * len(active_params)
    for key, indices in dev_groups.items():
        if key[0] == "fallback" or len(indices) == 1:
            for idx in indices:
                p = active_params[idx]
                g = p.grad
                m = opt.state[p]["momentum_buffer"]
                opt._apply_weight_decay_inplace(p, g, lr, weight_decay)
                m.lerp_(g, 1.0 - momentum)
                ns_inputs[idx] = g.lerp(m, momentum) if opt.nesterov else m
        else:
            ps = [active_params[i] for i in indices]
            gs = [p.grad for p in ps]
            ms = [opt.state[p]["momentum_buffer"] for p in ps]
            _apply_foreach_weight_decay(ps, gs, lr, weight_decay, wd_method)
            torch._foreach_lerp_(ms, gs, 1.0 - momentum)
            if opt.nesterov:
                lerped = torch._foreach_lerp(gs, ms, momentum)
                for idx, t in zip(indices, lerped):
                    ns_inputs[idx] = t
            else:
                for idx, m in zip(indices, ms):
                    ns_inputs[idx] = m

    return ns_inputs  # type: ignore[return-value]


def _classify_param_for_batching(
    opt: TensorParallelMuon, p: torch.Tensor, ns_in: torch.Tensor
) -> tuple[Optional[tuple], _BucketMeta]:
    """Return (bucket_key, meta) or (None, _NO_TP) when the param needs single-param fallback."""
    if ns_in.ndim != 2 or ns_in.numel() == 0 or not ns_in.is_cuda or ns_in.dtype != torch.float32:
        return None, _NO_TP
    if opt.split_qkv and opt.is_qkv_fn is not None and opt.is_qkv_fn(p):
        return None, _NO_TP

    is_expert = getattr(p, "expert_tp", False)
    gtp_group = resolve_gtp_remat_group(opt.pg_collection, is_expert) if opt.pg_collection else None
    gtp_size = get_pg_size(gtp_group) if gtp_group is not None else 1
    gtp_active = gtp_size > 1 and getattr(p, "is_gtp_weight_remat", False)

    tp_group = (opt.pg_collection.expt_tp if is_expert else opt.pg_collection.tp) if opt.pg_collection else None
    partition_dim = None if opt.tp_mode == "blockwise" else getattr(p, "partition_dim", None)
    if partition_dim == -1:
        partition_dim = None

    tp_size = get_pg_size(tp_group) if (partition_dim is not None and tp_group is not None) else 1
    if gtp_active:
        if tp_size > 1:
            return None, _NO_TP
        mode = opt.tp_mode
        if mode == "auto":
            if is_expert:
                mode = "duplicated"
            elif hasattr(opt, "_resolve_tp_mode"):
                mode = opt._resolve_tp_mode(p.shape[0] * gtp_size, p.shape[1], gtp_size)
            else:
                return None, _NO_TP
        if mode == "duplicated":
            pad_length = int(getattr(p, "pad_length", 0))
            if 0 <= pad_length < ns_in.shape[0] * gtp_size:
                key = ("gtp_dup", tuple(ns_in.shape), ns_in.device, id(gtp_group), pad_length)
                return key, _BucketMeta(gtp_group, 0, gtp_size, pad_length)
        return None, _NO_TP

    if tp_size > 1:
        if opt.tp_mode == "duplicated" and partition_dim in (0, 1):
            key = ("tp_dup", tuple(ns_in.shape), ns_in.device, id(tp_group), partition_dim)
            return key, _BucketMeta(tp_group, partition_dim, tp_size)
        return None, _NO_TP

    return ("local", tuple(ns_in.shape), ns_in.device), _NO_TP


def _bucket_params(
    opt: TensorParallelMuon,
    active_params: list[torch.Tensor],
    ns_inputs: list[torch.Tensor],
) -> tuple[
    dict[tuple, list[tuple[torch.Tensor, torch.Tensor]]],
    dict[tuple, _BucketMeta],
    list[tuple[torch.Tensor, torch.Tensor]],
]:
    buckets: dict[tuple, list[tuple[torch.Tensor, torch.Tensor]]] = {}
    bucket_meta: dict[tuple, _BucketMeta] = {}
    singles: list[tuple[torch.Tensor, torch.Tensor]] = []

    for p, ns_in in zip(active_params, ns_inputs):
        bkey, bmeta = _classify_param_for_batching(opt, p, ns_in)
        if bkey is None:
            singles.append((p, ns_in))
        else:
            if bkey not in buckets:
                buckets[bkey] = []
                bucket_meta[bkey] = bmeta
            buckets[bkey].append((p, ns_in))
    return buckets, bucket_meta, singles


def _orthogonalize_batch(
    x_batch: torch.Tensor,
    meta: _BucketMeta,
    ns: _NSParams,
) -> torch.Tensor:
    """Run batched Newton-Schulz on a 3D (B, M, N) fp32 tensor and apply Muon scaling."""
    ns_kwargs = {"use_syrk": True} if ns.use_syrk else {}

    if meta.tp_group is not None and meta.partition_dim is not None and meta.tp_size > 1:
        gather_dim = meta.partition_dim + 1
        shards = [torch.empty_like(x_batch) for _ in range(meta.tp_size)]
        torch.distributed.all_gather(shards, x_batch.contiguous(), meta.tp_group)
        global_x = torch.cat(shards, dim=gather_dim)
        del shards
        if meta.pad_length > 0:
            global_x = global_x.narrow(gather_dim, 0, global_x.size(gather_dim) - meta.pad_length).contiguous()
        orth = newton_schulz(
            global_x,
            steps=ns.num_ns_steps,
            coefficient_type=ns.coefficient_type,
            **ns_kwargs,
        )
        m_full, n_full = orth.size(-2), orth.size(-1)
        del global_x
        scale = get_muon_scale_factor(m_full, n_full, mode=ns.scale_mode)
        if meta.pad_length > 0:
            pad_shape = list(orth.shape)
            pad_shape[gather_dim] = meta.pad_length
            orth = torch.cat([orth, orth.new_zeros(pad_shape)], dim=gather_dim)
        orth = orth.chunk(meta.tp_size, dim=gather_dim)[get_pg_rank(meta.tp_group)].contiguous()
        # Two sequential multiplies matching TensorParallelMuon's `orth * scale * extra` rounding.
        orth.mul_(scale).mul_(ns.extra_scale_factor)
        return orth

    orth = newton_schulz(
        x_batch,
        steps=ns.num_ns_steps,
        coefficient_type=ns.coefficient_type,
        **ns_kwargs,
    )
    scale = get_muon_scale_factor(orth.size(-2), orth.size(-1), mode=ns.scale_mode)
    orth.mul_(scale).mul_(ns.extra_scale_factor)
    return orth


def _has_custom_update_hooks(opt: TensorParallelMuon) -> bool:
    return (
        type(opt).pre_weight_update_fn_inplace is not OrthogonalizedOptimizer.pre_weight_update_fn_inplace
        or type(opt).post_weight_update_fn_inplace is not OrthogonalizedOptimizer.post_weight_update_fn_inplace
        or "pre_weight_update_fn_inplace" in opt.__dict__
        or "post_weight_update_fn_inplace" in opt.__dict__
    )


def _has_custom_weight_decay(opt: TensorParallelMuon) -> bool:
    return (
        type(opt)._apply_weight_decay_inplace is not opt_mixin.WeightDecayMixin._apply_weight_decay_inplace
        or "_apply_weight_decay_inplace" in opt.__dict__
    )


def install() -> None:
    global _PATCH_APPLIED, _ORIG_STEP
    if _PATCH_APPLIED:
        return

    if not _HAVE_EO or not _HAVE_BATCHED_NS:
        return

    from megatron.core.optimizer.emerging_optimizers import TensorParallelMuon

    _PATCH_APPLIED = True

    orig_orthogonalize = TensorParallelMuon.orthogonalize
    orig_step = TensorParallelMuon.step
    _ORIG_STEP = orig_step

    def _has_custom_orthogonalize(opt: TensorParallelMuon) -> bool:
        return (
            type(opt).orthogonalize is not orig_orthogonalize
            or "orthogonalize" in opt.__dict__
            or type(opt).scaled_orthogonalize_fn_with_gtp_remat
            is not TensorParallelMuon.scaled_orthogonalize_fn_with_gtp_remat
            or "scaled_orthogonalize_fn_with_gtp_remat" in opt.__dict__
        )

    @torch.no_grad()
    def _patched_step(self, closure: Callable[[], float] | None = None) -> float | None:
        if closure is not None:
            raise ValueError("closure is not supported")

        if torch.are_deterministic_algorithms_enabled() or _has_custom_orthogonalize(self):
            return orig_step(self, closure)

        ns = _resolve_ns_params(self)
        if ns is None or (ns.use_syrk and not _HAVE_BATCHED_SYRK):
            return orig_step(self, closure)

        has_update_hooks = _has_custom_update_hooks(self)
        custom_wd = _has_custom_weight_decay(self)
        wd_method = getattr(self, "weight_decay_method", "l2")
        max_bytes = MAX_BATCH_BYTES

        for group in self.param_groups:
            self._init_group(group)

            active_params = [p for p in group["params"] if p.grad is not None]
            if not active_params:
                continue

            lr = group["lr"]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            group_kwargs = {k: v for k, v in group.items() if k != "params"}
            scalar_hparams = not (
                isinstance(lr, torch.Tensor)
                or isinstance(momentum, torch.Tensor)
                or isinstance(weight_decay, torch.Tensor)
            )

            ns_inputs = _update_momentum_and_wd(
                self,
                active_params,
                lr=lr,
                momentum=momentum,
                weight_decay=weight_decay,
                wd_method=wd_method,
                custom_wd=custom_wd,
                scalar_hparams=scalar_hparams,
            )
            buckets, bucket_meta, singles = _bucket_params(self, active_params, ns_inputs)

            with emerging_utils.fp32_matmul_precision(self.fp32_matmul_prec):
                for bkey, items in buckets.items():
                    if len(items) < 2:
                        singles.extend(items)
                        continue
                    meta = bucket_meta[bkey]
                    m_dim, n_dim = items[0][1].shape
                    chunk_sz = _chunk_size_for_shape(m_dim, n_dim, meta, self.fp32_matmul_prec, max_bytes)
                    if chunk_sz < 2:
                        singles.extend(items)
                        continue

                    for start in range(0, len(items), chunk_sz):
                        chunk = items[start : start + chunk_sz]
                        if len(chunk) == 1:
                            singles.extend(chunk)
                            continue
                        chunk_ps = [p for p, _ in chunk]
                        x_batch = torch.stack([t for _, t in chunk], dim=0)
                        orth_batch = _orthogonalize_batch(x_batch, meta, ns)
                        del x_batch
                        if (
                            not has_update_hooks
                            and scalar_hparams
                            and all(p.is_cuda and p.dtype == orth_batch.dtype for p in chunk_ps)
                        ):
                            torch._foreach_add_(chunk_ps, list(orth_batch.unbind(0)), alpha=-lr)
                        else:
                            for p, upd in zip(chunk_ps, orth_batch.unbind(0)):
                                self.pre_weight_update_fn_inplace(p, upd)
                                p.add_(upd, alpha=-lr)
                                self.post_weight_update_fn_inplace(p)
                        del orth_batch

                for p, ns_in in singles:
                    orth_grad = self.orthogonalize(p, ns_in, **group_kwargs)
                    self.pre_weight_update_fn_inplace(p, orth_grad)
                    p.add_(orth_grad, alpha=-lr)
                    self.post_weight_update_fn_inplace(p)

        return None

    TensorParallelMuon.step = _patched_step

    logger.info("muon_batched_step enabled: batched Newton-Schulz + foreach momentum/update")
