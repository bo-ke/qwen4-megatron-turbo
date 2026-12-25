"""Zero-gather SonicMoE experts backend for Megatron-Core MoE layers.

Model-agnostic: a pre-wrap hook walks the built model, validates every MoELayer against the
surface the QuACK SM90 grouped-GEMM kernels implement, and swaps the experts-slot forward.
When paired with ``dedup_moe_a2a``, passes deduplicated received tokens directly into QuACK's
hardware ``A_idx`` TMA gather — eliminating full-token ``_gather_rows`` expansion in forward,
recompute, and backward as well as temporary ``[TK, H]`` activation buffers.
"""

from __future__ import annotations

import logging
import os
import threading
from itertools import chain
from typing import Any

import torch
import torch.nn.functional as F

from qwen4_turbo.moe.dedup_a2a import (
    DedupSonicMeta,
    fp8_packed_bf16_cols,
    reduce_rows,
    reduce_rows_fp8_pack,
    scatter_1d_bijective,
    unpack_fp8_to_bf16,
)

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except ImportError:
    _HAVE_TRITON = False


logger = logging.getLogger(__name__)

SUPPORTED_DISPATCHERS = ("allgather", "alltoall")

# Dims at or below this are structural (H, I, 2I, E); above it is the token count.
TOKEN_DIM_MIN = 4096
LARGE_TOKEN_BUCKET = 262144

# Cap QuACK's exact-shape plan/call caches under dynamic MoE (m_recv, TK) routing.
# Underlying @jit_cache deduplicates compiled kernels independently.
QUACK_PLAN_CACHE_MAXSIZE = 1024


if _HAVE_TRITON:

    @triton.jit
    def _row_scale_inplace_kernel(
        y_ptr,
        s_ptr,
        TK,
        D: tl.constexpr,
        stride_yt,
        stride_yd,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_t = offs_t < TK
        mask_d = offs_d < D
        mask = mask_t[:, None] & mask_d[None, :]
        s = tl.load(s_ptr + offs_t, mask=mask_t, other=0.0).to(tl.float32)
        ptrs = y_ptr + offs_t[:, None].to(tl.int64) * stride_yt + offs_d[None, :].to(tl.int64) * stride_yd
        y = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
        y = y * s[:, None]
        tl.store(ptrs, y.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _grouped_grad_accum_kernel(
        dw_ptr,
        mg_ptrs_ptr,
        numel_per_expert,
        MG_IS_FP32: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        e = tl.program_id(1)
        offs = pid_n.to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < numel_per_expert
        mg_addr = tl.load(mg_ptrs_ptr + e)
        dw_val = tl.load(dw_ptr + e.to(tl.int64) * numel_per_expert + offs, mask=mask, other=0.0).to(tl.float32)
        if MG_IS_FP32:
            mg_base = tl.cast(mg_addr, tl.pointer_type(tl.float32))
            mg_val = tl.load(mg_base + offs, mask=mask, other=0.0)
            tl.store(mg_base + offs, mg_val + dw_val, mask=mask)
        else:
            mg_base = tl.cast(mg_addr, tl.pointer_type(tl.bfloat16))
            mg_val = tl.load(mg_base + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(mg_base + offs, (mg_val + dw_val).to(tl.bfloat16), mask=mask)


def _row_scale_inplace(y: torch.Tensor, scores_f32: torch.Tensor) -> None:
    TK, D = y.shape
    if TK == 0:
        return
    if _HAVE_TRITON and y.is_cuda:
        s_contig = scores_f32 if scores_f32.is_contiguous() else scores_f32.contiguous()
        BLOCK_T = 16
        BLOCK_D = min(triton.next_power_of_2(D), 1024)
        grid = (triton.cdiv(TK, BLOCK_T), triton.cdiv(D, BLOCK_D))
        _row_scale_inplace_kernel[grid](
            y,
            s_contig,
            TK,
            D,
            y.stride(0),
            y.stride(1),
            BLOCK_T=BLOCK_T,
            BLOCK_D=BLOCK_D,
            num_warps=4,
        )
    else:
        y.copy_((y.float() * scores_f32.unsqueeze(1)).to(y.dtype))


def _build_cu_seqlens(tokens_per_expert, num_local_experts: int, device: torch.device) -> torch.Tensor:
    """Compute exclusive-prefix expert offsets (E+1,) int32 on device with zero D2H sync."""
    if not isinstance(tokens_per_expert, torch.Tensor):
        counts_cpu = torch.tensor(tokens_per_expert, dtype=torch.int32)
        cu_cpu = torch.zeros(num_local_experts + 1, dtype=torch.int32)
        torch.cumsum(counts_cpu, dim=0, out=cu_cpu[1:])
        return cu_cpu.to(device=device, non_blocking=True)
    if tokens_per_expert.device.type == "cpu":
        counts_cpu = tokens_per_expert.to(dtype=torch.int32)
        cu_cpu = torch.zeros(num_local_experts + 1, dtype=torch.int32)
        torch.cumsum(counts_cpu, dim=0, out=cu_cpu[1:])
        return cu_cpu.to(device=device, non_blocking=True)
    cu = torch.zeros(num_local_experts + 1, dtype=torch.int32, device=device)
    torch.cumsum(tokens_per_expert.to(dtype=torch.int32), dim=0, out=cu[1:])
    return cu


def _pack_grouped_linear_weights(mod, num_local_experts: int) -> torch.Tensor | None:
    """Pack per-expert weight0..weight{E-1} into one contiguous (E, out, in) storage in-place.

    Note: Must run before DDP wrapping (pre-wrap hook). If DDP subsequently relocates
    parameter storage (e.g., into a contiguous param buffer), ``bind_ddp()`` detects the
    pointer change and drops the stale packed buffer in favor of a zero-copy strided view.
    """
    weights = [getattr(mod, f"weight{i}") for i in range(num_local_experts)]
    if not weights:
        return None
    w0 = weights[0]
    if w0.device.type == "meta":
        return None
    shape = w0.shape
    dtype = w0.dtype
    device = w0.device
    for w in weights:
        if w.shape != shape or w.dtype != dtype or w.device != device:
            return None
    packed = torch.empty((num_local_experts, *shape), dtype=dtype, device=device)
    with torch.no_grad():
        for i, w in enumerate(weights):
            packed[i].copy_(w.data)
            w.data = packed[i]
    return packed


def _try_strided_3d_view(tensors: tuple[torch.Tensor, ...]) -> torch.Tensor | None:
    """Build a zero-copy (E, *shape) view when per-expert tensors have uniform positive byte stride."""
    view, rev = _try_strided_3d_view_ex(tensors)
    return view if (view is not None and not rev) else None


def _try_strided_3d_view_ex(tensors: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor | None, bool]:
    """Build a zero-copy (E, *shape) view for ascending or descending (DDP reversed) expert layouts."""
    E = len(tensors)
    if E == 0:
        return None, False
    t0 = tensors[0]
    if not t0.is_cuda or not t0.is_contiguous():
        return None, False
    if E == 1:
        return t0.unsqueeze(0), False
    elem_size = t0.element_size()
    base_ptr = t0.data_ptr()
    step_bytes = tensors[1].data_ptr() - base_ptr
    min_bytes = t0.numel() * elem_size
    if step_bytes >= min_bytes and (step_bytes % elem_size) == 0:
        for i in range(2, E):
            if (
                not tensors[i].is_contiguous()
                or tensors[i].dtype != t0.dtype
                or tensors[i].device != t0.device
                or tensors[i].shape != t0.shape
                or tensors[i].data_ptr() != base_ptr + i * step_bytes
            ):
                return None, False
        stride_e = step_bytes // elem_size
        return t0.as_strided((E, *t0.shape), (stride_e, *t0.stride())), False
    if step_bytes <= -min_bytes and ((-step_bytes) % elem_size) == 0:
        pos_step = -step_bytes
        rev_tensors = tensors[::-1]
        r0 = rev_tensors[0]
        if not r0.is_cuda or not r0.is_contiguous():
            return None, False
        r_base = r0.data_ptr()
        for i in range(1, E):
            if (
                not rev_tensors[i].is_contiguous()
                or rev_tensors[i].dtype != r0.dtype
                or rev_tensors[i].device != r0.device
                or rev_tensors[i].shape != r0.shape
                or rev_tensors[i].data_ptr() != r_base + i * pos_step
            ):
                return None, False
        stride_e = pos_step // elem_size
        return r0.as_strided((E, *r0.shape), (stride_e, *r0.stride())), True
    return None, False


class SonicMoEUnsupported(RuntimeError):
    """A MoE layer falls outside the surface the SonicMoE kernels implement."""


def _resolve_activation_type(config) -> Any:
    from sonicmoe.enums import ActivationType

    act, glu = config.activation_func, config.gated_linear_unit
    if act is F.silu:
        return ActivationType.SWIGLU if glu else ActivationType.SILU
    if act is F.relu:
        return ActivationType.REGLU if glu else ActivationType.RELU
    raise SonicMoEUnsupported(
        f"activation_func={getattr(act, '__name__', act)} (gated_linear_unit={glu}) has no exact "
        "SonicMoE equivalent — its only GELU is the tanh approximation"
    )


def _resolve_concat_layout(config) -> bool:
    if not config.gated_linear_unit:
        return False
    size = config.moe_mlp_glu_interleave_size
    # mcore chunks the fc1 output in halves, i.e. rows are [gate..., up...].
    if size is None:
        return True
    if size == 1:
        return False
    raise SonicMoEUnsupported(
        f"moe_mlp_glu_interleave_size={size}; only None (concatenated) or 1 (interleaved) map onto "
        "SonicMoE's two weight layouts"
    )


def _cuda_graph_conflict(config) -> str | None:
    """CuTeDSL JIT launches cannot be captured; only report a graph that spans the experts."""
    impl = getattr(config, "cuda_graph_impl", "none")
    if impl == "none" and (
        getattr(config, "enable_cuda_graph", False) or getattr(config, "external_cuda_graph", False)
    ):
        impl = "local"
    if impl == "none":
        return None
    if impl == "full_iteration":
        return 'cuda_graph_impl="full_iteration"'
    modules = getattr(config, "cuda_graph_modules", "full")
    if isinstance(modules, str):
        modules = [] if modules in ("", "full") else modules.split(",")
    names = {getattr(m, "name", str(m)).rsplit(".", 1)[-1] for m in modules or ()}
    if not names:
        return f'cuda_graph_impl="{impl}" with whole-layer capture (cuda_graph_modules={modules!r})'
    if "moe" in names:
        return f'cuda_graph_impl="{impl}" with cuda_graph_modules containing "moe"'
    return None


def install_autotune_bucketing() -> bool:
    """Collapse all variable token dimensions (m_recv, TK) into one QuACK autotune bucket.

    Upstream buckets shape[0] only and splits token counts across log2 boundaries (32k, 262k, 2M),
    causing mid-training autotune sweeps whenever skewed MoE routing pushes any rank's ``m_recv``
    or ``TK`` across a bucket boundary. Folding every token axis (row-major dim 0, col-major dim 1,
    1D token vectors) onto ``LARGE_TOKEN_BUCKET`` guarantees zero autotune misses after iter 1.
    """
    import sonicmoe.functional as sf

    if getattr(sf, "_token_dim_bucketing_installed", False):
        return False

    def _make_bucketized_key(self, args, kwargs) -> tuple:
        all_args = {**dict(zip(self.arg_names, args)), **kwargs}
        _args = {k: v for k, v in all_args.items() if k in self.arg_names}
        key = [str(_args[k]) for k in self.keys if k in _args]
        for arg in _args.values():
            if not isinstance(arg, torch.Tensor):
                continue
            if arg.ndim == 1:
                # Keep small metadata vectors (e.g. cu_seqlens of len E+1=33) exact; collapse token vectors.
                shape = (LARGE_TOKEN_BUCKET if arg.shape[0] > 256 else arg.shape[0],)
            elif arg.ndim == 2:
                # 2D operands in grouped MoE GEMMs are always [tokens, D] (row-major) or [D, tokens] (col-major).
                if arg.stride(1) == 1 and arg.shape[1] <= TOKEN_DIM_MIN:
                    shape = (LARGE_TOKEN_BUCKET, arg.shape[1])
                elif arg.stride(0) == 1 and arg.shape[0] <= TOKEN_DIM_MIN:
                    shape = (arg.shape[0], LARGE_TOKEN_BUCKET)
                else:
                    shape = tuple(LARGE_TOKEN_BUCKET if d > TOKEN_DIM_MIN else d for d in arg.shape)
            else:
                # 3D weight / grad tensors (E, out, in) stay exact.
                shape = tuple(arg.shape)
            key.append(str(shape))
            key.append(str([s if s in {0, 1} else 2 for s in arg.stride()]))
            key.append(str(arg.dtype))
        return tuple(key)

    sf._make_bucketized_key = _make_bucketized_key
    sf._token_dim_bucketing_installed = True
    logger.info(
        "[sonic_moe] single-bucket token-dim autotune installed (all token dims -> %d)",
        LARGE_TOKEN_BUCKET,
    )
    return True


class _BoundedDict(dict):
    """Thread-safe FIFO dict: lock-free C-level dict reads, lock-serialized mutations."""

    __slots__ = ("_maxsize", "_lock")

    def __init__(self, maxsize: int = QUACK_PLAN_CACHE_MAXSIZE, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._maxsize = max(int(maxsize), 1)
        self._lock = threading.Lock()
        while len(self) > self._maxsize:
            super().pop(next(iter(self)))

    def _setitem_locked(self, key: Any, value: Any) -> None:
        if key not in self:
            while len(self) >= self._maxsize:
                super().pop(next(iter(self)))
        super().__setitem__(key, value)

    def __setitem__(self, key: Any, value: Any) -> None:
        with self._lock:
            self._setitem_locked(key, value)

    def setdefault(self, key: Any, default: Any = None) -> Any:
        with self._lock:
            if key in self:
                return super().__getitem__(key)
            self._setitem_locked(key, default)
            return default

    def update(self, *args, **kwargs) -> None:
        items = dict(*args, **kwargs)
        with self._lock:
            for k, v in items.items():
                self._setitem_locked(k, v)

    def __ior__(self, other: Any) -> "_BoundedDict":
        self.update(other)
        return self

    def __delitem__(self, key: Any) -> None:
        with self._lock:
            super().__delitem__(key)

    def pop(self, *args) -> Any:
        with self._lock:
            return super().pop(*args)

    def popitem(self) -> tuple[Any, Any]:
        with self._lock:
            return super().popitem()

    def clear(self) -> None:
        with self._lock:
            super().clear()

    def copy(self) -> "_BoundedDict":
        with self._lock:
            return _BoundedDict(self._maxsize, super().copy())

    def __reduce__(self):
        with self._lock:
            return (_BoundedDict, (self._maxsize, super().copy()))


def _bound_epimod_caches(mod: Any, maxsize: int) -> None:
    for attr in ("_plan_cache", "_call_cache", "_sink_shape_cache"):
        existing = mod.__dict__.get(attr)
        if isinstance(existing, _BoundedDict) and existing._maxsize == maxsize:
            continue
        seed = existing.copy() if isinstance(existing, _BoundedDict) else (existing or ())
        mod.__dict__[attr] = _BoundedDict(maxsize, seed)


def install_quack_plan_cache_bounds(maxsize: int = QUACK_PLAN_CACHE_MAXSIZE) -> bool:
    """Cap QuACK's unbounded exact-shape plan/call caches (FIFO) to prevent linear GC growth.

    ``install_autotune_bucketing`` folds variable MoE token dims (``m_recv``, ``TK``) for
    ``quack.autotuner.Autotuner``, but QuACK's lower-level plan/call dicts key directly on
    exact ``tensor_key(t) = (dtype, shape, stride)``. Under real packed MoE routing, nearly
    every layer/microbatch produces a distinct ``(m_recv, TK)`` pair, causing unbounded
    Python container growth (~2.5 MiB/step) and linearly worsening ``gc.collect()`` stalls.
    """
    import importlib

    cap = max(int(maxsize), 1)
    bounded_targets: list[str] = []

    module_caches = (
        ("quack.gemm", ("_gemm_plan_cache",)),
        ("quack.gemm_interface", ("_gemm_iface_plan_cache", "_gemm_symmetric_iface_plan_cache")),
        ("quack.gemm_symmetric", ("_gemm_symmetric_plan_cache",)),
    )
    for mod_name, attrs in module_caches:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        for attr in attrs:
            existing = getattr(mod, attr, None)
            if not isinstance(existing, dict):
                continue
            if isinstance(existing, _BoundedDict) and existing._maxsize == cap:
                continue
            seed = existing.copy() if isinstance(existing, _BoundedDict) else existing
            setattr(mod, attr, _BoundedDict(cap, seed))
            bounded_targets.append(f"{mod_name}.{attr}")

    try:
        fe = importlib.import_module("quack.epilogue.frontend")
    except ImportError:
        fe = None

    if fe is not None and hasattr(fe, "EpiMod"):
        epimod_cls = fe.EpiMod
        orig_init = getattr(epimod_cls, "_sonic_orig_init", epimod_cls.__init__)
        orig_getstate = getattr(epimod_cls, "_sonic_orig_getstate", epimod_cls.__getstate__)
        orig_setstate = getattr(epimod_cls, "_sonic_orig_setstate", getattr(epimod_cls, "__setstate__", None))

        if getattr(epimod_cls, "_sonic_cache_bound_maxsize", None) != cap:
            def _wrapped_init(self, *args, **kwargs):
                orig_init(self, *args, **kwargs)
                _bound_epimod_caches(self, cap)

            def _wrapped_getstate(self):
                state = orig_getstate(self)
                state["_plan_cache"] = {}
                state["_call_cache"] = {}
                state["_sink_shape_cache"] = {}
                return state

            def _wrapped_setstate(self, state):
                if orig_setstate is not None:
                    orig_setstate(self, state)
                else:
                    self.__dict__.update(state)
                _bound_epimod_caches(self, cap)

            epimod_cls._sonic_orig_init = orig_init
            epimod_cls._sonic_orig_getstate = orig_getstate
            epimod_cls._sonic_orig_setstate = orig_setstate
            epimod_cls.__init__ = _wrapped_init
            epimod_cls.__getstate__ = _wrapped_getstate
            epimod_cls.__setstate__ = _wrapped_setstate
            epimod_cls._sonic_cache_bound_maxsize = cap
            bounded_targets.append("quack.epilogue.frontend.EpiMod")

        epi_registry = getattr(fe, "TORCH_OP_EPI_MODS", None)
        if isinstance(epi_registry, dict):
            for inst in list(epi_registry.values()):
                _bound_epimod_caches(inst, cap)

    if not bounded_targets:
        return False

    logger.info(
        "[sonic_moe] bounded QuACK plan/call caches (maxsize=%d): %s",
        cap,
        ", ".join(bounded_targets),
    )
    return True


def build_plan(layer) -> dict[str, Any]:
    """Validate one MoELayer and return the static arguments its sonic forward needs."""
    config = layer.config
    experts = layer.experts
    unsupported: list[str] = []

    if config.moe_apply_probs_on_input:
        unsupported.append("moe_apply_probs_on_input=True")
    if config.fp8 is not None:
        unsupported.append(f"fp8={config.fp8}")
    if config.fp4 is not None:
        unsupported.append(f"fp4={config.fp4}")
    if config.moe_token_dispatcher_type not in SUPPORTED_DISPATCHERS:
        unsupported.append(f"moe_token_dispatcher_type={config.moe_token_dispatcher_type}")
    if config.moe_pad_expert_input_to_capacity:
        unsupported.append("moe_pad_expert_input_to_capacity=True")
    if config.moe_router_padding_for_fp8:
        unsupported.append("moe_router_padding_for_fp8=True")
    if getattr(config, "moe_router_padding_for_quantization", False):
        unsupported.append("moe_router_padding_for_quantization=True")
    if config.add_bias_linear:
        unsupported.append("add_bias_linear=True (expert bias)")
    etp = config.expert_tensor_parallel_size
    if etp not in (None, 1):
        unsupported.append(f"expert_tensor_parallel_size={etp}")
    graph_conflict = _cuda_graph_conflict(config)
    if graph_conflict is not None:
        unsupported.append(graph_conflict)
    for attr in ("offload_expert_fc1", "offload_moe_act"):
        if getattr(experts, attr, None):
            unsupported.append(f"{attr} enabled")
    if unsupported:
        raise SonicMoEUnsupported("SonicMoE experts backend cannot serve this MoE layer: " + ", ".join(unsupported))

    fc1 = getattr(experts, "linear_fc1", None)
    fc2 = getattr(experts, "linear_fc2", None)
    num_local_experts = getattr(experts, "num_local_experts", None)
    if fc1 is None or fc2 is None or num_local_experts is None:
        raise SonicMoEUnsupported(
            "expected a grouped-GEMM experts module exposing linear_fc1/linear_fc2/num_local_experts, "
            f"got {type(experts).__name__}"
        )
    for i in range(num_local_experts):
        for mod, which in ((fc1, "linear_fc1"), (fc2, "linear_fc2")):
            if not hasattr(mod, f"weight{i}"):
                raise SonicMoEUnsupported(f"{which} has no per-expert parameter weight{i}")

    if getattr(fc1.weight0, "is_distributed_weight", False) or getattr(fc2.weight0, "is_distributed_weight", False):
        raise SonicMoEUnsupported(
            "expert GTP weight sharding (expert_tensor_parallel_num_weight_shards > expert_tensor_parallel_size) "
            "is not supported by moe_kernel_backend='sonicmoe'; use moe_kernel_backend='te' for EGTP"
        )

    fc1_out, fc1_in = fc1.weight0.shape
    fc2_out, fc2_in = fc2.weight0.shape
    expected_fc1_out = 2 * fc2_in if config.gated_linear_unit else fc2_in
    if fc1_in != fc2_out or fc1_out != expected_fc1_out:
        raise SonicMoEUnsupported(
            f"experts slot is not a plain grouped MLP: linear_fc1 weight0 {tuple(fc1.weight0.shape)}, "
            f"linear_fc2 weight0 {tuple(fc2.weight0.shape)} (gated_linear_unit={config.gated_linear_unit})"
        )

    return {
        "num_local_experts": num_local_experts,
        "activation_type": _resolve_activation_type(config),
        "concat_layout": _resolve_concat_layout(config),
    }


def _direct_sorted_forward(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    scores_f32: torch.Tensor,
    cu_seqlens: torch.Tensor,
    activation_val: str,
    is_glu_act: bool,
    concat_layout: bool,
    save_preact: bool,
    *,
    exp_src_m: torch.Tensor | None = None,
    recv_dst_slots: torch.Tensor | None = None,
    m_recv: int = 0,
    max_local_k: int = 0,
    fp8_a2a_h: int = 0,
    skip_fc2_combine: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Direct pre-sorted (or zero-gather A_idx) SonicMoE forward using QuACK SM90 GEMMs."""
    import sonicmoe.functional as _sf  # noqa: F401 - ensures QuACK SM90 autotune patches are active
    from quack.gemm_interface import gemm, gemm_act

    TK = int(scores_f32.numel())
    E, w1_out, H = w1.shape
    I = w1_out // 2 if is_glu_act else w1_out
    if skip_fc2_combine:
        out_cols = fp8_packed_bf16_cols(fp8_a2a_h) if (recv_dst_slots is not None and fp8_a2a_h > 0) else H
        out_rows = m_recv if recv_dst_slots is not None else TK
        y_dummy = (
            x.new_zeros((1,)).expand(out_rows, out_cols)
            if out_rows > 0
            else x.new_empty((0, out_cols))
        )
        if TK == 0:
            return y_dummy, (x.new_empty((0, w1_out)) if save_preact else None)
        use_concat = concat_layout and is_glu_act
        h = torch.empty((TK, w1_out), dtype=x.dtype, device=x.device)
        gemm(
            x,
            w1.transpose(1, 2),
            out=h,
            cu_seqlens_m=cu_seqlens,
            A_idx=exp_src_m,
            concat_layout=(("B",) if use_concat else None),
        )
        return y_dummy, h

    if TK == 0:
        if recv_dst_slots is not None:
            if fp8_a2a_h > 0:
                out_empty = x.new_zeros((m_recv, fp8_packed_bf16_cols(fp8_a2a_h)))
            else:
                out_empty = x.new_zeros((m_recv, H))
        else:
            out_empty = x.new_empty((0, H))
        return out_empty, (x.new_empty((0, w1_out)) if save_preact else None)

    use_concat = concat_layout and is_glu_act
    a = torch.empty((TK, I), dtype=x.dtype, device=x.device)
    h = torch.empty((TK, w1_out), dtype=x.dtype, device=x.device) if save_preact else None

    gemm_act(
        x,
        w1.transpose(1, 2),
        activation=activation_val,
        cu_seqlens_m=cu_seqlens,
        A_idx=exp_src_m,
        preact_out=h,
        postact_out=a,
        store_preact=save_preact,
        concat_layout=(("B",) if use_concat else None),
    )

    # Scale the narrower intermediate activation (I < H) before fc2 for 4x lower HBM traffic.
    scale_on_a = I < H
    if scale_on_a:
        _row_scale_inplace(a, scores_f32)

    y = torch.empty((TK, H), dtype=x.dtype, device=x.device)
    gemm(a, w2.transpose(1, 2), out=y, cu_seqlens_m=cu_seqlens)
    del a
    if not scale_on_a:
        _row_scale_inplace(y, scores_f32)

    if recv_dst_slots is not None:
        if fp8_a2a_h > 0:
            y = reduce_rows_fp8_pack(y, recv_dst_slots, m_recv, max_local_k)
        else:
            y = reduce_rows(y, recv_dst_slots, m_recv, max_local_k)
    return y, h


def _direct_sorted_backward_core(
    dout: torch.Tensor,
    x: torch.Tensor,
    h: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    scores_f32: torch.Tensor,
    cu_seqlens: torch.Tensor,
    activation_val: str,
    is_glu_act: bool,
    concat_layout: bool,
    *,
    exp_src_m: torch.Tensor | None = None,
    recv_dst_slots: torch.Tensor | None = None,
    m_recv: int = 0,
    max_local_k: int = 0,
    fp8_a2a_h: int = 0,
    embed_mask: bool = False,
    mg_w2: torch.Tensor | None = None,
    mg_w1: torch.Tensor | None = None,
    on_dw2=None,
    on_dw1=None,
    on_notify_fc2=None,
    on_notify_fc1=None,
    bwd_box=None,
    exp_src_p: torch.Tensor | None = None,
    scores_dtype: torch.dtype | None = None,
    need_dx: bool = True,
    need_dscores: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Direct pre-sorted (or zero-gather A_idx) SonicMoE backward using QuACK SM90 GEMMs.

    When ``bwd_box`` is provided, immediately launches async grad_probs A2A right after ``gemm_dact``
    and defers ``dw2`` until after ``fc1_dgrad + reduce_rows_fp8_pack`` launches async ``dx`` A2A,
    overlapping both ``dw2`` and ``dw1`` (with Hopper work-stealing ``dynamic_scheduler=True``)
    behind in-flight NCCL dispatch-backward A2As.
    """
    from quack.gemm_interface import gemm, gemm_add, gemm_dact

    dout = dout if dout.is_contiguous() else dout.contiguous()
    use_concat = concat_layout and is_glu_act
    TK = int(scores_f32.numel())
    H = w2.size(1)
    I = w2.size(2)
    overlap_bwd = bwd_box is not None and (need_dx or need_dscores)

    dh = torch.empty_like(h)
    a_prime = torch.empty((TK, I), dtype=h.dtype, device=h.device)
    _, _, ds = gemm_dact(
        dout,
        w2,
        PreAct=h,
        activation=activation_val,
        dx_out=dh,
        postact_out=a_prime,
        colvec_scale=scores_f32,
        colvec_reduce=True,
        cu_seqlens_m=cu_seqlens,
        A_idx=exp_src_m,
        dynamic_scheduler=False,
    )

    if overlap_bwd and need_dscores and exp_src_p is not None:
        ds_cast = ds if (scores_dtype is None or ds.dtype == scores_dtype) else ds.to(dtype=scores_dtype)
        bwd_box.launch_probs_bwd(scatter_1d_bijective(ds_cast, exp_src_p, exp_src_p.numel()))

    def _run_dw2(dyn_sched: bool):
        nonlocal a_prime
        if mg_w2 is not None:
            gemm_add(
                dout.T,
                a_prime,
                C=mg_w2,
                out=mg_w2,
                alpha=1.0,
                beta=1.0,
                cu_seqlens_k=cu_seqlens,
                A_idx=exp_src_m,
                dynamic_scheduler=dyn_sched,
            )
            a_prime = None
            if on_notify_fc2 is not None:
                on_notify_fc2()
            return None
        dw2_loc = torch.empty_like(w2)
        gemm(
            dout.T,
            a_prime,
            out=dw2_loc,
            cu_seqlens_k=cu_seqlens,
            A_idx=exp_src_m,
            dynamic_scheduler=dyn_sched,
        )
        a_prime = None
        if on_dw2 is not None:
            on_dw2(dw2_loc)
            return None
        return dw2_loc

    dw2 = None
    if not overlap_bwd:
        dw2 = _run_dw2(False)

    dx_exp = torch.empty((TK, H), dtype=x.dtype, device=x.device)
    gemm(
        dh,
        w1,
        cu_seqlens_m=cu_seqlens,
        dynamic_scheduler=False,
        out=dx_exp,
        concat_layout=(("B",) if use_concat else None),
    )
    if recv_dst_slots is not None:
        if fp8_a2a_h > 0:
            dx = reduce_rows_fp8_pack(dx_exp, recv_dst_slots, m_recv, max_local_k, embed_mask=embed_mask)
        else:
            dx = reduce_rows(dx_exp, recv_dst_slots, m_recv, max_local_k)
        del dx_exp
    else:
        dx = dx_exp

    if overlap_bwd:
        if need_dx:
            bwd_box.launch_dx_bwd(dx)
        dw2 = _run_dw2(True)

    dw1 = None
    if mg_w1 is not None:
        gemm_add(
            x.T,
            dh,
            C=mg_w1.transpose(1, 2),
            out=mg_w1.transpose(1, 2),
            alpha=1.0,
            beta=1.0,
            cu_seqlens_k=cu_seqlens,
            A_idx=exp_src_m,
            dynamic_scheduler=overlap_bwd,
            concat_layout=(("C", "out") if use_concat else None),
        )
        del dh
        if on_notify_fc1 is not None:
            on_notify_fc1()
    else:
        dw1 = torch.empty_like(w1)
        gemm(
            x.T,
            dh,
            out=dw1.transpose(1, 2),
            cu_seqlens_k=cu_seqlens,
            A_idx=exp_src_m,
            dynamic_scheduler=overlap_bwd,
            concat_layout=(("out",) if use_concat else None),
        )
        del dh
        if on_dw1 is not None:
            on_dw1(dw1)
            dw1 = None

    return dx, ds, dw1, dw2


class _SonicSortedExpertsAutogradFunc(torch.autograd.Function):
    """Standard autograd path (standalone / non-DDP / non-contiguous main_grad fallback)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        scores: torch.Tensor,
        cu_seqlens: torch.Tensor,
        exp_src_m: torch.Tensor | None,
        recv_dst_slots: torch.Tensor | None,
        m_recv: int,
        max_local_k: int,
        fp8_a2a_h: int,
        activation_val: str,
        is_glu_act: bool,
        concat_layout: bool,
        skip_fc2_combine: bool = False,
        embed_mask: bool = False,
    ) -> torch.Tensor:
        if fp8_a2a_h > 0:
            x_bf16 = unpack_fp8_to_bf16(x, fp8_a2a_h, embed_mask=embed_mask)
        else:
            x_bf16 = x if x.is_contiguous() else x.contiguous()
        scores_f32 = scores if scores.dtype == torch.float32 else scores.float()
        y, h = _direct_sorted_forward(
            x_bf16,
            w1,
            w2,
            scores_f32,
            cu_seqlens,
            activation_val,
            is_glu_act,
            concat_layout,
            save_preact=True,
            exp_src_m=exp_src_m,
            recv_dst_slots=recv_dst_slots,
            m_recv=m_recv,
            max_local_k=max_local_k,
            fp8_a2a_h=fp8_a2a_h,
            skip_fc2_combine=skip_fc2_combine,
        )
        ctx.save_for_backward(x_bf16, h, w1, w2, scores_f32, cu_seqlens, exp_src_m, recv_dst_slots)
        ctx.m_recv = m_recv
        ctx.max_local_k = max_local_k
        ctx.fp8_a2a_h = fp8_a2a_h
        ctx.embed_mask = embed_mask
        ctx.activation_val = activation_val
        ctx.is_glu_act = is_glu_act
        ctx.concat_layout = concat_layout
        ctx.scores_dtype = scores.dtype
        return y

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        x, h, w1, w2, scores_f32, cu_seqlens, exp_src_m, recv_dst_slots = ctx.saved_tensors
        if scores_f32.numel() == 0:
            dx_zero = (
                dout.new_zeros((ctx.m_recv, fp8_packed_bf16_cols(ctx.fp8_a2a_h, embed_mask=ctx.embed_mask)))
                if ctx.fp8_a2a_h > 0
                else torch.zeros_like(dout)
            )
            return (
                dx_zero,
                torch.zeros_like(w1),
                torch.zeros_like(w2),
                torch.empty(0, dtype=ctx.scores_dtype, device=scores_f32.device),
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
        if ctx.fp8_a2a_h > 0:
            dout_bf16 = unpack_fp8_to_bf16(dout, ctx.fp8_a2a_h, embed_mask=False)
        else:
            dout_bf16 = dout
        dx, ds, dw1, dw2 = _direct_sorted_backward_core(
            dout_bf16,
            x,
            h,
            w1,
            w2,
            scores_f32,
            cu_seqlens,
            ctx.activation_val,
            ctx.is_glu_act,
            ctx.concat_layout,
            exp_src_m=exp_src_m,
            recv_dst_slots=recv_dst_slots,
            m_recv=ctx.m_recv,
            max_local_k=ctx.max_local_k,
            fp8_a2a_h=ctx.fp8_a2a_h,
            embed_mask=ctx.embed_mask,
        )
        ds_out = ds if ds.dtype == ctx.scores_dtype else ds.to(dtype=ctx.scores_dtype)
        return dx, dw1, dw2, ds_out, None, None, None, None, None, None, None, None, None, None, None


class _SonicSortedExpertsFusedGradFunc(torch.autograd.Function):
    """DDP fast path: zero-copy packed weights + direct gemm_add/Triton main_grad accumulation."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        scores: torch.Tensor,
        cu_seqlens: torch.Tensor,
        exp_src_m: torch.Tensor | None,
        recv_dst_slots: torch.Tensor | None,
        m_recv: int,
        max_local_k: int,
        fp8_a2a_h: int,
        runner: "SonicExpertsForward",
        skip_fc2_combine: bool = False,
        embed_mask: bool = False,
        reverse_experts: bool = False,
        exp_src_p: torch.Tensor | None = None,
        bwd_box=None,
    ) -> torch.Tensor:
        if fp8_a2a_h > 0:
            x_bf16 = unpack_fp8_to_bf16(x, fp8_a2a_h, embed_mask=embed_mask)
        else:
            x_bf16 = x if x.is_contiguous() else x.contiguous()
        scores_f32 = scores if scores.dtype == torch.float32 else scores.float()
        w1 = runner._get_w1_tensor(reverse_experts=reverse_experts)
        w2 = runner._get_w2_tensor(reverse_experts=reverse_experts)
        y, h = _direct_sorted_forward(
            x_bf16,
            w1,
            w2,
            scores_f32,
            cu_seqlens,
            runner._activation_val,
            runner._is_glu_act,
            runner._concat_layout,
            save_preact=True,
            exp_src_m=exp_src_m,
            recv_dst_slots=recv_dst_slots,
            m_recv=m_recv,
            max_local_k=max_local_k,
            fp8_a2a_h=fp8_a2a_h,
            skip_fc2_combine=skip_fc2_combine,
        )
        ctx.save_for_backward(x_bf16, h, scores_f32, cu_seqlens, exp_src_m, recv_dst_slots, exp_src_p)
        ctx.m_recv = m_recv
        ctx.max_local_k = max_local_k
        ctx.fp8_a2a_h = fp8_a2a_h
        ctx.embed_mask = embed_mask
        ctx.reverse_experts = reverse_experts
        ctx.runner = runner
        ctx.w1 = w1
        ctx.w2 = w2
        ctx.bwd_box = bwd_box
        ctx.scores_dtype = scores.dtype
        return y

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        x, h, scores_f32, cu_seqlens, exp_src_m, recv_dst_slots, exp_src_p = ctx.saved_tensors
        runner: SonicExpertsForward = ctx.runner
        need_dx = ctx.needs_input_grad[0]
        need_dscores = ctx.needs_input_grad[1]
        if scores_f32.numel() == 0:
            dx_zero = (
                dout.new_zeros((ctx.m_recv, fp8_packed_bf16_cols(ctx.fp8_a2a_h, embed_mask=ctx.embed_mask)))
                if ctx.fp8_a2a_h > 0
                else torch.zeros_like(dout)
            )
            ds_empty = torch.empty(0, dtype=ctx.scores_dtype, device=scores_f32.device)
            if ctx.bwd_box is not None:
                # Match non-empty peer ranks' exact collective launch order (probs A2A then dx A2A).
                if need_dscores and exp_src_p is not None:
                    ctx.bwd_box.launch_probs_bwd(ds_empty)
                if need_dx:
                    ctx.bwd_box.launch_dx_bwd(dx_zero)
            runner._notify_ddp_grad_ready(runner._fc2_bg_groups)
            runner._notify_ddp_grad_ready(runner._fc1_bg_groups)
            return (
                dx_zero,
                ds_empty,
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

        if ctx.fp8_a2a_h > 0:
            dout_bf16 = unpack_fp8_to_bf16(dout, ctx.fp8_a2a_h, embed_mask=False)
        else:
            dout_bf16 = dout

        rev = ctx.reverse_experts
        mg_w2 = runner._fc2_mg.get_direct_bf16_view(ctx.w2.dtype, want_reversed=rev)
        mg_w1 = runner._fc1_mg.get_direct_bf16_view(ctx.w1.dtype, want_reversed=rev)
        on_dw2 = (
            (lambda dw: runner._accum_and_notify_fc2(dw, reverse_experts=True))
            if rev
            else runner._accum_and_notify_fc2
        )
        on_dw1 = (
            (lambda dw: runner._accum_and_notify_fc1(dw, reverse_experts=True))
            if rev
            else runner._accum_and_notify_fc1
        )
        dx, ds, _, _ = _direct_sorted_backward_core(
            dout_bf16,
            x,
            h,
            ctx.w1,
            ctx.w2,
            scores_f32,
            cu_seqlens,
            runner._activation_val,
            runner._is_glu_act,
            runner._concat_layout,
            exp_src_m=exp_src_m,
            recv_dst_slots=recv_dst_slots,
            m_recv=ctx.m_recv,
            max_local_k=ctx.max_local_k,
            fp8_a2a_h=ctx.fp8_a2a_h,
            embed_mask=ctx.embed_mask,
            mg_w2=mg_w2,
            mg_w1=mg_w1,
            on_dw2=on_dw2,
            on_dw1=on_dw1,
            on_notify_fc2=runner._notify_fc2_only,
            on_notify_fc1=runner._notify_fc1_only,
            bwd_box=ctx.bwd_box,
            exp_src_p=exp_src_p,
            scores_dtype=ctx.scores_dtype,
            need_dx=need_dx,
            need_dscores=need_dscores,
        )
        ds_out = ds if ds.dtype == ctx.scores_dtype else ds.to(dtype=ctx.scores_dtype)
        return dx, ds_out, None, None, None, None, None, None, None, None, None, None, None, None


class _GroupedMainGradCache:
    """Cached pointer table + optional contiguous 3D view for direct gemm_add into main_grad."""

    def __init__(self, weights: tuple[torch.nn.Parameter, ...]):
        self.weights = weights
        self._key: tuple[tuple[int, torch.dtype, bool, bool], ...] | None = None
        self._ptrs: torch.Tensor | None = None
        self._ptrs_rev: torch.Tensor | None = None
        self._contig_mg: torch.Tensor | None = None
        self._contig_mg_rev: bool = False
        self._is_fp32: bool = True
        self._valid: bool = False
        self._numel: int = weights[0].numel() if weights else 0

    def is_ready(self) -> bool:
        if not self.weights:
            return False
        mgs = []
        for w in self.weights:
            mg = getattr(w, "main_grad", None)
            if mg is None:
                return False
            mgs.append(mg)
        key = tuple(
            (mg.data_ptr(), mg.dtype, mg.is_contiguous(), bool(w.requires_grad))
            for w, mg in zip(self.weights, mgs)
        )
        if key == self._key:
            return self._valid
        return self._rebuild(key)

    def _rebuild(self, key: tuple[tuple[int, torch.dtype, bool, bool], ...]) -> bool:
        self._key = key
        self._valid = False
        self._ptrs = None
        self._ptrs_rev = None
        self._contig_mg = None
        if not _HAVE_TRITON:
            return False
        mgs = []
        dtype0 = None
        device0 = None
        for w in self.weights:
            if not w.requires_grad:
                return False
            mg = getattr(w, "main_grad", None)
            if mg is None or not mg.is_cuda or not mg.is_contiguous():
                return False
            if mg.numel() != self._numel:
                return False
            if dtype0 is None:
                dtype0 = mg.dtype
                device0 = mg.device
                if dtype0 not in (torch.float32, torch.bfloat16):
                    return False
            elif mg.dtype != dtype0 or mg.device != device0:
                return False
            mgs.append(mg)
        self._ptrs = torch.tensor([mg.data_ptr() for mg in mgs], dtype=torch.int64, device=device0)
        self._ptrs_rev = self._ptrs.flip(0).contiguous()
        self._is_fp32 = dtype0 == torch.float32
        # Check if main_grad tensors are strictly contiguous ascending or descending (zero-alloc gemm_add!).
        view, is_rev = _try_strided_3d_view_ex(tuple(mgs))
        if view is not None and view.stride(0) == self._numel:
            self._contig_mg = view
            self._contig_mg_rev = is_rev
        else:
            self._contig_mg = None
            self._contig_mg_rev = False
        self._valid = True
        return True

    def get_direct_bf16_view(self, weight_dtype: torch.dtype, want_reversed: bool = False) -> torch.Tensor | None:
        if (
            self._contig_mg is not None
            and self._contig_mg.dtype == weight_dtype
            and self._contig_mg_rev == want_reversed
        ):
            return self._contig_mg
        return None

    def accumulate(self, dw: torch.Tensor, *, reverse_experts: bool = False) -> None:
        dw_c = dw if dw.is_contiguous() else dw.contiguous()
        E = len(self.weights)
        BLOCK_N = 4096
        grid = (triton.cdiv(self._numel, BLOCK_N), E)
        ptrs = self._ptrs_rev if reverse_experts else self._ptrs
        _grouped_grad_accum_kernel[grid](
            dw_c,
            ptrs,
            self._numel,
            MG_IS_FP32=self._is_fp32,
            BLOCK_N=BLOCK_N,
            num_warps=4,
        )


_LOGGED_MODE = [False]


class SonicExpertsForward:
    """Drop-in replacement for experts.forward backed by direct QuACK SM90 grouped GEMMs."""

    def __init__(
        self,
        experts,
        plan: dict[str, Any],
        *,
        packed_w1: torch.Tensor | None = None,
        packed_w2: torch.Tensor | None = None,
        token_dispatcher=None,
    ):
        from sonicmoe.functional import is_glu

        self._experts = experts
        self._token_dispatcher = token_dispatcher
        self._num_local_experts: int = plan["num_local_experts"]
        self._activation_type = plan["activation_type"]
        self._activation_val: str = str(self._activation_type.value)
        self._is_glu_act: bool = bool(is_glu(self._activation_type))
        self._concat_layout: bool = plan["concat_layout"]

        self._fc1_weights = tuple(getattr(experts.linear_fc1, f"weight{i}") for i in range(self._num_local_experts))
        self._fc2_weights = tuple(getattr(experts.linear_fc2, f"weight{i}") for i in range(self._num_local_experts))
        self._packed_w1 = packed_w1
        self._packed_w2 = packed_w2

        self._w1_view_key: tuple[int, ...] | None = None
        self._w1_view: torch.Tensor | None = None
        self._w1_view_rev: bool = False
        self._w2_view_key: tuple[int, ...] | None = None
        self._w2_view: torch.Tensor | None = None
        self._w2_view_rev: bool = False

        self._fc1_mg = _GroupedMainGradCache(self._fc1_weights)
        self._fc2_mg = _GroupedMainGradCache(self._fc2_weights)
        self._ddp_holder = None
        self._fc1_bg_groups: list[tuple[Any, list[torch.nn.Parameter]]] = []
        self._fc2_bg_groups: list[tuple[Any, list[torch.nn.Parameter]]] = []

    def bind_ddp(self, ddp_holder) -> None:
        self._ddp_holder = ddp_holder
        if self._packed_w1 is not None and any(
            w.data_ptr() != self._packed_w1[i].data_ptr() for i, w in enumerate(self._fc1_weights)
        ):
            self._packed_w1 = None
        if self._packed_w2 is not None and any(
            w.data_ptr() != self._packed_w2[i].data_ptr() for i, w in enumerate(self._fc2_weights)
        ):
            self._packed_w2 = None
        p2bg = getattr(ddp_holder, "param_to_bucket_group", None) or {}
        for weights, dst_list in ((self._fc1_weights, self._fc1_bg_groups), (self._fc2_weights, self._fc2_bg_groups)):
            dst_list.clear()
            grouped: dict[int, tuple[Any, list[torch.nn.Parameter]]] = {}
            for w in weights:
                bg = p2bg.get(w)
                if bg is None:
                    continue
                bg_id = id(bg)
                if bg_id not in grouped:
                    grouped[bg_id] = (bg, [])
                grouped[bg_id][1].append(w)
            dst_list.extend(grouped.values())
        # Probe Megatron DDP reversed-expert contiguous layout for zero-copy 3D views & direct gemm_add.
        if self._token_dispatcher is not None and getattr(self._token_dispatcher, "_sonic_zero_gather_enabled", False):
            v1, rev1 = _try_strided_3d_view_ex(tuple(w.data for w in self._fc1_weights))
            v2, rev2 = _try_strided_3d_view_ex(tuple(w.data for w in self._fc2_weights))
            self._token_dispatcher._sonic_reverse_experts = bool(
                v1 is not None and v2 is not None and rev1 and rev2
            )

    def _finish_param_sync(self) -> None:
        """Drain DDP overlap_param_gather for fc1/fc2 before reading expert weights.

        SonicExpertsForward replaces experts.forward and reads linear_fc1.weight{i} and
        linear_fc2.weight{i} directly without invoking linear_fc1.forward / linear_fc2.forward,
        so DDP's per-submodule forward pre-hooks never fire on those modules. Under
        overlap_param_gather=True (including LayerWiseDistributedOptimizer / dist_muon),
        skipping finish_param_sync leaves peer DP ranks' updated expert weights stale and
        skips bucket.grad_data.zero_() on buffers reused for parameter all-gather.
        """
        ddp = self._ddp_holder
        if ddp is None or not getattr(ddp, "use_forward_hook", False):
            return
        if not getattr(ddp, "remove_forward_pre_hook_handles", None):
            return
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return
        finish_fn = getattr(ddp, "_finish_param_sync_for_bucket_group", None)
        for bg, _ in chain(self._fc1_bg_groups, self._fc2_bg_groups):
            if finish_fn is not None:
                finish_fn(bg)
            else:
                skip_next = getattr(ddp.ddp_config, "align_param_gather", False) or getattr(
                    ddp, "overlap_param_gather_with_optimizer_step", False
                )
                bg.finish_param_sync(skip_next_bucket_dispatch=skip_next)

    def _get_weight_tensor(
        self,
        weights: tuple[torch.nn.Parameter, ...],
        packed: torch.Tensor | None,
        is_w1: bool,
        reverse_experts: bool = False,
    ) -> torch.Tensor:
        key = tuple(w.data_ptr() for w in weights)
        if not reverse_experts and packed is not None:
            base = packed.data_ptr()
            stride_bytes = packed.stride(0) * packed.element_size()
            if all(ptr == base + i * stride_bytes for i, ptr in enumerate(key)):
                return packed
        if is_w1:
            if key == self._w1_view_key and self._w1_view is not None and self._w1_view_rev == reverse_experts:
                return self._w1_view
        else:
            if key == self._w2_view_key and self._w2_view is not None and self._w2_view_rev == reverse_experts:
                return self._w2_view

        view, is_rev = _try_strided_3d_view_ex(tuple(w.data for w in weights))
        if view is not None and is_rev == reverse_experts:
            if is_w1:
                self._w1_view_key = key
                self._w1_view = view
                self._w1_view_rev = is_rev
            else:
                self._w2_view_key = key
                self._w2_view = view
                self._w2_view_rev = is_rev
            return view
        ordered = weights[::-1] if reverse_experts else weights
        return torch.stack([w.data for w in ordered], dim=0)

    def _get_w1_tensor(self, reverse_experts: bool = False) -> torch.Tensor:
        return self._get_weight_tensor(self._fc1_weights, self._packed_w1, True, reverse_experts=reverse_experts)

    def _get_w2_tensor(self, reverse_experts: bool = False) -> torch.Tensor:
        return self._get_weight_tensor(self._fc2_weights, self._packed_w2, False, reverse_experts=reverse_experts)

    def _notify_ddp_grad_ready(self, bg_groups: list[tuple[Any, list[torch.nn.Parameter]]]) -> None:
        ddp = self._ddp_holder
        if ddp is None or not bg_groups:
            return
        if not getattr(ddp.ddp_config, "overlap_grad_reduce", False):
            return
        if not getattr(ddp, "is_last_microbatch", True):
            return
        force_all_reduce = getattr(ddp, "force_all_reduce", False)
        for bg, params in bg_groups:
            # Megatron DDP.no_sync() sets `is_last_microbatch = False` on each BucketGroup
            # (not on the DDP wrapper itself); skip non-final microbatches per bucket group.
            if not getattr(bg, "is_last_microbatch", True):
                continue
            for p in params:
                bg.register_grad_ready(p, force_all_reduce)

    def _notify_fc2_only(self) -> None:
        self._notify_ddp_grad_ready(self._fc2_bg_groups)

    def _notify_fc1_only(self) -> None:
        self._notify_ddp_grad_ready(self._fc1_bg_groups)

    def _accum_and_notify_fc2(self, dw2: torch.Tensor, *, reverse_experts: bool = False) -> None:
        self._fc2_mg.accumulate(dw2, reverse_experts=reverse_experts)
        self._notify_ddp_grad_ready(self._fc2_bg_groups)

    def _accum_and_notify_fc1(self, dw1: torch.Tensor, *, reverse_experts: bool = False) -> None:
        self._fc1_mg.accumulate(dw1, reverse_experts=reverse_experts)
        self._notify_ddp_grad_ready(self._fc1_bg_groups)

    def _can_use_fused_main_grad(self, x: torch.Tensor, scores: torch.Tensor) -> bool:
        return (
            self._ddp_holder is not None
            and x.is_cuda
            and scores.is_cuda
            and self._fc1_mg.is_ready()
            and self._fc2_mg.is_ready()
        )

    def __call__(
        self,
        permuted_local_hidden_states: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        permuted_probs: torch.Tensor,
    ) -> tuple[torch.Tensor, None]:
        self._finish_param_sync()
        x = permuted_local_hidden_states
        num_local_experts = self._num_local_experts

        dispatcher = self._token_dispatcher
        meta = getattr(dispatcher, "_dedup_sonic_meta", None) if dispatcher is not None else None
        if meta is not None:
            dispatcher._dedup_sonic_meta = None
            if not isinstance(meta, DedupSonicMeta):
                raise TypeError(f"Expected DedupSonicMeta from dedup_a2a, got {type(meta).__name__}")
            exp_src_m = meta.exp_src_m
            recv_dst_slots = meta.recv_dst_slots
            m_recv = meta.m_recv
            max_local_k = meta.max_local_k
            fp8_a2a_h = meta.fp8_a2a_h
            skip_fc2_combine = meta.skip_fc2_combine
            embed_mask = meta.embed_mask
            reverse_experts = meta.reverse_experts
            exp_src_p = meta.exp_src_p
            bwd_box = meta.bwd_box
            cu_seqlens_gpu = meta.cu_seqlens_gpu
            dispatcher._dedup_sonic_bypass_reduce = True
        else:
            exp_src_m = None
            recv_dst_slots = None
            m_recv = 0
            max_local_k = 0
            fp8_a2a_h = 0
            skip_fc2_combine = False
            embed_mask = False
            reverse_experts = False
            exp_src_p = None
            bwd_box = None
            cu_seqlens_gpu = None

        scores = permuted_probs.reshape(-1)
        if (
            cu_seqlens_gpu is not None
            and cu_seqlens_gpu.device == x.device
            and cu_seqlens_gpu.dtype == torch.int32
            and cu_seqlens_gpu.numel() == num_local_experts + 1
        ):
            cu_seqlens = cu_seqlens_gpu
        else:
            cu_seqlens = _build_cu_seqlens(tokens_per_expert, num_local_experts, x.device)

        if not torch.is_grad_enabled():
            w1 = self._get_w1_tensor(reverse_experts=reverse_experts)
            w2 = self._get_w2_tensor(reverse_experts=reverse_experts)
            scores_f32 = scores if scores.dtype == torch.float32 else scores.float()
            if fp8_a2a_h > 0:
                x_c = unpack_fp8_to_bf16(x, fp8_a2a_h, embed_mask=embed_mask)
            else:
                x_c = x if x.is_contiguous() else x.contiguous()
            output, _ = _direct_sorted_forward(
                x_c,
                w1,
                w2,
                scores_f32,
                cu_seqlens,
                self._activation_val,
                self._is_glu_act,
                self._concat_layout,
                save_preact=False,
                exp_src_m=exp_src_m,
                recv_dst_slots=recv_dst_slots,
                m_recv=m_recv,
                max_local_k=max_local_k,
                fp8_a2a_h=fp8_a2a_h,
            )
            return output, None

        if self._can_use_fused_main_grad(x, scores):
            if not _LOGGED_MODE[0]:
                _LOGGED_MODE[0] = True
                w1 = self._get_w1_tensor(reverse_experts=reverse_experts)
                w2 = self._get_w2_tensor(reverse_experts=reverse_experts)
                logger.info(
                    "[sonic_moe] ACTIVE: zero_gather=%s fp8_a2a_h=%d direct_gemm_add=(w1:%s, w2:%s) w1_view=%s rev=%s bwd_overlap=%s",
                    exp_src_m is not None,
                    fp8_a2a_h,
                    self._fc1_mg.get_direct_bf16_view(w1.dtype, want_reversed=reverse_experts) is not None,
                    self._fc2_mg.get_direct_bf16_view(w2.dtype, want_reversed=reverse_experts) is not None,
                    self._w1_view is not None or self._packed_w1 is not None,
                    reverse_experts,
                    bwd_box is not None,
                )
            output = _SonicSortedExpertsFusedGradFunc.apply(
                x,
                scores,
                cu_seqlens,
                exp_src_m,
                recv_dst_slots,
                m_recv,
                max_local_k,
                fp8_a2a_h,
                self,
                skip_fc2_combine,
                embed_mask,
                reverse_experts,
                exp_src_p,
                bwd_box,
            )
            return output, None

        w1 = torch.stack(self._fc1_weights[::-1] if reverse_experts else self._fc1_weights, dim=0)
        w2 = torch.stack(self._fc2_weights[::-1] if reverse_experts else self._fc2_weights, dim=0)
        output = _SonicSortedExpertsAutogradFunc.apply(
            x,
            w1,
            w2,
            scores,
            cu_seqlens,
            exp_src_m,
            recv_dst_slots,
            m_recv,
            max_local_k,
            fp8_a2a_h,
            self._activation_val,
            self._is_glu_act,
            self._concat_layout,
            skip_fc2_combine,
            embed_mask,
        )
        return output, None


def install_sonic_moe_experts(model_chunks: list) -> list:
    """Pre-wrap hook: swap every MoELayer's experts forward for zero-gather SonicMoE kernels."""
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher

    install_autotune_bucketing()
    install_quack_plan_cache_bounds()
    patched: list[str] = []
    packed_count = 0
    zero_gather_count = 0
    for chunk in model_chunks:
        for name, module in chunk.named_modules():
            if not isinstance(module, MoELayer):
                continue
            plan = build_plan(module)
            num_local = plan["num_local_experts"]
            packed_w1 = _pack_grouped_linear_weights(module.experts.linear_fc1, num_local)
            packed_w2 = _pack_grouped_linear_weights(module.experts.linear_fc2, num_local)
            if packed_w1 is not None and packed_w2 is not None:
                packed_count += 1
            dispatcher = getattr(module, "token_dispatcher", None)
            if isinstance(dispatcher, MoEAlltoAllTokenDispatcher):
                dispatcher._sonic_zero_gather_enabled = True
                zero_gather_count += 1
            module.experts.forward = SonicExpertsForward(
                module.experts,
                plan,
                packed_w1=packed_w1,
                packed_w2=packed_w2,
                token_dispatcher=dispatcher,
            )
            patched.append(name)

    if not patched:
        raise SonicMoEUnsupported("moe_kernel_backend='sonicmoe' was requested but the model contains no MoELayer")
    logger.info(
        "[sonic_moe] experts backend installed on %d MoE layer(s) "
        "(packed=%d/%d, zero_gather_dedup=%d/%d): %s .. %s",
        len(patched),
        packed_count,
        len(patched),
        zero_gather_count,
        len(patched),
        patched[0],
        patched[-1],
    )
    return model_chunks


def bind_sonic_moe_ddp(model_chunks: list) -> list:
    """Post-wrap hook: bind Megatron DDP to SonicExpertsForward for param sync and fused main_grad."""
    from megatron.core.transformer.moe.moe_layer import MoELayer

    bound = 0
    total_sonic = 0
    has_ddp_overlap = False
    for chunk in model_chunks:
        ddp_holder = None
        if hasattr(chunk, "param_to_bucket_group") and hasattr(chunk, "ddp_config"):
            ddp_holder = chunk
        else:
            for m in chunk.modules():
                if hasattr(m, "param_to_bucket_group") and hasattr(m, "ddp_config"):
                    ddp_holder = m
                    break
        chunk_sonic = [
            module.experts.forward
            for module in chunk.modules()
            if isinstance(module, MoELayer) and isinstance(module.experts.forward, SonicExpertsForward)
        ]
        total_sonic += len(chunk_sonic)
        if ddp_holder is None:
            continue
        ddp_cfg = getattr(ddp_holder, "ddp_config", None)
        if getattr(ddp_cfg, "overlap_param_gather", False) or getattr(ddp_cfg, "overlap_grad_reduce", False):
            has_ddp_overlap = True
        for runner in chunk_sonic:
            runner.bind_ddp(ddp_holder)
            bound += 1
    if total_sonic > 0 and has_ddp_overlap and bound != total_sonic:
        raise RuntimeError(
            f"[sonic_moe] bound DDP on only {bound}/{total_sonic} SonicMoE layers while DDP overlap is enabled"
        )
    if bound:
        logger.info("[sonic_moe] bound DDP param-sync and fused main_grad on %d MoE layer(s)", bound)
    return model_chunks


def get_moe_kernel_backend_hook(backend: str):
    """Map a moe_kernel_backend name to its pre-wrap hook, or None for the stock backend."""
    if backend in (None, "", "te", "default"):
        return None
    if backend == "sonicmoe":
        return install_sonic_moe_experts
    raise ValueError(f"unknown moe_kernel_backend={backend!r}; expected 'te' or 'sonicmoe'")


def apply_moe_kernel_backend(model_provider, backend: str) -> None:
    """Register the experts-backend pre/post-wrap hooks on a provider, if the backend needs one."""
    hook = get_moe_kernel_backend_hook(backend)
    if hook is None:
        return
    if hasattr(model_provider, "register_pre_wrap_hook"):
        model_provider.register_pre_wrap_hook(hook)
    else:
        model_provider.pre_wrap_hooks.append(hook)
    if backend == "sonicmoe":
        if hasattr(model_provider, "register_post_wrap_hook"):
            model_provider.register_post_wrap_hook(bind_sonic_moe_ddp)
        elif hasattr(model_provider, "post_wrap_hooks"):
            model_provider.post_wrap_hooks.append(bind_sonic_moe_ddp)
    logger.info("[sonic_moe] registered pre/post_wrap_hook for moe_kernel_backend=%s", backend)

