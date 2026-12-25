"""Muon CPU 动量 offload，移植并精简自 search/Megatron-Bridge 的 mcore_patch.muon。

把 Muon 的动量缓冲放进 pinned host RAM，step 内逐参数 H2D→算→D2H→free，替掉 Adam 的
m+v 常驻显存。Standalone Megatron-LM plugin patch (no Megatron-LM source edits required).
`muon_momentum_cpu_offload=False` 时 hook 为 no-op，走原生路径。

fp32 master-weight 的 offload 不在这里，由 src/patches/muon_master_offload.py 负责
（`muon_master_cpu_offload` / `muon_master_stream`）。
"""

from __future__ import annotations

from collections import deque
import dataclasses
import inspect
import logging
import os
import sys
from typing import Callable, Dict, List, Literal, Optional, Tuple

import torch
from torch.optim.optimizer import ParamsT

import triton
import triton.language as tl

from megatron.core.process_groups_config import ProcessGroupCollection, resolve_gtp_remat_group
from megatron.core.utils import (
    get_pg_rank,
    get_pg_size,
    is_emerging_optimizers_min_version,
    log_single_rank,
)

import megatron.core.optimizer.emerging_optimizers as eopt_module
from megatron.core.optimizer.emerging_optimizers import TensorParallelMuon

from . import record

try:
    from emerging_optimizers import utils as emerging_utils
    from emerging_optimizers.orthogonalized_optimizers import get_muon_scale_factor
    from emerging_optimizers.orthogonalized_optimizers import muon_utils as eo_muon_utils
    from emerging_optimizers.orthogonalized_optimizers.muon_utils import newton_schulz

    HAVE_EMERGING_OPTIMIZERS = True
    _HAVE_BATCHED_NS = hasattr(eo_muon_utils, "batched_newton_schulz_step")
    _HAVE_BATCHED_SYRK = is_emerging_optimizers_min_version("0.5.0a0")
except ImportError:
    HAVE_EMERGING_OPTIMIZERS = False
    _HAVE_BATCHED_NS = False
    _HAVE_BATCHED_SYRK = False

_DEFAULT_NS_MAX_BATCH_BYTES = 2 * 1024**3


logger = logging.getLogger(__name__)


# patch_exports: setattr 到定义处，再按 id() 重写所有已加载模块里的引用。
def patch_exports(module, patch_map):
    old_to_new = {}
    for name, new_obj in patch_map.items():
        old_obj = getattr(module, name)
        old_to_new[id(old_obj)] = new_obj
        setattr(module, name, new_obj)
    for mod in list(sys.modules.values()):
        if mod is None:
            continue
        d = getattr(mod, "__dict__", None)
        if not d:
            continue
        for k, v in list(d.items()):
            new_obj = old_to_new.get(id(v))
            if new_obj is not None:
                d[k] = new_obj


# 配置字段注入: 把 muon_momentum_* / muon_master_* 开关声明为 OptimizerConfig dataclass 字段。
# pin_cpu_params 与 muon_ns_batch_size 上游已有;已声明字段自动 skip+log。
MUON_OFFLOAD_FIELDS: Dict[str, object] = {
    # 动量组:本模块消费。
    "muon_momentum_cpu_offload": False,
    "muon_momentum_overlap": True,
    "muon_d2h_max_inflight": 4,
    # master 组:src/patches/muon_master_offload.py 消费。
    "muon_master_cpu_offload": False,
    # 逐张量 master 流式搬运,要求 muon_master_cpu_offload=True。
    "muon_master_stream": False,
    # 跨步异步 master/momentum D2H/H2D 重叠（含 GPU-local NUMA pinned + 3D batch-slab），要求 muon_master_cpu_offload=True 且非 stream。
    "muon_master_async_overlap": False,
}

_FIELDS_DONE: set = set()


def _root_optimizer_config() -> type:
    from megatron.core.optimizer.optimizer_config import OptimizerConfig

    return OptimizerConfig


def _ensure_subclasses_imported() -> None:
    try:
        import megatron.training.config  # noqa: F401
    except ImportError:
        logger.warning(
            "[PATCH] muon_offload_fields: megatron.training.config not importable; "
            "only the mcore OptimizerConfig is extended."
        )


def _target_classes() -> List[type]:
    root = _root_optimizer_config()
    ordered: List[type] = [root]
    index = 0
    while index < len(ordered):
        for subclass in ordered[index].__subclasses__():
            if subclass not in ordered:
                ordered.append(subclass)
        index += 1
    return ordered


def _declare_field(cls: type, name: str, default) -> bool:
    declared = cls.__dict__.get("__dataclass_fields__")
    if declared is None:
        return False
    if name in declared:
        return False
    field = dataclasses.field(default=default)
    field.name = name
    field.type = type(default)
    field.kw_only = True
    field._field_type = dataclasses._FIELD
    declared[name] = field
    annotations = cls.__dict__.get("__annotations__")
    if annotations is None:
        annotations = {}
        setattr(cls, "__annotations__", annotations)
    annotations[name] = type(default)
    setattr(cls, name, default)
    return True


def _init_accepts(init: Callable[..., None], names: Tuple[str, ...]) -> bool:
    try:
        parameters = inspect.signature(init).parameters
    except (TypeError, ValueError):
        return False
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return True
    return all(name in parameters for name in names)


def _extended_signature(init: Callable[..., None], fields: Dict[str, object]) -> inspect.Signature:
    signature = inspect.signature(init)
    parameters = list(signature.parameters.values())
    cut = len(parameters)
    for position, parameter in enumerate(parameters):
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            cut = position
            break
    extra = [
        inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=default, annotation=type(default))
        for name, default in fields.items()
    ]
    return signature.replace(parameters=parameters[:cut] + extra + parameters[cut:])


def _extend_init(cls: type, fields: Dict[str, object]) -> bool:
    original = cls.__init__
    if _init_accepts(original, tuple(fields)):
        return False

    def __init__(self, *args, **kwargs) -> None:
        for name, default in fields.items():
            setattr(self, name, kwargs.pop(name, default))
        original(self, *args, **kwargs)

    __init__.__signature__ = _extended_signature(original, fields)
    __init__.__qualname__ = f"{cls.__qualname__}.__init__"
    __init__.__module__ = cls.__module__
    cls.__init__ = __init__
    return True


def _warn_on_upstream_drift(cls: type, name: str, default) -> None:
    upstream = {field.name: field for field in dataclasses.fields(cls)}.get(name)
    if upstream is None:
        return
    if upstream.default == default:
        logger.warning(
            "[PATCH] muon_offload_fields: %s.%s already declared upstream with same default "
            "(%r); patch is a no-op for it.",
            cls.__qualname__,
            name,
            default,
        )
    else:
        logger.warning(
            "[PATCH] muon_offload_fields: %s.%s declared upstream with default %r, not %r.",
            cls.__qualname__,
            name,
            upstream.default,
            default,
        )


def install_fields(fields: Dict[str, object] = None, tag: str = "muon_momentum_fields") -> None:
    """把 fields 注入所有 OptimizerConfig 子类；同一 tag 只跑一次。"""
    if fields is None:
        fields = MUON_OFFLOAD_FIELDS
    if tag in _FIELDS_DONE:
        return
    _FIELDS_DONE.add(tag)
    _ensure_subclasses_imported()
    touched: List[str] = []
    for cls in _target_classes():
        own = cls.__dict__.get("__dataclass_fields__")
        added = [name for name, default in fields.items() if _declare_field(cls, name, default)]
        if own is not None:
            for name, default in fields.items():
                if name not in added:
                    _warn_on_upstream_drift(cls, name, default)
        wrapped = _extend_init(cls, fields)
        if added or wrapped:
            touched.append(f"{cls.__module__}.{cls.__qualname__}(fields={added or 'kept'})")
    record(
        tag,
        bound=[
            f"{cls.__module__}.{cls.__qualname__}"
            for cls in _target_classes()
            if all(n in getattr(cls, "__dataclass_fields__", {}) for n in fields)
        ],
        skipped="no target config class carries these fields",
    )
    logger.warning(
        "[PATCH] %s applied: %s are real dataclass fields on %s",
        tag,
        ", ".join(fields),
        "; ".join(touched) or "<all already declared>",
    )


# 必须在任何 config 实例化/dump 之前跑；本模块由 pretrain.py 顶部 import。
install_fields()


# 运行期日志与流式 master 协同辅助函数。
def _rank() -> int:
    try:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank()
    except Exception:
        pass
    return 0


def _cuda_mem_str() -> str:
    if not torch.cuda.is_available():
        return "cuda-unavailable"
    alloc = torch.cuda.memory_allocated() / 1024**3
    reserved = torch.cuda.memory_reserved() / 1024**3
    max_alloc = torch.cuda.max_memory_allocated() / 1024**3
    return f"alloc={alloc:.2f}GiB reserved={reserved:.2f}GiB max_alloc={max_alloc:.2f}GiB"


def _extra_log_ranks() -> frozenset:
    raw = os.environ.get("MUON_OFFLOAD_LOG_RANKS", "")
    out = set()
    for tok in raw.replace(" ", "").split(","):
        if tok:
            try:
                out.add(int(tok))
            except ValueError:
                continue
    return frozenset(out)


def _master_stream_helpers():
    from qwen4_turbo.optimizer.muon_master_offload import offload_one, pin_like, reload_one

    return reload_one, offload_one, pin_like


try:
    from internal_medicine.backends.megatron import (
        has_active_optim_monitor as _has_active_optim_monitor,
        record_streamed_optim_pair as _RECORD_PAIR,
    )
except ImportError:

    def _RECORD_PAIR(*_args, **_kwargs) -> None:
        return

    def _has_active_optim_monitor() -> bool:
        return False


def _record_optim_pair(master, model_param, tp_group) -> None:
    """上报给 internal_medicine 的 optim 监控器,监控器不在就静默跳过。"""
    _RECORD_PAIR(master, model_param, tp_group)


def _muon_offload_log(msg: str, ranks=(0,)) -> None:
    r = _rank()
    if ranks is None or r in ranks or r in _extra_log_ranks():
        print(f"[MUON_OFFLOAD][rank{r}] {msg}\n", end="", flush=True)


@triton.jit
def _muon_pre_ns_pass1_kernel(
    g_ptrs_ptr,  # int64[B] device ptrs to contiguous 2D grads (BF16 or FP32)
    m_ptr,  # FP32[B, MN] contiguous 3D momentum slab (updated in-place)
    x_ptr,  # FP32[B, MN] contiguous 3D NS input scratch
    part_sq_ptr,  # FP32[B, NBLKS] deterministic partial sum of squares
    clip_ptr,  # FP32 scalar ptr (used when CLIP_IS_TENSOR=True)
    clip_scalar,  # float32 (used when HAS_CLIP=True and not CLIP_IS_TENSOR)
    one_minus_mom,  # float32 (1 - momentum)
    mom,  # float32 (momentum)
    MN: tl.constexpr,
    NBLKS: tl.constexpr,
    NESTEROV: tl.constexpr,
    HAS_CLIP: tl.constexpr,
    CLIP_IS_TENSOR: tl.constexpr,
    G_IS_BF16: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    pid_blk = tl.program_id(1)
    offs = pid_blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < MN

    if G_IS_BF16:
        g_base = tl.load(g_ptrs_ptr + b).to(tl.pointer_type(tl.bfloat16))
        g = tl.load(g_base + offs, mask=mask, other=0.0).to(tl.float32)
    else:
        g_base = tl.load(g_ptrs_ptr + b).to(tl.pointer_type(tl.float32))
        g = tl.load(g_base + offs, mask=mask, other=0.0)

    if CLIP_IS_TENSOR:
        c = tl.load(clip_ptr).to(tl.float32)
        g = g * c
    elif HAS_CLIP:
        g = g * clip_scalar

    base_b = b * MN
    m = tl.load(m_ptr + base_b + offs, mask=mask, other=0.0)
    # Match PyTorch CUDA lerp(m, g, 1 - mom) bit-for-bit.
    if one_minus_mom < 0.5:
        m_new = tl.fma(one_minus_mom, g - m, m)
    else:
        m_new = tl.fma(-mom, g - m, g)
    tl.store(m_ptr + base_b + offs, m_new, mask=mask)

    if NESTEROV:
        if mom < 0.5:
            x = tl.fma(mom, m_new - g, g)
        else:
            # Match PyTorch CUDA lerp(g, m_new, mom): b - (b - a) * (1.0f - w)
            x = m_new - (m_new - g) * (1.0 - mom)
    else:
        x = m_new
    tl.store(x_ptr + base_b + offs, x, mask=mask)

    sq = tl.sum(tl.where(mask, x * x, 0.0), axis=0)
    tl.store(part_sq_ptr + b * NBLKS + pid_blk, sq)


@triton.jit
def _muon_norm_to_bf16_kernel(
    x_ptr,  # FP32[B, M, N] contiguous
    out_ptr,  # BF16[B, M, N] if not TRANSPOSE else BF16[B, N, M]
    norm_sq_ptr,  # FP32[B]
    eps,  # float32 (1e-7, matching upstream newton_schulz)
    M: tl.constexpr,
    N: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    b = tl.program_id(0)
    pm = tl.program_id(1)
    pn = tl.program_id(2)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    mask = (rm[:, None] < M) & (rn[None, :] < N)

    nsq = tl.load(norm_sq_ptr + b)
    denom = tl.maximum(tl.sqrt_rn(nsq), eps)

    x_offs = b * (M * N) + rm[:, None] * N + rn[None, :]
    x = tl.load(x_ptr + x_offs, mask=mask, other=0.0)
    y = tl.div_rn(x, denom).to(tl.bfloat16)

    if TRANSPOSE:
        o_offs = b * (M * N) + rn[None, :] * M + rm[:, None]
    else:
        o_offs = x_offs
    tl.store(out_ptr + o_offs, y, mask=mask)


@triton.jit
def _muon_post_ns_update_kernel(
    p_ptrs_ptr,  # int64[B] device ptrs to FP32 master params
    mp_ptrs_ptr,  # int64[B] device ptrs to BF16 model params (unused if not HAS_MP)
    orth_ptr,  # BF16[B, M, N] if not TRANSPOSE else BF16[B, N, M]
    wd_alpha,  # float32 (-wd * lr for decoupled, 0.0 otherwise)
    scale,  # float32 (get_muon_scale_factor)
    extra_scale,  # float32 (extra_scale_factor)
    neg_lr,  # float32 (-lr)
    M: tl.constexpr,
    N: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    HAS_WD: tl.constexpr,
    HAS_MP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    b = tl.program_id(0)
    pm = tl.program_id(1)
    pn = tl.program_id(2)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    mask = (rm[:, None] < M) & (rn[None, :] < N)

    p_base = tl.load(p_ptrs_ptr + b).to(tl.pointer_type(tl.float32))
    p_offs = rm[:, None] * N + rn[None, :]
    p = tl.load(p_base + p_offs, mask=mask, other=0.0)

    if TRANSPOSE:
        o_offs = b * (M * N) + rn[None, :] * M + rm[:, None]
    else:
        o_offs = b * (M * N) + p_offs
    upd = tl.load(orth_ptr + o_offs, mask=mask, other=0.0).to(tl.float32)
    upd = (upd * scale) * extra_scale

    if HAS_WD:
        p = tl.fma(wd_alpha, p, p)
    p = tl.fma(neg_lr, upd, p)
    tl.store(p_base + p_offs, p, mask=mask)

    if HAS_MP:
        mp_base = tl.load(mp_ptrs_ptr + b).to(tl.pointer_type(tl.bfloat16))
        tl.store(mp_base + p_offs, p.to(tl.bfloat16), mask=mask)


class CpuOffloadTensorParallelMuon(TensorParallelMuon):
    """TensorParallelMuon with CPU momentum offload.

    每参数 H2D(CPU->GPU) -> GPU 算 -> D2H(GPU->CPU) -> free，step 内峰值动量=一个参数,步间=0。
    """

    def __init__(
        self,
        params: ParamsT,
        lr: float = 3e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        use_decoupled_weight_decay: bool = True,
        split_qkv: bool = False,
        is_qkv_fn: Callable[[torch.Tensor], bool] | None = None,
        qkv_split_shapes: tuple[int, int, int] | None = None,
        fp32_matmul_prec: str = "medium",
        coefficient_type: str = "quintic",
        num_ns_steps: int = 5,
        scale_mode: str = "spectral",
        extra_scale_factor: float = 1.0,
        pg_collection: Optional[ProcessGroupCollection] = None,
        tp_mode: Literal["blockwise", "duplicated", "distributed", "auto"] = "duplicated",
        use_syrk: bool = False,
        cpu_momentum_pin_memory: bool = True,
        cpu_momentum_overlap: bool = True,
        d2h_max_inflight: int = 1,
        ns_batch_size: int = 1,
        ns_max_batch_bytes: Optional[int] = None,
        numa_pin_memory: bool = True,
        **kwargs,
    ) -> None:
        if ns_batch_size < 1:
            raise ValueError(f"ns_batch_size must be at least 1, got {ns_batch_size}")
        super().__init__(
            params,
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            use_decoupled_weight_decay=use_decoupled_weight_decay,
            split_qkv=split_qkv,
            is_qkv_fn=is_qkv_fn,
            qkv_split_shapes=qkv_split_shapes,
            fp32_matmul_prec=fp32_matmul_prec,
            coefficient_type=coefficient_type,
            num_ns_steps=num_ns_steps,
            scale_mode=scale_mode,
            extra_scale_factor=extra_scale_factor,
            pg_collection=pg_collection,
            tp_mode=tp_mode,
            use_syrk=use_syrk,
            **kwargs,
        )

        has_cuda = torch.cuda.is_available()
        self.coefficient_type = coefficient_type
        self.scale_mode = scale_mode
        self.extra_scale_factor = extra_scale_factor
        self.ns_batch_size = int(ns_batch_size)
        env_max_bytes = os.environ.get("MUON_NS_MAX_BATCH_BYTES")
        self.ns_max_batch_bytes = (
            int(ns_max_batch_bytes)
            if ns_max_batch_bytes is not None
            else (int(env_max_bytes) if env_max_bytes is not None else _DEFAULT_NS_MAX_BATCH_BYTES)
        )
        self._can_batch_ns = HAVE_EMERGING_OPTIMIZERS and _HAVE_BATCHED_NS and (not use_syrk or _HAVE_BATCHED_SYRK)
        if self.ns_batch_size > 1 and not self._can_batch_ns:
            _muon_offload_log(
                f"WARNING: ns_batch_size={self.ns_batch_size} requested but batched NS unavailable "
                f"(batched_ns={_HAVE_BATCHED_NS}, use_syrk={use_syrk}, batched_syrk={_HAVE_BATCHED_SYRK}); "
                "falling back to single-param NS."
            )

        self.cpu_momentum_pin_memory = bool(cpu_momentum_pin_memory) and has_cuda
        self._numa_pin_memory = bool(numa_pin_memory) and self.cpu_momentum_pin_memory
        self.cpu_momentum_overlap = bool(cpu_momentum_overlap) and has_cuda
        self._cpu_momentum: dict[int, torch.Tensor] = {}
        if self.cpu_momentum_overlap:
            self._h2d_stream: Optional[torch.cuda.Stream] = torch.cuda.Stream()
            self._d2h_stream: Optional[torch.cuda.Stream] = torch.cuda.Stream()
        else:
            self._h2d_stream = None
            self._d2h_stream = None

        self._d2h_pending: list = []
        env_d2h = os.environ.get("MUON_D2H_MAX_INFLIGHT")
        self._d2h_max_inflight = (
            int(env_d2h) if (d2h_max_inflight == 1 and env_d2h is not None) else int(d2h_max_inflight)
        )
        self._h2d_prefetch = self.cpu_momentum_overlap and os.environ.get("MUON_H2D_PREFETCH", "1") == "1"
        self._logged_step_summary = False
        self._staged_model_params: bool = False

        # Cross-step 3D batch-slab async momentum offload + fused Triton Pre/Post-NS state
        # (activated only when wired by muon_master_offload under muon_master_async_overlap=True).
        self._async_mom_overlap: bool = False
        self._fused_triton_ns: bool = True
        self._deferred_grad_clip_scale: dict[int, object] = {}
        self._deferred_master_to_model: Optional[dict[int, torch.Tensor]] = None
        self._mom_slabs: dict[tuple[int, ...], torch.Tensor] = {}
        self._mom_slab_order: list[tuple[int, ...]] = []
        self._prefetched_mom_slabs: dict[tuple[int, ...], tuple[torch.Tensor, torch.cuda.Event]] = {}
        self._prefetched_mom_gpu: dict[int, tuple[torch.Tensor, torch.cuda.Event]] = {}
        self._deferred_mom_d2h_queue: deque = deque()
        self._inflight_mom_d2h_chunks: deque = deque()
        self._mom_h2d_cap_bytes: int = 0
        self._mom_step_h2d_cap_bytes: int = 0
        self._mom_d2h_defer_max_bytes: int = 0
        self._mom_d2h_defer_cap_bytes: int = 0
        self._mom_slab_d2h_max_inflight: int = 12
        self._mom_async_h2d_hits: int = 0
        self._mom_async_h2d_misses: int = 0
        self._mom_async_step_count: int = 0
        self._ptr_cpu_buf: Optional[torch.Tensor] = None
        self._ptr_h2d_evt: Optional[torch.cuda.Event] = None

        num_params = sum(len(g["params"]) for g in self.param_groups)
        _muon_offload_log(
            f"__init__ {self.__class__.__name__}: num_params={num_params} momentum_offload=True "
            f"pin_memory={self.cpu_momentum_pin_memory} overlap={self.cpu_momentum_overlap} "
            f"h2d_prefetch={self._h2d_prefetch} d2h_max_inflight={self._d2h_max_inflight} "
            f"ns_batch_size={self.ns_batch_size} ns_max_batch_bytes={self.ns_max_batch_bytes}"
        )

    def _drain_d2h_pending(self, keep: int = 0) -> None:
        while len(self._d2h_pending) > keep:
            evt, *_refs = self._d2h_pending.pop(0)
            evt.synchronize()

    def _drain_d2h_nonblocking(self) -> None:
        while self._d2h_pending and self._d2h_pending[0][0].query():
            self._d2h_pending.pop(0)

    def _has_default_update_hooks(self) -> bool:
        return (
            type(self).pre_weight_update_fn_inplace is TensorParallelMuon.pre_weight_update_fn_inplace
            and type(self).post_weight_update_fn_inplace is TensorParallelMuon.post_weight_update_fn_inplace
            and "pre_weight_update_fn_inplace" not in self.__dict__
            and "post_weight_update_fn_inplace" not in self.__dict__
        )

    def _can_use_foreach_update(self) -> bool:
        return self._has_default_update_hooks()

    def _has_async_mom_d2h_work(self) -> bool:
        return bool(self._deferred_mom_d2h_queue or self._inflight_mom_d2h_chunks)

    @torch.no_grad()
    def _drain_async_mom_d2h(self, block: bool = False) -> int:
        drained = 0
        q = self._inflight_mom_d2h_chunks
        while q:
            evt, _gpu_ref = q[0]
            if not block and not evt.query():
                break
            q.popleft()
            if block:
                evt.synchronize()
            drained += 1
        return drained

    @torch.no_grad()
    def _issue_async_mom_d2h_chunks(self, max_chunks: int | None = None) -> int:
        self._drain_async_mom_d2h(block=False)
        pending = self._deferred_mom_d2h_queue
        if not pending:
            return 0
        if not torch.cuda.is_available():
            pending.clear()
            return 0
        if self._d2h_stream is None:
            self._d2h_stream = torch.cuda.Stream()
        d2h_stream = self._d2h_stream
        issued = 0
        while pending and (max_chunks is None or issued < max_chunks):
            cpu_dst, gpu_src, ready_evt = pending.popleft()
            if ready_evt is not None:
                d2h_stream.wait_event(ready_evt)
            with torch.cuda.stream(d2h_stream):
                cpu_dst.copy_(gpu_src, non_blocking=True)
                evt = torch.cuda.Event()
                evt.record(d2h_stream)
            # Keep strong reference to gpu_src until evt completes (zero record_stream).
            self._inflight_mom_d2h_chunks.append((evt, gpu_src))
            issued += 1
        return issued

    @torch.no_grad()
    def flush_async_mom_d2h(self, sync: bool = True) -> None:
        if self._deferred_mom_d2h_queue:
            self._issue_async_mom_d2h_chunks(max_chunks=None)
        if self._inflight_mom_d2h_chunks:
            self._drain_async_mom_d2h(block=sync)

    @torch.no_grad()
    def discard_async_mom_h2d(self) -> None:
        if self._prefetched_mom_slabs:
            for _dst, evt in self._prefetched_mom_slabs.values():
                evt.synchronize()
            self._prefetched_mom_slabs.clear()
        if self._prefetched_mom_gpu:
            for _dst, evt in self._prefetched_mom_gpu.values():
                evt.synchronize()
            self._prefetched_mom_gpu.clear()

    @torch.no_grad()
    def _ensure_mom_slab(
        self, batch_params: list[torch.Tensor], device: torch.device
    ) -> Optional[Tuple[tuple[int, ...], torch.Tensor]]:
        if len(batch_params) <= 1:
            return None
        p0 = batch_params[0]
        if p0.ndim != 2 or p0.dtype != torch.float32:
            return None
        shape0 = p0.shape
        if any(p.shape != shape0 or p.dtype != torch.float32 for p in batch_params[1:]):
            return None
        slab_key = tuple(id(p) for p in batch_params)
        cpu_slab = self._mom_slabs.get(slab_key)
        if cpu_slab is not None:
            return slab_key, cpu_slab

        from qwen4_turbo.optimizer import muon_master_offload as _mmo

        numa_en = bool(getattr(self, "_numa_pin_memory", True)) and self.cpu_momentum_pin_memory
        dev = self._resolve_numa_device(device)
        with _mmo.numa_local_pin_scope(dev, enabled=numa_en):
            cpu_slab = torch.zeros(
                (len(batch_params), shape0[0], shape0[1]),
                dtype=torch.float32,
                device="cpu",
                pin_memory=self.cpu_momentum_pin_memory,
            )
        for i, p in enumerate(batch_params):
            pid = id(p)
            old_buf = self._cpu_momentum.get(pid)
            if old_buf is None:
                old_buf = self.state.get(p, {}).get("momentum_buffer")
            if isinstance(old_buf, torch.Tensor):
                cpu_slab[i].copy_(old_buf.to(device="cpu", non_blocking=False))
            view = cpu_slab[i]
            self._cpu_momentum[pid] = view
            self.state[p]["momentum_buffer"] = view
        self._mom_slabs[slab_key] = cpu_slab
        if slab_key not in self._mom_slab_order:
            self._mom_slab_order.append(slab_key)
        return slab_key, cpu_slab

    @torch.no_grad()
    def step_async_mom_prefetch(
        self,
        *,
        force_all: bool = False,
        max_slabs: int = 6,
        max_inflight: int = 8,
    ) -> int:
        if not self._async_mom_overlap or not self.cpu_momentum_overlap or not torch.cuda.is_available():
            return 0
        if self._has_async_mom_d2h_work():
            self.flush_async_mom_d2h(sync=True)
        if not self._mom_slab_order and not self._cpu_momentum:
            return 0

        dev = torch.device("cuda", torch.cuda.current_device())
        cap = int(self._mom_h2d_cap_bytes)
        cur_stream = torch.cuda.current_stream()
        h2d_stream = self._h2d_stream
        active_inflight = 0
        if not force_all:
            active_inflight = sum(1 for _d, e in self._prefetched_mom_slabs.values() if not e.query()) + sum(
                1 for _d, e in self._prefetched_mom_gpu.values() if not e.query()
            )
        launched = 0
        covered_pids: set[int] = set()

        for slab_key in self._mom_slab_order:
            covered_pids.update(slab_key)
            if slab_key in self._prefetched_mom_slabs:
                continue
            cpu_slab = self._mom_slabs.get(slab_key)
            if cpu_slab is None:
                continue
            if not force_all and (launched >= max_slabs or active_inflight >= max_inflight):
                break
            nbytes = cpu_slab.numel() * cpu_slab.element_size()
            if not force_all and cap > 0 and (torch.cuda.memory_allocated(dev) + nbytes > cap):
                break
            # Allocate on default stream so all slabs stay in the single default caching allocator pool.
            dst = torch.empty(cpu_slab.shape, dtype=cpu_slab.dtype, device=dev)
            alloc_evt = torch.cuda.Event()
            alloc_evt.record(cur_stream)
            h2d_stream.wait_event(alloc_evt)
            with torch.cuda.stream(h2d_stream):
                dst.copy_(cpu_slab, non_blocking=True)
                copy_evt = torch.cuda.Event()
                copy_evt.record(h2d_stream)
            self._prefetched_mom_slabs[slab_key] = (dst, copy_evt)
            launched += 1
            active_inflight += 1

        # Also prefetch any non-slab single parameters.
        for pid, cpu_buf in self._cpu_momentum.items():
            if pid in covered_pids or pid in self._prefetched_mom_gpu:
                continue
            if not force_all and (launched >= max_slabs or active_inflight >= max_inflight):
                break
            nbytes = cpu_buf.numel() * cpu_buf.element_size()
            if not force_all and cap > 0 and (torch.cuda.memory_allocated(dev) + nbytes > cap):
                break
            dst = torch.empty(cpu_buf.shape, dtype=cpu_buf.dtype, device=dev)
            alloc_evt = torch.cuda.Event()
            alloc_evt.record(cur_stream)
            h2d_stream.wait_event(alloc_evt)
            with torch.cuda.stream(h2d_stream):
                dst.copy_(cpu_buf, non_blocking=True)
                copy_evt = torch.cuda.Event()
                copy_evt.record(h2d_stream)
            self._prefetched_mom_gpu[pid] = (dst, copy_evt)
            launched += 1
            active_inflight += 1

        return launched

    def _classify_batch_clip(self, batch_params: list[torch.Tensor]) -> tuple[str, Optional[object]]:
        """Classify deferred grad clip scale across a batch: ('none'|'float'|'tensor'|'mixed', val)."""
        scales = self._deferred_grad_clip_scale
        if not scales:
            return "none", None
        vals = [scales.get(id(p)) for p in batch_params]
        if all(v is None for v in vals):
            return "none", None
        first = vals[0]
        if first is None:
            return "mixed", None
        if isinstance(first, torch.Tensor):
            if (
                first.is_cuda
                and first.dtype == torch.float32
                and first.numel() == 1
                and first.is_contiguous()
                and all(v is first for v in vals[1:])
            ):
                return "tensor", first
            return "mixed", None
        try:
            f0 = float(first)
        except (TypeError, ValueError):
            return "mixed", None
        for v in vals[1:]:
            if v is None or isinstance(v, torch.Tensor):
                return "mixed", None
            try:
                if float(v) != f0:
                    return "mixed", None
            except (TypeError, ValueError):
                return "mixed", None
        if f0 == 1.0:
            return "none", None
        return "float", f0

    def _can_use_fused_triton_ns(
        self,
        batch_params: list[torch.Tensor],
        tp_group: Optional[torch.distributed.ProcessGroup],
        clip_mode: str,
    ) -> bool:
        if (
            not self._fused_triton_ns
            or len(batch_params) <= 1
            or self.fp32_matmul_prec != "medium"
            or self.use_syrk
            or not HAVE_EMERGING_OPTIMIZERS
            or not _HAVE_BATCHED_NS
            or self.coefficient_type not in eo_muon_utils._COEFFICIENT_SETS
            or getattr(self, "weight_decay_method", "decoupled") != "decoupled"
            or not self._has_default_update_hooks()
            or torch.are_deterministic_algorithms_enabled()
            or clip_mode == "mixed"
        ):
            return False
        if tp_group is not None and get_pg_size(tp_group) > 1:
            return False
        p0 = batch_params[0]
        g0 = p0.grad
        if (
            p0.ndim != 2
            or not p0.data.is_cuda
            or p0.data.dtype != torch.float32
            or not p0.data.is_contiguous()
            or g0 is None
            or not g0.is_cuda
            or g0.dtype not in (torch.bfloat16, torch.float32)
            or g0.shape != p0.shape
            or not g0.is_contiguous()
        ):
            return False
        shape0 = p0.shape
        gdtype0 = g0.dtype
        dev0 = p0.data.device
        for p in batch_params[1:]:
            g = p.grad
            if (
                p.ndim != 2
                or not p.data.is_cuda
                or p.data.device != dev0
                or p.data.dtype != torch.float32
                or p.shape != shape0
                or not p.data.is_contiguous()
                or g is None
                or not g.is_cuda
                or g.device != dev0
                or g.dtype != gdtype0
                or g.shape != shape0
                or not g.is_contiguous()
            ):
                return False
        return True

    @torch.no_grad()
    def _step_async_slab(
        self,
        batches: list[tuple[dict, list[torch.Tensor], object, Optional[int]]],
        current_stream: torch.cuda.Stream,
    ) -> None:
        if self._has_async_mom_d2h_work():
            self.flush_async_mom_d2h(sync=True)
        if not batches:
            self.discard_async_mom_h2d()
            return

        dev = torch.device("cuda", torch.cuda.current_device())
        total_mem = torch.cuda.get_device_properties(dev).total_memory
        step_h2d_cap = int(self._mom_step_h2d_cap_bytes) if self._mom_step_h2d_cap_bytes > 0 else int(total_mem * 0.74)
        deferred_to_model = getattr(self, "_deferred_master_to_model", None)
        monitor_active = _has_active_optim_monitor()
        allow_inline_mp = deferred_to_model is not None and not monitor_active

        # Snapshot which params were already prefetched prior to step() for hit accounting.
        pre_step_slab_keys = set(self._prefetched_mom_slabs.keys())
        pre_step_gpu_pids = set(self._prefetched_mom_gpu.keys())

        # Ensure contiguous 3D slabs for all eligible multi-param batches and precompute metadata.
        n_batches = len(batches)
        slab_keys: list[Optional[tuple[int, ...]]] = [None] * n_batches
        slab_bytes: list[int] = [0] * n_batches
        clip_infos: list[tuple[str, Optional[object]]] = [("none", None)] * n_batches
        fused_flags: list[bool] = [False] * n_batches
        fuse_mp_flags: list[bool] = [False] * n_batches

        ptr_g_all: list[int] = []
        ptr_p_all: list[int] = []
        ptr_mp_all: list[int] = []
        ptr_offsets: list[tuple[int, int]] = [(0, 0)] * n_batches
        max_fused_elems = 0

        for idx, (_group, bp, tp_group, _pdim) in enumerate(batches):
            slab_info = self._ensure_mom_slab(bp, dev)
            if slab_info is not None:
                sk, cpu_slab = slab_info
                slab_keys[idx] = sk
                slab_bytes[idx] = cpu_slab.numel() * cpu_slab.element_size()
            else:
                for p in bp:
                    self._ensure_cpu_momentum(p, p.grad)

            clip_mode, clip_val = self._classify_batch_clip(bp)
            clip_infos[idx] = (clip_mode, clip_val)
            if slab_keys[idx] is not None and self._can_use_fused_triton_ns(bp, tp_group, clip_mode):
                fused_flags[idx] = True
                max_fused_elems = max(max_fused_elems, len(bp) * bp[0].numel())
                can_mp = False
                mp_list = None
                if allow_inline_mp:
                    mps = [deferred_to_model.get(id(p)) for p in bp]
                    if all(
                        mp is not None
                        and mp.is_cuda
                        and mp.device == dev
                        and mp.dtype == torch.bfloat16
                        and mp.shape == p.shape
                        and mp.is_contiguous()
                        for mp, p in zip(mps, bp)
                    ):
                        can_mp = True
                        mp_list = mps
                fuse_mp_flags[idx] = can_mp
                start_off = len(ptr_g_all)
                for i_p, p in enumerate(bp):
                    ptr_g_all.append(p.grad.data_ptr())
                    ptr_p_all.append(p.data.data_ptr())
                    ptr_mp_all.append(mp_list[i_p].data_ptr() if can_mp else 0)
                ptr_offsets[idx] = (start_off, len(bp))

        ptr_table_gpu = None
        total_ptrs = len(ptr_g_all)
        if total_ptrs > 0:
            # Ensure the prior step's async H2D copy finished reading the persistent pinned buffer.
            if self._ptr_h2d_evt is not None:
                self._ptr_h2d_evt.synchronize()
                self._ptr_h2d_evt = None
            need_elems = 3 * total_ptrs
            buf = self._ptr_cpu_buf
            if buf is None or buf.numel() < need_elems:
                cap_elems = 3 * max(total_ptrs, 4096)
                buf = torch.empty(
                    (cap_elems,),
                    dtype=torch.int64,
                    device="cpu",
                    pin_memory=self.cpu_momentum_pin_memory,
                )
                self._ptr_cpu_buf = buf
            # Contiguous (3, total_ptrs) view backed by the 1D pinned buffer keeps H2D true async DMA.
            sub = buf[:need_elems].view(3, total_ptrs)
            arr = sub.numpy()
            arr[0] = ptr_g_all
            arr[1] = ptr_p_all
            arr[2] = ptr_mp_all
            ptr_table_gpu = sub.to(dev, non_blocking=True)
            ptr_evt = torch.cuda.Event()
            ptr_evt.record(current_stream)
            self._ptr_h2d_evt = ptr_evt

        # Precompute suffix slab bytes so tail <= _mom_d2h_defer_max_bytes defers cleanly to MB-0 fwd.
        suffix_slab_bytes = [0] * n_batches
        running_bytes = 0
        for idx in range(n_batches - 1, -1, -1):
            running_bytes += slab_bytes[idx]
            suffix_slab_bytes[idx] = running_bytes

        # Memory-recycling rolling H2D prefetch cursor inside step().
        # Completed D2H slabs (whose d2h_evt.query() is already True) are recycled into
        # `recycled_slabs[shape]` only while remaining H2D slabs still need staging.
        h2d_cursor = 0
        h2d_stream = self._h2d_stream
        recycled_slabs: dict[tuple[int, ...], list[torch.Tensor]] = {}
        # Single flat reusable FP32 + BF16 scratch buffers (avoids multi-shape VRAM hoarding).
        scratch_x_flat = (
            torch.empty((max_fused_elems,), dtype=torch.float32, device=dev) if max_fused_elems > 0 else None
        )
        scratch_bf16_flat = (
            torch.empty((max_fused_elems,), dtype=torch.bfloat16, device=dev) if max_fused_elems > 0 else None
        )

        def _reclaim_completed_d2h(keep: Optional[int] = None) -> None:
            while self._d2h_pending:
                if keep is None:
                    if not self._d2h_pending[0][0].query():
                        break
                    _evt, slab_ref = self._d2h_pending.pop(0)
                else:
                    if len(self._d2h_pending) <= keep:
                        break
                    evt, slab_ref = self._d2h_pending.pop(0)
                    evt.synchronize()
                if (
                    h2d_cursor < n_batches
                    and isinstance(slab_ref, torch.Tensor)
                    and slab_ref.ndim == 3
                    and slab_ref.dtype == torch.float32
                ):
                    bucket = recycled_slabs.get(slab_ref.shape)
                    if bucket is None:
                        recycled_slabs[slab_ref.shape] = [slab_ref]
                    elif len(bucket) < 2:
                        bucket.append(slab_ref)

        def _roll_step_h2d(cur_idx: int) -> None:
            nonlocal h2d_cursor
            _reclaim_completed_d2h(keep=None)
            while h2d_cursor < n_batches:
                sk = slab_keys[h2d_cursor]
                must_prefetch = h2d_cursor <= cur_idx + 2
                if sk is not None:
                    if sk in self._prefetched_mom_slabs:
                        h2d_cursor += 1
                        continue
                    cpu_slab = self._mom_slabs[sk]
                    nbytes = slab_bytes[h2d_cursor]
                    bucket = recycled_slabs.get(cpu_slab.shape)
                    if bucket:
                        # Already idle on GPU (d2h_evt completed) -> immediate DMA with zero current_stream wait!
                        dst = bucket.pop()
                        with torch.cuda.stream(h2d_stream):
                            dst.copy_(cpu_slab, non_blocking=True)
                            copy_evt = torch.cuda.Event()
                            copy_evt.record(h2d_stream)
                    else:
                        if not must_prefetch and (torch.cuda.memory_allocated(dev) + nbytes > step_h2d_cap):
                            break
                        dst = torch.empty(cpu_slab.shape, dtype=cpu_slab.dtype, device=dev)
                        alloc_evt = torch.cuda.Event()
                        alloc_evt.record(current_stream)
                        h2d_stream.wait_event(alloc_evt)
                        with torch.cuda.stream(h2d_stream):
                            dst.copy_(cpu_slab, non_blocking=True)
                            copy_evt = torch.cuda.Event()
                            copy_evt.record(h2d_stream)
                    self._prefetched_mom_slabs[sk] = (dst, copy_evt)
                    h2d_cursor += 1
                else:
                    bp = batches[h2d_cursor][1]
                    need_any = any(id(p) not in self._prefetched_mom_gpu for p in bp)
                    if not need_any:
                        h2d_cursor += 1
                        continue
                    nbytes = sum(
                        self._cpu_momentum[id(p)].numel() * self._cpu_momentum[id(p)].element_size()
                        for p in bp
                        if id(p) not in self._prefetched_mom_gpu
                    )
                    if not must_prefetch and (torch.cuda.memory_allocated(dev) + nbytes > step_h2d_cap):
                        break
                    for p in bp:
                        pid = id(p)
                        if pid in self._prefetched_mom_gpu:
                            continue
                        cpu_buf = self._cpu_momentum[pid]
                        dst = torch.empty(cpu_buf.shape, dtype=cpu_buf.dtype, device=dev)
                        alloc_evt = torch.cuda.Event()
                        alloc_evt.record(current_stream)
                        h2d_stream.wait_event(alloc_evt)
                        with torch.cuda.stream(h2d_stream):
                            dst.copy_(cpu_buf, non_blocking=True)
                            copy_evt = torch.cuda.Event()
                            copy_evt.record(h2d_stream)
                        self._prefetched_mom_gpu[pid] = (dst, copy_evt)
                    h2d_cursor += 1

        def _schedule_slab_d2h(cpu_slab: torch.Tensor, gpu_slab: torch.Tensor, b_idx: int) -> None:
            nonlocal deferred_bytes_used, deferred_slabs
            m_ready_evt = torch.cuda.Event()
            m_ready_evt.record(current_stream)
            defer_this = (
                self._mom_d2h_defer_max_bytes > 0
                and deferred_bytes_used + slab_bytes[b_idx] <= self._mom_d2h_defer_max_bytes
                and suffix_slab_bytes[b_idx] <= self._mom_d2h_defer_max_bytes
                and (
                    self._mom_d2h_defer_cap_bytes <= 0
                    or torch.cuda.memory_allocated(dev) <= self._mom_d2h_defer_cap_bytes
                )
            )
            if defer_this:
                self._deferred_mom_d2h_queue.append((cpu_slab, gpu_slab, m_ready_evt))
                deferred_bytes_used += slab_bytes[b_idx]
                deferred_slabs += 1
                return
            _reclaim_completed_d2h(keep=None)
            _reclaim_completed_d2h(keep=max(0, self._mom_slab_d2h_max_inflight - 1))
            self._d2h_stream.wait_event(m_ready_evt)
            with torch.cuda.stream(self._d2h_stream):
                cpu_slab.copy_(gpu_slab, non_blocking=True)
                d2h_evt = torch.cuda.Event()
                d2h_evt.record(self._d2h_stream)
            self._d2h_pending.append((d2h_evt, gpu_slab))

        deferred_bytes_used = 0
        deferred_slabs = 0
        hits = 0
        misses = 0
        fused_batches = 0
        all_model_params_written = allow_inline_mp

        # Kick off initial rolling H2D window before entering compute loop.
        _roll_step_h2d(0)
        if h2d_cursor >= n_batches and recycled_slabs:
            recycled_slabs.clear()

        for idx, (group, batch_params, tp_group, partition_dim) in enumerate(batches):
            momentum_coef = group["momentum"]
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            sk = slab_keys[idx]
            clip_mode, clip_val = clip_infos[idx]

            if sk is not None:
                cpu_slab = self._mom_slabs[sk]
                staged = self._prefetched_mom_slabs.pop(sk, None)
                if staged is not None:
                    m_slab, h2d_evt = staged
                    current_stream.wait_event(h2d_evt)
                    if sk in pre_step_slab_keys:
                        hits += len(batch_params)
                    else:
                        misses += len(batch_params)
                else:
                    misses += len(batch_params)
                    m_slab = torch.empty(cpu_slab.shape, dtype=cpu_slab.dtype, device=dev)
                    alloc_evt = torch.cuda.Event()
                    alloc_evt.record(current_stream)
                    h2d_stream.wait_event(alloc_evt)
                    with torch.cuda.stream(h2d_stream):
                        m_slab.copy_(cpu_slab, non_blocking=True)
                        h2d_evt = torch.cuda.Event()
                        h2d_evt.record(h2d_stream)
                    current_stream.wait_event(h2d_evt)

                if fused_flags[idx]:
                    fused_batches += 1
                    B_, M, N = m_slab.shape
                    MN = M * N
                    transpose = M > N
                    off, cnt = ptr_offsets[idx]
                    g_ptrs = ptr_table_gpu[0, off : off + cnt]
                    p_ptrs = ptr_table_gpu[1, off : off + cnt]
                    mp_ptrs = ptr_table_gpu[2, off : off + cnt]

                    slab_numel = B_ * MN
                    x_fp32 = scratch_x_flat[:slab_numel].view(B_, M, N)
                    BLOCK = 2048
                    nblks = triton.cdiv(MN, BLOCK)
                    part_sq = torch.empty((B_, nblks), dtype=torch.float32, device=dev)
                    clip_is_tensor = clip_mode == "tensor"
                    has_clip = clip_mode in ("tensor", "float")
                    clip_ptr_arg = clip_val if clip_is_tensor else part_sq
                    clip_scalar_arg = float(clip_val) if clip_mode == "float" else 1.0
                    g_is_bf16 = batch_params[0].grad.dtype == torch.bfloat16

                    _muon_pre_ns_pass1_kernel[(B_, nblks)](
                        g_ptrs,
                        m_slab,
                        x_fp32,
                        part_sq,
                        clip_ptr_arg,
                        clip_scalar_arg,
                        float(1.0 - momentum_coef),
                        float(momentum_coef),
                        MN=MN,
                        NBLKS=nblks,
                        NESTEROV=bool(self.nesterov),
                        HAS_CLIP=has_clip,
                        CLIP_IS_TENSOR=clip_is_tensor,
                        G_IS_BF16=g_is_bf16,
                        BLOCK=BLOCK,
                        num_warps=8,
                    )

                    # m_slab is finalized and no longer read by current_stream -> launch early D2H now!
                    _schedule_slab_d2h(cpu_slab, m_slab, idx)
                    del m_slab

                    norm_sq = part_sq.sum(dim=1)
                    del part_sq

                    bf16_shape = (B_, N, M) if transpose else (B_, M, N)
                    X_bf16 = scratch_bf16_flat[:slab_numel].view(bf16_shape)
                    BM, BN = 32, 64
                    _muon_norm_to_bf16_kernel[(B_, triton.cdiv(M, BM), triton.cdiv(N, BN))](
                        x_fp32,
                        X_bf16,
                        norm_sq,
                        1e-7,
                        M=M,
                        N=N,
                        TRANSPOSE=transpose,
                        BM=BM,
                        BN=BN,
                        num_warps=4,
                    )
                    del norm_sq

                    coeff_sets = eo_muon_utils._COEFFICIENT_SETS[self.coefficient_type]
                    repeat_last = self.coefficient_type in ("polar_express", "cans", "deepseekv4")
                    iter_mode = "repeat_last" if repeat_last else "cycle"
                    coeff_iter = eo_muon_utils.get_coefficient_iterator(self.num_ns_steps, coeff_sets, mode=iter_mode)
                    with emerging_utils.fp32_matmul_precision(self.fp32_matmul_prec):
                        for a_c, b_c, c_c in coeff_iter:
                            X_bf16 = eo_muon_utils.batched_newton_schulz_step(X_bf16, a_c, b_c, c_c, tp_group=None)

                    scale = float(get_muon_scale_factor(M, N, mode=self.scale_mode))
                    can_mp = fuse_mp_flags[idx]
                    _muon_post_ns_update_kernel[(B_, triton.cdiv(M, BM), triton.cdiv(N, BN))](
                        p_ptrs,
                        mp_ptrs,
                        X_bf16,
                        float(-weight_decay * lr),
                        scale,
                        float(self.extra_scale_factor),
                        float(-lr),
                        M=M,
                        N=N,
                        TRANSPOSE=transpose,
                        HAS_WD=(weight_decay != 0.0),
                        HAS_MP=can_mp,
                        BM=BM,
                        BN=BN,
                        num_warps=4,
                    )
                    del X_bf16

                    if not can_mp and allow_inline_mp:
                        mps = [deferred_to_model.get(id(p)) for p in batch_params]
                        valid_pairs = [(mp, p.data) for mp, p in zip(mps, batch_params) if mp is not None]
                        if valid_pairs:
                            torch._foreach_copy_([x[0] for x in valid_pairs], [x[1] for x in valid_pairs])
                        if len(valid_pairs) != len(batch_params):
                            all_model_params_written = False
                else:
                    # Exact PyTorch 3D-slab fallback (L2 wd, TP>1, FP32 NS, custom hooks, deterministic, mixed clip).
                    g_batch = torch.empty(m_slab.shape, dtype=torch.float32, device=dev)
                    torch.stack([p.grad for p in batch_params], dim=0, out=g_batch)
                    if clip_mode in ("tensor", "float"):
                        g_batch.mul_(clip_val)
                    elif clip_mode == "mixed":
                        for i_p, p in enumerate(batch_params):
                            cs = self._deferred_grad_clip_scale.get(id(p))
                            if cs is not None:
                                g_batch[i_p].mul_(cs)

                    need_l2_wd = getattr(self, "weight_decay_method", "decoupled") == "l2"
                    if weight_decay != 0.0:
                        if need_l2_wd:
                            for i_p, p in enumerate(batch_params):
                                g_batch[i_p].add_(p.data, alpha=weight_decay)
                        elif self._can_use_foreach_update():
                            torch._foreach_add_(batch_params, batch_params, alpha=(-weight_decay * lr))
                        else:
                            for i_p, p in enumerate(batch_params):
                                self._apply_weight_decay_inplace(p, g_batch[i_p], lr, weight_decay)

                    m_slab.lerp_(g_batch, 1.0 - momentum_coef)
                    if self.nesterov:
                        x_batch = g_batch.lerp_(m_slab, momentum_coef)
                    else:
                        del g_batch
                        x_batch = m_slab.clone()

                    # m_slab is finalized and no longer read by current_stream -> launch early D2H now!
                    _schedule_slab_d2h(cpu_slab, m_slab, idx)
                    del m_slab

                    orth_batch = self._orthogonalize_batch(x_batch, tp_group, partition_dim)
                    del x_batch

                    if self._can_use_foreach_update():
                        torch._foreach_add_(batch_params, list(orth_batch.unbind(0)), alpha=-lr)
                    else:
                        for p, upd in zip(batch_params, orth_batch.unbind(0)):
                            self.pre_weight_update_fn_inplace(p, upd)
                            p.add_(upd, alpha=-lr)
                            self.post_weight_update_fn_inplace(p)
                    del orth_batch

                    if allow_inline_mp:
                        mps = [deferred_to_model.get(id(p)) for p in batch_params]
                        valid_pairs = [(mp, p.data) for mp, p in zip(mps, batch_params) if mp is not None]
                        if valid_pairs:
                            torch._foreach_copy_([x[0] for x in valid_pairs], [x[1] for x in valid_pairs])
                        if len(valid_pairs) != len(batch_params):
                            all_model_params_written = False
            else:
                # Single-param or non-slab batch fallback.
                need_l2_wd = getattr(self, "weight_decay_method", "decoupled") == "l2"
                for p in batch_params:
                    pid = id(p)
                    cpu_buf = self._cpu_momentum[pid]
                    staged = self._prefetched_mom_gpu.pop(pid, None)
                    if staged is not None:
                        gpu_m, h2d_evt = staged
                        current_stream.wait_event(h2d_evt)
                        if pid in pre_step_gpu_pids:
                            hits += 1
                        else:
                            misses += 1
                    else:
                        misses += 1
                        gpu_m = torch.empty(cpu_buf.shape, dtype=cpu_buf.dtype, device=dev)
                        alloc_evt = torch.cuda.Event()
                        alloc_evt.record(current_stream)
                        h2d_stream.wait_event(alloc_evt)
                        with torch.cuda.stream(h2d_stream):
                            gpu_m.copy_(cpu_buf, non_blocking=True)
                            h2d_evt = torch.cuda.Event()
                            h2d_evt.record(h2d_stream)
                        current_stream.wait_event(h2d_evt)

                    cs = self._deferred_grad_clip_scale.get(pid)
                    if p.grad.dtype != torch.float32:
                        grad = p.grad.float()
                        if cs is not None:
                            grad.mul_(cs)
                    elif cs is not None or (need_l2_wd and weight_decay != 0.0):
                        grad = p.grad.clone()
                        if cs is not None:
                            grad.mul_(cs)
                    else:
                        grad = p.grad

                    self._apply_weight_decay_inplace(p, grad, lr, weight_decay)
                    gpu_m.lerp_(grad, 1.0 - momentum_coef)
                    if self.nesterov:
                        update = grad.lerp(gpu_m, momentum_coef)
                    else:
                        update = gpu_m.clone()
                    del grad

                    m_ready_evt = torch.cuda.Event()
                    m_ready_evt.record(current_stream)
                    self._drain_d2h_nonblocking()
                    self._d2h_stream.wait_event(m_ready_evt)
                    with torch.cuda.stream(self._d2h_stream):
                        cpu_buf.copy_(gpu_m, non_blocking=True)
                        d2h_evt = torch.cuda.Event()
                        d2h_evt.record(self._d2h_stream)
                    self._d2h_pending.append((d2h_evt, gpu_m))
                    del gpu_m

                    group_kwargs = {k: v for k, v in group.items() if k != "params"}
                    with emerging_utils.fp32_matmul_precision(self.fp32_matmul_prec):
                        update = self.orthogonalize(p, update, **group_kwargs)
                    self.pre_weight_update_fn_inplace(p, update)
                    p.add_(update, alpha=-lr)
                    self.post_weight_update_fn_inplace(p)
                    del update

                    if allow_inline_mp:
                        mp = deferred_to_model.get(pid)
                        if mp is not None:
                            mp.data.copy_(p.data)
                        else:
                            all_model_params_written = False
                    self.state[p]["momentum_buffer"] = cpu_buf

            if h2d_cursor < n_batches:
                _roll_step_h2d(idx + 1)
                if h2d_cursor >= n_batches and recycled_slabs:
                    recycled_slabs.clear()

        if self._d2h_pending:
            self._drain_d2h_pending(0)
        recycled_slabs.clear()
        del scratch_x_flat, scratch_bf16_flat
        self.discard_async_mom_h2d()

        if all_model_params_written:
            self._staged_model_params = True

        self._mom_async_h2d_hits = hits
        self._mom_async_h2d_misses = misses
        self._mom_async_step_count += 1
        if self._mom_async_step_count in (1, 2, 3):
            _muon_offload_log(
                f"step_async_slab#{self._mom_async_step_count}: slabs={len(self._mom_slabs)} "
                f"fused_batches={fused_batches}/{n_batches} | h2d_hits={hits} h2d_misses={misses} | "
                f"d2h_deferred={deferred_slabs}_slabs ({deferred_bytes_used / 1024**3:.2f}GiB) | "
                f"inline_mp={all_model_params_written} | {_cuda_mem_str()}"
            )

    def _batch_bucket_key(
        self, p: torch.Tensor
    ) -> tuple[tuple, tuple[Optional[torch.distributed.ProcessGroup], Optional[int], int]]:
        if self.split_qkv and self.is_qkv_fn is not None and self.is_qkv_fn(p):
            return ("single", id(p)), (None, None, 1)
        is_expert = getattr(p, "expert_tp", False)
        gtp_group = resolve_gtp_remat_group(self.pg_collection, is_expert) if self.pg_collection else None
        gtp_active = gtp_group is not None and get_pg_size(gtp_group) > 1 and getattr(p, "is_gtp_weight_remat", False)
        if gtp_active:
            return ("single", id(p)), (None, None, 1)

        tp_group = (self.pg_collection.expt_tp if is_expert else self.pg_collection.tp) if self.pg_collection else None
        partition_dim = None if self.tp_mode == "blockwise" else getattr(p, "partition_dim", None)
        if partition_dim == -1:
            partition_dim = None
        tp_size = get_pg_size(tp_group) if (partition_dim is not None and tp_group is not None) else 1
        if tp_size > 1:
            if self.tp_mode in ("duplicated", "auto"):
                key = ("tp_dup", tuple(p.shape), p.grad.dtype, p.grad.device, id(tp_group), partition_dim)
                return key, (tp_group, partition_dim, tp_size)
            return ("single", id(p)), (None, None, 1)
        return ("local", tuple(p.shape), p.grad.dtype, p.grad.device), (None, None, 1)

    def _effective_batch_size(
        self, p: torch.Tensor, tp_size: int, partition_dim: Optional[int], streaming: bool
    ) -> int:
        m, n = p.shape
        elem_bytes = p.grad.element_size() if p.grad is not None else 4
        base = m * n * elem_bytes
        m_full = m * tp_size if partition_dim == 0 else m
        n_full = n * tp_size if partition_dim == 1 else n
        min_dim = min(m_full, n_full)
        gram_elem = 2 if self.fp32_matmul_prec == "medium" else 4
        gram = 2 * min_dim * min_dim * gram_elem
        per_slot = (1 + int(streaming)) * base
        d2h_slots = 1 if (self._d2h_max_inflight >= 1 and self.cpu_momentum_overlap) else 0
        pipeline_slots = 1 + int(self._h2d_prefetch) + d2h_slots
        ns_scratch = (2 * tp_size) * base + gram
        est_per_param = max(1, pipeline_slots * per_slot + ns_scratch)
        return min(self.ns_batch_size, max(1, self.ns_max_batch_bytes // est_per_param))

    def _build_step_batches(self, streaming: bool) -> list[tuple[dict, list[torch.Tensor], object, Optional[int]]]:
        batches: list[tuple[dict, list[torch.Tensor], object, Optional[int]]] = []
        batching = self.ns_batch_size > 1 and self._can_batch_ns
        for group in self.param_groups:
            active_params: list[torch.Tensor] = []
            for p in group["params"]:
                if p.dim() == 1:
                    raise ValueError(f"{self.__class__.__name__} does not support 1D parameters")
                if p.grad is None:
                    continue
                active_params.append(p)
            if not active_params:
                continue
            if not batching:
                for p in active_params:
                    batches.append((group, [p], None, None))
                continue

            # Bucket same-shape params within each group (handles alternating expert fc1/fc2).
            buckets: dict[tuple, list[torch.Tensor]] = {}
            bucket_meta: dict[tuple, tuple] = {}
            for p in active_params:
                key, meta = self._batch_bucket_key(p)
                if key not in buckets:
                    buckets[key] = []
                    bucket_meta[key] = meta
                buckets[key].append(p)

            for key, params_in_bucket in buckets.items():
                tp_group, partition_dim, tp_size = bucket_meta[key]
                if key[0] == "single" or len(params_in_bucket) < 2:
                    for p in params_in_bucket:
                        batches.append((group, [p], None, None))
                    continue
                eff_bs = self._effective_batch_size(
                    params_in_bucket[0], tp_size=tp_size, partition_dim=partition_dim, streaming=streaming
                )
                if eff_bs <= 1:
                    for p in params_in_bucket:
                        batches.append((group, [p], None, None))
                else:
                    for start in range(0, len(params_in_bucket), eff_bs):
                        chunk = params_in_bucket[start : start + eff_bs]
                        if len(chunk) == 1:
                            batches.append((group, chunk, None, None))
                        else:
                            batches.append((group, chunk, tp_group, partition_dim))
        return batches

    def _issue_h2d_batch(self, batch_params: list[torch.Tensor], reload_master: bool = False):
        entries = []
        for p in batch_params:
            pid = id(p)
            self._ensure_cpu_momentum(p, p.grad)
            cpu_buf = self._cpu_momentum[pid]
            device = p.grad.device
            gpu_momentum = torch.empty(cpu_buf.shape, dtype=cpu_buf.dtype, device=device)
            gpu_master = None
            if reload_master and not p.data.is_cuda and device.type == "cuda":
                gpu_master = torch.empty(p.data.shape, dtype=p.data.dtype, device=device)
            entries.append((p, cpu_buf, gpu_momentum, gpu_master))
        self._h2d_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self._h2d_stream):
            for p, cpu_buf, gpu_momentum, gpu_master in entries:
                gpu_momentum.copy_(cpu_buf, non_blocking=True)
                if gpu_master is not None:
                    gpu_master.copy_(p.data, non_blocking=True)
            evt = torch.cuda.Event()
            evt.record(self._h2d_stream)
        for _p, _cpu_buf, gpu_momentum, gpu_master in entries:
            gpu_momentum.record_stream(self._h2d_stream)
            if gpu_master is not None:
                gpu_master.record_stream(self._h2d_stream)
        return entries, evt

    def _orthogonalize_batch(
        self,
        x_batch: torch.Tensor,
        tp_group: Optional[torch.distributed.ProcessGroup],
        partition_dim: Optional[int],
    ) -> torch.Tensor:
        if x_batch.dtype != torch.float32:
            x_batch = x_batch.float()
        ns_kwargs = {"use_syrk": True} if self.use_syrk else {}
        with emerging_utils.fp32_matmul_precision(self.fp32_matmul_prec):
            if tp_group is not None and partition_dim is not None and get_pg_size(tp_group) > 1:
                tp_size = get_pg_size(tp_group)
                gather_dim = partition_dim + 1
                shards = [torch.empty_like(x_batch) for _ in range(tp_size)]
                torch.distributed.all_gather(shards, x_batch.contiguous(), tp_group)
                global_x = torch.cat(shards, dim=gather_dim)
                del shards
                orth = newton_schulz(
                    global_x,
                    steps=self.num_ns_steps,
                    coefficient_type=self.coefficient_type,
                    **ns_kwargs,
                )
                del global_x
                scale = get_muon_scale_factor(orth.size(-2), orth.size(-1), mode=self.scale_mode)
                # Two sequential multiplies matching TensorParallelMuon's `orth * scale * extra`.
                orth.mul_(scale).mul_(self.extra_scale_factor)
                return orth.chunk(tp_size, dim=gather_dim)[get_pg_rank(tp_group)].contiguous()

            orth = newton_schulz(
                x_batch,
                steps=self.num_ns_steps,
                coefficient_type=self.coefficient_type,
                **ns_kwargs,
            )
            scale = get_muon_scale_factor(orth.size(-2), orth.size(-1), mode=self.scale_mode)
            orth.mul_(scale).mul_(self.extra_scale_factor)
            return orth

    def _resolve_numa_device(self, tensor: Optional[torch.Tensor] = None) -> Optional[torch.device]:
        if tensor is not None and getattr(tensor, "is_cuda", False):
            return tensor.device
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return None

    @torch.no_grad()
    def _init_group(self, group: dict, skip_non_grad_params: bool = True) -> None:
        """Keep lazy/checkpoint scaffold momentum_buffer on pinned CPU RAM instead of p.device."""
        from qwen4_turbo.optimizer import muon_master_offload as _mmo

        numa_en = bool(getattr(self, "_numa_pin_memory", True)) and self.cpu_momentum_pin_memory
        for p in group["params"]:
            if skip_non_grad_params and p.grad is None:
                continue
            state = self.state[p]
            if "momentum_buffer" not in state:
                dev = self._resolve_numa_device(p.grad if (p.grad is not None and p.grad.is_cuda) else p.data)
                with _mmo.numa_local_pin_scope(dev, enabled=numa_en):
                    cpu_buf = torch.zeros(
                        p.data.shape,
                        dtype=p.data.dtype,
                        device="cpu",
                        pin_memory=self.cpu_momentum_pin_memory,
                    )
                state["momentum_buffer"] = cpu_buf
                self._cpu_momentum[id(p)] = cpu_buf
            else:
                self._ensure_cpu_momentum(p, p.grad if p.grad is not None else p.data)

    def _ensure_cpu_momentum(self, p: torch.Tensor, grad: torch.Tensor) -> None:
        pid = id(p)
        if pid in self._cpu_momentum:
            return
        from qwen4_turbo.optimizer import muon_master_offload as _mmo

        numa_en = bool(getattr(self, "_numa_pin_memory", True)) and self.cpu_momentum_pin_memory
        dev = self._resolve_numa_device(grad if (grad is not None and getattr(grad, "is_cuda", False)) else p.data)
        state = self.state[p]
        if "momentum_buffer" in state:
            src = state["momentum_buffer"]
            cpu_buf = src.to(device="cpu", non_blocking=False)
            if self.cpu_momentum_pin_memory and not cpu_buf.is_pinned():
                with _mmo.numa_local_pin_scope(dev, enabled=numa_en):
                    cpu_buf = cpu_buf.pin_memory()
        else:
            with _mmo.numa_local_pin_scope(dev, enabled=numa_en):
                cpu_buf = torch.zeros(
                    grad.shape,
                    dtype=p.dtype,
                    device="cpu",
                    pin_memory=self.cpu_momentum_pin_memory,
                )
        self._cpu_momentum[pid] = cpu_buf

    @torch.no_grad()
    def step(self, closure=None):
        """逐参数/分批 CPU 动量 offload 的 step,镜像 OrthogonalizedOptimizer.step 的更新序。

        刻意不调 self._init_group(group):它会给每个参数分配 GPU momentum_buffer,破坏 offload。
        """
        loss = None if closure is None else closure()
        has_cuda = torch.cuda.is_available()
        current_stream = torch.cuda.current_stream() if has_cuda else None

        # master 流式搬运由 muon_master_offload 的 _wire_streaming 挂上。
        stream_buffers = getattr(self, "_master_stream_buffers", None)
        to_model = getattr(self, "_master_to_model", None)
        if stream_buffers is not None:
            reload_master_one, offload_master_one, pin_master_like = _master_stream_helpers()

        batches = self._build_step_batches(streaming=stream_buffers is not None)

        if not self._logged_step_summary:
            n_params = 0
            n_momentum_cpu = 0
            n_momentum_gpu = 0
            momentum_cpu_bytes = 0
            for group in self.param_groups:
                for p in group["params"]:
                    n_params += 1
                    buf = self._cpu_momentum.get(id(p), None)
                    if buf is None:
                        buf = self.state.get(p, {}).get("momentum_buffer", None)
                    if isinstance(buf, torch.Tensor):
                        if buf.is_cuda:
                            n_momentum_gpu += 1
                        else:
                            n_momentum_cpu += 1
                            momentum_cpu_bytes += buf.numel() * buf.element_size()
            n_batched_batches = sum(1 for _, bp, _, _ in batches if len(bp) > 1)
            n_batched_params = sum(len(bp) for _, bp, _, _ in batches if len(bp) > 1)
            _muon_offload_log(
                f"step#pre {self.__class__.__name__}: params={n_params} | "
                f"batches={len(batches)} (batched={n_batched_batches}, params_in_batches={n_batched_params}) | "
                f"momentum_on_cpu={n_momentum_cpu} ({momentum_cpu_bytes / 1024**3:.3f}GiB) "
                f"momentum_on_gpu={n_momentum_gpu} | {_cuda_mem_str()}"
            )

        try:
            if self._async_mom_overlap and stream_buffers is None and has_cuda and self.cpu_momentum_overlap:
                self._step_async_slab(batches, current_stream)
                if not self._logged_step_summary:
                    _muon_offload_log(f"step#post {self.__class__.__name__}: momentum offload done | {_cuda_mem_str()}")
                    self._logged_step_summary = True
                return loss

            staged = None
            if self._h2d_prefetch and batches:
                staged = self._issue_h2d_batch(batches[0][1], reload_master=stream_buffers is not None)

            for idx, (group, batch_params, tp_group, partition_dim) in enumerate(batches):
                momentum_coef = group["momentum"]
                lr = group["lr"]
                weight_decay = group["weight_decay"]

                if self._h2d_prefetch:
                    entries, h2d_evt = staged
                    current_stream.wait_event(h2d_evt)
                    for p, _cpu_buf, _gpu_m, gpu_master in entries:
                        if gpu_master is not None:
                            p.data = gpu_master
                        elif stream_buffers is not None and not p.data.is_cuda and p.grad.is_cuda:
                            reload_master_one(p)
                    if idx + 1 < len(batches):
                        staged = self._issue_h2d_batch(batches[idx + 1][1], reload_master=stream_buffers is not None)
                    else:
                        staged = None
                else:
                    entries = []
                    for p in batch_params:
                        pid = id(p)
                        if stream_buffers is not None and p.grad.is_cuda:
                            reload_master_one(p)
                        self._ensure_cpu_momentum(p, p.grad)
                        cpu_buf = self._cpu_momentum[pid]
                        gpu_momentum = torch.empty(cpu_buf.shape, dtype=cpu_buf.dtype, device=p.grad.device)
                        entries.append((p, cpu_buf, gpu_momentum, None))
                    if self.cpu_momentum_overlap:
                        self._h2d_stream.wait_stream(current_stream)
                        with torch.cuda.stream(self._h2d_stream):
                            for _p, cpu_buf, gpu_momentum, _gm in entries:
                                gpu_momentum.copy_(cpu_buf, non_blocking=True)
                        current_stream.wait_stream(self._h2d_stream)
                    else:
                        for _p, cpu_buf, gpu_momentum, _gm in entries:
                            gpu_momentum.copy_(cpu_buf, non_blocking=False)

                batch_grads = []
                need_l2_wd_clone = getattr(self, "weight_decay_method", "decoupled") == "l2"
                for p, _cpu_buf, gpu_momentum, _gm in entries:
                    cs = self._deferred_grad_clip_scale.get(id(p))
                    if p.grad.dtype != torch.float32:
                        grad = p.grad.float()
                        if cs is not None:
                            grad.mul_(cs)
                    elif cs is not None or (need_l2_wd_clone and weight_decay != 0.0):
                        grad = p.grad.clone()
                        if cs is not None:
                            grad.mul_(cs)
                    else:
                        grad = p.grad
                    batch_grads.append(grad)
                    self._apply_weight_decay_inplace(p, grad, lr, weight_decay)
                    gpu_momentum.lerp_(grad, 1 - momentum_coef)

                if len(entries) == 1:
                    p, _cpu_buf, gpu_momentum, _gm = entries[0]
                    grad = batch_grads[0]
                    del batch_grads
                    group_kwargs = {k: v for k, v in group.items() if k != "params"}
                    if self.nesterov:
                        update = grad.lerp(gpu_momentum, momentum_coef)
                    else:
                        update = gpu_momentum.clone()
                    del grad
                    with emerging_utils.fp32_matmul_precision(self.fp32_matmul_prec):
                        update = self.orthogonalize(p, update, **group_kwargs)
                    self.pre_weight_update_fn_inplace(p, update)
                    p.add_(update, alpha=-lr)
                    self.post_weight_update_fn_inplace(p)
                    del update
                else:
                    if self.nesterov:
                        updates = [g.lerp(gm, momentum_coef) for g, (_, _, gm, _) in zip(batch_grads, entries)]
                        del batch_grads
                        x_batch = torch.stack(updates, dim=0)
                        del updates
                    else:
                        del batch_grads
                        x_batch = torch.stack([gm for _, _, gm, _ in entries], dim=0)
                    orth_batch = self._orthogonalize_batch(x_batch, tp_group, partition_dim)
                    del x_batch
                    for (p, _, _, _), upd in zip(entries, orth_batch.unbind(0)):
                        self.pre_weight_update_fn_inplace(p, upd)
                        p.add_(upd, alpha=-lr)
                        self.post_weight_update_fn_inplace(p)
                    del orth_batch

                post_items = []
                for p, cpu_buf, gpu_momentum, _gm in entries:
                    offload_master_this = False
                    if stream_buffers is not None:
                        p.grad = None
                        model_param = to_model.get(id(p))
                        if model_param is not None:
                            # Report while master is θ_new and model_param is still θ_old.
                            _record_optim_pair(p, model_param, getattr(self, "_im_tp_group", None))
                            model_param.data.copy_(p.data)
                            # Only offload fp32 masters (native fp32 model params like router stay on GPU).
                            offload_master_this = p.data.is_cuda
                    post_items.append((p, cpu_buf, gpu_momentum, offload_master_this))

                use_bounded_fifo = self._d2h_max_inflight >= 0 and self.cpu_momentum_overlap
                if use_bounded_fifo:
                    self._d2h_stream.wait_stream(current_stream)
                    d2h_pairs = []
                    keep_refs = []
                    for p, cpu_buf, gpu_momentum, offload_master_this in post_items:
                        gpu_master_ref = None
                        master_cpu_buf = None
                        if offload_master_this:
                            gpu_master_ref = p.data
                            master_cpu_buf = pin_master_like(stream_buffers, p)
                        d2h_pairs.append((p, cpu_buf, gpu_momentum, gpu_master_ref, master_cpu_buf))
                    with torch.cuda.stream(self._d2h_stream):
                        for _p, cpu_buf, gpu_momentum, gpu_master_ref, master_cpu_buf in d2h_pairs:
                            cpu_buf.copy_(gpu_momentum, non_blocking=True)
                            if gpu_master_ref is not None:
                                master_cpu_buf.copy_(gpu_master_ref, non_blocking=True)
                    for p, _cpu_buf, gpu_momentum, gpu_master_ref, master_cpu_buf in d2h_pairs:
                        gpu_momentum.record_stream(self._d2h_stream)
                        keep_refs.append(gpu_momentum)
                        if gpu_master_ref is not None:
                            gpu_master_ref.record_stream(self._d2h_stream)
                            p.data = master_cpu_buf
                            keep_refs.append(gpu_master_ref)
                    evt = torch.cuda.Event()
                    evt.record(self._d2h_stream)
                    self._d2h_pending.append((evt, keep_refs))
                    max_inflight = min(self._d2h_max_inflight, 1) if len(entries) > 1 else self._d2h_max_inflight
                    self._drain_d2h_pending(max_inflight)
                elif self.cpu_momentum_overlap:
                    self._d2h_stream.wait_stream(current_stream)
                    with torch.cuda.stream(self._d2h_stream):
                        for _p, cpu_buf, gpu_momentum, _offload in post_items:
                            cpu_buf.copy_(gpu_momentum, non_blocking=True)
                    self._d2h_stream.synchronize()
                    for p, _cpu_buf, _gpu_momentum, offload_master_this in post_items:
                        if offload_master_this:
                            offload_master_one(stream_buffers, p)
                else:
                    for p, cpu_buf, gpu_momentum, offload_master_this in post_items:
                        cpu_buf.copy_(gpu_momentum, non_blocking=False)
                        if offload_master_this:
                            offload_master_one(stream_buffers, p)

                for p, cpu_buf, _gpu_momentum, _offload in post_items:
                    self.state[p]["momentum_buffer"] = cpu_buf
                del entries, post_items

            if self._d2h_pending:
                self._drain_d2h_pending(0)

            if stream_buffers is not None:
                self._staged_model_params = True

            if not self._logged_step_summary:
                _muon_offload_log(f"step#post {self.__class__.__name__}: momentum offload done | {_cuda_mem_str()}")
                self._logged_step_summary = True
        finally:
            self._deferred_grad_clip_scale.clear()

        return loss

    def state_dict(self):
        if self._has_async_mom_d2h_work():
            self.flush_async_mom_d2h(sync=True)
        return super().state_dict()

    def load_state_dict(self, state_dict):
        """保持 momentum_buffer 在 CPU,避免默认 load_state_dict 把所有状态搬 GPU 导致 OOM。"""
        self.flush_async_mom_d2h(sync=True)
        self.discard_async_mom_h2d()
        self._mom_slabs.clear()
        self._mom_slab_order.clear()
        self._deferred_grad_clip_scale.clear()
        saved_momentum = {}
        saved_steps = {}
        if "state" in state_dict:
            for param_id, param_state in state_dict["state"].items():
                if "momentum_buffer" in param_state:
                    buf = param_state.pop("momentum_buffer")
                    if isinstance(buf, torch.Tensor):
                        saved_momentum[param_id] = buf.cpu()
                if "step" in param_state:
                    saved_steps[param_id] = param_state.pop("step")

        saved_groups = state_dict.get("param_groups", [])
        super().load_state_dict(state_dict)

        id_to_param: dict = {}
        if len(saved_groups) == len(self.param_groups):
            for saved_g, curr_g in zip(saved_groups, self.param_groups):
                for pid, p in zip(saved_g.get("params", ()), curr_g["params"]):
                    id_to_param[pid] = p
        if not id_to_param:
            id_to_param = {i: p for i, p in enumerate(p for group in self.param_groups for p in group["params"])}

        from qwen4_turbo.optimizer import muon_master_offload as _mmo

        numa_en = bool(getattr(self, "_numa_pin_memory", True)) and self.cpu_momentum_pin_memory
        for param_id, cpu_buf in saved_momentum.items():
            p = id_to_param.get(param_id) if not isinstance(param_id, torch.Tensor) else param_id
            if p is not None:
                if self.cpu_momentum_pin_memory and not cpu_buf.is_pinned():
                    dev = self._resolve_numa_device(p.data)
                    with _mmo.numa_local_pin_scope(dev, enabled=numa_en):
                        cpu_buf = cpu_buf.pin_memory()
                self.state[p]["momentum_buffer"] = cpu_buf
                self._cpu_momentum[id(p)] = cpu_buf

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log_single_rank(
            logger,
            logging.INFO,
            f"CpuOffloadTensorParallelMuon: loaded {len(saved_momentum)} momentum buffers to CPU "
            f"(pin_memory={self.cpu_momentum_pin_memory}), skipped {len(saved_steps)} step tensors",
        )


# Hook A: 构造时把 TensorParallelMuon 换成 CpuOffloadTensorParallelMuon(启用动量 offload)。
_ORIGINALS: dict = {
    "create_emerging_optimizer": eopt_module._create_emerging_optimizer,
}


def _patched_create_emerging_optimizer(
    config, param_groups, eopt_name, model_chunks, pg_collection, *, is_expert_bucket: bool = False, **kwargs
):
    use_cpu_offload = getattr(config, "muon_momentum_cpu_offload", False)
    if not use_cpu_offload or eopt_name != "muon":
        return _ORIGINALS["create_emerging_optimizer"](
            config,
            param_groups,
            eopt_name,
            model_chunks,
            pg_collection,
            is_expert_bucket=is_expert_bucket,
            **kwargs,
        )
    # layer_sharded 选的是 LayerShardedMuon(另一套 kwargs),offload 子类不适用 → 走原生。
    effective_tp_mode = (
        getattr(config, "muon_expert_tp_mode", None) or getattr(config, "muon_tp_mode", "duplicated")
        if is_expert_bucket
        else getattr(config, "muon_tp_mode", "duplicated")
    )
    if effective_tp_mode == "layer_sharded":
        return _ORIGINALS["create_emerging_optimizer"](
            config,
            param_groups,
            eopt_name,
            model_chunks,
            pg_collection,
            is_expert_bucket=is_expert_bucket,
            **kwargs,
        )

    entry = eopt_module._EMERGING_OPTIMIZERS[eopt_name]
    if is_expert_bucket:
        eopt_kwargs = eopt_module._muon_registry_config_to_kwargs(
            config, model_chunks, pg_collection, is_expert_bucket=True
        )
    else:
        eopt_kwargs = entry.config_to_kwargs(config, model_chunks, pg_collection)
    eopt_kwargs["cpu_momentum_pin_memory"] = getattr(config, "pin_cpu_params", True)
    eopt_kwargs["cpu_momentum_overlap"] = getattr(config, "muon_momentum_overlap", True)
    eopt_kwargs["d2h_max_inflight"] = getattr(config, "muon_d2h_max_inflight", 4)
    eopt_kwargs["ns_batch_size"] = getattr(config, "muon_ns_batch_size", 1)

    log_single_rank(
        logger,
        logging.INFO,
        "CpuOffloadTensorParallelMuon: CPU momentum offload enabled "
        f"(overlap={eopt_kwargs['cpu_momentum_overlap']}, "
        f"pin_memory={eopt_kwargs['cpu_momentum_pin_memory']}, "
        f"d2h_max_inflight={eopt_kwargs['d2h_max_inflight']}, "
        f"ns_batch_size={eopt_kwargs['ns_batch_size']})",
    )

    optimizer = CpuOffloadTensorParallelMuon(param_groups, **eopt_kwargs)
    return optimizer, entry.init_state_fn


_HOOKS_APPLIED = False


def install_hooks() -> None:
    global _HOOKS_APPLIED
    if _HOOKS_APPLIED:
        return
    _HOOKS_APPLIED = True
    patch_exports(eopt_module, {"_create_emerging_optimizer": _patched_create_emerging_optimizer})
    record("muon_momentum_offload", bound=["emerging_optimizers._create_emerging_optimizer"])
    logger.warning("[PATCH] muon_momentum_offload hook installed (A: create_emerging_optimizer -> momentum offload)")


install_hooks()
