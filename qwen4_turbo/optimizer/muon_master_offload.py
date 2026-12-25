"""fp32 master-weight 的 CPU offload，移植自上游 NVIDIA/Megatron-LM PR #4475。

DP=1 时 `LayerWiseDistributedOptimizer` 按层分片只有 1 份,master 全额常驻每张卡
(35B-A3B 单机 TP8 下 16.4 GB)。两档都是全同步实现,不改 3rdparty 源码;
`muon_master_cpu_offload=False` 时全部 hook 直接
委托原实现。

- 迭代级(`muon_master_cpu_offload`): step 之后把 master 搬回 pinned host RAM、下次
  prepare_grads 再搬回 GPU,fwd/bwd 窗口与 step 后那次 nan/inf 集合通信因此少掉这块。
- 逐张量流式(`muon_master_stream`): master 改为在 step 内逐张量进出,把它从 step 峰值
  里也拿掉。bf16 回写顺带在 muon 的 step 循环里做完,
  `_copy_main_params_to_model_params` 因此变成 no-op(靠一次性标志位,ckpt 加载那条路
  照常走真实现)。

只扫 fp32_from_float16_groups,**不扫 optimizer.state**: 动量由 muon_momentum_offload 逐张量
搬运,其 CPU buffer 与 state 里的 momentum_buffer 是同一对象,通用 state 扫描会让两份
视图静默分叉。额外包住 Bridge 的 calc_params_l2_norm —— model param 的 .main_param
直指 master,offload 后 multi_tensor_l2norm 会拿到 host 指针。
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import ctypes
import gc
import logging
import math
import os
import platform
import sys
import weakref

import torch

from . import record


logger = logging.getLogger(__name__)

_PATCH_APPLIED = False
_CALC_NORM_HOOKED = False
_INSTANCES: list[weakref.ref] = []
_INIT_OFFLOAD_BUFFERS: list[dict] = []
_DEFERRED_CLIP_OWNERS: dict[int, object] = {}
_ASYNC_D2H_CHUNK_BYTES = 256 * 1024 * 1024  # 256 MiB (~8ms) per window-aligned D2H chunk
_ASYNC_H2D_CHUNK_BYTES = 1024**3  # 1 GiB (~2.5ms) per ring-buffer-paced H2D chunk
_ASYNC_PREFETCH_HEADROOM_FRAC = 0.72  # Keep total allocated <= ~57.3 GiB (~61.5 GB), >10 GB below baseline peak
_ASYNC_PREFETCH_START_LAYER = 10  # Start paced H2D prefetch at Layer 10 backward on last microbatch
_ASYNC_MASTER_PREFETCH_START_LAYER_WITH_MOM = 18  # Start Master H2D at L18..L11 when Momentum H2D runs on L10..L1
_ASYNC_MOM_PREFETCH_START_LAYER = 10  # Start Momentum 3D-slab H2D at L10..L1 (strictly stops before L0)
_ASYNC_D2H_DRAIN_LAYER = 15  # Fallback hard drain layer for generic models without QSA/experts windows
_ASYNC_H2D_MAX_CHUNKS_PER_LAYER = 2  # Cap per-layer H2D chunks to avoid 1024-entry CUDA copy ring buffer stalls
_ASYNC_H2D_MAX_INFLIGHT = 3  # Cap in-flight H2D chunks for steady PCIe utilization
_ASYNC_D2H_QSA_CHUNKS = 4  # QSACoreAttention (~31.5ms DtoH-free) fits 4x256MiB chunks so Master D2H finishes by L32
_ASYNC_D2H_EXPERT_CHUNKS = 1  # mlp.experts (~9.5ms DtoH-free) fits 1x256MiB chunk

# Linux NUMA mempolicy ABI constants (<linux/mempolicy.h>)
_MPOL_DEFAULT = 0
_MPOL_PREFERRED = 1
_MPOL_BIND = 2
_MPOL_INTERLEAVE = 3
_MPOL_LOCAL = 4
_MPOL_BASE_MASK = 0x1FFF
_MPOL_MASK_WORDS = 16
_MPOL_WORD_BITS = ctypes.sizeof(ctypes.c_ulong) * 8
_MPOL_MAX_NODES = _MPOL_MASK_WORDS * _MPOL_WORD_BITS

_LIBC_LOADED = False
_LIBC_CACHE = None
_GPU_NUMA_NODE_CACHE: dict[int, int] = {}


def _mempolicy_syscall_nums() -> tuple[int, int] | None:
    """Return ``(SYS_get_mempolicy, SYS_set_mempolicy)`` on supported Linux arches, else ``None``."""
    if not sys.platform.startswith("linux"):
        return None
    arch = platform.machine().lower()
    if arch in ("x86_64", "amd64"):
        return (239, 238)
    if arch in ("aarch64", "arm64"):
        return (236, 237)
    return None


def _get_libc():
    global _LIBC_LOADED, _LIBC_CACHE
    if not _LIBC_LOADED:
        _LIBC_LOADED = True
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            libc.syscall.restype = ctypes.c_long
            _LIBC_CACHE = libc
        except Exception:
            _LIBC_CACHE = None
    return _LIBC_CACHE


def get_gpu_numa_node(device=None) -> int:
    """Resolve the PCIe-local NUMA node for a CUDA device via sysfs, or ``-1`` if unavailable."""
    if not torch.cuda.is_available():
        return -1
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return -1
        idx = torch.cuda.current_device() if device.index is None else int(device.index)
    elif device is None:
        idx = torch.cuda.current_device()
    else:
        try:
            idx = int(device)
        except (TypeError, ValueError):
            return -1
    cached = _GPU_NUMA_NODE_CACHE.get(idx)
    if cached is not None:
        return cached
    node = -1
    try:
        props = torch.cuda.get_device_properties(idx)
        dom = int(getattr(props, "pci_domain_id", 0))
        bus = int(props.pci_bus_id)
        dev = int(props.pci_device_id)
        sysfs_path = f"/sys/bus/pci/devices/{dom:04x}:{bus:02x}:{dev:02x}.0/numa_node"
        with open(sysfs_path, "r", encoding="utf-8") as f:
            val = int(f.read().strip())
        if val >= 0:
            node = val
    except Exception:
        node = -1
    _GPU_NUMA_NODE_CACHE[idx] = node
    return node


def _restore_thread_mempolicy(libc, sys_set: int, old_mode: int, old_mask) -> int:
    """Restore a previously saved thread NUMA policy, preserving high ``MPOL_F_*`` flags."""
    base_mode = old_mode & _MPOL_BASE_MASK
    has_bits = any(int(w) != 0 for w in old_mask)
    if base_mode in (_MPOL_DEFAULT, _MPOL_LOCAL) or not has_bits:
        return int(libc.syscall(ctypes.c_long(sys_set), ctypes.c_int(old_mode), ctypes.c_void_p(0), ctypes.c_ulong(0)))
    return int(
        libc.syscall(
            ctypes.c_long(sys_set),
            ctypes.c_int(old_mode),
            ctypes.byref(old_mask),
            ctypes.c_ulong(_MPOL_MAX_NODES),
        )
    )


@contextmanager
def numa_local_pin_scope(device=None, *, enabled: bool = True):
    """Temporarily bind host allocations to the GPU's local NUMA node via ``MPOL_PREFERRED``.

    Saves the caller's exact thread mempolicy via ``SYS_get_mempolicy`` and restores
    ``(old_mode, old_mask)`` in ``finally``. Fails open as a no-op if unsupported,
    if ``device`` is non-CUDA, or if ``SYS_get_mempolicy`` fails.
    """
    if not enabled or not torch.cuda.is_available():
        yield
        return
    if isinstance(device, torch.device) and device.type != "cuda":
        yield
        return
    syscalls = _mempolicy_syscall_nums()
    libc = _get_libc()
    node = get_gpu_numa_node(device)
    if syscalls is None or libc is None or node < 0 or node >= _MPOL_MAX_NODES:
        yield
        return

    sys_get, sys_set = syscalls
    old_mode = ctypes.c_int(0)
    old_mask = (ctypes.c_ulong * _MPOL_MASK_WORDS)()
    try:
        rc = libc.syscall(
            ctypes.c_long(sys_get),
            ctypes.byref(old_mode),
            ctypes.byref(old_mask),
            ctypes.c_ulong(_MPOL_MAX_NODES),
            ctypes.c_void_p(0),
            ctypes.c_ulong(0),
        )
    except Exception:
        rc = -1
    if rc != 0:
        # Fail-open: never mutate thread policy if we could not snapshot the prior policy.
        yield
        return

    new_mask = (ctypes.c_ulong * _MPOL_MASK_WORDS)()
    new_mask[node // _MPOL_WORD_BITS] = 1 << (node % _MPOL_WORD_BITS)
    try:
        set_rc = libc.syscall(
            ctypes.c_long(sys_set),
            ctypes.c_int(_MPOL_PREFERRED),
            ctypes.byref(new_mask),
            ctypes.c_ulong(_MPOL_MAX_NODES),
        )
    except Exception:
        set_rc = -1
    if set_rc != 0:
        yield
        return

    try:
        yield
    finally:
        try:
            _restore_thread_mempolicy(libc, sys_set, old_mode.value, old_mask)
        except Exception:
            pass


def _rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return int(os.environ.get("RANK", "0"))


def _log(msg: str, *args) -> None:
    # Bridge 重建 logging 后本模块 logger 的记录进不了训练日志,与 muon_momentum_offload 一致用 print。
    if _rank() != 0:
        return
    print(f"[MUON_MASTER_OFFLOAD] {msg % args if args else msg}\n", end="", flush=True)


_PROBE = os.environ.get("MUON_OFFLOAD_VRAM_PROBE", "") == "1"


def _probe(tag: str, reset: bool = False) -> None:
    if not _PROBE:
        return
    gb = 1024**3
    _log(
        "[VRAM %s] allocated=%.2fGB | reserved=%.2fGB | max_allocated=%.2fGB",
        tag,
        torch.cuda.memory_allocated() / gb,
        torch.cuda.memory_reserved() / gb,
        torch.cuda.max_memory_allocated() / gb,
    )
    if reset:
        torch.cuda.reset_peak_memory_stats()


def _master_params(self, float16_optimizer_cls, include_streaming: bool = False, streaming_only: bool = False):
    for opt in self.chained_optimizers:
        if getattr(opt, "is_stub_optimizer", False):
            continue
        if not isinstance(opt, float16_optimizer_cls):
            continue
        streaming = bool(getattr(opt, "_master_stream", False))
        if streaming_only:
            if not streaming:
                continue
        elif streaming and not include_streaming:
            continue
        for group in opt.fp32_from_float16_groups:
            for param in group:
                yield param


def pin_like(buffers: dict, param, *, numa_pin: bool = True) -> torch.Tensor:
    src = param.data
    key = id(param)
    buf = buffers.get(key)
    if buf is None or buf.shape != src.shape or buf.dtype != src.dtype:
        has_cuda = torch.cuda.is_available()
        dev = src.device if src.is_cuda else (torch.device("cuda", torch.cuda.current_device()) if has_cuda else None)
        with numa_local_pin_scope(dev, enabled=has_cuda and numa_pin):
            buf = torch.empty(src.shape, dtype=src.dtype, device="cpu", pin_memory=has_cuda)
        buffers[key] = buf
    return buf


@torch.no_grad()
def _clone_param_to_pinned_fp32(param: torch.Tensor, pin_memory: bool, *, numa_pin: bool = True) -> torch.Tensor:
    """Create one FP32 master directly on pinned CPU RAM so init GPU peak stays O(1 param)."""
    get_hp = getattr(param, "get_high_precision_init_val", None)
    hp_val = get_hp() if get_hp is not None else None
    if hp_val is not None:
        src = hp_val.detach()
        param.clear_high_precision_init_val()
    else:
        src = param.detach()
    dev = src.device if src.is_cuda else None
    with numa_local_pin_scope(dev, enabled=pin_memory and numa_pin):
        buf = torch.empty(src.shape, dtype=torch.float32, device="cpu", pin_memory=pin_memory)
    if src.is_cuda:
        tmp = src.float()
        buf.copy_(tmp, non_blocking=False)
        del tmp
    else:
        buf.copy_(src)
    return buf


@torch.no_grad()
def offload_one(buffers: dict, param, *, numa_pin: bool = True) -> None:
    """把单个 master 的 storage 换成 pinned host buffer。`param.grad` 不动。"""
    if not param.data.is_cuda:
        return
    buf = pin_like(buffers, param, numa_pin=numa_pin)
    buf.copy_(param.data, non_blocking=False)
    param.data = buf


@torch.no_grad()
def reload_one(param) -> None:
    if not param.data.is_cuda:
        param.data = param.data.to("cuda", non_blocking=False)


def _chunk_params_by_bytes(params: list, max_bytes: int = _ASYNC_H2D_CHUNK_BYTES) -> list[list]:
    chunks: list[list] = []
    cur: list = []
    cur_bytes = 0
    for p in params:
        nbytes = p.data.numel() * p.data.element_size()
        if cur and cur_bytes + nbytes > max_bytes:
            chunks.append(cur)
            cur = []
            cur_bytes = 0
        cur.append(p)
        cur_bytes += nbytes
    if cur:
        chunks.append(cur)
    return chunks


def _find_d2h_windows(layers: list[torch.nn.Module]) -> tuple[list[torch.nn.Module], list[torch.nn.Module]]:
    """Discover DtoH-free forward sub-module windows (QSACoreAttention & mlp.experts) across layers."""
    qsa_mods: list[torch.nn.Module] = []
    exp_mods: list[torch.nn.Module] = []
    seen_qsa: set[int] = set()
    seen_exp: set[int] = set()
    for layer in layers:
        for mod in layer.modules():
            if type(mod).__name__ == "QSACoreAttention" and id(mod) not in seen_qsa:
                seen_qsa.add(id(mod))
                qsa_mods.append(mod)
        mlp = getattr(layer, "mlp", None)
        experts = getattr(mlp, "experts", None) if mlp is not None else None
        if isinstance(experts, torch.nn.Module) and id(experts) not in seen_exp:
            seen_exp.add(id(experts))
            exp_mods.append(experts)
    return qsa_mods, exp_mods


def _find_transformer_layers(model_chunks) -> list[torch.nn.Module]:
    """Locate the primary layer ModuleList from DDP/Float16Module-wrapped Megatron model chunks."""
    if not model_chunks:
        return []
    for chunk in model_chunks:
        cur = chunk
        for _ in range(6):
            if hasattr(cur, "module"):
                cur = cur.module
            else:
                break
        for path in (
            ("decoder", "layers"),
            ("language_model", "decoder", "layers"),
            ("language_model", "encoder", "layers"),
            ("encoder", "layers"),
            ("layers",),
        ):
            obj = cur
            ok = True
            for attr in path:
                obj = getattr(obj, attr, None)
                if obj is None:
                    ok = False
                    break
            if ok and isinstance(obj, torch.nn.ModuleList) and len(obj) >= 2:
                return list(obj)
    return []


def _expected_num_microbatches() -> int:
    try:
        from megatron.core.num_microbatches_calculator import get_num_microbatches

        return max(1, int(get_num_microbatches()))
    except Exception:
        return 1


def install() -> None:
    global _PATCH_APPLIED
    if _PATCH_APPLIED:
        return

    try:
        from megatron.core import tensor_parallel
        from megatron.core.optimizer.layer_wise_optimizer import LayerWiseDistributedOptimizer
        from megatron.core.optimizer.optimizer import (
            Float16OptimizerWithFloat16Params,
            copy_optimizer_param_metadata,
        )
    except ImportError:
        record("muon_master_offload", skipped="megatron.core.optimizer layer_wise/optimizer not importable")
        return
    _PATCH_APPLIED = True

    @torch.no_grad()
    def _cancel_unissued_d2h(self) -> None:
        """Cancel deferred or not-yet-issued D2H chunks (params are still live and up-to-date on GPU)."""
        self._async_d2h_deferred = False
        pending = getattr(self, "_async_d2h_pending_chunks", None)
        pending_ids = getattr(self, "_async_d2h_param_ids", None)
        if pending:
            if pending_ids is not None:
                for chunk in pending:
                    for p in chunk:
                        pending_ids.discard(id(p))
            pending.clear()

    @torch.no_grad()
    def _drain_async_d2h(self, block: bool = True) -> None:
        chunks = getattr(self, "_async_d2h_chunks", None)
        if not chunks:
            return
        pending_ids = self._async_d2h_param_ids
        while chunks:
            evt, items = chunks[0]
            if not block and not evt.query():
                break
            chunks.popleft()
            if block:
                evt.synchronize()
                self._async_d2h_sync_drained += 1
            else:
                self._async_d2h_async_drained += 1
            for param, _src, buf in items:
                param.data = buf
                pending_ids.discard(id(param))
            items.clear()

    @torch.no_grad()
    def _prepare_deferred_d2h_queue(self) -> None:
        if not getattr(self, "_async_d2h_deferred", False):
            return
        self._async_d2h_deferred = False
        self._async_d2h_deferred_launches += 1
        pending_ids = self._async_d2h_param_ids
        gpu_params = [
            p
            for p in _master_params(self, Float16OptimizerWithFloat16Params, include_streaming=False)
            if p.data.is_cuda and id(p) not in pending_ids
        ]
        if not gpu_params:
            return
        chunk_bytes = int(getattr(self, "_async_d2h_chunk_bytes", _ASYNC_D2H_CHUNK_BYTES))
        for ch in _chunk_params_by_bytes(gpu_params, chunk_bytes):
            self._async_d2h_pending_chunks.append(ch)
            for p in ch:
                pending_ids.add(id(p))

    @torch.no_grad()
    def _issue_async_d2h_chunks(self, max_chunks: int | None = None) -> int:
        _drain_async_d2h(self, block=False)
        if getattr(self, "_async_d2h_deferred", False):
            _prepare_deferred_d2h_queue(self)
        pending = getattr(self, "_async_d2h_pending_chunks", None)
        if not pending:
            return 0
        buffers = self._master_cpu_buffers
        numa_pin = bool(getattr(self, "_numa_pin_memory", True))
        pending_ids = self._async_d2h_param_ids
        d2h_stream = self._master_d2h_stream
        d2h_stream.wait_stream(torch.cuda.current_stream())
        issued = 0
        while pending and (max_chunks is None or issued < max_chunks):
            chunk = pending.popleft()
            items = []
            with torch.cuda.stream(d2h_stream):
                for param in chunk:
                    if not param.data.is_cuda:
                        pending_ids.discard(id(param))
                        continue
                    src = param.data
                    buf = pin_like(buffers, param, numa_pin=numa_pin)
                    buf.copy_(src, non_blocking=True)
                    items.append((param, src, buf))
                if items:
                    evt = torch.cuda.Event()
                    evt.record(d2h_stream)
            if items:
                # Keep strong reference to `src` in `items` until `evt` completes in `_drain_async_d2h`
                # (zero `record_stream`, avoiding cross-stream caching allocator pool splits).
                self._async_d2h_chunks.append((evt, items))
                issued += 1
        return issued

    @torch.no_grad()
    def _discard_async_h2d(self) -> None:
        """Wait for any in-flight H2D prefetch to finish and discard GPU staging copies (for sync offload/save)."""
        inflight = getattr(self, "_async_h2d_inflight", None)
        if inflight:
            for evt, items in inflight:
                evt.synchronize()
                items.clear()
            inflight.clear()
        queue = getattr(self, "_async_h2d_queue", None)
        if queue:
            queue.clear()
        self._async_h2d_active = False

    @torch.no_grad()
    def _step_async_prefetch(self, *, force_all: bool = False) -> None:
        if not getattr(self, "_master_async_overlap", False):
            return
        if not torch.cuda.is_available():
            return
        _cancel_unissued_d2h(self)
        _drain_async_d2h(self, block=True)
        queue = self._async_h2d_queue
        if not self._async_h2d_active:
            cpu_params = [
                p
                for p in _master_params(self, Float16OptimizerWithFloat16Params, include_streaming=False)
                if not p.data.is_cuda
            ]
            queue.clear()
            if cpu_params:
                h2d_chunk_bytes = int(getattr(self, "_async_h2d_chunk_bytes", _ASYNC_H2D_CHUNK_BYTES))
                for ch in _chunk_params_by_bytes(cpu_params, h2d_chunk_bytes):
                    queue.append(ch)
            self._async_h2d_active = True
        if not queue:
            return

        dev = torch.device("cuda", torch.cuda.current_device())
        cap = self._async_mem_cap_bytes
        cur_stream = torch.cuda.current_stream()
        h2d_stream = self._master_h2d_stream
        max_per_call = max(1, int(getattr(self, "_async_h2d_max_chunks_per_layer", _ASYNC_H2D_MAX_CHUNKS_PER_LAYER)))
        max_inflight = max(1, int(getattr(self, "_async_h2d_max_inflight", _ASYNC_H2D_MAX_INFLIGHT)))
        active_inflight = 0 if force_all else sum(1 for evt, _ in self._async_h2d_inflight if not evt.query())
        launched = 0
        while queue:
            if not force_all and (launched >= max_per_call or active_inflight >= max_inflight):
                break
            chunk = queue[0]
            chunk_bytes = sum(p.data.numel() * p.data.element_size() for p in chunk)
            if not force_all and (torch.cuda.memory_allocated(dev) + chunk_bytes > cap):
                break
            queue.popleft()
            # Allocate dst on cur_stream so all GPU blocks stay in the single default-stream
            # caching allocator pool (zero cross-stream pool splitting or record_stream fragmentation).
            items = []
            for p in chunk:
                if p.data.is_cuda:
                    continue
                dst = torch.empty(p.data.shape, dtype=p.data.dtype, device=dev)
                items.append((p, dst))
            if not items:
                continue
            alloc_evt = torch.cuda.Event()
            alloc_evt.record(cur_stream)
            h2d_stream.wait_event(alloc_evt)
            with torch.cuda.stream(h2d_stream):
                for p, dst in items:
                    dst.copy_(p.data, non_blocking=True)
                copy_evt = torch.cuda.Event()
                copy_evt.record(h2d_stream)
            self._async_h2d_inflight.append((copy_evt, items))
            launched += 1
            active_inflight += 1

    def _muon_momentum_optimizers(self):
        for opt in getattr(self, "chained_optimizers", ()):
            if getattr(opt, "is_stub_optimizer", False):
                continue
            inner = getattr(opt, "optimizer", None)
            if inner is not None and getattr(inner, "_async_mom_overlap", False):
                yield inner

    def _clear_deferred_clip_state(self) -> None:
        for opt in getattr(self, "chained_optimizers", ()):
            if getattr(opt, "is_stub_optimizer", False):
                continue
            if not isinstance(opt, Float16OptimizerWithFloat16Params):
                continue
            inner = getattr(opt, "optimizer", None)
            if inner is not None and hasattr(inner, "_deferred_grad_clip_scale"):
                inner._deferred_grad_clip_scale.clear()
            if getattr(opt, "_muon_bf16_grad_alias", False):
                for group in opt.fp32_from_float16_groups:
                    for main_param in group:
                        _DEFERRED_CLIP_OWNERS.pop(id(main_param), None)

    @torch.no_grad()
    def _flush_all_async_mom_d2h(self, sync: bool = True) -> None:
        for inner in _muon_momentum_optimizers(self):
            if inner._has_async_mom_d2h_work():
                inner.flush_async_mom_d2h(sync=sync)

    @torch.no_grad()
    def _discard_all_async_mom_h2d(self) -> None:
        for inner in _muon_momentum_optimizers(self):
            inner.discard_async_mom_h2d()

    @torch.no_grad()
    def _wire_async_overlap_hooks(self) -> tuple[int, int, int]:
        layers = _find_transformer_layers(getattr(self, "model_chunks", None))
        if not layers:
            return 0, 0, 0
        n_layers = len(layers)
        drain_layer = min(max(1, n_layers - 1), int(getattr(self, "_async_d2h_drain_layer", _ASYNC_D2H_DRAIN_LAYER)))
        prefetch_hi = min(n_layers - 1, int(getattr(self, "_async_prefetch_start_layer", _ASYNC_PREFETCH_START_LAYER)))
        has_async_mom = bool(list(_muon_momentum_optimizers(self)))
        mom_prefetch_hi = min(n_layers - 1, _ASYNC_MOM_PREFETCH_START_LAYER) if has_async_mom else -1
        qsa_mods, exp_mods = _find_d2h_windows(layers)
        has_d2h_windows = bool(qsa_mods or exp_mods)
        opt_ref = weakref.ref(self)
        handles = []

        def _make_window_hook(max_chunks_attr: str):
            def _win_pre_hook(mod, _args):
                opt = opt_ref()
                if opt is None:
                    return
                if opt._async_d2h_chunks:
                    _drain_async_d2h(opt, block=False)
                has_master_d2h = bool(opt._async_d2h_deferred or opt._async_d2h_pending_chunks or opt._async_d2h_chunks)
                if has_master_d2h:
                    # Gate on mod.training (NOT torch.is_grad_enabled()): Megatron full activation
                    # checkpointing runs the first forward pass under torch.no_grad().
                    if not mod.training:
                        offload_master(opt, include_streaming=False, sync=True)
                        return
                    _issue_async_d2h_chunks(opt, max_chunks=int(getattr(opt, max_chunks_attr, 1)))
                    return
                # Only issue deferred tail Momentum D2H once Master D2H is 100% drained (zero D2H FIFO collision).
                for inner in _muon_momentum_optimizers(opt):
                    if not inner._has_async_mom_d2h_work():
                        continue
                    if not mod.training:
                        inner.flush_async_mom_d2h(sync=True)
                    else:
                        inner._issue_async_mom_d2h_chunks(max_chunks=int(getattr(opt, max_chunks_attr, 1)))

            return _win_pre_hook

        for qmod in qsa_mods:
            handles.append(qmod.register_forward_pre_hook(_make_window_hook("_async_d2h_qsa_chunks")))
        for emod in exp_mods:
            handles.append(emod.register_forward_pre_hook(_make_window_hook("_async_d2h_expert_chunks")))

        for idx, layer in enumerate(layers):
            is_top = idx == n_layers - 1
            enable_prefetch = idx <= prefetch_hi
            # Strictly stop Momentum H2D before Layer 0 so timers("backward-compute").stop() has 0ms wait.
            enable_mom_prefetch = has_async_mom and (1 <= idx <= mom_prefetch_hi)

            def _make_pre_hook(layer_idx: int, is_top_layer: bool, can_prefetch: bool, can_mom_prefetch: bool):
                def _pre_hook(mod, args, kwargs):
                    opt = opt_ref()
                    if opt is None:
                        return
                    has_d2h_work = bool(
                        opt._async_d2h_deferred or opt._async_d2h_pending_chunks or opt._async_d2h_chunks
                    )
                    if has_d2h_work:
                        if not mod.training:
                            offload_master(opt, include_streaming=False, sync=True)
                        elif not has_d2h_windows:
                            if layer_idx < drain_layer:
                                if opt._async_d2h_deferred:
                                    _prepare_deferred_d2h_queue(opt)
                                rem = max(1, drain_layer - layer_idx)
                                n_issue = (
                                    max(1, math.ceil(len(opt._async_d2h_pending_chunks) / rem))
                                    if opt._async_d2h_pending_chunks
                                    else 0
                                )
                                if n_issue > 0:
                                    _issue_async_d2h_chunks(opt, max_chunks=n_issue)
                                else:
                                    _drain_async_d2h(opt, block=False)
                            else:
                                _issue_async_d2h_chunks(opt, max_chunks=None)
                                _drain_async_d2h(opt, block=True)
                        elif opt._async_d2h_chunks:
                            _drain_async_d2h(opt, block=False)
                    else:
                        for inner in _muon_momentum_optimizers(opt):
                            if not inner._has_async_mom_d2h_work():
                                continue
                            if not mod.training:
                                inner.flush_async_mom_d2h(sync=True)
                            elif not has_d2h_windows:
                                if layer_idx < drain_layer:
                                    inner._issue_async_mom_d2h_chunks(max_chunks=2)
                                else:
                                    inner.flush_async_mom_d2h(sync=True)
                            elif inner._inflight_mom_d2h_chunks:
                                inner._drain_async_mom_d2h(block=False)

                    # Attach lightweight tensor backward hook on live autograd inputs (fires once per
                    # microbatch layer backward, works with both full checkpointing and no checkpointing).
                    if (is_top_layer or can_prefetch or can_mom_prefetch) and torch.is_grad_enabled():
                        target_tensor = None
                        for a in args:
                            if torch.is_tensor(a) and a.requires_grad:
                                target_tensor = a
                                break
                        if target_tensor is None and kwargs:
                            for v in kwargs.values():
                                if torch.is_tensor(v) and v.requires_grad:
                                    target_tensor = v
                                    break
                        if (
                            target_tensor is not None
                            and getattr(target_tensor, "_muon_async_bwd_layer", -1) != layer_idx
                        ):
                            try:
                                target_tensor._muon_async_bwd_layer = layer_idx
                            except Exception:
                                pass

                            def _on_bwd(_grad):
                                o = opt_ref()
                                if o is None:
                                    return
                                if is_top_layer:
                                    o._async_bwd_mb_idx += 1
                                if o._async_bwd_mb_idx >= _expected_num_microbatches():
                                    if can_prefetch:
                                        _step_async_prefetch(o, force_all=False)
                                    if can_mom_prefetch and not o._async_h2d_queue:
                                        for inner in _muon_momentum_optimizers(o):
                                            inner.step_async_mom_prefetch(force_all=False)

                            target_tensor.register_hook(_on_bwd)

                return _pre_hook

            handles.append(
                layer.register_forward_pre_hook(
                    _make_pre_hook(idx, is_top, enable_prefetch, enable_mom_prefetch),
                    with_kwargs=True,
                )
            )

        def _last_layer_post_hook(_mod, _args, _out):
            opt = opt_ref()
            if opt is None:
                return
            if opt._async_d2h_chunks:
                _drain_async_d2h(opt, block=False)
            if opt._async_d2h_deferred or opt._async_d2h_pending_chunks:
                _issue_async_d2h_chunks(opt, max_chunks=None)
            if opt._async_d2h_chunks:
                _drain_async_d2h(opt, block=True)
            # Hard-drain tail Momentum D2H before chunked_lm_head and MB-0 backward.
            _flush_all_async_mom_d2h(opt, sync=True)

        handles.append(layers[-1].register_forward_hook(_last_layer_post_hook))
        self._async_hook_handles = handles
        return n_layers, len(qsa_mods), len(exp_mods)

    @torch.no_grad()
    def offload_master(self, include_streaming: bool = False, sync: bool = False) -> None:
        if not getattr(self, "_master_cpu_offload", False):
            return
        _discard_async_h2d(self)
        if sync:
            _discard_all_async_mom_h2d(self)
            _flush_all_async_mom_d2h(self, sync=True)
        buffers = self._master_cpu_buffers
        numa_pin = bool(getattr(self, "_numa_pin_memory", True))
        use_async = (
            getattr(self, "_master_async_overlap", False)
            and not sync
            and not include_streaming
            and torch.cuda.is_available()
        )
        if use_async:
            if getattr(self, "_async_hook_handles", None):
                # Idempotent deferred D2H: wait until next step MB-0 forward so framework
                # timers("optimizer").stop()'s cudaDeviceSynchronize() never serializes D2H.
                if getattr(self, "_async_d2h_deferred", False):
                    return
                pending_ids = self._async_d2h_param_ids
                has_gpu_master = any(
                    p.data.is_cuda and id(p) not in pending_ids
                    for p in _master_params(self, Float16OptimizerWithFloat16Params, include_streaming=False)
                )
                if has_gpu_master:
                    self._async_d2h_deferred = True
                return
            # Fallback when no forward hooks were wired on a non-standard model.
            self._async_d2h_deferred = True
            _issue_async_d2h_chunks(self, max_chunks=None)
            return

        _cancel_unissued_d2h(self)
        _drain_async_d2h(self, block=True)
        in_flight = []
        synced = False
        for param in _master_params(self, Float16OptimizerWithFloat16Params, include_streaming):
            if not param.data.is_cuda:
                continue
            if not synced:
                # Wait for compute stream writes before staging storage off GPU.
                torch.cuda.synchronize()
                synced = True
            src = param.data
            buf = pin_like(buffers, param, numa_pin=numa_pin)
            buf.copy_(src, non_blocking=True)
            in_flight.append((param, src, buf))
        if in_flight:
            torch.cuda.synchronize()
            for param, _src, buf in in_flight:
                param.data = buf
            in_flight.clear()

    @torch.no_grad()
    def reload_master(self, include_streaming: bool = False, sync: bool = False) -> None:
        if not getattr(self, "_master_cpu_offload", False):
            return
        _cancel_unissued_d2h(self)
        _drain_async_d2h(self, block=True)
        if getattr(self, "_master_async_overlap", False) and not include_streaming and torch.cuda.is_available():
            cur_stream = torch.cuda.current_stream()
            prefetched_chunks = len(self._async_h2d_inflight)
            remaining_chunks = len(self._async_h2d_queue)
            # Issue any chunks that did not fit earlier during backward on the dedicated H2D stream.
            if self._async_h2d_queue:
                _step_async_prefetch(self, force_all=True)
            inflight = self._async_h2d_inflight
            if inflight:
                for evt, items in inflight:
                    if sync:
                        evt.synchronize()
                    else:
                        cur_stream.wait_event(evt)
                    for param, dst in items:
                        param.data = dst
                    items.clear()
                inflight.clear()
            self._async_h2d_queue.clear()
            self._async_h2d_active = False
            if (
                prefetched_chunks > 0
                or remaining_chunks > 0
                or self._async_d2h_async_drained > 0
                or self._async_d2h_sync_drained > 0
            ):
                self._async_reload_calls += 1
                if self._async_reload_calls in (1, 2, 3):
                    _log(
                        "[PATCH] muon_master_async_overlap step#%d: h2d_prefetched=%d_chunks h2d_fallback=%d_chunks | "
                        "d2h_async_drained=%d d2h_sync_drained=%d (deferred_launches=%d) | bwd_mbs_seen=%d",
                        self._async_reload_calls,
                        prefetched_chunks,
                        remaining_chunks,
                        self._async_d2h_async_drained,
                        self._async_d2h_sync_drained,
                        self._async_d2h_deferred_launches,
                        self._async_bwd_mb_seen_last,
                    )
                self._async_d2h_async_drained = 0
                self._async_d2h_sync_drained = 0

        # Fallback for any remaining CPU params (e.g. include_streaming=True or non-overlapped path).
        moved = False
        for param in _master_params(self, Float16OptimizerWithFloat16Params, include_streaming):
            if not param.data.is_cuda:
                param.data = param.data.to("cuda", non_blocking=True)
                moved = True
        if moved and (sync or not getattr(self, "_master_async_overlap", False)):
            torch.cuda.synchronize()

    _orig_init = LayerWiseDistributedOptimizer.__init__
    _orig_f16_init = Float16OptimizerWithFloat16Params.__init__
    _orig_copy_grads = Float16OptimizerWithFloat16Params._copy_model_grads_to_main_grads
    _orig_copy_to_model = Float16OptimizerWithFloat16Params._copy_main_params_to_model_params
    _orig_copy_from_model = Float16OptimizerWithFloat16Params._copy_model_params_to_main_params

    def _f16_init(self, optimizer, config, grad_scaler, init_state_fn) -> None:
        if not _INIT_OFFLOAD_BUFFERS or not optimizer:
            return _orig_f16_init(self, optimizer, config, grad_scaler, init_state_fn)
        buffers = _INIT_OFFLOAD_BUFFERS[-1]
        pin_memory = bool(getattr(config, "pin_cpu_params", True)) and torch.cuda.is_available()
        numa_pin = True
        super(Float16OptimizerWithFloat16Params, self).__init__(optimizer, config, grad_scaler, init_state_fn)
        self.float16_groups = []
        self.fp32_from_float16_groups = []
        self.fp32_from_fp32_groups = []
        for param_group in self.optimizer.param_groups:
            float16_params_this_group = []
            fp32_params_this_group = []
            fp32_from_float16_params_this_group = []
            for i, param in enumerate(param_group["params"]):
                if not param.requires_grad:
                    continue
                if param.type() in ["torch.cuda.HalfTensor", "torch.cuda.BFloat16Tensor"]:
                    float16_params_this_group.append(param)
                    main_param = _clone_param_to_pinned_fp32(param, pin_memory=pin_memory, numa_pin=numa_pin)
                    tensor_parallel.copy_tensor_model_parallel_attributes(main_param, param)
                    if hasattr(tensor_parallel, "copy_gtp_attributes"):
                        tensor_parallel.copy_gtp_attributes(main_param, param)
                    copy_optimizer_param_metadata(main_param, param)
                    param_group["params"][i] = main_param
                    param.main_param = main_param
                    fp32_from_float16_params_this_group.append(main_param)
                    if param in self.optimizer.state:
                        self.optimizer.state[main_param] = self.optimizer.state.pop(param)
                    buffers[id(main_param)] = main_param.data
                elif param.type() == "torch.cuda.FloatTensor":
                    fp32_params_this_group.append(param)
                    param_group["params"][i] = param
                else:
                    raise TypeError(
                        "Wrapped parameters must be one of "
                        "torch.cuda.FloatTensor,  "
                        "torch.cuda.HalfTensor, or "
                        "torch.cuda.BFloat16Tensor. "
                        f"Received {param.type()}"
                    )
            self.float16_groups.append(float16_params_this_group)
            self.fp32_from_float16_groups.append(fp32_from_float16_params_this_group)
            self.fp32_from_fp32_groups.append(fp32_params_this_group)
        self.is_stub_optimizer = False

    def _pairs(self):
        for model_group, main_group in zip(self.float16_groups, self.fp32_from_float16_groups):
            yield from zip(model_group, main_group)

    def _has_cpu_masters(self) -> bool:
        return any(not p.data.is_cuda for group in self.fp32_from_float16_groups for p in group)

    @torch.no_grad()
    def _copy_model_grads_to_main_grads(self) -> None:
        buffers = getattr(self, "_master_stream_buffers", None)
        bf16_alias = bool(getattr(self, "_muon_bf16_grad_alias", False))
        if buffers is None and not bf16_alias and not _has_cpu_masters(self):
            return _orig_copy_grads(self)
        allow_bf16_alias = getattr(self, "grad_scaler", None) is None
        allowed_grad_dtypes = (torch.float32, torch.bfloat16) if allow_bf16_alias else (torch.float32,)
        inner_opt = getattr(self, "optimizer", None) if bf16_alias else None
        # Alias main_param.data to the GPU grad buffer during .grad assignment to pass
        # PyTorch's device/dtype check without staging the CPU master buffer onto GPU
        # or allocating +16.4 GiB of temporary FP32 gradient copies.
        for model_param, main_param in _pairs(self):
            src = getattr(model_param, "main_grad", None)
            if src is None:
                src = model_param.grad
            if src is not None:
                if not main_param.data.is_cuda:
                    cpu_buf = main_param.data
                    # Streamed Muon params bind BF16/FP32 DDP grad zero-copy; step() upcasts per-batch.
                    if (
                        getattr(main_param, "_muon_streamed", False)
                        and src.is_cuda
                        and src.shape == cpu_buf.shape
                        and src.dtype in allowed_grad_dtypes
                    ):
                        main_param.data = src
                        main_param.grad = src
                        main_param.data = cpu_buf
                    else:
                        grad_fp32 = src.float()
                        if grad_fp32.is_cuda and grad_fp32.shape == cpu_buf.shape and grad_fp32.dtype == cpu_buf.dtype:
                            main_param.data = grad_fp32
                            main_param.grad = grad_fp32
                            main_param.data = cpu_buf
                        elif buffers is not None:
                            reload_one(main_param)
                            main_param.grad = grad_fp32
                            offload_one(buffers, main_param)
                        else:
                            main_param.data = cpu_buf.to(grad_fp32.device, non_blocking=False)
                            main_param.grad = grad_fp32
                            main_param.data = cpu_buf
                elif (
                    bf16_alias
                    and allow_bf16_alias
                    and inner_opt is not None
                    and src.is_cuda
                    and src.dtype == torch.bfloat16
                    and src.shape == main_param.data.shape
                    and src.is_contiguous()
                ):
                    saved_data = main_param.data
                    main_param.data = src
                    main_param.grad = src
                    main_param.data = saved_data
                    _DEFERRED_CLIP_OWNERS[id(main_param)] = inner_opt
                else:
                    main_param.grad = src.float()
            model_param.grad = None
        for model_group in self.fp32_from_fp32_groups:
            for model_param in model_group:
                model_param.grad = model_param.main_grad

    @torch.no_grad()
    def _copy_main_params_to_model_params(self) -> None:
        inner = getattr(self, "optimizer", None)
        if getattr(inner, "_staged_model_params", False):
            inner._staged_model_params = False
            return
        if getattr(self, "_master_stream_buffers", None) is None and not _has_cpu_masters(self):
            return _orig_copy_to_model(self)
        for model_param, main_param in _pairs(self):
            model_param.data.copy_(main_param.data, non_blocking=False)

    @torch.no_grad()
    def _copy_model_params_to_main_params(self, state_dict=None) -> None:
        if state_dict is None and (getattr(self, "_master_stream_buffers", None) is not None or _has_cpu_masters(self)):
            for model_param, main_param in _pairs(self):
                main_param.data.copy_(model_param.data, non_blocking=False)
            return
        return _orig_copy_from_model(self, state_dict=state_dict)

    _orig_prepare_grads = LayerWiseDistributedOptimizer.prepare_grads
    _orig_step_with_ready_grads = LayerWiseDistributedOptimizer.step_with_ready_grads
    _orig_step = LayerWiseDistributedOptimizer.step
    _orig_allgather_params = LayerWiseDistributedOptimizer.allgather_params
    _orig_zero_grad = LayerWiseDistributedOptimizer.zero_grad

    def _release_consumed_main_grads(self) -> None:
        """Drop per-step fp32 main_param.grad clones once inner steps finish."""
        for opt in self.chained_optimizers:
            if getattr(opt, "is_stub_optimizer", False):
                continue
            if not isinstance(opt, Float16OptimizerWithFloat16Params):
                continue
            for group in opt.fp32_from_float16_groups:
                for p in group:
                    p.grad = None

    @torch.no_grad()
    def _low_mem_allgather_helper(params_list, group) -> None:
        dp_size = torch.distributed.get_world_size(group)
        if dp_size <= 1:
            return
        buckets_order: list[tuple[torch.device, torch.dtype]] = []
        seen: set[tuple[torch.device, torch.dtype]] = set()
        for params in params_list:
            for p in params:
                key = (p.device, p.dtype)
                if key not in seen:
                    seen.add(key)
                    buckets_order.append(key)
        if not buckets_order:
            return
        rank = torch.distributed.get_rank(group)
        for device, dtype in buckets_order:
            typed_list = [[p for p in params if p.device == device and p.dtype == dtype] for params in params_list]
            flat_sizes = [sum(p.numel() for p in params) for params in typed_list]
            max_flat = max(flat_sizes, default=0)
            if max_flat == 0:
                continue
            buf = torch.empty(max_flat, device=device, dtype=dtype)
            for i, params in enumerate(typed_list):
                sz = flat_sizes[i]
                if sz == 0:
                    continue
                view = buf[:sz]
                if i == rank:
                    offset = 0
                    for p in params:
                        n = p.numel()
                        view[offset : offset + n].copy_(p.data.reshape(-1))
                        offset += n
                src_global = torch.distributed.get_global_rank(group, i)
                torch.distributed.broadcast(view, src=src_global, group=group)
                if i != rank:
                    offset = 0
                    for p in params:
                        n = p.numel()
                        p.data.copy_(view[offset : offset + n].view_as(p))
                        offset += n
            del buf

    @torch.no_grad()
    def allgather_params(self) -> None:
        if not getattr(self, "_master_cpu_offload", False):
            return _orig_allgather_params(self)
        offload_master(self)
        _release_consumed_main_grads(self)
        if self.pg_collection is None:
            return
        if self.dp_cp_params_list:
            _low_mem_allgather_helper(self.dp_cp_params_list, self.dp_cp)
        if self.expt_dp_params_list:
            _low_mem_allgather_helper(self.expt_dp_params_list, self.expt_dp)

    def _wire_streaming(self) -> int:
        """给 muon 子优化器挂逐张量 master 流式搬运,返回挂上的参数数。"""
        try:
            from qwen4_turbo.optimizer.muon_momentum_offload import CpuOffloadTensorParallelMuon
        except ImportError:
            return 0
        wired = 0
        for opt in self.chained_optimizers:
            if getattr(opt, "is_stub_optimizer", False):
                continue
            if not isinstance(opt, Float16OptimizerWithFloat16Params):
                continue
            inner = getattr(opt, "optimizer", None)
            if not isinstance(inner, CpuOffloadTensorParallelMuon):
                continue
            opt._master_stream = True
            opt._master_stream_buffers = self._master_cpu_buffers
            inner._master_stream_buffers = self._master_cpu_buffers
            inner._master_to_model = {id(main): model for model, main in _pairs(opt)}
            inner._staged_model_params = False
            # optim 监控器改从 muon 的 step 循环取这批参数,原路径靠这个标记跳过它们。
            inner._im_tp_group = getattr(opt, "tp_group", None)
            for _, main in _pairs(opt):
                main._muon_streamed = True
            wired += len(inner._master_to_model)
        return wired

    def _wire_async_momentum(self, total_mem: int) -> int:
        """Enable Zero-Spike BF16 grad aliasing + 3D batch-slab async momentum on Muon sub-optimizers."""
        from qwen4_turbo.optimizer.muon_momentum_offload import CpuOffloadTensorParallelMuon

        wired = 0
        for opt in self.chained_optimizers:
            if getattr(opt, "is_stub_optimizer", False) or not isinstance(opt, Float16OptimizerWithFloat16Params):
                continue
            inner = getattr(opt, "optimizer", None)
            if not isinstance(inner, CpuOffloadTensorParallelMuon) or not inner.cpu_momentum_overlap:
                continue
            opt._muon_bf16_grad_alias = True
            inner._async_mom_overlap = True
            inner._fused_triton_ns = True
            inner._deferred_master_to_model = {id(main): model for model, main in _pairs(opt)}
            inner._im_tp_group = getattr(opt, "tp_group", None)
            inner._staged_model_params = False
            inner._mom_h2d_cap_bytes = int(total_mem * 0.675)
            inner._mom_step_h2d_cap_bytes = int(total_mem * 0.74)
            inner._mom_d2h_defer_max_bytes = int(3.5 * 1024**3)
            inner._mom_d2h_defer_cap_bytes = int(total_mem * 0.82)
            inner._mom_slab_d2h_max_inflight = 12
            wired += len(inner._deferred_master_to_model)
        return wired

    def __init__(self, *args, **kwargs) -> None:
        config = kwargs.get("config") if "config" in kwargs else (args[1] if len(args) > 1 else None)
        master_offload = bool(getattr(config, "muon_master_cpu_offload", False))
        buffers: dict = {}
        if master_offload:
            _INIT_OFFLOAD_BUFFERS.append(buffers)
        try:
            _orig_init(self, *args, **kwargs)
        finally:
            if master_offload:
                _INIT_OFFLOAD_BUFFERS.pop()
        self._master_cpu_buffers = buffers
        config = getattr(self, "config", config)
        self._master_cpu_offload = bool(getattr(config, "muon_master_cpu_offload", False))
        self._numa_pin_memory = True
        self._master_async_overlap = False
        self._async_d2h_deferred = False
        self._async_d2h_deferred_launches = 0
        self._async_d2h_pending_chunks = deque()
        self._async_d2h_chunks = deque()
        self._async_d2h_param_ids = set()
        self._async_h2d_queue = deque()
        self._async_h2d_inflight = []
        self._async_h2d_active = False
        self._async_bwd_mb_idx = 0
        self._async_bwd_mb_seen_last = 0
        self._async_d2h_async_drained = 0
        self._async_d2h_sync_drained = 0
        self._async_reload_calls = 0
        self._async_hook_handles = []
        self._async_mem_cap_bytes = 0
        self._async_d2h_chunk_bytes = _ASYNC_D2H_CHUNK_BYTES
        self._async_h2d_chunk_bytes = _ASYNC_H2D_CHUNK_BYTES
        self._async_prefetch_start_layer = _ASYNC_PREFETCH_START_LAYER
        self._async_d2h_drain_layer = _ASYNC_D2H_DRAIN_LAYER
        self._async_h2d_max_chunks_per_layer = _ASYNC_H2D_MAX_CHUNKS_PER_LAYER
        self._async_h2d_max_inflight = _ASYNC_H2D_MAX_INFLIGHT
        self._async_d2h_qsa_chunks = _ASYNC_D2H_QSA_CHUNKS
        self._async_d2h_expert_chunks = _ASYNC_D2H_EXPERT_CHUNKS
        if self._master_cpu_offload:
            _INSTANCES.append(weakref.ref(self))
            _hook_params_norm()
            if bool(getattr(config, "muon_master_stream", False)):
                _log("[PATCH] muon_master_offload: master streaming on %d muon params", _wire_streaming(self))
            elif bool(getattr(config, "muon_master_async_overlap", False)) and torch.cuda.is_available():
                self._master_async_overlap = True
                self._master_d2h_stream = torch.cuda.Stream()
                self._master_h2d_stream = torch.cuda.Stream()
                total_mem = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
                self._async_mem_cap_bytes = int(total_mem * _ASYNC_PREFETCH_HEADROOM_FRAC)
                wired_mom = _wire_async_momentum(self, total_mem)
                if wired_mom > 0:
                    # Pace Master H2D at L18..L11 so Momentum 3D-slab H2D runs cleanly on L10..L1.
                    self._async_prefetch_start_layer = _ASYNC_MASTER_PREFETCH_START_LAYER_WITH_MOM
                n_hooked, n_qsa, n_exp = _wire_async_overlap_hooks(self)
                _log(
                    "[PATCH] muon_master_offload: async master D2H/H2D overlap enabled "
                    "(hooked=%d layers, windows=qsa:%d/experts:%d, d2h=%.0fMiB, h2d=%.0fMiB@L%d, "
                    "h2d_cap=%.2fGiB, numa_pin=%s, async_mom_params=%d)",
                    n_hooked,
                    n_qsa,
                    n_exp,
                    self._async_d2h_chunk_bytes / (1024 * 1024),
                    self._async_h2d_chunk_bytes / (1024 * 1024),
                    self._async_prefetch_start_layer,
                    self._async_mem_cap_bytes / 1024**3,
                    self._numa_pin_memory,
                    wired_mom,
                )
            offload_master(self, include_streaming=True, sync=True)
            _log(
                "[PATCH] muon_master_offload: fp32 master offloaded to pinned host RAM (%d init-offloaded, numa_pin=%s)",
                len(buffers),
                self._numa_pin_memory,
            )

    def zero_grad(self, *args, **kwargs):
        if getattr(self, "_master_async_overlap", False):
            self._async_bwd_mb_seen_last = self._async_bwd_mb_idx
            self._async_bwd_mb_idx = 0
            _drain_async_d2h(self, block=False)
        return _orig_zero_grad(self, *args, **kwargs)

    @torch.no_grad()
    def _heal_streaming(self) -> bool:
        """存盘/加载路径把流式 master 整份搬回 GPU 且不负责搬走,在迭代开头兜住。"""
        if not getattr(self, "_master_cpu_offload", False):
            return False
        buffers = self._master_cpu_buffers
        moved = False
        for param in _master_params(self, Float16OptimizerWithFloat16Params, streaming_only=True):
            if not param.data.is_cuda:
                continue
            if not moved:
                torch.cuda.synchronize()
                moved = True
            offload_one(buffers, param, numa_pin=bool(getattr(self, "_numa_pin_memory", True)))
        return moved

    def prepare_grads(self) -> bool:
        # 子优化器的 _copy_model_grads_to_main_grads 以及随后的 grad-norm/裁剪都要求
        # master 已在 GPU 上。
        _clear_deferred_clip_state(self)
        if getattr(self, "_master_async_overlap", False):
            self._async_bwd_mb_seen_last = self._async_bwd_mb_idx
            self._async_bwd_mb_idx = 0
            _flush_all_async_mom_d2h(self, sync=True)
        if _heal_streaming(self):
            # 存盘留下的 ShardedTensor 可能被引用环持住,refcount 放不掉那份 CUDA storage。
            gc.collect()
            torch.cuda.empty_cache()
        _probe("fwd/bwd peak", reset=True)
        reload_master(self)
        found_inf = _orig_prepare_grads(self)
        _probe("main_grad->master peak", reset=True)
        return found_inf

    def step_with_ready_grads(self) -> bool:
        # 入口再 reload 一次:LayerWise 作为外层 ChainedOptimizer 子节点时 step 被绕过。
        reload_master(self)
        try:
            success = _orig_step_with_ready_grads(self)
            _probe("step peak")
            return success
        finally:
            _clear_deferred_clip_state(self)
            _discard_all_async_mom_h2d(self)
            _release_consumed_main_grads(self)
            offload_master(self)
            _probe("after offload", reset=True)

    def step(self, *args, **kwargs):
        # ChainedOptimizer.step 在 found_inf 时早退,step_with_ready_grads 不会执行。
        try:
            return _orig_step(self, *args, **kwargs)
        finally:
            _clear_deferred_clip_state(self)
            _discard_all_async_mom_h2d(self)
            _release_consumed_main_grads(self)
            offload_master(self)

    def _wrap_state_dict_for_load(orig, loading_arg_idx: int):
        def wrapper(self, *args, **kwargs):
            _discard_async_h2d(self)
            _discard_all_async_mom_h2d(self)
            _flush_all_async_mom_d2h(self, sync=True)
            is_loading = kwargs.get("is_loading", args[loading_arg_idx] if len(args) > loading_arg_idx else False)
            if is_loading:
                # Non-streamed sub-optimizers (e.g. FusedAdam) init state on p.data.device.
                reload_master(self, include_streaming=False, sync=True)
            elif getattr(self, "_master_cpu_offload", False) and (
                getattr(self, "_async_d2h_deferred", False)
                or getattr(self, "_async_d2h_pending_chunks", None)
                or getattr(self, "_async_d2h_chunks", None)
            ):
                # Ensure deferred/in-flight D2H is fully flushed to CPU before checkpoint serialization.
                offload_master(self, include_streaming=False, sync=True)
            else:
                _drain_async_d2h(self, block=True)
            return orig(self, *args, **kwargs)

        wrapper.__name__ = getattr(orig, "__name__", "wrapper")
        wrapper.__qualname__ = getattr(orig, "__qualname__", "wrapper")
        return wrapper

    def _wrap_load_state_dict(orig):
        def wrapper(self, *args, **kwargs):
            _clear_deferred_clip_state(self)
            _discard_async_h2d(self)
            _discard_all_async_mom_h2d(self)
            _flush_all_async_mom_d2h(self, sync=True)
            reload_master(self, include_streaming=False, sync=True)
            try:
                return orig(self, *args, **kwargs)
            finally:
                offload_master(self, include_streaming=True, sync=True)

        wrapper.__name__ = getattr(orig, "__name__", "wrapper")
        wrapper.__qualname__ = getattr(orig, "__qualname__", "wrapper")
        return wrapper

    def _hook_params_norm() -> None:
        global _CALC_NORM_HOOKED
        if _CALC_NORM_HOOKED:
            return
        try:
            from megatron.training import training as mlm_training
            from megatron.training.utils import common_utils as mlm_common_utils
        except ImportError:
            return
        orig = getattr(mlm_common_utils, "calc_params_l2_norm", None) or getattr(
            mlm_training, "calc_params_l2_norm", None
        )
        if orig is None:
            return
        _CALC_NORM_HOOKED = True

        def calc_params_l2_norm(*args, **kwargs):
            # model param 的 .main_param 直指 master,offload 后它是 CPU 张量,
            # multi_tensor_l2norm 会拿到 host 指针。
            live = [ref() for ref in _INSTANCES]
            live = [opt for opt in live if opt is not None]
            for opt in live:
                reload_master(opt, include_streaming=True, sync=True)
            try:
                return orig(*args, **kwargs)
            finally:
                for opt in live:
                    offload_master(opt, include_streaming=True, sync=True)

        mlm_common_utils.calc_params_l2_norm = calc_params_l2_norm
        if hasattr(mlm_training, "calc_params_l2_norm"):
            mlm_training.calc_params_l2_norm = calc_params_l2_norm
        _log("[PATCH] muon_master_offload: megatron.training calc_params_l2_norm wrapped (reload/offload)")

    LayerWiseDistributedOptimizer.offload_master = offload_master
    LayerWiseDistributedOptimizer.reload_master = reload_master
    LayerWiseDistributedOptimizer.__init__ = __init__
    LayerWiseDistributedOptimizer.zero_grad = zero_grad
    LayerWiseDistributedOptimizer.prepare_grads = prepare_grads
    LayerWiseDistributedOptimizer.step_with_ready_grads = step_with_ready_grads
    LayerWiseDistributedOptimizer.step = step
    LayerWiseDistributedOptimizer.allgather_params = allgather_params

    # Guard Apex multi_tensor_applier against mixed [fp32, bf16] grad lists when BF16 grads bind zero-copy.
    try:
        from megatron.core.optimizer import clip_grads as _clip_grads

        _orig_mta = _clip_grads.multi_tensor_applier
        _l2_impl = getattr(_clip_grads, "l2_norm_impl", None)

        def _dtype_safe_multi_tensor_applier(op, noop_flag_buffer, tensor_lists, *args):
            if not tensor_lists or not tensor_lists[0]:
                return _orig_mta(op, noop_flag_buffer, tensor_lists, *args)
            first_dtype = tensor_lists[0][0].dtype
            if all(t.dtype == first_dtype for t in tensor_lists[0]):
                return _orig_mta(op, noop_flag_buffer, tensor_lists, *args)
            groups: dict[torch.dtype, list[list[torch.Tensor]]] = {}
            group_indices: dict[torch.dtype, list[int]] = {}
            for idx, t0 in enumerate(tensor_lists[0]):
                dt = t0.dtype
                if dt not in groups:
                    groups[dt] = [[] for _ in tensor_lists]
                    group_indices[dt] = []
                group_indices[dt].append(idx)
                for li, tlist in enumerate(tensor_lists):
                    groups[dt][li].append(tlist[idx])
            if op is _l2_impl:
                per_tensor = bool(args and args[0])
                sq_sum = None
                per_tensor_out = (
                    torch.empty(len(tensor_lists[0]), dtype=torch.float32, device=tensor_lists[0][0].device)
                    if per_tensor
                    else None
                )
                for dt, sub_lists in groups.items():
                    norm_i, per_i = _orig_mta(op, noop_flag_buffer, sub_lists, *args)
                    sq = norm_i.float().square()
                    sq_sum = sq if sq_sum is None else sq_sum + sq
                    if per_tensor_out is not None and per_i is not None:
                        for pos, orig_idx in enumerate(group_indices[dt]):
                            per_tensor_out[orig_idx] = per_i[pos].float()
                return sq_sum.sqrt(), per_tensor_out
            last_res = None
            for sub_lists in groups.values():
                last_res = _orig_mta(op, noop_flag_buffer, sub_lists, *args)
            return last_res

        _clip_grads.multi_tensor_applier = _dtype_safe_multi_tensor_applier

        _orig_clip_grad_by_total_norm = _clip_grads.clip_grad_by_total_norm_fp32

        def _deferred_clip_grad_by_total_norm_fp32(
            parameters,
            max_norm,
            total_norm,
            use_decoupled_grad: bool = False,
        ):
            if use_decoupled_grad or not _DEFERRED_CLIP_OWNERS:
                return _orig_clip_grad_by_total_norm(
                    parameters, max_norm, total_norm, use_decoupled_grad=use_decoupled_grad
                )
            if isinstance(parameters, torch.Tensor):
                param_list = [parameters]
            else:
                param_list = list(parameters)
            normal_params = []
            deferred_items = []
            for p in param_list:
                owner = _DEFERRED_CLIP_OWNERS.get(id(p))
                if owner is not None and p.grad is not None and p.grad.dtype == torch.bfloat16:
                    deferred_items.append((p, owner))
                else:
                    normal_params.append(p)
            if normal_params:
                _orig_clip_grad_by_total_norm(normal_params, max_norm, total_norm, use_decoupled_grad=False)
            if deferred_items:
                clip_coeff = max_norm / (total_norm + 1.0e-6)
                if isinstance(clip_coeff, torch.Tensor):
                    # Preserve 0-sync GPU scalar tensor; clamp in FP32 without mutating caller's total_norm.
                    scale_obj = clip_coeff.detach().float().clamp(max=1.0).reshape(())
                    for p, owner in deferred_items:
                        owner._deferred_grad_clip_scale[id(p)] = scale_obj
                elif float(clip_coeff) < 1.0:
                    scale_f = float(clip_coeff)
                    for p, owner in deferred_items:
                        owner._deferred_grad_clip_scale[id(p)] = scale_f

        from qwen4_turbo.optimizer.muon_momentum_offload import patch_exports as _patch_exports

        _patch_exports(_clip_grads, {"clip_grad_by_total_norm_fp32": _deferred_clip_grad_by_total_norm_fp32})
    except Exception as exc:
        logger.warning("[PATCH] muon_master_offload: clip_grads multi_tensor_applier wrap skipped: %s", exc)

    Float16OptimizerWithFloat16Params.__init__ = _f16_init
    Float16OptimizerWithFloat16Params._copy_model_grads_to_main_grads = _copy_model_grads_to_main_grads
    Float16OptimizerWithFloat16Params._copy_main_params_to_model_params = _copy_main_params_to_model_params
    Float16OptimizerWithFloat16Params._copy_model_params_to_main_params = _copy_model_params_to_main_params

    ckpt_hooks = []
    # 存盘不搬回 GPU;is_loading=True 时先把非流式 master(如 FusedAdam)搬回 GPU 以对齐 state 设备。
    for name, arg_idx in (("sharded_state_dict", 1), ("state_dict", 0)):
        orig = getattr(LayerWiseDistributedOptimizer, name, None)
        if orig is not None:
            setattr(LayerWiseDistributedOptimizer, name, _wrap_state_dict_for_load(orig, arg_idx))
            ckpt_hooks.append(name)
    orig_load = getattr(LayerWiseDistributedOptimizer, "load_state_dict", None)
    if orig_load is not None:
        LayerWiseDistributedOptimizer.load_state_dict = _wrap_load_state_dict(orig_load)
        ckpt_hooks.append("load_state_dict")

    record(
        "muon_master_offload",
        bound=["LayerWiseDistributedOptimizer.*", "Float16OptimizerWithFloat16Params.*"] + ckpt_hooks,
    )
    logger.warning(
        "[PATCH] muon_master_offload: LayerWiseDistributedOptimizer hooked "
        "(__init__/prepare_grads/step/step_with_ready_grads + %s) and "
        "Float16OptimizerWithFloat16Params grad/param copies hooked; "
        "gated on optimizer.muon_master_cpu_offload / muon_master_stream",
        ", ".join(ckpt_hooks) or "<none>",
    )


install()
