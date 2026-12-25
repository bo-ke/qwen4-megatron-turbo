"""Lightweight cached CUDA device capability helpers."""

from __future__ import annotations

from contextlib import nullcontext

import torch

_SM_CAP_CACHE: dict[int, tuple[int, int]] = {}


def get_device_capability_cached(device: torch.device) -> tuple[int, int]:
    """Return cached (major, minor) SM capability for a CUDA device, or (0, 0) for non-CUDA."""
    if device.type != "cuda":
        return (0, 0)
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cap = _SM_CAP_CACHE.get(idx)
    if cap is None:
        cap = torch.cuda.get_device_capability(idx)
        _SM_CAP_CACHE[idx] = cap
    return cap


def is_hopper_or_newer(device: torch.device) -> bool:
    """Return True if ``device`` is an NVIDIA Hopper (SM90) or newer GPU."""
    return get_device_capability_cached(device) >= (9, 0)


def is_ada_or_newer(device: torch.device) -> bool:
    """Return True if ``device`` is an NVIDIA Ada (SM89) or newer GPU."""
    return get_device_capability_cached(device) >= (8, 9)


def numa_pin_scope(device=None, *, enabled: bool = True):
    """Return a context manager binding host allocations to ``device``'s local NUMA node."""
    if not enabled:
        return nullcontext()
    from qwen4_turbo.optimizer.muon_master_offload import numa_local_pin_scope

    return numa_local_pin_scope(device, enabled=enabled)
