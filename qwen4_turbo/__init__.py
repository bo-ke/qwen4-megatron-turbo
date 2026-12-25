# Copyright (c) 2026. Licensed under the Apache License, Version 2.0.

"""qwen4-megatron-turbo: High-throughput Qwen4-Exp / Hybrid-MoE training accelerator for NVIDIA Megatron-LM.

Zero-invasion, strictly opt-in plugin package layering on top of unmodified upstream
``NVIDIA/Megatron-LM`` (both stock ``main`` and ``main + PR 1..4``).

Usage::

    from qwen4_turbo import TurboConfig, apply_qwen4_turbo

    apply_qwen4_turbo(TurboConfig.full_fp8())
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Optional

from qwen4_turbo.registry import installed, record, require, stats, summary

logger = logging.getLogger(__name__)
if os.environ.get("QWEN4_TURBO_VERBOSE", "0") in ("1", "true", "True"):
    _pkg_logger = logging.getLogger("qwen4_turbo")
    _pkg_logger.setLevel(logging.INFO)
    _pkg_logger.propagate = False
    if not _pkg_logger.handlers:
        _h = logging.StreamHandler()
        _h.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
        _pkg_logger.addHandler(_h)
_aliases_registered = False
_muon_installed = False


@dataclass
class TurboConfig:
    """Explicit opt-in switches for every optimization layer (no environment-variable magic).

    All high-throughput FP8 / external-kernel / custom-CP options default to ``False`` when
    constructing ``TurboConfig()`` directly, or use :meth:`full_bf16` / :meth:`full_fp8` presets.
    """

    # Tier 1: Core Qwen4-Exp model enablement (also submitted as NVIDIA/Megatron-LM PR 1-4)
    qsa_use_gqak: bool = True
    qsa_force_sparse: bool = True
    qsa_cp_recompute: bool = True
    qwen4_fused_ops: bool = True
    engram_offload: bool = True
    engram_offload_pin_memory: bool = True
    chunked_lm_head: bool = True
    lm_head_chunk_size: int = 4096

    # Tier 2: Custom CP, recompute caching & selective recompute
    cp_partition_mode: str = "zigzag"  # "zigzag" | "striped_zigzag" | "contiguous"
    qsa_cache_recompute: bool = False
    recompute_skip_layers: str = ""
    recompute_mlp_only_on_skip: bool = False

    # Tier 3: GDN linear-attention fast kernels & Z-local FP8 A2A
    gdn_fast_kernels: bool = False
    gdn_zlocal_fp8_a2a: bool = False

    # Tier 4: MoE acceleration (SonicMoE zero-gather + deduplicated / FP8 AllToAll)
    moe_kernel_backend: str = "te"  # "te" | "sonicmoe"
    moe_dedup_a2a: bool = False
    moe_fp8_a2a: bool = False

    # Tier 5: Opt-in Dense Linear delayed-amax FP8 (LM-Head always stays pure BF16)
    fp8_dense_linear: bool = False

    # Tier 6: Async CPU-offloaded Muon optimizer (master weights + momentum + batched NS)
    muon_offload: bool = False

    @classmethod
    def bridge_4prs_only(cls) -> "TurboConfig":
        """Match the exact feature set of NVIDIA/Megatron-LM PR 1-4 (pure BF16, standard zigzag)."""
        return cls()

    @classmethod
    def full_bf16(cls) -> "TurboConfig":
        """Full pure-BF16 high-throughput stack (~6.1k tok/s/GPU on 8x Hopper 256k)."""
        return cls(
            cp_partition_mode="striped_zigzag",
            qsa_cache_recompute=True,
            gdn_fast_kernels=True,
            gdn_zlocal_fp8_a2a=False,
            moe_kernel_backend="sonicmoe",
            moe_dedup_a2a=True,
            moe_fp8_a2a=False,
            fp8_dense_linear=False,
            muon_offload=True,
        )

    @classmethod
    def full_fp8(cls) -> "TurboConfig":
        """Full 3-way FP8 + BF16 LM-Head stack (~6.5k-7.4k+ tok/s/GPU on Hopper 256k)."""
        return cls(
            cp_partition_mode="striped_zigzag",
            qsa_cache_recompute=True,
            gdn_fast_kernels=True,
            gdn_zlocal_fp8_a2a=True,
            moe_kernel_backend="sonicmoe",
            moe_dedup_a2a=True,
            moe_fp8_a2a=True,
            fp8_dense_linear=True,
            muon_offload=True,
        )


def register_qwen4_aliases() -> None:
    """Register public ``qwen4_moe`` HF architecture aliases onto Megatron-LM's ``Qwen4ExpBridge``."""
    global _aliases_registered
    if _aliases_registered:
        return
    try:
        from megatron.bridge.conversion.model_bridge import MegatronModelBridge
        from megatron.bridge.models.qwen.qwen4_exp.modeling.vl_model import Qwen4ExpVLModel
        from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_bridge import Qwen4ExpBridge
    except ImportError as exc:
        logger.debug("[qwen4-turbo] skipping qwen4_moe alias registration: %s", exc)
        return

    for arch in ("Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM"):
        MegatronModelBridge.register_bridge(source=arch, target=Qwen4ExpVLModel)(Qwen4ExpBridge)
    _aliases_registered = True


def install_muon_offload() -> None:
    """Install batched Newton-Schulz + async CPU master/momentum offload for Megatron Muon."""
    global _muon_installed
    if _muon_installed:
        return
    from qwen4_turbo.optimizer.muon_batched_step import install as _install_muon_batched_step

    _install_muon_batched_step()
    import qwen4_turbo.optimizer.muon_momentum_offload  # noqa: F401
    import qwen4_turbo.optimizer.muon_master_offload  # noqa: F401

    _muon_installed = True


def apply_qwen4_turbo(
    cfg: Optional[TurboConfig] = None, *, model_config: object | None = None
) -> TurboConfig:
    """Install the requested Qwen4-Exp / Hybrid-MoE optimizations onto upstream Megatron-LM.

    Idempotent and safe to call before model construction. Pass ``model_config`` (your
    ``Qwen4ExpModelConfig`` / ``PretrainConfigContainer.model``) to attach ``sonicmoe``
    pre/post-wrap hooks automatically.
    """
    if cfg is None:
        cfg = TurboConfig()

    register_qwen4_aliases()

    from qwen4_turbo.moe.dedup_a2a import apply_dedup_moe_a2a
    from qwen4_turbo.moe.sonic_experts import apply_moe_kernel_backend
    from qwen4_turbo.qwen4.chunked_lm_head import apply_qwen4_chunked_lm_head
    from qwen4_turbo.qwen4.compat import apply_engram_offload, apply_qwen4_compat
    from qwen4_turbo.qwen4.fp8_dense_linear import apply_fp8_dense_linear
    from qwen4_turbo.qwen4.fused_ops import apply_qwen4_fused_ops
    from qwen4_turbo.qwen4.qsa_attention import apply_qsa_gqa_path
    from qwen4_turbo.qwen4.qsa_cp import apply_qsa_ple_cp
    from qwen4_turbo.qwen4.qsa_indexer import apply_qsa_indexer

    apply_qwen4_compat()

    if cfg.engram_offload:
        apply_engram_offload(pin_memory=cfg.engram_offload_pin_memory)

    if cfg.chunked_lm_head:
        apply_qwen4_chunked_lm_head(enabled=True, chunk_size=cfg.lm_head_chunk_size)

    if cfg.qsa_use_gqak:
        apply_qsa_indexer()
        apply_qsa_gqa_path()

    if cfg.qsa_cp_recompute:
        apply_qsa_ple_cp(
            cache_recompute=cfg.qsa_cache_recompute,
            cp_partition_mode=cfg.cp_partition_mode,
        )

    if cfg.qwen4_fused_ops:
        apply_qwen4_fused_ops(
            fused_ops=True,
            recompute_skip_layers=cfg.recompute_skip_layers,
            recompute_mlp_only_on_skip=cfg.recompute_mlp_only_on_skip,
            cp_partition_mode=cfg.cp_partition_mode,
            gdn_zlocal_fp8_a2a=cfg.gdn_zlocal_fp8_a2a,
            gdn_fast_kernels=cfg.gdn_fast_kernels,
        )
    elif cfg.gdn_fast_kernels:
        from qwen4_turbo.qwen4.gdn_fast_kernels import apply_qwen4_fast_gdn_kernels

        apply_qwen4_fast_gdn_kernels(enabled=True)

    if cfg.moe_dedup_a2a or cfg.moe_fp8_a2a:
        apply_dedup_moe_a2a(enabled=cfg.moe_dedup_a2a, fp8_a2a=cfg.moe_fp8_a2a)

    if cfg.moe_kernel_backend == "sonicmoe":
        if model_config is None:
            raise ValueError(
                "moe_kernel_backend='sonicmoe' requires passing model_config=... to apply_qwen4_turbo()."
            )
        apply_moe_kernel_backend(model_config, "sonicmoe")

    # Ensure GDN pre-GDR fusion is enabled on model_config when Z-local FP8 A2A / fast GDN are requested,
    # otherwise gdn_zlocal_fp8_a2a silently falls back to the unfused path.
    if model_config is not None and (cfg.gdn_zlocal_fp8_a2a or cfg.gdn_fast_kernels):
        tr = getattr(model_config, "transformer", model_config)
        if hasattr(tr, "gdn_pre_gated_delta_rule_fusion"):
            tr.gdn_pre_gated_delta_rule_fusion = True

    if cfg.fp8_dense_linear:
        apply_fp8_dense_linear(enabled=True)

    if cfg.muon_offload:
        install_muon_offload()

    logger.info("[qwen4-turbo] active patches:\n%s", summary())
    return cfg


__all__ = [
    "TurboConfig",
    "apply_qwen4_turbo",
    "install_muon_offload",
    "installed",
    "record",
    "register_qwen4_aliases",
    "require",
    "stats",
    "summary",
]
