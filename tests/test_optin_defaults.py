# Copyright (c) 2026. Licensed under the Apache License, Version 2.0.

"""Verify qwen4-megatron-turbo has strictly opt-in defaults and zero import side effects."""

from qwen4_turbo import TurboConfig


def test_default_turbo_config_keeps_fp8_and_external_kernels_disabled():
    cfg = TurboConfig()
    assert cfg.cp_partition_mode == "zigzag"
    assert cfg.qsa_cache_recompute is False
    assert cfg.gdn_fast_kernels is False
    assert cfg.gdn_zlocal_fp8_a2a is False
    assert cfg.moe_kernel_backend == "te"
    assert cfg.moe_dedup_a2a is False
    assert cfg.moe_fp8_a2a is False
    assert cfg.fp8_dense_linear is False
    assert cfg.muon_offload is False


def test_presets_enable_expected_tiers():
    bf16 = TurboConfig.full_bf16()
    assert bf16.cp_partition_mode == "striped_zigzag"
    assert bf16.moe_kernel_backend == "sonicmoe"
    assert bf16.moe_dedup_a2a is True
    assert bf16.gdn_fast_kernels is True
    assert bf16.muon_offload is True
    assert bf16.moe_fp8_a2a is False
    assert bf16.fp8_dense_linear is False
    assert bf16.gdn_zlocal_fp8_a2a is False

    fp8 = TurboConfig.full_fp8()
    assert fp8.moe_fp8_a2a is True
    assert fp8.fp8_dense_linear is True
    assert fp8.gdn_zlocal_fp8_a2a is True
    assert fp8.chunked_lm_head is True
