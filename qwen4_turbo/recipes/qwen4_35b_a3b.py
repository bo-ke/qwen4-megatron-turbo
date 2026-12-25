# Copyright (c) 2026. Licensed under the Apache License, Version 2.0.

"""Ready-to-run Qwen4-35B-A3B 256k recipes for upstream NVIDIA/Megatron-LM ``run_recipe.py``.

Example (single node, 8x Hopper 80GB, 256k context, full 3-way FP8 turbo)::

    torchrun --nproc_per_node=8 examples/bridge/recipes/run_recipe.py \\
        --recipe qwen4_turbo.recipes.qwen4_35b_a3b:qwen4_35b_a3b_256k_fp8_1node

Override model config path via ``QWEN4_CONFIG_JSON`` (defaults to built-in Qwen4-35B-A3B architecture
constants so mock benchmarking works even without downloading Hugging Face files).
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import torch

from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.bridge.models.common.recipes.optimizer_utils import (
    distributed_fused_adam_with_cosine_annealing,
    distributed_muon_with_cosine_annealing,
)
from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_bridge import Qwen4ExpBridge
from megatron.training.config import PretrainConfigContainer, TokenizerConfig, target_allowlist

from qwen4_turbo import TurboConfig, apply_qwen4_turbo

# Canonical Qwen4-35B-A3B text architecture (40 layers: 30 GDN + 10 QSA, 256 experts top-8, PLE L2)
_DEFAULT_QWEN4_35B_A3B_TEXT_CONFIG: dict = {
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 248044,
    "eos_token_id": 248044,
    "full_attention_interval": 4,
    "hc_count": 4,
    "hc_lowrank": 256,
    "head_dim": 256,
    "heads_per_ngram": 8,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
    "indexer_head_dim": 128,
    "indexer_kv_heads": 1,
    "indexer_n_heads": 4,
    "initializer_range": 0.02,
    "layer_types": [
        "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(40)
    ],
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_value_head_dim": 128,
    "make_ngram_vocab_size_divisible_by": 512,
    "max_position_embeddings": 1048576,
    "moe_intermediate_size": 512,
    "ngram_size": 3,
    "ngram_vocab_size_base": 10000000,
    "num_attention_heads": 16,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 40,
    "num_key_value_heads": 2,
    "output_gate_type": "sigmoid",
    "partial_rotary_factor": 0.25,
    "ple_conv_kernel_size": 4,
    "ple_embed_dim": 2048,
    "ple_layer_ids": [2],
    "rms_norm_eps": 1e-6,
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000,
        "rope_type": "default",
    },
    "router_aux_loss_coef": 0.001,
    "seed": 1234,
    "shared_expert_intermediate_size": 512,
    "vocab_size": 248320,
}


def _build_qwen4_35b_a3b_model_config(config_json: str | None = None):
    if config_json and os.path.isfile(config_json):
        with open(config_json, "r", encoding="utf-8") as f:
            raw = json.load(f)
        tc = dict(raw.get("text_config", raw))
        tc.setdefault("seed", 1234)
        tie = bool(raw.get("tie_word_embeddings", False))
    else:
        tc = dict(_DEFAULT_QWEN4_35B_A3B_TEXT_CONFIG)
        tie = False
    hf_text = SimpleNamespace(**tc)
    hf_text.vision_config = None
    hf_text.tie_word_embeddings = tie
    return Qwen4ExpBridge().hf_config_to_model_config(hf_text)


def _make_256k_1node_recipe(
    turbo: TurboConfig,
    *,
    seq_length: int = 262144,
    global_batch_size: int = 4,
    train_iters: int = 10,
    use_muon: bool = True,
) -> PretrainConfigContainer:
    cfg = _pretrain_common()
    cfg.model = _build_qwen4_35b_a3b_model_config(os.environ.get("QWEN4_CONFIG_JSON"))
    apply_qwen4_turbo(turbo, model_config=cfg.model)
    target_allowlist.add_exact("qwen4_turbo.recipes.forward_step.forward_step")
    cfg.model.seq_length = seq_length

    tr = cfg.model.transformer
    tr.bf16 = True
    tr.params_dtype = torch.bfloat16
    tr.pipeline_dtype = torch.bfloat16
    tr.tensor_model_parallel_size = 1
    tr.context_parallel_size = 8
    tr.sequence_parallel = False
    tr.pipeline_model_parallel_size = 1
    tr.expert_model_parallel_size = 8
    tr.expert_tensor_parallel_size = 1
    tr.ple_freeze_ngram_embeddings = True
    tr.ple_embedding_sharding = "ep"
    tr.gdn_kernel_backend = "fla"
    tr.gdn_pre_gated_delta_rule_fusion = bool(turbo.gdn_fast_kernels or turbo.gdn_zlocal_fp8_a2a)
    tr.moe_token_dispatcher_type = "alltoall"
    tr.moe_grouped_gemm = True
    tr.moe_permute_fusion = True
    tr.moe_router_fusion = True
    tr.moe_shared_expert_overlap = True
    tr.moe_router_load_balancing_type = "seq_aux_loss"
    tr.moe_aux_loss_coeff = 1e-4
    tr.cross_entropy_loss_fusion = True
    tr.cross_entropy_fusion_impl = "te"
    tr.calculate_per_token_loss = True
    tr.gradient_accumulation_fusion = True
    tr.bias_activation_fusion = True
    tr.hidden_dropout = 0.0
    tr.attention_dropout = 0.0
    tr.cuda_graph_impl = "none"
    tr.tp_comm_overlap = False
    if not getattr(tr, "qwen4_mrope", False) and getattr(tr, "mrope_section", None) is None:
        tr.apply_rope_fusion = True
    tr.qsa_force_sparse = turbo.qsa_force_sparse
    tr.recompute_granularity = "full"
    tr.recompute_method = "uniform"
    tr.recompute_num_layers = 1

    # Also mirror onto native PR 1-4 config fields when running on main + PR 1-4.
    if hasattr(tr, "qsa_sparse_backend"):
        tr.qsa_sparse_backend = "triton" if turbo.qsa_use_gqak else "flex"
    if hasattr(tr, "qwen4_fused_ops"):
        tr.qwen4_fused_ops = turbo.qwen4_fused_ops
    if hasattr(tr, "ple_offload_ngram_embeddings"):
        tr.ple_offload_ngram_embeddings = turbo.engram_offload
    if hasattr(tr, "lm_head_chunk_size"):
        tr.lm_head_chunk_size = None if turbo.chunked_lm_head else None

    cfg.train.train_iters = train_iters
    cfg.train.global_batch_size = global_batch_size
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 10
    cfg.train.empty_unused_memory_level = 0
    cfg.validation.eval_iters = 0
    cfg.validation.eval_interval = train_iters + 100

    if use_muon:
        cfg.optimizer, cfg.scheduler = distributed_muon_with_cosine_annealing(
            muon_momentum=0.95,
            muon_use_nesterov=True,
            muon_scale_mode="spectral",
            muon_fp32_matmul_prec="medium",
            muon_num_ns_steps=5,
            muon_tp_mode="duplicated",
            muon_extra_scale_factor=0.2294,
            muon_scalar_optimizer="adam",
            lr_warmup_iters=2,
            lr_decay_iters=train_iters,
            weight_decay=0.1,
            max_lr=3e-5,
            min_lr=3e-6,
            clip_grad=1.0,
        )
        cfg.optimizer.params_dtype = torch.bfloat16
        cfg.optimizer.use_distributed_optimizer = False
        cfg.optimizer.use_layer_wise_distributed_optimizer = True
        cfg.optimizer.muon_ns_batch_size = 32
        if turbo.muon_offload:
            cfg.optimizer.muon_master_cpu_offload = True
            cfg.optimizer.muon_master_async_overlap = True
            cfg.optimizer.muon_momentum_cpu_offload = True
            cfg.optimizer.muon_d2h_max_inflight = 4
    else:
        cfg.optimizer, cfg.scheduler = distributed_fused_adam_with_cosine_annealing(
            lr_warmup_iters=2,
            lr_decay_iters=train_iters,
            max_lr=3e-5,
            min_lr=3e-6,
            weight_decay=0.0,
        )
        cfg.optimizer.use_distributed_optimizer = True
        cfg.optimizer.overlap_param_gather = False
        cfg.optimizer.use_precision_aware_optimizer = True
        cfg.optimizer.main_grads_dtype = torch.bfloat16
        cfg.optimizer.optimizer_cpu_offload = True
        cfg.optimizer.optimizer_offload_fraction = 1.0
        cfg.optimizer.use_torch_optimizer_for_cpu_offload = True

    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.overlap_param_gather = False
    cfg.ddp.average_in_collective = False
    cfg.ddp.use_distributed_optimizer = cfg.optimizer.use_distributed_optimizer

    cfg.data.dataset.sequence_length = seq_length
    cfg.data.dataset.split = "100,0,0"
    cfg.data.dataset.create_attention_mask = False
    cfg.tokenizer = TokenizerConfig(tokenizer_type="NullTokenizer", vocab_size=248320)

    cfg.checkpoint.save = None
    cfg.checkpoint.load = None
    cfg.checkpoint.save_interval = 0
    cfg.logger.log_interval = 1
    cfg.logger.log_throughput = True
    cfg.logger.tensorboard_dir = None
    cfg.logger.timing_log_level = 2
    cfg.forward_step = "qwen4_turbo.recipes.forward_step:forward_step"
    return cfg


def qwen4_35b_a3b_256k_fp8_1node() -> PretrainConfigContainer:
    """Full 3-way FP8 + BF16 LM-Head + SonicMoE + striped_zigzag + GDN fast + Muon offload."""
    return _make_256k_1node_recipe(
        TurboConfig.full_fp8(),
        seq_length=int(os.environ.get("QWEN4_SEQ_LEN", "262144")),
        global_batch_size=int(os.environ.get("QWEN4_GBS", "4")),
        train_iters=int(os.environ.get("QWEN4_ITERS", "8")),
        use_muon=True,
    )


def qwen4_35b_a3b_256k_bf16_1node() -> PretrainConfigContainer:
    """Full pure-BF16 turbo stack (zero FP8) on 8x Hopper 80GB."""
    return _make_256k_1node_recipe(
        TurboConfig.full_bf16(),
        seq_length=int(os.environ.get("QWEN4_SEQ_LEN", "262144")),
        global_batch_size=int(os.environ.get("QWEN4_GBS", "4")),
        train_iters=int(os.environ.get("QWEN4_ITERS", "8")),
        use_muon=True,
    )


def qwen4_35b_a3b_256k_4prs_1node() -> PretrainConfigContainer:
    """Minimal 4-PRs-only ablation baseline (standard zigzag + TE MoE + Adam CPU offload)."""
    return _make_256k_1node_recipe(
        TurboConfig.bridge_4prs_only(),
        seq_length=int(os.environ.get("QWEN4_SEQ_LEN", "262144")),
        global_batch_size=int(os.environ.get("QWEN4_GBS", "4")),
        train_iters=int(os.environ.get("QWEN4_ITERS", "8")),
        use_muon=False,
    )
