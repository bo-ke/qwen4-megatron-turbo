# qwen4-megatron-turbo

High-throughput **Qwen4-Exp / Hybrid-MoE (GDN + QSA + 256-expert MoE + GatedResidual + Frozen Engram PLE)** 256k training accelerator plugin for unmodified upstream **[NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM)**.

> **Two-Track Open-Source Strategy**
> - **Track 1 (Upstream PRs to `NVIDIA/Megatron-LM`)**: Core model-enablement primitives (`qsa-kernels`, `cp-recompute-ple`, `fused-ops-engram-offload`, `chunked-lm-head`) are submitted cleanly to `megatron/bridge/models/qwen/qwen4_exp/` with zero changes to `megatron/core/`.
> - **Track 2 (This Repo — Day-1 Reproducibility)**: Packages the cross-repo high-throughput stack (`striped_zigzag` CP, `qsa_cache_recompute`, SonicMoE zero-gather experts, deduplicated & FP8 MoE AllToAll, fast GDN Triton kernels, Z-local FP8 GDN A2A, opt-in delayed-amax FP8 dense linear, and async CPU-offloaded Muon) as a zero-invasion, strictly opt-in `pip install` plugin on top of unmodified `NVIDIA/Megatron-LM`.

---

## Architecture & Optimization Stack

All switches live in `TurboConfig` with **strictly opt-in defaults** (no hidden environment variables; LM-Head always remains pure BF16):

| Layer | Module | What it unlocks / accelerates |
|---|---|---|
| **QSA Sparse Attention** | `qwen4_turbo.qwen4.{qsa_indexer,qsa_attention}` | Block-level BF16 Triton GQAK forward + 2-scan/4-pass Radix Top-K indexer + L2-wave inverted-CSR backward |
| **Long-Context CP & Recompute** | `qwen4_turbo.qwen4.qsa_cp` | `CP > 1` QSA/PLE/VLM, zero-intermediate Triton PLE halo conv, `striped_zigzag` 1024-token CP (reduces causal imbalance `2.14x -> 1.04x`), and QSA recompute caching |
| **Fused Ops & Engram Offload** | `qwen4_turbo.qwen4.{fused_ops,compat}` | Zero-atomic Triton GDN gated RMSNorm, fused GatedResidual (full mix + inject + cross-layer lookahead norm), BF16 bijective GDN A2A, selective recompute, and pinned NUMA-local CPU offload for the 40.96 GB frozen Engram PLE table |
| **Chunked BF16 LM-Head** | `qwen4_turbo.qwen4.chunked_lm_head` | Sequence-chunked LM-Head + 1-pass masked CE via `HybridModel.output_processor` (drops 256k logits VRAM from `15.16 GiB` to `~1.9 GiB`) |
| **GDN Linear Attention** | `qwen4_turbo.qwen4.{gdn_fast_kernels,gdn_zlocal_fp8}` | Fused chunk gated-delta-rule forward/backward Triton kernels + Z-local FP8 CP↔HP AllToAll |
| **MoE Experts & Dispatch** | `qwen4_turbo.moe.{sonic_experts,dedup_a2a}` | SonicMoE zero-gather experts (with DDP `finish_param_sync` safety) + EP-rank deduplicated MoE AllToAll + optional FP8 A2A compression |
| **Opt-in Dense FP8** | `qwen4_turbo.qwen4.fp8_dense_linear` | Single-pass delayed-amax FP8 on large TP=1 dense projections (with recompute scale reuse; LM-Head strictly BF16) |
| **Async Muon CPU Offload** | `qwen4_turbo.optimizer.{muon_master_offload,muon_momentum_offload,muon_batched_step}` | Async CPU master-weight & momentum offload + batched Newton-Schulz orthogonalization for DP≤2 single/dual-node 256k training |

---

## Quickstart (on Unmodified `NVIDIA/Megatron-LM`)

### 1. Install

```bash
git clone https://github.com/bo-ke/qwen4-megatron-turbo.git
cd qwen4-megatron-turbo
pip install -e .
# Optional high-throughput backends (for full_bf16 / full_fp8 presets):
# pip install sonicmoe flash-linear-attention
```

### 2. Run Qwen4-35B-A3B 256k on 1 Node (8× Hopper 80GB)

Works directly with upstream `NVIDIA/Megatron-LM`'s native `examples/bridge/recipes/run_recipe.py` (uses built-in Qwen4-35B-A3B config & mock data out of the box, or pass `QWEN4_CONFIG_JSON=/path/to/config.json`):

```bash
export PYTHONPATH="$(pwd):/path/to/Megatron-LM"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8

# Tier 1: Bridge 4-PRs baseline (standard zigzag CP8 + TE MoE + Chunked LM-Head)
torchrun --nproc_per_node=8 /path/to/Megatron-LM/examples/bridge/recipes/run_recipe.py \
  --recipe qwen4_turbo.recipes.qwen4_35b_a3b:qwen4_35b_a3b_256k_4prs_1node

# Tier 2: Full Turbo Pure BF16 (+ striped_zigzag + SonicMoE + dedup A2A + fast GDN + async Muon offload)
torchrun --nproc_per_node=8 /path/to/Megatron-LM/examples/bridge/recipes/run_recipe.py \
  --recipe qwen4_turbo.recipes.qwen4_35b_a3b:qwen4_35b_a3b_256k_bf16_1node

# Tier 3: Full Turbo 3-way FP8 (+ moe_fp8_a2a + gdn_zlocal_fp8_a2a + fp8_dense_linear, BF16 LM-Head)
torchrun --nproc_per_node=8 /path/to/Megatron-LM/examples/bridge/recipes/run_recipe.py \
  --recipe qwen4_turbo.recipes.qwen4_35b_a3b:qwen4_35b_a3b_256k_fp8_1node
```

Or run the entire 3-tier waterfall in one command:

```bash
MEGATRON_DIR=/path/to/Megatron-LM bash scripts/bench_waterfall.sh
```

### 3. Programmatic Usage

```python
from qwen4_turbo import TurboConfig, apply_qwen4_turbo

# Strictly opt-in: choose bridge_4prs_only(), full_bf16(), full_fp8(), or custom TurboConfig(...)
apply_qwen4_turbo(TurboConfig.full_fp8(), model_config=cfg.model)
```

---

## Ablation Waterfall (8× Hopper 80GB, Qwen4-35B-A3B, 256k `TP1×CP8×EP8`)

| Stage | Configuration | Status / Peak VRAM | Steady-State Throughput (`tok/s/GPU`) |
|---|---|---|---|
| **Upstream `main`** | Stock Megatron-LM (`CP=1`, no recompute, GPU Engram, unchunked LM-Head) | OOM even at `seq=8k` (`70.8 + 1.9 GiB`) | N/A (256k impossible) |
| **Upstream + PR 1–3** | QSA Triton GQAK + `CP=8` + full recompute + Fused GDN/GR + CPU Engram | OOM at 256k unchunked LM-Head (`15.16 GiB` logits); fits `128k` (`50.2 GiB`) | `4,095` (`128k`) |
| **Tier 1 (`+ PR 4` Chunked LM-Head)** | `qwen4_35b_a3b_256k_4prs_1node` (`lm_head_chunk_size=4096`) | *Benchmark running on 8× Hopper…* | *Updating shortly* |
| **Tier 2 (`Turbo Full BF16`)** | `qwen4_35b_a3b_256k_bf16_1node` (`striped_zigzag` + SonicMoE + dedup A2A + fast GDN + async Muon offload) | *Benchmark running on 8× Hopper…* | *Updating shortly* |
| **Tier 3 (`Turbo 3-way FP8`)** | `qwen4_35b_a3b_256k_fp8_1node` (`+ moe_fp8_a2a + gdn_zlocal_fp8 + fp8_dense_linear`, BF16 LM-Head) | *Benchmark running on 8× Hopper…* | *Updating shortly* |

---

## License

Apache License 2.0. See [LICENSE](LICENSE).
