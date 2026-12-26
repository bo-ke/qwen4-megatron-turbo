# qwen4-megatron-turbo

High-throughput **Qwen4-Exp / Hybrid-MoE (GDN + QSA + 256-expert MoE + GatedResidual + Frozen Engram PLE)** 256k training accelerator plugin for unmodified upstream **[NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM)**.

Reproduces **`~8,400–9,080 tok/s/GPU`** at **256k context (`TP1 × CP8 × EP8`, `gbs=4`)** on a single 8× Hopper 80GB node directly on top of unmodified `NVIDIA/Megatron-LM` (verified on commit `612a1f2cb` as well as `main + PR 1–4`).

> **Two-Track Open-Source Strategy**
> - **Track 1 (Upstream PRs to `NVIDIA/Megatron-LM`, tracking issue [#11011](https://github.com/NVIDIA/Megatron-LM/issues/11011))**: Core model-enablement primitives — QSA Triton kernels ([#11012](https://github.com/NVIDIA/Megatron-LM/pull/11012)), CP>1 / Triton PLE halo conv / recompute ([#11013](https://github.com/NVIDIA/Megatron-LM/pull/11013)), fused GDN/GR ops & Engram CPU offload ([#11014](https://github.com/NVIDIA/Megatron-LM/pull/11014)), and sequence-chunked LM-Head ([#11015](https://github.com/NVIDIA/Megatron-LM/pull/11015)) — submitted cleanly to `megatron/bridge/models/qwen/qwen4_exp/` with zero changes to `megatron/core/`.
> - **Track 2 (This Repo — Day-1 Full-Speed Reproducibility)**: Packages the cross-repo high-throughput stack (`striped_zigzag` CP, `qsa_cache_recompute`, vectorized CUDA Radix Top-K, SonicMoE zero-gather experts, deduplicated & FP8 MoE AllToAll, fast GDN Triton kernels, Z-local FP8 GDN A2A, opt-in delayed-amax FP8 dense linear, and async CPU-offloaded Muon) as a zero-invasion, strictly opt-in `pip install` plugin on top of unmodified `NVIDIA/Megatron-LM`.

---

## Verified Benchmarks (8× Hopper 80GB, Qwen4-35B-A3B, `seq=262144`, `TP1 × CP8 × EP8`, `gbs=4`)

Measured on 8× Hopper 80GB (79.18 GiB usable), `1,048,576 tok/step` (`131,072 tok/GPU/step`), steady-state `iter 2+`, zero NaN / zero skipped steps:

| Stage | Megatron-LM Base | Configuration | Peak VRAM (`max_alloc`) | Step Time (ms) | Throughput (`tok/s/GPU`) |
|---|---|---|---|---:|---:|
| **Stock `NVIDIA/Megatron-LM`** | `612a1f2cb` (unmodified) | `CP=1`, no recompute, GPU Engram, unchunked LM-Head | **OOM** (even at `seq=8k`: `70.8 + 1.9 GiB`) | — | N/A (`256k` impossible) |
| **Upstream + PR 1–3 only** | `main + PR 1..3` | QSA Triton GQAK + `CP=8` + full recompute + Fused GDN/GR + CPU Engram (unchunked LM-Head) | `50.2 GiB` (`128k`); **OOM** at `256k` on `15.16 GiB` logits | `31,910` (`128k, gbs=8`) | **`4,095`** (`128k`) |
| **Upstream + PR 1–4 only (zero plugin)** | `main + PR 1..4` | Pure upstream PR 1–4 (`lm_head_chunk_size=4096`, standard zigzag CP8, TE MoE, Adam CPU offload), `doc_len=16384` | `68.41 GiB` | `36,006–36,388` (mean `36,186`) | **`3,622`** (peak `3,640`) |
| **Turbo Pure BF16 (256k packed 16k)** | **`612a1f2cb` (unmodified)** | `full_bf16` (`striped_zigzag` + SonicMoE + dedup A2A + fast GDN + async Muon offload, zero FP8), `doc_len=16384` | `72.58 GiB` | `16,723–17,208` (mean `16,862`) | **`7,773`** (peak `7,838`, **2.15×**) |
| **Turbo 3-way FP8 (256k single-doc)** | `612a1f2cb` (unmodified) | `full_fp8` (`+ moe_fp8_a2a + gdn_zlocal_fp8_a2a + fp8_dense_linear`, BF16 LM-Head), `doc_len=262144` | `71.38 GiB` | `19,093–19,956` | **`6,568–6,865`** |
| **Turbo 3-way FP8 (256k packed 16k)** | **`612a1f2cb` (unmodified)** | `full_fp8` + `scripts/run_256k_fp8.sh` (all fusions + `CUDA_DEVICE_MAX_CONNECTIONS=1` + `NCCL_NVLS_ENABLE=0` + `NCCL_MAX_NCHANNELS=16`), `doc_len=16384` | **`67.30 GiB`** | **`14,432–14,849`** (mean `14,569`) | **`8,997`** (peak **`9,082`**, **2.48×**) |
| **200-step Real Pretrained Checkpoint** | Unified Megatron-LM | Same full 3-way FP8 stack on real variable-length packed data (`from_scratch=false`, 83.5M exact loss tokens, `r=0.999992` vs BF16 ref; slightly below synthetic fixed `16k` due to longer real packed docs) | `68.71 GiB` | `15,719` mean (`15,593` median) | **`8,345` mean (`8,406` median, peak `8,624`)** |

> **Why `scripts/run_256k_fp8.sh` matters (and workload note)**: The launcher enables `CUDA_DEVICE_MAX_CONNECTIONS=1`, `NCCL_NVLS_ENABLE=0`, `NCCL_MAX_NCHANNELS=16`, `NCCL_MAX_P2P_NCHANNELS=16` together with `gdn_pre_gated_delta_rule_fusion=True`, `apply_rope_fusion=True`, and `moe_router_fusion=True`, and defaults to `QWEN4_TURBO_MOCK_DOC_LEN=16384` (matching all three tiers of `scripts/bench_waterfall.sh`, giving the apples-to-apples **`3,622 → 7,773 (2.15×) → 8,997 (2.48×)`** waterfall at `doc_len=16384`). Note that the table's `19.09–19.96 s / 71.38 GiB` vs. `14.43–14.85 s / 67.30 GiB` delta combines **both** the document-length change (`doc_len=262144` single-doc vs. `doc_len=16384` packed) and the launcher's NCCL/CUDA env + fusion flags; set `QWEN4_TURBO_MOCK_DOC_LEN=262144` to benchmark the worst-case single-document workload.

---

## Architecture & Optimization Stack

All switches live in `TurboConfig` with **strictly opt-in defaults** (LM-Head always remains pure BF16):

| Layer | Module | What it unlocks / accelerates |
|---|---|---|
| **QSA Sparse Attention** | `qwen4_turbo.qwen4.{qsa_indexer,qsa_attention}` + `csrc/qsa_radix_topk.cu` | Block-level BF16 Triton GQAK forward + 4-bank Bitonic CUDA Radix Top-K indexer (with Triton fallback) + L2-wave inverted-CSR backward |
| **Long-Context CP & Recompute** | `qwen4_turbo.qwen4.qsa_cp` | `CP > 1` QSA/PLE/VLM, zero-intermediate Triton PLE halo conv, `striped_zigzag` 1024-token CP (reduces causal imbalance `2.14x -> 1.04x`), KV AllGather + RoPE overlap, and QSA recompute caching |
| **Fused Ops & Engram Offload** | `qwen4_turbo.qwen4.{fused_ops,compat}` | Zero-atomic Triton GDN gated RMSNorm, fused GatedResidual (full mix + inject + cross-layer lookahead norm + deferred MoE shared add), BF16 bijective GDN A2A, selective recompute, and NUMA-local pinned CPU offload for the 40.96 GB frozen Engram PLE table |
| **Chunked BF16 LM-Head** | `qwen4_turbo.qwen4.chunked_lm_head` | Sequence-chunked pure-BF16 LM-Head + 1-pass fused masked CE via `HybridModel.output_processor` (drops 256k logits VRAM from `15.16 GiB` to `~1.9 GiB`) |
| **GDN Linear Attention** | `qwen4_turbo.qwen4.{gdn_fast_kernels,gdn_zlocal_fp8}` | 2-level parallel segmented Hopper GDN kernels + Z-local `1×128` FP8 CP↔HP AllToAll fused with Conv1D+SiLU+L2Norm |
| **MoE Experts & Dispatch** | `qwen4_turbo.moe.{sonic_experts,dedup_a2a}` | SonicMoE zero-gather experts (with DDP `finish_param_sync` & fused `main_grad`) + EP-rank deduplicated FP8 MoE AllToAll + recompute FC2/SwiGLU/Combine bypass |
| **Opt-in Dense FP8** | `qwen4_turbo.qwen4.fp8_dense_linear` | Single-pass delayed-amax FP8 E4M3 `_scaled_mm` on large TP=1 dense projections (with recompute scale reuse; LM-Head strictly BF16) |
| **Async Muon CPU Offload** | `qwen4_turbo.optimizer.{muon_master_offload,muon_momentum_offload,muon_batched_step}` | Window-aligned deferred master D2H + ring-buffered H2D prefetch + 3D slab async momentum offload + batched Newton-Schulz orthogonalization |

---

## Quickstart (on Unmodified `NVIDIA/Megatron-LM`)

### 1. Install

```bash
git clone https://github.com/NVIDIA/Megatron-LM.git
# Tested on NVIDIA/Megatron-LM commit 612a1f2cb (and main + PR 1..4)

git clone https://github.com/bo-ke/qwen4-megatron-turbo.git
cd qwen4-megatron-turbo
pip install -e .
# Recommended high-throughput backends (for full_bf16 / full_fp8 presets):
# pip install sonicmoe flash-linear-attention
```

### 2. One-Command 256k Full-Speed Run (~8.5k–9.0k tok/s/GPU on 8× Hopper 80GB)

```bash
MEGATRON_LM_DIR=/path/to/Megatron-LM bash scripts/run_256k_fp8.sh
```

Or run all three tiers (`4prs` → `bf16` → `fp8`) back-to-back:

```bash
MEGATRON_LM_DIR=/path/to/Megatron-LM bash scripts/bench_waterfall.sh
```

Optional environment overrides for the launchers:
- `QWEN4_CONFIG_JSON=/path/to/Qwen4-35B-A3B/config.json` (defaults to built-in Qwen4-35B-A3B text architecture constants for instant mock benchmarking)
- `QWEN4_TURBO_MOCK_DOC_LEN=16384` (default packed document length; set `262144` for worst-case single-doc 256k)
- `QWEN4_SEQ_LEN=262144`, `QWEN4_GBS=4`, `QWEN4_ITERS=10`
- `QWEN4_TURBO_VERBOSE=1` (prints `ACTIVE` confirmation lines for every kernel/dispatcher hook)

### 3. Programmatic Usage in Your Own Megatron-LM Recipe

```python
from qwen4_turbo import TurboConfig, apply_qwen4_turbo

# Strictly opt-in: choose bridge_4prs_only(), full_bf16(), full_fp8(), or custom TurboConfig(...)
apply_qwen4_turbo(TurboConfig.full_fp8(), model_config=cfg.model)
```

Works identically whether your Megatron-LM checkout is unmodified upstream `main` (`612a1f2cb`) or already includes PR 1–4.

---

## License

Apache License 2.0. See [LICENSE](LICENSE).
