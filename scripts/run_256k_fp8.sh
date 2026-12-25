#!/usr/bin/env bash
# Single-node 8x Hopper 80GB 256k (TP1 x CP8 x EP8) full 3-way FP8 + BF16 LM-Head launcher.
# Reproduces ~8.4k-9.0k tok/s/GPU (packed 16k docs) / ~8.5k tok/s/GPU on unmodified NVIDIA/Megatron-LM.
#
# Usage:
#   MEGATRON_LM_DIR=/path/to/Megatron-LM bash scripts/run_256k_fp8.sh
#   # Optional overrides:
#   #   QWEN4_TURBO_MOCK_DOC_LEN=16384  (default; set 262144 for worst-case single-doc 256k)
#   #   QWEN4_GBS=4 QWEN4_ITERS=10 QWEN4_CONFIG_JSON=/path/to/Qwen4-35B-A3B/config.json
set -euo pipefail

MEGATRON_LM_DIR="${MEGATRON_LM_DIR:?Set MEGATRON_LM_DIR=/path/to/NVIDIA/Megatron-LM}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
NPROC="${NPROC:-8}"
MASTER_PORT="${MASTER_PORT:-29600}"

export PYTHONPATH="${REPO_DIR}:${MEGATRON_LM_DIR}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
export NCCL_MAX_NCHANNELS="${NCCL_MAX_NCHANNELS:-16}"
export NCCL_MAX_P2P_NCHANNELS="${NCCL_MAX_P2P_NCHANNELS:-16}"
export NCCL_IB_ADAPTIVE_ROUTING="${NCCL_IB_ADAPTIVE_ROUTING:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export QWEN4_SEQ_LEN="${QWEN4_SEQ_LEN:-262144}"
export QWEN4_GBS="${QWEN4_GBS:-4}"
export QWEN4_ITERS="${QWEN4_ITERS:-10}"
export QWEN4_TURBO_MOCK_DOC_LEN="${QWEN4_TURBO_MOCK_DOC_LEN:-16384}"

exec "$PYTHON" -m torch.distributed.run \
  --nproc_per_node="$NPROC" \
  --master_port="$MASTER_PORT" \
  "$MEGATRON_LM_DIR/examples/bridge/recipes/run_recipe.py" \
  --recipe qwen4_turbo.recipes.qwen4_35b_a3b:qwen4_35b_a3b_256k_fp8_1node "$@"
