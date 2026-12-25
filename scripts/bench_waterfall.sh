#!/usr/bin/env bash
# Reproduce the Qwen4-35B-A3B 256k (8x Hopper 80GB, TP1xCP8xEP8, gbs=4) throughput waterfall
# directly on top of unmodified upstream NVIDIA/Megatron-LM.
#
# Usage:
#   MEGATRON_LM_DIR=/path/to/Megatron-LM bash scripts/bench_waterfall.sh
set -euo pipefail

MEGATRON_LM_DIR="${MEGATRON_LM_DIR:?Set MEGATRON_LM_DIR=/path/to/NVIDIA/Megatron-LM}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
NPROC="${NPROC:-8}"
BASE_PORT="${BASE_PORT:-29600}"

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
export QWEN4_ITERS="${QWEN4_ITERS:-6}"
export QWEN4_TURBO_MOCK_DOC_LEN="${QWEN4_TURBO_MOCK_DOC_LEN:-16384}"

run_tier() {
  local tier="$1"
  local port="$2"
  echo ""
  echo "======================================================================"
  echo "  TIER: qwen4_35b_a3b_256k_${tier}_1node (seq=${QWEN4_SEQ_LEN}, gbs=${QWEN4_GBS}, doc_len=${QWEN4_TURBO_MOCK_DOC_LEN})"
  echo "======================================================================"
  "$PYTHON" -m torch.distributed.run \
    --nproc_per_node="$NPROC" \
    --master_port="$port" \
    "$MEGATRON_LM_DIR/examples/bridge/recipes/run_recipe.py" \
    --recipe "qwen4_turbo.recipes.qwen4_35b_a3b:qwen4_35b_a3b_256k_${tier}_1node"
}

run_tier 4prs $((BASE_PORT + 0))
run_tier bf16 $((BASE_PORT + 1))
run_tier fp8  $((BASE_PORT + 2))
