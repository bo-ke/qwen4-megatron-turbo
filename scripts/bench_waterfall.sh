#!/usr/bin/env bash
# Reproduce the Qwen4-35B-A3B 256k 8-GPU ablation waterfall on unmodified NVIDIA/Megatron-LM.
#
# Usage:
#   MEGATRON_DIR=/path/to/Megatron-LM bash scripts/bench_waterfall.sh
set -euo pipefail

MEGATRON_DIR="${MEGATRON_DIR:?Set MEGATRON_DIR to your NVIDIA/Megatron-LM checkout}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
NPROC="${NPROC:-8}"
SEQ_LEN="${QWEN4_SEQ_LEN:-262144}"
GBS="${QWEN4_GBS:-4}"
ITERS="${QWEN4_ITERS:-8}"

export PYTHONPATH="${REPO_DIR}:${MEGATRON_DIR}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export NCCL_IB_ADAPTIVE_ROUTING="${NCCL_IB_ADAPTIVE_ROUTING:-0}"

for tier in 4prs bf16 fp8; do
  PORT=$((29700 + RANDOM % 1000))
  echo "================================================================"
  echo "=== Running tier: qwen4_35b_a3b_256k_${tier}_1node (seq=${SEQ_LEN}, gbs=${GBS}) ==="
  echo "================================================================"
  QWEN4_SEQ_LEN="$SEQ_LEN" QWEN4_GBS="$GBS" QWEN4_ITERS="$ITERS" \
    "$PYTHON" -m torch.distributed.run \
      --nproc_per_node="$NPROC" --master_port="$PORT" \
      "${MEGATRON_DIR}/examples/bridge/recipes/run_recipe.py" \
      --recipe "qwen4_turbo.recipes.qwen4_35b_a3b:qwen4_35b_a3b_256k_${tier}_1node"
done
