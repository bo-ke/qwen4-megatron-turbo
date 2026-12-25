# Copyright (c) 2026. Licensed under the Apache License, Version 2.0.

"""Upstream Megatron-LM forward_step supporting striped_zigzag packed-THD CP & 1-pass chunked CE."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import partial
import os

import torch

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.pipeline_parallel.utils import (
    is_pp_first_stage,
    is_pp_last_stage,
    is_vp_first_stage,
    is_vp_last_stage,
)
from megatron.core.utils import (
    StragglerDetector,
    get_attr_wrapped_model,
    get_batch_on_this_tp_rank,
)
from megatron.training import get_timers
from megatron.training.datasets.utils import get_dataset_input_length
from megatron.training.forward_steps import llm_step
from megatron.training.global_vars import get_run_config

from qwen4_turbo.qwen4.chunked_lm_head import fused_masked_ce_context
from qwen4_turbo.qwen4.qsa_cp import (
    _uses_custom_cp_runtime,
    partition_packed_batch_for_custom_cp,
)

stimer = StragglerDetector()
_MOCK_CU_CACHE: dict[tuple[int, int, torch.device], tuple[torch.Tensor, int]] = {}


def _build_synthetic_packed_cu(seq_len: int, device: torch.device) -> tuple[torch.Tensor, int]:
    """Build realistic packed-THD ``cu_seqlens`` when running mock unpacked GPT data.

    Defaults to 16k packed documents (matching real 256k SFT/midtrain packing). Set
    ``QWEN4_TURBO_MOCK_DOC_LEN=262144`` to benchmark a single 256k document.
    """
    doc_len = int(os.environ.get("QWEN4_TURBO_MOCK_DOC_LEN", "16384"))
    doc_len = max(1024, min(seq_len, doc_len))
    key = (seq_len, doc_len, device)
    cached = _MOCK_CU_CACHE.get(key)
    if cached is not None:
        return cached
    bounds = list(range(0, seq_len, doc_len))
    if bounds[-1] != seq_len:
        bounds.append(seq_len)
    cu = torch.tensor(bounds, dtype=torch.int32, device=device)
    max_len = max(b - a for a, b in zip(bounds, bounds[1:]))
    _MOCK_CU_CACHE[key] = (cu, max_len)
    return cu, max_len


def _get_custom_cp_batch(data_iterator: Iterator | None, pg_collection, vp_stage: int | None):
    cfg = get_run_config()
    config = cfg.model.transformer
    vp_size = config.virtual_pipeline_model_parallel_size
    is_first = is_pp_first_stage(pg_collection.pp) and is_vp_first_stage(vp_stage, vp_size)
    is_last = is_pp_last_stage(pg_collection.pp) and is_vp_last_stage(vp_stage, vp_size)
    has_cu_seqlens = cfg.data.has_cu_seqlens()
    cp_size = pg_collection.cp.size()
    tp_rank = pg_collection.tp.rank()

    batch = {}
    if tp_rank == 0:
        sample = next(data_iterator)
        batch = {
            key: sample[key].cuda(non_blocking=True) if sample.get(key) is not None else None
            for key in llm_step._BATCH_KEYS
        }
    seq_length = get_dataset_input_length(cfg.data.dataset)
    batch = get_batch_on_this_tp_rank(
        batch,
        broadcast_src_rank=torch.distributed.get_global_rank(pg_collection.tp, 0),
        broadcast_group=pg_collection.tp,
        has_cu_seqlens=has_cu_seqlens,
        dynamic_cp=False,
        create_attention_mask_in_dataloader=cfg.data.creates_attention_mask(),
        cp_size=cp_size,
        tp_rank=tp_rank,
        micro_batch_size=cfg.train.micro_batch_size,
        seq_length=seq_length,
        mtp_on_this_rank=False,
        pipeline_model_parallel_size=pg_collection.pp.size(),
        is_pipeline_first_stage=is_first,
        is_pipeline_last_stage=is_last,
    )

    tokens = batch["tokens"]
    if tokens.shape[0] != 1:
        raise ValueError(
            f"striped_zigzag/contiguous packed THD requires micro_batch_size=1, got {tokens.shape[0]}."
        )
    device = tokens.device
    if batch.get("cu_seqlens") is not None:
        cu = batch["cu_seqlens"].reshape(-1).to(device=device, dtype=torch.int32)
        cu_padded = (
            batch["cu_seqlens_padded"].reshape(-1).to(device=device, dtype=torch.int32)
            if batch.get("cu_seqlens_padded") is not None
            else cu
        )
        max_seqlen = int(batch["max_seqlen"].item()) if batch.get("max_seqlen") is not None else int(
            (cu_padded[1:] - cu_padded[:-1]).max().item()
        )
    else:
        cu, max_seqlen = _build_synthetic_packed_cu(tokens.shape[1], device)
        cu_padded = cu

    packed_seq_params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        cu_seqlens_q_padded=cu_padded,
        cu_seqlens_kv_padded=cu_padded,
        max_seqlen_q=max_seqlen,
        max_seqlen_kv=max_seqlen,
    )
    batch = partition_packed_batch_for_custom_cp(batch, pg_collection.cp)
    return batch, packed_seq_params


def forward_step(
    data_iterator: Iterator | None, model: torch.nn.Module, return_schedule_plan: bool = False
) -> tuple[torch.Tensor, Callable]:
    """Forward step wired for ``examples/bridge/recipes/run_recipe.py``.

    - Under ``striped_zigzag`` / ``contiguous`` CP: slices packed-THD batches using custom CP
      indices and invokes the model inside ``fused_masked_ce_context(loss_mask)``.
    - Under standard ``zigzag`` CP (or CP=1): delegates directly to upstream ``llm_step`` while
      still enabling 1-pass chunked LM-head CE via ``fused_masked_ce_context``.
    """
    pg_collection = get_attr_wrapped_model(model, "pg_collection", allow_none=False)
    if pg_collection.cp.size() <= 1 or not _uses_custom_cp_runtime():
        # Standard upstream path + 1-pass chunked LM-head context.
        cfg = get_run_config()
        timers = get_timers()
        vp_stage = get_attr_wrapped_model(model, "vp_stage")
        timers("batch-generator", log_level=2).start()
        with stimer(bdata=True):
            cp_batch = llm_step.get_batch(
                data_iterator,
                pg_collection=pg_collection,
                vp_stage=vp_stage,
                required_cp_layouts=get_attr_wrapped_model(model, "cp_required_layouts"),
            )
            batch = cp_batch.get_batch()
        timers("batch-generator").stop()
        loss_mask = batch.get("loss_mask")
        forward_args = {
            "input_ids": batch.get("tokens"),
            "position_ids": batch.get("position_ids"),
            "attention_mask": batch.get("attention_mask"),
            "labels": batch.get("labels"),
            "loss_mask": loss_mask,
            "packed_seq_params": cp_batch.get_packed_seq_params(),
            "padding_mask": batch.get("padding_mask"),
            "cp_batch": cp_batch,
        }
        with stimer, fused_masked_ce_context(loss_mask):
            output = model(**forward_args)
        return output, partial(llm_step.masked_next_token_loss, loss_mask)

    timers = get_timers()
    vp_stage = get_attr_wrapped_model(model, "vp_stage")
    timers("batch-generator", log_level=2).start()
    with stimer(bdata=True):
        batch, packed_seq_params = _get_custom_cp_batch(data_iterator, pg_collection, vp_stage)
    timers("batch-generator").stop()

    loss_mask = batch.get("loss_mask")
    forward_args = {
        "input_ids": batch.get("tokens"),
        "position_ids": batch.get("position_ids"),
        "attention_mask": None,
        "labels": batch.get("labels"),
        "loss_mask": loss_mask,
        "packed_seq_params": packed_seq_params,
        "padding_mask": batch.get("padding_mask"),
    }
    with stimer, fused_masked_ce_context(loss_mask):
        output = model(**forward_args)
    return output, partial(llm_step.masked_next_token_loss, loss_mask)
