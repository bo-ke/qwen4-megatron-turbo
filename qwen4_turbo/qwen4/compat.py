"""Runtime compatibility shims, warm-start loader, and frozen Engram CPU offload for Qwen4-Exp."""

from __future__ import annotations

import atexit
from concurrent.futures import ThreadPoolExecutor
import functools
import gc
import logging
import threading

import torch
import torch.distributed as dist

from qwen4_turbo.cuda_utils import numa_pin_scope

logger = logging.getLogger(__name__)

_mhc_patched = False
_pad_patched = False
_validation_patched = False
_sel_free_patched = False
_warmstart_patched = False
_grad_sync_flush_patched = False
_engram_patched = False
_vlm_cp_patched = False


def apply_mhc_state_compat() -> None:
    """Allow GatedResidualHyperConnection.forward to accept and ignore mhc_state=None."""
    global _mhc_patched
    if _mhc_patched:
        return
    from megatron.bridge.models.qwen.qwen4_exp.modeling.gated_residual import (
        GatedResidualHyperConnection,
    )

    orig_forward = GatedResidualHyperConnection.forward

    def forward(
        self,
        hidden_states,
        mhc_recompute_manager=None,
        return_residual=False,
        *,
        mhc_state=None,
        checkpoint_fn=None,
    ):
        if mhc_state is not None:
            raise NotImplementedError(
                "Qwen4-Exp GatedResidualHyperConnection manages its own streams; generic mhc_state must be None."
            )
        return orig_forward(self, hidden_states, mhc_recompute_manager, return_residual, checkpoint_fn=checkpoint_fn)

    GatedResidualHyperConnection.forward = forward
    _mhc_patched = True
    logger.info("[qwen4-compat] GatedResidualHyperConnection.forward accepts mhc_state=None")


def apply_padding_mask_compat() -> None:
    """Forward packed-THD padding_mask to HybridModel/MoE while keeping unpacked fail-loud."""
    global _pad_patched
    if _pad_patched:
        return
    from megatron.bridge.models.qwen.qwen4_exp.modeling.model import Qwen4ExpHybridModel
    from megatron.core import tensor_parallel
    from megatron.core import utils as mcore_utils
    from megatron.core.models.hybrid.hybrid_model import HybridModel

    orig_qwen4_forward = Qwen4ExpHybridModel.forward
    orig_hybrid_forward = HybridModel.forward

    @functools.wraps(orig_qwen4_forward)
    def qwen4_forward(self, *args, padding_mask=None, packed_seq_params=None, **kwargs):
        is_packed_thd = packed_seq_params is not None and getattr(packed_seq_params, "qkv_format", None) == "thd"
        if padding_mask is not None and is_packed_thd:
            self._qwen4_packed_padding_mask = padding_mask
            try:
                return orig_qwen4_forward(self, *args, padding_mask=None, packed_seq_params=packed_seq_params, **kwargs)
            finally:
                self._qwen4_packed_padding_mask = None
        return orig_qwen4_forward(self, *args, padding_mask=padding_mask, packed_seq_params=packed_seq_params, **kwargs)

    @functools.wraps(orig_hybrid_forward)
    def hybrid_forward(self, *args, **kwargs):
        stashed = getattr(self, "_qwen4_packed_padding_mask", None)
        if stashed is not None and kwargs.get("padding_mask") is None and isinstance(self, Qwen4ExpHybridModel):
            self._qwen4_packed_padding_mask = None
            if stashed.dim() != 2:
                raise ValueError(f"Qwen4 packed padding_mask must be 2D [B, S], got shape {tuple(stashed.shape)}")
            decoder_input = (
                kwargs["decoder_input"] if "decoder_input" in kwargs else (args[3] if len(args) > 3 else None)
            )
            ref = decoder_input if decoder_input is not None else getattr(self.decoder, "input_tensor", None)
            if ref is not None:
                tp_size = mcore_utils.get_pg_size(self.pg_collection.tp) if self.config.sequence_parallel else 1
                if stashed.shape[0] != ref.shape[1] or stashed.shape[1] not in (ref.shape[0], ref.shape[0] * tp_size):
                    raise ValueError(
                        f"Qwen4 packed padding_mask shape {tuple(stashed.shape)} mismatches "
                        f"decoder_input shape {tuple(ref.shape[:2])} (sp={self.config.sequence_parallel}, tp={tp_size})"
                    )
                if self.config.sequence_parallel and tp_size > 1 and stashed.shape[1] == ref.shape[0] * tp_size:
                    stashed = (
                        tensor_parallel.scatter_to_sequence_parallel_region(
                            stashed.transpose(0, 1).contiguous(), group=self.pg_collection.tp
                        )
                        .transpose(0, 1)
                        .contiguous()
                    )
            kwargs["padding_mask"] = stashed
        return orig_hybrid_forward(self, *args, **kwargs)

    Qwen4ExpHybridModel.forward = qwen4_forward
    HybridModel.forward = hybrid_forward
    _pad_patched = True
    logger.info("[qwen4-compat] Qwen4ExpHybridModel forwards packed-THD padding_mask to HybridModel/MoE")


def apply_qwen4_validation_unlock() -> None:
    """Relax conservative CP==1 and recompute_granularity guards while keeping PP==1 enforced."""
    global _validation_patched
    if _validation_patched:
        return
    import megatron.bridge.models.qwen.qwen4_exp.modeling.layer_specs as ls
    try:
        import megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_config as mc
    except ImportError:
        import megatron.bridge.models.qwen.qwen4_exp.modeling.model_config as mc

    orig_validate = mc.Qwen4ExpModelConfig._validate_qwen4_exp

    def _validate(self):
        saved_cp = self.context_parallel_size
        saved_recompute = self.recompute_granularity
        self.context_parallel_size = 1
        self.recompute_granularity = None
        try:
            orig_validate(self)
        finally:
            self.context_parallel_size = saved_cp
            self.recompute_granularity = saved_recompute

    mc.Qwen4ExpModelConfig._validate_qwen4_exp = _validate

    if hasattr(ls, "get_qwen4_exp_block_spec"):
        orig_block_spec = ls.get_qwen4_exp_block_spec

        def _block_spec(config, *args, **kwargs):
            saved_cp = getattr(config, "context_parallel_size", 1)
            try:
                config.context_parallel_size = 1
                return orig_block_spec(config, *args, **kwargs)
            finally:
                config.context_parallel_size = saved_cp

        ls.get_qwen4_exp_block_spec = _block_spec

    _validation_patched = True
    logger.info("[qwen4-compat] CP>1 and recompute_granularity validation guards unlocked")


def apply_qsa_selection_free() -> None:
    """Release QSACoreAttention._selection after forward under full recompute."""
    global _sel_free_patched
    if _sel_free_patched:
        return
    from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa import QSACoreAttention

    orig_forward = QSACoreAttention.forward

    def forward(self, *args, **kwargs):
        try:
            return orig_forward(self, *args, **kwargs)
        finally:
            # Safe only under full recompute where the whole layer (including set_selection) re-runs.
            if getattr(self.config, "recompute_granularity", None) == "full":
                self._selection = None

    QSACoreAttention.forward = forward
    _sel_free_patched = True
    logger.info("[qwen4-compat] QSACoreAttention._selection released after forward under full recompute")


def _load_hf_weights_if_enabled(builder, model) -> None:
    cfg = builder._model_config
    if not getattr(cfg, "_qwen4_load_hf_weights", False):
        return
    from megatron.bridge import AutoBridge

    pre = getattr(model, "pre_process", None)
    post = getattr(model, "post_process", None)
    logger.info("[qwen4-compat] loading HF weights (pre=%s post=%s)", pre, post)
    bridge = AutoBridge.from_hf_pretrained(
        cfg._qwen4_hf_model_id,
        trust_remote_code=True,
        text_only=cfg._qwen4_hf_text_only,
    )
    bridge.load_hf_weights([model], allowed_mismatched_params=cfg._qwen4_hf_allowed_mismatch)
    del bridge
    gc.collect()
    torch.cuda.empty_cache()
    logger.info("[qwen4-compat] HF weights loaded (pre=%s post=%s)", pre, post)


def _apply_vlm_freeze_flags(cfg, vl_model) -> None:
    freeze_vision = bool(getattr(cfg, "_qwen4_freeze_vision_model", False))
    freeze_proj = bool(getattr(cfg, "_qwen4_freeze_vision_projection", False))
    freeze_lm = bool(getattr(cfg, "_qwen4_freeze_language_model", False))
    vision = getattr(vl_model, "vision_model", None)
    if vision is not None:
        if freeze_vision:
            vision.requires_grad_(False)
            if not freeze_proj and getattr(vision, "merger", None) is not None:
                vision.merger.requires_grad_(True)
        elif freeze_proj and getattr(vision, "merger", None) is not None:
            vision.merger.requires_grad_(False)
    if freeze_lm and getattr(vl_model, "language_model", None) is not None:
        vl_model.language_model.requires_grad_(False)
    if freeze_vision or freeze_proj or freeze_lm:
        logger.info(
            "[qwen4-compat] VLM freeze applied: vision=%s projection=%s language=%s",
            freeze_vision,
            freeze_proj,
            freeze_lm,
        )


def _rebuild_qwen4_vision_replicated(vl_model) -> None:
    """Rebuild frozen Qwen4 vision_model at TP=1 by all-gathering loaded TP-sharded weights across TP peers."""
    from types import SimpleNamespace

    from megatron.bridge.models.qwen.qwen3.modeling.attention import Qwen3VLSelfAttention
    from megatron.bridge.models.qwen.qwen3.modeling.transformer_config import get_vision_model_config
    from megatron.bridge.models.qwen.qwen3.modeling.utils import PatchMergerSubmodules
    from megatron.bridge.models.qwen.qwen3.modeling.vision_model import Qwen3VLVisionModel
    from megatron.core.extensions.transformer_engine import TEColumnParallelLinear, TENorm, TERowParallelLinear
    from megatron.core.models.vision.vit_layer_specs import get_vit_layer_with_transformer_engine_spec
    from megatron.core.process_groups_config import ProcessGroupCollection

    cfg = vl_model.model_config
    old_vit = vl_model.vision_model
    tp_group = vl_model.pg_collection.tp
    tp_size = dist.get_world_size(tp_group)
    tp1_group = dist.new_group(ranks=[dist.get_rank()])
    vit_pg = ProcessGroupCollection(
        tp=tp1_group,
        pp=vl_model.pg_collection.pp,
        cp=vl_model.pg_collection.cp,
        dp=vl_model.pg_collection.dp,
    )

    vision_config = get_vision_model_config(SimpleNamespace(**cfg.vision_config), cfg.transformer)
    vision_config.tensor_model_parallel_size = 1
    vision_config.sequence_parallel = False
    vision_config.pipeline_model_parallel_size = 1
    vision_config.params_dtype = cfg.params_dtype
    vision_config.bf16 = cfg.bf16
    vision_config.fp16 = cfg.fp16
    vision_config.attention_backend = cfg.attention_backend
    vision_config.gradient_accumulation_fusion = cfg.gradient_accumulation_fusion
    vision_config.perform_initialization = cfg.perform_initialization

    spec = get_vit_layer_with_transformer_engine_spec()
    spec.submodules.self_attention.module = Qwen3VLSelfAttention
    new_vit = Qwen3VLVisionModel(
        transformer_config=vision_config,
        transformer_layer_spec=spec,
        patch_merger_spec=PatchMergerSubmodules(
            patch_norm=TENorm, linear_fc1=TEColumnParallelLinear, linear_fc2=TERowParallelLinear
        ),
        pre_process=True,
        post_process=True,
        pg_collection=vit_pg,
    )
    first_param = next(old_vit.parameters())
    new_vit.to(device=first_param.device, dtype=first_param.dtype)

    old_params = dict(old_vit.named_parameters())
    with torch.no_grad():
        for name, p_new in new_vit.named_parameters():
            p_old = old_params[name]
            if p_old.shape == p_new.shape:
                p_new.copy_(p_old)
            else:
                dim = getattr(p_old, "partition_dim", 0)
                chunks = [torch.empty_like(p_old) for _ in range(tp_size)]
                dist.all_gather(chunks, p_old.contiguous(), group=tp_group)
                p_new.copy_(torch.cat(chunks, dim=dim))
            p_new.tensor_model_parallel = False

    vl_model.vision_model = new_vit
    del old_vit, old_params
    gc.collect()
    torch.cuda.empty_cache()
    logger.info("[qwen4-compat] rebuilt frozen vision_model at TP=1 for TPxCP sharding")


def apply_qwen4_hf_weight_loading() -> None:
    """Wrap Qwen4ExpModelBuilder and Qwen4ExpVLModelBuilder build_model for HF weight loading and VLM freezing."""
    global _warmstart_patched
    if _warmstart_patched:
        return
    import megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_builder as mb

    cls = mb.Qwen4ExpModelBuilder
    orig_build = cls.build_model

    def build_model(self, *args, **kwargs):
        model = orig_build(self, *args, **kwargs)
        # Skip when invoked via super().build_model() from Qwen4ExpVLModelBuilder.
        if type(self) is mb.Qwen4ExpModelBuilder:
            _load_hf_weights_if_enabled(self, model)
        return model

    cls.build_model = build_model

    vl_cls = getattr(mb, "Qwen4ExpVLModelBuilder", None)
    if vl_cls is not None:
        orig_vl_build = vl_cls.build_model

        def vl_build_model(self, *args, **kwargs):
            model = orig_vl_build(self, *args, **kwargs)
            cfg = self._model_config
            _load_hf_weights_if_enabled(self, model)
            if (
                getattr(cfg, "_qwen4_freeze_vision_model", False)
                and getattr(cfg, "_qwen4_freeze_vision_projection", False)
                and getattr(model, "vision_model", None) is not None
                and getattr(model.vision_model.config, "tensor_model_parallel_size", 1) > 1
            ):
                _rebuild_qwen4_vision_replicated(model)
            _apply_vlm_freeze_flags(cfg, model)
            return model

        vl_cls.build_model = vl_build_model

    _warmstart_patched = True
    logger.info("[qwen4-compat] Qwen4ExpModelBuilder/Qwen4ExpVLModelBuilder wrapped for HF weight loading")


def _run_vision_backbone(vision_model, hidden_states: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
    """Run Qwen3VLVisionModel patch_embed + decoder without merger (returns [N_patches, 1, H_vit])."""
    hidden_states = vision_model.patch_embed(hidden_states)
    hidden_states = hidden_states + vision_model.fast_pos_embed_interpolate(grid_thw)
    seq_len, _ = hidden_states.size()
    rotary_pos_emb = vision_model.rot_pos_emb(grid_thw).reshape(seq_len, 1, 1, -1).repeat(1, 1, 1, 2)
    hidden_states = hidden_states[:, None]
    packed_seq_params = vision_model.build_packed_seq_params(grid_thw)
    hidden_states, _ = vision_model.decoder(
        hidden_states=hidden_states,
        attention_mask=None,
        inference_params=None,
        rotary_pos_emb=rotary_pos_emb,
        packed_seq_params=packed_seq_params,
    )
    return hidden_states


def _run_vision_model_sharded(
    vision_model,
    vision_data: torch.Tensor,
    grid_thw: torch.Tensor,
    merge_size: int,
    pg_collection,
    hidden_size: int,
) -> torch.Tensor:
    """Run vision_model, sharding frozen ViT backbone across CP ranks even when merger is trainable."""
    named_params = list(vision_model.named_parameters())
    if not named_params:
        vision_embeddings, _ = vision_model(hidden_states=vision_data, grid_thw=grid_thw)
        return vision_embeddings

    is_all_frozen = not any(p.requires_grad for _, p in named_params)
    has_merger = getattr(vision_model, "merger", None) is not None
    backbone_frozen = is_all_frozen or (
        has_merger and not any(p.requires_grad for n, p in named_params if not n.startswith("merger."))
    )
    if not backbone_frozen:
        vision_embeddings, _ = vision_model(hidden_states=vision_data, grid_thw=grid_thw)
        return vision_embeddings

    with torch.no_grad():
        # Shard across TPxCP when vision_model is TP=1 replicated, otherwise CP only.
        vit_tp_size = getattr(getattr(vision_model, "config", None), "tensor_model_parallel_size", 1)
        tp_cp_group = getattr(pg_collection, "tp_cp", None) if vit_tp_size == 1 else None
        group = tp_cp_group if tp_cp_group is not None else getattr(pg_collection, "cp", None)
        world_size = dist.get_world_size(group) if (group is not None and dist.is_initialized()) else 1
        n_items = grid_thw.shape[0] if grid_thw is not None else 0
        if world_size <= 1 or n_items < 2:
            if is_all_frozen:
                vision_embeddings, _ = vision_model(hidden_states=vision_data, grid_thw=grid_thw)
                return vision_embeddings
            full_backbone_out = _run_vision_backbone(vision_model, vision_data, grid_thw)
        else:
            rank = dist.get_rank(group)
            patch_counts = (grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).tolist()
            merge_sq = merge_size * merge_size
            out_counts = [p // merge_sq for p in patch_counts] if is_all_frozen else patch_counts

            # Deterministic LPT assignment by patch count across all ranks in the group.
            rank_loads = [0] * world_size
            rank_items: list[list[int]] = [[] for _ in range(world_size)]
            for idx in sorted(range(n_items), key=lambda i: patch_counts[i], reverse=True):
                r = min(range(world_size), key=lambda k: rank_loads[k])
                rank_items[r].append(idx)
                rank_loads[r] += patch_counts[idx]

            patch_starts = [0] * n_items
            acc = 0
            for i, p in enumerate(patch_counts):
                patch_starts[i] = acc
                acc += p

            my_items = rank_items[rank]
            if my_items:
                local_data = torch.cat(
                    [vision_data[patch_starts[i] : patch_starts[i] + patch_counts[i]] for i in my_items],
                    dim=0,
                )
                local_grid = grid_thw[torch.tensor(my_items, device=grid_thw.device, dtype=torch.long)]
                if is_all_frozen:
                    local_emb, _ = vision_model(hidden_states=local_data, grid_thw=local_grid)
                else:
                    local_emb = _run_vision_backbone(vision_model, local_data, local_grid).squeeze(1)
                emb_dtype = local_emb.dtype
                emb_dim = local_emb.shape[-1]
            else:
                emb_dtype = named_params[0][1].dtype
                emb_dim = hidden_size if is_all_frozen else int(vision_model.config.hidden_size)
                local_emb = torch.empty((0, emb_dim), device=vision_data.device, dtype=emb_dtype)

            rank_totals = [sum(out_counts[i] for i in items) for items in rank_items]
            max_rank_rows = max(rank_totals)
            padded_local = torch.zeros((max_rank_rows, emb_dim), device=vision_data.device, dtype=emb_dtype)
            if local_emb.shape[0] > 0:
                padded_local[: local_emb.shape[0]].copy_(local_emb)

            gathered = torch.empty((world_size, max_rank_rows, emb_dim), device=vision_data.device, dtype=emb_dtype)
            dist.all_gather_into_tensor(gathered, padded_local, group=group)

            out_starts = [0] * n_items
            acc = 0
            for i, tc in enumerate(out_counts):
                out_starts[i] = acc
                acc += tc

            out = torch.empty((acc, emb_dim), device=vision_data.device, dtype=emb_dtype)
            for r, items in enumerate(rank_items):
                off = 0
                for idx in items:
                    tc = out_counts[idx]
                    out[out_starts[idx] : out_starts[idx] + tc].copy_(gathered[r, off : off + tc])
                    off += tc
            if is_all_frozen:
                return out
            full_backbone_out = out[:, None]

    return vision_model.merger(full_backbone_out)


def apply_qwen4_vlm_cp_compat() -> None:
    """Wrap Qwen4ExpVLModel.forward to support CP>1 slicing after vision merge and RoPE index."""
    global _vlm_cp_patched
    if _vlm_cp_patched:
        return
    from megatron.bridge.models.qwen.qwen4_exp.modeling.vl_model import Qwen4ExpVLModel
    from megatron.bridge.models.qwen.qwen3.modeling.rope import get_rope_index
    from megatron.bridge.models.qwen.qwen3.modeling.utils import reorganize_inputs, split_data_cp_rank
    from megatron.bridge.utils.packed_seq import get_packed_seq_cp_partition_indices
    from megatron.core import tensor_parallel
    from megatron.core import utils as mcore_utils

    orig_forward = Qwen4ExpVLModel.forward

    @functools.wraps(orig_forward)
    def vlm_forward(
        self,
        input_ids,
        position_ids=None,
        attention_mask=None,
        *,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        image_input_mask=None,
        video_input_mask=None,
        loss_mask=None,
        labels=None,
        packed_seq_params=None,
        runtime_gather_output=None,
        inference_context=None,
        padding_mask=None,
    ):
        cp_group = getattr(self.pg_collection, "cp", None)
        cp_size = mcore_utils.get_pg_size(cp_group) if cp_group is not None else 1
        if cp_size <= 1:
            return orig_forward(
                self,
                input_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                image_input_mask=image_input_mask,
                video_input_mask=video_input_mask,
                loss_mask=loss_mask,
                labels=labels,
                packed_seq_params=packed_seq_params,
                runtime_gather_output=runtime_gather_output,
                inference_context=inference_context,
                padding_mask=padding_mask,
            )

        config = self.model_config
        merge_size = config.vision_config["spatial_merge_size"]
        vision_data, grid_thw, vision_mask = reorganize_inputs(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            image_input_mask=image_input_mask,
            video_input_mask=video_input_mask,
            image_token_id=config.image_token_id,
            video_token_id=config.video_token_id,
            square_merge_size=merge_size**2,
        )

        cp_rank = mcore_utils.get_pg_rank(cp_group)
        from qwen4_turbo.qwen4.qsa_cp import _assert_custom_cp_thd, get_custom_cp_partition_indices

        is_packed_thd = packed_seq_params is not None and getattr(packed_seq_params, "qkv_format", None) == "thd"
        if is_packed_thd:
            cp_index = get_custom_cp_partition_indices(input_ids.size(1), cp_size, cp_rank, input_ids.device)
            if cp_index is None:
                cp_index = get_packed_seq_cp_partition_indices(
                    packed_seq_params,
                    total_tokens=input_ids.size(1),
                    cp_size=cp_size,
                    cp_rank=cp_rank,
                    device=input_ids.device,
                    cp_group=cp_group,
                )
        else:
            _assert_custom_cp_thd(False, cp_size, "Qwen4ExpVLModel.forward")
            if packed_seq_params is not None:
                cp_index = get_packed_seq_cp_partition_indices(
                    packed_seq_params,
                    total_tokens=input_ids.size(1),
                    cp_size=cp_size,
                    cp_rank=cp_rank,
                    device=input_ids.device,
                    cp_group=cp_group,
                )
            else:
                cp_index = None

        def slice_cp(tensor, dim):
            if cp_index is not None:
                return tensor.index_select(dim, cp_index).contiguous()
            return split_data_cp_rank(tensor, cp_size, dim, cp_rank).contiguous()

        if position_ids is None or position_ids.ndim != 3:
            # Compute MRoPE indices on CPU in one bulk transfer to avoid per-image GPU syncs.
            dev = input_ids.device
            position_ids, _ = get_rope_index(
                merge_size,
                config.image_token_id,
                config.video_token_id,
                config.vision_start_token_id,
                input_ids.cpu() if dev.type == "cuda" else input_ids,
                image_grid_thw=(
                    image_grid_thw.cpu() if (image_grid_thw is not None and image_grid_thw.is_cuda) else image_grid_thw
                ),
                video_grid_thw=(
                    video_grid_thw.cpu() if (video_grid_thw is not None and video_grid_thw.is_cuda) else video_grid_thw
                ),
                packed_seq_params=packed_seq_params,
            )
            if position_ids.device != dev:
                position_ids = position_ids.to(dev, non_blocking=True)

        # CP-slice input_ids before embedding so VocabParallelEmbedding fwd/bwd runs on S/CP tokens.
        input_ids_local = slice_cp(input_ids, 1)
        embeddings = self.language_model.embedding(input_ids=input_ids_local, position_ids=None)

        if vision_data is not None and vision_data.numel():
            vision_embeddings = _run_vision_model_sharded(
                self.vision_model,
                vision_data,
                grid_thw,
                merge_size,
                self.pg_collection,
                config.hidden_size,
            )
            vis_id_full = torch.cumsum(vision_mask.reshape(-1), dim=0) - 1
            total_vis_tokens = int(vis_id_full[-1].item()) + 1 if vis_id_full.numel() > 0 else 0
            if total_vis_tokens != vision_embeddings.shape[0]:
                raise ValueError("Visual token count does not match the vision encoder output.")
            vision_mask_local = slice_cp(vision_mask, 1)
            vis_id_local = slice_cp(vis_id_full.view_as(vision_mask), 1)
            local_vis_idx = vis_id_local[vision_mask_local]
            embeddings = embeddings.transpose(0, 1).clone()
            embeddings[vision_mask_local] = vision_embeddings[local_vis_idx].to(embeddings.dtype)
            embeddings = embeddings.transpose(0, 1).contiguous()

        position_ids = slice_cp(position_ids, 2)
        if labels is not None:
            labels = slice_cp(labels, 1)
        if loss_mask is not None:
            loss_mask = slice_cp(loss_mask, 1)

        if config.sequence_parallel:
            embeddings = tensor_parallel.scatter_to_sequence_parallel_region(
                embeddings, group=self.pg_collection.tp
            ).contiguous()

        rotary_pos_emb = getattr(self.language_model, "rotary_pos_emb", None)
        if rotary_pos_emb is not None and hasattr(rotary_pos_emb, "is_thd_format"):
            # position_ids is already CP-sliced for both THD and BSHD; prevent double CP slicing in MRoPE.
            rotary_pos_emb.is_thd_format = True

        output = self.language_model(
            input_ids_local,
            position_ids,
            attention_mask,
            decoder_input=embeddings,
            labels=labels,
            packed_seq_params=packed_seq_params,
            runtime_gather_output=runtime_gather_output,
            inference_context=inference_context,
            padding_mask=padding_mask,
        )
        if loss_mask is not None:
            return output, loss_mask
        return output

    Qwen4ExpVLModel.forward = vlm_forward
    _vlm_cp_patched = True
    logger.info("[qwen4-compat] Qwen4ExpVLModel.forward wrapped for CP>1 slicing")


def apply_first_grad_sync_cache_flush() -> None:
    """Flush PyTorch CUDA cache once before the first finish_grad_sync for lazy NCCL init headroom."""
    global _grad_sync_flush_patched
    if _grad_sync_flush_patched:
        return
    from megatron.core.distributed.distributed_data_parallel import DistributedDataParallel

    if getattr(DistributedDataParallel, "_qwen4_first_flush_patched", False):
        _grad_sync_flush_patched = True
        return
    orig_sync = DistributedDataParallel.finish_grad_sync
    done = [False]

    def _wrapped_sync(self, *args, **kwargs):
        if not done[0]:
            done[0] = True
            torch.cuda.empty_cache()
        return orig_sync(self, *args, **kwargs)

    DistributedDataParallel.finish_grad_sync = _wrapped_sync
    DistributedDataParallel._qwen4_first_flush_patched = True
    _grad_sync_flush_patched = True


_ENGRAM_CPU_POOL: ThreadPoolExecutor | None = None
_ENGRAM_CPU_POOL_WORKERS: int = 0
_ENGRAM_CPU_POOL_LOCK = threading.Lock()


def _shutdown_engram_cpu_pool() -> None:
    global _ENGRAM_CPU_POOL, _ENGRAM_CPU_POOL_WORKERS
    pool = _ENGRAM_CPU_POOL
    _ENGRAM_CPU_POOL = None
    _ENGRAM_CPU_POOL_WORKERS = 0
    if pool is not None:
        pool.shutdown(wait=False)


def _get_engram_cpu_pool(num_workers: int) -> ThreadPoolExecutor:
    global _ENGRAM_CPU_POOL, _ENGRAM_CPU_POOL_WORKERS
    if _ENGRAM_CPU_POOL is not None and _ENGRAM_CPU_POOL_WORKERS >= num_workers:
        return _ENGRAM_CPU_POOL
    with _ENGRAM_CPU_POOL_LOCK:
        if _ENGRAM_CPU_POOL is None:
            _ENGRAM_CPU_POOL = ThreadPoolExecutor(max_workers=num_workers, thread_name_prefix="engram_lookup")
            _ENGRAM_CPU_POOL_WORKERS = num_workers
            atexit.register(_shutdown_engram_cpu_pool)
        return _ENGRAM_CPU_POOL


_ENGRAM_OFFLOAD_THREADS = 8


def _to_host(weight_data: torch.Tensor, pin: bool, device=None) -> torch.Tensor:
    host = weight_data.to("cpu")
    if pin and not host.is_pinned():
        try:
            with numa_pin_scope(device):
                pinned = torch.empty(host.shape, dtype=host.dtype, pin_memory=True)
            pinned.copy_(host)
            host = pinned
        except RuntimeError as exc:
            logger.warning("[qwen4-engram-offload] pin_memory failed, using pageable host RAM: %s", exc)
    return host


def _engram_offload_init(self, *args, _orig_init, _pin: bool, **kwargs) -> None:
    _orig_init(self, *args, **kwargs)
    self._engram_compute_device = torch.device("cuda", torch.cuda.current_device())
    self._engram_pin = _pin
    self.weight.data = _to_host(self.weight.data, _pin, device=self._engram_compute_device)


def _parallel_cpu_index_select(weight: torch.Tensor, req_view: torch.Tensor, val_view: torch.Tensor) -> None:
    n_recv = int(req_view.numel())
    if n_recv == 0:
        return
    effective_workers = max(1, _ENGRAM_OFFLOAD_THREADS // max(1, torch.get_num_threads()))
    if effective_workers <= 1 or n_recv < 2048:
        torch.index_select(weight, 0, req_view, out=val_view)
        return
    pool = _get_engram_cpu_pool(effective_workers)
    chunk = (n_recv + effective_workers - 1) // effective_workers
    futs = []
    for start in range(0, n_recv, chunk):
        end = min(start + chunk, n_recv)
        futs.append(pool.submit(torch.index_select, weight, 0, req_view[start:end], out=val_view[start:end]))
    for f in futs:
        f.result()


@torch.no_grad()
def _engram_offload_forward(self, row_ids: torch.Tensor) -> torch.Tensor:
    dev = self._engram_compute_device
    valid_metadata = row_ids.dtype == torch.int64 and row_ids.device == dev and not self.weight.requires_grad
    rows = row_ids.reshape(-1) if valid_metadata else torch.empty(0, dtype=torch.int64, device=dev)
    invalid = ((rows < 0) | (rows >= self.global_num_embeddings)).any() | (not valid_metadata)
    owners = torch.div(rows, self.local_num_embeddings, rounding_mode="floor").clamp(0, self.ep_size - 1)
    counts = torch.bincount(owners, minlength=self.ep_size)
    sent_counts = torch.stack((counts, invalid.to(torch.int64).expand_as(counts)), dim=1)
    received_counts = torch.empty_like(sent_counts)
    if self.ep_size > 1:
        dist.all_to_all_single(received_counts, sent_counts, group=self.ep_group)
    else:
        received_counts.copy_(sent_counts)
    sent, received = torch.stack((sent_counts, received_counts)).tolist()
    if any(row[1] for row in received):
        raise ValueError("Frozen EP lookup requires frozen weight and device-local int64 IDs in the global row range")
    send_splits = [row[0] for row in sent]
    recv_splits = [row[0] for row in received]
    order = torch.argsort(owners)
    requests = rows.index_select(0, order) - owners.index_select(0, order) * self.local_num_embeddings
    n_recv = sum(recv_splits)
    received_requests = requests.new_empty(n_recv)
    if self.ep_size > 1:
        dist.all_to_all_single(
            received_requests,
            requests.contiguous(),
            output_split_sizes=recv_splits,
            input_split_sizes=send_splits,
            group=self.ep_group,
        )
    else:
        received_requests.copy_(requests)

    # Reuse NUMA-local pinned host staging buffers with 1.25x headroom to avoid repeated cudaHostAlloc stalls.
    req_cpu = getattr(self, "_engram_req_cpu", None)
    if req_cpu is None or req_cpu.numel() < n_recv:
        cap = max(int(n_recv * 1.25), 1024)
        with numa_pin_scope(dev):
            req_cpu = torch.empty(cap, dtype=torch.int64, pin_memory=bool(self._engram_pin))
        self._engram_req_cpu = req_cpu
    req_view = req_cpu[:n_recv]
    req_view.copy_(received_requests, non_blocking=False)

    val_cpu = getattr(self, "_engram_val_cpu", None)
    if val_cpu is None or val_cpu.shape[0] < n_recv:
        cap = max(int(n_recv * 1.25), 1024)
        with numa_pin_scope(dev):
            val_cpu = torch.empty(
                (cap, self.embedding_dim), dtype=self.weight.dtype, pin_memory=bool(self._engram_pin)
            )
        self._engram_val_cpu = val_cpu
    val_view = val_cpu[:n_recv]
    _parallel_cpu_index_select(self.weight, req_view, val_view)
    local_values = val_view.to(dev, non_blocking=True)

    returned = torch.empty((rows.numel(), self.embedding_dim), dtype=self.weight.dtype, device=dev)
    if self.ep_size > 1:
        dist.all_to_all_single(
            returned,
            local_values.contiguous(),
            output_split_sizes=send_splits,
            input_split_sizes=recv_splits,
            group=self.ep_group,
        )
    else:
        returned.copy_(local_values)
    output = torch.empty_like(returned)
    output.index_copy_(0, order, returned)
    return output.view(*row_ids.shape, self.embedding_dim)


def apply_engram_offload(pin_memory: bool = True) -> None:
    """Keep FrozenEPNgramEmbedding weights in host memory and gather on CPU."""
    global _engram_patched
    if _engram_patched:
        return
    from megatron.bridge.models.qwen.qwen4_exp.modeling import ep_ngram_embedding as mod

    cls = mod.FrozenEPNgramEmbedding
    orig_init = cls.__init__
    orig_apply = cls._apply

    def _init(self, *args, **kwargs):
        _engram_offload_init(self, *args, _orig_init=orig_init, _pin=pin_memory, **kwargs)

    def _apply(self, fn, recurse=True):
        if getattr(self, "_engram_pin", None) is None:
            return orig_apply(self, fn, recurse=recurse)
        if recurse:
            for module in self.children():
                module._apply(fn)
        probe = fn(torch.empty(0, dtype=self.weight.dtype, device=self.weight.device))
        if probe.device.type == "cuda":
            self._engram_compute_device = probe.device
        target_dtype = probe.dtype
        pin = bool(self._engram_pin)
        if self.weight.is_meta:
            data = torch.empty(self.weight.shape, dtype=target_dtype, device="cpu")
            self.weight.data = _to_host(data, pin, device=getattr(self, "_engram_compute_device", None))
        elif self.weight.dtype != target_dtype or (
            pin and torch.cuda.is_available() and not self.weight.is_pinned()
        ):
            self.weight.data = _to_host(
                self.weight.data.to(device="cpu", dtype=target_dtype),
                pin,
                device=getattr(self, "_engram_compute_device", None),
            )
        for key, buf in self._buffers.items():
            if buf is not None:
                self._buffers[key] = fn(buf)
        return self

    cls.__init__ = _init
    cls._apply = _apply
    cls.forward = _engram_offload_forward
    _engram_patched = True
    logger.info("[qwen4-engram-offload] enabled (pin_memory=%s): frozen n-gram table -> host", pin_memory)


def apply_qwen4_compat() -> None:
    """Install all core Qwen4 runtime compatibility shims (idempotent)."""
    apply_mhc_state_compat()
    apply_padding_mask_compat()
    apply_qwen4_validation_unlock()
    apply_qsa_selection_free()
    apply_first_grad_sync_cache_flush()
    apply_qwen4_hf_weight_loading()
    apply_qwen4_vlm_cp_compat()
