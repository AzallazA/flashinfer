# Copyright (c) 2026 by the b12x authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compiler-visible custom ops for prepared SM120/SM121 persistent MoE plans."""

from __future__ import annotations

import torch

from b12x.preparation.types import plan_from_handle, require_prepared

_COMPONENT = "moe.persistent"
_FUSED_MOE_COMPONENT = "moe.decode"


_SHARED_PRE_POST_FIELDS = (
    "num_experts",
    "top_k",
    "hidden",
    "intermediate",
    "oa",
    "max_rows",
    "world_size",
    "inbox_max_rows",
)


def _resolve_p8_state(p8_plan_handle: int, device: torch.device, m_tokens: int):
    plan = plan_from_handle(p8_plan_handle)
    state = require_prepared(plan, _FUSED_MOE_COMPONENT, device)
    if hasattr(state, "for_tokens"):
        state = state.for_tokens(m_tokens)
    attachment = getattr(state, "attachment", None)
    if attachment is None:
        raise RuntimeError(
            "prepared_trellismx_ffn_out requires a prepared TrellisMX P8 fused_moe plan"
        )
    max_tokens = getattr(state, "max_tokens", None)
    if max_tokens is not None and not 0 < m_tokens <= int(max_tokens):
        raise ValueError(
            f"input tokens {m_tokens} outside prepared P8 capacity 1..{int(max_tokens)}"
        )
    attachment.check_runtime()
    return state, attachment.runtime


@torch.library.custom_op(
    "b12x::persistent_w4a8_ffn_out",
    mutates_args=("workspace", "out"),
)
def prepared_w4a8_ffn_out(
    y_norm: torch.Tensor,
    w_router: torch.Tensor,
    correction_bias: torch.Tensor,
    w13_rp: torch.Tensor,
    w13_sfb: torch.Tensor,
    w2_rp: torch.Tensor,
    w2_sfb: torch.Tensor,
    sh_gu_vals: torch.Tensor,
    sh_gu_scale_mma: torch.Tensor,
    sh_dn_vals: torch.Tensor,
    sh_dn_scale_mma: torch.Tensor,
    workspace: torch.Tensor,
    out: torch.Tensor,
    plan_handle: int,
    routed_scaling_factor: float,
    swiglu_limit: float,
    vision_correction_bias: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
    num_valid_tokens: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    allreduce_peer_ptrs: torch.Tensor | None = None,
    allreduce_rank: int = 0,
) -> None:
    """Execute a prepared ``w4a8_ffn`` or ``w4a8_layer(mode='ffn_only')`` plan."""
    plan = plan_from_handle(plan_handle)
    state = require_prepared(plan, _COMPONENT, y_norm.device)
    if state.query.fuse_post_mhc:
        raise ValueError(
            "persistent_w4a8_ffn_out does not support fuse_post_mhc=True plans; "
            "use moe.persistent.bind/run"
        )
    if state.query.kind == "w4a8_ffn":
        state.run_direct(
            workspace=workspace,
            y_norm=y_norm,
            w_router=w_router,
            correction_bias=correction_bias,
            w13_rp=w13_rp,
            w13_sfb=w13_sfb,
            w2_rp=w2_rp,
            w2_sfb=w2_sfb,
            sh_gu_vals=sh_gu_vals,
            sh_gu_scale_mma=sh_gu_scale_mma,
            sh_dn_vals=sh_dn_vals,
            sh_dn_scale_mma=sh_dn_scale_mma,
            out=out,
            routed_scaling_factor=routed_scaling_factor,
            swiglu_limit=swiglu_limit,
            vision_correction_bias=vision_correction_bias,
            image_mask=image_mask,
            num_valid_tokens=num_valid_tokens,
            positions=positions,
            allreduce_peer_ptrs=allreduce_peer_ptrs,
            allreduce_rank=allreduce_rank,
        )
        return
    if state.query.kind == "w4a8_layer" and state.query.mode == "ffn_only":
        state.run_direct(
            workspace=workspace,
            y_norm=y_norm,
            w_router=w_router,
            correction_bias=correction_bias,
            w13_rp=w13_rp,
            w13_sfb=w13_sfb,
            w2_rp=w2_rp,
            w2_sfb=w2_sfb,
            sh_gu_vals=sh_gu_vals,
            sh_gu_scale_mma=sh_gu_scale_mma,
            sh_dn_vals=sh_dn_vals,
            sh_dn_scale_mma=sh_dn_scale_mma,
            combined_out=out,
            routed_scaling_factor=routed_scaling_factor,
            swiglu_limit=swiglu_limit,
            vision_correction_bias=vision_correction_bias,
            image_mask=image_mask,
            num_valid_tokens=num_valid_tokens,
            positions=positions,
            allreduce_peer_ptrs=allreduce_peer_ptrs,
            rank=allreduce_rank,
        )
        return
    raise ValueError(
        "persistent_w4a8_ffn_out requires a prepared w4a8_ffn or "
        f"w4a8_layer(mode='ffn_only') plan, got kind={state.query.kind!r} mode={state.query.mode!r}"
    )


@prepared_w4a8_ffn_out.register_fake
def _fake_prepared_w4a8_ffn_out(
    y_norm: torch.Tensor,
    w_router: torch.Tensor,
    correction_bias: torch.Tensor,
    w13_rp: torch.Tensor,
    w13_sfb: torch.Tensor,
    w2_rp: torch.Tensor,
    w2_sfb: torch.Tensor,
    sh_gu_vals: torch.Tensor,
    sh_gu_scale_mma: torch.Tensor,
    sh_dn_vals: torch.Tensor,
    sh_dn_scale_mma: torch.Tensor,
    workspace: torch.Tensor,
    out: torch.Tensor,
    plan_handle: int,
    routed_scaling_factor: float,
    swiglu_limit: float,
    vision_correction_bias: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
    num_valid_tokens: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    allreduce_peer_ptrs: torch.Tensor | None = None,
    allreduce_rank: int = 0,
) -> None:
    return None


@torch.library.custom_op(
    "b12x::persistent_trellismx_ffn_out",
    mutates_args=(
        "workspace",
        "p8_scratch",
        "topk_ids_out",
        "topk_weights_out",
        "shared_out",
        "out",
    ),
)
def prepared_trellismx_ffn_out(
    y_norm: torch.Tensor,
    w_router: torch.Tensor,
    correction_bias: torch.Tensor,
    sh_gu_vals: torch.Tensor,
    sh_gu_scale_mma: torch.Tensor,
    sh_dn_vals: torch.Tensor,
    sh_dn_scale_mma: torch.Tensor,
    workspace: torch.Tensor,
    p8_scratch: torch.Tensor,
    topk_ids_out: torch.Tensor,
    topk_weights_out: torch.Tensor,
    shared_out: torch.Tensor,
    out: torch.Tensor,
    pre_plan_handle: int,
    p8_plan_handle: int,
    post_plan_handle: int,
    routed_scaling_factor: float,
    swiglu_limit: float,
    vision_correction_bias: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
    num_valid_tokens: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    allreduce_peer_ptrs: torch.Tensor | None = None,
    rank: int = 0,
) -> None:
    """Execute prepared TrellisMX Pre-FFN -> P8 routed FC1/FC2 -> Post-FFN pipeline."""
    pre_state = require_prepared(
        plan_from_handle(pre_plan_handle), _COMPONENT, y_norm.device
    )
    post_state = require_prepared(
        plan_from_handle(post_plan_handle), _COMPONENT, y_norm.device
    )
    if (
        pre_state.query.kind != "trellismx_pre_ffn"
        or pre_state.query.mode != "ffn_only"
    ):
        raise ValueError(
            "pre_plan_handle must reference a prepared trellismx_pre_ffn(mode='ffn_only') plan"
        )
    if (
        post_state.query.kind != "trellismx_post_ffn"
        or post_state.query.mode != "ffn_only"
    ):
        raise ValueError(
            "post_plan_handle must reference a prepared trellismx_post_ffn(mode='ffn_only') plan"
        )
    if post_state.query.fuse_post_mhc:
        raise ValueError(
            "persistent_trellismx_ffn_out does not support fuse_post_mhc=True plans; "
            "use moe.persistent.bind/run"
        )
    mismatches = [
        f"{field}: pre={getattr(pre_state.query, field)!r}, post={getattr(post_state.query, field)!r}"
        for field in _SHARED_PRE_POST_FIELDS
        if getattr(pre_state.query, field) != getattr(post_state.query, field)
    ]
    if mismatches:
        raise ValueError(
            "pre_plan_handle and post_plan_handle have incompatible persistent queries: "
            + ", ".join(mismatches)
        )

    if y_norm.ndim != 2 or int(y_norm.shape[1]) != pre_state.query.hidden:
        raise ValueError(
            f"y_norm must have shape (m_tokens, {pre_state.query.hidden}), "
            f"got {tuple(y_norm.shape)}"
        )
    m_tokens = int(y_norm.shape[0])
    p8_state, p8_rt = _resolve_p8_state(p8_plan_handle, y_norm.device, m_tokens)
    if (
        int(p8_rt.experts) != pre_state.query.num_experts
        or int(p8_rt.topk) != pre_state.query.top_k
        or int(p8_rt.hidden) != pre_state.query.hidden
    ):
        raise ValueError(
            f"p8_plan_handle geometry (experts={int(p8_rt.experts)}, "
            f"topk={int(p8_rt.topk)}, hidden={int(p8_rt.hidden)}) conflicts with "
            f"prepared trellismx persistent plan (num_experts={pre_state.query.num_experts}, "
            f"top_k={pre_state.query.top_k}, hidden={pre_state.query.hidden})"
        )
    expected_routing_shape = (m_tokens, pre_state.query.top_k)
    if (
        topk_ids_out.dtype != torch.int32
        or not topk_ids_out.is_contiguous()
        or tuple(topk_ids_out.shape) != expected_routing_shape
    ):
        raise ValueError(
            f"topk_ids_out must be contiguous int32 of shape {expected_routing_shape}, "
            f"got dtype={topk_ids_out.dtype}, shape={tuple(topk_ids_out.shape)}, "
            f"contiguous={topk_ids_out.is_contiguous()}"
        )
    if (
        topk_weights_out.dtype != torch.float32
        or not topk_weights_out.is_contiguous()
        or tuple(topk_weights_out.shape) != expected_routing_shape
    ):
        raise ValueError(
            f"topk_weights_out must be contiguous float32 of shape {expected_routing_shape}, "
            f"got dtype={topk_weights_out.dtype}, shape={tuple(topk_weights_out.shape)}, "
            f"contiguous={topk_weights_out.is_contiguous()}"
        )
    expected_out_shape = (m_tokens, pre_state.query.hidden)
    if (
        out.dtype != torch.bfloat16
        or not out.is_contiguous()
        or tuple(out.shape) != expected_out_shape
    ):
        raise ValueError(
            f"out must be contiguous bfloat16 of shape {expected_out_shape}, "
            f"got dtype={out.dtype}, shape={tuple(out.shape)}, "
            f"contiguous={out.is_contiguous()}"
        )
    views = p8_rt.scratch_views(m_tokens, p8_scratch, config=p8_state.config)
    if not views["supports_prepacked_input"]:
        raise RuntimeError(
            "prepared P8 arm does not support prepacked persistent input"
        )
    if views["p8_input_mode"] != pre_state.query.p8_input_mode:
        raise ValueError(
            f"P8 input mode {views['p8_input_mode']!r} conflicts with prepared "
            f"trellismx_pre_ffn plan {pre_state.query.p8_input_mode!r}"
        )
    if bool(views["fp16_route_output"]) != bool(post_state.query.fp16_route_output):
        raise ValueError(
            f"P8 fp16_route_output={views['fp16_route_output']!r} conflicts with "
            f"prepared trellismx_post_ffn plan {post_state.query.fp16_route_output!r}"
        )

    pre_state.run_direct(
        workspace=workspace,
        y_norm=y_norm,
        w_router=w_router,
        correction_bias=correction_bias,
        sh_gu_vals=sh_gu_vals,
        sh_gu_scale_mma=sh_gu_scale_mma,
        sh_dn_vals=sh_dn_vals,
        sh_dn_scale_mma=sh_dn_scale_mma,
        gate_up_suh=views["gate_up_suh"],
        p8_packed_a=views["packed_a"],
        p8_scale_flat=views["scale_flat"],
        topk_ids_out=topk_ids_out,
        topk_weights_out=topk_weights_out,
        shared_out=shared_out,
        vision_correction_bias=vision_correction_bias,
        image_mask=image_mask,
        num_valid_tokens=num_valid_tokens,
        positions=positions,
        p8_rp2_stride=int(views["rp2_stride"]),
        routed_scaling_factor=routed_scaling_factor,
        swiglu_limit=swiglu_limit,
        allreduce_peer_ptrs=allreduce_peer_ptrs,
        rank=rank,
    )
    routes, fp16_route = p8_rt.run_routed_fc1_fc2(
        topk_weights_out,
        topk_ids_out,
        scratch=p8_scratch,
        config=p8_state.config,
        reserve_sms=p8_state.reserve_sms,
        prepacked_input=True,
    )
    post_state.run_direct(
        workspace=workspace,
        routes=routes,
        topk_weights=topk_weights_out,
        topk_ids=topk_ids_out,
        combined_out=out,
        down_svh=views["down_svh"] if fp16_route else None,
        shared_out=shared_out if post_state.query.has_shared_out else None,
        num_valid_tokens=num_valid_tokens,
        positions=positions,
        allreduce_peer_ptrs=allreduce_peer_ptrs,
        rank=rank,
    )


@prepared_trellismx_ffn_out.register_fake
def _fake_prepared_trellismx_ffn_out(
    y_norm: torch.Tensor,
    w_router: torch.Tensor,
    correction_bias: torch.Tensor,
    sh_gu_vals: torch.Tensor,
    sh_gu_scale_mma: torch.Tensor,
    sh_dn_vals: torch.Tensor,
    sh_dn_scale_mma: torch.Tensor,
    workspace: torch.Tensor,
    p8_scratch: torch.Tensor,
    topk_ids_out: torch.Tensor,
    topk_weights_out: torch.Tensor,
    shared_out: torch.Tensor,
    out: torch.Tensor,
    pre_plan_handle: int,
    p8_plan_handle: int,
    post_plan_handle: int,
    routed_scaling_factor: float,
    swiglu_limit: float,
    vision_correction_bias: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
    num_valid_tokens: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    allreduce_peer_ptrs: torch.Tensor | None = None,
    rank: int = 0,
) -> None:
    return None


__all__ = [
    "prepared_trellismx_ffn_out",
    "prepared_w4a8_ffn_out",
]
