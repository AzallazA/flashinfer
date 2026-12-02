"""CPU unit tests for Wave 16.4 W4A8 MoE kernel hooks, PDL, M128xN128, and PR #183."""

from __future__ import annotations

import os
from unittest import mock

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from b12x.moe._shared.kernels.dynamic.kernel import MoEDynamicKernelBackend
from b12x.moe._shared.kernels.w4a8_phase1 import (
    W4A8MaterializedPhase1Kernel,
    w4a8_p1_n128_enabled,
    w4a8_pdl_enabled,
)
from b12x.moe._shared.kernels.w4a8_phase2 import W4A8MaterializedPhase2Kernel
from b12x.moe.fused_moe import _binding_ops as bops
from b12x.moe.fused_moe import _impl as impl
from b12x.moe.fused_moe import _preparation as prep
from b12x.moe.fused_moe import _tuning as tuning
from b12x.moe.fused_moe.execution import ExecutionCapacity
from b12x.preparation import FrozenMapping


def _make_w4a8_query(routed_rows: int, *, num_experts: int = 384, intermediate_size: int = 768):
    return tuning.MoeDecodeQuery(
        quant_mode="w4a8_mx",
        quant_modes=("w4a8_mx",),
        source_format="fp4_e8m0_k32",
        activation="silu",
        io_dtype="bfloat16",
        num_experts=num_experts,
        route_num_experts=num_experts,
        hidden_size=5120,
        intermediate_size=intermediate_size,
        num_tokens=routed_rows // 6,
        top_k=6,
        routed_rows=routed_rows,
        route_logits_dtype=None,
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=False,
        swiglu_limit=None,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        w13_layout="w13",
        weight_layouts=("qmma_repacked",),
        w4a16_weight_layout=None,
        w4a16_scale_format=None,
        w4a16_block_size_m=None,
        fast_math=True,
        numerical_recipe=None,
        controls=FrozenMapping(),
        prequantized_input=True,
    )


def test_item_2c_w4a8_tile_m128_heuristic_threshold():
    # Threshold lowered from 96*E to 48*E for prequantized w4a8_mx.
    cfg_47 = impl._heuristic_moe_decode_config(_make_w4a8_query(47 * 384), device=None)
    cfg_48 = impl._heuristic_moe_decode_config(_make_w4a8_query(48 * 384), device=None)
    cfg_72 = impl._heuristic_moe_decode_config(_make_w4a8_query(72 * 384), device=None)
    assert cfg_47.dynamic_tile_m == 64
    assert cfg_48.dynamic_tile_m == 128
    assert cfg_72.dynamic_tile_m == 128


def test_item_2a_w4a8_phase1_m128_n128_smem_and_geometry():
    k_n128 = W4A8MaterializedPhase1Kernel(source_tile_m=128, p1_n128=True, use_pdl=True)
    assert k_n128.tile_m == 128
    assert k_n128.tile_n == 128
    assert k_n128.num_warps == 8
    assert k_n128.threads_per_cta == 256
    assert k_n128.stages == 2
    assert k_n128.launch_cta_budget == 1
    assert k_n128.a_row_stride == 64
    assert k_n128.a_payload_bytes == 8192
    assert k_n128.a_scale_bytes == 512
    assert k_n128.b_payload_bytes == 4096
    assert k_n128.sfb_bytes == 512
    assert k_n128.stage_bytes == 17920
    assert k_n128.pipeline_bytes == 35840
    assert k_n128.epilogue_bytes == 32768
    assert k_n128.shared_words * 4 == 36384
    assert k_n128.shared_words * 4 <= 100352
    assert k_n128.use_pdl is True

    # Fallback to M128xN64 when p1_n128=False or n64_tail=True (N % 128 == 64).
    k_n64 = W4A8MaterializedPhase1Kernel(source_tile_m=128, p1_n128=False)
    assert (k_n64.tile_m, k_n64.tile_n, k_n64.num_warps, k_n64.stages, k_n64.launch_cta_budget) == (
        128,
        64,
        4,
        3,
        2,
    )
    k_tail = W4A8MaterializedPhase1Kernel(
        source_tile_m=128, n64_repacked=True, n64_tail=True, p1_n128=True
    )
    assert (k_tail.tile_m, k_tail.tile_n, k_tail.num_warps, k_tail.stages) == (128, 64, 4, 3)


def test_item_2a_2b_env_gating_and_dynamic_wiring():
    with mock.patch.dict(os.environ, {"B12X_MOE_W4A8_P1_N128": "0"}):
        assert w4a8_p1_n128_enabled() is False
    with mock.patch.dict(os.environ, {"B12X_MOE_W4A8_P1_N128": "1"}):
        assert w4a8_p1_n128_enabled() is True
    with mock.patch(
        "b12x.moe._shared.kernels.w4a8_phase1.get_sm_version", return_value=120
    ):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("B12X_MOE_W4A8_P1_N128", None)
            assert w4a8_p1_n128_enabled() is False
    with mock.patch(
        "b12x.moe._shared.kernels.w4a8_phase1.get_sm_version", return_value=121
    ):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("B12X_MOE_W4A8_P1_N128", None)
            assert w4a8_p1_n128_enabled() is False

    with mock.patch("b12x._lib.utils.pdl.get_sm_version", return_value=120):
        with mock.patch.dict(os.environ, {"B12X_MOE_W4A8_PDL": "0"}):
            assert w4a8_pdl_enabled() is False
        with mock.patch.dict(os.environ, {"B12X_MOE_W4A8_PDL": "1"}):
            assert w4a8_pdl_enabled() is True

    # Clean single-stream external-full-route-plan Phase1->Phase2 enables w4a8_pdl.
    dyn = MoEDynamicKernelBackend(
        sf_vec_size=32,
        mma_tiler_mn=(128, 128),
        quant_recipe="w4a8_mx",
        w4a8_repacked=True,
        materialize_intermediate=True,
        share_input_across_experts=True,
        prequantized_input=True,
        external_route_plan=True,
        w4a8_p1_n128=True,
        w4a8_pdl=True,
        skip_zero_scatter=False,
        num_topk=6,
    )
    assert dyn.w4a8_p1_n128 is True
    assert dyn.w4a8_pdl is True
    assert dyn.skip_zero_scatter is False
    assert dyn.materialized_phase1_kernel.tile_n == 128
    assert dyn.materialized_phase1_kernel.use_pdl is True
    assert dyn.materialized_phase2_kernel.use_pdl is True

    # PDL must be disabled under cooperative frontend (non-external-route-plan),
    # split_phase_launch != 0 (split_for_pre_phase2), or skip_zero_scatter=True.
    for extra in (
        {"external_route_plan": False},
        {"external_route_plan": False, "prequantized_input": False},
        {"split_phase_launch": 1},
        {"split_phase_launch": 2},
        {"skip_zero_scatter": True},
    ):
        kwargs = dict(
            sf_vec_size=32,
            mma_tiler_mn=(128, 128),
            quant_recipe="w4a8_mx",
            w4a8_repacked=True,
            materialize_intermediate=True,
            share_input_across_experts=True,
            prequantized_input=True,
            external_route_plan=True,
            w4a8_pdl=True,
            skip_zero_scatter=False,
            split_phase_launch=0,
            num_topk=6,
        )
        kwargs.update(extra)
        gated = MoEDynamicKernelBackend(**kwargs)
        assert gated.w4a8_pdl is False, f"w4a8_pdl should be False for {extra}"
        assert gated.materialized_phase1_kernel.use_pdl is False
        assert gated.materialized_phase2_kernel.use_pdl is False

    p2 = W4A8MaterializedPhase2Kernel(source_tile_m=128, use_pdl=True)
    assert p2.use_pdl is True


def test_wave17_w4a8_pdl_no_cooperative_or_phase2_launch_dependents():
    import inspect
    from b12x.moe._shared.kernels.dynamic import kernel as dyn_mod
    from b12x.moe._shared.kernels import w4a8_phase1 as p1_mod
    from b12x.moe._shared.kernels import w4a8_phase2 as p2_mod

    # Phase 2 is the final MoE kernel: must wait on Phase 1 but never launch_dependents.
    p2_src = inspect.getsource(p2_mod)
    assert "griddepcontrol_wait()" in p2_src
    assert "griddepcontrol_launch_dependents" not in p2_src

    # Cooperative front-end in dynamic/kernel.py must never emit griddepcontrol_launch_dependents.
    dyn_src = inspect.getsource(dyn_mod)
    assert "griddepcontrol_launch_dependents" not in dyn_src

    # Phase 1 retains wait + launch_dependents to hand off to Phase 2.
    p1_src = inspect.getsource(p1_mod)
    assert "griddepcontrol_wait()" in p1_src
    assert "griddepcontrol_launch_dependents()" in p1_src

    # PR #168: _dynamic_route_plan_kernel zeroes both task_head and p2_task_head.
    route_plan_src = inspect.getsource(impl._dynamic_route_plan_kernel.fn)
    assert "tl.store(task_head, 0)" in route_plan_src
    assert "tl.store(p2_task_head, 0)" in route_plan_src


def test_wave17_pr171_a4_prefill_terms_and_core_arena_satisfies():
    from b12x.moe._shared.kernels.w4a16.prefill_a4 import a4_prefill_scratch_bytes

    b1 = a4_prefill_scratch_bytes(
        tokens=512, topk=8, hidden_size=4096, intermediate_size=512, num_experts=128, terms=1
    )
    b2 = a4_prefill_scratch_bytes(
        tokens=512, topk=8, hidden_size=4096, intermediate_size=512, num_experts=128, terms=2
    )
    assert b2 > b1
    assert b2 > 512 * 8 * 512 * 2

    snap = prep._control_snapshot(True, a4_prefill_terms_override=2)
    assert snap["w4a16_a4_prefill_enabled"] is True
    assert snap["w4a16_a4_prefill_terms"] == 2

    spec_small = impl._TensorAllocSpec("intermediate_cache2", (100,), torch.bfloat16)
    spec_large = impl._TensorAllocSpec("intermediate_cache2", (200,), torch.bfloat16)
    arena = impl._TPCoreArena(
        plan=None,  # type: ignore[arg-type]
        shared_arena=torch.empty(200, dtype=torch.uint8),
        tensors={"intermediate_cache2": torch.empty(100, dtype=torch.bfloat16)},
    )
    from types import SimpleNamespace

    plan_small = SimpleNamespace(tensor_specs=(spec_small,))
    plan_large = SimpleNamespace(tensor_specs=(spec_large,))
    assert impl._core_arena_satisfies(arena, plan_small) is True  # type: ignore[arg-type]
    assert impl._core_arena_satisfies(arena, plan_large) is False  # type: ignore[arg-type]
    assert impl._core_arena_satisfies(None, plan_small) is False  # type: ignore[arg-type]


def test_item_1a_skip_zero_scatter_policy_and_event_slot_hooks():
    cap = ExecutionCapacity(max_tokens=4608, top_k=6, input_format="mxfp8", skip_zero_scatter=True)
    assert cap.skip_zero_scatter is True
    with pytest.raises(TypeError, match="skip_zero_scatter"):
        ExecutionCapacity(max_tokens=4608, top_k=6, skip_zero_scatter=1)  # type: ignore[arg-type]

    for skip_z in (False, True):
        for split_p in (0, 1, 2):
            for reserve in (None, 0, 8):
                for raw in (False, True):
                    pol = impl._encode_dynamic_launch_policy(
                        volatile_launch_state=True,
                        external_route_plan_requested=False,
                        policy_max_active_clusters=188,
                        planned_tile_m=128,
                        planned_direct_routing=False,
                        w4a8_n64_repacked=False,
                        prequantized_input=True,
                        reserve_sms=reserve,
                        split_phase_launch=split_p,
                        skip_zero_scatter=skip_z,
                    )
                    if raw:
                        pol -= impl._DYNAMIC_RAW_ROUTES_BIT
                    decoded = impl._decode_dynamic_launch_policy(pol)
                    assert decoded[2] == 128
                    assert decoded[7] == 188
                    assert impl._decode_dynamic_skip_zero_scatter(pol) == skip_z
                    assert impl._decode_dynamic_split_phase_launch(pol) == split_p
                    assert impl._decode_dynamic_reserve_sms(pol) == reserve

    sentinel = object()
    bops.register_pre_phase2_event(7, sentinel)  # type: ignore[arg-type]
    assert bops.pop_pre_phase2_event(7) is sentinel
    assert bops.pop_pre_phase2_event(7) is None
    with pytest.raises(ValueError, match="non-zero"):
        bops.register_pre_phase2_event(0, sentinel)  # type: ignore[arg-type]


def test_item_1d_1a_custom_op_fake_tensor_tracing_with_strided_a():
    with FakeTensorMode():
        gather_buf = torch.empty((4608, 5328), dtype=torch.uint8, device="cuda")
        a_strided = gather_buf[:, :5120].view(torch.float8_e4m3fn)
        a_scales_strided = gather_buf[:, 5120:5280]
        weights = torch.empty((4608, 6), dtype=torch.float32, device="cuda")
        ids = torch.empty((4608, 6), dtype=torch.int32, device="cuda")
        output = torch.empty((4608, 5120), dtype=torch.bfloat16, device="cuda")
        scratch = torch.empty((1024,), dtype=torch.uint8, device="cuda")

        assert a_strided.stride() == (5328, 1)
        assert a_scales_strided.stride() == (5328, 1)

        # Backward-compatible 17-arg call
        bops.prepared_moe_mxfp8_out(
            a_strided, a_scales_strided, weights, ids, output, scratch, [], [],
            1, True, None, None, None, None, None, False, None,
        )
        # Extended 20-arg call with skip_zero_scatter + pre_phase2_stream
        bops.prepared_moe_mxfp8_out(
            a_strided, a_scales_strided, weights, ids, output, scratch, [], [],
            1, True, None, None, None, None, None, False, None,
            True, 999, 0,
        )


def test_program_cache_keys_include_w4a8_pdl_and_p1_n128():
    with mock.patch("b12x.moe.fused_moe._preparation.sm120_consumer_pdl_enabled", return_value=True):
        with mock.patch.dict(
            os.environ,
            {
                "B12X_W4A8_N256_TMA": "1",
                "B12X_MOE_W4A8_PDL": "1",
                "B12X_MOE_W4A8_P1_N128": "1",
            },
        ):
            with mock.patch("b12x._lib.utils.pdl.get_sm_version", return_value=120):
                k1 = prep._fused_moe_pdl_key({}, {}, {}, (1, 1), 0)
                s1 = prep._fused_moe_split_phase_key({}, {}, {}, 0)
        with mock.patch.dict(
            os.environ,
            {
                "B12X_W4A8_N256_TMA": "1",
                "B12X_MOE_W4A8_PDL": "0",
                "B12X_MOE_W4A8_P1_N128": "0",
            },
        ):
            with mock.patch("b12x._lib.utils.pdl.get_sm_version", return_value=120):
                k0 = prep._fused_moe_pdl_key({}, {}, {}, (1, 1), 0)
                s0 = prep._fused_moe_split_phase_key({}, {}, {}, 0)
    assert k1[:4] == (True, True, True, True)
    assert k0[:4] == (True, True, False, False)
    assert s1 == k1 and s0 == k0
