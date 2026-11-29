"""CPU structural and contract tests for sequential CSF SFB buffer sharing (V5a)."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.quant.nvfp4_csf import Nvfp4CsfDecoder, _Pair
from b12x.moe._shared.kernels.silu import MoEDynamicKernelSilu
from b12x.moe._shared.kernels.situ import MoEDynamicKernelSitu
from b12x.moe.fused_moe import _binding_ops as ops, _impl
from b12x.moe.fused_moe._tuning import MoeDecodeConfig


@dataclass(frozen=True)
class _W4A8Payload:
    w13_rp: torch.Tensor
    w13_sfb: torch.Tensor
    w2_rp: torch.Tensor
    w2_sfb: torch.Tensor
    n64_repack: bool = False


@dataclass(frozen=True)
class _Representation:
    value: _W4A8Payload


def _make_dynamic_w4a8_binding(
    *,
    e: int = 8,
    k: int = 512,
    n: int = 256,
    m: int = 128,
    topk: int = 8,
    tile_m: int = 128,
    n64_repack: bool = False,
    csf_inline_scales: bool = False,
    scales_expanded: bool = False,
    implementation: str = "dynamic",
    with_csf: bool = True,
):
    w1_sfb = torch.empty((e, 2 * n, k // 32), dtype=torch.uint8)
    w2_sfb = torch.empty((e, k, n // 32), dtype=torch.uint8)
    active = torch.empty((e,), dtype=torch.int32)
    payload = _W4A8Payload(
        w13_rp=torch.empty(16, dtype=torch.int32),
        w13_sfb=w1_sfb,
        w2_rp=torch.empty(16, dtype=torch.int32),
        w2_sfb=w2_sfb,
        n64_repack=n64_repack,
    )
    decoder = Nvfp4CsfDecoder(None, None, (), (), active) if with_csf else None
    experts = SimpleNamespace(
        w1_fp4=torch.empty((e, 2 * n, k // 2), dtype=torch.uint8),
        w2_fp4=torch.empty((e, k, n // 2), dtype=torch.uint8),
        w1_blockscale=w1_sfb,
        w2_blockscale=w2_sfb,
        w1_alphas=torch.ones((e,), dtype=torch.float32),
        w2_alphas=torch.ones((e,), dtype=torch.float32),
        a1_gscale=torch.ones((e,), dtype=torch.float32),
        a2_gscale=torch.ones((e,), dtype=torch.float32),
        nvfp4_csf=decoder,
        representation=_Representation(payload),
        activation="silu",
        source_format="fp4_e8m0_k32",
        w13_layout="w13",
        hidden_size=k,
        intermediate_size=n,
        num_experts=e,
        input_scales_static_compatible=True,
        plan=SimpleNamespace(io_dtype="bfloat16", activation="silu"),
    )
    decode_config = MoeDecodeConfig(
        backend=implementation,
        route_planner="internal",
        max_active_clusters=None,
        csf_inline_scales=csf_inline_scales,
        dynamic_route_mode="grouped",
    )
    execution = SimpleNamespace(
        tile_m=tile_m,
        tile_n=128,
        weight_layout=_impl.PreparedWeightLayout.QMMA_REPACKED,
    )
    plan = SimpleNamespace(
        implementation=implementation,
        routed_rows=m * topk,
        max_rows=m * topk,
        max_tokens_per_launch=m,
        num_topk=topk,
        decode_config=decode_config,
        execution=execution,
        reserve_sms=None,
        deterministic_output=False,
        dynamic_physical_tiles=16,
        dynamic_task_capacity=16,
        k=k,
        n=n,
        weight_E=e,
        state_E=e,
        route_E=e,
        activation="silu",
        quant_mode="w4a8_mx",
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
    )
    return _impl.TPMoEFP4Binding(
        a=torch.empty((m, k), dtype=torch.bfloat16),
        experts=experts,
        topk_weights=torch.ones((m, topk), dtype=torch.float32),
        topk_ids=torch.zeros((m, topk), dtype=torch.int32),
        implementation=implementation,
        state_E=e,
        weight_E=e,
        max_rows=m * topk,
        k=k,
        n=n,
        num_topk=topk,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        execution_plan=plan,
        quant_mode="w4a8_mx",
        scales_expanded=scales_expanded,
    )


def test_env_toggle_and_launch_policy_encoding(monkeypatch):
    monkeypatch.delenv("B12X_MOE_SHARE_CSF_SFB", raising=False)
    assert _impl.moe_share_csf_sfb_enabled() is True
    monkeypatch.setenv("B12X_MOE_SHARE_CSF_SFB", "0")
    assert _impl.moe_share_csf_sfb_enabled() is False
    monkeypatch.setenv("B12X_MOE_SHARE_CSF_SFB", "1")
    assert _impl.moe_share_csf_sfb_enabled() is True

    for split_phase in (0, 1, 2):
        for reserve in (None, 0, 8, 128):
            policy = _impl._encode_dynamic_launch_policy(
                volatile_launch_state=True,
                external_route_plan_requested=False,
                policy_max_active_clusters=188,
                planned_tile_m=128,
                planned_direct_routing=False,
                w4a8_n64_repacked=False,
                reserve_sms=reserve,
                split_phase_launch=split_phase,
            )
            assert _impl._decode_dynamic_split_phase_launch(policy) == split_phase
            assert _impl._decode_dynamic_reserve_sms(policy) == reserve
            assert _impl._decode_dynamic_launch_policy(policy)[-1] == 188


def test_csf_pair_plane_select_tasks_and_validation():
    first_geom = (1536, 160, 1, 9, 1536, 160, 8, 8, 1, 2, 1)
    second_geom = (5120, 24, 1, 9, 5120, 24, 8, 8, 1, 2, 1)
    both = _Pair(first_geom, second_geom, plane_select=0)
    p1 = _Pair(first_geom, second_geom, plane_select=1)
    p2 = _Pair(first_geom, second_geom, plane_select=2)
    assert both.tasks_per_slot == both.first.tasks + both.second.tasks
    assert p1.tasks_per_slot == p1.first.tasks
    assert p2.tasks_per_slot == p2.second.tasks
    with pytest.raises(ValueError, match="plane_select"):
        _Pair(first_geom, second_geom, plane_select=3)


def test_dynamic_kernel_split_phase_launch_validation():
    for cls in (MoEDynamicKernelSilu, MoEDynamicKernelSitu):
        for phase in (0, 1, 2):
            k = cls(
                16,
                (128, 128),
                quant_recipe="w4a8_mx",
                w4a8_repacked=True,
                materialize_intermediate=True,
                share_input_across_experts=True,
                split_phase_launch=phase,
            )
            assert k.split_phase_launch == phase
            assert k.external_materialized_fc1 and k.external_materialized_fc2

    # Non-split-materialized (tile_m=32) must reject split_phase_launch != 0.
    with pytest.raises(ValueError, match="split-materialized"):
        MoEDynamicKernelSilu(
            16,
            (32, 128),
            quant_recipe="w4a8_mx",
            w4a8_repacked=True,
            materialize_intermediate=False,
            split_phase_launch=1,
        )


def test_scale_buffers_and_binding_aliases_save_w2_sfb(monkeypatch):
    monkeypatch.setenv("B12X_MOE_SHARE_CSF_SFB", "1")
    binding = _make_dynamic_w4a8_binding(e=16, k=512, n=256, m=128, tile_m=128)
    w1_nbytes = binding.experts.w1_blockscale.nbytes
    w2_nbytes = binding.experts.w2_blockscale.nbytes
    assert w1_nbytes == 2 * w2_nbytes

    reads, writes = ops.scale_buffers(binding)
    assert reads == []
    assert len(writes) == 2
    assert writes[0].nbytes == w1_nbytes
    assert writes[1].shape == (16,)

    # Rebind with 2 buffers (shared w1/w2 plane + active); verify aliasing.
    shared_plane = torch.empty_like(writes[0])
    active_buf = torch.empty_like(writes[1])
    rebound = ops._bind_scale_buffers(binding, [shared_plane, active_buf])
    assert rebound.share_csf_sfb is True
    assert rebound.experts.w1_blockscale.data_ptr() == shared_plane.data_ptr()
    assert rebound.experts.w2_blockscale.data_ptr() == shared_plane.data_ptr()
    assert rebound.experts.representation.value.w13_sfb.data_ptr() == shared_plane.data_ptr()
    assert rebound.experts.representation.value.w2_sfb.data_ptr() == shared_plane.data_ptr()
    assert rebound.experts.w2_blockscale.shape == binding.experts.w2_blockscale.shape
    assert rebound.experts.w2_blockscale.nbytes == w2_nbytes
    assert rebound.experts.nvfp4_csf.active.data_ptr() == active_buf.data_ptr()

    # Opt-out via env reverts to 3 separate buffers.
    monkeypatch.setenv("B12X_MOE_SHARE_CSF_SFB", "0")
    reads0, writes0 = ops.scale_buffers(binding)
    assert reads0 == []
    assert len(writes0) == 3

    # Inline scales, scales_expanded, micro, and monolithic tile_m=32 do not share.
    monkeypatch.setenv("B12X_MOE_SHARE_CSF_SFB", "1")
    assert ops.scale_buffers(
        _make_dynamic_w4a8_binding(csf_inline_scales=True)
    ) == ([], [])
    reads_exp, writes_exp = ops.scale_buffers(
        _make_dynamic_w4a8_binding(scales_expanded=True)
    )
    assert len(reads_exp) == 3 and writes_exp == []
    _, writes_micro = ops.scale_buffers(
        _make_dynamic_w4a8_binding(implementation="micro")
    )
    assert len(writes_micro) == 3
    _, writes_m32 = ops.scale_buffers(_make_dynamic_w4a8_binding(tile_m=32))
    assert len(writes_m32) == 3


def test_nvfp4_csf_decoder_split_plane_reuses_active(monkeypatch):
    from b12x._lib.quant import csf_routing, nvfp4_csf

    events = []
    monkeypatch.setattr(
        csf_routing,
        "mark_active_experts",
        lambda ids, active, prog, expert_map: events.append(("mark", ids.numel())),
    )
    monkeypatch.setattr(
        nvfp4_csf,
        "decode_nvfp4_csf_pair",
        lambda first, second, ids, out13, out2, **kw: events.append(
            ("pair", kw["plane_select"], kw["mode"], kw["program"], out13.data_ptr() == out2.data_ptr())
        ),
    )
    plane = SimpleNamespace(num_experts=16)
    active = torch.zeros(16, dtype=torch.int32)
    decoder = Nvfp4CsfDecoder(
        plane,
        plane,
        ("p0_32", "p0_64"),
        ("r_32", "r_64"),
        active,
        plane1_programs=("p1_32", "p1_64"),
        plane2_programs=("p2_32", "p2_64"),
    )
    shared = torch.empty(1024, dtype=torch.uint8)
    out13 = shared
    out2 = shared[:512]
    ids = torch.zeros(128, dtype=torch.int32)

    decoder.decode(ids, out13, out2, plane_select=1)
    decoder.decode(ids, out13, out2, plane_select=2, reuse_active=True)

    assert events == [
        ("mark", 128),
        ("pair", 1, 2, "p1_32", True),
        ("pair", 2, 2, "p2_32", True),
    ]


def test_run_prepared_tp_moe_sequential_split_order(monkeypatch):
    monkeypatch.setenv("B12X_MOE_SHARE_CSF_SFB", "1")
    binding = _make_dynamic_w4a8_binding(e=8, k=512, n=256, m=16, tile_m=128)
    _, writes = ops.scale_buffers(binding)
    shared_plane = torch.empty_like(writes[0])
    active_buf = torch.empty_like(writes[1])
    binding = ops._bind_scale_buffers(binding, [shared_plane, active_buf])

    # Populate minimal dynamic workspace fields for run_prepared_tp_moe dispatch.
    dummy = torch.zeros(16, dtype=torch.int32)
    binding = ops.replace(
        binding,
        output=torch.zeros((16, 512), dtype=torch.bfloat16),
        row_counts=dummy,
        expert_write_rows=dummy,
        expert_tile_base=dummy,
        token_map=dummy,
        token_weights=torch.zeros(16, dtype=torch.float32),
        packed_input=torch.zeros(16, dtype=torch.uint8),
        packed_input_scale=torch.zeros(16, dtype=torch.uint8),
        barrier_count=dummy,
        barrier_epoch=dummy,
        pair_head=dummy,
        producers_done_count=dummy,
        all_work_published=dummy,
        task_head=dummy,
        task_tail=dummy,
        task_ready=dummy,
        task_expert=dummy,
        task_m_tile=dummy,
        task_slice_begin=dummy,
        task_slice_count=dummy,
        task_valid_rows=dummy,
        tile_write_count=dummy,
        input_gs=torch.ones(8, dtype=torch.float32),
        down_input_scale=torch.ones(8, dtype=torch.float32),
        packed_a_view=torch.zeros(16, dtype=torch.uint8),
        packed_a_flat=torch.zeros(16, dtype=torch.uint8),
        scale_flat=torch.zeros(16, dtype=torch.uint8),
        materialized_intermediate=torch.zeros(16, dtype=torch.uint8),
        physical_tiles_capacity=16,
        task_capacity=16,
        routed_rows_capacity=128,
        route_output=torch.zeros(16, dtype=torch.bfloat16),
    )

    trace = []
    monkeypatch.setattr(
        Nvfp4CsfDecoder,
        "decode",
        lambda self, ids, out13, out2, **kw: trace.append(
            (
                "decode",
                kw.get("plane_select", 0),
                kw.get("reuse_active", False),
                out13.data_ptr() == out2.data_ptr(),
            )
        ),
    )
    monkeypatch.setattr(
        _impl,
        "_launch_dynamic",
        lambda **kw: trace.append(("launch_dynamic", kw.get("split_phase_launch", 0))),
    )
    monkeypatch.setattr(_impl, "B12XFP4ExpertWeights", SimpleNamespace)
    monkeypatch.setattr(_impl, "_validate_workspace", lambda *a, **kw: None)
    monkeypatch.setattr(
        _impl,
        "_prepared_payload_for_runtime",
        lambda experts, **kw: experts.representation.value,
    )
    monkeypatch.setattr(_impl, "_get_weight_views", lambda *args, **kw: SimpleNamespace())
    monkeypatch.setattr(_impl, "current_cuda_stream", lambda: 0)

    _impl.b12x_moe_fp4(binding=binding)
    assert trace == [
        ("decode", 1, False, True),
        ("launch_dynamic", 1),
        ("decode", 2, True, True),
        ("launch_dynamic", 2),
    ]

    # Opt-out reverts to single combined decode + fused dynamic launch.
    trace.clear()
    monkeypatch.setenv("B12X_MOE_SHARE_CSF_SFB", "0")
    binding_off = _make_dynamic_w4a8_binding(e=8, k=512, n=256, m=16, tile_m=128)
    binding_off = ops.replace(
        binding_off,
        output=torch.zeros((16, 512), dtype=torch.bfloat16),
        row_counts=dummy,
        expert_write_rows=dummy,
        expert_tile_base=dummy,
        token_map=dummy,
        token_weights=torch.zeros(16, dtype=torch.float32),
        packed_input=torch.zeros(16, dtype=torch.uint8),
        packed_input_scale=torch.zeros(16, dtype=torch.uint8),
        barrier_count=dummy,
        barrier_epoch=dummy,
        pair_head=dummy,
        producers_done_count=dummy,
        all_work_published=dummy,
        task_head=dummy,
        task_tail=dummy,
        task_ready=dummy,
        task_expert=dummy,
        task_m_tile=dummy,
        task_slice_begin=dummy,
        task_slice_count=dummy,
        task_valid_rows=dummy,
        tile_write_count=dummy,
        input_gs=torch.ones(8, dtype=torch.float32),
        down_input_scale=torch.ones(8, dtype=torch.float32),
        packed_a_view=torch.zeros(16, dtype=torch.uint8),
        packed_a_flat=torch.zeros(16, dtype=torch.uint8),
        scale_flat=torch.zeros(16, dtype=torch.uint8),
        materialized_intermediate=torch.zeros(16, dtype=torch.uint8),
        physical_tiles_capacity=16,
        task_capacity=16,
        routed_rows_capacity=128,
        route_output=torch.zeros(16, dtype=torch.bfloat16),
    )
    _impl.b12x_moe_fp4(binding=binding_off)
    assert trace == [
        ("decode", 0, False, False),
        ("launch_dynamic", 0),
    ]
