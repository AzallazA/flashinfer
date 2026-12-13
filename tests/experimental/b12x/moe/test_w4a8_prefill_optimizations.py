"""CPU contract tests for weight-neutral W4A8 MoE prefill, routing, and search-space optimizations."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest
import torch

from b12x.moe._shared.kernels.dynamic.kernel import MoEDynamicKernelBackend
from b12x.moe._shared.kernels.w4a8_phase1 import W4A8MaterializedPhase1Kernel
from b12x.moe._shared.kernels.w4a8_phase2 import W4A8MaterializedPhase2Kernel
from b12x.moe._shared.routing import (
    _CuteRouteTopKLauncher,
    _WarpRouteTopK384K6HistKernel,
    fused_router_hist_grid_x,
    route_topk,
)
from b12x.moe.fused_moe._impl import (
    _DYNAMIC_RAW_ROUTES_BIT,
    _SmemPrequantRoutePrefixScatterKernel,
    _decode_dynamic_csf_inline_phase2,
    _decode_dynamic_launch_policy,
    _decode_dynamic_packed_m32,
    _decode_dynamic_precomputed_cta_counts,
    _decode_dynamic_skip_zero_scatter,
    _decode_dynamic_split_phase_launch,
    _decode_dynamic_split_phase_pdl,
    _dynamic_uses_split_materialized,
    _encode_dynamic_launch_policy,
)
from b12x.moe.fused_moe._tuning import (
    TUNING,
    MoeDecodeConfig,
    MoeDecodeQuery,
    _default_config,
    validate_moe_decode_config,
)
from b12x.preparation import AutotuneEffort, DeviceIdentity
from b12x.preparation.types import FrozenMapping


_SM120 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 0),
    sm_count=170,
    product_name="RTX PRO 6000 Blackwell",
)


def _make_w4a8_query(
    *,
    num_tokens: int,
    num_experts: int = 384,
    top_k: int = 6,
    hidden_size: int = 4096,
    intermediate_size: int = 1024,
    csf_inline_scales: bool = False,
    prequantized_input: bool = True,
    autotune_effort: str = "default",
) -> MoeDecodeQuery:
    return MoeDecodeQuery(
        quant_mode="w4a8_mx",
        quant_modes=("w4a8_mx",),
        source_format="fp4_e8m0_k32",
        activation="silu",
        io_dtype="bfloat16",
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        num_tokens=num_tokens,
        routed_rows=num_tokens * top_k,
        route_num_experts=num_experts,
        route_logits_dtype="bfloat16",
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
        controls=FrozenMapping({}),
        csf_inline_scales=csf_inline_scales,
        autotune_effort=(
            autotune_effort.value
            if isinstance(autotune_effort, AutotuneEffort)
            else str(autotune_effort)
        ),
        prequantized_input=prequantized_input,
    )


def test_phase1_weight_neutral_defaults_and_packed_m32():
    k128 = W4A8MaterializedPhase1Kernel(
        fast_math=True,
        activation="silu",
        source_tile_m=128,
        n256_tma_b=True,
        cta_budget=2,
    )
    assert k128.p1_single_fence is True
    assert k128.pdl_consumer_only is False
    assert k128.tile_m == 128
    assert k128.launch_cta_budget == 2
    assert k128.fast_m128_src is True
    assert k128.tma_intermediate is True
    assert not hasattr(k128, "prepack_canonical_lane")
    assert not hasattr(k128, "prepack_nibble_split")

    k128_no_sf = W4A8MaterializedPhase1Kernel(
        fast_math=True,
        activation="silu",
        source_tile_m=128,
        n256_tma_b=True,
        p1_single_fence=False,
    )
    assert k128_no_sf.p1_single_fence is False
    assert k128.__cache_key__ != k128_no_sf.__cache_key__

    k128_consumer_only = W4A8MaterializedPhase1Kernel(
        fast_math=True,
        activation="silu",
        source_tile_m=128,
        n256_tma_b=True,
        use_pdl=True,
        pdl_consumer_only=True,
    )
    assert k128_consumer_only.pdl_consumer_only is True
    assert k128_consumer_only.__cache_key__ != k128.__cache_key__

    k32 = W4A8MaterializedPhase1Kernel(
        fast_math=True,
        activation="silu",
        source_tile_m=32,
        n256_tma_b=True,
        cta_budget=4,
    )
    assert k32.tile_m == 32
    assert k32.launch_cta_budget == 4
    assert k32.fast_m128_src is True
    assert k32.use_tma_b is True
    assert k32.tma_intermediate is True
    assert k32.p1_single_fence is True
    assert k32.__cache_key__ != k128.__cache_key__

    k64 = W4A8MaterializedPhase1Kernel(
        fast_math=True,
        activation="silu",
        source_tile_m=64,
    )
    assert k64.p1_single_fence is False
    assert k64.fast_m128_src is False


def test_phase2_weight_neutral_defaults_and_packed_m32():
    k128 = W4A8MaterializedPhase2Kernel(
        source_tile_m=128,
        n256_tma_b=True,
    )
    assert k128._use_p2_tma_sfb is True
    assert k128.p2_prologue_overlap is True
    assert k128.tile_m == 128
    assert k128.launch_cta_budget == 2
    assert k128.fast_k64_path is True
    assert k128.tma_intermediate is True
    assert not hasattr(k128, "prepack_canonical_lane")
    assert not hasattr(k128, "prepack_nibble_split")

    k128_csf = W4A8MaterializedPhase2Kernel(
        source_tile_m=128,
        n256_tma_b=True,
    )
    k128_csf.csf_inline = True
    assert k128_csf._use_p2_tma_sfb is False
    assert k128_csf.__cache_key__ != k128.__cache_key__

    k128_no_sfb = W4A8MaterializedPhase2Kernel(
        source_tile_m=128,
        n256_tma_b=True,
        p2_tma_sfb=False,
    )
    assert k128_no_sfb._use_p2_tma_sfb is False
    assert k128_no_sfb.__cache_key__ != k128.__cache_key__

    k128_no_overlap = W4A8MaterializedPhase2Kernel(
        source_tile_m=128,
        n256_tma_b=True,
        p2_prologue_overlap=False,
    )
    assert k128_no_overlap.p2_prologue_overlap is False
    assert k128_no_overlap.__cache_key__ != k128.__cache_key__

    k32 = W4A8MaterializedPhase2Kernel(
        source_tile_m=32,
        n256_tma_b=True,
    )
    assert k32.tile_m == 32
    assert k32.launch_cta_budget == 4
    assert k32.fast_k64_path is True
    assert k32.tma_intermediate is True
    assert k32._use_p2_tma_sfb is True
    assert k32.p2_prologue_overlap is True
    assert k32.__cache_key__ != k128.__cache_key__


def test_dynamic_backend_pdl_split_and_packed_m32_wiring():
    common = dict(
        sf_vec_size=16,
        quant_recipe="w4a8_mx",
        w4a8_repacked=True,
        materialize_intermediate=True,
        share_input_across_experts=True,
        external_route_plan=True,
        prequantized_input=True,
        w4a8_n256_tma=True,
        w4a8_pdl=True,
    )

    # Without w4a8_pdl_split, split_phase_launch=1 keeps w4a8_pdl disabled.
    b_no_split = MoEDynamicKernelBackend(
        **common, mma_tiler_mn=(128, 128), split_phase_launch=1, w4a8_pdl_split=False
    )
    assert b_no_split.w4a8_pdl is False
    assert b_no_split.materialized_phase1_kernel.use_pdl is False
    assert b_no_split.materialized_phase1_kernel.pdl_consumer_only is False

    # With w4a8_pdl_split=True, split_phase_launch=1 enables consumer-only PDL on P1.
    b_split = MoEDynamicKernelBackend(
        **common, mma_tiler_mn=(128, 128), split_phase_launch=1, w4a8_pdl_split=True
    )
    assert b_split.w4a8_pdl is True
    assert b_split.materialized_phase1_kernel.use_pdl is True
    assert b_split.materialized_phase1_kernel.pdl_consumer_only is True

    # With skip_zero_scatter=True and split_phase_launch=0, PDL is enabled with full launch_dependents.
    b_skip_zero = MoEDynamicKernelBackend(
        **common,
        mma_tiler_mn=(128, 128),
        split_phase_launch=0,
        skip_zero_scatter=True,
        w4a8_pdl_split=True,
    )
    assert b_skip_zero.w4a8_pdl is True
    assert b_skip_zero.materialized_phase1_kernel.use_pdl is True
    assert b_skip_zero.materialized_phase1_kernel.pdl_consumer_only is False

    # Packed M32 uses 4 CTA/SM and split-materialized P1/P2 kernels.
    b_m32 = MoEDynamicKernelBackend(
        **common,
        mma_tiler_mn=(32, 128),
        w4a8_packed_m32=True,
        w4a8_pdl_split=True,
        split_phase_launch=1,
    )
    assert b_m32.w4a8_m32_materialized is True
    assert b_m32.w4a8_split_materialized is True
    assert b_m32.w4a8_pdl is True
    assert b_m32.materialized_phase1_kernel.tile_m == 32
    assert b_m32.materialized_phase1_kernel.launch_cta_budget == 4
    assert b_m32.materialized_phase1_kernel.pdl_consumer_only is True
    assert b_m32.materialized_phase2_kernel.tile_m == 32
    assert b_m32.materialized_phase2_kernel.launch_cta_budget == 4


def test_fused_router_hist_helpers_and_validation():
    assert fused_router_hist_grid_x(1) == 1
    assert fused_router_hist_grid_x(256) == 32
    assert fused_router_hist_grid_x(512) == 64
    assert fused_router_hist_grid_x(8192) == 128

    hist_kernel = _WarpRouteTopK384K6HistKernel(
        is_bf16=True,
        renormalize=True,
        score_func="sigmoid",
        has_correction_bias=True,
        has_image_bias=False,
        has_valid_tokens=False,
    )
    assert hist_kernel.renormalize is True
    assert hist_kernel.score_func == "sigmoid"
    assert hist_kernel.block_threads == 256

    launcher = _CuteRouteTopKLauncher(
        object(),
        is_bf16=True,
        compiled_hist=object(),
    )
    assert launcher.compiled_hist is not None

    # Signature exposes out_cta_counts=None and CPU tensors are cleanly rejected.
    import inspect

    sig = inspect.signature(route_topk)
    assert "out_cta_counts" in sig.parameters
    assert sig.parameters["out_cta_counts"].default is None

    logits = torch.zeros((256, 384), dtype=torch.bfloat16)
    topk_logits = torch.empty((256, 6), dtype=torch.float32)
    topk_ids = torch.empty((256, 6), dtype=torch.int32)
    topk_weights = torch.empty((256, 6), dtype=torch.float32)
    bad_counts = torch.empty((2, 384), dtype=torch.int32)
    with pytest.raises(ValueError, match="CUDA"):
        route_topk(
            logits,
            topk_logits,
            topk_ids,
            topk_weights,
            renormalize=True,
            out_cta_counts=bad_counts,
        )


def test_dynamic_launch_policy_bitfield_roundtrip_and_split_helper():
    for precomputed in (False, True):
        for split_pdl in (False, True):
            for packed_m32 in (False, True):
                for raw_routes in (False, True):
                    policy = _encode_dynamic_launch_policy(
                        volatile_launch_state=True,
                        external_route_plan_requested=True,
                        policy_max_active_clusters=170,
                        planned_tile_m=32 if packed_m32 else 128,
                        planned_direct_routing=False,
                        w4a8_n64_repacked=False,
                        csf_inline_phase2=True,
                        reserve_sms=12,
                        split_phase_launch=2,
                        skip_zero_scatter=True,
                        precomputed_cta_counts=precomputed,
                        split_phase_pdl=split_pdl,
                        packed_m32=packed_m32,
                    )
                    if raw_routes:
                        policy -= _DYNAMIC_RAW_ROUTES_BIT
                    decoded = _decode_dynamic_launch_policy(policy)
                    assert decoded[2] == (32 if packed_m32 else 128)
                    assert decoded[7] == 170
                    assert _decode_dynamic_csf_inline_phase2(policy) is True
                    assert _decode_dynamic_skip_zero_scatter(policy) is True
                    assert _decode_dynamic_split_phase_launch(policy) == 2
                    assert _decode_dynamic_precomputed_cta_counts(policy) is precomputed
                    assert _decode_dynamic_split_phase_pdl(policy) is split_pdl
                    assert _decode_dynamic_packed_m32(policy) is packed_m32
                    assert bool(policy & _DYNAMIC_RAW_ROUTES_BIT) is raw_routes

    assert (
        _dynamic_uses_split_materialized(
            quant_mode="w4a8_mx",
            w4a8_repacked=True,
            w4a8_n64_repacked=False,
            materialize_intermediate=True,
            tile_m=32,
            w4a8_packed_m32=True,
        )
        is True
    )
    assert (
        _dynamic_uses_split_materialized(
            quant_mode="w4a8_mx",
            w4a8_repacked=True,
            w4a8_n64_repacked=False,
            materialize_intermediate=True,
            tile_m=32,
            w4a8_packed_m32=False,
        )
        is False
    )

    ps = _SmemPrequantRoutePrefixScatterKernel(
        num_experts=384,
        num_topk=6,
        tile_m=128,
        full_route_plan=True,
        store_pair_idx=False,
        ids_is_i32=True,
        reset_counters=True,
        reset_barrier=False,
        token_chunked=True,
        emit_pdl_launch_dependents=True,
    )
    assert ps.reset_counters is True
    assert ps.reset_barrier is False
    assert ps.token_chunked is True
    assert ps.emit_pdl_launch_dependents is True


def test_tuning_contract_knobs_defaults_and_efficiency_predicates():
    # Backward-compatible deserialization when new keys are absent.
    base_payload = dict(
        TUNING.config_payload(
            MoeDecodeConfig(
                backend="dynamic",
                dynamic_tile_m=128,
                route_planner="triton",
                max_active_clusters=None,
            )
        )
    )
    base_payload.pop("split_phase_pdl", None)
    base_payload.pop("packed_m32", None)
    legacy = MoeDecodeConfig.from_config(FrozenMapping(base_payload))
    assert legacy.packed_m32 is False
    assert legacy.split_phase_pdl is False

    # Validation rejects mismatched packed_m32 or split_phase_pdl configs.
    q512 = _make_w4a8_query(num_tokens=512)
    with pytest.raises(ValueError, match="packed_m32"):
        validate_moe_decode_config(
            q512,
            MoeDecodeConfig(
                backend="dynamic",
                dynamic_tile_m=128,
                route_planner="triton",
                max_active_clusters=None,
                packed_m32=True,
            ),
            _SM120,
        )
    with pytest.raises(ValueError, match="split_phase_pdl"):
        validate_moe_decode_config(
            q512,
            MoeDecodeConfig(
                backend="dynamic",
                dynamic_tile_m=128,
                route_planner="internal",
                max_active_clusters=None,
                split_phase_pdl=True,
            ),
            _SM120,
        )

    # Defaults choose packed_m32 in [256, 2048] and M128 above, with split_phase_pdl on SM120.
    d512 = _default_config(q512, _SM120)
    assert d512.backend == "dynamic"
    assert d512.dynamic_tile_m == 32
    assert d512.packed_m32 is True
    assert d512.split_phase_pdl is True

    d4096 = _default_config(
        _make_w4a8_query(num_tokens=4096, csf_inline_scales=True), _SM120
    )
    assert d4096.backend == "dynamic"
    assert d4096.dynamic_tile_m == 128
    assert d4096.packed_m32 is False
    assert d4096.route_planner == "triton"
    assert d4096.split_phase_pdl is True

    d3072 = _default_config(_make_w4a8_query(num_tokens=3072), _SM120)
    assert d3072.backend == "dynamic"
    assert d3072.dynamic_tile_m == 128
    assert d3072.packed_m32 is False
    assert d3072.route_planner == "triton"
    assert d3072.split_phase_pdl is True

    # DEFAULT effort prunes W4A8 search space cleanly; AUDIT restores exhaustive search.
    cands_default_512 = [
        cfg
        for _, cfg in TUNING.iterate(
            TUNING.configure(
                _make_w4a8_query(
                    num_tokens=512, autotune_effort=AutotuneEffort.DEFAULT
                ),
                device=_SM120,
            )
        )
    ]
    cands_audit_512 = [
        cfg
        for _, cfg in TUNING.iterate(
            TUNING.configure(
                _make_w4a8_query(num_tokens=512, autotune_effort=AutotuneEffort.AUDIT),
                device=_SM120,
            )
        )
    ]
    assert d512 in cands_default_512
    assert d512 in cands_audit_512
    assert len(cands_default_512) < len(cands_audit_512)
    assert all(cfg.route_planner == "triton" for cfg in cands_default_512)
    assert all(cfg.dynamic_tile_m in (32, 128) for cfg in cands_default_512)
    assert any(cfg.route_planner == "internal" for cfg in cands_audit_512)
    assert any(cfg.split_phase_pdl is False for cfg in cands_audit_512)
    assert any(
        cfg.dynamic_tile_m == 32 and cfg.packed_m32 is False for cfg in cands_audit_512
    )

    # Sweep across token counts, CSF, prequantized_input, and all AutotuneEffort levels:
    # the heuristic default must never be excluded by efficiency_predicates.
    for m in (1, 8, 64, 128, 256, 512, 1024, 2048, 3072, 4096, 8192):
        for csf in (False, True):
            for prequant in (False, True):
                for effort in (
                    AutotuneEffort.OFF,
                    AutotuneEffort.DEFAULT,
                    AutotuneEffort.AUDIT,
                ):
                    q = _make_w4a8_query(
                        num_tokens=m,
                        csf_inline_scales=csf,
                        prequantized_input=prequant,
                        autotune_effort=effort,
                    )
                    default_cfg = _default_config(q, _SM120)
                    cands = [
                        cfg
                        for _, cfg in TUNING.iterate(TUNING.configure(q, device=_SM120))
                    ]
                    assert default_cfg in cands, (
                        f"default missing for M={m} csf={csf} prequant={prequant} "
                        f"effort={effort}"
                    )


def test_weight_neutral_and_zero_env_var_hygiene():
    root = Path(__file__).resolve().parents[4] / "flashinfer/experimental/b12x/moe"
    checked_files = [
        root / "_shared/kernels/w4a8_phase1.py",
        root / "_shared/kernels/w4a8_phase2.py",
        root / "_shared/kernels/dynamic/kernel.py",
        root / "_shared/kernels/silu.py",
        root / "_shared/kernels/situ.py",
        root / "_shared/routing.py",
        root / "fused_moe/_impl.py",
        root / "fused_moe/_tuning.py",
        root / "fused_moe/_preparation.py",
    ]
    forbidden_tokens = (
        "apply_w4a8_canonical_lane_u32",
        "apply_w4a8_nibble_split_u32",
        "e2m1x8_to_qmma_e2m1x8_presplit",
        "CANONICAL_B_PREPACK",
        "B12X_W4A8_P1_SINGLE_FENCE",
        "B12X_W4A8_P2_TMA_SFB",
        "B12X_W4A8_P2_PROLOGUE_OVERLAP",
        "B12X_MOE_FUSED_ROUTER_TAIL",
        "B12X_W4A8_PACKED_M32",
        "B12X_W4A8_PDL_SPLIT",
        "B12X_MOE_W4A8_COMPACT_SEARCH",
    )
    for path in checked_files:
        text = path.read_text(encoding="utf-8")
        for tok in forbidden_tokens:
            assert tok not in text, f"forbidden symbol {tok!r} found in {path}"


def test_w4a8_moe_materialized_phase_cluster_budgets() -> None:
    from b12x.moe._shared.kernels.dynamic.kernel import (
        MoEDynamicKernelBackend,
        _compute_dynamic_frontend_clusters,
        _compute_dynamic_phase_clusters,
        _dynamic_reserve_ctas_per_sm,
    )
    from b12x.moe._shared.kernels.w4a8_phase1 import W4A8MaterializedPhase1Kernel
    from b12x.moe._shared.kernels.w4a8_phase2 import W4A8MaterializedPhase2Kernel
    from b12x.moe.fused_moe import _impl

    p1 = W4A8MaterializedPhase1Kernel(source_tile_m=128)
    p2 = W4A8MaterializedPhase2Kernel(source_tile_m=128)
    assert p1.launch_cta_budget == 2
    assert p2.launch_cta_budget == 2

    # SM120 (188 SMs) with reserve_sms=2: Phase1 honors reserve once (372 CTAs),
    # fused Phase2 (split_phase_launch=0) also honors reserve (372 CTAs), while
    # solo Phase2 (split_phase_launch=2) runs full SM width (376 CTAs).
    eff_mac_r2 = _impl._apply_dynamic_reserve_sms(
        188, num_sm=188, blocks_per_sm=1, reserve_sms=2
    )
    assert eff_mac_r2 == 186
    launch_mac_r2, launch_res_r2 = _impl._resolve_dynamic_launch_cluster_args(
        188,
        eff_mac_r2,
        w4a8_repacked=True,
        w4a8_n64_repacked=False,
        tile_m=128,
        reserve_sms=2,
    )
    assert (launch_mac_r2, launch_res_r2) == (188, 2)
    p1_fused_r2, p2_fused_r2 = _compute_dynamic_phase_clusters(
        launch_mac_r2,
        launch_res_r2,
        w4a8_repacked=True,
        tile_m=128,
        split_phase_launch=0,
    )
    assert p1_fused_r2 * p1.launch_cta_budget == 372
    assert p2_fused_r2 * p2.launch_cta_budget == 372
    p1_solo_r2, p2_solo_r2 = _compute_dynamic_phase_clusters(
        launch_mac_r2,
        launch_res_r2,
        w4a8_repacked=True,
        tile_m=128,
        split_phase_launch=2,
    )
    assert p1_solo_r2 * p1.launch_cta_budget == 372
    assert p2_solo_r2 * p2.launch_cta_budget == 376
    assert (
        _compute_dynamic_frontend_clusters(
            launch_mac_r2,
            launch_res_r2,
            w4a8_repacked=True,
            tile_m=128,
            external_materialized_fc1=True,
            external_full_route_plan=False,
        )
        == 186
    )

    # SM120 (188 SMs) with reserve_sms=0: both materialized phases run at 376 CTAs.
    launch_mac_r0, launch_res_r0 = _impl._resolve_dynamic_launch_cluster_args(
        188,
        188,
        w4a8_repacked=True,
        w4a8_n64_repacked=False,
        tile_m=128,
        reserve_sms=0,
    )
    assert (launch_mac_r0, launch_res_r0) == (188, 0)
    p1_c_r0, p2_c_r0 = _compute_dynamic_phase_clusters(
        launch_mac_r0,
        launch_res_r0,
        w4a8_repacked=True,
        tile_m=128,
        split_phase_launch=2,
    )
    assert p1_c_r0 * p1.launch_cta_budget == 376
    assert p2_c_r0 * p2.launch_cta_budget == 376
    assert (
        _compute_dynamic_frontend_clusters(
            188,
            0,
            w4a8_repacked=True,
            tile_m=128,
            external_materialized_fc1=True,
            external_full_route_plan=True,
        )
        == 188
    )
    # Cooperative frontend without external_full_route_plan retains -8 deadlock guard.
    assert (
        _compute_dynamic_frontend_clusters(
            188,
            0,
            w4a8_repacked=True,
            tile_m=128,
            external_materialized_fc1=True,
            external_full_route_plan=False,
        )
        == 180
    )

    # Explicit reserve_sms > 0 with clamped unreserved_mac or odd cluster_delta
    # returns sentinel -1 and NEVER enters the cooperative -8 fallback.
    clamped_mac, clamped_res = _impl._resolve_dynamic_launch_cluster_args(
        120,
        120,
        w4a8_repacked=True,
        w4a8_n64_repacked=False,
        tile_m=128,
        reserve_sms=2,
    )
    assert (clamped_mac, clamped_res) == (120, -1)
    assert (
        _compute_dynamic_frontend_clusters(
            clamped_mac,
            clamped_res,
            w4a8_repacked=True,
            tile_m=128,
            external_materialized_fc1=True,
            external_full_route_plan=False,
        )
        == 120
    )
    odd_mac, odd_res = _impl._resolve_dynamic_launch_cluster_args(
        375,
        372,
        w4a8_repacked=True,
        w4a8_n64_repacked=False,
        tile_m=32,
        reserve_sms=2,
    )
    assert (odd_mac, odd_res) == (372, -1)
    assert (
        _compute_dynamic_frontend_clusters(
            odd_mac,
            odd_res,
            w4a8_repacked=True,
            tile_m=32,
            external_materialized_fc1=True,
            external_full_route_plan=False,
        )
        == 372
    )

    # 2-CTA/SM decode reservation scales cleanly without double-subtracting.
    eff_mac_dec = _impl._apply_dynamic_reserve_sms(
        376, num_sm=188, blocks_per_sm=2, reserve_sms=2
    )
    assert eff_mac_dec == 372
    dec_mac, dec_res = _impl._resolve_dynamic_launch_cluster_args(
        376,
        eff_mac_dec,
        w4a8_repacked=True,
        w4a8_n64_repacked=False,
        tile_m=32,
        reserve_sms=2,
    )
    assert (dec_mac, dec_res) == (376, 2)
    assert (
        _compute_dynamic_frontend_clusters(
            dec_mac, dec_res, w4a8_repacked=True, tile_m=32
        )
        == 372
    )

    # procedural_npk (blocks_per_sm=1) and w4a8_packed_m32 (launch_cta_budget=4)
    # both keep ctas_per_sm == 1 so reserve_sms scales 1:1 with SM units.
    assert (
        _dynamic_reserve_ctas_per_sm(
            w4a8_repacked=True,
            w4a8_n64_repacked=False,
            tile_m=32,
            trellis_codebook="procedural_npk",
        )
        == 1
    )
    npk_mac, npk_res = _impl._resolve_dynamic_launch_cluster_args(
        188,
        186,
        w4a8_repacked=True,
        w4a8_n64_repacked=False,
        tile_m=32,
        trellis_codebook="procedural_npk",
        reserve_sms=2,
    )
    assert (npk_mac, npk_res) == (188, 2)
    assert (
        _compute_dynamic_frontend_clusters(
            npk_mac,
            npk_res,
            w4a8_repacked=True,
            tile_m=32,
            trellis_codebook="procedural_npk",
        )
        == 186
    )

    assert (
        _dynamic_reserve_ctas_per_sm(
            w4a8_repacked=True,
            w4a8_n64_repacked=False,
            tile_m=32,
            w4a8_packed_m32=True,
        )
        == 1
    )
    pm32_mac, pm32_res = _impl._resolve_dynamic_launch_cluster_args(
        188,
        186,
        w4a8_repacked=True,
        w4a8_n64_repacked=False,
        tile_m=32,
        w4a8_packed_m32=True,
        reserve_sms=2,
    )
    assert (pm32_mac, pm32_res) == (188, 2)
    pm32_p1, pm32_p2 = _compute_dynamic_phase_clusters(
        pm32_mac,
        pm32_res,
        w4a8_repacked=True,
        tile_m=32,
        w4a8_packed_m32=True,
        split_phase_launch=0,
    )
    assert (pm32_p1, pm32_p2) == (186, 186)

    call_src = inspect.getsource(MoEDynamicKernelBackend.__call__)
    assert (
        "self.external_materialized_fc1 and not self.external_full_route_plan"
        in call_src
    )
    assert "if scaled_reserve == Int32(0):" in call_src
    assert "self.split_phase_launch == 2" in call_src
    assert "trellis_codebook=self.trellis_codebook" in call_src
    assert "w4a8_packed_m32=self.w4a8_m32_materialized" in call_src

    flat_src = inspect.getsource(_impl._launch_dynamic_flat)
    assert "elif w4a8_packed_m32:" in flat_src
    assert flat_src.index("elif w4a8_packed_m32:") < flat_src.index(
        "elif w4a8_repacked and selected_tile_m <= 32:"
    )
    # Blocker 1 regression: precomputed_cta_counts with materialize_intermediate=False
    # must still forward materialized_intermediate to _launch_smem_prequant_route.
    assert "if (materialize_intermediate or use_precomputed_cta_counts)" in flat_src


def test_sm121_preserves_monolithic_m32_and_unpruned_default_choices():
    """SM121 (GB10) keeps packed_m32=False, split_phase_pdl=False, and unpruned M32 choices."""
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "Synthetic SM121")
    for num_tokens in (256, 512, 1024, 2048):
        q = _make_w4a8_query(
            num_tokens=num_tokens,
            num_experts=256,
            hidden_size=7168,
            intermediate_size=1024,
            top_k=8,
            prequantized_input=True,
            autotune_effort="default",
        )
        cfg = TUNING.default_config(q, sm121)
        assert cfg.backend == "dynamic"
        assert cfg.dynamic_tile_m == 32
        assert cfg.packed_m32 is False
        assert cfg.split_phase_pdl is False
        choices = [c for _, c in TUNING.choices(q, sm121)]
        assert cfg in choices
        assert any(
            c.backend == "dynamic" and c.dynamic_tile_m == 32 and c.packed_m32 is False
            for c in choices
        )


def test_smem_prequant_route_token_chunked_divisibility_and_explicit_ps_key(
    monkeypatch,
):
    """precomputed_cta_counts rejects live_routes % num_topk != 0 and encodes reset flags explicitly."""
    import inspect
    import torch
    from b12x.moe.fused_moe import _impl

    cpu = torch.device("cpu")
    dummy_i32 = torch.zeros(32, dtype=torch.int32, device=cpu)
    dummy_f32 = torch.zeros(32, dtype=torch.float32, device=cpu)
    buf = torch.zeros(32 * 384, dtype=torch.int32, device=cpu)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    with pytest.raises(ValueError, match="divisible by num_topk"):
        _impl._launch_smem_prequant_route(
            flat_ids=dummy_i32,
            flat_weights=dummy_f32,
            row_counts=dummy_i32,
            expert_write_rows=dummy_i32,
            expert_tile_base=dummy_i32,
            token_map=dummy_i32,
            token_weights=dummy_f32,
            task_expert=dummy_i32,
            task_valid_rows=dummy_i32,
            barrier_count=dummy_i32,
            barrier_epoch=dummy_i32,
            task_head=dummy_i32,
            p2_task_head=dummy_i32,
            live_routes=13,
            gate_tile_cnt=1,
            num_experts=384,
            num_topk=6,
            tile_m=32,
            full_route_plan=True,
            store_pair_idx=False,
            ids_is_i32=True,
            cta_counts_buffer=buf,
            precomputed_cta_counts=True,
            precomputed_hist_grid_x=2,
        )

    launch_src = inspect.getsource(_impl._launch_smem_prequant_route)
    compile_src = inspect.getsource(_impl._compile_smem_prequant_route_programs)
    for src in (launch_src, compile_src):
        assert '"reset_counters"' in src
        assert '"reset_barrier"' in src
        assert '"moe.smem_prequant_route_prefix_scatter", 3,' in src
