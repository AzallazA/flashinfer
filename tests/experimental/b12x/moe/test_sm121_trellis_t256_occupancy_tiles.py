"""Contract and CUDA parity tests for uniform trellis_t256 occupancy and tiles."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x.moe._shared.kernels.w4a16.kernel.config import (
    _DEFAULT_MAX_SHARED_MEM,
    _determine_blocks_per_sm,
    _shared_memory_footprint,
    _w4a16_pipeline_stages,
    _w4a16_small_m_double_occupancy,
)
from b12x.moe.fused_moe._tuning import MoeDecodeConfig, MoeDecodeQuery, TUNING
from b12x.preparation import DeviceIdentity, FrozenMapping


SM121 = DeviceIdentity(
    vendor="nvidia",
    product_name="NVIDIA GB10",
    compute_capability=(12, 1),
    sm_count=48,
)
SM120 = DeviceIdentity(
    vendor="nvidia",
    product_name="NVIDIA RTX PRO 6000",
    compute_capability=(12, 0),
    sm_count=188,
)


def _trellis_query(
    *,
    num_tokens: int = 6,
    hidden_size: int = 5120,
    intermediate_size: int = 1152,
    num_experts: int = 384,
    top_k: int = 8,
    trellis_bits: int | float = 2.5,
    trellis_codebook: str = "mul1",
    trellis_rate_granularity: str = "uniform",
    trellis_pair_kinds: tuple[str, ...] | None = None,
    intermediate_hadamard: bool = False,
    w4a16_block_size_m: int | None = None,
    autotune_effort: str = "default",
    controls: dict[str, object] | None = None,
) -> MoeDecodeQuery:
    default_tile = (
        (64, 256, 64, 256)
        if hidden_size % 256 == 0 and intermediate_size % 256 == 0
        else (64, 128, 64, 128)
    )
    return MoeDecodeQuery(
        num_tokens=num_tokens,
        routed_rows=num_tokens * top_k,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        top_k=top_k,
        quant_mode="w4a16",
        quant_modes=("w4a16",),
        io_dtype="bfloat16",
        activation="silu",
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=False,
        route_num_experts=num_experts,
        route_logits_dtype="float32",
        source_format="b12x_trellis",
        swiglu_limit=None,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        w13_layout="w31",
        weight_layouts=("trellis_native",),
        w4a16_weight_layout="trellis_t256",
        w4a16_scale_format="e4m3_k32",
        w4a16_block_size_m=w4a16_block_size_m,
        fast_math=True,
        numerical_recipe=None,
        controls=FrozenMapping(controls or {}),
        autotune_effort=autotune_effort,
        trellis_bits=trellis_bits,
        trellis_tile_config=default_tile,
        intermediate_hadamard=intermediate_hadamard,
        trellis_codebook=trellis_codebook,
        trellis_rate_granularity=trellis_rate_granularity,
        trellis_pair_kinds=trellis_pair_kinds,
    )


def test_trellis_t256_m64_pipeline_stages_restores_two_ctas_per_sm() -> None:
    # Base kernel default remains 4 stages across all architectures (SM120/SM103 untouched).
    assert (
        _w4a16_pipeline_stages(
            weight_layout="trellis_t256",
            tile_n=128,
            tile_k=64,
            uses_m_block_8=False,
            scale_format="e4m3_k32",
        )
        == 4
    )
    # Explicit 3-stage M=64 launch restores 2 CTAs/SM on 101 KiB SMEM GPUs.
    for weight_bits in (4, 5, 6):
        smem_s3 = _shared_memory_footprint(
            cta_m_blocks=4,
            tile_n=128,
            tile_k=64,
            scale_format="e4m3_k32",
            weight_layout="trellis_t256",
            weight_bits=weight_bits,
            pipeline_stages=3,
        )
        assert smem_s3 <= (_DEFAULT_MAX_SHARED_MEM // 2) - 1536
        bpsm = _determine_blocks_per_sm(
            problem_m=4096,
            problem_n=2304,
            top_k=8,
            cta_threads=128,
            cta_m_blocks=4,
            tile_n=128,
            tile_k=64,
            uses_m_block_8=False,
            sms=48,
            max_shared_mem=_DEFAULT_MAX_SHARED_MEM,
            scale_format="e4m3_k32",
            weight_layout="trellis_t256",
            weight_bits=weight_bits,
            pipeline_stages=3,
        )
        assert bpsm == 2

    # SM121 tuning default promotes (64, 128, 64, 128) bsm=64 stages=3 for M>=64 prefill;
    # SM120 keeps the existing 4-stage default unchanged.
    q_m4096 = _trellis_query(num_tokens=4096, hidden_size=5120, intermediate_size=1152)
    cfg_sm121 = TUNING.default_config(q_m4096, SM121)
    assert cfg_sm121.w4a16_tile_config == (64, 128, 64, 128)
    assert cfg_sm121.w4a16_block_size_m == 64
    assert cfg_sm121.w4a16_pipeline_stages == 3
    assert cfg_sm121.w4a16_small_m_occupancy == 1
    cfg_sm120 = TUNING.default_config(q_m4096, SM120)
    assert cfg_sm120.w4a16_tile_config is None
    assert cfg_sm120.w4a16_block_size_m is None
    assert cfg_sm120.w4a16_pipeline_stages is None
    # Shapes divisible by 256 on both axes keep (64, 256) 4-stage default even on SM121.
    q_256 = _trellis_query(num_tokens=4096, hidden_size=5120, intermediate_size=1024)
    cfg_256 = TUNING.default_config(q_256, SM121)
    assert cfg_256.w4a16_tile_config is None
    assert cfg_256.w4a16_pipeline_stages is None

    smem_128 = _shared_memory_footprint(
        cta_m_blocks=4,
        tile_n=128,
        tile_k=128,
        scale_format="e4m3_k32",
        weight_layout="trellis_t256",
        weight_bits=4,
        pipeline_stages=3,
    )
    assert smem_128 <= _DEFAULT_MAX_SHARED_MEM - 512


def test_trellis_t256_small_m_double_occupancy_and_hadamard_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.moe._shared.kernels.w4a16.kernel.fused import W4A16FusedMoeKernel

    assert _w4a16_small_m_double_occupancy(
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        uses_m_block_8=True,
        small_m_occupancy=2,
    )
    assert not _w4a16_small_m_double_occupancy(
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        uses_m_block_8=False,
        small_m_occupancy=2,
    )
    assert not _w4a16_small_m_double_occupancy(
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        uses_m_block_8=True,
        small_m_occupancy=1,
    )

    # B12X_W4A16_SMALL_M_OCCUPANCY=2 must not leak into intermediate-Hadamard
    # full-table kernels, which require 1 CTA/SM.
    monkeypatch.setenv("B12X_W4A16_SMALL_M_OCCUPANCY", "2")
    kernel = W4A16FusedMoeKernel(
        size_m=6,
        hidden_size=5120,
        intermediate_size=1024,
        num_experts=384,
        top_k=8,
        activation="silu",
        apply_router_weight_on_input=False,
        zero_fc2_output=False,
        fc1_tile_n=128,
        fc1_tile_k=128,
        fc2_tile_n=128,
        fc2_tile_k=128,
        moe_block_size=8,
        max_m_blocks=64,
        element_dtype="fp16",
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="trellis_t256_proj",
        trellis_bits=2,
        trellis_codebook="lut_e4m3",
        intermediate_rotation=True,
        full_rotation=True,
        intermediate_hadamard=True,
        rotation_input_dtype="bf16",
        trellis_decode_table="full",
    )
    assert kernel.blocks_per_sm == 1
    assert kernel.fc1.stages == 4
    assert kernel.trellis_direct_lut is True

    with pytest.raises(ValueError, match="small_m_occupancy=2"):
        W4A16FusedMoeKernel(
            size_m=6,
            hidden_size=5120,
            intermediate_size=1024,
            num_experts=384,
            top_k=8,
            activation="silu",
            apply_router_weight_on_input=False,
            zero_fc2_output=False,
            fc1_tile_n=128,
            fc1_tile_k=128,
            fc2_tile_n=128,
            fc2_tile_k=128,
            moe_block_size=8,
            max_m_blocks=64,
            element_dtype="fp16",
            weight_layout="trellis_t256",
            scale_format="e4m3_k32",
            w13_layout="trellis_t256_proj",
            trellis_bits=2,
            trellis_codebook="lut_e4m3",
            intermediate_rotation=True,
            full_rotation=True,
            intermediate_hadamard=True,
            rotation_input_dtype="bf16",
            trellis_decode_table="full",
            small_m_occupancy=2,
        )


def test_uniform_trellis_tuning_defaults_audit_and_representability() -> None:
    for dev in (SM121, SM120):
        for hidden_size, inter_size, bits in (
            (5120, 1152, 2.5),
            (5120, 1152, 3),
            (5248, 1152, 3),
            (5120, 2304, 3),
            (5120, 1152, 6),
        ):
            for m in (1, 6, 96, 346, 512, 4096):
                for effort in ("off", "default", "audit"):
                    q = _trellis_query(
                        num_tokens=m,
                        hidden_size=hidden_size,
                        intermediate_size=inter_size,
                        trellis_bits=bits,
                        autotune_effort=effort,
                    )
                    cfg = TUNING.default_config(q, dev)
                    TUNING.validate_config(q, cfg, dev)
                    choices = [c for _, c in TUNING.choices(q, dev)]
                    assert cfg in choices
                    if dev is SM121 and inter_size % 256 != 0 and m <= 96:
                        expected_tile = (
                            (128, 128, 64, 256)
                            if hidden_size % 256 == 0
                            else (128, 128, 128, 128)
                        )
                        assert cfg.w4a16_tile_config == expected_tile
                        assert cfg.w4a16_block_size_m == 8
                        assert cfg.w4a16_pipeline_stages == 3
                        assert cfg.w4a16_small_m_occupancy == 2
                    elif (
                        dev is SM121
                        and (inter_size % 256 != 0 or hidden_size % 256 != 0)
                        and m == 4096
                    ):
                        assert cfg.w4a16_tile_config == (64, 128, 64, 128)
                        assert cfg.w4a16_block_size_m == 64
                        assert cfg.w4a16_pipeline_stages == 3
                        assert cfg.w4a16_small_m_occupancy == 1
                    else:
                        assert cfg.w4a16_tile_config is None
                        assert cfg.w4a16_small_m_occupancy == 1

    # When the heuristic route block is M16 (M=346), audit mode still admits
    # explicit M8 occ=2 candidates while keeping effort=off default representable.
    q_m346_audit = _trellis_query(
        num_tokens=346,
        autotune_effort="audit",
        controls={"w4a16_small_m_occupancy": 2, "w4a16_small_m_occupancy_pinned": True},
    )
    audit_choices = [c for _, c in TUNING.choices(q_m346_audit, SM121)]
    target_m8_occ2 = replace(
        TUNING.default_config(q_m346_audit, SM121),
        w4a16_route_mode="packed",
        w4a16_tile_config=(128, 128, 64, 256),
        w4a16_block_size_m=8,
        w4a16_pipeline_stages=3,
        w4a16_small_m_occupancy=2,
    )
    TUNING.validate_config(q_m346_audit, target_m8_occ2, SM121)
    assert target_m8_occ2 in audit_choices
    assert all(
        c.w4a16_block_size_m == 8
        for c in audit_choices
        if c.w4a16_small_m_occupancy == 2
    )
    assert all(
        c.w4a16_small_m_occupancy == 2
        for c in audit_choices
        if c.w4a16_block_size_m == 8
    )

    q_m346_off = replace(q_m346_audit, autotune_effort="off")
    off_default = TUNING.default_config(q_m346_off, SM121)
    assert off_default.w4a16_small_m_occupancy == 1
    assert off_default in [c for _, c in TUNING.choices(q_m346_off, SM121)]


def test_uniform_trellis_respects_pins_rejects_conflicts_and_invalid_tiles() -> None:
    from b12x.moe.fused_moe import (
        ActivationSpec,
        MoEGeometry,
        TrellisConfig,
        TrellisSource,
        plan_weights,
    )
    from b12x.moe.fused_moe._impl import (
        TPMoEScratchCaps,
        _resolve_trellis_route_block_size,
        _resolve_uniform_trellis_launch_overrides,
    )

    q = _trellis_query(
        num_tokens=6, hidden_size=5120, intermediate_size=1152, trellis_bits=2.5
    )
    base = TUNING.default_config(q, SM120)

    with pytest.raises(ValueError, match="geometry or shared-memory"):
        TUNING.validate_config(
            q,
            replace(
                base,
                w4a16_tile_config=(64, 256, 64, 256),
                w4a16_block_size_m=8,
                w4a16_pipeline_stages=4,
            ),
            SM121,
        )

    with pytest.raises(ValueError, match="w4a16_fc1_pipeline_stages"):
        TUNING.validate_config(
            q,
            replace(
                base,
                w4a16_tile_config=(128, 128, 64, 256),
                w4a16_block_size_m=8,
                w4a16_pipeline_stages=3,
                w4a16_fc1_pipeline_stages=3,
            ),
            SM121,
        )

    q_bsm16 = _trellis_query(num_tokens=6, w4a16_block_size_m=16)
    cfg_bsm16 = TUNING.default_config(q_bsm16, SM121)
    assert cfg_bsm16.w4a16_block_size_m in (None, 16)
    assert cfg_bsm16.w4a16_small_m_occupancy == 1
    assert cfg_bsm16 in [c for _, c in TUNING.choices(q_bsm16, SM121)]

    q_pin1 = _trellis_query(
        num_tokens=6,
        controls={"w4a16_small_m_occupancy": 1, "w4a16_small_m_occupancy_pinned": True},
    )
    cfg_pin1 = TUNING.default_config(q_pin1, SM121)
    assert cfg_pin1.w4a16_small_m_occupancy == 1
    assert cfg_pin1 in [c for _, c in TUNING.choices(q_pin1, SM121)]

    for extra in (
        {
            "intermediate_hadamard": True,
            "trellis_bits": 2,
            "trellis_codebook": "lut_e4m3",
        },
        {
            "trellis_pair_kinds": ("P33",),
            "trellis_bits": 3,
            "trellis_codebook": "lut_e4m3",
            "intermediate_size": 256,
        },
    ):
        q_excl = _trellis_query(num_tokens=6, **extra)
        cfg_excl = TUNING.default_config(q_excl, SM121)
        assert cfg_excl.w4a16_tile_config is None
        assert cfg_excl.w4a16_small_m_occupancy == 1
        assert len(list(TUNING.choices(q_excl, SM121))) == 1

    # Direct TPMoEScratchCaps callers supplying configuration only through
    # decode_config propagate block size, tile, stages, and occupancy cleanly,
    # and conflicting block sizes fail closed.
    trellis_cfg = TrellisConfig.from_dict(
        {
            "version": 2,
            "codebook": "mul1",
            "rate": {"granularity": "uniform"},
            "scale": {
                "input_scales": {"vectors": "per_expert", "gains": "none"},
                "intermediate_scales": {"vectors": "per_expert", "gains": "none"},
                "output_scales": {"vectors": "per_expert", "gains": "none"},
            },
            "transform": {
                "projection": {"kind": "scaled_hadamard", "block_size": 128},
                "expert": {"kind": "none"},
            },
        }
    )
    wp = plan_weights(
        source=TrellisSource(config=trellis_cfg, uniform_bits=2.5),
        activation=ActivationSpec(
            mode="a16",
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
            rotation_dtype=torch.float16,
        ),
        geometry=MoEGeometry(num_experts=384, hidden_size=5120, intermediate_size=1152),
    )
    cfg_m16 = MoeDecodeConfig(
        backend="w4a16",
        route_planner="internal",
        max_active_clusters=None,
        w4a16_route_mode="packed",
        w4a16_tile_config=(64, 128, 64, 128),
        w4a16_block_size_m=16,
        w4a16_pipeline_stages=3,
        w4a16_small_m_occupancy=1,
    )
    caps_direct = TPMoEScratchCaps(
        max_tokens=6,
        num_topk=8,
        device="cpu",
        weight_plan=wp._impl,
        quant_mode="w4a16",
        decode_config=cfg_m16,
        core_token_counts=(6,),
    )
    assert _resolve_trellis_route_block_size(caps_direct) == 16
    assert _resolve_uniform_trellis_launch_overrides(caps_direct) == (
        True,
        (64, 128, 64, 128),
        16,
        3,
        1,
    )

    caps_conflict = TPMoEScratchCaps(
        max_tokens=6,
        num_topk=8,
        device="cpu",
        weight_plan=wp._impl,
        quant_mode="w4a16",
        decode_config=cfg_m16,
        core_token_counts=(6,),
        w4a16_block_size_m=8,
    )
    with pytest.raises(
        ValueError, match="conflicts with decode_config.w4a16_block_size_m"
    ):
        _resolve_trellis_route_block_size(caps_conflict)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_trellis_t256_cuda_parity_and_scratch_plan_wiring() -> None:
    if torch.cuda.get_device_capability()[0] < 12:
        pytest.skip("SM120+ required")

    from b12x.moe._shared.kernels.w4a16.host import (
        plan_w4a16_buffers,
        route_pack_capacity,
    )
    from b12x.moe._shared.kernels.w4a16.kernel.execution import run_w4a16_moe
    from b12x.moe._shared.kernels.w4a16.kernel.fused_launch import (
        compile_w4a16_fused_moe,
    )
    from b12x.moe._shared.kernels.w4a16.prepare import (
        prepare_trellis256_moe_weights,
    )
    from b12x.moe.fused_moe import (
        ActivationSpec,
        MoEGeometry,
        TrellisConfig,
        TrellisSource,
        plan_weights,
    )
    from b12x.moe.fused_moe._impl import TPMoEScratchCaps, plan_tp_moe_scratch

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    sms = props.multi_processor_count
    max_smem = props.shared_memory_per_block_optin

    num_experts, hidden_size, inter_size, top_k = 32, 2048, 384, 8
    gen_s = torch.Generator(device=device).manual_seed(17)
    suh = (
        torch.randn(
            (num_experts, hidden_size),
            dtype=torch.float16,
            device=device,
            generator=gen_s,
        )
        * 0.05
        + 0.25
    )
    svh = (
        torch.randn(
            (num_experts, hidden_size),
            dtype=torch.float16,
            device=device,
            generator=gen_s,
        )
        * 0.05
        + 0.25
    )
    irot = (
        torch.randn(
            (num_experts, 3 * inter_size),
            dtype=torch.float16,
            device=device,
            generator=gen_s,
        )
        * 0.05
        + 0.25
    )

    def run_cfg(prep, a, ids, weights, bsm, tile, stages, occ):
        m = a.shape[0]
        _, _, max_mb = route_pack_capacity(
            m * top_k, bsm, num_experts, topk=top_k, bucket_tokens=True
        )
        launch = compile_w4a16_fused_moe(
            size_m=m,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            num_experts=num_experts,
            top_k=top_k,
            activation="silu",
            apply_router_weight_on_input=False,
            zero_fc2_output=False,
            moe_block_size=bsm,
            max_m_blocks=max_mb,
            element_dtype="fp16",
            fast_math=True,
            sms=sms,
            max_shared_mem=max_smem,
            weight_layout="trellis_t256",
            scale_format="e4m3_k32",
            w13_layout="trellis_t256_proj",
            trellis_bits=prep.trellis.bits,
            trellis_codebook=prep.trellis.codebook,
            force_tile_config=tile,
            pipeline_stages=stages,
            small_m_occupancy=occ,
            intermediate_rotation=True,
            full_rotation=True,
            rotation_input_dtype="bf16",
        )
        buf = plan_w4a16_buffers(
            prep,
            m=m,
            topk=top_k,
            route_num_experts=num_experts,
            sms=sms,
            dtype=torch.float16,
            full_rotation=True,
            block_size_m=bsm,
            weight_layout="trellis_t256",
        )
        out = torch.empty((m, hidden_size), dtype=torch.float32, device=device)
        run_w4a16_moe(
            a,
            prep,
            weights,
            ids,
            activation="silu",
            intermediate_cache13=torch.empty(
                buf.intermediate_cache13_elements, dtype=torch.float16, device=device
            ),
            intermediate_cache2=torch.empty(
                buf.intermediate_cache2_elements, dtype=torch.float16, device=device
            ),
            output=out,
            route_block_size_m=bsm,
            fused_launch=launch,
            full_rotation=True,
            intermediate_rotation_scales=prep.trellis.intermediate_rotations,
            suh_gate_table=prep.trellis.gate_suh,
            suh_up_table=prep.trellis.up_suh,
            svh_table=prep.trellis.down_svh,
            rotation_a_gate=torch.empty(
                (m * top_k, hidden_size), dtype=torch.float16, device=device
            ),
            rotation_a_up=torch.empty(
                (m * top_k, hidden_size), dtype=torch.float16, device=device
            ),
        )
        torch.cuda.synchronize()
        return launch, out

    for codebook, bits in (("mul1", 2.5), ("mul1", 3), ("mcg", 3)):
        prep = prepare_trellis256_moe_weights(
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            num_experts=num_experts,
            activation="silu",
            fc1_tile_n=128,
            fc2_tile_n=128,
            device=device,
            seed=7,
            params_dtype=torch.float16,
            w13_layout="trellis_t256_proj",
            trellis_bits=bits,
            codebook=codebook,
            gate_suh=suh,
            up_suh=suh,
            down_svh=svh,
            intermediate_rotations=irot,
            tile_config=(64, 128, 64, 128),
        )
        gen = torch.Generator(device=device).manual_seed(42)
        a_dec = (
            torch.randn((6, hidden_size), dtype=torch.bfloat16, device=device) * 0.25
        )
        ids_dec = (
            torch.argsort(
                torch.rand((6, num_experts), device=device, generator=gen), dim=-1
            )[:, :top_k]
            .to(torch.int32)
            .contiguous()
        )
        w_dec = torch.softmax(
            torch.randn((6, top_k), dtype=torch.float32, device=device, generator=gen),
            dim=-1,
        )
        l_ref, out_ref = run_cfg(
            prep, a_dec, ids_dec, w_dec, 8, (64, 128, 64, 128), 4, 1
        )
        assert l_ref.blocks_per_sm == 1
        assert out_ref.abs().max().item() > 0.1

        l_occ2_64, out_occ2_64 = run_cfg(
            prep, a_dec, ids_dec, w_dec, 8, (64, 128, 64, 128), 3, 2
        )
        assert l_occ2_64.blocks_per_sm == 2
        assert torch.equal(out_occ2_64, out_ref)

        l_occ2_256, out_occ2_256 = run_cfg(
            prep, a_dec, ids_dec, w_dec, 8, (128, 128, 64, 256), 3, 2
        )
        assert l_occ2_256.blocks_per_sm == 2
        assert l_occ2_256.cta_threads == 256
        rel = (out_occ2_256 - out_ref).abs().max().item() / out_ref.abs().max().item()
        assert rel < 2e-3, f"codebook={codebook} bits={bits} rel={rel}"

        a_pre = (
            torch.randn((256, hidden_size), dtype=torch.bfloat16, device=device) * 0.25
        )
        ids_pre = (
            torch.argsort(
                torch.rand((256, num_experts), device=device, generator=gen), dim=-1
            )[:, :top_k]
            .to(torch.int32)
            .contiguous()
        )
        w_pre = torch.softmax(
            torch.randn(
                (256, top_k), dtype=torch.float32, device=device, generator=gen
            ),
            dim=-1,
        )
        l_pre4, out_pre4 = run_cfg(
            prep, a_pre, ids_pre, w_pre, 64, (64, 128, 64, 128), 4, 1
        )
        l_pre_def, out_pre_def = run_cfg(
            prep, a_pre, ids_pre, w_pre, 64, (64, 128, 64, 128), 3, 1
        )
        assert l_pre4.blocks_per_sm == 1
        assert l_pre_def.blocks_per_sm == 2
        assert torch.equal(out_pre_def, out_pre4)

    # Verify plan_tp_moe_scratch propagates decode_config alone (without
    # duplicating w4a16_block_size_m or w4a16_small_m_occupancy on caps).
    trellis_cfg = TrellisConfig.from_dict(
        {
            "version": 2,
            "codebook": "mul1",
            "rate": {"granularity": "uniform"},
            "scale": {
                "input_scales": {"vectors": "per_expert", "gains": "none"},
                "intermediate_scales": {"vectors": "per_expert", "gains": "none"},
                "output_scales": {"vectors": "per_expert", "gains": "none"},
            },
            "transform": {
                "projection": {"kind": "scaled_hadamard", "block_size": 128},
                "expert": {"kind": "none"},
            },
        }
    )
    weight_plan = plan_weights(
        source=TrellisSource(config=trellis_cfg, uniform_bits=2.5),
        activation=ActivationSpec(
            mode="a16",
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
            rotation_dtype=torch.float16,
        ),
        geometry=MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
        ),
    )
    cfg = MoeDecodeConfig(
        backend="w4a16",
        route_planner="internal",
        max_active_clusters=None,
        w4a16_route_mode="packed",
        w4a16_tile_config=(128, 128, 64, 256),
        w4a16_block_size_m=8,
        w4a16_pipeline_stages=3,
        w4a16_small_m_occupancy=2,
    )
    caps = TPMoEScratchCaps(
        max_tokens=6,
        num_topk=top_k,
        device=device,
        weight_plan=weight_plan._impl,
        quant_mode="w4a16",
        decode_config=cfg,
        core_token_counts=(6,),
    )
    scratch = plan_tp_moe_scratch(caps, prewarm_launches=True)
    assert scratch._prewarmed_fused_launches
    _, fused = scratch._prewarmed_fused_launches[-1]
    assert (fused.fc1_tile_k, fused.fc1_tile_n, fused.fc2_tile_k, fused.fc2_tile_n) == (
        128,
        128,
        64,
        256,
    )
    assert fused.moe_block_size == 8
    assert fused.cta_threads == 256
    # M=6, H=2048, top_k=8 gives 6*8*(2048/256)*4 = 1536 work units >= 2*sms
    # on both SM121 (48 SMs) and SM120 (188 SMs).
    assert fused.blocks_per_sm == 2

    # Verify frozen pool materialization + lookup agree when decode_config
    # overrides weight_plan.trellis_tile_config, and mapped-direct prewarming
    # carries pipeline_stages + small_m_occupancy through.
    from b12x.moe.fused_moe._impl import (
        _resolve_workspace,
        allocate_tp_moe_workspace_pool,
        plan_tp_moe_execution,
        materialize_tp_moe_arena_workspaces,
    )

    wp_overridden = replace(
        weight_plan._impl,
        trellis_tile_config=(64, 128, 64, 128),
    )
    caps_pool = replace(caps, weight_plan=wp_overridden)
    pool = allocate_tp_moe_workspace_pool()
    materialize_tp_moe_arena_workspaces(pool, caps=caps_pool)
    pool.frozen = True
    exec_plan = plan_tp_moe_execution(
        num_tokens=6,
        num_topk=top_k,
        device=device,
        weight_plan=wp_overridden,
        quant_mode="w4a16",
        decode_config=cfg,
    )
    assert exec_plan.trellis_tile_config == (128, 128, 64, 256)
    ws = _resolve_workspace(
        pool,
        plan=exec_plan,
        a1_gscale=None,
        a2_gscale=None,
        input_scales_static=True,
        apply_router_weight_on_input=False,
        swiglu_limit=None,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        collect_activation_amax=False,
    )
    assert ws.trellis_tile_config == (128, 128, 64, 256)
    assert ws.planned_pipeline_stages == 3
    assert ws.planned_small_m_occupancy == 2
    assert ws.planned_mapped_direct_launches
    mapped_direct = ws.planned_mapped_direct_launches[1]
    assert (
        mapped_direct.fc1_tile_k,
        mapped_direct.fc1_tile_n,
        mapped_direct.fc2_tile_k,
        mapped_direct.fc2_tile_n,
    ) == (128, 128, 64, 256)

    # 6-bpw M48 (128,128,128,128) needs pipeline_stages=3 to fit the SMEM budget;
    # mapped-direct prewarming must forward pipeline_stages instead of dropping to 4.
    wp_6bit = plan_weights(
        source=TrellisSource(config=trellis_cfg, uniform_bits=6),
        activation=ActivationSpec(
            mode="a16",
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
            rotation_dtype=torch.float16,
        ),
        geometry=MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
        ),
    )
    cfg_6bit = MoeDecodeConfig(
        backend="w4a16",
        route_planner="internal",
        max_active_clusters=None,
        w4a16_route_mode="packed",
        w4a16_tile_config=(128, 128, 128, 128),
        w4a16_block_size_m=48,
        w4a16_pipeline_stages=3,
        w4a16_small_m_occupancy=1,
    )
    caps_6bit = TPMoEScratchCaps(
        max_tokens=64,
        num_topk=top_k,
        device=device,
        weight_plan=wp_6bit._impl,
        quant_mode="w4a16",
        decode_config=cfg_6bit,
        core_token_counts=(64,),
    )
    pool_6bit = allocate_tp_moe_workspace_pool()
    materialize_tp_moe_arena_workspaces(pool_6bit, caps=caps_6bit)
    pool_6bit.frozen = True
    ws_6bit = next(iter(pool_6bit.workspaces.values()))
    assert ws_6bit.planned_pipeline_stages == 3
    assert ws_6bit.planned_mapped_direct_launches[1].fc1_tile_k == 128


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_uniform_trellis_shared_arena_replays_clear_grid_barrier_workspace() -> None:
    """Sibling candidates sharing one arena must not deadlock on stale barrier locks."""
    if torch.cuda.get_device_capability()[0] < 12:
        pytest.skip("SM120+ required")

    from types import SimpleNamespace

    from b12x.moe import fused_moe
    from b12x.moe._shared.trellis_codebooks import encode_trellis_rate_nibble
    from b12x.moe.fused_moe import (
        ActivationMode,
        ActivationSpec,
        ExecutionCapacity,
        MoEGeometry,
        RoutingSpec,
        TrellisConfig,
        TrellisSource,
    )

    device = torch.device("cuda:0")
    hidden_size, inter_size, num_experts, top_k, m = 2048, 384, 32, 8, 256
    cfg = TrellisConfig.from_dict(
        {
            "version": 2,
            "codebook": "mul1",
            "rate": {"granularity": "uniform"},
            "scale": {
                "input_scales": {"vectors": "per_expert", "gains": "none"},
                "intermediate_scales": {"vectors": "per_expert", "gains": "none"},
                "output_scales": {"vectors": "per_expert", "gains": "none"},
            },
            "transform": {
                "projection": {"kind": "scaled_hadamard", "block_size": 128},
                "expert": {"kind": "none"},
            },
        }
    )
    wp = fused_moe.plan_weights(
        source=TrellisSource(config=cfg, uniform_bits=3),
        activation=ActivationSpec(
            mode=ActivationMode.A16, nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
        ),
    )
    gen = torch.Generator(device="cpu").manual_seed(101)
    slots = inter_size // 32
    section = (hidden_size // 16) * 64 * 3
    nib = encode_trellis_rate_nibble(3)
    tw = fused_moe.TrellisWeights(
        codes=torch.randint(
            0, 256, (slots, num_experts * 3 * section), generator=gen, dtype=torch.uint8
        ),
        rate=torch.tensor([(nib << 4) | nib], dtype=torch.uint8),
        input_scales=fused_moe.ScaleFactors(
            vectors=(
                0.75 + 0.5 * torch.rand((num_experts, 2, hidden_size), generator=gen)
            ).to(device=device, dtype=torch.float16)
        ),
        intermediate_scales=fused_moe.ScaleFactors(
            vectors=(
                0.75 + 0.5 * torch.rand((num_experts, 3, inter_size), generator=gen)
            ).to(device=device, dtype=torch.float16)
        ),
        output_scales=fused_moe.ScaleFactors(
            vectors=(
                0.75 + 0.5 * torch.rand((num_experts, hidden_size), generator=gen)
            ).to(device=device, dtype=torch.float16)
        ),
    )
    experts = fused_moe.prepare_weights(plan=wp, weights=tw, device=device)
    exec_plan = fused_moe.plan_execution(
        experts=experts,
        capacity=ExecutionCapacity(max_tokens=m, top_k=top_k),
        routing=RoutingSpec(
            score_func="sigmoid",
            renormalize=True,
            routed_scaling_factor=1.0,
            logits_dtype=torch.float32,
            deterministic_output=False,
        ),
    )

    cfg_48 = MoeDecodeConfig(
        backend="w4a16",
        route_planner="internal",
        max_active_clusters=None,
        w4a16_route_mode="packed",
        w4a16_tile_config=(64, 128, 64, 128),
        w4a16_block_size_m=48,
        w4a16_pipeline_stages=3,
        w4a16_small_m_occupancy=1,
    )
    cfg_64 = replace(cfg_48, w4a16_block_size_m=64)
    states = [
        exec_plan._materialize(
            SimpleNamespace(config=dec_cfg), SimpleNamespace(ordinal=0)
        )
        for dec_cfg in (cfg_48, cfg_64)
    ]

    max_bytes = max(st.scratch.scratch_specs()[0].nbytes for st in states)
    shared_arena = torch.empty(max_bytes, dtype=torch.uint8, device=device)
    a = torch.randn((m, hidden_size), dtype=torch.bfloat16, device=device) * 0.25
    ids = torch.randint(0, num_experts, (m, top_k), dtype=torch.int32, device=device)
    weights = torch.full((m, top_k), 1.0 / top_k, dtype=torch.float32, device=device)
    outs = [
        torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
        for _ in states
    ]

    bindings = [
        st.bind(
            scratch=(shared_arena[: st.scratch.scratch_specs()[0].nbytes],),
            a=a,
            topk_weights=weights,
            topk_ids=ids,
            output=out,
        )
        for st, out in zip(states, outs, strict=True)
    ]
    assert (
        bindings[0].kernel_workspace.data_ptr()
        != bindings[1].kernel_workspace.data_ptr()
    )

    # Capture both candidates on the shared arena, dirty the arena with nonzero
    # bytes (simulating another candidate/layer writing over the lock offset),
    # and replay both graphs back-to-back without synchronizing between them.
    graphs = []
    for st, binding in zip(states, bindings, strict=True):
        st.run(binding)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            st.run(binding)
        graphs.append(graph)

    shared_arena.fill_(0xA5)
    for graph in graphs:
        graph.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(outs[0]).all()
    assert torch.isfinite(outs[1]).all()
    assert torch.allclose(outs[0], outs[1], atol=1e-2, rtol=1e-2)


def test_dense_route_and_paired_trellis_ignore_small_m_occupancy_env(monkeypatch):
    from b12x.moe._shared.kernels.w4a16.kernel.config import (
        _determine_blocks_per_sm,
        _select_tile_config,
        _shared_memory_footprint,
        _w4a16_pipeline_stages,
        _w4a16_small_m_double_occupancy,
    )
    from b12x.moe._shared.kernels.w4a16.kernel.gemm import W4A16GemmKernel

    monkeypatch.setenv("B12X_W4A16_SMALL_M_OCCUPANCY", "2")
    assert not _w4a16_small_m_double_occupancy(
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        uses_m_block_8=True,
        small_m_occupancy=None,
        dense_route_fast_path=True,
    )
    assert (
        _w4a16_pipeline_stages(
            weight_layout="trellis_t256",
            tile_n=128,
            tile_k=128,
            uses_m_block_8=True,
            scale_format="e4m3_k32",
            dense_route_fast_path=True,
        )
        == 4
    )

    assert (
        _determine_blocks_per_sm(
            problem_m=4,
            problem_n=1024,
            top_k=1,
            cta_threads=256,
            cta_m_blocks=1,
            tile_n=128,
            tile_k=128,
            uses_m_block_8=True,
            sms=48,
            max_shared_mem=101_376,
            scale_format="e4m3_k32",
            weight_layout="trellis_t256",
            weight_bits=3,
            dense_route_fast_path=True,
        )
        == 1
    )
    assert _shared_memory_footprint(
        cta_m_blocks=1,
        tile_n=128,
        tile_k=128,
        scale_format="e4m3_k32",
        weight_layout="trellis_t256",
        weight_bits=3,
        uses_m_block_8=True,
        dense_route_fast_path=True,
    ) == _shared_memory_footprint(
        cta_m_blocks=1,
        tile_n=128,
        tile_k=128,
        scale_format="e4m3_k32",
        weight_layout="trellis_t256",
        weight_bits=3,
        uses_m_block_8=True,
        pipeline_stages=4,
        small_m_occupancy=1,
        dense_route_fast_path=True,
    )
    _, _, _, dense_blocks = _select_tile_config(
        problem_m=4,
        problem_n=1024,
        problem_k=1024,
        top_k=1,
        moe_block_size=8,
        sms=48,
        max_shared_mem=101_376,
        scale_format="e4m3_k32",
        weight_layout="trellis_t256",
        weight_bits=3,
        dense_route_fast_path=True,
    )
    assert dense_blocks == 1

    dense_kernel = W4A16GemmKernel(
        size_m=4,
        size_n=1024,
        size_k=1024,
        num_experts=1,
        top_k=1,
        mul_topk_weights=False,
        tile_n=128,
        tile_k=128,
        moe_block_size=8,
        max_m_blocks=4,
        element_dtype="fp16",
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="trellis_t256_proj",
        trellis_bits=3,
        dense_route_fast_path=True,
        schedule_whole_tiles=True,
    )
    assert dense_kernel.stages == 4
    assert dense_kernel.blocks_per_sm == 1

    paired_kernel = W4A16GemmKernel(
        size_m=4,
        size_n=1024,
        size_k=256,
        num_experts=1,
        top_k=1,
        mul_topk_weights=False,
        tile_n=256,
        tile_k=64,
        moe_block_size=8,
        max_m_blocks=4,
        element_dtype="fp16",
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="trellis_t256_proj",
        trellis_bits=3,
        trellis_pair_kind="P24",
        trellis_rate_axis="k",
        schedule_whole_tiles=True,
    )
    assert paired_kernel.stages == 4
    assert paired_kernel.blocks_per_sm == 1
    with pytest.raises(ValueError, match="paired trellis_t256"):
        W4A16GemmKernel(
            size_m=4,
            size_n=1024,
            size_k=256,
            num_experts=1,
            top_k=1,
            mul_topk_weights=False,
            tile_n=256,
            tile_k=64,
            moe_block_size=8,
            max_m_blocks=4,
            element_dtype="fp16",
            weight_layout="trellis_t256",
            scale_format="e4m3_k32",
            w13_layout="trellis_t256_proj",
            trellis_bits=3,
            trellis_pair_kind="P24",
            trellis_rate_axis="k",
            small_m_occupancy=2,
            schedule_whole_tiles=True,
        )


def test_sm103_and_sm120_preserve_4_stage_trellis_m64():
    from b12x.moe._shared.kernels.w4a16.kernel.config import _w4a16_pipeline_stages

    assert (
        _w4a16_pipeline_stages(
            weight_layout="trellis_t256",
            tile_n=128,
            tile_k=64,
            uses_m_block_8=False,
            scale_format="e4m3_k32",
        )
        == 4
    )
    sm103 = DeviceIdentity(
        vendor="nvidia",
        product_name="NVIDIA B300",
        compute_capability=(10, 3),
        sm_count=160,
    )
    q = _trellis_query(num_tokens=4096, hidden_size=5120, intermediate_size=1152)
    for dev in (SM120, sm103):
        cfg = TUNING.default_config(q, dev)
        assert cfg.w4a16_tile_config is None
        assert cfg.w4a16_pipeline_stages is None


def test_resolve_uniform_trellis_launch_overrides_rejects_stages4_occ2():
    from types import SimpleNamespace
    from b12x.moe.fused_moe._impl import (
        MoeDecodeConfig,
        _resolve_uniform_trellis_launch_overrides,
    )

    weight_plan = SimpleNamespace(
        source_format="exl3",
        trellis_codebook="mul1",
        trellis_rate_granularity="uniform",
        trellis_pair_kinds=None,
        intermediate_hadamard=False,
        trellis_tile_config=None,
        trellis_projection_bits=None,
        trellis_tier_bits=None,
    )
    caps_conflict = SimpleNamespace(
        weight_plan=weight_plan,
        quant_mode="w4a16",
        w4a16_block_size_m=None,
        w4a16_small_m_occupancy=2,
        decode_config=MoeDecodeConfig(
            backend="w4a16",
            route_planner="internal",
            max_active_clusters=None,
            w4a16_pipeline_stages=3,
            w4a16_small_m_occupancy=1,
        ),
    )
    with pytest.raises(ValueError, match="w4a16_small_m_occupancy conflicts"):
        _resolve_uniform_trellis_launch_overrides(caps_conflict)

    caps = SimpleNamespace(
        weight_plan=weight_plan,
        quant_mode="w4a16",
        w4a16_block_size_m=None,
        w4a16_small_m_occupancy=2,
        decode_config=MoeDecodeConfig(
            backend="w4a16",
            route_planner="internal",
            max_active_clusters=None,
            w4a16_pipeline_stages=4,
            w4a16_small_m_occupancy=2,
        ),
    )
    with pytest.raises(ValueError, match="w4a16_pipeline_stages <= 3"):
        _resolve_uniform_trellis_launch_overrides(caps)


def test_validate_frozen_w4a16_launch_rejects_uniform_trellis_metadata_mismatch():
    from types import SimpleNamespace
    from b12x.moe.fused_moe._impl import (
        MoeDecodeConfig,
        _validate_frozen_w4a16_launch,
    )

    base_ws = SimpleNamespace(
        planned_token_counts=frozenset({8}),
        planned_apply_router_weight_on_input=False,
        planned_swiglu_limit=None,
        planned_swiglu_alpha=1.0,
        planned_swiglu_beta=0.0,
        planned_scale_format="e4m3_k32",
        intermediate_hadamard=False,
        trellis_pair_kinds=None,
        route_block_size_m=8,
        planned_pipeline_stages=3,
        planned_small_m_occupancy=2,
        planned_fused_moe_launches={
            ("trellis_t256", "e4m3_k32", 8, False): SimpleNamespace(
                tc_decode_fused_sum=True, prefill_fused_sum_fp32=False
            )
        },
        planned_topk_sum_launches={},
    )
    common = dict(
        apply_router_weight_on_input=False,
        swiglu_limit=None,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
    )
    matching_plan = SimpleNamespace(
        max_tokens_per_launch=8,
        decode_config=MoeDecodeConfig(
            backend="w4a16",
            route_planner="internal",
            max_active_clusters=None,
            w4a16_block_size_m=8,
            w4a16_pipeline_stages=3,
            w4a16_small_m_occupancy=2,
        ),
    )
    _validate_frozen_w4a16_launch(base_ws, plan=matching_plan, **common)

    for bad_cfg, pattern in (
        (
            MoeDecodeConfig(
                backend="w4a16",
                route_planner="internal",
                max_active_clusters=None,
                w4a16_block_size_m=16,
                w4a16_pipeline_stages=3,
                w4a16_small_m_occupancy=2,
            ),
            "route_block_size_m mismatch",
        ),
        (
            MoeDecodeConfig(
                backend="w4a16",
                route_planner="internal",
                max_active_clusters=None,
                w4a16_block_size_m=8,
                w4a16_pipeline_stages=4,
                w4a16_small_m_occupancy=2,
            ),
            "pipeline_stages mismatch",
        ),
        (
            MoeDecodeConfig(
                backend="w4a16",
                route_planner="internal",
                max_active_clusters=None,
                w4a16_block_size_m=8,
                w4a16_pipeline_stages=3,
                w4a16_small_m_occupancy=1,
            ),
            "small_m_occupancy mismatch",
        ),
    ):
        bad_plan = SimpleNamespace(max_tokens_per_launch=8, decode_config=bad_cfg)
        with pytest.raises(RuntimeError, match=pattern):
            _validate_frozen_w4a16_launch(base_ws, plan=bad_plan, **common)
