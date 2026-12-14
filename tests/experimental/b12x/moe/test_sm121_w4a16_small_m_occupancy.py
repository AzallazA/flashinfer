"""W4A16 small-M occupancy tuning, SM121 NVFP4+CSF defaults, and graph parity."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from b12x.loader._csf_blocks import export_csf_blocks
from b12x.moe import fused_moe as moe
from b12x.moe.fused_moe._tuning import MoeDecodeConfig, MoeDecodeQuery, TUNING
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
)
from b12x.testing.reference.helpers import require_b12x

SM103 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300")
SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")


def _w4a16_query(
    *,
    num_tokens: int = 4,
    num_experts: int = 288,
    hidden_size: int = 4096,
    intermediate_size: int = 1024,
    top_k: int = 8,
    activation: str = "silu",
    io_dtype: str = "bfloat16",
    csf_inline_scales: bool = True,
    a4_prefill: bool | None = False,
    w4a16_block_size_m: int | None = None,
    deterministic_output: bool = False,
    collect_activation_amax: bool = False,
    apply_router_weight_on_input: bool = False,
    autotune_effort: str = "default",
    controls: dict[str, object] | None = None,
) -> MoeDecodeQuery:
    base_controls: dict[str, object] = {
        "w4a16_small_m_occupancy": 1,
        "w4a16_small_m_occupancy_pinned": False,
        "w4a16_a4_prefill_enabled": bool(a4_prefill),
    }
    if controls:
        base_controls.update(controls)
    return MoeDecodeQuery(
        quant_mode="w4a16",
        quant_modes=("w4a16",),
        source_format="modelopt_nvfp4",
        activation=activation,
        io_dtype=io_dtype,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        num_tokens=num_tokens,
        routed_rows=num_tokens * top_k,
        route_num_experts=None,
        route_logits_dtype=None,
        apply_router_weight_on_input=apply_router_weight_on_input,
        collect_activation_amax=collect_activation_amax,
        deterministic_output=deterministic_output,
        swiglu_limit=10.0 if activation == "silu" else None,
        swiglu_alpha=None,
        swiglu_beta=None,
        w13_layout="w13",
        weight_layouts=("packed",),
        w4a16_weight_layout="packed",
        w4a16_scale_format="e4m3_k16",
        w4a16_block_size_m=w4a16_block_size_m,
        fast_math=True,
        numerical_recipe=None,
        controls=FrozenMapping(base_controls),
        csf_inline_scales=csf_inline_scales,
        a4_prefill=a4_prefill,
        autotune_effort=autotune_effort,
    )


def _assert_default_valid_and_reachable(
    query: MoeDecodeQuery, device: DeviceIdentity
) -> MoeDecodeConfig:
    TUNING.validate_query(query, device)
    cfg = TUNING.default_config(query, device)
    TUNING.validate_config(query, cfg, device)
    choices = [candidate for _, candidate in TUNING.choices(query, device)]
    assert cfg in choices
    return cfg


def test_config_round_trip_and_validation() -> None:
    query = _w4a16_query(num_tokens=4, csf_inline_scales=True)
    cfg = TUNING.default_config(query, SM121)
    payload = FrozenMapping(cfg.to_dict())
    assert MoeDecodeConfig.from_config(payload) == cfg

    # Backward-compatible decoding when w4a16_small_m_occupancy is absent.
    legacy_payload = dict(cfg.to_dict())
    legacy_payload.pop("w4a16_small_m_occupancy")
    decoded = MoeDecodeConfig.from_config(FrozenMapping(legacy_payload))
    assert decoded.w4a16_small_m_occupancy == 1

    with pytest.raises(ValueError, match="w4a16_small_m_occupancy"):
        MoeDecodeConfig.from_config(
            FrozenMapping({**cfg.to_dict(), "w4a16_small_m_occupancy": 3})
        )
    with pytest.raises(TypeError, match="w4a16_small_m_occupancy"):
        MoeDecodeConfig.from_config(
            FrozenMapping({**cfg.to_dict(), "w4a16_small_m_occupancy": True})
        )
    for bad_stage_kwargs in (
        {"w4a16_pipeline_stages": 4},
        {"w4a16_pipeline_stages": 3, "w4a16_fc1_pipeline_stages": 4},
    ):
        with pytest.raises(ValueError, match="at most 3 pipeline stages"):
            TUNING.validate_config(
                query,
                replace(
                    cfg,
                    w4a16_route_mode="packed",
                    w4a16_tile_config=(128, 64, 128, 64),
                    w4a16_block_size_m=8,
                    w4a16_small_m_occupancy=2,
                    **bad_stage_kwargs,
                ),
                SM121,
            )
    with pytest.raises(ValueError, match="packed NVFP4 W4A16 m8"):
        TUNING.validate_config(
            _w4a16_query(num_tokens=4096, a4_prefill=True),
            replace(cfg, w4a16_route_mode="packed", w4a16_small_m_occupancy=2),
            SM121,
        )


def test_query_control_validation_rejects_malformed_occupancy_controls() -> None:
    for bad_occ, exc_type in (
        (True, TypeError),
        ("2", TypeError),
        (2.0, TypeError),
        (0, ValueError),
        (3, ValueError),
    ):
        q = _w4a16_query(controls={"w4a16_small_m_occupancy": bad_occ})
        with pytest.raises(exc_type, match="w4a16_small_m_occupancy"):
            TUNING.validate_query(q, SM121)

    for bad_pinned in (1, "true", None):
        q = _w4a16_query(controls={"w4a16_small_m_occupancy_pinned": bad_pinned})
        with pytest.raises(TypeError, match="w4a16_small_m_occupancy_pinned"):
            TUNING.validate_query(q, SM121)


@pytest.mark.parametrize("device", [SM120, SM121])
def test_autotuner_exposes_both_occupancies_for_m8_w4a16(
    device: DeviceIdentity,
) -> None:
    query = _w4a16_query(num_tokens=4, csf_inline_scales=True)
    choices = [cfg for _, cfg in TUNING.choices(query, device)]
    assert {cfg.w4a16_small_m_occupancy for cfg in choices} == {1, 2}
    # Invalid m_block>8 or stages>3 combinations with occ=2 are excluded.
    for cfg in choices:
        if cfg.w4a16_small_m_occupancy == 2:
            assert cfg.w4a16_block_size_m in (None, 8)
            assert cfg.w4a16_pipeline_stages in (None, 2, 3)


def test_explicit_occupancy_pin_respected_in_default_and_search() -> None:
    q_pin1 = _w4a16_query(
        num_tokens=8,
        csf_inline_scales=True,
        controls={
            "w4a16_small_m_occupancy": 1,
            "w4a16_small_m_occupancy_pinned": True,
        },
    )
    cfg1 = _assert_default_valid_and_reachable(q_pin1, SM121)
    assert cfg1.w4a16_small_m_occupancy == 1
    assert cfg1.csf_inline_scales is False
    assert {c.w4a16_small_m_occupancy for _, c in TUNING.choices(q_pin1, SM121)} == {1}

    q_pin2 = _w4a16_query(
        num_tokens=8,
        csf_inline_scales=True,
        controls={
            "w4a16_small_m_occupancy": 2,
            "w4a16_small_m_occupancy_pinned": True,
        },
    )
    cfg2 = _assert_default_valid_and_reachable(q_pin2, SM120)
    assert cfg2.w4a16_small_m_occupancy == 2
    assert {c.w4a16_small_m_occupancy for _, c in TUNING.choices(q_pin2, SM120)} == {2}


def test_hybrid_a4_prefill_none_preserves_occ2_pin_and_search() -> None:
    # Hybrid plans (a4_prefill=None with w4a16_a4_prefill_enabled=True) still
    # compile W4A16 m8 decode kernels with small_m_occupancy while keeping
    # csf_inline_scales=False on SM121 because A4 prefill is active.
    q_hybrid_pin2 = _w4a16_query(
        num_tokens=4,
        csf_inline_scales=True,
        a4_prefill=None,
        controls={
            "w4a16_a4_prefill_enabled": True,
            "w4a16_small_m_occupancy": 2,
            "w4a16_small_m_occupancy_pinned": True,
        },
    )
    for dev in (SM120, SM121):
        cfg = _assert_default_valid_and_reachable(q_hybrid_pin2, dev)
        assert cfg.w4a16_small_m_occupancy == 2
        if dev == SM121:
            assert cfg.csf_inline_scales is False

    q_hybrid_unpinned = _w4a16_query(
        num_tokens=4,
        csf_inline_scales=True,
        a4_prefill=None,
        controls={"w4a16_a4_prefill_enabled": True},
    )
    choices = [cfg for _, cfg in TUNING.choices(q_hybrid_unpinned, SM121)]
    assert {cfg.w4a16_small_m_occupancy for cfg in choices} == {1, 2}


def test_bucketed_token_capacity_straddling_m8_to_m16_is_ineligible() -> None:
    # num_tokens=24, num_experts=32, top_k=8 has unbucketed 24*8/32 = 6.0 (< 7.2),
    # but route_pack_token_capacity buckets 24 -> 32 (32*8/32 = 8.0 >= 7.2 -> m16).
    q_m16 = _w4a16_query(
        num_tokens=24,
        num_experts=32,
        hidden_size=4096,
        intermediate_size=1024,
        top_k=8,
        csf_inline_scales=True,
        a4_prefill=False,
    )
    cfg = _assert_default_valid_and_reachable(q_m16, SM121)
    assert cfg.w4a16_small_m_occupancy == 1
    assert cfg.csf_inline_scales is False
    # For w4a16_block_size_m=None, autotuner must not emit duplicate occ=2 candidates.
    none_block_choices = [
        c for _, c in TUNING.choices(q_m16, SM121) if c.w4a16_block_size_m is None
    ]
    assert {c.w4a16_small_m_occupancy for c in none_block_choices} == {1}


def test_route_num_experts_zero_falls_back_to_num_experts() -> None:
    # ExecutionCapacity uses route_num_experts=0 as an unmapped sentinel.
    q = replace(
        _w4a16_query(
            num_tokens=4,
            num_experts=288,
            hidden_size=4096,
            intermediate_size=1024,
            top_k=8,
            csf_inline_scales=True,
            a4_prefill=False,
        ),
        route_num_experts=0,
    )
    cfg = _assert_default_valid_and_reachable(q, SM121)
    assert cfg.w4a16_small_m_occupancy == 2
    assert cfg.csf_inline_scales is True


@pytest.mark.parametrize("num_tokens", [2, 4, 8, 16, 32])
def test_sm121_csf_defaults_glm53_and_dsv41(num_tokens: int) -> None:
    for hidden, experts in ((4096, 288), (7168, 256)):
        q = _w4a16_query(
            num_tokens=num_tokens,
            num_experts=experts,
            hidden_size=hidden,
            intermediate_size=1024,
            top_k=8,
            csf_inline_scales=True,
            a4_prefill=False,
        )
        cfg = _assert_default_valid_and_reachable(q, SM121)
        assert cfg.w4a16_small_m_occupancy == 2
        assert cfg.csf_inline_scales is True

        # SM120 default occupancy remains 1 and inline threshold remains >=16.
        cfg_120 = _assert_default_valid_and_reachable(q, SM120)
        assert cfg_120.w4a16_small_m_occupancy == 1
        assert cfg_120.csf_inline_scales is (num_tokens >= 16)


def test_sm121_narrow_expert_and_a4_prefill_boundaries() -> None:
    # Narrow experts (Qwen4-35B-A3B: H=2048, I=512, E=128) use occ=2 at M=1,2,
    # with inline CSF enabled when CSF scale planes are present (I >= 256).
    for csf in (False, True):
        for m in (1, 2):
            q = _w4a16_query(
                num_tokens=m,
                num_experts=128,
                hidden_size=2048,
                intermediate_size=512,
                top_k=8,
                csf_inline_scales=csf,
                a4_prefill=False,
            )
            cfg = _assert_default_valid_and_reachable(q, SM121)
            assert cfg.w4a16_small_m_occupancy == 2
            assert cfg.csf_inline_scales is csf

    for m in (8, 16, 32):
        q = _w4a16_query(
            num_tokens=m,
            num_experts=128,
            hidden_size=2048,
            intermediate_size=512,
            top_k=8,
            csf_inline_scales=True,
            a4_prefill=False,
        )
        cfg = _assert_default_valid_and_reachable(q, SM121)
        assert cfg.w4a16_small_m_occupancy == 2
        assert cfg.csf_inline_scales is True

    # A4 prefill keeps occ=1 on SM121 and uses inline CSF through 128 routed
    # rows/expert (M=1024, E=288, k=8 -> 28.4 r/e; M=4608 -> 128.0 r/e),
    # reverting to expanded scales above 128 routed rows/expert (M=4609).
    for m_a4 in (1024, 4608):
        q_a4 = _w4a16_query(num_tokens=m_a4, csf_inline_scales=True, a4_prefill=True)
        cfg_a4 = _assert_default_valid_and_reachable(q_a4, SM121)
        assert cfg_a4.w4a16_small_m_occupancy == 1
        assert cfg_a4.csf_inline_scales is True

    q_a4_over = _w4a16_query(num_tokens=4609, csf_inline_scales=True, a4_prefill=True)
    cfg_a4_over = _assert_default_valid_and_reachable(q_a4_over, SM121)
    assert cfg_a4_over.w4a16_small_m_occupancy == 1
    assert cfg_a4_over.csf_inline_scales is False


def _compress_fixture(
    swizzled: torch.Tensor, rows: int, columns: int
) -> moe.CsfBlockPlanes:
    e = swizzled.shape[0]
    logical = swizzled.view(torch.uint8).reshape(e, rows // 128, columns // 4, 32, 4, 4)
    logical = logical.permute(0, 1, 4, 3, 2, 5).contiguous().reshape(e, rows, columns)
    fixed, exceptions = [], []
    for source in logical.cpu().numpy():
        base = np.minimum(source.min(axis=1), 240).astype(np.uint8)
        offsets = source.astype(np.int16) - base[:, None]
        outside = offsets > 15
        offsets[outside] = 0
        offsets = offsets.astype(np.uint8)
        packed = offsets[:, ::2] | (offsets[:, 1::2] << 4)
        fixed.append(
            np.concatenate((base.reshape(-1, 16), packed.reshape(rows // 16, -1)), 1)
        )
        pos = np.flatnonzero(outside).astype(np.uint32)
        exceptions.append(pos | (source.ravel()[pos].astype(np.uint32) << 24))
    return moe.CsfBlockPlanes(
        tuple(
            export_csf_blocks(f, x, rows=rows, columns=columns, quantization="nvfp4")
            for f, x in zip(fixed, exceptions, strict=True)
        )
    )


@pytest.mark.parametrize("num_tokens", [2, 4, 8])
def test_w4a16_small_m_occupancy_tuning_config_cuda_graph_parity(
    num_tokens: int,
) -> None:
    device = require_b12x()
    e, h, inter, topk = 32, 4096, 512, 8
    rng = np.random.default_rng(7 + num_tokens)
    gen = torch.Generator(device=device).manual_seed(7 + num_tokens)

    w13 = torch.randint(
        0, 256, (e, 2 * inter, h // 2), dtype=torch.uint8, device=device, generator=gen
    )
    w2 = torch.randint(
        0, 256, (e, h, inter // 2), dtype=torch.uint8, device=device, generator=gen
    )

    def make_scales(rows: int, cols: int) -> torch.Tensor:
        base = rng.integers(0x28, 0x48, size=(e, rows, 1))
        raw = (base + rng.integers(0, 14, size=(e, rows, cols))).astype(np.uint8)
        return torch.from_numpy(raw).to(device).view(torch.float8_e4m3fn)

    s13 = make_scales(2 * inter, h // 16)
    s2 = make_scales(h, inter // 16)
    g13 = torch.ones(e, device=device, dtype=torch.float32) * 0.02
    g2 = torch.ones(e, device=device, dtype=torch.float32) * 0.02
    a1g = torch.ones(e, device=device, dtype=torch.float32) * 0.5
    a2g = torch.ones(e, device=device, dtype=torch.float32) * 0.5

    wplan = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=moe.ActivationSpec(
            mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=inter),
    )
    csf_weights = moe.Nvfp4CsfWeights(
        packed=moe.PackedWeights(
            w13=w13,
            w2=w2,
            w13_block_scales=torch.empty_like(s13),
            w2_block_scales=torch.empty_like(s2),
            w13_global_scales=g13,
            w2_global_scales=g2,
            input_scale=a1g,
            intermediate_scale=a2g,
            immutable_input_scales=True,
        ),
        w13_scales=_compress_fixture(s13, 2 * inter, h // 16),
        w2_scales=_compress_fixture(s2, h, inter // 16),
    )
    experts = moe.prepare_weights(plan=wplan, weights=csf_weights)

    x = torch.randn((num_tokens, h), device=device, dtype=torch.bfloat16) * 0.25
    ids = torch.stack(
        [
            torch.randperm(e, generator=gen, device=device)[:topk]
            for _ in range(num_tokens)
        ]
    ).to(torch.int32)
    weights = torch.softmax(
        torch.randn((num_tokens, topk), device=device, generator=gen), dim=-1
    ).to(torch.float32)
    cap = moe.ExecutionCapacity(max_tokens=num_tokens, top_k=topk)

    def run_graph(
        override: MoeDecodeConfig | None,
    ) -> tuple[torch.Tensor, MoeDecodeConfig, int]:
        xp = moe.plan_execution(
            experts=experts,
            capacity=cap,
            invocation={"fast_math": True, "a4_prefill": False},
            override=override,
        )
        blocks_holder = [1]

        def prep(state):
            sc = tuple(
                torch.empty(s.shape, dtype=s.dtype, device=device)
                for s in state.scratch.scratch_specs()
            )
            out = torch.empty_like(x)
            bd = state.bind(
                a=x,
                topk_ids=ids,
                topk_weights=weights,
                output=out,
                scratch=sc,
                input_scales_static=True,
            )
            blocks_holder[0] = int(bd.fused_launch.blocks_per_sm)
            return PreparedCall(run=lambda: state.run(bd), output=out, owners=(sc, bd))

        with PreparationSession(
            device=device, autotune=False, compile_workers=1
        ) as sess:
            sess.prepare((xp.request(name="moe", prepare_call=prep),))
            call = prep(xp.prepared.state)
            sel = xp.prepared.selection.config
            call.run()
            torch.cuda.synchronize(device)
            g = torch.cuda.CUDAGraph()
            try:
                with sess.capture(), torch.cuda.graph(g):
                    call.run()
                sess.freeze()
                call.output.zero_()
                g.replay()
                torch.cuda.synchronize(device)
                return call.output.clone(), sel, blocks_holder[0]
            finally:
                g.reset()

    out_def, sel_def, bps_def = run_graph(None)
    occ2_cfg = replace(sel_def, w4a16_small_m_occupancy=2, csf_inline_scales=True)
    ref_cfg = replace(sel_def, w4a16_small_m_occupancy=1, csf_inline_scales=False)
    if torch.cuda.get_device_capability(device) == (12, 1):
        assert sel_def == occ2_cfg
        out_occ2, bps_occ2 = out_def, bps_def
    else:
        out_occ2, _, bps_occ2 = run_graph(occ2_cfg)
    out_ref, _, bps_ref = run_graph(ref_cfg)

    if bps_occ2 == bps_ref:
        torch.testing.assert_close(out_occ2, out_ref, rtol=0.0, atol=0.0)
    else:
        # When occ=2 doubles grid_x, split-K partitioning changes FP32 K-slice
        # associativity before 7-bit BF16 rounding (<= 1 BF16 ULP).
        o2_f32 = out_occ2.float()
        ref_f32 = out_ref.float()
        diff = (o2_f32 - ref_f32).abs()
        differ_frac = float((out_occ2 != out_ref).sum().item()) / float(out_ref.numel())
        rel_l2 = float(diff.norm().item()) / max(float(ref_f32.norm().item()), 1e-12)
        cos = float(
            torch.nn.functional.cosine_similarity(
                ref_f32.reshape(1, -1), o2_f32.reshape(1, -1)
            ).item()
        )
        assert differ_frac <= 0.01, f"M={num_tokens}: differ_frac={differ_frac:.4f}"
        assert rel_l2 <= 1e-3, f"M={num_tokens}: rel_l2={rel_l2:.3e}"
        assert cos >= 0.99999, f"M={num_tokens}: cos={cos:.8f}"


def test_sm121_csf_small_m_band_extended_bounds_and_arch_isolation() -> None:
    # Measured SM121 NVFP4+CSF decode wins across H=2048..7168, I=320..2048
    # (M=1..32) and I=256 (M=4..32).
    promoted_cases = (
        (512, 2560, 640, 10, (1, 2, 3, 4, 6, 8, 16, 32)),
        (512, 2560, 320, 10, (1, 2, 3, 4, 6, 8, 16, 32)),
        (256, 2176, 320, 8, (1, 2, 3)),
        (256, 2048, 256, 8, (4, 6, 8, 16, 32)),
        (256, 2048, 512, 8, (1, 2, 4, 6, 8, 16, 32)),
        (256, 4096, 1024, 8, (1,)),
        (384, 5120, 1152, 6, (1,)),
        (256, 7168, 1024, 8, (1,)),
        (128, 7168, 2048, 8, (1,)),
    )
    for experts, hidden, inter, topk, ms in promoted_cases:
        for m in ms:
            q = _w4a16_query(
                num_tokens=m,
                num_experts=experts,
                hidden_size=hidden,
                intermediate_size=inter,
                top_k=topk,
                csf_inline_scales=True,
                a4_prefill=False,
            )
            cfg = _assert_default_valid_and_reachable(q, SM121)
            assert cfg.w4a16_small_m_occupancy == 2
            assert cfg.csf_inline_scales is True

            # Verify effort="off" singleton stays legal.
            q_off = replace(q, autotune_effort="off")
            off_choices = [c for _, c in TUNING.choices(q_off, SM121)]
            assert off_choices == [cfg]

            # SM120, SM103, and device=None defaults stay unchanged.
            for other_dev in (SM120, SM103):
                cfg_other = _assert_default_valid_and_reachable(q, other_dev)
                assert cfg_other.w4a16_small_m_occupancy == 1
                assert cfg_other.w4a16_tile_config is None
                assert cfg_other.csf_inline_scales is (other_dev == SM120 and m >= 16)
            if m != 8:
                cfg_none = TUNING.default_config(q, None)
                TUNING.validate_config(q, cfg_none, None)
                assert cfg_none.w4a16_small_m_occupancy == 1
                assert cfg_none.w4a16_tile_config is None
                assert cfg_none.csf_inline_scales is False

    # Measured regression and outside-bound exclusions stay expanded on SM121.
    excluded_cases = (
        (256, 2048, 128, 8, 1, "bfloat16"),
        (256, 2048, 128, 8, 2, "bfloat16"),
        (256, 2048, 128, 8, 4, "bfloat16"),
        (256, 2048, 128, 8, 6, "bfloat16"),
        (256, 2048, 256, 8, 1, "bfloat16"),
        (256, 2048, 256, 8, 2, "bfloat16"),
        (512, 2560, 192, 10, 1, "bfloat16"),
        (512, 2560, 192, 10, 2, "bfloat16"),
        (512, 2560, 192, 10, 4, "bfloat16"),
        (512, 2560, 192, 10, 6, "bfloat16"),
        (256, 2048, 192, 8, 4, "bfloat16"),
        (256, 1920, 512, 8, 4, "bfloat16"),
        (256, 7296, 1024, 8, 1, "bfloat16"),
        (128, 7168, 2176, 8, 1, "bfloat16"),
        (512, 2560, 640, 10, 4, "float16"),
    )
    for experts, hidden, inter, topk, m, io_dtype in excluded_cases:
        q = _w4a16_query(
            num_tokens=m,
            num_experts=experts,
            hidden_size=hidden,
            intermediate_size=inter,
            top_k=topk,
            io_dtype=io_dtype,
            csf_inline_scales=True,
            a4_prefill=False,
        )
        cfg = _assert_default_valid_and_reachable(q, SM121)
        assert cfg.csf_inline_scales is False


def test_sm121_w4a16_t256_m8_band_exact_bounds_and_fuzz() -> None:
    # Half-tile I % 128 == 64 (320..704, M=4..32) and narrow I == 256 (M=16..32)
    # promote to packed (128, 128, 64, 256) m8 3-stage occ=2 on SM121.
    promoted = (
        (256, 2048, 320, 8, (4, 8, 16, 32)),
        (512, 2560, 320, 10, (4, 6, 8, 16, 32)),
        (256, 2560, 448, 8, (4, 6, 8, 16, 32)),
        (256, 4096, 576, 8, (4, 8, 16, 32)),
        (256, 4096, 704, 8, (4, 8, 16, 32)),
        (256, 2048, 256, 8, (16, 32)),
        (512, 2560, 256, 10, (16, 32)),
        (256, 4096, 256, 8, (16, 32)),
    )
    for experts, hidden, inter, topk, ms in promoted:
        for csf in (False, True):
            for m in ms:
                q = _w4a16_query(
                    num_tokens=m,
                    num_experts=experts,
                    hidden_size=hidden,
                    intermediate_size=inter,
                    top_k=topk,
                    csf_inline_scales=csf,
                    a4_prefill=False,
                )
                cfg = _assert_default_valid_and_reachable(q, SM121)
                assert cfg.w4a16_route_mode == "packed"
                assert cfg.w4a16_tile_config == (128, 128, 64, 256)
                assert cfg.w4a16_block_size_m == 8
                assert cfg.w4a16_pipeline_stages == 3
                assert cfg.w4a16_small_m_occupancy == 2
                assert cfg.csf_inline_scales is csf

                q_off = replace(q, autotune_effort="off")
                assert [c for _, c in TUNING.choices(q_off, SM121)] == [cfg]

                # Other architectures keep default tile_config=None and occ=1.
                for other_dev in (SM120, SM103):
                    cfg_other = _assert_default_valid_and_reachable(q, other_dev)
                    assert cfg_other.w4a16_tile_config is None
                    assert cfg_other.w4a16_small_m_occupancy == 1
                if m != 8:
                    cfg_none = TUNING.default_config(q, None)
                    TUNING.validate_config(q, cfg_none, None)
                    assert cfg_none.w4a16_tile_config is None
                    assert cfg_none.w4a16_small_m_occupancy == 1

    # Outside-bound shapes and flags must not promote to explicit T256 tiles.
    not_promoted = (
        dict(
            num_experts=512,
            hidden_size=2560,
            intermediate_size=320,
            top_k=10,
            num_tokens=1,
        ),
        dict(
            num_experts=512,
            hidden_size=2560,
            intermediate_size=320,
            top_k=10,
            num_tokens=2,
        ),
        dict(
            num_experts=512,
            hidden_size=2560,
            intermediate_size=320,
            top_k=10,
            num_tokens=33,
        ),
        dict(
            num_experts=512,
            hidden_size=2560,
            intermediate_size=192,
            top_k=10,
            num_tokens=4,
        ),
        dict(
            num_experts=512,
            hidden_size=2560,
            intermediate_size=192,
            top_k=10,
            num_tokens=8,
        ),
        dict(
            num_experts=256,
            hidden_size=2048,
            intermediate_size=192,
            top_k=8,
            num_tokens=8,
        ),
        dict(
            num_experts=512,
            hidden_size=2560,
            intermediate_size=320,
            top_k=10,
            num_tokens=3,
        ),
        dict(
            num_experts=256,
            hidden_size=2048,
            intermediate_size=256,
            top_k=8,
            num_tokens=8,
        ),
        dict(
            num_experts=256,
            hidden_size=2048,
            intermediate_size=512,
            top_k=8,
            num_tokens=16,
        ),
        dict(
            num_experts=256,
            hidden_size=4096,
            intermediate_size=832,
            top_k=8,
            num_tokens=8,
        ),
        dict(
            num_experts=256,
            hidden_size=2176,
            intermediate_size=320,
            top_k=8,
            num_tokens=8,
        ),
        dict(
            num_experts=256,
            hidden_size=4352,
            intermediate_size=320,
            top_k=8,
            num_tokens=8,
        ),
        dict(
            num_experts=512,
            hidden_size=2560,
            intermediate_size=320,
            top_k=10,
            num_tokens=8,
            activation="relu2",
        ),
        dict(
            num_experts=512,
            hidden_size=2560,
            intermediate_size=320,
            top_k=10,
            num_tokens=8,
            io_dtype="float16",
        ),
        dict(
            num_experts=512,
            hidden_size=2560,
            intermediate_size=320,
            top_k=10,
            num_tokens=8,
            w4a16_block_size_m=16,
        ),
        dict(
            num_experts=512,
            hidden_size=2560,
            intermediate_size=320,
            top_k=10,
            num_tokens=8,
            a4_prefill=True,
        ),
        dict(
            num_experts=512,
            hidden_size=2560,
            intermediate_size=320,
            top_k=10,
            num_tokens=8,
            a4_prefill=None,
            controls={"w4a16_a4_prefill_enabled": True},
        ),
        dict(
            num_experts=512,
            hidden_size=2560,
            intermediate_size=320,
            top_k=10,
            num_tokens=8,
            controls={
                "w4a16_small_m_occupancy": 1,
                "w4a16_small_m_occupancy_pinned": True,
            },
        ),
        dict(
            num_experts=512,
            hidden_size=2560,
            intermediate_size=320,
            top_k=10,
            num_tokens=8,
            controls={
                "w4a16_small_m_occupancy": 2,
                "w4a16_small_m_occupancy_pinned": True,
            },
        ),
    )
    for kwargs in not_promoted:
        q = _w4a16_query(csf_inline_scales=False, **kwargs)
        cfg = _assert_default_valid_and_reachable(q, SM121)
        assert cfg.w4a16_tile_config is None

    # Fuzz control-flag combinations across gated activations and effort levels.
    for activation in ("silu", "geglu", "swigluoai_uninterleave"):
        for det, amax, rw_in in (
            (False, False, False),
            (True, False, False),
            (False, True, False),
            (False, False, True),
        ):
            for effort in ("off", "default"):
                q = _w4a16_query(
                    num_tokens=8,
                    num_experts=512,
                    hidden_size=2560,
                    intermediate_size=320,
                    top_k=10,
                    activation=activation,
                    csf_inline_scales=False,
                    a4_prefill=False,
                    deterministic_output=det,
                    collect_activation_amax=amax,
                    apply_router_weight_on_input=rw_in,
                    autotune_effort=effort,
                )
                cfg = _assert_default_valid_and_reachable(q, SM121)
                assert cfg.w4a16_tile_config == (128, 128, 64, 256)
                assert cfg.w4a16_small_m_occupancy == 2

    # Explicit w4a16_block_size_m=8 on high-density small-E stays valid and reachable.
    for csf in (False, True):
        q_dense = _w4a16_query(
            num_tokens=32,
            num_experts=8,
            hidden_size=2560,
            intermediate_size=320,
            top_k=8,
            csf_inline_scales=csf,
            a4_prefill=False,
            w4a16_block_size_m=8,
        )
        cfg_dense = _assert_default_valid_and_reachable(q_dense, SM121)
        assert cfg_dense.w4a16_tile_config == (128, 128, 64, 256)
        assert cfg_dense.w4a16_small_m_occupancy == 2
        assert cfg_dense.csf_inline_scales is False


@pytest.mark.parametrize(
    ("hidden", "inter", "num_tokens", "use_csf"),
    [
        (2560, 320, 4, False),
        (2560, 320, 4, True),
        (2560, 320, 6, True),
        (2560, 320, 8, True),
        (2048, 256, 16, False),
    ],
)
def test_sm121_w4a16_t256_m8_default_cuda_graph_parity(
    hidden: int,
    inter: int,
    num_tokens: int,
    use_csf: bool,
) -> None:
    device = require_b12x()
    e, topk = 64, 8
    rng = np.random.default_rng(19 + num_tokens + inter)
    gen = torch.Generator(device=device).manual_seed(19 + num_tokens + inter)

    w13 = torch.randint(
        0,
        256,
        (e, 2 * inter, hidden // 2),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    w2 = torch.randint(
        0, 256, (e, hidden, inter // 2), dtype=torch.uint8, device=device, generator=gen
    )

    def make_scales(rows: int, cols: int) -> torch.Tensor:
        base = rng.integers(0x28, 0x48, size=(e, rows, 1))
        raw = (base + rng.integers(0, 14, size=(e, rows, cols))).astype(np.uint8)
        return torch.from_numpy(raw).to(device).view(torch.float8_e4m3fn)

    s13 = make_scales(2 * inter, hidden // 16)
    s2 = make_scales(hidden, inter // 16)
    g13 = torch.ones(e, device=device, dtype=torch.float32) * 0.02
    g2 = torch.ones(e, device=device, dtype=torch.float32) * 0.02
    a1g = torch.ones(e, device=device, dtype=torch.float32) * 0.5
    a2g = torch.ones(e, device=device, dtype=torch.float32) * 0.5

    wplan = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=moe.ActivationSpec(
            mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(
            num_experts=e, hidden_size=hidden, intermediate_size=inter
        ),
    )
    packed = moe.PackedWeights(
        w13=w13,
        w2=w2,
        w13_block_scales=torch.empty_like(s13) if use_csf else s13,
        w2_block_scales=torch.empty_like(s2) if use_csf else s2,
        w13_global_scales=g13,
        w2_global_scales=g2,
        input_scale=a1g,
        intermediate_scale=a2g,
        immutable_input_scales=True,
    )
    weights = (
        moe.Nvfp4CsfWeights(
            packed=packed,
            w13_scales=_compress_fixture(s13, 2 * inter, hidden // 16),
            w2_scales=_compress_fixture(s2, hidden, inter // 16),
        )
        if use_csf
        else packed
    )
    experts = moe.prepare_weights(plan=wplan, weights=weights)

    x = torch.randn((num_tokens, hidden), device=device, dtype=torch.bfloat16) * 0.25
    ids = torch.stack(
        [
            torch.randperm(e, generator=gen, device=device)[:topk]
            for _ in range(num_tokens)
        ]
    ).to(torch.int32)
    route_weights = torch.softmax(
        torch.randn((num_tokens, topk), device=device, generator=gen), dim=-1
    ).to(torch.float32)
    cap = moe.ExecutionCapacity(max_tokens=num_tokens, top_k=topk)

    def run_graph(
        override: MoeDecodeConfig | None,
    ) -> tuple[torch.Tensor, MoeDecodeConfig, tuple[int, int, int, int], int]:
        xp = moe.plan_execution(
            experts=experts,
            capacity=cap,
            invocation={"fast_math": True, "a4_prefill": False},
            override=override,
        )
        meta: dict[str, object] = {}

        def prep(state):
            sc = tuple(
                torch.empty(s.shape, dtype=s.dtype, device=device)
                for s in state.scratch.scratch_specs()
            )
            out = torch.full_like(x, float("nan"))
            bd = state.bind(
                a=x,
                topk_ids=ids,
                topk_weights=route_weights,
                output=out,
                scratch=sc,
                input_scales_static=True,
            )
            fl = bd.fused_launch
            meta["tile"] = (
                int(fl.fc1_tile_k),
                int(fl.fc1_tile_n),
                int(fl.fc2_tile_k),
                int(fl.fc2_tile_n),
            )
            meta["bps"] = int(fl.blocks_per_sm)
            return PreparedCall(run=lambda: state.run(bd), output=out, owners=(sc, bd))

        with PreparationSession(
            device=device, autotune=False, compile_workers=1
        ) as sess:
            sess.prepare((xp.request(name="moe", prepare_call=prep),))
            call = prep(xp.prepared.state)
            sel = xp.prepared.selection.config
            call.run()
            torch.cuda.synchronize(device)
            g = torch.cuda.CUDAGraph()
            try:
                with sess.capture(), torch.cuda.graph(g):
                    call.run()
                sess.freeze()
                call.output.fill_(float("nan"))
                g.replay()
                torch.cuda.synchronize(device)
                return call.output.clone(), sel, meta["tile"], meta["bps"]
            finally:
                g.reset()

    out_def, sel_def, tile_def, bps_def = run_graph(None)
    t256_cfg = replace(
        sel_def,
        w4a16_route_mode="packed",
        w4a16_tile_config=(128, 128, 64, 256),
        w4a16_block_size_m=8,
        w4a16_pipeline_stages=3,
        w4a16_small_m_occupancy=2,
        csf_inline_scales=use_csf,
    )
    # Compare against the pre-promotion base default (direct routing for
    # M <= 6, packed routing for M > 6, with occ=2 + inline CSF for M >= 8
    # CSF workloads).
    base_route_mode = "direct" if num_tokens <= 6 else "packed"
    base_occ = 2 if (use_csf and num_tokens >= 8) else 1
    base_inline = bool(use_csf and num_tokens >= 8)
    ref_cfg = replace(
        sel_def,
        w4a16_route_mode=base_route_mode,
        w4a16_tile_config=None,
        w4a16_block_size_m=None,
        w4a16_pipeline_stages=None,
        w4a16_small_m_occupancy=base_occ,
        csf_inline_scales=base_inline,
    )
    if torch.cuda.get_device_capability(device) == (12, 1):
        assert sel_def == t256_cfg
        assert tile_def == (128, 128, 64, 256)
        assert bps_def == 2
        out_t256 = out_def
    else:
        out_t256, _, tile_t256, bps_t256 = run_graph(t256_cfg)
        assert tile_t256 == (128, 128, 64, 256)
        assert bps_t256 == 2
    out_ref, _, _, _ = run_graph(ref_cfg)

    assert torch.isfinite(out_t256).all()
    assert torch.isfinite(out_ref).all()
    diff = (out_t256.float() - out_ref.float()).abs()
    rel_l2 = float(diff.norm().item()) / max(
        float(out_ref.float().norm().item()), 1e-12
    )
    assert rel_l2 < 1e-3, (
        f"unexpected drift between T256 occ=2 and baseline: rel_l2={rel_l2}"
    )
