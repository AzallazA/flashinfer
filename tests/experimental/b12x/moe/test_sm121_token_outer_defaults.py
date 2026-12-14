"""SM121 default-configuration tests for token-scaled NVFP4 MoE (_token_outer)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x.moe.fused_moe._token_outer import Config, Query, TUNING
from b12x.preparation import DeviceIdentity
from b12x.testing.reference.helpers import require_b12x

_SM121 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 1),
    sm_count=48,
    product_name="NVIDIA GB10",
)
_SM120 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 0),
    sm_count=170,
    product_name="NVIDIA RTX 5090",
)
_SM103 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(10, 3),
    sm_count=148,
    product_name="NVIDIA B300",
)
_SM89 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(8, 9),
    sm_count=128,
    product_name="NVIDIA RTX 4090",
)


def _query(
    *,
    tokens: int = 32,
    top_k: int = 8,
    experts: int = 128,
    hidden: int = 6144,
    intermediate: int = 768,
    dtype: str = "bfloat16",
    activation: str = "swigluoai_uninterleave",
    compressed_scales: bool = False,
    route_experts: int = 0,
    output_layout: str = "token",
) -> Query:
    return Query(
        tokens=tokens,
        top_k=top_k,
        experts=experts,
        hidden=hidden,
        intermediate=intermediate,
        dtype=dtype,
        activation=activation,
        gate_first=True,
        limit=7.0 if activation == "swigluoai_uninterleave" else None,
        alpha=1.702 if activation == "swigluoai_uninterleave" else 1.0,
        beta=1.0 if activation == "swigluoai_uninterleave" else 0.0,
        clamp_after=False,
        compressed_scales=compressed_scales,
        route_experts=route_experts,
        output_layout=output_layout,
    )


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        # Decode (1 <= M <= 16) uses block_m=16, block_n=128, block_k=256, warps=4.
        (
            {
                "tokens": 1,
                "top_k": 8,
                "experts": 128,
                "hidden": 6144,
                "intermediate": 768,
            },
            Config(16, 128, 256, 4, False, False),
        ),
        (
            {
                "tokens": 8,
                "top_k": 8,
                "experts": 128,
                "hidden": 6144,
                "intermediate": 768,
            },
            Config(16, 128, 256, 4, False, False),
        ),
        (
            {
                "tokens": 16,
                "top_k": 8,
                "experts": 128,
                "hidden": 6144,
                "intermediate": 768,
            },
            Config(16, 128, 256, 4, False, False),
        ),
        # Lower admitted boundary: H=2048, I=256, top_k=8 -> 8 * (256 // 128) = 16.
        (
            {
                "tokens": 1,
                "top_k": 8,
                "experts": 64,
                "hidden": 2048,
                "intermediate": 256,
            },
            Config(16, 128, 256, 4, False, False),
        ),
        # Lower admitted boundary: H=2048, I=512, top_k=4 -> 4 * (512 // 128) = 16.
        (
            {
                "tokens": 1,
                "top_k": 4,
                "experts": 16,
                "hidden": 2048,
                "intermediate": 512,
            },
            Config(16, 128, 256, 4, False, False),
        ),
        # Batch/prefill (17 <= M <= 8192) promotes block_m to 32.
        (
            {
                "tokens": 17,
                "top_k": 8,
                "experts": 128,
                "hidden": 6144,
                "intermediate": 768,
            },
            Config(32, 128, 256, 4, False, False),
        ),
        (
            {
                "tokens": 256,
                "top_k": 8,
                "experts": 128,
                "hidden": 6144,
                "intermediate": 384,
            },
            Config(32, 128, 256, 4, False, False),
        ),
        (
            {
                "tokens": 2048,
                "top_k": 8,
                "experts": 256,
                "hidden": 4096,
                "intermediate": 1536,
            },
            Config(32, 128, 256, 4, False, False),
        ),
        (
            {
                "tokens": 8192,
                "top_k": 8,
                "experts": 128,
                "hidden": 6144,
                "intermediate": 768,
            },
            Config(32, 128, 256, 4, False, False),
        ),
        # Orthogonal variants preserve fusion defaults (False, False) and promote tiles.
        (
            {
                "tokens": 32,
                "top_k": 8,
                "experts": 128,
                "hidden": 6144,
                "intermediate": 768,
                "output_layout": "routes",
                "compressed_scales": True,
                "route_experts": 128,
                "dtype": "float16",
                "activation": "silu",
            },
            Config(32, 128, 256, 4, False, False),
        ),
    ],
)
def test_sm121_admitted_token_outer_defaults(kwargs, expected) -> None:
    query = _query(**kwargs)
    cfg = TUNING.default_config(query, _SM121)
    assert cfg == expected
    TUNING.validate_config(query, cfg, _SM121)
    assert cfg in tuple(c for _, c in TUNING.eligible_plan(query, _SM121).candidates)


@pytest.mark.parametrize(
    "kwargs",
    [
        # Above measured token ceiling.
        {
            "tokens": 8193,
            "top_k": 8,
            "experts": 128,
            "hidden": 6144,
            "intermediate": 768,
        },
        # Below hidden threshold.
        {"tokens": 32, "top_k": 8, "experts": 128, "hidden": 1920, "intermediate": 768},
        # Below intermediate threshold (BK=256 pads K=128).
        {"tokens": 32, "top_k": 8, "experts": 128, "hidden": 6144, "intermediate": 128},
        # Fewer than 16 N-tiles per active token wave.
        {"tokens": 1, "top_k": 4, "experts": 16, "hidden": 2048, "intermediate": 384},
        {"tokens": 1, "top_k": 2, "experts": 16, "hidden": 2048, "intermediate": 512},
        {"tokens": 64, "top_k": 4, "experts": 16, "hidden": 2048, "intermediate": 256},
        # Tiny synthetic test geometry.
        {"tokens": 16, "top_k": 2, "experts": 4, "hidden": 128, "intermediate": 128},
    ],
)
def test_sm121_boundary_exclusions_keep_baseline_default(kwargs) -> None:
    query = _query(**kwargs)
    cfg = TUNING.default_config(query, _SM121)
    assert cfg == Config(16, 64, 128, 4, False, False)
    TUNING.validate_config(query, cfg, _SM121)


@pytest.mark.parametrize(
    ("device", "promoted"),
    [
        (_SM121, True),
        (SimpleNamespace(identity=_SM121), True),
        (_SM120, False),
        (_SM103, False),
        (_SM89, False),
        (None, False),
        (SimpleNamespace(), False),
        (SimpleNamespace(compute_capability=None, identity=None), False),
    ],
)
def test_architecture_isolation_and_defensive_device_handling(device, promoted) -> None:
    query = _query(tokens=128, top_k=8, experts=128, hidden=6144, intermediate=768)
    expected = Config(32, 128, 256, 4, False, False) if promoted else Config()
    assert TUNING.default_config(query, device) == expected


@pytest.mark.parametrize(
    ("tokens", "compressed_scales", "route_experts"),
    [
        (8, False, 0),
        (128, True, 128),
        (2048, False, 0),
    ],
)
def test_sm121_choices_and_eligible_plan_unpruned(
    tokens, compressed_scales, route_experts
) -> None:
    query = _query(
        tokens=tokens,
        compressed_scales=compressed_scales,
        route_experts=route_experts,
    )
    sm121_choices = tuple(TUNING.choices(query, _SM121))
    sm120_choices = tuple(TUNING.choices(query, _SM120))
    assert sm121_choices == sm120_choices

    sm121_plan = TUNING.eligible_plan(query, _SM121)
    sm120_plan = TUNING.eligible_plan(query, _SM120)
    sm121_cfgs = tuple(cfg for _, cfg in sm121_plan.candidates)
    sm120_cfgs = tuple(cfg for _, cfg in sm120_plan.candidates)
    assert sm121_cfgs == sm120_cfgs

    default_cfg = TUNING.default_config(query, _SM121)
    assert default_cfg in sm121_cfgs
    TUNING.validate_config(query, default_cfg, _SM121)


def _make_token_outer_experts(e: int, h: int, i: int, *, csf: bool = False):
    from b12x._lib.intrinsics.reference import swizzle_block_scale
    from b12x.moe import fused_moe as moe

    torch.manual_seed(915)

    def packed(n: int, k: int):
        w = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, device="cuda")
        sf = (torch.rand(e, n, k // 16, device="cuda") * 0.15 + 0.02).to(
            torch.float8_e4m3fn
        )
        return w, swizzle_block_scale(sf.view(torch.uint8))

    w1, s1 = packed(2 * i, h)
    w2, s2 = packed(h, i)
    a1 = torch.linspace(0.15, 0.3, e, device="cuda")
    a2 = torch.linspace(0.1, 0.2, e, device="cuda")
    wp = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w31"),
        activation=moe.ActivationSpec(
            mode="a4",
            nonlinearity="swigluoai_uninterleave",
            io_dtype=torch.bfloat16,
            outer_scale="token",
            swiglu_limit=7.0,
            swiglu_alpha=1.702,
            swiglu_beta=1.0,
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=i),
        constraints=moe.WeightPlanConstraints(scale_compression="csf" if csf else None),
    )
    return moe.prepare_weights(
        plan=wp,
        weights=moe.PackedWeights(
            w13=w1,
            w2=w2,
            w13_block_scales=s1,
            w2_block_scales=s2,
            w13_global_scales=a1,
            w2_global_scales=a2,
        ),
        **(
            {"scale_scratch": (torch.empty_like(s1), torch.empty_like(s2))}
            if csf
            else {}
        ),
    )


@pytest.mark.parametrize(
    ("tokens", "expected_bm", "output_layout"),
    [
        (8, 16, "token"),
        (32, 32, "token"),
        (32, 32, "routes"),
    ],
)
def test_gpu_default_selection_parity_and_mutated_cudagraph_replay(
    tokens: int, expected_bm: int, output_layout: str
) -> None:
    require_b12x()
    from b12x.moe import fused_moe as moe
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.preparation.types import require_prepared

    cc = torch.cuda.get_device_capability()
    e, h, i, topk = 32, 2048, 512, 4
    experts = _make_token_outer_experts(e, h, i, csf=False)

    torch.manual_seed(920 + tokens)
    a = torch.randn(tokens, h, device="cuda", dtype=torch.bfloat16)
    logits = torch.randn(tokens, e, device="cuda")
    vals, ids = torch.topk(logits, topk, dim=-1)
    ids = ids.to(torch.int32).contiguous()
    wts = torch.softmax(vals, dim=-1).to(torch.float32).contiguous()

    # Unmocked default plan vs explicit baseline reference plan.
    default_plan = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(
            max_tokens=tokens, top_k=topk, output_layout=output_layout
        ),
    )
    ref_plan = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(
            max_tokens=tokens, top_k=topk, output_layout=output_layout
        ),
        override=Config(16, 64, 128, 4, False, False),
    )

    def noop(state):
        return PreparedCall(run=lambda: None)

    with PreparationSession(device="cuda", autotune=False, compile_workers=4) as sess:
        sess.prepare(
            (
                default_plan.request(name="default", prepare_call=noop),
                ref_plan.request(name="ref", prepare_call=noop),
            )
        )
        default_state = require_prepared(default_plan, "moe.decode")
        ref_state = require_prepared(ref_plan, "moe.decode")

        if cc == (12, 1):
            assert default_state.config == Config(
                expected_bm, 128, 256, 4, False, False
            )
        else:
            assert default_state.config == Config(16, 64, 128, 4, False, False)

        out_shape = (tokens, topk, h) if output_layout == "routes" else (tokens, h)
        default_scratch = tuple(
            torch.empty(s.shape, dtype=s.dtype, device="cuda")
            for s in default_state.scratch_specs()
        )
        ref_scratch = tuple(
            torch.empty(s.shape, dtype=s.dtype, device="cuda")
            for s in ref_state.scratch_specs()
        )
        out_default = torch.full(
            out_shape, float("nan"), device="cuda", dtype=torch.bfloat16
        )
        out_ref = torch.full(
            out_shape, float("nan"), device="cuda", dtype=torch.bfloat16
        )
        b_default = default_state.bind(
            a=a,
            topk_ids=ids,
            topk_weights=wts,
            output=out_default,
            scratch=default_scratch,
        )
        b_ref = ref_state.bind(
            a=a, topk_ids=ids, topk_weights=wts, output=out_ref, scratch=ref_scratch
        )

        # Warmup and eager parity check from NaN-initialized output buffers.
        b_default.run()
        b_ref.run()
        torch.cuda.synchronize()
        assert torch.isfinite(out_default).all()
        assert torch.allclose(out_default, out_ref, atol=2e-2, rtol=2e-2)

        # Capture CUDAGraph, mutate inputs and poison output/scratch, replay and re-verify.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            b_default.run()

        a.copy_(torch.randn_like(a))
        logits2 = torch.randn(tokens, e, device="cuda")
        vals2, ids2 = torch.topk(logits2, topk, dim=-1)
        ids.copy_(ids2.to(torch.int32))
        wts.copy_(torch.softmax(vals2, dim=-1).to(torch.float32))
        out_default.fill_(float("nan"))
        out_ref.fill_(float("nan"))
        for buf in default_scratch:
            buf.fill_(0x5A)

        graph.replay()
        b_ref.run()
        torch.cuda.synchronize()
        assert torch.isfinite(out_default).all()
        assert torch.allclose(out_default, out_ref, atol=2e-2, rtol=2e-2)
        graph.reset()


def test_gpu_default_selection_csf_integrated_routing_parity() -> None:
    require_b12x()
    from b12x.moe import fused_moe as moe
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.preparation.types import require_prepared

    cc = torch.cuda.get_device_capability()
    e, h, i, topk, tokens = 32, 2048, 512, 4, 32
    experts = _make_token_outer_experts(e, h, i, csf=True)

    torch.manual_seed(925)
    a = torch.randn(tokens, h, device="cuda", dtype=torch.bfloat16)
    logits = torch.randn(tokens, e, device="cuda")
    bias = torch.randn(e, device="cuda") * 0.1
    count = torch.tensor([tokens], device="cuda", dtype=torch.int32)
    expansion = moe.plan_scale_expansion(experts, routes=tokens * topk)

    routing = moe.RoutingSpec(
        logits_dtype=torch.float32,
        score_func="sigmoid",
        has_correction_bias=True,
        has_valid_tokens=True,
    )
    cap = moe.ExecutionCapacity(max_tokens=tokens, top_k=topk, route_num_experts=e)
    default_plan = moe.plan_execution(
        experts=experts, capacity=cap, routing=routing, scale_expansion=expansion
    )
    ref_plan = moe.plan_execution(
        experts=experts,
        capacity=cap,
        routing=routing,
        override=Config(16, 64, 128, 4, False, False),
        scale_expansion=expansion,
    )

    def noop(state):
        return PreparedCall(run=lambda: None)

    with PreparationSession(device="cuda", autotune=False, compile_workers=4) as sess:
        sess.prepare(
            (
                expansion.request(name="scales", prepare_call=noop),
                default_plan.request(
                    name="default", prepare_call=noop, dependencies=("scales",)
                ),
                ref_plan.request(
                    name="ref", prepare_call=noop, dependencies=("scales",)
                ),
            )
        )
        default_state = require_prepared(default_plan, "moe.decode")
        ref_state = require_prepared(ref_plan, "moe.decode")
        if cc == (12, 1):
            assert default_state.config == Config(32, 128, 256, 4, False, False)
        else:
            assert default_state.config == Config(16, 64, 128, 4, False, False)

        def bind_one(state):
            scratch = tuple(
                torch.empty(s.shape, dtype=s.dtype, device="cuda")
                for s in state.scratch_specs()
            )
            ids = torch.empty((tokens, topk), device="cuda", dtype=torch.int32)
            sel = torch.empty((tokens, topk), device="cuda")
            wts = torch.empty_like(sel)
            out = torch.full(
                (tokens, h), float("nan"), device="cuda", dtype=torch.bfloat16
            )
            binding = state.bind(
                a=a,
                router_logits=logits,
                selected_logits=sel,
                topk_ids=ids,
                topk_weights=wts,
                output=out,
                scratch=scratch,
                correction_bias=bias,
                num_valid_tokens=count,
            )
            return binding, out, scratch

        b_default, out_default, scratch_default = bind_one(default_state)
        b_ref, out_ref, _ = bind_one(ref_state)
        b_default.run()
        b_ref.run()
        torch.cuda.synchronize()
        assert torch.isfinite(out_default).all()
        assert torch.allclose(out_default, out_ref, atol=2e-2, rtol=2e-2)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            b_default.run()

        a.copy_(torch.randn_like(a))
        logits.copy_(torch.randn_like(logits))
        out_default.fill_(float("nan"))
        out_ref.fill_(float("nan"))
        for buf in scratch_default:
            buf.fill_(0x5A)

        graph.replay()
        b_ref.run()
        torch.cuda.synchronize()
        assert torch.isfinite(out_default).all()
        assert torch.allclose(out_default, out_ref, atol=2e-2, rtol=2e-2)
        graph.reset()
