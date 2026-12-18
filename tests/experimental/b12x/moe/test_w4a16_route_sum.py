import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.w4a16.kernel.sum_launch import (
    _w4a16_topk_sum_launch_flat,
    compile_w4a16_topk_sum,
)


@pytest.mark.cpu_only
def test_route_sum_vec8_tiles_h_selection_and_validation(monkeypatch):
    """Selection boundaries, cache-key sharing, and vec8_tiles_h constructor validation."""
    from b12x.moe._shared.kernels.w4a16.kernel import sum_launch
    from b12x.moe._shared.kernels.w4a16.kernel.config import (
        _TOPK_SUM_PREFILL_MIN_M,
        _TOPK_SUM_PREFILL_VEC8_TILES_H,
    )
    from b12x.moe._shared.kernels.w4a16.kernel.sum import (
        W4A16TopKSumKernel,
        _select_w4a16_topk_sum_vec8_tiles_h,
    )

    assert _TOPK_SUM_PREFILL_MIN_M == 128
    assert _TOPK_SUM_PREFILL_VEC8_TILES_H == 2

    # m and hidden_size boundaries.
    assert _select_w4a16_topk_sum_vec8_tiles_h(m=127, topk=8, hidden_size=4096) is None
    assert _select_w4a16_topk_sum_vec8_tiles_h(m=128, topk=8, hidden_size=4096) == 2
    assert _select_w4a16_topk_sum_vec8_tiles_h(m=256, topk=8, hidden_size=2040) is None
    assert _select_w4a16_topk_sum_vec8_tiles_h(m=256, topk=8, hidden_size=2052) is None
    assert _select_w4a16_topk_sum_vec8_tiles_h(m=128, topk=8, hidden_size=2048) == 2
    assert _select_w4a16_topk_sum_vec8_tiles_h(m=128, topk=8, hidden_size=2056) == 2
    assert _select_w4a16_topk_sum_vec8_tiles_h(m=128, topk=32, hidden_size=2048) == 2

    # Negative arms where vec8_fast_path is disabled.
    assert (
        _select_w4a16_topk_sum_vec8_tiles_h(
            m=256, topk=8, hidden_size=4096, full_rotation=True
        )
        is None
    )
    assert (
        _select_w4a16_topk_sum_vec8_tiles_h(
            m=256, topk=8, hidden_size=4096, float32_output=True
        )
        is None
    )
    assert _select_w4a16_topk_sum_vec8_tiles_h(m=256, topk=33, hidden_size=4096) is None
    assert _select_w4a16_topk_sum_vec8_tiles_h(m=256, topk=64, hidden_size=4096) is None

    # Thread counts under vec8_tiles_h=2: hidden=2048 uses 128 threads (1 pack/thread);
    # 256 threads begins at hidden=2056 (packs=257, packs_per_tile=129).
    k2048 = W4A16TopKSumKernel(topk=8, hidden_size=2048, vec8_tiles_h=2)
    assert k2048.vec8_tiles_h == 2
    assert k2048.vec8_packs_per_tile == 128
    assert k2048.vec8_threads == 128

    k2056 = W4A16TopKSumKernel(topk=8, hidden_size=2056, vec8_tiles_h=2)
    assert k2056.vec8_tiles_h == 2
    assert k2056.vec8_packs_per_tile == 129
    assert k2056.vec8_threads == 256

    k4096 = W4A16TopKSumKernel(topk=8, hidden_size=4096, vec8_tiles_h=2)
    assert k4096.vec8_tiles_h == 2
    assert k4096.vec8_packs_per_tile == 256
    assert k4096.vec8_threads == 256

    # Constructor validation for vec8_tiles_h.
    for bad in (0, -1, False, True):
        with pytest.raises(ValueError, match="vec8_tiles_h"):
            W4A16TopKSumKernel(topk=8, hidden_size=4096, vec8_tiles_h=bad)
        with pytest.raises(ValueError, match="vec8_tiles_h"):
            W4A16TopKSumKernel(
                topk=8, hidden_size=4096, float32_output=True, vec8_tiles_h=bad
            )
    with pytest.raises(ValueError, match="vec8_tiles_h"):
        W4A16TopKSumKernel(topk=8, hidden_size=4096, vec8_tiles_h=513)
    k_exact = W4A16TopKSumKernel(topk=8, hidden_size=4096, vec8_tiles_h=512)
    assert k_exact.vec8_tiles_h == 512
    assert k_exact.vec8_packs_per_tile == 1

    # Verify compile_w4a16_topk_sum cache-key boundaries without GPU compilation.
    compiled_calls: list[tuple[W4A16TopKSumKernel, object]] = []
    monkeypatch.setattr(sum_launch, "_SUM_CACHE", {})
    monkeypatch.setattr(sum_launch, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(sum_launch, "attach_programs", lambda result, *_args: result)

    def _fake_compile(kernel, *_args, compile_spec, **_kwargs):
        compiled_calls.append((kernel, compile_spec))
        return object()

    monkeypatch.setattr(sum_launch, "b12x_compile", _fake_compile)

    r127 = compile_w4a16_topk_sum(m=127, topk=8, hidden_size=4096)
    r128 = compile_w4a16_topk_sum(m=128, topk=8, hidden_size=4096)
    r256 = compile_w4a16_topk_sum(m=256, topk=8, hidden_size=4096)
    assert r127.vec8_tiles_h is None
    assert r128.vec8_tiles_h == 2
    assert r256.vec8_tiles_h == 2
    assert len(compiled_calls) == 2
    assert compiled_calls[1][0].vec8_tiles_h == 2
    assert compiled_calls[0][1] != compiled_calls[1][1]

    # Negative arms and narrower hidden sizes must not split caches across m=1 vs 256.
    negative_cases = [
        dict(topk=8, hidden_size=2040),
        dict(topk=8, hidden_size=2052),
        dict(topk=64, hidden_size=4096),
        dict(topk=8, hidden_size=4096, float32_output=True),
        dict(
            topk=8,
            hidden_size=4096,
            element_dtype="fp16",
            full_rotation=True,
            num_experts=8,
        ),
    ]
    for kwargs in negative_cases:
        before = len(compiled_calls)
        low = compile_w4a16_topk_sum(m=1, **kwargs)
        high = compile_w4a16_topk_sum(m=256, **kwargs)
        assert low.vec8_tiles_h is None
        assert high.vec8_tiles_h is None
        assert len(compiled_calls) == before + 1


@pytest.mark.cpu_only
def test_w4a16_capacity_launch_dispatches_decode_topk_sum_for_small_live_m():
    """Prefill-capacity W4A16 plans dispatch live m < 128 to the decode topk_sum launcher."""
    from types import SimpleNamespace

    from b12x.moe._shared.kernels.w4a16.kernel.config import _TOPK_SUM_PREFILL_MIN_M
    from b12x.moe.fused_moe import _impl
    from b12x.moe.fused_moe._preparation import _W4A16PrimaryLaunches

    route_pack = SimpleNamespace(carriers=lambda: ("route_pack_carrier",))
    launches = _W4A16PrimaryLaunches(
        tokens=256,
        route_mode="auto",
        packed="packed",
        packed_mapped="packed_mapped",
        direct=None,
        direct_mapped=None,
        topk_sum={torch.int32: "prefill_i32", torch.int64: "prefill_i64"},
        mapped_topk_sum={
            torch.int32: "prefill_mapped_i32",
            torch.int64: "prefill_mapped_i64",
        },
        route_pack=route_pack,
        decode_topk_sum={torch.int32: "decode_i32", torch.int64: "decode_i64"},
        decode_mapped_topk_sum={
            torch.int32: "decode_mapped_i32",
            torch.int64: "decode_mapped_i64",
        },
        topk_sum_prefill_min_m=_TOPK_SUM_PREFILL_MIN_M,
    )
    for live_m in (1, 16, 127):
        assert launches.select(
            tokens=live_m,
            route_ids_dtype=torch.int32,
            has_route_map=False,
            activation_amax=None,
        ) == ("packed", "decode_i32", route_pack)
        assert launches.select(
            tokens=live_m,
            route_ids_dtype=torch.int64,
            has_route_map=True,
            activation_amax=None,
        ) == ("packed_mapped", "decode_mapped_i64", route_pack)
    for live_m in (128, 256):
        assert launches.select(
            tokens=live_m,
            route_ids_dtype=torch.int32,
            has_route_map=False,
            activation_amax=None,
        ) == ("packed", "prefill_i32", route_pack)
        assert launches.select(
            tokens=live_m,
            route_ids_dtype=torch.int64,
            has_route_map=True,
            activation_amax=None,
        ) == ("packed_mapped", "prefill_mapped_i64", route_pack)

    carriers = set(launches.carriers())
    assert {
        "prefill_i32",
        "prefill_i64",
        "prefill_mapped_i32",
        "prefill_mapped_i64",
        "decode_i32",
        "decode_i64",
        "decode_mapped_i32",
        "decode_mapped_i64",
        "route_pack_carrier",
    }.issubset(carriers)

    # Workspace preplanned lookup also dispatches live m < 128 to decode (0, ...).
    workspace = SimpleNamespace(
        planned_token_counts=(256,),
        planned_mapped_direct_launches={},
        planned_tc_decode_launches={},
        planned_direct_topk_launches={},
        planned_fused_moe_launches={
            ("packed", "e4m3_k16", 256, False): SimpleNamespace(
                tc_decode_fused_sum=False, prefill_fused_sum_fp32=False
            )
        },
        planned_topk_sum_launches={
            (256, torch.int32, False): "ws_prefill_i32",
            (0, torch.int32, False): "ws_decode_i32",
        },
        num_topk=8,
        weight_E=16,
        activation="silu",
        device=torch.device("cpu"),
    )
    assert (
        _impl._w4a16_preplanned_launches(
            workspace, token_count=16, weight_layout="packed", route_mode="packed"
        )[1]
        == "ws_decode_i32"
    )
    assert (
        _impl._w4a16_preplanned_launches(
            workspace, token_count=127, weight_layout="packed", route_mode="packed"
        )[1]
        == "ws_decode_i32"
    )
    assert (
        _impl._w4a16_preplanned_launches(
            workspace, token_count=128, weight_layout="packed", route_mode="packed"
        )[1]
        == "ws_prefill_i32"
    )
    # Fallback when decode entry is absent (e.g., narrow hidden or full_rotation).
    del workspace.planned_topk_sum_launches[(0, torch.int32, False)]
    assert (
        _impl._w4a16_preplanned_launches(
            workspace, token_count=16, weight_layout="packed", route_mode="packed"
        )[1]
        == "ws_prefill_i32"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("rows", "topk", "hidden", "live_counts", "expected_vec8_tiles_h"),
    [
        (64, 9, 256, (64, 40, 8, 0, 56, 64), None),
        (256, 8, 2056, (256, 192, 17, 0), 2),
        (256, 8, 4096, (256, 192, 17, 0), 2),
    ],
)
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_route_sum_ignores_unwritten_routes(
    rows, topk, hidden, live_counts, expected_vec8_tiles_h, ids_dtype, mapped, weighted
):
    torch.manual_seed(911 + rows + hidden)
    experts = 8
    ids = torch.randint(experts, (rows, topk), device="cuda", dtype=ids_dtype)
    values = torch.empty((rows, topk, hidden), device="cuda", dtype=torch.bfloat16)
    weights = torch.randint(1, 5, (rows, topk), device="cuda").float() / 4
    output = torch.empty((rows, hidden), device="cuda", dtype=torch.bfloat16)
    expert_map = (
        torch.tensor([3, 2, -1, 1, 0, -1, 4, 5], device="cuda", dtype=torch.int32)
        if mapped
        else None
    )
    launcher = compile_w4a16_topk_sum(
        m=rows,
        topk=topk,
        hidden_size=hidden,
        route_ids_dtype=ids_dtype,
        num_experts=experts if mapped else 0,
        route_num_experts=experts if mapped else 0,
        use_expert_map=mapped,
        apply_topk_weights=weighted,
    )
    assert launcher.vec8_tiles_h == expected_vec8_tiles_h

    def run():
        _w4a16_topk_sum_launch_flat(
            values,
            output,
            rows,
            topk,
            hidden,
            "bf16",
            torch.cuda.current_stream().cuda_stream,
            num_experts=experts,
            route_expert_ids=ids,
            expert_map=expert_map,
            topk_weights=weights if weighted else None,
            launcher=launcher,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with kernel_resolution_guard(), torch.cuda.graph(graph):
        run()
    for live in live_counts:
        ids.random_(0, experts)
        ids[live:] = -1
        ids[0, 0] = experts
        ids[0, 1] = -7
        valid = (ids >= 0) & (ids < experts)
        if mapped:
            valid &= expert_map[ids.clamp(0, experts - 1).long()] >= 0
        values.normal_()
        values[~valid] = float("nan")
        expected_values = values.float().masked_fill(~valid[..., None], 0)
        if weighted:
            expected_values *= weights[..., None]
        expected = expected_values.sum(dim=1).bfloat16()
        output.fill_(float("nan"))
        allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
        torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("rows", "topk", "hidden", "expected_vec8_tiles_h"),
    [
        (32, 6, 512, None),
        (256, 8, 2056, 2),
        (256, 8, 4096, 2),
    ],
)
@pytest.mark.parametrize("weighted", [False, True])
def test_route_sum_4byte_aligned_output(
    rows, topk, hidden, expected_vec8_tiles_h, weighted
):
    """vec8_fast_path falls back to 4B stores for non-16B 4B-aligned output views."""
    torch.manual_seed(912 + rows + hidden + int(weighted))
    experts = 8
    ids = torch.randint(experts, (rows, topk), device="cuda", dtype=torch.int32)
    ids[-4:] = -1
    values = torch.randn((rows, topk, hidden), device="cuda", dtype=torch.bfloat16)
    weights = torch.randint(1, 5, (rows, topk), device="cuda").float() / 4
    launcher = compile_w4a16_topk_sum(
        m=rows,
        topk=topk,
        hidden_size=hidden,
        route_ids_dtype=torch.int32,
        num_experts=experts,
        route_num_experts=experts,
        use_expert_map=False,
        apply_topk_weights=weighted,
    )
    assert launcher.vec8_tiles_h == expected_vec8_tiles_h

    ref_out = torch.full(
        (rows, hidden), float("nan"), device="cuda", dtype=torch.bfloat16
    )
    _w4a16_topk_sum_launch_flat(
        values,
        ref_out,
        rows,
        topk,
        hidden,
        "bf16",
        torch.cuda.current_stream().cuda_stream,
        num_experts=experts,
        route_expert_ids=ids,
        topk_weights=weights if weighted else None,
        launcher=launcher,
    )
    torch.cuda.synchronize()

    backing = torch.full(
        (rows * hidden + 16,), float("nan"), device="cuda", dtype=torch.bfloat16
    )
    for elem_offset in (2, 4, 6):
        out4 = backing[elem_offset : elem_offset + rows * hidden].view(rows, hidden)
        assert out4.is_contiguous()
        assert out4.data_ptr() % 16 == elem_offset * 2
        out4.fill_(float("nan"))
        _w4a16_topk_sum_launch_flat(
            values,
            out4,
            rows,
            topk,
            hidden,
            "bf16",
            torch.cuda.current_stream().cuda_stream,
            num_experts=experts,
            route_expert_ids=ids,
            topk_weights=weights if weighted else None,
            launcher=launcher,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(out4, ref_out, rtol=0, atol=0)


@pytest.mark.cpu_only
def test_full_rotation_output_dtype_contracts_and_cache_keys(monkeypatch):
    """Direct BF16/FP16 full-rotation top-k sum validates dtypes and keeps m-invariant cache keys."""
    from b12x.moe._shared.kernels.w4a16.kernel import sum_launch
    from b12x.moe._shared.kernels.w4a16.kernel.sum import W4A16TopKSumKernel

    k_k6 = W4A16TopKSumKernel(
        topk=6,
        hidden_size=5120,
        element_dtype="fp16",
        full_rotation=True,
        num_experts=384,
        output_dtype="bf16",
    )
    assert k_k6.output_dtype == "bf16"
    assert k_k6.route_warps == 6
    assert k_k6.cta_threads == 192
    assert k_k6.prefill_slab_warps == 4

    k_k16 = W4A16TopKSumKernel(
        topk=16,
        hidden_size=2048,
        element_dtype="fp16",
        full_rotation=True,
        num_experts=64,
        output_dtype="fp32",
    )
    assert k_k16.route_warps == 8
    assert k_k16.cta_threads == 256

    with pytest.raises(ValueError, match="conflicts"):
        W4A16TopKSumKernel(
            topk=6,
            hidden_size=512,
            element_dtype="fp16",
            full_rotation=True,
            num_experts=8,
            float32_output=True,
            output_dtype="bf16",
        )
    with pytest.raises(ValueError, match="unsupported output_dtype"):
        W4A16TopKSumKernel(
            topk=6,
            hidden_size=512,
            element_dtype="fp16",
            full_rotation=True,
            num_experts=8,
            output_dtype="fp8",
        )

    compiled_calls = []
    monkeypatch.setattr(sum_launch, "_SUM_CACHE", {})
    monkeypatch.setattr(sum_launch, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(sum_launch, "attach_programs", lambda result, *_args: result)

    def _fake_compile(kernel, *_args, compile_spec, **_kwargs):
        compiled_calls.append((kernel, compile_spec))
        return object()

    monkeypatch.setattr(sum_launch, "b12x_compile", _fake_compile)

    r_fp32_small = sum_launch.compile_w4a16_topk_sum(
        m=3,
        topk=6,
        hidden_size=5120,
        element_dtype="fp16",
        full_rotation=True,
        num_experts=384,
    )
    r_fp32_large = sum_launch.compile_w4a16_topk_sum(
        m=4096,
        topk=6,
        hidden_size=5120,
        element_dtype="fp16",
        full_rotation=True,
        num_experts=384,
        output_dtype="fp32",
    )
    r_bf16_small = sum_launch.compile_w4a16_topk_sum(
        m=3,
        topk=6,
        hidden_size=5120,
        element_dtype="fp16",
        full_rotation=True,
        num_experts=384,
        output_dtype="bf16",
    )
    r_bf16_large = sum_launch.compile_w4a16_topk_sum(
        m=4096,
        topk=6,
        hidden_size=5120,
        element_dtype="fp16",
        full_rotation=True,
        num_experts=384,
        output_dtype="bf16",
    )
    assert r_fp32_small.output_dtype == "fp32"
    assert r_bf16_small.output_dtype == "bf16"
    assert r_fp32_small.compiled is r_fp32_large.compiled
    assert r_bf16_small.compiled is r_bf16_large.compiled
    assert len(compiled_calls) == 2
    assert compiled_calls[0][1] != compiled_calls[1][1]

    # Launcher output_dtype mismatch is rejected before kernel invocation.
    with pytest.raises(ValueError, match="output dtype differs"):
        sum_launch._w4a16_topk_sum_launch_flat(
            torch.empty((3, 6, 5120), dtype=torch.float16),
            torch.empty((3, 5120), dtype=torch.bfloat16),
            3,
            6,
            5120,
            "fp16",
            0,
            full_rotation=True,
            num_experts=384,
            topk_weights=torch.ones((3, 6), dtype=torch.float32),
            route_expert_ids=torch.zeros((3, 6), dtype=torch.int32),
            svh_table=torch.ones((384, 5120), dtype=torch.float16),
            launcher=r_fp32_small,
        )


@pytest.mark.parametrize("rows", [3, 64, 128, 192])
@pytest.mark.parametrize("topk", [3, 6, 8])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("broadcast_svh", [False, True])
@pytest.mark.parametrize("use_map", [False, True])
def test_full_rotation_direct_low_precision_output_matches_fp32_cast(
    rows: int,
    topk: int,
    out_dtype: torch.dtype,
    broadcast_svh: bool,
    use_map: bool,
):
    """Direct BF16/FP16 full-rotation sum (both decode CTA-per-slab and prefill warp-per-slab) is bitwise equal to FP32+cast."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from b12x.moe._shared.kernels.w4a16.kernel.sum_launch import (
        _w4a16_topk_sum_launch_flat,
        compile_w4a16_topk_sum,
    )

    hidden = 512
    experts = 16
    route_experts = 24 if use_map else experts
    gen = torch.Generator(device="cuda").manual_seed(
        101 + rows * 7 + topk * 13 + int(broadcast_svh) + 2 * int(use_map)
    )
    fc2_out = torch.randn(
        (rows, topk, hidden), device="cuda", dtype=torch.float16, generator=gen
    )
    weights = torch.randn(
        (rows, topk), device="cuda", dtype=torch.float32, generator=gen
    )
    ids = torch.randint(
        -1, route_experts, (rows, topk), device="cuda", dtype=torch.int32, generator=gen
    )
    expert_map = None
    if use_map:
        expert_map = torch.full((route_experts,), -1, device="cuda", dtype=torch.int32)
        expert_map[:experts] = torch.arange(experts, device="cuda", dtype=torch.int32)
    svh_shape = (1, hidden) if broadcast_svh else (experts, hidden)
    svh = torch.randn(svh_shape, device="cuda", dtype=torch.float16, generator=gen)

    # Reference: FP32 kernel output cast to out_dtype.
    fp32_out = torch.full(
        (rows, hidden), float("nan"), device="cuda", dtype=torch.float32
    )
    fp32_launcher = compile_w4a16_topk_sum(
        m=rows,
        topk=topk,
        hidden_size=hidden,
        element_dtype="fp16",
        full_rotation=True,
        num_experts=experts,
        route_num_experts=(route_experts if use_map else 0),
        route_ids_dtype=torch.int32,
        use_expert_map=use_map,
        broadcast_svh=broadcast_svh,
        output_dtype="fp32",
    )
    _w4a16_topk_sum_launch_flat(
        fc2_out,
        fp32_out,
        rows,
        topk,
        hidden,
        "fp16",
        torch.cuda.current_stream().cuda_stream,
        full_rotation=True,
        num_experts=experts,
        topk_weights=weights,
        route_expert_ids=ids,
        expert_map=expert_map,
        svh_table=svh,
        launcher=fp32_launcher,
    )

    out_dtype_str = "bf16" if out_dtype == torch.bfloat16 else "fp16"
    direct_launcher = compile_w4a16_topk_sum(
        m=rows,
        topk=topk,
        hidden_size=hidden,
        element_dtype="fp16",
        full_rotation=True,
        num_experts=experts,
        route_num_experts=(route_experts if use_map else 0),
        route_ids_dtype=torch.int32,
        use_expert_map=use_map,
        broadcast_svh=broadcast_svh,
        output_dtype=out_dtype_str,
    )
    direct_out = torch.full(
        (rows, hidden), float("nan"), device="cuda", dtype=out_dtype
    )
    _w4a16_topk_sum_launch_flat(
        fc2_out,
        direct_out,
        rows,
        topk,
        hidden,
        "fp16",
        torch.cuda.current_stream().cuda_stream,
        full_rotation=True,
        num_experts=experts,
        topk_weights=weights,
        route_expert_ids=ids,
        expert_map=expert_map,
        svh_table=svh,
        launcher=direct_launcher,
    )
    torch.cuda.synchronize()
    # Independent PyTorch Hadamard-128 reference verifies both kernels against ground truth.
    h_mat = torch.tensor(
        [[1.0, 1.0], [1.0, -1.0]], device="cuda", dtype=torch.float32
    ) * (0.5**0.5)
    h128 = h_mat
    for _ in range(6):
        h128 = torch.kron(h128, h_mat)
    ref = torch.zeros((rows, hidden), device="cuda", dtype=torch.float32)
    for r in range(topk):
        raw = ids[:, r]
        if use_map:
            in_range = (raw >= 0) & (raw < route_experts)
            mapped = torch.where(
                in_range,
                expert_map[raw.clamp(0, route_experts - 1).long()],
                torch.full_like(raw, -1),
            )
            local = torch.where(
                (mapped >= 0) & (mapped < experts), mapped, torch.full_like(mapped, -1)
            )
        else:
            local = torch.where(
                (raw >= 0) & (raw < experts), raw, torch.full_like(raw, -1)
            )
        valid = local >= 0
        x = fc2_out[:, r, :].float().view(rows, hidden // 128, 128)
        hx = torch.matmul(x, h128).view(rows, hidden)
        scale = (
            svh[0].float().unsqueeze(0)
            if broadcast_svh
            else svh[local.clamp(0, experts - 1).long()].float()
        )
        ref += torch.where(
            valid.unsqueeze(-1),
            hx * scale * weights[:, r : r + 1],
            torch.zeros_like(hx),
        )
    torch.testing.assert_close(fp32_out, ref, rtol=1e-3, atol=2e-3)
    expected = fp32_out.to(out_dtype)
    assert torch.equal(direct_out, expected)

    # Also check unaligned 4-byte and 2-byte output slice fallbacks.
    if rows in (3, 128) and not broadcast_svh and not use_map:
        for elem_offset, expected_mod8 in ((2, 4), (1, 2)):
            backing = torch.full(
                (rows * hidden + 8,), float("nan"), device="cuda", dtype=out_dtype
            )
            out_unaligned = backing[elem_offset : elem_offset + rows * hidden].view(
                rows, hidden
            )
            assert out_unaligned.data_ptr() % 8 == expected_mod8
            _w4a16_topk_sum_launch_flat(
                fc2_out,
                out_unaligned,
                rows,
                topk,
                hidden,
                "fp16",
                torch.cuda.current_stream().cuda_stream,
                full_rotation=True,
                num_experts=experts,
                topk_weights=weights,
                route_expert_ids=ids,
                svh_table=svh,
                launcher=direct_launcher,
            )
            torch.cuda.synchronize()
            assert torch.equal(out_unaligned, expected)


@pytest.mark.cpu_only
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_b12x_moe_fp4_full_rotation_accepts_direct_low_precision_output(
    monkeypatch, out_dtype: torch.dtype
):
    from types import SimpleNamespace
    from b12x.moe.fused_moe import _impl
    import b12x.moe._shared.kernels.w4a16.kernel.execution as w4a16_exec

    m, k, n, topk, experts_n = 3, 512, 256, 4, 4
    act_dtype = torch.bfloat16 if out_dtype == torch.float32 else out_dtype
    a = torch.zeros((m, k), dtype=act_dtype)
    output = torch.zeros((m, k), dtype=out_dtype)
    topk_weights = torch.ones((m, topk), dtype=torch.float32)
    topk_ids = torch.zeros((m, topk), dtype=torch.int32)
    w1_t = torch.empty((experts_n, 1, 1), dtype=torch.uint8)
    w2_t = torch.empty((experts_n, 1, 1), dtype=torch.uint8)
    s1_t = torch.empty((experts_n, 1, 1), dtype=torch.uint8)
    s2_t = torch.empty((experts_n, 1, 1), dtype=torch.uint8)
    prepared = SimpleNamespace(
        weight_layout="trellis_t256",
        w13=w1_t,
        w2=w2_t,
        w13_scale=s1_t,
        w2_scale=s2_t,
        intermediate_rotations=torch.ones(1),
        gate_suh=torch.ones(1),
        up_suh=torch.ones(1),
        down_svh=torch.ones(1),
        workspace=None,
    )
    sum_dtype = (
        "fp32"
        if out_dtype == torch.float32
        else ("bf16" if out_dtype == torch.bfloat16 else "fp16")
    )
    spec = SimpleNamespace(
        activation="silu",
        source_format="exl3",
        w13_layout="w13",
        quant_mode="w4a16",
        unit_scale_contract=False,
        io_dtype=str(act_dtype).split(".")[-1],
    )
    expert_plan = _impl.MoEWeightPreparationPlan(
        specs=(spec,),
        num_experts=experts_n,
        hidden_size=k,
        intermediate_size=n,
        transforms=("runtime_alphas",),
        weight_layouts=("mma_packed", "trellis_native"),
        scale_layouts=(),
        storage_policy="keep_source",
        trellis_bits=3,
        trellis_codebook="mcg",
    )
    experts = _impl.B12XFP4ExpertWeights(
        plan=expert_plan,
        a1_gscale=torch.ones((experts_n,), dtype=torch.float32),
        w1_fp4=w1_t,
        w1_blockscale=s1_t,
        w1_alphas=torch.ones((experts_n,), dtype=torch.float32),
        a2_gscale=torch.ones((experts_n,), dtype=torch.float32),
        w2_fp4=w2_t,
        w2_blockscale=s2_t,
        w2_alphas=torch.ones((experts_n,), dtype=torch.float32),
        representation=_impl._PreparedWeightRepresentation(
            quant_mode="w4a16",
            layout=expert_plan.required_weight_layout("w4a16"),
            value=prepared,
        ),
    )
    plan = SimpleNamespace(
        implementation="w4a16",
        quant_mode="w4a16",
        activation="silu",
        swiglu_limit=None,
        swiglu_clamp_after_silu=False,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        apply_router_weight_on_input=False,
        fast_math=True,
        decode_config=SimpleNamespace(w4a16_route_mode="auto"),
        prepared_payload=prepared,
        inline_scales=None,
        max_rows=m,
        max_tokens_per_launch=m,
    )
    binding = _impl.TPMoEFP4Binding(
        a=a,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        implementation="w4a16",
        state_E=experts_n,
        weight_E=experts_n,
        max_rows=m,
        k=k,
        n=n,
        num_topk=topk,
        device=a.device,
        dtype=act_dtype,
        execution_plan=plan,
        output=output,
        output_cast_target=None,
        fast_math=True,
        quant_mode="w4a16",
        routed_rows_capacity=m * topk,
        intermediate_cache13=torch.empty(1),
        intermediate_cache2=torch.empty(1),
        prefill_sum_accum=None,
        fc1_c_tmp=torch.empty(1),
        fc2_c_tmp=torch.empty(1),
        packed_route_indices=torch.empty(1, dtype=torch.int32),
        block_expert_ids=torch.empty(1, dtype=torch.int32),
        packed_route_count=torch.empty(1, dtype=torch.int32),
        expert_offsets=torch.empty(1, dtype=torch.int32),
        expert_counts=torch.empty(1, dtype=torch.int32),
        fused_launch=SimpleNamespace(),
        topk_sum_launch=SimpleNamespace(output_dtype=sum_dtype),
        route_block_size_m=8,
        rotation_a_gate=torch.empty(1),
        rotation_a_up=torch.empty(1),
        kernel_workspace=torch.empty(1, dtype=torch.int32),
    )
    seen = {}

    def _fake_run_w4a16_moe(*args, output, topk_sum_launch, **kwargs):
        seen["output_dtype"] = output.dtype
        seen["sum_dtype"] = topk_sum_launch.output_dtype
        return output

    monkeypatch.setattr(w4a16_exec, "run_w4a16_moe", _fake_run_w4a16_moe)
    monkeypatch.setattr(
        _impl, "replace", lambda obj, **kw: SimpleNamespace(**{**vars(obj), **kw})
    )
    res = _impl.b12x_moe_fp4(binding=binding)
    assert res is output
    assert seen == {"output_dtype": out_dtype, "sum_dtype": sum_dtype}

    bad_dtype = torch.float16 if act_dtype == torch.bfloat16 else torch.bfloat16
    bad_binding = _impl.TPMoEFP4Binding(
        **{**vars(binding), "output": torch.zeros((m, k), dtype=bad_dtype)}
    )
    with pytest.raises(ValueError, match="output must have dtype"):
        _impl.b12x_moe_fp4(binding=bad_binding)


@pytest.mark.cpu_only
def test_compile_w4a16_topk_sum_unifies_float32_output_and_fp32_output_dtype_cache_key(
    monkeypatch,
):
    from types import SimpleNamespace
    from b12x.moe._shared.kernels.w4a16.kernel import sum_launch

    recorded = []
    monkeypatch.setattr(sum_launch, "_SUM_CACHE", {})
    monkeypatch.setattr(sum_launch, "attach_programs", lambda res, _compiled: res)
    monkeypatch.setattr(sum_launch, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(sum_launch, "make_ptr", lambda *args, **kwargs: None)

    def _fake_compile(kernel, *args, compile_spec, **kwargs):
        recorded.append((kernel, compile_spec))
        return SimpleNamespace(tag=len(recorded))

    monkeypatch.setattr(sum_launch, "b12x_compile", _fake_compile)
    res_flag = sum_launch.compile_w4a16_topk_sum(
        m=4,
        topk=8,
        hidden_size=512,
        element_dtype="fp16",
        full_rotation=True,
        num_experts=16,
        float32_output=True,
    )
    res_str = sum_launch.compile_w4a16_topk_sum(
        m=4,
        topk=8,
        hidden_size=512,
        element_dtype="fp16",
        full_rotation=True,
        num_experts=16,
        output_dtype="fp32",
    )
    res_default = sum_launch.compile_w4a16_topk_sum(
        m=4,
        topk=8,
        hidden_size=512,
        element_dtype="fp16",
        full_rotation=True,
        num_experts=16,
    )
    assert len(recorded) == 1
    assert res_flag.compiled is res_str.compiled is res_default.compiled
    assert res_flag.output_dtype == "fp32"


@pytest.mark.cpu_only
def test_tp_moe_scratch_plan_bind_rejects_opposite_16bit_output_with_value_error(
    monkeypatch,
):
    from types import SimpleNamespace
    from b12x.moe.fused_moe import _impl

    weight_plan = SimpleNamespace(
        w4a16_full_rotation=True,
        w4a16_weight_layout="trellis_t256",
    )
    rep_val = SimpleNamespace(
        gate_suh=torch.ones((512,), dtype=torch.float32),
        down_svh=torch.ones((512,), dtype=torch.float32),
    )
    experts = _impl.B12XFP4ExpertWeights.__new__(_impl.B12XFP4ExpertWeights)
    for k, v in {
        "plan": weight_plan,
        "representation": SimpleNamespace(value=rep_val),
    }.items():
        object.__setattr__(experts, k, v)
    monkeypatch.setattr(
        _impl.B12XFP4ExpertWeights, "representation_for", lambda self, mode: rep_val
    )

    plan = _impl.TPMoEScratchPlan.__new__(_impl.TPMoEScratchPlan)
    for k, v in {
        "caps": SimpleNamespace(
            weight_plan=weight_plan,
            max_tokens=4,
            k=512,
            num_topk=4,
            prequantized_input=False,
            smallm_tokens=0,
            quant_mode="w4a16",
            w4a16_fast_math=False,
            apply_router_weight_on_input=False,
            decode_config=None,
            swiglu_limit=None,
            swiglu_clamp_after_silu=False,
            swiglu_alpha=1.0,
            swiglu_beta=0.0,
            relu2_clamp_scale=None,
        ),
        "layout": SimpleNamespace(
            smallm_layout=None,
            route_workspace_nbytes=0,
            core_workspace_nbytes=0,
            total_nbytes=0,
        ),
        "_scratch_specs": (),
        "_core_workspace_plan": SimpleNamespace(
            dtype=torch.bfloat16,
            projection_mixed_trellis=False,
            exl3_roofline=False,
            full_rotation=True,
            w4a16_full_rotation=True,
            w4a16_weight_layout="trellis_t256",
            hidden_size=512,
            intermediate_size=256,
            num_local_experts=4,
            topk=4,
        ),
        "launch_plan": SimpleNamespace(route_mode="packed"),
        "_prewarmed_route_pack_launches": (),
        "_prewarmed_fused_launches": [(4, SimpleNamespace(broadcast_suh=True))],
        "_prewarmed_topk_sum_launches": [
            (
                torch.int32,
                False,
                SimpleNamespace(broadcast_svh=True, output_dtype="fp32"),
            ),
            (
                torch.int32,
                False,
                SimpleNamespace(broadcast_svh=True, output_dtype="bf16"),
            ),
        ],
    }.items():
        object.__setattr__(plan, k, v)

    monkeypatch.setattr(_impl, "scratch_tensor", lambda scratch, *a, **kw: scratch)
    monkeypatch.setattr(_impl, "_map_core_workspace_views", lambda *a, **kw: {})
    monkeypatch.setattr(
        _impl,
        "_build_tp_moe_fp4_binding_from_views",
        lambda **kw: (_ for _ in ()).throw(
            ValueError(
                f"full-rotation W4A16 MoE output must have dtype torch.float32 or {kw['a'].dtype}"
            )
        ),
    )

    a = torch.zeros((2, 512), dtype=torch.bfloat16)
    output_fp16 = torch.zeros((2, 512), dtype=torch.float16)
    with pytest.raises(ValueError, match="output must have dtype"):
        plan.bind(
            scratch=torch.empty((0,), dtype=torch.uint8),
            a=a,
            experts=experts,
            topk_weights=torch.ones((2, 4), dtype=torch.float32),
            topk_ids=torch.zeros((2, 4), dtype=torch.int32),
            output=output_fp16,
        )

@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("broadcast_svh", [False, True])
def test_full_rotation_route_sum_4byte_aligned_output(broadcast_svh):
    """full_rotation top-k sum falls back to scalar stores for non-16B aligned fp32 views."""
    rows, topk, hidden, experts = 12, 8, 512, 16
    torch.manual_seed(1042 + int(broadcast_svh))
    ids = torch.randint(experts, (rows, topk), device="cuda", dtype=torch.int32)
    ids[-2:, 3:] = -1
    values = torch.randn((rows, topk, hidden), device="cuda", dtype=torch.float16)
    weights = torch.softmax(
        torch.randn((rows, topk), device="cuda", dtype=torch.float32), dim=-1
    )
    svh_rows = 1 if broadcast_svh else experts
    svh = (0.5 + 0.5 * torch.rand((svh_rows, hidden), device="cuda")).to(torch.float16)
    launcher = compile_w4a16_topk_sum(
        m=rows,
        topk=topk,
        hidden_size=hidden,
        element_dtype="fp16",
        full_rotation=True,
        route_ids_dtype=torch.int32,
        num_experts=experts,
        route_num_experts=experts,
        use_expert_map=False,
        broadcast_svh=broadcast_svh,
        float32_output=True,
    )

    ref_out = torch.full(
        (rows, hidden), float("nan"), device="cuda", dtype=torch.float32
    )
    _w4a16_topk_sum_launch_flat(
        values,
        ref_out,
        rows,
        topk,
        hidden,
        "fp16",
        torch.cuda.current_stream().cuda_stream,
        full_rotation=True,
        num_experts=experts,
        topk_weights=weights,
        route_expert_ids=ids,
        svh_table=svh,
        launcher=launcher,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(ref_out).all()

    backing = torch.full(
        (rows * hidden + 8,), float("nan"), device="cuda", dtype=torch.float32
    )
    for elem_offset in (1, 2, 3):
        out4 = backing[elem_offset : elem_offset + rows * hidden].view(rows, hidden)
        assert out4.is_contiguous()
        assert out4.data_ptr() % 16 == elem_offset * 4
        out4.fill_(float("nan"))
        _w4a16_topk_sum_launch_flat(
            values,
            out4,
            rows,
            topk,
            hidden,
            "fp16",
            torch.cuda.current_stream().cuda_stream,
            full_rotation=True,
            num_experts=experts,
            topk_weights=weights,
            route_expert_ids=ids,
            svh_table=svh,
            launcher=launcher,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(out4, ref_out, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_full_rotation_route_sum_rejects_misaligned_inputs():
    """full_rotation top-k sum rejects non-8B-aligned fc2_out and svh_table views."""
    rows, topk, hidden, experts = 4, 4, 128, 8
    ids = torch.zeros((rows, topk), device="cuda", dtype=torch.int32)
    weights = torch.full((rows, topk), 0.25, device="cuda", dtype=torch.float32)
    out = torch.empty((rows, hidden), device="cuda", dtype=torch.float32)
    launcher = compile_w4a16_topk_sum(
        m=rows,
        topk=topk,
        hidden_size=hidden,
        element_dtype="fp16",
        full_rotation=True,
        route_ids_dtype=torch.int32,
        num_experts=experts,
        route_num_experts=experts,
        use_expert_map=False,
        float32_output=True,
    )
    fc2_ok = torch.zeros((rows, topk, hidden), device="cuda", dtype=torch.float16)
    svh_ok = torch.ones((experts, hidden), device="cuda", dtype=torch.float16)
    fc2_bad = torch.zeros(
        (rows * topk * hidden + 1,), device="cuda", dtype=torch.float16
    )[1:].view(rows, topk, hidden)
    svh_bad = torch.ones((experts * hidden + 1,), device="cuda", dtype=torch.float16)[
        1:
    ].view(experts, hidden)
    assert fc2_bad.data_ptr() % 8 != 0 and svh_bad.data_ptr() % 8 != 0

    with pytest.raises(ValueError, match="8-byte-aligned fc2_out"):
        _w4a16_topk_sum_launch_flat(
            fc2_bad,
            out,
            rows,
            topk,
            hidden,
            "fp16",
            torch.cuda.current_stream().cuda_stream,
            full_rotation=True,
            num_experts=experts,
            topk_weights=weights,
            route_expert_ids=ids,
            svh_table=svh_ok,
            launcher=launcher,
        )
    with pytest.raises(ValueError, match="8-byte-aligned svh_table"):
        _w4a16_topk_sum_launch_flat(
            fc2_ok,
            out,
            rows,
            topk,
            hidden,
            "fp16",
            torch.cuda.current_stream().cuda_stream,
            full_rotation=True,
            num_experts=experts,
            topk_weights=weights,
            route_expert_ids=ids,
            svh_table=svh_bad,
            launcher=launcher,
        )
