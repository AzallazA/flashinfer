"""Regression tests verifying the b12x direct micro MoE kernel skips inactive routes."""

from __future__ import annotations

import pytest
import torch
from cutlass.cute.runtime import from_dlpack

from b12x._lib.quant.lut_e4m3 import lut_e4m3_value_table_cpu
from b12x._lib.utils.device import effective_cooperative_sms
from b12x.moe._shared.kernels.micro.kernel import MoEMicroKernelBackend
from b12x.testing.reference.helpers import require_b12x
from b12x.testing.reference.trellis_moe import (
    build_trellis_weight,
    trellis_moe_reference,
)

require_b12x(allow_module_level=True)

_SENTINEL_U32 = 0x7FC01234  # Quiet NaN sentinel; 0 * NaN contaminates if read.


def _make_modelopt_inputs(
    *,
    E: int,
    m: int,
    K: int,
    n: int,
    top_k: int,
    mode: str,
    seed: int,
    max_active_ctas: int | None = None,
) -> tuple[MoEMicroKernelBackend, dict[str, torch.Tensor]]:
    device = torch.device("cuda")
    torch.manual_seed(seed)

    w4a16_mode = mode == "w4a16"
    a8_mx_mode = mode == "a8_mx"
    scale_format = "e8m0_k32" if (w4a16_mode or a8_mx_mode) else "e4m3_k16"
    share_input = w4a16_mode or a8_mx_mode

    kernel = MoEMicroKernelBackend(
        16,
        (64, 128),
        1,
        activation="silu",
        w4a16_mode=w4a16_mode,
        a8_mx_mode=a8_mx_mode,
        scale_format=scale_format,
        e4m3_scale_layout="modelopt",
        share_input_across_experts=share_input,
        single_token=(m == 1),
    )
    kernel.configure(
        m=m,
        k=K,
        n=n,
        num_topk=top_k,
        weight_E=E,
        max_active_ctas=max_active_ctas,
    )
    cfg = kernel._cfg

    x = (torch.randn(m, K, device=device) * 0.25).to(torch.bfloat16)
    w1_fp4 = torch.randint(
        0, 256, (E * cfg.two_n * cfg.k_half,), dtype=torch.uint8, device=device
    )
    w2_fp4 = torch.randint(
        0, 256, (E * cfg.k_dim * cfg.n_half,), dtype=torch.uint8, device=device
    )
    if scale_format == "e8m0_k32":
        w1_n_aligned = ((cfg.two_n + 63) // 64) * 64
        w1_sf = torch.full(
            (E * (cfg.k_dim // 32) * w1_n_aligned,),
            127,
            dtype=torch.uint8,
            device=device,
        )
        w2_sf = torch.full(
            (E * (cfg.n // 32) * cfg.k_dim,),
            127,
            dtype=torch.uint8,
            device=device,
        )
    else:
        # E4M3 1.0 = 0x38
        w1_sf = torch.full(
            (E * cfg.w1_sf_rows * cfg.w1_sf_cols,),
            0x38,
            dtype=torch.uint8,
            device=device,
        )
        w2_sf = torch.full(
            (E * cfg.w2_sf_rows * cfg.w2_sf_cols,),
            0x38,
            dtype=torch.uint8,
            device=device,
        )

    w1_alphas = torch.ones(E, dtype=torch.float32, device=device)
    w2_alphas = torch.ones(E, dtype=torch.float32, device=device)
    a1_gscale = torch.ones(E, dtype=torch.float32, device=device)
    a2_gscale = torch.ones(E, dtype=torch.float32, device=device)

    inter = torch.empty(kernel.inter_alloc_u32, dtype=torch.uint32, device=device)
    out = torch.empty(m, K, dtype=torch.bfloat16, device=device)
    barrier_count = torch.zeros(m * top_k + m * 16, dtype=torch.int32, device=device)
    barrier_epoch = torch.zeros_like(barrier_count)

    tensors = {
        "x": x,
        "w1_fp4": w1_fp4,
        "w1_sf": w1_sf,
        "w1_alphas": w1_alphas,
        "a1_gscale": a1_gscale,
        "a2_gscale": a2_gscale,
        "inter": inter,
        "w2_fp4": w2_fp4,
        "w2_sf": w2_sf,
        "w2_alphas": w2_alphas,
        "out": out,
        "barrier_count": barrier_count,
        "barrier_epoch": barrier_epoch,
    }
    return kernel, tensors


def _launch_modelopt(
    kernel: MoEMicroKernelBackend,
    tensors: dict[str, torch.Tensor],
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    m: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    tensors["inter"].fill_(_SENTINEL_U32)
    tensors["out"].fill_(float("nan"))
    MoEMicroKernelBackend.launch(
        kernel,
        x=tensors["x"].reshape(-1),
        w1_fp4=tensors["w1_fp4"],
        w1_blockscale=tensors["w1_sf"],
        w1_alphas=tensors["w1_alphas"],
        a1_gscale=tensors["a1_gscale"],
        a2_gscale=tensors["a2_gscale"],
        inter_fp32=tensors["inter"].view(torch.float32),
        w2_fp4=tensors["w2_fp4"],
        w2_blockscale=tensors["w2_sf"],
        w2_alphas=tensors["w2_alphas"],
        topk_ids=topk_ids.reshape(-1).contiguous(),
        topk_weights=topk_weights.reshape(-1).contiguous(),
        out=tensors["out"].reshape(-1),
        barrier_count=from_dlpack(tensors["barrier_count"], assumed_align=16),
        barrier_epoch=from_dlpack(tensors["barrier_epoch"], assumed_align=16),
        m=m,
        grid_x=kernel.grid_x,
    )
    torch.cuda.synchronize()
    return tensors["out"].clone(), tensors["inter"].clone()


def _inactive_route_patterns(
    m: int, top_k: int, experts: int, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build mixed active/inactive route ids that never select expert 0."""
    device = torch.device("cuda")
    invalid_hi = (1 << 32) if dtype == torch.int64 else experts
    if m == 1:
        # Task 0 inactive -> task 1 active -> task 2 inactive -> task 3 active.
        # Stresses k_segments==2 pre-loop skip, buf_t tracking, and look-ahead transitions.
        ids_list = [[-1, 1, invalid_hi, 2][:top_k]]
    else:
        ids_list = []
        for t in range(m):
            if t == 0:
                row = [-1, invalid_hi, -1, -1]
            elif t == 1:
                row = [-1, 1, -1, 2]
            elif t == 2:
                row = [3 % (experts - 1) + 1, -1, 1, invalid_hi]
            else:
                row = [-1, -1, -1, -1]
            ids_list.append(row[:top_k])
    topk_ids = torch.tensor(ids_list, dtype=dtype, device=device)
    topk_weights = torch.full((m, top_k), 0.35, dtype=torch.float32, device=device)
    # Equivalent reference where inactive routes are replaced with valid expert 1
    # and weight 0.0 (expert 0 stays poisoned with NaN in the test run).
    active = (topk_ids >= 0) & (topk_ids < experts)
    ref_ids = torch.where(active, topk_ids, torch.ones_like(topk_ids))
    ref_weights = torch.where(active, topk_weights, torch.zeros_like(topk_weights))
    return topk_ids, topk_weights, ref_ids, ref_weights


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("m", "K", "n", "mode", "max_active_ctas"),
    [
        # Narrow FC2 (m=1 rowpair_narrow, m=4 rowpair_narrow / rowquad_narrow)
        (1, 512, 192, "w4a16", None),
        (1, 512, 256, "nvfp4", None),
        (4, 512, 192, "w4a16", None),
        (4, 512, 256, "nvfp4", None),
        # Wide FC2 (m=1 rowpair_wide, m=4 rowquad_wide with kk+1 prefetch guard)
        (1, 512, 512, "w4a16", None),
        (1, 512, 512, "nvfp4", None),
        (4, 512, 512, "w4a16", None),
        (4, 512, 512, "nvfp4", None),
        # k_segments == 2 double-buffered smem_xh + buf_t look-ahead (single CTA walks all tasks)
        (1, 1024, 256, "w4a16", 1),
        (1, 1024, 256, "a8_mx", 1),
        (1, 1024, 256, "nvfp4", 1),
        (4, 1024, 256, "w4a16", 1),
        (4, 1024, 256, "nvfp4", 1),
    ],
)
@pytest.mark.parametrize("route_ids_dtype", [torch.int32, torch.int64])
def test_micro_skips_inactive_routes_without_touching_expert0_or_intermediate(
    m: int,
    K: int,
    n: int,
    mode: str,
    max_active_ctas: int | None,
    route_ids_dtype: torch.dtype,
) -> None:
    """Inactive routes must skip FC1/FC2 weight loads and leave scratch untouched."""
    E, top_k = 4, 4
    kernel, tensors = _make_modelopt_inputs(
        E=E,
        m=m,
        K=K,
        n=n,
        top_k=top_k,
        mode=mode,
        seed=20261213 + m * 31 + K + n,
        max_active_ctas=max_active_ctas,
    )
    topk_ids, topk_weights, ref_ids, ref_weights = _inactive_route_patterns(
        m, top_k, E, route_ids_dtype
    )

    # Baseline with valid expert ids and zero weights on inactive slots.
    expected, _ = _launch_modelopt(kernel, tensors, ref_ids, ref_weights, m)
    assert bool(torch.isfinite(expected).all().item())

    # Poison expert 0 scales with NaN. Expert 0 is never selected by active routes,
    # so any accidental fallback to eid=0 on inactive routes would read NaN scales.
    tensors["w1_alphas"][0] = float("nan")
    tensors["w2_alphas"][0] = float("nan")
    tensors["a1_gscale"][0] = float("nan")
    tensors["a2_gscale"][0] = float("nan")

    actual, inter_after = _launch_modelopt(kernel, tensors, topk_ids, topk_weights, m)

    assert bool(torch.isfinite(actual).all().item())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # Every inactive route's intermediate slice must remain untouched at the NaN sentinel.
    cfg = kernel._cfg
    route_stride = cfg.fc2_n_chunks * 128
    active = (topk_ids >= 0) & (topk_ids < E)
    for t in range(m):
        for kk in range(top_k):
            base = t * cfg.inter_u32 + kk * route_stride
            route_slice = inter_after[base : base + route_stride]
            if not bool(active[t, kk].item()):
                assert bool((route_slice == _SENTINEL_U32).all().item()), (
                    f"FC1 wrote intermediate scratch for inactive route (t={t}, kk={kk})"
                )
        if not bool(active[t].any().item()):
            torch.testing.assert_close(
                actual[t], torch.zeros_like(actual[t]), rtol=0, atol=0
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("m", [1, 2])
@pytest.mark.parametrize("ksplit_mode", ["single", "split"])
def test_micro_trellis_skips_inactive_routes(m: int, ksplit_mode: str) -> None:
    """Trellis FC1 and FC2 must skip inactive routes across ksplit=1 and ksplit>1."""
    device = torch.device("cuda")
    E, K, n, top_k, bits = 8, 512, 256, 4, 2
    mac = 8 if ksplit_mode == "single" else min(64, effective_cooperative_sms(device))
    seed = 20261214 + m * 17 + mac
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed * 11 + 3)

    gate_payload, gate_w = build_trellis_weight(gen, E, n, K, bits, device)
    up_payload, up_w = build_trellis_weight(gen, E, n, K, bits, device)
    down_payload, down_w = build_trellis_weight(gen, E, K, n, bits, device)
    w1_payload = (
        torch.stack((gate_payload, up_payload), dim=0).contiguous().view(torch.uint8)
    )
    w2_payload = down_payload.contiguous().view(torch.uint8)
    w13_ref = torch.stack((gate_w, up_w), dim=0)

    x = (torch.randn(m, K, device=device) * 1.0e-2).to(torch.bfloat16)
    if m == 1:
        ids_list = [[-1, 2, E, 5]]
    else:
        ids_list = [[-1, 2, E, 5], [-1, -1, -1, -1]]
    topk_ids = torch.tensor(ids_list, dtype=torch.int32, device=device)
    topk_weights = torch.full((m, top_k), 0.25, dtype=torch.float32, device=device)
    rotations = (
        torch.rand((E, 3 * n), generator=gen, dtype=torch.float32).add_(0.5)
    ).to(device=device, dtype=torch.float16)

    active = (topk_ids >= 0) & (topk_ids < E)
    ref_ids = torch.where(active, topk_ids, torch.ones_like(topk_ids))
    ref_weights = torch.where(active, topk_weights, torch.zeros_like(topk_weights))
    oracle = trellis_moe_reference(
        x.float(),
        w13_ref,
        down_w,
        rotations,
        ref_ids,
        ref_weights,
        intermediate_hadamard=False,
    )

    kernel = MoEMicroKernelBackend(
        16,
        (64, 128),
        1,
        activation="situ",
        a8_mx_mode=True,
        scale_format="e8m0_k32",
        weight_layout="trellis_t256",
        trellis_bits=bits,
        trellis_intermediate_hadamard=False,
        share_input_across_experts=True,
        single_token=(m == 1),
    )
    kernel.configure(m=m, k=K, n=n, num_topk=top_k, weight_E=E, max_active_ctas=mac)
    if ksplit_mode == "split" and m == 1:
        assert kernel.trellis_ksplit > 1
    cfg = kernel._cfg

    ones = torch.ones(E, dtype=torch.float32, device=device)
    ones[0] = float("nan")
    dummy_scale = torch.zeros(64, dtype=torch.uint8, device=device)
    inter = torch.zeros(kernel.inter_alloc_u32, dtype=torch.uint32, device=device)
    # Poison the route-output region with a quiet-NaN sentinel while keeping
    # the trellis k-split atomic-reduction scratch tail zero-initialized.
    inter[: m * cfg.inter_u32].fill_(_SENTINEL_U32)
    out = torch.full((m, K), float("nan"), dtype=torch.bfloat16, device=device)
    barrier_count = torch.zeros(m * top_k + m * 16, dtype=torch.int32, device=device)
    barrier_epoch = torch.zeros_like(barrier_count)
    value_table = lut_e4m3_value_table_cpu().to(device)
    rot_flat = rotations.reshape(-1).contiguous()

    MoEMicroKernelBackend.launch(
        kernel,
        x=x.reshape(-1),
        w1_fp4=w1_payload.reshape(-1),
        w1_blockscale=dummy_scale,
        w1_alphas=ones,
        a1_gscale=ones,
        a2_gscale=ones,
        inter_fp32=inter.view(torch.float32),
        w2_fp4=w2_payload.reshape(-1),
        w2_blockscale=dummy_scale,
        w2_alphas=ones,
        topk_ids=topk_ids.reshape(-1).contiguous(),
        topk_weights=topk_weights.reshape(-1).contiguous(),
        out=out.reshape(-1),
        barrier_count=from_dlpack(barrier_count, assumed_align=16),
        barrier_epoch=from_dlpack(barrier_epoch, assumed_align=16),
        m=m,
        grid_x=kernel.grid_x,
        trellis_lut=value_table,
        trellis_rotations=rot_flat,
    )
    torch.cuda.synchronize()

    got = out.float()
    assert bool(torch.isfinite(got).all().item())
    cosine = torch.nn.functional.cosine_similarity(
        got[0].reshape(1, -1), oracle[0].reshape(1, -1)
    ).item()
    assert cosine > 0.995, cosine
    if m > 1:
        torch.testing.assert_close(got[1], torch.zeros_like(got[1]), rtol=0, atol=0)

    # Trellis FC1 writes packed intermediate words at t * inter_u32 + kk * (n // 2).
    route_stride = cfg.n // 2
    for t in range(m):
        for kk in range(top_k):
            if not bool(active[t, kk].item()):
                base = t * cfg.inter_u32 + kk * route_stride
                route_slice = inter[base : base + route_stride]
                assert bool((route_slice == _SENTINEL_U32).all().item()), (
                    f"Trellis FC1 wrote intermediate scratch for inactive route (t={t}, kk={kk})"
                )
