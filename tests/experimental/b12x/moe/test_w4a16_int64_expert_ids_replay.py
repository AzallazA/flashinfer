"""Captured CUDA-graph replay tests for full-width INT64 expert IDs in W4A16 MoE.

Verifies that W4A16 route packing, top-k sum reductions, and TC-decode direct
execution validate full-width INT64 expert IDs before narrowing to INT32, so
IDs outside the INT32 range (e.g., ``1 << 32``, ``-(1 << 32) + 1``,
``(1 << 62) + 2``) never wrap into valid expert IDs during CUDA-graph replay.
"""

from __future__ import annotations

import pytest
import torch

from b12x.moe._shared.kernels.w4a16.host import route_pack_capacity
from b12x.moe._shared.kernels.w4a16.kernel.execution import run_w4a16_moe
from b12x.moe._shared.kernels.w4a16.kernel.sum_launch import (
    _w4a16_topk_sum_launch_flat,
    compile_w4a16_topk_sum,
)
from b12x.moe._shared.kernels.w4a16.prepare import (
    make_w4a16_packed_buffers as make_w4a16_buffers,
    prepare_w4a16_packed_weights,
)
from b12x.moe._shared.kernels.w4a16.route_pack import pack_topk_routes_by_expert
from b12x.testing.reference.helpers import require_b12x


def _out_of_int32_ids(shape: tuple[int, int], device: torch.device) -> torch.Tensor:
    """Build INT64 IDs where only route (0, 0) is valid (expert 1) and all other
    entries would alias into {0, 1, 2, 3} if narrowed to int32 before range checks."""
    out = torch.full(shape, (1 << 32) + 0, dtype=torch.int64, device=device)
    poison = (
        1 << 32,  # narrows to 0
        (1 << 32) + 1,  # narrows to 1
        -(1 << 32) + 2,  # narrows to 2
        (1 << 62) + 3,  # narrows to 3
        -(1 << 62) + 1,  # narrows to 1
        (1 << 33) + 0,  # narrows to 0
    )
    flat = out.view(-1)
    for i in range(1, flat.numel()):
        flat[i] = poison[i % len(poison)]
    out[0, 0] = 1
    return out


@pytest.mark.parametrize("n_tokens", [4, 200, 1024])
@pytest.mark.parametrize("mapped", [False, True])
def test_w4a16_route_pack_int64_outside_int32_captured_replay(
    n_tokens: int, mapped: bool
) -> None:
    """Exercise sorted, small_prefix, and parallel route-pack tiers under graph replay."""
    dev = require_b12x()
    topk, block_size, num_experts = 4, 16, 8
    numel = n_tokens * topk
    _, max_packed, max_blocks = route_pack_capacity(
        numel, block_size, num_experts, topk=topk
    )
    topk_ids = torch.zeros((n_tokens, topk), dtype=torch.int64, device=dev)
    expert_map = (
        torch.arange(num_experts, dtype=torch.int32, device=dev) if mapped else None
    )
    pri = torch.empty((max_packed,), dtype=torch.int32, device=dev)
    beid = torch.empty((max_blocks,), dtype=torch.int32, device=dev)
    prc = torch.empty((1,), dtype=torch.int32, device=dev)
    offsets = torch.empty((num_experts + 1,), dtype=torch.int32, device=dev)
    counts = torch.empty((num_experts,), dtype=torch.int32, device=dev)

    def _run() -> None:
        pack_topk_routes_by_expert(
            topk_ids,
            block_size,
            num_experts,
            expert_map=expert_map,
            packed_route_indices=pri,
            block_expert_ids=beid,
            packed_route_count=prc,
            expert_offsets=offsets,
            expert_counts=counts,
        )

    _run()
    torch.cuda.synchronize(dev)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run()
    torch.cuda.synchronize(dev)

    topk_ids.copy_(_out_of_int32_ids((n_tokens, topk), dev))
    graph.replay()
    torch.cuda.synchronize(dev)

    live = int(prc.item())
    assert live == block_size
    valid_routes = pri[:live][pri[:live] < numel].cpu().tolist()
    assert valid_routes == [0]
    assert int(beid[0].item()) == 1


@pytest.mark.parametrize(
    ("mode", "mapped"),
    [
        ("vec8", False),
        ("vec8", True),
        ("scalar_fp32", False),
        ("scalar_fp32", True),
        ("full_rotation", False),
        ("full_rotation", True),
        ("intermediate_hadamard", False),
        ("intermediate_hadamard", True),
        ("intermediate_hadamard_broadcast", False),
        ("intermediate_hadamard_broadcast", True),
    ],
)
def test_w4a16_topk_sum_int64_outside_int32_captured_replay(
    mode: str, mapped: bool
) -> None:
    """All five W4A16TopKSumKernel paths must reject INT64 IDs outside INT32."""
    dev = require_b12x()
    m, topk, num_experts = 2, 4, 4
    hidden_size = 512
    full_rotation = mode in (
        "full_rotation",
        "intermediate_hadamard",
        "intermediate_hadamard_broadcast",
    )
    intermediate_hadamard = mode in (
        "intermediate_hadamard",
        "intermediate_hadamard_broadcast",
    )
    broadcast_svh = mode == "intermediate_hadamard_broadcast"
    float32_output = mode == "scalar_fp32"
    element_dtype = "fp16" if full_rotation else "bf16"
    in_dtype = torch.float16 if full_rotation else torch.bfloat16
    out_dtype = torch.float32 if (full_rotation or float32_output) else in_dtype

    fc2_out = torch.zeros((m * topk, hidden_size), dtype=in_dtype, device=dev)
    # Put distinct non-zero signals in every route so accepting ANY invalid route
    # changes the output unmistakably.
    for r in range(m * topk):
        fc2_out[r].fill_(float(r + 1))
    topk_weights = torch.ones((m, topk), dtype=torch.float32, device=dev)
    topk_ids = torch.zeros((m, topk), dtype=torch.int64, device=dev)
    expert_map = (
        torch.arange(num_experts, dtype=torch.int32, device=dev) if mapped else None
    )
    svh_table = (
        torch.ones(
            (hidden_size,) if broadcast_svh else (num_experts, hidden_size),
            dtype=torch.float16,
            device=dev,
        )
        if full_rotation
        else None
    )
    out_actual = torch.empty((m, hidden_size), dtype=out_dtype, device=dev)
    out_ref = torch.empty((m, hidden_size), dtype=out_dtype, device=dev)

    launcher = compile_w4a16_topk_sum(
        m=m,
        topk=topk,
        hidden_size=hidden_size,
        element_dtype=element_dtype,
        full_rotation=full_rotation,
        intermediate_hadamard=intermediate_hadamard,
        num_experts=num_experts,
        route_num_experts=num_experts if mapped else 0,
        route_ids_dtype=torch.int64,
        use_expert_map=mapped,
        broadcast_svh=broadcast_svh,
        float32_output=float32_output,
        apply_topk_weights=not full_rotation,
    )

    def _launch(ids: torch.Tensor, dst: torch.Tensor) -> None:
        _w4a16_topk_sum_launch_flat(
            fc2_out=fc2_out,
            output=dst,
            m=m,
            topk=topk,
            hidden_size=hidden_size,
            element_dtype=element_dtype,
            stream_int=torch.cuda.current_stream(dev).cuda_stream,
            full_rotation=full_rotation,
            intermediate_hadamard=intermediate_hadamard,
            num_experts=num_experts,
            topk_weights=topk_weights,
            route_expert_ids=ids,
            expert_map=expert_map,
            svh_table=svh_table,
            launcher=launcher,
        )

    # Reference: only route (0, 0) is active (expert 1); all other routes are -1.
    ref_ids = torch.full((m, topk), -1, dtype=torch.int64, device=dev)
    ref_ids[0, 0] = 1
    _launch(ref_ids, out_ref)
    _launch(topk_ids, out_actual)
    torch.cuda.synchronize(dev)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _launch(topk_ids, out_actual)
    torch.cuda.synchronize(dev)

    topk_ids.copy_(_out_of_int32_ids((m, topk), dev))
    out_actual.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize(dev)

    torch.testing.assert_close(out_actual, out_ref, atol=0, rtol=0)
    assert torch.all(out_actual[1] == 0)


def test_w4a16_tc_decode_direct_int64_outside_int32_captured_replay() -> None:
    """Direct TC-decode path (execution.py) must validate INT64 IDs before int32 cast."""
    dev = require_b12x()
    torch.manual_seed(20261129)
    m, topk, experts = 2, 2, 4
    hidden_size, intermediate_size = 256, 128

    w13 = torch.randint(
        1,
        255,
        (experts, 2 * intermediate_size, hidden_size // 2),
        dtype=torch.uint8,
        device=dev,
    )
    w2 = torch.randint(
        1,
        255,
        (experts, hidden_size, intermediate_size // 2),
        dtype=torch.uint8,
        device=dev,
    )
    w13_scale = torch.full(
        (experts, 2 * intermediate_size, hidden_size // 32),
        127,
        dtype=torch.uint8,
        device=dev,
    )
    w2_scale = torch.full(
        (experts, hidden_size, intermediate_size // 32),
        127,
        dtype=torch.uint8,
        device=dev,
    )
    w13_gscale = torch.ones(experts, dtype=torch.float32, device=dev)
    w2_gscale = torch.ones(experts, dtype=torch.float32, device=dev)
    prepared = prepare_w4a16_packed_weights(
        w13,
        w13_scale,
        w13_gscale,
        w2,
        w2_scale,
        w2_gscale,
        activation="silu",
        params_dtype=torch.bfloat16,
        source_format="fp4_e8m0_k32",
    )
    buffers = make_w4a16_buffers(
        prepared,
        m=m,
        topk=topk,
        dtype=torch.bfloat16,
        device=dev,
    )
    x = torch.randn((m, hidden_size), dtype=torch.bfloat16, device=dev) * 0.5
    topk_weights = torch.full((m, topk), 0.75, dtype=torch.float32, device=dev)
    topk_ids = torch.zeros((m, topk), dtype=torch.int64, device=dev)
    ref_ids = torch.full((m, topk), -1, dtype=torch.int64, device=dev)
    ref_ids[0, 0] = 1

    def _run(ids: torch.Tensor) -> torch.Tensor:
        return run_w4a16_moe(
            x,
            prepared,
            topk_weights,
            ids,
            activation="silu",
            route_mode="direct",
            intermediate_cache13=buffers.intermediate_cache13,
            intermediate_cache2=buffers.intermediate_cache2,
            output=buffers.output,
            fc1_c_tmp=buffers.fc1_c_tmp,
            fc2_c_tmp=buffers.fc2_c_tmp,
            packed_route_indices=buffers.packed_route_indices,
            block_expert_ids=buffers.block_expert_ids,
            packed_route_count=buffers.packed_route_count,
            expert_offsets=buffers.expert_offsets,
            expert_counts=buffers.expert_counts,
        )

    ref_out = _run(ref_ids).clone()
    _run(topk_ids)
    torch.cuda.synchronize(dev)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run(topk_ids)
    torch.cuda.synchronize(dev)

    topk_ids.copy_(_out_of_int32_ids((m, topk), dev))
    buffers.output.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize(dev)

    torch.testing.assert_close(buffers.output, ref_out, atol=0, rtol=0)
    assert torch.all(buffers.output[1] == 0)
