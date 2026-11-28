"""Unit and multi-GPU tests for PCIeDmaAllReduce.all_gather."""

from __future__ import annotations

import os
import socket
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from b12x.comm.pcie._dma_preparation import (
    _DmaExecutionState,
    plan as dma_plan,
    prepared_call,
    query_from_metadata,
)
from b12x.comm.pcie._tuning import PcieQuery
from b12x.comm.pcie.pcie_dma import PCIeDmaAllReduce
from b12x.preparation import FrozenMapping, Plan, PreparationSession


_skip_unless_pcie_dma_gpu = pytest.mark.skipif(
    os.getenv("B12X_RUN_PCIE_DMA_TEST") != "1",
    reason="set B12X_RUN_PCIE_DMA_TEST=1 to run PCIe ring DMA GPU tests",
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _stub_channel(world_size: int = 4, max_bytes: int = 4096) -> PCIeDmaAllReduce:
    runtime = PCIeDmaAllReduce.__new__(PCIeDmaAllReduce)
    runtime.rank = 0
    runtime.world_size = world_size
    runtime.device = torch.device("cpu")
    runtime.max_bytes = max_bytes
    runtime.shard_capacity = max_bytes // world_size
    runtime.min_bytes = 0
    runtime._closed = False
    runtime._capture_context_depth = 0
    return runtime


def _stub_prepared_plan(runtime: PCIeDmaAllReduce) -> tuple[Plan, _DmaExecutionState]:
    query = PcieQuery(
        surface="DmaAllReduce.all_reduce",
        world_size=runtime.world_size,
        rank=runtime.rank,
        topology="pcie_ipc",
        call=FrozenMapping({"wire_mode": ""}),
        setup=FrozenMapping({}),
    )
    state = _DmaExecutionState(query=query, runtime=runtime, launchers=None)
    plan = SimpleNamespace(
        _prepared_state=state,
        contract=SimpleNamespace(component_id="comm.pcie"),
        device=runtime.device,
    )
    return plan, state


@pytest.mark.parametrize("world_size", [2, 4])
def test_should_all_gather_contract(world_size: int) -> None:
    runtime = _stub_channel(world_size=world_size, max_bytes=world_size * 512)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        valid = torch.zeros((4, 16), dtype=dtype)
        assert runtime.should_all_gather(valid)

    probe = torch.zeros((4, 16), dtype=torch.bfloat16)
    assert not runtime.should_all_gather(probe[:0])
    assert not runtime.should_all_gather(torch.zeros((1, 6), dtype=torch.bfloat16))
    assert not runtime.should_all_gather(probe.transpose(0, 1))
    assert not runtime.should_all_gather(
        torch.zeros((4, 16), dtype=torch.float8_e4m3fn)
    )
    assert not runtime.should_all_gather(torch.zeros((16, 16), dtype=torch.float32))
    runtime._closed = True
    assert not runtime.should_all_gather(probe)


def test_all_gather_rejects_invalid_and_aliased_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _stub_channel(world_size=4, max_bytes=4096)
    _, state = _stub_prepared_plan(runtime)
    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_dma.require_prepared",
        lambda _plan, _component, _device: state,
    )
    monkeypatch.setattr(torch.cuda, "set_device", lambda _device: None)

    inp = torch.zeros((4, 16), dtype=torch.bfloat16)
    for bad_out in (
        torch.empty((3, 4, 16), dtype=torch.bfloat16),
        torch.empty((4, 4, 16), dtype=torch.float16),
        torch.empty((4, 16, 4), dtype=torch.bfloat16).transpose(1, 2),
    ):
        with pytest.raises(ValueError, match="contiguous"):
            runtime.all_gather(inp, plan=None, out=bad_out)  # type: ignore[arg-type]

    backing = torch.zeros((4, 4, 16), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="disjoint"):
        runtime.all_gather(backing[1], plan=None, out=backing)  # type: ignore[arg-type]


def _make_distinct_payload(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    rank: int,
    step: int,
    *,
    pieces: int = 1,
) -> torch.Tensor:
    generator = torch.Generator(device=device)
    generator.manual_seed((step << 16) + rank)
    # Bounded integers are represented exactly in all three tested dtypes.
    payload = torch.randint(
        -128, 128, shape, dtype=torch.int16, device=device, generator=generator
    ).to(dtype)
    # The shard is divisible by pieces in the explicit piece test. Stamp its
    # boundaries with unique rank/piece tags as well as the random payload.
    flat = payload.view(-1)
    for piece, chunk in enumerate(flat.chunk(pieces)):
        chunk[0] = rank * pieces + piece
    return payload


def _assert_gather_equal(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert torch.equal(actual, expected), "all-gather payload differs"


def test_four_piece_payload_detects_wrong_piece() -> None:
    shard = _make_distinct_payload(
        (2048, 5120), torch.bfloat16, torch.device("cpu"), 0, 204, pieces=4
    )
    pieces = shard.view(4, -1)
    for index, first in enumerate(pieces):
        for second in pieces[index + 1 :]:
            assert not torch.equal(first, second)
    wrong = pieces.clone()
    wrong[2].copy_(wrong[1])
    with pytest.raises(AssertionError, match="payload differs"):
        _assert_gather_equal(wrong, pieces)


def _ref_all_gather(inp: torch.Tensor, world_size: int) -> torch.Tensor:
    inp_cpu = inp.detach().cpu()
    parts = [torch.empty_like(inp_cpu) for _ in range(world_size)]
    dist.all_gather(parts, inp_cpu)
    return torch.stack(parts, dim=0).to(inp.device)


def _poison_scratch(dma: PCIeDmaAllReduce, rank: int, world_size: int) -> None:
    scratch_bytes = 2 * (world_size - 1) * dma.shard_capacity
    dma._ipc.cudaMemset(dma._scratch_base[rank], 0xFF, scratch_bytes)
    torch.cuda.synchronize(dma.device)
    dist.barrier()


def _worker(rank: int, world_size: int, port: int) -> None:
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    dma = None
    sess = None
    try:
        max_bytes = 8192 * 5120 * 2
        dma = PCIeDmaAllReduce(
            exchange_group=dist.group.WORLD, max_bytes=max_bytes, device=device, fp8=""
        )
        probe_in = torch.zeros((2048, 5120), dtype=torch.bfloat16, device=device)
        probe_out = torch.empty_like(probe_in)
        plan = dma_plan(
            query_from_metadata(dma, shape=(2048, 5120), dtype=torch.bfloat16),
            runtime=dma,
        )
        sess = PreparationSession(device=device, compile_workers=0, autotune=False)
        sess.prepare(
            (
                plan.request(
                    name="dma_ag",
                    prepare_call=lambda st: prepared_call(
                        st, inp=probe_in, out=probe_out
                    ),
                ),
            )
        )
        dma_stream = torch.cuda.Stream(device=device, priority=-1)
        compute_a = torch.randn((1024, 1024), dtype=torch.bfloat16, device=device)
        compute_b = torch.randn((1024, 1024), dtype=torch.bfloat16, device=device)
        compute_c = torch.empty((1024, 1024), dtype=torch.bfloat16, device=device)
        torch.mm(compute_a, compute_b, out=compute_c)
        torch.cuda.synchronize(device)
        ev0, ev1 = torch.cuda.Event(), torch.cuda.Event()

        cases = [
            ((8, 5120), torch.bfloat16),
            ((512, 5120), torch.bfloat16),
            ((2048, 2688), torch.bfloat16),
            ((2048, 5120), torch.bfloat16),
            ((512, 5120), torch.float16),
            ((256, 5120), torch.float32),
        ]
        for shape, dtype in cases:
            inp = _make_distinct_payload(shape, dtype, device, rank, 1)
            out = torch.empty((world_size, *shape), dtype=dtype, device=device)
            ref = _ref_all_gather(inp, world_size)

            _poison_scratch(dma, rank, world_size)
            with torch.cuda.stream(dma_stream):
                out.view(torch.uint8).fill_(0xFF)
                dma.all_gather(inp, plan=plan, out=out)
            torch.cuda.synchronize(device)
            _assert_gather_equal(out, ref)

            _poison_scratch(dma, rank, world_size)
            graph = torch.cuda.CUDAGraph()
            dma_stream.wait_stream(torch.cuda.current_stream(device))
            with (
                sess.capture(),
                dma.capture(stream=dma_stream),
                torch.cuda.graph(graph, stream=dma_stream),
            ):
                dma.all_gather(inp, plan=plan, out=out)
            for step in range(2, 6):
                inp.copy_(_make_distinct_payload(shape, dtype, device, rank, step))
                out.view(torch.uint8).fill_(0xFF)
                ref = _ref_all_gather(inp, world_size)
                torch.cuda.synchronize(device)
                dist.barrier()
                with torch.cuda.stream(dma_stream):
                    graph.replay()
                torch.cuda.synchronize(device)
                _assert_gather_equal(out, ref)
            graph.reset()

            g_ov = torch.cuda.CUDAGraph()
            with sess.capture(), dma.capture(stream=dma_stream), torch.cuda.graph(g_ov):
                cap_stream = torch.cuda.current_stream(device)
                ev0.record(cap_stream)
                with torch.cuda.stream(dma_stream):
                    dma_stream.wait_event(ev0)
                    dma.all_gather(inp, plan=plan, out=out)
                    ev1.record(dma_stream)
                torch.mm(compute_a, compute_b, out=compute_c)
                cap_stream.wait_event(ev1)
            for step in range(10, 13):
                inp.copy_(_make_distinct_payload(shape, dtype, device, rank, step))
                out.view(torch.uint8).fill_(0xFF)
                ref = _ref_all_gather(inp, world_size)
                torch.cuda.synchronize(device)
                dist.barrier()
                g_ov.replay()
                torch.cuda.synchronize(device)
                _assert_gather_equal(out, ref)
            g_ov.reset()

        # Back-to-back multi-shape graphs + explicit pieces=(1, 4) checks.
        saved_override = dma._pieces_override
        try:
            for pieces_override in (1, 4):
                dma._pieces_override = pieces_override
                inputs = [
                    _make_distinct_payload(
                        shape,
                        torch.bfloat16,
                        device,
                        rank,
                        step,
                        pieces=pieces_override,
                    )
                    for shape, step in zip(
                        ((2048, 5120), (512, 5120)),
                        (200 + pieces_override, 300 + pieces_override),
                        strict=True,
                    )
                ]
                outputs = [inp.new_empty((world_size, *inp.shape)) for inp in inputs]
                references = [_ref_all_gather(inp, world_size) for inp in inputs]
                _poison_scratch(dma, rank, world_size)
                gp = torch.cuda.CUDAGraph()
                dma_stream.wait_stream(torch.cuda.current_stream(device))
                with (
                    sess.capture(),
                    dma.capture(stream=dma_stream),
                    torch.cuda.graph(gp, stream=dma_stream),
                ):
                    for inp, out in zip(inputs, outputs, strict=True):
                        dma.all_gather(inp, plan=plan, out=out)
                with torch.cuda.stream(dma_stream):
                    for out in outputs:
                        out.view(torch.uint8).fill_(0xFF)
                    gp.replay()
                torch.cuda.synchronize(device)
                for out, ref in zip(outputs, references, strict=True):
                    _assert_gather_equal(out, ref)
                gp.reset()
        finally:
            dma._pieces_override = saved_override
        dist.barrier()
    finally:
        if sess is not None:
            sess.close()
        if dma is not None:
            dma.close()
        dist.destroy_process_group()


@_skip_unless_pcie_dma_gpu
def test_pcie_dma_all_gather_4gpu() -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 4:
        pytest.skip("requires four CUDA devices")
    mp.spawn(_worker, args=(4, _free_port()), nprocs=4, join=True)
