"""CPU unit and contract tests for SM-P2P PCIe ``all_gather_to_dst`` (zero ``dma_copy``)."""

from __future__ import annotations

import ast
import ctypes
from pathlib import Path

import pytest
import torch

from b12x.comm import pcie
from b12x.comm.pcie._dcp_cute_common import signal_bytes
from b12x.comm.pcie._sm_allgather_cute import _MAX_BLOCKS, _SmP2PAllGatherLaunch
from b12x.comm.pcie.pcie_sm_allgather import (
    DEFAULT_BLOCK_LIMIT,
    DEFAULT_THREADS,
    PCIeSmP2PAllGather,
    SCRATCH_ALIGN,
    SUPPORTED_WORLD_SIZES,
    _sm_allgather_layout,
    sm_all_gather_reference,
)


def _cpu_channel(
    *,
    rank: int = 0,
    world_size: int = 2,
    max_bytes: int = 16 << 20,
    blocks: int = DEFAULT_BLOCK_LIMIT,
    threads: int = DEFAULT_THREADS,
) -> PCIeSmP2PAllGather:
    layout = _sm_allgather_layout(max_bytes=max_bytes, world_size=world_size)
    sig_ptrs = tuple(0x1000_0000 + r * 0x0100_0000 for r in range(world_size))
    stg_ptrs = tuple(ptr + layout.staging_offset for ptr in sig_ptrs)
    return PCIeSmP2PAllGather(
        rank=rank,
        world_size=world_size,
        device="cpu",
        max_bytes=max_bytes,
        signal_ptrs=sig_ptrs,
        staging_ptrs=stg_ptrs,
        blocks=blocks,
        threads=threads,
    )


def test_lazy_api_exports_sm_p2p_allgather():
    assert pcie.SmP2PAllGather is PCIeSmP2PAllGather
    assert pcie.sm_all_gather_reference is sm_all_gather_reference
    assert PCIeSmP2PAllGather.SM_P2P_ALL_GATHER is True
    assert PCIeSmP2PAllGather.USES_DMA_COPY is False


@pytest.mark.parametrize("world_size", SUPPORTED_WORLD_SIZES)
def test_sm_allgather_layout_alignment_and_capacity(world_size: int):
    chunk_bytes = 8 << 20
    max_bytes = world_size * chunk_bytes
    layout = _sm_allgather_layout(max_bytes=max_bytes, world_size=world_size)
    assert layout.shard_capacity == chunk_bytes
    assert layout.shard_capacity % SCRATCH_ALIGN == 0
    assert layout.staging_offset >= signal_bytes(_MAX_BLOCKS)
    assert layout.staging_offset % SCRATCH_ALIGN == 0
    assert layout.staging_bytes == (world_size - 1) * layout.shard_capacity
    assert layout.slab_bytes == layout.staging_offset + layout.staging_bytes


def test_sm_allgather_source_has_zero_dma_copy_and_zero_wait_pdl_false():
    pcie_dir = Path(pcie.__file__).resolve().parent
    for fname in ("pcie_sm_allgather.py", "_sm_allgather_cute.py"):
        src = (pcie_dir / fname).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                assert node.id not in ("cudaMemcpyAsync", "dma_copy", "DmaKernels")
            elif isinstance(node, ast.Attribute):
                assert node.attr not in ("cudaMemcpyAsync", "dma_copy")
            elif isinstance(node, ast.keyword):
                if node.arg == "wait_pdl":
                    assert not (
                        isinstance(node.value, ast.Constant) and node.value.value is False
                    ), f"{fname} must never pass wait_pdl=False"
        # Ensure system-scope barrier is used in the CuTe DSL kernel.
        if fname == "_sm_allgather_cute.py":
            assert "block_pair_barrier" in src
            assert "ld_global_cg_v4_u32" in src
            assert "st_global_v4_u32" in src


def test_sm_allgather_kernel_constructor_validation():
    launch = _SmP2PAllGatherLaunch(world_size=2, rank=1, threads=256)
    assert launch._world_size == 2
    assert launch._rank == 1
    assert launch._threads == 256

    with pytest.raises(ValueError, match="world_size"):
        _SmP2PAllGatherLaunch(world_size=1, rank=0)
    with pytest.raises(ValueError, match="invalid rank"):
        _SmP2PAllGatherLaunch(world_size=2, rank=2)
    with pytest.raises(ValueError, match="threads"):
        _SmP2PAllGatherLaunch(world_size=2, rank=0, threads=48)


@pytest.mark.parametrize("world_size", (2, 3, 4))
def test_sm_allgather_multi_rank_protocol_matches_reference(world_size: int):
    """Simulate the exact Phase-1 push -> barrier -> Phase-2 copy slot mapping across ranks."""
    torch.manual_seed(42 + world_size)
    max_chunk_bytes = 64 * 1024
    max_bytes = world_size * max_chunk_bytes
    layout = _sm_allgather_layout(max_bytes=max_bytes, world_size=world_size)

    # Allocate real host staging slabs so pointer arithmetic can be simulated byte-for-byte.
    staging_slabs = [
        torch.zeros(layout.staging_bytes, dtype=torch.uint8) for _ in range(world_size)
    ]
    staging_ptrs = tuple(int(s.data_ptr()) for s in staging_slabs)
    signal_ptrs = tuple(0x2000_0000 + r * 0x0010_0000 for r in range(world_size))

    channels = [
        PCIeSmP2PAllGather(
            rank=r,
            world_size=world_size,
            device="cpu",
            max_bytes=max_bytes,
            signal_ptrs=signal_ptrs,
            staging_ptrs=staging_ptrs,
            blocks=16,
            threads=128,
        )
        for r in range(world_size)
    ]

    # Exercise back-to-back calls with varying chunk sizes (full chunk + remainder chunk).
    for shape in ((8, 256), (3, 192)):
        rank_inputs = [
            torch.randint(
                -1000, 1000, shape, dtype=torch.int16
            ).view(torch.bfloat16).contiguous()
            for _ in range(world_size)
        ]
        expected = sm_all_gather_reference(rank_inputs)
        rank_outputs = [
            torch.empty((world_size, *shape), dtype=torch.bfloat16)
            for _ in range(world_size)
        ]

        recorded_calls: list[dict] = []

        def _make_phase1_recorder(r: int):
            def _launcher(
                src_ptr,
                dst_ptr,
                stg_ptrs,
                sig_ptrs,
                *,
                shard_bytes,
                shard_capacity,
                blocks,
            ):
                assert tuple(stg_ptrs) == staging_ptrs
                assert tuple(sig_ptrs) == signal_ptrs
                assert blocks == 16
                assert shard_capacity == layout.shard_capacity
                # Phase 1: copy src -> remote peer staging slots + own dst[r].
                src_buf = (ctypes.c_uint8 * shard_bytes).from_address(src_ptr)
                src_bytes = bytes(src_buf)
                for step in range(1, world_size):
                    peer = (r + step) % world_size
                    remote_slot = r if r < peer else (r - 1)
                    off = remote_slot * shard_capacity
                    staging_slabs[peer][off : off + shard_bytes] = torch.frombuffer(
                        bytearray(src_bytes), dtype=torch.uint8
                    )
                own_dst = (ctypes.c_uint8 * shard_bytes).from_address(
                    dst_ptr + r * shard_bytes
                )
                ctypes.memmove(own_dst, src_bytes, shard_bytes)
                recorded_calls.append(
                    {"rank": r, "dst_ptr": dst_ptr, "shard_bytes": shard_bytes}
                )

            return _launcher

        # Run Phase 1 on all ranks via all_gather_to_dst (accepting optional plan=None).
        for r in range(world_size):
            ret = channels[r].all_gather_to_dst(
                rank_inputs[r],
                plan=None,
                out=rank_outputs[r],
                launcher=_make_phase1_recorder(r),
            )
            assert ret is rank_outputs[r]

        # Mid-barrier completed: run Phase 2 on all ranks reading local staging -> dst[peer].
        for entry in recorded_calls:
            r = entry["rank"]
            dst_ptr = entry["dst_ptr"]
            shard_bytes = entry["shard_bytes"]
            for step in range(1, world_size):
                peer = (r + step) % world_size
                local_slot = peer if peer < r else (peer - 1)
                off = local_slot * layout.shard_capacity
                received = bytes(staging_slabs[r][off : off + shard_bytes].tolist())
                peer_dst = (ctypes.c_uint8 * shard_bytes).from_address(
                    dst_ptr + peer * shard_bytes
                )
                ctypes.memmove(peer_dst, received, shard_bytes)

        for r in range(world_size):
            assert torch.equal(
                rank_outputs[r].view(torch.uint8), expected.view(torch.uint8)
            )


def test_sm_allgather_validation_capture_and_close():
    ch = _cpu_channel(rank=0, world_size=2, max_bytes=4096)
    assert ch.shard_capacity == 2048
    assert ch.blocks == DEFAULT_BLOCK_LIMIT
    assert ch.threads == DEFAULT_THREADS

    good = torch.zeros((4, 64), dtype=torch.bfloat16)  # 512 B
    assert ch.should_all_gather(good)
    assert not ch.should_all_gather(torch.zeros((1, 4), dtype=torch.bfloat16))  # 8 B < 16 B
    assert not ch.should_all_gather(torch.zeros((2048,), dtype=torch.bfloat16))  # 4096 B > 2048 B

    # Auto-allocated output when out=None.
    called = []
    out = ch.all_gather_to_dst(good, launcher=lambda *a, **kw: called.append(kw))
    assert out.shape == (2, 4, 64)
    assert out.dtype == torch.bfloat16
    assert called == [{"shard_bytes": 512, "shard_capacity": 2048, "blocks": DEFAULT_BLOCK_LIMIT}]

    # Overlap rejection.
    combined = torch.zeros((2, 4, 64), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="overlaps"):
        ch.all_gather_to_dst(combined[0], out=combined, launcher=lambda *a, **kw: None)

    # Shape/dtype/alignment/capacity rejections.
    with pytest.raises(ValueError, match="output shape"):
        ch.all_gather_to_dst(good, out=torch.zeros((3, 4, 64), dtype=torch.bfloat16), launcher=lambda *a, **kw: None)
    with pytest.raises(ValueError, match="output dtype"):
        ch.all_gather_to_dst(good, out=torch.zeros((2, 4, 64), dtype=torch.float16), launcher=lambda *a, **kw: None)
    with pytest.raises(ValueError, match="16-byte aligned"):
        ch.all_gather_to_dst(torch.zeros((4,), dtype=torch.bfloat16), launcher=lambda *a, **kw: None)
    with pytest.raises(ValueError, match="exceeds channel shard_capacity"):
        ch.all_gather_to_dst(torch.zeros((2048,), dtype=torch.bfloat16), launcher=lambda *a, **kw: None)

    # capture(stream=None) nesting guard.
    with ch.capture(stream=None) as ctx:
        assert ctx is ch
        with pytest.raises(RuntimeError, match="overlapping"):
            with ch.capture():
                pass

    # Closed channel rejection.
    ch.close()
    with pytest.raises(RuntimeError, match="closed"):
        ch.all_gather_to_dst(good, launcher=lambda *a, **kw: None)
    with pytest.raises(RuntimeError, match="closed"):
        with ch.capture():
            pass


def test_sm_allgather_capture_contract_and_close_guards(monkeypatch):
    import contextlib
    from types import SimpleNamespace
    from b12x.comm.pcie import pcie_sm_allgather as mod

    ch = _cpu_channel(rank=0, world_size=2, max_bytes=4096)
    good = torch.zeros((4, 64), dtype=torch.bfloat16)  # 512 B
    out = torch.empty((2, 4, 64), dtype=torch.bfloat16)

    # 1. Stream capturing without channel.capture() fails closed.
    monkeypatch.setattr(mod, "_is_current_stream_capturing", lambda _dev: True)
    with pytest.raises(RuntimeError, match="requires channel.capture"):
        ch.all_gather_to_dst(good, out=out, launcher=lambda *a, **kw: None)

    # 2. out=None inside capture() fails closed.
    monkeypatch.setattr(mod, "_is_current_stream_capturing", lambda _dev: False)
    with ch.capture():
        with pytest.raises(ValueError, match="pre-allocated out"):
            ch.all_gather_to_dst(good, out=None, launcher=lambda *a, **kw: None)
        # 3. close() inside capture() fails closed.
        with pytest.raises(RuntimeError, match="cannot close"):
            ch.close()

    # 4. Unprepared launcher during capture() fails closed without compiling.
    compile_calls = []
    monkeypatch.setattr(
        mod,
        "_get_compiled_sm_p2p_all_gather",
        lambda **kw: compile_calls.append(kw) or (lambda *a, **kw2: None),
    )
    monkeypatch.setattr(mod, "_device_guard", lambda _dev: contextlib.nullcontext())
    monkeypatch.setattr(mod, "_is_current_stream_capturing", lambda _dev: False)

    cuda_ch = _cpu_channel(rank=0, world_size=2, max_bytes=4096)
    cuda_ch.device = torch.device("cuda", 1)

    class _FakeCudaTensor:
        def __init__(self, shape, dtype, device, ptr):
            self.shape = shape
            self.dtype = dtype
            self.device = device
            self._ptr = ptr
            self.fake_mode = True

        def is_contiguous(self):
            return True

        def numel(self):
            n = 1
            for d in self.shape:
                n *= d
            return n

        def element_size(self):
            return torch.tensor([], dtype=self.dtype).element_size()

        def data_ptr(self):
            return self._ptr

    inp_f = _FakeCudaTensor((4, 64), torch.bfloat16, cuda_ch.device, 0x10000)
    out_f = _FakeCudaTensor((2, 4, 64), torch.bfloat16, cuda_ch.device, 0x20000)
    with cuda_ch.capture():
        with pytest.raises(RuntimeError, match="prepare_kernel"):
            cuda_ch.all_gather_to_dst(inp_f, out=out_f)
    assert compile_calls == []

    # 5. capture(stream=...) accepts a dedicated non-current stream at entry (validating
    # device ownership) and enforces stream handle match inside all_gather_to_dst() during capture.
    current_stream_id = {"id": 100}
    monkeypatch.setattr(
        mod,
        "_current_stream_key",
        lambda _dev, stream=None: current_stream_id["id"]
        if stream is None
        else int(stream.cuda_stream),
    )
    with pytest.raises(ValueError, match="channel device"):
        with cuda_ch.capture(stream=SimpleNamespace(device=torch.device("cuda", 0), cuda_stream=100)):
            pass

    comm_stream = SimpleNamespace(device=torch.device("cuda", 1), cuda_stream=200)
    cuda_ch._prepared_launcher = lambda *a, **kw: None
    with cuda_ch.capture(stream=comm_stream) as ctx:
        assert ctx is cuda_ch
        assert cuda_ch._capture_stream is comm_stream
        # While capturing on a different stream (100 != 200), all_gather_to_dst() fails closed.
        monkeypatch.setattr(mod, "_is_current_stream_capturing", lambda _dev: True)
        with pytest.raises(ValueError, match="current CUDA stream"):
            cuda_ch.all_gather_to_dst(inp_f, out=out_f)
        # Once torch.cuda.graph(..., stream=comm_stream) makes comm_stream current, launch succeeds.
        current_stream_id["id"] = 200
        assert cuda_ch.all_gather_to_dst(inp_f, out=out_f) is out_f
    assert cuda_ch._capture_stream is None
    monkeypatch.setattr(mod, "_is_current_stream_capturing", lambda _dev: False)

    # 6. close() clears retained _prepared_launcher.
    cuda_ch._prepared_launcher = lambda *a, **kw: None
    cuda_ch.close()
    assert cuda_ch._prepared_launcher is None


def test_sm_allgather_retains_launcher_across_eviction_and_frozen_guard(monkeypatch):
    """Verify prepare_kernel() is idempotent and retains launcher across evict_unretained + frozen guard."""
    import contextlib
    from b12x._lib.program_cache import evict_unretained
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.comm.pcie import _sm_allgather_cute as cute_mod
    from b12x.comm.pcie import pcie_sm_allgather as mod

    compile_specs = []
    launched = []

    def fake_b12x_compile(launch, *args, compile_spec=None, **kwargs):
        compile_specs.append(compile_spec)

        def raw(*call_args):
            launched.append(call_args)

        return raw

    monkeypatch.setattr(cute_mod, "b12x_compile", fake_b12x_compile)
    monkeypatch.setattr(cute_mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(cute_mod, "require_min_compute_sms", lambda *a, **kw: None)
    monkeypatch.setattr(mod, "_device_guard", lambda _dev: contextlib.nullcontext())
    monkeypatch.setattr(mod, "_is_current_stream_capturing", lambda _dev: False)

    cute_mod._get_compiled_sm_p2p_all_gather.cache_clear()
    try:
        ch0 = _cpu_channel(rank=0, world_size=2, max_bytes=4096, blocks=16, threads=128)
        ch0.device = torch.device("cuda", 0)
        ch1 = _cpu_channel(rank=0, world_size=2, max_bytes=4096, blocks=16, threads=128)
        ch1.device = torch.device("cuda", 1)

        ch0.prepare_kernel()
        ch1.prepare_kernel()
        assert len(compile_specs) == 2
        assert '"device_index",0' in compile_specs[0].json_key
        assert '"device_index",1' in compile_specs[1].json_key
        assert compile_specs[0].hash_key != compile_specs[1].hash_key
        retained = ch0._prepared_launcher
        assert retained is not None

        # Evict global @program_cache entries, then freeze kernel resolution.
        evict_unretained(frozenset())
        with kernel_resolution_guard("frozen"):
            # Idempotent prepare_kernel() must NOT recompile or raise.
            ch0.prepare_kernel()
            assert ch0._prepared_launcher is retained

            # Launching all_gather_to_dst() uses the retained launcher under frozen guard.
            class _FakeTensor:
                def __init__(self, shape, ptr):
                    self.shape = shape
                    self.dtype = torch.bfloat16
                    self.device = ch0.device
                    self._ptr = ptr
                    self.fake_mode = True

                def is_contiguous(self):
                    return True

                def numel(self):
                    n = 1
                    for d in self.shape:
                        n *= d
                    return n

                def element_size(self):
                    return 2

                def data_ptr(self):
                    return self._ptr

            inp = _FakeTensor((4, 64), 0x10000)
            out = _FakeTensor((2, 4, 64), 0x20000)
            with ch0.capture():
                ret = ch0.all_gather_to_dst(inp, out=out)
            assert ret is out
            assert len(launched) == 1
        assert len(compile_specs) == 2
    finally:
        cute_mod._get_compiled_sm_p2p_all_gather.cache_clear()


def test_sm_allgather_from_exchange_group_contract_and_device_guard(monkeypatch):
    import contextlib
    from b12x.comm.pcie import pcie_sm_allgather as mod
    from b12x.comm.pcie.pcie_oneshot import _OwnedSharedBuffer

    guard_devices: list[torch.device] = []
    set_devices: list[int] = []

    @contextlib.contextmanager
    def recording_guard(dev):
        guard_devices.append(dev)
        yield

    class FakeIPC:
        def cudaSetDevice(self, dev: int):
            set_devices.append(dev)

    monkeypatch.setattr(mod, "_device_guard", recording_guard)
    monkeypatch.setattr("torch.distributed.get_rank", lambda group=None: 1)
    monkeypatch.setattr("torch.distributed.get_world_size", lambda group=None: 3)
    monkeypatch.setattr(mod, "get_visible_sm_count", lambda _dev: 170)

    # First call is contract check, second call is SM count gathering.
    gather_responses = [
        [(3 * 4096, 256, 128), (3 * 4096, 256, 128), (3 * 4096, 256, 128)],
        [170, 96, 140],
    ]
    gather_idx = {"i": 0}

    def fake_broadcast_gather(local_obj, _group):
        resp = gather_responses[gather_idx["i"]]
        gather_idx["i"] += 1
        return resp

    monkeypatch.setattr(mod, "_broadcast_gather_object", fake_broadcast_gather)
    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_oneshot._broadcast_gather_object",
        fake_broadcast_gather,
    )
    monkeypatch.setattr(
        mod.PCIeOneshotAllReduce,
        "_allocate_shared_buffer",
        staticmethod(
            lambda group, size, *, zero_fill, ipc: _OwnedSharedBuffer(
                local_ptr=0x10000,
                peer_ptrs=(0x10000, 0x20000, 0x30000),
                remote_ptrs=(0x10000, 0x30000),
                nbytes=size,
            )
        ),
    )

    ch = PCIeSmP2PAllGather.from_exchange_group(
        exchange_group=object(),
        device=torch.device("cuda", 2),
        max_bytes=3 * 4096,
        ipc=FakeIPC(),
    )
    assert guard_devices == [torch.device("cuda", 2)]
    assert set_devices == [2]
    assert ch.blocks == 96  # negotiated min(gathered_sms) across heterogeneous peers
    assert ch.rank == 1
    assert ch.world_size == 3

    # Divergent contract across ranks raises RuntimeError before allocation.
    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_oneshot._broadcast_gather_object",
        lambda _local, _group: [(3 * 4096, 256, 128), (3 * 8192, 256, 128), (3 * 4096, 256, 128)],
    )
    with pytest.raises(RuntimeError, match="contract differs"):
        PCIeSmP2PAllGather.from_exchange_group(
            exchange_group=object(),
            device=torch.device("cuda", 2),
            max_bytes=3 * 4096,
            ipc=FakeIPC(),
        )


def test_allocate_shared_buffer_syncs_stream0_and_falls_back_to_device_sync(monkeypatch):
    """Verify _allocate_shared_buffer synchronizes after zero_fill cudaMemset before IPC handle export."""
    from b12x.comm.pcie._cuda_ipc import CudaRTLibrary
    from b12x.comm.pcie.pcie_oneshot import PCIeOneshotAllReduce

    assert any(
        spec.name == "cudaStreamSynchronize" for spec in CudaRTLibrary._FUNCTIONS
    )
    assert hasattr(CudaRTLibrary, "cudaStreamSynchronize")

    monkeypatch.setattr("torch.distributed.get_world_size", lambda group=None: 2)
    monkeypatch.setattr("torch.distributed.get_rank", lambda group=None: 0)
    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_oneshot._broadcast_gather_object",
        lambda local_object, group: (
            [local_object, ()]
            if isinstance(local_object, tuple)
            else [local_object, b"remote"]
        ),
    )

    events_stream: list[tuple] = []

    class StreamSyncIPC:
        def cudaMalloc(self, size):
            events_stream.append(("cudaMalloc", size))
            return 0x10000

        def cudaMemset(self, ptr, value, size):
            events_stream.append(("cudaMemset", ptr, value, size))

        def cudaStreamSynchronize(self, stream=0):
            events_stream.append(("cudaStreamSynchronize", stream))

        def cudaIpcGetMemHandleBytes(self, ptr):
            events_stream.append(("cudaIpcGetMemHandleBytes", ptr))
            return b"local"

        def cudaIpcOpenMemHandleBytes(self, handle):
            return 0x20000

        def cudaIpcCloseMemHandle(self, ptr):
            pass

        def cudaFree(self, ptr):
            pass

    PCIeOneshotAllReduce._allocate_shared_buffer(
        object(), 4096, zero_fill=True, ipc=StreamSyncIPC()
    )
    assert events_stream[:4] == [
        ("cudaMalloc", 4096),
        ("cudaMemset", 0x10000, 0, 4096),
        ("cudaStreamSynchronize", 0),
        ("cudaIpcGetMemHandleBytes", 0x10000),
    ]

    events_dev: list[tuple] = []

    class DeviceSyncFallbackIPC:
        def cudaMalloc(self, size):
            events_dev.append(("cudaMalloc", size))
            return 0x30000

        def cudaMemset(self, ptr, value, size):
            events_dev.append(("cudaMemset", ptr, value, size))

        def cudaDeviceSynchronize(self):
            events_dev.append(("cudaDeviceSynchronize",))

        def cudaIpcGetMemHandleBytes(self, ptr):
            events_dev.append(("cudaIpcGetMemHandleBytes", ptr))
            return b"local"

        def cudaIpcOpenMemHandleBytes(self, handle):
            return 0x40000

        def cudaIpcCloseMemHandle(self, ptr):
            pass

        def cudaFree(self, ptr):
            pass

    PCIeOneshotAllReduce._allocate_shared_buffer(
        object(), 4096, zero_fill=True, ipc=DeviceSyncFallbackIPC()
    )
    assert events_dev[:4] == [
        ("cudaMalloc", 4096),
        ("cudaMemset", 0x30000, 0, 4096),
        ("cudaDeviceSynchronize",),
        ("cudaIpcGetMemHandleBytes", 0x30000),
    ]


def _sm_allgather_multigpu_worker(rank: int, world_size: int, port: int) -> None:
    import os
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    channel = None
    try:
        max_bytes = world_size * (1 << 20)
        channel = PCIeSmP2PAllGather.from_exchange_group(
            exchange_group=dist.group.WORLD,
            device=device,
            max_bytes=max_bytes,
        )
        channel.prepare_kernel()

        # Eager parity across variable int32 shard sizes.
        for shape in ((16, 256), (5, 192)):
            local_in = torch.arange(
                shape[0] * shape[1], dtype=torch.int32, device=device
            ).view(shape) + rank * 1_000_000
            out = torch.empty((world_size, *shape), dtype=torch.int32, device=device)
            ret = channel.all_gather_to_dst(local_in, out=out)
            assert ret is out
            torch.cuda.synchronize(device)
            expected = sm_all_gather_reference(
                [
                    torch.arange(shape[0] * shape[1], dtype=torch.int32).view(shape)
                    + r * 1_000_000
                    for r in range(world_size)
                ]
            )
            assert torch.equal(out.cpu(), expected)

        # Dedicated-stream CUDA graph capture & replay parity.
        comm_stream = torch.cuda.Stream(device=device)
        g_in = torch.arange(8 * 128, dtype=torch.int32, device=device).view(8, 128) + rank * 500_000
        g_out = torch.empty((world_size, 8, 128), dtype=torch.int32, device=device)
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with channel.capture(stream=comm_stream):
            with torch.cuda.graph(graph, stream=comm_stream):
                channel.all_gather_to_dst(g_in, out=g_out)
        for step in (1, 2):
            g_in.copy_(
                torch.arange(8 * 128, dtype=torch.int32, device=device).view(8, 128)
                + rank * 500_000
                + step * 10_000
            )
            g_out.zero_()
            graph.replay()
            torch.cuda.synchronize(device)
            expected = sm_all_gather_reference(
                [
                    torch.arange(8 * 128, dtype=torch.int32).view(8, 128)
                    + r * 500_000
                    + step * 10_000
                    for r in range(world_size)
                ]
            )
            assert torch.equal(g_out.cpu(), expected)
    finally:
        if channel is not None:
            channel.close()
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.cuda.device_count() < 2,
    reason="requires >= 2 CUDA GPUs for multi-GPU SM-P2P AllGather",
)
def test_sm_allgather_multigpu_eager_and_cuda_graph():
    """Multi-GPU SM12x functional & dedicated-stream CUDAGraph parity test."""
    import socket
    import torch.multiprocessing as mp

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    mp.spawn(_sm_allgather_multigpu_worker, args=(2, port), nprocs=2, join=True)
