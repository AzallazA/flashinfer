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
