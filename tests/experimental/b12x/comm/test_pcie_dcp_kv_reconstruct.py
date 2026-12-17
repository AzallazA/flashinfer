"""CPU unit and contract tests for dynamic-``end_sp`` ``PCIeDCPKVReconstruct``."""

from __future__ import annotations

import ast
import ctypes
from pathlib import Path

import pytest
import torch

from b12x.comm import pcie
from b12x.comm.pcie._dcp_cute_common import signal_bytes
from b12x.comm.pcie._dcp_kv_reconstruct_cute import (
    _DCPKVReconstructLaunch,
    _MAX_BLOCKS,
)
from b12x.comm.pcie.pcie_dcp_kv_reconstruct import (
    DEFAULT_BLOCK_LIMIT,
    DEFAULT_MAX_SHARD_BYTES,
    DEFAULT_THREADS,
    PCIeDCPKVReconstruct,
    SCRATCH_ALIGN,
    SUPPORTED_WORLD_SIZES,
    _dcp_kv_reconstruct_layout,
    compute_chunk_superpages,
    dcp_kv_reconstruct_reference,
)


def _cpu_channel(
    *,
    rank: int = 0,
    world_size: int = 3,
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
    blocks: int = DEFAULT_BLOCK_LIMIT,
    threads: int = DEFAULT_THREADS,
) -> PCIeDCPKVReconstruct:
    layout = _dcp_kv_reconstruct_layout(
        max_shard_bytes=max_shard_bytes, world_size=world_size
    )
    sig_ptrs = tuple(0x1000_0000 + r * 0x0400_0000 for r in range(world_size))
    stg_ptrs = tuple(ptr + layout.staging_offset for ptr in sig_ptrs)
    return PCIeDCPKVReconstruct(
        rank=rank,
        world_size=world_size,
        device="cpu",
        max_shard_bytes=max_shard_bytes,
        signal_ptrs=sig_ptrs,
        staging_ptrs=stg_ptrs,
        blocks=blocks,
        threads=threads,
    )


def _simulate_kernel_multi_rank(
    channels: list[PCIeDCPKVReconstruct],
    staging_slabs: list[torch.Tensor],
    rank_caches: list[torch.Tensor],
    rank_page_tables: list[torch.Tensor],
    rank_dsts: list[torch.Tensor],
    start_sp: torch.Tensor,
    end_sp: torch.Tensor,
    *,
    max_superpages: int,
    local_page_bytes: int,
    group_bytes: int,
) -> dict[str, list[int]]:
    """Simulate the exact CuTe DSL chunk loop, barrier epochs, and vector math on CPU."""
    world_size = len(channels)
    recorded: list[dict] = []

    def _make_recorder(r: int):
        def _launcher(
            cache_ptr,
            page_table_ptr,
            dst_ptr,
            start_sp_ptr,
            end_sp_ptr,
            stg_ptrs,
            sig_ptrs,
            *,
            max_superpages: int,
            num_pages: int,
            local_page_bytes: int,
            group_bytes: int,
            cycles_per_superpage: int,
            chunk_sp: int,
            shard_capacity: int,
            blocks: int,
        ):
            recorded.append(
                {
                    "rank": r,
                    "cache_ptr": cache_ptr,
                    "page_table_ptr": page_table_ptr,
                    "dst_ptr": dst_ptr,
                    "start_sp_ptr": start_sp_ptr,
                    "end_sp_ptr": end_sp_ptr,
                    "stg_ptrs": tuple(stg_ptrs),
                    "sig_ptrs": tuple(sig_ptrs),
                    "max_superpages": max_superpages,
                    "num_pages": num_pages,
                    "local_page_bytes": local_page_bytes,
                    "group_bytes": group_bytes,
                    "cycles_per_superpage": cycles_per_superpage,
                    "chunk_sp": chunk_sp,
                    "shard_capacity": shard_capacity,
                    "blocks": blocks,
                }
            )

        return _launcher

    for r in range(world_size):
        ret = channels[r].reconstruct(
            rank_caches[r],
            rank_page_tables[r],
            rank_dsts[r],
            start_sp,
            end_sp,
            max_superpages=max_superpages,
            local_page_bytes=local_page_bytes,
            group_bytes=group_bytes,
            launcher=_make_recorder(r),
        )
        assert ret is rank_dsts[r]

    # Verify rank-invariant kernel arguments.
    first = recorded[0]
    for rec in recorded[1:]:
        assert rec["max_superpages"] == first["max_superpages"]
        assert rec["local_page_bytes"] == first["local_page_bytes"]
        assert rec["group_bytes"] == first["group_bytes"]
        assert rec["cycles_per_superpage"] == first["cycles_per_superpage"]
        assert rec["chunk_sp"] == first["chunk_sp"]
        assert rec["shard_capacity"] == first["shard_capacity"]
        assert rec["blocks"] == first["blocks"]

    s0 = max(0, min(max_superpages, int(start_sp.item())))
    e0 = max(0, min(max_superpages, int(end_sp.item())))
    active_sp = max(0, e0 - s0)
    cycles = first["cycles_per_superpage"]
    chunk_sp = first["chunk_sp"]
    shard_capacity = first["shard_capacity"]

    # Track monotonic barrier epochs and chunk counts across every chunk iteration.
    epochs_per_rank = [0] * world_size
    chunk_sizes: list[int] = []

    base = 0
    while base < active_sp:
        cur_sp = min(chunk_sp, active_sp - base)
        chunk_sizes.append(cur_sp)
        sp_base = s0 + base

        # Entry block_pair_barrier (slot = epoch % 2).
        for r in range(world_size):
            epochs_per_rank[r] += 1
        assert len(set(epochs_per_rank)) == 1

        # Phase 1: each rank reads cache[page_table[0, sp]], pushes packed bytes
        # to every remote peer's staging slot, and uninterleaves own rank into dst.
        for rec in recorded:
            r = rec["rank"]
            cache_u8 = rank_caches[r].contiguous().view(torch.uint8).reshape(-1)
            num_pages = rec["num_pages"]
            pt = rank_page_tables[r]
            pt_row = pt[0] if pt.ndim == 2 else pt
            dst_u8 = rank_dsts[r].contiguous().view(torch.uint8).reshape(-1)
            dst_view = dst_u8[: max_superpages * world_size * local_page_bytes].view(
                max_superpages, cycles, world_size, group_bytes
            )

            packed = torch.zeros((cur_sp, local_page_bytes), dtype=torch.uint8)
            for sp_off in range(cur_sp):
                sp = sp_base + sp_off
                phys = int(pt_row[sp].item())
                if 0 <= phys < num_pages:
                    page = cache_u8[
                        phys * local_page_bytes : (phys + 1) * local_page_bytes
                    ]
                    packed[sp_off].copy_(page)
            flat_packed = packed.reshape(-1)
            nbytes = int(flat_packed.numel())
            assert nbytes <= shard_capacity

            for step in range(1, world_size):
                peer = (r + step) % world_size
                remote_slot = r if r < peer else (r - 1)
                off = remote_slot * shard_capacity
                staging_slabs[peer][off : off + nbytes].copy_(flat_packed)

            dst_view[sp_base : sp_base + cur_sp, :, r, :].copy_(
                packed.view(cur_sp, cycles, group_bytes)
            )

        # Mid block_pair_barrier (slot = epoch % 2).
        for r in range(world_size):
            epochs_per_rank[r] += 1
        assert len(set(epochs_per_rank)) == 1

        # Phase 2: each rank reads remote peers from local staging and uninterleaves into dst.
        for rec in recorded:
            r = rec["rank"]
            dst_u8 = rank_dsts[r].contiguous().view(torch.uint8).reshape(-1)
            dst_view = dst_u8[: max_superpages * world_size * local_page_bytes].view(
                max_superpages, cycles, world_size, group_bytes
            )
            nbytes = cur_sp * local_page_bytes
            for step in range(1, world_size):
                peer = (r + step) % world_size
                local_slot = peer if peer < r else (peer - 1)
                off = local_slot * shard_capacity
                received = staging_slabs[r][off : off + nbytes].view(
                    cur_sp, cycles, group_bytes
                )
                dst_view[sp_base : sp_base + cur_sp, :, peer, :].copy_(received)

        base += cur_sp

    return {"epochs_per_rank": epochs_per_rank, "chunk_sizes": chunk_sizes}


def test_lazy_api_exports_dcp_kv_reconstruct():
    assert pcie.DcpKvReconstruct is PCIeDCPKVReconstruct
    assert pcie.dcp_kv_reconstruct_reference is dcp_kv_reconstruct_reference
    assert PCIeDCPKVReconstruct.DYNAMIC_DCP_KV_RECONSTRUCT is True
    assert PCIeDCPKVReconstruct.USES_DMA_COPY is False


def test_dcp_kv_reconstruct_source_has_zero_dma_copy_and_zero_wait_pdl_false():
    pcie_dir = Path(pcie.__file__).resolve().parent
    for fname in ("pcie_dcp_kv_reconstruct.py", "_dcp_kv_reconstruct_cute.py"):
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
                        isinstance(node.value, ast.Constant)
                        and node.value.value is False
                    ), f"{fname} must never pass wait_pdl=False"
        if fname == "_dcp_kv_reconstruct_cute.py":
            assert "block_pair_barrier" in src
            assert "ld_global_cg_v4_u32" in src
            assert "st_global_v4_u32" in src
            assert "while base < active_sp:" in src
            # Guard against cutlass 4.8.1 UNSUP_EARLY_EXIT: kernel must have zero returns.
            for cls_node in ast.walk(tree):
                if (
                    isinstance(cls_node, ast.ClassDef)
                    and cls_node.name == "_DCPKVReconstructLaunch"
                ):
                    for fn_node in cls_node.body:
                        if (
                            isinstance(fn_node, ast.FunctionDef)
                            and fn_node.name == "kernel"
                        ):
                            returns = [
                                n for n in ast.walk(fn_node) if isinstance(n, ast.Return)
                            ]
                            assert (
                                returns == []
                            ), "_DCPKVReconstructLaunch.kernel must have zero early returns"


@pytest.mark.parametrize("world_size", SUPPORTED_WORLD_SIZES)
def test_dcp_kv_reconstruct_layout_and_ds41_chunk_math(world_size: int):
    layout = _dcp_kv_reconstruct_layout(
        max_shard_bytes=DEFAULT_MAX_SHARD_BYTES, world_size=world_size
    )
    assert layout.shard_capacity == 8 << 20
    assert layout.shard_capacity % SCRATCH_ALIGN == 0
    assert layout.staging_offset >= signal_bytes(_MAX_BLOCKS)
    assert layout.staging_offset % SCRATCH_ALIGN == 0
    assert layout.staging_bytes == (world_size - 1) * layout.shard_capacity
    assert layout.slab_bytes == layout.staging_offset + layout.staging_bytes

    # DeepSeek-V4.1 exact chunk_sp for all 4 page geometries at 8 MiB/peer slot:
    # r=2 KV (18,432 B/sp): 455 sp/chunk -> 1 chunk for end_sp <= 455, 2 for 456, 6 for 2730.
    assert compute_chunk_superpages(
        shard_capacity=layout.shard_capacity,
        local_page_bytes=64 * 288,
        max_superpages=2730,
    ) == 455
    # r=1 KV (36,864 B/sp): 227 sp/chunk.
    assert compute_chunk_superpages(
        shard_capacity=layout.shard_capacity,
        local_page_bytes=128 * 288,
        max_superpages=683,
    ) == 227
    # r=2 Index (4,352 B/sp): 1927 sp/chunk.
    assert compute_chunk_superpages(
        shard_capacity=layout.shard_capacity,
        local_page_bytes=64 * 68,
        max_superpages=2730,
    ) == 1927
    # r=1 Index (8,704 B/sp): 963 sp/chunk (clamped to max_superpages=683).
    assert compute_chunk_superpages(
        shard_capacity=layout.shard_capacity,
        local_page_bytes=128 * 68,
        max_superpages=683,
    ) == 683


@pytest.mark.parametrize(
    "end_sp,expected_chunks",
    [
        (0, []),
        (1, [1]),
        (11, [11]),
        (43, [43]),
        (455, [455]),
        (456, [455, 1]),
        (2730, [455, 455, 455, 455, 455, 455]),
    ],
)
def test_ds41_r2_kv_end_sp_chunk_progression_and_epochs(
    end_sp: int, expected_chunks: list[int]
):
    """Verify exact chunk splits and barrier epoch counts across end_sp in {0,1,11,43,455,456,2730}."""
    chunk_sp = compute_chunk_superpages(
        shard_capacity=DEFAULT_MAX_SHARD_BYTES,
        local_page_bytes=64 * 288,
        max_superpages=2730,
    )
    assert chunk_sp == 455
    chunks = []
    epochs = 0
    base = 0
    while base < end_sp:
        cur = min(chunk_sp, end_sp - base)
        chunks.append(cur)
        epochs += 2  # entry barrier + mid barrier
        base += cur
    assert chunks == expected_chunks
    assert epochs == 2 * len(expected_chunks)


@pytest.mark.parametrize("dcp_degree", (2, 3, 4))
@pytest.mark.parametrize(
    "local_page_bytes,group_bytes",
    [
        (64 * 288, 8 * 288),   # r=2 KV (18432 B, 2304 B/group)
        (128 * 288, 16 * 288), # r=1 KV (36864 B, 4608 B/group)
        (64 * 68, 8 * 68),     # r=2 Index (4352 B, 544 B/group)
        (128 * 68, 16 * 68),   # r=1 Index (8704 B, 1088 B/group)
    ],
)
@pytest.mark.parametrize("bounds_dtype", (torch.int32, torch.int64))
def test_dcp_kv_reconstruct_multi_rank_bit_exact_all_geometries(
    dcp_degree: int,
    local_page_bytes: int,
    group_bytes: int,
    bounds_dtype: torch.dtype,
):
    """Bit-exact multi-chunk reconstruction across DCP=2,3,4, KV/Idx, r=1/2, int32/int64."""
    torch.manual_seed(1000 + dcp_degree * 31 + local_page_bytes)
    max_superpages = 17
    num_pages = 24
    # Deliberately choose a shard capacity holding 3 superpages so multi-chunk looping runs.
    max_shard_bytes = 3 * local_page_bytes
    layout = _dcp_kv_reconstruct_layout(
        max_shard_bytes=max_shard_bytes, world_size=dcp_degree
    )
    staging_slabs = [
        torch.zeros(layout.staging_bytes, dtype=torch.uint8) for _ in range(dcp_degree)
    ]
    staging_ptrs = tuple(int(s.data_ptr()) for s in staging_slabs)
    signal_ptrs = tuple(0x2000_0000 + r * 0x0010_0000 for r in range(dcp_degree))

    channels = [
        PCIeDCPKVReconstruct(
            rank=r,
            world_size=dcp_degree,
            device="cpu",
            max_shard_bytes=max_shard_bytes,
            signal_ptrs=signal_ptrs,
            staging_ptrs=staging_ptrs,
            blocks=16,
            threads=128,
        )
        for r in range(dcp_degree)
    ]

    rank_caches = [
        torch.randint(0, 256, (num_pages, local_page_bytes), dtype=torch.uint8)
        for _ in range(dcp_degree)
    ]
    rank_page_tables = []
    for r in range(dcp_degree):
        perm = torch.randperm(num_pages, dtype=torch.int32)[:max_superpages]
        # Inject one unallocated page (-1) to verify safe zeroing without OOB reads.
        perm[5] = -1
        rank_page_tables.append(perm.unsqueeze(0).contiguous())

    # Test empty (0 chunks), single-chunk (1, 3), multi-chunk (11), and dynamic Half-B window (6..15).
    for s_val, e_val in ((0, 0), (0, 1), (0, 3), (0, 11), (6, 15), (9, 4)):
        sentinel = torch.full(
            (max_superpages * dcp_degree * local_page_bytes,),
            0xA5,
            dtype=torch.uint8,
        )
        rank_dsts = [sentinel.clone() for _ in range(dcp_degree)]
        start_sp = torch.tensor([s_val], dtype=bounds_dtype)
        end_sp = torch.tensor([e_val], dtype=bounds_dtype)

        stats = _simulate_kernel_multi_rank(
            channels,
            staging_slabs,
            rank_caches,
            rank_page_tables,
            rank_dsts,
            start_sp,
            end_sp,
            max_superpages=max_superpages,
            local_page_bytes=local_page_bytes,
            group_bytes=group_bytes,
        )
        expected = dcp_kv_reconstruct_reference(
            rank_caches,
            rank_page_tables,
            start_sp=start_sp,
            end_sp=end_sp,
            max_superpages=max_superpages,
            local_page_bytes=local_page_bytes,
            group_bytes=group_bytes,
            initial_dst=sentinel,
        ).reshape(-1)

        active = max(0, min(max_superpages, e_val) - max(0, min(max_superpages, s_val)))
        if active == 0:
            assert stats["chunk_sizes"] == []
            assert stats["epochs_per_rank"] == [0] * dcp_degree
        else:
            assert sum(stats["chunk_sizes"]) == active
            assert stats["epochs_per_rank"] == [2 * len(stats["chunk_sizes"])] * dcp_degree

        for r in range(dcp_degree):
            assert torch.equal(rank_dsts[r], expected)


def test_tp4_dcp2_subgroups_are_independent_and_bit_exact():
    """Verify TP=4 DCP=2 subgroups ({0,1} and {2,3}) reconstruct independently using subgroup-local ranks."""
    torch.manual_seed(2026)
    local_page_bytes = 64 * 288
    group_bytes = 8 * 288
    max_superpages = 8
    num_pages = 12
    max_shard_bytes = 4 * local_page_bytes

    for subgroup_idx, global_ranks in enumerate(((0, 1), (2, 3))):
        layout = _dcp_kv_reconstruct_layout(
            max_shard_bytes=max_shard_bytes, world_size=2
        )
        slabs = [torch.zeros(layout.staging_bytes, dtype=torch.uint8) for _ in range(2)]
        stg_ptrs = tuple(int(s.data_ptr()) for s in slabs)
        sig_ptrs = tuple(
            0x3000_0000 + (subgroup_idx * 2 + local_r) * 0x0010_0000
            for local_r in range(2)
        )
        channels = [
            PCIeDCPKVReconstruct(
                rank=local_r,
                world_size=2,
                device="cpu",
                max_shard_bytes=max_shard_bytes,
                signal_ptrs=sig_ptrs,
                staging_ptrs=stg_ptrs,
                blocks=8,
                threads=128,
            )
            for local_r, _global_r in enumerate(global_ranks)
        ]
        caches = [
            torch.randint(0, 256, (num_pages, local_page_bytes), dtype=torch.uint8)
            for _ in range(2)
        ]
        pts = [
            torch.arange(max_superpages, dtype=torch.int32).unsqueeze(0).contiguous()
            for _ in range(2)
        ]
        dsts = [
            torch.zeros(max_superpages * 2 * local_page_bytes, dtype=torch.uint8)
            for _ in range(2)
        ]
        start_sp = torch.tensor([0], dtype=torch.int32)
        end_sp = torch.tensor([6], dtype=torch.int32)
        stats = _simulate_kernel_multi_rank(
            channels,
            slabs,
            caches,
            pts,
            dsts,
            start_sp,
            end_sp,
            max_superpages=max_superpages,
            local_page_bytes=local_page_bytes,
            group_bytes=group_bytes,
        )
        assert stats["chunk_sizes"] == [4, 2]
        assert stats["epochs_per_rank"] == [4, 4]
        expected = dcp_kv_reconstruct_reference(
            caches,
            pts,
            start_sp=0,
            end_sp=6,
            max_superpages=max_superpages,
            local_page_bytes=local_page_bytes,
            group_bytes=group_bytes,
        ).reshape(-1)
        assert torch.equal(dsts[0], expected)
        assert torch.equal(dsts[1], expected)


def test_dcp_kv_reconstruct_constructor_validation_and_lifecycle():
    launch = _DCPKVReconstructLaunch(world_size=3, rank=2, threads=256, bounds_i64=False)
    assert launch._world_size == 3
    assert launch._rank == 2
    assert launch._threads == 256
    assert launch._bounds_i64 is False

    with pytest.raises(ValueError, match="world_size"):
        _DCPKVReconstructLaunch(world_size=1, rank=0)
    with pytest.raises(ValueError, match="invalid rank"):
        _DCPKVReconstructLaunch(world_size=3, rank=3)
    with pytest.raises(ValueError, match="threads"):
        _DCPKVReconstructLaunch(world_size=3, rank=0, threads=48)

    ch = _cpu_channel(rank=0, world_size=3, max_shard_bytes=64 * 1024)
    cache = torch.zeros((4, 4096), dtype=torch.uint8)
    pt = torch.arange(4, dtype=torch.int32).unsqueeze(0)
    dst = torch.zeros((4 * 3 * 4096,), dtype=torch.uint8)
    s0 = torch.tensor([0], dtype=torch.int32)
    e0 = torch.tensor([2], dtype=torch.int32)

    # Multi-row 2D page_table rejected (must be 1D or shape (1, width)).
    with pytest.raises(ValueError, match="2D page_table must have shape"):
        ch.reconstruct(
            cache,
            torch.zeros((2, 4), dtype=torch.int32),
            dst,
            s0,
            e0,
            max_superpages=4,
            local_page_bytes=4096,
            group_bytes=512,
            launcher=lambda *a, **kw: None,
        )
    with pytest.raises(ValueError, match="shape \\(1, width\\)"):
        dcp_kv_reconstruct_reference(
            [cache, cache, cache],
            [torch.zeros((2, 4), dtype=torch.int32) for _ in range(3)],
            start_sp=0,
            end_sp=2,
            max_superpages=4,
            local_page_bytes=4096,
            group_bytes=512,
        )

    # Mismatched start/end dtypes rejected.
    with pytest.raises(ValueError, match="must both be int32 or both be int64"):
        ch.reconstruct(
            cache, pt, dst, s0, e0.to(torch.int64),
            max_superpages=4, local_page_bytes=4096, group_bytes=512,
            launcher=lambda *a, **kw: None,
        )

    # Non-16B-aligned group_bytes rejected.
    with pytest.raises(ValueError, match="group_bytes"):
        ch.reconstruct(
            cache, pt, dst, s0, e0,
            max_superpages=4, local_page_bytes=4096, group_bytes=12,
            launcher=lambda *a, **kw: None,
        )

    # Overlap rejected.
    with pytest.raises(ValueError, match="overlaps"):
        ch.reconstruct(
            dst[: 4 * 4096].view(4, 4096), pt, dst, s0, e0,
            max_superpages=4, local_page_bytes=4096, group_bytes=512,
            launcher=lambda *a, **kw: None,
        )

    # Capture nesting guard & close guard.
    with ch.capture(stream=None) as ctx:
        assert ctx is ch
        with pytest.raises(RuntimeError, match="overlapping"):
            with ch.capture():
                pass
    ch.close()
    with pytest.raises(RuntimeError, match="closed"):
        ch.reconstruct(
            cache, pt, dst, s0, e0,
            max_superpages=4, local_page_bytes=4096, group_bytes=512,
            launcher=lambda *a, **kw: None,
        )


def test_dcp_kv_reconstruct_retains_prepared_launcher(monkeypatch):
    """Verify prepare_kernel retains compiled launchers in self._prepared_launchers across cache eviction."""
    compile_calls = []

    def fake_compile(*, world_size, rank, threads, bounds_i64):
        fn = lambda *a, **kw: None
        compile_calls.append((world_size, rank, threads, bounds_i64, fn))
        return fn

    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_dcp_kv_reconstruct._get_compiled_dcp_kv_reconstruct",
        fake_compile,
    )
    ch = _cpu_channel(rank=1, world_size=3)
    # Emulate CUDA device check path via monkeypatched device guard without touching CUDA.
    import contextlib

    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_dcp_kv_reconstruct._device_guard",
        lambda _dev: contextlib.nullcontext(),
    )
    ch.device = torch.device("cuda", 0)
    ch.prepare_kernel(bounds_i64=False)
    assert len(compile_calls) == 1
    assert ch._prepared_launchers[False] is compile_calls[0][-1]
    # Simulate program cache eviction: launcher remains retained on channel.
    ch._prepared_launchers[False]()


def test_allocate_shared_buffer_syncs_stream0_after_zero_fill_before_ipc_export(
    monkeypatch,
):
    """Audit [MEDIUM]: _allocate_shared_buffer must sync Stream 0 after cudaMemset before IPC export."""
    from b12x.comm.pcie._cuda_ipc import CudaRTLibrary
    from b12x.comm.pcie.pcie_oneshot import PCIeOneshotAllReduce

    assert any(
        spec.name == "cudaStreamSynchronize" for spec in CudaRTLibrary._FUNCTIONS
    )
    assert hasattr(CudaRTLibrary, "cudaStreamSynchronize")

    events: list[tuple] = []

    class RecordingIPC:
        def cudaMalloc(self, size):
            events.append(("cudaMalloc", size))
            return 0x10000

        def cudaMemset(self, ptr, value, size):
            events.append(("cudaMemset", ptr, value, size))

        def cudaStreamSynchronize(self, stream=0):
            events.append(("cudaStreamSynchronize", stream))

        def cudaIpcGetMemHandleBytes(self, ptr):
            events.append(("cudaIpcGetMemHandleBytes", ptr))
            return b"local"

        def cudaIpcOpenMemHandleBytes(self, handle):
            events.append(("cudaIpcOpenMemHandleBytes", handle))
            return 0x20000

        def cudaIpcCloseMemHandle(self, ptr):
            events.append(("cudaIpcCloseMemHandle", ptr))

        def cudaFree(self, ptr):
            events.append(("cudaFree", ptr))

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

    buf = PCIeOneshotAllReduce._allocate_shared_buffer(
        object(), 4096, zero_fill=True, ipc=RecordingIPC()
    )
    assert buf.local_ptr == 0x10000
    assert events[:4] == [
        ("cudaMalloc", 4096),
        ("cudaMemset", 0x10000, 0, 4096),
        ("cudaStreamSynchronize", 0),
        ("cudaIpcGetMemHandleBytes", 0x10000),
    ]


def test_from_exchange_group_resolves_unspecified_cuda_device_index(monkeypatch):
    """Audit [LOW]: device='cuda' (index None) must use torch.cuda.current_device(), not 0."""
    from b12x.comm.pcie import pcie_dcp_kv_reconstruct as recon_mod
    from b12x.comm.pcie.pcie_oneshot import _OwnedSharedBuffer

    set_devices: list[int] = []

    class FakeIPC:
        def cudaSetDevice(self, dev: int):
            set_devices.append(dev)

    monkeypatch.setattr("torch.cuda.current_device", lambda: 2)
    monkeypatch.setattr("torch.distributed.get_rank", lambda group=None: 1)
    monkeypatch.setattr("torch.distributed.get_world_size", lambda group=None: 3)
    monkeypatch.setattr(recon_mod, "get_visible_sm_count", lambda _dev: 188)
    monkeypatch.setattr(
        "torch.distributed.all_gather_object",
        lambda out, obj, group=None: out.__setitem__(slice(None), [obj] * len(out)),
    )
    monkeypatch.setattr(
        recon_mod.PCIeOneshotAllReduce,
        "_allocate_shared_buffer",
        staticmethod(
            lambda group, size, *, zero_fill, ipc: _OwnedSharedBuffer(
                local_ptr=0x1000,
                peer_ptrs=(0x1000, 0x2000, 0x3000),
                remote_ptrs=(0x1000, 0x3000),
                nbytes=size,
            )
        ),
    )
    # Bypass _normalize_device filling index so we test _cuda_device_index directly too.
    monkeypatch.setattr(recon_mod, "_normalize_device", lambda _d: torch.device("cuda"))
    ch = PCIeDCPKVReconstruct.from_exchange_group(
        exchange_group=object(),
        device="cuda",
        ipc=FakeIPC(),
    )
    assert set_devices == [2]
    assert ch.rank == 1
    assert ch.world_size == 3
