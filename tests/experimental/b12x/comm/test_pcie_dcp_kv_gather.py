"""CPU-only unit tests for PCIeDCPKVGather (Architecture B DCP=3 Sender-Push NVFP4 gather)."""

from __future__ import annotations

import inspect
import pytest
import torch

from b12x.comm.pcie._dcp_kv_gather_cute import (
    _DCPKVGatherLaunch,
    _MAX_BLOCKS,
    _store_record_all_peers,
)
from b12x.comm.pcie.pcie_dcp_kv_gather import (
    DEFAULT_BLOCK_LIMIT,
    DEFAULT_MAX_ROWS,
    DEFAULT_TOPK,
    NVFP4_LATENT_RECORD_BYTES,
    PCIeDCPKVGather,
    _SIGNAL_BYTES,
    _kv_gather_layout,
    as_compressed_mla_kv_view,
    compute_gather_blocks,
    compute_gather_launch_config,
    kv_gather_reference,
)


def test_peer_storage_27mib_ping_pong_layout_math():
    layout = _kv_gather_layout(
        signal_bytes=_SIGNAL_BYTES,
        max_rows=DEFAULT_MAX_ROWS,
        topk=DEFAULT_TOPK,
        record_bytes=NVFP4_LATENT_RECORD_BYTES,
        world_size=3,
    )
    # 96 * 512 * 288 B = 14,155,776 B = exactly 13.5 MiB per ping-pong slot.
    expected_slot = 96 * 512 * 288
    assert expected_slot == 14_155_776
    assert layout.payload_bytes == expected_slot
    assert layout.slot_bytes == expected_slot
    # Two ping-pong buffers = exactly 27.0 MiB!
    assert layout.ping_pong_payload_bytes == 27 * 1024 * 1024
    assert layout.staging0_offset % 256 == 0
    assert layout.staging1_offset % 256 == 0
    assert layout.staging1_offset - layout.staging0_offset == layout.slot_bytes
    assert layout.slab_bytes == layout.staging1_offset + layout.slot_bytes

    # Verify channel properties match layout on CPU-constructed channel.
    ch = PCIeDCPKVGather(
        rank=0,
        world_size=3,
        device="cpu",
        signal_ptrs=(0x1000, 0x2000, 0x3000),
        staging0_ptrs=(0x10000, 0x20000, 0x30000),
        staging1_ptrs=(0x100000, 0x200000, 0x300000),
        max_rows=96,
        topk=512,
        record_bytes=288,
    )
    assert ch.slot_bytes == 14_155_776
    assert ch.ping_pong_payload_bytes == 27 * 1024 * 1024
    assert ch.slab_bytes == layout.slab_bytes
    assert ch.next_slot == 0


def _build_sharded_kv_fixture(
    *,
    world_size: int,
    num_requests: int,
    global_records_per_req: int,
    group_records: int,
    local_page_records: int,
    record_bytes: int = 288,
    seed: int = 123,
):
    """Build monolithic global KV ground truth + exact rank-sharded paged KV caches."""
    gen = torch.Generator().manual_seed(seed)
    # Ground-truth monolithic global records: [num_requests, global_records_per_req, record_bytes]
    global_kv = torch.randint(
        0,
        256,
        (num_requests, global_records_per_req, record_bytes),
        generator=gen,
        dtype=torch.uint8,
    )

    # Local records per rank per request.
    max_local_records = (
        ((global_records_per_req + group_records - 1) // group_records + world_size - 1)
        // world_size
    ) * group_records
    pages_per_req = (max_local_records + local_page_records - 1) // local_page_records
    total_pages = num_requests * pages_per_req + 4  # extra free pages for shuffling

    rank_caches = []
    rank_page_tables = []
    for rank in range(world_size):
        cache = torch.zeros(
            (total_pages, local_page_records, record_bytes), dtype=torch.uint8
        )
        # Randomly permute physical page IDs per rank (proving independent local page tables).
        perm_pages = torch.randperm(total_pages, generator=gen, dtype=torch.int32)
        pt = torch.full((num_requests, pages_per_req), -1, dtype=torch.int32)
        cursor = 0
        for req in range(num_requests):
            for lp in range(pages_per_req):
                pt[req, lp] = perm_pages[cursor]
                cursor += 1
            for g in range(global_records_per_req):
                gg = g // group_records
                if (gg % world_size) == rank:
                    local_rec = (gg // world_size) * group_records + (g % group_records)
                    lp = local_rec // local_page_records
                    off = local_rec % local_page_records
                    phys = int(pt[req, lp].item())
                    cache[phys, off] = global_kv[req, g]
        rank_caches.append(cache)
        rank_page_tables.append(pt)

    return global_kv, rank_caches, rank_page_tables


@pytest.mark.parametrize(
    "ratio,group_records,local_page_records",
    [
        (1, 16, 128),  # L20, L24, L28, L32, L36 (ratio=1, GROUP_TOKENS=16)
        (2, 8, 64),    # L2, L8, L14 (ratio=2, GROUP_TOKENS=16)
    ],
)
@pytest.mark.parametrize("rows", [1, 2, 6, 16, 48, 96])
def test_kv_gather_reference_exact_byte_parity_dcp3(
    ratio: int,
    group_records: int,
    local_page_records: int,
    rows: int,
):
    world_size = 3
    topk = 512
    record_bytes = NVFP4_LATENT_RECORD_BYTES
    # Simulate speculative verify grouping (up to 6 rows/request) or 1 row/request.
    num_requests = 1 if rows == 1 else max(1, (rows + 5) // 6)
    global_records_per_req = 768 // ratio  # 2 full 384-token superpages

    global_kv, rank_caches_3d, rank_pts = _build_sharded_kv_fixture(
        world_size=world_size,
        num_requests=num_requests,
        global_records_per_req=global_records_per_req,
        group_records=group_records,
        local_page_records=local_page_records,
        record_bytes=record_bytes,
        seed=1000 + rows * 7 + ratio,
    )
    # Test 2D flattened page layout [num_pages, local_page_records * 288] (production format).
    rank_caches_2d = [
        c.view(c.shape[0], local_page_records * record_bytes) for c in rank_caches_3d
    ]

    gen = torch.Generator().manual_seed(2000 + rows * 13 + ratio)
    request_ids = (torch.arange(rows, dtype=torch.int32) * num_requests) // rows
    global_indices = torch.full((rows, topk), -1, dtype=torch.int32)
    for r in range(rows):
        # Mix full topk and partial padded rows (including empty row when rows >= 16).
        if rows >= 16 and r == rows - 1:
            n_valid = 0
        elif r % 3 == 0:
            n_valid = min(topk, global_records_per_req)
        else:
            n_valid = min(topk, 17 + (r * 37) % (global_records_per_req - 17))
        if n_valid > 0:
            picks = torch.randint(
                0, global_records_per_req, (n_valid,), generator=gen, dtype=torch.int32
            )
            global_indices[r, :n_valid] = picks

    gathered, scratch_indices = kv_gather_reference(
        global_indices,
        rank_caches_2d,
        rank_pts,
        group_records=group_records,
        local_page_records=local_page_records,
        record_bytes=record_bytes,
        request_ids=request_ids,
    )
    assert gathered.shape == (rows, topk, record_bytes)
    assert gathered.dtype == torch.uint8
    assert scratch_indices.shape == (rows, topk)
    assert scratch_indices.dtype == torch.int32

    # Verify zero-copy PreparedCompressedMLA raw-slot view addressing!
    mla_kv = as_compressed_mla_kv_view(gathered, indexed_page_size=64)
    assert mla_kv.shape == (rows * 8, 64 * record_bytes)
    assert mla_kv.data_ptr() == gathered.data_ptr()

    # Exact byte-for-byte check for EVERY (row, k) slot via raw-slot addressing.
    for r in range(rows):
        req = int(request_ids[r].item())
        for k in range(topk):
            g = int(global_indices[r, k].item())
            s = int(scratch_indices[r, k].item())
            if g < 0:
                assert s == -1
            else:
                assert s == r * topk + k
                page = s // 64
                off = s % 64
                actual = mla_kv[page, off * record_bytes : (off + 1) * record_bytes]
                expected = global_kv[req, g]
                assert torch.equal(actual, expected)


def test_sender_push_rank_isolation_never_reads_peer_kv_pages():
    """Verify Carbon Bug #4: each rank reads ONLY its own local KV cache and pushes to peers."""
    world_size = 3
    rows, topk = 8, 512
    group_records, local_page_records = 16, 128
    global_kv, rank_caches, rank_pts = _build_sharded_kv_fixture(
        world_size=world_size,
        num_requests=rows,
        global_records_per_req=768,
        group_records=group_records,
        local_page_records=local_page_records,
        seed=777,
    )
    gen = torch.Generator().manual_seed(888)
    global_indices = torch.randint(0, 768, (rows, topk), generator=gen, dtype=torch.int32)
    global_indices[:, 400:] = -1

    # Simulate each rank executing independently with peer caches replaced by poisoned garbage;
    # sum/accumulate each rank's owned pushes into every rank's scratch buffer.
    peer_scratch = [
        torch.full((rows, topk, NVFP4_LATENT_RECORD_BYTES), 0xAA, dtype=torch.uint8)
        for _ in range(world_size)
    ]
    poison = torch.full_like(rank_caches[0], 0x55)
    for sender in range(world_size):
        # Provide ONLY sender's real local cache; peers are empty/poisoned (must never be read).
        isolated_caches = [
            rank_caches[sender] if r == sender else poison for r in range(world_size)
        ]
        # Mask global_indices to only sender-owned indices to isolate sender's exact writes.
        owned_mask = (global_indices >= 0) & (
            ((global_indices // group_records) % world_size) == sender
        )
        sender_indices = torch.where(
            owned_mask, global_indices, torch.full_like(global_indices, -1)
        )
        # Sender pushes into every peer's scratch buffer.
        for dst_rank in range(world_size):
            pushed, _ = kv_gather_reference(
                sender_indices,
                isolated_caches,
                rank_pts,
                group_records=group_records,
                local_page_records=local_page_records,
                initial_buffer=peer_scratch[dst_rank],
            )
            peer_scratch[dst_rank] = pushed

    ref_kv, ref_idx = kv_gather_reference(
        global_indices,
        rank_caches,
        rank_pts,
        group_records=group_records,
        local_page_records=local_page_records,
    )
    # All 3 ranks now hold bit-identical gathered KV on all valid slots!
    valid = ref_idx >= 0
    for dst_rank in range(world_size):
        assert torch.equal(peer_scratch[dst_rank][valid], ref_kv[valid])
        # Invalid slots remained untouched (no wasted PCIe writes on -1 padding!).
        assert torch.all(peer_scratch[dst_rank][~valid] == 0xAA)


def test_ping_pong_alternation_and_capture_entry_barrier():
    staging0 = (0x100000, 0x200000, 0x300000)
    staging1 = (0x400000, 0x500000, 0x600000)
    signals = (0x1000, 0x2000, 0x3000)
    ch = PCIeDCPKVGather(
        rank=1,
        world_size=3,
        device="cpu",
        signal_ptrs=signals,
        staging0_ptrs=staging0,
        staging1_ptrs=staging1,
        max_rows=96,
        topk=512,
        record_bytes=288,
    )
    # Install synthetic CPU scratch views for mock-launcher testing.
    ch._scratch_views = (
        torch.zeros((96, 512, 288), dtype=torch.uint8),
        torch.zeros((96, 512, 288), dtype=torch.uint8),
    )

    recorded: list[dict] = []

    def mock_launcher(
        global_indices_ptr,
        latent_cache_ptr,
        page_table_ptr,
        request_ids_ptr,
        scratch_indices_ptr,
        dst_ptrs,
        signal_ptrs,
        **kwargs,
    ):
        recorded.append(
            {
                "dst_ptrs": tuple(dst_ptrs),
                "signal_ptrs": tuple(signal_ptrs),
                "request_ids_ptr": request_ids_ptr,
                **kwargs,
            }
        )

    rows = 12
    global_indices = torch.zeros((rows, 512), dtype=torch.int32)
    latent_cache = torch.zeros((4, 128 * 288), dtype=torch.uint8)
    page_table = torch.zeros((1, 4), dtype=torch.int32)

    # Eager mode: 4 calls strictly alternate 0 -> 1 -> 0 -> 1 with entry_barrier=False.
    for step in range(4):
        expected_slot = step & 1
        assert ch.next_slot == expected_slot
        out_kv, out_idx = ch.gather(
            global_indices,
            latent_cache,
            page_table,
            group_records=16,
            local_page_records=128,
            launcher=mock_launcher,
        )
        assert out_kv.data_ptr() == ch._scratch_views[expected_slot].data_ptr()
        assert out_idx.shape == (rows, 512)
        assert recorded[-1]["dst_ptrs"] == (staging0 if expected_slot == 0 else staging1)
        assert recorded[-1]["wait_for_prior_consumer"] is False
        assert recorded[-1]["page_row_stride"] == 0

    # Capture mode across all 8 DS-V4.1 index-source layers (L2, L8, L14, L20, L24, L28, L32, L36):
    # Call 0 (L2) issues entry barrier; calls 1..7 alternate ping-pong with zero entry barriers!
    recorded.clear()
    with ch.capture():
        with pytest.raises(RuntimeError, match="overlapping"):
            with ch.capture():
                pass
        for layer_idx in range(8):
            expected_slot = layer_idx & 1
            ch.gather(
                global_indices,
                latent_cache,
                page_table,
                group_records=8 if layer_idx < 3 else 16,
                local_page_records=64 if layer_idx < 3 else 128,
                launcher=mock_launcher,
            )
            assert recorded[-1]["dst_ptrs"] == (
                staging0 if expected_slot == 0 else staging1
            )
            assert recorded[-1]["wait_for_prior_consumer"] is (layer_idx == 0)


def test_cute_kernel_structure_and_grid_invariance():
    # Grid size must be purely a function of (rows, topk, threads, block_limit) (rank-invariant).
    for rows in (1, 6, 16, 48, 96):
        b = compute_gather_blocks(rows=rows, topk=512, threads=256, block_limit=64)
        assert 1 <= b <= 64

    launch = _DCPKVGatherLaunch(
        world_size=3,
        rank=0,
        topk=512,
        record_bytes=288,
        threads=256,
        has_request_ids=True,
        write_scratch_indices=True,
    )
    assert launch._vec16_per_record == 18

    # Inspect CuTe kernel source for required posted PCIe vector ops & barrier.
    src = inspect.getsource(_DCPKVGatherLaunch.kernel)
    helper_src = inspect.getsource(_store_record_all_peers)
    assert "ld_global_nc_v4_u32_pure" in src
    assert "_store_record_all_peers" in src
    assert "st_global_v4_u32" in helper_src
    assert "block_pair_barrier" in src
    assert "vote_ballot_sync" in src
    assert _MAX_BLOCKS == 192
    assert DEFAULT_BLOCK_LIMIT == 188


def test_sm120_adaptive_launch_config_and_sm_clamping():
    # On 188-SM SM120, small/medium batches use 128 threads (4 warps/CTA, 2x SMs)
    # and large batches switch to 256 threads (8 warps/CTA) to avoid 2-wave tails.
    assert compute_gather_launch_config(rows=1, topk=512, max_resident_blocks=188) == (
        128,
        4,
    )
    assert compute_gather_launch_config(rows=5, topk=512, max_resident_blocks=188) == (
        128,
        20,
    )
    assert compute_gather_launch_config(rows=16, topk=512, max_resident_blocks=188) == (
        128,
        64,
    )
    assert compute_gather_launch_config(rows=32, topk=512, max_resident_blocks=188) == (
        128,
        128,
    )
    assert compute_gather_launch_config(rows=48, topk=512, max_resident_blocks=188) == (
        256,
        96,
    )
    assert compute_gather_launch_config(rows=64, topk=512, max_resident_blocks=188) == (
        256,
        128,
    )
    assert compute_gather_launch_config(rows=96, topk=512, max_resident_blocks=188) == (
        256,
        188,
    )

    # Smaller SM count (e.g. GB10 48 SMs or Green Context) clamps cleanly so
    # cooperative block_pair_barrier never exceeds resident SM capacity.
    assert compute_gather_launch_config(rows=64, topk=512, max_resident_blocks=48) == (
        256,
        48,
    )

    # Explicit overrides remain strictly honored for backward compatibility.
    assert compute_gather_launch_config(
        rows=64, topk=512, threads=256, block_limit=64, max_resident_blocks=188
    ) == (256, 64)
