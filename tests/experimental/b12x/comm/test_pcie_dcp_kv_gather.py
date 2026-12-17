"""CPU-only unit & multi-CTA simulation tests for Contiguous Per-Rank Packed PCIeDCPKVGather."""

from __future__ import annotations

import ast
import inspect

import pytest
import torch

from b12x.comm.pcie._dcp_kv_gather_cute import (
    _DCPKVGatherLaunch,
    _MAX_BLOCKS,
    _flush_tile_all_peers,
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
    global_kv = torch.randint(
        0,
        256,
        (num_requests, global_records_per_req, record_bytes),
        generator=gen,
        dtype=torch.uint8,
    )

    max_local_records = (
        ((global_records_per_req + group_records - 1) // group_records + world_size - 1)
        // world_size
    ) * group_records
    pages_per_req = (max_local_records + local_page_records - 1) // local_page_records
    total_pages = num_requests * pages_per_req + 4

    rank_caches = []
    rank_page_tables = []
    for rank in range(world_size):
        cache = torch.zeros(
            (total_pages, local_page_records, record_bytes), dtype=torch.uint8
        )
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


def _simulate_contiguous_packed_kernel_cpu(
    global_indices: torch.Tensor,
    rank_caches: list[torch.Tensor],
    rank_pts: list[torch.Tensor],
    *,
    group_records: int,
    local_page_records: int,
    record_bytes: int,
    blocks: int,
    threads: int,
    request_ids: torch.Tensor | None = None,
    initial_fill: int = 0xCC,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Faithfully simulate _DCPKVGatherLaunch CTA split, prefix scan, SMEM tiles & P2P push.

    Also tracks exact per-record write counts across ALL (rank, bidx) pairs to prove
    100% disjointness (zero write races across ranks or sibling CTAs sharing a row).
    """
    world_size = len(rank_caches)
    rows, topk = (int(v) for v in global_indices.shape)
    n_chunks = topk // 32
    target_tile_bytes = 9216 if threads >= 256 else 4608
    max_tile_recs = 32 if threads >= 256 else 16
    tile_recs_max = max(1, min(max_tile_recs, target_tile_bytes // record_bytes))

    # Each rank owns its destination scratch buffer and scratch_indices buffer.
    peer_scratches = [
        torch.full((rows, topk, record_bytes), initial_fill, dtype=torch.uint8)
        for _ in range(world_size)
    ]
    peer_write_counts = [
        torch.zeros((rows, topk), dtype=torch.int32) for _ in range(world_size)
    ]
    rank_scratch_indices = [
        torch.full((rows, topk), -999, dtype=torch.int32) for _ in range(world_size)
    ]
    si_write_counts = [
        torch.zeros((rows, topk), dtype=torch.int32) for _ in range(world_size)
    ]

    for self_rank in range(world_size):
        cache = rank_caches[self_rank]
        if cache.ndim == 2:
            cache_pages = cache[:, : local_page_records * record_bytes].view(
                cache.shape[0], local_page_records, record_bytes
            )
        else:
            cache_pages = cache
        num_pages = int(cache_pages.shape[0])
        pt = rank_pts[self_rank]
        page_width = int(pt.shape[1])
        pt_rows = int(pt.shape[0])

        for bidx in range(blocks):
            # Exact CTA-uniform row assignment from _DCPKVGatherLaunch.kernel.
            if blocks <= rows:
                row_cur = bidx
                row_step = blocks
                row_end = rows
                sub_cta = 0
                cpr_for_row = 1
            else:
                base_cpr = blocks // rows
                rem = blocks - base_cpr * rows
                big_ctas = rem * (base_cpr + 1)
                if bidx < big_ctas:
                    cpr_for_row = base_cpr + 1
                    row_cur = bidx // cpr_for_row
                    sub_cta = bidx - row_cur * cpr_for_row
                else:
                    adj = bidx - big_ctas
                    row_cur = rem + adj // base_cpr
                    sub_cta = adj - (row_cur - rem) * base_cpr
                    cpr_for_row = base_cpr
                row_step = 1
                row_end = row_cur + 1

            while row_cur < row_end:
                gi_row = global_indices[row_cur].tolist()

                # Phase 0a: per-chunk counts via 32-lane warp ballot/popc.
                s_chunk_counts = [0] * (world_size * n_chunks)
                for c in range(n_chunks):
                    for p in range(world_size):
                        cnt = 0
                        for lane in range(32):
                            g = gi_row[c * 32 + lane]
                            if g >= 0 and ((g // group_records) % world_size) == p:
                                cnt += 1
                        s_chunk_counts[p * n_chunks + c] = cnt

                # Phase 0b: per-rank exclusive chunk prefix + cross-rank base.
                s_rank_count = [0] * world_size
                for p in range(world_size):
                    running = 0
                    for c in range(n_chunks):
                        cnt = s_chunk_counts[p * n_chunks + c]
                        s_chunk_counts[p * n_chunks + c] = running
                        running += cnt
                    s_rank_count[p] = running
                s_rank_base = [0] * world_size
                r_base = 0
                for p in range(world_size):
                    s_rank_base[p] = r_base
                    r_base += s_rank_count[p]

                # Phase 0c: compact s_owned_g + write scratch_indices on sub_cta == 0.
                s_owned_g = [-1] * topk
                for c in range(n_chunks):
                    masks = [0] * world_size
                    for lane in range(32):
                        g = gi_row[c * 32 + lane]
                        if g >= 0:
                            ow = (g // group_records) % world_size
                            masks[ow] |= 1 << lane
                    for lane in range(32):
                        k = c * 32 + lane
                        g = gi_row[k]
                        ow = (g // group_records) % world_size if g >= 0 else -1
                        lane_lt = (1 << lane) - 1
                        out_slot = -1
                        if ow >= 0:
                            in_c = (masks[ow] & lane_lt).bit_count()
                            ord_p = s_chunk_counts[ow * n_chunks + c] + in_c
                            out_slot = row_cur * topk + s_rank_base[ow] + ord_p
                            if ow == self_rank:
                                s_owned_g[ord_p] = g
                        if sub_cta == 0:
                            rank_scratch_indices[self_rank][row_cur, k] = out_slot
                            si_write_counts[self_rank][row_cur, k] += 1

                # Phase 1: 4-record aligned disjoint slice + SMEM tile burst to all peers.
                n_self = s_rank_count[self_rank]
                self_base = s_rank_base[self_rank]
                if cpr_for_row == 1:
                    ord_start = 0
                    ord_end = n_self
                else:
                    per_cta_raw = (n_self + cpr_for_row - 1) // cpr_for_row
                    per_cta = ((per_cta_raw + 3) // 4) * 4
                    ord_start = min(n_self, sub_cta * per_cta)
                    ord_end = min(n_self, ord_start + per_cta)

                if request_ids is not None:
                    pt_row = int(request_ids[row_cur].item())
                elif pt_rows == 1:
                    pt_row = 0
                else:
                    pt_row = row_cur

                tile_base = ord_start
                while tile_base < ord_end:
                    tile_recs = min(tile_recs_max, ord_end - tile_base)
                    s_tile = torch.zeros((tile_recs, record_bytes), dtype=torch.uint8)
                    for i in range(tile_recs):
                        if 0 <= pt_row < pt_rows:
                            g_rec = s_owned_g[tile_base + i]
                            gg = g_rec // group_records
                            local_rec = (gg // world_size) * group_records + (
                                g_rec - gg * group_records
                            )
                            lp = local_rec // local_page_records
                            off = local_rec - lp * local_page_records
                            if 0 <= lp < page_width:
                                phys = int(pt[pt_row, lp].item())
                                if 0 <= phys < num_pages:
                                    s_tile[i].copy_(cache_pages[phys, off])

                    dst_col0 = self_base + tile_base
                    dst_col1 = dst_col0 + tile_recs
                    for step in range(1, world_size):
                        peer = (self_rank + step) % world_size
                        peer_scratches[peer][row_cur, dst_col0:dst_col1].copy_(s_tile)
                        peer_write_counts[peer][row_cur, dst_col0:dst_col1] += 1
                    peer_scratches[self_rank][row_cur, dst_col0:dst_col1].copy_(s_tile)
                    peer_write_counts[self_rank][row_cur, dst_col0:dst_col1] += 1

                    tile_base += tile_recs

                row_cur += row_step

    # Verify strict single-writer race-freedom across EVERY rank & CTA!
    valid_counts_per_row = (global_indices >= 0).sum(dim=1)
    for r in range(world_size):
        assert torch.all(si_write_counts[r] == 1)
        for row_i in range(rows):
            nv = int(valid_counts_per_row[row_i].item())
            assert torch.all(peer_write_counts[r][row_i, :nv] == 1)
            assert torch.all(peer_write_counts[r][row_i, nv:] == 0)
            assert torch.all(peer_scratches[r][row_i, nv:] == initial_fill)

    return peer_scratches, rank_scratch_indices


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
    num_requests = 1 if rows == 1 else max(1, (rows + 5) // 6)
    global_records_per_req = 768 // ratio

    global_kv, rank_caches_3d, rank_pts = _build_sharded_kv_fixture(
        world_size=world_size,
        num_requests=num_requests,
        global_records_per_req=global_records_per_req,
        group_records=group_records,
        local_page_records=local_page_records,
        record_bytes=record_bytes,
        seed=1000 + rows * 7 + ratio,
    )
    rank_caches_2d = [
        c.view(c.shape[0], local_page_records * record_bytes) for c in rank_caches_3d
    ]

    gen = torch.Generator().manual_seed(2000 + rows * 13 + ratio)
    request_ids = (torch.arange(rows, dtype=torch.int32) * num_requests) // rows
    global_indices = torch.full((rows, topk), -1, dtype=torch.int32)
    for r in range(rows):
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

    mla_kv = as_compressed_mla_kv_view(gathered, indexed_page_size=64)
    assert mla_kv.shape == (rows * 8, 64 * record_bytes)
    assert mla_kv.data_ptr() == gathered.data_ptr()

    # Exact byte-for-byte check for EVERY (row, k) slot + contiguous per-rank packing check!
    for r in range(rows):
        req = int(request_ids[r].item())
        per_rank_slots: list[list[int]] = [[] for _ in range(world_size)]
        for k in range(topk):
            g = int(global_indices[r, k].item())
            s = int(scratch_indices[r, k].item())
            if g < 0:
                assert s == -1
            else:
                owner = (g // group_records) % world_size
                per_rank_slots[owner].append(s - r * topk)
                page = s // 64
                off = s % 64
                actual = mla_kv[page, off * record_bytes : (off + 1) * record_bytes]
                expected = global_kv[req, g]
                assert torch.equal(actual, expected)
        # Verify each rank owns one contiguous ascending slice with zero holes!
        cursor = 0
        for p in range(world_size):
            n_p = len(per_rank_slots[p])
            assert per_rank_slots[p] == list(range(cursor, cursor + n_p))
            cursor += n_p


@pytest.mark.parametrize("world_size", (2, 3, 4))
@pytest.mark.parametrize("rows", (1, 4, 8, 16, 48, 64))
def test_contiguous_packed_kernel_cpu_simulation_bit_exact(
    world_size: int,
    rows: int,
):
    """Simulate _DCPKVGatherLaunch across ws=2,3,4 and rows=1..64 with multi-CTA splits."""
    topk = 512
    record_bytes = NVFP4_LATENT_RECORD_BYTES
    group_records, local_page_records = 16, 128
    num_requests = max(1, min(rows, 8))
    global_records_per_req = 128 * world_size * 2

    global_kv, rank_caches_3d, rank_pts = _build_sharded_kv_fixture(
        world_size=world_size,
        num_requests=num_requests,
        global_records_per_req=global_records_per_req,
        group_records=group_records,
        local_page_records=local_page_records,
        record_bytes=record_bytes,
        seed=5000 + world_size * 101 + rows,
    )
    rank_caches_2d = [
        c.view(c.shape[0], local_page_records * record_bytes) for c in rank_caches_3d
    ]

    gen = torch.Generator().manual_seed(6000 + world_size * 53 + rows)
    request_ids = (torch.arange(rows, dtype=torch.int32) * num_requests) // rows
    global_indices = torch.randint(
        0, global_records_per_req, (rows, topk), generator=gen, dtype=torch.int32
    )
    # Inject sparse interleaved -1 invalid slots across every row.
    invalid_mask = torch.rand((rows, topk), generator=gen) < 0.15
    global_indices[invalid_mask] = -1
    if rows >= 4:
        # Row 0: all-invalid (-1) edge case.
        global_indices[0, :] = -1
        # Row 1: skewed single-rank ownership (all 512 owned by rank 0 -> n_0=512, others=0).
        r0_vals = (
            torch.randint(
                0,
                global_records_per_req // (group_records * world_size),
                (topk,),
                generator=gen,
                dtype=torch.int32,
            )
            * (group_records * world_size)
            + torch.randint(0, group_records, (topk,), generator=gen, dtype=torch.int32)
        )
        global_indices[1, :] = r0_vals
        # Row 2: skewed ownership to last rank (n_{W-1}=512, others=0).
        rlast_vals = (
            torch.randint(
                0,
                global_records_per_req // (group_records * world_size),
                (topk,),
                generator=gen,
                dtype=torch.int32,
            )
            * (group_records * world_size)
            + (world_size - 1) * group_records
            + torch.randint(0, group_records, (topk,), generator=gen, dtype=torch.int32)
        )
        global_indices[2, :] = rlast_vals

    threads, blocks = compute_gather_launch_config(
        rows=rows, topk=topk, max_resident_blocks=188, world_size=world_size
    )
    peer_scratches, rank_sis = _simulate_contiguous_packed_kernel_cpu(
        global_indices,
        rank_caches_2d,
        rank_pts,
        group_records=group_records,
        local_page_records=local_page_records,
        record_bytes=record_bytes,
        blocks=blocks,
        threads=threads,
        request_ids=request_ids,
        initial_fill=0xCC,
    )

    sentinel = torch.full((rows, topk, record_bytes), 0xCC, dtype=torch.uint8)
    ref_kv, ref_idx = kv_gather_reference(
        global_indices,
        rank_caches_2d,
        rank_pts,
        group_records=group_records,
        local_page_records=local_page_records,
        record_bytes=record_bytes,
        request_ids=request_ids,
        initial_buffer=sentinel,
    )

    for rank in range(world_size):
        assert torch.equal(rank_sis[rank], ref_idx)
        assert torch.equal(peer_scratches[rank], ref_kv)
        flat_kv = peer_scratches[rank].view(rows * topk, record_bytes)
        for r in range(rows):
            req = int(request_ids[r].item())
            for k in range(topk):
                g = int(global_indices[r, k].item())
                s = int(rank_sis[rank][r, k].item())
                if g < 0:
                    assert s == -1
                else:
                    assert torch.equal(flat_kv[s], global_kv[req, g])


@pytest.mark.parametrize(
    "world_size,rows,blocks,threads",
    [
        (3, 3, 10, 128),  # uneven multi-CTA split (rows=3, blocks=10 -> 4/3/3 CTAs)
        (3, 16, 6, 256),  # grid_x < rows striding (blocks=6 < rows=16)
        (8, 4, 32, 128),  # world_size > 4 generic loop + multi-CTA-per-row
        (3, 4, 32, 128),  # skewed + all-invalid + unallocated phys=-1 page
    ],
)
def test_contiguous_packed_kernel_edge_cases_uneven_grid_and_skew(
    world_size: int,
    rows: int,
    blocks: int,
    threads: int,
):
    """Cover uneven grid_x > rows, grid_x < rows, ws=8, and unallocated phys_page=-1."""
    topk = 512
    record_bytes = NVFP4_LATENT_RECORD_BYTES
    group_records, local_page_records = 8, 64
    global_records_per_req = 64 * world_size * 2

    global_kv, rank_caches, rank_pts = _build_sharded_kv_fixture(
        world_size=world_size,
        num_requests=rows,
        global_records_per_req=global_records_per_req,
        group_records=group_records,
        local_page_records=local_page_records,
        record_bytes=record_bytes,
        seed=9000 + world_size * 17 + rows + blocks,
    )
    # Inject an unallocated physical page (-1) on rank 0, row 0, page 0.
    rank_pts[0][0, 0] = -1

    gen = torch.Generator().manual_seed(9500 + blocks)
    global_indices = torch.randint(
        0, global_records_per_req, (rows, topk), generator=gen, dtype=torch.int32
    )
    global_indices[0, 123:250] = -1
    if rows >= 2:
        global_indices[-1, :] = -1  # all-invalid row

    peer_scratches, rank_sis = _simulate_contiguous_packed_kernel_cpu(
        global_indices,
        rank_caches,
        rank_pts,
        group_records=group_records,
        local_page_records=local_page_records,
        record_bytes=record_bytes,
        blocks=blocks,
        threads=threads,
        request_ids=None,
        initial_fill=0xAB,
    )
    sentinel = torch.full((rows, topk, record_bytes), 0xAB, dtype=torch.uint8)
    ref_kv, ref_idx = kv_gather_reference(
        global_indices,
        rank_caches,
        rank_pts,
        group_records=group_records,
        local_page_records=local_page_records,
        record_bytes=record_bytes,
        initial_buffer=sentinel,
    )
    for r in range(world_size):
        assert torch.equal(rank_sis[r], ref_idx)
        assert torch.equal(peer_scratches[r], ref_kv)


def test_sender_push_rank_isolation_never_reads_peer_kv_pages():
    """Verify each rank reads ONLY its own local KV cache and pushes its contiguous slice."""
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

    peer_scratch = [
        torch.full((rows, topk, NVFP4_LATENT_RECORD_BYTES), 0xAA, dtype=torch.uint8)
        for _ in range(world_size)
    ]
    poison = torch.full_like(rank_caches[0], 0x55)
    for sender in range(world_size):
        isolated_caches = [
            rank_caches[sender] if r == sender else poison for r in range(world_size)
        ]
        for dst_rank in range(world_size):
            pushed, _ = kv_gather_reference(
                global_indices,
                isolated_caches,
                rank_pts,
                group_records=group_records,
                local_page_records=local_page_records,
                initial_buffer=peer_scratch[dst_rank],
                active_ranks=(sender,),
            )
            peer_scratch[dst_rank] = pushed

    sentinel = torch.full(
        (rows, topk, NVFP4_LATENT_RECORD_BYTES), 0xAA, dtype=torch.uint8
    )
    ref_kv, ref_idx = kv_gather_reference(
        global_indices,
        rank_caches,
        rank_pts,
        group_records=group_records,
        local_page_records=local_page_records,
        initial_buffer=sentinel,
    )
    for dst_rank in range(world_size):
        assert torch.equal(peer_scratch[dst_rank], ref_kv)
        # Trailing 112 invalid padding slots per row were NEVER written!
        assert torch.all(peer_scratch[dst_rank][:, 400:] == 0xAA)
        flat = peer_scratch[dst_rank].view(rows * topk, NVFP4_LATENT_RECORD_BYTES)
        for r in range(rows):
            for k in range(400):
                g = int(global_indices[r, k].item())
                s = int(ref_idx[r, k].item())
                assert torch.equal(flat[s], global_kv[r, g])
            assert torch.all(ref_idx[r, 400:] == -1)


def test_ping_pong_alternation_capture_and_scratch_indices_out():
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
                "scratch_indices_ptr": scratch_indices_ptr,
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

    # Caller-provided scratch_indices_out reuse (and conflict rejection).
    caller_si = torch.empty((rows, 512), dtype=torch.int32)
    _, returned_si = ch.gather(
        global_indices,
        latent_cache,
        page_table,
        group_records=16,
        local_page_records=128,
        scratch_indices_out=caller_si,
        launcher=mock_launcher,
    )
    assert returned_si is caller_si
    assert recorded[-1]["scratch_indices_ptr"] == caller_si.data_ptr()
    with pytest.raises(ValueError, match="not both"):
        ch.gather(
            global_indices,
            latent_cache,
            page_table,
            group_records=16,
            local_page_records=128,
            scratch_indices=caller_si,
            scratch_indices_out=torch.empty((rows, 512), dtype=torch.int32),
            launcher=mock_launcher,
        )

    # Capture mode across all 8 DS-V4.1 index-source layers:
    recorded.clear()
    ch._next_slot = 0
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


def test_cute_kernel_structure_no_early_return_and_grid_invariance():
    for rows in (1, 4, 6, 16, 48, 96):
        b = compute_gather_blocks(rows=rows, topk=512, threads=256, block_limit=64)
        assert 1 <= b <= 64

    launch_128 = _DCPKVGatherLaunch(
        world_size=3,
        rank=0,
        topk=512,
        record_bytes=288,
        threads=128,
        has_request_ids=True,
        write_scratch_indices=True,
    )
    assert launch_128._vec16_per_record == 18
    assert launch_128._tile_recs == 16

    launch_256 = _DCPKVGatherLaunch(
        world_size=3,
        rank=0,
        topk=512,
        record_bytes=288,
        threads=256,
        has_request_ids=True,
        write_scratch_indices=True,
    )
    assert launch_256._tile_recs == 32

    src = inspect.getsource(_DCPKVGatherLaunch.kernel)
    helper_src = inspect.getsource(_flush_tile_all_peers)
    assert "ld_global_nc_v4_u32" in src
    assert "st_shared_v4_u32" in src
    assert "_flush_tile_all_peers" in src
    assert "ld_shared_v4_u32" in helper_src
    assert "st_global_v4_u32" in helper_src
    assert "block_pair_barrier" in src
    assert "vote_ballot_sync" in src
    assert _MAX_BLOCKS == 192
    assert DEFAULT_BLOCK_LIMIT == 188

    # AST guard: zero early returns inside @cute.kernel and zero wait_pdl=False.
    kernel_tree = ast.parse(inspect.getsource(_DCPKVGatherLaunch))
    for node in ast.walk(kernel_tree):
        if isinstance(node, ast.FunctionDef) and node.name == "kernel":
            returns = [n for n in ast.walk(node) if isinstance(n, ast.Return)]
            assert returns == [], "kernel must contain zero early return statements"
        if isinstance(node, ast.keyword) and node.arg == "wait_pdl":
            assert not (
                isinstance(node.value, ast.Constant) and node.value.value is False
            )


def test_sm120_adaptive_launch_config_and_sm_clamping():
    # Low-rows (C=1, rows=1..8) scale up to 16 CTAs/row across SM120's 188 SMs!
    assert compute_gather_launch_config(rows=1, topk=512, max_resident_blocks=188) == (
        128,
        16,
    )
    assert compute_gather_launch_config(rows=4, topk=512, max_resident_blocks=188) == (
        128,
        64,
    )
    assert compute_gather_launch_config(rows=5, topk=512, max_resident_blocks=188) == (
        128,
        80,
    )
    assert compute_gather_launch_config(rows=8, topk=512, max_resident_blocks=188) == (
        128,
        128,
    )
    assert compute_gather_launch_config(rows=16, topk=512, max_resident_blocks=188) == (
        128,
        176,
    )
    assert compute_gather_launch_config(rows=32, topk=512, max_resident_blocks=188) == (
        128,
        160,
    )
    # Large batches switch to 256 threads (32-rec 9.2 KiB tiles) with balanced integer cpr.
    assert compute_gather_launch_config(rows=48, topk=512, max_resident_blocks=188) == (
        256,
        144,
    )
    assert compute_gather_launch_config(rows=64, topk=512, max_resident_blocks=188) == (
        256,
        128,
    )
    assert compute_gather_launch_config(rows=96, topk=512, max_resident_blocks=188) == (
        256,
        96,
    )

    # Smaller SM count clamps cleanly so cooperative block_pair_barrier stays resident.
    assert compute_gather_launch_config(rows=64, topk=512, max_resident_blocks=48) == (
        256,
        48,
    )

    # Explicit overrides remain strictly honored for backward compatibility.
    assert compute_gather_launch_config(
        rows=64, topk=512, threads=256, block_limit=64, max_resident_blocks=188
    ) == (256, 64)
