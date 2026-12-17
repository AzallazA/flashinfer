"""CPU-only unit tests for DCP coordinate mapping and block filter/expand helpers."""

from __future__ import annotations

import pytest
import torch

from b12x.attention.dsa_indexer._dcp import (
    filter_expand_dcp_blocks,
    global_to_local_dcp_index,
    local_to_global_dcp_index,
)


@pytest.mark.parametrize("group_records", [8, 16])
@pytest.mark.parametrize("world_size", [2, 3, 4])
def test_local_global_dcp_index_bijection(world_size: int, group_records: int):
    # Cover multiple full superpage cycles (384 tokens -> 128 local records/rank).
    total_global = world_size * group_records * 12
    all_global = torch.arange(total_global, dtype=torch.int32)
    covered = torch.zeros(total_global, dtype=torch.int32)

    for rank in range(world_size):
        local = global_to_local_dcp_index(
            all_global, rank=rank, world_size=world_size, group_records=group_records
        )
        owned_mask = local >= 0
        # Verify exact round-trip for every owned index.
        rt = local_to_global_dcp_index(
            local, rank=rank, world_size=world_size, group_records=group_records
        )
        assert torch.equal(rt[owned_mask], all_global[owned_mask])
        assert torch.all(rt[~owned_mask] == -1)

        # Verify local indices for each rank are dense 0..(total_global // world_size - 1).
        expected_local = torch.arange(total_global // world_size, dtype=torch.int32)
        assert torch.equal(local[owned_mask], expected_local)
        covered[owned_mask] += 1

    # Every global index is owned by exactly one rank.
    assert torch.all(covered == 1)

    # Sentinels (< 0) stay -1 in both directions.
    sentinels = torch.tensor([-1, -5, 0, group_records, -1], dtype=torch.int32)
    assert local_to_global_dcp_index(sentinels, 0, world_size, group_records)[0] == -1
    assert local_to_global_dcp_index(sentinels, 0, world_size, group_records)[1] == -1
    assert global_to_local_dcp_index(sentinels, 0, world_size, group_records)[0] == -1
    assert global_to_local_dcp_index(sentinels, 0, world_size, group_records)[1] == -1


def test_filter_expand_dcp_blocks_disjoint_partition_and_compaction():
    world_size = 3
    group_blocks = 2  # GROUP_TOKENS=16, ratio=1, block_size=8 -> 2 blocks/group
    block_size = 8
    rows = 5
    num_blocks = 32

    gen = torch.Generator().manual_seed(42)
    # Mix valid global blocks (both sorted and unsorted) + -1 padding.
    global_blocks = torch.full((rows, num_blocks), -1, dtype=torch.int32)
    for r in range(rows):
        n_valid = 6 + r * 5
        perm = torch.randperm(120, generator=gen)[:n_valid].to(torch.int32)
        if r % 2 == 0:
            perm, _ = torch.sort(perm)
        global_blocks[r, :n_valid] = perm

    # Global token length per row -> compute exact local record count per rank.
    global_lengths = torch.tensor([960, 413, 389, 1000, 17], dtype=torch.int32)
    local_lengths_by_rank = []
    for rank in range(world_size):
        ll = torch.zeros(rows, dtype=torch.int32)
        for r in range(rows):
            toks = torch.arange(int(global_lengths[r]), dtype=torch.int32)
            owners = (toks // 16) % world_size
            ll[r] = int((owners == rank).sum().item())
        local_lengths_by_rank.append(ll)

    # Collect every rank's expanded local records, map back to global, and verify
    # exact disjoint union with naive global 8x expansion!
    reconstructed_per_row: list[set[int]] = [set() for _ in range(rows)]
    total_count_per_row = [0 for _ in range(rows)]

    for rank in range(world_size):
        cand_idx, cand_len = filter_expand_dcp_blocks(
            global_blocks,
            rank,
            world_size,
            group_blocks=group_blocks,
            block_size=block_size,
            local_lengths=local_lengths_by_rank[rank],
            compact=True,
        )
        assert cand_idx.shape == (rows, num_blocks * block_size)
        assert cand_idx.dtype == torch.int32
        assert cand_len.shape == (rows,)
        assert cand_len.dtype == torch.int32

        # Also test non-compact positional mode & verify identical valid sets.
        cand_pos, cand_pos_len = filter_expand_dcp_blocks(
            global_blocks,
            rank,
            world_size,
            group_blocks=group_blocks,
            block_size=block_size,
            local_lengths=local_lengths_by_rank[rank],
            compact=False,
        )
        assert torch.equal(cand_pos_len, cand_len)

        for r in range(rows):
            n = int(cand_len[r].item())
            prefix = cand_idx[r, :n]
            suffix = cand_idx[r, n:]
            # Zero -1 holes in compacted prefix; all -1 in trailing suffix.
            assert torch.all(prefix >= 0)
            assert torch.all(prefix < local_lengths_by_rank[rank][r])
            assert torch.all(suffix == -1)
            # Non-compact valid entries in order equal compacted prefix!
            pos_valid = cand_pos[r][cand_pos[r] >= 0]
            assert torch.equal(pos_valid, prefix)

            glob_back = local_to_global_dcp_index(
                prefix, rank=rank, world_size=world_size, group_records=16
            )
            for v in glob_back.tolist():
                assert v not in reconstructed_per_row[r], f"duplicate global record {v}"
                reconstructed_per_row[r].add(v)
                total_count_per_row[r] += 1

    for r in range(rows):
        expected: set[int] = set()
        gl = int(global_lengths[r].item())
        for b in global_blocks[r].tolist():
            if b >= 0:
                for k in range(block_size):
                    rec = b * block_size + k
                    if rec < gl:
                        expected.add(rec)
        assert reconstructed_per_row[r] == expected
        assert total_count_per_row[r] == len(expected)


@pytest.mark.parametrize("compact", [True, False])
def test_filter_expand_dcp_blocks_inplace_out_buffers(compact: bool):
    rows, num_blocks = 3, 16
    global_blocks = torch.arange(rows * num_blocks, dtype=torch.int32).view(
        rows, num_blocks
    )
    out_idx = torch.empty((rows, num_blocks * 8), dtype=torch.int32)
    out_len = torch.empty((rows,), dtype=torch.int32)
    ret_idx, ret_len = filter_expand_dcp_blocks(
        global_blocks,
        rank=1,
        world_size=3,
        group_blocks=2,
        compact=compact,
        out_indices=out_idx,
        out_lengths=out_len,
    )
    assert ret_idx.data_ptr() == out_idx.data_ptr()
    assert ret_len.data_ptr() == out_len.data_ptr()
    for r in range(rows):
        n = int(out_len[r].item())
        if compact:
            assert torch.all(out_idx[r, :n] >= 0)
            assert torch.all(out_idx[r, n:] == -1)
        else:
            assert int((out_idx[r] >= 0).sum().item()) == n


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("compact", [True, False])
@pytest.mark.parametrize("rows,num_blocks", [(0, 0), (0, 8), (3, 0)])
def test_filter_expand_dcp_blocks_empty_boundaries(
    rows: int, num_blocks: int, compact: bool, dtype: torch.dtype
):
    global_blocks = torch.empty((rows, num_blocks), dtype=dtype)
    local_lengths = torch.zeros((rows,), dtype=dtype)
    out_idx, out_len = filter_expand_dcp_blocks(
        global_blocks,
        rank=0,
        world_size=3,
        group_blocks=2,
        block_size=8,
        local_lengths=local_lengths,
        compact=compact,
    )
    assert out_idx.shape == (rows, num_blocks * 8)
    assert out_idx.dtype == torch.int32
    assert out_idx.is_contiguous()
    assert out_len.shape == (rows,)
    assert out_len.dtype == torch.int32
    assert torch.all(out_len == 0)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("compact", [True, False])
def test_filter_expand_dcp_blocks_local_lengths_variants_and_int64(
    dtype: torch.dtype, compact: bool
):
    # Global blocks [0, 1] belong to rank 0; [2, 3] to rank 1; [4, 5] to rank 2 (group_blocks=2).
    global_blocks = torch.tensor(
        [
            [0, 1, 2, -1],
            [0, 1, 6, 7],
            [0, 1, 6, -5],
            [2, 3, 4, 5],
        ],
        dtype=dtype,
    )
    # 1. local_lengths=None: no upper clamp.
    idx_none, len_none = filter_expand_dcp_blocks(
        global_blocks,
        rank=0,
        world_size=3,
        group_blocks=2,
        block_size=8,
        compact=compact,
    )
    assert len_none.tolist() == [16, 32, 24, 0]
    assert idx_none.dtype == torch.int32
    if not compact:
        # Slot 0 -> local block 0 -> 0..7; slot 1 -> local block 1 -> 8..15; slots 2..3 unowned -> -1.
        assert idx_none[0, :16].tolist() == list(range(16))
        assert torch.all(idx_none[0, 16:] == -1)

    # 2. local_lengths with zero, negative, partial, and oversized values.
    local_lengths = torch.tensor([0, -4, 11, 999999], dtype=dtype)
    idx_clamped, len_clamped = filter_expand_dcp_blocks(
        global_blocks,
        rank=0,
        world_size=3,
        group_blocks=2,
        block_size=8,
        local_lengths=local_lengths,
        compact=compact,
    )
    assert len_clamped.tolist() == [0, 0, 11, 0]
    assert torch.all(idx_clamped[0] == -1)
    assert torch.all(idx_clamped[1] == -1)
    assert torch.all(idx_clamped[3] == -1)
    valid_row2 = idx_clamped[2][idx_clamped[2] >= 0]
    assert valid_row2.tolist() == list(range(11))

    # 3. int64 round-trip on local/global mapping helpers preserves int64 dtype.
    vals_i64 = torch.tensor([-1, 0, 1, 15, 16, 47, 48], dtype=torch.int64)
    loc_i64 = global_to_local_dcp_index(
        vals_i64, rank=0, world_size=3, group_records=16
    )
    assert loc_i64.dtype == torch.int64
    rt_i64 = local_to_global_dcp_index(loc_i64, rank=0, world_size=3, group_records=16)
    assert rt_i64.dtype == torch.int64
    owned = loc_i64 >= 0
    assert torch.equal(rt_i64[owned], vals_i64[owned])
    assert torch.all(rt_i64[~owned] == -1)


def test_dcp_index_and_filter_helpers_invalid_inputs():
    valid_1d = torch.tensor([0, 1, 2], dtype=torch.int32)
    valid_2d = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)

    for fn in (local_to_global_dcp_index, global_to_local_dcp_index):
        with pytest.raises(ValueError, match="world_size"):
            fn(valid_1d, rank=0, world_size=0, group_records=8)
        with pytest.raises(ValueError, match="out of range"):
            fn(valid_1d, rank=3, world_size=3, group_records=8)
        with pytest.raises(ValueError, match="out of range"):
            fn(valid_1d, rank=-1, world_size=3, group_records=8)
        with pytest.raises(ValueError, match="group_records"):
            fn(valid_1d, rank=0, world_size=3, group_records=0)
        with pytest.raises(TypeError, match="int32 or int64"):
            fn(
                torch.tensor([0.0, 1.0], dtype=torch.float32),
                rank=0,
                world_size=3,
                group_records=8,
            )

    with pytest.raises(ValueError, match="world_size"):
        filter_expand_dcp_blocks(valid_2d, rank=0, world_size=0)
    with pytest.raises(ValueError, match="out of range"):
        filter_expand_dcp_blocks(valid_2d, rank=2, world_size=2)
    with pytest.raises(ValueError, match="group_blocks"):
        filter_expand_dcp_blocks(valid_2d, rank=0, world_size=2, group_blocks=0)
    with pytest.raises(ValueError, match="block_size"):
        filter_expand_dcp_blocks(valid_2d, rank=0, world_size=2, block_size=0)
    with pytest.raises(ValueError, match="2D"):
        filter_expand_dcp_blocks(valid_1d, rank=0, world_size=2)
    with pytest.raises(TypeError, match="int32 or int64"):
        filter_expand_dcp_blocks(
            torch.zeros((2, 2), dtype=torch.float32), rank=0, world_size=2
        )
    with pytest.raises(ValueError, match="local_lengths"):
        filter_expand_dcp_blocks(
            valid_2d,
            rank=0,
            world_size=2,
            local_lengths=torch.zeros((3,), dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="local_lengths"):
        filter_expand_dcp_blocks(
            valid_2d,
            rank=0,
            world_size=2,
            local_lengths=torch.zeros((2,), dtype=torch.float32),
        )
    with pytest.raises(ValueError, match="out_indices"):
        filter_expand_dcp_blocks(
            valid_2d,
            rank=0,
            world_size=2,
            out_indices=torch.empty((2, 8), dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="out_indices"):
        filter_expand_dcp_blocks(
            valid_2d,
            rank=0,
            world_size=2,
            out_indices=torch.empty((2, 32), dtype=torch.int32)[:, ::2],
        )
    with pytest.raises(ValueError, match="out_lengths"):
        filter_expand_dcp_blocks(
            valid_2d,
            rank=0,
            world_size=2,
            out_lengths=torch.empty((3,), dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="out_lengths"):
        filter_expand_dcp_blocks(
            valid_2d,
            rank=0,
            world_size=2,
            out_lengths=torch.empty((2,), dtype=torch.int64),
        )


def test_dcp_helpers_importable_without_cutlass_or_cuda_bindings():
    """Verify _dcp is a pure-torch leaf module usable in CPU environments lacking cutlass/cuda."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    exp_root = Path(__file__).resolve().parents[4] / "flashinfer" / "experimental"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(exp_root)
    code = (
        "import sys\n"
        "sys.modules['cutlass'] = None\n"
        "sys.modules['cuda'] = None\n"
        "sys.modules['cuda.bindings'] = None\n"
        "sys.modules['cuda.bindings.driver'] = None\n"
        "import torch\n"
        "from b12x.attention.dsa_indexer._dcp import (\n"
        "    filter_expand_dcp_blocks,\n"
        "    global_to_local_dcp_index,\n"
        "    local_to_global_dcp_index,\n"
        ")\n"
        "g = torch.tensor([[0, 1, 2, -1]], dtype=torch.int32)\n"
        "idx, lens = filter_expand_dcp_blocks(g, rank=0, world_size=3)\n"
        "assert lens.tolist() == [16]\n"
        "assert idx[0, :16].tolist() == list(range(16))\n"
        "assert torch.all(idx[0, 16:] == -1)\n"
        "assert local_to_global_dcp_index(global_to_local_dcp_index(g[0], 0, 3, 2), 0, 3, 2)[0] == 0\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_filter_expand_dcp_blocks_cuda_graph_capture_and_replay():
    """Verify static-shape caller-owned out_indices/out_lengths capture & replay cleanly."""
    device = torch.device("cuda")
    rows, num_blocks, block_size = 4, 16, 8
    global_blocks = torch.arange(
        rows * num_blocks, dtype=torch.int32, device=device
    ).view(rows, num_blocks)
    local_lengths = torch.tensor([64, 32, 11, 128], dtype=torch.int32, device=device)
    out_idx = torch.empty(
        (rows, num_blocks * block_size), dtype=torch.int32, device=device
    )
    out_len = torch.empty((rows,), dtype=torch.int32, device=device)

    ref_idx, ref_len = filter_expand_dcp_blocks(
        global_blocks,
        rank=1,
        world_size=3,
        group_blocks=2,
        block_size=block_size,
        local_lengths=local_lengths,
        compact=True,
    )

    stream = torch.cuda.Stream(device=device)
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        filter_expand_dcp_blocks(
            global_blocks,
            rank=1,
            world_size=3,
            group_blocks=2,
            block_size=block_size,
            local_lengths=local_lengths,
            compact=True,
            out_indices=out_idx,
            out_lengths=out_len,
        )
    try:
        with torch.cuda.stream(stream):
            out_idx.fill_(-99)
            out_len.fill_(-99)
            graph.replay()
        torch.cuda.synchronize(device)
        assert torch.equal(out_idx, ref_idx)
        assert torch.equal(out_len, ref_len)
    finally:
        graph.reset()
