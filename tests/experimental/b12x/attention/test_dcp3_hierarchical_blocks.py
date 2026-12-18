"""Unit tests for DCP hierarchical block export, force_newest gating, and block filtering."""

from __future__ import annotations

import inspect
import pytest
import torch

from b12x.attention import dsa_indexer
from b12x.attention.dsa_indexer._dcp import (
    filter_expand_dcp_blocks,
    global_to_local_dcp_index,
    local_to_global_dcp_index,
)
from b12x.attention.dsa_indexer._mxfp4_preparation import (
    _hierarchical_arguments,
    _multiquery_hierarchical_arguments,
)
from b12x.attention.dsa_indexer._tuning import DsaIndexerQuery, _validate_query
from b12x.attention.dsa_indexer.hierarchical_fused import (
    HierarchicalFusedMXFP4,
    MultiQueryHierarchicalMXFP4,
    _emit_block_outputs,
)
from b12x.preparation import FrozenMapping


def test_caps_and_query_validation_for_dcp_block_export_and_newest_gate():
    caps = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=64,
        max_q_rows=96,
        max_page_table_width=256,
        topk=512,
        page_size=128,
        cache_format="mxfp4",
        candidate_topk_blocks=2048,
        emit_block_outputs=True,
        force_newest=True,
        dynamic_force_newest=True,
    )
    assert caps.emit_block_outputs is True
    assert caps.force_newest is True
    assert caps.dynamic_force_newest is True

    # Static force_newest=False with emit_block_outputs=True is valid.
    caps_no_newest = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=64,
        max_q_rows=16,
        max_page_table_width=64,
        topk=512,
        page_size=128,
        cache_format="mxfp4",
        candidate_topk_blocks=2048,
        emit_block_outputs=True,
        force_newest=False,
        dynamic_force_newest=False,
    )
    assert caps_no_newest.force_newest is False

    # dynamic_force_newest=True cannot be combined with force_newest=False.
    with pytest.raises(ValueError, match="dynamic_force_newest"):
        dsa_indexer.Caps(
            device="cpu",
            num_q_heads=64,
            max_q_rows=16,
            max_page_table_width=64,
            topk=512,
            page_size=128,
            cache_format="mxfp4",
            candidate_topk_blocks=2048,
            force_newest=False,
            dynamic_force_newest=True,
        )

    # emit_block_outputs / force_newest gating requires candidate_topk_blocks > 0.
    with pytest.raises(ValueError, match="candidate_topk_blocks"):
        dsa_indexer.Caps(
            device="cpu",
            num_q_heads=64,
            max_q_rows=16,
            max_page_table_width=64,
            topk=512,
            page_size=128,
            cache_format="mxfp4",
            emit_block_outputs=True,
        )

    # FP8 cache_format rejects MXFP4 hierarchical block export / newest gating.
    with pytest.raises(ValueError, match="FP8"):
        dsa_indexer.Caps(
            device="cpu",
            num_q_heads=64,
            max_q_rows=16,
            max_page_table_width=64,
            topk=512,
            page_size=64,
            cache_format="fp8",
            emit_block_outputs=True,
        )

    # DsaIndexerQuery mirrors Caps validation.
    q_ok = DsaIndexerQuery(
        source_layout="paged",
        mode="decode",
        dtype="bfloat16",
        kv_dtype="uint8",
        num_q_heads=64,
        num_idx_heads=1,
        max_q_rows=16,
        max_k_rows=8192,
        top_k=512,
        page_size=128,
        score_mode="dsa",
        shared_page_table=False,
        max_page_table_width=64,
        route="auto",
        output_physical_slots=False,
        supertile_k=0,
        prefill_block_k=256,
        reserve_paged_logits=False,
        paged_logits_k_rows=0,
        operands=FrozenMapping(),
        cache_format="mxfp4",
        candidate_topk_blocks=2048,
        emit_block_outputs=True,
        force_newest=True,
        dynamic_force_newest=True,
    )
    _validate_query(q_ok, None)

    # FP8 DsaIndexerQuery symmetrically rejects MXFP4 DCP hierarchical flags.
    for kw in (
        {"emit_block_outputs": True},
        {"force_newest": False},
        {"dynamic_force_newest": True},
    ):
        q_fp8_bad = DsaIndexerQuery(
            source_layout="paged",
            mode="decode",
            dtype="bfloat16",
            kv_dtype="uint8",
            num_q_heads=64,
            num_idx_heads=1,
            max_q_rows=16,
            max_k_rows=4096,
            top_k=512,
            page_size=64,
            score_mode="dsa",
            shared_page_table=False,
            max_page_table_width=64,
            route="auto",
            output_physical_slots=False,
            supertile_k=0,
            prefill_block_k=256,
            reserve_paged_logits=False,
            paged_logits_k_rows=0,
            operands=FrozenMapping(),
            cache_format="fp8",
            **kw,
        )
        with pytest.raises(ValueError, match="FP8"):
            _validate_query(q_fp8_bad, None)


def test_kernel_constructors_and_force_newest_wiring():
    mq_default = MultiQueryHierarchicalMXFP4(64, 128, ctas=4, q_tile=4)
    assert mq_default.force_newest is True
    assert mq_default.has_force_newest_rows is False
    assert mq_default.emit_block_outputs is False

    mq_dcp = MultiQueryHierarchicalMXFP4(
        64,
        128,
        ctas=4,
        q_tile=4,
        force_newest=True,
        has_force_newest_rows=True,
        emit_block_outputs=True,
    )
    assert mq_dcp.force_newest is True
    assert mq_dcp.has_force_newest_rows is True
    assert mq_dcp.emit_block_outputs is True

    hier_dcp = HierarchicalFusedMXFP4(
        64,
        128,
        ctas=2,
        force_newest=False,
        has_force_newest_rows=False,
        emit_block_outputs=True,
    )
    assert hier_dcp.force_newest is False
    assert hier_dcp.has_force_newest_rows is False
    assert hier_dcp.emit_block_outputs is True

    # Verify fallback kernel sorts & filters block outputs when emit_block_outputs=True
    # and uses bitwise & rather than Python 'and' inside CuTe IR.
    src_hier = inspect.getsource(HierarchicalFusedMXFP4.kernel)
    assert "cutlass.const_expr(self.emit_block_outputs)" in src_hier
    assert "if (newest >= Int32(0)) & (raw0 == newest):" in src_hier
    assert "if newest >= Int32(0) and raw0 == newest:" not in src_hier
    assert '(raw0 >= Int32(0)) & (val0 > Float32(-float("inf")))' in src_hier

    # Verify _emit_block_outputs handles newest +inf and -1/-inf padding cleanly.
    src_emit = inspect.getsource(_emit_block_outputs)
    assert "output_block_indices" in src_emit
    assert "output_block_scores" in src_emit
    assert 'Float32(float("inf"))' in src_emit
    assert 'Float32(-float("inf"))' in src_emit

    # Verify _merge_expand_phase2 calls _emit_block_outputs across all non-empty branches.
    src_p2 = inspect.getsource(MultiQueryHierarchicalMXFP4._merge_expand_phase2)
    assert src_p2.count("_emit_block_outputs(") == 3
    assert "force_newest_rows" in src_p2


def test_multiquery_and_hierarchical_argument_builders_cpu():
    rows = 4
    values = {
        "q_mxfp4": torch.zeros((rows, 64, 64), dtype=torch.uint8),
        "q_scales": torch.zeros((rows, 64, 4), dtype=torch.uint8),
        "query_weights": torch.zeros((rows, 64), dtype=torch.bfloat16),
        "index_k_cache": torch.zeros((2, 128 * 68), dtype=torch.uint8),
        "page_table": torch.zeros((rows, 4), dtype=torch.int32),
        "cache_lengths": torch.full((rows,), 128, dtype=torch.int32),
        "active_width": torch.tensor([128], dtype=torch.int32),
        "output_indices": torch.zeros((rows, 512), dtype=torch.int32),
        "output_scores": torch.zeros((rows, 512), dtype=torch.float32),
        "candidate_output": torch.zeros((rows, 16384), dtype=torch.int32),
        "candidate_output_lengths": torch.zeros((rows,), dtype=torch.int32),
        "output_block_indices": torch.zeros((rows, 2048), dtype=torch.int32),
        "output_block_scores": torch.zeros((rows, 2048), dtype=torch.float32),
        "force_newest_rows": torch.tensor([1, 0, 1, 0], dtype=torch.int32),
    }
    views_mq = {
        "partial_indices": torch.zeros((rows, 2, 512), dtype=torch.int32),
        "partial_values": torch.zeros((rows, 2, 512), dtype=torch.int16),
        "partial_counts": torch.zeros((rows, 2), dtype=torch.int32),
        "block_values_u16": torch.zeros((rows, 64), dtype=torch.int16),
        "state": torch.zeros((2,), dtype=torch.int32),
    }
    # Legacy (non-DCP) arg counts stay exact.
    local_legacy, merge_legacy = _multiquery_hierarchical_arguments(
        values, views_mq, width=512, ctas=2
    )
    assert len(local_legacy) == 24
    assert len(merge_legacy) == 13

    # DCP with emit_block_outputs + dynamic_force_newest appends mask & block ptrs.
    local_dcp, merge_dcp = _multiquery_hierarchical_arguments(
        values,
        views_mq,
        width=512,
        ctas=2,
        emit_block_outputs=True,
        has_force_newest_rows=True,
    )
    assert len(local_dcp) == 25
    assert len(merge_dcp) == 16

    # HierarchicalFusedMXFP4 fallback routes output_block_indices / scores directly.
    views_h = {
        "block_indices": torch.zeros((rows, 2048), dtype=torch.int32),
        "block_values": torch.zeros((rows, 2048), dtype=torch.float32),
        "partial_indices": torch.zeros((rows, 2, 2560), dtype=torch.int32),
        "partial_values": torch.zeros((rows, 2, 2560), dtype=torch.float32),
        "partial_counts": torch.zeros((rows, 2, 2), dtype=torch.int32),
        "state": torch.zeros((2,), dtype=torch.int32),
    }
    h_local_legacy, h_merge_legacy = _hierarchical_arguments(
        values, views_h, width=512, ctas=2
    )
    assert len(h_local_legacy) == 21
    assert len(h_merge_legacy) == 10
    h_local_dcp, h_merge_dcp = _hierarchical_arguments(
        values, views_h, width=512, ctas=2, has_force_newest_rows=True
    )
    assert len(h_local_dcp) == 22
    assert len(h_merge_dcp) == 11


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


def test_dcp3_force_newest_rows_prevents_bogus_non_owner_inf():
    """Verify only the true global owner rank sets force_newest_rows=1."""
    world_size = 3
    group_tokens = 16
    # Speculative verify batch crossing a 16-token owner boundary (pos 14..19)
    # plus another request at pos 47 (owner 2) and pos 48 (owner 0).
    global_positions = torch.tensor([14, 15, 16, 17, 18, 19, 47, 48], dtype=torch.int32)
    per_rank_masks = [
        (((global_positions // group_tokens) % world_size) == r).to(torch.int32)
        for r in range(world_size)
    ]
    # For EVERY row, exactly 1 rank forces newest (+inf); the other 2 ranks do NOT!
    summed = sum(per_rank_masks)
    assert torch.all(summed == 1)
    # Explicit spot checks:
    # pos 14,15 -> rank 0; pos 16..19 -> rank 1; pos 47 -> rank 2; pos 48 -> rank 0
    assert per_rank_masks[0].tolist() == [1, 1, 0, 0, 0, 0, 0, 1]
    assert per_rank_masks[1].tolist() == [0, 0, 1, 1, 1, 1, 0, 0]
    assert per_rank_masks[2].tolist() == [0, 0, 0, 0, 0, 0, 1, 0]


def test_preparation_query_and_optional_operand_registration():
    from b12x.attention.dsa_indexer._preparation import (
        _MXFP4_OPTIONAL_OPERANDS,
        _query,
        invocation_from_descriptors,
        invocation_from_tensors,
    )

    for name in ("output_block_indices", "output_block_scores", "force_newest_rows"):
        assert name in _MXFP4_OPTIONAL_OPERANDS

    caps_dcp = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=64,
        max_q_rows=8,
        max_page_table_width=64,
        topk=512,
        page_size=128,
        cache_format="mxfp4",
        candidate_topk_blocks=2048,
        emit_block_outputs=True,
        force_newest=True,
        dynamic_force_newest=True,
    )
    inv = invocation_from_tensors(
        caps_dcp,
        output_block_indices=torch.zeros((8, 2048), dtype=torch.int32),
        output_block_scores=torch.zeros((8, 2048), dtype=torch.float32),
        force_newest_rows=torch.ones((8,), dtype=torch.int32),
    )
    assert inv["operands"]["output_block_indices"]["dtype"] == "int32"
    assert inv["operands"]["output_block_scores"]["dtype"] == "float32"
    assert inv["operands"]["force_newest_rows"]["shape"] == (8,)

    q = _query(caps_dcp, inv)
    assert q.emit_block_outputs is True
    assert q.force_newest is True
    assert q.dynamic_force_newest is True

    # Presence checks reject optional DCP operands when Caps disables them.
    caps_plain = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=64,
        max_q_rows=8,
        max_page_table_width=64,
        topk=512,
        page_size=128,
        cache_format="mxfp4",
        candidate_topk_blocks=2048,
    )
    inv_blocks = invocation_from_descriptors(
        caps_plain,
        operands={
            "output_block_indices": {
                "shape": (8, 2048),
                "strides": (2048, 1),
                "dtype": "int32",
                "alignment": 16,
            }
        },
    )
    with pytest.raises(ValueError, match="emit_block_outputs"):
        _query(caps_plain, inv_blocks)

    inv_newest = invocation_from_descriptors(
        caps_plain,
        operands={
            "force_newest_rows": {
                "shape": (8,),
                "strides": (1,),
                "dtype": "int32",
                "alignment": 16,
            }
        },
    )
    with pytest.raises(ValueError, match="dynamic_force_newest"):
        _query(caps_plain, inv_newest)


def test_compile_fused_mxfp4_spec_invariance_and_fallback_scratch_cpu(monkeypatch):
    """Verify FakeTensorMode + compile_only_launches for both MQ and fallback paths
    (with b12x_compile stubbed out on CPU rather than lowered), non-DCP
    KernelCompileSpec invariance, and fallback scratch deduplication."""
    import contextlib
    from types import SimpleNamespace
    from b12x.attention.dsa_indexer import _mxfp4_preparation as mxfp4_prep
    from b12x.attention.dsa_indexer import mxfp4 as mxfp4_mod
    from b12x.attention.dsa_indexer._preparation import _query
    from b12x.attention.dsa_indexer._tuning import TUNING
    from b12x.preparation.device import DetectedDevice, DeviceIdentity

    fake_id = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 0),
        sm_count=128,
        product_name="sm120",
    )
    fake_dev = DetectedDevice(
        ordinal=0,
        identity=fake_id,
        max_shared_memory_per_block=101376,
        max_shared_memory_per_multiprocessor=101376,
    )
    compiled_specs: list[tuple[str, object]] = []

    def fake_b12x_compile(fn, *args, compile_spec=None, **kwargs):
        compiled_specs.append((getattr(fn, "__name__", repr(fn)), compile_spec))
        return SimpleNamespace(
            __name__=getattr(fn, "__name__", "compiled"), spec=compile_spec
        )

    def fake_triton_compile(kind, recipe, ordinal):
        return SimpleNamespace(kind=kind, recipe=recipe, ordinal=ordinal)

    monkeypatch.setattr("torch.cuda.device", lambda _d: contextlib.nullcontext())
    monkeypatch.setattr("b12x.preparation.device.detect_device", lambda _d: fake_dev)
    monkeypatch.setattr(mxfp4_prep, "b12x_compile", fake_b12x_compile)
    monkeypatch.setattr(mxfp4_prep, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        mxfp4_prep, "sm120_consumer_pdl_enabled", lambda *a, **kw: False
    )
    monkeypatch.setattr(mxfp4_mod, "_compile", fake_triton_compile)

    def _run_compile(caps, *, force_fallback: bool):
        compiled_specs.clear()
        mxfp4_prep.compile_fused_mxfp4.cache_clear()
        if force_fallback:
            monkeypatch.setattr(
                mxfp4_prep, "_multiquery_hierarchical_spec", lambda *a, **kw: None
            )
        else:
            monkeypatch.undo()
            monkeypatch.setattr(
                "torch.cuda.device", lambda _d: contextlib.nullcontext()
            )
            monkeypatch.setattr(
                "b12x.preparation.device.detect_device", lambda _d: fake_dev
            )
            monkeypatch.setattr(mxfp4_prep, "b12x_compile", fake_b12x_compile)
            monkeypatch.setattr(mxfp4_prep, "current_cuda_stream", lambda: 0)
            monkeypatch.setattr(
                mxfp4_prep, "sm120_consumer_pdl_enabled", lambda *a, **kw: False
            )
            monkeypatch.setattr(mxfp4_mod, "_compile", fake_triton_compile)
        q = _query(caps, FrozenMapping())
        cfg = TUNING.default_config(q, fake_dev)
        progs = mxfp4_prep.compile_fused_mxfp4(
            TUNING.encode_query(q), TUNING.encode_config(cfg), 0
        )
        return q, cfg, progs, list(compiled_specs)

    try:
        caps_legacy = dsa_indexer.Caps(
            device="cpu",
            num_q_heads=64,
            max_q_rows=8,
            max_page_table_width=64,
            topk=512,
            page_size=128,
            cache_format="mxfp4",
            candidate_topk_blocks=2048,
        )
        caps_dcp = dsa_indexer.Caps(
            device="cpu",
            num_q_heads=64,
            max_q_rows=8,
            max_page_table_width=64,
            topk=512,
            page_size=128,
            cache_format="mxfp4",
            candidate_topk_blocks=2048,
            emit_block_outputs=True,
            force_newest=True,
            dynamic_force_newest=True,
        )

        # 1. Multi-query hierarchical path: non-DCP compile specs have no DCP tags; DCP separates keys.
        _, _, progs_mq_legacy, specs_mq_legacy = _run_compile(
            caps_legacy, force_fallback=False
        )
        assert progs_mq_legacy.facts["multiquery_hierarchical"] is not None
        assert [name for name, _ in specs_mq_legacy] == ["local", "merge_expand"]
        assert "emit_block_outputs" not in specs_mq_legacy[1][1].json_key
        assert "dynamic_force_newest" not in specs_mq_legacy[0][1].json_key

        _, _, progs_mq_dcp, specs_mq_dcp = _run_compile(caps_dcp, force_fallback=False)
        assert [name for name, _ in specs_mq_dcp] == [
            "local_with_newest_mask",
            "merge_expand_with_blocks",
        ]
        assert specs_mq_dcp[0][1].hash_key != specs_mq_legacy[0][1].hash_key
        assert specs_mq_dcp[1][1].hash_key != specs_mq_legacy[1][1].hash_key

        # 2. Fallback HierarchicalFusedMXFP4 path: non-DCP compile specs stay invariant,
        # DCP compiles emit_block_outputs + newest_mask, and fallback scratch omits dead block buffers.
        q_fb_legacy, cfg_fb_legacy, progs_fb_legacy, specs_fb_legacy = _run_compile(
            caps_legacy, force_fallback=True
        )
        assert progs_fb_legacy.facts["multiquery_hierarchical"] is None
        assert specs_fb_legacy[0][0] == "local"
        assert "emit_block_outputs" not in specs_fb_legacy[0][1].json_key
        layout_fb_legacy = mxfp4_prep.workspace_layout(
            caps_legacy,
            q_fb_legacy,
            cfg_fb_legacy,
            fake_dev,
            multiquery_hierarchical=None,
        )
        legacy_view_names = {v[0] for v in layout_fb_legacy.views}
        assert {"block_indices", "block_values"} <= legacy_view_names

        q_fb_dcp, cfg_fb_dcp, progs_fb_dcp, specs_fb_dcp = _run_compile(
            caps_dcp, force_fallback=True
        )
        assert progs_fb_dcp.facts["multiquery_hierarchical"] is None
        assert specs_fb_dcp[0][0] == "local_with_newest_mask"
        assert "emit_block_outputs" in specs_fb_dcp[0][1].json_key
        assert specs_fb_dcp[0][1].hash_key != specs_fb_legacy[0][1].hash_key
        layout_fb_dcp = mxfp4_prep.workspace_layout(
            caps_dcp, q_fb_dcp, cfg_fb_dcp, fake_dev, multiquery_hierarchical=None
        )
        dcp_view_names = {v[0] for v in layout_fb_dcp.views}
        assert "block_indices" not in dcp_view_names
        assert "block_values" not in dcp_view_names
        assert layout_fb_dcp.nbytes < layout_fb_legacy.nbytes
    finally:
        mxfp4_prep.compile_fused_mxfp4.cache_clear()


def test_api_bind_and_mxfp4_prepared_state_bind_validation_cpu(monkeypatch):
    """Exercise api.bind(), bind_mxfp4(), and MXFP4PreparedState.bind() positive & negative paths on CPU."""
    import contextlib
    from types import SimpleNamespace
    from torch._subclasses.fake_tensor import FakeTensorMode
    from b12x.attention.dsa_indexer import _mxfp4_preparation as mxfp4_prep
    from b12x.attention.dsa_indexer import _preparation as prep_mod
    from b12x.attention.dsa_indexer._preparation import _query
    from b12x.attention.dsa_indexer._tuning import TUNING
    from b12x.preparation.device import DetectedDevice, DeviceIdentity

    fake_id = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 0),
        sm_count=128,
        product_name="sm120",
    )
    fake_dev = DetectedDevice(
        ordinal=0,
        identity=fake_id,
        max_shared_memory_per_block=101376,
        max_shared_memory_per_multiprocessor=101376,
    )
    dev = torch.device("cuda", 0)
    monkeypatch.setattr("torch.cuda.device", lambda _d: contextlib.nullcontext())
    monkeypatch.setattr(mxfp4_prep, "load_programs", lambda _p: None)
    monkeypatch.setattr(mxfp4_prep, "effective_device_sms", lambda _q, _d: 128)
    monkeypatch.setattr(prep_mod, "get_active_sm_count", lambda _d: 128)
    monkeypatch.setattr(prep_mod, "get_num_sm", lambda _d: 128)

    rows = 4

    def _make_state(caps, *, multiquery: bool):
        q = _query(caps, FrozenMapping())
        cfg = TUNING.default_config(q, fake_dev)
        mq_hier = (4, 2, 64) if multiquery else None
        facts = FrozenMapping(
            {
                "constructor": FrozenMapping({"self_reset": False}),
                "effective_sms": 128,
                "dedup_rows": True,
                "hierarchical": True,
                "multiquery_dense": None,
                "multiquery_hierarchical": mq_hier,
                "multiquery_dispatch": (2, False, 0, 1) if multiquery else None,
                "multiquery_specialize": (False, False, True),
            }
        )
        progs = mxfp4_prep.FusedMXFP4Programs(
            fused=None,
            reset=None,
            local=SimpleNamespace(),
            merge=SimpleNamespace(),
            sort=None if multiquery else SimpleNamespace(),
            quantize=SimpleNamespace(),
            write=SimpleNamespace(),
            facts=facts,
        )
        state = mxfp4_prep.MXFP4PreparedState(caps, q, cfg, fake_dev, progs)
        plan = dsa_indexer.plan(caps)
        object.__setattr__(
            plan,
            "_prepared",
            SimpleNamespace(closed=False, device=fake_dev, state=state),
        )
        return plan, state

    def _make_tensors(state):
        (spec,) = state.layout.scratch_specs()
        return dict(
            scratch=torch.empty(spec.shape, dtype=spec.dtype, device=dev),
            q_mxfp4=torch.empty((rows, 64, 64), dtype=torch.uint8, device=dev),
            q_scales=torch.empty((rows, 64, 4), dtype=torch.uint8, device=dev),
            query_weights=torch.empty((rows, 64), dtype=torch.bfloat16, device=dev),
            index_k_cache=torch.empty((2, 128 * 68), dtype=torch.uint8, device=dev),
            page_table=torch.empty((rows, 4), dtype=torch.int32, device=dev),
            cache_lengths=torch.empty((rows,), dtype=torch.int32, device=dev),
            active_width=torch.empty((1,), dtype=torch.int32, device=dev),
            output_indices=torch.empty((rows, 512), dtype=torch.int32, device=dev),
            output_scores=torch.empty((rows, 512), dtype=torch.float32, device=dev),
            candidate_output=torch.empty((rows, 16384), dtype=torch.int32, device=dev),
            candidate_output_lengths=torch.empty(
                (rows,), dtype=torch.int32, device=dev
            ),
        )

    caps_dcp = dsa_indexer.Caps(
        device=dev,
        num_q_heads=64,
        max_q_rows=rows,
        max_page_table_width=4,
        topk=512,
        page_size=128,
        cache_format="mxfp4",
        candidate_topk_blocks=2048,
        emit_block_outputs=True,
        force_newest=True,
        dynamic_force_newest=True,
    )
    caps_plain = dsa_indexer.Caps(
        device=dev,
        num_q_heads=64,
        max_q_rows=rows,
        max_page_table_width=4,
        topk=512,
        page_size=128,
        cache_format="mxfp4",
        candidate_topk_blocks=2048,
    )

    with FakeTensorMode():
        for multiquery in (True, False):
            plan_dcp, state_dcp = _make_state(caps_dcp, multiquery=multiquery)
            t = _make_tensors(state_dcp)
            blk_idx = torch.empty((rows, 2048), dtype=torch.int32, device=dev)
            blk_scores = torch.empty((rows, 2048), dtype=torch.float32, device=dev)
            newest_mask = torch.empty((rows,), dtype=torch.int32, device=dev)

            # Positive path via api.bind -> MXFP4PreparedState.bind -> bind_mxfp4.
            binding = dsa_indexer.bind(
                plan_dcp,
                output_block_indices=blk_idx,
                output_block_scores=blk_scores,
                force_newest_rows=newest_mask,
                **t,
            )
            assert binding.plan is plan_dcp
            if not multiquery:
                assert binding.runtime.sort_tensors[0] is blk_idx
                assert binding.runtime.sort_tensors[1] is blk_scores

            # Negative paths: missing required tensors, wrong shape, wrong dtype.
            with pytest.raises(ValueError, match="output_block_indices"):
                dsa_indexer.bind(
                    plan_dcp,
                    output_block_indices=None,
                    output_block_scores=blk_scores,
                    force_newest_rows=newest_mask,
                    **t,
                )
            with pytest.raises(TypeError, match="output_block_scores"):
                dsa_indexer.bind(
                    plan_dcp,
                    output_block_indices=blk_idx,
                    output_block_scores=torch.empty(
                        (rows, 2048), dtype=torch.float16, device=dev
                    ),
                    force_newest_rows=newest_mask,
                    **t,
                )
            with pytest.raises(ValueError, match="force_newest_rows"):
                dsa_indexer.bind(
                    plan_dcp,
                    output_block_indices=blk_idx,
                    output_block_scores=blk_scores,
                    force_newest_rows=None,
                    **t,
                )
            with pytest.raises(ValueError, match="force_newest_rows"):
                dsa_indexer.bind(
                    plan_dcp,
                    output_block_indices=blk_idx,
                    output_block_scores=blk_scores,
                    force_newest_rows=torch.empty(
                        (rows + 1,), dtype=torch.int32, device=dev
                    ),
                    **t,
                )

            # Plain plan rejects unexpected DCP tensors.
            plan_plain, state_plain = _make_state(caps_plain, multiquery=multiquery)
            t_plain = _make_tensors(state_plain)
            with pytest.raises(ValueError, match="emit_block_outputs=True"):
                dsa_indexer.bind(
                    plan_plain,
                    output_block_indices=blk_idx,
                    output_block_scores=blk_scores,
                    **t_plain,
                )
            with pytest.raises(ValueError, match="dynamic_force_newest=True"):
                dsa_indexer.bind(
                    plan_plain,
                    force_newest_rows=newest_mask,
                    **t_plain,
                )

        # Non-MXFP4 (FP8) plan rejects DCP tensors at api.bind().
        caps_fp8 = dsa_indexer.Caps(
            device=dev,
            num_q_heads=64,
            max_q_rows=1,
            max_page_table_width=1,
            topk=512,
            page_size=64,
            cache_format="fp8",
        )
        fp8_inv = dsa_indexer.invocation_from_tensors(
            caps_fp8,
            q_fp8=torch.empty((1, 64, 128), dtype=torch.float8_e4m3fn, device=dev),
            query_weights=torch.empty((1, 64), dtype=torch.bfloat16, device=dev),
            index_k_cache=torch.empty((1, 64, 132), dtype=torch.uint8, device=dev),
            page_table=torch.empty((1, 1), dtype=torch.int32, device=dev),
            cache_lengths=torch.empty((1,), dtype=torch.int32, device=dev),
            output_indices=torch.empty((1, 512), dtype=torch.int32, device=dev),
        )
        fp8_plan = dsa_indexer.plan(caps_fp8, invocation=fp8_inv)
        object.__setattr__(
            fp8_plan,
            "_prepared",
            SimpleNamespace(closed=False, device=fake_dev, state=SimpleNamespace()),
        )
        with pytest.raises(ValueError, match="MXFP4 prepared plan"):
            dsa_indexer.bind(
                fp8_plan,
                scratch=torch.empty((1,), dtype=torch.uint8, device=dev),
                q_fp8=torch.empty((1, 64, 128), dtype=torch.float8_e4m3fn, device=dev),
                query_weights=torch.empty((1, 64), dtype=torch.bfloat16, device=dev),
                index_k_cache=torch.empty((1, 64, 132), dtype=torch.uint8, device=dev),
                page_table=torch.empty((1, 1), dtype=torch.int32, device=dev),
                cache_lengths=torch.empty((1,), dtype=torch.int32, device=dev),
                output_indices=torch.empty((1, 512), dtype=torch.int32, device=dev),
                output_block_indices=torch.empty(
                    (1, 2048), dtype=torch.int32, device=dev
                ),
            )


def _decode_mxfp4_cpu(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    packed_cpu = packed.cpu()
    scales_cpu = scales.cpu()
    mag_lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64
    )
    codes = torch.stack((packed_cpu & 15, packed_cpu >> 4), dim=-1).flatten(-2)
    mag = mag_lut[(codes & 7).long()]
    sign = torch.where((codes & 8) == 0, 1.0, -1.0)
    exp = (scales_cpu.to(torch.int32) - 127).repeat_interleave(32, dim=-1)
    return torch.ldexp(mag * sign, exp)


def _reference_block_max_scores(
    q_mxfp4: torch.Tensor,
    q_scales: torch.Tensor,
    query_weights: torch.Tensor,
    pool: torch.Tensor,
    page_table: torch.Tensor,
    cache_lengths: torch.Tensor,
    active_width: int,
    page_size: int,
) -> list[torch.Tensor]:
    """Compute independent CPU BF16 block-max scores per row for GPU parity tests."""
    rows, heads, _ = q_mxfp4.shape
    pool_cpu = pool.cpu()
    pool_pages = pool_cpu.shape[0]
    k_packed = pool_cpu[:, : page_size * 64].view(pool_pages, page_size, 64)
    k_scales = pool_cpu[:, page_size * 64 : page_size * 68].view(
        pool_pages, page_size, 4
    )
    q_f = _decode_mxfp4_cpu(q_mxfp4, q_scales)
    k_f = _decode_mxfp4_cpu(k_packed, k_scales)
    w_bf = query_weights.cpu().to(torch.bfloat16)
    pt = page_table.cpu()
    lens = cache_lengths.cpu()
    per_row_blocks: list[torch.Tensor] = []
    for r in range(rows):
        vis = min(max(int(lens[r].item()), 0), max(int(active_width), 0))
        if vis <= 0:
            per_row_blocks.append(torch.empty((0,), dtype=torch.float32))
            continue
        pos = torch.arange(vis, dtype=torch.int64)
        pcol = pos // page_size
        tok = pos % page_size
        pid = pt[0 if pt.shape[0] == 1 else r, pcol].long()
        kv = k_f[pid, tok]
        dots = (kv @ q_f[r].T).to(torch.float32)
        dots_bf = torch.clamp_min(dots.to(torch.bfloat16), 0.0)
        prods_bf = (dots_bf * w_bf[r].unsqueeze(0)).to(torch.float32)
        total = torch.zeros(vis, dtype=torch.float32)
        for h in range(heads):
            total = total + prods_bf[:, h]
        total = total.to(torch.bfloat16).to(torch.float32)
        nb = (vis + 7) // 8
        padded = torch.full((nb * 8,), float("-inf"), dtype=torch.float32)
        padded[:vis] = total
        per_row_blocks.append(padded.view(nb, 8).amax(dim=1))
    return per_row_blocks


def _assert_dcp_block_outputs_match_reference(
    blk_idx: torch.Tensor,
    blk_scores: torch.Tensor,
    ref_blocks: list[torch.Tensor],
    *,
    force_newest_per_row: list[bool],
) -> None:
    idx_cpu = blk_idx.cpu()
    sc_cpu = blk_scores.cpu()
    for r, ref in enumerate(ref_blocks):
        nb = int(ref.numel())
        row_ids = idx_cpu[r]
        row_sc = sc_cpu[r]
        if nb == 0:
            assert torch.all(row_ids == -1)
            assert torch.all(torch.isneginf(row_sc))
            continue
        expected_count = min(nb, 2048)
        valid_ids = row_ids[:expected_count]
        pad_ids = row_ids[expected_count:]
        valid_sc = row_sc[:expected_count]
        pad_sc = row_sc[expected_count:]
        # Strictly ascending valid block IDs and (-1, -inf) trailing padding.
        assert torch.all(valid_ids >= 0)
        assert torch.all(valid_ids < nb)
        if expected_count > 1:
            assert torch.all(valid_ids[1:] > valid_ids[:-1])
        assert torch.all(pad_ids == -1)
        assert torch.all(torch.isneginf(pad_sc))

        newest_blk = nb - 1
        eff_ref = ref.clone()
        if force_newest_per_row[r]:
            eff_ref[newest_blk] = float("inf")
        # Every emitted block's score matches the reference BF16 block score.
        expected_emitted_sc = eff_ref[valid_ids.long()]
        if force_newest_per_row[r]:
            assert newest_blk in set(valid_ids.tolist())
            newest_pos = int(
                (valid_ids == newest_blk).nonzero(as_tuple=False)[0].item()
            )
            assert torch.isposinf(valid_sc[newest_pos])
            non_new = valid_ids != newest_blk
            torch.testing.assert_close(
                valid_sc[non_new], expected_emitted_sc[non_new], rtol=0, atol=0
            )
        else:
            assert torch.all(torch.isfinite(valid_sc))
            torch.testing.assert_close(valid_sc, expected_emitted_sc, rtol=0, atol=0)
        # When truncated to 2048, the minimum selected score >= maximum unselected score.
        if nb > 2048:
            selected_mask = torch.zeros((nb,), dtype=torch.bool)
            selected_mask[valid_ids.long()] = True
            unselected = eff_ref[~selected_mask]
            assert float(valid_sc.min().item()) >= float(unselected.max().item())


def test_mxfp4_hierarchical_dcp_emit_blocks_and_force_newest_gpu():
    """SM12x GPU functional parity, num_blocks > 2048, cache_lengths==0, freeze, and CUDAGraph test."""
    from b12x.testing.reference.helpers import require_b12x
    from b12x.preparation import PreparationSession, PreparedCall

    device = require_b12x()
    torch.manual_seed(123)
    rows, heads, page_size, num_pages = 4, 64, 128, 132
    total_k = num_pages * page_size  # 16,896 tokens -> 2,112 blocks (> 2048)
    q = torch.randn((rows, heads, 128), dtype=torch.bfloat16, device=device)
    weights = torch.rand((rows, heads), dtype=torch.bfloat16, device=device) + 0.1
    keys = torch.randn((total_k, 128), dtype=torch.bfloat16, device=device)
    slots = torch.arange(total_k, dtype=torch.int64, device=device)
    page_table = (
        torch.arange(num_pages, dtype=torch.int32, device=device)[None]
        .expand(rows, -1)
        .contiguous()
    )
    cache_lengths = torch.tensor(
        [total_k, 0, total_k - 37, 256], dtype=torch.int32, device=device
    )
    active_width = torch.tensor([total_k], dtype=torch.int32, device=device)
    force_newest_rows = torch.tensor([1, 1, 0, 1], dtype=torch.int32, device=device)

    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=num_pages,
        topk=512,
        page_size=page_size,
        cache_format="mxfp4",
        candidate_topk_blocks=2048,
        emit_block_outputs=True,
        force_newest=True,
        dynamic_force_newest=True,
    )
    page_bytes = dsa_indexer.index_mxfp4_page_bytes(page_size)
    pool = torch.empty((num_pages, page_bytes), dtype=torch.uint8, device=device)
    q_mxfp4 = torch.empty((rows, heads, 64), dtype=torch.uint8, device=device)
    q_scales = torch.empty((rows, heads, 4), dtype=torch.uint8, device=device)
    out_idx = torch.empty((rows, 512), dtype=torch.int32, device=device)
    out_scores = torch.empty((rows, 512), dtype=torch.float32, device=device)
    cand_out = torch.empty((rows, 16384), dtype=torch.int32, device=device)
    cand_len = torch.empty((rows,), dtype=torch.int32, device=device)
    blk_idx = torch.empty((rows, 2048), dtype=torch.int32, device=device)
    blk_scores = torch.empty((rows, 2048), dtype=torch.float32, device=device)

    common_args = dict(
        q_mxfp4=q_mxfp4,
        q_scales=q_scales,
        query_weights=weights,
        index_k_cache=pool,
        page_table=page_table,
        cache_lengths=cache_lengths,
        active_width=active_width,
        output_indices=out_idx,
        output_scores=out_scores,
        candidate_output=cand_out,
        candidate_output_lengths=cand_len,
        output_block_indices=blk_idx,
        output_block_scores=blk_scores,
        force_newest_rows=force_newest_rows,
    )
    inv = dsa_indexer.invocation_from_tensors(caps, **common_args)
    decl = dsa_indexer.plan(caps, invocation=inv)
    scratch_box: list[torch.Tensor] = []

    def prime(state):
        state.write_index_keys(keys, index_k_cache=pool, slot_mapping=slots)
        state.quantize_query(q, q_mxfp4=q_mxfp4, q_scales=q_scales)
        (spec,) = state.layout.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        scratch_box.append(scratch)
        binding = state.bind(scratch=scratch, **common_args)
        return PreparedCall(run=lambda: state.run(binding), owners=(scratch, binding))

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        session.prepare((decl.request(name="dcp_hier_mq", prepare_call=prime),))
        session.freeze()

        # Exercise public dsa_indexer.bind / dsa_indexer.run after preparation & freeze.
        pub_binding = dsa_indexer.bind(decl, scratch=scratch_box[0], **common_args)
        dsa_indexer.run(pub_binding)
        torch.cuda.synchronize(device)

        ref_blocks = _reference_block_max_scores(
            q_mxfp4,
            q_scales,
            weights,
            pool,
            page_table,
            cache_lengths,
            total_k,
            page_size,
        )
        _assert_dcp_block_outputs_match_reference(
            blk_idx,
            blk_scores,
            ref_blocks,
            force_newest_per_row=[True, True, False, True],
        )

        # Capture CUDA graph under frozen session, mutate force_newest_rows in-place, and replay.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            dsa_indexer.run(pub_binding)
        force_newest_rows.copy_(
            torch.tensor([0, 0, 1, 0], dtype=torch.int32, device=device)
        )
        blk_idx.fill_(-99)
        blk_scores.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(device)
        _assert_dcp_block_outputs_match_reference(
            blk_idx,
            blk_scores,
            ref_blocks,
            force_newest_per_row=[False, False, True, False],
        )


@pytest.mark.parametrize("dynamic_force_newest", [False, True])
def test_mxfp4_hierarchical_dcp_fallback_and_static_force_newest_false_gpu(
    monkeypatch, dynamic_force_newest: bool
):
    """SM12x GPU functional parity test for fallback HierarchicalFusedMXFP4 emit_block_outputs + force_newest gating."""
    from b12x.attention.dsa_indexer import _mxfp4_preparation as mxfp4_prep
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    torch.manual_seed(456)
    rows, heads, page_size, num_pages = 3, 64, 128, 132
    total_k = num_pages * page_size  # 2,112 blocks (> 2048)
    q = torch.randn((rows, heads, 128), dtype=torch.bfloat16, device=device)
    weights = torch.rand((rows, heads), dtype=torch.bfloat16, device=device) + 0.1
    keys = torch.randn((total_k, 128), dtype=torch.bfloat16, device=device)
    slots = torch.arange(total_k, dtype=torch.int64, device=device)
    page_table = (
        torch.arange(num_pages, dtype=torch.int32, device=device)[None]
        .expand(rows, -1)
        .contiguous()
    )
    cache_lengths = torch.tensor([total_k, 0, 512], dtype=torch.int32, device=device)
    active_width = torch.tensor([total_k], dtype=torch.int32, device=device)
    force_newest_rows = (
        torch.tensor([1, 0, 0], dtype=torch.int32, device=device)
        if dynamic_force_newest
        else None
    )

    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=num_pages,
        topk=512,
        page_size=page_size,
        cache_format="mxfp4",
        candidate_topk_blocks=2048,
        emit_block_outputs=True,
        force_newest=dynamic_force_newest,
        dynamic_force_newest=dynamic_force_newest,
    )
    page_bytes = dsa_indexer.index_mxfp4_page_bytes(page_size)
    pool = torch.empty((num_pages, page_bytes), dtype=torch.uint8, device=device)
    q_mxfp4 = torch.empty((rows, heads, 64), dtype=torch.uint8, device=device)
    q_scales = torch.empty((rows, heads, 4), dtype=torch.uint8, device=device)
    out_idx = torch.empty((rows, 512), dtype=torch.int32, device=device)
    out_scores = torch.empty((rows, 512), dtype=torch.float32, device=device)
    cand_out = torch.empty((rows, 16384), dtype=torch.int32, device=device)
    cand_len = torch.empty((rows,), dtype=torch.int32, device=device)
    blk_idx = torch.empty((rows, 2048), dtype=torch.int32, device=device)
    blk_scores = torch.empty((rows, 2048), dtype=torch.float32, device=device)

    common_args = dict(
        q_mxfp4=q_mxfp4,
        q_scales=q_scales,
        query_weights=weights,
        index_k_cache=pool,
        page_table=page_table,
        cache_lengths=cache_lengths,
        active_width=active_width,
        output_indices=out_idx,
        output_scores=out_scores,
        candidate_output=cand_out,
        candidate_output_lengths=cand_len,
        output_block_indices=blk_idx,
        output_block_scores=blk_scores,
        force_newest_rows=force_newest_rows,
    )
    # Force fallback HierarchicalFusedMXFP4 path to test 2048-element in-SMEM bitonic sort & scratch omission.
    monkeypatch.setattr(
        mxfp4_prep, "_multiquery_hierarchical_spec", lambda *a, **kw: None
    )
    mxfp4_prep.compile_fused_mxfp4.cache_clear()
    try:
        inv = dsa_indexer.invocation_from_tensors(caps, **common_args)
        decl = dsa_indexer.plan(caps, invocation=inv)
        scratch_box: list[torch.Tensor] = []

        def prime(state):
            assert state.multiquery_hierarchical is None
            view_names = {v[0] for v in state.layout.views}
            assert "block_indices" not in view_names
            assert "block_values" not in view_names
            state.write_index_keys(keys, index_k_cache=pool, slot_mapping=slots)
            state.quantize_query(q, q_mxfp4=q_mxfp4, q_scales=q_scales)
            (spec,) = state.layout.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            scratch_box.append(scratch)
            binding = state.bind(scratch=scratch, **common_args)
            return PreparedCall(
                run=lambda: state.run(binding), owners=(scratch, binding)
            )

        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as session:
            session.prepare((decl.request(name="dcp_hier_fb", prepare_call=prime),))
            session.freeze()
            pub_binding = dsa_indexer.bind(decl, scratch=scratch_box[0], **common_args)
            dsa_indexer.run(pub_binding)
            torch.cuda.synchronize(device)

            ref_blocks = _reference_block_max_scores(
                q_mxfp4,
                q_scales,
                weights,
                pool,
                page_table,
                cache_lengths,
                total_k,
                page_size,
            )
            _assert_dcp_block_outputs_match_reference(
                blk_idx,
                blk_scores,
                ref_blocks,
                force_newest_per_row=(
                    [True, False, False]
                    if dynamic_force_newest
                    else [False, False, False]
                ),
            )
    finally:
        mxfp4_prep.compile_fused_mxfp4.cache_clear()


@pytest.mark.parametrize(
    ("emit_block_outputs", "dynamic_force_newest"),
    [(True, False), (False, True)],
)
def test_mxfp4_hierarchical_dcp_multiquery_asymmetric_flags_gpu(
    emit_block_outputs: bool, dynamic_force_newest: bool
):
    """SM12x GPU parity for asymmetric multi-query placeholder-pointer flag combinations."""
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    torch.manual_seed(789)
    rows, heads, page_size, num_pages = 4, 64, 128, 132
    total_k = num_pages * page_size
    q = torch.randn((rows, heads, 128), dtype=torch.bfloat16, device=device)
    weights = torch.rand((rows, heads), dtype=torch.bfloat16, device=device) + 0.1
    keys = torch.randn((total_k, 128), dtype=torch.bfloat16, device=device)
    slots = torch.arange(total_k, dtype=torch.int64, device=device)
    page_table = (
        torch.arange(num_pages, dtype=torch.int32, device=device)[None]
        .expand(rows, -1)
        .contiguous()
    )
    cache_lengths = torch.tensor(
        [total_k, 0, total_k - 37, 256], dtype=torch.int32, device=device
    )
    active_width = torch.tensor([total_k], dtype=torch.int32, device=device)
    force_newest_rows = (
        torch.tensor([1, 0, 0, 1], dtype=torch.int32, device=device)
        if dynamic_force_newest
        else None
    )

    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=num_pages,
        topk=512,
        page_size=page_size,
        cache_format="mxfp4",
        candidate_topk_blocks=2048,
        emit_block_outputs=emit_block_outputs,
        force_newest=True,
        dynamic_force_newest=dynamic_force_newest,
    )
    page_bytes = dsa_indexer.index_mxfp4_page_bytes(page_size)
    pool = torch.empty((num_pages, page_bytes), dtype=torch.uint8, device=device)
    q_mxfp4 = torch.empty((rows, heads, 64), dtype=torch.uint8, device=device)
    q_scales = torch.empty((rows, heads, 4), dtype=torch.uint8, device=device)
    out_idx = torch.empty((rows, 512), dtype=torch.int32, device=device)
    out_scores = torch.empty((rows, 512), dtype=torch.float32, device=device)
    cand_out = torch.empty((rows, 16384), dtype=torch.int32, device=device)
    cand_len = torch.empty((rows,), dtype=torch.int32, device=device)
    blk_idx = (
        torch.empty((rows, 2048), dtype=torch.int32, device=device)
        if emit_block_outputs
        else None
    )
    blk_scores = (
        torch.empty((rows, 2048), dtype=torch.float32, device=device)
        if emit_block_outputs
        else None
    )

    common_args = dict(
        q_mxfp4=q_mxfp4,
        q_scales=q_scales,
        query_weights=weights,
        index_k_cache=pool,
        page_table=page_table,
        cache_lengths=cache_lengths,
        active_width=active_width,
        output_indices=out_idx,
        output_scores=out_scores,
        candidate_output=cand_out,
        candidate_output_lengths=cand_len,
        output_block_indices=blk_idx,
        output_block_scores=blk_scores,
        force_newest_rows=force_newest_rows,
    )
    inv = dsa_indexer.invocation_from_tensors(caps, **common_args)
    decl = dsa_indexer.plan(caps, invocation=inv)
    scratch_box: list[torch.Tensor] = []

    def prime(state):
        state.write_index_keys(keys, index_k_cache=pool, slot_mapping=slots)
        state.quantize_query(q, q_mxfp4=q_mxfp4, q_scales=q_scales)
        (spec,) = state.layout.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        scratch_box.append(scratch)
        binding = state.bind(scratch=scratch, **common_args)
        return PreparedCall(run=lambda: state.run(binding), owners=(scratch, binding))

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare((decl.request(name="dcp_hier_asym", prepare_call=prime),))
        session.freeze()
        pub_binding = dsa_indexer.bind(decl, scratch=scratch_box[0], **common_args)
        dsa_indexer.run(pub_binding)
        torch.cuda.synchronize(device)

        if emit_block_outputs:
            ref_blocks = _reference_block_max_scores(
                q_mxfp4,
                q_scales,
                weights,
                pool,
                page_table,
                cache_lengths,
                total_k,
                page_size,
            )
            _assert_dcp_block_outputs_match_reference(
                blk_idx,
                blk_scores,
                ref_blocks,
                force_newest_per_row=[True, True, True, True],
            )
        else:
            assert int(cand_len[1].item()) == 0
            assert int(cand_len[0].item()) > 0
            assert int(cand_len[3].item()) > 0
            # Row 0 (force_newest_rows=1) keeps its newest visible block in candidate_output.
            newest_r0 = ((total_k - 1) // 8) * 8
            row0_cands = cand_out[0, : int(cand_len[0].item())]
            assert bool((row0_cands == newest_r0).any().item())
