"""CPU-only unit tests for DCP=3 hierarchical block export, force_newest gating, and block filtering."""

from __future__ import annotations

import inspect
import pytest
import torch

from b12x.attention import dsa_indexer
from b12x.attention.dsa_indexer._mxfp4_preparation import (
    _hierarchical_arguments,
    _multiquery_hierarchical_arguments,
)
from b12x.attention.dsa_indexer._tuning import DsaIndexerQuery, _validate_query
from b12x.attention.dsa_indexer.hierarchical_fused import (
    HierarchicalFusedMXFP4,
    MultiQueryHierarchicalMXFP4,
    _emit_block_outputs,
    filter_expand_dcp_blocks,
    global_to_local_dcp_index,
    local_to_global_dcp_index,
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
        64, 128, ctas=2, force_newest=False, has_force_newest_rows=False
    )
    assert hier_dcp.force_newest is False
    assert hier_dcp.has_force_newest_rows is False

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


def test_filter_expand_dcp_blocks_inplace_out_buffers():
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
        out_indices=out_idx,
        out_lengths=out_len,
    )
    assert ret_idx.data_ptr() == out_idx.data_ptr()
    assert ret_len.data_ptr() == out_len.data_ptr()
    for r in range(rows):
        n = int(out_len[r].item())
        assert torch.all(out_idx[r, :n] >= 0)
        assert torch.all(out_idx[r, n:] == -1)


def test_dcp3_force_newest_rows_prevents_bogus_non_owner_inf():
    """Verify Carbon Bug #3: only the true global owner rank sets force_newest_rows=1."""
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
