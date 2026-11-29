"""CPU/shape tests for Wave 16.1 compressed_sparse_mla VRAM recovery (V2 + V3)."""

from __future__ import annotations

import pytest
import torch

from b12x.attention.compressed_sparse_mla._metadata import _map_indexed_pages_args
from b12x.attention.compressed_sparse_mla._scratch import (
    B12XCompressedSparseMLAScratchCaps,
    _compressed_sparse_mla_scratch_layout,
    _materialize_compressed_sparse_mla_scratch,
    plan_compressed_sparse_mla_scratch,
)
from b12x.attention.compressed_sparse_mla._tuning import SparseMlaConfig


def test_v2_single_pass_provided_skips_tmp_output_and_tmp_lse():
    # Single-pass prefill (max_chunks_per_row=1) with caller-provided output
    # must skip both tmp_output (~80.0 MiB) and tmp_lse (~0.31 MiB).
    caps_provided = B12XCompressedSparseMLAScratchCaps(
        device="cpu",
        num_q_heads=32,
        max_q_rows=2560,
        max_width=2048,
        swa_width=1024,
        indexed_width=1024,
        max_chunks_per_row=1,
        mode="extend",
        cache_format="deepseek_v41",
        output_mode="provided",
    )
    caps_internal = B12XCompressedSparseMLAScratchCaps(
        device="cpu",
        num_q_heads=32,
        max_q_rows=2560,
        max_width=2048,
        swa_width=1024,
        indexed_width=1024,
        max_chunks_per_row=1,
        mode="extend",
        cache_format="deepseek_v41",
        output_mode="internal",
    )
    caps_split = B12XCompressedSparseMLAScratchCaps(
        device="cpu",
        num_q_heads=32,
        max_q_rows=2560,
        max_width=2048,
        swa_width=1024,
        indexed_width=1024,
        max_chunks_per_row=2,
        mode="decode",
        cache_format="deepseek_v41",
        output_mode="provided",
    )

    cfg_single = SparseMlaConfig(
        max_chunks_per_row=1,
        split_chunk_size=1,
        single_pass=True,
        v41_compute_mode="fp8",
        v41_heads_per_block=16,
    )
    cfg_split = SparseMlaConfig(
        max_chunks_per_row=2,
        split_chunk_size=1024,
        single_pass=False,
        v41_compute_mode="fp8",
        v41_heads_per_block=16,
    )

    layout_provided = _compressed_sparse_mla_scratch_layout(caps_provided, cfg_single)
    layout_internal = _compressed_sparse_mla_scratch_layout(caps_internal, cfg_single)
    layout_split = _compressed_sparse_mla_scratch_layout(caps_split, cfg_split)

    # Savings between internal and provided is exactly tmp_output = 2560*32*512*2 = 80 MiB.
    expected_output_bytes = 2560 * 32 * 512 * 2
    assert layout_internal.nbytes - layout_provided.nbytes == expected_output_bytes
    assert layout_provided.tmp_output_offset_bytes == -1
    assert layout_provided.tmp_lse_offset_bytes == -1
    assert layout_internal.tmp_lse_offset_bytes == -1
    assert layout_split.tmp_output_offset_bytes >= 0
    assert layout_split.tmp_lse_offset_bytes >= 0

    storage_provided = torch.empty((layout_provided.nbytes,), dtype=torch.uint8)
    scratch_provided = _materialize_compressed_sparse_mla_scratch(
        caps_provided, storage_provided, layout_provided, cfg_single
    )
    assert scratch_provided.tmp_output is None
    assert scratch_provided.tmp_lse is None
    assert scratch_provided.output_buffer is None
    assert scratch_provided.final_lse is not None
    assert scratch_provided.final_lse.shape == (2560, 32)
    assert scratch_provided._contract_tmp_output is not None
    assert scratch_provided._contract_tmp_lse is not None

    storage_internal = torch.empty((layout_internal.nbytes,), dtype=torch.uint8)
    scratch_internal = _materialize_compressed_sparse_mla_scratch(
        caps_internal, storage_internal, layout_internal, cfg_single
    )
    assert scratch_internal.tmp_output is None
    assert scratch_internal.tmp_lse is None
    assert scratch_internal.output_buffer is not None
    assert scratch_internal.output_buffer.shape == (2560, 32, 512)


def test_v3_compact_page_table_with_request_ids_binding_and_args(monkeypatch):
    monkeypatch.setattr(
        "b12x.attention.compressed_sparse_mla._metadata.current_cuda_stream",
        lambda: None,
    )

    tokens = 64
    num_requests = 3
    max_pages = 128
    indexed_width = 16

    caps = B12XCompressedSparseMLAScratchCaps(
        device="cpu",
        num_q_heads=32,
        max_q_rows=tokens,
        max_width=32,
        swa_width=16,
        indexed_width=indexed_width,
        max_page_table_width=max_pages,
        max_chunks_per_row=1,
        mode="extend",
        cache_format="deepseek_v41",
        output_mode="provided",
    )
    cfg = SparseMlaConfig(
        max_chunks_per_row=1,
        split_chunk_size=1,
        single_pass=True,
        v41_compute_mode="fp8",
        v41_heads_per_block=16,
    )
    plan = plan_compressed_sparse_mla_scratch(caps, execution_config=cfg)
    (spec,) = plan.scratch_specs()
    storage = torch.empty(spec.shape, dtype=spec.dtype)

    q = torch.empty((tokens, 32, 512), dtype=torch.bfloat16)
    swa_indices = torch.zeros((tokens, 16), dtype=torch.int32)
    swa_lengths = torch.full((tokens,), 16, dtype=torch.int32)
    indexed_indices = torch.zeros((tokens, indexed_width), dtype=torch.int32)
    indexed_lengths = torch.full((tokens,), indexed_width, dtype=torch.int32)
    compact_page_table = torch.zeros((num_requests, max_pages), dtype=torch.int32)
    request_ids = torch.arange(tokens, dtype=torch.int32) % num_requests

    # Compact per-request page table with request_ids binds cleanly.
    binding = plan.bind(
        scratch=storage,
        q=q,
        swa_indices=swa_indices,
        swa_lengths=swa_lengths,
        indexed_indices=indexed_indices,
        indexed_lengths=indexed_lengths,
        indexed_page_table=compact_page_table,
        indexed_request_ids=request_ids,
    )
    assert binding.indexed_page_table.shape == (num_requests, max_pages)
    assert binding.indexed_request_ids.shape == (tokens,)

    # Without request_ids, compact table with rows != tokens is still rejected.
    with pytest.raises(ValueError, match="do not match q rows"):
        plan.bind(
            scratch=storage,
            q=q,
            swa_indices=swa_indices,
            swa_lengths=swa_lengths,
            indexed_indices=indexed_indices,
            indexed_lengths=indexed_lengths,
            indexed_page_table=compact_page_table,
        )

    # request_ids without indexed_page_table is rejected.
    with pytest.raises(ValueError, match="indexed_request_ids requires indexed_page_table"):
        plan.bind(
            scratch=storage,
            q=q,
            swa_indices=swa_indices,
            swa_lengths=swa_lengths,
            indexed_indices=indexed_indices,
            indexed_lengths=indexed_lengths,
            indexed_request_ids=request_ids,
        )

    # Verify _map_indexed_pages_args packs compact page_table + request_ids properly
    # and preserves backward compatibility when request_ids is None.
    out_compact, args_compact = _map_indexed_pages_args(
        indexed_indices,
        indexed_lengths,
        compact_page_table,
        binding.scratch.mapped_indices,
        page_size=64,
        num_pages=1024,
        request_ids=request_ids,
    )
    assert out_compact.shape == (tokens, indexed_width)
    # args layout: (indices, lengths, table_flat, request_ids, output,
    #               rows, width, table_rows, table_width, table_stride,
    #               page_size, num_pages, use_request_ids, stream)
    assert int(args_compact[5]) == tokens
    assert int(args_compact[6]) == indexed_width
    assert int(args_compact[7]) == num_requests
    assert int(args_compact[8]) == max_pages
    assert int(args_compact[9]) == max_pages
    assert int(args_compact[12]) == 1

    # Backward-compatible mode: expanded page_table (tokens, max_pages), request_ids=None.
    expanded_page_table = torch.zeros((tokens, max_pages), dtype=torch.int32)
    out_legacy, args_legacy = _map_indexed_pages_args(
        indexed_indices,
        indexed_lengths,
        expanded_page_table,
        binding.scratch.mapped_indices,
        page_size=64,
        num_pages=1024,
    )
    assert out_legacy.shape == (tokens, indexed_width)
    assert int(args_legacy[7]) == tokens
    assert int(args_legacy[12]) == 0
