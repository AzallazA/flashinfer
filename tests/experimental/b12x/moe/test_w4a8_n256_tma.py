"""CPU structural verification for N256 W4A8 1D TMA bulk-copy staging (P1)."""

from __future__ import annotations

import pytest
import torch

from b12x.moe._shared.kernels.silu import MoEDynamicKernelSilu
from b12x.moe._shared.kernels.w4a8_phase1 import (
    W4A8MaterializedPhase1Kernel,
    w4a8_n256_tma_enabled,
)
from b12x.moe._shared.kernels.w4a8_phase2 import W4A8MaterializedPhase2Kernel


def test_w4a8_n256_tma_env_and_kernel_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("B12X_W4A8_N256_TMA", raising=False)
    assert w4a8_n256_tma_enabled()

    p1_n256 = W4A8MaterializedPhase1Kernel(source_tile_m=128, n64_repacked=False)
    p2_n256 = W4A8MaterializedPhase2Kernel(source_tile_m=128, n64_repacked=False)
    assert p1_n256.use_tma_b is True
    assert p2_n256.use_tma_b is True

    # SMEM offsets & stage strides must be 16B-aligned for TMA bulk g2s, mbar 8B-aligned,
    # and total SMEM must fit 2 CTAs/SM (<= 49 KiB on SM120 100 KiB SMEM).
    assert p1_n256.gate_b_offset % 16 == 0
    assert p1_n256.up_b_offset % 16 == 0
    assert p1_n256.stage_bytes % 16 == 0
    assert p1_n256.mbar_offset % 8 == 0
    assert p1_n256.shared_words * 4 <= 49 * 1024

    assert p2_n256.b_storage_offset % 16 == 0
    assert p2_n256.b_stage_bytes % 16 == 0
    assert p2_n256.mbar_offset % 8 == 0
    assert p2_n256.shared_words * 4 <= 49 * 1024

    # Opt-out disables N256 TMA without disturbing n64_repacked TMA.
    monkeypatch.setenv("B12X_W4A8_N256_TMA", "0")
    assert not w4a8_n256_tma_enabled()
    assert W4A8MaterializedPhase1Kernel(source_tile_m=128, n64_repacked=False).use_tma_b is False
    assert W4A8MaterializedPhase2Kernel(source_tile_m=128, n64_repacked=False).use_tma_b is False
    assert W4A8MaterializedPhase1Kernel(source_tile_m=128, n64_repacked=True).use_tma_b is True
    assert W4A8MaterializedPhase2Kernel(source_tile_m=128, n64_repacked=True).use_tma_b is True

    # Non-M128, trellis, and direct-route kernels never enable TMA B.
    monkeypatch.setenv("B12X_W4A8_N256_TMA", "1")
    assert W4A8MaterializedPhase1Kernel(source_tile_m=64, n64_repacked=False).use_tma_b is False
    assert W4A8MaterializedPhase1Kernel(source_tile_m=16, n64_repacked=False).use_tma_b is False
    assert (
        W4A8MaterializedPhase1Kernel(
            source_tile_m=128, n64_repacked=False, trellis_bits=2
        ).use_tma_b
        is False
    )
    assert W4A8MaterializedPhase2Kernel(source_tile_m=64, n64_repacked=False).use_tma_b is False
    assert (
        W4A8MaterializedPhase2Kernel(
            source_tile_m=1,
            n64_repacked=False,
            direct_routes=True,
            fused_topk=8,
            deterministic_output=True,
        ).use_tma_b
        is False
    )


def test_w4a8_n256_tma_phase1_exact_byte_equivalence() -> None:
    """Verify Phase 1 (tile_n=64) 2x1024B TMA bulk spans match per-thread cp.async exactly."""
    num_tiles = 3
    weights = torch.arange(num_tiles * 4096, dtype=torch.int32)
    tile_n = 64
    stage_chunk_count = tile_n // 32  # 2

    for tile_idx in range(num_tiles):
        tile_word_base = tile_idx * 4096
        for k_half in (0, 1):
            for packed_half in range(4):
                # Reference: legacy per-thread cp_async4_shared_global layout (2048 B = 512 words).
                ref_smem = torch.full((512,), -1, dtype=torch.int32)
                for idx in range(2 * stage_chunk_count * 32):
                    lane = idx & 31
                    kc = idx >> 5
                    chunk = kc % stage_chunk_count
                    kb = kc // stage_chunk_count + k_half * 2
                    src_word = (
                        tile_word_base
                        + kb * (8 * 32 * 4)
                        + (packed_half * stage_chunk_count + chunk) * (32 * 4)
                        + lane * 4
                    )
                    dst_word = idx * 4
                    ref_smem[dst_word : dst_word + 4] = weights[src_word : src_word + 4]

                # TMA bulk g2s: two 1024 B (256-word) contiguous copies.
                tma_smem = torch.full((512,), -2, dtype=torch.int32)
                src_word_k0 = tile_word_base + k_half * 2048 + packed_half * 256
                assert (src_word_k0 * 4) % 16 == 0
                assert ((src_word_k0 + 1024) * 4) % 16 == 0
                tma_smem[0:256] = weights[src_word_k0 : src_word_k0 + 256]
                tma_smem[256:512] = weights[src_word_k0 + 1024 : src_word_k0 + 1280]

                assert torch.equal(tma_smem, ref_smem)
                # Gate + Up = 2 * 2048 B = 4096 B expected by mbarrier.
                assert tma_smem.numel() * 4 * 2 == 4096


def test_w4a8_n256_tma_phase2_exact_byte_equivalence() -> None:
    """Verify Phase 2 (tile_n=128) 2x2048B TMA bulk spans match per-thread cp.async exactly."""
    num_tiles = 3
    weights = torch.arange(num_tiles * 4096, dtype=torch.int32)
    tile_n = 128
    n32_chunks = tile_n // 32  # 4

    for b_tile in range(num_tiles):
        b_word_base = b_tile * 4096
        for k_half in (0, 1):
            for output_tile_parity in (0, 1):
                packed_n32 = output_tile_parity * n32_chunks
                # Reference: legacy per-thread cp_async4_shared_global layout (4096 B = 1024 words).
                ref_smem = torch.full((1024,), -1, dtype=torch.int32)
                for idx in range(2 * n32_chunks * 32):
                    lane = idx & 31
                    kc = idx >> 5
                    chunk = kc % n32_chunks
                    kb = kc // n32_chunks
                    source_kb = k_half * 2 + kb
                    src_word = (
                        b_word_base
                        + source_kb * (8 * 32 * 4)
                        + (packed_n32 + chunk) * (32 * 4)
                        + lane * 4
                    )
                    dst_word = idx * 4
                    ref_smem[dst_word : dst_word + 4] = weights[src_word : src_word + 4]

                # TMA bulk g2s: two 2048 B (512-word) contiguous copies.
                tma_smem = torch.full((1024,), -2, dtype=torch.int32)
                src_word_k0 = b_word_base + k_half * 2048 + packed_n32 * 128
                assert (src_word_k0 * 4) % 16 == 0
                assert ((src_word_k0 + 1024) * 4) % 16 == 0
                tma_smem[0:512] = weights[src_word_k0 : src_word_k0 + 512]
                tma_smem[512:1024] = weights[src_word_k0 + 1024 : src_word_k0 + 1536]

                assert torch.equal(tma_smem, ref_smem)
                # Total B stage = 4096 B expected by mbarrier.
                assert tma_smem.numel() * 4 == 4096


def test_dynamic_kernel_propagates_w4a8_n256_tma() -> None:
    k_on = MoEDynamicKernelSilu(
        32,
        (128, 128),
        quant_recipe="w4a8_mx",
        w4a8_repacked=True,
        w4a8_n64_repacked=False,
        w4a8_n256_tma=True,
        share_input_across_experts=True,
        materialize_intermediate=True,
    )
    assert k_on.materialized_phase1_kernel.use_tma_b is True
    assert k_on.materialized_phase2_kernel.use_tma_b is True

    k_off = MoEDynamicKernelSilu(
        32,
        (128, 128),
        quant_recipe="w4a8_mx",
        w4a8_repacked=True,
        w4a8_n64_repacked=False,
        w4a8_n256_tma=False,
        share_input_across_experts=True,
        materialize_intermediate=True,
    )
    assert k_off.materialized_phase1_kernel.use_tma_b is False
    assert k_off.materialized_phase2_kernel.use_tma_b is False
