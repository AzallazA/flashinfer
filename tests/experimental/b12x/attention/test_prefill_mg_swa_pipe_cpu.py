"""CPU structural & protocol tests for prefill_mg SWA MXFP8 interleaving (P5)."""

from __future__ import annotations

import pytest

from b12x.attention._shared.mla.prefill_mg import (
    UnifiedPrefillMGKernel,
    s6_s1_pv_qk_interleaved_swa_mg2,
)
from b12x.attention._shared.mla.smem_mg import make_smem_layout_mg
from b12x.attention._shared.mla.traits import (
    ComputeMode,
    ModelType,
    ScaleFormat,
    make_unified_traits,
)


def test_prefill_mg_swa_pipe_kernel_flag_and_smem_contract() -> None:
    traits = make_unified_traits(
        ModelType.DSV41,
        ComputeMode.BF16,
        ScaleFormat.NVFP4_E4M3,
        fp8_rope=False,
    )
    layout_hg1 = make_smem_layout_mg(traits, mg_n_hg=1)
    assert layout_hg1.kv_fp8_buf_bytes >= traits.bi * 544

    k_on = UnifiedPrefillMGKernel(
        traits,
        layout_hg1,
        page_block_size=64,
        num_tiles=16,
        replicate_h=1,
        num_heads=16,
        q_stride=(16 * 576, 576, 1),
        indices_stride0=1024,
        output_stride=(16 * 512, 512, 1),
        out_lse_stride=(16, 1),
        has_sink=False,
        topk=1024,
        swa_pipe=True,
    )
    k_off = UnifiedPrefillMGKernel(
        traits,
        layout_hg1,
        page_block_size=64,
        num_tiles=16,
        replicate_h=1,
        num_heads=16,
        q_stride=(16 * 576, 576, 1),
        indices_stride0=1024,
        output_stride=(16 * 512, 512, 1),
        out_lse_stride=(16, 1),
        has_sink=False,
        topk=1024,
        swa_pipe=False,
    )
    assert k_on.swa_pipe is True
    assert k_off.swa_pipe is False
    assert callable(s6_s1_pv_qk_interleaved_swa_mg2)


@pytest.mark.parametrize("active_main_tiles", [0, 1, 2, 3, 4, 5, 16])
@pytest.mark.parametrize("num_extra_tiles", [0, 1, 4])
def test_swa_two_buffer_ring_protocol_and_indexed_handoff(
    active_main_tiles: int, num_extra_tiles: int
) -> None:
    """Simulate IO warp + Math warp SWA 2-buffer mbarrier phases and buffer liveness."""
    # Track full[0..1] and empty[0..1] arrival counts (phase flips every arrival).
    full_count = [0, 0]
    empty_count = [0, 0]
    buf_owner = [None, None]  # tile index currently residing in SWA buf 0/1

    def io_fill(tile_idx: int) -> None:
        buf = tile_idx & 1
        # Must not overwrite a buffer still held by math!
        assert buf_owner[buf] is None
        buf_owner[buf] = tile_idx
        full_count[buf] += 1

    def io_wait_empty(done_tile: int) -> None:
        buf = done_tile & 1
        phase = (done_tile >> 1) & 1
        expected_arrivals = (done_tile >> 1) + 1
        assert (expected_arrivals - 1) & 1 == phase
        assert empty_count[buf] >= expected_arrivals
        assert buf_owner[buf] is None

    def math_wait_full(tile_idx: int) -> None:
        buf = tile_idx & 1
        phase = (tile_idx >> 1) & 1
        expected_arrivals = (tile_idx >> 1) + 1
        assert (expected_arrivals - 1) & 1 == phase
        assert full_count[buf] >= expected_arrivals
        assert buf_owner[buf] == tile_idx

    def math_arrive_empty(tile_idx: int) -> None:
        buf = tile_idx & 1
        assert buf_owner[buf] == tile_idx
        buf_owner[buf] = None
        empty_count[buf] += 1

    # Step through IO and Math interleaved in valid causal order.
    if active_main_tiles > 0:
        # IO prologue fills tile 0 (and tile 1 if present) without waiting on empty.
        io_fill(0)
        if active_main_tiles > 1:
            io_fill(1)

        # Math prologue waits on tile 0 and keeps buf 0 live.
        math_wait_full(0)

        # Steady state: t = 0 .. active_main_tiles - 2
        for t in range(active_main_tiles - 1):
            cur_buf = t & 1
            nxt_t = t + 1
            nxt_buf = nxt_t & 1
            assert cur_buf != nxt_buf
            # Both tile t (PV) and tile t+1 (QK) are simultaneously live in disjoint bufs.
            math_wait_full(nxt_t)
            assert buf_owner[cur_buf] == t
            assert buf_owner[nxt_buf] == nxt_t
            # Release cur_buf for IO tile t+2.
            math_arrive_empty(t)
            if t + 2 < active_main_tiles:
                io_wait_empty(t)
                io_fill(t + 2)

        # Indexed handoff check (IO waits on active_main_tiles - 2 if > 1, then fills idx_phys_offset).
        last_t = active_main_tiles - 1
        last_buf = last_t & 1
        idx_phys_offset = 2 if last_buf == 0 else 0
        if num_extra_tiles > 0:
            if active_main_tiles > 1:
                io_wait_empty(active_main_tiles - 2)
            # Indexed slot 0 bytes [idx_phys_offset*19456 .. +19456) must be disjoint from last_buf [last_buf*34816 .. +34816).
            idx_lo = idx_phys_offset * 64 * 304
            idx_hi = idx_lo + 64 * 304
            swa_lo = last_buf * 64 * 544
            swa_hi = swa_lo + 64 * 544
            assert idx_hi <= swa_lo or swa_hi <= idx_lo

        # Math epilogue drains final SWA tile and releases last_buf.
        math_arrive_empty(last_t)
        assert buf_owner == [None, None]
        assert sum(full_count) == active_main_tiles
        assert sum(empty_count) == active_main_tiles


def test_swa_interleaved_step_and_scale_schedule_matches_standalone() -> None:
    """Verify the 16-step SWA PV+QK interleave covers all 16 PV steps and 32 QK steps."""
    pv_visited = []
    qk_visited = []
    for i in range(16):
        ks_pv = 2 + (i >> 3)
        vc = i & 7
        sw_idx = i >> 2
        sc_slot = i & 3
        pv_visited.append((ks_pv, vc, vc // 2, vc & 1))
        qk_visited.append((i * 2, sw_idx, sc_slot, i * 32))
        qk_visited.append((i * 2 + 1, sw_idx, sc_slot, i * 32 + 16))

    assert len(pv_visited) == 16
    assert pv_visited == [
        (ks, vc, vc // 2, vc & 1) for ks in (2, 3) for vc in range(8)
    ]
    assert len(qk_visited) == 32
    assert qk_visited == [
        (sw * 8 + step, sw, step // 2, (sw * 8 + step) * 16)
        for sw in range(4)
        for step in range(8)
    ]
