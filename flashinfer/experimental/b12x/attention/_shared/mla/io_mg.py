"""DSV4 MG prefill IO helper.

FlashInfer DSV4 prefill bulk-stages only the 448-byte NoPE FP8 payload into
shared memory. The 64-dim RoPE component is consumed from global/L2 by the math
warps, while the 8-byte UE8M0 footer is scalar-gathered into a contiguous smem
scale buffer.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Boolean, Int32, Int64, Uint32

from b12x._lib.intrinsics.memory import (
    cp_async_bulk_g2s_mbar,
    get_ptr_as_int64,
    ld_global_nc_v2_u32,
    ld_global_v2_u32,
    shared_ptr_to_u32,
)
from b12x._lib.intrinsics.atomics import st_shared_u32
from .io import stage_dsv41_fp8_scales

_DSV4_IO_STRIDE = 576
_DSV4_NOPE_BYTES = 448
_DSV4_FOOTER_BYTES = 8
_IO_THREADS = 128

# GLM (ARBITRARY_FP32) KV gmem layout: per-token 656B contiguous record
# (512 e4m3 nope + 16 inline fp32 scales + 128 bf16 rope). NO grouped footer --
# the inline fp32 scales travel WITH the nope (bulk #1, 528B -> kv_fp8 row). The
# MG path reads rope from global/L2 (no smem staging), so only the 528B bulk is
# issued here.
_GLM_IO_STRIDE = 656
_GLM_NOPE_SCALE_BYTES = 528
_GLM_NEXT_IO_STRIDE = 528
# NVFP4 MLA latent record: 256B E2M1 NoPE + 32B E4M3 group-16 scales + 16B pad
# + 128B BF16 RoPE. The 288B NoPE+scales+pad region bulk-copies into the kv_fp8
# row; RoPE is read from global/L2 by the math exactly like GLM.
_NVFP4_IO_STRIDE = 432
_GLM_NEXT_NVFP4_IO_STRIDE = 304
_NVFP4_NOPE_SCALE_BYTES = 288
_NVFP4_FP8_ROPE_IO_STRIDE = 368


@cute.jit
def io_issue_gather_dsv4_nope(
    kv_cache_u8: cute.Tensor,
    topk_indices: cute.Tensor,
    kv_fp8_dst_addr: Int32,
    kv_sc_dst_addr: Int32,
    full_mbar_ptr,
    g_start: Int32,
    g_end: Int32,
    page_block_size: Int32,
    stride_kv_block: Int64,
    io_lane: Int32,
    *,
    bi: cutlass.Constexpr,
    kv_smem_stride: cutlass.Constexpr,
    io_threads: cutlass.Constexpr = _IO_THREADS,
    dsv41_swa: cutlass.Constexpr = True,
    coherent_loads: cutlass.Constexpr = False,
):
    """Gather one BI=64 DSV4 prefill tile into MG smem.

    This is the DSV4-only equivalent of FlashInfer
    ``io_gather_scales`` + ``io_bulk_gather_tile`` with
    ``KV_SMEM_COPY_BYTES == D_NOPE``.
    """
    if cutlass.const_expr(kv_smem_stride == 544):
        io_issue_gather_glm_mg(
            kv_cache_u8,
            topk_indices,
            kv_fp8_dst_addr,
            full_mbar_ptr,
            g_start,
            g_end,
            page_block_size,
            stride_kv_block,
            io_lane,
            bi=bi,
            kv_smem_stride=kv_smem_stride,
            io_threads=io_threads,
            scale_format=2,
            has_rope=False,
            dsv41=True,
            dsv41_swa=dsv41_swa,
            coherent_loads=coherent_loads,
        )
        return
    _ios = Int64(_DSV4_IO_STRIDE)
    _nope = Int32(_DSV4_NOPE_BYTES)
    _foot = Int32(_DSV4_FOOTER_BYTES)

    eo = Int32(0)
    for _ in cutlass.range_constexpr((bi + io_threads - 1) // io_threads):
        entry = eo + io_lane
        if entry < Int32(bi):
            cand_pos = g_start + entry
            idx_raw = Int32(-1)
            if cand_pos < g_end:
                idx_raw = Int32(topk_indices[cand_pos])

            f0 = Uint32(0)
            f1 = Uint32(0)
            if idx_raw >= Int32(0):
                block_idx = idx_raw // page_block_size
                local_idx = idx_raw - block_idx * page_block_size
                scale_base_off = (
                    Int64(block_idx) * stride_kv_block
                    + Int64(page_block_size) * _ios
                    + Int64(local_idx) * Int64(_foot)
                )
                if cutlass.const_expr(coherent_loads):
                    f0, f1 = ld_global_v2_u32(
                        get_ptr_as_int64(kv_cache_u8, scale_base_off)
                    )
                else:
                    f0, f1 = ld_global_nc_v2_u32(
                        get_ptr_as_int64(kv_cache_u8, scale_base_off)
                    )
            s_byte = entry * _foot
            st_shared_u32(kv_sc_dst_addr + s_byte, f0)
            st_shared_u32(kv_sc_dst_addr + s_byte + Int32(4), f1)
        eo += Int32(io_threads)

    cute.arch.fence_acq_rel_cta()

    if io_lane == Int32(0):
        cute.arch.mbarrier_arrive_and_expect_tx(
            full_mbar_ptr, Int32(bi * _DSV4_NOPE_BYTES)
        )

    full_mbar_u32 = shared_ptr_to_u32(full_mbar_ptr)
    eo = Int32(0)
    for _ in cutlass.range_constexpr((bi + io_threads - 1) // io_threads):
        entry = eo + io_lane
        if entry < Int32(bi):
            cand_pos = g_start + entry
            idx_raw = Int32(-1)
            if cand_pos < g_end:
                idx_raw = Int32(topk_indices[cand_pos])
            idx = idx_raw
            if idx < Int32(0):
                idx = Int32(0)
            block_idx = idx // page_block_size
            local_idx = idx - block_idx * page_block_size
            data_base_off = Int64(block_idx) * stride_kv_block + Int64(local_idx) * _ios
            cp_async_bulk_g2s_mbar(
                kv_fp8_dst_addr + entry * Int32(kv_smem_stride),
                get_ptr_as_int64(kv_cache_u8, data_base_off),
                _nope,
                full_mbar_u32,
            )
        eo += Int32(io_threads)


@cute.jit
def io_issue_gather_glm_mg(
    kv_cache_u8: cute.Tensor,
    topk_indices: cute.Tensor,
    kv_fp8_dst_addr: Int32,
    full_mbar_ptr,
    g_start: Int32,
    g_end: Int32,
    page_block_size: Int32,
    stride_kv_block: Int64,
    io_lane: Int32,
    *,
    bi: cutlass.Constexpr,
    kv_smem_stride: cutlass.Constexpr,  # 528 GLM / 288 NVFP4 (smem nope row stride)
    io_threads: cutlass.Constexpr = _IO_THREADS,
    scale_format: cutlass.Constexpr = 1,
    fp8_rope: cutlass.Constexpr = False,
    has_rope: cutlass.Constexpr = True,
    per_token_latent_scale: cutlass.Constexpr = False,
    kv_sc_dst_addr: Int32 = Int32(0),
    dsv41: cutlass.Constexpr = False,
    dsv41_swa: cutlass.Constexpr = True,
    dsv41_fp8: cutlass.Constexpr = False,
    ratio_dst_addr: Int32 = Int32(0),
    ratio_stride: cutlass.Constexpr = 0,
    coherent_loads: cutlass.Constexpr = False,
    valid_mask_dst_addr: Int32 = Int32(0),
    use_u64_valid_mask: cutlass.Constexpr = False,
):
    """Gather one BI=64 GLM prefill tile into MG smem.

    GLM analogue of ``io_issue_gather_dsv4_nope``: the per-token 656B record's
    NoPE+inline-fp32-scales (528B) bulk-copies into the kv_fp8 row (the inline
    fp32 scales travel WITH the nope and are read post-MMA by the math). There is
    NO grouped UE8M0 footer (so NO scalar scale gather) and -- like the DSV4 MG
    path -- RoPE is read from global/L2 by the math (NOT staged to smem), so the
    528-stride GLM KV fits the carveout for mg_n_hg==2. Single full mbarrier (the
    MG convention): the leader arrives + expect_tx over the BI 528B bulks.

    ``scale_format`` (const_expr): ARBITRARY_FP32 (1, GLM 656B/528B) or
    NVFP4_E4M3 (2, NVFP4 432B/288B) record geometry."""
    if cutlass.const_expr(dsv41 and not dsv41_fp8):
        _ios = Int64(528 if dsv41_swa else 288)
        _nope = Int32(528 if dsv41_swa else 288)
        _tag_off = Int32(528 if (dsv41_swa or kv_smem_stride >= 544) else 288)
        arrive_lanes = min(int(bi), int(io_threads))
        arrive_warps = (arrive_lanes + 31) // 32
        if io_lane < Int32(arrive_warps * 32):
            io_iters = (bi + io_threads - 1) // io_threads
            cached_idx = cute.make_rmem_tensor((io_iters,), Int32)
            warp_valid = Int32(0)
            warp_ballot = Uint32(0)
            for it in cutlass.range_constexpr(io_iters):
                entry = Int32(it * io_threads) + io_lane
                idx_raw = Int32(-1)
                if entry < Int32(bi) and g_start + entry < g_end:
                    idx_raw = Int32(topk_indices[g_start + entry])
                cached_idx[it] = idx_raw
                is_valid = (entry < Int32(bi)) & (idx_raw >= Int32(0))
                warp_ballot = cute.arch.vote_ballot_sync(Boolean(is_valid))
                warp_valid += Int32(cute.arch.popc(warp_ballot))
            # Register exact valid TMA bytes and launch bulk copies BEFORE
            # tag/mask SMEM writes so DRAM latency overlaps staging.
            if (io_lane & Int32(31)) == Int32(0) and warp_valid > Int32(0):
                cute.arch.mbarrier_expect_tx(full_mbar_ptr, warp_valid * _nope)
            cute.arch.sync_warp()
            full_mbar_u32 = shared_ptr_to_u32(full_mbar_ptr)
            for it in cutlass.range_constexpr(io_iters):
                entry = Int32(it * io_threads) + io_lane
                idx_raw = cached_idx[it]
                if entry < Int32(bi) and idx_raw >= Int32(0):
                    block_idx = idx_raw // page_block_size
                    local_idx = idx_raw - block_idx * page_block_size
                    data_base_off = (
                        Int64(block_idx) * stride_kv_block + Int64(local_idx) * _ios
                    )
                    cp_async_bulk_g2s_mbar(
                        kv_fp8_dst_addr + entry * Int32(kv_smem_stride),
                        get_ptr_as_int64(kv_cache_u8, data_base_off),
                        _nope,
                        full_mbar_u32,
                    )
            if cutlass.const_expr(
                use_u64_valid_mask
                and not dsv41_swa
                and bi == 64
                and io_threads >= 64
            ):
                # Wave 32.1-3E: store the two 32-bit warp validity ballots
                # directly into unused w_head_sc (8 B/slot * 3 slots = 24 B),
                # replacing 64 per-row source_tag STS.32 writes with 2 STS.32.
                if (io_lane & Int32(31)) == Int32(0):
                    st_shared_u32(
                        valid_mask_dst_addr + (io_lane >> Int32(5)) * Int32(4),
                        warp_ballot,
                    )
            else:
                for it in cutlass.range_constexpr(io_iters):
                    entry = Int32(it * io_threads) + io_lane
                    if entry < Int32(bi):
                        source_tag = Uint32(2)
                        if cached_idx[it] >= Int32(0):
                            source_tag = Uint32(1 if dsv41_swa else 0)
                        st_shared_u32(
                            kv_fp8_dst_addr + entry * Int32(kv_smem_stride) + _tag_off,
                            source_tag,
                        )
            # Fence all tag writes at CTA scope, sync warp so each warp's leader
            # observes its 32 lanes' fences, then emit only arrive_warps arrives.
            cute.arch.fence_acq_rel_cta()
            cute.arch.sync_warp()
            if (io_lane & Int32(31)) == Int32(0):
                cute.arch.mbarrier_arrive(full_mbar_ptr)
        return

    if cutlass.const_expr(dsv41):
        _ios = Int64(528 if dsv41_swa else 288)
        _nope = Int32(528 if dsv41_swa else 288)
        _tag_off = Int32(528 if (dsv41_swa or kv_smem_stride >= 544) else 288)
        eo = Int32(0)
        for _ in cutlass.range_constexpr((bi + io_threads - 1) // io_threads):
            entry = eo + io_lane
            if entry < Int32(bi):
                idx_raw = Int32(-1)
                if g_start + entry < g_end:
                    idx_raw = Int32(topk_indices[g_start + entry])
                source_tag = Uint32(2)
                if idx_raw >= Int32(0):
                    source_tag = Uint32(1 if dsv41_swa else 0)
                st_shared_u32(
                    kv_fp8_dst_addr + entry * Int32(kv_smem_stride) + _tag_off,
                    source_tag,
                )
                if cutlass.const_expr(dsv41_fp8):
                    metadata_idx = idx_raw
                    if metadata_idx < Int32(0):
                        metadata_idx = Int32(0)
                    metadata_block = metadata_idx // page_block_size
                    metadata_local = metadata_idx - metadata_block * page_block_size
                    stage_dsv41_fp8_scales(
                        kv_cache_u8,
                        Int64(metadata_block) * stride_kv_block
                        + Int64(metadata_local) * _ios,
                        ratio_dst_addr + entry * Int32(ratio_stride),
                        kv_sc_dst_addr + entry * Int32(8),
                        idx_raw >= Int32(0),
                        swa=dsv41_swa,
                        coherent_loads=coherent_loads,
                    )
            eo += Int32(io_threads)
        cute.arch.fence_acq_rel_cta()
    elif cutlass.const_expr(scale_format == 2):
        if cutlass.const_expr(fp8_rope):
            _ios = Int64(_NVFP4_FP8_ROPE_IO_STRIDE)
        elif cutlass.const_expr(has_rope):
            _ios = Int64(_NVFP4_IO_STRIDE)
        else:
            _ios = Int64(_GLM_NEXT_NVFP4_IO_STRIDE)
        _nope = Int32(_NVFP4_NOPE_SCALE_BYTES)
    else:
        _ios = Int64(_GLM_IO_STRIDE if has_rope else _GLM_NEXT_IO_STRIDE)
        _nope = Int32(_GLM_NOPE_SCALE_BYTES)

    if cutlass.const_expr(scale_format == 2 and per_token_latent_scale):
        # NVFP4 two-level record: scalar-gather the per-token fp32 latent
        # scale ([292, 296); loaded as the second word of the 8-aligned pair
        # at [288, 296)) into the contiguous smem kv_sc buffer -- the MG
        # analogue of the DSV4 footer gather above.  The fence orders these
        # stores before the leader's arrive, exactly like the DSV4 path.
        eo = Int32(0)
        for _ in cutlass.range_constexpr((bi + io_threads - 1) // io_threads):
            entry = eo + io_lane
            if entry < Int32(bi):
                cand_pos = g_start + entry
                idx_raw = Int32(-1)
                if cand_pos < g_end:
                    idx_raw = Int32(topk_indices[cand_pos])
                f1 = Uint32(0)
                if idx_raw >= Int32(0):
                    block_idx = idx_raw // page_block_size
                    local_idx = idx_raw - block_idx * page_block_size
                    scale_base_off = (
                        Int64(block_idx) * stride_kv_block
                        + Int64(local_idx) * _ios
                        + Int64(288)
                    )
                    if cutlass.const_expr(coherent_loads):
                        _, f1 = ld_global_v2_u32(
                            get_ptr_as_int64(kv_cache_u8, scale_base_off)
                        )
                    else:
                        _, f1 = ld_global_nc_v2_u32(
                            get_ptr_as_int64(kv_cache_u8, scale_base_off)
                        )
                st_shared_u32(kv_sc_dst_addr + entry * Int32(4), f1)
            eo += Int32(io_threads)
        cute.arch.fence_acq_rel_cta()

    if io_lane == Int32(0):
        cute.arch.mbarrier_arrive_and_expect_tx(full_mbar_ptr, Int32(bi) * _nope)

    full_mbar_u32 = shared_ptr_to_u32(full_mbar_ptr)
    eo = Int32(0)
    for _ in cutlass.range_constexpr((bi + io_threads - 1) // io_threads):
        entry = eo + io_lane
        if entry < Int32(bi):
            cand_pos = g_start + entry
            idx_raw = Int32(-1)
            if cand_pos < g_end:
                idx_raw = Int32(topk_indices[cand_pos])
            idx = idx_raw
            if idx < Int32(0):
                idx = Int32(0)
            block_idx = idx // page_block_size
            local_idx = idx - block_idx * page_block_size
            data_base_off = Int64(block_idx) * stride_kv_block + Int64(local_idx) * _ios
            # NoPE + inline fp32 scales (528B) -> kv_fp8 row.
            cp_async_bulk_g2s_mbar(
                kv_fp8_dst_addr + entry * Int32(kv_smem_stride),
                get_ptr_as_int64(kv_cache_u8, data_base_off),
                _nope,
                full_mbar_u32,
            )
        eo += Int32(io_threads)


@cute.jit
def io_issue_gather_dsv41_swa32(
    kv_cache_u8: cute.Tensor,
    topk_indices: cute.Tensor,
    kv_fp8_dst_addr: Int32,
    valid_mask_dst_addr: Int32,
    full_mbar_ptr,
    g_start: Int32,
    g_end: Int32,
    page_block_size: Int32,
    stride_kv_block: Int64,
    io_lane: Int32,
    *,
    coherent_loads: cutlass.Constexpr = False,
):
    """Gather one 32-row DSV4.1 SWA MXFP8 sub-tile at conflict-free 528B stride.

    Uses a single IO warp (``io_lane < 32``):
    - Computes the exact 32-bit candidate validity mask via one ``vote_ballot_sync``.
    - Registers exact valid TMA bytes (``popc(valid_mask) * 528``) via
      ``mbarrier_expect_tx`` and launches 528B ``cp.async.bulk`` transfers before
      storing the 4-byte ``valid_mask`` to shared memory.
    - Emits ``fence_acq_rel_cta()`` + ``sync_warp()`` and a single warp-leader
      ``mbarrier_arrive(full_mbar_ptr)`` (so ``full_mbar_ptr`` must be initialized
      with arrive count 1).
    """
    if io_lane < Int32(32):
        idx_raw = Int32(-1)
        if g_start + io_lane < g_end:
            idx_raw = Int32(topk_indices[g_start + io_lane])
        is_valid = idx_raw >= Int32(0)
        valid_mask = cute.arch.vote_ballot_sync(Boolean(is_valid))
        warp_valid = Int32(cute.arch.popc(valid_mask))
        if io_lane == Int32(0) and warp_valid > Int32(0):
            cute.arch.mbarrier_expect_tx(full_mbar_ptr, warp_valid * Int32(528))
        cute.arch.sync_warp()
        full_mbar_u32 = shared_ptr_to_u32(full_mbar_ptr)
        if is_valid:
            block_idx = idx_raw // page_block_size
            local_idx = idx_raw - block_idx * page_block_size
            data_base_off = (
                Int64(block_idx) * stride_kv_block + Int64(local_idx) * Int64(528)
            )
            cp_async_bulk_g2s_mbar(
                kv_fp8_dst_addr + io_lane * Int32(528),
                get_ptr_as_int64(kv_cache_u8, data_base_off),
                Int32(528),
                full_mbar_u32,
            )
        if io_lane == Int32(0):
            st_shared_u32(valid_mask_dst_addr, valid_mask)
        cute.arch.fence_acq_rel_cta()
        cute.arch.sync_warp()
        if io_lane == Int32(0):
            cute.arch.mbarrier_arrive(full_mbar_ptr)


@cute.jit
def io_issue_gather_dsv41_idx32(
    kv_cache_u8: cute.Tensor,
    topk_indices: cute.Tensor,
    kv_fp8_dst_addr: Int32,
    valid_mask_dst_addr: Int32,
    full_mbar_ptr,
    g_start: Int32,
    g_end: Int32,
    page_block_size: Int32,
    stride_kv_block: Int64,
    io_lane: Int32,
    *,
    coherent_loads: cutlass.Constexpr = False,
):
    """Gather one 32-row DSV4.1 Indexed NVFP4 tile at conflict-free 304B stride (MG4).

    Uses a single IO warp (``io_lane < 32``):
    - Computes the exact 32-bit candidate validity mask via one ``vote_ballot_sync``.
    - Registers exact valid TMA bytes (``popc(valid_mask) * 288``) via
      ``mbarrier_expect_tx`` and launches 288B ``cp.async.bulk`` transfers into
      304B-strided SMEM rows before storing the 4-byte ``valid_mask`` to SMEM.
    - Emits ``fence_acq_rel_cta()`` + ``sync_warp()`` and a single warp-leader
      ``mbarrier_arrive(full_mbar_ptr)`` (arrive count == 1).
    """
    if io_lane < Int32(32):
        idx_raw = Int32(-1)
        if g_start + io_lane < g_end:
            idx_raw = Int32(topk_indices[g_start + io_lane])
        is_valid = idx_raw >= Int32(0)
        valid_mask = cute.arch.vote_ballot_sync(Boolean(is_valid))
        warp_valid = Int32(cute.arch.popc(valid_mask))
        if io_lane == Int32(0) and warp_valid > Int32(0):
            cute.arch.mbarrier_expect_tx(full_mbar_ptr, warp_valid * Int32(288))
        cute.arch.sync_warp()
        full_mbar_u32 = shared_ptr_to_u32(full_mbar_ptr)
        if is_valid:
            block_idx = idx_raw // page_block_size
            local_idx = idx_raw - block_idx * page_block_size
            data_base_off = (
                Int64(block_idx) * stride_kv_block + Int64(local_idx) * Int64(288)
            )
            cp_async_bulk_g2s_mbar(
                kv_fp8_dst_addr + io_lane * Int32(304),
                get_ptr_as_int64(kv_cache_u8, data_base_off),
                Int32(288),
                full_mbar_u32,
            )
        if io_lane == Int32(0):
            st_shared_u32(valid_mask_dst_addr, valid_mask)
        cute.arch.fence_acq_rel_cta()
        cute.arch.sync_warp()
        if io_lane == Int32(0):
            cute.arch.mbarrier_arrive(full_mbar_ptr)


@cute.jit
def io_issue_gather_dsv41_swa16(
    kv_cache_u8: cute.Tensor,
    topk_indices: cute.Tensor,
    kv_fp8_dst_addr: Int32,
    valid_mask_dst_addr: Int32,
    full_mbar_ptr,
    g_start: Int32,
    g_end: Int32,
    page_block_size: Int32,
    stride_kv_block: Int64,
    io_lane: Int32,
    *,
    coherent_loads: cutlass.Constexpr = False,
):
    """Gather one 16-row DSV4.1 SWA MXFP8 tile at conflict-free 528B stride (MG4).

    Uses a single IO warp (``io_lane < 32``; active lanes ``0..15``):
    - Computes the exact 16-bit candidate validity mask via one ``vote_ballot_sync``.
    - Registers exact valid TMA bytes (``popc(valid_mask) * 528``) via
      ``mbarrier_expect_tx`` and launches 528B ``cp.async.bulk`` transfers into
      528B-strided SMEM rows before storing the 4-byte ``valid_mask`` to SMEM.
    - Emits ``fence_acq_rel_cta()`` + ``sync_warp()`` and a single warp-leader
      ``mbarrier_arrive(full_mbar_ptr)`` (arrive count == 1).
    """
    if io_lane < Int32(32):
        idx_raw = Int32(-1)
        if io_lane < Int32(16) and g_start + io_lane < g_end:
            idx_raw = Int32(topk_indices[g_start + io_lane])
        is_valid = (io_lane < Int32(16)) & (idx_raw >= Int32(0))
        valid_mask = cute.arch.vote_ballot_sync(Boolean(is_valid))
        warp_valid = Int32(cute.arch.popc(valid_mask))
        if io_lane == Int32(0) and warp_valid > Int32(0):
            cute.arch.mbarrier_expect_tx(full_mbar_ptr, warp_valid * Int32(528))
        cute.arch.sync_warp()
        full_mbar_u32 = shared_ptr_to_u32(full_mbar_ptr)
        if is_valid:
            block_idx = idx_raw // page_block_size
            local_idx = idx_raw - block_idx * page_block_size
            data_base_off = (
                Int64(block_idx) * stride_kv_block + Int64(local_idx) * Int64(528)
            )
            cp_async_bulk_g2s_mbar(
                kv_fp8_dst_addr + io_lane * Int32(528),
                get_ptr_as_int64(kv_cache_u8, data_base_off),
                Int32(528),
                full_mbar_u32,
            )
        if io_lane == Int32(0):
            st_shared_u32(valid_mask_dst_addr, valid_mask)
        cute.arch.fence_acq_rel_cta()
        cute.arch.sync_warp()
        if io_lane == Int32(0):
            cute.arch.mbarrier_arrive(full_mbar_ptr)


@cute.jit
def io_issue_q_bf16_tma(
    q_token: cute.Tensor,
    q_nope_bf16_g0_addr: Int32,
    q_nope_bf16_g1_addr: Int32,
    q_full_mbar_ptr,
    head_base: Int32,
    io_lane: Int32,
    *,
    q_stride_head: cutlass.Constexpr,
    q_nope_bf16_stride: cutlass.Constexpr,
):
    """TMA-fetch 32 BF16 Q heads (32 x 1024 B = 32,768 B) into q_nope_bf16 (mg2).

    Runs on a single IO warp (``io_lane < 32``) while math warps finish the
    prior persistent item's final PV + S7 epilogue. Requires 16B-aligned Q
    head rows (``q_stride_dim == 1``, ``q_stride_head % 8 == 0``).
    """
    if io_lane < Int32(32):
        if io_lane == Int32(0):
            cute.arch.mbarrier_expect_tx(q_full_mbar_ptr, Int32(32 * 1024))
        cute.arch.sync_warp()
        q_full_u32 = shared_ptr_to_u32(q_full_mbar_ptr)
        g = io_lane >> Int32(4)
        hl = io_lane & Int32(15)
        dst_base = q_nope_bf16_g0_addr
        if g != Int32(0):
            dst_base = q_nope_bf16_g1_addr
        dst_addr = dst_base + hl * Int32(q_nope_bf16_stride * 2)
        src_ptr = get_ptr_as_int64(q_token, Int64(0)) + (
            (head_base + io_lane).to(Int64) * Int64(q_stride_head) * Int64(2)
        )
        cp_async_bulk_g2s_mbar(dst_addr, src_ptr, Int32(1024), q_full_u32)
        cute.arch.sync_warp()
        if io_lane == Int32(0):
            cute.arch.mbarrier_arrive(q_full_mbar_ptr)
