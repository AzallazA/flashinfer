"""Standalone materialized-W4A8 FC1 kernel for dense prefill regimes.

The dynamic front end owns routing, input quantization, and publication of
compact expert-major source tiles. FC1 consumes M16 or M64 chunks and uses
M32 arithmetic for compact M64 chunks with at most 32 valid rows. Each task
computes gate and up in one K sweep, applies the selected gated activation,
and writes the caller-owned MXFP8 intermediate workspace.

Keeping the compute body separate from routing and FC2 removes the monolithic
kernel's register/shared-memory union. The CTA budget sets the compiler
residency target and launch-grid multiplier. Preparation retains budget two and
can select three for native N64 M16 SiLU with inline CSF scales. Launches use
caller-owned storage and support capture and replay without host reads or
allocations.
"""

from __future__ import annotations

import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from cutlass.cutlass_dsl import Int32, Int64, Uint16, Uint32

from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_f32x4_to_e4m3x4,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import fmax_f32, fabs_f32
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    cp_async4_shared_global_zfill,
    cp_async_bulk_g2s_mbar_l2hint,
    cp_async_u32_shared_global,
    cp_async_u32_shared_global_zfill,
    create_l2_evict_first_policy,
    create_l2_evict_normal_policy,
    get_ptr_as_int64,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x4_b16,
    shared_ptr_to_u32,
    st_global_v2_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.mma import (
    e2m1x8_to_qmma_e2m1x8,
    mxfp8_mma_m16n8k32_f32_e2m1,
    mxfp8_mma_m16n8k32_f32_e2m1_e4m3,
    mxfp8_mma_m16n8k32_f32_e4m3,
)
from b12x.moe._shared.kernels._w4a8_mma import (
    mxfp8_mma_m16n8k32_2x_e2m1,
    mxfp8_mma_m16n16k32_gate_up_e2m1,
    mxfp8_mma_m16n16k32_gate_up_e2m1_with_ldsm,
    w4a8_fused_ldsm_mma4x_enabled,
    w4a8_ldsm_warp_fence_enabled,
    w4a8_mma_side_effects_enabled,
    w4a8_mma_split2x_enabled,
    w4a8_p1_break_mov_storm,
    w4a8_warp_sched_fence,
)
from b12x.moe._shared.kernels.w4a8_super_tile import (
    W4A8SuperTilePhase1M256Kernel,
    w4a8_p1_m256_enabled,
)
from b12x._lib.quant.csf_inline import (
    csf_inline_branchless_enabled,
    w4a8_tma_csf_codes_enabled,
)
from b12x._lib.intrinsics.atomics import (
    atomic_add_global_i32,
    ld_shared_bf16_to_f32,
    ld_shared_u32,
    st_shared_u32,
)
from b12x._lib.intrinsics.packed import (
    bfloat2_habs2,
    bfloat2_hmax2,
    bfloat2_hmax_to_f32,
    byte_perm,
    pack_f32x2_to_bfloat2,
)
from b12x._lib.intrinsics.quantization import quantize_block_fp8_mx
from b12x.moe._shared.kernels.w4a8_trellis_decode import (
    _w4a8_had128_quad,
    _w4a8_stage_trellis_b_tile,
    _w4a8_trellis_lane_geom,
    _w4a8_trellis_pair_words_both,
    _w4a8_trellis_permute_k32,
)
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x.moe._shared.kernels.activations import (
    SITU,
    SITU_DEFAULT_BETA,
    SITU_DEFAULT_LINEAR_BETA,
)


def w4a8_n256_tma_enabled() -> bool:
    """Return whether 1D TMA bulk copy + .L2::evict_first is enabled for N256 W4A8."""
    return os.getenv("B12X_W4A8_N256_TMA", "1") != "0"


def w4a8_l2_multitile_enabled() -> bool:
    """Use L2::evict_normal (instead of evict_first) on multi-tile experts.

    Wave 30.3 3-way cooled (37/39/41C @ 450W) A/B/C proved L2_MULTITILE=1 on
    Phase 1 (with P1_GROUP_N=12, P2_GROUP_N=8) wins
    +546..+761 tok/s at 450W and +446..+1,588 tok/s (66.0K) at 600W.
    """
    return os.getenv("B12X_W4A8_L2_MULTITILE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


_W4A8_P1_VALID_GROUP_N = (4, 6, 12)


def w4a8_p1_group_n() -> int:
    """Return the N64 output-tile strip width for fast_m128_src W4A8 Phase 1.

    Guarded by ``B12X_W4A8_P1_GROUP_N`` (valid values ``4, 6, 12``; default ``12``
    locked after Wave 30 Gate 2a SM120 A/B for N=768 -> 12 N64 tiles).
    """
    raw = os.getenv("B12X_W4A8_P1_GROUP_N", "").strip()
    if raw:
        try:
            val = int(raw)
        except ValueError:
            return 12
        if val in _W4A8_P1_VALID_GROUP_N:
            return val
    return 12


def w4a8_pdl_enabled(device=None) -> bool:
    """Return whether SM120 PDL is enabled for split-materialized M128 W4A8 MoE.

    Guarded by ``B12X_MOE_W4A8_PDL`` (default ``"1"`` on SM120).
    """
    return sm120_consumer_pdl_enabled(
        device, env_var="B12X_MOE_W4A8_PDL", default=True
    )


def w4a8_ldmatrix_fused_mma_enabled() -> bool:
    """Enable ``ldmatrix.m8n8.x4`` + fused 4-MMA inline asm on fast M128 W4A8 (PF30.7-1a).

    Guarded by ``B12X_W4A8_LDMATRIX_FUSED_MMA`` (default ``"1"``).
    """
    return os.getenv("B12X_W4A8_LDMATRIX_FUSED_MMA", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def w4a8_tma_intermediate_enabled() -> bool:
    """Write ``intermediate_u32`` K64-tile-major pre-swizzled for 1D TMA in P2 (PF30.9-2B).

    Guarded by ``B12X_W4A8_TMA_INTERMEDIATE`` (default ``"1"``). Strictly active
    only when ``source_tile_m == 128``, ``rows_capacity % 128 == 0``,
    ``not deterministic_output``, and ``use_tma_b`` is enabled (0 B extra VRAM).
    """
    return os.getenv("B12X_W4A8_TMA_INTERMEDIATE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def w4a8_k128_bid_enabled() -> bool:
    """Unroll K64 loop by 2 on ``compute_m >= k128_bid_min_m`` to use native ``bid_a/bid_b in {0..3}`` (PF30.9-2C)."""
    return os.getenv("B12X_W4A8_K128_BID", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def w4a8_k128_bid_min_m() -> int:
    """Minimum ``compute_m`` for K128 unroll-by-2 bid_a/bid_b specialization.

    Guarded by ``B12X_W4A8_K128_BID_MIN_M`` (valid values in ``{16, 32, 48, 64, 80, 96, 128}``;
    default ``"16"``).
    """
    raw = os.getenv("B12X_W4A8_K128_BID_MIN_M", "16").strip()
    try:
        val = int(raw)
    except ValueError:
        return 16
    return val if val in (16, 32, 48, 64, 80, 96, 112, 128) else 16


def w4a8_hoist_a_gather_enabled() -> bool:
    """Hoist loop-invariant token-gather base pointers outside Phase 1 K64 loop.

    Guarded by ``B12X_W4A8_HOIST_A_GATHER`` (default ``"1"``).
    """
    return os.getenv("B12X_W4A8_HOIST_A_GATHER", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def w4a8_p1_tma_sfb_enabled() -> bool:
    """Fold Phase 1 gate/up SFB (2x256 B) into B's 1D TMA transaction.

    Guarded by ``B12X_W4A8_P1_TMA_SFB`` (default ``"1"``).
    """
    return os.getenv("B12X_W4A8_P1_TMA_SFB", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def w4a8_ldsm_pingpong_enabled() -> bool:
    """1-m_block ldmatrix ping-pong (``a_cur``/``a_next``) on full M128 tiles.

    Guarded by ``B12X_W4A8_LDSM_PINGPONG`` (default ``"1"``). Overlaps each
    ``ldmatrix(blk+1)`` with ``mma(blk)`` on ``m_blocks == 8`` without warp
    scheduling fences.
    """
    return os.getenv("B12X_W4A8_LDSM_PINGPONG", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def w4a8_fine_m_ladder_enabled() -> bool:
    """Include ``compute_m=80`` (and ``112`` under icache_opt) in the M128 partial-tile ladder.

    Guarded by ``B12X_W4A8_FINE_M_LADDER`` (default ``"1"``).
    """
    return os.getenv("B12X_W4A8_FINE_M_LADDER", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def w4a8_pair2_mtile_enabled() -> bool:
    """Pair consecutive expert M-tiles (Tile 0 evict_normal + Tile 1 evict_first) on the same CTA (W32-1A).

    Guarded by ``B12X_W4A8_PAIR2_MTILE`` (default ``"1"``). Uses existing
    ``expert_tile_base`` metadata with zero extra VRAM or decode impact.
    """
    return os.getenv("B12X_W4A8_PAIR2_MTILE", "0").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def w4a8_icache_opt_enabled() -> bool:
    """Factor SMEM->Global epilogue out of the compute_m tree + const_expr alignment + HMAX2/HABS2 + compute_m=112 (W32-1B).

    Guarded by ``B12X_W4A8_ICACHE_OPT`` (default ``"1"``).
    """
    return os.getenv("B12X_W4A8_ICACHE_OPT", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def w4a8_icache_v2_enabled() -> bool:
    """Prune dead epilogue bounds guards, hoist TMA/CSF bases, compact CSF patcher, early alpha LDG (W32.1-1B).

    Guarded by ``B12X_W4A8_ICACHE_V2`` (default ``"0"``).
    """
    return os.getenv("B12X_W4A8_ICACHE_V2", "0").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def w4a8_p1_drop_m112_enabled() -> bool:
    """Drop ``compute_m=112`` rung from Phase 1 M128 ladder to shrink .text vs 128 KiB L1 I-cache (W32.1-1B).

    Guarded by ``B12X_W4A8_P1_DROP_M112`` (default ``"0"``).
    """
    return os.getenv("B12X_W4A8_P1_DROP_M112", "0").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def w4a8_preload_2_enabled() -> bool:
    """Use ``preload_slices = 2`` on 3-stage M128 W4A8 prefill pipeline (W32.1-1C).

    Guarded by ``B12X_W4A8_PRELOAD_2`` (default ``"0"``).
    """
    return os.getenv("B12X_W4A8_PRELOAD_2", "0").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def w4a8_l2_fix_enabled() -> bool:
    """Fix P1 tail-tile evict_first race (has_prev -> evict_normal) and lockstep-only P2 L2_MULTITILE (W32.1-1D).

    Guarded by ``B12X_W4A8_L2_FIX`` (default ``"0"``).
    """
    return os.getenv("B12X_W4A8_L2_FIX", "0").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def w4a8_p1_tma_first_enabled() -> bool:
    """Issue Phase 1 ``tid==0`` TMA (B+SFB) before ``LDGSTS.128`` (A) + hoist uniform B/SFB ptrs (W32.2-3A).

    Guarded by ``B12X_W4A8_P1_TMA_FIRST`` (default ``"0"``). Decoupled from
    ``icache_v2`` so B+SFB pointers stay in uniform registers (0 vector regs).
    """
    return os.getenv("B12X_W4A8_P1_TMA_FIRST", "0").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def w4a8_p1_single_fence_enabled() -> bool:
    """Emit ``fence_view_async_shared()`` once per K128 (end of ``k_half==1``) on P1 (W32.2-3A).

    Guarded by ``B12X_W4A8_P1_SINGLE_FENCE`` (default ``"0"``). Active strictly
    when ``stages == 3`` and ``preload_slices == 1`` in ``use_k128_bid``, halving
    ``MEMBAR.ALL.CTA`` (80 -> 40/tile) while keeping Formal #200 TMA WAR ordering
    intact for all 3 stages.
    """
    return os.getenv("B12X_W4A8_P1_SINGLE_FENCE", "0").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def w4a8_p1_epilogue_compact_enabled() -> bool:
    """Compact Phase 1 SwiGLU epilogue (``unroll=1`` over ``blk`` + hoisted alpha + pruned bounds, W32.2-3A).

    Guarded by ``B12X_W4A8_P1_EPILOGUE_COMPACT`` (default ``"0"``). Decoupled
    from ``icache_v2`` and preserves ``compute_m=112`` while shrinking P1
    ``.text`` below the 128 KiB L1 I-cache threshold with ``STACK == 0 B``.
    """
    return os.getenv("B12X_W4A8_P1_EPILOGUE_COMPACT", "0").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


class W4A8MaterializedPhase1Kernel:
    """Compute one FC1 compute chunk of each published source tile per task."""

    source_tile_m = 128
    tile_n = 128
    tile_k = 64
    num_warps = 4
    threads_per_cta = num_warps * 32
    stages = 2

    def __init__(
        self,
        *,
        fast_math: bool = False,
        cta_budget: int = 2,
        source_tile_m: int = 128,
        deterministic_output: bool = False,
        num_topk: int = 1,
        activation: str = "silu",
        swiglu_limit: float | None = None,
        trellis_bits: int | None = None,
        trellis_intermediate_hadamard: bool = False,
        trellis_direct_lut: bool = False,
        n64_repacked: bool = False,
        n64_tail: bool = False,
        n256_tma_b: bool | None = None,
        l2_multitile: bool | None = None,
        p1_group_n: int | None = None,
        ldmatrix_fused_mma: bool | None = None,
        mma_side_effects: bool | None = None,
        ldsm_warp_fence: bool | None = None,
        tma_intermediate: bool | None = None,
        k128_bid: bool | None = None,
        k128_bid_min_m: int | None = None,
        hoist_a_gather: bool | None = None,
        p1_tma_sfb: bool | None = None,
        ldsm_pingpong: bool | None = None,
        fine_m_ladder: bool | None = None,
        pair2_mtile: bool | None = None,
        icache_opt: bool | None = None,
        mma_split2x: bool | None = None,
        csf_inline_branchless: bool | None = None,
        fused_ldsm_mma4x: bool | None = None,
        icache_v2: bool | None = None,
        p1_drop_m112: bool | None = None,
        tma_csf_codes: bool | None = None,
        preload_2: bool | None = None,
        l2_fix: bool | None = None,
        p1_tma_first: bool | None = None,
        p1_single_fence: bool | None = None,
        p1_break_mov_storm: int | None = None,
        p1_epilogue_compact: bool | None = None,
        p1_m256: bool | None = None,
        use_pdl: bool = False,
    ):
        if type(cta_budget) is not int or cta_budget not in (2, 3):
            raise ValueError("materialized FC1 CTA budget must be two or three")
        self.cta_budget = cta_budget
        self.fast_math = bool(fast_math)
        self.csf_inline = False
        self.has_swiglu_limit = swiglu_limit is not None
        self.swiglu_limit = 0.0 if swiglu_limit is None else float(swiglu_limit)
        self.n64_repacked = bool(n64_repacked)
        self.n64_tail = bool(n64_tail)
        self.use_pdl = bool(use_pdl)
        if source_tile_m not in (16, 64, 128):
            raise ValueError(
                "materialized phase 1 source_tile_m must be 16, 64, or 128, "
                f"got {source_tile_m}"
            )
        self.mma_side_effects = (
            w4a8_mma_side_effects_enabled()
            if mma_side_effects is None
            else bool(mma_side_effects)
        )
        self.fast_m128_src = bool(source_tile_m == 128 and trellis_bits is None)
        self.n256_tma_b = (
            w4a8_n256_tma_enabled() if n256_tma_b is None else bool(n256_tma_b)
        )
        self.use_tma_b = (
            source_tile_m == 128
            and trellis_bits is None
            and (self.n64_repacked or self.n256_tma_b)
        )
        eff_ldmatrix_fused_mma = (
            w4a8_ldmatrix_fused_mma_enabled()
            if ldmatrix_fused_mma is None
            else bool(ldmatrix_fused_mma)
        )
        self.ldmatrix_fused_mma = bool(
            eff_ldmatrix_fused_mma and self.fast_m128_src
        )
        eff_ldsm_warp_fence = (
            w4a8_ldsm_warp_fence_enabled()
            if ldsm_warp_fence is None
            else bool(ldsm_warp_fence)
        )
        self.ldsm_warp_fence = bool(
            eff_ldsm_warp_fence and self.ldmatrix_fused_mma
        )
        eff_tma_intermediate = (
            w4a8_tma_intermediate_enabled()
            if tma_intermediate is None
            else bool(tma_intermediate)
        )
        self.tma_intermediate = bool(
            eff_tma_intermediate
            and source_tile_m == 128
            and not deterministic_output
            and trellis_bits is None
            and self.use_tma_b
        )
        eff_k128_bid = (
            w4a8_k128_bid_enabled() if k128_bid is None else bool(k128_bid)
        )
        self.k128_bid = bool(
            eff_k128_bid
            and source_tile_m == 128
            and trellis_bits is None
            and self.fast_m128_src
        )
        self.k128_bid_min_m = (
            w4a8_k128_bid_min_m()
            if k128_bid_min_m is None
            else int(k128_bid_min_m)
        )
        eff_hoist_a = (
            w4a8_hoist_a_gather_enabled()
            if hoist_a_gather is None
            else bool(hoist_a_gather)
        )
        self.hoist_a_gather = bool(
            eff_hoist_a and self.fast_m128_src and trellis_bits is None
        )
        eff_tma_sfb = (
            w4a8_p1_tma_sfb_enabled()
            if p1_tma_sfb is None
            else bool(p1_tma_sfb)
        )
        self._p1_tma_sfb_req = bool(
            eff_tma_sfb
            and self.fast_m128_src
            and self.use_tma_b
            and trellis_bits is None
        )
        eff_pingpong = (
            w4a8_ldsm_pingpong_enabled()
            if ldsm_pingpong is None
            else bool(ldsm_pingpong)
        )
        self.ldsm_pingpong = bool(eff_pingpong and self.ldmatrix_fused_mma)
        eff_fine_m = (
            w4a8_fine_m_ladder_enabled()
            if fine_m_ladder is None
            else bool(fine_m_ladder)
        )
        self.fine_m_ladder = bool(eff_fine_m and self.fast_m128_src)
        eff_pair2 = (
            w4a8_pair2_mtile_enabled()
            if pair2_mtile is None
            else bool(pair2_mtile)
        )
        self.pair2_mtile = bool(eff_pair2 and self.fast_m128_src and self.use_tma_b)
        eff_icache_opt = (
            w4a8_icache_opt_enabled()
            if icache_opt is None
            else bool(icache_opt)
        )
        self.icache_opt = bool(eff_icache_opt and self.fast_m128_src)
        eff_mma_split2x = (
            w4a8_mma_split2x_enabled()
            if mma_split2x is None
            else bool(mma_split2x)
        )
        self.mma_split2x = bool(eff_mma_split2x and self.ldmatrix_fused_mma)
        eff_csf_branchless = (
            csf_inline_branchless_enabled()
            if csf_inline_branchless is None
            else bool(csf_inline_branchless)
        )
        self.csf_inline_branchless = bool(
            eff_csf_branchless and source_tile_m == 128
        )
        # Wave 32.1 Gate 2: FUSED_LDSM_MMA4X won on P2 (-1.16%) but regressed on P1 (+4.15%); keep P1 OFF unless explicit.
        eff_fused_ldsm = False if fused_ldsm_mma4x is None else bool(fused_ldsm_mma4x)
        self.fused_ldsm_mma4x = bool(
            eff_fused_ldsm and source_tile_m == 128 and self.ldmatrix_fused_mma
        )
        eff_icache_v2 = (
            w4a8_icache_v2_enabled()
            if icache_v2 is None
            else bool(icache_v2)
        )
        self.icache_v2 = bool(eff_icache_v2 and self.fast_m128_src)
        eff_p1_drop_m112 = (
            w4a8_p1_drop_m112_enabled()
            if p1_drop_m112 is None
            else bool(p1_drop_m112)
        )
        self.p1_drop_m112 = bool(eff_p1_drop_m112 and self.fast_m128_src)
        eff_tma_csf_codes = (
            w4a8_tma_csf_codes_enabled()
            if tma_csf_codes is None
            else bool(tma_csf_codes)
        )
        self._tma_csf_codes_req = bool(
            eff_tma_csf_codes
            and self.fast_m128_src
            and self.use_tma_b
            and trellis_bits is None
        )
        eff_preload_2 = (
            w4a8_preload_2_enabled()
            if preload_2 is None
            else bool(preload_2)
        )
        self.preload_2 = bool(eff_preload_2 and self.fast_m128_src)
        # Wave 32.1 Gate 2: L2_FIX won on P2 (-0.58%) but regressed on P1 (+0.75%); keep P1 OFF unless explicit.
        eff_l2_fix = False if l2_fix is None else bool(l2_fix)
        self.l2_fix = bool(eff_l2_fix and self.fast_m128_src and self.use_tma_b)
        eff_p1_tma_first = (
            w4a8_p1_tma_first_enabled()
            if p1_tma_first is None
            else bool(p1_tma_first)
        )
        self.p1_tma_first = bool(
            eff_p1_tma_first
            and self.fast_m128_src
            and self.use_tma_b
            and trellis_bits is None
        )
        eff_p1_single_fence = (
            w4a8_p1_single_fence_enabled()
            if p1_single_fence is None
            else bool(p1_single_fence)
        )
        self.p1_single_fence = bool(
            eff_p1_single_fence
            and self.fast_m128_src
            and self.use_tma_b
            and trellis_bits is None
        )
        eff_p1_break_mov_storm = (
            w4a8_p1_break_mov_storm()
            if p1_break_mov_storm is None
            else int(p1_break_mov_storm)
        )
        self.p1_break_mov_storm = (
            eff_p1_break_mov_storm
            if (
                eff_p1_break_mov_storm in (1, 2)
                and self.fast_m128_src
                and self.ldmatrix_fused_mma
                and self.ldsm_pingpong
            )
            else 0
        )
        eff_p1_epilogue_compact = (
            w4a8_p1_epilogue_compact_enabled()
            if p1_epilogue_compact is None
            else bool(p1_epilogue_compact)
        )
        self.p1_epilogue_compact = bool(
            eff_p1_epilogue_compact
            and self.fast_m128_src
            and trellis_bits is None
        )
        eff_p1_m256 = (
            w4a8_p1_m256_enabled() if p1_m256 is None else bool(p1_m256)
        )
        self.p1_m256 = bool(
            eff_p1_m256
            and self.fast_m128_src
            and not self.n64_repacked
            and not deterministic_output
            and trellis_bits is None
            and self.use_tma_b
            and self.tma_intermediate
        )
        if source_tile_m == 16:
            self.tile_m = 16
            self.tile_n = 128
            self.num_compute_warps = 4
            self.num_warps = 4
            self.stages = 2
            self.launch_cta_budget = cta_budget
        elif self.fast_m128_src:
            self.tile_m = 128
            self.tile_n = 64
            self.num_compute_warps = 4
            self.num_warps = 4
            self.stages = 3
            self.launch_cta_budget = cta_budget
        else:
            self.tile_m = 64
            self.tile_n = 128
            self.num_compute_warps = 4
            self.num_warps = 4
            self.stages = 2
            self.launch_cta_budget = cta_budget
        self.compute_threads = self.num_compute_warps * 32
        self.threads_per_cta = self.num_warps * 32
        # Compact 64-byte swizzled A row stride (matching tile_k=64) keeps
        # 3 pipeline stages in ~41 KiB SMEM so 2 CTAs/SM stay resident.
        self.a_row_stride = 64 if self.fast_m128_src else 128
        self.a_payload_bytes = self.tile_m * self.a_row_stride
        self.a_scale_bytes = self.tile_m * 4
        self.b_payload_bytes = self.tile_n * self.tile_k // 2
        # Compact 1-bit inline CSF uses a 256 B aligned slot, which fits inside both
        # 256 B (tile_n=64) and 512 B (tile_n=128) SFB stage buffers.
        self.sfb_bytes = (self.tile_n // 8) * 8 * 4
        self.a_offset = 0
        self.sfa_offset = self.a_offset + self.a_payload_bytes
        self.gate_b_offset = self.sfa_offset + self.a_scale_bytes
        self.up_b_offset = self.gate_b_offset + self.b_payload_bytes
        self.gate_sfb_offset = self.up_b_offset + self.b_payload_bytes
        self.up_sfb_offset = self.gate_sfb_offset + self.sfb_bytes
        self.stage_bytes = self.up_sfb_offset + self.sfb_bytes
        self.pipeline_bytes = self.stages * self.stage_bytes
        # Pad N64 BF16 epilogue stride by +8 BF16 elements (128 B -> 144 B,
        # matching P2's +16 B row pad) to eliminate bank conflicts on
        # st_shared_u32 while staying strictly below pipeline_bytes (40,704 B
        # for M128) so total SMEM stays <= 49,152 B (2 CTAs/SM).
        self.epi_row_stride = (
            self.tile_n + 8
            if (self.fast_m128_src and self.tile_n == 64)
            else self.tile_n
        )
        self.epilogue_bytes = self.tile_m * self.epi_row_stride * 2
        self.shared_bytes = max(self.pipeline_bytes, self.epilogue_bytes)
        self.use_tok_smem = bool(
            self.fast_m128_src and not (self.hoist_a_gather and self.icache_opt)
        )
        self.l2_multitile = (
            w4a8_l2_multitile_enabled()
            if l2_multitile is None
            else bool(l2_multitile)
        )
        eff_group_n = w4a8_p1_group_n() if p1_group_n is None else int(p1_group_n)
        if eff_group_n not in _W4A8_P1_VALID_GROUP_N:
            raise ValueError(
                f"W4A8 Phase 1 p1_group_n must be in {_W4A8_P1_VALID_GROUP_N}, "
                f"got {eff_group_n}"
            )
        self.p1_group_n = eff_group_n
        self.tok_smem_offset = ((self.shared_bytes + 15) // 16) * 16
        total_shared_bytes = (
            self.tok_smem_offset + self.tile_m * 4
            if self.use_tok_smem
            else self.shared_bytes
        )
        self.mbar_offset = ((total_shared_bytes + 7) // 8) * 8
        if self.use_tma_b:
            total_shared_bytes = self.mbar_offset + self.stages * 8
        self.slot_smem_offset = ((total_shared_bytes + 15) // 16) * 16
        if self.fast_m128_src:
            total_shared_bytes = self.slot_smem_offset + 16
        self.shared_words = (total_shared_bytes + 3) // 4
        self.source_tile_m = int(source_tile_m)
        self.source_halves = self.source_tile_m // self.tile_m
        self.deterministic_output = bool(deterministic_output)
        if int(num_topk) <= 0:
            raise ValueError(f"num_topk must be positive, got {num_topk}")
        self.num_topk = int(num_topk)
        if activation not in {"silu", SITU}:
            raise ValueError(
                f"materialized W4A8 phase 1 requires silu or situ, got {activation!r}"
            )
        self.is_situ = activation == SITU
        if trellis_bits is not None and trellis_bits not in (2, 3, 4):
            raise ValueError(f"trellis_bits must be 2, 3, or 4, got {trellis_bits!r}")
        self.w4a8_trellis = trellis_bits is not None
        self.trellis_bits = 0 if trellis_bits is None else int(trellis_bits)
        if trellis_intermediate_hadamard and not self.w4a8_trellis:
            raise ValueError("trellis_intermediate_hadamard requires trellis_bits")
        self.trellis_intermediate_hadamard = bool(trellis_intermediate_hadamard)
        # Direct-LUT decode gathers each byte from the rate-indexed 192 KiB
        # global table instead of reading a 4 KiB shared value table; the
        # shared region is then not allocated.
        self.trellis_direct_lut = bool(trellis_direct_lut) and self.w4a8_trellis
        if self.w4a8_trellis:
            self.trellis_lut_offset = self.shared_bytes
            if not self.trellis_direct_lut:
                self.shared_words = (self.shared_bytes + 4096 + 3) // 4
        self._p1_m256_kernel = (
            W4A8SuperTilePhase1M256Kernel(
                fast_math=self.fast_math,
                activation=activation,
                swiglu_limit=swiglu_limit,
                deterministic_output=self.deterministic_output,
                num_topk=self.num_topk,
                p1_group_n=self.p1_group_n,
                l2_multitile=self.l2_multitile,
                use_pdl=self.use_pdl,
                csf_inline_branchless=self.csf_inline_branchless,
                tma_csf_codes=self._tma_csf_codes_req,
                p1_break_mov_storm=(
                    self.p1_break_mov_storm if self.p1_break_mov_storm in (1, 2) else 1
                ),
            )
            if self.p1_m256
            else None
        )

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return (
            self.source_tile_m,
            self.tile_m,
            self.tile_n,
            self.stages,
            self.cta_budget,
            self.fast_math,
            self.csf_inline,
            self.has_swiglu_limit,
            self.swiglu_limit,
            self.deterministic_output,
            self.num_topk,
            self.is_situ,
            self.trellis_bits,
            self.trellis_intermediate_hadamard,
            self.trellis_direct_lut,
            self.n64_repacked,
            self.n64_tail,
            self.use_tma_b,
            self.l2_multitile,
            self.p1_group_n,
            self.ldmatrix_fused_mma,
            self.mma_side_effects,
            self.ldsm_warp_fence,
            self.tma_intermediate,
            self.k128_bid,
            self.k128_bid_min_m,
            self.hoist_a_gather,
            self._use_tma_sfb,
            self.ldsm_pingpong,
            self.fine_m_ladder,
            self.pair2_mtile,
            self.icache_opt,
            self.mma_split2x,
            self.csf_inline_branchless if self.csf_inline else False,
            self.fused_ldsm_mma4x,
            self.icache_v2,
            self.p1_drop_m112,
            self._use_tma_csf_codes,
            self.preload_2,
            self.l2_fix,
            self.p1_tma_first,
            self.p1_single_fence,
            self.p1_break_mov_storm,
            self.p1_epilogue_compact,
            self.p1_m256,
            self.epi_row_stride,
            self.use_pdl,
        )

    @property
    def _use_tma_sfb(self) -> bool:
        return bool(
            self._p1_tma_sfb_req
            and self.tile_n == 64
            and (not self.csf_inline)
        )

    @property
    def _use_tma_csf_codes(self) -> bool:
        return bool(
            self._tma_csf_codes_req
            and self.tile_n == 64
            and self.csf_inline
            and self.use_tma_b
            and self.csf_reader.can_tma_compact_1bit_codes
        )

    @property
    def _csf_gate_bounds_offset(self) -> int:
        return ((self.shared_words * 4 + 15) // 16) * 16

    @property
    def _csf_up_bounds_offset(self) -> int:
        return self._csf_gate_bounds_offset + self.csf_reader.compact_1bit_bounds_bytes

    @property
    def _region_words(self) -> int:
        if self.csf_inline:
            return (
                self._csf_up_bounds_offset
                + self.csf_reader.compact_1bit_bounds_bytes
                + 3
            ) // 4
        return self.shared_words

    @cute.jit
    def __call__(
        self,
        packed_a_storage: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        intermediate_u32: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        alpha: cute.Tensor,
        input_global_scale: cute.Tensor,
        trellis_lut: cute.Tensor,
        trellis_rotations: cute.Tensor,
        input_k128_tiles: cutlass.Int32,
        intermediate_tiles: cutlass.Int32,
        packed_w13_tiles: cutlass.Int32,
        max_active_clusters: cutlass.Int32,
        stream: cuda.CUstream,
        task_head: cute.Tensor | None = None,
        p2_task_head: cute.Tensor | None = None,
        a_row_stride_bytes: cutlass.Int32 | None = None,
        sfa_row_stride_bytes: cutlass.Int32 | None = None,
    ):
        if cutlass.const_expr(self.p1_m256):
            self._p1_m256_kernel.csf_inline = self.csf_inline
            if cutlass.const_expr(self.csf_inline):
                self._p1_m256_kernel.csf_reader = self.csf_reader
            self._p1_m256_kernel(
                packed_a_storage,
                scale_storage,
                w13_rp,
                w13_sfb_rp,
                intermediate_u32,
                token_map,
                token_weights,
                task_expert,
                task_valid_rows,
                expert_tile_base,
                alpha,
                input_global_scale,
                trellis_lut,
                trellis_rotations,
                input_k128_tiles,
                intermediate_tiles,
                packed_w13_tiles,
                max_active_clusters,
                stream,
                task_head=task_head,
                p2_task_head=p2_task_head,
                a_row_stride_bytes=a_row_stride_bytes,
                sfa_row_stride_bytes=sfa_row_stride_bytes,
            )
            return
        if cutlass.const_expr(self.cta_budget == 3):
            assert (
                self.tile_m == 16
                and self.n64_repacked
                and self.csf_inline
                and not self.w4a8_trellis
                and not self.is_situ
            )
        a_row_stride_words = input_k128_tiles * Int32(32)
        if cutlass.const_expr(a_row_stride_bytes is not None):
            if a_row_stride_bytes > Int32(0):
                a_row_stride_words = a_row_stride_bytes >> Int32(2)
        resolved_sfa_stride = input_k128_tiles * Int32(4)
        if cutlass.const_expr(sfa_row_stride_bytes is not None):
            if sfa_row_stride_bytes > Int32(0):
                resolved_sfa_stride = sfa_row_stride_bytes
        self.kernel(
            cute.recast_tensor(packed_a_storage, cutlass.Uint32),
            scale_storage,
            w13_rp,
            w13_sfb_rp,
            intermediate_u32,
            token_map,
            token_weights,
            task_expert,
            task_valid_rows,
            expert_tile_base,
            alpha,
            input_global_scale,
            trellis_lut,
            trellis_rotations,
            input_k128_tiles,
            intermediate_tiles,
            packed_w13_tiles,
            a_row_stride_words,
            resolved_sfa_stride,
            task_head,
            p2_task_head,
        ).launch(
            grid=(1, 1, max_active_clusters * Int32(self.launch_cta_budget)),
            block=[self.threads_per_cta, 1, 1],
            min_blocks_per_mp=self.launch_cta_budget,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _stage_b_half_k64(
        self,
        weights: cute.Tensor,
        dst_base: Int32,
        tile_word_base: Int64,
        packed_half: Int32,
        k_half: Int32,
        tid: Int32,
        mbar_u32=None,
        l2_policy=None,
        assume_tid0: cutlass.Constexpr[bool] = False,
    ):
        # Prepared weights are [K32, N32-chunk, lane, n8-in-chunk].  Select
        # two K32 blocks and one tile_n part from the enclosing N256xK128 tile.
        if cutlass.const_expr(self.use_tma_b):
            # Each kb in {0, 1} spans (tile_n // 32) adjacent N32 chunks *
            # 32 lanes * 16 B == tile_n * 16 B contiguously in both gmem and
            # smem (1024 B for tile_n=64, 2048 B for tile_n=128), with a
            # 1024-word (4096 B) stride between kb=0 and kb=1.
            assert self.tile_n in (64, 128)
            chunk_bytes = self.tile_n * 16
            half_words = self.tile_n * 4
            if cutlass.const_expr(assume_tid0):
                src_word_k0 = (
                    tile_word_base
                    + Int64(k_half * Int32(2048))
                    + Int64(packed_half * Int32(half_words))
                )
                cp_async_bulk_g2s_mbar_l2hint(
                    dst_base,
                    get_ptr_as_int64(weights, src_word_k0),
                    Int32(chunk_bytes),
                    mbar_u32,
                    l2_policy,
                )
                cp_async_bulk_g2s_mbar_l2hint(
                    dst_base + Int32(chunk_bytes),
                    get_ptr_as_int64(weights, src_word_k0 + Int64(1024)),
                    Int32(chunk_bytes),
                    mbar_u32,
                    l2_policy,
                )
            elif tid == Int32(0):
                src_word_k0 = (
                    tile_word_base
                    + Int64(k_half * Int32(2048))
                    + Int64(packed_half * Int32(half_words))
                )
                cp_async_bulk_g2s_mbar_l2hint(
                    dst_base,
                    get_ptr_as_int64(weights, src_word_k0),
                    Int32(chunk_bytes),
                    mbar_u32,
                    l2_policy,
                )
                cp_async_bulk_g2s_mbar_l2hint(
                    dst_base + Int32(chunk_bytes),
                    get_ptr_as_int64(weights, src_word_k0 + Int64(1024)),
                    Int32(chunk_bytes),
                    mbar_u32,
                    l2_policy,
                )
        else:
            stage_chunk_count = self.tile_n // 32
            for i in cutlass.range_constexpr(
                (2 * stage_chunk_count * 32 + self.threads_per_cta - 1)
                // self.threads_per_cta
            ):
                idx = tid + Int32(i * self.threads_per_cta)
                if idx < Int32(2 * stage_chunk_count * 32):
                    lane = idx & Int32(31)
                    kc = idx >> Int32(5)
                    chunk = kc % Int32(stage_chunk_count)
                    kb = kc // Int32(stage_chunk_count) + k_half * Int32(2)
                    src_word = (
                        tile_word_base
                        + Int64(kb * Int32(8 * 32 * 4))
                        + Int64(
                            (packed_half * Int32(stage_chunk_count) + chunk)
                            * Int32(32 * 4)
                        )
                        + Int64(lane * Int32(4))
                    )
                    cp_async4_shared_global(
                        dst_base + (idx << Int32(4)),
                        get_ptr_as_int64(weights, src_word),
                    )

    @cute.jit
    def _stage_sfb_half(
        self,
        scales: cute.Tensor,
        dst_base: Int32,
        tile_word_base: Int64,
        packed_half: Int32,
        tid: Int32,
    ):
        # Retain the packed K128 scale words needed by this tile.  The two K64
        # epochs use different compile-time QMMA byte ids from that data.
        scale_words = (self.tile_n // 8) * 8
        for i in cutlass.range_constexpr(
            (scale_words // 4 + self.threads_per_cta - 1) // self.threads_per_cta
        ):
            idx = tid + Int32(i * self.threads_per_cta)
            if idx < Int32(scale_words // 4):
                src_word = tile_word_base + Int64(
                    packed_half * Int32(scale_words) + idx * 4
                )
                cp_async4_shared_global(
                    dst_base + (idx << Int32(4)),
                    get_ptr_as_int64(scales, src_word),
                )

    @cute.jit
    def _stage_n64_b_k64(
        self,
        weights: cute.Tensor,
        dst_base: Int32,
        expert_idx: Int32,
        projection: Int32,
        output_tile: Int32,
        k64_slice: Int32,
        intermediate_tiles: Int32,
        total_k32: cutlass.Constexpr,
        tid: Int32,
        mbar_u32=None,
        l2_policy=None,
        assume_tid0: cutlass.Constexpr[bool] = False,
    ):
        logical_n = intermediate_tiles * Int32(128)
        if cutlass.const_expr(self.n64_tail):
            logical_n -= Int32(64)
        expert_words = logical_n * Int32(total_k32 * 8)
        projection_words = logical_n * Int32(total_k32 * 4)
        if cutlass.const_expr(self.tile_n == 64):
            physical_tile = output_tile >> Int32(1)
            packed_half = output_tile & Int32(1)
            n_rows = Int32(128)
            if cutlass.const_expr(self.n64_tail):
                if physical_tile == intermediate_tiles - Int32(1):
                    n_rows = Int32(64)
            tile_base = physical_tile * Int32(128 * total_k32 * 4)
            if cutlass.const_expr(self.use_tma_b):
                # Each kb in {0, 1} spans 2 N32 chunks * 32 lanes * 16 B == 1024 B
                # contiguously in both global and shared memory (16B-aligned).
                # Using 1D TMA bulk copy restores .L2::evict_first on SM120 without
                # triggering the per-thread LDGSTS odd-UR descriptor ptxas bug.
                if cutlass.const_expr(assume_tid0):
                    k32_stride = (n_rows // Int32(32)) * Int32(128)
                    n64_source_word_k0 = (
                        Int64(expert_idx) * Int64(expert_words)
                        + Int64(projection) * Int64(projection_words)
                        + Int64(tile_base)
                        + Int64(k64_slice * Int32(2) * k32_stride)
                        + Int64(packed_half * Int32(256))
                    )
                    cp_async_bulk_g2s_mbar_l2hint(
                        dst_base,
                        get_ptr_as_int64(weights, n64_source_word_k0),
                        Int32(1024),
                        mbar_u32,
                        l2_policy,
                    )
                    cp_async_bulk_g2s_mbar_l2hint(
                        dst_base + Int32(1024),
                        get_ptr_as_int64(
                            weights, n64_source_word_k0 + Int64(k32_stride)
                        ),
                        Int32(1024),
                        mbar_u32,
                        l2_policy,
                    )
                elif tid == Int32(0):
                    k32_stride = (n_rows // Int32(32)) * Int32(128)
                    n64_source_word_k0 = (
                        Int64(expert_idx) * Int64(expert_words)
                        + Int64(projection) * Int64(projection_words)
                        + Int64(tile_base)
                        + Int64(k64_slice * Int32(2) * k32_stride)
                        + Int64(packed_half * Int32(256))
                    )
                    cp_async_bulk_g2s_mbar_l2hint(
                        dst_base,
                        get_ptr_as_int64(weights, n64_source_word_k0),
                        Int32(1024),
                        mbar_u32,
                        l2_policy,
                    )
                    cp_async_bulk_g2s_mbar_l2hint(
                        dst_base + Int32(1024),
                        get_ptr_as_int64(
                            weights, n64_source_word_k0 + Int64(k32_stride)
                        ),
                        Int32(1024),
                        mbar_u32,
                        l2_policy,
                    )
            else:
                # 2 K32 blocks * 2 N32 chunks * 32 lanes == 128 transfers == threads_per_cta.
                lane = tid & Int32(31)
                tmp = tid >> Int32(5)
                n32 = tmp & Int32(1)
                kb = tmp >> Int32(1)
                dst_addr = dst_base + (tid << Int32(4))
                n64_source_k32 = k64_slice * Int32(2) + kb
                n64_source_word = (
                    Int64(expert_idx) * Int64(expert_words)
                    + Int64(projection) * Int64(projection_words)
                    + Int64(tile_base)
                    + Int64(n64_source_k32 * (n_rows // Int32(32)) * Int32(128))
                    + Int64((packed_half * Int32(2) + n32) * Int32(128))
                    + Int64(lane * Int32(4))
                )
                cp_async4_shared_global(
                    dst_addr,
                    get_ptr_as_int64(weights, n64_source_word),
                )
        else:
            n_rows = Int32(128)
            if cutlass.const_expr(self.n64_tail):
                if output_tile == intermediate_tiles - Int32(1):
                    n_rows = Int32(64)
            tile_base = output_tile * Int32(128 * total_k32 * 4)
            if cutlass.const_expr(self.use_tma_b and not self.n64_tail):
                # When N % 128 == 0 (not n64_tail), every N128 tile has 4 N32
                # chunks so kb=0 and kb=1 span 2 * 4 * 32 * 16 B == 4096 B
                # contiguously in both global and shared memory.
                if cutlass.const_expr(assume_tid0):
                    source_word_k0 = (
                        Int64(expert_idx) * Int64(expert_words)
                        + Int64(projection) * Int64(projection_words)
                        + Int64(tile_base)
                        + Int64(k64_slice * Int32(1024))
                    )
                    cp_async_bulk_g2s_mbar_l2hint(
                        dst_base,
                        get_ptr_as_int64(weights, source_word_k0),
                        Int32(4096),
                        mbar_u32,
                        l2_policy,
                    )
                elif tid == Int32(0):
                    source_word_k0 = (
                        Int64(expert_idx) * Int64(expert_words)
                        + Int64(projection) * Int64(projection_words)
                        + Int64(tile_base)
                        + Int64(k64_slice * Int32(1024))
                    )
                    cp_async_bulk_g2s_mbar_l2hint(
                        dst_base,
                        get_ptr_as_int64(weights, source_word_k0),
                        Int32(4096),
                        mbar_u32,
                        l2_policy,
                    )
            else:
                transfers = 2 * 4 * 32
                for i in cutlass.range_constexpr(
                    (transfers + self.threads_per_cta - 1) // self.threads_per_cta
                ):
                    idx = tid + Int32(i * self.threads_per_cta)
                    if idx < Int32(transfers):
                        lane = idx & Int32(31)
                        tmp = idx >> Int32(5)
                        n32 = tmp & Int32(3)
                        kb = tmp >> Int32(2)
                        dst_transfer = (kb * Int32(4) + n32) * Int32(32) + lane
                        dst_addr = dst_base + (dst_transfer << Int32(4))
                        if n32 < n_rows // Int32(32):
                            source_k32 = k64_slice * Int32(2) + kb
                            source_word = (
                                Int64(expert_idx) * Int64(expert_words)
                                + Int64(projection) * Int64(projection_words)
                                + Int64(tile_base)
                                + Int64(
                                    source_k32 * (n_rows // Int32(32)) * Int32(128)
                                )
                                + Int64(n32 * Int32(128))
                                + Int64(lane * Int32(4))
                            )
                            cp_async4_shared_global(
                                dst_addr,
                                get_ptr_as_int64(weights, source_word),
                            )
                        else:
                            st_shared_u32(dst_addr, Uint32(0))
                            st_shared_u32(dst_addr + Int32(4), Uint32(0))
                            st_shared_u32(dst_addr + Int32(8), Uint32(0))
                            st_shared_u32(dst_addr + Int32(12), Uint32(0))

    @cute.jit
    def _stage_n64_sfb(
        self,
        scales: cute.Tensor,
        dst_base: Int32,
        expert_idx: Int32,
        projection: cutlass.Constexpr[int],
        output_tile: Int32,
        k128_slice: Int32,
        intermediate_tiles: Int32,
        total_k32: cutlass.Constexpr,
        tid: Int32,
        bounds_smem=None,
    ):
        physical_tile = (
            output_tile >> Int32(1)
            if cutlass.const_expr(self.tile_n == 64)
            else output_tile
        )
        packed_half = (
            output_tile & Int32(1)
            if cutlass.const_expr(self.tile_n == 64)
            else Int32(0)
        )
        if cutlass.const_expr(self.csf_inline):
            # Run gate (projection=1) on warp 0 and up (projection=0) on warp 1 in parallel.
            prod_lane = tid if cutlass.const_expr(projection == 1) else tid - Int32(32)
            is_prod = (
                tid < Int32(32)
                if cutlass.const_expr(projection == 1)
                else (tid >= Int32(32) and tid < Int32(64))
            )
            half_arg = packed_half if cutlass.const_expr(self.tile_n == 64) else None
            if is_prod:
                self.csf_reader.stage_compact_1bit(
                    scales.iterator,
                    expert_idx,
                    dst_base,
                    prod_lane,
                    (Int32(projection), physical_tile, k128_slice),
                    bounds_smem=bounds_smem,
                    half_idx=half_arg,
                )
        else:
            logical_n = intermediate_tiles * Int32(128)
            if cutlass.const_expr(self.n64_tail):
                logical_n -= Int32(64)
            n_rows = Int32(128)
            if cutlass.const_expr(self.n64_tail):
                if physical_tile == intermediate_tiles - Int32(1):
                    n_rows = Int32(64)
            expert_words = logical_n * Int32(total_k32) // Int32(2)
            projection_words = logical_n * Int32(total_k32) // Int32(4)
            tile_base = physical_tile * Int32(128 * total_k32 // 4)
            if cutlass.const_expr(self.tile_n == 64):
                if tid < Int32(16):
                    n64_sf_word = (
                        Int64(expert_idx) * Int64(expert_words)
                        + Int64(projection) * Int64(projection_words)
                        + Int64(tile_base)
                        + Int64(
                            k128_slice * n_rows
                            + packed_half * Int32(64)
                            + tid * Int32(4)
                        )
                    )
                    cp_async4_shared_global(
                        dst_base + (tid << Int32(4)),
                        get_ptr_as_int64(scales, n64_sf_word),
                    )
            else:
                transfers = 512 // 16
                valid_transfers = n_rows // Int32(4)
                for i in cutlass.range_constexpr(
                    (transfers + self.threads_per_cta - 1) // self.threads_per_cta
                ):
                    transfer = tid + Int32(i * self.threads_per_cta)
                    if transfer < Int32(transfers):
                        dst_addr = dst_base + (transfer << Int32(4))
                        if transfer < valid_transfers:
                            source_word = (
                                Int64(expert_idx) * Int64(expert_words)
                                + Int64(projection) * Int64(projection_words)
                                + Int64(tile_base)
                                + Int64(k128_slice * n_rows)
                                + Int64(transfer * Int32(4))
                            )
                            cp_async4_shared_global(
                                dst_addr,
                                get_ptr_as_int64(scales, source_word),
                            )
                        else:
                            st_shared_u32(dst_addr, Uint32(0))
                            st_shared_u32(dst_addr + Int32(4), Uint32(0))
                            st_shared_u32(dst_addr + Int32(8), Uint32(0))
                            st_shared_u32(dst_addr + Int32(12), Uint32(0))

    @cute.jit
    def _stage_slice_a(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        token_map: cute.Tensor,
        smem_base: Int32,
        a_base: Int32,
        sfa_base: Int32,
        tid: Int32,
        physical_row_base: Int64,
        valid_rows: Int32,
        k64_slice: Int32,
        k128_slice: Int32,
        k_half: Int32,
        words_per_token: Int32,
        sfa_row_stride_bytes: Int32,
        stage_rows: cutlass.Constexpr[int],
        k_half_const: cutlass.Constexpr = None,
        hoisted_a_ptrs=None,
        hoisted_a_dst0: Int32 = Int32(0),
        hoisted_sfa_ptr: Int64 = Int64(0),
    ):
        # Gather the shared input representation through the published route
        # map.  Invalid tail rows may read token zero safely; no output is
        # published for them.
        if cutlass.const_expr(hoisted_a_ptrs is not None):
            k64_byte_off = Int64(k64_slice) << Int64(6)
            for i in cutlass.range_constexpr(
                (stage_rows * 4 + self.compute_threads - 1) // self.compute_threads
            ):
                idx = tid + Int32(i * self.compute_threads)
                if idx < Int32(stage_rows * 4):
                    dst_a = a_base + hoisted_a_dst0 + Int32(i * 2048)
                    cp_async4_shared_global(dst_a, hoisted_a_ptrs[i] + k64_byte_off)
            if cutlass.const_expr(not (self.fast_m128_src and k_half_const == 1)):
                stage_sfa = cutlass.Boolean(True)
                if cutlass.const_expr(self.fast_m128_src and k_half_const is None):
                    stage_sfa = k_half == Int32(0)
                if stage_sfa and tid < Int32(stage_rows):
                    cp_async_u32_shared_global(
                        sfa_base + (tid << Int32(2)),
                        hoisted_sfa_ptr + (Int64(k128_slice) << Int64(2)),
                    )
        else:
            tok_smem_base = smem_base + Int32(self.tok_smem_offset)
            for i in cutlass.range_constexpr(
                (stage_rows * 4 + self.compute_threads - 1) // self.compute_threads
            ):
                idx = tid + Int32(i * self.compute_threads)
                if idx < Int32(stage_rows * 4):
                    row = idx >> Int32(2)
                    vec = idx & Int32(3)
                    if cutlass.const_expr(self.use_tok_smem):
                        tok = ld_shared_u32(tok_smem_base + (row << Int32(2))).to(Int32)
                    else:
                        tok = Int32(0)
                        if row < valid_rows:
                            tok = token_map[physical_row_base + row].to(Int32)
                            if cutlass.const_expr(self.deterministic_output):
                                tok = tok // Int32(self.num_topk)
                    physical_vec = (
                        vec ^ ((row >> Int32(1)) & Int32(3))
                        if cutlass.const_expr(self.a_row_stride == 64)
                        else (vec ^ (row & Int32(7)))
                    )
                    src_word = Int64(tok) * Int64(words_per_token) + Int64(
                        k64_slice * 16 + vec * 4
                    )
                    dst_a = (
                        a_base
                        + row * Int32(self.a_row_stride)
                        + (physical_vec << Int32(4))
                    )
                    src_a = get_ptr_as_int64(packed_a_u32, src_word)
                    if cutlass.const_expr(self.tile_m == 16 and not self.w4a8_trellis):
                        cp_async4_shared_global_zfill(
                            dst_a,
                            src_a,
                            Int32(row < valid_rows),
                        )
                    else:
                        cp_async4_shared_global(dst_a, src_a)

            if cutlass.const_expr(not (self.fast_m128_src and k_half_const == 1)):
                stage_sfa = cutlass.Boolean(True)
                if cutlass.const_expr(self.fast_m128_src and k_half_const is None):
                    stage_sfa = k_half == Int32(0)
                if stage_sfa and tid < Int32(stage_rows):
                    if cutlass.const_expr(self.use_tok_smem):
                        tok = ld_shared_u32(tok_smem_base + (tid << Int32(2))).to(Int32)
                    else:
                        tok = Int32(0)
                        if tid < valid_rows:
                            tok = token_map[physical_row_base + tid].to(Int32)
                            if cutlass.const_expr(self.deterministic_output):
                                tok = tok // Int32(self.num_topk)
                    sf_src = Int64(tok) * Int64(sfa_row_stride_bytes) + Int64(
                        k128_slice
                    ) * Int64(4)
                    if cutlass.const_expr(self.tile_m == 16 and not self.w4a8_trellis):
                        cp_async_u32_shared_global_zfill(
                            sfa_base + (tid << Int32(2)),
                            get_ptr_as_int64(scale_storage, sf_src),
                            Int32(tid < valid_rows),
                        )
                    else:
                        cp_async_u32_shared_global(
                            sfa_base + (tid << Int32(2)),
                            get_ptr_as_int64(scale_storage, sf_src),
                        )

    @cute.jit
    def _stage_slice(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        token_map: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        source_m_tile: Int32,
        m_half: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        valid_rows: Int32,
        k64_slice: Int32,
        input_k128_tiles: Int32,
        intermediate_tiles: Int32,
        packed_w13_tiles: Int32,
        a_row_stride_words: Int32,
        sfa_row_stride_bytes: Int32,
        gate_bounds_smem=None,
        stage_m: cutlass.Constexpr[int] = 0,
        stage_idx: Int32 | None = None,
        mbar_base=None,
        l2_policy=None,
        k_half_const: cutlass.Constexpr = None,
        hoisted_a_ptrs=None,
        hoisted_a_dst0: Int32 = Int32(0),
        hoisted_sfa_ptr: Int64 = Int64(0),
        hoisted_gate_b_ptr=None,
        hoisted_up_b_ptr=None,
        hoisted_b_k32_stride_bytes=None,
        hoisted_gate_sfb_ptr=None,
        hoisted_up_sfb_ptr=None,
        hoisted_sfb_k128_stride_bytes=None,
        hoisted_csf_codes_base=None,
        hoisted_gate_csf_codes_base=None,
        hoisted_up_csf_codes_base=None,
    ):
        stage_rows = self.tile_m if cutlass.const_expr(stage_m == 0) else stage_m
        if cutlass.const_expr(stage_idx is not None):
            stage = stage_idx
        elif cutlass.const_expr(self.stages == 2):
            stage = k64_slice & Int32(1)
        else:
            stage = k64_slice % Int32(self.stages)
        stage_base = smem_base + stage * Int32(self.stage_bytes)
        a_base = stage_base + Int32(self.a_offset)
        sfa_base = stage_base + Int32(self.sfa_offset)
        gate_b_base = stage_base + Int32(self.gate_b_offset)
        up_b_base = stage_base + Int32(self.up_b_offset)
        gate_sfb_base = stage_base + Int32(self.gate_sfb_offset)
        up_sfb_base = stage_base + Int32(self.up_sfb_offset)

        physical_row_base = Int64(source_m_tile) * Int64(self.source_tile_m) + Int64(
            m_half * self.tile_m
        )
        words_per_token = a_row_stride_words
        k128_slice = k64_slice >> Int32(1)
        k_half = (
            Int32(k_half_const)
            if cutlass.const_expr(k_half_const is not None)
            else (k64_slice & Int32(1))
        )

        if cutlass.const_expr(not self.p1_tma_first):
            self._stage_slice_a(
                packed_a_u32,
                scale_storage,
                token_map,
                smem_base,
                a_base,
                sfa_base,
                tid,
                physical_row_base,
                valid_rows,
                k64_slice,
                k128_slice,
                k_half,
                words_per_token,
                sfa_row_stride_bytes,
                stage_rows,
                k_half_const=k_half_const,
                hoisted_a_ptrs=hoisted_a_ptrs,
                hoisted_a_dst0=hoisted_a_dst0,
                hoisted_sfa_ptr=hoisted_sfa_ptr,
            )

        sfb_tma_extra_bytes = (
            2 * self.sfb_bytes
            if self._use_tma_sfb
            else (64 if self._use_tma_csf_codes else 0)
        )

        if cutlass.const_expr(self.w4a8_trellis):
            # Projection-major [proj][E][K16][N16] trellis windows (the
            # prepared trellis layout, shared with the micro kernel); stage
            # the four K16 rows of this K64 epoch for gate (projection 0)
            # and up (projection 1). B is fully scaled E4M3 after decode,
            # so the SFB regions stay unstaged.
            tr_n16_cnt = intermediate_tiles * Int32(8)
            tr_k16_stride = tr_n16_cnt * Int32(8 * self.trellis_bits)
            tr_eu = Int64(input_k128_tiles * Int32(8)) * Int64(tr_k16_stride)
            tr_w13_half = Int64(w13_rp.shape[0]) >> Int64(1)
            tr_common = (
                Int64(expert_idx) * tr_eu
                + Int64(k64_slice * Int32(4)) * Int64(tr_k16_stride)
                + Int64(output_tile * Int32(8)) * Int64(8 * self.trellis_bits)
            )
            _w4a8_stage_trellis_b_tile(
                w13_rp,
                gate_b_base,
                tr_common,
                tr_k16_stride,
                self.trellis_bits,
                tid,
                self.threads_per_cta,
                4,
            )
            _w4a8_stage_trellis_b_tile(
                w13_rp,
                up_b_base,
                tr_common + tr_w13_half,
                tr_k16_stride,
                self.trellis_bits,
                tid,
                self.threads_per_cta,
                4,
            )
        elif cutlass.const_expr(self.n64_repacked):
            total_k32 = input_k128_tiles * Int32(4)
            if cutlass.const_expr(
                self.use_tma_b and (self.tile_n == 64 or not self.n64_tail)
            ):
                mbar_u32 = smem_base + Int32(self.mbar_offset) + stage * Int32(8)
                if tid == Int32(0):
                    if cutlass.const_expr(
                        sfb_tma_extra_bytes > 0 and k_half_const == 0
                    ):
                        tx_bytes = Int32(
                            2 * self.b_payload_bytes + sfb_tma_extra_bytes
                        )
                    elif cutlass.const_expr(
                        sfb_tma_extra_bytes == 0 or k_half_const == 1
                    ):
                        tx_bytes = Int32(2 * self.b_payload_bytes)
                    else:
                        tx_bytes = (
                            Int32(2 * self.b_payload_bytes + sfb_tma_extra_bytes)
                            if k_half == Int32(0)
                            else Int32(2 * self.b_payload_bytes)
                        )
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar_base + stage, tx_bytes)
                    if cutlass.const_expr(
                        hoisted_gate_b_ptr is not None and self.tile_n == 64
                    ):
                        k64_b_off = (
                            Int64(k64_slice << Int32(1)) * hoisted_b_k32_stride_bytes
                        )
                        g_ptr = hoisted_gate_b_ptr + k64_b_off
                        u_ptr = hoisted_up_b_ptr + k64_b_off
                        cp_async_bulk_g2s_mbar_l2hint(
                            gate_b_base, g_ptr, Int32(1024), mbar_u32, l2_policy
                        )
                        cp_async_bulk_g2s_mbar_l2hint(
                            gate_b_base + Int32(1024),
                            g_ptr + hoisted_b_k32_stride_bytes,
                            Int32(1024),
                            mbar_u32,
                            l2_policy,
                        )
                        cp_async_bulk_g2s_mbar_l2hint(
                            up_b_base, u_ptr, Int32(1024), mbar_u32, l2_policy
                        )
                        cp_async_bulk_g2s_mbar_l2hint(
                            up_b_base + Int32(1024),
                            u_ptr + hoisted_b_k32_stride_bytes,
                            Int32(1024),
                            mbar_u32,
                            l2_policy,
                        )
                    else:
                        self._stage_n64_b_k64(
                            w13_rp,
                            gate_b_base,
                            expert_idx,
                            Int32(1),
                            output_tile,
                            k64_slice,
                            intermediate_tiles,
                            total_k32,
                            tid,
                            mbar_u32,
                            l2_policy,
                            assume_tid0=True,
                        )
                        self._stage_n64_b_k64(
                            w13_rp,
                            up_b_base,
                            expert_idx,
                            Int32(0),
                            output_tile,
                            k64_slice,
                            intermediate_tiles,
                            total_k32,
                            tid,
                            mbar_u32,
                            l2_policy,
                            assume_tid0=True,
                        )
                    if cutlass.const_expr(self._use_tma_sfb and k_half_const != 1):
                        if cutlass.const_expr(k_half_const == 0) or k_half == Int32(0):
                            if cutlass.const_expr(hoisted_gate_sfb_ptr is not None):
                                sf_off = (
                                    Int64(k128_slice) * hoisted_sfb_k128_stride_bytes
                                )
                                cp_async_bulk_g2s_mbar_l2hint(
                                    gate_sfb_base,
                                    hoisted_gate_sfb_ptr + sf_off,
                                    Int32(self.sfb_bytes),
                                    mbar_u32,
                                    l2_policy,
                                )
                                cp_async_bulk_g2s_mbar_l2hint(
                                    up_sfb_base,
                                    hoisted_up_sfb_ptr + sf_off,
                                    Int32(self.sfb_bytes),
                                    mbar_u32,
                                    l2_policy,
                                )
                            else:
                                logical_n = intermediate_tiles * Int32(128)
                                if cutlass.const_expr(self.n64_tail):
                                    logical_n -= Int32(64)
                                physical_tile = output_tile >> Int32(1)
                                packed_half = output_tile & Int32(1)
                                n_rows = Int32(128)
                                if cutlass.const_expr(self.n64_tail):
                                    if physical_tile == intermediate_tiles - Int32(1):
                                        n_rows = Int32(64)
                                expert_words = logical_n * Int32(total_k32) // Int32(2)
                                projection_words = (
                                    logical_n * Int32(total_k32) // Int32(4)
                                )
                                tile_base = physical_tile * Int32(128 * total_k32 // 4)
                                up_sf_word = (
                                    Int64(expert_idx) * Int64(expert_words)
                                    + Int64(tile_base)
                                    + Int64(
                                        k128_slice * n_rows + packed_half * Int32(64)
                                    )
                                )
                                gate_sf_word = up_sf_word + Int64(projection_words)
                                cp_async_bulk_g2s_mbar_l2hint(
                                    gate_sfb_base,
                                    get_ptr_as_int64(w13_sfb_rp, gate_sf_word),
                                    Int32(self.sfb_bytes),
                                    mbar_u32,
                                    l2_policy,
                                )
                                cp_async_bulk_g2s_mbar_l2hint(
                                    up_sfb_base,
                                    get_ptr_as_int64(w13_sfb_rp, up_sf_word),
                                    Int32(self.sfb_bytes),
                                    mbar_u32,
                                    l2_policy,
                                )
                    elif cutlass.const_expr(
                        self._use_tma_csf_codes and k_half_const != 1
                    ):
                        if cutlass.const_expr(k_half_const == 0) or k_half == Int32(0):
                            physical_tile = output_tile >> Int32(1)
                            half_arg = output_tile & Int32(1)
                            self.csf_reader.stage_compact_1bit_codes_tma(
                                w13_sfb_rp.iterator,
                                expert_idx,
                                gate_sfb_base,
                                (Int32(1), physical_tile, k128_slice),
                                mbar_u32,
                                half_idx=half_arg,
                                l2_policy=l2_policy,
                                codes_base=hoisted_gate_csf_codes_base,
                            )
                            self.csf_reader.stage_compact_1bit_codes_tma(
                                w13_sfb_rp.iterator,
                                expert_idx,
                                up_sfb_base,
                                (Int32(0), physical_tile, k128_slice),
                                mbar_u32,
                                half_idx=half_arg,
                                l2_policy=l2_policy,
                                codes_base=hoisted_up_csf_codes_base,
                            )
            else:
                mbar_u32 = None
                if cutlass.const_expr(self.use_tma_b):
                    mbar_u32 = (
                        smem_base + Int32(self.mbar_offset) + stage * Int32(8)
                    )
                    if tid == Int32(0):
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            mbar_base + stage, Int32(2 * self.b_payload_bytes)
                        )
                self._stage_n64_b_k64(
                    w13_rp,
                    gate_b_base,
                    expert_idx,
                    Int32(1),
                    output_tile,
                    k64_slice,
                    intermediate_tiles,
                    total_k32,
                    tid,
                    mbar_u32,
                    l2_policy,
                )
                self._stage_n64_b_k64(
                    w13_rp,
                    up_b_base,
                    expert_idx,
                    Int32(0),
                    output_tile,
                    k64_slice,
                    intermediate_tiles,
                    total_k32,
                    tid,
                    mbar_u32,
                    l2_policy,
                )
            if cutlass.const_expr(self.p1_tma_first):
                self._stage_slice_a(
                    packed_a_u32,
                    scale_storage,
                    token_map,
                    smem_base,
                    a_base,
                    sfa_base,
                    tid,
                    physical_row_base,
                    valid_rows,
                    k64_slice,
                    k128_slice,
                    k_half,
                    words_per_token,
                    sfa_row_stride_bytes,
                    stage_rows,
                    k_half_const=k_half_const,
                    hoisted_a_ptrs=hoisted_a_ptrs,
                    hoisted_a_dst0=hoisted_a_dst0,
                    hoisted_sfa_ptr=hoisted_sfa_ptr,
                )
            if cutlass.const_expr(
                not self._use_tma_sfb
                and not ((self.csf_inline or self.fast_m128_src) and k_half_const == 1)
            ):
                if (
                    cutlass.const_expr(
                        (not self.csf_inline and not self.fast_m128_src)
                        or k_half_const == 0
                    )
                    or k_half == Int32(0)
                ):
                    if cutlass.const_expr(self.csf_inline):
                        # Warp 0 stages gate (section=1) and warp 1 stages up (section=0)
                        # in a single unified path so stage_compact_1bit is emitted once.
                        if tid < Int32(64):
                            is_up = tid >> Int32(5)
                            if cutlass.const_expr(self._use_tma_csf_codes):
                                self.csf_reader.stage_compact_1bit_exceptions(
                                    w13_sfb_rp.iterator,
                                    gate_sfb_base + is_up * Int32(self.sfb_bytes),
                                    tid & Int32(31),
                                    k128_slice,
                                    bounds_smem=gate_bounds_smem
                                    + is_up
                                    * Int32(
                                        self.csf_reader.compact_1bit_bounds_bytes
                                    ),
                                )
                            else:
                                physical_tile = (
                                    output_tile >> Int32(1)
                                    if cutlass.const_expr(self.tile_n == 64)
                                    else output_tile
                                )
                                half_arg = (
                                    output_tile & Int32(1)
                                    if cutlass.const_expr(self.tile_n == 64)
                                    else None
                                )
                                self.csf_reader.stage_compact_1bit(
                                    w13_sfb_rp.iterator,
                                    expert_idx,
                                    gate_sfb_base + is_up * Int32(self.sfb_bytes),
                                    tid & Int32(31),
                                    (Int32(1) - is_up, physical_tile, k128_slice),
                                    bounds_smem=gate_bounds_smem
                                    + is_up
                                    * Int32(
                                        self.csf_reader.compact_1bit_bounds_bytes
                                    ),
                                    half_idx=half_arg,
                                    codes_base=hoisted_csf_codes_base,
                                )
                    else:
                        self._stage_n64_sfb(
                            w13_sfb_rp,
                            gate_sfb_base,
                            expert_idx,
                            1,
                            output_tile,
                            k128_slice,
                            intermediate_tiles,
                            total_k32,
                            tid,
                        )
                        self._stage_n64_sfb(
                            w13_sfb_rp,
                            up_sfb_base,
                            expert_idx,
                            0,
                            output_tile,
                            k128_slice,
                            intermediate_tiles,
                            total_k32,
                            tid,
                        )
        else:
            if cutlass.const_expr(hoisted_gate_b_ptr is None or not self.use_tma_b):
                input_k128_count = input_k128_tiles
                packed_parts = Int32(256 // self.tile_n)
                n128_parts = Int32(128 // self.tile_n)
                up_packed_tile = output_tile // packed_parts
                up_packed_half = output_tile % packed_parts
                gate_tile = output_tile + intermediate_tiles * n128_parts
                gate_packed_tile = gate_tile // packed_parts
                gate_packed_half = gate_tile % packed_parts
                up_tile = (
                    expert_idx * packed_w13_tiles + up_packed_tile
                ) * input_k128_count + k128_slice
                gate_tile_idx = (
                    expert_idx * packed_w13_tiles + gate_packed_tile
                ) * input_k128_count + k128_slice
            if cutlass.const_expr(self.use_tma_b):
                # PF30.9-2B: merge expect_tx + gate/up TMA copies into 1 tid==0 block.
                mbar_u32 = smem_base + Int32(self.mbar_offset) + stage * Int32(8)
                if tid == Int32(0):
                    if cutlass.const_expr(
                        sfb_tma_extra_bytes > 0 and k_half_const == 0
                    ):
                        tx_bytes = Int32(
                            2 * self.b_payload_bytes + sfb_tma_extra_bytes
                        )
                    elif cutlass.const_expr(
                        sfb_tma_extra_bytes == 0 or k_half_const == 1
                    ):
                        tx_bytes = Int32(2 * self.b_payload_bytes)
                    else:
                        tx_bytes = (
                            Int32(2 * self.b_payload_bytes + sfb_tma_extra_bytes)
                            if k_half == Int32(0)
                            else Int32(2 * self.b_payload_bytes)
                        )
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar_base + stage, tx_bytes)
                    if cutlass.const_expr(hoisted_gate_b_ptr is not None):
                        chunk_bytes = self.tile_n * 16
                        b_k64_byte_off = Int64(k64_slice) << Int64(13)
                        g_ptr = hoisted_gate_b_ptr + b_k64_byte_off
                        u_ptr = hoisted_up_b_ptr + b_k64_byte_off
                        cp_async_bulk_g2s_mbar_l2hint(
                            gate_b_base, g_ptr, Int32(chunk_bytes), mbar_u32, l2_policy
                        )
                        cp_async_bulk_g2s_mbar_l2hint(
                            gate_b_base + Int32(chunk_bytes),
                            g_ptr + Int64(4096),
                            Int32(chunk_bytes),
                            mbar_u32,
                            l2_policy,
                        )
                        cp_async_bulk_g2s_mbar_l2hint(
                            up_b_base, u_ptr, Int32(chunk_bytes), mbar_u32, l2_policy
                        )
                        cp_async_bulk_g2s_mbar_l2hint(
                            up_b_base + Int32(chunk_bytes),
                            u_ptr + Int64(4096),
                            Int32(chunk_bytes),
                            mbar_u32,
                            l2_policy,
                        )
                    else:
                        self._stage_b_half_k64(
                            w13_rp,
                            gate_b_base,
                            Int64(gate_tile_idx) * Int64(4096),
                            gate_packed_half,
                            k_half,
                            tid,
                            mbar_u32,
                            l2_policy,
                            assume_tid0=True,
                        )
                        self._stage_b_half_k64(
                            w13_rp,
                            up_b_base,
                            Int64(up_tile) * Int64(4096),
                            up_packed_half,
                            k_half,
                            tid,
                            mbar_u32,
                            l2_policy,
                            assume_tid0=True,
                        )
                    if cutlass.const_expr(self._use_tma_sfb and k_half_const != 1):
                        if cutlass.const_expr(k_half_const == 0) or k_half == Int32(0):
                            if cutlass.const_expr(hoisted_gate_sfb_ptr is not None):
                                sf_k128_byte_off = Int64(k128_slice) << Int64(10)
                                cp_async_bulk_g2s_mbar_l2hint(
                                    gate_sfb_base,
                                    hoisted_gate_sfb_ptr + sf_k128_byte_off,
                                    Int32(self.sfb_bytes),
                                    mbar_u32,
                                    l2_policy,
                                )
                                cp_async_bulk_g2s_mbar_l2hint(
                                    up_sfb_base,
                                    hoisted_up_sfb_ptr + sf_k128_byte_off,
                                    Int32(self.sfb_bytes),
                                    mbar_u32,
                                    l2_policy,
                                )
                            else:
                                scale_words = (self.tile_n // 8) * 8
                                gate_sf_word = Int64(gate_tile_idx) * Int64(
                                    256
                                ) + Int64(gate_packed_half * Int32(scale_words))
                                up_sf_word = Int64(up_tile) * Int64(256) + Int64(
                                    up_packed_half * Int32(scale_words)
                                )
                                cp_async_bulk_g2s_mbar_l2hint(
                                    gate_sfb_base,
                                    get_ptr_as_int64(w13_sfb_rp, gate_sf_word),
                                    Int32(self.sfb_bytes),
                                    mbar_u32,
                                    l2_policy,
                                )
                                cp_async_bulk_g2s_mbar_l2hint(
                                    up_sfb_base,
                                    get_ptr_as_int64(w13_sfb_rp, up_sf_word),
                                    Int32(self.sfb_bytes),
                                    mbar_u32,
                                    l2_policy,
                                )
                    elif cutlass.const_expr(
                        self._use_tma_csf_codes and k_half_const != 1
                    ):
                        if cutlass.const_expr(k_half_const == 0) or k_half == Int32(0):
                            physical_tile = output_tile >> Int32(1)
                            half_arg = output_tile & Int32(1)
                            self.csf_reader.stage_compact_1bit_codes_tma(
                                w13_sfb_rp.iterator,
                                expert_idx,
                                gate_sfb_base,
                                (Int32(1), physical_tile, k128_slice),
                                mbar_u32,
                                half_idx=half_arg,
                                l2_policy=l2_policy,
                                codes_base=hoisted_gate_csf_codes_base,
                            )
                            self.csf_reader.stage_compact_1bit_codes_tma(
                                w13_sfb_rp.iterator,
                                expert_idx,
                                up_sfb_base,
                                (Int32(0), physical_tile, k128_slice),
                                mbar_u32,
                                half_idx=half_arg,
                                l2_policy=l2_policy,
                                codes_base=hoisted_up_csf_codes_base,
                            )
            else:
                self._stage_b_half_k64(
                    w13_rp,
                    gate_b_base,
                    Int64(gate_tile_idx) * Int64(4096),
                    gate_packed_half,
                    k_half,
                    tid,
                    None,
                    l2_policy,
                )
                self._stage_b_half_k64(
                    w13_rp,
                    up_b_base,
                    Int64(up_tile) * Int64(4096),
                    up_packed_half,
                    k_half,
                    tid,
                    None,
                    l2_policy,
                )
            if cutlass.const_expr(self.p1_tma_first):
                self._stage_slice_a(
                    packed_a_u32,
                    scale_storage,
                    token_map,
                    smem_base,
                    a_base,
                    sfa_base,
                    tid,
                    physical_row_base,
                    valid_rows,
                    k64_slice,
                    k128_slice,
                    k_half,
                    words_per_token,
                    sfa_row_stride_bytes,
                    stage_rows,
                    k_half_const=k_half_const,
                    hoisted_a_ptrs=hoisted_a_ptrs,
                    hoisted_a_dst0=hoisted_a_dst0,
                    hoisted_sfa_ptr=hoisted_sfa_ptr,
                )
            if cutlass.const_expr(
                not self._use_tma_sfb
                and not ((self.csf_inline or self.fast_m128_src) and k_half_const == 1)
            ):
                if cutlass.const_expr(self.csf_inline):
                    if cutlass.const_expr(k_half_const == 0) or k_half == Int32(0):
                        if tid < Int32(64):
                            is_up = tid >> Int32(5)
                            if cutlass.const_expr(self._use_tma_csf_codes):
                                self.csf_reader.stage_compact_1bit_exceptions(
                                    w13_sfb_rp.iterator,
                                    gate_sfb_base + is_up * Int32(self.sfb_bytes),
                                    tid & Int32(31),
                                    k128_slice,
                                    bounds_smem=gate_bounds_smem
                                    + is_up
                                    * Int32(
                                        self.csf_reader.compact_1bit_bounds_bytes
                                    ),
                                )
                            else:
                                physical_tile = (
                                    output_tile >> Int32(1)
                                    if cutlass.const_expr(self.tile_n == 64)
                                    else output_tile
                                )
                                half_arg = (
                                    output_tile & Int32(1)
                                    if cutlass.const_expr(self.tile_n == 64)
                                    else None
                                )
                                self.csf_reader.stage_compact_1bit(
                                    w13_sfb_rp.iterator,
                                    expert_idx,
                                    gate_sfb_base + is_up * Int32(self.sfb_bytes),
                                    tid & Int32(31),
                                    (Int32(1) - is_up, physical_tile, k128_slice),
                                    bounds_smem=gate_bounds_smem
                                    + is_up
                                    * Int32(
                                        self.csf_reader.compact_1bit_bounds_bytes
                                    ),
                                    half_idx=half_arg,
                                    codes_base=hoisted_csf_codes_base,
                                )
                elif (
                    cutlass.const_expr(not self.fast_m128_src or k_half_const == 0)
                    or k_half == Int32(0)
                ):
                    self._stage_sfb_half(
                        w13_sfb_rp,
                        gate_sfb_base,
                        Int64(gate_tile_idx) * Int64(256),
                        gate_packed_half,
                        tid,
                    )
                    self._stage_sfb_half(
                        w13_sfb_rp,
                        up_sfb_base,
                        Int64(up_tile) * Int64(256),
                        up_packed_half,
                        tid,
                    )

    @cute.jit
    def _activated_value(
        self,
        gate: cutlass.Float32,
        up: cutlass.Float32,
        alpha_value: cutlass.Float32,
    ) -> cutlass.Float32:
        gate = alpha_value * gate
        up = alpha_value * up
        if cutlass.const_expr(self.has_swiglu_limit):
            limit = cutlass.Float32(self.swiglu_limit)
            gate = cutlass.min(gate, limit)
            up = cutlass.max(cutlass.min(up, limit), -limit)
        sigmoid = cute.arch.rcp_approx(
            cutlass.Float32(1.0) + cute.math.exp(-gate, fastmath=self.fast_math)
        )
        if cutlass.const_expr(self.is_situ):
            beta = cutlass.Float32(SITU_DEFAULT_BETA)
            linear_beta = cutlass.Float32(SITU_DEFAULT_LINEAR_BETA)
            situ_gate = (
                beta * cute.math.tanh(gate / beta, fastmath=self.fast_math) * sigmoid
            )
            situ_up = linear_beta * cute.math.tanh(
                up / linear_beta,
                fastmath=self.fast_math,
            )
            return situ_gate * situ_up
        return gate * sigmoid * up

    @cute.jit
    def _compute_sync(self):
        cute.arch.sync_threads()

    @cute.jit
    def _run_task(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        intermediate_u32: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        alpha: cute.Tensor,
        input_global_scale: cute.Tensor,
        trellis_lut: cute.Tensor,
        trellis_rotations: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        source_m_tile: Int32,
        m_half: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        valid_rows: Int32,
        rows_capacity: Int32,
        input_k128_tiles: Int32,
        intermediate_tiles: Int32,
        packed_w13_tiles: Int32,
        a_row_stride_words: Int32,
        sfa_row_stride_bytes: Int32,
        compute_m: cutlass.Constexpr[int],
        transpose_grouped: cutlass.Constexpr = False,
        mbar_base=None,
        l2_policy=None,
        mbar_stage: Int32 = Int32(0),
        mbar_phase: Int32 = Int32(0),
        skip_global_epilogue: cutlass.Constexpr = False,
        preloaded_csf_pair_bases=None,
    ):
        stage, stage_phase = self._run_task_compute(
            packed_a_u32,
            scale_storage,
            w13_rp,
            w13_sfb_rp,
            intermediate_u32,
            token_map,
            token_weights,
            alpha,
            input_global_scale,
            trellis_lut,
            trellis_rotations,
            smem_base,
            tid,
            warp_idx,
            source_m_tile,
            m_half,
            expert_idx,
            output_tile,
            valid_rows,
            rows_capacity,
            input_k128_tiles,
            intermediate_tiles,
            packed_w13_tiles,
            a_row_stride_words,
            sfa_row_stride_bytes,
            compute_m,
            transpose_grouped=transpose_grouped,
            mbar_base=mbar_base,
            l2_policy=l2_policy,
            mbar_stage=mbar_stage,
            mbar_phase=mbar_phase,
            skip_global_epilogue=skip_global_epilogue,
            preloaded_csf_pair_bases=preloaded_csf_pair_bases,
        )
        if cutlass.const_expr(not skip_global_epilogue):
            if cutlass.const_expr(self.use_tma_b):
                cute.arch.fence_view_async_shared()
            cute.arch.sync_threads()
        return stage, stage_phase

    @cute.jit
    def _run_task_compute(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        intermediate_u32: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        alpha: cute.Tensor,
        input_global_scale: cute.Tensor,
        trellis_lut: cute.Tensor,
        trellis_rotations: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        source_m_tile: Int32,
        m_half: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        valid_rows: Int32,
        rows_capacity: Int32,
        input_k128_tiles: Int32,
        intermediate_tiles: Int32,
        packed_w13_tiles: Int32,
        a_row_stride_words: Int32,
        sfa_row_stride_bytes: Int32,
        compute_m: cutlass.Constexpr[int],
        transpose_grouped: cutlass.Constexpr = False,
        mbar_base=None,
        l2_policy=None,
        mbar_stage: Int32 = Int32(0),
        mbar_phase: Int32 = Int32(0),
        skip_global_epilogue: cutlass.Constexpr = False,
        preloaded_csf_pair_bases=None,
    ):
        if cutlass.const_expr(transpose_grouped):
            assert (
                compute_m == 16
                and self.n64_repacked
                and not self.w4a8_trellis
                and not self.is_situ
            )
        lane = tid & Int32(31)
        q = lane >> Int32(2)
        c = lane & Int32(3)
        if cutlass.const_expr(self.w4a8_trellis):
            tr_ia, tr_ib, tr_s2 = _w4a8_trellis_lane_geom(lane, self.trellis_bits)
            trellis_lut_addr = Int64(smem_base + Int32(self.trellis_lut_offset))
            if cutlass.const_expr(self.trellis_direct_lut):
                trellis_lut_addr = trellis_lut.iterator.toint()

        gate_bounds_smem = None
        csf_pair_bases, csf_gate_bases, csf_up_bases = None, None, None
        csf_nr = Int32(128)
        cache_k128_scales = self.fast_m128_src and not self.w4a8_trellis
        is_m128_n64 = self.fast_m128_src and self.tile_n == 64
        warp_m = Int32(0)
        warp_n = warp_idx
        m_blocks = compute_m // 16
        warp_row_base = Int32(0)
        ldm_off_k0 = Int32(0)
        b_src_lane_lo = Int32(0)
        b_prmt_sel = Int32(0)
        if cutlass.const_expr(self.ldmatrix_fused_mma):
            # Bank-conflict-free ldmatrix.m8n8.x4 offset for A (64B row stride,
            # phys_vec = vec ^ ((row >> 1) & 3)); kb=1 flips bit 5 (^ 32).
            # B words are realigned from [8c..8c+3, 8c+4..8c+7] to canonical
            # [4c..4c+3, 16+4c..16+4c+3] via two broadcast LDS + byte_perm.
            ldm_mat = lane >> Int32(3)
            ldm_row = (lane & Int32(7)) + ((ldm_mat & Int32(1)) << Int32(3))
            ldm_vec_k0 = (ldm_mat >> Int32(1)) ^ ((ldm_row >> Int32(1)) & Int32(3))
            ldm_off_k0 = (ldm_row << Int32(6)) + (ldm_vec_k0 << Int32(4))
            b_src_lane_lo = (q << Int32(2)) | (c >> Int32(1))
            b_prmt_sel = Int32(0x5410) + ((c & Int32(1)) * Int32(0x2222))
        skip_tail_mma = cutlass.Boolean(False)
        if cutlass.const_expr(
            self.fast_m128_src and self.tile_n == 128 and self.n64_tail
        ):
            skip_tail_mma = (output_tile == intermediate_tiles - Int32(1)) and (
                warp_n >= Int32(2)
            )
        gate_bounds_smem = (
            smem_base + Int32(self._csf_gate_bounds_offset)
            if cutlass.const_expr(self.csf_inline)
            else None
        )
        if cutlass.const_expr(self.csf_inline and preloaded_csf_pair_bases is None):
            # All 128 threads cooperatively prefetch gate (warps 0+2) and up
            # (warps 1+3) column bounds in a single divergence-free call.
            # When fast_m128_src is set this shares its CTA sync_threads().
            section_expert_pf = expert_idx * Int32(self.csf_reader.plane.sections)
            csf_tile_pf = (
                output_tile >> Int32(1)
                if cutlass.const_expr(self.tile_n == 64)
                else output_tile
            )
            is_up_pf = (tid >> Int32(5)) & Int32(1)
            coop_tid = ((tid >> Int32(6)) << Int32(5)) + (tid & Int32(31))
            self.csf_reader.prefetch_column_bounds_smem(
                w13_sfb_rp.iterator,
                section_expert_pf + (Int32(1) - is_up_pf),
                csf_tile_pf,
                gate_bounds_smem
                + is_up_pf * Int32(self.csf_reader.compact_1bit_bounds_bytes),
                coop_tid,
                num_threads=64,
                sync_warp_after=not self.fast_m128_src,
            )
        hoisted_a_ptrs = None
        hoisted_a_dst0 = Int32(0)
        hoisted_sfa_ptr = Int64(0)
        physical_row_base_init = Int64(source_m_tile) * Int64(
            self.source_tile_m
        ) + Int64(m_half * self.tile_m)
        if cutlass.const_expr(self.hoist_a_gather):
            # Hoist loop-invariant A/sfa global base pointers and swizzled SMEM
            # offset outside the K64 loop. When csf_inline is False, load
            # token_map directly into registers and drop the prologue bar.sync.
            if cutlass.const_expr(
                self.csf_inline
                and self.fast_m128_src
                and preloaded_csf_pair_bases is None
            ):
                self._compute_sync()
            row0 = tid >> Int32(2)
            vec0 = tid & Int32(3)
            phys_vec0 = vec0 ^ ((row0 >> Int32(1)) & Int32(3))
            hoisted_a_dst0 = row0 * Int32(64) + (phys_vec0 << Int32(4))
            a_iters = (compute_m * 4 + self.compute_threads - 1) // self.compute_threads
            hoisted_a_ptrs = cute.make_rmem_tensor((a_iters,), Int64)
            for i in cutlass.range_constexpr(a_iters):
                idx = tid + Int32(i * self.compute_threads)
                if idx < Int32(compute_m * 4):
                    row = idx >> Int32(2)
                    tok = Int32(0)
                    if row < valid_rows:
                        tok = token_map[physical_row_base_init + Int64(row)].to(Int32)
                        if cutlass.const_expr(self.deterministic_output):
                            tok = tok // Int32(self.num_topk)
                    hoisted_a_ptrs[i] = get_ptr_as_int64(
                        packed_a_u32,
                        Int64(tok) * Int64(a_row_stride_words) + Int64(vec0 * Int32(4)),
                    )
                else:
                    hoisted_a_ptrs[i] = Int64(0)
            if tid < Int32(compute_m):
                tok_sf = Int32(0)
                if tid < valid_rows:
                    tok_sf = token_map[physical_row_base_init + Int64(tid)].to(Int32)
                    if cutlass.const_expr(self.deterministic_output):
                        tok_sf = tok_sf // Int32(self.num_topk)
                hoisted_sfa_ptr = get_ptr_as_int64(
                    scale_storage, Int64(tok_sf) * Int64(sfa_row_stride_bytes)
                )
        elif cutlass.const_expr(self.use_tok_smem):
            tok_smem_base = smem_base + Int32(self.tok_smem_offset)
            if tid < Int32(compute_m):
                tok_init = Int32(0)
                if tid < valid_rows:
                    tok_init = token_map[physical_row_base_init + Int64(tid)].to(Int32)
                    if cutlass.const_expr(self.deterministic_output):
                        tok_init = tok_init // Int32(self.num_topk)
                st_shared_u32(tok_smem_base + (tid << Int32(2)), Uint32(tok_init))
            self._compute_sync()

        hoisted_gate_b_ptr = None
        hoisted_up_b_ptr = None
        hoisted_b_k32_stride_bytes = None
        hoisted_gate_sfb_ptr = None
        hoisted_up_sfb_ptr = None
        hoisted_sfb_k128_stride_bytes = None
        if cutlass.const_expr(
            (self.icache_v2 or self.p1_tma_first)
            and self.use_tma_b
            and self.tile_n == 64
            and not self.w4a8_trellis
        ):
            if cutlass.const_expr(self.n64_repacked):
                total_k32_h = input_k128_tiles * Int32(4)
                logical_n_h = intermediate_tiles * Int32(128)
                if cutlass.const_expr(self.n64_tail):
                    logical_n_h -= Int32(64)
                physical_tile_h = output_tile >> Int32(1)
                packed_half_h = output_tile & Int32(1)
                n_rows_h = Int32(128)
                if cutlass.const_expr(self.n64_tail):
                    if physical_tile_h == intermediate_tiles - Int32(1):
                        n_rows_h = Int32(64)
                expert_words_h = logical_n_h * Int32(total_k32_h * 8)
                proj_words_h = logical_n_h * Int32(total_k32_h * 4)
                tile_base_h = physical_tile_h * Int32(128 * total_k32_h * 4)
                up_b_base_w = (
                    Int64(expert_idx) * Int64(expert_words_h)
                    + Int64(tile_base_h)
                    + Int64(packed_half_h * Int32(256))
                )
                gate_b_base_w = up_b_base_w + Int64(proj_words_h)
                hoisted_up_b_ptr = get_ptr_as_int64(w13_rp, up_b_base_w)
                hoisted_gate_b_ptr = get_ptr_as_int64(w13_rp, gate_b_base_w)
                hoisted_b_k32_stride_bytes = Int64(
                    (n_rows_h // Int32(32)) * Int32(128)
                ) << Int64(2)
                if cutlass.const_expr(self._use_tma_sfb):
                    sf_exp_w = logical_n_h * Int32(total_k32_h) // Int32(2)
                    sf_proj_w = logical_n_h * Int32(total_k32_h) // Int32(4)
                    sf_tile_w = physical_tile_h * Int32(128 * total_k32_h // 4)
                    up_sf_base_w = (
                        Int64(expert_idx) * Int64(sf_exp_w)
                        + Int64(sf_tile_w)
                        + Int64(packed_half_h * Int32(64))
                    )
                    gate_sf_base_w = up_sf_base_w + Int64(sf_proj_w)
                    hoisted_up_sfb_ptr = get_ptr_as_int64(w13_sfb_rp, up_sf_base_w)
                    hoisted_gate_sfb_ptr = get_ptr_as_int64(w13_sfb_rp, gate_sf_base_w)
                    hoisted_sfb_k128_stride_bytes = Int64(n_rows_h) << Int64(2)
            else:
                packed_parts_h = Int32(256 // self.tile_n)
                n128_parts_h = Int32(128 // self.tile_n)
                half_words_h = Int32(self.tile_n * 4)
                up_pt_h = output_tile // packed_parts_h
                up_ph_h = output_tile % packed_parts_h
                gate_t_h = output_tile + intermediate_tiles * n128_parts_h
                gate_pt_h = gate_t_h // packed_parts_h
                gate_ph_h = gate_t_h % packed_parts_h
                up_t0_h = (expert_idx * packed_w13_tiles + up_pt_h) * input_k128_tiles
                gate_t0_h = (
                    expert_idx * packed_w13_tiles + gate_pt_h
                ) * input_k128_tiles
                hoisted_up_b_ptr = get_ptr_as_int64(
                    w13_rp,
                    Int64(up_t0_h) * Int64(4096) + Int64(up_ph_h * half_words_h),
                )
                hoisted_gate_b_ptr = get_ptr_as_int64(
                    w13_rp,
                    Int64(gate_t0_h) * Int64(4096) + Int64(gate_ph_h * half_words_h),
                )
                if cutlass.const_expr(self._use_tma_sfb):
                    scale_words_h = Int32((self.tile_n // 8) * 8)
                    hoisted_up_sfb_ptr = get_ptr_as_int64(
                        w13_sfb_rp,
                        Int64(up_t0_h) * Int64(256) + Int64(up_ph_h * scale_words_h),
                    )
                    hoisted_gate_sfb_ptr = get_ptr_as_int64(
                        w13_sfb_rp,
                        Int64(gate_t0_h) * Int64(256)
                        + Int64(gate_ph_h * scale_words_h),
                    )
        hoisted_csf_codes_base = None
        hoisted_gate_csf_codes_base = None
        hoisted_up_csf_codes_base = None
        if cutlass.const_expr(
            self.csf_inline and (self.icache_v2 or self._use_tma_csf_codes)
        ):
            section_exp_c = expert_idx * Int32(self.csf_reader.plane.sections)
            csf_phys_c = (
                output_tile >> Int32(1)
                if cutlass.const_expr(self.tile_n == 64)
                else output_tile
            )
            if cutlass.const_expr(self._use_tma_csf_codes):
                hoisted_up_csf_codes_base = self.csf_reader.compact_1bit_codes_base(
                    w13_sfb_rp.iterator, section_exp_c, csf_phys_c
                )
                hoisted_gate_csf_codes_base = hoisted_up_csf_codes_base + Int64(
                    self.csf_reader.plane.storage.code_bytes
                )
            else:
                is_up_c = (tid >> Int32(5)) & Int32(1)
                hoisted_csf_codes_base = self.csf_reader.compact_1bit_codes_base(
                    w13_sfb_rp.iterator,
                    section_exp_c + (Int32(1) - is_up_c),
                    csf_phys_c,
                )

        input_k64_tiles = input_k128_tiles * Int32(2)
        preload_slices = (
            2
            if cutlass.const_expr(self.preload_2 and self.stages == 3)
            else (self.stages - 2 if self.stages >= 3 else self.stages - 1)
        )
        no_tail_barrier = (self.stages - preload_slices) >= 2
        stage = mbar_stage
        stage_phase = mbar_phase
        preload_stage = stage
        for preload_slice in cutlass.range_constexpr(preload_slices):
            k64_slice = Int32(preload_slice)
            if k64_slice < input_k64_tiles:
                self._stage_slice(
                    packed_a_u32,
                    scale_storage,
                    w13_rp,
                    w13_sfb_rp,
                    token_map,
                    smem_base,
                    tid,
                    source_m_tile,
                    m_half,
                    expert_idx,
                    output_tile,
                    valid_rows,
                    k64_slice,
                    input_k128_tiles,
                    intermediate_tiles,
                    packed_w13_tiles,
                    a_row_stride_words,
                    sfa_row_stride_bytes,
                    gate_bounds_smem,
                    stage_m=compute_m,
                    stage_idx=preload_stage,
                    mbar_base=mbar_base,
                    l2_policy=l2_policy,
                    k_half_const=preload_slice & 1,
                    hoisted_a_ptrs=hoisted_a_ptrs,
                    hoisted_a_dst0=hoisted_a_dst0,
                    hoisted_sfa_ptr=hoisted_sfa_ptr,
                    hoisted_gate_b_ptr=hoisted_gate_b_ptr,
                    hoisted_up_b_ptr=hoisted_up_b_ptr,
                    hoisted_b_k32_stride_bytes=hoisted_b_k32_stride_bytes,
                    hoisted_gate_sfb_ptr=hoisted_gate_sfb_ptr,
                    hoisted_up_sfb_ptr=hoisted_up_sfb_ptr,
                    hoisted_sfb_k128_stride_bytes=hoisted_sfb_k128_stride_bytes,
                    hoisted_csf_codes_base=hoisted_csf_codes_base,
                    hoisted_gate_csf_codes_base=hoisted_gate_csf_codes_base,
                    hoisted_up_csf_codes_base=hoisted_up_csf_codes_base,
                )
            cute.arch.cp_async_commit_group()
            preload_stage += Int32(1)
            if preload_stage == Int32(self.stages):
                preload_stage = Int32(0)

        if cutlass.const_expr(self.csf_inline):
            # Overlap invariant base loads with committed preload A[0]+B[0]+codes[0].
            section_expert = expert_idx * Int32(self.csf_reader.plane.sections)
            csf_output_tile = (
                output_tile >> Int32(1)
                if cutlass.const_expr(self.tile_n == 64)
                else output_tile
            )
            if cutlass.const_expr(self.tile_n == 64):
                if cutlass.const_expr(preloaded_csf_pair_bases is not None):
                    csf_pair_bases = preloaded_csf_pair_bases
                else:
                    csf_pair_bases = self.csf_reader.load_lane_pair_bases_packed(
                        w13_sfb_rp.iterator,
                        section_expert + Int32(1),
                        section_expert,
                        csf_output_tile,
                        ((output_tile & Int32(1)) << Int32(6))
                        + (warp_n << Int32(4))
                        + q,
                        row_stride=8,
                    )
            elif cutlass.const_expr(transpose_grouped):
                csf_r0 = (warp_n * Int32(4) + (lane & Int32(1))) * Int32(8) + q
                csf_pair_bases = self.csf_reader.load_lane_pair_bases_packed(
                    w13_sfb_rp.iterator,
                    section_expert + Int32(1),
                    section_expert,
                    csf_output_tile,
                    csf_r0,
                    row_stride=16,
                )
                if cutlass.const_expr(self.n64_tail):
                    if csf_output_tile == intermediate_tiles - Int32(1):
                        csf_nr = Int32(64)
            else:
                csf_r0 = (warp_n << Int32(5)) + q
                csf_gate_bases = self.csf_reader.load_lane_bases_packed(
                    w13_sfb_rp.iterator,
                    section_expert + Int32(1),
                    csf_output_tile,
                    csf_r0,
                    row_stride=8,
                    n_fragments=4,
                )
                csf_up_bases = self.csf_reader.load_lane_bases_packed(
                    w13_sfb_rp.iterator,
                    section_expert,
                    csf_output_tile,
                    csf_r0,
                    row_stride=8,
                    n_fragments=4,
                )
                if cutlass.const_expr(self.n64_tail):
                    if csf_output_tile == intermediate_tiles - Int32(1):
                        csf_nr = Int32(64)

        # Keep each MMA's four accumulator registers as an independent
        # fragment. A mutable M-fragment tuple avoids packing and unpacking
        # the complete live accumulator set around loop-carried values even
        # though every MMA consumes exactly four adjacent values.
        n_fragments = self.tile_n // 32
        if cutlass.const_expr(transpose_grouped):
            n_fragments = self.tile_n // 64
        gate_acc = tuple(
            tuple(
                cute.make_rmem_tensor((4,), cutlass.Float32)
                for _nt in range(n_fragments)
            )
            for _blk in range(m_blocks)
        )
        up_acc = tuple(
            tuple(
                cute.make_rmem_tensor((4,), cutlass.Float32)
                for _nt in range(n_fragments)
            )
            for _blk in range(m_blocks)
        )
        for blk in cutlass.range_constexpr(m_blocks):
            for nt in cutlass.range_constexpr(n_fragments):
                gate_acc[blk][nt].fill(0.0)
                up_acc[blk][nt].fill(0.0)
        cache_sfb = self.csf_inline or cache_k128_scales
        if cutlass.const_expr(cache_sfb):
            gate_scale_words = cute.make_rmem_tensor((n_fragments,), Uint32)
            up_scale_words = cute.make_rmem_tensor((n_fragments,), Uint32)
            gate_scale_words.fill(Uint32(0))
            up_scale_words.fill(Uint32(0))
        asc = cute.make_rmem_tensor((m_blocks,), Uint32)
        asc.fill(Uint32(0))
        scale_expert = expert_idx
        if cutlass.const_expr(input_global_scale.shape[0] == 1):
            scale_expert = Int32(0)
        hoisted_alpha_value = None
        if cutlass.const_expr(self.p1_epilogue_compact):
            # W32.2-3A: Hoist alpha * input_global_scale load before K-loop (1 UR,
            # overlaps global LDG completely with K64 compute + drain).
            hoisted_alpha_value = alpha[expert_idx].to(
                cutlass.Float32
            ) * input_global_scale[scale_expert].to(cutlass.Float32)

        use_k128_bid = (
            self.k128_bid
            and compute_m >= self.k128_bid_min_m
            and is_m128_n64
            and cache_k128_scales
            and not transpose_grouped
        )
        p1_single_fence = bool(
            self.p1_single_fence
            and self.stages == 3
            and preload_slices == 1
            and use_k128_bid
        )
        mma_se = self.mma_side_effects or self.ldsm_warp_fence
        next_stage = preload_stage
        if cutlass.const_expr(use_k128_bid):
            # PF30.9-2C: Selective K128 unroll-by-2 on compute_m >= k128_bid_min_m using
            # native SM120 QMMA bid_a/bid_b in {0, 1} then {2, 3}. Eliminates
            # 25 SHF.R.U32.HI/K64 and 12 shifted scale regs while leaving
            # compute_m < k128_bid_min_m compact for I-cache protection.
            if cutlass.const_expr(p1_single_fence):
                # W32.2-3A: Publish preloaded stage-0 LDGSTS (A[0]+SFA[0]+CSF[0])
                # once before loop; subsequent even-slice LDGSTS + TMA WAR fences
                # are published together at end of k_half==1.
                cute.arch.cp_async_wait_group(0)
                self._compute_sync()
            k128_iter = Int32(0)
            while k128_iter < input_k128_tiles:
                for k_half in cutlass.range_constexpr(2):
                    cur_k64 = (k128_iter << Int32(1)) + Int32(k_half)
                    stage_base = smem_base + stage * Int32(self.stage_bytes)
                    a_base = stage_base + Int32(self.a_offset)
                    sfa_base = stage_base + Int32(self.sfa_offset)
                    gate_b_base = stage_base + Int32(self.gate_b_offset)
                    up_b_base = stage_base + Int32(self.up_b_offset)
                    gate_sfb_base = stage_base + Int32(self.gate_sfb_offset)
                    up_sfb_base = stage_base + Int32(self.up_sfb_offset)

                    next_slice = cur_k64 + Int32(preload_slices)
                    if next_slice < input_k64_tiles:
                        self._stage_slice(
                            packed_a_u32,
                            scale_storage,
                            w13_rp,
                            w13_sfb_rp,
                            token_map,
                            smem_base,
                            tid,
                            source_m_tile,
                            m_half,
                            expert_idx,
                            output_tile,
                            valid_rows,
                            next_slice,
                            input_k128_tiles,
                            intermediate_tiles,
                            packed_w13_tiles,
                            a_row_stride_words,
                            sfa_row_stride_bytes,
                            gate_bounds_smem,
                            stage_m=compute_m,
                            stage_idx=next_stage,
                            mbar_base=mbar_base,
                            l2_policy=l2_policy,
                            k_half_const=(k_half + preload_slices) & 1,
                            hoisted_a_ptrs=hoisted_a_ptrs,
                            hoisted_a_dst0=hoisted_a_dst0,
                            hoisted_sfa_ptr=hoisted_sfa_ptr,
                            hoisted_gate_b_ptr=hoisted_gate_b_ptr,
                            hoisted_up_b_ptr=hoisted_up_b_ptr,
                            hoisted_b_k32_stride_bytes=hoisted_b_k32_stride_bytes,
                            hoisted_gate_sfb_ptr=hoisted_gate_sfb_ptr,
                            hoisted_up_sfb_ptr=hoisted_up_sfb_ptr,
                            hoisted_sfb_k128_stride_bytes=hoisted_sfb_k128_stride_bytes,
                            hoisted_csf_codes_base=hoisted_csf_codes_base,
                            hoisted_gate_csf_codes_base=hoisted_gate_csf_codes_base,
                            hoisted_up_csf_codes_base=hoisted_up_csf_codes_base,
                        )
                    cute.arch.cp_async_commit_group()
                    if cutlass.const_expr(p1_single_fence):
                        if cutlass.const_expr(k_half == 0):
                            # A[2i]+SFA[2i] were already published by pre-loop or prior
                            # end-of-k_half==1 BAR.SYNC; wait only for TMA B[2i].
                            cute.arch.mbarrier_wait(
                                mbar_base + stage, phase=stage_phase
                            )
                        else:
                            # Wait for A[2i+1] (leaving A[2i+2] in flight), TMA B[2i+1],
                            # then publish A[2i+1] (no MEMBAR here; single fence at tail).
                            cute.arch.cp_async_wait_group(1)
                            cute.arch.mbarrier_wait(
                                mbar_base + stage, phase=stage_phase
                            )
                            self._compute_sync()
                    else:
                        cute.arch.cp_async_wait_group(preload_slices)
                        if cutlass.const_expr(self.use_tma_b):
                            cute.arch.mbarrier_wait(
                                mbar_base + stage, phase=stage_phase
                            )
                            # Formal #200 TMA WAR fence: order generic-proxy LDS reads of the
                            # previous stage before barrier allows TMA to overwrite it.
                            cute.arch.fence_view_async_shared()
                        self._compute_sync()

                    if not skip_tail_mma:
                        if cutlass.const_expr(k_half == 0):
                            if cutlass.const_expr(self.csf_inline):
                                if cutlass.const_expr(self.tile_n == 64):
                                    self.csf_reader.decode_compact_1bit_pair_words(
                                        w13_sfb_rp.iterator,
                                        gate_sfb_base,
                                        up_sfb_base,
                                        gate_bounds_smem,
                                        k128_iter,
                                        csf_pair_bases,
                                        (warp_n << Int32(4)) + q,
                                        (output_tile & Int32(1)) << Int32(6),
                                        gate_scale_words,
                                        up_scale_words,
                                        branchless=self.csf_inline_branchless,
                                        compact_patch=self.icache_v2,
                                    )
                                else:
                                    up_bounds_cur = gate_bounds_smem + Int32(
                                        self.csf_reader.compact_1bit_bounds_bytes
                                    )
                                    r0_cur = (warp_n << Int32(5)) + q
                                    self.csf_reader.decode_compact_1bit_words(
                                        w13_sfb_rp.iterator,
                                        gate_sfb_base,
                                        gate_bounds_smem,
                                        k128_iter,
                                        csf_gate_bases,
                                        r0_cur,
                                        gate_scale_words,
                                        row_stride=8,
                                        n_fragments=4,
                                        nr=csf_nr
                                        if cutlass.const_expr(self.n64_tail)
                                        else None,
                                        aligned_v4_codes=True,
                                        hoist_bounds=True,
                                        branchless=self.csf_inline_branchless,
                                        compact_patch=self.icache_v2,
                                    )
                                    self.csf_reader.decode_compact_1bit_words(
                                        w13_sfb_rp.iterator,
                                        up_sfb_base,
                                        up_bounds_cur,
                                        k128_iter,
                                        csf_up_bases,
                                        r0_cur,
                                        up_scale_words,
                                        row_stride=8,
                                        n_fragments=4,
                                        nr=csf_nr
                                        if cutlass.const_expr(self.n64_tail)
                                        else None,
                                        aligned_v4_codes=True,
                                        hoist_bounds=True,
                                        branchless=self.csf_inline_branchless,
                                        compact_patch=self.icache_v2,
                                    )
                            else:
                                for nt in cutlass.range_constexpr(n_fragments):
                                    n8 = warp_n * Int32(n_fragments) + Int32(nt)
                                    scale_offset = (n8 * Int32(8) + q) << Int32(2)
                                    gate_scale_words[nt] = ld_shared_u32(
                                        gate_sfb_base + scale_offset
                                    )
                                    up_scale_words[nt] = ld_shared_u32(
                                        up_sfb_base + scale_offset
                                    )
                            for blk in cutlass.range_constexpr(m_blocks):
                                sf_row = (
                                    warp_row_base
                                    + Int32(blk * 16)
                                    + q
                                    + ((lane & Int32(1)) << Int32(3))
                                )
                                asc[blk] = ld_shared_u32(sfa_base + (sf_row << Int32(2)))

                        for kb in cutlass.range_constexpr(2):
                            bid_val = k_half * 2 + kb
                            u_phys = (Int32(kb * 2) + (c >> Int32(1))) ^ (q >> Int32(1))
                            if cutlass.const_expr(
                                self.tile_n == 64
                                and self.ldmatrix_fused_mma
                                and self.mma_split2x
                            ):
                                # W32-1C: Split 16-out/33-in mma_4x into 2x 8-out/19-in
                                # mma_2x with lazy B-pair unpack (4 live B regs vs 8) +
                                # fenced 2-M-block LDSM double-buffering across kb=0->1.
                                b_off_lo = (
                                    (
                                        (Int32(kb * 2) + (warp_n >> Int32(1)))
                                        * Int32(32)
                                        + b_src_lane_lo
                                    )
                                    << Int32(4)
                                ) + ((warp_n & Int32(1)) << Int32(3))
                                gw0_lo, gw1_lo = ld_shared_v2_u32(
                                    gate_b_base + b_off_lo
                                )
                                gw0_hi, gw1_hi = ld_shared_v2_u32(
                                    gate_b_base + b_off_lo + Int32(32)
                                )
                                uw0_lo, uw1_lo = ld_shared_v2_u32(
                                    up_b_base + b_off_lo
                                )
                                uw0_hi, uw1_hi = ld_shared_v2_u32(
                                    up_b_base + b_off_lo + Int32(32)
                                )
                                gate_raw = (
                                    byte_perm(gw0_lo, gw0_hi, b_prmt_sel),
                                    byte_perm(gw1_lo, gw1_hi, b_prmt_sel),
                                )
                                up_raw = (
                                    byte_perm(uw0_lo, uw0_hi, b_prmt_sel),
                                    byte_perm(uw1_lo, uw1_hi, b_prmt_sel),
                                )
                                ldm_off = (
                                    ldm_off_k0
                                    if cutlass.const_expr(kb == 0)
                                    else (ldm_off_k0 ^ Int32(32))
                                )
                                a_ldm_base = a_base + ldm_off
                                for nt in cutlass.range_constexpr(2):
                                    gb0, gb1 = e2m1x8_to_qmma_e2m1x8(gate_raw[nt])
                                    ub0, ub1 = e2m1x8_to_qmma_e2m1x8(up_raw[nt])
                                    gsfb_nt = gate_scale_words[nt]
                                    usfb_nt = up_scale_words[nt]
                                    for blk_pair in cutlass.range_constexpr(
                                        (m_blocks + 1) // 2
                                    ):
                                        blk0 = blk_pair * 2
                                        blk1 = blk0 + 1
                                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                                            a_ldm_base + Int32(blk0 * 1024)
                                        )
                                        if cutlass.const_expr(blk1 < m_blocks):
                                            b0, b1, b2, b3 = ldmatrix_m8n8x4_b16(
                                                a_ldm_base + Int32(blk1 * 1024)
                                            )
                                        gf0 = gate_acc[blk0][nt]
                                        uf0 = up_acc[blk0][nt]
                                        (
                                            g00, g01, g02, g03,
                                            u00, u01, u02, u03,
                                        ) = mxfp8_mma_m16n8k32_2x_e2m1(
                                            gf0[0], gf0[1], gf0[2], gf0[3],
                                            uf0[0], uf0[1], uf0[2], uf0[3],
                                            a0, a1, a2, a3,
                                            gb0, gb1, ub0, ub1,
                                            asc[blk0],
                                            gsfb_nt, usfb_nt,
                                            bid_a=bid_val,
                                            bid_b=bid_val,
                                            side_effects=mma_se,
                                        )
                                        gf0[0], gf0[1], gf0[2], gf0[3] = g00, g01, g02, g03
                                        uf0[0], uf0[1], uf0[2], uf0[3] = u00, u01, u02, u03
                                        if cutlass.const_expr(blk1 < m_blocks):
                                            gf1 = gate_acc[blk1][nt]
                                            uf1 = up_acc[blk1][nt]
                                            (
                                                g10, g11, g12, g13,
                                                u10, u11, u12, u13,
                                            ) = mxfp8_mma_m16n8k32_2x_e2m1(
                                                gf1[0], gf1[1], gf1[2], gf1[3],
                                                uf1[0], uf1[1], uf1[2], uf1[3],
                                                b0, b1, b2, b3,
                                                gb0, gb1, ub0, ub1,
                                                asc[blk1],
                                                gsfb_nt, usfb_nt,
                                                bid_a=bid_val,
                                                bid_b=bid_val,
                                                side_effects=mma_se,
                                            )
                                            gf1[0], gf1[1], gf1[2], gf1[3] = g10, g11, g12, g13
                                            uf1[0], uf1[1], uf1[2], uf1[3] = u10, u11, u12, u13
                                        if cutlass.const_expr(
                                            self.ldsm_warp_fence
                                            and (
                                                (m_blocks >= 4 and blk1 + 1 < m_blocks)
                                                or (
                                                    m_blocks >= 3
                                                    and blk1 + 1 >= m_blocks
                                                    and (nt == 0 or kb == 0)
                                                )
                                            )
                                        ):
                                            w4a8_warp_sched_fence()
                            else:
                                b_words_per_warp = self.tile_n // 32
                                gate_b0 = cute.make_rmem_tensor((b_words_per_warp,), Uint32)
                                gate_b1 = cute.make_rmem_tensor((b_words_per_warp,), Uint32)
                                up_b0 = cute.make_rmem_tensor((b_words_per_warp,), Uint32)
                                up_b1 = cute.make_rmem_tensor((b_words_per_warp,), Uint32)
                                if cutlass.const_expr(self.tile_n == 64):
                                    if cutlass.const_expr(self.ldmatrix_fused_mma):
                                        b_off_lo = (
                                            (
                                                (Int32(kb * 2) + (warp_n >> Int32(1)))
                                                * Int32(32)
                                                + b_src_lane_lo
                                            )
                                            << Int32(4)
                                        ) + ((warp_n & Int32(1)) << Int32(3))
                                        gw0_lo, gw1_lo = ld_shared_v2_u32(
                                            gate_b_base + b_off_lo
                                        )
                                        gw0_hi, gw1_hi = ld_shared_v2_u32(
                                            gate_b_base + b_off_lo + Int32(32)
                                        )
                                        uw0_lo, uw1_lo = ld_shared_v2_u32(
                                            up_b_base + b_off_lo
                                        )
                                        uw0_hi, uw1_hi = ld_shared_v2_u32(
                                            up_b_base + b_off_lo + Int32(32)
                                        )
                                        gw0 = byte_perm(gw0_lo, gw0_hi, b_prmt_sel)
                                        gw1 = byte_perm(gw1_lo, gw1_hi, b_prmt_sel)
                                        uw0 = byte_perm(uw0_lo, uw0_hi, b_prmt_sel)
                                        uw1 = byte_perm(uw1_lo, uw1_hi, b_prmt_sel)
                                    else:
                                        b_off = (
                                            (
                                                (Int32(kb * 2) + (warp_n >> Int32(1)))
                                                * Int32(32)
                                                + lane
                                            )
                                            << Int32(4)
                                        ) + ((warp_n & Int32(1)) << Int32(3))
                                        gw0, gw1 = ld_shared_v2_u32(gate_b_base + b_off)
                                        uw0, uw1 = ld_shared_v2_u32(up_b_base + b_off)
                                    gate_b0[0], gate_b1[0] = e2m1x8_to_qmma_e2m1x8(gw0)
                                    gate_b0[1], gate_b1[1] = e2m1x8_to_qmma_e2m1x8(gw1)
                                    up_b0[0], up_b1[0] = e2m1x8_to_qmma_e2m1x8(uw0)
                                    up_b0[1], up_b1[1] = e2m1x8_to_qmma_e2m1x8(uw1)
                                else:
                                    if cutlass.const_expr(self.ldmatrix_fused_mma):
                                        b_off_lo = (
                                            (
                                                (Int32(kb * 4) + warp_n) * Int32(32)
                                                + b_src_lane_lo
                                            )
                                            << Int32(4)
                                        )
                                        gw0_lo, gw1_lo, gw2_lo, gw3_lo = ld_shared_v4_u32(
                                            gate_b_base + b_off_lo
                                        )
                                        gw0_hi, gw1_hi, gw2_hi, gw3_hi = ld_shared_v4_u32(
                                            gate_b_base + b_off_lo + Int32(32)
                                        )
                                        uw0_lo, uw1_lo, uw2_lo, uw3_lo = ld_shared_v4_u32(
                                            up_b_base + b_off_lo
                                        )
                                        uw0_hi, uw1_hi, uw2_hi, uw3_hi = ld_shared_v4_u32(
                                            up_b_base + b_off_lo + Int32(32)
                                        )
                                        gw0 = byte_perm(gw0_lo, gw0_hi, b_prmt_sel)
                                        gw1 = byte_perm(gw1_lo, gw1_hi, b_prmt_sel)
                                        gw2 = byte_perm(gw2_lo, gw2_hi, b_prmt_sel)
                                        gw3 = byte_perm(gw3_lo, gw3_hi, b_prmt_sel)
                                        uw0 = byte_perm(uw0_lo, uw0_hi, b_prmt_sel)
                                        uw1 = byte_perm(uw1_lo, uw1_hi, b_prmt_sel)
                                        uw2 = byte_perm(uw2_lo, uw2_hi, b_prmt_sel)
                                        uw3 = byte_perm(uw3_lo, uw3_hi, b_prmt_sel)
                                    else:
                                        gw0, gw1, gw2, gw3 = ld_shared_v4_u32(
                                            gate_b_base
                                            + (
                                                ((Int32(kb * 4) + warp_n) * Int32(32) + lane)
                                                << Int32(4)
                                            )
                                        )
                                        uw0, uw1, uw2, uw3 = ld_shared_v4_u32(
                                            up_b_base
                                            + (
                                                ((Int32(kb * 4) + warp_n) * Int32(32) + lane)
                                                << Int32(4)
                                            )
                                        )
                                    gate_words = cute.make_rmem_tensor((4,), Uint32)
                                    up_words = cute.make_rmem_tensor((4,), Uint32)
                                    gate_words[0] = gw0
                                    gate_words[1] = gw1
                                    gate_words[2] = gw2
                                    gate_words[3] = gw3
                                    up_words[0] = uw0
                                    up_words[1] = uw1
                                    up_words[2] = uw2
                                    up_words[3] = uw3
                                    for nt in cutlass.range_constexpr(b_words_per_warp):
                                        gate_b0[nt], gate_b1[nt] = e2m1x8_to_qmma_e2m1x8(
                                            gate_words[nt]
                                        )
                                        up_b0[nt], up_b1[nt] = e2m1x8_to_qmma_e2m1x8(
                                            up_words[nt]
                                        )

                                if cutlass.const_expr(self.ldmatrix_fused_mma):
                                    ldm_off = (
                                        ldm_off_k0
                                        if cutlass.const_expr(kb == 0)
                                        else (ldm_off_k0 ^ Int32(32))
                                    )
                                    a_ldm_base = a_base + ldm_off
                                    if cutlass.const_expr(
                                        self.fused_ldsm_mma4x
                                        and self.ldsm_pingpong
                                        and m_blocks >= 4
                                    ):
                                        # W32.1-1A: Fused LDSM(blk+1) inside 4-MMA inline asm
                                        # prevents ptxas hoisting 7 LDSMs before Q0 (32 -> 8 live A regs).
                                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(a_ldm_base)
                                        for blk in cutlass.range_constexpr(m_blocks):
                                            for nt_pair in cutlass.range_constexpr(
                                                n_fragments // 2
                                            ):
                                                nt0 = nt_pair * 2
                                                nt1 = nt0 + 1
                                                gf0 = gate_acc[blk][nt0]
                                                uf0 = up_acc[blk][nt0]
                                                gf1 = gate_acc[blk][nt1]
                                                uf1 = up_acc[blk][nt1]
                                                if cutlass.const_expr(
                                                    blk + 1 < m_blocks and nt_pair == 0
                                                ):
                                                    (
                                                        g00, g01, g02, g03,
                                                        u00, u01, u02, u03,
                                                        g10, g11, g12, g13,
                                                        u10, u11, u12, u13,
                                                        na0, na1, na2, na3,
                                                    ) = mxfp8_mma_m16n16k32_gate_up_e2m1_with_ldsm(
                                                        gf0[0], gf0[1], gf0[2], gf0[3],
                                                        uf0[0], uf0[1], uf0[2], uf0[3],
                                                        gf1[0], gf1[1], gf1[2], gf1[3],
                                                        uf1[0], uf1[1], uf1[2], uf1[3],
                                                        a0, a1, a2, a3,
                                                        gate_b0[nt0], gate_b1[nt0],
                                                        up_b0[nt0], up_b1[nt0],
                                                        gate_b0[nt1], gate_b1[nt1],
                                                        up_b0[nt1], up_b1[nt1],
                                                        asc[blk],
                                                        gate_scale_words[nt0], up_scale_words[nt0],
                                                        gate_scale_words[nt1], up_scale_words[nt1],
                                                        a_ldm_base + Int32((blk + 1) * 1024),
                                                        bid_a=bid_val,
                                                        bid_b=bid_val,
                                                    )
                                                else:
                                                    (
                                                        g00, g01, g02, g03,
                                                        u00, u01, u02, u03,
                                                        g10, g11, g12, g13,
                                                        u10, u11, u12, u13,
                                                    ) = mxfp8_mma_m16n16k32_gate_up_e2m1(
                                                        gf0[0], gf0[1], gf0[2], gf0[3],
                                                        uf0[0], uf0[1], uf0[2], uf0[3],
                                                        gf1[0], gf1[1], gf1[2], gf1[3],
                                                        uf1[0], uf1[1], uf1[2], uf1[3],
                                                        a0, a1, a2, a3,
                                                        gate_b0[nt0], gate_b1[nt0],
                                                        up_b0[nt0], up_b1[nt0],
                                                        gate_b0[nt1], gate_b1[nt1],
                                                        up_b0[nt1], up_b1[nt1],
                                                        asc[blk],
                                                        gate_scale_words[nt0], up_scale_words[nt0],
                                                        gate_scale_words[nt1], up_scale_words[nt1],
                                                        bid_a=bid_val,
                                                        bid_b=bid_val,
                                                        side_effects=mma_se,
                                                    )
                                                gf0[0], gf0[1], gf0[2], gf0[3] = g00, g01, g02, g03
                                                uf0[0], uf0[1], uf0[2], uf0[3] = u00, u01, u02, u03
                                                gf1[0], gf1[1], gf1[2], gf1[3] = g10, g11, g12, g13
                                                uf1[0], uf1[1], uf1[2], uf1[3] = u10, u11, u12, u13
                                            if cutlass.const_expr(blk + 1 < m_blocks):
                                                a0, a1, a2, a3 = na0, na1, na2, na3
                                    elif cutlass.const_expr(
                                        self.ldsm_pingpong and m_blocks == 8
                                    ):
                                        if cutlass.const_expr(
                                            self.p1_break_mov_storm == 1
                                        ):
                                            # W32.2-3A (mode=1): Two 4-M-block ping-pong halves
                                            # with single halfway scheduling fence at blk == 3
                                            # (caps live hoisted A regs 32 -> 16).
                                            for half_c in cutlass.range_constexpr(2):
                                                base_b = half_c * 4
                                                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                                                    a_ldm_base + Int32(base_b * 1024)
                                                )
                                                for b in cutlass.range_constexpr(4):
                                                    blk = base_b + b
                                                    if cutlass.const_expr(b + 1 < 4):
                                                        na0, na1, na2, na3 = (
                                                            ldmatrix_m8n8x4_b16(
                                                                a_ldm_base
                                                                + Int32((blk + 1) * 1024)
                                                            )
                                                        )
                                                    for nt_pair in cutlass.range_constexpr(
                                                        n_fragments // 2
                                                    ):
                                                        nt0 = nt_pair * 2
                                                        nt1 = nt0 + 1
                                                        gf0 = gate_acc[blk][nt0]
                                                        uf0 = up_acc[blk][nt0]
                                                        gf1 = gate_acc[blk][nt1]
                                                        uf1 = up_acc[blk][nt1]
                                                        (
                                                            g00, g01, g02, g03,
                                                            u00, u01, u02, u03,
                                                            g10, g11, g12, g13,
                                                            u10, u11, u12, u13,
                                                        ) = mxfp8_mma_m16n16k32_gate_up_e2m1(
                                                            gf0[0], gf0[1], gf0[2], gf0[3],
                                                            uf0[0], uf0[1], uf0[2], uf0[3],
                                                            gf1[0], gf1[1], gf1[2], gf1[3],
                                                            uf1[0], uf1[1], uf1[2], uf1[3],
                                                            a0, a1, a2, a3,
                                                            gate_b0[nt0], gate_b1[nt0],
                                                            up_b0[nt0], up_b1[nt0],
                                                            gate_b0[nt1], gate_b1[nt1],
                                                            up_b0[nt1], up_b1[nt1],
                                                            asc[blk],
                                                            gate_scale_words[nt0],
                                                            up_scale_words[nt0],
                                                            gate_scale_words[nt1],
                                                            up_scale_words[nt1],
                                                            bid_a=bid_val,
                                                            bid_b=bid_val,
                                                            side_effects=mma_se,
                                                        )
                                                        gf0[0], gf0[1], gf0[2], gf0[3] = g00, g01, g02, g03
                                                        uf0[0], uf0[1], uf0[2], uf0[3] = u00, u01, u02, u03
                                                        gf1[0], gf1[1], gf1[2], gf1[3] = g10, g11, g12, g13
                                                        uf1[0], uf1[1], uf1[2], uf1[3] = u10, u11, u12, u13
                                                    if cutlass.const_expr(b + 1 < 4):
                                                        a0, a1, a2, a3 = na0, na1, na2, na3
                                                if cutlass.const_expr(half_c == 0):
                                                    w4a8_warp_sched_fence()
                                        elif cutlass.const_expr(
                                            self.p1_break_mov_storm == 2
                                        ):
                                            # W32.2-3A (mode=2): 2-iteration unroll=1 loop over
                                            # 4-M-block halves (0 WARPSYNC, caps live A <= 16, STACK == 0 B).
                                            for half in cutlass.range(2, unroll=1):
                                                a_half_base = a_ldm_base + (
                                                    half << Int32(12)
                                                )
                                                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                                                    a_half_base
                                                )
                                                if half == Int32(0):
                                                    for b in cutlass.range_constexpr(4):
                                                        if cutlass.const_expr(b + 1 < 4):
                                                            na0, na1, na2, na3 = (
                                                                ldmatrix_m8n8x4_b16(
                                                                    a_half_base
                                                                    + Int32((b + 1) * 1024)
                                                                )
                                                            )
                                                        for nt_pair in cutlass.range_constexpr(
                                                            n_fragments // 2
                                                        ):
                                                            nt0 = nt_pair * 2
                                                            nt1 = nt0 + 1
                                                            gf0 = gate_acc[b][nt0]
                                                            uf0 = up_acc[b][nt0]
                                                            gf1 = gate_acc[b][nt1]
                                                            uf1 = up_acc[b][nt1]
                                                            (
                                                                g00, g01, g02, g03,
                                                                u00, u01, u02, u03,
                                                                g10, g11, g12, g13,
                                                                u10, u11, u12, u13,
                                                            ) = mxfp8_mma_m16n16k32_gate_up_e2m1(
                                                                gf0[0], gf0[1], gf0[2], gf0[3],
                                                                uf0[0], uf0[1], uf0[2], uf0[3],
                                                                gf1[0], gf1[1], gf1[2], gf1[3],
                                                                uf1[0], uf1[1], uf1[2], uf1[3],
                                                                a0, a1, a2, a3,
                                                                gate_b0[nt0], gate_b1[nt0],
                                                                up_b0[nt0], up_b1[nt0],
                                                                gate_b0[nt1], gate_b1[nt1],
                                                                up_b0[nt1], up_b1[nt1],
                                                                asc[b],
                                                                gate_scale_words[nt0],
                                                                up_scale_words[nt0],
                                                                gate_scale_words[nt1],
                                                                up_scale_words[nt1],
                                                                bid_a=bid_val,
                                                                bid_b=bid_val,
                                                                side_effects=mma_se,
                                                            )
                                                            gf0[0], gf0[1], gf0[2], gf0[3] = g00, g01, g02, g03
                                                            uf0[0], uf0[1], uf0[2], uf0[3] = u00, u01, u02, u03
                                                            gf1[0], gf1[1], gf1[2], gf1[3] = g10, g11, g12, g13
                                                            uf1[0], uf1[1], uf1[2], uf1[3] = u10, u11, u12, u13
                                                        if cutlass.const_expr(b + 1 < 4):
                                                            a0, a1, a2, a3 = na0, na1, na2, na3
                                                else:
                                                    for b in cutlass.range_constexpr(4):
                                                        blk = b + 4
                                                        if cutlass.const_expr(b + 1 < 4):
                                                            na0, na1, na2, na3 = (
                                                                ldmatrix_m8n8x4_b16(
                                                                    a_half_base
                                                                    + Int32((b + 1) * 1024)
                                                                )
                                                            )
                                                        for nt_pair in cutlass.range_constexpr(
                                                            n_fragments // 2
                                                        ):
                                                            nt0 = nt_pair * 2
                                                            nt1 = nt0 + 1
                                                            gf0 = gate_acc[blk][nt0]
                                                            uf0 = up_acc[blk][nt0]
                                                            gf1 = gate_acc[blk][nt1]
                                                            uf1 = up_acc[blk][nt1]
                                                            (
                                                                g00, g01, g02, g03,
                                                                u00, u01, u02, u03,
                                                                g10, g11, g12, g13,
                                                                u10, u11, u12, u13,
                                                            ) = mxfp8_mma_m16n16k32_gate_up_e2m1(
                                                                gf0[0], gf0[1], gf0[2], gf0[3],
                                                                uf0[0], uf0[1], uf0[2], uf0[3],
                                                                gf1[0], gf1[1], gf1[2], gf1[3],
                                                                uf1[0], uf1[1], uf1[2], uf1[3],
                                                                a0, a1, a2, a3,
                                                                gate_b0[nt0], gate_b1[nt0],
                                                                up_b0[nt0], up_b1[nt0],
                                                                gate_b0[nt1], gate_b1[nt1],
                                                                up_b0[nt1], up_b1[nt1],
                                                                asc[blk],
                                                                gate_scale_words[nt0],
                                                                up_scale_words[nt0],
                                                                gate_scale_words[nt1],
                                                                up_scale_words[nt1],
                                                                bid_a=bid_val,
                                                                bid_b=bid_val,
                                                                side_effects=mma_se,
                                                            )
                                                            gf0[0], gf0[1], gf0[2], gf0[3] = g00, g01, g02, g03
                                                            uf0[0], uf0[1], uf0[2], uf0[3] = u00, u01, u02, u03
                                                            gf1[0], gf1[1], gf1[2], gf1[3] = g10, g11, g12, g13
                                                            uf1[0], uf1[1], uf1[2], uf1[3] = u10, u11, u12, u13
                                                        if cutlass.const_expr(b + 1 < 4):
                                                            a0, a1, a2, a3 = na0, na1, na2, na3
                                        else:
                                            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                                                a_ldm_base
                                            )
                                            for blk in cutlass.range_constexpr(m_blocks):
                                                if cutlass.const_expr(blk + 1 < m_blocks):
                                                    na0, na1, na2, na3 = (
                                                        ldmatrix_m8n8x4_b16(
                                                            a_ldm_base
                                                            + Int32((blk + 1) * 1024)
                                                        )
                                                    )
                                                for nt_pair in cutlass.range_constexpr(
                                                    n_fragments // 2
                                                ):
                                                    nt0 = nt_pair * 2
                                                    nt1 = nt0 + 1
                                                    gf0 = gate_acc[blk][nt0]
                                                    uf0 = up_acc[blk][nt0]
                                                    gf1 = gate_acc[blk][nt1]
                                                    uf1 = up_acc[blk][nt1]
                                                    (
                                                        g00, g01, g02, g03,
                                                        u00, u01, u02, u03,
                                                        g10, g11, g12, g13,
                                                        u10, u11, u12, u13,
                                                    ) = mxfp8_mma_m16n16k32_gate_up_e2m1(
                                                        gf0[0], gf0[1], gf0[2], gf0[3],
                                                        uf0[0], uf0[1], uf0[2], uf0[3],
                                                        gf1[0], gf1[1], gf1[2], gf1[3],
                                                        uf1[0], uf1[1], uf1[2], uf1[3],
                                                        a0, a1, a2, a3,
                                                        gate_b0[nt0], gate_b1[nt0],
                                                        up_b0[nt0], up_b1[nt0],
                                                        gate_b0[nt1], gate_b1[nt1],
                                                        up_b0[nt1], up_b1[nt1],
                                                        asc[blk],
                                                        gate_scale_words[nt0],
                                                        up_scale_words[nt0],
                                                        gate_scale_words[nt1],
                                                        up_scale_words[nt1],
                                                        bid_a=bid_val,
                                                        bid_b=bid_val,
                                                        side_effects=mma_se,
                                                    )
                                                    gf0[0], gf0[1], gf0[2], gf0[3] = g00, g01, g02, g03
                                                    uf0[0], uf0[1], uf0[2], uf0[3] = u00, u01, u02, u03
                                                    gf1[0], gf1[1], gf1[2], gf1[3] = g10, g11, g12, g13
                                                    uf1[0], uf1[1], uf1[2], uf1[3] = u10, u11, u12, u13
                                                if cutlass.const_expr(blk + 1 < m_blocks):
                                                    a0, a1, a2, a3 = na0, na1, na2, na3
                                    else:
                                        for blk in cutlass.range_constexpr(m_blocks):
                                            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                                                a_ldm_base + Int32(blk * 1024)
                                            )
                                            for nt_pair in cutlass.range_constexpr(
                                                n_fragments // 2
                                            ):
                                                nt0 = nt_pair * 2
                                                nt1 = nt0 + 1
                                                gf0 = gate_acc[blk][nt0]
                                                uf0 = up_acc[blk][nt0]
                                                gf1 = gate_acc[blk][nt1]
                                                uf1 = up_acc[blk][nt1]
                                                (
                                                    g00, g01, g02, g03,
                                                    u00, u01, u02, u03,
                                                    g10, g11, g12, g13,
                                                    u10, u11, u12, u13,
                                                ) = mxfp8_mma_m16n16k32_gate_up_e2m1(
                                                    gf0[0], gf0[1], gf0[2], gf0[3],
                                                    uf0[0], uf0[1], uf0[2], uf0[3],
                                                    gf1[0], gf1[1], gf1[2], gf1[3],
                                                    uf1[0], uf1[1], uf1[2], uf1[3],
                                                    a0, a1, a2, a3,
                                                    gate_b0[nt0], gate_b1[nt0],
                                                    up_b0[nt0], up_b1[nt0],
                                                    gate_b0[nt1], gate_b1[nt1],
                                                    up_b0[nt1], up_b1[nt1],
                                                    asc[blk],
                                                    gate_scale_words[nt0], up_scale_words[nt0],
                                                    gate_scale_words[nt1], up_scale_words[nt1],
                                                    bid_a=bid_val,
                                                    bid_b=bid_val,
                                                    side_effects=mma_se,
                                                )
                                                gf0[0], gf0[1], gf0[2], gf0[3] = g00, g01, g02, g03
                                                uf0[0], uf0[1], uf0[2], uf0[3] = u00, u01, u02, u03
                                                gf1[0], gf1[1], gf1[2], gf1[3] = g10, g11, g12, g13
                                                uf1[0], uf1[1], uf1[2], uf1[3] = u10, u11, u12, u13
                                            if cutlass.const_expr(
                                                self.ldsm_warp_fence
                                                and m_blocks >= 4
                                                and (blk & 1) == 1
                                                and (blk + 1 < m_blocks or kb == 0)
                                            ):
                                                w4a8_warp_sched_fence()
                                else:
                                    for blk in cutlass.range_constexpr(m_blocks):
                                        a_lo = (
                                            a_base
                                            + (warp_row_base + Int32(blk * 16)) * Int32(64)
                                            + (q << Int32(6))
                                            + (u_phys << Int32(4))
                                            + ((c & Int32(1)) << Int32(3))
                                        )
                                        a0, a2 = ld_shared_v2_u32(a_lo)
                                        a1, a3 = ld_shared_v2_u32(a_lo + Int32(8 * 64))
                                        for nt in cutlass.range_constexpr(n_fragments):
                                            gate_fragment = gate_acc[blk][nt]
                                            g0, g1, g2, g3 = mxfp8_mma_m16n8k32_f32_e2m1(
                                                gate_fragment[0],
                                                gate_fragment[1],
                                                gate_fragment[2],
                                                gate_fragment[3],
                                                a0,
                                                a1,
                                                a2,
                                                a3,
                                                gate_b0[nt],
                                                gate_b1[nt],
                                                asc[blk],
                                                gate_scale_words[nt],
                                                bid_a=bid_val,
                                                bid_b=bid_val,
                                            )
                                            gate_fragment[0] = g0
                                            gate_fragment[1] = g1
                                            gate_fragment[2] = g2
                                            gate_fragment[3] = g3
                                            up_fragment = up_acc[blk][nt]
                                            u0, u1, u2, u3 = mxfp8_mma_m16n8k32_f32_e2m1(
                                                up_fragment[0],
                                                up_fragment[1],
                                                up_fragment[2],
                                                up_fragment[3],
                                                a0,
                                                a1,
                                                a2,
                                                a3,
                                                up_b0[nt],
                                                up_b1[nt],
                                                asc[blk],
                                                up_scale_words[nt],
                                                bid_a=bid_val,
                                                bid_b=bid_val,
                                            )
                                            up_fragment[0] = u0
                                            up_fragment[1] = u1
                                            up_fragment[2] = u2
                                            up_fragment[3] = u3

                    if cutlass.const_expr(p1_single_fence and k_half == 1):
                        # W32.2-3A: Single Formal #200 TMA WAR fence per K128 + publish
                        # next even slice's A+SFA+CSF LDGSTS before BAR.SYNC.
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.fence_view_async_shared()
                        self._compute_sync()
                    elif cutlass.const_expr(not no_tail_barrier):
                        if cutlass.const_expr(self.use_tma_b):
                            cute.arch.fence_view_async_shared()
                        cute.arch.sync_threads()
                    stage += Int32(1)
                    if stage == Int32(self.stages):
                        stage = Int32(0)
                        stage_phase = stage_phase ^ Int32(1)
                    next_stage += Int32(1)
                    if next_stage == Int32(self.stages):
                        next_stage = Int32(0)
                k128_iter += Int32(1)
        else:
            k64_slice = Int32(0)
            while k64_slice < input_k64_tiles:
                stage_base = smem_base + stage * Int32(self.stage_bytes)
                a_base = stage_base + Int32(self.a_offset)
                sfa_base = stage_base + Int32(self.sfa_offset)
                gate_b_base = stage_base + Int32(self.gate_b_offset)
                up_b_base = stage_base + Int32(self.up_b_offset)
                gate_sfb_base = stage_base + Int32(self.gate_sfb_offset)
                up_sfb_base = stage_base + Int32(self.up_sfb_offset)

                next_slice = k64_slice + Int32(preload_slices)
                if next_slice < input_k64_tiles:
                    self._stage_slice(
                        packed_a_u32,
                        scale_storage,
                        w13_rp,
                        w13_sfb_rp,
                        token_map,
                        smem_base,
                        tid,
                        source_m_tile,
                        m_half,
                        expert_idx,
                        output_tile,
                        valid_rows,
                        next_slice,
                        input_k128_tiles,
                        intermediate_tiles,
                        packed_w13_tiles,
                        a_row_stride_words,
                        sfa_row_stride_bytes,
                        gate_bounds_smem,
                        stage_m=compute_m,
                        stage_idx=next_stage,
                        mbar_base=mbar_base,
                        l2_policy=l2_policy,
                        hoisted_a_ptrs=hoisted_a_ptrs,
                        hoisted_a_dst0=hoisted_a_dst0,
                        hoisted_sfa_ptr=hoisted_sfa_ptr,
                        hoisted_gate_b_ptr=hoisted_gate_b_ptr,
                        hoisted_up_b_ptr=hoisted_up_b_ptr,
                        hoisted_b_k32_stride_bytes=hoisted_b_k32_stride_bytes,
                        hoisted_gate_sfb_ptr=hoisted_gate_sfb_ptr,
                        hoisted_up_sfb_ptr=hoisted_up_sfb_ptr,
                        hoisted_sfb_k128_stride_bytes=hoisted_sfb_k128_stride_bytes,
                        hoisted_csf_codes_base=hoisted_csf_codes_base,
                        hoisted_gate_csf_codes_base=hoisted_gate_csf_codes_base,
                        hoisted_up_csf_codes_base=hoisted_up_csf_codes_base,
                    )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(preload_slices)
                if cutlass.const_expr(self.use_tma_b):
                    cute.arch.mbarrier_wait(mbar_base + stage, phase=stage_phase)
                    # Formal #200 TMA WAR fence: order generic-proxy LDS reads of the
                    # previous stage before barrier allows TMA to overwrite it.
                    cute.arch.fence_view_async_shared()
                self._compute_sync()

                scale_shift = Uint32(k64_slice & Int32(1)) * Uint32(16)
                if not skip_tail_mma:
                    if cutlass.const_expr(cache_sfb):
                        if k64_slice & Int32(1) == Int32(0):
                            if cutlass.const_expr(self.csf_inline):
                                k128_slice_cur = k64_slice >> Int32(1)
                                if cutlass.const_expr(self.tile_n == 64):
                                    self.csf_reader.decode_compact_1bit_pair_words(
                                        w13_sfb_rp.iterator,
                                        gate_sfb_base,
                                        up_sfb_base,
                                        gate_bounds_smem,
                                        k128_slice_cur,
                                        csf_pair_bases,
                                        (warp_n << Int32(4)) + q,
                                        (output_tile & Int32(1)) << Int32(6),
                                        gate_scale_words,
                                        up_scale_words,
                                        branchless=self.csf_inline_branchless,
                                        compact_patch=self.icache_v2,
                                    )
                                elif cutlass.const_expr(transpose_grouped):
                                    up_bounds_cur = gate_bounds_smem + Int32(
                                        self.csf_reader.compact_1bit_bounds_bytes
                                    )
                                    r0_cur = (
                                        warp_n * Int32(4) + (lane & Int32(1))
                                    ) * Int32(8) + q
                                    self.csf_reader.decode_compact_1bit_words(
                                        w13_sfb_rp.iterator,
                                        gate_sfb_base,
                                        gate_bounds_smem,
                                        k128_slice_cur,
                                        csf_pair_bases,
                                        r0_cur,
                                        gate_scale_words,
                                        row_stride=16,
                                        n_fragments=2,
                                        nr=csf_nr
                                        if cutlass.const_expr(self.n64_tail)
                                        else None,
                                        base_byte_offset=0,
                                        hoist_bounds=False,
                                    )
                                    self.csf_reader.decode_compact_1bit_words(
                                        w13_sfb_rp.iterator,
                                        up_sfb_base,
                                        up_bounds_cur,
                                        k128_slice_cur,
                                        csf_pair_bases,
                                        r0_cur,
                                        up_scale_words,
                                        row_stride=16,
                                        n_fragments=2,
                                        nr=csf_nr
                                        if cutlass.const_expr(self.n64_tail)
                                        else None,
                                        base_byte_offset=2,
                                        hoist_bounds=False,
                                    )
                                else:
                                    up_bounds_cur = gate_bounds_smem + Int32(
                                        self.csf_reader.compact_1bit_bounds_bytes
                                    )
                                    r0_cur = (warp_n << Int32(5)) + q
                                    self.csf_reader.decode_compact_1bit_words(
                                        w13_sfb_rp.iterator,
                                        gate_sfb_base,
                                        gate_bounds_smem,
                                        k128_slice_cur,
                                        csf_gate_bases,
                                        r0_cur,
                                        gate_scale_words,
                                        row_stride=8,
                                        n_fragments=4,
                                        nr=csf_nr
                                        if cutlass.const_expr(self.n64_tail)
                                        else None,
                                        aligned_v4_codes=True,
                                        hoist_bounds=self.tile_m != 16,
                                        branchless=self.csf_inline_branchless,
                                    )
                                    self.csf_reader.decode_compact_1bit_words(
                                        w13_sfb_rp.iterator,
                                        up_sfb_base,
                                        up_bounds_cur,
                                        k128_slice_cur,
                                        csf_up_bases,
                                        r0_cur,
                                        up_scale_words,
                                        row_stride=8,
                                        n_fragments=4,
                                        nr=csf_nr
                                        if cutlass.const_expr(self.n64_tail)
                                        else None,
                                        aligned_v4_codes=True,
                                        hoist_bounds=self.tile_m != 16,
                                        branchless=self.csf_inline_branchless,
                                    )
                            else:
                                # One native K128 word serves both K64 pipeline epochs.
                                for nt in cutlass.range_constexpr(n_fragments):
                                    n8 = warp_n * Int32(n_fragments) + Int32(nt)
                                    if cutlass.const_expr(transpose_grouped):
                                        n8 = (
                                            warp_n * Int32(4)
                                            + Int32(nt * 2)
                                            + (lane & Int32(1))
                                        )
                                    scale_offset = (n8 * Int32(8) + q) << Int32(2)
                                    gate_scale_words[nt] = ld_shared_u32(
                                        gate_sfb_base + scale_offset
                                    )
                                    up_scale_words[nt] = ld_shared_u32(
                                        up_sfb_base + scale_offset
                                    )
                    if cutlass.const_expr(cache_k128_scales):
                        if k64_slice & Int32(1) == Int32(0):
                            for blk in cutlass.range_constexpr(m_blocks):
                                sf_row = (
                                    warp_row_base
                                    + Int32(blk * 16)
                                    + q
                                    + ((lane & Int32(1)) << Int32(3))
                                )
                                asc[blk] = ld_shared_u32(sfa_base + (sf_row << Int32(2)))
                    else:
                        for blk in cutlass.range_constexpr(m_blocks):
                            sf_row = (
                                warp_row_base
                                + Int32(blk * 16)
                                + q
                                + ((lane & Int32(1)) << Int32(3))
                            )
                            if cutlass.const_expr(transpose_grouped):
                                sf_row = q
                            asc[blk] = (
                                ld_shared_u32(sfa_base + (sf_row << Int32(2)))
                                >> scale_shift
                            )

                    for kb in cutlass.range_constexpr(2):
                        u_phys = (
                            (Int32(kb * 2) + (c >> Int32(1))) ^ (q >> Int32(1))
                            if cutlass.const_expr(self.a_row_stride == 64)
                            else ((Int32(kb * 2) + (c >> Int32(1))) ^ q)
                        )
                        b_words_per_warp = self.tile_n // 32
                        gate_b0 = cute.make_rmem_tensor((b_words_per_warp,), Uint32)
                        gate_b1 = cute.make_rmem_tensor((b_words_per_warp,), Uint32)
                        up_b0 = cute.make_rmem_tensor((b_words_per_warp,), Uint32)
                        up_b1 = cute.make_rmem_tensor((b_words_per_warp,), Uint32)
                        if cutlass.const_expr(self.w4a8_trellis):
                            for th in cutlass.range_constexpr(2):
                                tr_n16 = warp_n * Int32(2) + Int32(th)
                                tr_b0 = (Int32(kb * 16) + tr_n16) * Int32(
                                    8 * self.trellis_bits
                                )
                                g_lo0, g_lo1, g_hi0, g_hi1 = _w4a8_trellis_pair_words_both(
                                    gate_b_base,
                                    lane,
                                    tr_b0,
                                    tr_b0 + Int32(64 * self.trellis_bits),
                                    tr_ia,
                                    tr_ib,
                                    tr_s2,
                                    self.trellis_bits,
                                    trellis_lut_addr,
                                    not self.trellis_direct_lut,
                                    self.trellis_direct_lut,
                                )
                                gate_b0[th * 2] = g_lo0
                                gate_b1[th * 2] = g_lo1
                                gate_b0[th * 2 + 1] = g_hi0
                                gate_b1[th * 2 + 1] = g_hi1
                                u_lo0, u_lo1, u_hi0, u_hi1 = _w4a8_trellis_pair_words_both(
                                    up_b_base,
                                    lane,
                                    tr_b0,
                                    tr_b0 + Int32(64 * self.trellis_bits),
                                    tr_ia,
                                    tr_ib,
                                    tr_s2,
                                    self.trellis_bits,
                                    trellis_lut_addr,
                                    not self.trellis_direct_lut,
                                    self.trellis_direct_lut,
                                )
                                up_b0[th * 2] = u_lo0
                                up_b1[th * 2] = u_lo1
                                up_b0[th * 2 + 1] = u_hi0
                                up_b1[th * 2 + 1] = u_hi1
                        elif cutlass.const_expr(self.tile_n == 64):
                            if cutlass.const_expr(self.ldmatrix_fused_mma):
                                b_off_lo = (
                                    (
                                        (Int32(kb * 2) + (warp_n >> Int32(1))) * Int32(32)
                                        + b_src_lane_lo
                                    )
                                    << Int32(4)
                                ) + ((warp_n & Int32(1)) << Int32(3))
                                gw0_lo, gw1_lo = ld_shared_v2_u32(gate_b_base + b_off_lo)
                                gw0_hi, gw1_hi = ld_shared_v2_u32(
                                    gate_b_base + b_off_lo + Int32(32)
                                )
                                uw0_lo, uw1_lo = ld_shared_v2_u32(up_b_base + b_off_lo)
                                uw0_hi, uw1_hi = ld_shared_v2_u32(
                                    up_b_base + b_off_lo + Int32(32)
                                )
                                gw0 = byte_perm(gw0_lo, gw0_hi, b_prmt_sel)
                                gw1 = byte_perm(gw1_lo, gw1_hi, b_prmt_sel)
                                uw0 = byte_perm(uw0_lo, uw0_hi, b_prmt_sel)
                                uw1 = byte_perm(uw1_lo, uw1_hi, b_prmt_sel)
                            else:
                                b_off = (
                                    (
                                        (Int32(kb * 2) + (warp_n >> Int32(1))) * Int32(32)
                                        + lane
                                    )
                                    << Int32(4)
                                ) + ((warp_n & Int32(1)) << Int32(3))
                                gw0, gw1 = ld_shared_v2_u32(gate_b_base + b_off)
                                uw0, uw1 = ld_shared_v2_u32(up_b_base + b_off)
                            if cutlass.const_expr(
                                not (
                                    is_m128_n64
                                    and self.ldmatrix_fused_mma
                                    and self.mma_split2x
                                )
                            ):
                                gate_b0[0], gate_b1[0] = e2m1x8_to_qmma_e2m1x8(gw0)
                                gate_b0[1], gate_b1[1] = e2m1x8_to_qmma_e2m1x8(gw1)
                                up_b0[0], up_b1[0] = e2m1x8_to_qmma_e2m1x8(uw0)
                                up_b0[1], up_b1[1] = e2m1x8_to_qmma_e2m1x8(uw1)
                        else:
                            if cutlass.const_expr(self.ldmatrix_fused_mma):
                                b_off_lo = (
                                    ((Int32(kb * 4) + warp_n) * Int32(32) + b_src_lane_lo)
                                    << Int32(4)
                                )
                                gw0_lo, gw1_lo, gw2_lo, gw3_lo = ld_shared_v4_u32(
                                    gate_b_base + b_off_lo
                                )
                                gw0_hi, gw1_hi, gw2_hi, gw3_hi = ld_shared_v4_u32(
                                    gate_b_base + b_off_lo + Int32(32)
                                )
                                uw0_lo, uw1_lo, uw2_lo, uw3_lo = ld_shared_v4_u32(
                                    up_b_base + b_off_lo
                                )
                                uw0_hi, uw1_hi, uw2_hi, uw3_hi = ld_shared_v4_u32(
                                    up_b_base + b_off_lo + Int32(32)
                                )
                                gw0 = byte_perm(gw0_lo, gw0_hi, b_prmt_sel)
                                gw1 = byte_perm(gw1_lo, gw1_hi, b_prmt_sel)
                                gw2 = byte_perm(gw2_lo, gw2_hi, b_prmt_sel)
                                gw3 = byte_perm(gw3_lo, gw3_hi, b_prmt_sel)
                                uw0 = byte_perm(uw0_lo, uw0_hi, b_prmt_sel)
                                uw1 = byte_perm(uw1_lo, uw1_hi, b_prmt_sel)
                                uw2 = byte_perm(uw2_lo, uw2_hi, b_prmt_sel)
                                uw3 = byte_perm(uw3_lo, uw3_hi, b_prmt_sel)
                            else:
                                gw0, gw1, gw2, gw3 = ld_shared_v4_u32(
                                    gate_b_base
                                    + (
                                        ((Int32(kb * 4) + warp_n) * Int32(32) + lane)
                                        << Int32(4)
                                    )
                                )
                                uw0, uw1, uw2, uw3 = ld_shared_v4_u32(
                                    up_b_base
                                    + (
                                        ((Int32(kb * 4) + warp_n) * Int32(32) + lane)
                                        << Int32(4)
                                    )
                                )
                            gate_words = cute.make_rmem_tensor((4,), Uint32)
                            up_words = cute.make_rmem_tensor((4,), Uint32)
                            gate_words[0] = gw0
                            gate_words[1] = gw1
                            gate_words[2] = gw2
                            gate_words[3] = gw3
                            up_words[0] = uw0
                            up_words[1] = uw1
                            up_words[2] = uw2
                            up_words[3] = uw3
                            for nt in cutlass.range_constexpr(b_words_per_warp):
                                gate_b0[nt], gate_b1[nt] = e2m1x8_to_qmma_e2m1x8(
                                    gate_words[nt]
                                )
                                up_b0[nt], up_b1[nt] = e2m1x8_to_qmma_e2m1x8(up_words[nt])

                        if cutlass.const_expr(is_m128_n64):
                            # Stream one M16 A-fragment at a time so only 4 A regs
                            # stay live (instead of 16-32) and ld.shared/ldmatrix overlaps MMAs.
                            if cutlass.const_expr(self.ldmatrix_fused_mma):
                                ldm_off = (
                                    ldm_off_k0
                                    if cutlass.const_expr(kb == 0)
                                    else (ldm_off_k0 ^ Int32(32))
                                )
                                a_ldm_base = a_base + ldm_off
                                gsfb_kb = cute.make_rmem_tensor((n_fragments,), Uint32)
                                usfb_kb = cute.make_rmem_tensor((n_fragments,), Uint32)
                                for nt in cutlass.range_constexpr(n_fragments):
                                    gsfb_kb[nt] = gate_scale_words[nt] >> scale_shift
                                    usfb_kb[nt] = up_scale_words[nt] >> scale_shift
                                if cutlass.const_expr(
                                    self.mma_split2x and self.tile_n == 64
                                ):
                                    gate_raw = (gw0, gw1)
                                    up_raw = (uw0, uw1)
                                    for nt in cutlass.range_constexpr(2):
                                        gb0, gb1 = e2m1x8_to_qmma_e2m1x8(gate_raw[nt])
                                        ub0, ub1 = e2m1x8_to_qmma_e2m1x8(up_raw[nt])
                                        gsfb_nt = gsfb_kb[nt]
                                        usfb_nt = usfb_kb[nt]
                                        for blk_pair in cutlass.range_constexpr(
                                            (m_blocks + 1) // 2
                                        ):
                                            blk0 = blk_pair * 2
                                            blk1 = blk0 + 1
                                            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                                                a_ldm_base + Int32(blk0 * 1024)
                                            )
                                            if cutlass.const_expr(blk1 < m_blocks):
                                                b0, b1, b2, b3 = ldmatrix_m8n8x4_b16(
                                                    a_ldm_base + Int32(blk1 * 1024)
                                                )
                                            gf0 = gate_acc[blk0][nt]
                                            uf0 = up_acc[blk0][nt]
                                            (
                                                g00, g01, g02, g03,
                                                u00, u01, u02, u03,
                                            ) = mxfp8_mma_m16n8k32_2x_e2m1(
                                                gf0[0], gf0[1], gf0[2], gf0[3],
                                                uf0[0], uf0[1], uf0[2], uf0[3],
                                                a0, a1, a2, a3,
                                                gb0, gb1, ub0, ub1,
                                                asc[blk0] >> scale_shift,
                                                gsfb_nt, usfb_nt,
                                                bid_a=kb,
                                                bid_b=kb,
                                                side_effects=mma_se,
                                            )
                                            gf0[0], gf0[1], gf0[2], gf0[3] = g00, g01, g02, g03
                                            uf0[0], uf0[1], uf0[2], uf0[3] = u00, u01, u02, u03
                                            if cutlass.const_expr(blk1 < m_blocks):
                                                gf1 = gate_acc[blk1][nt]
                                                uf1 = up_acc[blk1][nt]
                                                (
                                                    g10, g11, g12, g13,
                                                    u10, u11, u12, u13,
                                                ) = mxfp8_mma_m16n8k32_2x_e2m1(
                                                    gf1[0], gf1[1], gf1[2], gf1[3],
                                                    uf1[0], uf1[1], uf1[2], uf1[3],
                                                    b0, b1, b2, b3,
                                                    gb0, gb1, ub0, ub1,
                                                    asc[blk1] >> scale_shift,
                                                    gsfb_nt, usfb_nt,
                                                    bid_a=kb,
                                                    bid_b=kb,
                                                    side_effects=mma_se,
                                                )
                                                gf1[0], gf1[1], gf1[2], gf1[3] = g10, g11, g12, g13
                                                uf1[0], uf1[1], uf1[2], uf1[3] = u10, u11, u12, u13
                                            if cutlass.const_expr(
                                                self.ldsm_warp_fence
                                                and (
                                                    (
                                                        m_blocks >= 4
                                                        and blk1 + 1 < m_blocks
                                                    )
                                                    or (
                                                        m_blocks >= 3
                                                        and blk1 + 1 >= m_blocks
                                                        and (nt == 0 or kb == 0)
                                                    )
                                                )
                                            ):
                                                w4a8_warp_sched_fence()
                                elif cutlass.const_expr(
                                    self.fused_ldsm_mma4x
                                    and self.ldsm_pingpong
                                    and m_blocks >= 4
                                ):
                                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(a_ldm_base)
                                    for blk in cutlass.range_constexpr(m_blocks):
                                        asc_val = asc[blk] >> scale_shift
                                        for nt_pair in cutlass.range_constexpr(
                                            n_fragments // 2
                                        ):
                                            nt0 = nt_pair * 2
                                            nt1 = nt0 + 1
                                            gf0 = gate_acc[blk][nt0]
                                            uf0 = up_acc[blk][nt0]
                                            gf1 = gate_acc[blk][nt1]
                                            uf1 = up_acc[blk][nt1]
                                            if cutlass.const_expr(
                                                blk + 1 < m_blocks and nt_pair == 0
                                            ):
                                                (
                                                    g00, g01, g02, g03,
                                                    u00, u01, u02, u03,
                                                    g10, g11, g12, g13,
                                                    u10, u11, u12, u13,
                                                    na0, na1, na2, na3,
                                                ) = mxfp8_mma_m16n16k32_gate_up_e2m1_with_ldsm(
                                                    gf0[0], gf0[1], gf0[2], gf0[3],
                                                    uf0[0], uf0[1], uf0[2], uf0[3],
                                                    gf1[0], gf1[1], gf1[2], gf1[3],
                                                    uf1[0], uf1[1], uf1[2], uf1[3],
                                                    a0, a1, a2, a3,
                                                    gate_b0[nt0], gate_b1[nt0],
                                                    up_b0[nt0], up_b1[nt0],
                                                    gate_b0[nt1], gate_b1[nt1],
                                                    up_b0[nt1], up_b1[nt1],
                                                    asc_val,
                                                    gsfb_kb[nt0], usfb_kb[nt0],
                                                    gsfb_kb[nt1], usfb_kb[nt1],
                                                    a_ldm_base + Int32((blk + 1) * 1024),
                                                    bid_a=kb,
                                                    bid_b=kb,
                                                )
                                            else:
                                                (
                                                    g00, g01, g02, g03,
                                                    u00, u01, u02, u03,
                                                    g10, g11, g12, g13,
                                                    u10, u11, u12, u13,
                                                ) = mxfp8_mma_m16n16k32_gate_up_e2m1(
                                                    gf0[0], gf0[1], gf0[2], gf0[3],
                                                    uf0[0], uf0[1], uf0[2], uf0[3],
                                                    gf1[0], gf1[1], gf1[2], gf1[3],
                                                    uf1[0], uf1[1], uf1[2], uf1[3],
                                                    a0, a1, a2, a3,
                                                    gate_b0[nt0], gate_b1[nt0],
                                                    up_b0[nt0], up_b1[nt0],
                                                    gate_b0[nt1], gate_b1[nt1],
                                                    up_b0[nt1], up_b1[nt1],
                                                    asc_val,
                                                    gsfb_kb[nt0], usfb_kb[nt0],
                                                    gsfb_kb[nt1], usfb_kb[nt1],
                                                    bid_a=kb,
                                                    bid_b=kb,
                                                    side_effects=mma_se,
                                                )
                                            gf0[0], gf0[1], gf0[2], gf0[3] = g00, g01, g02, g03
                                            uf0[0], uf0[1], uf0[2], uf0[3] = u00, u01, u02, u03
                                            gf1[0], gf1[1], gf1[2], gf1[3] = g10, g11, g12, g13
                                            uf1[0], uf1[1], uf1[2], uf1[3] = u10, u11, u12, u13
                                        if cutlass.const_expr(blk + 1 < m_blocks):
                                            a0, a1, a2, a3 = na0, na1, na2, na3
                                elif cutlass.const_expr(
                                    self.ldsm_pingpong and m_blocks == 8
                                ):
                                    if cutlass.const_expr(
                                        self.p1_break_mov_storm == 1
                                    ):
                                        for half_c in cutlass.range_constexpr(2):
                                            base_b = half_c * 4
                                            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                                                a_ldm_base + Int32(base_b * 1024)
                                            )
                                            for b in cutlass.range_constexpr(4):
                                                blk = base_b + b
                                                if cutlass.const_expr(b + 1 < 4):
                                                    na0, na1, na2, na3 = (
                                                        ldmatrix_m8n8x4_b16(
                                                            a_ldm_base
                                                            + Int32((blk + 1) * 1024)
                                                        )
                                                    )
                                                asc_val = asc[blk] >> scale_shift
                                                for nt_pair in cutlass.range_constexpr(
                                                    n_fragments // 2
                                                ):
                                                    nt0 = nt_pair * 2
                                                    nt1 = nt0 + 1
                                                    gf0 = gate_acc[blk][nt0]
                                                    uf0 = up_acc[blk][nt0]
                                                    gf1 = gate_acc[blk][nt1]
                                                    uf1 = up_acc[blk][nt1]
                                                    (
                                                        g00, g01, g02, g03,
                                                        u00, u01, u02, u03,
                                                        g10, g11, g12, g13,
                                                        u10, u11, u12, u13,
                                                    ) = mxfp8_mma_m16n16k32_gate_up_e2m1(
                                                        gf0[0], gf0[1], gf0[2], gf0[3],
                                                        uf0[0], uf0[1], uf0[2], uf0[3],
                                                        gf1[0], gf1[1], gf1[2], gf1[3],
                                                        uf1[0], uf1[1], uf1[2], uf1[3],
                                                        a0, a1, a2, a3,
                                                        gate_b0[nt0], gate_b1[nt0],
                                                        up_b0[nt0], up_b1[nt0],
                                                        gate_b0[nt1], gate_b1[nt1],
                                                        up_b0[nt1], up_b1[nt1],
                                                        asc_val,
                                                        gsfb_kb[nt0], usfb_kb[nt0],
                                                        gsfb_kb[nt1], usfb_kb[nt1],
                                                        bid_a=kb,
                                                        bid_b=kb,
                                                        side_effects=mma_se,
                                                    )
                                                    gf0[0], gf0[1], gf0[2], gf0[3] = g00, g01, g02, g03
                                                    uf0[0], uf0[1], uf0[2], uf0[3] = u00, u01, u02, u03
                                                    gf1[0], gf1[1], gf1[2], gf1[3] = g10, g11, g12, g13
                                                    uf1[0], uf1[1], uf1[2], uf1[3] = u10, u11, u12, u13
                                                if cutlass.const_expr(b + 1 < 4):
                                                    a0, a1, a2, a3 = na0, na1, na2, na3
                                            if cutlass.const_expr(half_c == 0):
                                                w4a8_warp_sched_fence()
                                    elif cutlass.const_expr(
                                        self.p1_break_mov_storm == 2
                                    ):
                                        for half in cutlass.range(2, unroll=1):
                                            a_half_base = a_ldm_base + (
                                                half << Int32(12)
                                            )
                                            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                                                a_half_base
                                            )
                                            if half == Int32(0):
                                                for b in cutlass.range_constexpr(4):
                                                    if cutlass.const_expr(b + 1 < 4):
                                                        na0, na1, na2, na3 = (
                                                            ldmatrix_m8n8x4_b16(
                                                                a_half_base
                                                                + Int32((b + 1) * 1024)
                                                            )
                                                        )
                                                    asc_val = asc[b] >> scale_shift
                                                    for nt_pair in cutlass.range_constexpr(
                                                        n_fragments // 2
                                                    ):
                                                        nt0 = nt_pair * 2
                                                        nt1 = nt0 + 1
                                                        gf0 = gate_acc[b][nt0]
                                                        uf0 = up_acc[b][nt0]
                                                        gf1 = gate_acc[b][nt1]
                                                        uf1 = up_acc[b][nt1]
                                                        (
                                                            g00, g01, g02, g03,
                                                            u00, u01, u02, u03,
                                                            g10, g11, g12, g13,
                                                            u10, u11, u12, u13,
                                                        ) = mxfp8_mma_m16n16k32_gate_up_e2m1(
                                                            gf0[0], gf0[1], gf0[2], gf0[3],
                                                            uf0[0], uf0[1], uf0[2], uf0[3],
                                                            gf1[0], gf1[1], gf1[2], gf1[3],
                                                            uf1[0], uf1[1], uf1[2], uf1[3],
                                                            a0, a1, a2, a3,
                                                            gate_b0[nt0], gate_b1[nt0],
                                                            up_b0[nt0], up_b1[nt0],
                                                            gate_b0[nt1], gate_b1[nt1],
                                                            up_b0[nt1], up_b1[nt1],
                                                            asc_val,
                                                            gsfb_kb[nt0], usfb_kb[nt0],
                                                            gsfb_kb[nt1], usfb_kb[nt1],
                                                            bid_a=kb,
                                                            bid_b=kb,
                                                            side_effects=mma_se,
                                                        )
                                                        gf0[0], gf0[1], gf0[2], gf0[3] = g00, g01, g02, g03
                                                        uf0[0], uf0[1], uf0[2], uf0[3] = u00, u01, u02, u03
                                                        gf1[0], gf1[1], gf1[2], gf1[3] = g10, g11, g12, g13
                                                        uf1[0], uf1[1], uf1[2], uf1[3] = u10, u11, u12, u13
                                                    if cutlass.const_expr(b + 1 < 4):
                                                        a0, a1, a2, a3 = na0, na1, na2, na3
                                            else:
                                                for b in cutlass.range_constexpr(4):
                                                    blk = b + 4
                                                    if cutlass.const_expr(b + 1 < 4):
                                                        na0, na1, na2, na3 = (
                                                            ldmatrix_m8n8x4_b16(
                                                                a_half_base
                                                                + Int32((b + 1) * 1024)
                                                            )
                                                        )
                                                    asc_val = asc[blk] >> scale_shift
                                                    for nt_pair in cutlass.range_constexpr(
                                                        n_fragments // 2
                                                    ):
                                                        nt0 = nt_pair * 2
                                                        nt1 = nt0 + 1
                                                        gf0 = gate_acc[blk][nt0]
                                                        uf0 = up_acc[blk][nt0]
                                                        gf1 = gate_acc[blk][nt1]
                                                        uf1 = up_acc[blk][nt1]
                                                        (
                                                            g00, g01, g02, g03,
                                                            u00, u01, u02, u03,
                                                            g10, g11, g12, g13,
                                                            u10, u11, u12, u13,
                                                        ) = mxfp8_mma_m16n16k32_gate_up_e2m1(
                                                            gf0[0], gf0[1], gf0[2], gf0[3],
                                                            uf0[0], uf0[1], uf0[2], uf0[3],
                                                            gf1[0], gf1[1], gf1[2], gf1[3],
                                                            uf1[0], uf1[1], uf1[2], uf1[3],
                                                            a0, a1, a2, a3,
                                                            gate_b0[nt0], gate_b1[nt0],
                                                            up_b0[nt0], up_b1[nt0],
                                                            gate_b0[nt1], gate_b1[nt1],
                                                            up_b0[nt1], up_b1[nt1],
                                                            asc_val,
                                                            gsfb_kb[nt0], usfb_kb[nt0],
                                                            gsfb_kb[nt1], usfb_kb[nt1],
                                                            bid_a=kb,
                                                            bid_b=kb,
                                                            side_effects=mma_se,
                                                        )
                                                        gf0[0], gf0[1], gf0[2], gf0[3] = g00, g01, g02, g03
                                                        uf0[0], uf0[1], uf0[2], uf0[3] = u00, u01, u02, u03
                                                        gf1[0], gf1[1], gf1[2], gf1[3] = g10, g11, g12, g13
                                                        uf1[0], uf1[1], uf1[2], uf1[3] = u10, u11, u12, u13
                                                    if cutlass.const_expr(b + 1 < 4):
                                                        a0, a1, a2, a3 = na0, na1, na2, na3
                                    else:
                                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(a_ldm_base)
                                        for blk in cutlass.range_constexpr(m_blocks):
                                            if cutlass.const_expr(blk + 1 < m_blocks):
                                                na0, na1, na2, na3 = (
                                                    ldmatrix_m8n8x4_b16(
                                                        a_ldm_base
                                                        + Int32((blk + 1) * 1024)
                                                    )
                                                )
                                            asc_val = asc[blk] >> scale_shift
                                            for nt_pair in cutlass.range_constexpr(
                                                n_fragments // 2
                                            ):
                                                nt0 = nt_pair * 2
                                                nt1 = nt0 + 1
                                                gf0 = gate_acc[blk][nt0]
                                                uf0 = up_acc[blk][nt0]
                                                gf1 = gate_acc[blk][nt1]
                                                uf1 = up_acc[blk][nt1]
                                                (
                                                    g00, g01, g02, g03,
                                                    u00, u01, u02, u03,
                                                    g10, g11, g12, g13,
                                                    u10, u11, u12, u13,
                                                ) = mxfp8_mma_m16n16k32_gate_up_e2m1(
                                                    gf0[0], gf0[1], gf0[2], gf0[3],
                                                    uf0[0], uf0[1], uf0[2], uf0[3],
                                                    gf1[0], gf1[1], gf1[2], gf1[3],
                                                    uf1[0], uf1[1], uf1[2], uf1[3],
                                                    a0, a1, a2, a3,
                                                    gate_b0[nt0], gate_b1[nt0],
                                                    up_b0[nt0], up_b1[nt0],
                                                    gate_b0[nt1], gate_b1[nt1],
                                                    up_b0[nt1], up_b1[nt1],
                                                    asc_val,
                                                    gsfb_kb[nt0], usfb_kb[nt0],
                                                    gsfb_kb[nt1], usfb_kb[nt1],
                                                    bid_a=kb,
                                                    bid_b=kb,
                                                    side_effects=mma_se,
                                                )
                                                gf0[0], gf0[1], gf0[2], gf0[3] = g00, g01, g02, g03
                                                uf0[0], uf0[1], uf0[2], uf0[3] = u00, u01, u02, u03
                                                gf1[0], gf1[1], gf1[2], gf1[3] = g10, g11, g12, g13
                                                uf1[0], uf1[1], uf1[2], uf1[3] = u10, u11, u12, u13
                                            if cutlass.const_expr(blk + 1 < m_blocks):
                                                a0, a1, a2, a3 = na0, na1, na2, na3
                                else:
                                    for blk in cutlass.range_constexpr(m_blocks):
                                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                                            a_ldm_base + Int32(blk * 1024)
                                        )
                                        asc_val = asc[blk] >> scale_shift
                                        for nt_pair in cutlass.range_constexpr(
                                            n_fragments // 2
                                        ):
                                            nt0 = nt_pair * 2
                                            nt1 = nt0 + 1
                                            gf0 = gate_acc[blk][nt0]
                                            uf0 = up_acc[blk][nt0]
                                            gf1 = gate_acc[blk][nt1]
                                            uf1 = up_acc[blk][nt1]
                                            (
                                                g00, g01, g02, g03,
                                                u00, u01, u02, u03,
                                                g10, g11, g12, g13,
                                                u10, u11, u12, u13,
                                            ) = mxfp8_mma_m16n16k32_gate_up_e2m1(
                                                gf0[0], gf0[1], gf0[2], gf0[3],
                                                uf0[0], uf0[1], uf0[2], uf0[3],
                                                gf1[0], gf1[1], gf1[2], gf1[3],
                                                uf1[0], uf1[1], uf1[2], uf1[3],
                                                a0, a1, a2, a3,
                                                gate_b0[nt0], gate_b1[nt0],
                                                up_b0[nt0], up_b1[nt0],
                                                gate_b0[nt1], gate_b1[nt1],
                                                up_b0[nt1], up_b1[nt1],
                                                asc_val,
                                                gsfb_kb[nt0], usfb_kb[nt0],
                                                gsfb_kb[nt1], usfb_kb[nt1],
                                                bid_a=kb,
                                                bid_b=kb,
                                                side_effects=mma_se,
                                            )
                                            gf0[0], gf0[1], gf0[2], gf0[3] = g00, g01, g02, g03
                                            uf0[0], uf0[1], uf0[2], uf0[3] = u00, u01, u02, u03
                                            gf1[0], gf1[1], gf1[2], gf1[3] = g10, g11, g12, g13
                                            uf1[0], uf1[1], uf1[2], uf1[3] = u10, u11, u12, u13
                                        if cutlass.const_expr(
                                            self.ldsm_warp_fence
                                            and m_blocks >= 4
                                            and (blk & 1) == 1
                                            and (blk + 1 < m_blocks or kb == 0)
                                        ):
                                            w4a8_warp_sched_fence()
                            else:
                                for blk in cutlass.range_constexpr(m_blocks):
                                    a_lo = (
                                        a_base
                                        + (warp_row_base + Int32(blk * 16)) * Int32(64)
                                        + (q << Int32(6))
                                        + (u_phys << Int32(4))
                                        + ((c & Int32(1)) << Int32(3))
                                    )
                                    a0, a2 = ld_shared_v2_u32(a_lo)
                                    a1, a3 = ld_shared_v2_u32(a_lo + Int32(8 * 64))
                                    asc_val = asc[blk] >> scale_shift
                                    for nt in cutlass.range_constexpr(n_fragments):
                                        gate_sfb = gate_scale_words[nt] >> scale_shift
                                        up_sfb = up_scale_words[nt] >> scale_shift
                                        gate_fragment = gate_acc[blk][nt]
                                        g0, g1, g2, g3 = mxfp8_mma_m16n8k32_f32_e2m1(
                                            gate_fragment[0],
                                            gate_fragment[1],
                                            gate_fragment[2],
                                            gate_fragment[3],
                                            a0,
                                            a1,
                                            a2,
                                            a3,
                                            gate_b0[nt],
                                            gate_b1[nt],
                                            asc_val,
                                            gate_sfb,
                                            bid_a=kb,
                                            bid_b=kb,
                                        )
                                        gate_fragment[0] = g0
                                        gate_fragment[1] = g1
                                        gate_fragment[2] = g2
                                        gate_fragment[3] = g3
                                        up_fragment = up_acc[blk][nt]
                                        u0, u1, u2, u3 = mxfp8_mma_m16n8k32_f32_e2m1(
                                            up_fragment[0],
                                            up_fragment[1],
                                            up_fragment[2],
                                            up_fragment[3],
                                            a0,
                                            a1,
                                            a2,
                                            a3,
                                            up_b0[nt],
                                            up_b1[nt],
                                            asc_val,
                                            up_sfb,
                                            bid_a=kb,
                                            bid_b=kb,
                                        )
                                        up_fragment[0] = u0
                                        up_fragment[1] = u1
                                        up_fragment[2] = u2
                                        up_fragment[3] = u3
                        else:
                            a_frag = cute.make_rmem_tensor((m_blocks, 4), Uint32)
                            for blk in cutlass.range_constexpr(m_blocks):
                                a_lo = (
                                    a_base
                                    + (warp_row_base + Int32(blk * 16))
                                    * Int32(self.a_row_stride)
                                    + (
                                        (q << Int32(6))
                                        if cutlass.const_expr(self.a_row_stride == 64)
                                        else (q << Int32(7))
                                    )
                                    + (u_phys << Int32(4))
                                    + ((c & Int32(1)) << Int32(3))
                                )
                                a0, a2 = ld_shared_v2_u32(a_lo)
                                if cutlass.const_expr(transpose_grouped):
                                    a1, a3 = a0, a2
                                else:
                                    a1, a3 = ld_shared_v2_u32(
                                        a_lo + Int32(8 * self.a_row_stride)
                                    )
                                a_frag[blk, 0] = a0
                                a_frag[blk, 1] = a1
                                a_frag[blk, 2] = a2
                                a_frag[blk, 3] = a3
                            for nt in cutlass.range_constexpr(n_fragments):
                                n8 = warp_n * Int32(n_fragments) + Int32(nt)
                                gb0 = gate_b0[nt]
                                gb1 = gate_b1[nt]
                                ub0 = up_b0[nt]
                                ub1 = up_b1[nt]
                                if cutlass.const_expr(transpose_grouped):
                                    n8 = (
                                        warp_n * Int32(4)
                                        + Int32(nt * 2)
                                        + (lane & Int32(1))
                                    )
                                    gb0 = gate_b0[nt * 2]
                                    gb1 = gate_b0[nt * 2 + 1]
                                    gb2 = gate_b1[nt * 2]
                                    gb3 = gate_b1[nt * 2 + 1]
                                    ub0 = up_b0[nt * 2]
                                    ub1 = up_b0[nt * 2 + 1]
                                    ub2 = up_b1[nt * 2]
                                    ub3 = up_b1[nt * 2 + 1]
                                gate_sfb = Uint32(0x7F7F7F7F)
                                up_sfb = Uint32(0x7F7F7F7F)
                                if cutlass.const_expr(cache_sfb):
                                    gate_sfb = gate_scale_words[nt] >> scale_shift
                                    up_sfb = up_scale_words[nt] >> scale_shift
                                elif cutlass.const_expr(not self.w4a8_trellis):
                                    gate_sfb = (
                                        ld_shared_u32(
                                            gate_sfb_base
                                            + ((n8 * Int32(8) + q) << Int32(2))
                                        )
                                        >> scale_shift
                                    )
                                    up_sfb = (
                                        ld_shared_u32(
                                            up_sfb_base + ((n8 * Int32(8) + q) << Int32(2))
                                        )
                                        >> scale_shift
                                    )
                                for blk in cutlass.range_constexpr(m_blocks):
                                    asc_val = (
                                        asc[blk]
                                        if cutlass.const_expr(not cache_k128_scales)
                                        else (asc[blk] >> scale_shift)
                                    )
                                    gate_fragment = gate_acc[blk][nt]
                                    if cutlass.const_expr(transpose_grouped):
                                        g0, g1, g2, g3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                            gate_fragment[0],
                                            gate_fragment[1],
                                            gate_fragment[2],
                                            gate_fragment[3],
                                            gb0,
                                            gb1,
                                            gb2,
                                            gb3,
                                            a_frag[blk, 0],
                                            a_frag[blk, 2],
                                            gate_sfb,
                                            asc_val,
                                            bid_a=kb,
                                            bid_b=kb,
                                        )
                                    elif cutlass.const_expr(self.w4a8_trellis):
                                        g0, g1, g2, g3 = mxfp8_mma_m16n8k32_f32_e4m3(
                                            gate_fragment[0],
                                            gate_fragment[1],
                                            gate_fragment[2],
                                            gate_fragment[3],
                                            a_frag[blk, 0],
                                            a_frag[blk, 1],
                                            a_frag[blk, 2],
                                            a_frag[blk, 3],
                                            gb0,
                                            gb1,
                                            asc_val,
                                            gate_sfb,
                                            bid_a=kb,
                                            bid_b=kb,
                                        )
                                    else:
                                        g0, g1, g2, g3 = mxfp8_mma_m16n8k32_f32_e2m1(
                                            gate_fragment[0],
                                            gate_fragment[1],
                                            gate_fragment[2],
                                            gate_fragment[3],
                                            a_frag[blk, 0],
                                            a_frag[blk, 1],
                                            a_frag[blk, 2],
                                            a_frag[blk, 3],
                                            gb0,
                                            gb1,
                                            asc_val,
                                            gate_sfb,
                                            bid_a=kb,
                                            bid_b=kb,
                                        )
                                    gate_fragment[0] = g0
                                    gate_fragment[1] = g1
                                    gate_fragment[2] = g2
                                    gate_fragment[3] = g3
                                    up_fragment = up_acc[blk][nt]
                                    if cutlass.const_expr(transpose_grouped):
                                        u0, u1, u2, u3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                            up_fragment[0],
                                            up_fragment[1],
                                            up_fragment[2],
                                            up_fragment[3],
                                            ub0,
                                            ub1,
                                            ub2,
                                            ub3,
                                            a_frag[blk, 0],
                                            a_frag[blk, 2],
                                            up_sfb,
                                            asc_val,
                                            bid_a=kb,
                                            bid_b=kb,
                                        )
                                    elif cutlass.const_expr(self.w4a8_trellis):
                                        u0, u1, u2, u3 = mxfp8_mma_m16n8k32_f32_e4m3(
                                            up_fragment[0],
                                            up_fragment[1],
                                            up_fragment[2],
                                            up_fragment[3],
                                            a_frag[blk, 0],
                                            a_frag[blk, 1],
                                            a_frag[blk, 2],
                                            a_frag[blk, 3],
                                            ub0,
                                            ub1,
                                            asc_val,
                                            up_sfb,
                                            bid_a=kb,
                                            bid_b=kb,
                                        )
                                    else:
                                        u0, u1, u2, u3 = mxfp8_mma_m16n8k32_f32_e2m1(
                                            up_fragment[0],
                                            up_fragment[1],
                                            up_fragment[2],
                                            up_fragment[3],
                                            a_frag[blk, 0],
                                            a_frag[blk, 1],
                                            a_frag[blk, 2],
                                            a_frag[blk, 3],
                                            ub0,
                                            ub1,
                                            asc_val,
                                            up_sfb,
                                            bid_a=kb,
                                            bid_b=kb,
                                        )
                                    up_fragment[0] = u0
                                    up_fragment[1] = u1
                                    up_fragment[2] = u2
                                    up_fragment[3] = u3

                if cutlass.const_expr(not no_tail_barrier):
                    if cutlass.const_expr(self.use_tma_b):
                        cute.arch.fence_view_async_shared()
                    cute.arch.sync_threads()
                k64_slice += Int32(1)
                stage += Int32(1)
                if stage == Int32(self.stages):
                    stage = Int32(0)
                    stage_phase = stage_phase ^ Int32(1)
                next_stage += Int32(1)
                if next_stage == Int32(self.stages):
                    next_stage = Int32(0)

        # The pipeline region aliases the activation staging tile below. The
        # final (possibly empty) committed group must be fully retired before
        # those shared addresses are repurposed by ordinary stores.
        if cutlass.const_expr(self.p1_epilogue_compact):
            alpha_value = hoisted_alpha_value
            if cutlass.const_expr(not p1_single_fence):
                cute.arch.cp_async_wait_group(0)
                self._compute_sync()
        elif cutlass.const_expr(self.icache_v2):
            # W32.1-1B: Overlap alpha * input_global_scale LDG with cp.async drain + BAR.SYNC.
            alpha_value = alpha[expert_idx].to(cutlass.Float32) * input_global_scale[
                scale_expert
            ].to(cutlass.Float32)
            if cutlass.const_expr(not p1_single_fence):
                cute.arch.cp_async_wait_group(0)
                self._compute_sync()
        else:
            if cutlass.const_expr(not p1_single_fence):
                cute.arch.cp_async_wait_group(0)
                self._compute_sync()
            alpha_value = alpha[expert_idx].to(cutlass.Float32) * input_global_scale[
                scale_expert
            ].to(cutlass.Float32)
        epilogue_base = smem_base
        col_base = warp_n * Int32((self.tile_n // 32) * 8) + (c << Int32(1))
        if cutlass.const_expr(transpose_grouped):
            for transpose_nt in cutlass.range_constexpr(n_fragments):
                transpose_gate = gate_acc[0][transpose_nt]
                transpose_up = up_acc[0][transpose_nt]
                transpose_gate_peer = (
                    cute.arch.shuffle_sync_bfly(transpose_gate[0], offset=4),
                    cute.arch.shuffle_sync_bfly(transpose_gate[1], offset=4),
                    cute.arch.shuffle_sync_bfly(transpose_gate[2], offset=4),
                    cute.arch.shuffle_sync_bfly(transpose_gate[3], offset=4),
                )
                transpose_up_peer = (
                    cute.arch.shuffle_sync_bfly(transpose_up[0], offset=4),
                    cute.arch.shuffle_sync_bfly(transpose_up[1], offset=4),
                    cute.arch.shuffle_sync_bfly(transpose_up[2], offset=4),
                    cute.arch.shuffle_sync_bfly(transpose_up[3], offset=4),
                )
                if (q & Int32(1)) == Int32(0):
                    for transpose_row_part in cutlass.range_constexpr(2):
                        transpose_row = c * Int32(2) + Int32(transpose_row_part)
                        if transpose_row < valid_rows:
                            for transpose_half in cutlass.range_constexpr(2):
                                transpose_col = (
                                    warp_idx * Int32(32)
                                    + Int32(transpose_nt * 16 + transpose_half * 8)
                                    + q
                                )
                                transpose_index = (
                                    transpose_half * 2 + transpose_row_part
                                )
                                transpose_first = self._activated_value(
                                    transpose_gate[transpose_index],
                                    transpose_up[transpose_index],
                                    alpha_value,
                                )
                                transpose_second = self._activated_value(
                                    transpose_gate_peer[transpose_index],
                                    transpose_up_peer[transpose_index],
                                    alpha_value,
                                )
                                st_shared_u32(
                                    epilogue_base
                                    + (
                                        transpose_row * Int32(self.tile_n)
                                        + transpose_col
                                    )
                                    * Int32(2),
                                    pack_f32x2_to_bfloat2(
                                        transpose_first, transpose_second
                                    ),
                                )
        elif cutlass.const_expr(self.w4a8_trellis):
            # Trellis activation boundary: raw alpha-scaled projections into
            # two shared tiles, per-row H128 + per-expert rotations + gated
            # activation + down scale + H128, then the shared requantization
            # below reads the rotated result in place.
            up_tile_base = smem_base + Int32(self.tile_m * self.tile_n * 2)
            for nt in cutlass.range_constexpr(n_fragments):
                col = col_base + Int32(nt * 8)
                for blk in cutlass.range_constexpr(compute_m // 16):
                    gate_fragment = gate_acc[blk][nt]
                    up_fragment = up_acc[blk][nt]
                    row_lo = Int32(blk * 16) + q
                    row_hi = row_lo + Int32(8)
                    st_shared_u32(
                        epilogue_base + (row_lo * Int32(self.tile_n) + col) * Int32(2),
                        pack_f32x2_to_bfloat2(
                            alpha_value * gate_fragment[0],
                            alpha_value * gate_fragment[1],
                        ),
                    )
                    st_shared_u32(
                        epilogue_base + (row_hi * Int32(self.tile_n) + col) * Int32(2),
                        pack_f32x2_to_bfloat2(
                            alpha_value * gate_fragment[2],
                            alpha_value * gate_fragment[3],
                        ),
                    )
                    st_shared_u32(
                        up_tile_base + (row_lo * Int32(self.tile_n) + col) * Int32(2),
                        pack_f32x2_to_bfloat2(
                            alpha_value * up_fragment[0],
                            alpha_value * up_fragment[1],
                        ),
                    )
                    st_shared_u32(
                        up_tile_base + (row_hi * Int32(self.tile_n) + col) * Int32(2),
                        pack_f32x2_to_bfloat2(
                            alpha_value * up_fragment[2],
                            alpha_value * up_fragment[3],
                        ),
                    )
            cute.arch.sync_threads()
            tr_isz = intermediate_tiles * Int32(128)
            tr_col = output_tile * Int32(128) + lane * Int32(4)
            tr_seg = (
                Int32(6)
                if cutlass.const_expr(self.trellis_intermediate_hadamard)
                else Int32(3)
            )
            tr_rot = expert_idx * (tr_seg * tr_isz) + tr_col
            rg0 = cutlass.Float32(trellis_rotations[tr_rot])
            rg1 = cutlass.Float32(trellis_rotations[tr_rot + Int32(1)])
            rg2 = cutlass.Float32(trellis_rotations[tr_rot + Int32(2)])
            rg3 = cutlass.Float32(trellis_rotations[tr_rot + Int32(3)])
            ru0 = cutlass.Float32(trellis_rotations[tr_rot + tr_isz])
            ru1 = cutlass.Float32(trellis_rotations[tr_rot + tr_isz + Int32(1)])
            ru2 = cutlass.Float32(trellis_rotations[tr_rot + tr_isz + Int32(2)])
            ru3 = cutlass.Float32(trellis_rotations[tr_rot + tr_isz + Int32(3)])
            sd_base = tr_rot + tr_isz + tr_isz
            sd0 = cutlass.Float32(trellis_rotations[sd_base])
            sd1 = cutlass.Float32(trellis_rotations[sd_base + Int32(1)])
            sd2 = cutlass.Float32(trellis_rotations[sd_base + Int32(2)])
            sd3 = cutlass.Float32(trellis_rotations[sd_base + Int32(3)])
            unit_alpha = cutlass.Float32(1.0)
            tr_chunk = lane >> Int32(3)
            tr_chunk_lane = lane & Int32(7)
            tr_slot = tr_chunk & Int32(1)
            for row_it in cutlass.range_constexpr(self.tile_m // self.num_warps):
                seam_row = warp_idx * Int32(self.tile_m // self.num_warps) + Int32(
                    row_it
                )
                row_addr = epilogue_base + (
                    seam_row * Int32(self.tile_n) + lane * Int32(4)
                ) * Int32(2)
                up_addr = up_tile_base + (
                    seam_row * Int32(self.tile_n) + lane * Int32(4)
                ) * Int32(2)
                if cutlass.const_expr(self.trellis_intermediate_hadamard):
                    aa0 = cutlass.Float32(0.0)
                    aa1 = cutlass.Float32(0.0)
                    bb0 = cutlass.Float32(0.0)
                    bb1 = cutlass.Float32(0.0)
                    for _pb in cutlass.range_constexpr(2):
                        tr_ci = (
                            Int32(_pb * 64)
                            + ((tr_chunk >> Int32(1)) << Int32(5))
                            + tr_chunk_lane * Int32(4)
                        )
                        src_base = epilogue_base + (
                            seam_row * Int32(self.tile_n) + tr_ci
                        ) * Int32(2)
                        if tr_slot != Int32(0):
                            src_base = up_tile_base + (
                                seam_row * Int32(self.tile_n) + tr_ci
                            ) * Int32(2)
                        p0 = ld_shared_bf16_to_f32(src_base)
                        p1 = ld_shared_bf16_to_f32(src_base + Int32(2))
                        p2 = ld_shared_bf16_to_f32(src_base + Int32(4))
                        p3 = ld_shared_bf16_to_f32(src_base + Int32(6))
                        h0, h1, h2, h3 = _w4a8_had128_quad(p0, p1, p2, p3, lane)
                        tr_coord = output_tile * Int32(128) + tr_ci
                        tr_scale = (
                            expert_idx * (Int32(6) * tr_isz)
                            + tr_slot * tr_isz
                            + tr_coord
                        )
                        h0 = h0 * cutlass.Float32(trellis_rotations[tr_scale])
                        h1 = h1 * cutlass.Float32(
                            trellis_rotations[tr_scale + Int32(1)]
                        )
                        h2 = h2 * cutlass.Float32(
                            trellis_rotations[tr_scale + Int32(2)]
                        )
                        h3 = h3 * cutlass.Float32(
                            trellis_rotations[tr_scale + Int32(3)]
                        )
                        h0, h1, h2, h3 = _w4a8_had128_quad(h0, h1, h2, h3, lane)
                        tr_sign = (
                            expert_idx * (Int32(6) * tr_isz)
                            + Int32(3) * tr_isz
                            + output_tile * Int32(256)
                            + Int32(_pb * 128)
                            + lane * Int32(4)
                        )
                        h0 = h0 * cutlass.Float32(trellis_rotations[tr_sign])
                        h1 = h1 * cutlass.Float32(trellis_rotations[tr_sign + Int32(1)])
                        h2 = h2 * cutlass.Float32(trellis_rotations[tr_sign + Int32(2)])
                        h3 = h3 * cutlass.Float32(trellis_rotations[tr_sign + Int32(3)])
                        s0 = self._activated_value(h0, h1, unit_alpha)
                        s1 = self._activated_value(h2, h3, unit_alpha)
                        if cutlass.const_expr(_pb == 0):
                            aa0 = s0
                            aa1 = s1
                        else:
                            bb0 = s0
                            bb1 = s1
                    src0 = (lane & Int32(15)) << Int32(1)
                    src1 = src0 + Int32(1)
                    av0 = cute.arch.shuffle_sync(aa0, src0)
                    av1 = cute.arch.shuffle_sync(aa1, src0)
                    av2 = cute.arch.shuffle_sync(aa0, src1)
                    av3 = cute.arch.shuffle_sync(aa1, src1)
                    bv0 = cute.arch.shuffle_sync(bb0, src0)
                    bv1 = cute.arch.shuffle_sync(bb1, src0)
                    bv2 = cute.arch.shuffle_sync(bb0, src1)
                    bv3 = cute.arch.shuffle_sync(bb1, src1)
                    o0 = av0
                    o1 = av1
                    o2 = av2
                    o3 = av3
                    if lane >= Int32(16):
                        o0 = bv0
                        o1 = bv1
                        o2 = bv2
                        o3 = bv3
                    tr_col = output_tile * Int32(128) + lane * Int32(4)
                    tr_ub = (
                        expert_idx * (Int32(6) * tr_isz) + Int32(5) * tr_isz + tr_col
                    )
                    o0 = o0 * cutlass.Float32(trellis_rotations[tr_ub])
                    o1 = o1 * cutlass.Float32(trellis_rotations[tr_ub + Int32(1)])
                    o2 = o2 * cutlass.Float32(trellis_rotations[tr_ub + Int32(2)])
                    o3 = o3 * cutlass.Float32(trellis_rotations[tr_ub + Int32(3)])
                    o0, o1, o2, o3 = _w4a8_had128_quad(o0, o1, o2, o3, lane)
                    tr_dn = (
                        expert_idx * (Int32(6) * tr_isz) + Int32(2) * tr_isz + tr_col
                    )
                    o0 = o0 * cutlass.Float32(trellis_rotations[tr_dn])
                    o1 = o1 * cutlass.Float32(trellis_rotations[tr_dn + Int32(1)])
                    o2 = o2 * cutlass.Float32(trellis_rotations[tr_dn + Int32(2)])
                    o3 = o3 * cutlass.Float32(trellis_rotations[tr_dn + Int32(3)])
                    o0, o1, o2, o3 = _w4a8_had128_quad(o0, o1, o2, o3, lane)
                    st_shared_u32(row_addr, pack_f32x2_to_bfloat2(o0, o1))
                    st_shared_u32(row_addr + Int32(4), pack_f32x2_to_bfloat2(o2, o3))
                else:
                    g0 = ld_shared_bf16_to_f32(row_addr)
                    g1 = ld_shared_bf16_to_f32(row_addr + Int32(2))
                    g2 = ld_shared_bf16_to_f32(row_addr + Int32(4))
                    g3 = ld_shared_bf16_to_f32(row_addr + Int32(6))
                    u0 = ld_shared_bf16_to_f32(up_addr)
                    u1 = ld_shared_bf16_to_f32(up_addr + Int32(2))
                    u2 = ld_shared_bf16_to_f32(up_addr + Int32(4))
                    u3 = ld_shared_bf16_to_f32(up_addr + Int32(6))
                    gh0, gh1, gh2, gh3 = _w4a8_had128_quad(g0, g1, g2, g3, lane)
                    uh0, uh1, uh2, uh3 = _w4a8_had128_quad(u0, u1, u2, u3, lane)
                    a0 = self._activated_value(gh0 * rg0, uh0 * ru0, unit_alpha) * sd0
                    a1 = self._activated_value(gh1 * rg1, uh1 * ru1, unit_alpha) * sd1
                    a2 = self._activated_value(gh2 * rg2, uh2 * ru2, unit_alpha) * sd2
                    a3 = self._activated_value(gh3 * rg3, uh3 * ru3, unit_alpha) * sd3
                    o0, o1, o2, o3 = _w4a8_had128_quad(a0, a1, a2, a3, lane)
                    st_shared_u32(row_addr, pack_f32x2_to_bfloat2(o0, o1))
                    st_shared_u32(row_addr + Int32(4), pack_f32x2_to_bfloat2(o2, o3))
        else:
            # W32.1-1B: Under icache_v2, _dispatch_m128_task's ladder guarantees
            # blk < guaranteed_full_blocks is strictly < valid_rows; prune dead guards.
            if cutlass.const_expr(compute_m == 128):
                guaranteed_full_blocks = (
                    7
                    if (
                        self.fine_m_ladder
                        and self.icache_opt
                        and not self.p1_drop_m112
                    )
                    else 6
                )
            elif cutlass.const_expr(compute_m == 96):
                guaranteed_full_blocks = 5 if self.fine_m_ladder else 4
            else:
                guaranteed_full_blocks = m_blocks - 1
            if cutlass.const_expr(self.p1_epilogue_compact):
                # W32.2-3A: Compact unroll=1 SwiGLU epilogue (keeps M112, prunes
                # dead row < valid_rows guard on blk < guaranteed_full_blocks,
                # shrinks P1 .text below 128 KiB L1 I-cache with STACK == 0 B).
                if cutlass.const_expr(guaranteed_full_blocks > 0):
                    for blk in cutlass.range(guaranteed_full_blocks, unroll=1):
                        row_lo = warp_row_base + (blk << Int32(4)) + q
                        row_hi = row_lo + Int32(8)
                        for nt in cutlass.range(n_fragments, unroll=1):
                            epi_col = col_base + (nt << Int32(3))
                            idx = blk * Int32(n_fragments) + nt
                            gf_0 = gate_acc[0][0]
                            uf_0 = up_acc[0][0]
                            g0, g1, g2, g3 = gf_0[0], gf_0[1], gf_0[2], gf_0[3]
                            u0, u1, u2, u3 = uf_0[0], uf_0[1], uf_0[2], uf_0[3]
                            for b_i in cutlass.range_constexpr(guaranteed_full_blocks):
                                for nt_i in cutlass.range_constexpr(n_fragments):
                                    if cutlass.const_expr(b_i != 0 or nt_i != 0):
                                        match = idx == Int32(b_i * n_fragments + nt_i)
                                        gf_s = gate_acc[b_i][nt_i]
                                        uf_s = up_acc[b_i][nt_i]
                                        g0 = gf_s[0] if match else g0
                                        g1 = gf_s[1] if match else g1
                                        g2 = gf_s[2] if match else g2
                                        g3 = gf_s[3] if match else g3
                                        u0 = uf_s[0] if match else u0
                                        u1 = uf_s[1] if match else u1
                                        u2 = uf_s[2] if match else u2
                                        u3 = uf_s[3] if match else u3
                            act0 = self._activated_value(g0, u0, alpha_value)
                            act1 = self._activated_value(g1, u1, alpha_value)
                            act2 = self._activated_value(g2, u2, alpha_value)
                            act3 = self._activated_value(g3, u3, alpha_value)
                            st_shared_u32(
                                epilogue_base
                                + (row_lo * Int32(self.epi_row_stride) + epi_col)
                                * Int32(2),
                                pack_f32x2_to_bfloat2(act0, act1),
                            )
                            st_shared_u32(
                                epilogue_base
                                + (row_hi * Int32(self.epi_row_stride) + epi_col)
                                * Int32(2),
                                pack_f32x2_to_bfloat2(act2, act3),
                            )
                for blk in cutlass.range_constexpr(guaranteed_full_blocks, m_blocks):
                    row_lo = warp_row_base + Int32(blk * 16) + q
                    row_hi = row_lo + Int32(8)
                    for nt in cutlass.range(n_fragments, unroll=1):
                        epi_col = col_base + (nt << Int32(3))
                        gf_0 = gate_acc[blk][0]
                        uf_0 = up_acc[blk][0]
                        g0, g1, g2, g3 = gf_0[0], gf_0[1], gf_0[2], gf_0[3]
                        u0, u1, u2, u3 = uf_0[0], uf_0[1], uf_0[2], uf_0[3]
                        for nt_i in cutlass.range_constexpr(1, n_fragments):
                            is_nt = nt == Int32(nt_i)
                            gf_s = gate_acc[blk][nt_i]
                            uf_s = up_acc[blk][nt_i]
                            g0 = gf_s[0] if is_nt else g0
                            g1 = gf_s[1] if is_nt else g1
                            g2 = gf_s[2] if is_nt else g2
                            g3 = gf_s[3] if is_nt else g3
                            u0 = uf_s[0] if is_nt else u0
                            u1 = uf_s[1] if is_nt else u1
                            u2 = uf_s[2] if is_nt else u2
                            u3 = uf_s[3] if is_nt else u3
                        if row_lo < valid_rows:
                            act0 = self._activated_value(g0, u0, alpha_value)
                            act1 = self._activated_value(g1, u1, alpha_value)
                            st_shared_u32(
                                epilogue_base
                                + (row_lo * Int32(self.epi_row_stride) + epi_col)
                                * Int32(2),
                                pack_f32x2_to_bfloat2(act0, act1),
                            )
                        if row_hi < valid_rows:
                            act2 = self._activated_value(g2, u2, alpha_value)
                            act3 = self._activated_value(g3, u3, alpha_value)
                            st_shared_u32(
                                epilogue_base
                                + (row_hi * Int32(self.epi_row_stride) + epi_col)
                                * Int32(2),
                                pack_f32x2_to_bfloat2(act2, act3),
                            )
            else:
                for nt in cutlass.range_constexpr(n_fragments):
                    epi_col = col_base + Int32(nt * 8)
                    for blk in cutlass.range_constexpr(m_blocks):
                        row_lo = warp_row_base + Int32(blk * 16) + q
                        row_hi = row_lo + Int32(8)
                        if skip_tail_mma:
                            st_shared_u32(
                                epilogue_base
                                + (row_lo * Int32(self.epi_row_stride) + epi_col)
                                * Int32(2),
                                Uint32(0),
                            )
                            st_shared_u32(
                                epilogue_base
                                + (row_hi * Int32(self.epi_row_stride) + epi_col)
                                * Int32(2),
                                Uint32(0),
                            )
                        else:
                            gate_fragment = gate_acc[blk][nt]
                            up_fragment = up_acc[blk][nt]
                            need_row_guard = self.icache_opt and (
                                not self.icache_v2 or blk >= guaranteed_full_blocks
                            )
                            if cutlass.const_expr(need_row_guard):
                                if row_lo < valid_rows:
                                    act0 = self._activated_value(
                                        gate_fragment[0], up_fragment[0], alpha_value
                                    )
                                    act1 = self._activated_value(
                                        gate_fragment[1], up_fragment[1], alpha_value
                                    )
                                    st_shared_u32(
                                        epilogue_base
                                        + (row_lo * Int32(self.epi_row_stride) + epi_col)
                                        * Int32(2),
                                        pack_f32x2_to_bfloat2(act0, act1),
                                    )
                                if row_hi < valid_rows:
                                    act2 = self._activated_value(
                                        gate_fragment[2], up_fragment[2], alpha_value
                                    )
                                    act3 = self._activated_value(
                                        gate_fragment[3], up_fragment[3], alpha_value
                                    )
                                    st_shared_u32(
                                        epilogue_base
                                        + (row_hi * Int32(self.epi_row_stride) + epi_col)
                                        * Int32(2),
                                        pack_f32x2_to_bfloat2(act2, act3),
                                    )
                            else:
                                act0 = self._activated_value(
                                    gate_fragment[0], up_fragment[0], alpha_value
                                )
                                act1 = self._activated_value(
                                    gate_fragment[1], up_fragment[1], alpha_value
                                )
                                act2 = self._activated_value(
                                    gate_fragment[2], up_fragment[2], alpha_value
                                )
                                act3 = self._activated_value(
                                    gate_fragment[3], up_fragment[3], alpha_value
                                )
                                st_shared_u32(
                                    epilogue_base
                                    + (row_lo * Int32(self.epi_row_stride) + epi_col)
                                    * Int32(2),
                                    pack_f32x2_to_bfloat2(act0, act1),
                                )
                                st_shared_u32(
                                    epilogue_base
                                    + (row_hi * Int32(self.epi_row_stride) + epi_col)
                                    * Int32(2),
                                    pack_f32x2_to_bfloat2(act2, act3),
                                )

        self._compute_sync()
        if cutlass.const_expr(skip_global_epilogue):
            return stage, stage_phase

        physical_row_base = Int64(source_m_tile) * Int64(self.source_tile_m) + Int64(
            m_half * self.tile_m
        )
        words_per_row = intermediate_tiles * Int32(32)
        if cutlass.const_expr(is_m128_n64):
            subgroup_lane = tid & Int32(3)
            rows_per_iter = self.compute_threads // 4
            row_iters = (compute_m + rows_per_iter - 1) // rows_per_iter
            intermediate_u16 = cute.recast_tensor(intermediate_u32, Uint16)
            physical_tile = output_tile >> Int32(1)
            packed_half = output_tile & Int32(1)
            for row_iter in cutlass.range_constexpr(row_iters):
                row = (tid >> Int32(2)) + Int32(row_iter * rows_per_iter)
                warp_first_row = warp_idx * Int32(8) + Int32(row_iter * rows_per_iter)
                if warp_first_row < valid_rows:
                    scale_word = Uint32(0)
                    for block in cutlass.range_constexpr(2):
                        values = cute.make_rmem_tensor((8,), cutlass.Float32)
                        block_max = cutlass.Float32(0.0)
                        if row < valid_rows:
                            w0, w1, w2, w3 = ld_shared_v4_u32(
                                epilogue_base
                                + (
                                    row * Int32(self.epi_row_stride)
                                    + Int32(block * 32)
                                    + subgroup_lane * Int32(8)
                                )
                                * Int32(2)
                            )
                            values[0] = u32_as_f32(w0 << Uint32(16))
                            values[1] = u32_as_f32(w0 & Uint32(0xFFFF0000))
                            values[2] = u32_as_f32(w1 << Uint32(16))
                            values[3] = u32_as_f32(w1 & Uint32(0xFFFF0000))
                            values[4] = u32_as_f32(w2 << Uint32(16))
                            values[5] = u32_as_f32(w2 & Uint32(0xFFFF0000))
                            values[6] = u32_as_f32(w3 << Uint32(16))
                            values[7] = u32_as_f32(w3 & Uint32(0xFFFF0000))
                            for elem in cutlass.range_constexpr(8):
                                block_max = fmax_f32(block_max, fabs_f32(values[elem]))
                        else:
                            for elem in cutlass.range_constexpr(8):
                                values[elem] = cutlass.Float32(0.0)
                        for shift in cutlass.range_constexpr(2):
                            block_max = fmax_f32(
                                block_max,
                                cute.arch.shuffle_sync_bfly(
                                    block_max, offset=1 << shift
                                ),
                            )
                        _, scale_byte = pow2_ceil_ue8m0(
                            block_max * cutlass.Float32(1.0 / FLOAT8_E4M3_MAX)
                        )
                        inv_scale = ue8m0_to_output_scale(scale_byte)
                        dst_word = (
                            (physical_row_base + Int64(row)) * Int64(words_per_row)
                            + Int64(output_tile * Int32(16))
                            + Int64(block * 8)
                            + Int64(subgroup_lane * Int32(2))
                        )
                        if cutlass.const_expr(self.tma_intermediate):
                            if (rows_capacity & Int32(127)) == Int32(0):
                                vec = Int32(block * 2) + (subgroup_lane >> Int32(1))
                                physical_vec = vec ^ ((row >> Int32(1)) & Int32(3))
                                swiz_word = (physical_vec << Int32(2)) + (
                                    (subgroup_lane & Int32(1)) << Int32(1)
                                )
                                dst_word = (
                                    (
                                        Int64(source_m_tile)
                                        * Int64(intermediate_tiles * Int32(2))
                                        + Int64(output_tile)
                                    )
                                    * Int64(2048)
                                    + Int64(row * Int32(16) + swiz_word)
                                )
                        if row < valid_rows:
                            pw0 = cvt_f32x4_to_e4m3x4(
                                values[0] * inv_scale,
                                values[1] * inv_scale,
                                values[2] * inv_scale,
                                values[3] * inv_scale,
                            )
                            pw1 = cvt_f32x4_to_e4m3x4(
                                values[4] * inv_scale,
                                values[5] * inv_scale,
                                values[6] * inv_scale,
                                values[7] * inv_scale,
                            )
                            st_global_v2_u32(
                                get_ptr_as_int64(intermediate_u32, dst_word),
                                pw0,
                                pw1,
                            )
                        scale_word = scale_word | (
                            (scale_byte & Uint32(0xFF)) << Uint32(block * 8)
                        )
                    if row < valid_rows and subgroup_lane == Int32(0):
                        sf_base = Int64(rows_capacity) * Int64(words_per_row)
                        sf_u16_idx = (
                            sf_base
                            + Int64(physical_tile) * Int64(rows_capacity)
                            + physical_row_base
                            + Int64(row)
                        ) * Int64(2) + Int64(packed_half)
                        intermediate_u16[sf_u16_idx] = Uint16(
                            scale_word & Uint32(0xFFFF)
                        )
        elif cutlass.const_expr(
            self.n64_repacked and self.tile_m == 64 and not self.w4a8_trellis
        ):
            subgroup_lane = tid % Int32(4)
            for row_iter in cutlass.range_constexpr(
                self.tile_m * 4 // self.threads_per_cta
            ):
                row = tid // Int32(4) + Int32(row_iter * (self.threads_per_cta // 4))
                warp_first_row = warp_idx * Int32(8) + Int32(
                    row_iter * (self.threads_per_cta // 4)
                )
                if warp_first_row < valid_rows:
                    scale_word = Uint32(0)
                    for block in cutlass.range_constexpr(self.tile_n // 32):
                        values = cute.make_rmem_tensor((8,), cutlass.Float32)
                        block_max = cutlass.Float32(0.0)
                        for elem in cutlass.range_constexpr(8):
                            value = cutlass.Float32(0.0)
                            if row < valid_rows:
                                value = ld_shared_bf16_to_f32(
                                    epilogue_base
                                    + (
                                        row * Int32(self.tile_n)
                                        + Int32(block * 32 + elem)
                                        + subgroup_lane * Int32(8)
                                    )
                                    * Int32(2)
                                )
                            values[elem] = value
                            block_max = fmax_f32(block_max, fabs_f32(value))
                        for shift in cutlass.range_constexpr(2):
                            block_max = fmax_f32(
                                block_max,
                                cute.arch.shuffle_sync_bfly(
                                    block_max, offset=1 << shift
                                ),
                            )
                        _, scale_byte = pow2_ceil_ue8m0(
                            block_max * cutlass.Float32(1.0 / FLOAT8_E4M3_MAX)
                        )
                        inv_scale = ue8m0_to_output_scale(scale_byte)
                        dst_word = (
                            (physical_row_base + row) * words_per_row
                            + output_tile * Int32(self.tile_n // 4)
                            + Int32(block * 8)
                            + subgroup_lane * Int32(2)
                        )
                        if row < valid_rows:
                            pw0 = cvt_f32x4_to_e4m3x4(
                                values[0] * inv_scale,
                                values[1] * inv_scale,
                                values[2] * inv_scale,
                                values[3] * inv_scale,
                            )
                            pw1 = cvt_f32x4_to_e4m3x4(
                                values[4] * inv_scale,
                                values[5] * inv_scale,
                                values[6] * inv_scale,
                                values[7] * inv_scale,
                            )
                            st_global_v2_u32(
                                get_ptr_as_int64(intermediate_u32, Int64(dst_word)),
                                pw0,
                                pw1,
                            )
                        scale_word = scale_word | (
                            (scale_byte & Uint32(0xFF)) << Uint32(block * 8)
                        )
                    if row < valid_rows and subgroup_lane == Int32(0):
                        sf_base = Int64(rows_capacity) * Int64(words_per_row)
                        intermediate_u32[
                            sf_base
                            + Int64(output_tile) * Int64(rows_capacity)
                            + physical_row_base
                            + row
                        ] = scale_word
        else:
            if tid < valid_rows:
                scale_word = Uint32(0)
                for block in cutlass.range_constexpr(self.tile_n // 32):
                    values = cute.make_rmem_tensor((32,), cutlass.Float32)
                    block_max = cutlass.Float32(0.0)
                    for elem in cutlass.range_constexpr(32):
                        value = ld_shared_bf16_to_f32(
                            epilogue_base
                            + (tid * Int32(self.tile_n) + Int32(block * 32 + elem))
                            * Int32(2)
                        )
                        values[elem] = value
                        abs_value = fabs_f32(value)
                        if abs_value > block_max:
                            block_max = abs_value
                    if cutlass.const_expr(self.w4a8_trellis):
                        payload, scale_byte = quantize_block_fp8_mx(
                            _w4a8_trellis_permute_k32(values), block_max
                        )
                    else:
                        payload, scale_byte = quantize_block_fp8_mx(values, block_max)
                    dst_word = (
                        (physical_row_base + tid) * words_per_row
                        + output_tile * Int32(self.tile_n // 4)
                        + Int32(block * 8)
                    )
                    for word in cutlass.range_constexpr(8):
                        intermediate_u32[dst_word + Int32(word)] = payload[word]
                    scale_word = scale_word | (
                        (scale_byte & Uint32(0xFF)) << Uint32(block * 8)
                    )

                sf_base = Int64(rows_capacity) * Int64(words_per_row)
                intermediate_u32[
                    sf_base
                    + Int64(output_tile) * Int64(rows_capacity)
                    + physical_row_base
                    + tid
                ] = scale_word

        return stage, stage_phase

    @cute.jit
    def _store_epilogue_m128_n64(
        self,
        intermediate_u32: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        source_m_tile: Int32,
        m_half: Int32,
        output_tile: Int32,
        valid_rows: Int32,
        rows_capacity: Int32,
        intermediate_tiles: Int32,
    ):
        """Shared out-of-line SMEM->MXFP8 quant+store epilogue for M128xN64 (W32-1B).

        Factored out of the compute_m dispatch tree so the quant+store loop is
        emitted ONCE instead of 7-8x, uses BF16x2 HABS2/HMAX2 before FP32
        conversion, and makes tma_intermediate alignment compile-time const_expr.
        """
        epilogue_base = smem_base
        physical_row_base = Int64(source_m_tile) * Int64(self.source_tile_m) + Int64(
            m_half * self.tile_m
        )
        words_per_row = intermediate_tiles * Int32(32)
        subgroup_lane = tid & Int32(3)
        rows_per_iter = self.compute_threads // 4
        intermediate_u16 = cute.recast_tensor(intermediate_u32, Uint16)
        physical_tile = output_tile >> Int32(1)
        packed_half = output_tile & Int32(1)
        sf_tile_base = (
            Int64(rows_capacity) * Int64(words_per_row)
            + Int64(physical_tile) * Int64(rows_capacity)
            + physical_row_base
        )
        tma_tile_word_base = Int64(0)
        if cutlass.const_expr(self.tma_intermediate):
            tma_tile_word_base = (
                Int64(source_m_tile) * Int64(intermediate_tiles * Int32(2))
                + Int64(output_tile)
            ) * Int64(2048)
        row_base = Int32(0)
        while row_base < valid_rows:
            row = (tid >> Int32(2)) + row_base
            warp_first_row = warp_idx * Int32(8) + row_base
            if warp_first_row < valid_rows:
                scale_word = Uint32(0)
                for block in cutlass.range_constexpr(2):
                    w0 = Uint32(0)
                    w1 = Uint32(0)
                    w2 = Uint32(0)
                    w3 = Uint32(0)
                    block_max = cutlass.Float32(0.0)
                    if row < valid_rows:
                        w0, w1, w2, w3 = ld_shared_v4_u32(
                            epilogue_base
                            + (
                                row * Int32(self.epi_row_stride)
                                + Int32(block * 32)
                                + subgroup_lane * Int32(8)
                            )
                            * Int32(2)
                        )
                        m01 = bfloat2_hmax2(bfloat2_habs2(w0), bfloat2_habs2(w1))
                        m23 = bfloat2_hmax2(bfloat2_habs2(w2), bfloat2_habs2(w3))
                        block_max = bfloat2_hmax_to_f32(bfloat2_hmax2(m01, m23))
                    for shift in cutlass.range_constexpr(2):
                        block_max = fmax_f32(
                            block_max,
                            cute.arch.shuffle_sync_bfly(
                                block_max, offset=1 << shift
                            ),
                        )
                    _, scale_byte = pow2_ceil_ue8m0(
                        block_max * cutlass.Float32(1.0 / FLOAT8_E4M3_MAX)
                    )
                    inv_scale = ue8m0_to_output_scale(scale_byte)
                    if row < valid_rows:
                        if cutlass.const_expr(self.tma_intermediate):
                            vec = Int32(block * 2) + (subgroup_lane >> Int32(1))
                            physical_vec = vec ^ ((row >> Int32(1)) & Int32(3))
                            swiz_word = (physical_vec << Int32(2)) + (
                                (subgroup_lane & Int32(1)) << Int32(1)
                            )
                            dst_word = tma_tile_word_base + Int64(
                                row * Int32(16) + swiz_word
                            )
                        else:
                            dst_word = (
                                (physical_row_base + Int64(row)) * Int64(words_per_row)
                                + Int64(output_tile * Int32(16))
                                + Int64(block * 8)
                                + Int64(subgroup_lane * Int32(2))
                            )
                        pw0 = cvt_f32x4_to_e4m3x4(
                            u32_as_f32(w0 << Uint32(16)) * inv_scale,
                            u32_as_f32(w0 & Uint32(0xFFFF0000)) * inv_scale,
                            u32_as_f32(w1 << Uint32(16)) * inv_scale,
                            u32_as_f32(w1 & Uint32(0xFFFF0000)) * inv_scale,
                        )
                        pw1 = cvt_f32x4_to_e4m3x4(
                            u32_as_f32(w2 << Uint32(16)) * inv_scale,
                            u32_as_f32(w2 & Uint32(0xFFFF0000)) * inv_scale,
                            u32_as_f32(w3 << Uint32(16)) * inv_scale,
                            u32_as_f32(w3 & Uint32(0xFFFF0000)) * inv_scale,
                        )
                        st_global_v2_u32(
                            get_ptr_as_int64(intermediate_u32, dst_word),
                            pw0,
                            pw1,
                        )
                    scale_word = scale_word | (
                        (scale_byte & Uint32(0xFF)) << Uint32(block * 8)
                    )
                if row < valid_rows and subgroup_lane == Int32(0):
                    sf_u16_idx = (sf_tile_base + Int64(row)) * Int64(2) + Int64(
                        packed_half
                    )
                    intermediate_u16[sf_u16_idx] = Uint16(
                        scale_word & Uint32(0xFFFF)
                    )
            row_base += Int32(rows_per_iter)

    @cute.jit
    def _dispatch_m128_task(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        intermediate_u32: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        alpha: cute.Tensor,
        input_global_scale: cute.Tensor,
        trellis_lut: cute.Tensor,
        trellis_rotations: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        source_m_tile: Int32,
        m_half: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        valid_rows: Int32,
        rows_capacity: Int32,
        input_k128_tiles: Int32,
        intermediate_tiles: Int32,
        packed_w13_tiles: Int32,
        a_row_stride_words: Int32,
        sfa_row_stride_bytes: Int32,
        mbar_base=None,
        l2_policy=None,
        mbar_stage: Int32 = Int32(0),
        mbar_phase: Int32 = Int32(0),
        preloaded_csf_pair_bases=None,
    ):
        task_args = (
            packed_a_u32,
            scale_storage,
            w13_rp,
            w13_sfb_rp,
            intermediate_u32,
            token_map,
            token_weights,
            alpha,
            input_global_scale,
            trellis_lut,
            trellis_rotations,
            smem_base,
            tid,
            warp_idx,
            source_m_tile,
            m_half,
            expert_idx,
            output_tile,
            valid_rows,
            rows_capacity,
            input_k128_tiles,
            intermediate_tiles,
            packed_w13_tiles,
            a_row_stride_words,
            sfa_row_stride_bytes,
        )
        task_kw = dict(
            mbar_base=mbar_base,
            l2_policy=l2_policy,
            mbar_stage=mbar_stage,
            mbar_phase=mbar_phase,
            skip_global_epilogue=self.icache_opt,
            preloaded_csf_pair_bases=preloaded_csf_pair_bases,
        )
        if valid_rows <= Int32(16):
            mbar_stage, mbar_phase = self._run_task(*task_args, 16, **task_kw)
        elif valid_rows <= Int32(32):
            mbar_stage, mbar_phase = self._run_task(*task_args, 32, **task_kw)
        elif valid_rows <= Int32(48):
            mbar_stage, mbar_phase = self._run_task(*task_args, 48, **task_kw)
        elif valid_rows <= Int32(64):
            mbar_stage, mbar_phase = self._run_task(*task_args, 64, **task_kw)
        elif cutlass.const_expr(self.fine_m_ladder) and valid_rows <= Int32(80):
            mbar_stage, mbar_phase = self._run_task(*task_args, 80, **task_kw)
        elif valid_rows <= Int32(96):
            mbar_stage, mbar_phase = self._run_task(*task_args, 96, **task_kw)
        elif cutlass.const_expr(
            self.fine_m_ladder and self.icache_opt and not self.p1_drop_m112
        ) and valid_rows <= Int32(112):
            mbar_stage, mbar_phase = self._run_task(*task_args, 112, **task_kw)
        else:
            mbar_stage, mbar_phase = self._run_task(*task_args, 128, **task_kw)
        if cutlass.const_expr(self.icache_opt):
            self._store_epilogue_m128_n64(
                intermediate_u32,
                smem_base,
                tid,
                warp_idx,
                source_m_tile,
                m_half,
                output_tile,
                valid_rows,
                rows_capacity,
                intermediate_tiles,
            )
            if cutlass.const_expr(self.use_tma_b):
                cute.arch.fence_view_async_shared()
            cute.arch.sync_threads()
        return mbar_stage, mbar_phase

    @cute.kernel
    def kernel(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        intermediate_u32: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        alpha: cute.Tensor,
        input_global_scale: cute.Tensor,
        trellis_lut: cute.Tensor,
        trellis_rotations: cute.Tensor,
        input_k128_tiles: cutlass.Int32,
        intermediate_tiles: cutlass.Int32,
        packed_w13_tiles: cutlass.Int32,
        a_row_stride_words: cutlass.Int32,
        sfa_row_stride_bytes: cutlass.Int32,
        task_head: cute.Tensor | None = None,
        p2_task_head: cute.Tensor | None = None,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        _, _, bidz = cute.arch.block_idx()
        _, _, gdimz = cute.arch.grid_dim()
        tid = Int32(tidx)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self._region_words],
                1024,
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        if cutlass.const_expr(self.w4a8_trellis and not self.trellis_direct_lut):
            trellis_lut_u32 = cute.recast_tensor(trellis_lut, cutlass.Uint32)
            lut_copy_i = Int32(tidx)
            while lut_copy_i < Int32(1024):
                st_shared_u32(
                    smem_base
                    + Int32(self.trellis_lut_offset)
                    + (lut_copy_i << Int32(2)),
                    Uint32(trellis_lut_u32[lut_copy_i]),
                )
                lut_copy_i += Int32(self.threads_per_cta)
            cute.arch.sync_threads()

        rows_capacity = Int32(token_map.shape[0])
        if cutlass.const_expr(self.tile_n == 64):
            output_tiles = intermediate_tiles * Int32(2)
            if cutlass.const_expr(self.n64_tail):
                output_tiles -= Int32(1)
        else:
            output_tiles = intermediate_tiles
        num_experts = Int32(expert_tile_base.shape[0] - 1)
        use_dyn = self.fast_m128_src and task_head is not None
        slot_smem = smem_base + Int32(self.slot_smem_offset)
        mbar_base = None
        l2_policy_evict_first = None
        l2_policy_normal = None
        if cutlass.const_expr(self.use_tma_b):
            mbar_base = cute.make_ptr(
                cutlass.Int64,
                smem_base + Int32(self.mbar_offset),
                cute.AddressSpace.smem,
                assumed_align=8,
            )
            l2_policy_evict_first = create_l2_evict_first_policy()
            if cutlass.const_expr(
                self.l2_multitile or self.pair2_mtile or self.l2_fix
            ):
                l2_policy_normal = create_l2_evict_normal_policy()
            if tid == Int32(0):
                for s in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(mbar_base + Int32(s), Int32(1))
            cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(p2_task_head is not None):
            if Int32(bidz) == Int32(0) and tid == Int32(0):
                p2_task_head[Int32(0)] = Int32(0)
        source_m_tiles = expert_tile_base[num_experts].to(Int32)
        total_source_halves = source_m_tiles * Int32(self.source_halves)
        task_tail = total_source_halves * output_tiles
        claim_tid = Int32(self.threads_per_cta - 1)
        task_slot = Int32(bidz)
        slot_buf = Int32(0)
        if cutlass.const_expr(use_dyn):
            if task_tail > Int32(0):
                if tid == claim_tid:
                    st_shared_u32(
                        slot_smem,
                        Uint32(
                            atomic_add_global_i32(
                                get_ptr_as_int64(task_head, Int32(0)), Int32(1)
                            )
                        ),
                    )
                cute.arch.sync_threads()
                task_slot = ld_shared_u32(slot_smem).to(Int32)
            else:
                if cutlass.const_expr(self.use_tma_b):
                    cute.arch.sync_threads()
                task_slot = task_tail
        elif cutlass.const_expr(self.use_tma_b):
            cute.arch.sync_threads()
        mbar_stage = Int32(0)
        mbar_phase = Int32(0)
        while task_slot < task_tail:
            next_slot_buf = Int32(1) - slot_buf
            if cutlass.const_expr(use_dyn):
                # Overlap next task's global atomicAdd with current task compute
                # using 2-slot ping-pong SMEM on the last thread (never stalling
                # warp 0's TMA/token_map issue). _run_task's trailing sync_threads
                # publishes slot_smem[next_slot_buf] with zero extra barriers.
                if tid == claim_tid:
                    next_slot_val = (
                        atomic_add_global_i32(
                            get_ptr_as_int64(task_head, Int32(0)), Int32(1)
                        )
                        if task_slot + Int32(1) < task_tail
                        else task_tail
                    )
                    st_shared_u32(
                        slot_smem + (next_slot_buf << Int32(2)),
                        Uint32(next_slot_val),
                    )
            output_tile = Int32(0)
            source_half = Int32(0)
            if cutlass.const_expr(self.fast_m128_src):
                # Strip N64 output tiles in even groups (default 12; env B12X_W4A8_P1_GROUP_N
                # allows 4, 6, 12) so paired u16 scale halves never split across strips.
                group_n = Int32(self.p1_group_n)
                full_strips = output_tiles // group_n
                strip_tasks = total_source_halves * group_n
                full_strip_tasks = full_strips * strip_tasks
                if task_slot < full_strip_tasks:
                    strip_idx = task_slot // strip_tasks
                    rem = task_slot % strip_tasks
                    output_tile = strip_idx * group_n + (rem % group_n)
                    source_half = rem // group_n
                else:
                    rem_n = cutlass.max(output_tiles - full_strips * group_n, Int32(1))
                    rem = task_slot - full_strip_tasks
                    output_tile = full_strips * group_n + (rem % rem_n)
                    source_half = rem // rem_n
            else:
                output_tile = task_slot % output_tiles
                source_half = task_slot // output_tiles
            m_half = source_half % Int32(self.source_halves)
            source_m_tile = source_half // Int32(self.source_halves)
            phase1_meta = source_m_tile * intermediate_tiles
            expert_idx = task_expert[phase1_meta].to(Int32)
            if cutlass.const_expr(self.pair2_mtile):
                # W32-1A: Same-CTA Pair-2 expert M-tile scheduling.
                # Odd local M-tiles skip immediately (~20 cycles); even local
                # M-tiles run Tile 0 with evict_normal (if paired) then Tile 1
                # immediately on the same CTA with evict_first so W13 hits L2.
                expert_base = expert_tile_base[expert_idx].to(Int32)
                expert_end = expert_tile_base[expert_idx + Int32(1)].to(Int32)
                local_idx = source_m_tile - expert_base
                if (local_idx & Int32(1)) == Int32(0):
                    has_pair = source_m_tile + Int32(1) < expert_end
                    hoisted_csf_pair_bases = None
                    if cutlass.const_expr(self.csf_inline and self.tile_n == 64):
                        gate_bounds_smem = smem_base + Int32(
                            self._csf_gate_bounds_offset
                        )
                        section_expert_pf = expert_idx * Int32(
                            self.csf_reader.plane.sections
                        )
                        csf_tile_pf = output_tile >> Int32(1)
                        is_up_pf = (tid >> Int32(5)) & Int32(1)
                        coop_tid = ((tid >> Int32(6)) << Int32(5)) + (tid & Int32(31))
                        self.csf_reader.prefetch_column_bounds_smem(
                            w13_sfb_rp.iterator,
                            section_expert_pf + (Int32(1) - is_up_pf),
                            csf_tile_pf,
                            gate_bounds_smem
                            + is_up_pf
                            * Int32(self.csf_reader.compact_1bit_bounds_bytes),
                            coop_tid,
                            num_threads=64,
                            sync_warp_after=False,
                        )
                        hoisted_csf_pair_bases = (
                            self.csf_reader.load_lane_pair_bases_packed(
                                w13_sfb_rp.iterator,
                                section_expert_pf + Int32(1),
                                section_expert_pf,
                                csf_tile_pf,
                                ((output_tile & Int32(1)) << Int32(6))
                                + (warp_idx << Int32(4))
                                + ((tid & Int32(31)) >> Int32(2)),
                                row_stride=8,
                            )
                        )
                        self._compute_sync()
                    pair_count = Int32(2) if has_pair else Int32(1)
                    did_sync = cutlass.Boolean(False)
                    pair_iter = Int32(0)
                    while pair_iter < pair_count:
                        cur_m_tile = source_m_tile + pair_iter
                        cur_meta = cur_m_tile * intermediate_tiles
                        cur_valid_rows = cutlass.min(
                            task_valid_rows[cur_meta].to(Int32), Int32(self.tile_m)
                        )
                        cur_l2_policy = (
                            l2_policy_normal
                            if (has_pair and pair_iter == Int32(0))
                            else l2_policy_evict_first
                        )
                        if cur_valid_rows > Int32(0):
                            mbar_stage, mbar_phase = self._dispatch_m128_task(
                                packed_a_u32,
                                scale_storage,
                                w13_rp,
                                w13_sfb_rp,
                                intermediate_u32,
                                token_map,
                                token_weights,
                                alpha,
                                input_global_scale,
                                trellis_lut,
                                trellis_rotations,
                                smem_base,
                                tid,
                                warp_idx,
                                cur_m_tile,
                                Int32(0),
                                expert_idx,
                                output_tile,
                                cur_valid_rows,
                                rows_capacity,
                                input_k128_tiles,
                                intermediate_tiles,
                                packed_w13_tiles,
                                a_row_stride_words,
                                sfa_row_stride_bytes,
                                mbar_base=mbar_base,
                                l2_policy=cur_l2_policy,
                                mbar_stage=mbar_stage,
                                mbar_phase=mbar_phase,
                                preloaded_csf_pair_bases=hoisted_csf_pair_bases,
                            )
                            did_sync = cutlass.Boolean(True)
                        pair_iter += Int32(1)
                    if cutlass.const_expr(use_dyn):
                        if not did_sync:
                            cute.arch.sync_threads()
                elif cutlass.const_expr(use_dyn):
                    cute.arch.sync_threads()
            else:
                l2_policy = l2_policy_evict_first
                if cutlass.const_expr(self.use_tma_b and self.l2_multitile):
                    has_next = (
                        source_m_tile + Int32(1) < source_m_tiles
                        and task_expert[
                            phase1_meta + intermediate_tiles
                        ].to(Int32)
                        == expert_idx
                    )
                    if cutlass.const_expr(self.l2_fix):
                        # W32.1-1D: Mark Tile 1 l2_policy_normal when has_prev to fix
                        # tail-tile evict_first race against Tile 0 running concurrently.
                        has_prev = (
                            source_m_tile > Int32(0)
                            and task_expert[
                                phase1_meta - intermediate_tiles
                            ].to(Int32)
                            == expert_idx
                        )
                        l2_policy = (
                            l2_policy_normal
                            if (has_next or has_prev)
                            else l2_policy_evict_first
                        )
                    else:
                        l2_policy = (
                            l2_policy_normal if has_next else l2_policy_evict_first
                        )
                valid_rows = task_valid_rows[phase1_meta].to(Int32) - m_half * Int32(
                    self.tile_m
                )
                valid_rows = cutlass.min(valid_rows, Int32(self.tile_m))
                if valid_rows > Int32(0):
                    if cutlass.const_expr(self.tile_m == 128):
                        mbar_stage, mbar_phase = self._dispatch_m128_task(
                            packed_a_u32,
                            scale_storage,
                            w13_rp,
                            w13_sfb_rp,
                            intermediate_u32,
                            token_map,
                            token_weights,
                            alpha,
                            input_global_scale,
                            trellis_lut,
                            trellis_rotations,
                            smem_base,
                            tid,
                            warp_idx,
                            source_m_tile,
                            m_half,
                            expert_idx,
                            output_tile,
                            valid_rows,
                            rows_capacity,
                            input_k128_tiles,
                            intermediate_tiles,
                            packed_w13_tiles,
                            a_row_stride_words,
                            sfa_row_stride_bytes,
                            mbar_base=mbar_base,
                            l2_policy=l2_policy,
                            mbar_stage=mbar_stage,
                            mbar_phase=mbar_phase,
                        )
                    else:
                        task_args = (
                            packed_a_u32,
                            scale_storage,
                            w13_rp,
                            w13_sfb_rp,
                            intermediate_u32,
                            token_map,
                            token_weights,
                            alpha,
                            input_global_scale,
                            trellis_lut,
                            trellis_rotations,
                            smem_base,
                            tid,
                            warp_idx,
                            source_m_tile,
                            m_half,
                            expert_idx,
                            output_tile,
                            valid_rows,
                            rows_capacity,
                            input_k128_tiles,
                            intermediate_tiles,
                            packed_w13_tiles,
                            a_row_stride_words,
                            sfa_row_stride_bytes,
                        )
                        task_kw = dict(
                            mbar_base=mbar_base,
                            l2_policy=l2_policy,
                            mbar_stage=mbar_stage,
                            mbar_phase=mbar_phase,
                        )
                        if cutlass.const_expr(
                            self.n64_repacked
                            and self.tile_m == 16
                            and not self.w4a8_trellis
                            and not self.is_situ
                        ):
                            if valid_rows <= Int32(8):
                                mbar_stage, mbar_phase = self._run_task(
                                    *task_args, 16, transpose_grouped=True, **task_kw
                                )
                            else:
                                mbar_stage, mbar_phase = self._run_task(
                                    *task_args, 16, **task_kw
                                )
                        elif cutlass.const_expr(self.n64_repacked and self.tile_m == 64):
                            if valid_rows <= Int32(32):
                                mbar_stage, mbar_phase = self._run_task(
                                    *task_args, 32, **task_kw
                                )
                            else:
                                mbar_stage, mbar_phase = self._run_task(
                                    *task_args, self.tile_m, **task_kw
                                )
                        else:
                            mbar_stage, mbar_phase = self._run_task(
                                *task_args, self.tile_m, **task_kw
                            )
                elif cutlass.const_expr(use_dyn):
                    cute.arch.sync_threads()
            if cutlass.const_expr(use_dyn):
                task_slot = ld_shared_u32(
                    slot_smem + (next_slot_buf << Int32(2))
                ).to(Int32)
                slot_buf = next_slot_buf
            else:
                task_slot += Int32(gdimz)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


__all__ = [
    "W4A8MaterializedPhase1Kernel",
    "w4a8_fine_m_ladder_enabled",
    "w4a8_fused_ldsm_mma4x_enabled",
    "w4a8_hoist_a_gather_enabled",
    "w4a8_icache_opt_enabled",
    "w4a8_icache_v2_enabled",
    "w4a8_k128_bid_enabled",
    "w4a8_k128_bid_min_m",
    "w4a8_l2_fix_enabled",
    "w4a8_l2_multitile_enabled",
    "w4a8_ldmatrix_fused_mma_enabled",
    "w4a8_ldsm_pingpong_enabled",
    "w4a8_ldsm_warp_fence_enabled",
    "w4a8_mma_side_effects_enabled",
    "w4a8_mma_split2x_enabled",
    "w4a8_n256_tma_enabled",
    "w4a8_p1_break_mov_storm",
    "w4a8_p1_drop_m112_enabled",
    "w4a8_p1_epilogue_compact_enabled",
    "w4a8_p1_group_n",
    "w4a8_p1_m256_enabled",
    "w4a8_p1_single_fence_enabled",
    "w4a8_p1_tma_first_enabled",
    "w4a8_p1_tma_sfb_enabled",
    "w4a8_pair2_mtile_enabled",
    "w4a8_pdl_enabled",
    "w4a8_preload_2_enabled",
    "w4a8_tma_csf_codes_enabled",
    "w4a8_tma_intermediate_enabled",
]
