"""Wave 32.2 Track 3B: 8-warp (blk=256, 1 CTA/SM, grid=188) weight-stationary
W4A8 MoE super-tile (M256) and wide-N (N256) prefill kernels + ``super_tile_base``
builder.

Implements three independently env-gated structural SM120 kernels targeting the
DS41 TP3 prefill regime (``M=9216, E=384, top_k=6, H=5120, I=768``,
``n64_repacked=False``):

1. ``W4A8SuperTilePhase1M256Kernel`` (``B12X_W4A8_P1_M256=1``):
   - 8 warps (``warp_m=2, warp_n=4``, ``blk=256``, ``1 CTA/SM``).
   - 4 pipeline stages (``88,064 B`` <= 89 KiB SMEM), ``preload_slices=2``,
     ``no_tail_barrier=True``.
   - Pairs up to 2 consecutive M128 tiles (``total_rows in [1..256]``) of the
     same expert in ONE K-sweep, splitting ``total_rows`` evenly across the 2
     M-warp-groups (``half_m = ceil(total_rows / 32) * 16``).
   - Incorporates TMA-first, hoisted uniform B/SFB pointers, single
     ``fence_view_async_shared()`` per K128 (Formal #200 verified), halfway
     LDSM-hoist break on ``half_m=128``, and compact ``unroll=1`` SwiGLU
     epilogue (<128 KiB ``.text``).
   - Writes directly into the existing M128 ``tma_intermediate`` layout + scales.

2. ``W4A8SuperTilePhase2N256Kernel`` (``B12X_W4A8_P2_N256=1``):
   - 8 warps (``warp_m=2, warp_n=4``, ``blk=256``, ``1 CTA/SM``).
   - 5 pipeline stages (``89,600 B`` = 87.5 KiB SMEM), ``preload_slices=2``,
     ``no_tail_barrier=True``.
   - Single contiguous ``8,192 B`` TMA B copy + single contiguous ``1,024 B``
     TMA SFB copy (zero LDGSTS in non-CSF mainloop) matching the exact N256
     repacked layout, 2x LDSM reuse (8 QMMAs/LDSM, ``m_blocks <= 4`` -> 0 MOV
     storm), 1 ``BAR.SYNC`` + 1 ``MEMBAR.ALL.CTA`` per K128, and zero
     ``super_tile_base`` needed.

3. ``W4A8SuperTilePhase2M256Kernel`` (``B12X_W4A8_P2_M256=1``):
   - 8 warps (``warp_m=2, warp_n=4``, ``blk=256``, ``1 CTA/SM``).
   - 4 pipeline stages (``88,064 B`` <= 89 KiB SMEM), ``preload_slices=2``,
     ``no_tail_barrier=True``.
   - Pairs up to 2 consecutive M128 tiles of the same expert in ONE K-sweep,
     cutting Tile-1 HBM weight reads and inline CSF decode work by 50%, using
     fused LDSM+MMA4x on ``m_blocks >= 4`` and 1 ``BAR.SYNC`` + 1
     ``MEMBAR.ALL.CTA`` per K128.

Also provides ``W4A8SuperTileBaseKernel`` / ``build_super_tile_base`` for
optional external precomputation of ``super_tile_base[0..E]`` from
``expert_tile_base[0..E]`` in ``_impl.py``; when ``super_tile_base`` is not
passed, ``P1_M256`` and ``P2_M256`` compute it in SMEM at CTA entry (~50 ns,
zero extra launch, zero extra VRAM, 100% CUDA Graph safe for ``E <= 1024``).
"""

from __future__ import annotations

import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32, Int64, Uint16, Uint32

from b12x._lib.intrinsics.atomics import (
    atomic_add_global_i32,
    ld_shared_u32,
    red_add_global_bf16x2,
    red_add_global_v4_bf16x2,
    st_shared_u32,
)
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_f32x4_to_e4m3x4,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import fmax_f32
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    cp_async_bulk_g2s_mbar,
    cp_async_bulk_g2s_mbar_l2hint,
    cp_async_u32_shared_global,
    create_l2_evict_first_policy,
    create_l2_evict_normal_policy,
    get_ptr_as_int64,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x4_b16,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v2_u32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.mma import e2m1x8_to_qmma_e2m1x8
from b12x._lib.intrinsics.packed import (
    bfloat2_habs2,
    bfloat2_hmax2,
    bfloat2_hmax_to_f32,
    byte_perm,
    pack_f32x2_to_bfloat2,
)
from b12x._lib.quant.csf_inline import (
    COMPACT_1BIT_SLOT_BYTES,
    csf_inline_branchless_enabled,
    w4a8_tma_csf_codes_enabled,
)
from b12x.moe._shared.kernels._w4a8_mma import (
    mxfp8_mma_m16n16k32_gate_up_e2m1,
    mxfp8_mma_m16n32k32_e2m1,
    mxfp8_mma_m16n32k32_e2m1_with_ldsm,
    w4a8_p1_break_mov_storm,
    w4a8_warp_sched_fence,
)
from b12x.moe._shared.kernels.activations import (
    SITU,
    SITU_DEFAULT_BETA,
    SITU_DEFAULT_LINEAR_BETA,
)


_MAX_SMEM_EXPERTS = 1024
_STB_SMEM_BYTES = ((_MAX_SMEM_EXPERTS + 1) * 4 + 15) // 16 * 16  # 4,112 B


def w4a8_p1_m256_enabled() -> bool:
    """Enable 8-warp 4-stage M256xN64 super-tile Phase 1 kernel (W32.2-3B).

    Guarded by ``B12X_W4A8_P1_M256`` (default ``"0"``).
    """
    return os.getenv("B12X_W4A8_P1_M256", "0").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def w4a8_p2_m256_enabled() -> bool:
    """Enable 8-warp 4-stage M256xN128 super-tile Phase 2 kernel (W32.2-3B).

    Guarded by ``B12X_W4A8_P2_M256`` (default ``"0"``).
    """
    return os.getenv("B12X_W4A8_P2_M256", "0").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def w4a8_p2_n256_enabled() -> bool:
    """Enable 8-warp 5-stage M128xN256 wide-N Phase 2 kernel (W32.2-3B).

    Guarded by ``B12X_W4A8_P2_N256`` (default ``"0"``).
    """
    return os.getenv("B12X_W4A8_P2_N256", "0").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


_W4A8_P2_N256_VALID_GROUP_N = (2, 4, 5, 10, 20)


def w4a8_p2_n256_group_n() -> int:
    """Return the N256 output-tile strip width for ``P2_N256`` (default ``4`` -> 1024 cols).

    Guarded by ``B12X_W4A8_P2_N256_GROUP_N`` (valid ``{2, 4, 5, 10, 20}``).
    """
    raw = os.getenv("B12X_W4A8_P2_N256_GROUP_N", "").strip()
    if raw:
        try:
            val = int(raw)
        except ValueError:
            return 4
        if val in _W4A8_P2_N256_VALID_GROUP_N:
            return val
    return 4


class W4A8SuperTileBaseKernel:
    """1-CTA warp-scan kernel computing ``super_tile_base[0..E]`` from ``expert_tile_base[0..E]``.

    ``super_tile_base[e + 1] = super_tile_base[e] + ((expert_tile_base[e + 1] - expert_tile_base[e] + 1) >> 1)``
    with ``super_tile_base[0] = 0``. Safe for CUDA Graph capture and arbitrary ``E``.
    """

    @cute.jit
    def __call__(
        self,
        expert_tile_base: cute.Tensor,
        super_tile_base: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(expert_tile_base, super_tile_base).launch(
            grid=[1, 1, 1],
            block=[32, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        expert_tile_base: cute.Tensor,
        super_tile_base: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        lane = Int32(tidx)
        num_experts = Int32(expert_tile_base.shape[0] - 1)
        if lane == Int32(0):
            super_tile_base[Int32(0)] = Int32(0)
        running = Int32(0)
        base = Int32(0)
        while base < num_experts:
            e = base + lane
            val = Int32(0)
            if e < num_experts:
                c = expert_tile_base[e + Int32(1)].to(Int32) - expert_tile_base[e].to(
                    Int32
                )
                val = (c + Int32(1)) >> Int32(1)
            for off in cutlass.range_constexpr(5):
                step = 1 << off
                up = cute.arch.shuffle_sync_up(val, offset=step)
                if lane >= Int32(step):
                    val = val + up
            prefix = running + val
            if e < num_experts:
                super_tile_base[e + Int32(1)] = prefix
            running = cute.arch.shuffle_sync(prefix, Int32(31))
            base += Int32(32)


def build_super_tile_base(
    expert_tile_base,
    super_tile_base=None,
    *,
    stream=None,
):
    """Compute ``super_tile_base[0..E]`` on device from ``expert_tile_base[0..E]``.

    Returns a ``torch.int32`` tensor of length ``E + 1``. Intended as the clean
    reusable helper for optional precomputation in ``_impl.py`` or standalone
    Gate-2 verification.
    """
    import torch
    from cutlass.base_dsl.compiler import OptLevel
    from cutlass.cute.runtime import from_dlpack
    from b12x._lib.utils.device import current_cuda_stream

    if super_tile_base is None:
        super_tile_base = torch.empty_like(expert_tile_base)
    if stream is None:
        stream = current_cuda_stream()
    kernel = W4A8SuperTileBaseKernel()
    args = (
        from_dlpack(expert_tile_base, assumed_align=4),
        from_dlpack(super_tile_base, assumed_align=4),
        stream,
    )
    prog = cute.compile(kernel, *args, options=OptLevel(2))
    prog(*args)
    return super_tile_base


@cute.jit
def _compute_super_tile_base_smem(
    expert_tile_base: cute.Tensor,
    stb_smem: Int32,
    tid: Int32,
    num_experts: Int32,
):
    """Warp-0 inclusive scan building ``super_tile_base[0..num_experts]`` in SMEM (~50 ns)."""
    if tid < Int32(32):
        lane = tid
        if lane == Int32(0):
            st_shared_u32(stb_smem, Uint32(0))
        running = Int32(0)
        base = Int32(0)
        while base < num_experts:
            e = base + lane
            val = Int32(0)
            if e < num_experts:
                c = expert_tile_base[e + Int32(1)].to(Int32) - expert_tile_base[e].to(
                    Int32
                )
                val = (c + Int32(1)) >> Int32(1)
            for off in cutlass.range_constexpr(5):
                step = 1 << off
                up = cute.arch.shuffle_sync_up(val, offset=step)
                if lane >= Int32(step):
                    val = val + up
            prefix = running + val
            if e < num_experts:
                st_shared_u32(stb_smem + ((e + Int32(1)) << Int32(2)), Uint32(prefix))
            running = cute.arch.shuffle_sync(prefix, Int32(31))
            base += Int32(32)


@cute.jit
def _lookup_super_tile_expert(
    stb_smem: Int32,
    super_tile_base_gmem: cute.Tensor | None,
    super_tile_idx: Int32,
    num_experts: Int32,
):
    """Binary search for the unique ``e`` with ``stb[e] <= super_tile_idx < stb[e + 1]``."""
    lo = Int32(0)
    hi = num_experts
    while lo + Int32(1) < hi:
        mid = (lo + hi) >> Int32(1)
        if cutlass.const_expr(super_tile_base_gmem is not None):
            mid_val = super_tile_base_gmem[mid].to(Int32)
        else:
            mid_val = ld_shared_u32(stb_smem + (mid << Int32(2))).to(Int32)
        if mid_val <= super_tile_idx:
            lo = mid
        else:
            hi = mid
    if cutlass.const_expr(super_tile_base_gmem is not None):
        st_base = super_tile_base_gmem[lo].to(Int32)
    else:
        st_base = ld_shared_u32(stb_smem + (lo << Int32(2))).to(Int32)
    return lo, st_base


class W4A8SuperTilePhase1M256Kernel:
    """8-warp 4-stage M256xN64 weight-stationary Phase 1 kernel (W32.2-3B).

    Processes up to 2 consecutive M128 tiles (``total_rows in [1..256]``) of the
    same expert in a single K-sweep, sharing W13 weights & SFB/CSF across both
    M-warp-groups (``warp_m=2, warp_n=4``, ``blk=256``, ``1 CTA/SM``, ``stages=4``,
    ``preload_slices=2``, ``no_tail_barrier=True``).
    """

    source_tile_m = 128
    tile_m = 256
    tile_n = 64
    tile_k = 64
    num_warps = 8
    threads_per_cta = num_warps * 32
    stages = 4
    launch_cta_budget = 1

    def __init__(
        self,
        *,
        fast_math: bool = False,
        activation: str = "silu",
        swiglu_limit: float | None = None,
        deterministic_output: bool = False,
        num_topk: int = 1,
        p1_group_n: int = 12,
        l2_multitile: bool = True,
        use_pdl: bool = False,
        csf_inline_branchless: bool | None = None,
        tma_csf_codes: bool | None = None,
        p1_break_mov_storm: int | None = None,
    ):
        self.fast_math = bool(fast_math)
        self.csf_inline = False
        self.csf_reader = None
        self.has_swiglu_limit = swiglu_limit is not None
        self.swiglu_limit = 0.0 if swiglu_limit is None else float(swiglu_limit)
        self.deterministic_output = bool(deterministic_output)
        self.num_topk = int(num_topk)
        if activation not in {"silu", SITU}:
            raise ValueError(
                f"W4A8SuperTilePhase1M256Kernel requires silu or situ, got {activation!r}"
            )
        self.is_situ = activation == SITU
        self.p1_group_n = int(p1_group_n)
        self.l2_multitile = bool(l2_multitile)
        self.use_pdl = bool(use_pdl)
        self.csf_inline_branchless = (
            csf_inline_branchless_enabled()
            if csf_inline_branchless is None
            else bool(csf_inline_branchless)
        )
        self._tma_csf_codes_req = (
            w4a8_tma_csf_codes_enabled()
            if tma_csf_codes is None
            else bool(tma_csf_codes)
        )
        self.p1_break_mov_storm = (
            1
            if p1_break_mov_storm is None
            else int(p1_break_mov_storm)
        )
        if p1_break_mov_storm is None:
            env_bm = w4a8_p1_break_mov_storm()
            if env_bm in (1, 2):
                self.p1_break_mov_storm = env_bm

        self.compute_threads = self.threads_per_cta
        self.a_row_stride = 64
        self.a_payload_bytes = self.tile_m * self.a_row_stride  # 16,384 B
        self.a_scale_bytes = self.tile_m * 4  # 1,024 B
        self.b_payload_bytes = self.tile_n * self.tile_k // 2  # 2,048 B
        self.sfb_bytes = (self.tile_n // 8) * 8 * 4  # 256 B
        self.a_offset = 0
        self.sfa_offset = self.a_offset + self.a_payload_bytes
        self.gate_b_offset = self.sfa_offset + self.a_scale_bytes
        self.up_b_offset = self.gate_b_offset + self.b_payload_bytes
        self.gate_sfb_offset = self.up_b_offset + self.b_payload_bytes
        self.up_sfb_offset = self.gate_sfb_offset + self.sfb_bytes
        self.stage_bytes = self.up_sfb_offset + self.sfb_bytes  # 22,016 B
        self.pipeline_bytes = self.stages * self.stage_bytes  # 88,064 B (86.0 KiB)
        self.epi_row_stride = self.tile_n + 8  # 72 BF16 = 144 B/row
        self.epilogue_bytes = self.tile_m * self.epi_row_stride * 2  # 36,864 B
        self.shared_bytes = max(self.pipeline_bytes, self.epilogue_bytes)
        self.mbar_offset = ((self.shared_bytes + 7) // 8) * 8
        total_shared_bytes = self.mbar_offset + self.stages * 8
        self.slot_smem_offset = ((total_shared_bytes + 15) // 16) * 16
        total_shared_bytes = self.slot_smem_offset + 16
        self.stb_smem_offset = ((total_shared_bytes + 15) // 16) * 16
        total_shared_bytes = self.stb_smem_offset + _STB_SMEM_BYTES
        self.shared_words = (total_shared_bytes + 3) // 4

    @property
    def _use_tma_sfb(self) -> bool:
        return not self.csf_inline

    @property
    def _use_tma_csf_codes(self) -> bool:
        return bool(
            self._tma_csf_codes_req
            and self.csf_inline
            and self.csf_reader is not None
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

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return (
            "w4a8_p1_m256",
            self.fast_math,
            self.csf_inline,
            self.has_swiglu_limit,
            self.swiglu_limit,
            self.deterministic_output,
            self.num_topk,
            self.is_situ,
            self.p1_group_n,
            self.l2_multitile,
            self.use_pdl,
            self.csf_inline_branchless if self.csf_inline else False,
            self._use_tma_csf_codes,
            self.p1_break_mov_storm,
        )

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
        super_tile_base: cute.Tensor | None = None,
    ):
        del token_weights, task_expert, trellis_lut, trellis_rotations
        packed_a_u32 = cute.recast_tensor(packed_a_storage, cutlass.Uint32)
        eff_a_stride_words = input_k128_tiles * Int32(32)
        if cutlass.const_expr(a_row_stride_bytes is not None):
            if a_row_stride_bytes > Int32(0):
                eff_a_stride_words = a_row_stride_bytes >> Int32(2)
        eff_sfa_stride_bytes = input_k128_tiles * Int32(4)
        if cutlass.const_expr(sfa_row_stride_bytes is not None):
            if sfa_row_stride_bytes > Int32(0):
                eff_sfa_stride_bytes = sfa_row_stride_bytes
        grid_z = max_active_clusters * Int32(self.launch_cta_budget)
        self.kernel(
            packed_a_u32,
            scale_storage,
            w13_rp,
            w13_sfb_rp,
            intermediate_u32,
            token_map,
            task_valid_rows,
            expert_tile_base,
            alpha,
            input_global_scale,
            input_k128_tiles,
            intermediate_tiles,
            packed_w13_tiles,
            eff_a_stride_words,
            eff_sfa_stride_bytes,
            task_head,
            p2_task_head,
            super_tile_base,
        ).launch(
            grid=(1, 1, grid_z),
            block=[self.threads_per_cta, 1, 1],
            min_blocks_per_mp=self.launch_cta_budget,
            stream=stream,
            use_pdl=self.use_pdl,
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
    def _stage_slice(
        self,
        w13_sfb_rp: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        k64_slice: Int32,
        stage: Int32,
        stage_rows: cutlass.Constexpr[int],
        mbar_base,
        l2_policy,
        k_half_const: cutlass.Constexpr[int],
        hoisted_a_ptrs,
        hoisted_a_dst0: Int32,
        hoisted_sfa_ptr: Int64,
        hoisted_gate_b_ptr: Int64,
        hoisted_up_b_ptr: Int64,
        hoisted_gate_sfb_ptr: Int64,
        hoisted_up_sfb_ptr: Int64,
        gate_bounds_smem=None,
        hoisted_csf_codes_base=None,
        hoisted_gate_csf_codes_base=None,
        hoisted_up_csf_codes_base=None,
    ):
        stage_base = smem_base + stage * Int32(self.stage_bytes)
        a_base = stage_base + Int32(self.a_offset)
        sfa_base = stage_base + Int32(self.sfa_offset)
        gate_b_base = stage_base + Int32(self.gate_b_offset)
        up_b_base = stage_base + Int32(self.up_b_offset)
        gate_sfb_base = stage_base + Int32(self.gate_sfb_offset)
        up_sfb_base = stage_base + Int32(self.up_sfb_offset)
        k128_slice = k64_slice >> Int32(1)

        sfb_tma_extra_bytes = (
            2 * self.sfb_bytes
            if self._use_tma_sfb
            else (64 if self._use_tma_csf_codes else 0)
        )

        # TMA-first: issue HBM-missing B + SFB TMA before L2-resident A LDGSTS.
        mbar_u32 = smem_base + Int32(self.mbar_offset) + stage * Int32(8)
        if tid == Int32(0):
            if cutlass.const_expr(sfb_tma_extra_bytes > 0 and k_half_const == 0):
                tx_bytes = Int32(2 * self.b_payload_bytes + sfb_tma_extra_bytes)
            else:
                tx_bytes = Int32(2 * self.b_payload_bytes)
            cute.arch.mbarrier_arrive_and_expect_tx(mbar_base + stage, tx_bytes)
            chunk_bytes = self.tile_n * 16  # 1,024 B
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
            if cutlass.const_expr(self._use_tma_sfb and k_half_const == 0):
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
            elif cutlass.const_expr(self._use_tma_csf_codes and k_half_const == 0):
                tma_phys_tile = output_tile >> Int32(1)
                tma_half_arg = output_tile & Int32(1)
                self.csf_reader.stage_compact_1bit_codes_tma(
                    w13_sfb_rp.iterator,
                    expert_idx,
                    gate_sfb_base,
                    (Int32(1), tma_phys_tile, k128_slice),
                    mbar_u32,
                    half_idx=tma_half_arg,
                    l2_policy=l2_policy,
                    codes_base=hoisted_gate_csf_codes_base,
                )
                self.csf_reader.stage_compact_1bit_codes_tma(
                    w13_sfb_rp.iterator,
                    expert_idx,
                    up_sfb_base,
                    (Int32(0), tma_phys_tile, k128_slice),
                    mbar_u32,
                    half_idx=tma_half_arg,
                    l2_policy=l2_policy,
                    codes_base=hoisted_up_csf_codes_base,
                )

        # LDGSTS for A (<= 4 vec4 copies per thread across 256 threads) + SFA.
        k64_byte_off = Int64(k64_slice) << Int64(6)
        a_iters = (stage_rows * 4 + self.compute_threads - 1) // self.compute_threads
        for i in cutlass.range_constexpr(a_iters):
            idx = tid + Int32(i * self.compute_threads)
            if idx < Int32(stage_rows * 4):
                dst_a = a_base + hoisted_a_dst0 + Int32(i * 4096)
                cp_async4_shared_global(dst_a, hoisted_a_ptrs[i] + k64_byte_off)
        if cutlass.const_expr(k_half_const == 0):
            if tid < Int32(stage_rows):
                cp_async_u32_shared_global(
                    sfa_base + (tid << Int32(2)),
                    hoisted_sfa_ptr + (Int64(k128_slice) << Int64(2)),
                )
            if cutlass.const_expr(self.csf_inline):
                if tid < Int32(64):
                    is_up = tid >> Int32(5)
                    if cutlass.const_expr(self._use_tma_csf_codes):
                        self.csf_reader.stage_compact_1bit_exceptions(
                            w13_sfb_rp.iterator,
                            gate_sfb_base + is_up * Int32(self.sfb_bytes),
                            tid & Int32(31),
                            k128_slice,
                            bounds_smem=gate_bounds_smem
                            + is_up * Int32(self.csf_reader.compact_1bit_bounds_bytes),
                        )
                    else:
                        physical_tile = output_tile >> Int32(1)
                        half_arg = output_tile & Int32(1)
                        self.csf_reader.stage_compact_1bit(
                            w13_sfb_rp.iterator,
                            expert_idx,
                            gate_sfb_base + is_up * Int32(self.sfb_bytes),
                            tid & Int32(31),
                            (Int32(1) - is_up, physical_tile, k128_slice),
                            bounds_smem=gate_bounds_smem
                            + is_up * Int32(self.csf_reader.compact_1bit_bounds_bytes),
                            half_idx=half_arg,
                            codes_base=hoisted_csf_codes_base,
                        )

    @cute.jit
    def _run_task_m256(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        token_map: cute.Tensor,
        alpha: cute.Tensor,
        input_global_scale: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        m128_tile0: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        total_rows: Int32,
        input_k128_tiles: Int32,
        intermediate_tiles: Int32,
        packed_w13_tiles: Int32,
        a_row_stride_words: Int32,
        sfa_row_stride_bytes: Int32,
        half_m: cutlass.Constexpr[int],
        mbar_base,
        l2_policy,
        mbar_stage: Int32,
        mbar_phase: Int32,
    ):
        stage_rows = half_m * 2
        m_blocks = half_m // 16
        lane = tid & Int32(31)
        q = lane >> Int32(2)
        c = lane & Int32(3)
        warp_m = warp_idx >> Int32(2)
        warp_n = warp_idx & Int32(3)
        warp_row_base = warp_m * Int32(half_m)

        ldm_mat = lane >> Int32(3)
        ldm_row = (lane & Int32(7)) + ((ldm_mat & Int32(1)) << Int32(3))
        ldm_vec_k0 = (ldm_mat >> Int32(1)) ^ ((ldm_row >> Int32(1)) & Int32(3))
        ldm_off_k0 = (ldm_row << Int32(6)) + (ldm_vec_k0 << Int32(4))
        b_src_lane_lo = (q << Int32(2)) | (c >> Int32(1))
        b_prmt_sel = Int32(0x5410) + ((c & Int32(1)) * Int32(0x2222))

        gate_bounds_smem = (
            smem_base + Int32(self._csf_gate_bounds_offset)
            if cutlass.const_expr(self.csf_inline)
            else None
        )
        if cutlass.const_expr(self.csf_inline):
            section_expert_pf = expert_idx * Int32(self.csf_reader.plane.sections)
            csf_tile_pf = output_tile >> Int32(1)
            is_up_pf = (tid >> Int32(5)) & Int32(1)
            if tid < Int32(64):
                self.csf_reader.prefetch_column_bounds_smem(
                    w13_sfb_rp.iterator,
                    section_expert_pf + (Int32(1) - is_up_pf),
                    csf_tile_pf,
                    gate_bounds_smem
                    + is_up_pf * Int32(self.csf_reader.compact_1bit_bounds_bytes),
                    tid & Int32(31),
                    num_threads=32,
                    sync_warp_after=False,
                )
            cute.arch.sync_threads()

        # Hoist alpha * input_global_scale before K-loop (1 uniform reg).
        scale_expert = (
            Int32(0) if cutlass.const_expr(input_global_scale.shape[0] == 1) else expert_idx
        )
        alpha_value = alpha[expert_idx].to(cutlass.Float32) * input_global_scale[
            scale_expert
        ].to(cutlass.Float32)

        # Hoist A gather pointers (<= 4 Int64s/thread) + SFA pointer (1 Int64/thread).
        physical_row_base = Int64(m128_tile0) * Int64(128)
        row0 = tid >> Int32(2)
        vec0 = tid & Int32(3)
        phys_vec0 = vec0 ^ ((row0 >> Int32(1)) & Int32(3))
        hoisted_a_dst0 = row0 * Int32(64) + (phys_vec0 << Int32(4))
        a_iters = (stage_rows * 4 + self.compute_threads - 1) // self.compute_threads
        hoisted_a_ptrs = cute.make_rmem_tensor((a_iters,), Int64)
        for i in cutlass.range_constexpr(a_iters):
            idx = tid + Int32(i * self.compute_threads)
            if idx < Int32(stage_rows * 4):
                row = idx >> Int32(2)
                tok = Int32(0)
                if row < total_rows:
                    tok = token_map[physical_row_base + Int64(row)].to(Int32)
                    if cutlass.const_expr(self.deterministic_output):
                        tok = tok // Int32(self.num_topk)
                hoisted_a_ptrs[i] = get_ptr_as_int64(
                    packed_a_u32,
                    Int64(tok) * Int64(a_row_stride_words) + Int64(vec0 * Int32(4)),
                )
            else:
                hoisted_a_ptrs[i] = Int64(0)
        hoisted_sfa_ptr = Int64(0)
        if tid < Int32(stage_rows):
            tok_sf = Int32(0)
            if tid < total_rows:
                tok_sf = token_map[physical_row_base + Int64(tid)].to(Int32)
                if cutlass.const_expr(self.deterministic_output):
                    tok_sf = tok_sf // Int32(self.num_topk)
            hoisted_sfa_ptr = get_ptr_as_int64(
                scale_storage, Int64(tok_sf) * Int64(sfa_row_stride_bytes)
            )

        # Hoist uniform B + SFB pointers (UR, 0 vector regs).
        packed_parts = Int32(4)  # 256 // 64
        n128_parts = Int32(2)  # 128 // 64
        half_words = Int32(256)  # 64 * 4
        up_pt = output_tile // packed_parts
        up_ph = output_tile % packed_parts
        gate_t = output_tile + intermediate_tiles * n128_parts
        gate_pt = gate_t // packed_parts
        gate_ph = gate_t % packed_parts
        up_t0 = (expert_idx * packed_w13_tiles + up_pt) * input_k128_tiles
        gate_t0 = (expert_idx * packed_w13_tiles + gate_pt) * input_k128_tiles
        hoisted_up_b_ptr = get_ptr_as_int64(
            w13_rp, Int64(up_t0) * Int64(4096) + Int64(up_ph * half_words)
        )
        hoisted_gate_b_ptr = get_ptr_as_int64(
            w13_rp, Int64(gate_t0) * Int64(4096) + Int64(gate_ph * half_words)
        )
        hoisted_up_sfb_ptr = Int64(0)
        hoisted_gate_sfb_ptr = Int64(0)
        if cutlass.const_expr(self._use_tma_sfb):
            hoisted_up_sfb_ptr = get_ptr_as_int64(
                w13_sfb_rp, Int64(up_t0) * Int64(256) + Int64(up_ph * Int32(64))
            )
            hoisted_gate_sfb_ptr = get_ptr_as_int64(
                w13_sfb_rp, Int64(gate_t0) * Int64(256) + Int64(gate_ph * Int32(64))
            )
        hoisted_csf_codes_base = None
        hoisted_gate_csf_codes_base = None
        hoisted_up_csf_codes_base = None
        if cutlass.const_expr(self.csf_inline):
            section_exp_c = expert_idx * Int32(self.csf_reader.plane.sections)
            csf_phys_c = output_tile >> Int32(1)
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

        # 4-stage pipeline, preload_slices=2, no_tail_barrier=True, single fence/K128.
        input_k64_tiles = input_k128_tiles * Int32(2)
        stage = mbar_stage
        stage_phase = mbar_phase
        preload_stage = stage
        for preload_slice in cutlass.range_constexpr(2):
            k64_slice = Int32(preload_slice)
            if k64_slice < input_k64_tiles:
                self._stage_slice(
                    w13_sfb_rp,
                    smem_base,
                    tid,
                    expert_idx,
                    output_tile,
                    k64_slice,
                    preload_stage,
                    stage_rows,
                    mbar_base,
                    l2_policy,
                    preload_slice & 1,
                    hoisted_a_ptrs,
                    hoisted_a_dst0,
                    hoisted_sfa_ptr,
                    hoisted_gate_b_ptr,
                    hoisted_up_b_ptr,
                    hoisted_gate_sfb_ptr,
                    hoisted_up_sfb_ptr,
                    gate_bounds_smem=gate_bounds_smem,
                    hoisted_csf_codes_base=hoisted_csf_codes_base,
                    hoisted_gate_csf_codes_base=hoisted_gate_csf_codes_base,
                    hoisted_up_csf_codes_base=hoisted_up_csf_codes_base,
                )
            cute.arch.cp_async_commit_group()
            preload_stage += Int32(1)
            if preload_stage == Int32(self.stages):
                preload_stage = Int32(0)

        csf_pair_bases = None
        if cutlass.const_expr(self.csf_inline):
            section_expert = expert_idx * Int32(self.csf_reader.plane.sections)
            csf_pair_bases = self.csf_reader.load_lane_pair_bases_packed(
                w13_sfb_rp.iterator,
                section_expert + Int32(1),
                section_expert,
                output_tile >> Int32(1),
                ((output_tile & Int32(1)) << Int32(6)) + (warp_n << Int32(4)) + q,
                row_stride=8,
            )

        # Publish preloaded stage 0 LDGSTS (A[0]+SFA[0]+CSF[0]) once before loop,
        # keeping stage 1 LDGSTS (A[1]) in flight.
        cute.arch.cp_async_wait_group(1)
        cute.arch.sync_threads()

        gate_acc = tuple(
            tuple(cute.make_rmem_tensor((4,), cutlass.Float32) for _nt in range(2))
            for _blk in range(m_blocks)
        )
        up_acc = tuple(
            tuple(cute.make_rmem_tensor((4,), cutlass.Float32) for _nt in range(2))
            for _blk in range(m_blocks)
        )
        for blk in cutlass.range_constexpr(m_blocks):
            for nt in cutlass.range_constexpr(2):
                gate_acc[blk][nt].fill(0.0)
                up_acc[blk][nt].fill(0.0)
        gate_scale_words = cute.make_rmem_tensor((2,), Uint32)
        up_scale_words = cute.make_rmem_tensor((2,), Uint32)
        gate_scale_words.fill(Uint32(0))
        up_scale_words.fill(Uint32(0))
        asc = cute.make_rmem_tensor((m_blocks,), Uint32)
        asc.fill(Uint32(0))

        next_stage = preload_stage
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

                next_slice = cur_k64 + Int32(2)
                if next_slice < input_k64_tiles:
                    self._stage_slice(
                        w13_sfb_rp,
                        smem_base,
                        tid,
                        expert_idx,
                        output_tile,
                        next_slice,
                        next_stage,
                        stage_rows,
                        mbar_base,
                        l2_policy,
                        k_half,  # (k_half + 2) & 1 == k_half
                        hoisted_a_ptrs,
                        hoisted_a_dst0,
                        hoisted_sfa_ptr,
                        hoisted_gate_b_ptr,
                        hoisted_up_b_ptr,
                        hoisted_gate_sfb_ptr,
                        hoisted_up_sfb_ptr,
                        gate_bounds_smem=gate_bounds_smem,
                        hoisted_csf_codes_base=hoisted_csf_codes_base,
                        hoisted_gate_csf_codes_base=hoisted_gate_csf_codes_base,
                        hoisted_up_csf_codes_base=hoisted_up_csf_codes_base,
                    )
                cute.arch.cp_async_commit_group()
                if cutlass.const_expr(k_half == 0):
                    # A[2i]+SFA[2i]+CSF[2i] were published by pre-loop or prior end-of-k_half==1 BAR.SYNC.
                    cute.arch.mbarrier_wait(mbar_base + stage, phase=stage_phase)
                else:
                    # Wait for A[2i+1] (leaving A[2i+2] and A[2i+3] in flight), then BAR.SYNC.
                    cute.arch.cp_async_wait_group(2)
                    cute.arch.mbarrier_wait(mbar_base + stage, phase=stage_phase)
                    cute.arch.sync_threads()

                if cutlass.const_expr(k_half == 0):
                    if cutlass.const_expr(self.csf_inline):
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
                            compact_patch=True,
                        )
                    else:
                        for nt in cutlass.range_constexpr(2):
                            n8 = warp_n * Int32(2) + Int32(nt)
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
                    uw0_hi, uw1_hi = ld_shared_v2_u32(up_b_base + b_off_lo + Int32(32))
                    gw0 = byte_perm(gw0_lo, gw0_hi, b_prmt_sel)
                    gw1 = byte_perm(gw1_lo, gw1_hi, b_prmt_sel)
                    uw0 = byte_perm(uw0_lo, uw0_hi, b_prmt_sel)
                    uw1 = byte_perm(uw1_lo, uw1_hi, b_prmt_sel)
                    gb00, gb01 = e2m1x8_to_qmma_e2m1x8(gw0)
                    gb10, gb11 = e2m1x8_to_qmma_e2m1x8(gw1)
                    ub00, ub01 = e2m1x8_to_qmma_e2m1x8(uw0)
                    ub10, ub11 = e2m1x8_to_qmma_e2m1x8(uw1)

                    ldm_off = (
                        ldm_off_k0
                        if cutlass.const_expr(kb == 0)
                        else (ldm_off_k0 ^ Int32(32))
                    )
                    a_ldm_base = a_base + warp_row_base * Int32(64) + ldm_off

                    if cutlass.const_expr(m_blocks == 8 and self.p1_break_mov_storm == 2):
                        for half in cutlass.range(2, unroll=1):
                            a_half_base = a_ldm_base + (half << Int32(12))
                            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(a_half_base)
                            if half == Int32(0):
                                for b in cutlass.range_constexpr(4):
                                    if cutlass.const_expr(b + 1 < 4):
                                        na0, na1, na2, na3 = ldmatrix_m8n8x4_b16(
                                            a_half_base + Int32((b + 1) * 1024)
                                        )
                                    gf0 = gate_acc[b][0]
                                    uf0 = up_acc[b][0]
                                    gf1 = gate_acc[b][1]
                                    uf1 = up_acc[b][1]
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
                                        gb00, gb01, ub00, ub01,
                                        gb10, gb11, ub10, ub11,
                                        asc[b],
                                        gate_scale_words[0], up_scale_words[0],
                                        gate_scale_words[1], up_scale_words[1],
                                        bid_a=bid_val,
                                        bid_b=bid_val,
                                        side_effects=True,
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
                                        na0, na1, na2, na3 = ldmatrix_m8n8x4_b16(
                                            a_half_base + Int32((b + 1) * 1024)
                                        )
                                    gf0 = gate_acc[blk][0]
                                    uf0 = up_acc[blk][0]
                                    gf1 = gate_acc[blk][1]
                                    uf1 = up_acc[blk][1]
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
                                        gb00, gb01, ub00, ub01,
                                        gb10, gb11, ub10, ub11,
                                        asc[blk],
                                        gate_scale_words[0], up_scale_words[0],
                                        gate_scale_words[1], up_scale_words[1],
                                        bid_a=bid_val,
                                        bid_b=bid_val,
                                        side_effects=True,
                                    )
                                    gf0[0], gf0[1], gf0[2], gf0[3] = g00, g01, g02, g03
                                    uf0[0], uf0[1], uf0[2], uf0[3] = u00, u01, u02, u03
                                    gf1[0], gf1[1], gf1[2], gf1[3] = g10, g11, g12, g13
                                    uf1[0], uf1[1], uf1[2], uf1[3] = u10, u11, u12, u13
                                    if cutlass.const_expr(b + 1 < 4):
                                        a0, a1, a2, a3 = na0, na1, na2, na3
                    elif cutlass.const_expr(m_blocks == 8):
                        # Two 4-block ping-pong halves separated by single halfway fence.
                        for half_c in cutlass.range_constexpr(2):
                            base_b = half_c * 4
                            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                                a_ldm_base + Int32(base_b * 1024)
                            )
                            for b in cutlass.range_constexpr(4):
                                blk = base_b + b
                                if cutlass.const_expr(b + 1 < 4):
                                    na0, na1, na2, na3 = ldmatrix_m8n8x4_b16(
                                        a_ldm_base + Int32((blk + 1) * 1024)
                                    )
                                gf0 = gate_acc[blk][0]
                                uf0 = up_acc[blk][0]
                                gf1 = gate_acc[blk][1]
                                uf1 = up_acc[blk][1]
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
                                    gb00, gb01, ub00, ub01,
                                    gb10, gb11, ub10, ub11,
                                    asc[blk],
                                    gate_scale_words[0], up_scale_words[0],
                                    gate_scale_words[1], up_scale_words[1],
                                    bid_a=bid_val,
                                    bid_b=bid_val,
                                    side_effects=True,
                                )
                                gf0[0], gf0[1], gf0[2], gf0[3] = g00, g01, g02, g03
                                uf0[0], uf0[1], uf0[2], uf0[3] = u00, u01, u02, u03
                                gf1[0], gf1[1], gf1[2], gf1[3] = g10, g11, g12, g13
                                uf1[0], uf1[1], uf1[2], uf1[3] = u10, u11, u12, u13
                                if cutlass.const_expr(b + 1 < 4):
                                    a0, a1, a2, a3 = na0, na1, na2, na3
                            if cutlass.const_expr(half_c == 0):
                                w4a8_warp_sched_fence()
                    else:
                        # m_blocks in {1..7}: clean 1-block ping-pong (with halfway fence if >= 5).
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(a_ldm_base)
                        for blk in cutlass.range_constexpr(m_blocks):
                            if cutlass.const_expr(
                                blk + 1 < m_blocks and not (m_blocks >= 5 and blk == 3)
                            ):
                                na0, na1, na2, na3 = ldmatrix_m8n8x4_b16(
                                    a_ldm_base + Int32((blk + 1) * 1024)
                                )
                            gf0 = gate_acc[blk][0]
                            uf0 = up_acc[blk][0]
                            gf1 = gate_acc[blk][1]
                            uf1 = up_acc[blk][1]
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
                                gb00, gb01, ub00, ub01,
                                gb10, gb11, ub10, ub11,
                                asc[blk],
                                gate_scale_words[0], up_scale_words[0],
                                gate_scale_words[1], up_scale_words[1],
                                bid_a=bid_val,
                                bid_b=bid_val,
                                side_effects=True,
                            )
                            gf0[0], gf0[1], gf0[2], gf0[3] = g00, g01, g02, g03
                            uf0[0], uf0[1], uf0[2], uf0[3] = u00, u01, u02, u03
                            gf1[0], gf1[1], gf1[2], gf1[3] = g10, g11, g12, g13
                            uf1[0], uf1[1], uf1[2], uf1[3] = u10, u11, u12, u13
                            if cutlass.const_expr(m_blocks >= 5 and blk == 3):
                                w4a8_warp_sched_fence()
                                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                                    a_ldm_base + Int32(4 * 1024)
                                )
                            elif cutlass.const_expr(blk + 1 < m_blocks):
                                a0, a1, a2, a3 = na0, na1, na2, na3

                if cutlass.const_expr(k_half == 1):
                    # Formal #200 single TMA WAR fence per K128 + publish A[2i+2]+SFA[2i+2].
                    cute.arch.cp_async_wait_group(1)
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

        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        # Compact unroll=1 SwiGLU epilogue (keeps .text strictly < 128 KiB, STACK == 0 B).
        epilogue_base = smem_base
        col_base = warp_n * Int32(16) + (c << Int32(1))
        for epi_blk in cutlass.range(m_blocks, unroll=1):
            row_lo = warp_row_base + (epi_blk << Int32(4)) + q
            row_hi = row_lo + Int32(8)
            for epi_nt in cutlass.range(2, unroll=1):
                epi_col = col_base + (epi_nt << Int32(3))
                idx = (epi_blk << Int32(1)) | epi_nt
                gf_0 = gate_acc[0][0]
                uf_0 = up_acc[0][0]
                g0, g1, g2, g3 = gf_0[0], gf_0[1], gf_0[2], gf_0[3]
                u0, u1, u2, u3 = uf_0[0], uf_0[1], uf_0[2], uf_0[3]
                for b_i in cutlass.range_constexpr(m_blocks):
                    for nt_i in cutlass.range_constexpr(2):
                        if cutlass.const_expr(b_i != 0 or nt_i != 0):
                            match = idx == Int32(b_i * 2 + nt_i)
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
                if row_lo < total_rows:
                    act0 = self._activated_value(g0, u0, alpha_value)
                    act1 = self._activated_value(g1, u1, alpha_value)
                    st_shared_u32(
                        epilogue_base
                        + (row_lo * Int32(self.epi_row_stride) + epi_col) * Int32(2),
                        pack_f32x2_to_bfloat2(act0, act1),
                    )
                if row_hi < total_rows:
                    act2 = self._activated_value(g2, u2, alpha_value)
                    act3 = self._activated_value(g3, u3, alpha_value)
                    st_shared_u32(
                        epilogue_base
                        + (row_hi * Int32(self.epi_row_stride) + epi_col) * Int32(2),
                        pack_f32x2_to_bfloat2(act2, act3),
                    )

        cute.arch.sync_threads()
        return stage, stage_phase

    @cute.jit
    def _store_epilogue_m256_n64(
        self,
        intermediate_u32: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        m128_tile0: Int32,
        output_tile: Int32,
        total_rows: Int32,
        rows_capacity: Int32,
        intermediate_tiles: Int32,
    ):
        """Write M256xN64 BF16 SMEM directly into existing M128 ``tma_intermediate`` + scales."""
        epilogue_base = smem_base
        physical_row_base = Int64(m128_tile0) * Int64(128)
        words_per_row = intermediate_tiles * Int32(32)
        subgroup_lane = tid & Int32(3)
        rows_per_iter = self.compute_threads // 4  # 64 rows/iter
        intermediate_u16 = cute.recast_tensor(intermediate_u32, Uint16)
        physical_tile = output_tile >> Int32(1)
        packed_half = output_tile & Int32(1)
        sf_tile_base = (
            Int64(rows_capacity) * Int64(words_per_row)
            + Int64(physical_tile) * Int64(rows_capacity)
            + physical_row_base
        )
        tma_tile0_word_base = (
            Int64(m128_tile0) * Int64(intermediate_tiles * Int32(2))
            + Int64(output_tile)
        ) * Int64(2048)
        tma_tile_stride_words = Int64(intermediate_tiles * Int32(2)) * Int64(2048)
        row_base = Int32(0)
        while row_base < total_rows:
            row = (tid >> Int32(2)) + row_base
            warp_first_row = warp_idx * Int32(8) + row_base
            if warp_first_row < total_rows:
                scale_word = Uint32(0)
                tile_off = row >> Int32(7)
                local_row = row & Int32(127)
                cur_tma_base = (
                    tma_tile0_word_base + Int64(tile_off) * tma_tile_stride_words
                )
                for block in cutlass.range_constexpr(2):
                    w0 = Uint32(0)
                    w1 = Uint32(0)
                    w2 = Uint32(0)
                    w3 = Uint32(0)
                    block_max = cutlass.Float32(0.0)
                    if row < total_rows:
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
                            cute.arch.shuffle_sync_bfly(block_max, offset=1 << shift),
                        )
                    _, scale_byte = pow2_ceil_ue8m0(
                        block_max * cutlass.Float32(1.0 / FLOAT8_E4M3_MAX)
                    )
                    inv_scale = ue8m0_to_output_scale(scale_byte)
                    if row < total_rows:
                        vec = Int32(block * 2) + (subgroup_lane >> Int32(1))
                        physical_vec = vec ^ ((local_row >> Int32(1)) & Int32(3))
                        swiz_word = (physical_vec << Int32(2)) + (
                            (subgroup_lane & Int32(1)) << Int32(1)
                        )
                        dst_word = cur_tma_base + Int64(
                            local_row * Int32(16) + swiz_word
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
                if row < total_rows and subgroup_lane == Int32(0):
                    sf_u16_idx = (sf_tile_base + Int64(row)) * Int64(2) + Int64(
                        packed_half
                    )
                    intermediate_u16[sf_u16_idx] = Uint16(scale_word & Uint32(0xFFFF))
            row_base += Int32(rows_per_iter)

    @cute.kernel
    def kernel(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        intermediate_u32: cute.Tensor,
        token_map: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        alpha: cute.Tensor,
        input_global_scale: cute.Tensor,
        input_k128_tiles: cutlass.Int32,
        intermediate_tiles: cutlass.Int32,
        packed_w13_tiles: cutlass.Int32,
        a_row_stride_words: cutlass.Int32,
        sfa_row_stride_bytes: cutlass.Int32,
        task_head: cute.Tensor | None = None,
        p2_task_head: cute.Tensor | None = None,
        super_tile_base: cute.Tensor | None = None,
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

        rows_capacity = Int32(token_map.shape[0])
        output_tiles = intermediate_tiles * Int32(2)
        num_experts = Int32(expert_tile_base.shape[0] - 1)
        use_dyn = task_head is not None
        slot_smem = smem_base + Int32(self.slot_smem_offset)
        stb_smem = smem_base + Int32(self.stb_smem_offset)

        mbar_base = cute.make_ptr(
            cutlass.Int64,
            smem_base + Int32(self.mbar_offset),
            cute.AddressSpace.smem,
            assumed_align=8,
        )
        l2_policy_evict_first = create_l2_evict_first_policy()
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

        if cutlass.const_expr(super_tile_base is None):
            _compute_super_tile_base_smem(expert_tile_base, stb_smem, tid, num_experts)
            cute.arch.sync_threads()
            total_super_tiles = ld_shared_u32(
                stb_smem + (num_experts << Int32(2))
            ).to(Int32)
        else:
            total_super_tiles = super_tile_base[num_experts].to(Int32)

        task_tail = total_super_tiles * output_tiles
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
                cute.arch.sync_threads()
                task_slot = task_tail
        else:
            cute.arch.sync_threads()

        mbar_stage = Int32(0)
        mbar_phase = Int32(0)
        while task_slot < task_tail:
            next_slot_buf = Int32(1) - slot_buf
            if cutlass.const_expr(use_dyn):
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
            group_n = Int32(self.p1_group_n)
            full_strips = output_tiles // group_n
            strip_tasks = total_super_tiles * group_n
            full_strip_tasks = full_strips * strip_tasks
            output_tile = Int32(0)
            super_tile_idx = Int32(0)
            if task_slot < full_strip_tasks:
                strip_idx = task_slot // strip_tasks
                rem = task_slot % strip_tasks
                output_tile = strip_idx * group_n + (rem % group_n)
                super_tile_idx = rem // group_n
            else:
                rem_n = cutlass.max(output_tiles - full_strips * group_n, Int32(1))
                rem = task_slot - full_strip_tasks
                output_tile = full_strips * group_n + (rem % rem_n)
                super_tile_idx = rem // rem_n

            expert_idx, st_base = _lookup_super_tile_expert(
                stb_smem, super_tile_base, super_tile_idx, num_experts
            )
            local_st = super_tile_idx - st_base
            exp_t0 = expert_tile_base[expert_idx].to(Int32)
            exp_t1 = expert_tile_base[expert_idx + Int32(1)].to(Int32)
            m128_tile0 = exp_t0 + (local_st << Int32(1))
            has_tile1 = m128_tile0 + Int32(1) < exp_t1
            meta0 = m128_tile0 * intermediate_tiles
            rows0 = cutlass.min(task_valid_rows[meta0].to(Int32), Int32(128))
            rows1 = Int32(0)
            if has_tile1:
                rows1 = cutlass.min(
                    task_valid_rows[meta0 + intermediate_tiles].to(Int32), Int32(128)
                )
            total_rows = rows0 + rows1

            l2_policy = l2_policy_evict_first
            if cutlass.const_expr(self.l2_multitile):
                has_next_st = m128_tile0 + Int32(2) < exp_t1
                l2_policy = (
                    l2_policy_normal if has_next_st else l2_policy_evict_first
                )

            if total_rows > Int32(0):
                common_args = (
                    packed_a_u32,
                    scale_storage,
                    w13_rp,
                    w13_sfb_rp,
                    token_map,
                    alpha,
                    input_global_scale,
                    smem_base,
                    tid,
                    warp_idx,
                    m128_tile0,
                    expert_idx,
                    output_tile,
                    total_rows,
                    input_k128_tiles,
                    intermediate_tiles,
                    packed_w13_tiles,
                    a_row_stride_words,
                    sfa_row_stride_bytes,
                )
                # Split total_rows evenly across the 2 M-warp-groups:
                # half_m = ceil(total_rows / 32) * 16 in {16, 32, 48, 64, 80, 96, 112, 128}.
                if total_rows <= Int32(32):
                    mbar_stage, mbar_phase = self._run_task_m256(
                        *common_args, 16, mbar_base, l2_policy, mbar_stage, mbar_phase
                    )
                elif total_rows <= Int32(64):
                    mbar_stage, mbar_phase = self._run_task_m256(
                        *common_args, 32, mbar_base, l2_policy, mbar_stage, mbar_phase
                    )
                elif total_rows <= Int32(96):
                    mbar_stage, mbar_phase = self._run_task_m256(
                        *common_args, 48, mbar_base, l2_policy, mbar_stage, mbar_phase
                    )
                elif total_rows <= Int32(128):
                    mbar_stage, mbar_phase = self._run_task_m256(
                        *common_args, 64, mbar_base, l2_policy, mbar_stage, mbar_phase
                    )
                elif total_rows <= Int32(160):
                    mbar_stage, mbar_phase = self._run_task_m256(
                        *common_args, 80, mbar_base, l2_policy, mbar_stage, mbar_phase
                    )
                elif total_rows <= Int32(192):
                    mbar_stage, mbar_phase = self._run_task_m256(
                        *common_args, 96, mbar_base, l2_policy, mbar_stage, mbar_phase
                    )
                elif total_rows <= Int32(224):
                    mbar_stage, mbar_phase = self._run_task_m256(
                        *common_args, 112, mbar_base, l2_policy, mbar_stage, mbar_phase
                    )
                else:
                    mbar_stage, mbar_phase = self._run_task_m256(
                        *common_args, 128, mbar_base, l2_policy, mbar_stage, mbar_phase
                    )
                self._store_epilogue_m256_n64(
                    intermediate_u32,
                    smem_base,
                    tid,
                    warp_idx,
                    m128_tile0,
                    output_tile,
                    total_rows,
                    rows_capacity,
                    intermediate_tiles,
                )
                cute.arch.fence_view_async_shared()
                cute.arch.sync_threads()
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


class W4A8SuperTilePhase2N256Kernel:
    """8-warp 5-stage M128xN256 wide-N Phase 2 kernel (W32.2-3B).

    Matches the exact N256 repacked weight layout with a single contiguous
    8,192 B TMA B copy and a single contiguous 1,024 B TMA SFB copy (non-CSF),
    halving P2 task count and activation traffic with zero ``super_tile_base``
    needed, 2x LDSM reuse (8 QMMAs/LDSM, ``m_blocks <= 4`` -> 0 MOV storm),
    and 1 ``BAR.SYNC`` + 1 ``MEMBAR.ALL.CTA`` per K128.
    """

    source_tile_m = 128
    tile_m = 128
    tile_n = 256
    tile_k = 64
    num_warps = 8
    threads_per_cta = num_warps * 32
    stages = 5
    launch_cta_budget = 1

    def __init__(
        self,
        *,
        deterministic_output: bool = False,
        p2_n256_group_n: int | None = None,
        l2_fix: bool = True,
        use_pdl: bool = False,
        csf_inline_branchless: bool | None = None,
        tma_csf_codes: bool | None = None,
    ):
        self.deterministic_output = bool(deterministic_output)
        self.csf_inline = False
        self.csf_reader = None
        self.l2_fix = bool(l2_fix)
        self.use_pdl = bool(use_pdl)
        eff_group_n = (
            w4a8_p2_n256_group_n() if p2_n256_group_n is None else int(p2_n256_group_n)
        )
        self.p2_n256_group_n = eff_group_n
        self.csf_inline_branchless = (
            csf_inline_branchless_enabled()
            if csf_inline_branchless is None
            else bool(csf_inline_branchless)
        )
        self._tma_csf_codes_req = (
            w4a8_tma_csf_codes_enabled()
            if tma_csf_codes is None
            else bool(tma_csf_codes)
        )

        self.a_payload_bytes = self.tile_m * self.tile_k  # 8,192 B
        self.a_scale_bytes = self.tile_m * 4  # 512 B
        self.b_stage_bytes = self.tile_n * self.tile_k // 2  # 8,192 B
        self.sfb_stage_bytes = (self.tile_n // 8) * 8 * 4  # 1,024 B
        self.a_offset = 0
        self.sfa_offset = self.a_offset + self.a_payload_bytes
        self.b_offset = self.sfa_offset + self.a_scale_bytes
        self.sfb_offset = self.b_offset + self.b_stage_bytes
        self.stage_bytes = self.sfb_offset + self.sfb_stage_bytes  # 17,920 B
        self.pipeline_bytes = self.stages * self.stage_bytes  # 89,600 B (87.5 KiB)
        self.epi_row_bytes = 528  # 256 BF16 (512 B) + 16 B pad (bank-conflict-free)
        self.epilogue_bytes = self.tile_m * self.epi_row_bytes  # 67,584 B
        self.shared_bytes = max(self.pipeline_bytes, self.epilogue_bytes)
        self.mbar_offset = ((self.shared_bytes + 7) // 8) * 8
        total_shared_bytes = self.mbar_offset + self.stages * 8
        self.epi_meta_offset = ((total_shared_bytes + 15) // 16) * 16
        total_shared_bytes = self.epi_meta_offset + self.tile_m * 8  # 1,024 B
        self.slot_smem_offset = ((total_shared_bytes + 15) // 16) * 16
        total_shared_bytes = self.slot_smem_offset + 16
        self.shared_words = (total_shared_bytes + 3) // 4

    @property
    def _use_tma_csf_codes(self) -> bool:
        return bool(
            self._tma_csf_codes_req
            and self.csf_inline
            and self.csf_reader is not None
            and self.csf_reader.can_tma_compact_1bit_codes
        )

    @property
    def _csf_bounds0_offset(self) -> int:
        return ((self.shared_words * 4 + 15) // 16) * 16

    @property
    def _csf_bounds1_offset(self) -> int:
        return self._csf_bounds0_offset + self.csf_reader.compact_1bit_bounds_bytes

    @property
    def _region_words(self) -> int:
        if self.csf_inline:
            return (
                self._csf_bounds1_offset
                + self.csf_reader.compact_1bit_bounds_bytes
                + 3
            ) // 4
        return self.shared_words

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return (
            "w4a8_p2_n256",
            self.deterministic_output,
            self.p2_n256_group_n,
            self.l2_fix,
            self.use_pdl,
            self.csf_inline,
            self.csf_inline_branchless if self.csf_inline else False,
            self._use_tma_csf_codes,
        )

    @cute.jit
    def __call__(
        self,
        intermediate_u32: cute.Tensor,
        down_rp: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        scatter_output: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        down_alpha: cute.Tensor,
        global_scale: cute.Tensor,
        trellis_lut: cute.Tensor,
        intermediate_tiles: cutlass.Int32,
        packed_output_tiles: cutlass.Int32,
        max_active_clusters: cutlass.Int32,
        num_pairs: cutlass.Int32,
        stream: cuda.CUstream,
        task_head: cute.Tensor | None = None,
        p1_task_head: cute.Tensor | None = None,
    ):
        del trellis_lut, num_pairs
        grid_z = max_active_clusters * Int32(self.launch_cta_budget)
        self.kernel(
            intermediate_u32,
            down_rp,
            down_sfb_rp,
            scatter_output,
            token_map,
            token_weights,
            task_expert,
            task_valid_rows,
            expert_tile_base,
            down_alpha,
            global_scale,
            intermediate_tiles,
            packed_output_tiles,
            task_head,
            p1_task_head,
        ).launch(
            grid=(1, 1, grid_z),
            block=[self.threads_per_cta, 1, 1],
            min_blocks_per_mp=self.launch_cta_budget,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _stage_slice(
        self,
        down_sfb_rp: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        expert_idx: Int32,
        output_tile_n256: Int32,
        k64_slice: Int32,
        stage: Int32,
        rows_capacity: Int32,
        stage_m: cutlass.Constexpr[int],
        mbar_base,
        l2_policy,
        k_half_const: cutlass.Constexpr[int],
        hoisted_inter_a_ptr: Int64,
        hoisted_inter_sfa_ptr: Int64,
        hoisted_down_b_ptr: Int64,
        hoisted_down_sfb_ptr: Int64,
        bounds0_smem=None,
        hoisted_csf_codes_base0=None,
        hoisted_csf_codes_base1=None,
    ):
        stage_base = smem_base + stage * Int32(self.stage_bytes)
        a_base = stage_base + Int32(self.a_offset)
        sfa_base = stage_base + Int32(self.sfa_offset)
        b_base = stage_base + Int32(self.b_offset)
        sfb_base = stage_base + Int32(self.sfb_offset)
        k128_slice = k64_slice >> Int32(1)
        mbar_u32 = smem_base + Int32(self.mbar_offset) + stage * Int32(8)

        sfb_tma_bytes = (
            1024
            if not self.csf_inline
            else (128 if self._use_tma_csf_codes else 0)
        )
        if tid == Int32(0):
            if cutlass.const_expr(k_half_const == 0):
                tx_bytes = Int32(8192 + stage_m * 64 + stage_m * 4 + sfb_tma_bytes)
            else:
                tx_bytes = Int32(8192 + stage_m * 64)
            cute.arch.mbarrier_arrive_and_expect_tx(mbar_base + stage, tx_bytes)
            # Single contiguous 8,192 B TMA B copy matching exact N256 repacked layout.
            cp_async_bulk_g2s_mbar_l2hint(
                b_base,
                hoisted_down_b_ptr + (Int64(k64_slice) << Int64(13)),
                Int32(8192),
                mbar_u32,
                l2_policy,
            )
            if cutlass.const_expr(k_half_const == 0 and not self.csf_inline):
                cp_async_bulk_g2s_mbar_l2hint(
                    sfb_base,
                    hoisted_down_sfb_ptr + (Int64(k128_slice) << Int64(10)),
                    Int32(1024),
                    mbar_u32,
                    l2_policy,
                )
            elif cutlass.const_expr(k_half_const == 0 and self._use_tma_csf_codes):
                n128_0 = output_tile_n256 << Int32(1)
                self.csf_reader.stage_compact_1bit_codes_tma(
                    down_sfb_rp.iterator,
                    expert_idx,
                    sfb_base,
                    (Int32(0), n128_0, k128_slice),
                    mbar_u32,
                    half_idx=None,
                    l2_policy=l2_policy,
                    codes_base=hoisted_csf_codes_base0,
                )
                self.csf_reader.stage_compact_1bit_codes_tma(
                    down_sfb_rp.iterator,
                    expert_idx,
                    sfb_base + Int32(COMPACT_1BIT_SLOT_BYTES),
                    (Int32(0), n128_0 + Int32(1), k128_slice),
                    mbar_u32,
                    half_idx=None,
                    l2_policy=l2_policy,
                    codes_base=hoisted_csf_codes_base1,
                )
            cp_async_bulk_g2s_mbar(
                a_base,
                hoisted_inter_a_ptr + (Int64(k64_slice) << Int64(13)),
                Int32(stage_m * 64),
                mbar_u32,
            )
            if cutlass.const_expr(k_half_const == 0):
                cp_async_bulk_g2s_mbar(
                    sfa_base,
                    hoisted_inter_sfa_ptr
                    + ((Int64(k128_slice) * Int64(rows_capacity)) << Int64(2)),
                    Int32(stage_m * 4),
                    mbar_u32,
                )

        if cutlass.const_expr(self.csf_inline and k_half_const == 0):
            if tid < Int32(64):
                half_idx = tid >> Int32(5)
                lane_c = tid & Int32(31)
                slot_dst = sfb_base + half_idx * Int32(COMPACT_1BIT_SLOT_BYTES)
                b_smem = bounds0_smem + half_idx * Int32(
                    self.csf_reader.compact_1bit_bounds_bytes
                )
                if cutlass.const_expr(self._use_tma_csf_codes):
                    self.csf_reader.stage_compact_1bit_exceptions(
                        down_sfb_rp.iterator,
                        slot_dst,
                        lane_c,
                        k128_slice,
                        bounds_smem=b_smem,
                    )
                else:
                    c_base = (
                        hoisted_csf_codes_base0
                        if half_idx == Int32(0)
                        else hoisted_csf_codes_base1
                    )
                    self.csf_reader.stage_compact_1bit(
                        down_sfb_rp.iterator,
                        expert_idx,
                        slot_dst,
                        lane_c,
                        (Int32(0), (output_tile_n256 << Int32(1)) + half_idx, k128_slice),
                        bounds_smem=b_smem,
                        half_idx=None,
                        codes_base=c_base,
                    )

    @cute.jit
    def _run_task_n256(
        self,
        intermediate_u32: cute.Tensor,
        down_rp: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        down_scale: cutlass.Float32,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        source_m_tile: Int32,
        expert_idx: Int32,
        output_tile_n256: Int32,
        valid_rows: Int32,
        rows_capacity: Int32,
        intermediate_tiles: Int32,
        packed_output_tiles: Int32,
        half_m: cutlass.Constexpr[int],
        mbar_base,
        l2_policy,
        mbar_stage: Int32,
        mbar_phase: Int32,
    ):
        stage_m = half_m * 2
        m_blocks = half_m // 16  # 1, 2, 3, or 4 (always <= 4 -> 0 MOV storm!)
        lane = tid & Int32(31)
        q = lane >> Int32(2)
        c = lane & Int32(3)
        warp_m = warp_idx >> Int32(2)
        warp_n = warp_idx & Int32(3)
        warp_row_base = warp_m * Int32(half_m)

        ldm_mat = lane >> Int32(3)
        ldm_row = (lane & Int32(7)) + ((ldm_mat & Int32(1)) << Int32(3))
        ldm_vec_k0 = (ldm_mat >> Int32(1)) ^ ((ldm_row >> Int32(1)) & Int32(3))
        ldm_off_k0 = (ldm_row << Int32(6)) + (ldm_vec_k0 << Int32(4))
        b_src_lane_lo = (q << Int32(2)) | (c >> Int32(1))
        b_prmt_sel = Int32(0x5410) + ((c & Int32(1)) * Int32(0x2222))

        total_k64 = intermediate_tiles * Int32(2)
        physical_row_base = source_m_tile * Int32(128)
        epi_tok_base = smem_base + Int32(self.epi_meta_offset)
        epi_wt_base = epi_tok_base + Int32(self.tile_m * 4)

        bounds0_smem = (
            smem_base + Int32(self._csf_bounds0_offset)
            if cutlass.const_expr(self.csf_inline)
            else None
        )
        if cutlass.const_expr(self.csf_inline):
            if tid < Int32(64):
                half_idx = tid >> Int32(5)
                self.csf_reader.prefetch_column_bounds_smem(
                    down_sfb_rp.iterator,
                    expert_idx,
                    (output_tile_n256 << Int32(1)) + half_idx,
                    bounds0_smem
                    + half_idx * Int32(self.csf_reader.compact_1bit_bounds_bytes),
                    tid & Int32(31),
                    num_threads=32,
                    sync_warp_after=False,
                )
            cute.arch.sync_threads()

        # Hoist uniform TMA pointers.
        hoisted_inter_a_ptr = get_ptr_as_int64(
            intermediate_u32,
            Int64(source_m_tile) * Int64(intermediate_tiles * Int32(2)) * Int64(2048),
        )
        hoisted_inter_sfa_ptr = get_ptr_as_int64(
            intermediate_u32,
            Int64(rows_capacity) * Int64(intermediate_tiles * Int32(32))
            + Int64(physical_row_base),
        )
        b_t0 = (expert_idx * packed_output_tiles + output_tile_n256) * intermediate_tiles
        hoisted_down_b_ptr = get_ptr_as_int64(down_rp, Int64(b_t0) * Int64(4096))
        hoisted_down_sfb_ptr = (
            get_ptr_as_int64(down_sfb_rp, Int64(b_t0) * Int64(256))
            if cutlass.const_expr(not self.csf_inline)
            else Int64(0)
        )
        hoisted_csf_codes_base0 = None
        hoisted_csf_codes_base1 = None
        if cutlass.const_expr(self.csf_inline):
            n128_0 = output_tile_n256 << Int32(1)
            hoisted_csf_codes_base0 = self.csf_reader.compact_1bit_codes_base(
                down_sfb_rp.iterator, expert_idx, n128_0
            )
            hoisted_csf_codes_base1 = self.csf_reader.compact_1bit_codes_base(
                down_sfb_rp.iterator, expert_idx, n128_0 + Int32(1)
            )

        # 5-stage pipeline, preload_slices=2, no_tail_barrier=True.
        stage = mbar_stage
        stage_phase = mbar_phase
        preload_stage = stage
        for preload_slice in cutlass.range_constexpr(2):
            if Int32(preload_slice) < total_k64:
                self._stage_slice(
                    down_sfb_rp,
                    smem_base,
                    tid,
                    expert_idx,
                    output_tile_n256,
                    Int32(preload_slice),
                    preload_stage,
                    rows_capacity,
                    stage_m,
                    mbar_base,
                    l2_policy,
                    preload_slice & 1,
                    hoisted_inter_a_ptr,
                    hoisted_inter_sfa_ptr,
                    hoisted_down_b_ptr,
                    hoisted_down_sfb_ptr,
                    bounds0_smem=bounds0_smem,
                    hoisted_csf_codes_base0=hoisted_csf_codes_base0,
                    hoisted_csf_codes_base1=hoisted_csf_codes_base1,
                )
            if cutlass.const_expr(self.csf_inline and (preload_slice & 1) == 0):
                cute.arch.cp_async_commit_group()
            preload_stage += Int32(1)
            if preload_stage == Int32(self.stages):
                preload_stage = Int32(0)

        sfb_bases_lo = None
        sfb_bases_hi = None
        my_n128_half = warp_n >> Int32(1)
        my_local_n64 = warp_n & Int32(1)
        csf_r0_lo = (my_local_n64 << Int32(6)) + q
        csf_r0_hi = csf_r0_lo + Int32(32)
        if cutlass.const_expr(self.csf_inline):
            my_n128_tile = (output_tile_n256 << Int32(1)) + my_n128_half
            sfb_bases_lo = self.csf_reader.load_lane_bases_packed(
                down_sfb_rp.iterator,
                expert_idx,
                my_n128_tile,
                csf_r0_lo,
                row_stride=8,
                n_fragments=4,
            )
            sfb_bases_hi = self.csf_reader.load_lane_bases_packed(
                down_sfb_rp.iterator,
                expert_idx,
                my_n128_tile,
                csf_r0_hi,
                row_stride=8,
                n_fragments=4,
            )
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

        # 8 N-fragments (64 cols/warp) x m_blocks (<= 4) -> 128 FP32 accs/thread.
        facc = tuple(
            tuple(cute.make_rmem_tensor((4,), cutlass.Float32) for _nt in range(8))
            for _blk in range(m_blocks)
        )
        for blk in cutlass.range_constexpr(m_blocks):
            for nt in cutlass.range_constexpr(8):
                facc[blk][nt].fill(0.0)
        sfb_lo = cute.make_rmem_tensor((4,), Uint32)
        sfb_hi = cute.make_rmem_tensor((4,), Uint32)
        sfb_lo.fill(Uint32(0))
        sfb_hi.fill(Uint32(0))
        asc = cute.make_rmem_tensor((m_blocks,), Uint32)
        asc.fill(Uint32(0))

        next_stage = preload_stage
        k128_iter = Int32(0)
        while k128_iter < intermediate_tiles:
            for k_half in cutlass.range_constexpr(2):
                cur_k64 = (k128_iter << Int32(1)) + Int32(k_half)
                stage_base = smem_base + stage * Int32(self.stage_bytes)
                a_base = stage_base + Int32(self.a_offset)
                sfa_base = stage_base + Int32(self.sfa_offset)
                b_base = stage_base + Int32(self.b_offset)
                sfb_base = stage_base + Int32(self.sfb_offset)

                next_slice = cur_k64 + Int32(2)
                if next_slice < total_k64:
                    self._stage_slice(
                        down_sfb_rp,
                        smem_base,
                        tid,
                        expert_idx,
                        output_tile_n256,
                        next_slice,
                        next_stage,
                        rows_capacity,
                        stage_m,
                        mbar_base,
                        l2_policy,
                        k_half,  # (k_half + 2) & 1 == k_half
                        hoisted_inter_a_ptr,
                        hoisted_inter_sfa_ptr,
                        hoisted_down_b_ptr,
                        hoisted_down_sfb_ptr,
                        bounds0_smem=bounds0_smem,
                        hoisted_csf_codes_base0=hoisted_csf_codes_base0,
                        hoisted_csf_codes_base1=hoisted_csf_codes_base1,
                    )
                    if cutlass.const_expr(self.csf_inline and k_half == 0):
                        cute.arch.cp_async_commit_group()
                elif cutlass.const_expr(k_half == 1):
                    if k128_iter == intermediate_tiles - Int32(1):
                        if tid < Int32(stage_m) and tid < valid_rows:
                            phys = Int64(physical_row_base + tid)
                            cp_async_u32_shared_global(
                                epi_tok_base + (tid << Int32(2)),
                                get_ptr_as_int64(token_map, phys),
                            )
                            cp_async_u32_shared_global(
                                epi_wt_base + (tid << Int32(2)),
                                get_ptr_as_int64(token_weights, phys),
                            )
                        cute.arch.cp_async_commit_group()

                cute.arch.mbarrier_wait(mbar_base + stage, phase=stage_phase)

                if cutlass.const_expr(k_half == 0):
                    if cutlass.const_expr(self.csf_inline):
                        my_sfb_slot = sfb_base + my_n128_half * Int32(
                            COMPACT_1BIT_SLOT_BYTES
                        )
                        my_bounds = bounds0_smem + my_n128_half * Int32(
                            self.csf_reader.compact_1bit_bounds_bytes
                        )
                        self.csf_reader.decode_compact_1bit_words(
                            down_sfb_rp.iterator,
                            my_sfb_slot,
                            my_bounds,
                            k128_iter,
                            sfb_bases_lo,
                            csf_r0_lo,
                            sfb_lo,
                            row_stride=8,
                            n_fragments=4,
                            aligned_v4_codes=True,
                            branchless=self.csf_inline_branchless,
                            compact_patch=True,
                        )
                        self.csf_reader.decode_compact_1bit_words(
                            down_sfb_rp.iterator,
                            my_sfb_slot,
                            my_bounds,
                            k128_iter,
                            sfb_bases_hi,
                            csf_r0_hi,
                            sfb_hi,
                            row_stride=8,
                            n_fragments=4,
                            aligned_v4_codes=True,
                            branchless=self.csf_inline_branchless,
                            compact_patch=True,
                        )
                    else:
                        n8_base = warp_n * Int32(8)
                        for nt in cutlass.range_constexpr(4):
                            sfb_lo[nt] = ld_shared_u32(
                                sfb_base
                                + (((n8_base + Int32(nt)) * Int32(8) + q) << Int32(2))
                            )
                            sfb_hi[nt] = ld_shared_u32(
                                sfb_base
                                + (
                                    ((n8_base + Int32(4 + nt)) * Int32(8) + q)
                                    << Int32(2)
                                )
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
                    # Load & unpack both N32 halves for this warp (16 B regs total)
                    # so each LDSM (m_blocks <= 4) feeds 8 QMMAs (2x LDSM reuse!).
                    n32_0 = Int32(kb * 8) + (warp_n << Int32(1))
                    b_off0 = (n32_0 * Int32(32) + b_src_lane_lo) << Int32(4)
                    b_off1 = ((n32_0 + Int32(1)) * Int32(32) + b_src_lane_lo) << Int32(4)

                    w0_lo, w1_lo, w2_lo, w3_lo = ld_shared_v4_u32(b_base + b_off0)
                    w0_hi, w1_hi, w2_hi, w3_hi = ld_shared_v4_u32(
                        b_base + b_off0 + Int32(32)
                    )
                    b00, b01 = e2m1x8_to_qmma_e2m1x8(byte_perm(w0_lo, w0_hi, b_prmt_sel))
                    b10, b11 = e2m1x8_to_qmma_e2m1x8(byte_perm(w1_lo, w1_hi, b_prmt_sel))
                    b20, b21 = e2m1x8_to_qmma_e2m1x8(byte_perm(w2_lo, w2_hi, b_prmt_sel))
                    b30, b31 = e2m1x8_to_qmma_e2m1x8(byte_perm(w3_lo, w3_hi, b_prmt_sel))

                    v0_lo, v1_lo, v2_lo, v3_lo = ld_shared_v4_u32(b_base + b_off1)
                    v0_hi, v1_hi, v2_hi, v3_hi = ld_shared_v4_u32(
                        b_base + b_off1 + Int32(32)
                    )
                    c00, c01 = e2m1x8_to_qmma_e2m1x8(byte_perm(v0_lo, v0_hi, b_prmt_sel))
                    c10, c11 = e2m1x8_to_qmma_e2m1x8(byte_perm(v1_lo, v1_hi, b_prmt_sel))
                    c20, c21 = e2m1x8_to_qmma_e2m1x8(byte_perm(v2_lo, v2_hi, b_prmt_sel))
                    c30, c31 = e2m1x8_to_qmma_e2m1x8(byte_perm(v3_lo, v3_hi, b_prmt_sel))

                    ldm_off = (
                        ldm_off_k0
                        if cutlass.const_expr(kb == 0)
                        else (ldm_off_k0 ^ Int32(32))
                    )
                    a_ldm_base = a_base + warp_row_base * Int32(64) + ldm_off

                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(a_ldm_base)
                    for blk in cutlass.range_constexpr(m_blocks):
                        if cutlass.const_expr(blk + 1 < m_blocks):
                            na0, na1, na2, na3 = ldmatrix_m8n8x4_b16(
                                a_ldm_base + Int32((blk + 1) * 1024)
                            )
                        f0, f1, f2, f3 = (
                            facc[blk][0],
                            facc[blk][1],
                            facc[blk][2],
                            facc[blk][3],
                        )
                        (
                            d00, d01, d02, d03,
                            d10, d11, d12, d13,
                            d20, d21, d22, d23,
                            d30, d31, d32, d33,
                        ) = mxfp8_mma_m16n32k32_e2m1(
                            f0[0], f0[1], f0[2], f0[3],
                            f1[0], f1[1], f1[2], f1[3],
                            f2[0], f2[1], f2[2], f2[3],
                            f3[0], f3[1], f3[2], f3[3],
                            a0, a1, a2, a3,
                            b00, b01, b10, b11, b20, b21, b30, b31,
                            asc[blk],
                            sfb_lo[0], sfb_lo[1], sfb_lo[2], sfb_lo[3],
                            bid_a=bid_val,
                            bid_b=bid_val,
                            side_effects=True,
                        )
                        f0[0], f0[1], f0[2], f0[3] = d00, d01, d02, d03
                        f1[0], f1[1], f1[2], f1[3] = d10, d11, d12, d13
                        f2[0], f2[1], f2[2], f2[3] = d20, d21, d22, d23
                        f3[0], f3[1], f3[2], f3[3] = d30, d31, d32, d33

                        g0, g1, g2, g3 = (
                            facc[blk][4],
                            facc[blk][5],
                            facc[blk][6],
                            facc[blk][7],
                        )
                        (
                            e00, e01, e02, e03,
                            e10, e11, e12, e13,
                            e20, e21, e22, e23,
                            e30, e31, e32, e33,
                        ) = mxfp8_mma_m16n32k32_e2m1(
                            g0[0], g0[1], g0[2], g0[3],
                            g1[0], g1[1], g1[2], g1[3],
                            g2[0], g2[1], g2[2], g2[3],
                            g3[0], g3[1], g3[2], g3[3],
                            a0, a1, a2, a3,
                            c00, c01, c10, c11, c20, c21, c30, c31,
                            asc[blk],
                            sfb_hi[0], sfb_hi[1], sfb_hi[2], sfb_hi[3],
                            bid_a=bid_val,
                            bid_b=bid_val,
                            side_effects=True,
                        )
                        g0[0], g0[1], g0[2], g0[3] = e00, e01, e02, e03
                        g1[0], g1[1], g1[2], g1[3] = e10, e11, e12, e13
                        g2[0], g2[1], g2[2], g2[3] = e20, e21, e22, e23
                        g3[0], g3[1], g3[2], g3[3] = e30, e31, e32, e33
                        if cutlass.const_expr(blk + 1 < m_blocks):
                            a0, a1, a2, a3 = na0, na1, na2, na3

                if cutlass.const_expr(k_half == 1):
                    # Formal #200 single TMA WAR fence + single BAR.SYNC per K128
                    # (also drains CSF exceptions & last-iter epi_meta LDGSTS).
                    cute.arch.cp_async_wait_group(0)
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

        # Write BF16x2 to SMEM (epi_row_bytes = 528, bank-conflict-free).
        epi_scales = cute.make_tensor(
            cute.make_ptr(
                cutlass.Float32,
                epi_wt_base,
                cute.AddressSpace.smem,
                assumed_align=4,
            ),
            cute.make_layout(self.tile_m),
        )
        local_col_base = warp_n * Int32(64) + (c << Int32(1))
        for blk in cutlass.range_constexpr(m_blocks):
            row_lo = warp_row_base + Int32(blk * 16) + q
            row_hi = row_lo + Int32(8)
            if row_lo < valid_rows:
                scale_lo = down_scale * epi_scales[row_lo]
                row_smem_lo = (
                    smem_base
                    + row_lo * Int32(self.epi_row_bytes)
                    + (local_col_base << Int32(1))
                )
                for nt in cutlass.range_constexpr(8):
                    frag_lo = facc[blk][nt]
                    st_shared_u32(
                        row_smem_lo + Int32(nt * 16),
                        pack_f32x2_to_bfloat2(scale_lo * frag_lo[0], scale_lo * frag_lo[1]),
                    )
            if row_hi < valid_rows:
                scale_hi = down_scale * epi_scales[row_hi]
                row_smem_hi = (
                    smem_base
                    + row_hi * Int32(self.epi_row_bytes)
                    + (local_col_base << Int32(1))
                )
                for nt in cutlass.range_constexpr(8):
                    frag_hi = facc[blk][nt]
                    st_shared_u32(
                        row_smem_hi + Int32(nt * 16),
                        pack_f32x2_to_bfloat2(scale_hi * frag_hi[2], scale_hi * frag_hi[3]),
                    )

        cute.arch.sync_threads()
        return stage, stage_phase

    @cute.jit
    def _store_epilogue_m128_n256(
        self,
        scatter_output: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        output_tile_n256: Int32,
        valid_rows: Int32,
    ):
        """Full 32-lane coalesced warp-per-row BF16x8 scatter-add epilogue (8 rows/iter)."""
        epi_row_bytes = Int32(self.epi_row_bytes)
        epi_tok_base = smem_base + Int32(self.epi_meta_offset)
        scatter_n = Int32(scatter_output.shape[1])
        warp_row = tid >> Int32(5)  # 0..7
        sub_lane = tid & Int32(31)  # 0..31 -> 32 * 8 = 256 BF16 cols
        col_base_ptr = get_ptr_as_int64(
            scatter_output,
            Int64(output_tile_n256 * Int32(256) + (sub_lane << Int32(3))),
        )
        row_stride_bytes = Int64(scatter_n) << Int64(1)
        static_vec16 = isinstance(scatter_output.shape[1], int) and (
            scatter_output.shape[1] % 8 == 0
        )
        if cutlass.const_expr(static_vec16):
            row = warp_row
            if row < valid_rows:
                tok = ld_shared_u32(epi_tok_base + (row << Int32(2))).to(Int32)
                row_smem = smem_base + row * epi_row_bytes + (sub_lane << Int32(4))
                while row < valid_rows:
                    next_row = row + Int32(8)
                    next_tok = Int32(0)
                    if next_row < valid_rows:
                        next_tok = ld_shared_u32(
                            epi_tok_base + (next_row << Int32(2))
                        ).to(Int32)
                    v0, v1, v2, v3 = ld_shared_v4_u32(row_smem)
                    addr = col_base_ptr + Int64(tok) * row_stride_bytes
                    if cutlass.const_expr(self.deterministic_output):
                        st_global_v4_u32(addr, v0, v1, v2, v3)
                    else:
                        red_add_global_v4_bf16x2(addr, v0, v1, v2, v3)
                    row = next_row
                    tok = next_tok
                    row_smem = row_smem + Int32(8 * self.epi_row_bytes)
        else:
            scatter_base_ptr = get_ptr_as_int64(scatter_output, Int64(0))
            vec16_aligned = ((scatter_base_ptr & Int64(15)) == Int64(0)) and (
                (scatter_n & Int32(7)) == Int32(0)
            )
            row = warp_row
            if row < valid_rows:
                tok = ld_shared_u32(epi_tok_base + (row << Int32(2))).to(Int32)
                row_smem = smem_base + row * epi_row_bytes + (sub_lane << Int32(4))
                while row < valid_rows:
                    next_row = row + Int32(8)
                    next_tok = Int32(0)
                    if next_row < valid_rows:
                        next_tok = ld_shared_u32(
                            epi_tok_base + (next_row << Int32(2))
                        ).to(Int32)
                    v0, v1, v2, v3 = ld_shared_v4_u32(row_smem)
                    addr = col_base_ptr + Int64(tok) * row_stride_bytes
                    if vec16_aligned:
                        if cutlass.const_expr(self.deterministic_output):
                            st_global_v4_u32(addr, v0, v1, v2, v3)
                        else:
                            red_add_global_v4_bf16x2(addr, v0, v1, v2, v3)
                    else:
                        if cutlass.const_expr(self.deterministic_output):
                            st_global_u32(addr, v0)
                            st_global_u32(addr + Int64(4), v1)
                            st_global_u32(addr + Int64(8), v2)
                            st_global_u32(addr + Int64(12), v3)
                        else:
                            red_add_global_bf16x2(addr, v0)
                            red_add_global_bf16x2(addr + Int64(4), v1)
                            red_add_global_bf16x2(addr + Int64(8), v2)
                            red_add_global_bf16x2(addr + Int64(12), v3)
                    row = next_row
                    tok = next_tok
                    row_smem = row_smem + Int32(8 * self.epi_row_bytes)

    @cute.kernel
    def kernel(
        self,
        intermediate_u32: cute.Tensor,
        down_rp: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        scatter_output: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        down_alpha: cute.Tensor,
        global_scale: cute.Tensor,
        intermediate_tiles: cutlass.Int32,
        packed_output_tiles: cutlass.Int32,
        task_head: cute.Tensor | None = None,
        p1_task_head: cute.Tensor | None = None,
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

        rows_capacity = Int32(token_map.shape[0])
        output_tiles = packed_output_tiles
        num_experts = Int32(expert_tile_base.shape[0] - 1)
        use_dyn = task_head is not None
        slot_smem = smem_base + Int32(self.slot_smem_offset)

        mbar_base = cute.make_ptr(
            cutlass.Int64,
            smem_base + Int32(self.mbar_offset),
            cute.AddressSpace.smem,
            assumed_align=8,
        )
        l2_policy_evict_first = create_l2_evict_first_policy()
        l2_policy_normal = create_l2_evict_normal_policy()
        if tid == Int32(0):
            for s in cutlass.range_constexpr(self.stages):
                cute.arch.mbarrier_init(mbar_base + Int32(s), Int32(1))
        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(p1_task_head is not None):
            if Int32(bidz) == Int32(0) and tid == Int32(0):
                p1_task_head[Int32(0)] = Int32(0)

        source_m_tiles = expert_tile_base[num_experts].to(Int32)
        task_tail = source_m_tiles * output_tiles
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
                cute.arch.sync_threads()
                task_slot = task_tail
        else:
            cute.arch.sync_threads()

        mbar_stage = Int32(0)
        mbar_phase = Int32(0)
        while task_slot < task_tail:
            next_slot_buf = Int32(1) - slot_buf
            if cutlass.const_expr(use_dyn):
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
            group_n = Int32(self.p2_n256_group_n)
            full_strips = output_tiles // group_n
            strip_tasks = source_m_tiles * group_n
            full_strip_tasks = full_strips * strip_tasks
            output_tile_n256 = Int32(0)
            source_m_tile = Int32(0)
            if task_slot < full_strip_tasks:
                strip_idx = task_slot // strip_tasks
                rem = task_slot % strip_tasks
                output_tile_n256 = strip_idx * group_n + (rem % group_n)
                source_m_tile = rem // group_n
            else:
                rem_n = cutlass.max(output_tiles - full_strips * group_n, Int32(1))
                rem = task_slot - full_strip_tasks
                output_tile_n256 = full_strips * group_n + (rem % rem_n)
                source_m_tile = rem // rem_n

            phase1_meta = source_m_tile * intermediate_tiles
            expert_idx = task_expert[phase1_meta].to(Int32)
            valid_rows = cutlass.max(
                cutlass.min(task_valid_rows[phase1_meta].to(Int32), Int32(128)),
                Int32(0),
            )
            l2_policy = l2_policy_evict_first
            if cutlass.const_expr(self.l2_fix):
                next_meta = phase1_meta + intermediate_tiles
                has_lockstep_next = (
                    valid_rows == Int32(128)
                    and source_m_tile + Int32(1) < source_m_tiles
                    and task_expert[next_meta].to(Int32) == expert_idx
                    and task_valid_rows[next_meta].to(Int32) >= Int32(128)
                )
                l2_policy = (
                    l2_policy_normal if has_lockstep_next else l2_policy_evict_first
                )

            if valid_rows > Int32(0):
                down_scale = down_alpha[expert_idx].to(cutlass.Float32) * global_scale[
                    0 if cutlass.const_expr(global_scale.shape[0] == 1) else expert_idx
                ].to(cutlass.Float32)
                common_args = (
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    token_map,
                    token_weights,
                    down_scale,
                    smem_base,
                    tid,
                    warp_idx,
                    source_m_tile,
                    expert_idx,
                    output_tile_n256,
                    valid_rows,
                    rows_capacity,
                    intermediate_tiles,
                    packed_output_tiles,
                )
                if valid_rows <= Int32(32):
                    mbar_stage, mbar_phase = self._run_task_n256(
                        *common_args, 16, mbar_base, l2_policy, mbar_stage, mbar_phase
                    )
                elif valid_rows <= Int32(64):
                    mbar_stage, mbar_phase = self._run_task_n256(
                        *common_args, 32, mbar_base, l2_policy, mbar_stage, mbar_phase
                    )
                elif valid_rows <= Int32(96):
                    mbar_stage, mbar_phase = self._run_task_n256(
                        *common_args, 48, mbar_base, l2_policy, mbar_stage, mbar_phase
                    )
                else:
                    mbar_stage, mbar_phase = self._run_task_n256(
                        *common_args, 64, mbar_base, l2_policy, mbar_stage, mbar_phase
                    )
                self._store_epilogue_m128_n256(
                    scatter_output,
                    smem_base,
                    tid,
                    output_tile_n256,
                    valid_rows,
                )
                cute.arch.fence_view_async_shared()
                cute.arch.sync_threads()
            elif cutlass.const_expr(use_dyn):
                cute.arch.sync_threads()

            if cutlass.const_expr(use_dyn):
                task_slot = ld_shared_u32(
                    slot_smem + (next_slot_buf << Int32(2))
                ).to(Int32)
                slot_buf = next_slot_buf
            else:
                task_slot += Int32(gdimz)


class W4A8SuperTilePhase2M256Kernel:
    """8-warp 4-stage M256xN128 weight-stationary Phase 2 kernel (W32.2-3B).

    Processes up to 2 consecutive M128 tiles (``total_rows in [1..256]``) of the
    same expert in a single K-sweep, sharing W2 weights & SFB/CSF across both
    M-warp-groups (``warp_m=2, warp_n=4``, ``blk=256``, ``1 CTA/SM``, ``stages=4``,
    ``preload_slices=2``, ``no_tail_barrier=True``).
    """

    source_tile_m = 128
    tile_m = 256
    tile_n = 128
    tile_k = 64
    num_warps = 8
    threads_per_cta = num_warps * 32
    stages = 4
    launch_cta_budget = 1

    def __init__(
        self,
        *,
        deterministic_output: bool = False,
        p2_group_n: int = 8,
        l2_fix: bool = True,
        use_pdl: bool = False,
        csf_inline_branchless: bool | None = None,
        tma_csf_codes: bool | None = None,
    ):
        self.deterministic_output = bool(deterministic_output)
        self.csf_inline = False
        self.csf_reader = None
        self.p2_group_n = int(p2_group_n)
        self.l2_fix = bool(l2_fix)
        self.use_pdl = bool(use_pdl)
        self.csf_inline_branchless = (
            csf_inline_branchless_enabled()
            if csf_inline_branchless is None
            else bool(csf_inline_branchless)
        )
        self._tma_csf_codes_req = (
            w4a8_tma_csf_codes_enabled()
            if tma_csf_codes is None
            else bool(tma_csf_codes)
        )

        self.a_payload_bytes = self.tile_m * self.tile_k  # 16,384 B
        self.a_scale_bytes = self.tile_m * 4  # 1,024 B
        self.b_stage_bytes = self.tile_n * self.tile_k // 2  # 4,096 B
        self.sfb_stage_bytes = (self.tile_n // 8) * 8 * 4  # 512 B
        self.a_offset = 0
        self.sfa_offset = self.a_offset + self.a_payload_bytes
        self.b_offset = self.sfa_offset + self.a_scale_bytes
        self.sfb_offset = self.b_offset + self.b_stage_bytes
        self.stage_bytes = self.sfb_offset + self.sfb_stage_bytes  # 22,016 B
        self.pipeline_bytes = self.stages * self.stage_bytes  # 88,064 B (86.0 KiB)
        self.epi_row_bytes = 272  # 128 BF16 (256 B) + 16 B pad
        self.epilogue_bytes = self.tile_m * self.epi_row_bytes  # 69,632 B
        self.shared_bytes = max(self.pipeline_bytes, self.epilogue_bytes)
        self.mbar_offset = ((self.shared_bytes + 7) // 8) * 8
        total_shared_bytes = self.mbar_offset + self.stages * 8
        self.epi_meta_offset = ((total_shared_bytes + 15) // 16) * 16
        total_shared_bytes = self.epi_meta_offset + self.tile_m * 8  # 2,048 B
        self.slot_smem_offset = ((total_shared_bytes + 15) // 16) * 16
        total_shared_bytes = self.slot_smem_offset + 16
        self.stb_smem_offset = ((total_shared_bytes + 15) // 16) * 16
        total_shared_bytes = self.stb_smem_offset + _STB_SMEM_BYTES
        self.shared_words = (total_shared_bytes + 3) // 4

    @property
    def _use_tma_csf_codes(self) -> bool:
        return bool(
            self._tma_csf_codes_req
            and self.csf_inline
            and self.csf_reader is not None
            and self.csf_reader.can_tma_compact_1bit_codes
        )

    @property
    def _csf_bounds_offset(self) -> int:
        return ((self.shared_words * 4 + 15) // 16) * 16

    @property
    def _region_words(self) -> int:
        if self.csf_inline:
            return (
                self._csf_bounds_offset
                + self.csf_reader.compact_1bit_bounds_bytes
                + 3
            ) // 4
        return self.shared_words

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return (
            "w4a8_p2_m256",
            self.deterministic_output,
            self.p2_group_n,
            self.l2_fix,
            self.use_pdl,
            self.csf_inline,
            self.csf_inline_branchless if self.csf_inline else False,
            self._use_tma_csf_codes,
        )

    @cute.jit
    def __call__(
        self,
        intermediate_u32: cute.Tensor,
        down_rp: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        scatter_output: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        down_alpha: cute.Tensor,
        global_scale: cute.Tensor,
        trellis_lut: cute.Tensor,
        intermediate_tiles: cutlass.Int32,
        packed_output_tiles: cutlass.Int32,
        max_active_clusters: cutlass.Int32,
        num_pairs: cutlass.Int32,
        stream: cuda.CUstream,
        task_head: cute.Tensor | None = None,
        p1_task_head: cute.Tensor | None = None,
        super_tile_base: cute.Tensor | None = None,
    ):
        del task_expert, trellis_lut, num_pairs
        grid_z = max_active_clusters * Int32(self.launch_cta_budget)
        self.kernel(
            intermediate_u32,
            down_rp,
            down_sfb_rp,
            scatter_output,
            token_map,
            token_weights,
            task_valid_rows,
            expert_tile_base,
            down_alpha,
            global_scale,
            intermediate_tiles,
            packed_output_tiles,
            task_head,
            p1_task_head,
            super_tile_base,
        ).launch(
            grid=(1, 1, grid_z),
            block=[self.threads_per_cta, 1, 1],
            min_blocks_per_mp=self.launch_cta_budget,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _stage_slice(
        self,
        down_sfb_rp: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        k64_slice: Int32,
        stage: Int32,
        rows_capacity: Int32,
        stage_m: cutlass.Constexpr[int],
        mbar_base,
        l2_policy,
        k_half_const: cutlass.Constexpr[int],
        hoisted_inter_a0_ptr: Int64,
        hoisted_inter_a1_ptr: Int64,
        hoisted_inter_sfa_ptr: Int64,
        hoisted_down_b_ptr: Int64,
        hoisted_down_sfb_ptr: Int64,
        bounds_smem=None,
        hoisted_csf_codes_base=None,
    ):
        stage_base = smem_base + stage * Int32(self.stage_bytes)
        a_base = stage_base + Int32(self.a_offset)
        sfa_base = stage_base + Int32(self.sfa_offset)
        b_base = stage_base + Int32(self.b_offset)
        sfb_base = stage_base + Int32(self.sfb_offset)
        k128_slice = k64_slice >> Int32(1)
        mbar_u32 = smem_base + Int32(self.mbar_offset) + stage * Int32(8)

        sfb_tma_bytes = (
            512
            if not self.csf_inline
            else (64 if self._use_tma_csf_codes else 0)
        )
        if tid == Int32(0):
            if cutlass.const_expr(k_half_const == 0):
                tx_bytes = Int32(4096 + stage_m * 64 + stage_m * 4 + sfb_tma_bytes)
            else:
                tx_bytes = Int32(4096 + stage_m * 64)
            cute.arch.mbarrier_arrive_and_expect_tx(mbar_base + stage, tx_bytes)
            # TMA-first: issue W2 B + SFB before A.
            b_src_ptr = hoisted_down_b_ptr + (Int64(k64_slice) << Int64(13))
            cp_async_bulk_g2s_mbar_l2hint(
                b_base, b_src_ptr, Int32(2048), mbar_u32, l2_policy
            )
            cp_async_bulk_g2s_mbar_l2hint(
                b_base + Int32(2048),
                b_src_ptr + Int64(4096),
                Int32(2048),
                mbar_u32,
                l2_policy,
            )
            if cutlass.const_expr(k_half_const == 0 and not self.csf_inline):
                cp_async_bulk_g2s_mbar_l2hint(
                    sfb_base,
                    hoisted_down_sfb_ptr + (Int64(k128_slice) << Int64(10)),
                    Int32(512),
                    mbar_u32,
                    l2_policy,
                )
            elif cutlass.const_expr(k_half_const == 0 and self._use_tma_csf_codes):
                self.csf_reader.stage_compact_1bit_codes_tma(
                    down_sfb_rp.iterator,
                    expert_idx,
                    sfb_base,
                    (Int32(0), output_tile, k128_slice),
                    mbar_u32,
                    half_idx=None,
                    l2_policy=l2_policy,
                    codes_base=hoisted_csf_codes_base,
                )
            a_k64_off = Int64(k64_slice) << Int64(13)
            if cutlass.const_expr(stage_m <= 128):
                cp_async_bulk_g2s_mbar(
                    a_base,
                    hoisted_inter_a0_ptr + a_k64_off,
                    Int32(stage_m * 64),
                    mbar_u32,
                )
            else:
                cp_async_bulk_g2s_mbar(
                    a_base,
                    hoisted_inter_a0_ptr + a_k64_off,
                    Int32(128 * 64),
                    mbar_u32,
                )
                cp_async_bulk_g2s_mbar(
                    a_base + Int32(128 * 64),
                    hoisted_inter_a1_ptr + a_k64_off,
                    Int32((stage_m - 128) * 64),
                    mbar_u32,
                )
            if cutlass.const_expr(k_half_const == 0):
                cp_async_bulk_g2s_mbar(
                    sfa_base,
                    hoisted_inter_sfa_ptr
                    + ((Int64(k128_slice) * Int64(rows_capacity)) << Int64(2)),
                    Int32(stage_m * 4),
                    mbar_u32,
                )

        if cutlass.const_expr(self.csf_inline and k_half_const == 0):
            if tid < Int32(32):
                if cutlass.const_expr(self._use_tma_csf_codes):
                    self.csf_reader.stage_compact_1bit_exceptions(
                        down_sfb_rp.iterator,
                        sfb_base,
                        tid,
                        k128_slice,
                        bounds_smem=bounds_smem,
                    )
                else:
                    self.csf_reader.stage_compact_1bit(
                        down_sfb_rp.iterator,
                        expert_idx,
                        sfb_base,
                        tid,
                        (Int32(0), output_tile, k128_slice),
                        bounds_smem=bounds_smem,
                        half_idx=None,
                        codes_base=hoisted_csf_codes_base,
                    )

    @cute.jit
    def _run_task_m256(
        self,
        intermediate_u32: cute.Tensor,
        down_rp: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        down_scale: cutlass.Float32,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        m128_tile0: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        total_rows: Int32,
        rows_capacity: Int32,
        intermediate_tiles: Int32,
        packed_output_tiles: Int32,
        half_m: cutlass.Constexpr[int],
        mbar_base,
        l2_policy,
        mbar_stage: Int32,
        mbar_phase: Int32,
    ):
        stage_m = half_m * 2
        m_blocks = half_m // 16
        lane = tid & Int32(31)
        q = lane >> Int32(2)
        c = lane & Int32(3)
        warp_m = warp_idx >> Int32(2)
        warp_n = warp_idx & Int32(3)
        warp_row_base = warp_m * Int32(half_m)

        ldm_mat = lane >> Int32(3)
        ldm_row = (lane & Int32(7)) + ((ldm_mat & Int32(1)) << Int32(3))
        ldm_vec_k0 = (ldm_mat >> Int32(1)) ^ ((ldm_row >> Int32(1)) & Int32(3))
        ldm_off_k0 = (ldm_row << Int32(6)) + (ldm_vec_k0 << Int32(4))
        b_src_lane_lo = (q << Int32(2)) | (c >> Int32(1))
        b_prmt_sel = Int32(0x5410) + ((c & Int32(1)) * Int32(0x2222))

        total_k64 = intermediate_tiles * Int32(2)
        physical_row_base = m128_tile0 * Int32(128)
        epi_tok_base = smem_base + Int32(self.epi_meta_offset)
        epi_wt_base = epi_tok_base + Int32(self.tile_m * 4)

        bounds_smem = (
            smem_base + Int32(self._csf_bounds_offset)
            if cutlass.const_expr(self.csf_inline)
            else None
        )
        if cutlass.const_expr(self.csf_inline):
            if tid < Int32(32):
                self.csf_reader.prefetch_column_bounds_smem(
                    down_sfb_rp.iterator,
                    expert_idx,
                    output_tile,
                    bounds_smem,
                    tid,
                    num_threads=32,
                    sync_warp_after=False,
                )
            cute.arch.sync_threads()

        # Hoist uniform TMA pointers.
        tma_tile_words = Int64(intermediate_tiles * Int32(2)) * Int64(2048)
        hoisted_inter_a0_ptr = get_ptr_as_int64(
            intermediate_u32, Int64(m128_tile0) * tma_tile_words
        )
        hoisted_inter_a1_ptr = hoisted_inter_a0_ptr + (tma_tile_words << Int64(2))
        hoisted_inter_sfa_ptr = get_ptr_as_int64(
            intermediate_u32,
            Int64(rows_capacity) * Int64(intermediate_tiles * Int32(32))
            + Int64(physical_row_base),
        )
        pt = output_tile >> Int32(1)
        pn32 = (output_tile & Int32(1)) * Int32(4)
        b_t0 = (expert_idx * packed_output_tiles + pt) * intermediate_tiles
        hoisted_down_b_ptr = get_ptr_as_int64(
            down_rp, Int64(b_t0) * Int64(4096) + Int64(pn32 * Int32(128))
        )
        hoisted_down_sfb_ptr = (
            get_ptr_as_int64(
                down_sfb_rp, Int64(b_t0) * Int64(256) + Int64(pn32 * Int32(32))
            )
            if cutlass.const_expr(not self.csf_inline)
            else Int64(0)
        )
        hoisted_csf_codes_base = None
        if cutlass.const_expr(self.csf_inline):
            hoisted_csf_codes_base = self.csf_reader.compact_1bit_codes_base(
                down_sfb_rp.iterator, expert_idx, output_tile
            )

        # 4-stage pipeline, preload_slices=2, no_tail_barrier=True.
        stage = mbar_stage
        stage_phase = mbar_phase
        preload_stage = stage
        for preload_slice in cutlass.range_constexpr(2):
            if Int32(preload_slice) < total_k64:
                self._stage_slice(
                    down_sfb_rp,
                    smem_base,
                    tid,
                    expert_idx,
                    output_tile,
                    Int32(preload_slice),
                    preload_stage,
                    rows_capacity,
                    stage_m,
                    mbar_base,
                    l2_policy,
                    preload_slice & 1,
                    hoisted_inter_a0_ptr,
                    hoisted_inter_a1_ptr,
                    hoisted_inter_sfa_ptr,
                    hoisted_down_b_ptr,
                    hoisted_down_sfb_ptr,
                    bounds_smem=bounds_smem,
                    hoisted_csf_codes_base=hoisted_csf_codes_base,
                )
            if cutlass.const_expr(self.csf_inline and (preload_slice & 1) == 0):
                cute.arch.cp_async_commit_group()
            preload_stage += Int32(1)
            if preload_stage == Int32(self.stages):
                preload_stage = Int32(0)

        sfb_bases_packed = None
        csf_r0 = warp_n * Int32(32) + q
        if cutlass.const_expr(self.csf_inline):
            sfb_bases_packed = self.csf_reader.load_lane_bases_packed(
                down_sfb_rp.iterator,
                expert_idx,
                output_tile,
                csf_r0,
                row_stride=8,
                n_fragments=4,
            )
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

        facc = tuple(
            tuple(cute.make_rmem_tensor((4,), cutlass.Float32) for _nt in range(4))
            for _blk in range(m_blocks)
        )
        for blk in cutlass.range_constexpr(m_blocks):
            for nt in cutlass.range_constexpr(4):
                facc[blk][nt].fill(0.0)
        sfb_reg = cute.make_rmem_tensor((4,), Uint32)
        sfb_reg.fill(Uint32(0))
        asc = cute.make_rmem_tensor((m_blocks,), Uint32)
        asc.fill(Uint32(0))

        next_stage = preload_stage
        k128_iter = Int32(0)
        while k128_iter < intermediate_tiles:
            for k_half in cutlass.range_constexpr(2):
                cur_k64 = (k128_iter << Int32(1)) + Int32(k_half)
                stage_base = smem_base + stage * Int32(self.stage_bytes)
                a_base = stage_base + Int32(self.a_offset)
                sfa_base = stage_base + Int32(self.sfa_offset)
                b_base = stage_base + Int32(self.b_offset)
                sfb_base = stage_base + Int32(self.sfb_offset)

                next_slice = cur_k64 + Int32(2)
                if next_slice < total_k64:
                    self._stage_slice(
                        down_sfb_rp,
                        smem_base,
                        tid,
                        expert_idx,
                        output_tile,
                        next_slice,
                        next_stage,
                        rows_capacity,
                        stage_m,
                        mbar_base,
                        l2_policy,
                        k_half,  # (k_half + 2) & 1 == k_half
                        hoisted_inter_a0_ptr,
                        hoisted_inter_a1_ptr,
                        hoisted_inter_sfa_ptr,
                        hoisted_down_b_ptr,
                        hoisted_down_sfb_ptr,
                        bounds_smem=bounds_smem,
                        hoisted_csf_codes_base=hoisted_csf_codes_base,
                    )
                    if cutlass.const_expr(self.csf_inline and k_half == 0):
                        cute.arch.cp_async_commit_group()
                elif cutlass.const_expr(k_half == 1):
                    if k128_iter == intermediate_tiles - Int32(1):
                        if tid < Int32(stage_m) and tid < total_rows:
                            phys = Int64(physical_row_base + tid)
                            cp_async_u32_shared_global(
                                epi_tok_base + (tid << Int32(2)),
                                get_ptr_as_int64(token_map, phys),
                            )
                            cp_async_u32_shared_global(
                                epi_wt_base + (tid << Int32(2)),
                                get_ptr_as_int64(token_weights, phys),
                            )
                        cute.arch.cp_async_commit_group()

                cute.arch.mbarrier_wait(mbar_base + stage, phase=stage_phase)

                if cutlass.const_expr(k_half == 0):
                    if cutlass.const_expr(self.csf_inline):
                        self.csf_reader.decode_compact_1bit_words(
                            down_sfb_rp.iterator,
                            sfb_base,
                            bounds_smem,
                            k128_iter,
                            sfb_bases_packed,
                            csf_r0,
                            sfb_reg,
                            row_stride=8,
                            n_fragments=4,
                            aligned_v4_codes=True,
                            branchless=self.csf_inline_branchless,
                            compact_patch=True,
                        )
                    else:
                        for nt in cutlass.range_constexpr(4):
                            n8 = warp_n * Int32(4) + Int32(nt)
                            sfb_reg[nt] = ld_shared_u32(
                                sfb_base + ((n8 * Int32(8) + q) << Int32(2))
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
                    b_off_lo = (
                        (Int32(kb * 4) + warp_n) * Int32(32) + b_src_lane_lo
                    ) << Int32(4)
                    w0_lo, w1_lo, w2_lo, w3_lo = ld_shared_v4_u32(b_base + b_off_lo)
                    w0_hi, w1_hi, w2_hi, w3_hi = ld_shared_v4_u32(
                        b_base + b_off_lo + Int32(32)
                    )
                    b00, b01 = e2m1x8_to_qmma_e2m1x8(byte_perm(w0_lo, w0_hi, b_prmt_sel))
                    b10, b11 = e2m1x8_to_qmma_e2m1x8(byte_perm(w1_lo, w1_hi, b_prmt_sel))
                    b20, b21 = e2m1x8_to_qmma_e2m1x8(byte_perm(w2_lo, w2_hi, b_prmt_sel))
                    b30, b31 = e2m1x8_to_qmma_e2m1x8(byte_perm(w3_lo, w3_hi, b_prmt_sel))

                    ldm_off = (
                        ldm_off_k0
                        if cutlass.const_expr(kb == 0)
                        else (ldm_off_k0 ^ Int32(32))
                    )
                    a_ldm_base = a_base + warp_row_base * Int32(64) + ldm_off

                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(a_ldm_base)
                    for blk in cutlass.range_constexpr(m_blocks):
                        f0, f1, f2, f3 = (
                            facc[blk][0],
                            facc[blk][1],
                            facc[blk][2],
                            facc[blk][3],
                        )
                        if cutlass.const_expr(m_blocks >= 4 and blk + 1 < m_blocks):
                            (
                                d00, d01, d02, d03,
                                d10, d11, d12, d13,
                                d20, d21, d22, d23,
                                d30, d31, d32, d33,
                                na0, na1, na2, na3,
                            ) = mxfp8_mma_m16n32k32_e2m1_with_ldsm(
                                f0[0], f0[1], f0[2], f0[3],
                                f1[0], f1[1], f1[2], f1[3],
                                f2[0], f2[1], f2[2], f2[3],
                                f3[0], f3[1], f3[2], f3[3],
                                a0, a1, a2, a3,
                                b00, b01, b10, b11, b20, b21, b30, b31,
                                asc[blk],
                                sfb_reg[0], sfb_reg[1], sfb_reg[2], sfb_reg[3],
                                a_ldm_base + Int32((blk + 1) * 1024),
                                bid_a=bid_val,
                                bid_b=bid_val,
                            )
                        else:
                            if cutlass.const_expr(blk + 1 < m_blocks):
                                na0, na1, na2, na3 = ldmatrix_m8n8x4_b16(
                                    a_ldm_base + Int32((blk + 1) * 1024)
                                )
                            (
                                d00, d01, d02, d03,
                                d10, d11, d12, d13,
                                d20, d21, d22, d23,
                                d30, d31, d32, d33,
                            ) = mxfp8_mma_m16n32k32_e2m1(
                                f0[0], f0[1], f0[2], f0[3],
                                f1[0], f1[1], f1[2], f1[3],
                                f2[0], f2[1], f2[2], f2[3],
                                f3[0], f3[1], f3[2], f3[3],
                                a0, a1, a2, a3,
                                b00, b01, b10, b11, b20, b21, b30, b31,
                                asc[blk],
                                sfb_reg[0], sfb_reg[1], sfb_reg[2], sfb_reg[3],
                                bid_a=bid_val,
                                bid_b=bid_val,
                                side_effects=True,
                            )
                        f0[0], f0[1], f0[2], f0[3] = d00, d01, d02, d03
                        f1[0], f1[1], f1[2], f1[3] = d10, d11, d12, d13
                        f2[0], f2[1], f2[2], f2[3] = d20, d21, d22, d23
                        f3[0], f3[1], f3[2], f3[3] = d30, d31, d32, d33
                        if cutlass.const_expr(blk + 1 < m_blocks):
                            a0, a1, a2, a3 = na0, na1, na2, na3

                if cutlass.const_expr(k_half == 1):
                    # Formal #200 single TMA WAR fence + single BAR.SYNC per K128.
                    cute.arch.cp_async_wait_group(0)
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

        epi_scales = cute.make_tensor(
            cute.make_ptr(
                cutlass.Float32,
                epi_wt_base,
                cute.AddressSpace.smem,
                assumed_align=4,
            ),
            cute.make_layout(self.tile_m),
        )
        local_col_base = warp_n * Int32(32) + (c << Int32(1))
        for blk in cutlass.range_constexpr(m_blocks):
            row_lo = warp_row_base + Int32(blk * 16) + q
            row_hi = row_lo + Int32(8)
            if row_lo < total_rows:
                scale_lo = down_scale * epi_scales[row_lo]
                row_smem_lo = (
                    smem_base
                    + row_lo * Int32(self.epi_row_bytes)
                    + (local_col_base << Int32(1))
                )
                for nt in cutlass.range_constexpr(4):
                    frag_lo = facc[blk][nt]
                    st_shared_u32(
                        row_smem_lo + Int32(nt * 16),
                        pack_f32x2_to_bfloat2(scale_lo * frag_lo[0], scale_lo * frag_lo[1]),
                    )
            if row_hi < total_rows:
                scale_hi = down_scale * epi_scales[row_hi]
                row_smem_hi = (
                    smem_base
                    + row_hi * Int32(self.epi_row_bytes)
                    + (local_col_base << Int32(1))
                )
                for nt in cutlass.range_constexpr(4):
                    frag_hi = facc[blk][nt]
                    st_shared_u32(
                        row_smem_hi + Int32(nt * 16),
                        pack_f32x2_to_bfloat2(scale_hi * frag_hi[2], scale_hi * frag_hi[3]),
                    )

        cute.arch.sync_threads()
        return stage, stage_phase

    @cute.jit
    def _store_epilogue_m256_n128(
        self,
        scatter_output: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        output_tile: Int32,
        total_rows: Int32,
    ):
        """16-row-per-iteration coalesced BF16x8 scatter-add epilogue (256 threads)."""
        epi_row_bytes = Int32(self.epi_row_bytes)
        epi_tok_base = smem_base + Int32(self.epi_meta_offset)
        scatter_n = Int32(scatter_output.shape[1])
        hw = tid >> Int32(4)  # 0..15 (16 rows/iter!)
        sub_lane = tid & Int32(15)  # 0..15 -> 16 * 8 = 128 BF16 cols
        col_base_ptr = get_ptr_as_int64(
            scatter_output,
            Int64(output_tile * Int32(128) + (sub_lane << Int32(3))),
        )
        row_stride_bytes = Int64(scatter_n) << Int64(1)
        static_vec16 = isinstance(scatter_output.shape[1], int) and (
            scatter_output.shape[1] % 8 == 0
        )
        if cutlass.const_expr(static_vec16):
            row = hw
            if row < total_rows:
                tok = ld_shared_u32(epi_tok_base + (row << Int32(2))).to(Int32)
                row_smem = smem_base + row * epi_row_bytes + (sub_lane << Int32(4))
                while row < total_rows:
                    next_row = row + Int32(16)
                    next_tok = Int32(0)
                    if next_row < total_rows:
                        next_tok = ld_shared_u32(
                            epi_tok_base + (next_row << Int32(2))
                        ).to(Int32)
                    v0, v1, v2, v3 = ld_shared_v4_u32(row_smem)
                    addr = col_base_ptr + Int64(tok) * row_stride_bytes
                    if cutlass.const_expr(self.deterministic_output):
                        st_global_v4_u32(addr, v0, v1, v2, v3)
                    else:
                        red_add_global_v4_bf16x2(addr, v0, v1, v2, v3)
                    row = next_row
                    tok = next_tok
                    row_smem = row_smem + Int32(16 * self.epi_row_bytes)
        else:
            scatter_base_ptr = get_ptr_as_int64(scatter_output, Int64(0))
            vec16_aligned = ((scatter_base_ptr & Int64(15)) == Int64(0)) and (
                (scatter_n & Int32(7)) == Int32(0)
            )
            row = hw
            if row < total_rows:
                tok = ld_shared_u32(epi_tok_base + (row << Int32(2))).to(Int32)
                row_smem = smem_base + row * epi_row_bytes + (sub_lane << Int32(4))
                while row < total_rows:
                    next_row = row + Int32(16)
                    next_tok = Int32(0)
                    if next_row < total_rows:
                        next_tok = ld_shared_u32(
                            epi_tok_base + (next_row << Int32(2))
                        ).to(Int32)
                    v0, v1, v2, v3 = ld_shared_v4_u32(row_smem)
                    addr = col_base_ptr + Int64(tok) * row_stride_bytes
                    if vec16_aligned:
                        if cutlass.const_expr(self.deterministic_output):
                            st_global_v4_u32(addr, v0, v1, v2, v3)
                        else:
                            red_add_global_v4_bf16x2(addr, v0, v1, v2, v3)
                    else:
                        if cutlass.const_expr(self.deterministic_output):
                            st_global_u32(addr, v0)
                            st_global_u32(addr + Int64(4), v1)
                            st_global_u32(addr + Int64(8), v2)
                            st_global_u32(addr + Int64(12), v3)
                        else:
                            red_add_global_bf16x2(addr, v0)
                            red_add_global_bf16x2(addr + Int64(4), v1)
                            red_add_global_bf16x2(addr + Int64(8), v2)
                            red_add_global_bf16x2(addr + Int64(12), v3)
                    row = next_row
                    tok = next_tok
                    row_smem = row_smem + Int32(16 * self.epi_row_bytes)

    @cute.kernel
    def kernel(
        self,
        intermediate_u32: cute.Tensor,
        down_rp: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        scatter_output: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        down_alpha: cute.Tensor,
        global_scale: cute.Tensor,
        intermediate_tiles: cutlass.Int32,
        packed_output_tiles: cutlass.Int32,
        task_head: cute.Tensor | None = None,
        p1_task_head: cute.Tensor | None = None,
        super_tile_base: cute.Tensor | None = None,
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

        rows_capacity = Int32(token_map.shape[0])
        output_tiles = packed_output_tiles * Int32(2)
        num_experts = Int32(expert_tile_base.shape[0] - 1)
        use_dyn = task_head is not None
        slot_smem = smem_base + Int32(self.slot_smem_offset)
        stb_smem = smem_base + Int32(self.stb_smem_offset)

        mbar_base = cute.make_ptr(
            cutlass.Int64,
            smem_base + Int32(self.mbar_offset),
            cute.AddressSpace.smem,
            assumed_align=8,
        )
        l2_policy_evict_first = create_l2_evict_first_policy()
        l2_policy_normal = create_l2_evict_normal_policy()
        if tid == Int32(0):
            for s in cutlass.range_constexpr(self.stages):
                cute.arch.mbarrier_init(mbar_base + Int32(s), Int32(1))
        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(p1_task_head is not None):
            if Int32(bidz) == Int32(0) and tid == Int32(0):
                p1_task_head[Int32(0)] = Int32(0)

        if cutlass.const_expr(super_tile_base is None):
            _compute_super_tile_base_smem(expert_tile_base, stb_smem, tid, num_experts)
            cute.arch.sync_threads()
            total_super_tiles = ld_shared_u32(
                stb_smem + (num_experts << Int32(2))
            ).to(Int32)
        else:
            total_super_tiles = super_tile_base[num_experts].to(Int32)

        task_tail = total_super_tiles * output_tiles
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
                cute.arch.sync_threads()
                task_slot = task_tail
        else:
            cute.arch.sync_threads()

        mbar_stage = Int32(0)
        mbar_phase = Int32(0)
        while task_slot < task_tail:
            next_slot_buf = Int32(1) - slot_buf
            if cutlass.const_expr(use_dyn):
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
            group_n = Int32(self.p2_group_n)
            full_strips = output_tiles // group_n
            strip_tasks = total_super_tiles * group_n
            full_strip_tasks = full_strips * strip_tasks
            output_tile = Int32(0)
            super_tile_idx = Int32(0)
            if task_slot < full_strip_tasks:
                strip_idx = task_slot // strip_tasks
                rem = task_slot % strip_tasks
                output_tile = strip_idx * group_n + (rem % group_n)
                super_tile_idx = rem // group_n
            else:
                rem_n = cutlass.max(output_tiles - full_strips * group_n, Int32(1))
                rem = task_slot - full_strip_tasks
                output_tile = full_strips * group_n + (rem % rem_n)
                super_tile_idx = rem // rem_n

            expert_idx, st_base = _lookup_super_tile_expert(
                stb_smem, super_tile_base, super_tile_idx, num_experts
            )
            local_st = super_tile_idx - st_base
            exp_t0 = expert_tile_base[expert_idx].to(Int32)
            exp_t1 = expert_tile_base[expert_idx + Int32(1)].to(Int32)
            m128_tile0 = exp_t0 + (local_st << Int32(1))
            has_tile1 = m128_tile0 + Int32(1) < exp_t1
            meta0 = m128_tile0 * intermediate_tiles
            rows0 = cutlass.max(
                cutlass.min(task_valid_rows[meta0].to(Int32), Int32(128)), Int32(0)
            )
            rows1 = Int32(0)
            if has_tile1:
                rows1 = cutlass.max(
                    cutlass.min(
                        task_valid_rows[meta0 + intermediate_tiles].to(Int32),
                        Int32(128),
                    ),
                    Int32(0),
                )
            total_rows = rows0 + rows1

            l2_policy = l2_policy_evict_first
            if cutlass.const_expr(self.l2_fix):
                has_next_st = total_rows == Int32(256) and (m128_tile0 + Int32(2) < exp_t1)
                l2_policy = (
                    l2_policy_normal if has_next_st else l2_policy_evict_first
                )

            if total_rows > Int32(0):
                down_scale = down_alpha[expert_idx].to(cutlass.Float32) * global_scale[
                    0 if cutlass.const_expr(global_scale.shape[0] == 1) else expert_idx
                ].to(cutlass.Float32)
                common_args = (
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    token_map,
                    token_weights,
                    down_scale,
                    smem_base,
                    tid,
                    warp_idx,
                    m128_tile0,
                    expert_idx,
                    output_tile,
                    total_rows,
                    rows_capacity,
                    intermediate_tiles,
                    packed_output_tiles,
                )
                if total_rows <= Int32(32):
                    mbar_stage, mbar_phase = self._run_task_m256(
                        *common_args, 16, mbar_base, l2_policy, mbar_stage, mbar_phase
                    )
                elif total_rows <= Int32(64):
                    mbar_stage, mbar_phase = self._run_task_m256(
                        *common_args, 32, mbar_base, l2_policy, mbar_stage, mbar_phase
                    )
                elif total_rows <= Int32(96):
                    mbar_stage, mbar_phase = self._run_task_m256(
                        *common_args, 48, mbar_base, l2_policy, mbar_stage, mbar_phase
                    )
                elif total_rows <= Int32(128):
                    mbar_stage, mbar_phase = self._run_task_m256(
                        *common_args, 64, mbar_base, l2_policy, mbar_stage, mbar_phase
                    )
                elif total_rows <= Int32(160):
                    mbar_stage, mbar_phase = self._run_task_m256(
                        *common_args, 80, mbar_base, l2_policy, mbar_stage, mbar_phase
                    )
                elif total_rows <= Int32(192):
                    mbar_stage, mbar_phase = self._run_task_m256(
                        *common_args, 96, mbar_base, l2_policy, mbar_stage, mbar_phase
                    )
                elif total_rows <= Int32(224):
                    mbar_stage, mbar_phase = self._run_task_m256(
                        *common_args, 112, mbar_base, l2_policy, mbar_stage, mbar_phase
                    )
                else:
                    mbar_stage, mbar_phase = self._run_task_m256(
                        *common_args, 128, mbar_base, l2_policy, mbar_stage, mbar_phase
                    )
                self._store_epilogue_m256_n128(
                    scatter_output,
                    smem_base,
                    tid,
                    output_tile,
                    total_rows,
                )
                cute.arch.fence_view_async_shared()
                cute.arch.sync_threads()
            elif cutlass.const_expr(use_dyn):
                cute.arch.sync_threads()

            if cutlass.const_expr(use_dyn):
                task_slot = ld_shared_u32(
                    slot_smem + (next_slot_buf << Int32(2))
                ).to(Int32)
                slot_buf = next_slot_buf
            else:
                task_slot += Int32(gdimz)


__all__ = [
    "W4A8SuperTileBaseKernel",
    "W4A8SuperTilePhase1M256Kernel",
    "W4A8SuperTilePhase2M256Kernel",
    "W4A8SuperTilePhase2N256Kernel",
    "build_super_tile_base",
    "w4a8_p1_m256_enabled",
    "w4a8_p2_m256_enabled",
    "w4a8_p2_n256_enabled",
    "w4a8_p2_n256_group_n",
]
