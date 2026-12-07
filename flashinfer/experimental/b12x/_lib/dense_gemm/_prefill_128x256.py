# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Prefill-isolated SM120 MXFP8 128x256x64 dense GEMM kernel (Wave 30.8 PF30.8-4A).

Design summary (strictly isolated from decode kernels):
- Tile shape: (128, 256, 64), mma_k=32, sf_vec_size=32, unswapped K-major TMA.
- Thread geometry: 8 MMA warps (atom_shape=(4, 2, 1)) + 1 DMA warp = 288 threads
  with setmaxregister 232 (MMA) / 40 (DMA), 1 CTA/SM.
- Pipeline & SMEM budget (verified <= 99,328 B on SM120):
    * mainloop barriers (3 stages x 2 x 8 B, aligned 1024 B):   1,024 B
    * sA (3 x 128 x 64 x 1 B, K_SW64):                         24,576 B
    * sB (3 x 256 x 64 x 1 B, K_SW64):                         49,152 B
    * sSFA (3 x 512 B aligned stage stride, 512 B align):       1,536 B
    * sSFB (3 x 1024 B aligned stage stride, 512 B align):      3,072 B
    * alignment pad to 1024 B before sC:                          512 B
    * sC (epi_tile=(64, 64), epi_stage=2, BF16/FP16, K_SW128): 16,384 B
    * Total SharedStorage:                                     96,256 B (94.0 KiB)
- Coalesced v4.u32 manual_bk64_sf producer:
    * 1-step 128-bit load/store for sSFA (512 B = 128 rows in 1 warp instruction).
    * 2-step 128-bit load/store for sSFB (2 x 512 B = 256 cols in 2 warp instructions).
    * Safe OOB guarding for odd 128-col counts (N % 256 != 0) and any padded swizzle.
- 2-slot b_grp ping-pong B/SFB consumer mainloop:
    * Keeps 1 k-block of A (8 regs) and 2 ping-pong b_grp slots of B (4 N-tiles
      = 8 regs) + SFA/SFB (6 B) live alongside 128 FP32 accumulators, staying
      strictly inside SM120's 168-reg ceiling for 288-thread CTAs with
      REG <= 168 and STACK = 0 B while overlapping ldmatrix with Tensor Core MMAs.
"""

from typing import Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm120_utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass import Int32, Uint32
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.nvgpu.warp.mma import Field as WarpField

from b12x._lib import pipeline
from b12x._lib.dense_gemm.config import _largest_pow2_divisor
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_v4_u32,
    shared_ptr_to_u32,
    st_shared_v4_u32,
)
from b12x._lib.utils.scale_layout import (
    sm120_make_smem_layout_sfa,
    sm120_make_smem_layout_sfb,
)


class Prefill128x256Mxfp8Kernel:
    """Isolated SM120 MXFP8 128x256x64 prefill GEMM kernel."""

    TILE_M = 128
    TILE_N = 256
    TILE_K = 64
    MMA_K = 32
    AB_STAGE = 3
    EPI_TILE = (64, 64)
    EPI_STAGE = 2
    SFA_STAGE_STRIDE = 512
    SFB_STAGE_STRIDE = 1024

    def __init__(
        self,
        sf_vec_size: int = 32,
        large_m_unroll: bool = False,
        preserve_raster: bool = False,
        alpha_is_one: bool = False,
        swizzle_cap: int = 16,
        exact_swizzle: bool = True,
        oob_tile_skip: bool = True,
    ):
        if sf_vec_size != 32:
            raise ValueError(
                f"Prefill128x256Mxfp8Kernel requires sf_vec_size=32, got {sf_vec_size}"
            )
        self.acc_dtype = cutlass.Float32
        self.sf_vec_size = 32
        self.mma_k = self.MMA_K
        self.tile_shape_mnk = (self.TILE_M, self.TILE_N, self.TILE_K)
        self.cluster_shape_mnk = (1, 1, 1)
        self.epi_tile = self.EPI_TILE
        self.ab_stage = self.AB_STAGE
        self.epi_stage = self.EPI_STAGE
        self.large_m_unroll = bool(large_m_unroll)
        self.preserve_raster = bool(preserve_raster)
        self.alpha_is_one = bool(alpha_is_one)
        self.swizzle_cap = int(swizzle_cap)
        self.exact_swizzle = bool(exact_swizzle)
        self.oob_tile_skip = bool(oob_tile_skip)

        self.atom_shape = (4, 2, 1)
        self.num_mma_warps = 8
        self.tma_load_warp_id = 8
        self.num_threads_per_warp = 32
        self.threads_per_cta = (self.num_mma_warps + 1) * self.num_threads_per_warp
        self.num_m_tiles = self.TILE_M // (16 * self.atom_shape[0])  # 2
        self.num_n_tiles = self.TILE_N // (8 * self.atom_shape[1])  # 16
        self.num_k_blocks = self.TILE_K // self.MMA_K  # 2

        self.buffer_align_bytes = 1024
        self.sf_align_bytes = 512
        self.load_register_requirement = 40
        self.mma_register_requirement = 232
        self.epilog_sync_barrier = pipeline.NamedBarrier(
            barrier_id=2,
            num_threads=self.num_mma_warps * self.num_threads_per_warp,
        )

    def _setup_attributes(self):
        mma_op = cute.nvgpu.warp.MmaMXF8Op(
            self.a_dtype,
            self.acc_dtype,
            self.sf_dtype,
        )
        atom_layout = cute.make_layout(self.atom_shape)
        permutation_mnk = sm120_utils.get_permutation_mnk(
            self.tile_shape_mnk,
            self.sf_vec_size,
            True,
        )
        self.tiled_mma = cute.make_tiled_mma(
            mma_op,
            atom_layout,
            permutation_mnk=permutation_mnk,
        )
        self.mma_atom = cute.make_mma_atom(mma_op)
        self.cta_layout_mnk = cute.make_layout(self.cluster_shape_mnk)

        # sA: (128, 64, 3) K-major K_SW64 -> 24,576 B
        a_smem_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(
                self.a_layout,
                self.a_dtype,
                self.TILE_K,
            ),
            self.a_dtype,
        )
        self.a_smem_layout_staged = cute.tile_to_shape(
            a_smem_atom,
            (self.TILE_M, self.TILE_K, self.ab_stage),
            order=(0, 1, 2),
        )

        # sB: (256, 64, 3) K-major K_SW64 -> 49,152 B
        b_smem_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(
                self.b_layout,
                self.b_dtype,
                self.TILE_K,
            ),
            self.b_dtype,
        )
        self.b_smem_layout_staged = cute.tile_to_shape(
            b_smem_atom,
            (self.TILE_N, self.TILE_K, self.ab_stage),
            order=(0, 1, 2),
        )

        # sSFA / sSFB with 16-byte-aligned (512 B / 1024 B) stage strides so
        # coalesced v4.u32 stores never cross stage boundaries or misalign.
        sfa_per_stage = cute.slice_(
            sm120_make_smem_layout_sfa(
                self.tiled_mma,
                self.tile_shape_mnk,
                self.sf_vec_size,
                1,
            ),
            (None, None, 0),
        )
        sfb_per_stage = cute.slice_(
            sm120_make_smem_layout_sfb(
                self.tiled_mma,
                self.tile_shape_mnk,
                self.sf_vec_size,
                1,
            ),
            (None, None, 0),
        )
        self.sfa_smem_layout_staged = cute.append(
            sfa_per_stage,
            cute.make_layout(self.ab_stage, stride=self.SFA_STAGE_STRIDE),
        )
        self.sfb_smem_layout_staged = cute.append(
            sfb_per_stage,
            cute.make_layout(self.ab_stage, stride=self.SFB_STAGE_STRIDE),
        )

        # sC: epi_tile=(64, 64), epi_stage=2 -> 16,384 B (K_SW128 for BF16/FP16)
        c_major_mode_size = (
            self.epi_tile[1] if self.c_layout.is_n_major_c() else self.epi_tile[0]
        )
        c_smem_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(
                self.c_layout,
                self.c_dtype,
                c_major_mode_size,
            ),
            self.c_dtype,
        )
        self.epi_smem_layout_staged = cute.tile_to_shape(
            c_smem_atom,
            (self.epi_tile[0], self.epi_tile[1], self.epi_stage),
            order=(1, 0, 2) if self.c_layout.is_m_major_c() else (0, 1, 2),
        )

    @staticmethod
    def _compute_grid(
        c,
        tile_shape_mnk: Tuple[int, int, int],
        max_active_clusters,
        large_m_unroll: bool,
        preserve_raster: bool,
        swizzle_cap: int = 16,
        exact_swizzle: bool = True,
    ) -> tuple:
        c_shape = cute.slice_(tile_shape_mnk, (None, None, 0))
        gc = cute.zipped_divide(c, tiler=c_shape)
        num_ctas_mnl = gc[(0, (None, None, None))].shape
        cluster_shape_mnl = (1, 1, 1)
        swizzle_size = 1
        if not large_m_unroll or preserve_raster:
            if exact_swizzle:
                swizzle_size = _largest_pow2_divisor(num_ctas_mnl[1], swizzle_cap)
            else:
                swizzle_size = 8 if num_ctas_mnl[1] % 16 == 8 else 16
        tile_sched_params = utils.PersistentTileSchedulerParams(
            num_ctas_mnl,
            cluster_shape_mnl,
            swizzle_size=swizzle_size,
        )
        grid = utils.StaticPersistentTileScheduler.get_grid_shape(
            tile_sched_params, max_active_clusters
        )
        return tile_sched_params, grid

    @staticmethod
    def _make_tma_atom_g2s(tensor, smem_layout_staged, smem_tile):
        smem_layout = cute.slice_(smem_layout_staged, (None, None, 0))
        return cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            tensor,
            smem_layout,
            smem_tile,
            num_multicast=1,
        )

    @staticmethod
    def _make_tma_atom_s2g(tensor_c, epi_smem_layout_staged, epi_tile):
        epi_smem_layout = cute.slice_(epi_smem_layout_staged, (None, None, 0))
        return cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            tensor_c,
            epi_smem_layout,
            epi_tile,
        )

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        sfa: cute.Tensor,
        sfb: cute.Tensor,
        c: cute.Tensor,
        alpha: cute.Tensor,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        self.a_dtype = a.element_type
        self.b_dtype = b.element_type
        self.c_dtype = c.element_type
        self.sf_dtype = sfa.element_type

        self.a_layout = utils.LayoutEnum.from_tensor(a)
        self.b_layout = utils.LayoutEnum.from_tensor(b)
        self.c_layout = utils.LayoutEnum.from_tensor(c)

        self._setup_attributes()

        tma_atom_a, tma_tensor_a = self._make_tma_atom_g2s(
            a, self.a_smem_layout_staged, (self.TILE_M, self.TILE_K)
        )
        tma_atom_b, tma_tensor_b = self._make_tma_atom_g2s(
            b, self.b_smem_layout_staged, (self.TILE_N, self.TILE_K)
        )
        tma_atom_c, tma_tensor_c = self._make_tma_atom_s2g(
            c, self.epi_smem_layout_staged, self.epi_tile
        )

        @cute.struct
        class SharedStorage:
            mainloop_pipeline_array_ptr: cute.struct.MemRange[
                cutlass.Int64, self.ab_stage * 2
            ]
            sA: cute.struct.Align[
                cute.struct.MemRange[
                    self.a_dtype, cute.cosize(self.a_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    self.b_dtype, cute.cosize(self.b_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[
                    self.sf_dtype, self.ab_stage * self.SFA_STAGE_STRIDE
                ],
                self.sf_align_bytes,
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[
                    self.sf_dtype, self.ab_stage * self.SFB_STAGE_STRIDE
                ],
                self.sf_align_bytes,
            ]
            sC: cute.struct.Align[
                cute.struct.MemRange[
                    self.c_dtype, cute.cosize(self.epi_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage

        tile_sched_params, grid = self._compute_grid(
            c,
            self.tile_shape_mnk,
            max_active_clusters,
            self.large_m_unroll,
            self.preserve_raster,
            self.swizzle_cap,
            self.exact_swizzle,
        )

        self.kernel(
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            b,
            sfa,
            sfb,
            tma_atom_c,
            tma_tensor_c,
            c,
            self.tiled_mma,
            self.mma_atom,
            self.cta_layout_mnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.epi_smem_layout_staged,
            tile_sched_params,
            alpha,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        directB_nkl: cute.Tensor,
        directSFA_mkl: cute.Tensor,
        directSFB_nkl: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        mC_mnl: cute.Tensor,
        directC_mnl: cute.Tensor,
        tiled_mma: cute.TiledMma,
        mma_atom: cute.MmaAtom,
        cta_layout_mnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        epi_smem_layout_staged: cute.ComposedLayout,
        tile_sched_params: utils.PersistentTileSchedulerParams,
        alpha: cute.Tensor,
    ):
        alpha_value = alpha[0].to(cutlass.Float32)

        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_c)

        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, 0))
        b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, 0))
        tma_copy_bytes = cute.size_in_bytes(
            self.a_dtype, a_smem_layout
        ) + cute.size_in_bytes(self.b_dtype, b_smem_layout)

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        mainloop_pipeline_array_ptr = storage.mainloop_pipeline_array_ptr.data_ptr()
        mainloop_pipeline_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread
        )
        mainloop_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            self.num_mma_warps,
        )
        cta_layout_vmnk = cute.make_layout((1, *cta_layout_mnk.shape))
        mainloop_pipeline = pipeline.PipelineTmaAsync.create(
            num_stages=self.ab_stage,
            producer_group=mainloop_pipeline_producer_group,
            consumer_group=mainloop_pipeline_consumer_group,
            tx_count=tma_copy_bytes,
            barrier_storage=mainloop_pipeline_array_ptr,
            cta_layout_vmnk=cta_layout_vmnk,
        )

        sA = storage.sA.get_tensor(
            a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
        )
        sB = storage.sB.get_tensor(
            b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
        )
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)
        sC = storage.sC.get_tensor(
            epi_smem_layout_staged.outer, swizzle=epi_smem_layout_staged.inner
        )
        # Capture raw u32 smem pointers before dynamic warp branches
        # (avoids @cute.struct capture across dynamic ifs).
        ssfa_base_addr = shared_ptr_to_u32(storage.sSFA.data_ptr())
        ssfb_base_addr = shared_ptr_to_u32(storage.sSFB.data_ptr())

        gA_mkl = cute.local_tile(mA_mkl, (self.TILE_M, self.TILE_K), (None, None, None))
        gB_nkl = cute.local_tile(mB_nkl, (self.TILE_N, self.TILE_K), (None, None, None))
        gC_mnl = cute.local_tile(mC_mnl, (self.TILE_M, self.TILE_N), (None, None, None))

        thr_mma = tiled_mma.get_slice(tidx)

        a_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (0, None, 0)).shape)
        b_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (None, 0, 0)).shape)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            Int32(0),
            a_cta_layout,
            cute.group_modes(sA, 0, 2),
            cute.group_modes(gA_mkl, 0, 2),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            Int32(0),
            b_cta_layout,
            cute.group_modes(sB, 0, 2),
            cute.group_modes(gB_nkl, 0, 2),
        )

        # Fragments: single-k-block A (8 regs) + 2-slot ping-pong B (2 b_grps =
        # 4 N-tiles = 8 regs) + single-k-block SFA (2 B) + 2-slot ping-pong SFB
        # (4 B). Keeping fragment footprint at ~20 regs alongside 128 FP32
        # accumulators keeps the 288-thread CTA strictly within SM120's 168-reg
        # ceiling with zero local stack spills while overlapping ldmatrix with
        # 4 Tensor Core MMAs per b_grp step.
        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)
        tCrA_full_template = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
        tCrA_1k = cute.make_rmem_tensor(
            cute.make_layout(
                (tCrA_full_template.shape[0], tCrA_full_template.shape[1], 1),
                stride=(
                    tCrA_full_template.stride[0],
                    tCrA_full_template.stride[1],
                    0,
                ),
            ),
            self.a_dtype,
        )
        tCrB_full_template = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])
        # Slice mode 1 to 2 b_grp slots (4 N-tiles = 8 regs) for ping-ponging.
        tCrB_pp = cute.make_rmem_tensor(
            cute.make_layout(
                (tCrB_full_template.shape[0], (2, 2), 1),
                stride=(
                    tCrB_full_template.stride[0],
                    (
                        cute.size(tCrB_full_template.shape[0]),
                        cute.size(tCrB_full_template.shape[0]) * 2,
                    ),
                    0,
                ),
            ),
            self.b_dtype,
        )

        tCrSFA_full = sm120_utils.partition_fragment_SFA(
            sSFA[None, None, 0], thr_mma, tidx
        )
        tCrSFA_1k = cute.make_rmem_tensor(
            cute.make_layout(
                (tCrSFA_full.shape[0], tCrSFA_full.shape[1], 1),
                stride=(tCrSFA_full.stride[0], tCrSFA_full.stride[1], 0),
            ),
            self.sf_dtype,
        )
        tCrSFB_full = sm120_utils.partition_fragment_SFB(
            sSFB[None, None, 0], thr_mma, tidx
        )
        # 2 b_grp slots x 2 N-tiles per slot, matching tCsSFB_cv mode (bg_in_half, half).
        tCrSFB_pp = cute.make_rmem_tensor(
            cute.make_layout(
                (tCrSFB_full.shape[0], (2, 2), 1),
                stride=(tCrSFB_full.stride[0], (1, 2), 0),
            ),
            self.sf_dtype,
        )

        tCgC = thr_mma.partition_C(gC_mnl)
        accumulators = cute.make_rmem_tensor(tCgC.shape[:3], self.acc_dtype)

        cute.arch.sync_threads()

        k_tile_cnt = cute.size(gA_mkl, mode=[3])
        block_idx = cute.arch.block_idx()

        num_ctas_n = (directC_mnl.shape[1] + self.TILE_N - 1) // self.TILE_N
        has_phantom_n_tiles = (
            tile_sched_params.swizzle_size > 1
            and num_ctas_n % tile_sched_params.swizzle_size != 0
        )

        tile_sched = utils.StaticPersistentTileScheduler.create(
            tile_sched_params, block_idx, cute.arch.grid_dim()
        )
        work_tile = tile_sched.initial_work_tile_info()
        if cutlass.const_expr(self.oob_tile_skip and has_phantom_n_tiles):
            while work_tile.is_valid_tile and work_tile.tile_idx[1] >= Int32(
                num_ctas_n
            ):
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

        mainloop_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.ab_stage
        )
        mainloop_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.ab_stage
        )

        if warp_idx < self.num_mma_warps:
            cute.arch.setmaxregister_increase(self.mma_register_requirement)

            atom_copy_ldmatrix_A = cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(self.a_layout.is_m_major_a(), 4),
                self.a_dtype,
            )
            atom_copy_ldmatrix_B = cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(self.b_layout.is_n_major_b(), 4),
                self.b_dtype,
            )
            smem_tiled_copy_A = cute.make_tiled_copy_A(atom_copy_ldmatrix_A, tiled_mma)
            smem_tiled_copy_B = cute.make_tiled_copy_B(atom_copy_ldmatrix_B, tiled_mma)

            atom_copy_SF = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                self.sf_dtype,
            )
            smem_tiled_copy_SFA = cute.make_tiled_copy(
                atom_copy_SF,
                sm120_utils.get_layoutSFA_TV(tiled_mma),
                (
                    cute.size(tiled_mma.permutation_mnk[0]),
                    cute.size(tiled_mma.permutation_mnk[2]),
                ),
            )
            smem_tiled_copy_SFB = cute.make_tiled_copy(
                atom_copy_SF,
                sm120_utils.get_layoutSFB_TV(tiled_mma),
                (
                    cute.size(tiled_mma.permutation_mnk[1]),
                    cute.size(tiled_mma.permutation_mnk[2]),
                ),
            )

            thr_copy_A = smem_tiled_copy_A.get_slice(tidx)
            thr_copy_B = smem_tiled_copy_B.get_slice(tidx)
            thr_copy_SFA = smem_tiled_copy_SFA.get_slice(tidx)
            thr_copy_SFB = smem_tiled_copy_SFB.get_slice(tidx)

            tCsA_cv = thr_copy_A.partition_S(sA)
            tCrA_1k_cv = thr_copy_A.retile(tCrA_1k)
            tCsB_cv = thr_copy_B.partition_S(sB)
            tCrB_pp_cv = thr_copy_B.retile(tCrB_pp)
            tCsSFA_cv = thr_copy_SFA.partition_S(sSFA)
            tCrSFA_1k_cv = thr_copy_SFA.retile(tCrSFA_1k)
            tCsSFB_cv = thr_copy_SFB.partition_S(sSFB)
            tCrSFB_pp_cv = thr_copy_SFB.retile(tCrSFB_pp)

            # Epilogue copy setup (hoisted outside persistent tile loop)
            copy_atom_r2s = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                self.c_dtype,
            )
            copy_atom_C = cute.make_copy_atom(
                cute.nvgpu.warp.StMatrix8x8x16bOp(
                    self.c_layout.is_m_major_c(),
                    2,
                ),
                self.c_dtype,
            )
            tiled_copy_C_Atom = cute.make_tiled_copy_C_atom(copy_atom_C, tiled_mma)
            tiled_copy_r2s = cute.make_tiled_copy_S(copy_atom_r2s, tiled_copy_C_Atom)
            thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
            tRS_sD = thr_copy_r2s.partition_D(sC)
            tRS_rAcc = tiled_copy_r2s.retile(accumulators)
            rD_shape = cute.shape(thr_copy_r2s.partition_S(sC))
            tRS_rD_layout = cute.make_layout(rD_shape[:3])
            tRS_rD = cute.make_rmem_tensor(tRS_rD_layout.shape, self.acc_dtype)
            sepi_for_tma = cute.group_modes(sC, 0, 2)

            tma_store_producer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                self.num_mma_warps * self.num_threads_per_warp,
            )
            tma_store_pipeline = pipeline.PipelineTmaStore.create(
                num_stages=self.epi_stage,
                producer_group=tma_store_producer_group,
            )

            while work_tile.is_valid_tile:
                tile_coord_mnl = work_tile.tile_idx
                gC_mnl_slice = gC_mnl[(None, None, *tile_coord_mnl)]
                accumulators.fill(0.0)

                mainloop_consumer_state.reset_count()
                peek_full = cutlass.Boolean(1)
                if mainloop_consumer_state.count < k_tile_cnt:
                    peek_full = mainloop_pipeline.consumer_try_wait(
                        mainloop_consumer_state
                    )
                mainloop_pipeline.consumer_wait(mainloop_consumer_state, peek_full)

                stage_c = mainloop_consumer_state.index
                tCsA_p = tCsA_cv[None, None, None, stage_c]
                tCsB_p = tCsB_cv[None, None, None, stage_c]
                tCsSFA_p = tCsSFA_cv[None, None, None, stage_c]
                tCsSFB_p = tCsSFB_cv[None, None, None, stage_c]

                # Prologue: load A[k=0], SFA[k=0], B[k=0, bg=0] -> slot 0, SFB[k=0, bg=0] -> slot 0
                cute.copy(
                    smem_tiled_copy_A,
                    tCsA_p[None, None, 0],
                    tCrA_1k_cv[None, None, 0],
                )
                cute.copy(
                    smem_tiled_copy_SFA,
                    cute.filter_zeros(tCsSFA_p[None, None, 0]),
                    cute.filter_zeros(tCrSFA_1k_cv[None, None, 0]),
                )
                cute.copy(
                    smem_tiled_copy_B,
                    tCsB_p[None, 0, 0],
                    tCrB_pp_cv[None, 0, 0],
                )
                cute.copy(
                    smem_tiled_copy_SFB,
                    cute.filter_zeros(tCsSFB_p[None, (0, 0), 0]),
                    cute.filter_zeros(tCrSFB_pp_cv[None, 0, 0]),
                )

                for _k_tile in range(
                    0,
                    k_tile_cnt - 1,
                    1,
                    unroll=2,
                ):
                    # --- k_block = 0 (bg = 0..7) ---
                    for _bg in cutlass.range_constexpr(7):
                        _cur_slot = _bg % 2
                        _nxt_bg = _bg + 1
                        _nxt_slot = _nxt_bg % 2
                        cute.copy(
                            smem_tiled_copy_B,
                            tCsB_p[None, _nxt_bg, 0],
                            tCrB_pp_cv[None, _nxt_slot, 0],
                        )
                        cute.copy(
                            smem_tiled_copy_SFB,
                            cute.filter_zeros(
                                tCsSFB_p[None, (_nxt_bg % 4, _nxt_bg // 4), 0]
                            ),
                            cute.filter_zeros(tCrSFB_pp_cv[None, _nxt_slot, 0]),
                        )
                        for _mt in cutlass.range_constexpr(self.num_m_tiles):
                            mma_atom.set(
                                WarpField.SFA, tCrSFA_1k[None, _mt, 0].iterator
                            )
                            for _ig in cutlass.range_constexpr(2):
                                _nt = _bg * 2 + _ig
                                mma_atom.set(
                                    WarpField.SFB,
                                    tCrSFB_pp[None, (_ig, _cur_slot), 0].iterator,
                                )
                                cute.gemm(
                                    mma_atom,
                                    accumulators[None, _mt, _nt],
                                    tCrA_1k[None, _mt, 0],
                                    tCrB_pp[None, (_ig, _cur_slot), 0],
                                    accumulators[None, _mt, _nt],
                                )

                    # bg = 7: prefetch B[k=1, bg=0] -> slot 0 while running bg=7 (slot 1)
                    cute.copy(
                        smem_tiled_copy_B,
                        tCsB_p[None, 0, 1],
                        tCrB_pp_cv[None, 0, 0],
                    )
                    cute.copy(
                        smem_tiled_copy_SFB,
                        cute.filter_zeros(tCsSFB_p[None, (0, 0), 1]),
                        cute.filter_zeros(tCrSFB_pp_cv[None, 0, 0]),
                    )
                    for _mt in cutlass.range_constexpr(self.num_m_tiles):
                        mma_atom.set(WarpField.SFA, tCrSFA_1k[None, _mt, 0].iterator)
                        for _ig in cutlass.range_constexpr(2):
                            _nt = 14 + _ig
                            mma_atom.set(
                                WarpField.SFB, tCrSFB_pp[None, (_ig, 1), 0].iterator
                            )
                            cute.gemm(
                                mma_atom,
                                accumulators[None, _mt, _nt],
                                tCrA_1k[None, _mt, 0],
                                tCrB_pp[None, (_ig, 1), 0],
                                accumulators[None, _mt, _nt],
                            )

                    # Load A[k=1], SFA[k=1] after k=0 MMAs finish reading tCrA_1k
                    cute.copy(
                        smem_tiled_copy_A,
                        tCsA_p[None, None, 1],
                        tCrA_1k_cv[None, None, 0],
                    )
                    cute.copy(
                        smem_tiled_copy_SFA,
                        cute.filter_zeros(tCsSFA_p[None, None, 1]),
                        cute.filter_zeros(tCrSFA_1k_cv[None, None, 0]),
                    )

                    # --- k_block = 1 (bg = 0..5) ---
                    for _bg in cutlass.range_constexpr(6):
                        _cur_slot = _bg % 2
                        _nxt_bg = _bg + 1
                        _nxt_slot = _nxt_bg % 2
                        cute.copy(
                            smem_tiled_copy_B,
                            tCsB_p[None, _nxt_bg, 1],
                            tCrB_pp_cv[None, _nxt_slot, 0],
                        )
                        cute.copy(
                            smem_tiled_copy_SFB,
                            cute.filter_zeros(
                                tCsSFB_p[None, (_nxt_bg % 4, _nxt_bg // 4), 1]
                            ),
                            cute.filter_zeros(tCrSFB_pp_cv[None, _nxt_slot, 0]),
                        )
                        for _mt in cutlass.range_constexpr(self.num_m_tiles):
                            mma_atom.set(
                                WarpField.SFA, tCrSFA_1k[None, _mt, 0].iterator
                            )
                            for _ig in cutlass.range_constexpr(2):
                                _nt = _bg * 2 + _ig
                                mma_atom.set(
                                    WarpField.SFB,
                                    tCrSFB_pp[None, (_ig, _cur_slot), 0].iterator,
                                )
                                cute.gemm(
                                    mma_atom,
                                    accumulators[None, _mt, _nt],
                                    tCrA_1k[None, _mt, 0],
                                    tCrB_pp[None, (_ig, _cur_slot), 0],
                                    accumulators[None, _mt, _nt],
                                )

                    # bg = 6: load final B[k=1, bg=7] -> slot 1, then release stage early!
                    cute.copy(
                        smem_tiled_copy_B,
                        tCsB_p[None, 7, 1],
                        tCrB_pp_cv[None, 1, 0],
                    )
                    cute.copy(
                        smem_tiled_copy_SFB,
                        cute.filter_zeros(tCsSFB_p[None, (3, 1), 1]),
                        cute.filter_zeros(tCrSFB_pp_cv[None, 1, 0]),
                    )
                    mainloop_pipeline.consumer_release(mainloop_consumer_state)
                    mainloop_consumer_state.advance()
                    peek_full = mainloop_pipeline.consumer_try_wait(
                        mainloop_consumer_state
                    )
                    stage_c = mainloop_consumer_state.index
                    tCsA_p = tCsA_cv[None, None, None, stage_c]
                    tCsB_p = tCsB_cv[None, None, None, stage_c]
                    tCsSFA_p = tCsSFA_cv[None, None, None, stage_c]
                    tCsSFB_p = tCsSFB_cv[None, None, None, stage_c]

                    # MMA(k=1, bg=6) overlaps TMA wait for next stage
                    for _mt in cutlass.range_constexpr(self.num_m_tiles):
                        mma_atom.set(WarpField.SFA, tCrSFA_1k[None, _mt, 0].iterator)
                        for _ig in cutlass.range_constexpr(2):
                            _nt = 12 + _ig
                            mma_atom.set(
                                WarpField.SFB, tCrSFB_pp[None, (_ig, 0), 0].iterator
                            )
                            cute.gemm(
                                mma_atom,
                                accumulators[None, _mt, _nt],
                                tCrA_1k[None, _mt, 0],
                                tCrB_pp[None, (_ig, 0), 0],
                                accumulators[None, _mt, _nt],
                            )

                    # Wait for next stage & prefetch next B[k=0, bg=0] -> slot 0
                    mainloop_pipeline.consumer_wait(mainloop_consumer_state, peek_full)
                    cute.copy(
                        smem_tiled_copy_B,
                        tCsB_p[None, 0, 0],
                        tCrB_pp_cv[None, 0, 0],
                    )
                    cute.copy(
                        smem_tiled_copy_SFB,
                        cute.filter_zeros(tCsSFB_p[None, (0, 0), 0]),
                        cute.filter_zeros(tCrSFB_pp_cv[None, 0, 0]),
                    )

                    # MMA(k=1, bg=7) overlaps next B[k=0, bg=0] ldmatrix
                    for _mt in cutlass.range_constexpr(self.num_m_tiles):
                        mma_atom.set(WarpField.SFA, tCrSFA_1k[None, _mt, 0].iterator)
                        for _ig in cutlass.range_constexpr(2):
                            _nt = 14 + _ig
                            mma_atom.set(
                                WarpField.SFB, tCrSFB_pp[None, (_ig, 1), 0].iterator
                            )
                            cute.gemm(
                                mma_atom,
                                accumulators[None, _mt, _nt],
                                tCrA_1k[None, _mt, 0],
                                tCrB_pp[None, (_ig, 1), 0],
                                accumulators[None, _mt, _nt],
                            )

                    # Load next stage A[k=0], SFA[k=0]
                    cute.copy(
                        smem_tiled_copy_A,
                        tCsA_p[None, None, 0],
                        tCrA_1k_cv[None, None, 0],
                    )
                    cute.copy(
                        smem_tiled_copy_SFA,
                        cute.filter_zeros(tCsSFA_p[None, None, 0]),
                        cute.filter_zeros(tCrSFA_1k_cv[None, None, 0]),
                    )

                # --- Hoisted last k_tile ---
                for _bg in cutlass.range_constexpr(7):
                    _cur_slot = _bg % 2
                    _nxt_bg = _bg + 1
                    _nxt_slot = _nxt_bg % 2
                    cute.copy(
                        smem_tiled_copy_B,
                        tCsB_p[None, _nxt_bg, 0],
                        tCrB_pp_cv[None, _nxt_slot, 0],
                    )
                    cute.copy(
                        smem_tiled_copy_SFB,
                        cute.filter_zeros(
                            tCsSFB_p[None, (_nxt_bg % 4, _nxt_bg // 4), 0]
                        ),
                        cute.filter_zeros(tCrSFB_pp_cv[None, _nxt_slot, 0]),
                    )
                    for _mt in cutlass.range_constexpr(self.num_m_tiles):
                        mma_atom.set(WarpField.SFA, tCrSFA_1k[None, _mt, 0].iterator)
                        for _ig in cutlass.range_constexpr(2):
                            _nt = _bg * 2 + _ig
                            mma_atom.set(
                                WarpField.SFB,
                                tCrSFB_pp[None, (_ig, _cur_slot), 0].iterator,
                            )
                            cute.gemm(
                                mma_atom,
                                accumulators[None, _mt, _nt],
                                tCrA_1k[None, _mt, 0],
                                tCrB_pp[None, (_ig, _cur_slot), 0],
                                accumulators[None, _mt, _nt],
                            )
                cute.copy(
                    smem_tiled_copy_B,
                    tCsB_p[None, 0, 1],
                    tCrB_pp_cv[None, 0, 0],
                )
                cute.copy(
                    smem_tiled_copy_SFB,
                    cute.filter_zeros(tCsSFB_p[None, (0, 0), 1]),
                    cute.filter_zeros(tCrSFB_pp_cv[None, 0, 0]),
                )
                for _mt in cutlass.range_constexpr(self.num_m_tiles):
                    mma_atom.set(WarpField.SFA, tCrSFA_1k[None, _mt, 0].iterator)
                    for _ig in cutlass.range_constexpr(2):
                        _nt = 14 + _ig
                        mma_atom.set(
                            WarpField.SFB, tCrSFB_pp[None, (_ig, 1), 0].iterator
                        )
                        cute.gemm(
                            mma_atom,
                            accumulators[None, _mt, _nt],
                            tCrA_1k[None, _mt, 0],
                            tCrB_pp[None, (_ig, 1), 0],
                            accumulators[None, _mt, _nt],
                        )
                cute.copy(
                    smem_tiled_copy_A,
                    tCsA_p[None, None, 1],
                    tCrA_1k_cv[None, None, 0],
                )
                cute.copy(
                    smem_tiled_copy_SFA,
                    cute.filter_zeros(tCsSFA_p[None, None, 1]),
                    cute.filter_zeros(tCrSFA_1k_cv[None, None, 0]),
                )
                for _bg in cutlass.range_constexpr(7):
                    _cur_slot = _bg % 2
                    _nxt_bg = _bg + 1
                    _nxt_slot = _nxt_bg % 2
                    cute.copy(
                        smem_tiled_copy_B,
                        tCsB_p[None, _nxt_bg, 1],
                        tCrB_pp_cv[None, _nxt_slot, 0],
                    )
                    cute.copy(
                        smem_tiled_copy_SFB,
                        cute.filter_zeros(
                            tCsSFB_p[None, (_nxt_bg % 4, _nxt_bg // 4), 1]
                        ),
                        cute.filter_zeros(tCrSFB_pp_cv[None, _nxt_slot, 0]),
                    )
                    if cutlass.const_expr(_bg == 6):
                        mainloop_pipeline.consumer_release(mainloop_consumer_state)
                        mainloop_consumer_state.advance()
                    for _mt in cutlass.range_constexpr(self.num_m_tiles):
                        mma_atom.set(WarpField.SFA, tCrSFA_1k[None, _mt, 0].iterator)
                        for _ig in cutlass.range_constexpr(2):
                            _nt = _bg * 2 + _ig
                            mma_atom.set(
                                WarpField.SFB,
                                tCrSFB_pp[None, (_ig, _cur_slot), 0].iterator,
                            )
                            cute.gemm(
                                mma_atom,
                                accumulators[None, _mt, _nt],
                                tCrA_1k[None, _mt, 0],
                                tCrB_pp[None, (_ig, _cur_slot), 0],
                                accumulators[None, _mt, _nt],
                            )
                for _mt in cutlass.range_constexpr(self.num_m_tiles):
                    mma_atom.set(WarpField.SFA, tCrSFA_1k[None, _mt, 0].iterator)
                    for _ig in cutlass.range_constexpr(2):
                        _nt = 14 + _ig
                        mma_atom.set(
                            WarpField.SFB, tCrSFB_pp[None, (_ig, 1), 0].iterator
                        )
                        cute.gemm(
                            mma_atom,
                            accumulators[None, _mt, _nt],
                            tCrA_1k[None, _mt, 0],
                            tCrB_pp[None, (_ig, 1), 0],
                            accumulators[None, _mt, _nt],
                        )

                # --- Double-buffered sub-tiled TMA Epilogue (epi_tile=(64,64), 2x4 subtiles) ---
                tcgc_for_tma = cute.zipped_divide(gC_mnl_slice, self.epi_tile)
                bSG_sD, bSG_gD = cpasync.tma_partition(
                    tma_atom_c,
                    0,
                    cute.make_layout(1),
                    sepi_for_tma,
                    tcgc_for_tma,
                )
                epi_rest_m = bSG_gD.shape[1][0]
                epi_rest_n = bSG_gD.shape[1][1]
                mma_tile_m = self.TILE_M // cute.size(tRS_rAcc, mode=[1])
                mma_tile_n = self.TILE_N // cute.size(tRS_rAcc, mode=[2])
                MmaMPerEpiM = self.epi_tile[0] // mma_tile_m
                MmaNPerEpiN = self.epi_tile[1] // mma_tile_n

                for epi_m in cutlass.range_constexpr(epi_rest_m):
                    for epi_n in cutlass.range_constexpr(epi_rest_n):
                        for mma_n_in_epi in cutlass.range_constexpr(MmaNPerEpiN):
                            for mma_m_in_epi in cutlass.range_constexpr(MmaMPerEpiM):
                                mma_n = (epi_n * MmaNPerEpiN) + mma_n_in_epi
                                mma_m = (epi_m * MmaMPerEpiM) + mma_m_in_epi
                                tRS_rD_slice = tRS_rD[(None, mma_m_in_epi, mma_n_in_epi)]
                                tRS_rAcc_slice = tRS_rAcc[(None, mma_m, mma_n)]
                                for elem_idx in cutlass.range_constexpr(
                                    cute.size(tRS_rD_slice)
                                ):
                                    tRS_rD_slice[elem_idx] = tRS_rAcc_slice[elem_idx]

                        tRS_rD_out = cute.make_rmem_tensor(
                            tRS_rD_layout.shape, self.c_dtype
                        )
                        acc_vec = tRS_rD.load()
                        if cutlass.const_expr(self.alpha_is_one):
                            acc_vec = acc_vec.to(self.c_dtype)
                        else:
                            acc_vec = (alpha_value * acc_vec).to(self.c_dtype)
                        tRS_rD_out.store(acc_vec)

                        epi_buffer = (epi_m * epi_rest_n + epi_n) % self.epi_stage
                        self.epilog_sync_barrier.arrive_and_wait()
                        cute.copy(
                            tiled_copy_r2s,
                            tRS_rD_out,
                            tRS_sD[(None, None, None, epi_buffer)],
                        )
                        cute.arch.fence_proxy("async.shared", space="cta")
                        self.epilog_sync_barrier.arrive_and_wait()
                        if warp_idx == 0:
                            cute.copy(
                                tma_atom_c,
                                bSG_sD[(None, epi_buffer)],
                                bSG_gD[(None, (epi_m, epi_n))],
                            )
                            tma_store_pipeline.producer_commit()
                            tma_store_pipeline.producer_acquire()

                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
                if cutlass.const_expr(self.oob_tile_skip and has_phantom_n_tiles):
                    while work_tile.is_valid_tile and work_tile.tile_idx[1] >= Int32(
                        num_ctas_n
                    ):
                        tile_sched.advance_to_next_work()
                        work_tile = tile_sched.get_current_work()
                tma_store_pipeline.producer_tail()

        elif warp_idx == self.tma_load_warp_id:
            cute.arch.setmaxregister_decrease(self.load_register_requirement)
            lane = Int32(tidx % self.num_threads_per_warp)
            sf_k_tiles = (Int32(k_tile_cnt) + Int32(1)) // Int32(2)
            sfa_l_stride = (
                Int32(tile_sched_params.problem_shape_ntile_mnl[0])
                * sf_k_tiles
                * Int32(512)
            )
            sfb_atoms_n = Int32((directB_nkl.shape[0] + 127) // 128)
            sfb_l_stride = sfb_atoms_n * sf_k_tiles * Int32(512)
            odd_sfb_atoms = ((directB_nkl.shape[0] + 127) // 128) % 2 != 0

            while work_tile.is_valid_tile:
                tile_coord_mnl = work_tile.tile_idx
                tAgA_mkl = tAgA[(None, tile_coord_mnl[0], None, tile_coord_mnl[2])]
                tBgB_nkl = tBgB[(None, tile_coord_mnl[1], None, tile_coord_mnl[2])]
                l_coord = tile_coord_mnl[2]
                sfa_base_tile = (
                    l_coord * sfa_l_stride
                    + tile_coord_mnl[0] * sf_k_tiles * Int32(512)
                    + lane * Int32(16)
                )
                sfb_atom0 = tile_coord_mnl[1] * Int32(2)
                sfb_atom1 = sfb_atom0 + Int32(1)
                sfb_base_tile0 = (
                    l_coord * sfb_l_stride
                    + sfb_atom0 * sf_k_tiles * Int32(512)
                    + lane * Int32(16)
                )
                sfb_base_tile1 = sfb_base_tile0 + sf_k_tiles * Int32(512)

                mainloop_producer_state.reset_count()
                for _k_tile in range(0, k_tile_cnt, 1, unroll=2):
                    mainloop_pipeline.producer_acquire(mainloop_producer_state)
                    cute.arch.fence_view_async_shared()

                    k_tile_global = mainloop_producer_state.count
                    stage_idx = mainloop_producer_state.index

                    # Issue A TMA early to overlap with coalesced v4.u32 SF loads.
                    cute.copy(
                        tma_atom_a,
                        tAgA_mkl[(None, k_tile_global)],
                        tAsA[(None, stage_idx)],
                        tma_bar_ptr=mainloop_pipeline.producer_get_barrier(
                            mainloop_producer_state
                        ),
                    )

                    sf_k_tile = k_tile_global // Int32(2)
                    sf_k_half = k_tile_global - sf_k_tile * Int32(2)
                    shift = Uint32(sf_k_half) << Uint32(4)
                    k_atom_off = sf_k_tile * Int32(512)

                    # SFA: 1-step coalesced 128-bit load/store (512 B = 128 rows)
                    a0, a1, a2, a3 = ld_global_v4_u32(
                        get_ptr_as_int64(directSFA_mkl, sfa_base_tile + k_atom_off)
                    )
                    st_shared_v4_u32(
                        ssfa_base_addr
                        + stage_idx * Int32(self.SFA_STAGE_STRIDE)
                        + lane * Int32(16),
                        a0 >> shift,
                        a1 >> shift,
                        a2 >> shift,
                        a3 >> shift,
                    )

                    # SFB step 0: columns 0..127 of the 256-col tile
                    if cutlass.const_expr(has_phantom_n_tiles):
                        b0 = Uint32(0x7F7F7F7F)
                        b1 = Uint32(0x7F7F7F7F)
                        b2 = Uint32(0x7F7F7F7F)
                        b3 = Uint32(0x7F7F7F7F)
                        if sfb_atom0 < sfb_atoms_n:
                            b0, b1, b2, b3 = ld_global_v4_u32(
                                get_ptr_as_int64(
                                    directSFB_nkl, sfb_base_tile0 + k_atom_off
                                )
                            )
                    else:
                        b0, b1, b2, b3 = ld_global_v4_u32(
                            get_ptr_as_int64(
                                directSFB_nkl, sfb_base_tile0 + k_atom_off
                            )
                        )
                    sfb_stage_addr = (
                        ssfb_base_addr
                        + stage_idx * Int32(self.SFB_STAGE_STRIDE)
                        + lane * Int32(16)
                    )
                    st_shared_v4_u32(
                        sfb_stage_addr,
                        b0 >> shift,
                        b1 >> shift,
                        b2 >> shift,
                        b3 >> shift,
                    )

                    # SFB step 1: columns 128..255 of the 256-col tile
                    if cutlass.const_expr(odd_sfb_atoms or has_phantom_n_tiles):
                        b4 = Uint32(0x7F7F7F7F)
                        b5 = Uint32(0x7F7F7F7F)
                        b6 = Uint32(0x7F7F7F7F)
                        b7 = Uint32(0x7F7F7F7F)
                        if sfb_atom1 < sfb_atoms_n:
                            b4, b5, b6, b7 = ld_global_v4_u32(
                                get_ptr_as_int64(
                                    directSFB_nkl, sfb_base_tile1 + k_atom_off
                                )
                            )
                    else:
                        b4, b5, b6, b7 = ld_global_v4_u32(
                            get_ptr_as_int64(
                                directSFB_nkl, sfb_base_tile1 + k_atom_off
                            )
                        )
                    st_shared_v4_u32(
                        sfb_stage_addr + Int32(512),
                        b4 >> shift,
                        b5 >> shift,
                        b6 >> shift,
                        b7 >> shift,
                    )

                    # Make all 32 lanes' SF stores visible to consumers before
                    # issuing the B TMA transfer that completes the mbarrier.
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.sync_warp()

                    cute.copy(
                        tma_atom_b,
                        tBgB_nkl[(None, k_tile_global)],
                        tBsB[(None, stage_idx)],
                        tma_bar_ptr=mainloop_pipeline.producer_get_barrier(
                            mainloop_producer_state
                        ),
                    )
                    mainloop_pipeline.producer_commit(mainloop_producer_state)
                    mainloop_producer_state.advance()

                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
                if cutlass.const_expr(self.oob_tile_skip and has_phantom_n_tiles):
                    while work_tile.is_valid_tile and work_tile.tile_idx[1] >= Int32(
                        num_ctas_n
                    ):
                        tile_sched.advance_to_next_work()
                        work_tile = tile_sched.get_current_work()

            mainloop_pipeline.producer_tail(mainloop_producer_state)
        return
