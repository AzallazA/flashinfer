"""CuTe DSL Sender-Push kernel for Architecture B DCP selected-KV NVFP4 gather.

Each rank reads ONLY its locally-owned NVFP4 records (288 B = 18 x uint4) from
rank-local ``Memory::Device`` KV pages (KV_PAGES are NEVER peer-mapped), pushes
coalesced 16 B posted PCIe writes (``st.global.v4.u32``) into all ranks' active
13.5 MiB ping-pong ``Memory::Peer`` scratch buffer, synchronizes with
``block_pair_barrier``, and emits contiguous raw-slot ``scratch_indices``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint8, Uint32

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.intrinsics.memory import (
    ld_global_nc_u32,
    ld_global_nc_v4_u32_pure,
    st_global_u32,
    st_global_v4_u32,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream, require_min_compute_sms
from b12x._lib.utils.pointers import make_ptr

from ._dcp_cute_common import block_pair_barrier


_MAX_BLOCKS = 192
_MAX_PEERS = 16


@cute.jit
def _store_record_all_peers(
    dsts: Sequence[cute.Pointer],
    dst_byte_off: Int64,
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
    *,
    rank: int,
    world_size: int,
) -> None:
    """Issue staggered remote-peer posted 128-bit writes first, then local rank."""
    if cutlass.const_expr(world_size <= 4):
        for step in cutlass.range_constexpr(1, world_size):
            peer = (rank + step) % world_size
            st_global_v4_u32(
                Int64(dsts[peer].toint()) + dst_byte_off,
                v0,
                v1,
                v2,
                v3,
            )
        st_global_v4_u32(
            Int64(dsts[rank].toint()) + dst_byte_off,
            v0,
            v1,
            v2,
            v3,
        )
    else:
        step_rt = Int32(1)
        while step_rt < Int32(world_size):
            peer_rt = (Int32(rank) + step_rt) % Int32(world_size)
            peer_addr = Int64(dsts[0].toint())
            for p in cutlass.range_constexpr(1, world_size):
                if peer_rt == Int32(p):
                    peer_addr = Int64(dsts[p].toint())
            st_global_v4_u32(
                peer_addr + dst_byte_off,
                v0,
                v1,
                v2,
                v3,
            )
            step_rt += Int32(1)
        st_global_v4_u32(
            Int64(dsts[rank].toint()) + dst_byte_off,
            v0,
            v1,
            v2,
            v3,
        )


class _DCPKVGatherLaunch:
    """CuTe DSL Sender-Push NVFP4 selected-KV gather kernel specialization."""

    def __init__(
        self,
        world_size: int,
        rank: int,
        topk: int,
        record_bytes: int = 288,
        threads: int = 256,
        has_request_ids: bool = False,
        write_scratch_indices: bool = True,
    ) -> None:
        if topk <= 0 or topk % 32 != 0:
            raise ValueError(f"topk must be a positive multiple of 32, got {topk}")
        if record_bytes <= 0 or record_bytes % 16 != 0:
            raise ValueError(
                f"record_bytes must be a positive multiple of 16, got {record_bytes}"
            )
        if threads < 32 or threads > 512 or threads % 32 != 0:
            raise ValueError(f"threads must be a multiple of 32 in [32, 512], got {threads}")
        self._world_size = int(world_size)
        self._rank = int(rank)
        self._topk = int(topk)
        self._record_bytes = int(record_bytes)
        self._vec16_per_record = self._record_bytes // 16
        self._threads = int(threads)
        self._has_request_ids = bool(has_request_ids)
        self._write_scratch_indices = bool(write_scratch_indices)

    @cute.jit
    def __call__(
        self,
        global_indices: cute.Pointer,
        latent_cache: cute.Pointer,
        page_table: cute.Pointer,
        request_ids: cute.Pointer,
        scratch_indices: cute.Pointer,
        dst0: cute.Pointer,
        dst1: cute.Pointer,
        dst2: cute.Pointer,
        dst3: cute.Pointer,
        dst4: cute.Pointer,
        dst5: cute.Pointer,
        dst6: cute.Pointer,
        dst7: cute.Pointer,
        dst8: cute.Pointer,
        dst9: cute.Pointer,
        dst10: cute.Pointer,
        dst11: cute.Pointer,
        dst12: cute.Pointer,
        dst13: cute.Pointer,
        dst14: cute.Pointer,
        dst15: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        signal3: cute.Pointer,
        signal4: cute.Pointer,
        signal5: cute.Pointer,
        signal6: cute.Pointer,
        signal7: cute.Pointer,
        signal8: cute.Pointer,
        signal9: cute.Pointer,
        signal10: cute.Pointer,
        signal11: cute.Pointer,
        signal12: cute.Pointer,
        signal13: cute.Pointer,
        signal14: cute.Pointer,
        signal15: cute.Pointer,
        rows: Int32,
        group_records: Int32,
        local_page_records: Int32,
        page_width: Int32,
        page_row_stride: Int64,
        page_stride_bytes: Int64,
        num_pages: Int64,
        grid_x: Int32,
        wait_for_prior_consumer: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            global_indices,
            latent_cache,
            page_table,
            request_ids,
            scratch_indices,
            dst0,
            dst1,
            dst2,
            dst3,
            dst4,
            dst5,
            dst6,
            dst7,
            dst8,
            dst9,
            dst10,
            dst11,
            dst12,
            dst13,
            dst14,
            dst15,
            signal0,
            signal1,
            signal2,
            signal3,
            signal4,
            signal5,
            signal6,
            signal7,
            signal8,
            signal9,
            signal10,
            signal11,
            signal12,
            signal13,
            signal14,
            signal15,
            rows,
            group_records,
            local_page_records,
            page_width,
            page_row_stride,
            page_stride_bytes,
            num_pages,
            wait_for_prior_consumer,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self._threads, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        global_indices: cute.Pointer,
        latent_cache: cute.Pointer,
        page_table: cute.Pointer,
        request_ids: cute.Pointer,
        scratch_indices: cute.Pointer,
        dst0: cute.Pointer,
        dst1: cute.Pointer,
        dst2: cute.Pointer,
        dst3: cute.Pointer,
        dst4: cute.Pointer,
        dst5: cute.Pointer,
        dst6: cute.Pointer,
        dst7: cute.Pointer,
        dst8: cute.Pointer,
        dst9: cute.Pointer,
        dst10: cute.Pointer,
        dst11: cute.Pointer,
        dst12: cute.Pointer,
        dst13: cute.Pointer,
        dst14: cute.Pointer,
        dst15: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        signal3: cute.Pointer,
        signal4: cute.Pointer,
        signal5: cute.Pointer,
        signal6: cute.Pointer,
        signal7: cute.Pointer,
        signal8: cute.Pointer,
        signal9: cute.Pointer,
        signal10: cute.Pointer,
        signal11: cute.Pointer,
        signal12: cute.Pointer,
        signal13: cute.Pointer,
        signal14: cute.Pointer,
        signal15: cute.Pointer,
        rows: Int32,
        group_records: Int32,
        local_page_records: Int32,
        page_width: Int32,
        page_row_stride: Int64,
        page_stride_bytes: Int64,
        num_pages: Int64,
        wait_for_prior_consumer: Int32,
    ) -> None:
        dsts = (
            dst0,
            dst1,
            dst2,
            dst3,
            dst4,
            dst5,
            dst6,
            dst7,
            dst8,
            dst9,
            dst10,
            dst11,
            dst12,
            dst13,
            dst14,
            dst15,
        )
        signals = (
            signal0,
            signal1,
            signal2,
            signal3,
            signal4,
            signal5,
            signal6,
            signal7,
            signal8,
            signal9,
            signal10,
            signal11,
            signal12,
            signal13,
            signal14,
            signal15,
        )

        tidx_u, _, _ = cute.arch.thread_idx()
        bidx_u, _, _ = cute.arch.block_idx()
        gdim_u, _, _ = cute.arch.grid_dim()
        tidx = Int32(tidx_u)
        bidx = Int64(bidx_u)
        gdim = Int64(gdim_u)
        warp_id = Int64(tidx >> Int32(5))
        lane = tidx & Int32(31)
        warps_per_block = Int64(self._threads // 32)

        if wait_for_prior_consumer != Int32(0):
            block_pair_barrier(
                signals,
                self_signal=signals[self._rank],
                rank=self._rank,
                world_size=self._world_size,
                max_blocks=_MAX_BLOCKS,
            )

        chunks_per_row = Int64(self._topk // 32)
        total_chunks = Int64(rows) * chunks_per_row
        cache_base = Int64(latent_cache.toint())
        global_indices_base = Int64(global_indices.toint())
        page_table_base = Int64(page_table.toint())
        request_ids_base = Int64(request_ids.toint())
        scratch_indices_base = Int64(scratch_indices.toint())

        chunk = bidx * warps_per_block + warp_id
        stride_chunks = gdim * warps_per_block
        while chunk < total_chunks:
            row = chunk // chunks_per_row
            k_base = (chunk - row * chunks_per_row) * Int64(32)
            flat_slot = row * Int64(self._topk) + k_base + Int64(lane)
            g = Int32(ld_global_nc_u32(global_indices_base + flat_slot * Int64(4)))

            if cutlass.const_expr(self._write_scratch_indices):
                out_slot = Int32(flat_slot) if g >= Int32(0) else Int32(-1)
                st_global_u32(
                    scratch_indices_base + flat_slot * Int64(4),
                    Uint32(out_slot),
                )

            is_owned = cutlass.Boolean(False)
            global_group = Int32(0)
            if g >= Int32(0):
                global_group = g // group_records
                if (global_group % Int32(self._world_size)) == Int32(self._rank):
                    is_owned = cutlass.Boolean(True)

            owned_mask = Uint32(cute.arch.vote_ballot_sync(is_owned))
            if owned_mask != Uint32(0):
                pt_row = row
                if cutlass.const_expr(self._has_request_ids):
                    pt_row = Int64(
                        Int32(ld_global_nc_u32(request_ids_base + row * Int64(4)))
                    )
                if pt_row >= Int64(0):
                    pt_row_base = page_table_base + pt_row * page_row_stride * Int64(4)
                    # Resolve owned records' page-table entries in parallel across all
                    # owned lanes in the warp (1 parallel batch instead of ~11 serial stalls).
                    offset_in_page = Int32(0)
                    phys_page_i32 = Int32(-1)
                    lane_valid = cutlass.Boolean(False)
                    if is_owned:
                        local_rec = (
                            global_group // Int32(self._world_size)
                        ) * group_records + (g - global_group * group_records)
                        local_page = local_rec // local_page_records
                        offset_in_page = local_rec - local_page * local_page_records
                        if (local_page >= Int32(0)) & (local_page < page_width):
                            phys_page_i32 = Int32(
                                ld_global_nc_u32(
                                    pt_row_base + Int64(local_page) * Int64(4)
                                )
                            )
                            if (Int64(phys_page_i32) >= Int64(0)) & (
                                Int64(phys_page_i32) < num_pages
                            ):
                                lane_valid = cutlass.Boolean(True)

                    valid_mask = Uint32(cute.arch.vote_ballot_sync(lane_valid))
                    if valid_mask != Uint32(0):
                        row_dst_base = row * Int64(self._topk) + k_base
                        if cutlass.const_expr(self._vec16_per_record <= 32):
                            lane_active = lane < Int32(self._vec16_per_record)
                            lane_off = Int64(lane) * Int64(16)

                            # Prologue: pop first valid record and issue its 128-bit load.
                            lowest = valid_mask & (Uint32(0) - valid_mask)
                            src_lane = Int32(cute.arch.popc(lowest - Uint32(1)))
                            valid_mask = valid_mask & (valid_mask - Uint32(1))
                            phys_o = cute.arch.shuffle_sync(phys_page_i32, src_lane)
                            off_o = cute.arch.shuffle_sync(offset_in_page, src_lane)
                            cur_src = (
                                cache_base
                                + Int64(phys_o) * page_stride_bytes
                                + Int64(off_o) * Int64(self._record_bytes)
                            )
                            cur_dst_off = (
                                row_dst_base + Int64(src_lane)
                            ) * Int64(self._record_bytes)
                            v0 = Uint32(0)
                            v1 = Uint32(0)
                            v2 = Uint32(0)
                            v3 = Uint32(0)
                            if lane_active:
                                v0, v1, v2, v3 = ld_global_nc_v4_u32_pure(
                                    cur_src + lane_off
                                )

                            # Steady state: prefetch next record's KV load before storing
                            # current record so HBM/L2 fetch overlaps posted PCIe writes.
                            while valid_mask != Uint32(0):
                                lowest = valid_mask & (Uint32(0) - valid_mask)
                                next_lane = Int32(cute.arch.popc(lowest - Uint32(1)))
                                valid_mask = valid_mask & (valid_mask - Uint32(1))
                                n_phys = cute.arch.shuffle_sync(
                                    phys_page_i32, next_lane
                                )
                                n_off = cute.arch.shuffle_sync(
                                    offset_in_page, next_lane
                                )
                                next_src = (
                                    cache_base
                                    + Int64(n_phys) * page_stride_bytes
                                    + Int64(n_off) * Int64(self._record_bytes)
                                )
                                next_dst_off = (
                                    row_dst_base + Int64(next_lane)
                                ) * Int64(self._record_bytes)
                                nv0 = Uint32(0)
                                nv1 = Uint32(0)
                                nv2 = Uint32(0)
                                nv3 = Uint32(0)
                                if lane_active:
                                    nv0, nv1, nv2, nv3 = ld_global_nc_v4_u32_pure(
                                        next_src + lane_off
                                    )
                                    _store_record_all_peers(
                                        dsts,
                                        cur_dst_off + lane_off,
                                        v0,
                                        v1,
                                        v2,
                                        v3,
                                        rank=self._rank,
                                        world_size=self._world_size,
                                    )
                                v0, v1, v2, v3 = nv0, nv1, nv2, nv3
                                cur_dst_off = next_dst_off

                            # Epilogue: store final record to all peers.
                            if lane_active:
                                _store_record_all_peers(
                                    dsts,
                                    cur_dst_off + lane_off,
                                    v0,
                                    v1,
                                    v2,
                                    v3,
                                    rank=self._rank,
                                    world_size=self._world_size,
                                )
                        else:
                            while valid_mask != Uint32(0):
                                lowest = valid_mask & (Uint32(0) - valid_mask)
                                src_lane = Int32(cute.arch.popc(lowest - Uint32(1)))
                                valid_mask = valid_mask & (valid_mask - Uint32(1))
                                phys_o = cute.arch.shuffle_sync(
                                    phys_page_i32, src_lane
                                )
                                off_o = cute.arch.shuffle_sync(
                                    offset_in_page, src_lane
                                )
                                src_base = (
                                    cache_base
                                    + Int64(phys_o) * page_stride_bytes
                                    + Int64(off_o) * Int64(self._record_bytes)
                                )
                                dst_byte_off = (
                                    row_dst_base + Int64(src_lane)
                                ) * Int64(self._record_bytes)
                                v_idx = lane
                                while v_idx < Int32(self._vec16_per_record):
                                    lane_off = Int64(v_idx) * Int64(16)
                                    v0, v1, v2, v3 = ld_global_nc_v4_u32_pure(
                                        src_base + lane_off
                                    )
                                    _store_record_all_peers(
                                        dsts,
                                        dst_byte_off + lane_off,
                                        v0,
                                        v1,
                                        v2,
                                        v3,
                                        rank=self._rank,
                                        world_size=self._world_size,
                                    )
                                    v_idx += Int32(32)

            chunk += stride_chunks

        block_pair_barrier(
            signals,
            self_signal=signals[self._rank],
            rank=self._rank,
            world_size=self._world_size,
            max_blocks=_MAX_BLOCKS,
        )


def _pad_ptrs(values: Sequence[int], world_size: int) -> tuple[int, ...]:
    if len(values) != world_size:
        raise ValueError("pointer bundle does not match DCP world size")
    padded = [int(value) for value in values]
    padded.extend([padded[-1]] * (_MAX_PEERS - len(padded)))
    return tuple(padded)


@program_cache
def _get_compiled_kv_gather(
    world_size: int,
    rank: int,
    topk: int,
    record_bytes: int = 288,
    threads: int = 256,
    has_request_ids: bool = False,
    write_scratch_indices: bool = True,
) -> Callable:
    """Compile and retain one Sender-Push DCP NVFP4 KV gather launcher specialization."""
    launch = _DCPKVGatherLaunch(
        world_size=world_size,
        rank=rank,
        topk=topk,
        record_bytes=record_bytes,
        threads=threads,
        has_request_ids=has_request_ids,
        write_scratch_indices=write_scratch_indices,
    )
    key = (
        int(world_size),
        int(rank),
        int(topk),
        int(record_bytes),
        int(threads),
        bool(has_request_ids),
        bool(write_scratch_indices),
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile",
        target=launch,
        cache_key=key,
    )
    u32_ptr = make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    u8_ptr = make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16)
    raw = b12x_compile(
        launch,
        u32_ptr,
        u8_ptr,
        u32_ptr,
        u32_ptr,
        u32_ptr,
        *(u8_ptr for _ in range(_MAX_PEERS)),
        *(u32_ptr for _ in range(_MAX_PEERS)),
        1,
        16,
        128,
        1,
        1,
        128 * record_bytes,
        1,
        1,
        0,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "comm.pcie.dcp_kv_gather.sender_push",
            2,
            key,
            labels=(
                "world_size",
                "rank",
                "topk",
                "record_bytes",
                "threads",
                "has_request_ids",
                "write_scratch_indices",
            ),
        ),
    )

    def run(
        global_indices_ptr: int,
        latent_cache_ptr: int,
        page_table_ptr: int,
        request_ids_ptr: int | None,
        scratch_indices_ptr: int | None,
        dst_ptrs: Sequence[int],
        signal_ptrs: Sequence[int],
        *,
        rows: int,
        group_records: int,
        local_page_records: int,
        page_width: int,
        page_row_stride: int,
        page_stride_bytes: int,
        num_pages: int,
        blocks: int,
        wait_for_prior_consumer: bool,
    ) -> None:
        if has_request_ids != (request_ids_ptr is not None):
            raise ValueError("request_ids presence differs from compiled KV gather mode")
        if write_scratch_indices != (scratch_indices_ptr is not None):
            raise ValueError(
                "scratch_indices presence differs from compiled KV gather mode"
            )
        dsts = _pad_ptrs(dst_ptrs, world_size)
        signals = _pad_ptrs(signal_ptrs, world_size)
        launch_stream = current_cuda_stream()
        require_min_compute_sms(
            int(blocks),
            stream=launch_stream,
            owner="PCIe dcp_kv_gather.sender_push",
        )
        raw(
            make_ptr(
                Uint32, int(global_indices_ptr), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                Uint8, int(latent_cache_ptr), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Uint32, int(page_table_ptr), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                Uint32,
                16 if request_ids_ptr is None else int(request_ids_ptr),
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            make_ptr(
                Uint32,
                16 if scratch_indices_ptr is None else int(scratch_indices_ptr),
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            *(
                make_ptr(Uint8, ptr, cute.AddressSpace.gmem, assumed_align=16)
                for ptr in dsts
            ),
            *(
                make_ptr(Uint32, ptr, cute.AddressSpace.gmem, assumed_align=4)
                for ptr in signals
            ),
            int(rows),
            int(group_records),
            int(local_page_records),
            int(page_width),
            int(page_row_stride),
            int(page_stride_bytes),
            int(num_pages),
            int(blocks),
            int(bool(wait_for_prior_consumer)),
            launch_stream,
        )

    return attach_programs(run, raw)


__all__ = [
    "_DCPKVGatherLaunch",
    "_MAX_BLOCKS",
    "_MAX_PEERS",
    "_get_compiled_kv_gather",
]
