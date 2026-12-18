"""Opt-in multi-GPU SM12x functional & CUDAGraph parity tests for PCIeDCPKVGather."""

from __future__ import annotations

import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from cuda.bindings import runtime as cudart

from b12x.comm.pcie.pcie_dcp_kv_gather import (
    NVFP4_LATENT_RECORD_BYTES,
    PCIeDCPKVGather,
    as_compressed_mla_kv_view,
    kv_gather_reference,
)


pytestmark = pytest.mark.skipif(
    os.getenv("B12X_RUN_PCIE_DCP_KV_GATHER_TEST") != "1"
    or torch.cuda.device_count() < 2,
    reason="set B12X_RUN_PCIE_DCP_KV_GATHER_TEST=1 on >= 2 CUDA GPUs to run GPU tests",
)


def _cuda_graph_node_counts(graph: torch.cuda.CUDAGraph) -> tuple[int, int]:
    """Return ``(kernel_nodes, memcpy_nodes)`` for a retained CUDA graph."""
    graph_handle = graph.raw_cuda_graph()
    result, _, num_nodes = cudart.cudaGraphGetNodes(graph_handle)
    assert result == cudart.cudaError_t.cudaSuccess
    result, nodes, returned_nodes = cudart.cudaGraphGetNodes(graph_handle, num_nodes)
    assert result == cudart.cudaError_t.cudaSuccess
    assert returned_nodes == num_nodes
    kernel_type = cudart.cudaGraphNodeType.cudaGraphNodeTypeKernel
    memcpy_type = cudart.cudaGraphNodeType.cudaGraphNodeTypeMemcpy
    kernel_count = 0
    memcpy_count = 0
    for node in nodes[:num_nodes]:
        result, node_type = cudart.cudaGraphNodeGetType(node)
        assert result == cudart.cudaError_t.cudaSuccess
        kernel_count += node_type == kernel_type
        memcpy_count += node_type == memcpy_type
    return kernel_count, memcpy_count


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _build_deterministic_sharded_fixture(
    *,
    world_size: int,
    num_requests: int,
    global_records_per_req: int,
    group_records: int,
    local_page_records: int,
    record_bytes: int = NVFP4_LATENT_RECORD_BYTES,
    seed: int = 123,
):
    gen = torch.Generator().manual_seed(seed)
    global_kv = torch.randint(
        0,
        256,
        (num_requests, global_records_per_req, record_bytes),
        generator=gen,
        dtype=torch.uint8,
    )
    max_local_records = (
        ((global_records_per_req + group_records - 1) // group_records + world_size - 1)
        // world_size
    ) * group_records
    pages_per_req = (max_local_records + local_page_records - 1) // local_page_records
    total_pages = num_requests * pages_per_req + 4

    rank_caches = []
    rank_page_tables = []
    for r in range(world_size):
        cache = torch.zeros(
            (total_pages, local_page_records, record_bytes), dtype=torch.uint8
        )
        perm_pages = torch.randperm(total_pages, generator=gen, dtype=torch.int32)
        pt = torch.full((num_requests, pages_per_req), -1, dtype=torch.int32)
        cursor = 0
        for req in range(num_requests):
            for lp in range(pages_per_req):
                pt[req, lp] = perm_pages[cursor]
                cursor += 1
            for g in range(global_records_per_req):
                gg = g // group_records
                if (gg % world_size) == r:
                    local_rec = (gg // world_size) * group_records + (g % group_records)
                    lp = local_rec // local_page_records
                    off = local_rec % local_page_records
                    phys = int(pt[req, lp].item())
                    cache[phys, off] = global_kv[req, g]
        rank_caches.append(cache)
        rank_page_tables.append(pt)
    return global_kv, rank_caches, rank_page_tables


def _dcp_kv_gather_gpu_worker(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    channel = None
    try:
        topk = 512
        max_rows = 32
        rec_bytes = NVFP4_LATENT_RECORD_BYTES
        channel = PCIeDCPKVGather.from_exchange_group(
            exchange_group=dist.group.WORLD,
            device=device,
            max_rows=max_rows,
            topk=topk,
            record_bytes=rec_bytes,
        )
        channel.prepare_kernel(has_request_ids=False, write_scratch_indices=True)
        channel.prepare_kernel(has_request_ids=True, write_scratch_indices=True)

        # 1. Eager parity across ratio=1 & ratio=2, request_ids (incl. neg/pos OOB),
        # phys == -1, skewed ownership, all-invalid rows, and padded-stride 2D cache.
        for ratio, group_records, local_page_records in ((1, 16, 128), (2, 8, 64)):
            rows = 8
            num_requests = 4
            global_recs = local_page_records * world_size * 2
            _, rank_caches_3d, rank_pts = _build_deterministic_sharded_fixture(
                world_size=world_size,
                num_requests=num_requests,
                global_records_per_req=global_recs,
                group_records=group_records,
                local_page_records=local_page_records,
                record_bytes=rec_bytes,
                seed=500 + ratio * 17,
            )
            # Inject an unallocated physical page (-1) on rank 0, req 0, page 0.
            rank_pts[0][0, 0] = -1

            gen = torch.Generator().manual_seed(900 + ratio)
            global_indices_cpu = torch.randint(
                0, global_recs, (rows, topk), generator=gen, dtype=torch.int32
            )
            global_indices_cpu[0, :] = -1  # all-invalid row
            # Row 1: skewed ownership (all owned by rank 0).
            global_indices_cpu[1, :] = torch.randint(
                0,
                global_recs // (group_records * world_size),
                (topk,),
                generator=gen,
                dtype=torch.int32,
            ) * (group_records * world_size) + torch.randint(
                0, group_records, (topk,), generator=gen, dtype=torch.int32
            )
            # Row 6 negative OOB (-1), Row 7 positive OOB (>= num_requests).
            request_ids_cpu = torch.tensor(
                [0, 1, 2, 3, 0, 1, -1, num_requests + 3], dtype=torch.int32
            )

            # Build padded-stride 2D latent_cache (stride(0) > shape(1)).
            page_bytes = local_page_records * rec_bytes
            padded_stride = page_bytes + 512
            rank_caches_2d = []
            for c3d in rank_caches_3d:
                backing = torch.full(
                    (c3d.shape[0], padded_stride), 0xEE, dtype=torch.uint8
                )
                backing[:, :page_bytes].copy_(c3d.view(c3d.shape[0], page_bytes))
                rank_caches_2d.append(backing[:, :page_bytes])

            cache_dev_backing = torch.full(
                (rank_caches_3d[rank].shape[0], padded_stride),
                0xEE,
                dtype=torch.uint8,
                device=device,
            )
            cache_dev_backing[:, :page_bytes].copy_(
                rank_caches_3d[rank].view(-1, page_bytes).to(device)
            )
            cache_dev = cache_dev_backing[:, :page_bytes]
            pt_dev = rank_pts[rank].to(device)
            gi_dev = global_indices_cpu.to(device)
            req_dev = request_ids_cpu.to(device)

            # Poison destination slot before gather so untouched trailing invalid slots are verified.
            slot = channel.next_slot
            channel.scratch_view(rows, slot=slot).fill_(0xCC)
            sentinel = torch.full((rows, topk, rec_bytes), 0xCC, dtype=torch.uint8)
            torch.cuda.synchronize(device)
            dist.barrier()
            gathered_kv, scratch_idx = channel.gather(
                gi_dev,
                cache_dev,
                pt_dev,
                group_records=group_records,
                local_page_records=local_page_records,
                request_ids=req_dev,
            )
            torch.cuda.synchronize(device)
            assert channel.last_slot == slot
            assert scratch_idx is not None
            mla_view = as_compressed_mla_kv_view(gathered_kv, indexed_page_size=64)
            assert mla_view.data_ptr() == gathered_kv.data_ptr()

            ref_kv, ref_idx = kv_gather_reference(
                global_indices_cpu,
                rank_caches_2d,
                rank_pts,
                group_records=group_records,
                local_page_records=local_page_records,
                record_bytes=rec_bytes,
                request_ids=request_ids_cpu,
                initial_buffer=sentinel,
            )
            assert torch.equal(scratch_idx.cpu(), ref_idx)
            assert torch.equal(gathered_kv.cpu(), ref_kv)

        # 2. CUDA graph capture/replay interleaved with eager calls under a delayed
        # consumer on rank 0 (regression test for post-replay WAR ping-pong safety).
        rows = 4
        group_records, local_page_records = 16, 128
        global_recs = local_page_records * world_size * 2
        _, rank_caches_a, rank_pts_a = _build_deterministic_sharded_fixture(
            world_size=world_size,
            num_requests=1,
            global_records_per_req=global_recs,
            group_records=group_records,
            local_page_records=local_page_records,
            record_bytes=rec_bytes,
            seed=2026,
        )
        cache_a_dev = rank_caches_a[rank].to(device)
        pt_a_dev = rank_pts_a[rank].to(device)

        gen_g = torch.Generator().manual_seed(3030)
        gi_graph_cpu = torch.randint(
            0, global_recs, (rows, topk), generator=gen_g, dtype=torch.int32
        )
        gi_eager_cpu = torch.randint(
            0, global_recs, (rows, topk), generator=gen_g, dtype=torch.int32
        )
        gi_graph_dev = gi_graph_cpu.to(device)
        gi_eager_dev = gi_eager_cpu.to(device)
        si_graph_dev = torch.empty((rows, topk), dtype=torch.int32, device=device)
        consumed_graph = torch.empty(
            (rows, topk, rec_bytes), dtype=torch.uint8, device=device
        )

        ref_graph_kv, ref_graph_idx = kv_gather_reference(
            gi_graph_cpu,
            rank_caches_a,
            rank_pts_a,
            group_records=group_records,
            local_page_records=local_page_records,
            record_bytes=rec_bytes,
        )
        ref_eager_kv, ref_eager_idx = kv_gather_reference(
            gi_eager_cpu,
            rank_caches_a,
            rank_pts_a,
            group_records=group_records,
            local_page_records=local_page_records,
            record_bytes=rec_bytes,
        )

        # 2a. Pure gather() graph: prove exact 1 kernel node and 0 memcpy/DMA nodes.
        comm_stream = torch.cuda.Stream(device=device)
        pure_graph = torch.cuda.CUDAGraph(keep_graph=True)
        torch.cuda.synchronize(device)
        dist.barrier()
        with channel.capture(stream=comm_stream):
            with torch.cuda.graph(pure_graph, stream=comm_stream):
                channel.gather(
                    gi_graph_dev,
                    cache_a_dev,
                    pt_a_dev,
                    group_records=group_records,
                    local_page_records=local_page_records,
                    scratch_indices=si_graph_dev,
                )
        pure_kernels, pure_memcpys = _cuda_graph_node_counts(pure_graph)
        assert pure_kernels == 1
        assert pure_memcpys == 0
        pure_graph.reset()

        # 2b. Capture a 1-call graph + delayed consumer on rank 0.
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        torch.cuda.synchronize(device)
        dist.barrier()
        with channel.capture(stream=comm_stream):
            with torch.cuda.graph(graph, stream=comm_stream):
                g_kv, _ = channel.gather(
                    gi_graph_dev,
                    cache_a_dev,
                    pt_a_dev,
                    group_records=group_records,
                    local_page_records=local_page_records,
                    scratch_indices=si_graph_dev,
                )
                if rank == 0:
                    torch.cuda._sleep(20_000_000)
                consumed_graph.copy_(g_kv)

        kernel_nodes, _ = _cuda_graph_node_counts(graph)
        assert kernel_nodes >= 1 + int(rank == 0)

        # Interleave: eager1 -> graph.replay() -> eager2 (exact Blocker #1 WAR trace!).
        for _cycle in range(3):
            eager1_kv, eager1_idx = channel.gather(
                gi_eager_dev,
                cache_a_dev,
                pt_a_dev,
                group_records=group_records,
                local_page_records=local_page_records,
            )
            assert eager1_idx is not None
            eager1_snap = eager1_kv.clone()

            consumed_graph.zero_()
            graph.replay()
            graph_snap = consumed_graph.clone()

            eager2_kv, eager2_idx = channel.gather(
                gi_eager_dev,
                cache_a_dev,
                pt_a_dev,
                group_records=group_records,
                local_page_records=local_page_records,
            )
            assert eager2_idx is not None
            eager2_snap = eager2_kv.clone()

            torch.cuda.synchronize(device)
            assert torch.equal(eager1_idx.cpu(), ref_eager_idx)
            assert torch.equal(eager1_snap.cpu(), ref_eager_kv)
            assert torch.equal(si_graph_dev.cpu(), ref_graph_idx)
            assert torch.equal(graph_snap.cpu(), ref_graph_kv)
            assert torch.equal(eager2_idx.cpu(), ref_eager_idx)
            assert torch.equal(eager2_snap.cpu(), ref_eager_kv)
    finally:
        if channel is not None:
            channel.close()
        dist.destroy_process_group()


def test_pcie_dcp_kv_gather_multigpu_eager_and_interleaved_graph_replay():
    """Run multi-GPU PCIeDCPKVGather parity & replay->eager WAR safety verification."""
    world_size = min(torch.cuda.device_count(), 3)
    port = _free_port()
    mp.spawn(
        _dcp_kv_gather_gpu_worker,
        args=(world_size, port),
        nprocs=world_size,
        join=True,
    )
