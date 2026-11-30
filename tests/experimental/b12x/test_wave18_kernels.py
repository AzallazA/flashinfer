"""Wave 18 SM120 kernel regression tests.

Covers:
1. B12X_PCIE_DMA_MEMOP_SYNC default ("0") regression fix.
2. Native TMA strided-A in DenseGemmKernel + MXFP8_MM_BASES_SUPPORTS_STRIDED_A.
3. Layer 20 merge_expand_kernel expanded 64 KiB bvals_smem (up to 256K ctx + fallback).
4. MultiQueryFusedMXFP4 / MultiQueryHierarchicalMXFP4 q_tile up to 11, barrier reduction,
   vectorized K/Q loads, and request-aligned request_mode=2 decode grouping.
5. UnifiedPrefillMGKernel + compressed_sparse_mla fused q_angles Q-RoPE + PDL coherent_loads fix.
"""

from __future__ import annotations

import pytest
import torch

from .conftest import require_b12x


def test_pcie_dma_memop_sync_default_disabled(monkeypatch):
    monkeypatch.delenv("B12X_PCIE_DMA_MEMOP_SYNC", raising=False)
    from b12x.comm.pcie import pcie_dma

    assert pcie_dma._env_memop_sync(0) is False


@torch.inference_mode()
def test_dense_gemm_mxfp8_strided_a_bit_exact():
    device = require_b12x()
    from b12x import gemm
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.quantization import mxfp8

    assert gemm.MXFP8_MM_BASES_SUPPORTS_STRIDED_A is True

    torch.manual_seed(7)
    m, k, n = 6144, 5120, 1536
    stride_a = 5312  # DS41 ConcurrentSharedExpert 16B-aligned padded FP8 row stride

    a_padded = torch.full((m, stride_a), 0x7E, dtype=torch.uint8, device=device)
    a_vals_u8 = torch.randint(0, 120, (m, k), dtype=torch.uint8, device=device)
    a_padded[:, :k] = a_vals_u8
    a_contig = a_vals_u8.view(torch.float8_e4m3fn)
    a_strided = a_padded[:, :k].view(torch.float8_e4m3fn)
    assert a_strided.stride() == (stride_a, 1)

    a_shapes = mxfp8.dense_rows_storage_shapes(m, k)
    a_scale_rows = torch.full(a_shapes[1], 127, dtype=torch.uint8, device=device)
    a_scale_mma = torch.full(a_shapes[2], 127, dtype=torch.uint8, device=device)
    a_encoded = mxfp8.dense_rows_from_bases(a_contig, a_scale_rows, a_scale_mma)

    b_vals = torch.randint(0, 120, (n, k), dtype=torch.uint8, device=device).view(
        torch.float8_e4m3fn
    )
    b_shapes = mxfp8.dense_rows_storage_shapes(n, k)
    b_scale_rows = torch.full(b_shapes[1], 127, dtype=torch.uint8, device=device)
    b_scale_mma = torch.full(b_shapes[2], 127, dtype=torch.uint8, device=device)
    b_packed = mxfp8.dense_rows_from_bases(b_vals, b_scale_rows, b_scale_mma)
    b_scale_base = mxfp8.dense_scale_storage(b_packed.scale_mma)

    out_contig = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    out_strided = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    workspace = torch.empty((0,), dtype=torch.uint8, device=device)

    dense_plan = gemm.plan(
        gemm.DenseGemmQuery(
            recipe="mxfp8",
            entry_point="gemm.mm",
            weight_storage="native",
            output_dtype="bfloat16",
            batch=1,
            max_rows=m,
            in_features=k,
            out_features=n,
            output_mode="provided",
            alpha_mode="unit",
            workspace_form="provided",
            workspace_nbytes=0,
        )
    )

    def _dense_call(state):
        return PreparedCall(
            run=lambda: state.run(
                a_contig.unsqueeze(-1),
                a_encoded.scale_mma,
                b_vals.unsqueeze(-1),
                b_packed.scale_mma,
                None,
                out_contig.unsqueeze(-1),
                workspace.view(torch.float32),
                torch.bfloat16,
                None,
            )
        )

    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        session.prepare((dense_plan.request(name="mxfp8-strided", prepare_call=_dense_call),))
        session.freeze()

        gemm.mxfp8_mm_bases(
            a_contig, a_scale_mma, b_vals, b_scale_base, out_contig, workspace, plan=dense_plan
        )
        gemm.mxfp8_mm_bases(
            a_strided, a_scale_mma, b_vals, b_scale_base, out_strided, workspace, plan=dense_plan
        )
        assert torch.equal(out_contig, out_strided)

        # Unaligned row stride (not multiple of 16B) must be rejected cleanly
        a_bad = torch.empty((m, k + 8), dtype=torch.uint8, device=device)[:, :k].view(
            torch.float8_e4m3fn
        )
        with pytest.raises(ValueError):
            gemm.mxfp8_mm_bases(
                a_bad, a_scale_mma, b_vals, b_scale_base, out_strided, workspace, plan=dense_plan
            )


@pytest.mark.parametrize("extent", [131077, 200000, 262144, 262161])
@torch.inference_mode()
def test_hierarchical_merge_expand_256k_smem_and_fallback(extent):
    device = require_b12x()
    import cuda.bindings.driver as cuda
    from cutlass import Float32, Int32, Int64, Uint16
    from cutlass.cute import AddressSpace
    from cutlass.cute.runtime import make_ptr
    from b12x.attention.dsa_indexer.hierarchical_fused import (
        MultiQueryHierarchicalMXFP4,
        multiquery_hierarchical_scratch_shapes,
    )

    torch.manual_seed(11)
    rows = 4
    ctas = 8
    block_size = 8
    topk_blocks = 512
    cand_k = 2048
    num_blocks = (extent + block_size - 1) // block_size

    shapes = multiquery_hierarchical_scratch_shapes(rows, ctas, num_blocks)
    bv_width = shapes["block_values_u16"][1][1]
    assert bv_width % 8 == 0 and bv_width >= num_blocks

    raw_scores = torch.rand((rows, num_blocks), device=device, dtype=torch.float32) * 10.0 + 1.0
    bf16_vals = raw_scores.to(torch.bfloat16)
    bf16_u16 = bf16_vals.view(torch.uint16)
    bvals = torch.zeros((rows, bv_width), device=device, dtype=torch.uint16)
    bvals[:, :num_blocks] = bf16_u16

    part_vals = torch.zeros((rows, ctas, topk_blocks), device=device, dtype=torch.uint16)
    part_idx = torch.full((rows, ctas, topk_blocks), -1, device=device, dtype=torch.int32)
    part_cnt = torch.zeros((rows, ctas), device=device, dtype=torch.int32)
    per_cta = (num_blocks + ctas - 1) // ctas
    for c in range(ctas):
        s = c * per_cta
        e = min(num_blocks, s + per_cta)
        if s >= e:
            continue
        seg = bf16_vals[:, s:e].float()
        k_here = min(topk_blocks, e - s)
        vals, idx = torch.topk(seg, k=k_here, dim=1, largest=True, sorted=True)
        part_vals[:, c, :k_here] = vals.to(torch.bfloat16).view(torch.uint16)
        part_idx[:, c, :k_here] = (idx + s).to(torch.int32)
        part_cnt[:, c] = k_here

    lengths = torch.full((rows,), extent, device=device, dtype=torch.int32)
    active = torch.tensor([extent], device=device, dtype=torch.int32)
    topk_out = torch.full((rows, topk_blocks), -1, device=device, dtype=torch.int32)
    out_vals = torch.empty((rows, topk_blocks), device=device, dtype=torch.float32)
    cand_out = torch.full((rows, cand_k * block_size), -1, device=device, dtype=torch.int32)
    cand_lens = torch.zeros((rows,), device=device, dtype=torch.int32)

    kernel = MultiQueryHierarchicalMXFP4(heads=32, page_size=128, ctas=ctas, q_tile=4)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    def _p(t, dtype):
        return make_ptr(dtype, t.data_ptr(), AddressSpace.gmem, assumed_align=16)

    kernel.merge_expand(
        _p(lengths, Int32),
        _p(active, Int32),
        _p(topk_out, Int32),
        _p(out_vals, Float32),
        _p(part_idx, Int32),
        _p(part_vals, Uint16),
        _p(part_cnt, Int32),
        _p(bvals, Uint16),
        _p(cand_out, Int32),
        _p(cand_lens, Int32),
        Int32(rows),
        Int32(extent),
        Int64(bv_width),
        stream,
    )
    torch.cuda.synchronize()

    ref_vals, _ = torch.topk(bf16_vals.float(), k=topk_blocks, dim=1, largest=True)
    got_vals = torch.gather(bf16_vals.float(), 1, topk_out.long())
    assert torch.equal(got_vals.sort(dim=1, descending=True).values, ref_vals)
    assert torch.all(topk_out[:, 1:] > topk_out[:, :-1])
    # Exact Phase 2 verification: expand top-2048 blocks into tokens (newest block is always included)
    ref_p2_scores = bf16_vals.float().clone()
    ref_p2_scores[:, num_blocks - 1] = float("inf")
    ref_b2048_vals, _ = torch.topk(ref_p2_scores, k=cand_k, dim=1, largest=True)
    for r in range(rows):
        clen = int(cand_lens[r].item())
        got_tokens = cand_out[r, :clen].tolist()
        assert got_tokens == sorted(got_tokens)
        assert got_tokens[0] >= 0 and got_tokens[-1] < extent
        got_blocks = sorted({tok // block_size for tok in got_tokens})
        assert len(got_blocks) == cand_k
        assert (num_blocks - 1) in got_blocks
        exp_tokens = []
        for blk in got_blocks:
            s = blk * block_size
            exp_tokens.extend(range(s, min(extent, s + block_size)))
        assert got_tokens == exp_tokens
        got_bvals = ref_p2_scores[r, got_blocks].sort(descending=True).values
        assert torch.equal(got_bvals, ref_b2048_vals[r])


@torch.inference_mode()
def test_multiquery_mxfp4_prefill_qtile11_and_request_aligned_decode():
    device = require_b12x()
    import cuda.bindings.driver as cuda
    from cutlass import BFloat16, Float32, Int32, Int64, Uint16, Uint8
    from cutlass.cute import AddressSpace
    from cutlass.cute.runtime import make_ptr
    from b12x.attention.dsa_indexer.mxfp4 import (
        MultiQueryFusedMXFP4,
        multiquery_scratch_shapes,
    )

    torch.manual_seed(19)
    heads, page_size = 32, 128
    topk = 512

    def _p(t, dtype):
        return make_ptr(dtype, t.data_ptr(), AddressSpace.gmem, assumed_align=16)

    def _run_mq(q, qs, w, k_cache, pt, lengths, active, qsl, req_mode, num_req, q_tile, ctas):
        rows = q.shape[0]
        kernel = MultiQueryFusedMXFP4(heads=heads, page_size=page_size, ctas=ctas, q_tile=q_tile)
        shapes = multiquery_scratch_shapes(rows, ctas)
        out_idx = torch.full((rows, topk), -1, device=device, dtype=torch.int32)
        out_val = torch.empty((rows, topk), device=device, dtype=torch.float32)
        pi = torch.empty(shapes["partial_indices"][1], dtype=shapes["partial_indices"][0], device=device)
        pv = torch.empty(shapes["partial_values"][1], dtype=shapes["partial_values"][0], device=device)
        pc = torch.empty(shapes["partial_counts"][1], dtype=shapes["partial_counts"][0], device=device)
        ms = torch.zeros(shapes["merge_state"][1], dtype=shapes["merge_state"][0], device=device)
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

        kernel.local(
            _p(q, Uint8),
            _p(qs, Uint8),
            _p(w, BFloat16),
            _p(k_cache, Uint8),
            _p(pt, Int32),
            _p(qsl, Int32),
            _p(lengths, Int32),
            _p(active, Int32),
            _p(out_idx, Int32),
            _p(out_val, Float32),
            _p(pi, Int32),
            _p(pv, Uint16),
            _p(pc, Int32),
            _p(ms, Int32),
            Int32(rows),
            Int32(pt.shape[1] * page_size),
            Int32(pt.shape[1]),
            Int64(pt.stride(0)),
            Int64(k_cache.stride(0)),
            Int64(k_cache.shape[0]),
            Int32(req_mode),
            Int32(num_req),
            stream,
        )
        if ctas > 1:
            kernel.merge(
                _p(out_idx, Int32),
                _p(out_val, Float32),
                _p(pi, Int32),
                _p(pv, Uint16),
                _p(pc, Int32),
                Int32(rows),
                stream,
            )
        return out_idx, out_val

    # 1. Request-aligned decode: B=16 requests with variable widths 0..10 (M=62)
    widths = [4, 6, 3, 5, 1, 6, 0, 10, 4, 2, 5, 3, 4, 2, 6, 1]
    assert sum(widths) == 62
    B = len(widths)
    M = sum(widths)
    ctx_pages = 32  # 4096 tokens per request
    num_pages = B * ctx_pages

    q = torch.randint(0, 256, (M, heads, 64), device=device, dtype=torch.uint8)
    qs = torch.full((M, heads, 4), 127, device=device, dtype=torch.uint8)
    w = (torch.rand((M, heads), device=device, dtype=torch.float32) * 0.5 + 0.1).to(torch.bfloat16)
    k_cache = torch.randint(0, 256, (num_pages, page_size * 68), device=device, dtype=torch.uint8)
    k_cache[:, page_size * 64 :] = 127
    pt = torch.arange(num_pages, device=device, dtype=torch.int32).reshape(B, ctx_pages).contiguous()
    # Expand per-request lengths into per-row cache_lengths
    req_lens = torch.randint(1024, ctx_pages * page_size, (B,), device=device, dtype=torch.int32)
    lengths = torch.cat([req_lens[i].expand(widths[i]) for i in range(B)]).contiguous()
    active = torch.tensor([ctx_pages * page_size], device=device, dtype=torch.int32)
    qsl = torch.tensor([0] + list(torch.tensor(widths).cumsum(0).tolist()), device=device, dtype=torch.int32)

    out_a, val_a = _run_mq(q, qs, w, k_cache, pt, lengths, active, qsl, 2, B, q_tile=6, ctas=2)
    out_r, val_r = _run_mq(q, qs, w, k_cache, pt, lengths, active, qsl, 2, B, q_tile=8, ctas=1)
    torch.cuda.synchronize()
    assert torch.equal(val_a.sort(dim=1, descending=True).values, val_r.sort(dim=1, descending=True).values)

    # 2. Prefill q_tile=11, ctas=1 vs q_tile=8, ctas=1 (single request, M=121)
    M_pf = 121
    q_pf = torch.randint(0, 256, (M_pf, heads, 64), device=device, dtype=torch.uint8)
    qs_pf = torch.full((M_pf, heads, 4), 127, device=device, dtype=torch.uint8)
    w_pf = (torch.rand((M_pf, heads), device=device, dtype=torch.float32) * 0.5 + 0.1).to(torch.bfloat16)
    pt_pf = torch.arange(ctx_pages, device=device, dtype=torch.int32).unsqueeze(0).contiguous()
    len_pf = torch.full((M_pf,), ctx_pages * page_size, device=device, dtype=torch.int32)
    qsl_pf = torch.tensor([0, M_pf], device=device, dtype=torch.int32)

    out_11, val_11 = _run_mq(q_pf, qs_pf, w_pf, k_cache, pt_pf, len_pf, active, qsl_pf, 0, 1, q_tile=11, ctas=1)
    out_8, val_8 = _run_mq(q_pf, qs_pf, w_pf, k_cache, pt_pf, len_pf, active, qsl_pf, 0, 1, q_tile=8, ctas=1)
    torch.cuda.synchronize()
    assert torch.equal(val_11.sort(dim=1, descending=True).values, val_8.sort(dim=1, descending=True).values)


@torch.inference_mode()
def test_mla_prefill_mg_fused_q_angles_and_pdl_coherent_loads(monkeypatch):
    device = require_b12x()
    monkeypatch.setenv("B12X_MLA_PREFILL_PDL", "1")
    import b12x.attention.compressed_sparse_mla as mla
    from b12x.attention._shared.mla.prefill_mg import MLA_PREFILL_MG_SUPPORTS_Q_ANGLES
    from b12x.preparation import PreparationSession, PreparedCall

    assert MLA_PREFILL_MG_SUPPORTS_Q_ANGLES is True
    assert mla.MLA_PREFILL_MG_SUPPORTS_Q_ANGLES is True

    def apply_ref_rope_bf16_fma(q, angles):
        out = q.clone()
        c = angles[:, :32].unsqueeze(1)
        s = angles[:, 32:].unsqueeze(1)
        rope = q[:, :, 448:].float()
        a = rope[:, :, 0::2]
        b = rope[:, :, 1::2]
        oa = torch.addcmul(-(b * s), a, c)
        ob = torch.addcmul(b * c, a, s)
        out[:, :, 448:] = torch.stack([oa, ob], dim=-1).reshape(q.shape[0], q.shape[1], 64).to(torch.bfloat16)
        return out

    torch.manual_seed(42)
    T, H, D = 256, 64, 512
    PBS = 64
    K_SWA, K_IDX = 128, 256
    num_swa_blocks, num_idx_blocks = 8, 16

    q_raw = torch.randn(T, H, D, device=device, dtype=torch.bfloat16) * 0.25
    swa_3d = torch.randint(0, 120, (num_swa_blocks, PBS, 528), device=device, dtype=torch.uint8)
    swa_3d[:, :, 512:528] = 124
    swa_cache = swa_3d.reshape(num_swa_blocks, PBS * 528).contiguous()
    idx_3d = torch.randint(0, 120, (num_idx_blocks, PBS, 288), device=device, dtype=torch.uint8)
    idx_3d[:, :, 256:288] = 0x38
    idx_cache = idx_3d.reshape(num_idx_blocks, PBS * 288).contiguous()

    swa_indices = torch.randint(0, num_swa_blocks * PBS, (T, K_SWA), device=device, dtype=torch.int32)
    swa_lengths = torch.full((T,), K_SWA, device=device, dtype=torch.int32)
    swa_lengths[0] = 0  # active_main_tiles == 0 with extra active (PDL coherent_loads path!)
    swa_lengths[1] = 0  # both empty

    idx_indices = torch.randint(0, num_idx_blocks * PBS, (T, K_IDX), device=device, dtype=torch.int32)
    idx_lengths = torch.full((T,), K_IDX, device=device, dtype=torch.int32)
    idx_lengths[1] = 0
    idx_lengths[2] = 0  # SWA only
    page_table = torch.arange(num_idx_blocks, device=device, dtype=torch.int32).unsqueeze(0).expand(T, num_idx_blocks).contiguous()

    theta = torch.randn(T, 32, device=device, dtype=torch.float32)
    angles = torch.cat([torch.cos(theta), torch.sin(theta)], dim=-1).contiguous()
    q_rot = apply_ref_rope_bf16_fma(q_raw, angles)
    sink = torch.zeros(H, device=device, dtype=torch.float32)
    out_ref = torch.empty((T, H, 512), device=device, dtype=torch.bfloat16)
    out_fus = torch.empty((T, H, 512), device=device, dtype=torch.bfloat16)
    sm_scale = 1.0 / (512 ** 0.5)

    caps = mla.Caps(
        device=device,
        num_q_heads=H,
        max_q_rows=T,
        max_width=K_SWA + K_IDX,
        swa_width=K_SWA,
        indexed_width=K_IDX,
        max_page_table_width=page_table.shape[1],
        swa_page_size=PBS,
        indexed_page_size=PBS,
        cache_format="deepseek_v41",
        mode="extend",
        compute_mode="bf16",
    )
    plan_ref = mla.plan(
        caps,
        invocation=mla.invocation_from_tensors(
            q=q_rot, swa_k_cache=swa_cache, indexed_k_cache=idx_cache, attn_sink=sink,
            out=out_ref, q_angles_present=False,
        ),
    )
    plan_fus = mla.plan(
        caps,
        invocation=mla.invocation_from_tensors(
            q=q_raw, swa_k_cache=swa_cache, indexed_k_cache=idx_cache, attn_sink=sink,
            out=out_fus, q_angles_present=True,
        ),
    )

    scratches, states = {}, {}

    def _alloc(st):
        specs = st.scratch_specs()
        if len(specs) == 1:
            return torch.empty(specs[0].nbytes, dtype=torch.uint8, device=device)
        return {s.name: torch.empty(s.nbytes, dtype=torch.uint8, device=device) for s in specs}

    def _prep(key, q_in, out_in, use_angles):
        def _fn(st):
            states[key] = st
            sc = _alloc(st)
            scratches[key] = sc
            kw = dict(
                scratch=sc, q=q_in, swa_indices=swa_indices, swa_lengths=swa_lengths,
                indexed_indices=idx_indices, indexed_lengths=idx_lengths,
                indexed_page_table=page_table,
            )
            if use_angles:
                kw["q_angles"] = angles
            b = st.bind_for_preparation(**kw)
            run_kw = {"q_angles": angles} if use_angles else {}
            return PreparedCall(
                run=lambda: st.run(
                    b, swa_k_cache=swa_cache, indexed_k_cache=idx_cache,
                    attn_sink=sink, sm_scale=sm_scale, out=out_in, **run_kw,
                )
            )
        return _fn

    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        session.prepare(
            (
                plan_ref.request(name="mla-ref", prepare_call=_prep("ref", q_rot, out_ref, False)),
                plan_fus.request(name="mla-fus", prepare_call=_prep("fus", q_raw, out_fus, True)),
            )
        )
        session.freeze()

        assert states["ref"].uses_q_angles is False
        assert states["fus"].uses_q_angles is True

        b_ref = mla.bind(
            plan_ref, scratch=scratches["ref"], q=q_rot,
            swa_indices=swa_indices, swa_lengths=swa_lengths,
            indexed_indices=idx_indices, indexed_lengths=idx_lengths,
            indexed_page_table=page_table,
        )
        b_fus = mla.bind(
            plan_fus, scratch=scratches["fus"], q=q_raw,
            swa_indices=swa_indices, swa_lengths=swa_lengths,
            indexed_indices=idx_indices, indexed_lengths=idx_lengths,
            indexed_page_table=page_table, q_angles=angles,
        )
        mla.run(
            binding=b_ref, swa_k_cache=swa_cache, indexed_k_cache=idx_cache,
            attn_sink=sink, sm_scale=sm_scale, out=out_ref,
        )
        mla.run(
            binding=b_fus, swa_k_cache=swa_cache, indexed_k_cache=idx_cache,
            attn_sink=sink, sm_scale=sm_scale, out=out_fus, q_angles=angles,
        )
        assert torch.equal(out_ref, out_fus)

        out_graph = torch.empty_like(out_fus)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            mla.run(
                binding=b_fus, swa_k_cache=swa_cache, indexed_k_cache=idx_cache,
                attn_sink=sink, sm_scale=sm_scale, out=out_graph, q_angles=angles,
            )
        out_graph.zero_()
        g.replay()
        assert torch.equal(out_ref, out_graph)
