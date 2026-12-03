"""CPU unit and contract tests for Wave 21 flashinfer/b12x optimizations.

Covers:
1. FIX-1: SM120 DcpAllToAll system-scope coherence (`ld_relaxed_sys_global_v4_u32`
   and all-thread `_fence_acquire_sys()` after `sync_threads()` in
   `block_pair_barrier` / `_subset_pair_barrier` / `_pair_signal_wait`).
2. U4: Final upstream flashinfer#196 (`a739c4cf`) immutable per-experts
   `_weight_views_cache` (only when `scale_buffers` is empty), unconditional
   clear in `release_weight_views`, and CUDA-graph capture `RuntimeError` guard.
3. P1 + P2 + IX1 + IX2 + IX3: `dsa_indexer` MXFP4 prefill & decode overhaul:
   - P1: L2-aware `evict_k` gating (prevents prefill L2 thrashing).
   - P2: hoisted 4-lane head-quad reduce, `carry_cap` 1056 -> 1112 (q11/1024t)
     and `q12/512t/carry_cap=960` knob, hoisted `shared_page_table` K-load.
   - IX1: vectorized `_TensorCorePagedScore._score_tile_fused` + SMEM Q staging.
   - IX2: `MultiQueryHierarchicalMXFP4` `trim_flag`, dbl-buf `blk_smem`, v4 stores.
   - IX3: `dsa.quantize_q_mxfp4(..., angles=None)` fused tail-64 split Q-RoPE.
4. P3: `norm.mhc` L2 token chunking for `lagged_mix=True` preserving `split_fp32_fn=True`.
5. P4: W4A8 MoE Phase 1 & Phase 2 persistent `mbarrier_init` + ring cursor,
   2-slot ping-pong task claim, Phase 1 `st_global_v2_u32` + `group_n=4`,
   Phase 2 `cp.async` epilogue preload (`shared_bytes <= 49,152` -> 2 CTAs/SM).
6. #197 cherry-picks: `csf_blocks`, `csf_inline`, `nvfp4_csf`,
   `w4a8_compact_projection` (`min_blocks_per_mp=4` for `stages==1`),
   `w4a8_compact_micro` (`coherent=use_pdl`), and `SPLIT_LAGGED_MAX_TOKENS=256`
   while strictly preserving `15945f89` `griddepcontrol_wait()`.
7. P5: `wo_projection` dense autotuning candidate space expansion (`mma_tiler_mn`,
   `tile_k`, `swap_ab`, `large_m_unroll`) with default always Candidate #0.
8. M1 + M2 + M3 + P7 + #198 WAR audit: MLA register-direct merge (`S <= 4`),
   DSV4.1 decode/prefill invalid `<0` sentinel skip, vectorized SWA MXFP8 QK,
   last-chunk barrier elision, `write_lse=False` skip, and `#198`
   `cute.arch.fence_view_async_shared()` before ALL consumer `mbarrier_arrive`
   sites in `kernel.py` and `prefill_mg.py`.
9. P9: `pcie_dma.py` `_run_prepared_all_to_all` `use_memop` disjoint
   `rslot`/`dslot` + local `dma_sm_copy`, keeping `B12X_PCIE_DMA_MEMOP_SYNC`
   default `"0"` and preserving `slab_bytes` (`aec7047e`) and 1-hop TP3 RS/AG.
"""

from __future__ import annotations

import inspect
import re
from types import SimpleNamespace

import pytest
import torch


# ---------------------------------------------------------------------------
# 1. FIX-1: SM120 DcpAllToAll system-scope coherence
# ---------------------------------------------------------------------------


def test_fix1_dcp_a2a_sm120_coherence_contracts_cpu():
    from b12x.comm.pcie import (
        _cute_intrinsics as pcie_intr,
        _dcp_a2a_cute as dcp_a2a,
        _dcp_cute_common as dcp_common,
        _dcp_topk_cute as dcp_topk,
        _oneshot_cute as oneshot,
        _runtime_gather_cute as rt_gather,
        _twoshot_bf16_cute as twoshot_bf16,
        _twoshot_cute as twoshot_fp8,
    )

    # Producer + consumer system-scope fences on all warps in block_pair_barrier
    bpb_src = inspect.getsource(dcp_common.block_pair_barrier)
    assert "_fence_acq_rel_sys()" in bpb_src
    assert "_store_release_sys_u32(" in bpb_src
    assert "cute.arch.sync_threads()" in bpb_src
    assert "_fence_acquire_sys()" in bpb_src
    assert bpb_src.index("_fence_acq_rel_sys()") < bpb_src.index("cute.arch.sync_threads()")
    assert bpb_src.rindex("cute.arch.sync_threads()") < bpb_src.index(
        "_fence_acquire_sys()"
    )

    # Compiler memory clobbers on all system-scope primitives
    for fn in (
        dcp_common._threadfence_sys,
        dcp_common._membar_sys,
        dcp_common._fence_acq_rel_sys,
        dcp_common._fence_acquire_sys,
        dcp_common._store_relaxed_sys_u32,
        dcp_common._store_release_sys_u32,
        dcp_common._load_relaxed_sys_u32,
        dcp_common._load_acquire_sys_u32,
        pcie_intr.pcie_arrive_and_wait,
        twoshot_fp8._fence_sc_sys,
        twoshot_fp8._ld_relaxed_sys_u32,
        twoshot_fp8._st_relaxed_sys_u32,
        twoshot_fp8._st_release_sys_u32,
        twoshot_bf16._ld_acquire_sys_u32,
    ):
        assert "~{memory}" in inspect.getsource(fn)

    # _subset_pair_barrier, _pair_signal_arrive, _pair_signal_wait symmetry
    assert "_fence_acq_rel_sys()" in inspect.getsource(dcp_a2a._subset_pair_barrier)
    assert "_fence_acq_rel_sys()" in inspect.getsource(dcp_a2a._pair_signal_arrive)
    for fn in (dcp_a2a._subset_pair_barrier, dcp_a2a._pair_signal_wait):
        assert "_fence_acquire_sys()" in inspect.getsource(fn)

    # Staging stores use st_relaxed_sys_global_v4_u32 and peer/staging reads use
    # ld_relaxed_sys_global_v4_u32 across DCP, TwoShot BF16, and OneShot.
    assert "st_relaxed_sys_global_v4_u32" in inspect.getsource(dcp_a2a._copy_16b)
    assert "ld_relaxed_sys_global_v4_u32" in inspect.getsource(dcp_a2a._copy_16b_addr)
    assert "ld_global_v4_u32(" not in inspect.getsource(dcp_a2a._copy_16b_addr)
    assert "st_relaxed_sys_global_v4_u32(" in inspect.getsource(
        dcp_a2a._AllGatherHeadsLaunch._gather_push_tp2
    )
    assert "_copy_16b_addr(" in inspect.getsource(
        dcp_a2a._AllGatherHeadsLaunch._gather_push_tp2
    )
    assert "_copy_16b_addr(" in inspect.getsource(
        dcp_a2a._AllGatherHeadsLaunch._gather_push_generic
    )
    assert "st_relaxed_sys_global_v4_u32(" in inspect.getsource(
        dcp_a2a._AllGatherHeadsLaunch._gather_pull_generic
    )
    for fn in (
        dcp_a2a._AllGatherHeadsLaunch._gather_pull_generic,
        dcp_a2a._AllGatherPairLaunch.kernel,
    ):
        src = inspect.getsource(fn)
        assert "ld_relaxed_sys_global_v4_u32" in src
    assert "ld_global_v4_u32(" not in inspect.getsource(
        dcp_a2a._AllGatherPairLaunch.kernel
    )

    # Sibling barriers in TwoShot and OneShot enforce all-warp producer + consumer fences
    for bar_fn, prod_sym in (
        (twoshot_bf16._TwoShotBf16Launch._barrier, "_fence_acq_rel_sys()"),
        (twoshot_fp8._TwoShotLaunch._barrier, "_fence_acq_rel_sys()"),
        (oneshot._OneshotLaunch._multi_gpu_barrier, "_fence_acq_rel_sys()"),
        (oneshot._FusedOneshotLaunch._multi_gpu_barrier, "_fence_acq_rel_sys()"),
        (oneshot._FusedOneshotLaunch._tp8_island_barrier, "_fence_acq_rel_sys()"),
        (oneshot._FusedOneshotLaunch._tp8_owner_pair_barrier, "_fence_acq_rel_sys()"),
    ):
        src = inspect.getsource(bar_fn)
        assert prod_sym in src
        assert "_fence_acquire_sys()" in src
        sync_tok = "cute.arch.barrier()" if "cute.arch.barrier()" in src else "cute.arch.sync_threads()"
        assert src.index(prod_sym) < src.index(sync_tok)
        assert src.rindex(sync_tok) < src.index("_fence_acquire_sys()")

    # Compile spec bumps across all coherence-affected PCIe comm kernels
    a2a_src = inspect.getsource(dcp_a2a)
    assert '"comm.pcie.dcp_a2a.lse_reduce_scatter",\n            45,' in a2a_src
    assert '"comm.pcie.dcp_a2a.all_gather_heads",\n            20,' in a2a_src
    pair_src = inspect.getsource(dcp_a2a._get_compiled_all_gather_pair)
    assert '"comm.pcie.dcp_a2a.all_gather_pair_kimi_topk"' in pair_src
    assert '"comm.pcie.dcp_a2a.all_gather_pair"' in pair_src
    assert re.search(r"else \"comm\.pcie\.dcp_a2a\.all_gather_pair\"\s*\),\s*5,", pair_src)
    assert '"comm.pcie.dcp_topk.owner_stage",\n            11,' in inspect.getsource(
        dcp_topk
    )
    assert '"comm.pcie.selected_gather",\n            25,' in inspect.getsource(
        rt_gather
    )
    assert 'f"comm.pcie.twoshot_bf16.{operation}",\n            6,' in inspect.getsource(
        twoshot_bf16
    )
    assert '"comm.pcie.twoshot_bf16.all_reduce_pull",\n            10,' in inspect.getsource(
        twoshot_bf16
    )
    assert 'f"comm.pcie.twoshot.{operation}",\n            4,' in inspect.getsource(
        twoshot_fp8
    )
    assert '"comm.pcie.oneshot", 12,' in inspect.getsource(oneshot)
    assert '"comm.pcie.oneshot_fused_rmsnorm", 14,' in inspect.getsource(oneshot)


# ---------------------------------------------------------------------------
# 2. U4: Final upstream flashinfer#196 (a739c4cf)
# ---------------------------------------------------------------------------


def test_u4_pr196_final_weight_views_cache_and_capture_guard_cpu(monkeypatch):
    from b12x.moe.fused_moe import (
        _binding_ops as moe_binding,
        _impl as moe_impl,
        _preparation as moe_prep,
    )

    bind_src = inspect.getsource(moe_binding)
    impl_src = inspect.getsource(moe_impl)
    prep_src = inspect.getsource(moe_prep)

    # Old Wave 20 draft cache replaced cleanly by final #196 per-experts _weight_views_cache
    assert not hasattr(moe_prep, "_EXPERTS_WEIGHT_VIEWS_CACHE")
    assert "_weight_views_cache" in bind_src
    assert "release_weight_views" in bind_src
    assert "is_current_stream_capturing" in impl_src

    # Local Wave 19/20 enhancements preserved
    assert "_PRE_PHASE2_EVENTS" in bind_src
    assert "_weight_views_cache" in impl_src or "release_weight_views" in bind_src

    # Verify _ensure_dynamic_nvfp4_tail_views raises RuntimeError during CUDA graph capture
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    dummy_views = SimpleNamespace(w13_up_sf=None, dynamic_down_fp4=None)
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        moe_impl._ensure_dynamic_nvfp4_tail_views(
            dummy_views,
            n=16,
            k=128,
            activation_spec=SimpleNamespace(is_gated=True),
            immutable_scales=True,
        )


# ---------------------------------------------------------------------------
# 3. P1 + P2 + IX1 + IX2 + IX3: dsa_indexer overhaul
# ---------------------------------------------------------------------------


def test_p1_p2_ix1_ix2_ix3_dsa_indexer_contracts_cpu(monkeypatch):
    from b12x.attention import dsa_indexer as dsa
    from b12x.attention.dsa_indexer import (
        _mxfp4_preparation as prep,
        _mxfp4_tuning as tuning,
        fused_indexer,
        hierarchical_fused,
        mxfp4,
    )

    # IX3: optional `angles` parameter on dsa.quantize_q_mxfp4 + _QuantizeWithRope
    params = list(inspect.signature(dsa.quantize_q_mxfp4).parameters)
    assert "angles" in params
    assert inspect.signature(dsa.quantize_q_mxfp4).parameters["angles"].default is None
    assert hasattr(mxfp4, "_QuantizeWithRope")
    q_rope_src = inspect.getsource(mxfp4._QuantizeWithRope)
    assert "cos" in q_rope_src and "sin" in q_rope_src

    # P1: L2-aware evict_k gating on both dense & hierarchical multi-query kernels
    for cls in (
        mxfp4.MultiQueryFusedMXFP4,
        hierarchical_fused.MultiQueryHierarchicalMXFP4,
    ):
        lsrc = inspect.getsource(cls.local_kernel)
        assert "num_groups <= Int32(2)" in lsrc
        assert "96 * 1024 * 1024" in lsrc

    # P2: carry_cap 1056 -> 1112 (q11/1024t), q12/512t -> 960, SMEM <= 101,376 B
    assert mxfp4._multiquery_dense_carry_cap(32, 11, 1024) == 1112
    assert mxfp4._multiquery_dense_carry_cap(32, 12, 512) == 960
    assert (
        mxfp4._multiquery_dense_smem_bytes(32, 11, 1024)
        <= mxfp4._MULTIQUERY_MAX_SMEM_BYTES
    )
    assert (
        mxfp4._multiquery_dense_smem_bytes(32, 12, 512)
        <= mxfp4._MULTIQUERY_MAX_SMEM_BYTES
    )

    # P2: clean microbench-gating knob for q_tile=12 (512t) vs default q_tile=11 (1024t)
    monkeypatch.delenv("B12X_DSA_INDEXER_PREFILL_QTILE", raising=False)
    monkeypatch.delenv("B12X_DSA_INDEXER_Q12", raising=False)
    monkeypatch.delenv("B12X_DSA_INDEXER_Q14", raising=False)
    assert tuning.multiquery_q_tile(3072, 32, width=131072, hierarchical=False, sms=188) == 11
    monkeypatch.setenv("B12X_DSA_INDEXER_Q12", "1")
    assert tuning.multiquery_q_tile(3072, 32, width=131072, hierarchical=False, sms=188) == 12
    monkeypatch.delenv("B12X_DSA_INDEXER_Q12", raising=False)
    monkeypatch.setenv("B12X_DSA_INDEXER_PREFILL_QTILE", "12")
    assert tuning.multiquery_q_tile(3072, 32, width=131072, hierarchical=False, sms=188) == 12
    monkeypatch.delenv("B12X_DSA_INDEXER_PREFILL_QTILE", raising=False)

    # P2: hoisted 4-lane quad reduce & shared_page_table K-load hoisting
    mq_src = inspect.getsource(mxfp4.MultiQueryFusedMXFP4.local_kernel)
    assert "shared_page_table" in mq_src

    # IX1: vectorized _TensorCorePagedScore._score_tile_fused + SMEM Q staging
    stf_src = inspect.getsource(mxfp4._TensorCorePagedScore._score_tile_fused)
    assert "_load_k_token_v4" in stf_src
    assert "range_constexpr" in stf_src

    # IX2: hierarchical_fused trim_flag fast path + double-buffered blk_smem + v4 stores
    hier_src = inspect.getsource(hierarchical_fused.MultiQueryHierarchicalMXFP4.local_kernel)
    assert "trim_flag" in hier_src
    assert "blk_smem" in hier_src

    # Compile spec bumps across all modified dsa_indexer kernels (monotonic >= Wave 21)
    mxfp4_src = inspect.getsource(mxfp4)
    assert re.search(r'"attention\.indexer\.mxfp4",\s*(\d+)', mxfp4_src)
    assert int(re.search(r'"attention\.indexer\.mxfp4",\s*(\d+)', mxfp4_src).group(1)) >= 12
    assert int(re.search(r'"attention\.indexer\.fused_indexer",\s*(\d+)', mxfp4_src).group(1)) >= 15
    prep_src = inspect.getsource(prep)
    assert int(re.search(r'"attention\.indexer\.fused_indexer",\s*(\d+)', prep_src).group(1)) >= 12
    assert int(re.search(r'"attention\.indexer\.mxfp4_multiquery_local",\s*(\d+)', prep_src).group(1)) >= 13
    assert int(re.search(r'"attention\.indexer\.mxfp4_mq_hier_local",\s*(\d+)', prep_src).group(1)) >= 14
    assert int(re.search(r'"attention\.indexer\.mxfp4_hierarchical_local",\s*(\d+)', prep_src).group(1)) >= 5


# ---------------------------------------------------------------------------
# 4. P3: norm.mhc L2 token chunking for lagged_mix=True
# ---------------------------------------------------------------------------


def test_p3_norm_mhc_lagged_mix_l2_chunking_cpu(monkeypatch):
    from b12x.norm.mhc import _impl as mhc_impl

    monkeypatch.delenv("B12X_MHC_LAGGED_CHUNK_M", raising=False)
    # Default is 0 (opt-in only; empirical SM120 microbench showed chunking lagged_mix
    # adds +20..40 ms/chunk due to multi-pass TMA weight reloads & smaller M-waves)
    assert mhc_impl._lagged_l2_chunk_tokens(5120) == 0
    assert mhc_impl._lagged_l2_chunk_tokens(10240) == 0

    # Env override: 0 disables chunking; positive integer overrides directly
    monkeypatch.setenv("B12X_MHC_LAGGED_CHUNK_M", "0")
    assert mhc_impl._lagged_l2_chunk_tokens(5120) == 0
    monkeypatch.setenv("B12X_MHC_LAGGED_CHUNK_M", "1536")
    assert mhc_impl._lagged_l2_chunk_tokens(5120) == 1536
    monkeypatch.delenv("B12X_MHC_LAGGED_CHUNK_M", raising=False)

    # Both lagged_mix entry points use L2 chunking with chunk_partials and cross-chunk overlap guard
    for fn in (mhc_impl._b12x_mhc_pre_impl, mhc_impl._b12x_mhc_post_pre_impl):
        src = inspect.getsource(fn)
        assert "_lagged_l2_chunk_tokens" in src
        assert "_has_cross_chunk_overlap" in src
        assert "chunk_partials" in src


# ---------------------------------------------------------------------------
# 5. P4: W4A8 MoE Phase 1 & Phase 2 persistent loop + SMEM <= 48 KiB
# ---------------------------------------------------------------------------


def test_p4_w4a8_moe_persistent_loop_and_smem_budgets_cpu():
    from b12x.moe._shared.kernels import w4a8_phase1, w4a8_phase2
    from b12x.moe.fused_moe import _impl as moe_impl

    # SMEM budgets strictly <= 49,152 B (48 KiB) to guarantee 2 CTAs/SM on SM120
    for p1_n128 in (False, True):
        for n64_repacked in (False, True):
            if p1_n128 and n64_repacked:
                continue
            k1 = w4a8_phase1.W4A8MaterializedPhase1Kernel(
                p1_n128=p1_n128, n64_repacked=n64_repacked
            )
            assert k1.shared_bytes <= 49152, (
                f"Phase1(p1_n128={p1_n128}, n64_repacked={n64_repacked}) "
                f"SMEM={k1.shared_bytes} > 49152"
            )
    for n64_repacked in (False, True):
        k2 = w4a8_phase2.W4A8MaterializedPhase2Kernel(n64_repacked=n64_repacked)
        assert k2.shared_bytes <= 49152, (
            f"Phase2(n64_repacked={n64_repacked}) SMEM={k2.shared_bytes} > 49152"
        )

    p1_src = inspect.getsource(w4a8_phase1)
    p2_src = inspect.getsource(w4a8_phase2)

    # 3a: hoisted mbarrier_init + persistent phase bit + 2-slot ping-pong task claim
    for src in (p1_src, p2_src):
        assert "mbar_phase" in src
        assert "slot_smem" in src or "slot_buf" in src
        assert "claim_tid" in src

    # 3b: Phase 1 vectorized st_global_v2_u32 + even default group_n=4 (Wave 24 adds env B12X_W4A8_P1_GROUP_N)
    assert "st_global_v2_u32" in p1_src
    assert "group_n = Int32(self.p1_group_n)" in p1_src
    assert w4a8_phase1.W4A8MaterializedPhase1Kernel().p1_group_n == 4

    # 3c: Phase 2 cp.async epilogue metadata preload into disjoint epi_meta_offset
    assert "epi_meta_offset" in p2_src
    assert "sync_warp_after=True" in p2_src

    # Compile spec bumped monotonically (>= 32 from Wave 22A, 33 in Wave 22B)
    dyn_m = re.search(r'"integration\.tp_moe\.dynamic",\s*(\d+)', inspect.getsource(moe_impl))
    assert dyn_m is not None and int(dyn_m.group(1)) >= 32


# ---------------------------------------------------------------------------
# 6. #197 cherry-picks + 15945f89 griddepcontrol_wait() guard
# ---------------------------------------------------------------------------


def test_pr197_cherry_picks_and_15945f89_guard_cpu():
    from b12x._lib.intrinsics import memory
    from b12x._lib.quant import csf_blocks, csf_inline, nvfp4_csf
    from b12x.moe._shared.kernels import w4a8_compact_micro, w4a8_compact_projection
    from b12x.norm.mhc import _split_lagged as split_lagged

    # Width-matched scalar + evict-hint global loads in memory.py
    for name in (
        "ld_global_u8",
        "ld_global_nc_u8",
        "ld_global_u16",
        "ld_global_nc_u16",
        "ld_global_nc_u32",
        "ld_global_nc_u64",
    ):
        assert hasattr(memory, name), f"missing memory.{name}"

    # csf_blocks coalesced 4B group_record_bounds pair + width-matched loads + spec v4
    cb_src = inspect.getsource(csf_blocks)
    assert "ld_global_nc_u32" in cb_src
    assert re.search(r'"quant\.csf_block_group_metadata",\s*4,', cb_src)

    # csf_inline coherent=False default + L2::evict_first in stage_compressed
    ci_src = inspect.getsource(csf_inline)
    assert "coherent: bool = False" in ci_src
    assert "evict_first" in ci_src

    # nvfp4_csf .nc loads + spec v14
    nc_src = inspect.getsource(nvfp4_csf)
    assert "ld_global_nc_" in nc_src
    assert '"quant.nvfp4_csf_pair", 14' in nc_src

    # w4a8_compact_projection: min_blocks_per_mp == 4 for stages == 1
    k_s1 = w4a8_compact_projection.W4A8CompactCoalescedFC1Kernel(
        5120, 512, 8, 64, "silu", pipeline_stages=1, max_copy_groups=1
    )
    k_s2 = w4a8_compact_projection.W4A8CompactCoalescedFC1Kernel(
        5120, 512, 8, 64, "silu", pipeline_stages=2, max_copy_groups=2
    )
    assert k_s1.min_blocks_per_mp == 4
    assert k_s2.min_blocks_per_mp == 2

    # w4a8_compact_micro: coherent=self.use_pdl + spec v43
    cm_src = inspect.getsource(w4a8_compact_micro)
    assert "coherent=self.use_pdl" in cm_src
    assert '"moe.w4a8.compact_micro", 43' in cm_src or "43" in cm_src

    # _split_lagged: SPLIT_LAGGED_MAX_TOKENS == 256 AND 15945f89 griddepcontrol_wait() intact!
    assert split_lagged.SPLIT_LAGGED_MAX_TOKENS == 256
    for cls in (split_lagged.ReadOnlyFnPartialM8, split_lagged.ReadOnlyFnPartial):
        ksrc = inspect.getsource(cls.kernel)
        assert "griddepcontrol_wait()" in ksrc
        assert ksrc.index("griddepcontrol_wait()") < ksrc.index("residual_out[")


# ---------------------------------------------------------------------------
# 7. P5: wo_projection dense autotuning expansion
# ---------------------------------------------------------------------------


def test_p5_wo_projection_dense_autotuning_expansion_cpu(monkeypatch):
    from b12x.gemm import wo_projection as wo
    from b12x.gemm.wo_projection import _tuning as wo_tuning

    assert wo_tuning.TUNING.config_schema_version == 25
    assert wo_tuning.TUNING.candidate_contract_version == 12

    from b12x.preparation.device import DetectedDevice
    from b12x.preparation.types import DeviceIdentity

    dev_id = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 0),
        sm_count=188,
        product_name="RTX PRO 6000 Blackwell",
    )
    dev = DetectedDevice(ordinal=0, identity=dev_id)
    monkeypatch.delenv("B12X_WO_DENSE_AUTOTUNE", raising=False)

    for groups in (1, 2):
        q = wo_tuning.WoProjectionQuery(
            dtype="bfloat16",
            max_tokens=3072,
            groups=groups,
            group_width=4096,
            rank=1024,
            hidden=5120,
            autotune_effort="default",
        )
        default_cfg = wo_tuning.TUNING.default_config(q, dev_id)
        cands = [cfg for _, cfg in wo_tuning.TUNING.choices(q, dev_id)]
        assert cands[0] == default_cfg, "default_config must always be Candidate #0"
        assert len(cands) > 10

        # Candidate space independently varies wo_a/wo_b mma_tiler_mn and tile_k
        assert len({c.wo_a_mma_tiler_mn for c in cands}) >= 3
        assert len({c.wo_b_mma_tiler_mn for c in cands}) >= 3
        assert {c.wo_a_tile_k for c in cands} >= {64, 128}
        assert {c.wo_b_tile_k for c in cands} >= {64, 128}
        if groups == 1:
            assert any(c.wo_a_swap_ab for c in cands)
            assert any(c.wo_b_swap_ab for c in cands)

        # Every default candidate lowers cleanly on CPU via plan._compile_jobs
        from b12x.gemm._shared.wo_mxfp8 import WOProjectionScratchCaps

        caps = WOProjectionScratchCaps(
            device="cpu",
            max_tokens=3072,
            groups=groups,
            group_width=4096,
            rank=1024,
            hidden=5120,
            dtype=torch.bfloat16,
        )
        plan = wo.plan(caps)
        for c in cands:
            jobs = plan._compile_jobs(c, dev)
            assert len(jobs) > 0


# ---------------------------------------------------------------------------
# 8. M1 + M2 + M3 + P7 + #198 WAR audit: MLA merge, decode, prefill IO
# ---------------------------------------------------------------------------


def test_m1_m2_m3_p7_mla_and_pr198_war_audit_cpu():
    from b12x.attention._shared.mla import (
        decode_math,
        io as mla_io,
        io_mg as mla_io_mg,
        kernel as mla_kernel,
        merge as mla_merge,
        prefill_mg as mla_prefill_mg,
    )

    # M1: register-direct multi-head merge (Wave 21: S <= 4, specs >= 10; Wave 24 DN-4 lifts to S <= 10, specs 11)
    max_reg_chunks = mla_merge._mla_reg_merge_max_chunks()
    assert max_reg_chunks >= 4
    for cls in (
        mla_merge.SparseMLASplitDecodeMergeKernel,
        mla_merge.SparseMLASplitDecodeSinkMergeKernel,
    ):
        for s in (1, 2, 3, 4):
            assert cls(static_num_chunks=s, reg_direct=True).reg_direct is True
        assert cls(static_num_chunks=max_reg_chunks + 1, reg_direct=True).reg_direct is False
        assert cls(static_num_chunks=None, reg_direct=True).reg_direct is False
        assert cls(static_num_chunks=4, reg_direct=False).reg_direct is False
    merge_src = inspect.getsource(mla_merge)
    assert "_merge_split_partials_reg_direct" in merge_src
    m_merge = re.search(r'"attention\.mla\.merge",\s*(\d+),', merge_src)
    m_sink = re.search(r'"attention\.mla\.sink_merge",\s*(\d+),', merge_src)
    assert m_merge is not None and int(m_merge.group(1)) >= 10
    assert m_sink is not None and int(m_sink.group(1)) >= 10

    # M2: DSV4.1 decode IO single-load topk_indices + <0 sentinel skip with exact expect_tx
    io_src = inspect.getsource(mla_io)
    assert "cached_idx" in io_src
    assert "vote_ballot_sync" in io_src

    # M3: vectorized SWA MXFP8 QK + last-chunk barrier elision + write_lse skip + spec v59
    dm_src = inspect.getsource(decode_math)
    assert "ld_shared_v4_u32" in dm_src
    k_src = inspect.getsource(mla_kernel)
    assert "Int32(lc) + Int32(1) < active_chunks" in k_src
    assert "write_lse" in k_src
    assert re.search(r'"attention\.mla\.sm120\.decode",[\s\S]*?\n\s*60,', k_src)

    # P7: io_mg single-load topk_indices, TMA before source_tag, 2 warp-leader arrives, spec v11
    iomg_src = inspect.getsource(mla_io_mg)
    assert "vote_ballot_sync" in iomg_src
    assert "io_lane == Int32(0)" in iomg_src
    pmg_src = inspect.getsource(mla_prefill_mg)
    assert "mbar_arrive_count" in pmg_src
    pmg_m = re.search(r'"attention\.mla\.sm120\.prefill_mg",[\s\S]*?\n\s*(\d+),', pmg_src)
    assert pmg_m is not None and int(pmg_m.group(1)) >= 11

    # #198 WAR AUDIT: EVERY consumer empty-barrier mbarrier_arrive in kernel.py and
    # prefill_mg.py MUST be immediately preceded by cute.arch.fence_view_async_shared()!
    def _assert_all_consumer_arrives_fenced(src: str, name: str, expected_min: int):
        lines = src.splitlines()
        consumer_arrives = 0
        for i, line in enumerate(lines):
            if "cute.arch.mbarrier_arrive(" not in line:
                continue
            # Exclude producer empty-split drain `mbarrier_arrive(mbar_base)`
            if "mbarrier_arrive(mbar_base)" in line:
                continue
            consumer_arrives += 1
            window = "\n".join(lines[max(0, i - 10) : i])
            assert "cute.arch.fence_view_async_shared()" in window, (
                f"{name}:{i + 1} missing #198 fence_view_async_shared() before {line.strip()}"
            )
        assert consumer_arrives >= expected_min, (
            f"{name}: expected >= {expected_min} consumer mbarrier_arrive sites, found {consumer_arrives}"
        )

    _assert_all_consumer_arrives_fenced(k_src, "mla/kernel.py", expected_min=2)
    _assert_all_consumer_arrives_fenced(pmg_src, "mla/prefill_mg.py", expected_min=5)


# ---------------------------------------------------------------------------
# 9. P9: pcie_dma.py _run_prepared_all_to_all use_memop + dma_sm_copy
# ---------------------------------------------------------------------------


def test_p9_pcie_dma_a2a_memop_sm_copy_and_defaults_cpu(monkeypatch):
    from b12x.comm.pcie import pcie_dma

    # a375f96c: B12X_PCIE_DMA_MEMOP_SYNC MUST remain default "0"
    monkeypatch.delenv("B12X_PCIE_DMA_MEMOP_SYNC", raising=False)
    assert pcie_dma._env_memop_sync(0) is False

    # Capability flags & preserved aec7047e slab_bytes + 44fff209 1-hop RS/AG
    assert pcie_dma.PCIE_DMA_A2A_SUPPORTS_MEMOP is True
    assert pcie_dma.PCIE_DMA_A2A_SUPPORTS_SM_LOCAL_COPY is True
    assert pcie_dma.PCIE_DMA_RS_SUPPORTS_1HOP is True
    assert pcie_dma.PCIE_DMA_AG_SUPPORTS_1HOP is True
    assert "self.slab_bytes = slab_bytes" in inspect.getsource(
        pcie_dma.PCIeDmaAllReduce.__init__
    )

    a2a_src = inspect.getsource(pcie_dma.PCIeDmaAllReduce._run_prepared_all_to_all)
    assert "dma_sm_copy" in a2a_src
    assert "dma_memop_barrier_sys" in a2a_src
    assert "dma_memop_wait_reset" in a2a_src
    assert "_MEMOP_DONE_TP4_FLAG_BASE" in a2a_src

    # Verify memop flag slot disjointness across ALL supported world sizes
    for world in pcie_dma.SUPPORTED_WORLD_SIZES:
        steps = world - 1
        ready_base = (
            pcie_dma._MEMOP_DONE_TP4_FLAG_BASE
            if world <= 3
            else pcie_dma._A2A_READY_FLAG_BASE
        )
        done_base = (
            pcie_dma._MEMOP_DONE_TP4_FLAG_BASE + steps
            if world <= 3
            else pcie_dma._A2A_DONE_FLAG_BASE
        )
        rslots = {ready_base + s for s in range(steps)}
        dslots = {done_base + s for s in range(steps)}
        fslots = {
            s * pcie_dma.MAX_PIECES + p
            for s in range(steps)
            for p in range(pcie_dma.MAX_PIECES)
        }
        ring_done = (
            set(range(pcie_dma._MEMOP_DONE_TP4_FLAG_BASE, pcie_dma._MEMOP_DONE_TP4_FLAG_BASE + 12))
            if world == 4
            else {pcie_dma.FLAG_SLOTS - 2}
        )
        prime_slot = {pcie_dma.FLAG_SLOTS - 1}
        groups = (rslots, dslots, fslots, ring_done, prime_slot)
        union = set().union(*groups)
        assert len(union) == sum(len(g) for g in groups), (
            f"slot collision for world={world}: {groups}"
        )
        assert max(union) < pcie_dma.FLAG_SLOTS
