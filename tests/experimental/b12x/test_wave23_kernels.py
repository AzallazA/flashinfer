"""CPU-only unit, contract, coherence, and bit-exactness tests for Wave 23 b12x kernels.

All tests run with CUDA_VISIBLE_DEVICES="" (zero GPU usage). Covers:
- U1: #176 SM120 PDL safety (_fused_tf32 has_side_effects=True v20, _has_cross_chunk_overlap, _oneshot use_pdl)
- U2: #187 tk=128 2-stage TMA prefill tiles in bf16_gemv (M>=24, N>=8192) preserving Wave 22A GEMV/hot-L2
- C1: comm/pcie/ double/triple fence cleanup preserving SM120 all-warp coherence + 11 spec bumps
- D2-A: gemm/_tuning.py evict_first=(False, True) when rhs_prefetch_ready=True (max_rows <= 128)
- D2-B: split_k_slices 5 & 8 + divisibility guard + occ=2 FP32 split-K (SMEM <= 49,664 B)
- D2-C: q_b MXFP8 (16, 64, 128) BF16 occ=2 + MXFP8MultiRowTCGemvKernel hoisted pstep=0 & early PDL launch_dependents
- P1: B12X_MHC_PREFILL_FUSE_PROJ default "0" (opt-in "1") + preserved B12X_MHC_SPLIT_FUSED_M18="0"
- P2: B12X_MLA_PREFILL_SWA32_PIPE default "0" + bit-exact warp-coalesced MXFP8 scale stores + #200 WAR fences + spec v13
- P3: B12X_W4A8_HOIST_SHIFTS default "0" + un-pruned route_planner="triton" at M>=4096 (B12X_MOE_ALLOW_TRITON_PLANNER_LARGE_M=1)
- P5: B12X_PCIE_DMA_COPY_MAX_GRID default 64 -> 128
- P7: Asymmetric CSF (Phase 2 csf_inline + external w1_blockscale + skip_w1_csf_decode + bit-41 policy) &
      B12X_CSF_ALLOW_SHARED_EXCEPTIONS default "0" (smem=0)
- All 49+ TuningContracts fingerprinting cleanly
"""

from __future__ import annotations

import inspect
import os
import re
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cutlass
import pytest
import torch

from b12x.preparation import DeviceIdentity, FrozenMapping

RTX_PRO_6000 = DeviceIdentity(
    "nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"
)
GB10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")

_B12X_ROOT = (
    Path(__file__).resolve().parents[3] / "flashinfer" / "experimental" / "b12x"
)


def _assert_spec_exact(file_rel: str, spec_name: str, expected_version: int) -> None:
    text = (_B12X_ROOT / file_rel).read_text()
    stripped = re.sub(r"#[^\n]*", "", text)
    pattern = rf'KernelCompileSpec\.from_(?:key|fields)\(\s*"{re.escape(spec_name)}"\s*,\s*(\d+)'
    matches = [int(m.group(1)) for m in re.finditer(pattern, stripped)]
    assert expected_version in matches, (
        f"{file_rel}: expected KernelCompileSpec({spec_name!r}, {expected_version}), "
        f"found {matches}"
    )


# ---------------------------------------------------------------------------
# 1. U1 (#176 P0 LIVE SM120 PDL FIX)
# ---------------------------------------------------------------------------


def test_u1_pr176_pdl_safety_and_overlap_guard_cpu():
    from b12x.comm.pcie import _oneshot_cute as oneshot
    from b12x.norm.mhc import _fused_tf32 as fused_tf32
    from b12x.norm.mhc import _impl as mhc_impl

    # 1a. _ld_global_cs_v4_u32 has_side_effects=True + spec 19 -> 20.
    ld_src = inspect.getsource(fused_tf32._ld_global_cs_v4_u32)
    assert "has_side_effects=True" in ld_src
    assert "has_side_effects=False" not in ld_src
    launch_src = inspect.getsource(fused_tf32._launch)
    assert "KernelCompileSpec.from_key(family, 20, key)" in launch_src

    # 1b. _has_cross_chunk_overlap guard preserved in norm/mhc/_impl.py.
    assert hasattr(mhc_impl, "_has_cross_chunk_overlap")
    impl_src = inspect.getsource(mhc_impl)
    assert impl_src.count("_has_cross_chunk_overlap(") >= 2

    # 1c. use_pdl threaded into _oneshot_process_key + _get_oneshot_launcher_cached.
    pk_sig = inspect.signature(oneshot._oneshot_process_key)
    assert "use_pdl" in pk_sig.parameters
    cached_sig = inspect.signature(oneshot._get_oneshot_launcher_cached)
    assert "use_pdl" in cached_sig.parameters
    k_f = oneshot._oneshot_process_key(
        "bfloat16", 3, 0, True, False, 0, "remote_push_full", 256, 0, use_pdl=False
    )
    k_t = oneshot._oneshot_process_key(
        "bfloat16", 3, 0, True, False, 0, "remote_push_full", 256, 0, use_pdl=True
    )
    assert k_f != k_t


# ---------------------------------------------------------------------------
# 2. U2 (#187 tk=128 2-stage TMA prefill tiles for M>=24, N>=8192)
# ---------------------------------------------------------------------------


def test_u2_pr187_bf16_prefill_tk128_tiles_and_preserved_gemv_cpu():
    from b12x.gemm.bf16_gemv import _kernel as bf16_kernel
    from b12x.gemm.bf16_gemv import _prefill as bf16_prefill
    from b12x.gemm.bf16_gemv import _preparation as bf16_prep
    from b12x.gemm.bf16_gemv import _tuning as bf16_tuning

    # 2a. Spec & contract bumps.
    _assert_spec_exact("gemm/bf16_gemv/_prefill.py", "gemm.bf16_prefill", 7)
    assert bf16_tuning.TUNING.config_schema_version == 25
    assert bf16_tuning.TUNING.candidate_contract_version == 25
    assert "prefill_tile=config.prefill_tile" in inspect.getsource(bf16_prep)

    # 2b. Instantiate Bf16PrefillKernel on CPU for all 3 tk=128 tiles and check SMEM <= 101,376 B.
    for tile in bf16_tuning._PREFILL_TK128_TILES:
        tm, tn, tk, mw, nw = tile
        assert tk == 128
        k = bf16_prefill.Bf16PrefillKernel(
            43136,
            5120,
            tile_m=tm,
            num_stages=2,
            tile_n=tn,
            tile_k=tk,
            m_warps=mw,
            n_warps=nw,
            evict_b=True,
        )
        assert k.num_stages == 2
        assert k.evict_b is True
        assert k.num_threads == (mw * nw + 1) * 32
        # SMEM: 2 * (tm * tk + tn * tk) * 2 B + bar(32 B) + alignment <= 101,376 B
        ab_bytes = 2 * (tm * tk + tn * tk) * 2
        assert ab_bytes <= 101_376, f"tile={tile} ab_bytes={ab_bytes} exceeds SM120 SMEM"
        assert k.buffer_align_bytes == 128

    # 2c. C=8 / C=16 BF16 lm_head (M=48, N=43136, K=5120): races torch AND prefill tk=128 tiles.
    q_lm = bf16_tuning.GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=48,
        in_features=5120,
        out_features=43136,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
    )
    choices = [cfg for _, cfg in bf16_tuning.TUNING.choices(q_lm, RTX_PRO_6000)]
    backends = {c.backend for c in choices}
    assert "torch" in backends
    assert "prefill" in backends
    prefill_tiles = {c.prefill_tile for c in choices if c.backend == "prefill"}
    for expected_tile in bf16_tuning._PREFILL_TK128_TILES:
        assert expected_tile in prefill_tiles

    # 2d. Backward-compatible GemvConfig decoding without prefill_tile (and list->tuple coercion).
    legacy_payload = FrozenMapping(
        {
            "backend": "torch",
            "rows_per_tile": 8,
            "block_threads": 128,
            "split_k": 1,
        }
    )
    cfg = bf16_tuning.TUNING.decode_config(legacy_payload)
    assert cfg.prefill_tile is None
    cfg_list = bf16_tuning.TUNING.decode_config(
        FrozenMapping({**legacy_payload, "backend": "prefill", "prefill_tile": [64, 128, 128, 2, 2]})
    )
    assert cfg_list.prefill_tile == (64, 128, 128, 2, 2)

    # 2e. Wave 22A GEMV L2::evict_first loads & 128 MiB hot-L2 guard preserved untouched.
    assert "ld_global_evict_v8_u32" in inspect.getsource(bf16_kernel)
    assert "128 << 20" in inspect.getsource(bf16_tuning)
    assert "create_l2_evict_first_policy" in inspect.getsource(bf16_prefill)


# ---------------------------------------------------------------------------
# 3. C1 (b12x/comm/pcie/ Double/Triple Fence Cleanup)
# ---------------------------------------------------------------------------


def test_c1_pcie_fence_cleanup_and_all_warp_sm120_coherence_cpu():
    from b12x.comm.pcie import (
        _cute_intrinsics as ci,
        _dcp_a2a_cute as dcp_a2a,
        _dcp_cute_common as dcp_common,
        _dcp_topk_cute as dcp_topk,
        _oneshot_cute as oneshot,
        _twoshot_bf16_cute as ts_bf16,
        _twoshot_cute as ts,
        _vocab_argmax_cute as varg,
    )

    # 3a. New _fence_acq_rel_sys & _store_release_sys_u32 intrinsics carry ~{memory}.
    far_src = inspect.getsource(dcp_common._fence_acq_rel_sys)
    assert "fence.acq_rel.sys;" in far_src and "~{memory}" in far_src
    sr_src = inspect.getsource(dcp_common._store_release_sys_u32)
    assert "st.release.sys.global.u32" in sr_src and "~{memory}" in sr_src

    # 3b. block_pair_barrier: all-warp _fence_acq_rel_sys -> sync_threads -> leader _store_release_sys_u32
    #     -> _load_acquire_sys_u32 -> sync_threads -> _fence_acquire_sys; NO leader _membar_sys!
    bpb_src = inspect.getsource(dcp_common.block_pair_barrier)
    assert "_membar_sys()" not in bpb_src
    assert bpb_src.index("_fence_acq_rel_sys()") < bpb_src.index("cute.arch.sync_threads()")
    assert "_store_release_sys_u32(" in bpb_src
    assert "_load_acquire_sys_u32(" in bpb_src
    assert "_fence_acquire_sys()" in bpb_src

    # 3c. pcie_arrive_and_wait: no redundant leader fence.sc.sys; uses st.release.sys.global.u32.
    paw_src = inspect.getsource(ci.pcie_arrive_and_wait)
    assert "fence.sc.sys" not in paw_src
    assert "st.release.sys.global.u32" in paw_src
    assert "ld.acquire.sys.global.u32" in paw_src

    # 3d. _oneshot_cute.py: zero _membar_sys() calls left; uses _fence_acq_rel_sys() everywhere.
    oneshot_src = inspect.getsource(oneshot)
    assert "_membar_sys()" not in oneshot_src
    assert oneshot_src.count("_fence_acq_rel_sys()") >= 6

    # 3e. _dcp_a2a_cute.py: _subset_pair_barrier & _pair_signal_arrive use _fence_acq_rel_sys + _store_release_sys_u32,
    #     no redundant leader _threadfence_sys/_membar_sys.
    for fn in (dcp_a2a._subset_pair_barrier, dcp_a2a._pair_signal_arrive):
        s = inspect.getsource(fn)
        assert "_threadfence_sys()" not in s
        assert "_membar_sys()" not in s
        assert "_fence_acq_rel_sys()" in s
        assert "_store_release_sys_u32(" in s

    # 3f. _twoshot_cute & _twoshot_bf16_cute barriers: all-warp _fence_acq_rel_sys + _st_release_sys_u32,
    #     no leader _fence_sc_sys.
    for fn in (ts._TwoShotLaunch._barrier, ts_bf16._TwoShotBf16Launch._barrier):
        s = inspect.getsource(fn)
        assert "_fence_sc_sys()" not in s
        assert "_fence_acq_rel_sys()" in s
        assert "_st_release_sys_u32(" in s
        assert "_fence_acquire_sys()" in s

    # 3g. _dcp_topk_cute: no leader _membar_sys() between sync_threads().
    topk_src = inspect.getsource(dcp_topk)
    assert "_membar_sys()" not in topk_src
    assert "_fence_acq_rel_sys()" in topk_src

    # 3h. _vocab_argmax_cute: ~{memory} clobbers on acquire/release/fence; no redundant leader _fence_sc_sys()
    #     before _store_release_sys_u32.
    varg_src = inspect.getsource(varg)
    assert "_fence_sc_sys()" not in varg_src
    assert "~{memory}" in inspect.getsource(varg._load_acquire_sys_u32)
    assert "~{memory}" in inspect.getsource(varg._store_release_sys_u32)

    # 3i. All 11 PCIe comm compile specs bumped monotonically.
    _assert_spec_exact("comm/pcie/_oneshot_cute.py", "comm.pcie.oneshot", 12)
    _assert_spec_exact("comm/pcie/_oneshot_cute.py", "comm.pcie.oneshot_fused_rmsnorm", 14)
    _assert_spec_exact("comm/pcie/_dcp_a2a_cute.py", "comm.pcie.dcp_a2a.lse_reduce_scatter", 45)
    _assert_spec_exact("comm/pcie/_dcp_a2a_cute.py", "comm.pcie.dcp_a2a.all_gather_heads", 20)
    _assert_spec_exact("comm/pcie/_runtime_gather_cute.py", "comm.pcie.selected_gather", 25)
    _assert_spec_exact("comm/pcie/_twoshot_bf16_cute.py", "comm.pcie.twoshot_bf16.all_reduce_pull", 10)
    _assert_spec_exact("comm/pcie/_dcp_topk_cute.py", "comm.pcie.dcp_topk.owner_stage", 11)
    _assert_spec_exact("comm/pcie/_vocab_argmax_cute.py", "comm.pcie.vocab_argmax.bf16", 2)
    # Also check f-string specs in _twoshot_cute, _twoshot_bf16_cute, and conditional all_gather_pair.
    assert 'f"comm.pcie.twoshot.{operation}",\n            4,' in inspect.getsource(ts)
    assert 'f"comm.pcie.twoshot_bf16.{operation}",\n            6,' in inspect.getsource(
        ts_bf16
    )
    assert "5,\n" in inspect.getsource(dcp_a2a._get_compiled_all_gather_pair)


# ---------------------------------------------------------------------------
# 4. D2-A, D2-B, D2-C (DenseGemmKernel & MXFP8MultiRowTCGemvKernel)
# ---------------------------------------------------------------------------


def test_d2a_evict_first_with_rhs_prefetch_ready_cpu():
    from b12x.gemm import _tuning as dt

    assert dt.TUNING.candidate_contract_version >= 43

    # rhs_prefetch_ready=True with max_rows <= 128 must race BOTH evict_first=False and True.
    q_small = dt.DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=48,
        in_features=5120,
        out_features=2048,
        sm_count=188,
        rhs_prefetch_ready=True,
    )
    choices_small = [cfg for _, cfg in dt.TUNING.choices(q_small, RTX_PRO_6000)]
    evict_vals = {
        c.evict_first
        for c in choices_small
        if c.load_path == "tma" and not c.swap_ab and q_small.max_rows <= c.tile_m
    }
    assert evict_vals == {False, True}

    # rhs_prefetch_ready=True with max_rows > 128 must keep evict_first=(False,).
    q_large = dt.DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=256,
        in_features=5120,
        out_features=2048,
        sm_count=188,
        rhs_prefetch_ready=True,
    )
    choices_large = [cfg for _, cfg in dt.TUNING.choices(q_large, RTX_PRO_6000)]
    assert all(c.evict_first is False for c in choices_large)


def test_d2b_splitk_5_and_8_and_occ2_smem_cpu():
    from b12x._lib.dense_gemm import (
        compile as dense_compile,
        execution as dense_exec,
        launch as dense_launch,
        preparation as dense_prep,
        reductions as dense_red,
    )
    from b12x.gemm import _tuning as dt

    # 4a. K=5120 (tile_k=128 -> k_tiles=40, divisible by 5 and 8): split_k=5 & 8 generated!
    q_5120 = dt.DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=16,
        in_features=5120,
        out_features=2048,
        sm_count=188,
    )
    choices_5120 = [cfg for _, cfg in dt.TUNING.choices(q_5120, RTX_PRO_6000)]
    sks_5120 = {c.split_k_slices for c in choices_5120}
    assert 5 in sks_5120
    assert 8 in sks_5120

    # 4b. K=4096 (tile_k=128 -> k_tiles=32, 32 % 5 != 0, 32 % 8 == 0): 5 excluded, 8 included!
    q_4096 = dt.DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=16,
        in_features=4096,
        out_features=2048,
        sm_count=188,
    )
    choices_4096 = [cfg for _, cfg in dt.TUNING.choices(q_4096, RTX_PRO_6000)]
    sks_4096 = {c.split_k_slices for c in choices_4096}
    assert 5 not in sks_4096
    assert 8 in sks_4096

    # 4c. Reduction kernels exist & are wired in preparation, launch, execution.
    assert callable(dense_red._reduce_split_k5_bf16)
    assert callable(dense_red._reduce_split_k8_bf16)
    for mod in (dense_prep, dense_launch, dense_exec):
        src = inspect.getsource(mod)
        assert "_reduce_split_k5_bf16" in src
        assert "_reduce_split_k8_bf16" in src

    # 4d. _dense_gemm_target_occupancy returns 2 for MXFP8 (16, 64, 128) FP32 split-K when
    #     n_tiles * split_k > sm_count, and SMEM fits <= 49,664 B.
    occ_fp32_sk = dense_compile._dense_gemm_target_occupancy(
        n=2048,
        k=5120,
        l=1,
        ab_dtype=cutlass.Float8E4M3FN,
        c_dtype=cutlass.Float32,
        mma_tiler_mn=(16, 64),
        tile_k=128,
        cluster_shape_mn=(1, 1),
        sm_count=188,
        load_path="tma",
        swap_ab=False,
        b_tile_major=False,
        split_k_slices=8,  # 32 * 8 = 256 > 188
    )
    assert occ_fp32_sk == 2
    # Under-saturated split-K (32 * 4 = 128 <= 188) stays occ=1.
    assert (
        dense_compile._dense_gemm_target_occupancy(
            n=2048,
            k=5120,
            l=1,
            ab_dtype=cutlass.Float8E4M3FN,
            c_dtype=cutlass.Float32,
            mma_tiler_mn=(16, 64),
            tile_k=128,
            cluster_shape_mn=(1, 1),
            sm_count=188,
            load_path="tma",
            swap_ab=False,
            b_tile_major=False,
            split_k_slices=4,
        )
        == 1
    )


def test_d2c_qb_occ2_and_mxfp8_tc_gemv_pdl_chain_cpu():
    from b12x._lib.dense_gemm import compile as dense_compile
    from b12x.gemm.blockscaled import _mxfp8_tc_gemv as tc_gemv

    # 4e. q_b (K=1536, N=12288, tile_n=64 -> n_tiles=192 > 188): MXFP8 (16, 64, 128) BF16 -> occ=2!
    assert (
        dense_compile._dense_gemm_target_occupancy(
            n=12288,
            k=1536,
            l=1,
            ab_dtype=cutlass.Float8E4M3FN,
            c_dtype=cutlass.BFloat16,
            mma_tiler_mn=(16, 64),
            tile_k=128,
            cluster_shape_mn=(1, 1),
            sm_count=188,
            load_path="tma",
            swap_ab=False,
            b_tile_major=False,
        )
        == 2
    )
    # Large K (k=5120 > 1536) stays occ=1.
    assert (
        dense_compile._dense_gemm_target_occupancy(
            n=12288,
            k=5120,
            l=1,
            ab_dtype=cutlass.Float8E4M3FN,
            c_dtype=cutlass.BFloat16,
            mma_tiler_mn=(16, 64),
            tile_k=128,
            cluster_shape_mn=(1, 1),
            sm_count=188,
            load_path="tma",
            swap_ab=False,
            b_tile_major=False,
        )
        == 1
    )
    # Small N (n=4096 -> n_tiles=64 <= 188) stays occ=1.
    assert (
        dense_compile._dense_gemm_target_occupancy(
            n=4096,
            k=1536,
            l=1,
            ab_dtype=cutlass.Float8E4M3FN,
            c_dtype=cutlass.BFloat16,
            mma_tiler_mn=(16, 64),
            tile_k=128,
            cluster_shape_mn=(1, 1),
            sm_count=188,
            load_path="tma",
            swap_ab=False,
            b_tile_major=False,
        )
        == 1
    )

    # 4f. MXFP8MultiRowTCGemvKernel: hoisted pstep=0 weight/scale loads BEFORE griddepcontrol_wait(),
    #     and griddepcontrol_launch_dependents() emitted right after griddepcontrol_wait() in BOTH branches!
    ksrc = re.sub(r"#[^\n]*", "", inspect.getsource(tc_gemv.MXFP8MultiRowTCGemvKernel.kernel))
    # Split into n_tiles == 1 branch and else branch.
    nt1_start = ksrc.index("if cutlass.const_expr(self.n_tiles == 1):")
    else_start = ksrc.index("\n        else:\n", nt1_start)
    nt1_src = ksrc[nt1_start:else_start]
    else_src = ksrc[else_start:]

    # In n_tiles == 1: weight/scale loads hoisted BEFORE wait, launch_dependents right AFTER wait (before K-loop).
    assert nt1_src.index("_load_weight_v8_u32(") < nt1_src.index("griddepcontrol_wait()")
    assert nt1_src.index("_load_u8(") < nt1_src.index("griddepcontrol_wait()")
    assert nt1_src.index("griddepcontrol_wait()") < nt1_src.index(
        "griddepcontrol_launch_dependents()"
    )
    assert nt1_src.index("griddepcontrol_launch_dependents()") < nt1_src.index(
        "for pstep in cutlass.range_constexpr(pair_steps):"
    )

    # In else branch: launch_dependents emitted right after wait (before K-loop).
    assert else_src.index("griddepcontrol_wait()") < else_src.index(
        "griddepcontrol_launch_dependents()"
    )
    assert else_src.index("griddepcontrol_launch_dependents()") < else_src.index(
        "for step in cutlass.range_constexpr(self.chunks_per_warp):"
    )

    # Specs bumped 14 -> 15 and 8 -> 9.
    _assert_spec_exact(
        "gemm/blockscaled/_mxfp8_tc_gemv.py", "gemm.blockscaled.mxfp8_tc_gemv", 15
    )
    _assert_spec_exact(
        "gemm/blockscaled/_mxfp8_tc_gemv.py", "gemm.blockscaled.mxfp8_tc_gemv_rope", 9
    )


# ---------------------------------------------------------------------------
# 5. P1 (norm.mhc P9 regression fix)
# ---------------------------------------------------------------------------


def test_p1_mhc_prefill_fuse_proj_default_off_cpu():
    from b12x.norm.mhc import _preparation as mhc_prep
    from b12x.norm.mhc import _split_lagged as sl
    from b12x.norm.mhc import _tuning as mhc_tuning

    nat = mhc_prep._NativeLaunch("tf32")
    q_default = mhc_tuning.MhcQuery(
        dtype="bfloat16",
        max_tokens=6144,
        hidden_size=4096,
        split_k=64,
        operation="post_pre",
        has_norm_weight=True,
        lagged_mix=True,
    )
    q_optin = mhc_tuning.MhcQuery(
        dtype="bfloat16",
        max_tokens=6144,
        hidden_size=4096,
        split_k=64,
        operation="post_pre",
        has_norm_weight=True,
        lagged_mix=True,
        controls=FrozenMapping({"B12X_MHC_PREFILL_FUSE_PROJ": "1"}),
    )
    assert mhc_prep._prefill_fuse_proj_enabled(q_default, nat) is False
    assert mhc_prep._prefill_fuse_proj_enabled(q_optin, nat) is True

    # Preserve Wave 22B.1 invariant: B12X_MHC_SPLIT_FUSED_M18 defaults OFF.
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("B12X_MHC_SPLIT_FUSED_M18", None)
        assert sl._split_fused_m18_enabled() is False


# ---------------------------------------------------------------------------
# 6. P2 (UnifiedPrefillMGKernel SWA32 default OFF + coalesced MXFP8 scales)
# ---------------------------------------------------------------------------


def _legacy_scalar_scale_words(scales_u8: torch.Tensor) -> dict[tuple[int, int], int]:
    """Reference legacy scalar packing: 1 u32 per (h_idx, tk_in_head) packing 4 consecutive block-32 scales."""
    # scales_u8: (heads_per_warp, 16) uint8
    heads_per_warp = scales_u8.shape[0]
    out: dict[tuple[int, int], int] = {}
    for h_sub in range(heads_per_warp):
        for tk in range(4):
            b0 = int(scales_u8[h_sub, tk * 4 + 0])
            b1 = int(scales_u8[h_sub, tk * 4 + 1])
            b2 = int(scales_u8[h_sub, tk * 4 + 2])
            b3 = int(scales_u8[h_sub, tk * 4 + 3])
            out[(h_sub, tk)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
    return out


def _wave23_butterfly_coalesced_scale_words(
    scales_u8: torch.Tensor,
) -> dict[tuple[int, int], int]:
    """Exact CPU simulation of Wave 23 P2 butterfly-shuffle warp-coalesced scale store in prefill_mg.py."""
    # scales_u8: (heads_per_warp, 16) uint8; within each tk_in_head in 0..3,
    # 8 lanes (lane >> 3 in 0..3) share each 32-element MXFP8 block.
    heads_per_warp = scales_u8.shape[0]
    assert heads_per_warp * 4 <= 32
    warp_sc = [0] * 32
    for hi in range(heads_per_warp):
        for tk_in_head in range(4):
            sc_b = [
                int(scales_u8[hi, tk_in_head * 4 + (lane >> 3)]) << ((lane >> 3) * 8)
                for lane in range(32)
            ]
            sc_b = [sc_b[l] | sc_b[l ^ 16] for l in range(32)]
            sc_packed = [sc_b[l] | sc_b[l ^ 8] for l in range(32)]
            target_lane = hi * 4 + tk_in_head
            warp_sc[target_lane] = sc_packed[target_lane]

    # Single warp-parallel store across lane < heads_per_warp * 4:
    out: dict[tuple[int, int], int] = {}
    for lane in range(heads_per_warp * 4):
        hi_s = lane >> 2
        tk_s = lane & 3
        out[(hi_s, tk_s)] = warp_sc[lane]
    return out


def test_p2_prefill_mg_swa32_default_off_coalesced_scales_and_invariants_cpu():
    from b12x.attention._shared.mla import prefill_mg
    from b12x.attention.compressed_sparse_mla import _preparation as csm_prep

    # 6a. B12X_MLA_PREFILL_SWA32_PIPE defaults OFF ("0"), B12X_MLA_PREFILL_DSV41_BLK320 stays OFF ("0").
    pmg_src = inspect.getsource(prefill_mg)
    assert 'os.environ.get("B12X_MLA_PREFILL_SWA32_PIPE", "0")' in pmg_src
    assert 'os.environ.get("B12X_MLA_PREFILL_DSV41_BLK320", "0")' in pmg_src
    csm_key_src = inspect.getsource(csm_prep._compressed_sparse_mla_pdl_key)
    assert 'os.environ.get("B12X_MLA_PREFILL_SWA32_PIPE", "0")' in csm_key_src
    assert 'os.environ.get("B12X_MLA_PREFILL_DSV41_BLK320", "0")' in csm_key_src

    # Verify runtime default vs opt-in "1" in context key.
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("B12X_MLA_PREFILL_SWA32_PIPE", None)
        os.environ.pop("B12X_MLA_PREFILL_DSV41_BLK320", None)
        k_default = csm_prep._compressed_sparse_mla_pdl_key(None, None, 0)
    with mock.patch.dict(os.environ, {"B12X_MLA_PREFILL_SWA32_PIPE": "1"}):
        k_swa_on = csm_prep._compressed_sparse_mla_pdl_key(None, None, 0)
    assert k_default != k_swa_on

    # 6b. Spec bumped 12 -> 13.
    _assert_spec_exact(
        "attention/_shared/mla/prefill_mg.py", "attention.mla.sm120.prefill_mg", 13
    )

    # 6c. Coalesced scale store implementation in s7_epilogue_mxfp8_inv_rope_mg:
    #     no scalar `if lane == Int32(0): _st_global_cs_u32` inside the tk_in_head loop!
    epi_src = inspect.getsource(prefill_mg.s7_epilogue_mxfp8_inv_rope_mg)
    assert "if lane == Int32(0):" not in epi_src
    assert "if lane < Int32(n_scale_stores):" in epi_src
    assert "shuffle_sync_bfly(sc_b, offset=16)" in epi_src
    assert "shuffle_sync_bfly(sc_b, offset=8)" in epi_src
    assert "_st_global_cs_u32(" in epi_src

    # 6d. Pure-CPU bit-exactness check across heads_per_warp in (2, 4, 8) with random uint8 scales.
    torch.manual_seed(23)
    for heads_per_warp in (2, 4, 8):
        scales_u8 = torch.randint(0, 256, (heads_per_warp, 16), dtype=torch.uint8)
        ref = _legacy_scalar_scale_words(scales_u8)
        got = _wave23_butterfly_coalesced_scale_words(scales_u8)
        assert got == ref, f"Bit-exact mismatch for heads_per_warp={heads_per_warp}"

    # 6e. Preserve ALL >= 7 #200 fence_view_async_shared() TMA WAR fences in prefill_mg.py!
    lines = pmg_src.splitlines()
    arrives = 0
    for idx, line in enumerate(lines):
        if "cute.arch.mbarrier_arrive(" not in line:
            continue
        arrives += 1
        window = "\n".join(lines[max(0, idx - 8) : idx])
        assert "cute.arch.fence_view_async_shared()" in window
    assert arrives >= 7


# ---------------------------------------------------------------------------
# 7. P3 (W4A8 Phase 1 reg recovery + route_planner="triton" at M>=4096)
# ---------------------------------------------------------------------------


def test_p3_w4a8_hoist_shifts_gated_and_large_m_triton_planner_cpu():
    from b12x.moe._shared.kernels import w4a8_phase1
    from b12x.moe._shared.kernels.dynamic.kernel import MoEDynamicKernelBackend
    from b12x.moe.fused_moe import _preparation as moe_prep
    from b12x.moe.fused_moe import _tuning as moe_tuning

    # 7a. B12X_W4A8_HOIST_SHIFTS defaults OFF ("0"), B12X_W4A8_L2_MULTITILE stays OFF ("0").
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("B12X_W4A8_HOIST_SHIFTS", None)
        os.environ.pop("B12X_W4A8_L2_MULTITILE", None)
        assert w4a8_phase1.w4a8_hoist_shifts_enabled() is False
        assert w4a8_phase1.w4a8_l2_multitile_enabled() is False
    with mock.patch.dict(os.environ, {"B12X_W4A8_HOIST_SHIFTS": "1"}):
        assert w4a8_phase1.w4a8_hoist_shifts_enabled() is True

    # 7b. MoEDynamicKernelBackend plumbs w4a8_hoist_shifts into W4A8MaterializedPhase1Kernel.
    for flag in (False, True):
        dyn = MoEDynamicKernelBackend(
            sf_vec_size=32,
            mma_tiler_mn=(128, 128),
            quant_recipe="w4a8_mx",
            w4a8_repacked=True,
            materialize_intermediate=True,
            share_input_across_experts=True,
            prequantized_input=True,
            w4a8_hoist_shifts=flag,
            num_topk=8,
        )
        assert dyn.w4a8_hoist_shifts is flag
        assert dyn.materialized_phase1_kernel.hoist_shifts is flag

    # 7c. Preparation context keys track w4a8_hoist_shifts_enabled().
    assert "w4a8_hoist_shifts_enabled" in inspect.getsource(moe_prep._fused_moe_pdl_key)
    assert "w4a8_hoist_shifts_enabled" in inspect.getsource(
        moe_prep._fused_moe_split_phase_key
    )

    # 7d. route_planner="triton" un-pruned at M=6144 and M=9216 when prequantized_input=True!
    for m in (6144, 9216):
        q = moe_tuning.MoeDecodeQuery(
            quant_mode="w4a8_mx",
            quant_modes=("w4a8_mx",),
            source_format="fp4_e8m0_k32",
            activation="silu",
            io_dtype="bfloat16",
            num_experts=256,
            hidden_size=5120,
            intermediate_size=1024,
            top_k=8,
            num_tokens=m,
            routed_rows=m * 8,
            route_num_experts=None,
            route_logits_dtype=None,
            apply_router_weight_on_input=False,
            collect_activation_amax=False,
            deterministic_output=False,
            swiglu_limit=None,
            swiglu_alpha=None,
            swiglu_beta=None,
            w13_layout="w31",
            weight_layouts=("qmma_repacked",),
            w4a16_weight_layout=None,
            w4a16_scale_format=None,
            w4a16_block_size_m=None,
            fast_math=False,
            numerical_recipe=None,
            controls=FrozenMapping(),
            prequantized_input=True,
            csf_inline_scales=True,
        )
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("B12X_MOE_ALLOW_TRITON_PLANNER_LARGE_M", None)
            planners_on = {
                c.route_planner for _, c in moe_tuning.TUNING.choices(q, RTX_PRO_6000)
            }
            assert "triton" in planners_on
            assert "internal" in planners_on
        with mock.patch.dict(os.environ, {"B12X_MOE_ALLOW_TRITON_PLANNER_LARGE_M": "0"}):
            planners_off = {
                c.route_planner for _, c in moe_tuning.TUNING.choices(q, RTX_PRO_6000)
            }
            assert "triton" not in planners_off
            assert "internal" in planners_off


# ---------------------------------------------------------------------------
# 8. P5 (COPY_MAX_GRID 64 -> 128)
# ---------------------------------------------------------------------------


def test_p5_pcie_dma_copy_max_grid_128_cpu():
    from b12x.comm.pcie import _dma_kernels

    assert _dma_kernels._COPY_MAX_GRID == 128
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("B12X_PCIE_DMA_COPY_MAX_GRID", None)
        assert _dma_kernels._copy_max_grid() == 128
    with mock.patch.dict(os.environ, {"B12X_PCIE_DMA_COPY_MAX_GRID": "64"}):
        assert _dma_kernels._copy_max_grid() == 64

    captured_grid: list[int] = []
    dk = _dma_kernels.DmaKernels.__new__(_dma_kernels.DmaKernels)
    dk._require_launchers = lambda: SimpleNamespace(
        copy=lambda dst, src, packs, grid_x, stream: captured_grid.append(int(grid_x))
    )
    with mock.patch.object(_dma_kernels, "current_cuda_stream", return_value=0):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("B12X_PCIE_DMA_COPY_MAX_GRID", None)
            dk.dma_sm_copy(0x1000, 0x2000, 16 << 20)
    assert captured_grid == [128]


# ---------------------------------------------------------------------------
# 9. P7 (Asymmetric CSF Phase 2 csf_inline + skip_w1_csf_decode + shared_exceptions=False)
# ---------------------------------------------------------------------------


def test_p7_csf_shared_exceptions_disabled_by_default_cpu():
    from b12x._lib.quant import csf_blocks, csf_blocks_tuning, nvfp4_csf

    assert csf_blocks_tuning.TUNING.semantic_version == 3

    # Default OFF: zero shared_exceptions=True candidates, default config has shared_exceptions=False.
    geometry = (128, 4, 4, 4, 128, 4, 256, 0, 1)
    q = csf_blocks_tuning.CsfExpansionQuery(geometry, geometry, 96, "int32")
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("B12X_CSF_ALLOW_SHARED_EXCEPTIONS", None)
        assert nvfp4_csf.csf_allow_shared_exceptions() is False
        assert csf_blocks.csf_allow_shared_exceptions() is False
        default_cfg = csf_blocks_tuning.TUNING.default_config(q, None)
        assert default_cfg.shared_exceptions is False
        eligible = csf_blocks_tuning.TUNING.eligible_plan(q, None)
        configs = [cfg for _, cfg in eligible.candidates]
        assert configs
        assert {c.shared_exceptions for c in configs} == {False}
        # Direct _Pair construction with shared=0 uses 0 SMEM (shared_words == 0).
        g_no_shared = (*geometry[:7], 8, 0, *geometry[7:])
        pair = nvfp4_csf._Pair(g_no_shared, g_no_shared)
        assert pair.shared_words == 0

    # Opt-in ON: B12X_CSF_ALLOW_SHARED_EXCEPTIONS=1 restores {False, True} sweep.
    with mock.patch.dict(os.environ, {"B12X_CSF_ALLOW_SHARED_EXCEPTIONS": "1"}):
        assert nvfp4_csf.csf_allow_shared_exceptions() is True
        eligible_on = csf_blocks_tuning.TUNING.eligible_plan(q, None)
        assert {cfg.shared_exceptions for _, cfg in eligible_on.candidates} == {
            False,
            True,
        }


def test_p7_asymmetric_csf_phase2_and_skip_w1_csf_decode_cpu():
    from b12x.moe import fused_moe
    from b12x.moe._shared.kernels.dynamic.kernel import MoEDynamicKernelBackend
    from b12x.moe.fused_moe import _binding_ops, _impl, _preparation as moe_prep, _tuning as moe_tuning

    # 9a. Public API surface & spec/contract bumps.
    assert fused_moe.MOE_SUPPORTS_ASYM_CSF_PHASE2 is True
    assert callable(fused_moe.expand_w1_scales)
    assert callable(fused_moe.uses_asym_csf_phase2)
    assert moe_tuning.TUNING.config_schema_version == 35
    assert moe_tuning.TUNING.candidate_contract_version >= 81
    dyn_m = re.search(
        r'"integration\.tp_moe\.dynamic",\s*(\d+)',
        (_B12X_ROOT / "moe/fused_moe/_impl.py").read_text(),
    )
    assert dyn_m is not None and int(dyn_m.group(1)) >= 34

    # 9b. MoEDynamicKernelBackend accepts csf_inline_phase2=True independently of csf_inline_scales!
    dyn_asym = MoEDynamicKernelBackend(
        sf_vec_size=32,
        mma_tiler_mn=(128, 128),
        quant_recipe="w4a8_mx",
        w4a8_repacked=True,
        materialize_intermediate=True,
        share_input_across_experts=True,
        prequantized_input=True,
        csf_inline_phase2=True,
        num_topk=8,
    )
    assert dyn_asym.csf_inline_scales is False
    assert dyn_asym.csf_inline_phase2 is True
    assert dyn_asym.materialized_phase1_kernel.csf_inline is False
    assert dyn_asym.load_register_requirement == 64

    # Combining csf_inline_scales=True and csf_inline_phase2=True must raise ValueError.
    with pytest.raises(ValueError, match="mutually exclusive"):
        MoEDynamicKernelBackend(
            sf_vec_size=32,
            mma_tiler_mn=(128, 128),
            quant_recipe="w4a8_mx",
            w4a8_repacked=True,
            materialize_intermediate=True,
            share_input_across_experts=True,
            prequantized_input=True,
            csf_inline_scales=True,
            csf_inline_phase2=True,
            num_topk=8,
        )

    # Non-w4a8 must reject csf_inline_phase2=True.
    with pytest.raises(ValueError, match="csf_inline_phase2"):
        MoEDynamicKernelBackend(
            sf_vec_size=16,
            mma_tiler_mn=(128, 128),
            quant_recipe="nvfp4",
            csf_inline_phase2=True,
            num_topk=8,
        )

    # 9c. MoeDecodeConfig tuning & validation for asymmetric Phase-2 CSF.
    q_dsv41 = moe_tuning.MoeDecodeQuery(
        quant_mode="w4a8_mx",
        quant_modes=("w4a8_mx",),
        source_format="fp4_e8m0_k32",
        activation="silu",
        io_dtype="bfloat16",
        num_experts=256,
        hidden_size=5120,
        intermediate_size=1024,
        top_k=8,
        num_tokens=6144,
        routed_rows=6144 * 8,
        route_num_experts=None,
        route_logits_dtype=None,
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=False,
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        w13_layout="w31",
        weight_layouts=("qmma_repacked",),
        w4a16_weight_layout=None,
        w4a16_scale_format=None,
        w4a16_block_size_m=None,
        fast_math=False,
        numerical_recipe=None,
        controls=FrozenMapping(),
        prequantized_input=True,
        csf_inline_scales=True,
    )
    choices = [cfg for _, cfg in moe_tuning.TUNING.choices(q_dsv41, RTX_PRO_6000)]
    asym_vals = {
        c.csf_inline_phase2
        for c in choices
        if c.backend == "dynamic" and not c.csf_inline_scales and c.dynamic_tile_m == 128
    }
    assert asym_vals == {False, True}
    # Never both True simultaneously.
    assert not any(c.csf_inline_scales and c.csf_inline_phase2 for c in choices)

    # Env toggle B12X_MOE_ASYM_CSF_PHASE2 defaults OFF and flips default_config ON when set to "1".
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("B12X_MOE_ASYM_CSF_PHASE2", None)
        assert _impl.moe_asym_csf_phase2_enabled() is False
        assert moe_tuning.TUNING.default_config(q_dsv41, RTX_PRO_6000).csf_inline_phase2 is False
    with mock.patch.dict(os.environ, {"B12X_MOE_ASYM_CSF_PHASE2": "1"}):
        assert _impl.moe_asym_csf_phase2_enabled() is True
        assert moe_tuning.TUNING.default_config(q_dsv41, RTX_PRO_6000).csf_inline_phase2 is True

    # Backward compatibility: MoeDecodeConfig.from_config works without "csf_inline_phase2".
    cfg_asym = moe_tuning.MoeDecodeConfig(
        backend="dynamic",
        route_planner="triton",
        max_active_clusters=None,
        dynamic_tile_m=128,
        dynamic_route_mode="grouped",
        csf_inline_phase2=True,
    )
    d = cfg_asym.to_dict()
    assert d["csf_inline_phase2"] is True
    assert moe_tuning.MoeDecodeConfig.from_config(FrozenMapping(d)).csf_inline_phase2 is True
    d_legacy = {k: v for k, v in d.items() if k != "csf_inline_phase2"}
    assert (
        moe_tuning.MoeDecodeConfig.from_config(FrozenMapping(d_legacy)).csf_inline_phase2
        is False
    )

    # 9d. launch_policy bit-41 round-trip without colliding with max_active_clusters or skip_zero_scatter.
    for asym_flag in (False, True):
        for skip_zero in (False, True):
            for mac in (-1, 0, 188, 376, 1024):
                encoded = _impl._encode_dynamic_launch_policy(
                    volatile_launch_state=True,
                    external_route_plan_requested=True,
                    policy_max_active_clusters=mac,
                    planned_tile_m=128,
                    planned_direct_routing=False,
                    w4a8_n64_repacked=False,
                    csf_inline_scales=False,
                    csf_inline_phase2=asym_flag,
                    prequantized_input=True,
                    skip_zero_scatter=skip_zero,
                    split_phase_launch=2,
                    reserve_sms=12,
                )
                decoded = _impl._decode_dynamic_launch_policy(encoded)
                assert decoded[2] == 128
                assert decoded[7] == mac
                assert _impl._decode_dynamic_csf_inline_phase2(encoded) is asym_flag
                assert _impl._decode_dynamic_skip_zero_scatter(encoded) is skip_zero
                assert _impl._decode_dynamic_split_phase_launch(encoded) == 2
                assert _impl._decode_dynamic_reserve_sms(encoded) == 12

    # 9e. Mock binding: asymmetric Phase-2 disables split_csf_sfb (Phase 2 NEVER overwrites w1_blockscale!)
    #     and Half B (skip_w1_csf_decode=True) exposes [w1_blockscale, active] as READ-ONLY in scale_buffers!
    w1_sf = torch.zeros(256 * 2048, dtype=torch.uint8)
    w2_sf = torch.zeros(256 * 1024, dtype=torch.uint8)
    active = torch.zeros(256, dtype=torch.int32)
    fake_decoder = SimpleNamespace(
        indexed_scales=None,
        active=active,
        first=SimpleNamespace(scales=SimpleNamespace(storage=torch.zeros(16, dtype=torch.uint8))),
        second=SimpleNamespace(scales=SimpleNamespace(storage=torch.zeros(16, dtype=torch.uint8))),
    )
    fake_rep = SimpleNamespace(
        value=SimpleNamespace(
            weight_layout="qmma_repacked",
            n64_repack=False,
            w13_rp=torch.zeros(16, dtype=torch.int32),
            w13_sfb=w1_sf,
            w2_rp=torch.zeros(16, dtype=torch.int32),
            w2_sfb=w2_sf,
        )
    )
    fake_experts = SimpleNamespace(
        nvfp4_csf=fake_decoder,
        w1_blockscale=w1_sf,
        w2_blockscale=w2_sf,
        source_format="fp4_e8m0_k32",
        activation="silu",
        representation=fake_rep,
    )
    fake_plan_asym = SimpleNamespace(
        decode_config=cfg_asym,
        execution=SimpleNamespace(tile_m=128),
        routed_rows=6144 * 8,
        num_topk=8,
    )
    binding_half_a = SimpleNamespace(
        experts=fake_experts,
        implementation="dynamic",
        execution_plan=fake_plan_asym,
        scales_expanded=False,
        skip_w1_csf_decode=False,
        csf_route_pack=False,
        a4_prefill_launches=None,
        quant_mode="w4a8_mx",
        n=1024,
        k=5120,
        weight_E=256,
        deterministic_output=False,
    )
    binding_half_b = SimpleNamespace(**{**binding_half_a.__dict__, "skip_w1_csf_decode": True})

    assert _impl._binding_uses_asym_csf_phase2(binding_half_a) is True
    assert _impl._binding_supports_split_csf_sfb(binding_half_a) is False
    reads_a, writes_a = _binding_ops.scale_buffers(binding_half_a)
    assert reads_a == [] and len(writes_a) == 2
    assert writes_a[0].data_ptr() == w1_sf.data_ptr()
    assert writes_a[1].data_ptr() == active.data_ptr()

    reads_b, writes_b = _binding_ops.scale_buffers(binding_half_b)
    assert writes_b == [] and len(reads_b) == 2
    assert reads_b[0].data_ptr() == w1_sf.data_ptr()
    assert reads_b[1].data_ptr() == active.data_ptr()

    # Context keys include moe_asym_csf_phase2_enabled().
    assert "moe_asym_csf_phase2_enabled" in inspect.getsource(moe_prep._fused_moe_pdl_key)
    assert "moe_asym_csf_phase2_enabled" in inspect.getsource(
        moe_prep._fused_moe_split_phase_key
    )
    assert "skip_w1_csf_decode" in inspect.signature(_impl.TPMoEScratchPlan.bind).parameters
    assert "skip_w1_csf_decode" in _impl.TPMoEFP4Binding.__dataclass_fields__
    assert "skip_w1_csf_decode" in inspect.getsource(_impl.b12x_moe_fp4)


# ---------------------------------------------------------------------------
# 10. All 49+ TuningContracts source_fingerprint sanity check
# ---------------------------------------------------------------------------


def test_wave23_all_tuning_contracts_fingerprint_cleanly_cpu():
    from b12x.preparation.catalog import TUNING_COMPONENTS

    assert len(TUNING_COMPONENTS) >= 49
    for reg in TUNING_COMPONENTS:
        contract = reg.load()
        fp = contract.source_fingerprint
        assert isinstance(fp, str) and len(fp) == 64, (
            f"{reg.component_id}: invalid source_fingerprint {fp!r}"
        )
        assert int(fp, 16) > 0
