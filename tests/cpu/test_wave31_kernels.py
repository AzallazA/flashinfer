"""Wave 31 CPU unit & contract tests for b12x bug fixes, upstream syncs, and cleanup.

All tests in this module are 100% CPU-safe (run with CUDA_VISIBLE_DEVICES="") and
never initialize a CUDA context.
"""

from __future__ import annotations

import ast
import inspect
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
B12X_ROOT = REPO_ROOT / "flashinfer" / "experimental" / "b12x"


def _spec_versions(rel_path: str, identity: str) -> list[int]:
    src = (B12X_ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=rel_path)
    versions: list[int] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "from_key"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == identity
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, int)
        ):
            versions.append(int(node.args[1].value))
    return versions


# ---------------------------------------------------------------------------
# 1. Local Critical Bug Fixes (FI-C1 .. FI-C5)
# ---------------------------------------------------------------------------


def test_fi_c3_bf16_gemv_bind_per_call_persistent_flags() -> None:
    """FI-C3: bf16_gemv.bind() / _GemvCallBinding isolates per-call persistent_flags."""
    from b12x.gemm import bf16_gemv
    from b12x.gemm.bf16_gemv import _preparation as bg_prep

    assert hasattr(bf16_gemv, "bind")
    assert hasattr(bg_prep, "_GemvCallBinding")
    assert hasattr(bg_prep._GemvExecutionState, "bind")
    bind_src = inspect.getsource(bg_prep._GemvExecutionState.bind)
    assert "_GemvCallBinding" in bind_src
    assert "persistent_flags" in bind_src

    binding_src = inspect.getsource(bg_prep._GemvCallBinding)
    assert "persistent_flags" in binding_src

    # Verify two bindings from the same _GemvExecutionState hold distinct flag buffers.
    state = object.__new__(bg_prep._GemvExecutionState)
    x = torch.zeros((4, 5120), dtype=torch.bfloat16)
    out = torch.zeros((4, 5120), dtype=torch.bfloat16)
    flags_a = torch.zeros((128,), dtype=torch.int32)
    flags_b = torch.zeros((128,), dtype=torch.int32)
    b1 = bg_prep._GemvCallBinding(
        state=state,
        x=x,
        out=out,
        persistent_flags=flags_a,
    )
    b2 = bg_prep._GemvCallBinding(
        state=state,
        x=x,
        out=out,
        persistent_flags=flags_b,
    )
    assert b1.persistent_flags is not b2.persistent_flags
    assert b1.persistent_flags.data_ptr() != b2.persistent_flags.data_ptr()


def test_fi_c1_prefill_mg_2d_strided_out_mxfp8_guard() -> None:
    """FI-C1: prefill_mg enforces contiguous or stride-aligned 2D out_mxfp8_values (no silent temp copy / OOB)."""
    src = (B12X_ROOT / "attention/_shared/mla/prefill_mg.py").read_text(
        encoding="utf-8"
    )
    assert "out_mxfp8_values" in src
    # No silent `.contiguous().view(-1)` temp copy discarding writes into out_mxfp8_values.
    assert "out_mxfp8_values.contiguous().view(-1)" not in src
    assert "out_mxfp8_values.is_contiguous()" in src


def test_fi_c2_prefill_128x256_per_batch_n_scale_bounds_and_fi_h6_cleanup() -> None:
    """FI-C2: quantC_scale_{rows,mma} guard local N-chunk bounds; FI-H6 dead StreamK caches removed."""
    path = B12X_ROOT / "_lib/dense_gemm/_prefill_128x256.py"
    src = path.read_text(encoding="utf-8")

    # Per-batch local N-chunk upper bound guard prevents L > 1, N % 256 != 0 cross-batch overwrite.
    assert "local_quant_chunks = Int32(directC_mnl.shape[1] // 32)" in src
    assert "quantC_scale_rows" in src
    assert "quantC_scale_mma" in src

    # FI-H6 & dead-code cleanup: global _STREAMK_* caches and abandoned flags are gone.
    for forbidden in (
        "_STREAMK_PARTIALS",
        "_STREAMK_LOCKS",
        "Prefill128x256SwiGLUQuantKernel",
        "B12X_MXFP8_PREFILL128X256_V2",
        "B12X_MXFP8_PREFILL128X256_STREAMK",
        "B12X_MXFP8_PREFILL128X256_SWIGLU",
    ):
        assert forbidden not in src, f"stale symbol {forbidden} still in _prefill_128x256.py"


def test_fi_c4_dense_gemm_swap_ab_and_exact_swizzle_gates() -> None:
    """FI-C4: DenseGemm gates exact_swizzle / oob_tile_skip / swizzle_size on static int N-CTAs and not swap_ab."""
    cfg_src = (B12X_ROOT / "_lib/dense_gemm/config.py").read_text(encoding="utf-8")
    kern_src = (B12X_ROOT / "_lib/dense_gemm/kernel.py").read_text(encoding="utf-8")

    assert "not self.swap_ab" in cfg_src or "not swap_ab" in cfg_src
    assert "isinstance(num_ctas_mnl[1], int)" in kern_src


def test_fi_c5_unwired_fused_sigmoid_router_removed() -> None:
    """FI-C5: Unwired moe/_fused_sigmoid_router.py is completely removed."""
    assert not (B12X_ROOT / "moe/_fused_sigmoid_router.py").exists()
    with pytest.raises(ModuleNotFoundError):
        __import__("b12x.moe._fused_sigmoid_router")


# ---------------------------------------------------------------------------
# 2. Local High Bug Fixes (FI-H1 .. FI-H8)
# ---------------------------------------------------------------------------


def test_fi_h1_twoshot_sm120_pcie_coherence() -> None:
    """FI-H1: _twoshot_cute uses _ld_acquire_sys_u32 before barrier and sys-relaxed staging."""
    from b12x.comm.pcie import _twoshot_bf16_cute, _twoshot_cute

    assert _twoshot_bf16_cute is not None
    src = inspect.getsource(_twoshot_cute)
    assert "_ld_acquire_sys_u32" in src
    assert "st_relaxed_sys_global" in src
    assert "ld_relaxed_sys_global" in src


def test_fi_h2_oneshot_preparation_forwards_has_live_rows() -> None:
    """FI-H2: _oneshot_preparation forwards has_live_rows=has_live_rows."""
    src = (B12X_ROOT / "comm/pcie/_oneshot_preparation.py").read_text(encoding="utf-8")
    assert "has_live_rows=has_live_rows" in src


def test_fi_h3_compressed_api_bf16_decode_no_double_map() -> None:
    """FI-H3: BF16 decode avoids double-mapping indexed_page_table; unused param removed from prefill."""
    from b12x.attention._shared.mla import compressed_api

    prefill_sig = inspect.signature(compressed_api._run_sm120_compressed_prefill)
    assert "indexed_indices_already_mapped" not in prefill_sig.parameters
    src = inspect.getsource(compressed_api)
    assert 'v41_compute_mode != "bf16"' in src


def test_fi_h4_hierarchical_fused_cut_f32_else_branch() -> None:
    """FI-H4: MultiQueryHierarchicalMXFP4 sets cut_f32 properly in the else-branch."""
    from b12x.attention.dsa_indexer import hierarchical_fused as hf

    src = inspect.getsource(hf.MultiQueryHierarchicalMXFP4)
    assert "_ordered_cut_to_f32_bits(new_cut)" in src


def test_fi_h5_routing_prepared_launcher_skips_token_heuristic() -> None:
    """FI-H5: Passing a prepared _CuteRouteTopKLauncher bypasses num_tokens >= 256 heuristic gate."""
    from b12x.moe._shared import routing

    src = inspect.getsource(routing.route_topk)
    assert "check_min_tokens=False" in src
    # Verify helper actually enforces min-tokens when check_min_tokens=True and skips it when False.
    logits = torch.zeros((4, 384), dtype=torch.float32)
    bias = torch.zeros((384,), dtype=torch.float32)
    assert (
        routing._can_use_cute_route_topk(
            logits,
            num_tokens=4,
            num_experts=384,
            top_k=6,
            correction_bias=bias,
            image_correction_bias=None,
            image_mask=None,
            check_min_tokens=True,
        )
        is False
    )
    assert (
        routing._can_use_cute_route_topk(
            logits,
            num_tokens=4,
            num_experts=384,
            top_k=6,
            correction_bias=bias,
            image_correction_bias=None,
            image_mask=None,
            check_min_tokens=False,
        )
        is True
    )


def test_fi_h7_consolidate_playoff_error_broadcast_no_hang() -> None:
    """FI-H7: _consolidate_playoff treats single-finalist compile errors non-fatally and broadcasts error payload."""
    from b12x.preparation import session as prep_session

    src = inspect.getsource(prep_session.PreparationJob._consolidate_playoff)
    assert "playoff_result" in src
    # Rank-0 exception must broadcast an error/stopped payload so peer ranks never deadlock.
    assert '"error"' in src or "'error'" in src


def test_fi_h8_program_cache_context_keys_track_env_flags(monkeypatch) -> None:
    """FI-H8: @program_cache context_keys reflect live env toggles across all 6 modules."""
    from b12x.attention.compressed_sparse_mla import _preparation as mla_prep
    from b12x.attention.dsa_indexer import _mxfp4_preparation as dsa_mprep
    from b12x.comm.pcie import _oneshot_preparation as oneshot_prep
    from b12x.gemm.blockscaled import _preparation as bs_prep
    from b12x.moe.fused_moe import _preparation as moe_prep
    from b12x.norm.mhc import _preparation as mhc_prep

    # 1. compressed_sparse_mla
    monkeypatch.setenv("B12X_MLA_PREFILL_SWA32_PIPE", "0")
    k0 = mla_prep._compressed_sparse_mla_pdl_key({}, {}, 0)
    monkeypatch.setenv("B12X_MLA_PREFILL_SWA32_PIPE", "1")
    k1 = mla_prep._compressed_sparse_mla_pdl_key({}, {}, 0)
    assert k0 != k1

    # 2. dsa_indexer
    monkeypatch.setenv("B12X_DSA_INDEXER_MIN_KEYS_PER_CTA", "512")
    d0 = dsa_mprep._fused_mxfp4_env_key({}, {}, 0)
    monkeypatch.setenv("B12X_DSA_INDEXER_MIN_KEYS_PER_CTA", "2048")
    d1 = dsa_mprep._fused_mxfp4_env_key({}, {}, 0)
    assert d0 != d1

    # 3. fused_moe
    monkeypatch.setenv("B12X_W4A8_P1_GROUP_N", "4")
    m0 = moe_prep._fused_moe_pdl_key({}, {}, {}, (1, 1), 0)
    monkeypatch.setenv("B12X_W4A8_P1_GROUP_N", "12")
    m1 = moe_prep._fused_moe_pdl_key({}, {}, {}, (1, 1), 0)
    assert m0 != m1

    # 4. blockscaled
    monkeypatch.setenv("B12X_NVFP4_TC_GEMV_N128", "0")
    b0 = bs_prep._packed_pdl_key({}, {}, {}, {}, 0, 188, (12, 0))
    monkeypatch.setenv("B12X_NVFP4_TC_GEMV_N128", "1")
    b1 = bs_prep._packed_pdl_key({}, {}, {}, {}, 0, 188, (12, 0))
    assert b0 != b1

    # 5. mhc
    monkeypatch.setenv("B12X_MHC_POSTY_EARLY_PDL", "0")
    h0 = mhc_prep._mhc_compile_context_key({}, {}, {}, 0)
    monkeypatch.setenv("B12X_MHC_POSTY_EARLY_PDL", "1")
    h1 = mhc_prep._mhc_compile_context_key({}, {}, {}, 0)
    assert h0 != h1

    # 6. pcie_oneshot
    monkeypatch.setenv("B12X_PCIE_ONESHOT_WAIT_NANOSLEEP_NS", "0")
    p0 = oneshot_prep._oneshot_compile_context_key({}, 0)
    monkeypatch.setenv("B12X_PCIE_ONESHOT_WAIT_NANOSLEEP_NS", "64")
    p1 = oneshot_prep._oneshot_compile_context_key({}, 0)
    assert p0 != p1


# ---------------------------------------------------------------------------
# 3. Local Medium Bug Fixes (FI-M1 .. FI-M7)
# ---------------------------------------------------------------------------


def test_fi_m1_m2_prefill_mg_balanced_s0_and_blk320_removed() -> None:
    """FI-M1: balanced_s0 guarded on steps_nope <= 8; FI-M2: deadlocking BLK320 deleted; SWA32_PIPE kept."""
    src = (B12X_ROOT / "attention/_shared/mla/prefill_mg.py").read_text(
        encoding="utf-8"
    )
    code_only = "\n".join(
        line for line in src.splitlines() if not line.lstrip().startswith("#")
    )
    assert "int(steps_nope) <= 8" in code_only
    assert "B12X_MLA_PREFILL_DSV41_BLK320" not in code_only
    assert "B12X_MLA_PREFILL_SWA_DBUF" not in code_only
    # Active Wave 22-30 SWA32_PIPE winner is preserved.
    assert "B12X_MLA_PREFILL_SWA32_PIPE" in code_only


def test_fi_m3_mla_compress_no_import_time_monkey_patch() -> None:
    """FI-M3: attention/mla_compress/_impl.py does not monkey-patch foreign modules at import time."""
    src = (B12X_ROOT / "attention/mla_compress/_impl.py").read_text(encoding="utf-8")
    assert "setattr(" not in src


def test_fi_m4_nvfp4_tc_gemv_pipeline_x_default_false() -> None:
    """FI-M4: NVFP4MultiRowTCGemvKernel.__init__ defaults pipeline_x to False."""
    from b12x.gemm.blockscaled import _nvfp4_tc_gemv as tc

    kern = tc.NVFP4MultiRowTCGemvKernel(
        n=5120, in_features=5120, padded_k=5120, max_m_tiles=2, split_k=1, warps=4, n_per_cta=64
    )
    assert kern.pipeline_x is False


def test_fi_m5_nvfp4_csf_cta_cap_env_checked_unconditionally() -> None:
    """FI-M5: B12X_NVFP4_CSF_CTA_CAP is checked even when resolved_cta_cap is None."""
    src = (B12X_ROOT / "_lib/quant/nvfp4_csf.py").read_text(encoding="utf-8")
    idx_env = src.index('os.getenv("B12X_NVFP4_CSF_CTA_CAP"')
    # Check it is not nested inside `if resolved_cta_cap is not None:` right above it.
    preceding = src[max(0, idx_env - 250) : idx_env]
    assert "if resolved_cta_cap is not None:" not in preceding


def test_fi_m6_mhc_prepare_finalize_mxfp8_wired() -> None:
    """FI-M6: _PREPARED_FINALIZE_MXFP8 registered with program_cache and wired into norm/mhc/_preparation.py."""
    prep_src = (B12X_ROOT / "norm/mhc/_preparation.py").read_text(encoding="utf-8")
    fused_src = (B12X_ROOT / "norm/mhc/_fused_tf32.py").read_text(encoding="utf-8")
    assert "finalize_mxfp8" in prep_src
    assert "_PREPARED_FINALIZE_MXFP8" in fused_src
    assert "register_program_cache(_PREPARED_FINALIZE_MXFP8)" in fused_src


def test_fi_m7_mla_norm_mxfp8_write_kv_bf16_guard() -> None:
    """FI-M7: WRITE_KV_BF16 guard present in quantization/mla_norm_mxfp8/_kernels.py."""
    src = (B12X_ROOT / "quantization/mla_norm_mxfp8/_kernels.py").read_text(
        encoding="utf-8"
    )
    assert "WRITE_KV_BF16" in src


# ---------------------------------------------------------------------------
# 4. Upstream P0 & P1 Sync Contracts (#258/#268/#269/#242/#247/#236+#256/
#    #251/#249+#257/#259/#261/#254/#238/#260) & Locked W30.10 Preservation
# ---------------------------------------------------------------------------


def test_upstream_p0_quick_wins_and_device_constants() -> None:
    """Verify #258, #268, #269, #242, #247, #236+#256 are cleanly integrated."""
    from b12x._lib import device_constants
    from b12x._lib.pipeline import PipelineTmaAsync

    # #258: PipelineTmaAsync.consumer_release calls sync_warp after fence_view_async_shared and before arrive.
    rel_src = inspect.getsource(PipelineTmaAsync.consumer_release)
    assert "fence_view_async_shared" in rel_src
    assert "cute.arch.sync_warp(" in rel_src
    assert rel_src.index("fence_view_async_shared") < rel_src.index("cute.arch.sync_warp(")
    assert rel_src.index("cute.arch.sync_warp(") < rel_src.index("if_generate")

    # #236 + #256: persistent constant allocator + CSF active tables wired via allocate_constant.
    allocated: list[tuple] = []

    def _custom_alloc(shape, *, dtype, device):
        allocated.append((tuple(shape), dtype, torch.device(device)))
        return torch.zeros(shape, dtype=dtype, device="cpu")

    with device_constants.persistent_constant_allocator(_custom_alloc):
        t = device_constants.allocate_constant((8,), dtype=torch.int32, device="cpu")
        assert tuple(t.shape) == (8,)
    assert len(allocated) == 1

    for rel in ("_lib/quant/nvfp4_csf.py", "_lib/quant/mxfp4_csf.py"):
        assert "allocate_constant" in (B12X_ROOT / rel).read_text(encoding="utf-8")

    # #268: scalar_dot uses per-tensor element_type for weight and source.
    dot_src = (B12X_ROOT / "gemm/bf16_gemv/_kernel.py").read_text(encoding="utf-8")
    assert "weight.element_type" in dot_src
    assert "source.element_type" in dot_src

    # #247: program_cache registers CuTe compiler memos.
    pc_src = (B12X_ROOT / "_lib/program_cache.py").read_text(encoding="utf-8")
    assert "register_program_cache" in pc_src


def test_upstream_p0_prep_and_local_release_example_owners_preserved() -> None:
    """Verify #251/#249/#257 preparation improvements + local release_example_owners preserved."""
    from b12x.preparation import session as prep_session

    sess_src = inspect.getsource(prep_session)
    assert "release_example_owners" in sess_src
    assert "_first_ready_pos" in sess_src
    assert "_wait_for_programs" in sess_src


def test_upstream_p0_259_261_254_contracts_and_locked_w30_10_preservation() -> None:
    """Verify #259 (int64 offsets + merge v13), #261 (min_compute_sms), #254 (fencing + DSA Green-Ctx)."""
    from b12x._lib.utils.device import (
        effective_cooperative_sms,
        require_min_compute_sms,
        track_capture_min_compute_sms,
    )
    from b12x.attention._shared.mla import merge as mla_merge
    from b12x.attention.dsa_indexer import (
        _tuning as dsa_tuning,
        fused_indexer as fi,
    )
    from b12x.gemm.blockscaled import _tuning as bs_tuning

    # #259: mla/merge.py keeps W30.10 c1_fast + split_d at v13 with 64-bit element offsets.
    merge_src = inspect.getsource(mla_merge)
    assert "elem_offset_3d_i64" in merge_src
    assert "elem_offset_4d_i64" in merge_src
    assert _spec_versions("attention/_shared/mla/merge.py", "attention.mla.merge") == [13]
    assert _spec_versions(
        "attention/_shared/mla/merge.py", "attention.mla.sink_merge"
    ) == [13]

    # #261: track_capture_min_compute_sms & require_min_compute_sms.
    with track_capture_min_compute_sms() as floor:
        require_min_compute_sms(32, available_sms=64, owner="wave31_test")
        require_min_compute_sms(48, available_sms=64, owner="wave31_test")
    assert floor["min_compute_sms"] == 48
    with pytest.raises(ValueError, match="wave31_test"):
        require_min_compute_sms(65, available_sms=64, owner="wave31_test")
    assert effective_cooperative_sms(None, reserve_sms=16, available_sms=188) == 172

    # #254: DSAFusedIndexerKernel Green-Ctx row grid-stride + cooperative= + BSSY sync_warp + v15 locked!
    call_src = inspect.getsource(fi.DSAFusedIndexerKernel.__call__)
    kern_src = inspect.getsource(fi.DSAFusedIndexerKernel.kernel)
    assert "cooperative=self.coop_merge_possible" in call_src
    assert "while group_id < num_rows:" in kern_src
    assert "cute.arch.grid_dim()" in kern_src
    assert "cute.arch.sync_warp()" in kern_src
    assert "_exit_thread" not in inspect.getsource(fi)
    assert dsa_tuning.TUNING.query_schema_version == 25
    assert dsa_tuning.TUNING.candidate_contract_version == 15

    # Locked blockscaled v73 contract (NO #232).
    assert bs_tuning.TUNING.candidate_contract_version == 73


def test_upstream_p1_238_mhc_256_tokens_and_w30_10_locks() -> None:
    """Verify #238 ClusterMhcAllReducePostYNorm M<=256 (v5) + W27/W30.10 cluster4=41 & early_pdl."""
    from b12x.norm.mhc import _split_lagged as sl

    assert sl.CLUSTER_AR_MHC_MAX_TOKENS == 256
    assert sl._CLUSTER_AR_MHC_MAX_ROW_BLOCKS == 128
    assert sl._cluster_ar_row_blocks(256) == 128
    assert sl._cluster_ar_row_blocks(64) == 64
    assert _spec_versions(
        "norm/mhc/_split_lagged.py", "norm.mhc.cluster_allreduce_post_y_norm"
    ) == [5]
    # Preserved Wave 27 / 30.10 locks:
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("B12X_MHC_POST_YNORM_CLUSTER4_MAX_M", None)
        os.environ.pop("B12X_MHC_POSTY_EARLY_PDL", None)
        assert sl.mhc_post_ynorm_cluster4_max_m() == 41
        assert sl.mhc_posty_early_pdl_enabled() is True


def test_upstream_p1_260_pcie_gather_v21_v26_v3_and_tp3_locks() -> None:
    """Verify #260 PCIe gather specs (v21/v26/v3), rank_major_out, B12X_PCIE_DCP_GATHER_PULL, and TP3 dcp_word."""
    from b12x.comm.pcie import _dcp_a2a_cute as dcp

    assert _spec_versions(
        "comm/pcie/_dcp_a2a_cute.py", "comm.pcie.dcp_a2a.all_gather_heads"
    ) == [21]
    assert _spec_versions(
        "comm/pcie/_runtime_gather_cute.py", "comm.pcie.selected_gather"
    ) == [26]
    assert _spec_versions(
        "comm/pcie/_ring_gather_cute.py", "comm.pcie.varlen_ring"
    ) == [3]

    # Preserved local TP3 / rank_major_out / gather_pull contracts in _gather_push_generic:
    push_src = inspect.getsource(dcp._AllGatherHeadsLaunch._gather_push_generic)
    assert "local_tiles = batch * tiles_per_rank" in push_src
    assert "self._rank_major_out" in push_src
    assert "ld_global_cg_v4_u32(" in push_src
    dcp_src = (B12X_ROOT / "comm/pcie/_dcp_a2a_cute.py").read_text(encoding="utf-8")
    assert "B12X_PCIE_DCP_GATHER_PULL" in dcp_src
    pcie_dcp_src = (B12X_ROOT / "comm/pcie/pcie_dcp_a2a.py").read_text(encoding="utf-8")
    assert "all_gather_heads requires disjoint input and output" in pcie_dcp_src


def test_dead_code_pruned_and_active_winners_preserved() -> None:
    """Verify all abandoned Wave 31 dead flags are removed from live code while active DS41 winners remain."""
    all_code = "\n".join(
        line
        for p in sorted(B12X_ROOT.rglob("*.py"))
        if "__pycache__" not in p.parts
        for line in p.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    )
    pruned_flags = (
        "B12X_MLA_PREFILL_DSV41_BLK320",
        "B12X_MLA_PREFILL_SWA_DBUF",
        "B12X_MXFP8_PREFILL128X256_V2",
        "B12X_MXFP8_PREFILL128X256_STREAMK",
        "B12X_MXFP8_PREFILL128X256_SWIGLU",
        "B12X_DSA_CAND_BLOCK8_OPT",
        "B12X_DSA_MQ_INLINE_MERGE",
        "B12X_DSA_INDEXER_PAGE_PREFETCH",
        "B12X_DSA_MXFP4_OMMA_REORDER",
        "B12X_PREQUANT_LPT_BUCKETS",
        "B12X_MHC_RES_CS_STORE",
        "B12X_MHC_DECODE_TILE_M64",
        "B12X_MHC_SPLIT_FUSED_M18",
        "B12X_W4A8_P2_L2_MULTITILE",
        "B12X_PCIE_DMA_RS_PHASE_LOCK",
        "B12X_PCIE_A2A_ZERO_SM",
    )
    for flag in pruned_flags:
        assert flag not in all_code, f"Pruned dead flag still present in b12x code: {flag}"

    active_winners = (
        "B12X_MLA_PREFILL_SWA32_PIPE",
        "B12X_PCIE_DMA_MEMOP_SYNC",
        "B12X_W4A8_P1_GROUP_N",
        "B12X_W4A8_L2_MULTITILE",
        "B12X_W4A8_LDMATRIX_FUSED_MMA",
        "B12X_W4A8_LDSM_WARP_FENCE",
        "B12X_PCIE_DCP_GATHER_PULL",
        "B12X_MHC_POSTY_EARLY_PDL",
    )
    for flag in active_winners:
        assert flag in all_code, f"Active DS41 winner flag missing from b12x code: {flag}"
