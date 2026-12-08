"""CPU-only regression tests for Wave 31.5 upstream cherry-picks and surgical fixes."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
import torch


_B12X_ROOT = Path(__file__).resolve().parents[3] / "flashinfer/experimental/b12x"
_TEST_ROOT = Path(__file__).resolve().parent


def test_pr277_dense_gemm_direct_load_offsets_hoisted_outside_lane0_branch():
    """#277: direct_m1_wo_a_inputs / direct_sfa_prefix / direct_sfb_representative hoist offsets."""
    src = (_B12X_ROOT / "_lib/dense_gemm/kernel.py").read_text()
    tree = ast.parse(src)

    expected_hoisted = {
        "direct_m1_wo_a_inputs": {"a_offset"},
        "direct_sfa_prefix": {"scale_k_tiles", "scale_offset"},
        "direct_sfb_representative": {
            "scale_n_tiles",
            "scale_k_tiles",
            "scale_n_tile",
            "scale_offset",
        },
    }
    found: dict[str, set[str]] = {}

    def _is_const_attr(test: ast.AST, attr_name: str) -> bool:
        return (
            isinstance(test, ast.Call)
            and isinstance(test.func, ast.Attribute)
            and test.func.attr == "const_expr"
            and len(test.args) == 1
            and isinstance(test.args[0], ast.Attribute)
            and test.args[0].attr == attr_name
        )

    def _is_lane_zero_if(stmt: ast.AST) -> bool:
        return (
            isinstance(stmt, ast.If)
            and isinstance(stmt.test, ast.Compare)
            and isinstance(stmt.test.left, ast.Name)
            and stmt.test.left.id == "lane"
        )

    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        for flag, expected_names in expected_hoisted.items():
            if not _is_const_attr(node.test, flag):
                continue
            has_bulk_copy = any(
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Name)
                and sub.func.id.startswith("cp_async_bulk_g2s_mbar")
                for sub in ast.walk(node)
            )
            if not has_bulk_copy:
                continue
            pre_lane0: set[str] = set()
            in_lane0: set[str] = set()
            saw_lane0 = False
            for stmt in node.body:
                if _is_lane_zero_if(stmt):
                    saw_lane0 = True
                    for sub in ast.walk(stmt):
                        if isinstance(sub, ast.Assign):
                            for target in sub.targets:
                                if isinstance(target, ast.Name):
                                    in_lane0.add(target.id)
                elif not saw_lane0 and isinstance(stmt, ast.Assign):
                    for target in stmt.targets:
                        if isinstance(target, ast.Name):
                            pre_lane0.add(target.id)
            assert saw_lane0, f"missing lane == Int32(0) branch under {flag}"
            assert expected_names <= pre_lane0, (
                f"{flag} must assign {expected_names} before lane==0 branch; got {pre_lane0}"
            )
            assert not (expected_names & in_lane0), (
                f"{flag} must not assign {expected_names} inside lane==0 branch"
            )
            found[flag] = pre_lane0

    assert set(found) == set(expected_hoisted)


@pytest.mark.parametrize("initialize", [True, False])
def test_pr276_paged_scratch_never_marks_merge_state_preinitialized_cpu(
    initialize: bool, monkeypatch
):
    """#276: shared paged scratch must keep fused_indexer_merge_state_preinitialized=False."""
    from b12x.attention.dsa_indexer import fused_indexer as fused_mod
    from b12x.attention.dsa_indexer.scratch import (
        B12XIndexerPagedScratchCaps,
        plan_indexer_paged_scratch,
    )

    real_resolve = fused_mod.resolve_fused_indexer_path
    monkeypatch.setattr(
        fused_mod,
        "resolve_fused_indexer_path",
        lambda **kw: real_resolve(**{**kw, "compute_capability": (12, 0)}),
    )

    caps = B12XIndexerPagedScratchCaps(
        device=torch.device("cpu"),
        num_q_heads=32,
        max_q_rows=2,
        max_page_table_width=32,
        topk=512,
        page_size=64,
        mode="decode",
        route="paged_fused",
    )
    plan = plan_indexer_paged_scratch(caps)
    spec = plan.scratch_specs()[0]
    shared_scratch = torch.full(spec.shape, 255, dtype=spec.dtype)
    pt = torch.zeros((2, 32), dtype=torch.int32)
    seqlens = torch.full((2,), 32 * 64, dtype=torch.int32)
    active_width = torch.tensor([32 * 64], dtype=torch.int32)
    binding = plan.bind(
        scratch=shared_scratch,
        real_page_table=pt,
        cache_seqlens_int32=seqlens,
        active_width=active_width,
        _initialize=initialize,
    )
    assert binding.route == "paged_fused"
    assert binding.scratch.fused_indexer_merge_state is not None
    assert binding.scratch.fused_indexer_merge_state_preinitialized is False
    # Neither initialize=True nor initialize=False assumes bind-time zeroing of merge_state.
    assert bool((binding.scratch.fused_indexer_merge_state.view(torch.uint8) == 255).all())


def test_pr278_csf_preparation_clamps_mxfp4_a16_to_183_and_a8_to_247():
    """#278: prepare_csf_block_weights clamps MXFP4-CSF E8M0 scale table to 183 for A16 and 247 for A8."""
    from b12x.moe._shared.kernels.w4a16.prepare import _E8M0_K32_BF16_MAX_SCALE_BYTE
    from b12x.moe.fused_moe import _csf_preparation as csf_prep

    assert _E8M0_K32_BF16_MAX_SCALE_BYTE == 183
    src = inspect.getsource(csf_prep.prepare_csf_block_weights)
    assert "_E8M0_K32_BF16_MAX_SCALE_BYTE" in src
    assert "if mode is ActivationMode.A16:" in src
    assert "clamp = 247" in src


@pytest.mark.parametrize("hidden,expected_chunk_k", [(64, 32), (128, 32), (2560, 64)])
def test_pr285_tensor_core_router_kernel_restores_project_tile(
    hidden: int, expected_chunk_k: int
):
    """#285: TensorCoreRouterKernel restores project_tile for both chunk_k=32 and chunk_k=64."""
    from b12x.moe._router_projection import TensorCoreRouterKernel

    kernel = TensorCoreRouterKernel(hidden=hidden, experts=64, top_k=8, rows_per_tile=8)
    assert hasattr(kernel, "project_tile")
    assert callable(kernel.project_tile)
    assert kernel.chunk_k == expected_chunk_k


def test_pr272_surgical_pcie_dcp_pinning_and_preserve_wave31_defaults(monkeypatch):
    """#272 surgical: PcieQuery.call pins gather_pull while preserving TP=3 pull default & _small_n_excludes_torch."""
    from b12x.comm.pcie import _dcp_a2a_cute as cute
    from b12x.comm.pcie import _dcp_preparation as dcp_prep
    from b12x.gemm.bf16_gemv import _tuning as gemv_tuning

    # Preserve Wave 31.4 _small_n_excludes_torch in bf16_gemv/_tuning.py.
    assert hasattr(gemv_tuning, "_small_n_excludes_torch")

    monkeypatch.delenv("B12X_PCIE_DCP_GATHER_PULL", raising=False)
    monkeypatch.delenv("B12X_PCIE_DCP_GATHER_PULL_MIN_BYTES", raising=False)

    fake_rt = SimpleNamespace(
        device=torch.device("cpu"),
        world_size=3,
        rank=0,
        max_batch_size=16,
        total_heads=48,
        heads_per_rank=16,
        head_dim=512,
        query_head_dim=512,
        _slot_bytes=65536,
        _signal_ptrs=(1, 2, 3),
        _threads_override=0,
        _block_limit_override=0,
        _resolve_launch_config=lambda *, threads, block_limit, max_threads=512: (
            min(threads, max_threads),
            block_limit,
        ),
    )
    local_in = torch.empty((2, 16, 512), dtype=torch.bfloat16)

    q_default = dcp_prep.query_from_runtime(
        fake_rt,
        surface="DcpAllToAll.all_gather_heads",
        call={"local_input": local_in},
    )
    # TP=3 defaults to gather_pull=True and is pinned into PcieQuery.call.
    assert q_default.call["gather_pull"] is True

    monkeypatch.setenv("B12X_PCIE_DCP_GATHER_PULL", "0")
    q_push = dcp_prep.query_from_runtime(
        fake_rt,
        surface="DcpAllToAll.all_gather_heads",
        call={"local_input": local_in},
    )
    assert q_push.call["gather_pull"] is False

    # _get_compiled_all_gather_heads has context_key and accepts explicit gather_pull.
    assert callable(getattr(cute._get_compiled_all_gather_heads, "cache_clear", None))
    assert cute._gather_pull_context_key(3, 0, 256, True, gather_pull=True) == (
        True,
        4096,
    )
    assert cute._gather_pull_context_key(3, 0, 256, True, gather_pull=False) == (
        False,
        0,
    )


def test_pr272_surgical_mhc_cluster_post_y_norm_compile_time_capture(monkeypatch):
    """#272 surgical: _compile_cluster_post_y_norm caches with context_key and avoids per-call os.environ reads."""
    from b12x.norm.mhc import _split_lagged as sl

    assert callable(getattr(sl._compile_cluster_post_y_norm, "cache_clear", None))
    monkeypatch.delenv("B12X_MHC_POST_YNORM_CLUSTER4_MAX_M", raising=False)
    monkeypatch.delenv("B12X_MHC_POST_YNORM_CLUSTER2_MAX_M", raising=False)
    assert sl._cluster_post_y_norm_context_key(
        0, 5120, False, 1e-6, torch.bfloat16
    ) == (41, 64)
    assert (
        sl._cluster_post_y_norm_context_key(
            0, 5120, False, 1e-6, torch.bfloat16, cluster_size=4
        )
        == ()
    )

    monkeypatch.setenv("B12X_MHC_POST_YNORM_CLUSTER4_MAX_M", "24")
    monkeypatch.setenv("B12X_MHC_POST_YNORM_CLUSTER2_MAX_M", "48")
    assert sl._cluster_post_y_norm_context_key(
        0, 5120, False, 1e-6, torch.bfloat16
    ) == (24, 48)
    assert sl._select_split_lagged_cluster_size(24, cluster4_max_m=24, cluster2_max_m=48) == 4
    assert sl._select_split_lagged_cluster_size(25, cluster4_max_m=24, cluster2_max_m=48) == 2
    assert sl._select_split_lagged_cluster_size(49, cluster4_max_m=24, cluster2_max_m=48) == 1

    # Verify run() inside _compile_cluster_post_y_norm does NOT call split_lagged_cluster_size
    # (which reads os.environ) and keeps our (4, 2, 1) cluster_sizes.
    src = inspect.getsource(sl._compile_cluster_post_y_norm)
    assert "(4, 2, 1)" in src
    run_body = src.split("def run(", maxsplit=1)[1]
    assert re.search(r"(?<!_select_)split_lagged_cluster_size\(", run_body) is None
    assert "_select_split_lagged_cluster_size(" in run_body


def test_pr283_mla_prefill_mg_defensive_validation_cpu():
    """#283 defensive polish: reject output+out_mxfp8, device mismatch, bad dtype, unaligned pointers."""
    from b12x.attention._shared.mla.prefill import run_unified_prefill
    from b12x.attention._shared.mla.prefill_mg import (
        _sparse_mla_prefill_mg_flat_launch,
        run_unified_prefill_mg,
    )
    from b12x.attention._shared.mla.traits import ComputeMode, ModelType, ScaleFormat

    num_tokens, heads, topk = 4, 32, 64
    q = torch.zeros((num_tokens, heads, 512), dtype=torch.bfloat16)
    kv = torch.zeros((4, 64, 584), dtype=torch.uint8)
    idx = torch.zeros((num_tokens, topk), dtype=torch.int32)
    lengths = torch.full((num_tokens,), topk, dtype=torch.int32)
    sink = torch.zeros((heads,), dtype=torch.float32)
    lse = torch.zeros((num_tokens, heads), dtype=torch.float32)
    angles = torch.zeros((num_tokens, 64), dtype=torch.float32)
    bf16_out = torch.zeros((num_tokens, heads, 512), dtype=torch.bfloat16)

    # Valid aligned MXFP8 outputs: 2 groups x 16 heads/group (group_width=8192).
    vals_ok = torch.zeros((2, num_tokens, 16 * 512), dtype=torch.float8_e4m3fn)
    sc_ok = torch.zeros((2, 1, 16 * 4, 32, 4, 4), dtype=torch.float8_e8m0fnu)

    def _call_flat(**overrides):
        kwargs = dict(
            q=q,
            kv_flat=kv.reshape(-1),
            topk_indices=idx,
            topk_length=lengths,
            attn_sink_t=sink,
            output=None,
            lse_out=lse,
            extra_kv_flat=kv.reshape(-1),
            extra_indices_t=idx,
            extra_len_t=lengths,
            sm_scale=0.1,
            latent_scale=1.0,
            page_block_size=64,
            topk=topk,
            num_tiles=1,
            stride_kv_block=64 * 584,
            has_sink=False,
            compute_mode=int(ComputeMode.BF16),
            mg_n_hg=2,
            model_type=int(ModelType.DSV41),
            scale_format=int(ScaleFormat.NVFP4_E4M3),
            fp8_rope=False,
            has_extra=False,
            extra_topk=0,
            num_main_tiles=0,
            pbs_extra=1,
            stride_extra_kv_block=0,
            row_xor=False,
            out_mxfp8_values=vals_ok,
            out_mxfp8_scale_mma=sc_ok,
            inv_rope_angles=angles,
            mxfp8_heads_per_group=16,
        )
        kwargs.update(overrides)
        return _sparse_mla_prefill_mg_flat_launch(**kwargs)

    # 1. Simultaneous output + out_mxfp8_values rejected across all entrypoints.
    with pytest.raises(ValueError, match="mutually exclusive"):
        _call_flat(output=bf16_out)
    with pytest.raises(ValueError, match="mutually exclusive"):
        run_unified_prefill_mg(
            q=q,
            kv_cache=kv,
            topk_indices=idx,
            sm_scale=0.1,
            page_block_size=64,
            output=bf16_out,
            compute_mode=ComputeMode.BF16,
            mg_n_hg=2,
            model_type=ModelType.DSV41,
            scale_format=ScaleFormat.NVFP4_E4M3,
            out_mxfp8_values=vals_ok,
            out_mxfp8_scale_mma=sc_ok,
            inv_rope_angles=angles,
        )
    with pytest.raises(ValueError, match="mutually exclusive"):
        run_unified_prefill(
            q=q,
            kv_cache=kv,
            topk_indices=idx,
            sm_scale=0.1,
            page_block_size=64,
            output=bf16_out,
            out_mxfp8_values=vals_ok,
            out_mxfp8_scale_mma=sc_ok,
            inv_rope_angles=angles,
        )

    # 2. Device mismatch rejected.
    vals_meta = torch.empty(vals_ok.shape, dtype=torch.float8_e4m3fn, device="meta")
    with pytest.raises(ValueError, match="reside on q.device"):
        _call_flat(out_mxfp8_values=vals_meta)
    sc_meta = torch.empty(sc_ok.shape, dtype=torch.float8_e8m0fnu, device="meta")
    with pytest.raises(ValueError, match="reside on q.device"):
        _call_flat(out_mxfp8_scale_mma=sc_meta)

    # 3. Non-float8_e4m3fn values dtype and non-1B scale dtype rejected.
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        _call_flat(out_mxfp8_values=vals_ok.view(torch.uint8))
    with pytest.raises(ValueError, match="float8_e8m0fnu or uint8"):
        _call_flat(out_mxfp8_scale_mma=torch.zeros(sc_ok.shape, dtype=torch.int16))

    # 4. Unaligned (< 4B) pointers rejected for both values and scale_mma.
    vals_unaligned = torch.empty(vals_ok.numel() + 1, dtype=torch.uint8)[1:].view(
        torch.float8_e4m3fn
    ).view(vals_ok.shape)
    assert vals_unaligned.data_ptr() % 4 != 0
    with pytest.raises(ValueError, match="4-byte aligned"):
        _call_flat(out_mxfp8_values=vals_unaligned)

    sc_unaligned = torch.empty(sc_ok.numel() + 1, dtype=torch.uint8)[1:].view(
        torch.float8_e8m0fnu
    ).view(sc_ok.shape)
    assert sc_unaligned.data_ptr() % 4 != 0
    with pytest.raises(ValueError, match="4-byte aligned"):
        _call_flat(out_mxfp8_scale_mma=sc_unaligned)


def test_pr289_v41_mla_test_matches_single_pass_reference_precision():
    """#289: V4.1 test passes `not plan.selection.config.single_pass` to qk_fp8/round_split_outputs."""
    src = (_TEST_ROOT / "attention/test_compressed_sparse_mla_v41.py").read_text()
    assert "qk_fp8=mode == \"decode\" and not plan.selection.config.single_pass" in src
    assert "mode == \"decode\" and not plan.selection.config.single_pass" in src
