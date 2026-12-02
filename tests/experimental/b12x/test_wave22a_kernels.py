"""CPU unit and contract tests for Wave 22A flashinfer/b12x changes.

Strictly CPU-only (safe under ``CUDA_VISIBLE_DEVICES=""``). Covers:
1. S1 (flashinfer#200 + #198): Unified fenced ``b12x._lib.pipeline`` across all
   9 SM120 TMA kernel families, removal of ``attention/_shared/cute/pipeline.py``,
   wide-tile ``MTPPrefillBf16GemmKernel``, and monotonic compile spec bumps
   preserving Wave 19 ``strided_a`` separation and Wave 21 local patches.
2. S2 (flashinfer#199 + #67): AST ``TuningContract.source_fingerprint`` invalidation,
   rank-symmetric MoE query scale-flag gating, ``@program_cache`` on
   ``mla_compress._cute.compile_compress``, and monotonic contract version bumps.
3. S3: SM120 PCIe all-warp coherence (``_membar_sys()``, ``_fence_acquire_sys()``,
   ``st_relaxed_sys_global_v4_u32``) on ``_oneshot_cute.py``
   ``remote_push_simple`` and ``tp2_remote_push_simple``, spec v11.
4. D2: NVFP4 Draft LM Head ``tile_m=32`` 3x weight-reload fix — ``(128, 128)``
   ``DenseGemmKernel`` NVFP4 A16 tile, SMEM budget ``<= 101,376 B``, and
   ``tile_m=64`` (M=48) / ``tile_m=128`` (M=80) selection for Draft LM Head
   ``(N=43136, K=5120)``.
5. D3: ``ClusterMhcPostYNorm`` ``split_lagged_cluster_size`` capped to 4 for
   ``M <= 24`` and 1 for ``M > 24`` (preventing 188-CTA starvation at ``M=47``),
   preserving ``15945f89`` ``griddepcontrol_wait()``.
6. D5 (flashinfer#197 + #188 + #176): underoccupied MXFP8 split-K
   (``non_split_ctas < sm_count``), unswapped TMA ``evict_first`` racing on
   SM120 + ``load_path=None`` regression guard, PDL-safe coherent loads in
   ``bf16_gemv/_kernel.py``, MLA decode KV ``L2::evict_first``, ``#188``
   ``mma_warps=8`` & compact TMA A16 candidates, and ``#176`` 128 MiB hot-L2
   ``bf16_gemv`` gating.
7. P4: ``_Add3Launch`` ``gridX`` cap raised from ``64`` to ``188`` in
   ``comm/pcie/_dma_kernels.py`` while keeping ``dma_add`` capped at ``64``.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path
from types import SimpleNamespace

import cutlass

from b12x.preparation import DeviceIdentity

RTX_PRO_6000 = DeviceIdentity(
    "nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"
)
GB10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")

_B12X_ROOT = (
    Path(__file__).resolve().parents[3] / "flashinfer" / "experimental" / "b12x"
)


def _assert_spec_version(file_rel: str, spec_name: str, expected_version: int) -> None:
    text = (_B12X_ROOT / file_rel).read_text()
    # Strip line comments so multi-line KernelCompileSpec.from_key/from_fields calls match cleanly.
    stripped = re.sub(r"#[^\n]*", "", text)
    pattern = rf'KernelCompileSpec\.from_(?:key|fields)\(\s*"{re.escape(spec_name)}"\s*,\s*(\d+)'
    matches = [int(m.group(1)) for m in re.finditer(pattern, stripped)]
    assert any(v >= expected_version for v in matches), (
        f"{file_rel}: expected KernelCompileSpec.from_key/from_fields({spec_name!r}, >={expected_version}), "
        f"found {matches}"
    )


# ---------------------------------------------------------------------------
# 1. S1: flashinfer#200 fenced TMA/async pipelines + #198 wide-tile MTP prefill
# ---------------------------------------------------------------------------


def test_s1_pr200_fenced_pipelines_all_9_tma_families_cpu():
    from b12x._lib import pipeline as b12x_pipeline
    from b12x.norm.mhc import _kernels as mhc_kernels
    from b12x.sequence.mtp_feedback import _cute_prefill as mtp_prefill

    # Legacy duplicate attention pipeline wrapper must be removed.
    assert not (_B12X_ROOT / "attention" / "_shared" / "cute" / "pipeline.py").exists()

    # Unified pipeline wrappers emit fence_view_async_shared before empty.arrive.
    for cls in (b12x_pipeline.PipelineAsync, b12x_pipeline.PipelineTmaAsync):
        src = inspect.getsource(cls.consumer_release)
        assert "cute.arch.fence_view_async_shared(" in src
        assert "sync_object_empty.arrive(" in src
        assert src.index("cute.arch.fence_view_async_shared(") < src.index(
            "sync_object_empty.arrive("
        )

    # All 9 TMA kernel families must use b12x._lib.pipeline (or explicit
    # fence_view_async_shared) and never import cutlass.pipeline directly.
    tma_family_files = [
        # 1. Dense GEMM (FP4/FP8/MXFP6)
        _B12X_ROOT / "_lib" / "dense_gemm" / "kernel.py",
        # 2. MoE dynamic
        _B12X_ROOT / "moe" / "_shared" / "kernels" / "dynamic" / "kernel.py",
        # 3. norm/mhc
        _B12X_ROOT / "norm" / "mhc" / "_kernels.py",
        # 4. gemm/bf16_gemv (prefill + vocab_summary)
        _B12X_ROOT / "gemm" / "bf16_gemv" / "_prefill.py",
        _B12X_ROOT / "gemm" / "bf16_gemv" / "_vocab_summary.py",
        # 5. attention/paged
        _B12X_ROOT / "attention" / "paged" / "forward_paged.py",
        _B12X_ROOT / "attention" / "paged" / "forward_extend_generic.py",
        # 6. attention/contiguous
        _B12X_ROOT / "attention" / "_shared" / "contiguous" / "forward.py",
        # 7. attention/dsa_indexer
        _B12X_ROOT / "attention" / "dsa_indexer" / "kernel.py",
        _B12X_ROOT / "attention" / "dsa_indexer" / "contiguous_kernel.py",
        # 8. sequence/mtp_feedback
        _B12X_ROOT / "sequence" / "mtp_feedback" / "_cute_prefill.py",
        # 9. quantization/mxfp6
        _B12X_ROOT / "quantization" / "mxfp6" / "bf16_to_fp6_tma.py",
    ]
    for path in tma_family_files:
        assert path.exists(), f"Missing TMA family file: {path}"
        text = path.read_text()
        assert (
            "b12x._lib.pipeline" in text
            or "from b12x._lib import pipeline" in text
            or "fence_view_async_shared" in text
        ), f"{path} lacks b12x._lib.pipeline or fence_view_async_shared"
        assert "from cutlass.pipeline import" not in text, (
            f"{path} still imports directly from cutlass.pipeline"
        )
        assert "import cutlass.pipeline" not in text, (
            f"{path} still imports cutlass.pipeline directly"
        )

    # Verify #198 wide-tile MTP prefill tier selection is intact.
    assert mtp_prefill.MTPPrefillBf16GemmKernel is not None
    assert mtp_prefill._select_tile_config(64, 5120)[:3] == (64, 64, 3)
    assert mtp_prefill._select_tile_config(256, 5120)[:3] == (128, 64, 3)
    assert mtp_prefill._select_tile_config(1024, 5120)[:3] == (128, 128, 3)

    # Monotonic compile spec versions strictly above both Wave 21.1 and upstream #200.
    _assert_spec_version("_lib/dense_gemm/compile.py", "gemm.dense", 13)
    _assert_spec_version("_lib/dense_gemm/compile.py", "gemm.dense", 14)
    _assert_spec_version("_lib/dense_gemm/compile.py", "gemm.dense.mxfp6", 4)
    _assert_spec_version("_lib/dense_gemm/compile.py", "gemm.dense_fused_quant_a", 5)
    _assert_spec_version(
        "_lib/dense_gemm/compile.py", "gemm.dense_fused_quant_a_grouped", 3
    )
    _assert_spec_version(
        "attention/_shared/contiguous/api.py", "attention.contiguous.forward", 2
    )
    _assert_spec_version(
        "attention/_shared/contiguous/api.py", "attention.contiguous.varlen_forward", 4
    )
    _assert_spec_version("attention/paged/_forward.py", "attention.paged.forward", 28)
    _assert_spec_version("gemm/bf16_gemv/_prefill.py", "gemm.bf16_prefill", 6)
    _assert_spec_version(
        "gemm/bf16_gemv/_vocab_summary.py", "gemm.bf16_vocab_summary.tma_large_m", 4
    )
    _assert_spec_version("moe/fused_moe/_impl.py", "integration.tp_moe.dynamic", 32)
    _assert_spec_version(
        "quantization/mxfp6/__init__.py", "quantization.bf16_to_fp6_tma", 3
    )
    _assert_spec_version(
        "sequence/mtp_feedback/_cute_prefill.py",
        "sequence.mtp_feedback.prefill_bf16_gemm",
        5,
    )
    bf16_mhc_src = inspect.getsource(mhc_kernels._run_mhc_prefill_bf16_project_launch)
    tf32_mhc_src = inspect.getsource(mhc_kernels._run_mhc_prefill_tf32_project_launch)
    assert "KernelCompileSpec.from_key(compile_name, 2, compile_key)" in bf16_mhc_src
    assert "KernelCompileSpec.from_key(compile_name, 9, compile_key)" in tf32_mhc_src


# ---------------------------------------------------------------------------
# 2. S2: flashinfer#199 AST source_fingerprint + MoE rank/layer fix + #67
# ---------------------------------------------------------------------------


def test_s2_pr199_source_fingerprint_moe_gating_and_contract_versions_cpu(tmp_path):
    from b12x._lib import compile_pool
    from b12x._lib.program_cache import program_cache
    from b12x._lib.source_dependencies import SourceDependencies
    from b12x.attention.mla_compress import _cute as mla_compress_cute
    from b12x.gemm import _tuning as dense_tuning
    from b12x.gemm.bf16_gemv import _tuning as bf16_gemv_tuning
    from b12x.gemm.blockscaled import _tuning as blockscaled_tuning
    from b12x.moe.fused_moe import _preparation as moe_prep
    from b12x.moe.fused_moe import _tuning as moe_tuning
    from b12x.norm.mhc import _tuning as mhc_tuning
    from b12x.preparation import Knob, MemoryRequirements, Plan, TuningContract
    from b12x.preparation.session import _declaration_key

    # Monotonic contract bumps strictly above both local & upstream.
    assert moe_tuning.TUNING.candidate_contract_version >= 79
    assert bf16_gemv_tuning.TUNING.candidate_contract_version >= 23
    assert mhc_tuning.TUNING.candidate_contract_version >= 38
    assert dense_tuning.TUNING.candidate_contract_version >= 42
    assert blockscaled_tuning.TUNING.candidate_contract_version >= 68

    # AST fingerprint catches code changes while ignoring comments/whitespace.
    pkg = tmp_path / "b12x"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    src_file = pkg / "mod.py"
    src_file.write_text("TILE = 64\n")
    fp1 = SourceDependencies(pkg).ast_fingerprint((("b12x.mod", src_file),))
    src_file.write_text("# comment only\nTILE = 64\n")
    fp2 = SourceDependencies(pkg).ast_fingerprint((("b12x.mod", src_file),))
    src_file.write_text("TILE = 128\n")
    fp3 = SourceDependencies(pkg).ast_fingerprint((("b12x.mod", src_file),))
    assert fp1 == fp2
    assert fp1 != fp3

    # Changing contract callback source invalidates declaration key even at same version.
    def _make_contract(fn):
        return TuningContract(
            component_id="wave22a.fp.test",
            query_schema_version=1,
            config_schema_version=1,
            candidate_contract_version=1,
            query_fields=frozenset({"m"}),
            config_fields=frozenset({"tile"}),
            encode_query=lambda q: {"m": q},
            encode_config=lambda c: {"tile": c},
            decode_config=lambda d: d["tile"],
            validate_query=lambda q, d: None,
            validate_config=lambda q, c, d: None,
            default_config=lambda q, d: 32,
            knobs=(Knob(name="tile", values=None),),
            parameters=fn,
        )

    c_a = _make_contract(lambda q, d: {"tile": (32, 64)})
    c_b = _make_contract(lambda q, d: {"tile": (32, 64, 128)})
    assert c_a.source_fingerprint != c_b.source_fingerprint
    p_a = Plan(
        contract=c_a,
        query=48,
        _compile_jobs=lambda c, d: (),
        _memory_requirements=lambda c, d: MemoryRequirements(),
        _materialize=lambda s, d: s.config,
    )
    p_b = Plan(
        contract=c_b,
        query=48,
        _compile_jobs=lambda c, d: (),
        _memory_requirements=lambda c, d: MemoryRequirements(),
        _materialize=lambda s, d: s.config,
    )
    assert _declaration_key(p_a) != _declaration_key(p_b)

    # MoE query gates split_fc1_scales/shared_input_scales on active quant_modes.
    moe_prep_src = inspect.getsource(moe_prep._query)
    assert "split_fc1_scales" in moe_prep_src
    assert "shared_input_scales" in moe_prep_src
    assert "quant_modes" in moe_prep_src

    # #67: @program_cache on mla_compress._cute.compile_compress + compile_pool guard.
    assert isinstance(mla_compress_cute.compile_compress, program_cache)
    assert "_planning_artifacts" in inspect.getsource(compile_pool)


# ---------------------------------------------------------------------------
# 3. S3: SM120 PCIe all-warp coherence on _oneshot_cute.py
# ---------------------------------------------------------------------------


def test_s3_oneshot_remote_push_simple_all_warp_sm120_coherence_cpu():
    from b12x.comm.pcie import _oneshot_cute as oneshot

    _assert_spec_version("comm/pcie/_oneshot_cute.py", "comm.pcie.oneshot", 11)

    kernel_src = inspect.getsource(oneshot._OneshotLaunch.kernel)

    # 3a. Multi-rank remote_push_simple path.
    rp_idx = kernel_src.index(
        'if cutlass.const_expr(self._transport == "remote_push_simple"):'
    )
    rp_sync_idx = kernel_src.index(
        'if cutlass.const_expr(self._transport == "remote_push_simple"):', rp_idx + 1
    )
    rp_consume_idx = kernel_src.index(
        'if cutlass.const_expr(self._transport == "remote_push_simple"):',
        rp_sync_idx + 1,
    )

    rp_publish = kernel_src[rp_idx:rp_sync_idx]
    assert "st_relaxed_sys_global_v4_u32(" in rp_publish
    assert "st_global_v4_u32(" not in rp_publish

    rp_sync = kernel_src[rp_sync_idx:rp_consume_idx]
    assert "_fence_acq_rel_sys()" in rp_sync
    assert "cute.arch.sync_threads()" in rp_sync
    assert "st_release_sys_global_v4_u32(" in rp_sync
    assert "ld_acquire_sys_global_v4_u32(" in rp_sync
    assert "_fence_acquire_sys()" in rp_sync
    assert rp_sync.index("_fence_acq_rel_sys()") < rp_sync.index("cute.arch.sync_threads()")
    assert rp_sync.index("cute.arch.sync_threads()") < rp_sync.index(
        "st_release_sys_global_v4_u32("
    )
    assert rp_sync.rindex("cute.arch.sync_threads()") < rp_sync.index(
        "_fence_acquire_sys()"
    )

    rp_consume_end = kernel_src.index("else:", rp_consume_idx)
    rp_consume = kernel_src[rp_consume_idx:rp_consume_end]
    assert "ld_relaxed_sys_global_v4_u32(" in rp_consume
    assert "st_relaxed_sys_global_v4_u32(" in rp_consume
    assert "st_global_v4_u32(" not in rp_consume

    # 3b. TP2 tp2_remote_push_simple path.
    tp2_start = kernel_src.index(
        'if cutlass.const_expr(self._transport == "tp2_remote_push_simple"):'
    )
    tp2_end = kernel_src.index(
        'if cutlass.const_expr(self._transport == "tp2_remote_push"):', tp2_start
    )
    tp2_block = kernel_src[tp2_start:tp2_end]

    membar_pos = tp2_block.index("_fence_acq_rel_sys()")
    first_sync_pos = tp2_block.index("cute.arch.sync_threads()")
    release_pos = tp2_block.index("st_release_sys_global_v4_u32(")
    acquire_pos = tp2_block.index("ld_acquire_sys_global_v4_u32(")
    second_sync_pos = tp2_block.index("cute.arch.sync_threads()", acquire_pos)
    fence_acq_pos = tp2_block.index("_fence_acquire_sys()")
    assert (
        membar_pos
        < first_sync_pos
        < release_pos
        < acquire_pos
        < second_sync_pos
        < fence_acq_pos
    )

    # Peer publish before _membar_sys uses st_relaxed_sys_global_v4_u32 (no bare st_global_v4_u32).
    assert "st_relaxed_sys_global_v4_u32(" in tp2_block[:membar_pos]
    assert "st_global_v4_u32(" not in tp2_block[:membar_pos]
    # Post-fence consume reads peer slot with ld_relaxed_sys and zeroes it with st_relaxed_sys.
    post_fence = tp2_block[fence_acq_pos:]
    assert "ld_relaxed_sys_global_v4_u32(" in post_fence
    assert "st_relaxed_sys_global_v4_u32(" in post_fence


# ---------------------------------------------------------------------------
# 4. D2: NVFP4 Draft LM Head tile_m=32 3x weight-reload fix
# ---------------------------------------------------------------------------


def test_d2_nvfp4_draft_lm_head_tile_m_64_and_128_cpu():
    from b12x._lib.dense_gemm.kernel import DenseGemmKernel
    from b12x.gemm.blockscaled import _tuning as bs

    # DenseGemmKernel.can_implement accepts (128, 128) for weight_only="nvfp4", rejects (128, 64).
    assert DenseGemmKernel.can_implement(
        ab_dtype=cutlass.BFloat16,
        sf_dtype=cutlass.Uint8,
        sf_vec_size=16,
        c_dtype=cutlass.BFloat16,
        mma_tiler_mn=(128, 128),
        cluster_shape_mn=(1, 1),
        n=43136,
        k=5120,
        l=1,
        a_major="k",
        b_major="k",
        c_major="n",
        weight_only="nvfp4",
    )
    assert not DenseGemmKernel.can_implement(
        ab_dtype=cutlass.BFloat16,
        sf_dtype=cutlass.Uint8,
        sf_vec_size=16,
        c_dtype=cutlass.BFloat16,
        mma_tiler_mn=(128, 64),
        cluster_shape_mn=(1, 1),
        n=43136,
        k=5120,
        l=1,
        a_major="k",
        b_major="k",
        c_major="n",
        weight_only="nvfp4",
    )

    # Verify exact SM120 SharedStorage SMEM capacity (<= 101,376 B) for NVFP4 (128, 128)
    # across tile_k in (64, 128, 256) and c_dtype in (BFloat16, Float32), mirroring
    # DenseGemmKernel._compute_stages + epilogue subtiling + 1024B struct alignment.
    def _align1024(nbytes: int) -> int:
        return ((nbytes + 1023) // 1024) * 1024

    smem_cap = 101_376
    for tile_k in (64, 128, 256):
        for c_dtype, c_elem_bytes in ((cutlass.BFloat16, 2), (cutlass.Float32, 4)):
            kernel = DenseGemmKernel(
                sf_vec_size=16,
                mma_tiler_mn=(128, 128),
                cluster_shape_mn=(1, 1),
                mma_k=16,
                tile_k=tile_k,
                weight_only="nvfp4",
            )
            assert kernel.atom_shape == (4, 2, 1)
            assert kernel.num_mma_warps == 8
            assert kernel.threads_per_cta == 288  # 8 MMA warps + 1 TMA warp
            assert kernel.smem_capacity == smem_cap

            a_stage = 128 * tile_k * 2
            b_stage = (128 * tile_k) // 2
            sfb_stage = max(1, tile_k // (16 * 4)) * 512
            sfa_stage = 1
            epi_m, epi_n = 128, 128
            while True:
                epi_bytes = epi_m * epi_n * c_elem_bytes
                raw_ab = ((smem_cap - 1024) - 1024 - epi_bytes) // (
                    a_stage + b_stage + sfa_stage + sfb_stage
                )
                ab_stage = max(0, min(raw_ab, 4))
                if ab_stage > 0:
                    break
                if epi_n // 2 >= 8 * kernel.atom_shape[1]:
                    epi_n //= 2
                elif epi_m // 2 >= 16 * kernel.atom_shape[0]:
                    epi_m //= 2
                else:
                    raise AssertionError(f"NVFP4 (128,128) tk={tile_k} {c_dtype} cannot fit 1 stage")

            off = _align1024(ab_stage * 2 * 8)
            off = _align1024(off + a_stage * ab_stage)
            off = _align1024(off + b_stage * ab_stage)
            off = _align1024(off + sfa_stage * ab_stage)
            off = _align1024(off + sfb_stage * ab_stage)
            total_smem = off + epi_bytes
            assert total_smem <= smem_cap, (
                f"NVFP4 (128,128) tk={tile_k} c={c_dtype} exceeded SM120 SMEM: {total_smem}"
            )
            if tile_k == 64 and c_dtype is cutlass.BFloat16:
                assert ab_stage == 3
                assert (epi_m, epi_n) == (128, 128)
                assert total_smem == 98_304

    # Draft LM Head geometry: (M=32/48/80, N=43136, K=5120) on both RTX (188 SMs) and GB10 (48 SMs).
    for device in (RTX_PRO_6000, GB10):
        # M=32 stays compact (tc_gemv default on SM12x, TMA A16 default tile_m=32).
        q32 = bs.BlockscaledQuery(
            recipe="nvfp4",
            num_tokens=32,
            in_features=5120,
            padded_in_features=5120,
            out_features=43136,
        )
        assert bs._a16_default_config(q32, device).tile_m == 32

        # M=48 -> tile_m=64 and M=80 -> tile_m=128 (eliminating 2x/3x 124.2 MB reloads!).
        for m, expected_tile_m in ((48, 64), (80, 128)):
            query = bs.BlockscaledQuery(
                recipe="nvfp4",
                num_tokens=m,
                in_features=5120,
                padded_in_features=5120,
                out_features=43136,
            )
            default_cfg = bs.TUNING.default_config(query, device)
            assert default_cfg.mode == "a16"
            assert default_cfg.tile_m == expected_tile_m, (
                f"device={device.product_name} M={m}: expected tile_m={expected_tile_m}, "
                f"got {default_cfg.tile_m}"
            )
            assert default_cfg.tile_n == 128
            bs.TUNING.validate_config(query, default_cfg, device)
            choices = [cfg for _, cfg in bs.TUNING.choices(query, device)]
            a16_tile_ms = {c.tile_m for c in choices if c.mode == "a16"}
            assert expected_tile_m in a16_tile_ms, (
                f"device={device.product_name} M={m}: tile_m={expected_tile_m} missing from {a16_tile_ms}"
            )


# ---------------------------------------------------------------------------
# 5. D3: ClusterMhcPostYNorm 188-CTA starvation fix
# ---------------------------------------------------------------------------


def test_d3_cluster_mhc_post_y_norm_cluster_size_threshold_cpu():
    from b12x.norm.mhc import _split_lagged as sl

    # Small batches (<= 24) keep 4-CTA cluster (<= 96 CTAs total).
    for tokens in (1, 8, 16, 24):
        assert sl.split_lagged_cluster_size(tokens) == 4
    # Wider batches (> 24, including C=16 M=47) drop to 1-CTA cluster to avoid
    # 188-CTA hardware cluster-slot starvation alongside concurrent Engram collectives.
    for tokens in (25, 32, 47, 48, 64, 128, 256):
        assert sl.split_lagged_cluster_size(tokens) == 1

    # Verify default precompile list uses (4, 1) and 15945f89 PDL wait guard stays intact.
    compile_src = inspect.getsource(sl._compile_cluster_post_y_norm)
    assert "(4, 1)" in compile_src
    kernel_src = inspect.getsource(sl.ClusterMhcPostYNorm.kernel)
    assert "griddepcontrol_wait()" in kernel_src


# ---------------------------------------------------------------------------
# 6. D5: flashinfer#197 + #188 + #176 remaining hunks
# ---------------------------------------------------------------------------


def test_d5_pr197_underoccupied_splitk_and_evict_first_dense_gemm_cpu():
    from b12x._lib.dense_gemm import preparation as dense_prep
    from b12x.gemm import _tuning as dt

    # Underoccupied MXFP8 split-K: 17 <= max_rows <= tile_m allowed when non_split_ctas < sm_count.
    # N=4096, tile_n=128 -> non_split_ctas = 32 < 188 (SM120) -> split-K allowed at M=32, tile_m=64!
    q_under = dt.DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=32,
        in_features=5120,
        out_features=4096,
        sm_count=188,
    )
    choices_under = [cfg for _, cfg in dt.TUNING.choices(q_under, RTX_PRO_6000)]
    assert any(c.split_k_slices > 1 and c.tile_m >= 32 for c in choices_under), (
        "Expected underoccupied MXFP8 split-K candidate for M=32, N=4096 on 188 SMs"
    )
    # Also evict_first must be raced on SM120 for unswapped TMA when max_rows <= tile_m.
    evict_vals = {
        c.evict_first
        for c in choices_under
        if c.load_path == "tma" and not c.swap_ab and q_under.max_rows <= c.tile_m
    }
    assert evict_vals == {False, True}, (
        f"Expected both evict_first values raced on SM120, got {evict_vals}"
    )

    # On GB10 (sm_count <= 64), default evict_first is True when not rhs_prefetch_ready & max_rows <= tile_m.
    q_gb10 = dt.DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=32,
        in_features=5120,
        out_features=4096,
        sm_count=48,
    )
    default_gb10 = dt.TUNING.default_config(q_gb10, GB10)
    if default_gb10.load_path == "tma" and not default_gb10.swap_ab:
        assert default_gb10.evict_first is True

    # Well-occupied MXFP8 (N=32768 -> 256 CTAs >= 188 SMs) at M=32 must NOT get split-K > 1.
    q_full = dt.DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=32,
        in_features=5120,
        out_features=32768,
        sm_count=188,
    )
    choices_full = [cfg for _, cfg in dt.TUNING.choices(q_full, RTX_PRO_6000)]
    assert all(c.split_k_slices == 1 for c in choices_full), (
        "Well-occupied M=32 N=32768 MXFP8 should stay split_k_slices=1"
    )

    # Regression guard for our D5-fix: _lower_dense_gemm must NOT reject _evict_first=True
    # when load_path is None (defaults to "tma"), e.g. wo_projection.
    lower_src = inspect.getsource(dense_prep._lower_dense_gemm)
    assert (
        'load_path is not None and load_path != "tma"' in lower_src
        or "load_path is not None and load_path != 'tma'" in lower_src
    )
    assert "swap_ab is True" in lower_src


def test_d5_pr197_pdl_safe_bf16_gemv_and_mla_evict_first_cpu():
    from b12x._lib.intrinsics import memory as mem_intr
    from b12x.attention._shared.mla import io as mla_io
    from b12x.gemm.bf16_gemv import _kernel as bf16_kernel

    # Compile specs bumped monotonically.
    _assert_spec_version(
        "gemm/bf16_gemv/_kernel.py", "gemm.bf16_projection.selected", 8
    )
    _assert_spec_version(
        "attention/_shared/mla/kernel.py", "attention.mla.sm120.decode", 60
    )

    # PDL-safe coherent loads in bf16_gemv/_kernel.py when use_pdl=True.
    small_n_src = inspect.getsource(bf16_kernel.SmallNGemvKernel.kernel)
    assert "ld_global_evict_v8_u32(" in small_n_src
    assert "ld_global_nc_evict_v8_u32(" in small_n_src
    assert "coherent_source=self.use_pdl" in small_n_src
    dot_src = inspect.getsource(bf16_kernel._dot_bf16x8)
    assert "ld_global_v4_u32(" in dot_src
    assert "ld_global_nc_v4_u32(" in dot_src

    # All coherent load intrinsics must carry has_side_effects=True so LLVM/ptxas
    # cannot hoist them above griddepcontrol.wait under PDL.
    for fn in (
        mem_intr.ld_global_evict_v8_u32,
        mem_intr.ld_global_evict_v4_u32,
        mem_intr.ld_global_v4_u32,
        mem_intr.ld_global_v2_u32,
        mem_intr.ld_global_bf16,
        mem_intr.ld_global_f32,
    ):
        assert "has_side_effects=True" in inspect.getsource(fn), (
            f"{fn.__name__} missing has_side_effects=True"
        )

    # MLA decode KV gathers: zero bare cp_async_bulk_g2s_mbar( calls in mla/io.py;
    # all KV bulk gathers use cp_async_bulk_g2s_mbar_l2hint + create_l2_evict_first_policy.
    mla_io_src = inspect.getsource(mla_io)
    assert re.search(r"\bcp_async_bulk_g2s_mbar\s*\(", mla_io_src) is None
    assert "cp_async_bulk_g2s_mbar_l2hint" in mla_io_src
    assert "create_l2_evict_first_policy()" in mla_io_src


def test_d5_pr188_mma_warps8_and_pr176_bf16_gemv_hot_l2_cpu():
    from b12x.gemm.bf16_gemv import _tuning as bf16_tuning
    from b12x.gemm.blockscaled import _tuning as bs

    # #188: mma_warps=8 eligible when chunks_per_split > 4 divisible by 8 at M <= 16.
    # K=4096, tile_k=64 -> 64 chunks (divisible by 8, > 4) with split_k=1 -> mma_warps=8!
    q_m16 = bs.BlockscaledQuery(
        recipe="nvfp4",
        num_tokens=16,
        in_features=4096,
        padded_in_features=4096,
        out_features=4096,
    )
    choices_m16 = [cfg for _, cfg in bs.TUNING.choices(q_m16, RTX_PRO_6000)]
    assert any(c.mode == "a16" and c.mma_warps == 8 for c in choices_m16), (
        "Expected #188 mma_warps=8 candidate at M=16, K=4096"
    )

    # #188: compact 6 <= M <= 28 retains TMA A16 candidates alongside TC GEMV.
    q_m12 = bs.BlockscaledQuery(
        recipe="nvfp4",
        num_tokens=12,
        in_features=5120,
        padded_in_features=5120,
        out_features=4096,
    )
    choices_m12 = [cfg for _, cfg in bs.TUNING.choices(q_m12, RTX_PRO_6000)]
    assert any(c.mode == "a16" for c in choices_m12)

    # #176 (449c59d2): hot-L2 128 MiB bf16_gemv split-K gating at M <= 16.
    bf16_src = inspect.getsource(bf16_tuning)
    assert "128 << 20" in bf16_src


# ---------------------------------------------------------------------------
# 7. P4: _Add3Launch gridX cap 64 -> 188
# ---------------------------------------------------------------------------


def test_p4_dma_add3_grid_cap_188_cpu(monkeypatch):
    from b12x.comm.pcie import _dma_kernels as dma

    assert dma._MAX_GRID == 64
    assert dma._ADD3_MAX_GRID == 188

    # Direct helper checks.
    assert dma._grid_for_packs(0, max_grid=dma._ADD3_MAX_GRID) == 1
    assert dma._grid_for_packs(10, max_grid=dma._ADD3_MAX_GRID) == 1
    assert dma._grid_for_packs(655_360, max_grid=dma._ADD3_MAX_GRID) == 188
    assert dma._grid_for_packs(655_360) == 64

    # Mock DmaKernels.dma_add3 vs dma_add launch grid_x (cr_mlp_1: 1024*5120 BF16 = 655,360 packs).
    recorded: dict[str, int] = {}

    def _fake_add3(dst, a, b, c, packs, grid_x, stream):
        recorded["add3_packs"] = packs
        recorded["add3_grid_x"] = grid_x

    def _fake_add(dst, a, b, wait, packs, grid_x, stream):
        recorded["add_packs"] = packs
        recorded["add_grid_x"] = grid_x

    fake_launchers = SimpleNamespace(
        add=(_fake_add, _fake_add, _fake_add),
        wait_add=(_fake_add, _fake_add, _fake_add),
        add3=(_fake_add3, _fake_add3, _fake_add3),
    )
    monkeypatch.setattr(dma, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(dma, "_ptr", lambda dtype, addr, align: addr)

    kernels = object.__new__(dma.DmaKernels)
    kernels._launchers = fake_launchers

    elems = 1024 * 5120  # 5,242,880 BF16 elements = 655,360 16B packs
    kernels.dma_add3(0x1000, 0x2000, 0x3000, 0x4000, elems, 0)
    kernels.dma_add(0x1000, 0x2000, 0x3000, elems, 0)

    assert recorded["add3_packs"] == 655_360
    assert recorded["add3_grid_x"] == 188
    assert recorded["add_packs"] == 655_360
    assert recorded["add_grid_x"] == 64
