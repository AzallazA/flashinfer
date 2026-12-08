"""CPU-only verification suite for Wave 25 b12x kernel & policy changes.

Covers:
  - PF25-4: B12X_MOE_W4A8_CSF_INLINE_PHASE2 default "0", #200 WAR fences intact,
            and B12X_CSF_PREFILL_MIN_GROUPS_PER_TASK (b=256 on full-expert prefill).
  - DN25-2: Hierarchical & dense DSA merge register-first prefilter
            (B12X_DSA_HIER_PREFILTER) with bit-exact tie/overflow simulation.
  - DN25-3: ClusterMhcPostYNorm cluster4/cluster2 cliffs (40 / 64) + cluster_size=2.
  - DN25-4a: M-gated MLA reg-direct merge max chunks (4 for small M, 5 for M >= 19).
  - DN25-6: DSA FillFunctor double-zero bugfix (Tier A) & persistent_merge_state
            zero-UB hook (Tier B).
  - DN25-8: NVFP4MultiRowTCGemvKernel extended to M <= 80 (B12X_NVFP4_TC_GEMV_MAX_ROWS)
            with SMEM-budgeted chunk_k=128 and 2-M-warp (256-thread) support.
  - DN25-9: B12X_PCIE_ONESHOT_BLOCK_LIMIT (default 24, 16/24/64 tunable) and
            Engram M=25..48 DenseGemm policy (B12X_DENSE_GEMM_ENGRAM_M32_POLICY).
  - DN25-12: Opt-in B12X_BF16_GEMV_LARGE_M_OPT for non-16-aligned LM Head M=36, 41.
"""

from __future__ import annotations

import ast
import inspect
import pathlib
import random
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

B12X_ROOT = (
    pathlib.Path(__file__).resolve().parents[3]
    / "flashinfer"
    / "experimental"
    / "b12x"
)


def _sm120_device(sm_count: int = 188):
    return SimpleNamespace(
        vendor="nvidia",
        compute_capability=(12, 0),
        sm_count=sm_count,
        identity=SimpleNamespace(
            vendor="nvidia",
            compute_capability=(12, 0),
            sm_count=sm_count,
        ),
    )


# ---------------------------------------------------------------------------
# PF25-4: W4A8 Phase2 csf_inline_phase2 gate + #200 WAR fences + CSF b=256
# ---------------------------------------------------------------------------


def test_pf25_4_w4a8_prefill_csf_inline_env_and_tuning(monkeypatch):
    from b12x.moe.fused_moe import _impl, _tuning

    monkeypatch.delenv("B12X_MOE_W4A8_PREFILL_CSF_INLINE", raising=False)
    assert _impl.moe_w4a8_prefill_csf_inline_enabled() is False

    monkeypatch.setenv("B12X_MOE_W4A8_PREFILL_CSF_INLINE", "1")
    assert _impl.moe_w4a8_prefill_csf_inline_enabled() is True
    monkeypatch.setenv("B12X_MOE_W4A8_PREFILL_CSF_INLINE", "0")
    assert _impl.moe_w4a8_prefill_csf_inline_enabled() is False

    assert _tuning.TUNING.candidate_contract_version >= 84

    # Verify both _csf_inline_eligible and _csf_inline_phase2_eligible honor the gate on prefill.
    from b12x.preparation import FrozenMapping

    q = _tuning.MoeDecodeQuery(
        quant_mode="w4a8_mx",
        quant_modes=("w4a8_mx",),
        source_format="fp4_e8m0_k32",
        activation="silu",
        io_dtype="bfloat16",
        num_experts=384,
        hidden_size=5120,
        intermediate_size=1536,
        top_k=8,
        num_tokens=9216,
        routed_rows=9216 * 8,
        route_num_experts=None,
        route_logits_dtype=None,
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=None,
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        w13_layout="nvfp4_csf",
        weight_layouts=("qmma_repacked", "nvfp4_csf"),
        w4a16_weight_layout=None,
        w4a16_scale_format=None,
        w4a16_block_size_m=None,
        fast_math=False,
        numerical_recipe=None,
        controls=FrozenMapping(),
        csf_inline_scales=True,
    )
    cfg_dyn = _tuning.MoeDecodeConfig(
        backend="dynamic",
        route_planner="triton",
        max_active_clusters=None,
        dynamic_tile_m=128,
        csf_inline_scales=False,
    )
    monkeypatch.setenv("B12X_MOE_W4A8_PREFILL_CSF_INLINE", "0")
    assert _tuning._csf_inline_eligible(q, cfg_dyn) is False
    assert _tuning._csf_inline_phase2_eligible(q, cfg_dyn) is True
    configs_off = [cfg for _, cfg in _tuning.TUNING.choices(q, _sm120_device())]
    assert configs_off
    assert all(
        (not c.csf_inline_scales)
        and c.csf_inline_phase2
        and c.dynamic_tile_m == 128
        and c.max_active_clusters is None
        for c in configs_off
    )

    monkeypatch.setenv("B12X_MOE_W4A8_PREFILL_CSF_INLINE", "1")
    assert _tuning._csf_inline_eligible(q, cfg_dyn) is True
    assert _tuning._csf_inline_phase2_eligible(q, cfg_dyn) is True


def test_pf25_4_war_fences_intact():
    """Audit #200 fence_view_async_shared() WAR fences remain 100% intact."""
    expected_min = {
        "moe/_shared/kernels/w4a8_phase1.py": 3,
        "moe/_shared/kernels/w4a8_phase2.py": 3,
        "moe/_shared/kernels/dynamic/kernel.py": 4,
    }
    for rel, minimum in expected_min.items():
        src = (B12X_ROOT / rel).read_text()
        tree = ast.parse(src)
        count = sum(
            1
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "fence_view_async_shared"
        )
        assert count >= minimum, f"{rel} has {count} WAR fences, expected >= {minimum}"


def test_pf25_4_csf_prefill_min_groups_per_task(monkeypatch):
    from b12x._lib.quant import csf_blocks_tuning as csf

    monkeypatch.delenv("B12X_CSF_PREFILL_MIN_GROUPS_PER_TASK", raising=False)
    assert csf.csf_prefill_min_groups_per_task() == 8
    assert csf.TUNING.candidate_contract_version >= 2

    first = (4608, 160, 1, 9, 160, 4608, 384, 1, 1)
    second = (5120, 72, 1, 9, 72, 5120, 384, 1, 1)

    for routes in (12288, 18432):
        q = csf.CsfExpansionQuery(first, second, routes, "int32", autotune_effort="default")
        cfg = csf.TUNING.configure(q, device=None)
        groups = {c.groups_per_task for _, c in csf.TUNING.iterate(cfg)}
        assert groups == {8, 16, 32}
        assert cfg.default.groups_per_task == 8

    # Rollback to legacy groups_per_task >= 2 via env var.
    monkeypatch.setenv("B12X_CSF_PREFILL_MIN_GROUPS_PER_TASK", "2")
    q18k = csf.CsfExpansionQuery(first, second, 18432, "int32", autotune_effort="default")
    groups_legacy = {
        c.groups_per_task
        for _, c in csf.TUNING.iterate(csf.TUNING.configure(q18k, device=None))
    }
    assert groups_legacy == {2, 4, 8, 16, 32}

    # Non-full-expert decode routes are unaffected by the prefill gate.
    monkeypatch.delenv("B12X_CSF_PREFILL_MIN_GROUPS_PER_TASK", raising=False)
    q_dec = csf.CsfExpansionQuery(first, second, 390, "int32", autotune_effort="default")
    groups_dec = {
        c.groups_per_task
        for _, c in csf.TUNING.iterate(csf.TUNING.configure(q_dec, device=None))
    }
    assert groups_dec == {2, 4, 8, 16, 32}


# ---------------------------------------------------------------------------
# DN25-2: Hierarchical & dense DSA merge prefilter bit-exactness
# ---------------------------------------------------------------------------


def _sim_trim_top512(keys: list[int], vals: list[int]):
    """Exact mirror of _trim_smem_u16_512 (radix select top-512 by ordered key)."""
    sorted_keys = sorted(keys, reverse=True)
    pivot = sorted_keys[511]
    out_k, out_v = [], []
    above = [i for i, k in enumerate(keys) if k > pivot]
    for i in above:
        out_k.append(keys[i])
        out_v.append(vals[i])
    rem = 512 - len(above)
    for i, k in enumerate(keys):
        if k == pivot and rem > 0:
            out_k.append(k)
            out_v.append(vals[i])
            rem -= 1
    return out_k, out_v, pivot


def _sim_legacy_merge(parts: list[list[tuple[int, int]]]):
    smem_k: list[int] = []
    smem_v: list[int] = []
    cutoff = 0
    trims = 0
    for idx in range(0, len(parts), 2):
        p0 = parts[idx]
        p1 = parts[idx + 1] if idx + 1 < len(parts) else []
        on = len(smem_k)
        if on + len(p0) + len(p1) > 2048:
            smem_k, smem_v, cutoff = _sim_trim_top512(smem_k, smem_v)
            trims += 1
        for k, v in p0 + p1:
            if k > cutoff:
                smem_k.append(k)
                smem_v.append(v)
    if len(smem_k) > 512:
        smem_k, smem_v, cutoff = _sim_trim_top512(smem_k, smem_v)
        trims += 1
    return smem_k, smem_v, cutoff, trims


def _sim_prefilter_merge(parts: list[list[tuple[int, int]]]):
    smem_k: list[int] = []
    smem_v: list[int] = []
    cutoff = 0
    trims = 0
    for idx in range(0, len(parts), 2):
        p0 = parts[idx]
        p1 = parts[idx + 1] if idx + 1 < len(parts) else []
        # Register-first prefilter against current cutoff (strict >).
        kept = [(k, v) for k, v in p0 + p1 if k > cutoff]
        accepted = len(kept)
        if accepted > 0:
            on = len(smem_k)
            if on + accepted > 2048:
                smem_k, smem_v, cutoff = _sim_trim_top512(smem_k, smem_v)
                trims += 1
                kept = [(k, v) for k, v in kept if k > cutoff]
            for k, v in kept:
                smem_k.append(k)
                smem_v.append(v)
    if len(smem_k) > 512:
        smem_k, smem_v, cutoff = _sim_trim_top512(smem_k, smem_v)
        trims += 1
    return smem_k, smem_v, cutoff, trims


def test_dn25_2_dsa_prefilter_env_and_bit_exact_simulation(monkeypatch):
    from b12x.attention.dsa_indexer import (
        _mxfp4_preparation,
        hierarchical_fused,
        mxfp4,
    )

    monkeypatch.delenv("B12X_DSA_HIER_PREFILTER", raising=False)
    assert mxfp4.dsa_hier_prefilter_enabled() is True
    k_on = _mxfp4_preparation._fused_mxfp4_env_key({}, {}, 0)

    monkeypatch.setenv("B12X_DSA_HIER_PREFILTER", "0")
    assert mxfp4.dsa_hier_prefilter_enabled() is False
    k_off = _mxfp4_preparation._fused_mxfp4_env_key({}, {}, 0)
    assert k_on != k_off

    # Verify spec versions bumped via AST.
    tree = ast.parse(
        (B12X_ROOT / "attention/dsa_indexer/_mxfp4_preparation.py").read_text()
    )
    specs = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "from_key"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[1], ast.Constant)
        ):
            specs[node.args[0].value] = node.args[1].value
    assert specs["attention.indexer.mxfp4_multiquery_merge"] == 11
    assert specs["attention.indexer.mxfp4_mq_hier_merge_expand"] == 11

    # Instantiate both kernels with prefilter True/False on CPU (no CUDA launch).
    for pf in (True, False):
        k_dense = mxfp4.MultiQueryFusedMXFP4(heads=32, page_size=64, prefilter=pf)
        assert k_dense.prefilter is pf
        k_hier = hierarchical_fused.MultiQueryHierarchicalMXFP4(
            heads=32, page_size=64, prefilter=pf
        )
        assert k_hier.prefilter is pf

    # Bit-exact simulation across realistic, skewed, rising, and heavy-tie distributions.
    rng = random.Random(2525)
    for case in ("uniform", "decayed_first_hot", "rising_64ctas", "heavy_ties", "all_equal"):
        parts = []
        gid = 0
        num_parts = 64 if case == "rising_64ctas" else 32
        for p_idx in range(num_parts):
            part = []
            for j in range(512):
                if case == "uniform":
                    key = rng.randint(1, 65535)
                elif case == "decayed_first_hot":
                    key = rng.randint(50000, 65535) if p_idx < 6 else rng.randint(1, 10000)
                elif case == "rising_64ctas":
                    # Realistic rising scores: ~150/1024 items per pair beat cutoff,
                    # while 874/1024 are cold background scores.
                    key = (5000 + p_idx * 100) if j < 75 else rng.randint(1, 500)
                elif case == "heavy_ties":
                    key = rng.choice([100, 500, 500, 500, 1000, 5000])
                else:
                    key = 4242
                part.append((key, gid))
                gid += 1
            parts.append(part)

        lk, lv, lcut, ltrims = _sim_legacy_merge(parts)
        pk, pv, pcut, ptrims = _sim_prefilter_merge(parts)

        assert lcut == pcut
        assert len(lk) == len(pk) == 512
        # Every key > cutoff must be 100% identical (exact multiset of (key, val)).
        assert sorted(
            (k, v) for k, v in zip(lk, lv) if k > lcut
        ) == sorted((k, v) for k, v in zip(pk, pv) if k > pcut)
        # Count of keys == cutoff must also match identically.
        assert sum(1 for k in lk if k == lcut) == sum(1 for k in pk if k == pcut)
        assert ptrims <= ltrims
        if case == "rising_64ctas":
            assert ltrims >= 9
            assert ptrims <= 5


# ---------------------------------------------------------------------------
# DN25-3: ClusterMhcPostYNorm cluster cliff (40 / 64) + cluster_size=2
# ---------------------------------------------------------------------------


def test_dn25_3_mhc_post_ynorm_cluster_cliff(monkeypatch):
    from b12x.norm.mhc import _split_lagged as sl

    monkeypatch.delenv("B12X_MHC_POST_YNORM_CLUSTER4_MAX_M", raising=False)
    monkeypatch.delenv("B12X_MHC_POST_YNORM_CLUSTER2_MAX_M", raising=False)
    assert sl.mhc_post_ynorm_cluster4_max_m() == 41
    assert sl.mhc_post_ynorm_cluster2_max_m() == 64

    # Default cliff (Wave 27 DN27-4 lock): <=41 -> 4, 42..64 -> 2, >64 -> 1.
    for m in (1, 16, 24, 25, 36, 40, 41):
        assert sl.split_lagged_cluster_size(m) == 4
    for m in (42, 47, 48, 64):
        assert sl.split_lagged_cluster_size(m) == 2
    for m in (65, 96, 128):
        assert sl.split_lagged_cluster_size(m) == 1

    # Env A/B overrides: 24/64 -> M=36 gets cluster=2; 24/0 -> M=36 gets cluster=1.
    monkeypatch.setenv("B12X_MHC_POST_YNORM_CLUSTER4_MAX_M", "24")
    assert sl.split_lagged_cluster_size(24) == 4
    assert sl.split_lagged_cluster_size(36) == 2
    monkeypatch.setenv("B12X_MHC_POST_YNORM_CLUSTER2_MAX_M", "0")
    assert sl.split_lagged_cluster_size(36) == 1

    # Verify ClusterMhcPostYNorm builds cleanly with cluster_size=2 for all hidden sizes.
    for hidden in sl.SPLIT_LAGGED_HIDDEN_SIZES:
        k = sl.ClusterMhcPostYNorm(
            hidden=hidden,
            pre_only=False,
            norm_eps=1e-6,
            norm_is_bf16=True,
            cluster_size=2,
        )
        assert k.cluster_size == 2
        assert k.packs_per_cta % 4 == 0
        assert 1 <= k.threads <= 1024

    # Verify _compile_cluster_post_y_norm precompiles (4, 2, 1).
    src = inspect.getsource(sl._compile_cluster_post_y_norm)
    assert "(4, 2, 1)" in src


# ---------------------------------------------------------------------------
# DN25-4a: M-gated MLA reg-direct merge max chunks
# ---------------------------------------------------------------------------


def test_dn25_4a_mla_reg_merge_m_gated(monkeypatch):
    from b12x.attention._shared.mla import merge
    from b12x.attention.compressed_sparse_mla import _preparation as mla_prep

    monkeypatch.delenv("B12X_MLA_REG_MERGE_MAX_CHUNKS", raising=False)
    monkeypatch.delenv("B12X_MLA_REG_MERGE_LARGE_M_MIN_M", raising=False)
    monkeypatch.delenv("B12X_MLA_REG_MERGE_LARGE_M_MAX_CHUNKS", raising=False)

    assert merge._mla_reg_merge_max_chunks() == 4
    assert merge._mla_reg_merge_large_m_min_m() == 19
    assert merge._mla_reg_merge_large_m_max_chunks() == 5

    # Small M stays at 4 (protects C=1 M=6 S=10); M >= 19 raises to 5 (enables C=16 M=36 S=5).
    assert merge._mla_reg_merge_max_chunks(6) == 4
    assert merge._mla_reg_merge_max_chunks(18) == 4
    assert merge._mla_reg_merge_max_chunks(19) == 5
    assert merge._mla_reg_merge_max_chunks(36) == 5

    for cls in (
        merge.SparseMLASplitDecodeMergeKernel,
        merge.SparseMLASplitDecodeSinkMergeKernel,
    ):
        k_small = cls(static_num_chunks=5, reg_direct=True, m_hint=6)
        k_large = cls(static_num_chunks=5, reg_direct=True, m_hint=36)
        assert k_small.reg_direct is False
        assert k_large.reg_direct is True

    key_default = mla_prep._compressed_sparse_mla_pdl_key({}, {}, 0)
    monkeypatch.setenv("B12X_MLA_REG_MERGE_LARGE_M_MAX_CHUNKS", "6")
    assert merge._mla_reg_merge_max_chunks(36) == 6
    assert mla_prep._compressed_sparse_mla_pdl_key({}, {}, 0) != key_default


# ---------------------------------------------------------------------------
# DN25-6: DSA FillFunctor double-zero bugfix + persistent_merge_state hook
# ---------------------------------------------------------------------------


def test_dn25_6_dsa_zeroing_and_persistent_merge_state(monkeypatch):
    from b12x.attention import dsa_indexer
    from b12x.attention.dsa_indexer import (
        _mxfp4_preparation as mprep,
        _preparation as prep,
    )

    assert "persistent_merge_state" in prep._MXFP4_OPTIONAL_OPERANDS
    assert hasattr(dsa_indexer, "merge_state_numel")
    assert "merge_state_numel" in dsa_indexer.__all__

    caps = SimpleNamespace(
        device=torch.device("cpu"),
        max_candidates=0,
        max_page_table_width=512,
        page_size=64,
    )
    expected_numel = 8968
    layout = mprep.FusedMXFP4Layout(
        caps=caps,
        views=(("merge_state", (expected_numel,), torch.int32, 0, expected_numel * 4),),
        nbytes=expected_numel * 4 + 255,
    )
    assert layout.merge_state_numel() == expected_numel

    # Allocate dirty CPU scratch buffer (filled with 0x5A) — zero CUDA usage!
    dirty = torch.full((layout.nbytes,), 0x5A, dtype=torch.uint8)
    bind_common = dict(
        page_table=torch.zeros((1, 512), dtype=torch.int32),
        cache_lengths=torch.zeros((1,), dtype=torch.int32),
        active_width=torch.zeros((1,), dtype=torch.int32),
        candidate_indices=None,
        candidate_lengths=None,
        candidate_output=None,
        candidate_output_lengths=None,
    )

    # Tier A: With B12X_DSA_FUSED_SELF_RESET=0 (default), bind MUST NOT zero merge_state!
    monkeypatch.delenv("B12X_DSA_FUSED_SELF_RESET", raising=False)
    rt_no_zero = layout.bind(scratch=dirty, **bind_common)
    assert rt_no_zero.scratch["merge_state"].numel() == expected_numel
    assert torch.all(rt_no_zero.scratch["merge_state"] == 0x5A5A5A5A)

    # Explicit self_reset=True without persistent buffer zeroes scratch merge_state.
    rt_zero = layout.bind(scratch=dirty.clone(), self_reset=True, **bind_common)
    assert torch.all(rt_zero.scratch["merge_state"] == 0)

    # Tier B: persistent_merge_state binds directly without zeroing!
    sentinel = torch.full((expected_numel,), 0x12345678, dtype=torch.int32)
    rt_pers = layout.bind(
        scratch=dirty,
        persistent_merge_state=sentinel,
        self_reset=True,
        **bind_common,
    )
    assert rt_pers.scratch["merge_state"].data_ptr() == sentinel.data_ptr()
    assert torch.all(rt_pers.scratch["merge_state"] == 0x12345678)

    # Validation checks on persistent_merge_state.
    with pytest.raises(TypeError, match="int32"):
        layout.bind(
            scratch=dirty,
            persistent_merge_state=torch.zeros(expected_numel, dtype=torch.int64),
            **bind_common,
        )
    with pytest.raises(ValueError, match="elements"):
        layout.bind(
            scratch=dirty,
            persistent_merge_state=torch.zeros(expected_numel - 1, dtype=torch.int32),
            **bind_common,
        )
    with pytest.raises(ValueError, match="contiguous"):
        layout.bind(
            scratch=dirty,
            persistent_merge_state=torch.zeros(expected_numel * 2, dtype=torch.int32)[::2],
            **bind_common,
        )

    # resolve_fused_mxfp4_kwargs enables self_reset=True automatically when
    # persistent_merge_state operand is declared (unless env explicitly overrides).
    from b12x.attention.dsa_indexer._tuning import DsaIndexerConfig, FusedMXFP4Config

    base_q = SimpleNamespace(
        max_q_rows=36,
        max_candidates=0,
        max_page_table_width=2048,
        page_size=64,
        num_q_heads=32,
        operands={},
    )
    pers_q = SimpleNamespace(
        max_q_rows=36,
        max_candidates=0,
        max_page_table_width=2048,
        page_size=64,
        num_q_heads=32,
        operands={"persistent_merge_state": object()},
    )
    cfg = DsaIndexerConfig(
        backend="mxfp4",
        fused_merge="auto",
        mxfp4=FusedMXFP4Config(ctas_per_row=8, state_reset_pdl=True),
    )
    dev = _sm120_device(188)
    monkeypatch.delenv("B12X_DSA_FUSED_SELF_RESET", raising=False)
    kw_base = mprep.resolve_fused_mxfp4_kwargs(base_q, cfg, dev)
    kw_pers = mprep.resolve_fused_mxfp4_kwargs(pers_q, cfg, dev)
    assert kw_base["self_reset"] is False
    assert kw_pers["self_reset"] is True
    assert kw_pers["state_reset_pdl"] is False
    monkeypatch.setenv("B12X_DSA_FUSED_SELF_RESET", "0")
    assert mprep.resolve_fused_mxfp4_kwargs(pers_q, cfg, dev)["self_reset"] is False

    # MXFP4PreparedState.bind requires persistent_merge_state when plan declared it.
    prepared = mprep.MXFP4PreparedState.__new__(mprep.MXFP4PreparedState)
    prepared.caps = caps
    prepared.query = pers_q
    prepared.config = cfg
    prepared.layout = layout
    prepared.programs = SimpleNamespace(
        facts={"constructor": {"self_reset": True}},
    )
    assert prepared.merge_state_numel == expected_numel
    with pytest.raises(ValueError, match="persistent_merge_state"):
        prepared.bind(
            scratch=dirty,
            q_mxfp4=torch.zeros((1, 32, 64), dtype=torch.uint8),
            q_scales=torch.zeros((1, 32, 4), dtype=torch.uint8),
            query_weights=torch.zeros((1, 32), dtype=torch.bfloat16),
            index_k_cache=torch.zeros((1, 64 * 68), dtype=torch.uint8),
            output_indices=torch.zeros((1, 512), dtype=torch.int32),
            **bind_common,
        )


# ---------------------------------------------------------------------------
# DN25-8: NVFP4MultiRowTCGemvKernel extended to M <= 80
# ---------------------------------------------------------------------------


def test_dn25_8_nvfp4_tc_gemv_m80_and_tuning(monkeypatch):
    from b12x.gemm.blockscaled import _nvfp4_tc_gemv as tc, _tuning as bs_tuning

    monkeypatch.delenv("B12X_NVFP4_TC_GEMV_MAX_ROWS", raising=False)
    assert tc.nvfp4_tc_gemv_max_rows() == 80
    assert bs_tuning.TUNING.candidate_contract_version >= 69

    # SMEM-budgeted chunk_k selection for n_per_cta=64 (<= 48 KiB => >= 2 CTAs/SM).
    assert tc.effective_nvfp4_tc_gemv_chunk_k(5120, 1, 4, 64, max_rows=32) == 256
    assert tc.effective_nvfp4_tc_gemv_chunk_k(5120, 1, 4, 64, max_rows=48) == 256
    assert tc.effective_nvfp4_tc_gemv_chunk_k(5120, 1, 8, 64, max_rows=80) == 128
    assert tc.effective_nvfp4_tc_gemv_chunk_k(5120, 1, 8, 64, max_rows=128) == 64

    assert tc.effective_nvfp4_tc_gemv_warps(5120, 1, 8, 64, max_rows=8) == 4
    assert tc.effective_nvfp4_tc_gemv_warps(5120, 1, 8, 64, max_rows=80) == 8
    assert tc.effective_nvfp4_tc_gemv_warps(5120, 1, 4, 64, max_rows=80) == 4

    # Construct Draft Head kernel [80, 5120] x [43136, 5120] for warps=8 and warps=4.
    for warps, exp_m_warps, exp_mt_pw in ((8, 2, 5), (4, 1, 10)):
        kern = tc.NVFP4MultiRowTCGemvKernel(
            n=43136,
            in_features=5120,
            padded_k=5120,
            max_m_tiles=10,
            split_k=1,
            warps=warps,
            n_per_cta=64,
        )
        assert kern.chunk_k == 128
        assert kern.quarters == 4
        assert kern.warps == warps
        assert kern.m_warps == exp_m_warps
        assert kern.m_tiles_per_warp == exp_mt_pw
        smem_bytes = 2 * kern.stage_u32s * 4
        assert smem_bytes == 40960 <= 49152

    # Bijection check for (warp, mt_local) -> (n_warp, mt, slot_idx) across even & odd M-tiles.
    for max_m_tiles in (2, 5, 10):
        for m_warps in (1, 2):
            m_tiles_per_warp = (max_m_tiles + m_warps - 1) // m_warps
            seen = set()
            for warp in range(4 * m_warps):
                n_warp = warp & 3
                m_warp = warp >> 2
                for mt_local in range(m_tiles_per_warp):
                    mt = mt_local if m_warps == 1 else m_warp + mt_local * m_warps
                    if mt < max_m_tiles:
                        slot_idx = n_warp * max_m_tiles + mt
                        assert (n_warp, mt) not in seen
                        assert 0 <= slot_idx < 4 * max_m_tiles
                        seen.add((n_warp, mt))
            assert len(seen) == 4 * max_m_tiles

    # Tuning contract check for Draft Head [80, 5120] x [43136, 5120] NVFP4.
    dev = _sm120_device(188)
    q_draft = bs_tuning.BlockscaledQuery(
        recipe="nvfp4",
        num_tokens=80,
        in_features=5120,
        padded_in_features=5120,
        out_features=43136,
        activation_mode="a16",
    )
    assert bs_tuning.nvfp4_a16_tc_gemv_eligible(q_draft, dev) is True
    default_cfg = bs_tuning.TUNING.default_config(q_draft, dev)
    assert default_cfg.a16_backend == "tc_gemv"
    assert default_cfg.tile_n == 64
    assert default_cfg.mma_warps == 8
    assert default_cfg.split_k == 1
    bs_tuning.TUNING.validate_config(q_draft, default_cfg, dev)

    # Tuning races both warps=4 and warps=8 TC-GEMV plus TMA A16.
    choices = [cfg for _, cfg in bs_tuning.TUNING.choices(q_draft, dev)]
    tc_warps = {c.mma_warps for c in choices if c.a16_backend == "tc_gemv"}
    assert tc_warps == {4, 8}
    assert any(c.a16_backend == "auto" for c in choices)

    # Env rollback B12X_NVFP4_TC_GEMV_MAX_ROWS=32 disables M=80 cleanly.
    monkeypatch.setenv("B12X_NVFP4_TC_GEMV_MAX_ROWS", "32")
    assert bs_tuning.nvfp4_a16_tc_gemv_eligible(q_draft, dev) is False
    assert bs_tuning.TUNING.default_config(q_draft, dev).a16_backend == "auto"


# ---------------------------------------------------------------------------
# DN25-9: Oneshot CTA Cap + Engram M=36 DenseGemm Policy
# ---------------------------------------------------------------------------


def test_dn25_9_pcie_oneshot_block_limit(monkeypatch):
    from b12x.comm.pcie import _collective_tuning as ct, pcie_oneshot as po

    monkeypatch.delenv("B12X_PCIE_ONESHOT_BLOCK_LIMIT", raising=False)
    assert po.pcie_oneshot_block_limit() == 24
    assert ct.TUNING.candidate_contract_version >= 15

    # _launch_geometry handles 16, 24, 64 cleanly without ValueError!
    for cap, expected_pull in (("16", 16), ("24", 24), ("64", 36)):
        monkeypatch.setenv("B12X_PCIE_ONESHOT_BLOCK_LIMIT", cap)
        assert po.pcie_oneshot_block_limit() == int(cap)
        _, blocks = po._CuTeOneshotBackend._launch_geometry(size_packs=65536)
        assert blocks == expected_pull

    for bad in ("0", "65"):
        monkeypatch.setenv("B12X_PCIE_ONESHOT_BLOCK_LIMIT", bad)
        with pytest.raises(ValueError):
            po.pcie_oneshot_block_limit()
    monkeypatch.delenv("B12X_PCIE_ONESHOT_BLOCK_LIMIT", raising=False)

    # Verify _collective_tuning respects caps 16, 24, 64 on payload-ready modes
    # and distinguishes them in _bucket_key.
    def _make_query(pr_max):
        payload = {
            "surface": "OneshotAllReduce.all_reduce",
            "world_size": 4,
            "rank": 0,
            "topology": "pcie_ipc",
            "call": {
                "dtype": "bfloat16",
                "size_packs": 20480,
                "stage_input": True,
                "threads": 256,
                "blocks": min(16, pr_max),
            },
            "setup": {
                "shape": (36, 5120),
                "payload_ready_max_blocks": pr_max,
            },
        }
        return ct.CollectiveQuery(
            operation="all_reduce",
            world_size=4,
            rank=0,
            alternatives=ct.FrozenMapping(
                {"remote_push_full": payload, "remote_push_rsag": payload}
            ),
            default=ct.CollectiveConfig(
                implementation="remote_push_full",
                threads=256,
                blocks=min(16, pr_max),
            ),
        )

    identities = set()
    for cap in (16, 24, 36, 64):
        q = _make_query(cap)
        configs = [cfg for _, cfg in ct.TUNING.choices(q, None)]
        for impl in ("remote_push_full", "remote_push_rsag"):
            blocks = {c.blocks for c in configs if c.implementation == impl}
            assert max(blocks) == cap
            assert cap in blocks
        identities.add(ct._bucket(q).identity)
    assert len(identities) == 4


def test_dn25_9_engram_m32_dense_gemm_policy(monkeypatch):
    from b12x._lib.dense_gemm import policy
    from b12x.gemm import _tuning as gemm_tuning

    monkeypatch.delenv("B12X_DENSE_GEMM_ENGRAM_M32_POLICY", raising=False)
    assert policy.engram_m32_policy_enabled() is True
    assert gemm_tuning.TUNING.candidate_contract_version >= 45

    # Default policy gives Engram [M=36, 2048] x [25600, 2048] -> (64, 64) (b=288).
    assert (
        policy._select_default_mma_tiler_mn(
            36, 25600, 188, is_mxfp8=True, expected_m=36, k=2048
        )
        == (64, 64)
    )
    # Non-Engram K=5120 or M=16 stays unchanged.
    assert (
        policy._select_default_mma_tiler_mn(
            36, 25600, 188, is_mxfp8=True, expected_m=36, k=5120
        )
        == (32, 128)
    )

    # Stage-2 tuning prunes tile_m=16 (b=96) while keeping tile_m=32 (b=160) & 64 (b=288).
    dev = _sm120_device(188)
    q_eng = gemm_tuning.DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=36,
        in_features=2048,
        out_features=25600,
        expected_m=36,
    )
    choices_on = [cfg for _, cfg in gemm_tuning.TUNING.choices(q_eng, dev)]
    row_tiles_on = {c.tile_n if c.swap_ab else c.tile_m for c in choices_on}
    assert 16 not in row_tiles_on
    assert 32 in row_tiles_on and 64 in row_tiles_on

    # Rollback B12X_DENSE_GEMM_ENGRAM_M32_POLICY=0 restores (32, 128) & tile_m=16.
    monkeypatch.setenv("B12X_DENSE_GEMM_ENGRAM_M32_POLICY", "0")
    assert (
        policy._select_default_mma_tiler_mn(
            36, 25600, 188, is_mxfp8=True, expected_m=36, k=2048
        )
        == (32, 128)
    )
    choices_off = [cfg for _, cfg in gemm_tuning.TUNING.choices(q_eng, dev)]
    row_tiles_off = {c.tile_n if c.swap_ab else c.tile_m for c in choices_off}
    assert 16 in row_tiles_off


# ---------------------------------------------------------------------------
# DN25-12: Opt-in B12X_BF16_GEMV_LARGE_M_OPT for non-16-aligned LM Head
# ---------------------------------------------------------------------------


def test_dn25_12_bf16_gemv_large_m_opt(monkeypatch):
    from b12x.gemm.bf16_gemv import _tuning as bf16_tuning

    dev = _sm120_device(188)

    def _lm_head_q(m: int):
        return bf16_tuning.GemvQuery(
            source_dtype="bfloat16",
            weight_dtype="bfloat16",
            max_rows=m,
            in_features=5120,
            out_features=43136,
            source_contiguous=True,
            source_aligned=True,
            weight_contiguous=True,
            weight_aligned=True,
        )

    monkeypatch.delenv("B12X_BF16_GEMV_LARGE_M_OPT", raising=False)
    assert bf16_tuning.bf16_gemv_large_m_opt_enabled() is False
    # Wave 27 DN27-8 promoted M=36, 41 LM Head to "prefill" by default even without LARGE_M_OPT.
    for m in (36, 41):
        assert bf16_tuning.default_config(_lm_head_q(m), dev).backend == "prefill"

    monkeypatch.setenv("B12X_BF16_GEMV_LARGE_M_OPT", "1")
    assert bf16_tuning.bf16_gemv_large_m_opt_enabled() is True
    for m in (36, 41):
        q = _lm_head_q(m)
        cfg = bf16_tuning.default_config(q, dev)
        assert cfg.backend == "prefill"
        assert cfg.prefill_tile == (48, 64, 128, 3, 2)
        bf16_tuning.validate_config(q, cfg, dev)
    # Larger non-16-aligned M (>48) keeps (64, 64, 128, 4, 2).
    q52 = _lm_head_q(52)
    cfg52 = bf16_tuning.default_config(q52, dev)
    assert cfg52.backend == "prefill" and cfg52.prefill_tile == (64, 64, 128, 4, 2)

    # Wave 27 DN27-8 also promoted 16-aligned M=32, 48 LM Head to prefill.
    for m in (32, 48):
        assert bf16_tuning.default_config(_lm_head_q(m), dev).backend == "prefill"
