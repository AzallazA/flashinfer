"""CPU-only unit, AST, contract, coherence, and bit-exactness tests for Wave 24 b12x kernels.

All tests run with CUDA_VISIBLE_DEVICES="" (zero GPU usage). Covers all 7 Wave 24 tracks:
- DN-1: MultiQuery eff_ctas 2048 -> 512 clamp lift (B12X_DSA_INDEXER_MIN_KEYS_PER_CTA=512,
        cap 64 for num_groups <= 2, 0 B extra VRAM, specs v14/v15)
- DN-3: Parallel MultiQueryHierarchicalMXFP4.merge_expand grid=(rows, 2, 1)
        (B12X_DSA_HIER_MERGE_SPLIT2=1) + 1-pass ascending warp-ballot emit
        (B12X_DSA_HIER_MERGE_BALLOT_EMIT=1, exact eq_quota tie-breaking, <= 78 KB SMEM, spec v10)
- DN-4: Standalone SparseMLASplitDecode{,Sink}MergeKernel reg_direct S <= 4 -> S <= 10
        (B12X_MLA_REG_MERGE_MAX_CHUNKS=10), adaptive heads_per_cta (1/4/8/24), PDL preserved,
        0 B SMEM, specs v11
- DN-5b: Self-resetting DSAFusedIndexerKernel eliminating _FusedStateReset
        (B12X_DSA_FUSED_SELF_RESET=1, 520 words via st.relaxed.gpu.global.v4.u32,
        workspace zero-init on bind, specs v16/v13, contract v14)
- PF-1: SwiGLUMXFP8RowsQuantLaunch threads 256 -> 128 (B12X_SWIGLU_MXFP8_THREADS=128) +
        elide unused scale_rows store (write_scale_rows=False / scale_rows=None), spec v3
- PF-3b: dense_gemm/policy.py Engram (N=6400, K in {2048, 6144}) (128, 128) BK=64
        (B12X_DENSE_GEMM_ENGRAM_BK64=1), contract v44
- PF-5 + PF-6: MANDATORY #200 TMA WAR fence_view_async_shared() in w4a8_phase1/phase2
        (AST verified), B12X_W4A8_P1_GROUP_N in {4, 6, 12} (default 4) +
        B12X_W4A8_HOIST_SHIFTS A/B toggles, spec v35, contract v82
"""

from __future__ import annotations

import ast
import inspect
import os
import re
from pathlib import Path
from unittest import mock

import pytest
import torch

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


def _call_dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _call_dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix is not None else None
    return None


def _bf16_bits_to_ordered_py(bits: int) -> int:
    bits &= 0xFFFF
    if bits & 0x8000:
        return (bits ^ 0xFFFF) & 0xFFFF
    return bits ^ 0x8000


def _sim_radix_select_u16_sorted_and_expand(
    vals_u16: list[int],
    visible: int,
    priority_index: int | None,
    topk: int = 2048,
    threads: int = 1024,
) -> tuple[list[int], list[int], int]:
    """Exact CPU model of _radix_select_u16_sorted_slots + _expand_sorted_2048."""
    n_total = len(vals_u16)
    keys: list[int] = []
    for i, raw in enumerate(vals_u16):
        k = _bf16_bits_to_ordered_py(raw)
        if priority_index is not None and i == priority_index:
            k = 0xFFFF
        keys.append(k)

    # Round 1: high-byte histogram of valid (> 0x007F) keys.
    hist_hi = [0] * 256
    for k in keys:
        if k > 0x007F:
            hist_hi[k >> 8] += 1
    valid_total = sum(hist_hi)

    if valid_total <= topk:
        selected = [i for i, k in enumerate(keys) if k > 0x007F]
    else:
        suffix = 0
        pivot_hi = 0
        rem_hi = topk
        for d in range(255, -1, -1):
            next_suffix = suffix + hist_hi[d]
            if next_suffix >= topk and suffix < topk:
                pivot_hi = d
                rem_hi = topk - suffix
                break
            suffix = next_suffix

        hist_lo = [0] * 256
        for k in keys:
            if k > 0x007F and (k >> 8) == pivot_hi:
                hist_lo[k & 0xFF] += 1

        suffix = 0
        pivot_lo = 0
        eq_quota = rem_hi
        for d in range(255, -1, -1):
            next_suffix = suffix + hist_lo[d]
            if next_suffix >= rem_hi and suffix < rem_hi:
                pivot_lo = d
                eq_quota = rem_hi - suffix
                break
            suffix = next_suffix

        cutoff_key = (pivot_hi << 8) | pivot_lo

        # Exact 1-pass ascending warp-ballot prefix sum over 0..n_total-1.
        selected = []
        eq_rem = eq_quota
        num_warps = threads // 32
        base = 0
        while base < n_total and len(selected) < topk:
            chunk_gt = [0] * num_warps
            chunk_eq = [0] * num_warps
            chunk_is_gt = [False] * threads
            chunk_is_eq = [False] * threads
            for tx in range(threads):
                i = base + tx
                if i < n_total:
                    if keys[i] > cutoff_key:
                        chunk_is_gt[tx] = True
                        chunk_gt[tx >> 5] += 1
                    elif keys[i] == cutoff_key:
                        chunk_is_eq[tx] = True
                        chunk_eq[tx >> 5] += 1
            warp_eq_take = [0] * num_warps
            for w in range(num_warps):
                take = min(chunk_eq[w], eq_rem)
                warp_eq_take[w] = take
                eq_rem -= take
            for w in range(num_warps):
                eq_seen = 0
                for lane in range(32):
                    tx = (w << 5) + lane
                    i = base + tx
                    if chunk_is_gt[tx]:
                        selected.append(i)
                    elif chunk_is_eq[tx]:
                        if eq_seen < warp_eq_take[w]:
                            selected.append(i)
                        eq_seen += 1
            base += threads

    # Expand 8x coalesced.
    out_blocks = selected + [2147483647] * (2048 - len(selected))
    cand_out = [-1] * 16384
    cand_len = 0
    for idx_b, blk in enumerate(out_blocks):
        if blk != 2147483647:
            rem = visible - blk * 8
            if rem > 0:
                cand_len += min(8, rem)
            for off in range(8):
                tok = blk * 8 + off
                if tok < visible:
                    cand_out[idx_b * 8 + off] = tok
    return selected, cand_out, cand_len


# ---------------------------------------------------------------------------
# 1. DN-1: eff_ctas 2048 -> 512 Clamp Lift + num_groups <= 2 Cap 64
# ---------------------------------------------------------------------------


def test_dn1_eff_ctas_512_clamp_lift_and_partials_sizing_cpu():
    from b12x.attention.dsa_indexer import (
        _mxfp4_preparation as prep,
        hierarchical_fused,
        mxfp4,
    )

    # Env toggle default 512 and override parsing.
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("B12X_DSA_INDEXER_MIN_KEYS_PER_CTA", None)
        assert mxfp4.dsa_indexer_min_keys_per_cta() == 512
    with mock.patch.dict(os.environ, {"B12X_DSA_INDEXER_MIN_KEYS_PER_CTA": "2048"}):
        assert mxfp4.dsa_indexer_min_keys_per_cta() == 2048
    with mock.patch.dict(os.environ, {"B12X_DSA_INDEXER_MIN_KEYS_PER_CTA": "1024"}):
        assert mxfp4.dsa_indexer_min_keys_per_cta() == 1024
    with mock.patch.dict(os.environ, {"B12X_DSA_INDEXER_MIN_KEYS_PER_CTA": "bogus"}):
        assert mxfp4.dsa_indexer_min_keys_per_cta() == 512

    # Exact eff_ctas math: C1 32K -> 64; C1 128K -> 188 (Wave 28+ cap lifted); C2 64K -> 94.
    assert mxfp4.compute_multiquery_eff_ctas(188, 32768, num_groups=1, min_keys_per_cta=512) == 64
    assert mxfp4.compute_multiquery_eff_ctas(188, 32768, num_groups=1, min_keys_per_cta=2048) == 16
    assert mxfp4.compute_multiquery_eff_ctas(188, 131072, num_groups=1, min_keys_per_cta=512) == 188
    assert mxfp4.compute_multiquery_eff_ctas(94, 65536, num_groups=2, min_keys_per_cta=512) == 94
    assert mxfp4.compute_multiquery_eff_ctas(188, 4096, num_groups=1, min_keys_per_cta=512) == 8
    assert mxfp4.compute_multiquery_eff_ctas(188, 0, num_groups=1, min_keys_per_cta=512) == 1
    assert mxfp4.compute_multiquery_eff_ctas(1, 32768, num_groups=1, min_keys_per_cta=512) == 1

    # num_groups > 2 uses full self.ctas without artificial 64 cap; legacy 2048 preserves 256K=128.
    assert mxfp4.compute_multiquery_eff_ctas(47, 32768, num_groups=4, min_keys_per_cta=512) == 47
    assert mxfp4.compute_multiquery_eff_ctas(96, 65536, num_groups=3, min_keys_per_cta=512) == 96
    assert mxfp4.compute_multiquery_eff_ctas(188, 262144, num_groups=1, min_keys_per_cta=2048) == 128

    # Partials scratch buffers are already sized for full self.ctas (0 B extra VRAM!).
    dense_shapes = mxfp4.multiquery_scratch_shapes(rows=6, ctas=188)
    assert dense_shapes["partial_indices"] == (torch.int32, (6, 188, 512))
    assert dense_shapes["partial_values"] == (torch.int16, (6, 188, 512))
    assert dense_shapes["partial_counts"] == (torch.int32, (6, 188))
    hier_shapes = hierarchical_fused.multiquery_hierarchical_scratch_shapes(
        rows=6, ctas=188, max_blocks=16384
    )
    assert hier_shapes["partial_indices"] == (torch.int32, (6, 188, 512))
    assert hier_shapes["partial_values"] == (torch.int16, (6, 188, 512))
    assert hier_shapes["partial_counts"] == (torch.int32, (6, 188))

    # Both multi-query classes store min_keys_per_cta and wire it into local_kernel.
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("B12X_DSA_INDEXER_MIN_KEYS_PER_CTA", None)
        mq_d = mxfp4.MultiQueryFusedMXFP4(32, 64, ctas=188, q_tile=6)
        mq_h = hierarchical_fused.MultiQueryHierarchicalMXFP4(32, 64, ctas=188, q_tile=6)
        assert mq_d.min_keys_per_cta == 512
        assert mq_h.min_keys_per_cta == 512
    assert mxfp4.MultiQueryFusedMXFP4(32, 64, ctas=188, q_tile=6, min_keys_per_cta=2048).min_keys_per_cta == 2048
    assert hierarchical_fused.MultiQueryHierarchicalMXFP4(32, 64, ctas=188, q_tile=6, min_keys_per_cta=2048).min_keys_per_cta == 2048

    for cls in (mxfp4.MultiQueryFusedMXFP4, hierarchical_fused.MultiQueryHierarchicalMXFP4):
        src = inspect.getsource(cls.local_kernel)
        assert "self.min_keys_per_cta" in src

    # Compile spec bumps + context_key tracking.
    _assert_spec_exact("attention/dsa_indexer/_mxfp4_preparation.py", "attention.indexer.mxfp4_multiquery_local", 19)
    _assert_spec_exact("attention/dsa_indexer/_mxfp4_preparation.py", "attention.indexer.mxfp4_mq_hier_local", 20)
    assert "dsa_indexer_min_keys_per_cta" in inspect.getsource(prep._fused_mxfp4_env_key)


# ---------------------------------------------------------------------------
# 2. DN-3: Parallel merge_expand grid=(rows, 2, 1) + Ascending Warp-Ballot Emit
# ---------------------------------------------------------------------------


def test_dn3_parallel_merge_expand_and_ascending_ballot_emit_cpu():
    from b12x.attention.dsa_indexer import (
        _mxfp4_preparation as prep,
        hierarchical_fused as hf,
    )

    # Env toggles default ON ("1"), cleanly disable via "0".
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("B12X_DSA_HIER_MERGE_SPLIT2", None)
        os.environ.pop("B12X_DSA_HIER_MERGE_BALLOT_EMIT", None)
        assert hf.dsa_hier_merge_split2_enabled() is True
        assert hf.dsa_hier_merge_ballot_emit_enabled() is True
        obj_multi = hf.MultiQueryHierarchicalMXFP4(32, 64, ctas=64, q_tile=6)
        assert obj_multi.split2 is True
        assert obj_multi.split2_active is True
        assert obj_multi.ballot_emit is True
        # When ctas == 1, Phase 1 is skipped so split2_active must be False (no empty CTAs!).
        obj_single = hf.MultiQueryHierarchicalMXFP4(32, 64, ctas=1, q_tile=11)
        assert obj_single.split2 is True
        assert obj_single.split2_active is False

    with mock.patch.dict(
        os.environ,
        {"B12X_DSA_HIER_MERGE_SPLIT2": "0", "B12X_DSA_HIER_MERGE_BALLOT_EMIT": "0"},
    ):
        assert hf.dsa_hier_merge_split2_enabled() is False
        assert hf.dsa_hier_merge_ballot_emit_enabled() is False
        obj_off = hf.MultiQueryHierarchicalMXFP4(32, 64, ctas=64, q_tile=6)
        assert obj_off.split2_active is False
        assert obj_off.ballot_emit is False

    # Kernel launch grid, phase split, PDL preservation, ballot emit, SMEM <= 78 KB.
    me_launch_src = inspect.getsource(hf.MultiQueryHierarchicalMXFP4.merge_expand)
    assert "(self.p1_splits_active + 1) if self.split2_active else 1" in me_launch_src
    me_kern_src = inspect.getsource(hf.MultiQueryHierarchicalMXFP4.merge_expand_kernel)
    assert "bx_u, by_u, _ = cute.arch.block_idx()" in me_kern_src
    assert "if cutlass.const_expr(self.split2_active):" in me_kern_src
    assert "self._merge_expand_phase1(" in me_kern_src
    assert "self._merge_expand_phase2(" in me_kern_src
    assert "cute.arch.griddepcontrol_wait()" in me_kern_src
    assert "cute.arch.griddepcontrol_launch_dependents()" in me_kern_src

    p2_src = inspect.getsource(hf.MultiQueryHierarchicalMXFP4._merge_expand_phase2)
    assert "_radix_select_u16_sorted_slots(" in p2_src
    assert "_expand_sorted_2048(" in p2_src

    # Verify merge_expand_kernel SMEM stays <= 78 KB (79,872 B):
    # bvals_smem(32768*2=65536) + hist(1025*4 -> align16=4112) + out_slots(2048*4=8192) + scalars(8*4=32) = 77,872 B.
    merge_smem = 32768 * 2 + ((1025 * 4 + 15) // 16) * 16 + 2048 * 4 + 8 * 4
    assert merge_smem == 77_872 <= 78 * 1024

    # Bit-exactness CPU verification of 1-pass ascending warp-ballot emit across edge cases!
    gen = torch.Generator().manual_seed(2403)
    for case_name, num_blocks, visible, mode in (
        ("random_32k_ctx", 4096, 32765, "random"),
        ("heavy_ties_eq_quota", 4096, 32768, "ties"),
        ("sparse_valid_lt_2048", 4096, 32760, "sparse"),
        ("all_equal_scores", 3000, 23997, "constant"),
        ("over_32768_blocks", 33000, 263995, "random"),
    ):
        newest = (visible - 1) // 8
        if mode == "random":
            vals_f = torch.randn((num_blocks,), generator=gen, dtype=torch.bfloat16)
            vals_u16 = vals_f.view(torch.uint16).tolist()
        elif mode == "ties":
            # Only 8 distinct finite BF16 scores -> massive eq_quota tie-break!
            palette = torch.tensor(
                [-3.0, -1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.5], dtype=torch.bfloat16
            ).view(torch.uint16)
            idx = torch.randint(0, 8, (num_blocks,), generator=gen)
            vals_u16 = palette[idx].tolist()
        elif mode == "sparse":
            # 1500 valid blocks + rest -inf (0xFF80)
            vals_u16 = [0xFF80] * num_blocks
            for j in range(0, num_blocks, 3):
                vals_u16[j] = 0x3F80 + (j % 17)
        else:
            vals_u16 = [0x3F80] * num_blocks  # all 1.0

        sel, cand_out, cand_len = _sim_radix_select_u16_sorted_and_expand(
            vals_u16, visible=visible, priority_index=newest
        )

        # Reference: exact top-2048 by (ordered_key DESC, index ASC), then sorted ascending by index!
        valid_pairs = []
        for i, raw in enumerate(vals_u16):
            ok = 0xFFFF if i == newest else _bf16_bits_to_ordered_py(raw)
            if ok > 0x007F:
                valid_pairs.append((-ok, i))
        valid_pairs.sort()
        ref_sel = sorted(i for _, i in valid_pairs[:2048])

        assert sel == ref_sel, f"{case_name}: selected blocks mismatch"
        assert sel == sorted(sel), f"{case_name}: blocks not strictly ascending"
        assert newest in sel, f"{case_name}: priority newest block missing"

        expected_toks = []
        for blk in ref_sel:
            for off in range(8):
                tok = blk * 8 + off
                if tok < visible:
                    expected_toks.append(tok)
        assert cand_len == len(expected_toks), f"{case_name}: candidate_output_lengths mismatch"
        assert [t for t in cand_out if t >= 0] == expected_toks, f"{case_name}: token order mismatch"
        assert len(cand_out) == 16384

    # Compile spec bump + context key.
    _assert_spec_exact("attention/dsa_indexer/_mxfp4_preparation.py", "attention.indexer.mxfp4_mq_hier_merge_expand", 11)
    env_key_src = inspect.getsource(prep._fused_mxfp4_env_key)
    assert "dsa_hier_merge_split2_enabled" in env_key_src
    assert "dsa_hier_merge_ballot_emit_enabled" in env_key_src


# ---------------------------------------------------------------------------
# 3. DN-4: Standalone SparseMLASplitDecode{,Sink}MergeKernel reg_direct S <= 10
# ---------------------------------------------------------------------------


def test_dn4_mla_reg_direct_s10_and_adaptive_heads_per_cta_cpu():
    from b12x.attention._shared.mla import merge as mla_merge

    # Default max chunks lowered 10 -> 4 in Wave 25 DN25-4a (M>=19 -> 5), env override works up to 10.
    assert mla_merge._REG_MERGE_MAX_CHUNKS == 4
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("B12X_MLA_REG_MERGE_MAX_CHUNKS", None)
        assert mla_merge._mla_reg_merge_max_chunks() == 4
        for cls in (
            mla_merge.SparseMLASplitDecodeMergeKernel,
            mla_merge.SparseMLASplitDecodeSinkMergeKernel,
        ):
            for s in range(1, 5):
                assert cls(static_num_chunks=s, reg_direct=True, use_pdl=True).reg_direct is True
            assert cls(static_num_chunks=5, reg_direct=True, use_pdl=True).reg_direct is False

    # Explicit override to 10 still enables S <= 10.
    with mock.patch.dict(os.environ, {"B12X_MLA_REG_MERGE_MAX_CHUNKS": "10"}):
        assert mla_merge._mla_reg_merge_max_chunks() == 10
        assert mla_merge.SparseMLASplitDecodeSinkMergeKernel(static_num_chunks=10, reg_direct=True).reg_direct is True
        assert mla_merge.SparseMLASplitDecodeSinkMergeKernel(static_num_chunks=11, reg_direct=True).reg_direct is False

    # Clean A/B rollback to Wave 23 (S <= 4) or disable (0).
    with mock.patch.dict(os.environ, {"B12X_MLA_REG_MERGE_MAX_CHUNKS": "4"}):
        assert mla_merge._mla_reg_merge_max_chunks() == 4
        assert mla_merge.SparseMLASplitDecodeSinkMergeKernel(static_num_chunks=4, reg_direct=True).reg_direct is True
        assert mla_merge.SparseMLASplitDecodeSinkMergeKernel(static_num_chunks=5, reg_direct=True).reg_direct is False
    with mock.patch.dict(os.environ, {"B12X_MLA_REG_MERGE_MAX_CHUNKS": "0"}):
        assert mla_merge.SparseMLASplitDecodeSinkMergeKernel(static_num_chunks=1, reg_direct=True).reg_direct is False

    # Reduction widths & butterfly offsets for S=1..16 (red_width=8 -> (4,2,1), 16 -> (8,4,2,1)).
    assert mla_merge._reg_direct_reduction_plan(1) == (1, ())
    assert mla_merge._reg_direct_reduction_plan(2) == (2, (1,))
    assert mla_merge._reg_direct_reduction_plan(4) == (4, (2, 1))
    assert mla_merge._reg_direct_reduction_plan(5) == (8, (4, 2, 1))
    assert mla_merge._reg_direct_reduction_plan(8) == (8, (4, 2, 1))
    assert mla_merge._reg_direct_reduction_plan(9) == (16, (8, 4, 2, 1))
    assert mla_merge._reg_direct_reduction_plan(10) == (16, (8, 4, 2, 1))
    assert mla_merge._reg_direct_reduction_plan(16) == (16, (8, 4, 2, 1))

    # Adaptive heads_per_cta:
    # M <= 16 -> 1 (M=6, H=24 -> 144 CTAs = 1 clean SM120 wave!)
    # 17 <= M <= 48 -> 4 (M=32, H=24 -> 192 CTAs = ~1 wave vs 768 CTAs!)
    # 49 <= M < 64 -> 8; M >= 64 & H >= 24 -> 24.
    for m in (1, 6, 16):
        h = mla_merge._reg_direct_heads_per_cta(m, 24)
        assert h == 1
    assert 6 * (24 // mla_merge._reg_direct_heads_per_cta(6, 24)) == 144
    for m in (17, 32, 48):
        h = mla_merge._reg_direct_heads_per_cta(m, 24)
        assert h == 4
    assert 32 * (24 // mla_merge._reg_direct_heads_per_cta(32, 24)) == 192
    assert mla_merge._reg_direct_heads_per_cta(56, 24) == 8
    assert mla_merge._reg_direct_heads_per_cta(64, 24) == 24
    assert mla_merge._reg_direct_heads_per_cta(64, 16) == 8

    # PDL wait + launch_dependents preserved at entry, ZERO SMEM in kernel_reg_direct.
    for cls in (
        mla_merge.SparseMLASplitDecodeMergeKernel,
        mla_merge.SparseMLASplitDecodeSinkMergeKernel,
    ):
        k_src = inspect.getsource(cls.kernel_reg_direct)
        assert "cute.arch.griddepcontrol_wait()" in k_src
        assert "cute.arch.griddepcontrol_launch_dependents()" in k_src
        assert "SmemAllocator" not in k_src
        c_src = inspect.getsource(cls.__call__)
        assert "_select_reg_direct_heads_per_cta" in c_src
        assert "use_pdl=self.use_pdl" in c_src

    assert "SmemAllocator" not in inspect.getsource(mla_merge._merge_split_partials_reg_direct)

    # Compile specs (Wave 30.10 bumped to 13).
    _assert_spec_exact("attention/_shared/mla/merge.py", "attention.mla.merge", 13)
    _assert_spec_exact("attention/_shared/mla/merge.py", "attention.mla.sink_merge", 13)


# ---------------------------------------------------------------------------
# 4. DN-5b: Self-Resetting DSAFusedIndexerKernel Eliminating _FusedStateReset
# ---------------------------------------------------------------------------


def test_dn5b_dsa_fused_self_reset_eliminates_state_reset_cpu():
    from types import SimpleNamespace

    from b12x._lib.intrinsics import memory as b12x_mem
    from b12x.attention.dsa_indexer import (
        _mxfp4_preparation as prep,
        _mxfp4_tuning as mxfp4_tuning,
        _tuning as dsa_tuning,
        fused_indexer as fi,
        mxfp4,
    )

    # Relaxed GPU-scope v4.u32 PTX store intrinsic.
    st_src = inspect.getsource(b12x_mem.st_global_relaxed_gpu_v4_u32)
    assert "st.relaxed.gpu.global.v4.u32 [$0], {$1, $2, $3, $4};" in st_src

    # Env toggle defaults OFF ("0") since Wave 25 DN25-6 (auto-enabled with persistent_merge_state),
    # and enables cleanly via "1".
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("B12X_DSA_FUSED_SELF_RESET", None)
        assert fi.dsa_fused_self_reset_enabled() is False
    with mock.patch.dict(os.environ, {"B12X_DSA_FUSED_SELF_RESET": "1"}):
        assert fi.dsa_fused_self_reset_enabled() is True
        k_on = fi.DSAFusedIndexerKernel(
            num_heads_static=32,
            topk=512,
            kv_layout=fi.KV_LAYOUT_PAGED,
            ctas_per_group=8,
            num_sms=188,
            mxfp4=True,
            ordered_output=True,
            state_reset_pdl=True,
            score_width=32768,
            max_seq_capacity=32768,
        )
        assert k_on.self_reset is True
        # When self_reset skips _FusedStateReset, state_reset_pdl MUST be False (no stale-Q PDL hazard!).
        assert k_on.state_reset_pdl is False

    with mock.patch.dict(os.environ, {"B12X_DSA_FUSED_SELF_RESET": "0"}):
        assert fi.dsa_fused_self_reset_enabled() is False
        k_off = fi.DSAFusedIndexerKernel(
            num_heads_static=32,
            topk=512,
            kv_layout=fi.KV_LAYOUT_PAGED,
            ctas_per_group=8,
            num_sms=188,
            mxfp4=True,
            ordered_output=True,
            state_reset_pdl=True,
            score_width=32768,
            max_seq_capacity=32768,
        )
        assert k_off.self_reset is False
        assert k_off.state_reset_pdl is True

    # Verify exact 520 active word offsets (130 x 16B aligned v4.u32 vectors = 2,080 B)
    # match _FusedStateReset's exact physical layout!
    assert fi._MXFP4_SELF_RESET_ACTIVE_WORDS == 520
    assert fi._MXFP4_SELF_RESET_VECS == 130
    reset_words: set[int] = set()
    for tx in range(fi._MXFP4_SELF_RESET_VECS):
        slot = tx * 4
        if slot >= 512:
            physical = slot - 512 + fi._FUSED_STATE_ARRIVAL
        elif slot >= 256:
            physical = slot - 256 + fi._FUSED_COARSE1
        else:
            physical = slot
        assert physical % 4 == 0, f"unaligned v4 store offset {physical}"
        for j in range(4):
            reset_words.add(physical + j)
    expected_words = (
        set(range(fi._FUSED_COARSE0, fi._FUSED_COARSE0 + 256))
        | set(range(fi._FUSED_COARSE1, fi._FUSED_COARSE1 + 256))
        | set(range(fi._FUSED_STATE_ARRIVAL, fi._FUSED_STATE_ARRIVAL + 8))
    )
    assert reset_words == expected_words
    assert len(reset_words) == 520

    # Verify _mxfp4_self_reset_row_state uses st_global_relaxed_gpu_v4_u32 + sync_threads + threadfence.
    sr_src = inspect.getsource(fi._mxfp4_self_reset_row_state)
    assert "st_global_relaxed_gpu_v4_u32(" in sr_src
    assert "cute.arch.sync_threads()" in sr_src
    assert "threadfence()" in sr_src

    # Verify BOTH prepare_fused_mxfp4 and compile_fused_mxfp4 skip _FusedStateReset when self_reset=True.
    assert "if kernel.merge_in_kernel and not kernel.self_reset:" in inspect.getsource(
        mxfp4.prepare_fused_mxfp4
    )
    assert "if kernel.merge_in_kernel and not kernel.self_reset:" in inspect.getsource(
        prep.compile_fused_mxfp4
    )

    # Verify FusedMXFP4Layout.bind zero-initializes merge_state when self_reset=True!
    caps = SimpleNamespace(
        device=torch.device("cpu"),
        max_candidates=0,
        max_page_table_width=512,
        page_size=64,
    )
    layout = prep.FusedMXFP4Layout(
        caps=caps,
        views=(("merge_state", (8968,), torch.int32, 0, 8968 * 4),),
        nbytes=8968 * 4 + 255,
    )
    dirty_scratch = torch.full((layout.nbytes,), 0x5A, dtype=torch.uint8)
    runtime = layout.bind(
        scratch=dirty_scratch,
        self_reset=True,
        page_table=torch.zeros((1, 512), dtype=torch.int32),
        cache_lengths=torch.zeros((1,), dtype=torch.int32),
        active_width=torch.zeros((1,), dtype=torch.int32),
        candidate_indices=None,
        candidate_lengths=None,
        candidate_output=None,
        candidate_output_lengths=None,
    )
    assert torch.all(runtime.scratch["merge_state"] == 0)

    # Compile specs & tuning contract version (Wave 31 #254 bumped fused_indexer specs +1, locked v15).
    _assert_spec_exact("attention/dsa_indexer/mxfp4.py", "attention.indexer.fused_indexer", 18)
    _assert_spec_exact("attention/dsa_indexer/_mxfp4_preparation.py", "attention.indexer.fused_indexer", 16)
    assert dsa_tuning.TUNING.candidate_contract_version == 15


# ---------------------------------------------------------------------------
# 5. PF-1: SwiGLUMXFP8RowsQuantLaunch threads=128 + Elide Unused scale_rows
# ---------------------------------------------------------------------------


def test_pf1_swiglu_mxfp8_threads_128_and_scale_rows_elision_cpu():
    from b12x._lib.quant import mxfp8_rows

    # Default threads = 128 (4 warps * 40 regs * 32 lanes = 5,120 <= 6,144 free regs/SM).
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("B12X_SWIGLU_MXFP8_THREADS", None)
        assert mxfp8_rows.swiglu_mxfp8_threads() == 128
        assert mxfp8_rows.swiglu_mxfp8_rows_quant_launch_options(64) == (4, 128)
        assert mxfp8_rows.swiglu_mxfp8_rows_quant_launch_options(4096) == (4, 128)
        assert mxfp8_rows.swiglu_mxfp8_rows_quant_launch_options(4) == (8, 128)
        # Non-SwiGLU row quantizer keeps its existing 256-thread default.
        assert mxfp8_rows.mxfp8_rows_quant_launch_options(64, "linear") == (4, 256)

    # Register budget math alongside W4A8MaterializedPhase1 (59,392 regs/SM out of 65,536).
    free_regs = 65536 - 59392
    assert (128 // 32) * 40 * 32 <= free_regs
    assert (256 // 32) * 40 * 32 > free_regs

    # Env override B12X_SWIGLU_MXFP8_THREADS=256 restores legacy 256 threads for A/B.
    with mock.patch.dict(os.environ, {"B12X_SWIGLU_MXFP8_THREADS": "256"}):
        assert mxfp8_rows.swiglu_mxfp8_threads() == 256
        assert mxfp8_rows.swiglu_mxfp8_rows_quant_launch_options(64) == (4, 256)
    with mock.patch.dict(os.environ, {"B12X_SWIGLU_MXFP8_THREADS": "invalid"}):
        assert mxfp8_rows.swiglu_mxfp8_threads() == 128

    # scale_rows store elision in _SwiGLUMXFP8RowsQuantLaunch.
    launch_on = mxfp8_rows._SwiGLUMXFP8RowsQuantLaunch(
        2048, 2048, 4, 128, float("inf"), False, False, 1.0, 0.0, 0.0, write_scale_rows=True
    )
    launch_off = mxfp8_rows._SwiGLUMXFP8RowsQuantLaunch(
        2048, 2048, 4, 128, float("inf"), False, False, 1.0, 0.0, 0.0, write_scale_rows=False
    )
    assert launch_on._write_scale_rows is True
    assert launch_off._write_scale_rows is False
    assert launch_off._threads == 128
    assert launch_off._warps_per_cta == 4

    store_src = inspect.getsource(mxfp8_rows._SwiGLUMXFP8RowsQuantLaunch._store_scale)
    assert "if cutlass.const_expr(self._write_scale_rows):" in store_src
    assert "scale_rows[row, group] = scale_u8" in store_src

    # API guard: write_scale_rows=True with scale_rows=None must raise ValueError cleanly.
    gate_up = torch.empty((16, 128), dtype=torch.bfloat16)
    values = torch.empty((16, 64), dtype=torch.float8_e4m3fn)
    scale_mma = torch.empty((512,), dtype=torch.uint8)
    with pytest.raises(ValueError, match="write_scale_rows=True requires scale_rows"):
        mxfp8_rows.swiglu_quantize_mxfp8_rows_cute(
            gate_up, values, None, scale_mma, write_scale_rows=True
        )

    # Compile spec bump (currently v4).
    _assert_spec_exact("_lib/quant/mxfp8_rows.py", "gemm.swiglu_mxfp8_quant_cute", 4)


# ---------------------------------------------------------------------------
# 6. PF-3b: dense_gemm/policy.py Engram (N=6400, K in {2048, 6144}) BK=64
# ---------------------------------------------------------------------------


def test_pf3b_engram_6400_bk64_policy_cpu():
    from b12x._lib.dense_gemm import policy
    from b12x.gemm import _tuning as gemm_tuning

    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("B12X_DENSE_GEMM_ENGRAM_BK64", None)
        assert policy._engram_bk64_enabled() is True
        for k in (2048, 6144):
            for expected_m in (1024, 2048, 4096, 8192):
                assert policy._use_high_sm_mxfp8_bk64_prefill(
                    expected_m, 6400, k, sm_count=188
                ) is True
                tile = policy._select_default_mma_tiler_mn(
                    expected_m,
                    6400,
                    188,
                    is_mxfp8=True,
                    expected_m=expected_m,
                    k=k,
                )
                assert tile == (128, 128)
                tk = policy._select_mxfp8_tile_k(
                    expected_m, 6400, k, expected_m, sm_count=188
                )
                assert tk == 64

            # Low-SM parts (GB10, sm_count=48) keep low-SM tactics untouched.
            assert policy._use_high_sm_mxfp8_bk64_prefill(
                2048, 6400, k, sm_count=48
            ) is False

    # Env toggle B12X_DENSE_GEMM_ENGRAM_BK64=0 cleanly rolls back for Gate-2 A/B.
    with mock.patch.dict(os.environ, {"B12X_DENSE_GEMM_ENGRAM_BK64": "0"}):
        assert policy._engram_bk64_enabled() is False
        for k in (2048, 6144):
            assert policy._use_high_sm_mxfp8_bk64_prefill(
                4096, 6400, k, sm_count=188
            ) is False

    # Contract version >= 44 (currently 48).
    assert gemm_tuning.TUNING.candidate_contract_version >= 44


# ---------------------------------------------------------------------------
# 7. PF-5 + PF-6: W4A8 #200 TMA WAR Fence AST Audit + group_n & hoist_shifts
# ---------------------------------------------------------------------------


def test_pf5_pf6_w4a8_tma_war_fence_ast_and_ab_toggles_cpu():
    from b12x.moe._shared.kernels import w4a8_phase1, w4a8_phase2
    from b12x.moe._shared.kernels.dynamic.kernel import MoEDynamicKernelBackend
    from b12x.moe.fused_moe import (
        _impl as moe_impl,
        _preparation as moe_prep,
        _tuning as moe_tuning,
    )

    # PF-6 MANDATORY AST AUDIT:
    # In BOTH w4a8_phase1.py and w4a8_phase2.py, EVERY mbarrier_wait inside the TMA
    # K-loop MUST be followed by cute.arch.fence_view_async_shared() right before
    # cute.arch.sync_threads(), AND both the 2-stage tail sync_threads() and the
    # epilogue-to-next-task sync_threads() MUST emit fence_view_async_shared() under use_tma_b!
    for rel_path, expected_fences in (
        ("moe/_shared/kernels/w4a8_phase1.py", 3),
        ("moe/_shared/kernels/w4a8_phase2.py", 3),
    ):
        src = (_B12X_ROOT / rel_path).read_text()
        tree = ast.parse(src, filename=rel_path)

        fence_lines: list[int] = []
        mbar_wait_blocks = 0

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = _call_dotted_name(node.func)
                if name == "cute.arch.fence_view_async_shared":
                    fence_lines.append(node.lineno)
            # Check statement sequences containing `if cutlass.const_expr(self.use_tma_b): mbarrier_wait(...)`
            # immediately followed by `cute.arch.sync_threads()`.
            body = getattr(node, "body", None)
            if not isinstance(body, list):
                continue
            for idx, stmt in enumerate(body):
                if not isinstance(stmt, ast.If):
                    continue
                sub_calls = [
                    _call_dotted_name(n.func)
                    for n in ast.walk(stmt)
                    if isinstance(n, ast.Call)
                ]
                if "cute.arch.mbarrier_wait" in sub_calls:
                    mbar_wait_blocks += 1
                    # Must include fence_view_async_shared AFTER mbarrier_wait in same guarded block,
                    # and the very next sibling statement must be cute.arch.sync_threads().
                    mbar_idx = sub_calls.index("cute.arch.mbarrier_wait")
                    assert "cute.arch.fence_view_async_shared" in sub_calls[mbar_idx + 1 :], (
                        f"{rel_path}:{stmt.lineno}: mbarrier_wait missing trailing "
                        "cute.arch.fence_view_async_shared() before sync_threads()"
                    )
                    assert idx + 1 < len(body), f"{rel_path}:{stmt.lineno}: missing sync_threads()"
                    # Allow an optional cp_async_wait_group(0) between fenced mbarrier_wait and sync_threads.
                    sync_idx = idx + 1
                    if (
                        isinstance(body[sync_idx], ast.Expr)
                        and isinstance(body[sync_idx].value, ast.Call)
                        and _call_dotted_name(body[sync_idx].value.func)
                        == "cute.arch.cp_async_wait_group"
                    ):
                        sync_idx += 1
                    assert sync_idx < len(body), f"{rel_path}:{stmt.lineno}: missing sync_threads()"
                    next_stmt = body[sync_idx]
                    assert (
                        isinstance(next_stmt, ast.Expr)
                        and isinstance(next_stmt.value, ast.Call)
                        and _call_dotted_name(next_stmt.value.func)
                        in {"cute.arch.sync_threads", "self._compute_sync"}
                    ), f"{rel_path}:{next_stmt.lineno}: expected sync barrier right after fenced mbarrier_wait"

        assert mbar_wait_blocks >= 1, f"{rel_path}: expected >=1 TMA loop mbarrier_wait block, found {mbar_wait_blocks}"
        assert len(fence_lines) >= expected_fences, (
            f"{rel_path}: expected >= {expected_fences} fence_view_async_shared() calls, found {fence_lines}"
        )

    # PF-5: B12X_W4A8_P1_GROUP_N toggle (valid {4, 6, 12}, default 12); abandoned hoist_shifts pruned in Wave 31.
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("B12X_W4A8_P1_GROUP_N", None)
        assert w4a8_phase1.w4a8_p1_group_n() == 12
        assert not hasattr(w4a8_phase1, "w4a8_hoist_shifts_enabled")
        k1_default = w4a8_phase1.W4A8MaterializedPhase1Kernel()
        assert k1_default.p1_group_n == 12
        assert k1_default.shared_bytes <= 49152

    for valid_gn in (4, 6, 12):
        with mock.patch.dict(os.environ, {"B12X_W4A8_P1_GROUP_N": str(valid_gn)}):
            assert w4a8_phase1.w4a8_p1_group_n() == valid_gn
            k1 = w4a8_phase1.W4A8MaterializedPhase1Kernel()
            assert k1.p1_group_n == valid_gn

    with mock.patch.dict(os.environ, {"B12X_W4A8_P1_GROUP_N": "5"}):
        assert w4a8_phase1.w4a8_p1_group_n() == 12
    with pytest.raises(ValueError, match="p1_group_n"):
        w4a8_phase1.W4A8MaterializedPhase1Kernel(p1_group_n=5)

    # Dynamic backend & preparation cache keys plumb p1_group_n.
    for gn in (4, 6, 12):
        dyn = MoEDynamicKernelBackend(
            sf_vec_size=32,
            mma_tiler_mn=(128, 128),
            quant_recipe="w4a8_mx",
            w4a8_repacked=True,
            materialize_intermediate=True,
            share_input_across_experts=True,
            prequantized_input=True,
            w4a8_p1_group_n=gn,
            num_topk=8,
        )
        assert dyn.w4a8_p1_group_n == gn
        assert dyn.materialized_phase1_kernel.p1_group_n == gn

    assert "w4a8_p1_group_n" in inspect.getsource(moe_prep._fused_moe_env_key)
    assert moe_prep._fused_moe_split_phase_key({}, {}, {}, 0) == moe_prep._fused_moe_pdl_key({}, {}, {}, (1, 1), 0)
    impl_src = inspect.getsource(moe_impl)
    assert "w4a8_p1_group_n" in impl_src

    # SMEM <= 49,152 B preserved on Phase 2 as well.
    assert w4a8_phase2.W4A8MaterializedPhase2Kernel().shared_bytes <= 49152

    # Compile spec & contract version bumps (Wave 31 #254 bumped dynamic 35 -> 36).
    _assert_spec_exact("moe/fused_moe/_impl.py", "integration.tp_moe.dynamic", 36)
    assert moe_tuning.TUNING.candidate_contract_version >= 82
