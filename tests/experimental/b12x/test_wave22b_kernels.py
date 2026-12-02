"""CPU contract, protocol, fencing, and reference parity tests for Wave 22B b12x kernels.

All tests run with CUDA_VISIBLE_DEVICES="" (zero GPU usage).
"""

from __future__ import annotations

import inspect
import math
import os
import re
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

_B12X_ROOT = (
    Path(__file__).resolve().parents[3] / "flashinfer" / "experimental" / "b12x"
)


def _assert_spec_version(file_rel: str, spec_name: str, expected_version: int) -> None:
    text = (_B12X_ROOT / file_rel).read_text()
    stripped = re.sub(r"#[^\n]*", "", text)
    pattern = rf'KernelCompileSpec\.from_(?:key|fields)\(\s*"{re.escape(spec_name)}"\s*,\s*(\d+)'
    matches = [int(m.group(1)) for m in re.finditer(pattern, stripped)]
    assert expected_version in matches, (
        f"{file_rel}: expected KernelCompileSpec.from_key/from_fields({spec_name!r}, {expected_version}), "
        f"found {matches}"
    )


# ---------------------------------------------------------------------------
# 1. P6-A: #175 GLM_NEXT pipelining + MANDATORY #200 TMA WAR fences
# ---------------------------------------------------------------------------


def test_p6a_pr175_and_pr200_war_fences_every_consumer_release_cpu():
    from b12x.attention._shared.mla import prefill_mg, smem_mg

    src = inspect.getsource(prefill_mg)
    lines = src.splitlines()

    # Audit EVERY mbarrier_arrive in prefill_mg.py (must be preceded by fence_view_async_shared).
    arrives = 0
    for idx, line in enumerate(lines):
        if "cute.arch.mbarrier_arrive(" not in line:
            continue
        arrives += 1
        window = "\n".join(lines[max(0, idx - 8) : idx])
        assert "cute.arch.fence_view_async_shared()" in window, (
            f"prefill_mg.py:{idx + 1}: mbarrier_arrive missing preceding fence_view_async_shared():\n"
            + "\n".join(lines[max(0, idx - 8) : idx + 2])
        )
    assert arrives >= 7, f"Expected >= 7 fenced mbarrier_arrive sites, found {arrives}"

    # Audit EVERY consumer barrier_id=1 release in prefill_mg.py (multi-line barrier() calls).
    consumer_bar1_fenced = 0
    for idx, line in enumerate(lines):
        if "barrier_id=1," not in line or line.lstrip().startswith("#"):
            continue
        window = "\n".join(lines[max(0, idx - 6) : idx])
        if "cute.arch.fence_view_async_shared()" in window:
            consumer_bar1_fenced += 1
    assert consumer_bar1_fenced >= 2, (
        f"Expected >= 2 fenced consumer barrier(1) releases, found {consumer_bar1_fenced}"
    )

    # Ported #175 GLM_NEXT pipelined helpers + 8-slot w_fp8_bufs in smem_mg.py.
    for fn_name in (
        "_s1_qk_nope_glm_next_mg2_pipelined",
        "_run_glm_next_fp8_pipelined",
    ):
        assert hasattr(prefill_mg, fn_name), f"Missing ported #175 helper {fn_name}"
    assert "use_240_24_reg_budget" in src
    smem_src = inspect.getsource(smem_mg)
    assert "w_fp8_bufs" in smem_src

    # Monotonic spec bump 11 -> 12.
    _assert_spec_version(
        "attention/_shared/mla/prefill_mg.py", "attention.mla.sm120.prefill_mg", 12
    )


# ---------------------------------------------------------------------------
# 2. P6-B: 2x32 528B Conflict-Free SWA + blk=320 + Single-Pass Epilogue
# ---------------------------------------------------------------------------


def _simulate_swa32_lockfree_protocol(swa_sub_tiles: int, num_extra_tiles: int) -> None:
    """Pure-CPU simulation verifying 2x32 SWA + Slot-2 Indexed lock-free mbarrier phases."""
    # Buffers:
    #   SWA sub-buf 0, 1: 32 rows x 528 B each (occupy [0 .. 33,800 B) inside kv_fp8 slots 0..1)
    #   Indexed Slot 2:   starts at 38,912 B (strictly disjoint from SWA sub-bufs 0..1!)
    # Check disjointness on exact SMEM layout first:
    swa_total = 2 * 32 * 528 + 8
    slot2_off = 2 * (64 * 304)
    assert swa_total == 33800 < slot2_off == 38912

    io_events: list[tuple[str, int, int]] = []
    math_events: list[tuple[str, int, int]] = []

    # Producer (IO) timeline
    if swa_sub_tiles > 0:
        # Subtile 0 -> slot 0, phase 0 (no empty wait)
        io_events.append(("fill", 0, 0))
        if swa_sub_tiles > 1:
            # Subtile 1 -> slot 1, phase 0 (no empty wait)
            io_events.append(("fill", 1, 0))
        if num_extra_tiles > 0:
            # Overlap Indexed Tile 0 into disjoint Slot 2!
            io_events.append(("fill", 2, 0))
        for st in range(2, swa_sub_tiles):
            s_idx = st & 1
            empty_phase = ((st - 2) // 2) & 1
            io_events.append(("wait_empty", s_idx, empty_phase))
            io_events.append(("fill", s_idx, ((st) // 2) & 1))
        # After all SWA subtiles finish, wait for consumers to drain SWA slots 0..1
        # before overwriting kv_fp8 slots 0..1 with Indexed Tile 1/2.
        if num_extra_tiles > 1:
            io_events.append(("wait_empty", 0, ((swa_sub_tiles - 1) // 2) & 1))
            if swa_sub_tiles > 1:
                io_events.append(("wait_empty", 1, ((swa_sub_tiles - 2) // 2) & 1))

    # Consumer (Math) timeline
    if swa_sub_tiles > 0:
        for st in range(swa_sub_tiles):
            s_idx = st & 1
            phase = (st // 2) & 1
            math_events.append(("wait_full", s_idx, phase))
            math_events.append(("release_empty", s_idx, phase))

    # Verify exact 1-to-1 matching between every fill and wait_full on slots 0 and 1,
    # and every wait_empty matched by a preceding release_empty with the same (slot, phase).
    fills = [(s, p) for op, s, p in io_events if op == "fill" and s in (0, 1)]
    waits = [(s, p) for op, s, p in math_events if op == "wait_full" and s in (0, 1)]
    assert fills == waits, f"Mismatch for swa={swa_sub_tiles}, extra={num_extra_tiles}"

    released = set(
        (s, p) for op, s, p in math_events if op == "release_empty" and s in (0, 1)
    )
    for op, s, p in io_events:
        if op == "wait_empty":
            assert (s, p) in released, (
                f"Deadlock: IO waits on empty ({s}, {p}) never released "
                f"(swa={swa_sub_tiles}, extra={num_extra_tiles})"
            )


def test_p6b_swa32_protocol_blk320_and_epilogue_cpu():
    from b12x.attention import compressed_sparse_mla as csm
    from b12x.attention._shared.mla import io_mg, prefill_mg, smem_mg
    from b12x.attention.compressed_sparse_mla import _preparation as csm_prep
    from b12x.attention.compressed_sparse_mla import _tuning as csm_tuning

    assert csm.MLA_PREFILL_MG_SUPPORTS_SWA32_PIPE is True
    assert csm.MLA_PREFILL_MG_SUPPORTS_DSV41_BLK320 is True
    assert csm.MLA_PREFILL_MG_SUPPORTS_MXFP8_INV_ROPE_OUT is True

    # Verify SMEM budget <= 101,376 B and 528 B conflict-free stride.
    from b12x.attention._shared.mla.traits import make_unified_traits

    assert 528 % 128 == 16
    assert 2 * 32 * 528 + 8 <= 2 * 64 * 304  # 33,800 B < 38,912 B (Slot 2 disjoint!)
    v41_traits = make_unified_traits(
        smem_mg.ModelType.DSV41,
        smem_mg.ComputeMode.BF16,
        smem_mg.ScaleFormat.NVFP4_E4M3,
    )
    v41_bf16_2 = smem_mg.make_smem_layout_mg(v41_traits, mg_n_hg=2)
    assert v41_bf16_2.total_bytes <= smem_mg.SM120_SMEM_CARVEOUT_BYTES
    assert 2 * 32 * 528 + 8 <= v41_bf16_2.kv_fp8_buf_bytes * 2

    # Exhaustive protocol check across swa_sub_tiles in [0..16] x num_extra_tiles in [0..8].
    for swa_sub_tiles in range(17):
        for num_extra_tiles in range(9):
            _simulate_swa32_lockfree_protocol(swa_sub_tiles, num_extra_tiles)

    # Verify helpers exist in io_mg and prefill_mg.
    assert hasattr(io_mg, "io_issue_gather_dsv41_swa32")
    pmg_src = inspect.getsource(prefill_mg)
    for sym in (
        "s1_qk_dsv41_swa32_mg2",
        "_run_dsv41_bf16_swa32_subtile",
        "s7_empty_row_zero_store_mg",
        "s7_epilogue_h32",
        "B12X_MLA_PREFILL_SWA32_PIPE",
        "B12X_MLA_PREFILL_DSV41_BLK320",
    ):
        assert sym in pmg_src, f"Missing P6-B symbol {sym} in prefill_mg.py"

    # blk=320 & swa32_pipe geometry on UnifiedPrefillMGKernel.
    k_on = prefill_mg.UnifiedPrefillMGKernel(
        v41_traits,
        v41_bf16_2,
        128,
        16,
        1,
        32,
        (32 * 576, 576, 1),
        2048,
        (32 * 512, 512, 1),
        (32, 1),
        False,
        2048,
        has_extra=True,
        swa32_pipe=True,
        dsv41_blk320=True,
    )
    assert k_on.block_threads == 320
    assert k_on.io_threads == 64
    assert k_on.swa32_pipe is True

    k_off = prefill_mg.UnifiedPrefillMGKernel(
        v41_traits,
        v41_bf16_2,
        128,
        16,
        1,
        32,
        (32 * 576, 576, 1),
        2048,
        (32 * 512, 512, 1),
        (32, 1),
        False,
        2048,
        has_extra=True,
        swa32_pipe=False,
        dsv41_blk320=False,
    )
    assert k_off.block_threads == 384
    assert k_off.io_threads == 128
    assert k_off.swa32_pipe is False

    # Context key tracks SWA32/BLK320 toggles + TuningContract bumped monotonically.
    assert "B12X_MLA_PREFILL_SWA32_PIPE" in inspect.getsource(
        csm_prep._compressed_sparse_mla_pdl_key
    )
    assert csm_tuning.TUNING.query_schema_version == 27
    assert csm_tuning.TUNING.config_schema_version == 23
    assert csm_tuning._ARITHMETIC_TUNING.query_schema_version == 28


# ---------------------------------------------------------------------------
# 3. P6-C: Fused inv-RoPE + MXFP8 TDG Epilogue API & Pure-CPU Reference Parity
# ---------------------------------------------------------------------------


def _ref_inv_rope_mxfp8_fast_b16(
    x_bf16: torch.Tensor, angles_f32: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference CPU math matching s7_epilogue_mxfp8_inv_rope_mg and _quantize_attention_inv_rope_to_tdg_kernel."""
    # x_bf16: (T, H, 512), angles_f32: (T, 32)
    x = x_bf16.float().clone()
    cos_a = torch.cos(angles_f32).unsqueeze(1)  # (T, 1, 32)
    sin_a = torch.sin(angles_f32).unsqueeze(1)
    x_even = x[..., 448:512:2]
    x_odd = x[..., 449:512:2]
    # Inverse RoPE matches wo_mxfp8.py:
    #   re' = re * cos + im * sin
    #   im' = -re * sin + im * cos
    rot_even = (x_even * cos_a + x_odd * sin_a).to(torch.bfloat16).float()
    rot_odd = (-x_even * sin_a + x_odd * cos_a).to(torch.bfloat16).float()
    x[..., 448:512:2] = rot_even
    x[..., 449:512:2] = rot_odd

    # Block-32 MXFP8 quantization with FAST_B16_SCALE (ue8m0 power-of-two ceil of amax / 448).
    blocks = x.view(*x.shape[:-1], 16, 32)
    amax = blocks.abs().amax(dim=-1)
    # Match pow2_ceil_ue8m0(amax / 448.0):
    ratio = amax / 448.0
    exp_bits = torch.where(
        ratio > 0,
        torch.clamp(torch.ceil(torch.log2(torch.clamp(ratio, min=2**-127))) + 127, 0, 254),
        torch.zeros_like(ratio),
    ).to(torch.uint8)
    scale = torch.where(
        exp_bits > 0,
        torch.ldexp(torch.ones_like(ratio), exp_bits.to(torch.int32) - 127),
        torch.ones_like(ratio),
    )
    scaled = torch.where(
        (exp_bits > 0).unsqueeze(-1), blocks / scale.unsqueeze(-1), torch.zeros_like(blocks)
    )
    q_e4m3 = scaled.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q_e4m3.view(*x.shape[:-1], 512), exp_bits


def test_p6c_mxfp8_inv_rope_epilogue_and_wo_hooks_cpu():
    from b12x.attention._shared.mla import prefill_mg
    from b12x.attention.compressed_sparse_mla import _preparation as csm_prep
    from b12x.attention.compressed_sparse_mla import _tuning as csm_tuning
    from b12x.gemm import wo_projection

    # Verify WO prequantized hooks & exports.
    assert wo_projection.WO_PROJECTION_SUPPORTS_PREQUANTIZED_OUT is True
    assert callable(wo_projection.run_prequantized_out)
    assert callable(wo_projection.prequantized_x_q_views)
    assert callable(wo_projection.supports_prequantized)

    # Verify invocation_from_descriptors & SparseMlaQuery omit mxfp8_inv_rope_heads_per_group when 0, keep it when >0.
    from b12x.preparation import FrozenMapping

    q_desc = FrozenMapping(
        {"shape": (1024, 32, 576), "stride": (32 * 576, 576, 1), "alignment": 16, "dtype": "bfloat16"}
    )
    swa_desc = FrozenMapping(
        {"shape": (16, 128, 656), "stride": (128 * 656, 656, 1), "alignment": 16, "dtype": "uint8"}
    )
    inv_default = csm_prep.invocation_from_descriptors(
        q=q_desc, swa_cache=swa_desc, q_angles_present=True
    )
    assert "mxfp8_inv_rope_heads_per_group" not in inv_default
    inv_mxfp8 = csm_prep.invocation_from_descriptors(
        q=q_desc,
        swa_cache=swa_desc,
        q_angles_present=True,
        mxfp8_inv_rope_heads_per_group=16,
    )
    assert inv_mxfp8["mxfp8_inv_rope_heads_per_group"] == 16

    q_base_kw = dict(
        cache_format="dsv41_hybrid",
        layout="paged",
        mode="prefill",
        q_dtype="bfloat16",
        kv_dtype="uint8",
        num_q_heads=32,
        qk_head_dim=576,
        v_head_dim=512,
        swa_width=512,
        swa_page_size=128,
        indexed_width=2048,
        indexed_page_size=128,
        query_rows=1024,
        max_batch=1,
        max_kv_rows=2048,
        max_page_table_width=2048,
        max_q_chunks=1,
        decode_row_capacity=0,
        use_cuda_graph=False,
        q_shape=(1024, 32, 576),
        q_stride=(32 * 576, 576, 1),
        q_alignment=16,
        swa_cache_shape=(16, 128, 656),
        swa_cache_stride=(128 * 656, 656, 1),
        swa_cache_alignment=16,
        indexed_cache_present=True,
        indexed_cache_shape=(16, 128, 656),
        indexed_cache_stride=(128 * 656, 656, 1),
        indexed_cache_alignment=16,
        attn_sink_present=False,
        return_lse=False,
        lse_scale="base2",
        output_mode="internal",
    )
    q0 = csm_tuning.SparseMlaQuery(**q_base_kw)
    assert "mxfp8_inv_rope_heads_per_group" not in q0.to_dict()
    q16 = csm_tuning.SparseMlaQuery(**q_base_kw, mxfp8_inv_rope_heads_per_group=16)
    assert q16.to_dict()["mxfp8_inv_rope_heads_per_group"] == 16

    # Verify dedicated *_mxfp8 kernel entries leave BF16 entries untouched.
    pmg_src = inspect.getsource(prefill_mg)
    for entry in (
        "def s7_epilogue_mxfp8_inv_rope_mg",
        "def call_single_mxfp8",
        "def call_dual_mxfp8",
        "def call_single_rope_mxfp8",
        "def call_dual_rope_mxfp8",
    ):
        assert entry in pmg_src, f"Missing P6-C entry {entry}"

    # Pure-CPU sanity check on inv-RoPE + MXFP8 round-trip accuracy (< 6% E4M3 quantization noise).
    torch.manual_seed(0)
    x = torch.randn((4, 32, 512), dtype=torch.bfloat16)
    angles = torch.randn((4, 32), dtype=torch.float32)
    q_vals, exp_bits = _ref_inv_rope_mxfp8_fast_b16(x, angles)
    assert q_vals.shape == (4, 32, 512) and q_vals.dtype == torch.float8_e4m3fn
    assert exp_bits.shape == (4, 32, 16) and exp_bits.dtype == torch.uint8
    scale = torch.ldexp(torch.ones_like(exp_bits, dtype=torch.float32), exp_bits.to(torch.int32) - 127)
    recon = (q_vals.float().view(4, 32, 16, 32) * scale.unsqueeze(-1)).view(4, 32, 512)
    # Non-RoPE prefix [0..448) reconstructs x[..., :448] within E4M3 3-bit mantissa tolerance.
    rel_err = (recon[..., :448] - x[..., :448].float()).norm() / x[..., :448].float().norm()
    assert rel_err < 0.05


# ---------------------------------------------------------------------------
# 4. P9: Fused 24-Col Projection in MHCPostPrePrefillGramKernel
# ---------------------------------------------------------------------------


def test_p9_mhc_prefill_gram_fused_proj_contract_cpu():
    from b12x.norm.mhc import _kernels as mhc_kernels
    from b12x.norm.mhc import _preparation as mhc_prep
    from b12x.norm.mhc import _tuning as mhc_tuning
    from b12x.preparation import FrozenMapping

    assert mhc_kernels.MHC_PREFILL_GRAM_SUPPORTS_FUSE_PROJ is True
    assert "B12X_MHC_PREFILL_FUSE_PROJ" in mhc_prep._CONTROL_NAMES

    # Verify geometry & SMEM budget (<= 48 KiB -> 2 CTAs/SM) across all production hidden sizes.
    for hidden in (4096, 5120, 7168):
        k = mhc_kernels.MHCPostPrePrefillGramProjKernel(
            hidden_size=hidden, lagged_mix=True, fuse_norm=True, norm_eps=1e-6
        )
        assert k.tile_m == 32
        assert k.num_warps == 8
        assert k.num_threads == 256
        assert k.mma_warps == 6
        assert k.num_macro == hidden // 64
        # SMEM: a[2, 32, 136] BF16 (17,408 B) + b[2, 24, 132] FP32 (25,344 B) = 42,752 B
        smem_bytes = 2 * 32 * 136 * 2 + 2 * 24 * 132 * 4
        assert smem_bytes == 42_752 <= 49_152

    # Env toggle default ON and A/B disable -> compact_projection_splits=1 vs config.k_splits.
    q_on = mhc_tuning.MhcQuery(
        dtype="bfloat16",
        max_tokens=6144,
        hidden_size=4096,
        split_k=64,
        operation="post_pre",
        has_norm_weight=True,
        lagged_mix=True,
    )
    q_off = mhc_tuning.MhcQuery(
        dtype="bfloat16",
        max_tokens=6144,
        hidden_size=4096,
        split_k=64,
        operation="post_pre",
        has_norm_weight=True,
        lagged_mix=True,
        controls=FrozenMapping({"B12X_MHC_PREFILL_FUSE_PROJ": "0"}),
    )
    nat = mhc_prep._NativeLaunch("tf32")
    cfg = mhc_tuning._tf32_config(
        tile_m=64,
        tile_n=24,
        tile_k=64,
        num_stages=3,
        num_m_warps=4,
        num_n_warps=1,
        k_splits=4,
    )
    assert mhc_prep._prefill_fuse_proj_enabled(q_on, nat) is True
    assert mhc_prep._prefill_fuse_proj_enabled(q_off, nat) is False
    assert mhc_prep._lagged_finalize_options(q_on, cfg, nat)["compact_projection_splits"] == 1
    assert mhc_prep._lagged_finalize_options(q_off, cfg, nat)["compact_projection_splits"] == 4
    assert mhc_prep._finalize_options(q_on, cfg, nat)["compact_projection_splits"] == 1
    assert mhc_prep._finalize_options(q_off, cfg, nat)["compact_projection_splits"] == 4

    # Verify compensated TF32 MMA + streaming out + L2-resident y + spec bump 6 -> 7.
    ksrc = inspect.getsource(mhc_kernels.MHCPostPrePrefillGramProjKernel)
    assert "tf32_mma_m16n8k8_f32" in ksrc
    assert "_tf32_residual_bits" in ksrc
    assert "_st_global_cs_v4_u32_safe" in ksrc
    assert "_st_global_wb_v4_u32_safe" in ksrc
    launch_src = inspect.getsource(mhc_kernels._run_mhc_post_pre_prefill_gram_launch)
    assert "KernelCompileSpec.from_key(compile_name, 7, compile_key)" in launch_src

    # Monotonic TuningContract bumps.
    assert mhc_tuning.TUNING.query_schema_version == 23
    assert mhc_tuning.TUNING.candidate_contract_version == 39


# ---------------------------------------------------------------------------
# 5. D8: Single-Launch Fused ReadOnlyFnFusedM18 (M <= 18)
# ---------------------------------------------------------------------------


def test_d8_split_lagged_fused_m18_contract_cpu():
    from b12x.norm.mhc import _split_lagged as sl

    assert sl.MHC_SPLIT_LAGGED_SUPPORTS_FUSED_M18 is True
    assert sl.SPLIT_LAGGED_FUSED_MAX_TOKENS == 18

    # Verify 56..80 CTAs (fits cleanly inside H24's idle-SM window) across all hidden sizes.
    for hidden, exp_ctas, exp_k_steps in ((4096, 64, 2), (5120, 80, 2), (7168, 56, 4)):
        k = sl.ReadOnlyFnFusedM18(hidden, 1e-6, 1e-6, 20, use_pdl=True)
        assert k.num_ctas == exp_ctas
        assert k.k_steps == exp_k_steps
        assert k.num_ctas * k.k_steps * 32 == hidden
        assert 48 <= k.num_ctas <= 80
        # SMEM: a[32, 132] BF16 (8,448 B) + b[2, 24, 132] FP32 (25,344 B) + 16 B flag = 33,808 B
        smem_bytes = 32 * 132 * 2 + 2 * 24 * 132 * 4 + 16
        assert smem_bytes == 33_808 <= 49_152

    # Env toggle default OFF (opt-in via "1") and clean A/B enable.
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("B12X_MHC_SPLIT_FUSED_M18", None)
        assert sl._split_fused_m18_enabled() is False
    with mock.patch.dict(os.environ, {"B12X_MHC_SPLIT_FUSED_M18": "1"}):
        assert sl._split_fused_m18_enabled() is True

    # Deadlock-free last-CTA atomic protocol + L2-coherent cg loads + counter self-reset + PDL.
    ksrc = inspect.getsource(sl.ReadOnlyFnFusedM18.kernel)
    assert "griddepcontrol_wait()" in ksrc
    assert ksrc.index("griddepcontrol_wait()") < ksrc.index("residual_out[")
    assert "_atomic_add_acq_rel_gpu_i32" in ksrc
    assert "_st_relaxed_gpu_i32" in ksrc
    assert "ld_global_cg_f32" in ksrc
    assert "prev == Int32(self.num_ctas - 1)" in ksrc
    # Confirm PTX fence.acq_rel.gpu + atom.acq_rel.gpu.global.add.s32 in atomic helper.
    atom_src = inspect.getsource(sl._atomic_add_acq_rel_gpu_i32)
    assert "fence.acq_rel.gpu;" in atom_src
    assert "atom.acq_rel.gpu.global.add.s32" in atom_src

    # Dedicated spec registered in compile_readonly_fn_sinkhorn while preserving 2-kernel specs.
    csrc = inspect.getsource(sl.compile_readonly_fn_sinkhorn)
    assert '"norm.mhc.readonly_fn_fused_m18"' in csrc
    assert '"norm.mhc.readonly_fn_partial_m8", 3' in csrc
    assert '"norm.mhc.readonly_fn_partial", 3' in csrc
    assert '"norm.mhc.split_finalize",\n                2,' in csrc


# ---------------------------------------------------------------------------
# 6. P10: W4A8 MoE Phase 1 & Phase 2 Conditional L2 + Hoisted Scale Shifts
# ---------------------------------------------------------------------------


def test_p10_w4a8_l2_multitile_and_hoisted_sfb_cpu():
    from b12x._lib.intrinsics import memory as b12x_mem
    from b12x.moe._shared.kernels import w4a8_phase1, w4a8_phase2
    from b12x.moe._shared.kernels.dynamic.kernel import MoEDynamicKernelBackend
    from b12x.moe.fused_moe import _tuning as moe_tuning

    # PTX evict_normal policy helper exists.
    assert "L2::evict_normal" in inspect.getsource(b12x_mem.create_l2_evict_normal_policy)

    # Env toggle default OFF (opt-in via "1"); P1_N128 default strictly untouched (False).
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("B12X_W4A8_L2_MULTITILE", None)
        os.environ.pop("B12X_MOE_W4A8_P1_N128", None)
        assert w4a8_phase1.w4a8_l2_multitile_enabled() is False
        assert w4a8_phase1.w4a8_p1_n128_enabled() is False
    with mock.patch.dict(os.environ, {"B12X_W4A8_L2_MULTITILE": "1"}):
        assert w4a8_phase1.w4a8_l2_multitile_enabled() is True

    # Dynamic kernel plumbs l2_multitile into both Phase 1 and Phase 2.
    dyn_on = MoEDynamicKernelBackend(
        sf_vec_size=32,
        mma_tiler_mn=(128, 128),
        quant_recipe="w4a8_mx",
        w4a8_repacked=True,
        materialize_intermediate=True,
        share_input_across_experts=True,
        prequantized_input=True,
        w4a8_l2_multitile=True,
        num_topk=6,
    )
    assert dyn_on.materialized_phase1_kernel.l2_multitile is True
    assert dyn_on.materialized_phase2_kernel.l2_multitile is True
    dyn_off = MoEDynamicKernelBackend(
        sf_vec_size=32,
        mma_tiler_mn=(128, 128),
        quant_recipe="w4a8_mx",
        w4a8_repacked=True,
        materialize_intermediate=True,
        share_input_across_experts=True,
        prequantized_input=True,
        w4a8_l2_multitile=False,
        num_topk=6,
    )
    assert dyn_off.materialized_phase1_kernel.l2_multitile is False
    assert dyn_off.materialized_phase2_kernel.l2_multitile is False

    # Conditional L2 policy per expert_tiles > 1 in BOTH Phase 1 and Phase 2.
    for mod in (w4a8_phase1, w4a8_phase2):
        src = inspect.getsource(mod)
        assert "create_l2_evict_normal_policy()" in src
        assert "expert_tiles > Int32(1)" in src

    # Verify sfb >> scale_shift and asc[blk] >> scale_shift are hoisted out of m_blocks loops!
    p1_task_src = inspect.getsource(w4a8_phase1.W4A8MaterializedPhase1Kernel._run_task)
    assert "gate_scale_words[nt] >> scale_shift" not in p1_task_src
    assert "up_scale_words[nt] >> scale_shift" not in p1_task_src
    assert "asc[blk] >> scale_shift" not in p1_task_src
    assert "gate_scale_words[nt] >> Uint32(16)" in p1_task_src
    assert "up_scale_words[nt] >> Uint32(16)" in p1_task_src

    p2_task_src = inspect.getsource(w4a8_phase2.W4A8MaterializedPhase2Kernel._run_task_m128)
    assert "sfb_reg[nt] >> scale_shift" not in p2_task_src
    assert "asc[blk] >> scale_shift" not in p2_task_src
    assert "sfb_reg[nt] >> Uint32(16)" in p2_task_src
    assert "asc[blk] >> Uint32(16)" in p2_task_src

    # Monotonic spec + contract bumps.
    _assert_spec_version("moe/fused_moe/_impl.py", "integration.tp_moe.dynamic", 33)
    assert moe_tuning.TUNING.candidate_contract_version == 80


# ---------------------------------------------------------------------------
# 7. P7: PCIe DMA pieces=1 <= 3 MiB, CopyLaunch grid_x <= 64, Scratch Views
# ---------------------------------------------------------------------------


def test_p7_pcie_dma_copy_cap_single_piece_and_scratch_views_cpu():
    from b12x.comm.pcie import _dma_kernels, _dma_preparation, pcie_dma

    # 1. CopyLaunch grid_x capped at <= 64 by default (down from 256).
    assert _dma_kernels._COPY_MAX_GRID == 64
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("B12X_PCIE_DMA_COPY_MAX_GRID", None)
        assert _dma_kernels._copy_max_grid() == 64
    with mock.patch.dict(os.environ, {"B12X_PCIE_DMA_COPY_MAX_GRID": "32"}):
        assert _dma_kernels._copy_max_grid() == 32

    # Verify dma_sm_copy passes grid_x <= 64 for a 16 MiB copy.
    captured_grid: list[int] = []
    dk = _dma_kernels.DmaKernels.__new__(_dma_kernels.DmaKernels)
    fake_launchers = SimpleNamespace(
        copy=lambda dst, src, packs, grid_x, stream: captured_grid.append(int(grid_x))
    )
    dk._require_launchers = lambda: fake_launchers
    with mock.patch.object(_dma_kernels, "current_cuda_stream", return_value=0):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("B12X_PCIE_DMA_COPY_MAX_GRID", None)
            dk.dma_sm_copy(0x1000, 0x2000, 16 << 20)
    assert captured_grid == [64]

    # 2. _pick_ag_pieces uses pieces=1 for <= 3 MiB (5 -> 3 CopyLaunches), 2 above 3 MiB.
    ch = pcie_dma.PCIeDmaAllReduce.__new__(pcie_dma.PCIeDmaAllReduce)
    ch._pieces_override = 0
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("B12X_PCIE_DMA_AG_SINGLE_PIECE_MAX_BYTES", None)
        for nbytes in (256 << 10, 1 << 20, 2 << 20, 3 << 20):
            assert ch._pick_ag_pieces(nbytes // 2, nbytes) == 1
        assert ch._pick_ag_pieces((4 << 20) // 2, 4 << 20) == 2
        # all_reduce _pick_pieces retains pieces=2 at >= 1 MiB.
        assert ch._pick_pieces((2 << 20) // 2, 2 << 20) == 2

    # 3. Consumer-direct DMA scratch views API surface & _DmaExecutionState wiring.
    assert pcie_dma.PCIE_DMA_AG_SUPPORTS_SCRATCH_VIEWS is True
    for method in (
        "scratch_slot_views",
        "all_gather_to_scratch",
        "release_all_gather_scratch",
        "all_gather_scratch_views",
    ):
        assert hasattr(pcie_dma.PCIeDmaAllReduce, method), f"Missing {method}"
    for method in ("run_all_gather_to_scratch", "release_all_gather_scratch"):
        assert hasattr(_dma_preparation._DmaExecutionState, method), f"Missing {method}"

    # Verify _ScratchSlabView exposes valid v3 __cuda_array_interface__.
    v = pcie_dma._ScratchSlabView(0x4000, 4096, owner=object())
    cai = v.__cuda_array_interface__
    assert cai == {"shape": (4096,), "typestr": "|u1", "data": (0x4000, False), "version": 3}

    # Verify _run_prepared_all_gather_to_scratch emits ZERO dma_sm_copy calls!
    ag_scratch_src = inspect.getsource(
        pcie_dma.PCIeDmaAllReduce._run_prepared_all_gather_to_scratch
    )
    assert "dma_sm_copy" not in ag_scratch_src


# ---------------------------------------------------------------------------
# 8. All 49 TuningContract source_fingerprint checks
# ---------------------------------------------------------------------------


def test_wave22b_all_tuning_contracts_fingerprint_cleanly_cpu():
    from b12x.preparation.catalog import TUNING_COMPONENTS

    assert len(TUNING_COMPONENTS) >= 49
    for reg in TUNING_COMPONENTS:
        contract = reg.load()
        fp = contract.source_fingerprint
        assert isinstance(fp, str) and len(fp) == 64, (
            f"{reg.component_id}: invalid source_fingerprint {fp!r}"
        )
        assert int(fp, 16) > 0


def test_p6c_mxfp8_out_omits_unused_bf16_scratch_output_cpu():
    """Wave 22B.1 regression test: fused MXFP8 inv-RoPE MLA must NOT allocate a dead BF16 output in scratch."""
    from b12x.attention.compressed_sparse_mla import _preparation as prep

    q = prep.SparseMlaQuery(
        num_q_heads=64,
        query_rows=3072,
        qk_head_dim=512,
        v_head_dim=512,
        q_dtype="bfloat16",
        kv_dtype="uint8",
        q_shape=(3072, 64, 512),
        q_stride=(32768, 512, 1),
        q_alignment=16,
        swa_cache_shape=(256, 64, 576),
        swa_cache_stride=(36864, 576, 1),
        swa_cache_alignment=16,
        indexed_cache_present=True,
        indexed_cache_shape=(256, 64, 576),
        indexed_cache_stride=(36864, 576, 1),
        indexed_cache_alignment=16,
        attn_sink_present=True,
        return_lse=False,
        lse_scale="base2",
        output_mode="internal",
        max_batch=16,
        max_kv_rows=16384,
        max_page_table_width=2048,
        max_q_chunks=None,
        decode_row_capacity=None,
        layout="compressed_dsv4",
        cache_format="deepseek_v41",
        mode="extend",
        swa_width=128,
        indexed_width=512,
        swa_page_size=64,
        indexed_page_size=64,
        use_cuda_graph=True,
        compute_mode="auto",
        q_angles_present=True,
        mxfp8_inv_rope_heads_per_group=16,
    )
    cfg = prep.SparseMlaConfig(single_pass=True, max_chunks_per_row=1, split_chunk_size=64)
    caps = prep._caps(q, cfg, 0)
    assert caps.output_mode == "provided"
    sp = prep.plan_compressed_sparse_mla_scratch(caps, execution_config=cfg)
    (spec,) = sp.scratch_specs()
    # 3072 * 512 * 4B mapped_indices (6 MiB) + 3072 * 64 * 4B final_lse (0.75 MiB) = 6.75 MiB,
    # NOT 198.75 MiB with a dead 192 MiB BF16 output buffer!
    assert spec.shape[0] < 16 * 1024 * 1024, (
        f"Dead BF16 output leaked into P6-C MLA scratch: {spec.shape[0] / 1048576:.2f} MiB"
    )

