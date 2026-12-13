"""CPU-only bit-exact algebraic proof & atomic contract tests for W4A8 canonical prepack."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from b12x.moe._shared.kernels.dynamic.kernel import MoEDynamicKernelBackend
from b12x.moe._shared.kernels.geglu import MoEDynamicKernelGeglu
from b12x.moe._shared.kernels.persistent_layer._layout import attach_compiled_meta
from b12x.moe._shared.kernels.relu2 import MoEDynamicKernelRelu2
from b12x.moe._shared.kernels.silu import MoEDynamicKernelSilu, MoEDynamicKernelSwiGLUOAI
from b12x.moe._shared.kernels.situ import MoEDynamicKernelSitu
from b12x.moe._shared.kernels.tiny_decode import (
    MoETinyDecodeKernelBackend,
    MoETinyDecodeKernelBackendPhase1,
    MoETinyDecodeKernelBackendPhase2,
)
from b12x.moe._shared.kernels.w4a8.weights import (
    W4A8_DEFAULT_WEIGHT_PACK,
    W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    W4A8_WEIGHT_PACK_STANDARD,
    apply_w4a8_canonical_lane_u32,
    apply_w4a8_nibble_split_u32,
    invert_w4a8_canonical_lane_u32,
    invert_w4a8_nibble_split_u32,
    normalize_w4a8_weight_pack,
    repack_w4a8_weights,
    require_matching_w4a8_weight_pack,
)
from b12x.moe._shared.kernels.w4a8_compact_activation import (
    W4A8CompactMicroActivationKernel,
)
from b12x.moe._shared.kernels.w4a8_compact_micro import (
    _DirectW4A8CompactLaunch,
    launch_w4a8_compact_micro,
)
from b12x.moe._shared.kernels.w4a8_compact_projection import (
    W4A8CompactCoalescedFC1Kernel,
    W4A8CompactCoalescedFC2Kernel,
    W4A8CompactMicroProjectionActivationKernel,
    W4A8CompactMicroProjectionKernel,
)
from b12x.moe._shared.kernels.w4a8_persistent_ffn import (
    W4A8PersistentFFNMegakernel,
    launch_w4a8_persistent_ffn,
    persistent_ffn_workspace_nbytes,
)
from b12x.moe._shared.kernels.w4a8_persistent_layer import (
    W4A8PersistentLayerMegakernel,
    launch_w4a8_persistent_layer,
    persistent_layer_workspace_nbytes,
)
from b12x.moe._shared.kernels.w4a8_phase1 import W4A8MaterializedPhase1Kernel
from b12x.moe._shared.kernels.w4a8_phase2 import W4A8MaterializedPhase2Kernel
from b12x.moe.fused_moe._impl import (
    _PreparedW4A8Weights,
    _decode_dynamic_w4a8_weight_pack,
    _encode_dynamic_launch_policy,
    _logical_weight_to_w4a8_rp_inplace,
    _w4a8_prepared_dict,
    _w4a8_weight_pack_of,
)


# -----------------------------------------------------------------------------
# Pure-Python PTX Instruction Models (Bit-Exact Emulation of SM120 Intrinsics)
# -----------------------------------------------------------------------------


def _u32_to_i32_tensor(x_i64: torch.Tensor) -> torch.Tensor:
    u = x_i64 & 0xFFFFFFFF
    return torch.where(u >= 0x80000000, u - 0x100000000, u).to(torch.int32)


def _i32_tensor_to_u32_i64(x_i32: torch.Tensor) -> torch.Tensor:
    return x_i32.to(torch.int64) & 0xFFFFFFFF


def _ptx_prmt(a: int, b: int, sel: int) -> int:
    """Bit-exact model of PTX ``prmt.b32`` (default mode, 8 source bytes)."""
    src = [(a >> (8 * i)) & 0xFF for i in range(4)] + [
        (b >> (8 * i)) & 0xFF for i in range(4)
    ]
    out = 0
    for i in range(4):
        idx = (sel >> (4 * i)) & 0x7
        out |= src[idx] << (8 * i)
    return out


def _ptx_e2m1x8_to_qmma(word: int, *, no_mask: bool = False) -> tuple[int, int]:
    """Bit-exact model of ``e2m1x8_to_qmma_e2m1x8`` in ``mma.py``."""
    word &= 0xFFFFFFFF
    s = (word << 2) & 0xFFFFFFFF
    t = (word >> 2) & 0xFFFFFFFF
    lo = _ptx_prmt(s, t, 0x5140)
    hi = _ptx_prmt(s, t, 0x7362)
    if not no_mask:
        lo &= 0x3C3C3C3C
        hi &= 0x3C3C3C3C
    return lo, hi


def _ptx_e2m1x8_to_qmma_presplit(word: int, *, no_mask: bool = False) -> tuple[int, int]:
    """Bit-exact model of ``e2m1x8_to_qmma_e2m1x8_presplit`` in ``mma.py``."""
    word &= 0xFFFFFFFF
    lo = (word << 2) & 0xFFFFFFFF
    hi = (word >> 2) & 0xFFFFFFFF
    if not no_mask:
        lo &= 0x3C3C3C3C
        hi &= 0x3C3C3C3C
    return lo, hi


def _ptx_e2m1x8_unsplit_nibbles(word: int) -> int:
    """Bit-exact model of ``e2m1x8_unsplit_nibbles`` in ``mma.py``."""
    word &= 0xFFFFFFFF
    lo = word & 0x0F0F0F0F
    hi = (word >> 4) & 0x0F0F0F0F
    lo = (lo | (lo >> 4)) & 0x00FF00FF
    hi = (hi | (hi >> 4)) & 0x00FF00FF
    return _ptx_prmt(lo, hi, 0x6420)


_E2M1_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _decode_qmma_e2m1_bytes(reg: int) -> list[float]:
    """Decode 4 E2M1 nibbles from bits 5:2 of each byte in a QMMA register."""
    return [_E2M1_LUT[((reg >> (8 * i + 2)) & 0xF)] for i in range(4)]


# -----------------------------------------------------------------------------
# 1. Exact Bit-Level Algebraic Identity Proofs
# -----------------------------------------------------------------------------


def test_nibble_split_bijection_and_presplit_ptx_identity_all_256_bytes():
    """Verify exact 32-bit identity across ALL 256 byte values in all 4 lanes."""
    all_bytes = torch.arange(256, dtype=torch.int64)
    words_list = []
    for byte_lane in range(4):
        words_list.append(all_bytes << (8 * byte_lane))
    # Also test replicated byte patterns (0xBB_BB_BB_BB) and random uint32 words.
    words_list.append(
        all_bytes | (all_bytes << 8) | (all_bytes << 16) | (all_bytes << 24)
    )
    rng = torch.Generator().manual_seed(2026)
    rand_u32 = torch.randint(0, 1 << 32, (2048,), dtype=torch.int64, generator=rng)
    words_list.append(rand_u32)

    all_i32 = _u32_to_i32_tensor(torch.cat(words_list))
    presplit = apply_w4a8_nibble_split_u32(all_i32)
    restored = invert_w4a8_nibble_split_u32(presplit)
    assert torch.equal(restored, all_i32)
    assert torch.equal(
        apply_w4a8_nibble_split_u32(invert_w4a8_nibble_split_u32(all_i32)), all_i32
    )

    raw_ints = _i32_tensor_to_u32_i64(all_i32).tolist()
    pre_ints = _i32_tensor_to_u32_i64(presplit).tolist()
    for raw_w, pre_w in zip(raw_ints, pre_ints):
        # 1) Masked presplit decode is 32-bit IDENTICAL to standard decode.
        std_lo, std_hi = _ptx_e2m1x8_to_qmma(raw_w, no_mask=False)
        pre_lo, pre_hi = _ptx_e2m1x8_to_qmma_presplit(pre_w, no_mask=False)
        assert pre_lo == std_lo
        assert pre_hi == std_hi

        # 2) Unmasked presplit decode has IDENTICAL bits 5:2 in every byte.
        unm_lo, unm_hi = _ptx_e2m1x8_to_qmma_presplit(pre_w, no_mask=True)
        assert (unm_lo & 0x3C3C3C3C) == std_lo
        assert (unm_hi & 0x3C3C3C3C) == std_hi

        # 3) PTX e2m1x8_unsplit_nibbles exactly inverts apply_w4a8_nibble_split_u32.
        assert _ptx_e2m1x8_unsplit_nibbles(pre_w) == raw_w


def test_canonical_lane_bijection_and_phase12_prmt_equivalence():
    """Verify standard (2-LDS + prmt.b32 + e2m1x8) == canonical_presplit (1-LDS + presplit)."""
    rng = torch.Generator().manual_seed(42)
    # Shape [batch, r8=8, cgrp=4, n8=4] in int32
    std_w = _u32_to_i32_tensor(
        torch.randint(0, 1 << 32, (4, 8, 4, 4), dtype=torch.int64, generator=rng)
    )

    canon_lane = apply_w4a8_canonical_lane_u32(std_w)
    assert torch.equal(invert_w4a8_canonical_lane_u32(canon_lane), std_w)
    assert torch.equal(
        apply_w4a8_canonical_lane_u32(invert_w4a8_canonical_lane_u32(std_w)),
        std_w,
    )

    canon_presplit = apply_w4a8_nibble_split_u32(canon_lane)

    # Check every lane (r8, cgrp) in a warp:
    # Standard Phase1/Phase2 computes:
    #   lo_cgrp = cgrp >> 1, hi_cgrp = lo_cgrp + 2, sel = 0x5410 if (cgrp & 1) == 0 else 0x7632
    #   b_word = prmt(std[r8, lo_cgrp, n8], std[r8, hi_cgrp, n8], sel)
    #   (b0, b1) = e2m1x8_to_qmma_e2m1x8(b_word)
    # Canonical-presplit computes:
    #   (b0, b1) = e2m1x8_to_qmma_e2m1x8_presplit(canon_presplit[r8, cgrp, n8])
    std_u = _i32_tensor_to_u32_i64(std_w)
    pre_u = _i32_tensor_to_u32_i64(canon_presplit)
    for b in range(4):
        for r8 in range(8):
            for cgrp in range(4):
                lo_c = cgrp >> 1
                hi_c = lo_c + 2
                sel = 0x5410 if (cgrp & 1) == 0 else 0x7632
                for n8 in range(4):
                    w_lo = int(std_u[b, r8, lo_c, n8].item())
                    w_hi = int(std_u[b, r8, hi_c, n8].item())
                    std_b0, std_b1 = _ptx_e2m1x8_to_qmma(_ptx_prmt(w_lo, w_hi, sel))
                    pre_word = int(pre_u[b, r8, cgrp, n8].item())
                    pre_b0, pre_b1 = _ptx_e2m1x8_to_qmma_presplit(pre_word)
                    assert pre_b0 == std_b0
                    assert pre_b1 == std_b1


def test_k32_dot_product_0ulp_identity_across_all_consumer_families():
    """Prove 0-ULP K32 dot-product identity for standard, persistent/compact, and tiny_decode."""
    rng = torch.Generator().manual_seed(1337)
    # 16 rows x 32 K-elements packed as 4 int32 words (8 nibbles each), shape [16, cgrp=4, 1].
    w_words = _u32_to_i32_tensor(
        torch.randint(0, 1 << 32, (16, 4, 1), dtype=torch.int64, generator=rng)
    )
    # Random activation vector a[0..31] (using exact representable floats).
    a_vec = torch.randint(-8, 9, (32,), generator=rng).to(torch.float32) * 0.25

    w_u = _i32_tensor_to_u32_i64(w_words[:, :, 0])
    # Reference K32 dot product in exact FP32 per row:
    ref_dots = []
    for r in range(16):
        s = 0.0
        for c in range(4):
            w = int(w_u[r, c].item())
            for nib in range(8):
                s += _E2M1_LUT[(w >> (4 * nib)) & 0xF] * float(
                    a_vec[8 * c + nib].item()
                )
        ref_dots.append(s)

    # Transform to canonical_presplit along axis -2 (cgrp):
    w_canon_pre = apply_w4a8_nibble_split_u32(apply_w4a8_canonical_lane_u32(w_words))
    pre_u = _i32_tensor_to_u32_i64(w_canon_pre[:, :, 0])

    # 1) Standard m16n8k32 & Persistent/Compact m16n8k32 (A=canonical [4c..4c+3, 16+4c..16+4c+3]):
    for r in range(16):
        acc = 0.0
        for c in range(4):
            pre_w = int(pre_u[r, c].item())
            reg0, reg1 = _ptx_e2m1x8_to_qmma_presplit(pre_w)
            w0_vals = _decode_qmma_e2m1_bytes(reg0)
            w1_vals = _decode_qmma_e2m1_bytes(reg1)
            # Canonical activation fragment for lane c (y_fp8_ptx / inter_fp8 b12x_order=False):
            a0_vals = [float(a_vec[4 * c + i].item()) for i in range(4)]
            a1_vals = [float(a_vec[16 + 4 * c + i].item()) for i in range(4)]
            for i in range(4):
                acc += w0_vals[i] * a0_vals[i] + w1_vals[i] * a1_vals[i]
        assert acc == ref_dots[r], f"row {r}: {acc} != {ref_dots[r]}"

    # 2) Tiny-decode consumer: e2m1x8_unsplit_nibbles + canonical activation loads (4*c, 16+4*c):
    for r in range(16):
        acc = 0.0
        for c in range(4):
            pre_w = int(pre_u[r, c].item())
            unsplit_w = _ptx_e2m1x8_unsplit_nibbles(pre_w)
            for jp in range(4):
                k_base = 4 * c + (2 * jp if jp < 2 else 16 + 2 * (jp - 2))
                w_lo = _E2M1_LUT[(unsplit_w >> (8 * jp)) & 0xF]
                w_hi = _E2M1_LUT[(unsplit_w >> (8 * jp + 4)) & 0xF]
                acc += w_lo * float(a_vec[k_base].item()) + w_hi * float(
                    a_vec[k_base + 1].item()
                )
        assert acc == ref_dots[r], f"tiny_decode row {r}: {acc} != {ref_dots[r]}"


def test_repack_w4a8_weights_and_cpu_inplace_agreement():
    """Verify repack_w4a8_weights and _logical_weight_to_w4a8_rp_inplace agree bit-for-bit."""
    rng = torch.Generator().manual_seed(99)
    # 2 experts, N=256, K=128 (exact 1 N-tile x 1 K-tile)
    w_raw = torch.randint(0, 256, (2, 256, 64), dtype=torch.uint8, generator=rng)
    w_sf = torch.randint(1, 200, (2, 256, 4), dtype=torch.uint8, generator=rng)

    rp_std_ref, sfb_std = repack_w4a8_weights(
        w_raw, w_sf, weight_pack=W4A8_WEIGHT_PACK_STANDARD
    )
    rp_pre_ref, sfb_pre = repack_w4a8_weights(
        w_raw, w_sf, weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
    )
    rp_default, sfb_default = repack_w4a8_weights(w_raw, w_sf)
    assert torch.equal(rp_pre_ref, rp_default)
    assert torch.equal(sfb_std, sfb_pre)
    assert torch.equal(sfb_pre, sfb_default)
    assert not torch.equal(rp_std_ref, rp_pre_ref)

    # Transforming standard -> canonical_presplit along cgrp dim (-2) matches directly repacked:
    std_8d = rp_std_ref.reshape(2, 1, 1, 4, 8, 8, 4, 4)
    retransformed = apply_w4a8_nibble_split_u32(
        apply_w4a8_canonical_lane_u32(std_8d)
    ).reshape_as(rp_pre_ref)
    assert torch.equal(retransformed, rp_pre_ref)

    # CPU path of _logical_weight_to_w4a8_rp_inplace matches repack_w4a8_weights bit-for-bit:
    for pack in (W4A8_WEIGHT_PACK_STANDARD, W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT):
        rp_inplace = _logical_weight_to_w4a8_rp_inplace(
            w_raw.clone(), size_k=128, size_n=256, weight_pack=pack
        )
        expected = (
            rp_std_ref if pack == W4A8_WEIGHT_PACK_STANDARD else rp_pre_ref
        ).reshape(-1)
        assert torch.equal(rp_inplace.view(torch.int32).reshape(-1), expected)

    # Also test rotated / gated half-aligned shape (N=512, K=128, rot=256, half=256):
    w_gate_up = torch.randint(0, 256, (1, 512, 64), dtype=torch.uint8, generator=rng)
    rp_gu_std = _logical_weight_to_w4a8_rp_inplace(
        w_gate_up.clone(),
        size_k=128,
        size_n=512,
        row_rotation=256,
        gated_half_rows=256,
        weight_pack=W4A8_WEIGHT_PACK_STANDARD,
    ).view(torch.int32)
    rp_gu_pre = _logical_weight_to_w4a8_rp_inplace(
        w_gate_up.clone(),
        size_k=128,
        size_n=512,
        row_rotation=256,
        gated_half_rows=256,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    ).view(torch.int32)
    rp_gu_std_8d = rp_gu_std.reshape(1, 2, 1, 4, 8, 8, 4, 4)
    rp_gu_pre_8d = rp_gu_pre.reshape(1, 2, 1, 4, 8, 8, 4, 4)
    assert torch.equal(
        apply_w4a8_nibble_split_u32(apply_w4a8_canonical_lane_u32(rp_gu_std_8d)),
        rp_gu_pre_8d,
    )


def test_n64_repack_canonical_presplit_algebra():
    """Verify TP4 n64_repack (N=576, K=5120/576) preserves exact K32 cgrp=0..3 geometry."""
    rng = torch.Generator().manual_seed(576)
    # Emulate _qweight_to_w4a8_n64_kernel layout: [E=1, n_tiles=2, k32=18, n32=4, r8=8, cgrp=4, n8=4]
    std_n64 = _u32_to_i32_tensor(
        torch.randint(
            0, 1 << 32, (1, 2, 18, 4, 8, 4, 4), dtype=torch.int64, generator=rng
        )
    )
    pre_n64 = apply_w4a8_nibble_split_u32(apply_w4a8_canonical_lane_u32(std_n64))
    std_u = _i32_tensor_to_u32_i64(std_n64)
    # Emulate exact Triton _qweight_to_w4a8_n64_kernel formulas for CANONICAL_PRESPLIT=True:
    for cgrp in range(4):
        lo_c = cgrp >> 1
        hi_c = lo_c + 2
        half_shift = (cgrp & 1) * 16
        w_lo = (std_u[..., lo_c, :] >> half_shift) & 0xFFFF
        w_hi = (std_u[..., hi_c, :] >> half_shift) & 0xFFFF
        w = w_lo | (w_hi << 16)
        w_split = _u32_to_i32_tensor(
            (w & 0x0000000F)
            | ((w & 0x000000F0) << 4)
            | ((w & 0x00000F00) << 8)
            | ((w & 0x0000F000) << 12)
            | ((w & 0x000F0000) >> 12)
            | ((w & 0x00F00000) >> 8)
            | ((w & 0x0F000000) >> 4)
            | (w & 0xF0000000)
        )
        assert torch.equal(w_split, pre_n64[..., cgrp, :])


# -----------------------------------------------------------------------------
# 2. Atomic Typed Contract & Fail-Fast Mismatch Across EVERY W4A8 Consumer
# -----------------------------------------------------------------------------


def test_weight_pack_normalization_and_mismatch_helper():
    assert W4A8_DEFAULT_WEIGHT_PACK == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
    assert normalize_w4a8_weight_pack(None) == W4A8_DEFAULT_WEIGHT_PACK
    assert normalize_w4a8_weight_pack("standard") == W4A8_WEIGHT_PACK_STANDARD
    assert (
        normalize_w4a8_weight_pack("canonical_presplit")
        == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
    )
    with pytest.raises(ValueError, match="unsupported W4A8 weight_pack"):
        normalize_w4a8_weight_pack("bogus_pack")

    assert (
        require_matching_w4a8_weight_pack(
            "canonical_presplit", "canonical_presplit", context="test"
        )
        == "canonical_presplit"
    )
    with pytest.raises(ValueError, match="W4A8 weight_pack mismatch"):
        require_matching_w4a8_weight_pack(
            "canonical_presplit", "standard", context="test"
        )


def test_prepared_w4a8_weights_metadata_and_dict_compat():
    t = torch.zeros((1,), dtype=torch.uint8)
    prepared_default = _PreparedW4A8Weights(
        w13_rp=t,
        w13_sfb=t,
        w2_rp=t,
        w2_sfb=t,
        num_experts=384,
        hidden_size=5120,
        intermediate_size=768,
        params_dtype=torch.bfloat16,
    )
    assert prepared_default.weight_pack == W4A8_DEFAULT_WEIGHT_PACK
    assert _w4a8_weight_pack_of(prepared_default) == W4A8_DEFAULT_WEIGHT_PACK

    prepared_std = _PreparedW4A8Weights(
        w13_rp=t,
        w13_sfb=t,
        w2_rp=t,
        w2_sfb=t,
        num_experts=384,
        hidden_size=5120,
        intermediate_size=768,
        params_dtype=torch.bfloat16,
        weight_pack="standard",
    )
    assert _w4a8_weight_pack_of(prepared_std) == "standard"

    dict_payload = {
        "w13_rp": t,
        "w13_sfb": t,
        "w2_rp": t,
        "w2_sfb": t,
        "weight_pack": "standard",
        "n64_repack": False,
    }
    assert _w4a8_weight_pack_of(dict_payload) == "standard"
    normalized = _w4a8_prepared_dict(dict_payload)
    assert normalized["w13_rp"] is t


def test_phase1_and_phase2_weight_pack_contract_and_cache_keys():
    p1_pre = W4A8MaterializedPhase1Kernel(
        activation="silu",
        source_tile_m=128,
        weight_pack="canonical_presplit",
    )
    p1_std = W4A8MaterializedPhase1Kernel(
        activation="silu",
        source_tile_m=128,
        weight_pack="standard",
    )
    assert p1_pre.weight_pack == "canonical_presplit"
    assert p1_pre.canonical_presplit is True
    assert p1_std.weight_pack == "standard"
    assert p1_std.canonical_presplit is False
    assert p1_pre.__cache_key__ != p1_std.__cache_key__
    p1_pre.validate_weight_pack("canonical_presplit")
    with pytest.raises(ValueError, match="W4A8 weight_pack mismatch"):
        p1_pre.validate_weight_pack("standard")
    with pytest.raises(ValueError, match="unsupported W4A8 weight_pack"):
        W4A8MaterializedPhase1Kernel(activation="silu", weight_pack="invalid")

    p2_pre = W4A8MaterializedPhase2Kernel(
        source_tile_m=128,
        weight_pack="canonical_presplit",
    )
    p2_std = W4A8MaterializedPhase2Kernel(
        source_tile_m=128,
        weight_pack="standard",
    )
    assert p2_pre.weight_pack == "canonical_presplit"
    assert p2_pre.canonical_presplit is True
    assert p2_std.canonical_presplit is False
    assert p2_pre.__cache_key__ != p2_std.__cache_key__
    p2_pre.validate_weight_pack("canonical_presplit")
    with pytest.raises(ValueError, match="W4A8 weight_pack mismatch"):
        p2_pre.validate_weight_pack("standard")


def test_compact_projection_and_micro_weight_pack_contract_and_fail_fast():
    act = W4A8CompactMicroActivationKernel(768, 384, swiglu_limit=None, fast_math=False)
    for cls, args, kwargs in (
        (W4A8CompactMicroProjectionKernel, (5120, 768, 6), dict(tile_n=128)),
        (
            W4A8CompactMicroProjectionActivationKernel,
            (5120, 768, 6, act),
            dict(),
        ),
        (
            W4A8CompactCoalescedFC1Kernel,
            (5120, 768, 6, 48, act),
            dict(tile_n=128),
        ),
        (W4A8CompactCoalescedFC2Kernel, (5120, 768, 48), dict()),
    ):
        k_pre = cls(*args, weight_pack="canonical_presplit", **kwargs)
        k_std = cls(*args, weight_pack="standard", **kwargs)
        assert k_pre.canonical_presplit is True
        assert k_std.canonical_presplit is False
        k_pre.validate_weight_pack("canonical_presplit")
        with pytest.raises(ValueError, match="W4A8 weight_pack mismatch"):
            k_pre.validate_weight_pack("standard")

    direct = _DirectW4A8CompactLaunch(
        max_tokens=4,
        num_topk=6,
        k=5120,
        n=768,
        experts=384,
        input_scale_count=1,
        down_scale_count=1,
        swiglu_limit=None,
        fast_math=False,
        sm_count=188,
        weight_pack="standard",
    )
    assert direct.weight_pack == "standard"
    assert direct.projection.weight_pack == "standard"
    assert direct.phase2.weight_pack == "standard"

    # Fail-fast in launch_w4a8_compact_micro on mismatched _prepared_kernel:
    fake_compiled = SimpleNamespace(_b12x_w4a8_weight_pack="standard")
    dummy_t = torch.zeros((4, 5120), dtype=torch.bfloat16)
    dummy_u8 = torch.zeros((4096,), dtype=torch.uint8)
    dummy_ids = torch.zeros((4, 6), dtype=torch.int32)
    dummy_w = torch.ones((4, 6), dtype=torch.float32)
    dummy_s = torch.ones((1,), dtype=torch.float32)
    with pytest.raises(ValueError, match="W4A8 weight_pack mismatch"):
        launch_w4a8_compact_micro(
            scratch=dummy_u8,
            output=dummy_t,
            a=dummy_t,
            topk_ids=dummy_ids,
            topk_weights=dummy_w,
            w13=dummy_u8,
            w13_scales=dummy_u8,
            w2=dummy_u8,
            w2_scales=dummy_u8,
            alpha1=dummy_s,
            alpha2=dummy_s,
            input_scale=dummy_s,
            down_scale=dummy_s,
            max_tokens=4,
            num_topk=6,
            swiglu_limit=None,
            fast_math=False,
            weight_pack="canonical_presplit",
            _prepared_kernel=fake_compiled,
        )


def test_tiny_decode_weight_pack_contract_and_fail_fast():
    td_pre = MoETinyDecodeKernelBackend(weight_pack="canonical_presplit")
    td_std = MoETinyDecodeKernelBackend(weight_pack="standard")
    assert td_pre.canonical_presplit is True
    assert td_std.canonical_presplit is False
    assert td_pre.__cache_key__ != td_std.__cache_key__
    td_pre.validate_weight_pack("canonical_presplit")
    with pytest.raises(ValueError, match="W4A8 weight_pack mismatch"):
        td_pre.validate_weight_pack("standard")

    p1 = MoETinyDecodeKernelBackendPhase1(weight_pack="canonical_presplit")
    p2 = MoETinyDecodeKernelBackendPhase2(weight_pack="standard")
    assert p1.weight_pack == "canonical_presplit"
    assert p2.weight_pack == "standard"
    assert (
        p1.__cache_key__
        != MoETinyDecodeKernelBackendPhase1(weight_pack="standard").__cache_key__
    )

    # Fail-fast in MoETinyDecodeKernelBackend.launch when compiled FC1/FC2 disagree
    # or mismatch requested weight_pack:
    dummy = torch.zeros((1,), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="W4A8 weight_pack mismatch"):
        MoETinyDecodeKernelBackend.launch(
            SimpleNamespace(_b12x_w4a8_weight_pack="standard"),
            SimpleNamespace(_b12x_w4a8_weight_pack="canonical_presplit"),
            x=dummy,
            w13_rp=dummy,
            sfb13=dummy,
            inter_fp32=dummy,
            w2_rp=dummy,
            sfb2=dummy,
            topk_ids=dummy,
            topk_weights=dummy,
            out=dummy,
            weight_pack="canonical_presplit",
        )


def test_dynamic_kernel_and_activation_wrappers_weight_pack_contract():
    # Split-materialized W4A8 kernels (silu / situ) forward weight_pack to phase1 & phase2.
    for cls in (MoEDynamicKernelBackend, MoEDynamicKernelSilu, MoEDynamicKernelSitu):
        k_pre = cls(
            32,
            (64, 128),
            quant_recipe="w4a8_mx",
            w4a8_repacked=True,
            materialize_intermediate=True,
            w4a8_weight_pack="canonical_presplit",
        )
        k_std = cls(
            32,
            (64, 128),
            quant_recipe="w4a8_mx",
            w4a8_repacked=True,
            materialize_intermediate=True,
            w4a8_weight_pack="standard",
        )
        assert k_pre.w4a8_weight_pack == "canonical_presplit"
        assert k_pre.w4a8_canonical_presplit is True
        assert k_pre.materialized_phase1_kernel.weight_pack == "canonical_presplit"
        assert k_pre.materialized_phase2_kernel.weight_pack == "canonical_presplit"
        assert k_std.w4a8_weight_pack == "standard"
        assert k_std.w4a8_canonical_presplit is False
        assert k_std.materialized_phase1_kernel.weight_pack == "standard"
        assert k_std.materialized_phase2_kernel.weight_pack == "standard"
        k_pre.validate_weight_pack("canonical_presplit")
        with pytest.raises(ValueError, match="W4A8 weight_pack mismatch"):
            k_pre.validate_weight_pack("standard")

    # Monolithic W4A8 wrappers (relu2 / geglu) accept & propagate w4a8_weight_pack cleanly.
    for cls in (MoEDynamicKernelRelu2, MoEDynamicKernelGeglu):
        k_pre = cls(
            32,
            (32, 128),
            quant_recipe="w4a8_mx",
            w4a8_repacked=True,
            materialize_intermediate=False,
            w4a8_weight_pack="canonical_presplit",
        )
        k_std = cls(
            32,
            (32, 128),
            quant_recipe="w4a8_mx",
            w4a8_repacked=True,
            materialize_intermediate=False,
            w4a8_weight_pack="standard",
        )
        assert k_pre.w4a8_weight_pack == "canonical_presplit"
        assert k_pre.w4a8_canonical_presplit is True
        assert k_std.w4a8_weight_pack == "standard"
        assert k_std.w4a8_canonical_presplit is False
        k_pre.validate_weight_pack("canonical_presplit")
        with pytest.raises(ValueError, match="W4A8 weight_pack mismatch"):
            k_pre.validate_weight_pack("standard")

    # SwiGLUOAI is nvfp4-only; verify it still forwards w4a8_weight_pack cleanly.
    oai = MoEDynamicKernelSwiGLUOAI(
        16, (128, 128), quant_recipe="nvfp4", w4a8_weight_pack="standard"
    )
    assert oai.w4a8_weight_pack == "standard"
    assert oai.w4a8_canonical_presplit is False

    # Verify launch policy bit encoding round-trip for dynamic launch op:
    for pack in (W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT, W4A8_WEIGHT_PACK_STANDARD):
        policy = _encode_dynamic_launch_policy(
            volatile_launch_state=False,
            external_route_plan_requested=False,
            policy_max_active_clusters=-1,
            planned_tile_m=64,
            planned_direct_routing=False,
            w4a8_n64_repacked=False,
            w4a8_weight_pack=pack,
        )
        assert _decode_dynamic_w4a8_weight_pack(policy) == pack


@pytest.mark.parametrize(
    "num_experts,top_k,intermediate",
    [
        (384, 6, 768),
        (384, 6, 576),
        (384, 6, 1152),
        (128, 3, 768),
        (128, 3, 576),
    ],
)
def test_persistent_ffn_and_layer_weight_pack_contract_and_fail_fast(
    num_experts: int, top_k: int, intermediate: int
):
    """Verify #347 CuTe persistent FFN + Layer megakernels across Target 384E & Draft 128E."""
    ffn_pre = W4A8PersistentFFNMegakernel(
        num_experts=num_experts,
        top_k=top_k,
        intermediate=intermediate,
        max_rows=8,
        sm_count=188,
        weight_pack="canonical_presplit",
    )
    ffn_std = W4A8PersistentFFNMegakernel(
        num_experts=num_experts,
        top_k=top_k,
        intermediate=intermediate,
        max_rows=8,
        sm_count=188,
        weight_pack="standard",
    )
    assert ffn_pre.weight_pack == "canonical_presplit"
    assert ffn_pre.canonical_presplit is True
    assert ffn_std.weight_pack == "standard"
    assert ffn_std.canonical_presplit is False
    ffn_pre.validate_weight_pack("canonical_presplit")
    with pytest.raises(ValueError, match="W4A8 weight_pack mismatch"):
        ffn_pre.validate_weight_pack("standard")

    for mode in ("full_tail", "ffn_only"):
        layer_pre = W4A8PersistentLayerMegakernel(
            mode=mode,
            num_experts=num_experts,
            top_k=top_k,
            intermediate=intermediate,
            max_rows=16,
            sm_count=188,
            weight_pack="canonical_presplit",
        )
        layer_std = W4A8PersistentLayerMegakernel(
            mode=mode,
            num_experts=num_experts,
            top_k=top_k,
            intermediate=intermediate,
            max_rows=16,
            sm_count=188,
            weight_pack="standard",
        )
        assert layer_pre.canonical_presplit is True
        assert layer_std.canonical_presplit is False
        layer_pre.validate_weight_pack("canonical_presplit")
        with pytest.raises(ValueError, match="W4A8 weight_pack mismatch"):
            layer_pre.validate_weight_pack("standard")


def test_persistent_launchers_fail_fast_on_compiled_weight_pack_mismatch(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify launch_w4a8_persistent_{ffn,layer} fail fast on compiled weight_pack mismatch."""
    import b12x.moe._shared.kernels.w4a8_persistent_ffn as ffn_mod
    import b12x.moe._shared.kernels.w4a8_persistent_layer as layer_mod

    monkeypatch.setattr(ffn_mod, "resolve_cuda_device_index", lambda _dev: 0)
    monkeypatch.setattr(layer_mod, "resolve_cuda_device_index", lambda _dev: 0)

    y_norm = torch.zeros((4, 5120), dtype=torch.bfloat16)
    out = torch.zeros_like(y_norm)
    w_router = torch.zeros((384, 5120), dtype=torch.bfloat16)
    bias = torch.zeros((384,), dtype=torch.float32)
    dummy = torch.zeros((16,), dtype=torch.uint8)
    sh_gu = torch.zeros((2 * 768, 5120), dtype=torch.uint8)
    sh_dn = torch.zeros((5120, 768), dtype=torch.uint8)

    ws_ffn = torch.zeros((persistent_ffn_workspace_nbytes(768, 8),), dtype=torch.uint8)
    fake_ffn_compiled = attach_compiled_meta(
        SimpleNamespace(),
        "w4a8_persistent_ffn",
        {
            "device_index": 0,
            "num_experts": 384,
            "top_k": 6,
            "hidden": 5120,
            "intermediate": 768,
            "max_rows": 8,
            "ctas_per_sm": 1,
            "sm_count": 188,
            "use_pdl": True,
            "score_func": "sqrtsoftplus",
            "csf_inline": False,
            "world_size": 1,
            "fuse_post_mhc": False,
            "two_shot_w1_min": 17,
            "inbox_max_rows": 8,
            "weight_pack": "standard",
        },
    )
    with pytest.raises(ValueError, match="weight_pack"):
        launch_w4a8_persistent_ffn(
            y_norm=y_norm,
            w_router=w_router,
            correction_bias=bias,
            w13_rp=dummy,
            w13_sfb=dummy,
            w2_rp=dummy,
            w2_sfb=dummy,
            sh_gu_vals=sh_gu,
            sh_gu_scale_mma=dummy,
            sh_dn_vals=sh_dn,
            sh_dn_scale_mma=dummy,
            workspace=ws_ffn,
            out=out,
            top_k=6,
            routed_scaling_factor=1.0,
            intermediate=768,
            max_rows=8,
            ctas_per_sm=1,
            weight_pack="canonical_presplit",
            compiled=fake_ffn_compiled,
        )

    ws_layer = torch.zeros(
        (
            persistent_layer_workspace_nbytes(
                intermediate=768, max_rows=8, oa=3072, full_tail=False
            ),
        ),
        dtype=torch.uint8,
    )
    fake_layer_compiled = attach_compiled_meta(
        SimpleNamespace(),
        "w4a8_persistent_layer",
        {
            "device_index": 0,
            "mode": "ffn_only",
            "num_experts": 384,
            "top_k": 6,
            "hidden": 5120,
            "intermediate": 768,
            "oa": 3072,
            "max_rows": 8,
            "ctas_per_sm": 2,
            "sm_count": 188,
            "use_pdl": True,
            "score_func": "sqrtsoftplus",
            "csf_inline": False,
            "world_size": 1,
            "fuse_post_mhc": False,
            "two_shot_w0_min": 16,
            "two_shot_w1_min": 17,
            "inbox_max_rows": 8,
            "weight_pack": "standard",
        },
    )
    with pytest.raises(ValueError, match="weight_pack"):
        launch_w4a8_persistent_layer(
            mode="ffn_only",
            y_norm=y_norm,
            w_router=w_router,
            correction_bias=bias,
            w13_rp=dummy,
            w13_sfb=dummy,
            w2_rp=dummy,
            w2_sfb=dummy,
            sh_gu_vals=sh_gu,
            sh_gu_scale_mma=dummy,
            sh_dn_vals=sh_dn,
            sh_dn_scale_mma=dummy,
            ws=ws_layer,
            combined_out=out,
            num_experts=384,
            top_k=6,
            intermediate=768,
            max_rows=8,
            weight_pack="canonical_presplit",
            compiled=fake_layer_compiled,
        )


def test_zero_env_var_and_wave_identifier_hygiene():
    """Verify zero new B12X_*/FLARE_* env vars and zero wave-numbered identifiers."""
    root = Path(__file__).resolve().parents[4] / "flashinfer/experimental/b12x"
    checked = [
        root / "_lib/intrinsics/mma.py",
        root / "moe/_shared/kernels/w4a8/weights.py",
        root / "moe/_shared/kernels/w4a8_phase1.py",
        root / "moe/_shared/kernels/w4a8_phase2.py",
        root / "moe/_shared/kernels/w4a8_compact_projection.py",
        root / "moe/_shared/kernels/w4a8_compact_micro.py",
        root / "moe/_shared/kernels/tiny_decode.py",
        root / "moe/_shared/kernels/w4a8_persistent_ffn.py",
        root / "moe/_shared/kernels/w4a8_persistent_layer.py",
        root / "moe/_shared/kernels/persistent_layer/_attn_tail.py",
    ]
    env_re = re.compile(r"\b(?:B12X|FLARE)_[A-Z0-9_]*PREPACK[A-Z0-9_]*\b")
    wave_re = re.compile(r"\b(?:wave\d+|w3[3-9]|w40)\b", re.IGNORECASE)
    for path in checked:
        text = path.read_text(encoding="utf-8")
        assert not env_re.search(text), f"forbidden prepack env var in {path}"
        assert not wave_re.search(text), f"forbidden wave identifier in {path}"
