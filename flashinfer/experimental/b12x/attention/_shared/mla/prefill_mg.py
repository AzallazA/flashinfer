"""FlashInfer-shaped SM120 DSV4/GLM MG prefill path.

One CTA handles up to two HPB=16 head groups and reuses a single NoPE KV gather
across them. GLM TP8 uses a half-full head group and packs the accurate PV
HIGH/LOW residual pair into the lower/upper rows of one m16 MMA. The DSV4 RoPE
payload is intentionally not bulk-staged into smem; QK-RoPE and XV-RoPE read it
from global/L2.
"""

from __future__ import annotations

import os
from dataclasses import replace

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import Boolean, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
import cutlass._mlir.ir as ir
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x.attention._shared.cute.ops import LOG2_E
from b12x._lib.compiler import (
    DimKey,
    KernelCompileSpec,
    key_field,
    tensor_key,
)
from b12x._lib.compiler import launch as b12x_launch, run_compiled
from b12x._lib.compile_plan import compile_only_launches_enabled
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.intrinsics.atomics import (
    atomic_max_shared_f32_offset,
    ld_shared_f32_offset,
    st_shared_bf16_from_f32,
    st_shared_bf16x2_from_f32,
    st_shared_f32_offset,
    st_shared_u32,
)
from b12x._lib.intrinsics.packed import (
    byte_perm,
    f32_to_raw_bits,
    mxfp8_pair_to_bf16x2_sm120,
    nvfp4_pair_to_bf16x2_sm120,
    pack_f32x2_to_bfloat2,
)
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_b16,
    ld_global_cs_v4_u32,
    ld_global_nc_u32,
    ld_global_nc_v4_u32,
    ld_global_v4_f32,
    ld_global_v4_u32,
    ld_shared_u16_offset,
    ld_shared_u8_offset,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x2_b16,
    ldmatrix_m8n8x4_b16,
    ldmatrix_m16n16x1_trans_b8,
    quantize_scaled_store_shared_v2_e4m3,
    shared_ptr_to_u32,
    st_global_cs_v4_u32,
    st_shared_u8,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.conversion import (
    cvt_e4m3_to_f32_via_f16,
    cvt_f32x4_to_e4m3x4,
    dequant_kv_e4m3_pair_to_bf16x2,
    f16x2_to_f32x2,
    fp4_decode_2,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32, fmin_f32, rcp_approx_ftz
from b12x._lib.intrinsics.constants import mma_m16n8k16_f32_bf16
from b12x._lib.intrinsics.mma import mma_m16n8k32_f32_e4m3, mxfp8_mma_m16n8k32_f32_e4m3

from .decode_math import (
    EPILOGUE_FINAL_BF16,
    _NEG_INF,
    _cvt_e4m3x2_to_f16x2,
    _cvt_f32x2_to_e4m3x2,
    _d2_load_b_fp8,
    _d2_load_b_fp8_perm,
    _exp2_approx_ftz_f32,
    _fp32_to_ue8m0_byte,
    _ld_u8_zext,
    _log2_approx_ftz_f32,
    _nvfp4_pair_bfloat2,
    _u32_to_f32,
    _ue8m0_zext_byte_to_fp32,
    _w_perm_col,
    ld_shared_f32,
    ld_shared_u32,
    s0_quantize_q_to_smem,
    s0_normalize_dsv41_kv_to_fp8,
    s1_qk_nope_block_scaled,
    s6_xv_nope,
    st_shared_f32,
    s7_epilogue,
)
from .io_mg import (
    io_issue_gather_dsv41_idx32,
    io_issue_gather_dsv41_swa16,
    io_issue_gather_dsv41_swa32,
    io_issue_gather_dsv4_nope,
    io_issue_gather_glm_mg,
    io_issue_q_bf16_tma,
)
from .smem_mg import get_prefill_mg_shared_storage_cls, make_smem_layout_mg
from .traits import (
    ComputeMode,
    ModelType,
    ScaleFormat,
    UnifiedMLATraits,
    is_glm_model_type,
    make_unified_traits,
    resolve_unplanned_traits,
)


MLA_PREFILL_MG_SUPPORTS_Q_ANGLES = True
MLA_PREFILL_MG_SUPPORTS_SWA32_PIPE = True
MLA_PREFILL_MG_SUPPORTS_SWA_DBUF = True
MLA_PREFILL_MG_SUPPORTS_CONTIG_PV = True
MLA_PREFILL_MG_SUPPORTS_DSV41_BLK320 = True
MLA_PREFILL_MG_SUPPORTS_MXFP8_INV_ROPE_OUT = True

_CAND_WINDOW = 64
_DSV4_HEAD_DIM = 512
_GLM_HEAD_DIM = 576
_GLM_NEXT_HEAD_DIM = 512
_PREFILL_BLOCK_THREADS = 384
_PREFILL_IO_THREADS = 128
_DSV41_SWA32_BUF_BYTES = 32 * 528
_DSV41_SWA32_VALID_MASK_OFF = 2 * _DSV41_SWA32_BUF_BYTES  # 33,792 B (< 38,912 B Slot 2)
# Wave 32.1-3D: 128B-aligned 4,096 B free SMEM hole between SWA32 valid masks
# [33,792..33,800) and Indexed Slot 2 [38,912..58,368), sized for 8-warp SWA32
# k-split partial exchange (256 threads * 16 B = 4,096 B) without touching sm_p.
_DSV41_SWA32_KSPLIT_HOLE_OFF = 34816
_DSV41_SWA32_KSPLIT_HOLE_BYTES = 4096
assert _DSV41_SWA32_KSPLIT_HOLE_OFF % 128 == 0
assert _DSV41_SWA32_KSPLIT_HOLE_OFF >= _DSV41_SWA32_VALID_MASK_OFF + 8
assert _DSV41_SWA32_KSPLIT_HOLE_OFF + _DSV41_SWA32_KSPLIT_HOLE_BYTES <= 2 * 64 * 304
_IO_REGS = 32
_MATH_REGS = 232
_H32_IO_REGS = 24
_H32_MATH_REGS = 240
_DSV4_IO_STRIDE = 576
_DSV4_ROPE_GMEM_OFFSET = 448
# GLM (ARBITRARY_FP32) per-token record: 512 e4m3 nope + 16 inline fp32 scales +
# 128 bf16 rope == 656B. RoPE byte offset within the record == 528 (D_NOPE +
# 4*4 inline-scale bytes). MG reads it from global/L2 (no smem staging).
_GLM_IO_STRIDE = 656
_GLM_ROPE_GMEM_OFFSET = 528
# NVFP4 MLA latent record: 256B packed E2M1 NoPE + 32B E4M3 group-16 scales +
# 16B pad + 128B bf16 rope == 432B. RoPE byte offset within the record == 304.
# Inside the staged 288B smem row the scale bytes sit at offset 256.
_NVFP4_IO_STRIDE = 432
_NVFP4_ROPE_GMEM_OFFSET = 304
_NVFP4_FP8_ROPE_IO_STRIDE = 368
_NVFP4_FP8_ROPE_SCALE_OFFSET = 288
_NVFP4_SCALE_OFFSET = 256
_NVFP4_SCALE_GROUP = 16


@dsl_user_op
def _ld_global_u32(base_ptr: Int64, *, loc=None, ip=None) -> Uint32:
    """Load 32 bits from coherent global memory (for SM120 consumer PDL)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
            "ld.global.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_cs_u32(base_ptr: Int64, val: Uint32, *, loc=None, ip=None):
    """Store 32 bits to global memory with streaming (.cs) cache hint."""
    llvm.inline_asm(
        None,
        [
            Int64(base_ptr).ir_value(loc=loc, ip=ip),
            Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_cs_u16(base_ptr: Int64, val: Uint32, *, loc=None, ip=None):
    """Store 16 bits to global memory with streaming (.cs) cache hint."""
    llvm.inline_asm(
        None,
        [
            Int64(base_ptr).ir_value(loc=loc, ip=ip),
            Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b16 h; cvt.u16.u32 h, $1; st.global.cs.u16 [$0], h; }",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_cs_v4_u32(
    base_ptr: Int64,
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
    *,
    loc=None,
    ip=None,
):
    """Store 128 bits (4 x uint32) to global memory with streaming (.cs) cache hint."""
    llvm.inline_asm(
        None,
        [
            Int64(base_ptr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _round_f32x2_via_bf16(v0: Float32, v1: Float32, *, loc=None, ip=None):
    """Round (v0, v1) through cvt.rn.bf16x2.f32 and unpack back to FP32 for exact BF16 seam parity."""
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(f32, f32)>"),
        [
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
        ],
        """{
            .reg .b32 pk, lo, hi;
            cvt.rn.bf16x2.f32 pk, $3, $2;
            shl.b32 lo, pk, 16;
            and.b32 hi, pk, 0xffff0000;
            mov.b32 $0, lo;
            mov.b32 $1, hi;
        }""",
        "=f,=f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
    )


@cute.jit
def _ld_global_u32_opt(
    base_ptr: Int64, *, coherent_loads: cutlass.Constexpr = False
) -> Uint32:
    if cutlass.const_expr(coherent_loads):
        return _ld_global_u32(base_ptr)
    return ld_global_nc_u32(base_ptr)


@cute.jit
def _ld_global_index_i32(
    index_base_ptr: Int64,
    entry: Int32,
    *,
    coherent_loads: cutlass.Constexpr = False,
) -> Int32:
    """Load one selected-token index directly from the tile's global row."""
    return Int32(
        _ld_global_u32_opt(
            index_base_ptr + entry.to(Int64) * Int64(4),
            coherent_loads=coherent_loads,
        )
    )


@cute.jit
def _ld_valid_global_index_i32(
    index_base_ptr: Int64,
    entry: Int32,
    valid_count: Int32,
    *,
    coherent_loads: cutlass.Constexpr = False,
) -> Int32:
    index = Int32(-1)
    if entry < valid_count:
        index = _ld_global_index_i32(
            index_base_ptr, entry, coherent_loads=coherent_loads
        )
    return index


@cute.jit
def s3_mask_and_scale_global(
    qk,
    index_base_ptr: Int64,
    warp_first_cand: Int32,
    split_cand_start: Int32,
    split_cand_end: Int32,
    section_len: Int32,
    sm_scale_log2: Float32,
    lane: Int32,
    *,
    coherent_loads: cutlass.Constexpr = False,
):
    """FI-shaped S3: validate candidates from the global selected-index row."""
    tid = lane & Int32(3)
    c0 = warp_first_cand + tid * Int32(2)
    c1 = c0 + Int32(1)
    abs_c0 = c0 + split_cand_start
    abs_c1 = c1 + split_cand_start

    idx0 = Int32(-1)
    if abs_c0 < section_len:
        idx0 = _ld_global_index_i32(index_base_ptr, c0, coherent_loads=coherent_loads)
    idx1 = Int32(-1)
    if abs_c1 < section_len:
        idx1 = _ld_global_index_i32(index_base_ptr, c1, coherent_loads=coherent_loads)

    if abs_c0 >= split_cand_end or idx0 < Int32(0):
        qk[0] = Float32(-1.0e30)
        qk[2] = Float32(-1.0e30)
    if abs_c1 >= split_cand_end or idx1 < Int32(0):
        qk[1] = Float32(-1.0e30)
        qk[3] = Float32(-1.0e30)

    qk[0] = qk[0] * sm_scale_log2
    qk[1] = qk[1] * sm_scale_log2
    qk[2] = qk[2] * sm_scale_log2
    qk[3] = qk[3] * sm_scale_log2
    return qk


@cute.jit
def s3_mask_and_scale_global_mg2(
    qk0,
    qk1,
    kv_fp8_b: Int32,
    index_base_ptr: Int64,
    warp_first_cand: Int32,
    split_cand_start: Int32,
    split_cand_end: Int32,
    section_len: Int32,
    sm_scale_log2: Float32,
    lane: Int32,
    *,
    kv_smem_stride: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
    skip_scale: cutlass.Constexpr = False,
    coherent_loads: cutlass.Constexpr = False,
):
    """Fused MG2 S3: loads each candidate index once, masks/scales both head groups,
    and zeroes any invalid candidate's kv_fp8 smem row in-place before S4's barrier."""
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    c0 = warp_first_cand + tid * Int32(2)
    c1 = c0 + Int32(1)
    abs_c0 = c0 + split_cand_start
    abs_c1 = c1 + split_cand_start

    idx0 = Int32(-1)
    if abs_c0 < section_len:
        idx0 = _ld_global_index_i32(index_base_ptr, c0, coherent_loads=coherent_loads)
    idx1 = Int32(-1)
    if abs_c1 < section_len:
        idx1 = _ld_global_index_i32(index_base_ptr, c1, coherent_loads=coherent_loads)

    words_per_row = kv_smem_stride // 4
    # Ensure all lanes of this warp finished S1 LDSM reads of kv_fp8_b before
    # any lane overwrites an invalid candidate row in-place.
    cute.arch.sync_warp()
    if abs_c0 >= split_cand_end or idx0 < Int32(0):
        qk0[0] = Float32(-1.0e30)
        if cutlass.const_expr(hi0):
            qk0[2] = Float32(-1.0e30)
        if cutlass.const_expr(two):
            qk1[0] = Float32(-1.0e30)
            qk1[2] = Float32(-1.0e30)
        row0_dst = kv_fp8_b + c0 * Int32(kv_smem_stride)
        w = gid
        while w < Int32(words_per_row):
            st_shared_u32(row0_dst + w * Int32(4), Uint32(0))
            w += Int32(8)
    if abs_c1 >= split_cand_end or idx1 < Int32(0):
        qk0[1] = Float32(-1.0e30)
        if cutlass.const_expr(hi0):
            qk0[3] = Float32(-1.0e30)
        if cutlass.const_expr(two):
            qk1[1] = Float32(-1.0e30)
            qk1[3] = Float32(-1.0e30)
        row1_dst = kv_fp8_b + c1 * Int32(kv_smem_stride)
        w = gid
        while w < Int32(words_per_row):
            st_shared_u32(row1_dst + w * Int32(4), Uint32(0))
            w += Int32(8)

    if cutlass.const_expr(not skip_scale):
        qk0[0] = qk0[0] * sm_scale_log2
        qk0[1] = qk0[1] * sm_scale_log2
        if cutlass.const_expr(hi0):
            qk0[2] = qk0[2] * sm_scale_log2
            qk0[3] = qk0[3] * sm_scale_log2
        if cutlass.const_expr(two):
            qk1[0] = qk1[0] * sm_scale_log2
            qk1[1] = qk1[1] * sm_scale_log2
            qk1[2] = qk1[2] * sm_scale_log2
            qk1[3] = qk1[3] * sm_scale_log2
    return qk0, qk1


@cute.jit
def _wfp8_row_xor(row: Int32) -> Int32:
    """FlashInfer DSV4-dual W (A-operand) smem-bank-conflict swizzle.

    Matches ``wfp8_row_xor`` in ldmatrix_sm120.cuh:76 (``row ^ (row >> 3)``).
    A self-inverse bijection on [0, 15] (it flips bit 0 with bit 3), so applying
    it symmetrically at the W store AND the ldmatrix load is numerically identity
    -- it is a pure smem-bank-conflict swizzle. Only the DSV4 dual ``pbs_extra==2``
    XV path enables it (USE_WFP8_ROW_XOR = DUAL_CACHE && pbs_extra==2,
    prefill_kernel.cuh:624); every other caller passes ``row_xor=False`` and stays
    byte-identical (the const_expr gate elides this call so the address arithmetic
    is textually unchanged).
    """
    return row ^ (row >> Int32(3))


def _to_cute(x, dtype, align=16, dynamic_layout=False):
    if x.device.type == "meta" and compile_only_launches_enabled():
        if dynamic_layout:
            raise ValueError(
                "metadata cache descriptors require the production static layout"
            )
        from cutlass.cute.runtime import make_fake_tensor

        return make_fake_tensor(
            dtype, tuple(x.shape), tuple(x.stride()), assumed_align=align
        )
    if compile_only_launches_enabled() and hasattr(x, "fake_mode"):
        from cutlass.cute.runtime import make_fake_tensor

        leading_dim = next(
            (idx for idx, stride in enumerate(x.stride()) if stride == 1), None
        )
        if dynamic_layout and x.ndim >= 1 and leading_dim is not None:
            shape = tuple(cute.sym_int(32) for _ in x.shape)
            strides = tuple(
                1 if idx == leading_dim else cute.sym_int(64) for idx in range(x.ndim)
            )
        else:
            if x.numel() == 0:
                # Preserve empty optional arguments; CuTe fake layouts require
                # positive extents, while an empty CPU tensor owns no storage.
                from torch._subclasses.fake_tensor import unset_fake_temporarily

                with unset_fake_temporarily():
                    empty = torch.empty_strided(
                        tuple(x.shape),
                        tuple(x.stride()),
                        dtype=x.dtype,
                        device="cpu",
                    )
                converted = from_dlpack(empty, assumed_align=align)
                converted.element_type = dtype
                return converted
            shape, strides = tuple(x.shape), tuple(x.stride())
        return make_fake_tensor(dtype, shape, strides, assumed_align=align)
    c = from_dlpack(x, assumed_align=align)
    c.element_type = dtype
    if dynamic_layout and x.ndim >= 1:
        leading_dim = next(
            (idx for idx, stride in enumerate(x.stride()) if stride == 1), None
        )
        if leading_dim is not None:
            c = c.mark_layout_dynamic(leading_dim=leading_dim)
    return c


def _cache_base_tensor(cache: torch.Tensor) -> torch.Tensor:
    if cache.is_contiguous():
        return cache.reshape(-1)
    if cache.ndim < 2:
        return cache

    # Packed vLLM cache views retain page subdimensions and a storage_offset
    # into a larger per-block allocation. The MG kernels do raw pointer-offset
    # indexing, so expose this layer's full physical span as a 1-D view and keep
    # the packed block stride in the explicit stride argument.
    span = 1
    for size, stride in zip(cache.shape, cache.stride(), strict=True):
        span += (int(size) - 1) * int(stride)
    return torch.as_strided(cache, size=(span,), stride=(1,))


def _cache_block_stride_bytes(
    cache: torch.Tensor,
    *,
    page_size: int,
    is_glm: bool,
    record_bytes: int | None = None,
) -> int:
    from b12x.attention._shared.mla.compressed_reference import (
        COMPRESSED_SPARSE_MLA_BYTES_PER_TOKEN,
    )

    if is_glm:
        # GLM-family per-token contiguous record: 656B (ARBITRARY_FP32) or
        # 432B (NVFP4_E4M3). ``record_bytes`` comes from traits.kv_gmem_stride.
        rec = int(record_bytes) if record_bytes is not None else _GLM_IO_STRIDE
        expected = int(page_size) * rec
    else:
        expected = int(page_size) * COMPRESSED_SPARSE_MLA_BYTES_PER_TOKEN
    if is_glm and cache.is_contiguous():
        return expected
    # Use the tensor's physical page stride for padded views.
    if cache.ndim >= 2:
        stride = int(cache.stride(0)) * int(cache.element_size())
        if stride < expected:
            raise ValueError(
                f"SM120 sparse MLA prefill cache block stride {stride} is "
                f"smaller than page payload {expected}"
            )
        return stride
    return expected


def _topk_bucket(topk: int) -> int:
    return 1 << (max(int(topk), 1) - 1).bit_length()


@cute.jit
def _smem_byte(base_addr: Int32, byte_off) -> Int32:
    return base_addr + Int32(byte_off)


@cute.jit
def _dsv4_record_off(
    idx: Int32, page_block_size: Int32, stride_kv_block: Int64
) -> Int64:
    block_idx = idx // page_block_size
    local_idx = idx - block_idx * page_block_size
    return Int64(block_idx) * stride_kv_block + Int64(local_idx) * Int64(
        _DSV4_IO_STRIDE
    )


@cute.jit
def _dsv4_rope_base_off(
    idx: Int32, page_block_size: Int32, stride_kv_block: Int64
) -> Int64:
    """Full DSV4 RoPE-record offset used by the QK prefetch paths."""
    if idx < Int32(0):
        idx = Int32(0)
    return _dsv4_record_off(idx, page_block_size, stride_kv_block) + Int64(
        _DSV4_ROPE_GMEM_OFFSET
    )


@cute.jit
def _ld_global_dsv4_rope_b16(
    rope_dim_ptr: Int64,
    idx: Int32,
    page_block_size: Int32,
    stride_kv_block: Int64,
) -> Uint32:
    out = Uint32(0)
    if idx >= Int32(0):
        byte_off = _dsv4_record_off(idx, page_block_size, stride_kv_block)
        out = ld_global_b16(rope_dim_ptr + byte_off)
    return out


@cute.jit
def s2_qk_rope_global_dsv4(
    qk,
    q_rope_base_addr: Int32,
    kv_cache_u8: cute.Tensor,
    index_base_ptr: Int64,
    warp_first_cand: Int32,
    lane: Int32,
    page_block_size: Int32,
    stride_kv_block: Int64,
    *,
    d_rope: cutlass.Constexpr,
    coherent_loads: cutlass.Constexpr = False,
):
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)
    entry = warp_first_cand + gid
    idx = _ld_global_index_i32(index_base_ptr, entry, coherent_loads=coherent_loads)
    rope_base = _dsv4_rope_base_off(idx, page_block_size, stride_kv_block)

    for ks in cutlass.range_constexpr(d_rope // 16):
        ko = Int32(ks) * Int32(16)
        a_byte = a_row * Int32(d_rope * 2) + (ko + a_col) * Int32(2)
        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(_smem_byte(q_rope_base_addr, a_byte))
        b0 = _ld_global_u32_opt(
            get_ptr_as_int64(
                kv_cache_u8, rope_base + Int64(ko + tid * Int32(2)) * Int64(2)
            ),
            coherent_loads=coherent_loads,
        )
        b1 = _ld_global_u32_opt(
            get_ptr_as_int64(
                kv_cache_u8,
                rope_base + Int64(ko + Int32(8) + tid * Int32(2)) * Int64(2),
            ),
            coherent_loads=coherent_loads,
        )
        qk[0], qk[1], qk[2], qk[3] = mma_m16n8k16_f32_bf16(
            qk[0], qk[1], qk[2], qk[3], a0, a1, a2, a3, b0, b1
        )
    return qk


@cute.jit
def s2_qk_rope_global_mg_dsv4(
    qk0,
    qk1,
    q_rope_g0_addr: Int32,
    q_rope_g1_addr: Int32,
    kv_cache_u8: cute.Tensor,
    index_base_ptr: Int64,
    warp_first_cand: Int32,
    lane: Int32,
    page_block_size: Int32,
    stride_kv_block: Int64,
    base_delta: Int64,
    valid_count: Int32,
    *,
    d_rope: cutlass.Constexpr,
    q_rope_stride: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
    coherent_loads: cutlass.Constexpr = False,
):
    """Fused DSV4 QK-RoPE.

    The KV-RoPE B operand (b0/b1) depends only on the candidate token and the
    rope chunk -- NOT on the head group. FlashInfer's prefill prefetches it once
    per tile (``prefetch_kv_rope``) and reuses it for both groups
    (``compute_qk_rope`` x MG_N_HG). This fuses the per-group
    ``s2_qk_rope_global_dsv4`` calls so the vectorized (b16-pair = nc.u32) KV-RoPE
    gather runs ONCE per CTA tile instead of once per head group, halving the
    QK-RoPE global loads. Numerically identical: same B operands, same MMAs. When
    ``n_hg==1`` the group-1 ldmatrix+MMA const_expr-elides.
    """
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)
    entry = warp_first_cand + gid
    idx = _ld_valid_global_index_i32(
        index_base_ptr, entry, valid_count, coherent_loads=coherent_loads
    )
    rope_base = _dsv4_rope_base_off(idx, page_block_size, stride_kv_block) + base_delta

    for ks in cutlass.range_constexpr(d_rope // 16):
        ko = Int32(ks) * Int32(16)
        # KV-RoPE B operand: loaded once, shared across both head groups.
        b0 = _ld_global_u32_opt(
            get_ptr_as_int64(
                kv_cache_u8, rope_base + Int64(ko + tid * Int32(2)) * Int64(2)
            ),
            coherent_loads=coherent_loads,
        )
        b1 = _ld_global_u32_opt(
            get_ptr_as_int64(
                kv_cache_u8,
                rope_base + Int64(ko + Int32(8) + tid * Int32(2)) * Int64(2),
            ),
            coherent_loads=coherent_loads,
        )
        a_byte = (a_row * Int32(q_rope_stride) + (ko + a_col)) * Int32(2)
        a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(_smem_byte(q_rope_g0_addr, a_byte))
        qk0[0], qk0[1], qk0[2], qk0[3] = mma_m16n8k16_f32_bf16(
            qk0[0], qk0[1], qk0[2], qk0[3], a00, a01, a02, a03, b0, b1
        )
        if cutlass.const_expr(n_hg == 2):
            a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(_smem_byte(q_rope_g1_addr, a_byte))
            qk1[0], qk1[1], qk1[2], qk1[3] = mma_m16n8k16_f32_bf16(
                qk1[0], qk1[1], qk1[2], qk1[3], a10, a11, a12, a13, b0, b1
            )
    return qk0, qk1


# =============================================================================
# GLM (ARBITRARY_FP32) MG QK-RoPE from global/L2.
#
# Like the DSV4 MG path, GLM MG reads the KV-RoPE B operand from global/L2 (no
# smem staging), so the 528-stride GLM KV fits the carveout for mg_n_hg==2. The
# GLM record is 656B (512 nope + 16 inline fp32 scales + 128 bf16 rope), so the
# rope byte offset within a token record is 528. The numerics are identical to
# the validated GLM decode path (decode_math.s2_qk_rope_bf16): same bf16 rope
# values, same per-lane scalar packing into the bf16 m16n8k16 MMA B operand.
# =============================================================================
@cute.jit
def _glm_rope_base_off(
    idx: Int32, page_block_size: Int32, stride_kv_block: Int64
) -> Int64:
    if idx < Int32(0):
        idx = Int32(0)
    block_idx = idx // page_block_size
    local_idx = idx - block_idx * page_block_size
    return (
        Int64(block_idx) * stride_kv_block
        + Int64(local_idx) * Int64(_GLM_IO_STRIDE)
        + Int64(_GLM_ROPE_GMEM_OFFSET)
    )


@cute.jit
def _nvfp4_rope_base_off(
    idx: Int32,
    page_block_size: Int32,
    stride_kv_block: Int64,
    *,
    fp8_rope: cutlass.Constexpr = False,
) -> Int64:
    if idx < Int32(0):
        idx = Int32(0)
    block_idx = idx // page_block_size
    local_idx = idx - block_idx * page_block_size
    if cutlass.const_expr(fp8_rope):
        record_stride = Int64(_NVFP4_FP8_ROPE_IO_STRIDE)
    else:
        record_stride = Int64(_NVFP4_IO_STRIDE)
    return (
        Int64(block_idx) * stride_kv_block
        + Int64(local_idx) * record_stride
        + Int64(_NVFP4_ROPE_GMEM_OFFSET)
    )


@cute.jit
def _ld_global_glm_rope_u32(
    kv_cache_u8: cute.Tensor,
    rope_base: Int64,
    elem: Int32,
    *,
    coherent_loads: cutlass.Constexpr = False,
) -> Uint32:
    """Load two consecutive bf16 rope elems (one u32) from global at rope_base +
    elem*2 bytes. ``elem`` is even (the lane reads bf16 pairs)."""
    return _ld_global_u32_opt(
        get_ptr_as_int64(kv_cache_u8, rope_base + Int64(elem) * Int64(2)),
        coherent_loads=coherent_loads,
    )


@cute.jit
def _ld_global_nvfp4_fp8_rope_bfloat2(
    kv_cache_u8: cute.Tensor,
    rope_base: Int64,
    elem_even: Int32,
    scale: Float32,
) -> Uint32:
    """Load/dequant two adjacent E4M3 post-RoPE values to packed BF16."""
    pair = ld_global_b16(get_ptr_as_int64(kv_cache_u8, rope_base + Int64(elem_even)))
    v0 = cvt_e4m3_to_f32_via_f16(pair & Uint32(0xFF)) * scale
    v1 = cvt_e4m3_to_f32_via_f16((pair >> Uint32(8)) & Uint32(0xFF)) * scale
    return pack_f32x2_to_bfloat2(v0, v1)


@cute.jit
def s2_qk_rope_regs_mg_glm(
    qk0,
    qk1,
    q_rope_regs0,
    q_rope_regs1,
    kv_cache_u8: cute.Tensor,
    index_base_ptr: Int64,
    warp_first_cand: Int32,
    lane: Int32,
    page_block_size: Int32,
    stride_kv_block: Int64,
    *,
    d_rope: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
    scale_format: cutlass.Constexpr = 1,
    fp8_rope: cutlass.Constexpr = False,
    coherent_loads: cutlass.Constexpr = False,
):
    """GLM MG QK-RoPE. Mirrors ``s2_qk_rope_regs_mg_dsv4`` (registerized Q-rope A,
    KV-rope B from global) but with the GLM record geometry and the GLM B-operand
    packing (decode_math.s2_qk_rope_bf16): each lane's K-rope entry is
    ``warp_first_cand + gid`` (NOT the DSV4 nt/tid layout), and b0/b1 are two
    consecutive bf16 rope-pairs of THAT one entry's rope row. The B operand
    depends only on the candidate token + rope chunk, so it is gathered once and
    reused across both head groups (n_hg==2).

    ``scale_format`` (const_expr) selects the record geometry: ARBITRARY_FP32
    (1, 656B record, rope at 528) or NVFP4_E4M3 (2, 432B record, rope at 304).
    The rope payload itself is BF16 in BOTH formats -- bit-identical loads."""
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    entry = warp_first_cand + gid
    idx = _ld_global_index_i32(index_base_ptr, entry, coherent_loads=coherent_loads)
    if cutlass.const_expr(scale_format == 2):
        rope_base = _nvfp4_rope_base_off(
            idx,
            page_block_size,
            stride_kv_block,
            fp8_rope=fp8_rope,
        )
    else:
        rope_base = _glm_rope_base_off(idx, page_block_size, stride_kv_block)
    hi0 = cutlass.const_expr(valid_hpb > 8)

    if cutlass.const_expr(scale_format == 2 and fp8_rope):
        rope_scale, _, _, _ = ld_global_v4_f32(
            get_ptr_as_int64(
                kv_cache_u8,
                rope_base
                + Int64(_NVFP4_FP8_ROPE_SCALE_OFFSET - _NVFP4_ROPE_GMEM_OFFSET),
            )
        )
    else:
        rope_scale = Float32(1.0)

    for ks in cutlass.range_constexpr(d_rope // 16):
        ko = Int32(ks) * Int32(16)
        # decode_math.s2_qk_rope_bf16 B packing: b0 = rope[ko + tid*2 .. +1],
        # b1 = rope[ko + tid*2 + 8 .. +9] of this entry's rope row.
        if cutlass.const_expr(scale_format == 2 and fp8_rope):
            b0 = _ld_global_nvfp4_fp8_rope_bfloat2(
                kv_cache_u8, rope_base, ko + tid * Int32(2), rope_scale
            )
            b1 = _ld_global_nvfp4_fp8_rope_bfloat2(
                kv_cache_u8,
                rope_base,
                ko + tid * Int32(2) + Int32(8),
                rope_scale,
            )
        else:
            b0 = _ld_global_glm_rope_u32(
                kv_cache_u8,
                rope_base,
                ko + tid * Int32(2),
                coherent_loads=coherent_loads,
            )
            b1 = _ld_global_glm_rope_u32(
                kv_cache_u8,
                rope_base,
                ko + tid * Int32(2) + Int32(8),
                coherent_loads=coherent_loads,
            )
        base = Int32(ks) * Int32(4)
        d0, d1, d2, d3 = mma_m16n8k16_f32_bf16(
            qk0[0],
            qk0[1],
            qk0[2],
            qk0[3],
            q_rope_regs0[base + 0],
            q_rope_regs0[base + 1],
            q_rope_regs0[base + 2],
            q_rope_regs0[base + 3],
            b0,
            b1,
        )
        qk0[0] = d0
        qk0[1] = d1
        if cutlass.const_expr(hi0):
            qk0[2] = d2
            qk0[3] = d3
        if cutlass.const_expr(n_hg == 2):
            qk1[0], qk1[1], qk1[2], qk1[3] = mma_m16n8k16_f32_bf16(
                qk1[0],
                qk1[1],
                qk1[2],
                qk1[3],
                q_rope_regs1[base + 0],
                q_rope_regs1[base + 1],
                q_rope_regs1[base + 2],
                q_rope_regs1[base + 3],
                b0,
                b1,
            )
    return qk0, qk1


# =============================================================================
# BF16-QK (ComputeMode.BF16) MG specialization
#
# Mirrors FlashInfer's sparse_mla prefill BF16-QK path (prefill_kernel.cuh
# :788-931 / common/q_rope.cuh): S0 loads Q-NoPE straight to BF16 smem (NO FP8
# Q-quant prologue); S1 QK-NoPE does per-thread inline FP8->BF16 K dequant
# (cvt.rn.f16x2.e4m3x2 * UE8M0 fp32 scale -> cvt.rn.bf16x2.f32) and a bf16
# m16n8k16 MMA, fusing the two head groups so the K dequant + B operand run ONCE
# per K-step. XV (S5/S6) stays FP8 -- unchanged from the FP8 path.
# =============================================================================
@cute.jit
def _s0_load_q_vec_one(
    q_base_ptr: Int64,
    g0_addr: Int32,
    g1_addr: Int32,
    head_base: Int32,
    i: Int32,
    *,
    hpb: cutlass.Constexpr,
    vecs_dim: cutlass.Constexpr,
    dst_stride: cutlass.Constexpr,
    dim_offset: cutlass.Constexpr,
    n_hg: cutlass.Constexpr,
    valid_hpb: cutlass.Constexpr,
    q_stride_head: cutlass.Constexpr,
):
    if cutlass.const_expr(n_hg == 2):
        g = i // Int32(hpb * vecs_dim)
        rem = i - g * Int32(hpb * vecs_dim)
    else:
        g = Int32(0)
        rem = i
    h = rem // Int32(vecs_dim)
    d = (rem - h * Int32(vecs_dim)) * Int32(8)
    dst = g0_addr
    if cutlass.const_expr(n_hg == 2):
        if g != Int32(0):
            dst = g1_addr
    v0, v1, v2, v3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
    if cutlass.const_expr(valid_hpb == hpb):
        v0, v1, v2, v3 = ld_global_cs_v4_u32(
            q_base_ptr
            + (
                (head_base + g * Int32(hpb) + h).to(Int64) * Int64(q_stride_head)
                + Int64(dim_offset)
                + d.to(Int64)
            )
            * Int64(2)
        )
    else:
        if h < Int32(valid_hpb):
            v0, v1, v2, v3 = ld_global_cs_v4_u32(
                q_base_ptr
                + (
                    (head_base + g * Int32(hpb) + h).to(Int64) * Int64(q_stride_head)
                    + Int64(dim_offset)
                    + d.to(Int64)
                )
                * Int64(2)
            )
    st_shared_v4_u32(dst + (h * Int32(dst_stride) + d) * Int32(2), v0, v1, v2, v3)


@dsl_user_op
def _rotate_bf16x2(
    pair_u32: Uint32, c: Float32, s: Float32, *, loc=None, ip=None
) -> Uint32:
    """Rotate one packed bf16x2 interleaved pair (a, b) in FP32 and repack to bf16x2."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(pair_u32).ir_value(loc=loc, ip=ip),
                Float32(c).ir_value(loc=loc, ip=ip),
                Float32(s).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b32 lo, hi;
                .reg .f32 a, b, t0, t1, oa, ob;
                shl.b32 lo, $1, 16;
                and.b32 hi, $1, 0xFFFF0000;
                mov.b32 a, lo;
                mov.b32 b, hi;
                mul.f32 t0, b, $3;
                mul.f32 t1, b, $2;
                neg.f32 t0, t0;
                fma.rn.f32 oa, a, $2, t0;
                fma.rn.f32 ob, a, $3, t1;
                cvt.rn.bf16x2.f32 $0, ob, oa;
            }
            """,
            "=r,r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def s0_load_q_bf16_to_smem_mg(
    q_token: cute.Tensor,  # (NUM_HEADS, D_QK) bf16 view for this token
    q_nope_bf16_g0_addr: Int32,  # smem addr of group-0 Q-NoPE bf16 buffer
    q_nope_bf16_g1_addr: Int32,  # smem addr of group-1 Q-NoPE bf16 buffer
    q_rope_g0_addr: Int32,  # smem addr of group-0 Q-rope bf16 scratch
    q_rope_g1_addr: Int32,  # smem addr of group-1 Q-rope bf16 scratch
    head_base: Int32,  # first head index of this CTA (h_start)
    tid: Int32,
    q_angles_row=None,
    *,
    d_nope: cutlass.Constexpr,  # 448 or 512
    d_rope: cutlass.Constexpr,  # 64 or 0
    hpb: cutlass.Constexpr,  # 16
    q_nope_bf16_stride: cutlass.Constexpr,  # D_NOPE + 8
    q_rope_stride: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,  # 256
    barrier_id: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
    vec_q: cutlass.Constexpr = False,
    q_stride_head: cutlass.Constexpr = 0,
    fuse_rope: cutlass.Constexpr = False,
    coherent_angles: cutlass.Constexpr = False,
    balanced_s0: cutlass.Constexpr = False,
):
    """S0 (BF16): cooperative gmem->smem BF16 copy of Q-NoPE + Q-rope for the
    ``n_hg`` head groups. Uses streaming (.cs / evict-first) 128-bit vector
    loads when Q is 16-byte aligned and contiguous along the head dimension so
    one-shot Q streams do not evict L2-resident compressed KV pages, falling
    back to the scalar path on misaligned/strided layouts.

    When ``fuse_rope=True`` (split-half FP32 ``q_angles_row`` of length 64:
    ``[cos0..31, sin0..31]``), rotates dims ``[448, 512)`` (or ``q_rope`` when
    ``d_rope == 64``) in registers before writing to shared memory."""
    bar_kw = dict(barrier_id=barrier_id, number_of_threads=num_threads)
    fuse_nope_rope = cutlass.const_expr(
        bool(fuse_rope) and int(d_nope) == 512 and int(d_rope) == 0
    )
    fuse_split_rope = cutlass.const_expr(bool(fuse_rope) and int(d_rope) == 64)

    if cutlass.const_expr(vec_q):
        q_base_ptr = get_ptr_as_int64(q_token, Int64(0))
        if (q_base_ptr.to(Int32) & Int32(15)) == Int32(0):
            vecs_nope = d_nope // 8
            total_nope = n_hg * hpb * vecs_nope
            steps_nope = (total_nope + num_threads - 1) // num_threads
            if cutlass.const_expr(total_nope % num_threads == 0):
                use_balanced_s0 = cutlass.const_expr(
                    bool(balanced_s0)
                    and bool(fuse_nope_rope)
                    and int(vecs_nope) == 64
                    and int(num_threads) == 256
                    and int(steps_nope) <= 8
                )
                if cutlass.const_expr(fuse_nope_rope):
                    if cutlass.const_expr(use_balanced_s0):
                        my_rope_step = Int32(7) - ((tid & Int32(63)) >> Int32(3))
                        has_rope_step = (
                            True
                            if cutlass.const_expr(steps_nope >= 8)
                            else (my_rope_step < Int32(steps_nope))
                        )
                        pair0 = (tid & Int32(7)) * Int32(4)
                    else:
                        pack = tid & Int32(63)
                        is_rope = pack >= Int32(56)
                        has_rope_step = is_rope
                        pair0 = (pack - Int32(56)) * Int32(4)
                    c0 = Float32(0.0)
                    c1 = Float32(0.0)
                    c2 = Float32(0.0)
                    c3 = Float32(0.0)
                    s0 = Float32(0.0)
                    s1 = Float32(0.0)
                    s2 = Float32(0.0)
                    s3 = Float32(0.0)
                    if has_rope_step:
                        c_ptr = get_ptr_as_int64(q_angles_row, pair0)
                        s_ptr = get_ptr_as_int64(q_angles_row, pair0 + Int32(32))
                        if cutlass.const_expr(coherent_angles):
                            cu0, cu1, cu2, cu3 = ld_global_v4_u32(c_ptr)
                            su0, su1, su2, su3 = ld_global_v4_u32(s_ptr)
                        else:
                            cu0, cu1, cu2, cu3 = ld_global_nc_v4_u32(c_ptr)
                            su0, su1, su2, su3 = ld_global_nc_v4_u32(s_ptr)
                        c0, c1, c2, c3 = (
                            u32_as_f32(cu0),
                            u32_as_f32(cu1),
                            u32_as_f32(cu2),
                            u32_as_f32(cu3),
                        )
                        s0, s1, s2, s3 = (
                            u32_as_f32(su0),
                            u32_as_f32(su1),
                            u32_as_f32(su2),
                            u32_as_f32(su3),
                        )
                loaded_nope = []
                dsts_nope = []
                for step in cutlass.range_constexpr(steps_nope):
                    if cutlass.const_expr(use_balanced_s0):
                        head_idx_s0 = Int32(step * 4) + (tid >> Int32(6))
                        if cutlass.const_expr(n_hg == 2):
                            g = head_idx_s0 // Int32(hpb)
                            h = head_idx_s0 - g * Int32(hpb)
                        else:
                            g = Int32(0)
                            h = head_idx_s0
                        d = ((tid + Int32(step * 8)) & Int32(63)) * Int32(8)
                    else:
                        i = Int32(step * num_threads) + tid
                        if cutlass.const_expr(n_hg == 2):
                            g = i // Int32(hpb * vecs_nope)
                            rem = i - g * Int32(hpb * vecs_nope)
                        else:
                            g = Int32(0)
                            rem = i
                        h = rem // Int32(vecs_nope)
                        d = (rem - h * Int32(vecs_nope)) * Int32(8)
                    dst = q_nope_bf16_g0_addr
                    if cutlass.const_expr(n_hg == 2):
                        if g != Int32(0):
                            dst = q_nope_bf16_g1_addr
                    v0, v1, v2, v3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    if cutlass.const_expr(valid_hpb == hpb):
                        v0, v1, v2, v3 = ld_global_cs_v4_u32(
                            q_base_ptr
                            + (
                                (head_base + g * Int32(hpb) + h).to(Int64)
                                * Int64(q_stride_head)
                                + d.to(Int64)
                            )
                            * Int64(2)
                        )
                    else:
                        if h < Int32(valid_hpb):
                            v0, v1, v2, v3 = ld_global_cs_v4_u32(
                                q_base_ptr
                                + (
                                    (head_base + g * Int32(hpb) + h).to(Int64)
                                    * Int64(q_stride_head)
                                    + d.to(Int64)
                                )
                                * Int64(2)
                            )
                    loaded_nope.append((v0, v1, v2, v3))
                    dsts_nope.append(
                        dst + (h * Int32(q_nope_bf16_stride) + d) * Int32(2)
                    )
                for step in cutlass.range_constexpr(steps_nope):
                    v0, v1, v2, v3 = loaded_nope[step]
                    if cutlass.const_expr(fuse_nope_rope):
                        do_rot = (
                            (Int32(step) == my_rope_step)
                            if cutlass.const_expr(use_balanced_s0)
                            else is_rope
                        )
                        if do_rot:
                            v0 = _rotate_bf16x2(v0, c0, s0)
                            v1 = _rotate_bf16x2(v1, c1, s1)
                            v2 = _rotate_bf16x2(v2, c2, s2)
                            v3 = _rotate_bf16x2(v3, c3, s3)
                    st_shared_v4_u32(dsts_nope[step], v0, v1, v2, v3)
            else:
                for step in cutlass.range_constexpr(steps_nope):
                    i = Int32(step * num_threads) + tid
                    if i < Int32(total_nope):
                        _s0_load_q_vec_one(
                            q_base_ptr,
                            q_nope_bf16_g0_addr,
                            q_nope_bf16_g1_addr,
                            head_base,
                            i,
                            hpb=hpb,
                            vecs_dim=vecs_nope,
                            dst_stride=q_nope_bf16_stride,
                            dim_offset=0,
                            n_hg=n_hg,
                            valid_hpb=valid_hpb,
                            q_stride_head=q_stride_head,
                        )

            if cutlass.const_expr(d_rope > 0):
                vecs_rope = d_rope // 8
                total_rope = n_hg * hpb * vecs_rope
                steps_rope = (total_rope + num_threads - 1) // num_threads
                if cutlass.const_expr(fuse_split_rope):
                    pack_r = tid & Int32(7)
                    pair0_r = pack_r * Int32(4)
                    c_ptr_r = get_ptr_as_int64(q_angles_row, pair0_r)
                    s_ptr_r = get_ptr_as_int64(q_angles_row, pair0_r + Int32(32))
                    if cutlass.const_expr(coherent_angles):
                        cu0, cu1, cu2, cu3 = ld_global_v4_u32(c_ptr_r)
                        su0, su1, su2, su3 = ld_global_v4_u32(s_ptr_r)
                    else:
                        cu0, cu1, cu2, cu3 = ld_global_nc_v4_u32(c_ptr_r)
                        su0, su1, su2, su3 = ld_global_nc_v4_u32(s_ptr_r)
                    cr0, cr1, cr2, cr3 = (
                        u32_as_f32(cu0),
                        u32_as_f32(cu1),
                        u32_as_f32(cu2),
                        u32_as_f32(cu3),
                    )
                    sr0, sr1, sr2, sr3 = (
                        u32_as_f32(su0),
                        u32_as_f32(su1),
                        u32_as_f32(su2),
                        u32_as_f32(su3),
                    )
                    for step in cutlass.range_constexpr(steps_rope):
                        i = Int32(step * num_threads) + tid
                        if i < Int32(total_rope):
                            if cutlass.const_expr(n_hg == 2):
                                g = i // Int32(hpb * vecs_rope)
                                rem = i - g * Int32(hpb * vecs_rope)
                            else:
                                g = Int32(0)
                                rem = i
                            h = rem // Int32(vecs_rope)
                            d = (rem - h * Int32(vecs_rope)) * Int32(8)
                            dst = q_rope_g0_addr
                            if cutlass.const_expr(n_hg == 2):
                                if g != Int32(0):
                                    dst = q_rope_g1_addr
                            v0, v1, v2, v3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                            if cutlass.const_expr(valid_hpb == hpb):
                                v0, v1, v2, v3 = ld_global_cs_v4_u32(
                                    q_base_ptr
                                    + (
                                        (head_base + g * Int32(hpb) + h).to(Int64)
                                        * Int64(q_stride_head)
                                        + (Int32(d_nope) + d).to(Int64)
                                    )
                                    * Int64(2)
                                )
                            else:
                                if h < Int32(valid_hpb):
                                    v0, v1, v2, v3 = ld_global_cs_v4_u32(
                                        q_base_ptr
                                        + (
                                            (head_base + g * Int32(hpb) + h).to(Int64)
                                            * Int64(q_stride_head)
                                            + (Int32(d_nope) + d).to(Int64)
                                        )
                                        * Int64(2)
                                    )
                            v0 = _rotate_bf16x2(v0, cr0, sr0)
                            v1 = _rotate_bf16x2(v1, cr1, sr1)
                            v2 = _rotate_bf16x2(v2, cr2, sr2)
                            v3 = _rotate_bf16x2(v3, cr3, sr3)
                            st_shared_v4_u32(
                                dst + (h * Int32(q_rope_stride) + d) * Int32(2),
                                v0,
                                v1,
                                v2,
                                v3,
                            )
                elif cutlass.const_expr(total_rope % num_threads == 0):
                    for step in cutlass.range_constexpr(steps_rope):
                        i = Int32(step * num_threads) + tid
                        _s0_load_q_vec_one(
                            q_base_ptr,
                            q_rope_g0_addr,
                            q_rope_g1_addr,
                            head_base,
                            i,
                            hpb=hpb,
                            vecs_dim=vecs_rope,
                            dst_stride=q_rope_stride,
                            dim_offset=d_nope,
                            n_hg=n_hg,
                            valid_hpb=valid_hpb,
                            q_stride_head=q_stride_head,
                        )
                else:
                    for step in cutlass.range_constexpr(steps_rope):
                        i = Int32(step * num_threads) + tid
                        if i < Int32(total_rope):
                            _s0_load_q_vec_one(
                                q_base_ptr,
                                q_rope_g0_addr,
                                q_rope_g1_addr,
                                head_base,
                                i,
                                hpb=hpb,
                                vecs_dim=vecs_rope,
                                dst_stride=q_rope_stride,
                                dim_offset=d_nope,
                                n_hg=n_hg,
                                valid_hpb=valid_hpb,
                                q_stride_head=q_stride_head,
                            )
        else:
            i = tid
            while i < Int32(n_hg * hpb * d_nope):
                g = i // Int32(hpb * d_nope)
                rem = i - g * Int32(hpb * d_nope)
                h = rem // Int32(d_nope)
                d = rem - h * Int32(d_nope)
                dst = q_nope_bf16_g0_addr
                if cutlass.const_expr(n_hg == 2):
                    if g != Int32(0):
                        dst = q_nope_bf16_g1_addr
                gh = head_base + g * Int32(hpb) + h
                if cutlass.const_expr(valid_hpb == hpb):
                    val = Float32(q_token[gh, d])
                else:
                    val = Float32(0.0)
                    if h < valid_hpb:
                        val = Float32(q_token[gh, d])
                if cutlass.const_expr(fuse_nope_rope):
                    if d >= Int32(448):
                        pair = (d - Int32(448)) >> Int32(1)
                        c_val = Float32(q_angles_row[pair])
                        s_val = Float32(q_angles_row[pair + Int32(32)])
                        if (d & Int32(1)) == Int32(0):
                            b_val = Float32(0.0)
                            if cutlass.const_expr(valid_hpb == hpb):
                                b_val = Float32(q_token[gh, d + Int32(1)])
                            elif h < valid_hpb:
                                b_val = Float32(q_token[gh, d + Int32(1)])
                            val = val * c_val - b_val * s_val
                        else:
                            a_val = Float32(0.0)
                            if cutlass.const_expr(valid_hpb == hpb):
                                a_val = Float32(q_token[gh, d - Int32(1)])
                            elif h < valid_hpb:
                                a_val = Float32(q_token[gh, d - Int32(1)])
                            val = a_val * s_val + val * c_val
                st_shared_bf16_from_f32(
                    dst + (h * Int32(q_nope_bf16_stride) + d) * Int32(2), val
                )
                i += Int32(num_threads)

            if cutlass.const_expr(d_rope > 0):
                i = tid
                while i < Int32(n_hg * hpb * d_rope):
                    g = i // Int32(hpb * d_rope)
                    rem = i - g * Int32(hpb * d_rope)
                    h = rem // Int32(d_rope)
                    d = rem - h * Int32(d_rope)
                    dst = q_rope_g0_addr
                    if cutlass.const_expr(n_hg == 2):
                        if g != Int32(0):
                            dst = q_rope_g1_addr
                    gh = head_base + g * Int32(hpb) + h
                    if cutlass.const_expr(valid_hpb == hpb):
                        val = Float32(q_token[gh, Int32(d_nope) + d])
                    else:
                        val = Float32(0.0)
                        if h < valid_hpb:
                            val = Float32(q_token[gh, Int32(d_nope) + d])
                    if cutlass.const_expr(fuse_split_rope):
                        pair = d >> Int32(1)
                        c_val = Float32(q_angles_row[pair])
                        s_val = Float32(q_angles_row[pair + Int32(32)])
                        if (d & Int32(1)) == Int32(0):
                            b_val = Float32(0.0)
                            if cutlass.const_expr(valid_hpb == hpb):
                                b_val = Float32(
                                    q_token[gh, Int32(d_nope) + d + Int32(1)]
                                )
                            elif h < valid_hpb:
                                b_val = Float32(
                                    q_token[gh, Int32(d_nope) + d + Int32(1)]
                                )
                            val = val * c_val - b_val * s_val
                        else:
                            a_val = Float32(0.0)
                            if cutlass.const_expr(valid_hpb == hpb):
                                a_val = Float32(
                                    q_token[gh, Int32(d_nope) + d - Int32(1)]
                                )
                            elif h < valid_hpb:
                                a_val = Float32(
                                    q_token[gh, Int32(d_nope) + d - Int32(1)]
                                )
                            val = a_val * s_val + val * c_val
                    st_shared_bf16_from_f32(
                        dst + (h * Int32(q_rope_stride) + d) * Int32(2), val
                    )
                    i += Int32(num_threads)
    else:
        # Q-NoPE -> bf16 smem (all groups). group g head h dim d.
        i = tid
        while i < Int32(n_hg * hpb * d_nope):
            g = i // Int32(hpb * d_nope)
            rem = i - g * Int32(hpb * d_nope)
            h = rem // Int32(d_nope)
            d = rem - h * Int32(d_nope)
            dst = q_nope_bf16_g0_addr
            if cutlass.const_expr(n_hg == 2):
                if g != Int32(0):
                    dst = q_nope_bf16_g1_addr
            gh = head_base + g * Int32(hpb) + h
            if cutlass.const_expr(valid_hpb == hpb):
                val = Float32(q_token[gh, d])
            else:
                val = Float32(0.0)
                if h < valid_hpb:
                    val = Float32(q_token[gh, d])
            if cutlass.const_expr(fuse_nope_rope):
                if d >= Int32(448):
                    pair = (d - Int32(448)) >> Int32(1)
                    c_val = Float32(q_angles_row[pair])
                    s_val = Float32(q_angles_row[pair + Int32(32)])
                    if (d & Int32(1)) == Int32(0):
                        b_val = Float32(0.0)
                        if cutlass.const_expr(valid_hpb == hpb):
                            b_val = Float32(q_token[gh, d + Int32(1)])
                        elif h < valid_hpb:
                            b_val = Float32(q_token[gh, d + Int32(1)])
                        val = val * c_val - b_val * s_val
                    else:
                        a_val = Float32(0.0)
                        if cutlass.const_expr(valid_hpb == hpb):
                            a_val = Float32(q_token[gh, d - Int32(1)])
                        elif h < valid_hpb:
                            a_val = Float32(q_token[gh, d - Int32(1)])
                        val = a_val * s_val + val * c_val
            st_shared_bf16_from_f32(
                dst + (h * Int32(q_nope_bf16_stride) + d) * Int32(2), val
            )
            i += Int32(num_threads)

        # Q-rope -> bf16 smem scratch (all groups), with a bank-layout row pad.
        if cutlass.const_expr(d_rope > 0):
            i = tid
            while i < Int32(n_hg * hpb * d_rope):
                g = i // Int32(hpb * d_rope)
                rem = i - g * Int32(hpb * d_rope)
                h = rem // Int32(d_rope)
                d = rem - h * Int32(d_rope)
                dst = q_rope_g0_addr
                if cutlass.const_expr(n_hg == 2):
                    if g != Int32(0):
                        dst = q_rope_g1_addr
                gh = head_base + g * Int32(hpb) + h
                if cutlass.const_expr(valid_hpb == hpb):
                    val = Float32(q_token[gh, Int32(d_nope) + d])
                else:
                    val = Float32(0.0)
                    if h < valid_hpb:
                        val = Float32(q_token[gh, Int32(d_nope) + d])
                if cutlass.const_expr(fuse_split_rope):
                    pair = d >> Int32(1)
                    c_val = Float32(q_angles_row[pair])
                    s_val = Float32(q_angles_row[pair + Int32(32)])
                    if (d & Int32(1)) == Int32(0):
                        b_val = Float32(0.0)
                        if cutlass.const_expr(valid_hpb == hpb):
                            b_val = Float32(q_token[gh, Int32(d_nope) + d + Int32(1)])
                        elif h < valid_hpb:
                            b_val = Float32(q_token[gh, Int32(d_nope) + d + Int32(1)])
                        val = val * c_val - b_val * s_val
                    else:
                        a_val = Float32(0.0)
                        if cutlass.const_expr(valid_hpb == hpb):
                            a_val = Float32(q_token[gh, Int32(d_nope) + d - Int32(1)])
                        elif h < valid_hpb:
                            a_val = Float32(q_token[gh, Int32(d_nope) + d - Int32(1)])
                        val = a_val * s_val + val * c_val
                st_shared_bf16_from_f32(
                    dst + (h * Int32(q_rope_stride) + d) * Int32(2), val
                )
                i += Int32(num_threads)
    cute.arch.barrier(**bar_kw)


@cute.jit
def reload_q_rope_bf16_to_smem_mg(
    q_token: cute.Tensor,
    q_rope_g0_addr: Int32,
    q_rope_g1_addr: Int32,
    head_base: Int32,
    tid: Int32,
    *,
    d_nope: cutlass.Constexpr,
    d_rope: cutlass.Constexpr,
    q_rope_stride: cutlass.Constexpr,
    hpb: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
):
    """Restore BF16 Q-RoPE into its W_FP8-aliased scratch between tiles."""
    i = tid
    while i < Int32(n_hg * hpb * d_rope):
        g = i // Int32(hpb * d_rope)
        rem = i - g * Int32(hpb * d_rope)
        h = rem // Int32(d_rope)
        d = rem - h * Int32(d_rope)
        dst = q_rope_g0_addr
        if cutlass.const_expr(n_hg == 2):
            if g != Int32(0):
                dst = q_rope_g1_addr
        if cutlass.const_expr(valid_hpb == hpb):
            val = Float32(q_token[head_base + g * Int32(hpb) + h, Int32(d_nope) + d])
        else:
            val = Float32(0.0)
            if h < valid_hpb:
                val = Float32(
                    q_token[head_base + g * Int32(hpb) + h, Int32(d_nope) + d]
                )
        st_shared_bf16_from_f32(dst + (h * Int32(q_rope_stride) + d) * Int32(2), val)
        i += Int32(num_threads)
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=num_threads)


@cute.jit
def preload_q_rope_regs_mg(
    q_rope_base_addr: Int32,
    lane: Int32,
    *,
    d_rope: cutlass.Constexpr,  # 64
    q_rope_stride: cutlass.Constexpr,
):
    """Preload one head group's Q-rope (bf16) A operands into registers, ONCE
    before the main loop (FlashInfer ``preload_q_rope_regs``).

    Keep these as sixteen independent SSA values.  Both a Python list and a
    CuTe register tensor that cross the dynamic tile loop become addressable
    local arrays in the current DSL lowering, producing sixteen STL.64 stores
    in the prologue and sixteen LDL.64 reloads per tile.  DSV4/GLM both have a
    fixed 64-d RoPE, so spelling out the four ldmatrix operations is exact and
    lets ptxas allocate the fragments as ordinary registers.
    """
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)
    a_byte = a_row * Int32(q_rope_stride * 2) + a_col * Int32(2)
    a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(_smem_byte(q_rope_base_addr, a_byte))
    a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(
        _smem_byte(q_rope_base_addr, a_byte + Int32(32))
    )
    a20, a21, a22, a23 = ldmatrix_m8n8x4_b16(
        _smem_byte(q_rope_base_addr, a_byte + Int32(64))
    )
    a30, a31, a32, a33 = ldmatrix_m8n8x4_b16(
        _smem_byte(q_rope_base_addr, a_byte + Int32(96))
    )
    return (
        a00,
        a01,
        a02,
        a03,
        a10,
        a11,
        a12,
        a13,
        a20,
        a21,
        a22,
        a23,
        a30,
        a31,
        a32,
        a33,
    )


@cute.jit
def s1_qk_nope_bf16_mg2(
    qk0,
    qk1,
    q_nope_bf16_g0_addr: Int32,
    q_nope_bf16_g1_addr: Int32,
    kv_fp8_base_addr: Int32,
    kv_sc_base_addr: Int32,
    warp_first_cand: Int32,
    lane: Int32,
    *,
    num_scales: cutlass.Constexpr,  # 7
    quant_tile: cutlass.Constexpr,  # 64
    q_nope_bf16_stride: cutlass.Constexpr,  # D_NOPE + 8
    kv_smem_stride: cutlass.Constexpr,  # 448 (BF16 layout)
    scale_bytes_per_token: cutlass.Constexpr,  # 8
    n_hg: cutlass.Constexpr = 2,
):
    """S1 (BF16): fused QK-NoPE bf16 m16n8k16 MMA with per-thread inline
    FP8->BF16 K dequant.

    Byte-for-byte mirror of FlashInfer prefill_kernel.cuh:883-932. The K B
    operand (b0/b1) and the per-(token,blk) UE8M0 scale depend only on the
    candidate token, NOT on the head group, so the dequant runs ONCE per K-step
    and feeds both groups' bf16 MMAs. NUM_SCALES blk x QUANT_TILE/16 ks = 7*4=28
    bf16 m16n8k16 MMAs per group. NO block-scaled FP8 MMA. When ``n_hg==1`` the
    group-1 ldmatrix+MMA const_expr-elides (single-group MG, heads==16).
    """
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    # ldmatrix A (Q bf16 16x16): row/col -- ldmatrix_load_A_bf16.
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)
    # The K row this lane group reads for the dequant B operand.
    kv_gid_row = warp_first_cand + gid
    kv_lane_base = (
        kv_fp8_base_addr + kv_gid_row * Int32(kv_smem_stride) + tid * Int32(2)
    )
    kv_sc_row_base = kv_sc_base_addr + kv_gid_row * Int32(scale_bytes_per_token)

    for blk in cutlass.range_constexpr(num_scales):
        # DSV4 UE8M0_BYTE: per-(token,blk) fp32 scale from the K footer scale buf.
        scale_f = _ue8m0_zext_byte_to_fp32(ld_shared_u8_offset(kv_sc_row_base, blk))
        for ks in cutlass.range_constexpr(quant_tile // 16):
            ko = Int32(blk) * Int32(quant_tile) + Int32(ks) * Int32(16)
            # K dequant B operand: two e4m3 byte-pairs (u16) -> bf16x2 b0/b1.
            # _ld_u16_zext handles the 2-byte (non-4-aligned) offsets safely.
            p0 = ld_shared_u16_offset(kv_lane_base, blk * quant_tile + ks * 16)
            p1 = ld_shared_u16_offset(kv_lane_base, blk * quant_tile + ks * 16 + 8)
            b0, b1 = dequant_kv_e4m3_pair_to_bf16x2(p0, p1, scale_f)
            # Group 0 A operand + MMA.
            a_byte = a_row * Int32(q_nope_bf16_stride * 2) + (ko + a_col) * Int32(2)
            a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(
                _smem_byte(q_nope_bf16_g0_addr, a_byte)
            )
            qk0[0], qk0[1], qk0[2], qk0[3] = mma_m16n8k16_f32_bf16(
                qk0[0], qk0[1], qk0[2], qk0[3], a00, a01, a02, a03, b0, b1
            )
            # Group 1 A operand + MMA (same b0/b1). Elided when n_hg==1.
            if cutlass.const_expr(n_hg == 2):
                a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(
                    _smem_byte(q_nope_bf16_g1_addr, a_byte)
                )
                qk1[0], qk1[1], qk1[2], qk1[3] = mma_m16n8k16_f32_bf16(
                    qk1[0], qk1[1], qk1[2], qk1[3], a10, a11, a12, a13, b0, b1
                )
    return qk0, qk1


@cute.jit
def _nvfp4_pair_bfloat2_mg(
    kv_fp4_base_addr: Int32,
    entry: Int32,
    dim_even: Int32,
    latent_scale: Float32,
    *,
    kv_smem_stride: cutlass.Constexpr,
    latent_scale_per_token: cutlass.Constexpr = False,
    kv_sc_base_addr: Int32 = Int32(0),
) -> Uint32:
    """Dequant E2M1 * inline E4M3 * outer scale to bf16x2.

    The outer scale is the per-layer launch scalar, or --
    ``latent_scale_per_token`` -- the record's own fp32 second-level scale
    ([292, 296)), staged per candidate into kv_sc by the MG IO gather.
    """
    if cutlass.const_expr(kv_smem_stride == 544):
        return _nvfp4_pair_bfloat2(
            kv_fp4_base_addr,
            entry,
            dim_even,
            Float32(1.0),
            kv_smem_stride=kv_smem_stride,
        )
    data_byte = _ld_u8_zext(
        kv_fp4_base_addr,
        entry * Int32(kv_smem_stride) + (dim_even // Int32(2)),
    )
    vals_h2 = fp4_decode_2(data_byte)
    v0, v1 = f16x2_to_f32x2(vals_h2)
    scale_group = dim_even // Int32(_NVFP4_SCALE_GROUP)
    scale_byte = _ld_u8_zext(
        kv_fp4_base_addr,
        entry * Int32(kv_smem_stride) + Int32(_NVFP4_SCALE_OFFSET) + scale_group,
    )
    scale_f = cvt_e4m3_to_f32_via_f16(scale_byte)
    outer = latent_scale
    if cutlass.const_expr(latent_scale_per_token):
        outer = ld_shared_f32(kv_sc_base_addr + entry * Int32(4))
    return pack_f32x2_to_bfloat2(
        (v0 * scale_f) * outer,
        (v1 * scale_f) * outer,
    )


@cute.jit
def s1_qk_nope_nvfp4_bf16_mg2(
    qk0,
    qk1,
    q_nope_bf16_g0_addr: Int32,
    q_nope_bf16_g1_addr: Int32,
    kv_fp4_base_addr: Int32,
    warp_first_cand: Int32,
    lane: Int32,
    latent_scale: Float32,
    *,
    num_scales: cutlass.Constexpr,
    quant_tile: cutlass.Constexpr,
    q_nope_bf16_stride: cutlass.Constexpr,
    kv_smem_stride: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    latent_scale_per_token: cutlass.Constexpr = False,
    kv_sc_base_addr: Int32 = Int32(0),
):
    """S1 (NVFP4): MG BF16 QK-NoPE with native E2M1/E4M3 in-register dequant.

    Same MMA packing as ``s1_qk_nope_bf16_mg2`` but the K/B operand comes from
    the packed 288-byte NVFP4 row (256B E2M1 + 32B E4M3 group-16 scales); the
    same math path as the validated NVFP4 decode ``s1_qk_nope_nvfp4_bf16``.

    ``latent_scale_per_token``: this lane's candidate row is fixed, so its
    record scale is hoisted once from kv_sc."""
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)
    kv_gid_row = warp_first_cand + gid
    if cutlass.const_expr(latent_scale_per_token):
        latent_scale = ld_shared_f32(kv_sc_base_addr + kv_gid_row * Int32(4))

    for blk in cutlass.range_constexpr(num_scales):
        for ks in cutlass.range_constexpr(quant_tile // 16):
            ko = Int32(blk) * Int32(quant_tile) + Int32(ks) * Int32(16)
            b0 = _nvfp4_pair_bfloat2_mg(
                kv_fp4_base_addr,
                kv_gid_row,
                ko + tid * Int32(2),
                latent_scale,
                kv_smem_stride=kv_smem_stride,
            )
            b1 = _nvfp4_pair_bfloat2_mg(
                kv_fp4_base_addr,
                kv_gid_row,
                ko + tid * Int32(2) + Int32(8),
                latent_scale,
                kv_smem_stride=kv_smem_stride,
            )
            a_byte = a_row * Int32(q_nope_bf16_stride * 2) + (ko + a_col) * Int32(2)
            a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(
                _smem_byte(q_nope_bf16_g0_addr, a_byte)
            )
            qk0[0], qk0[1], qk0[2], qk0[3] = mma_m16n8k16_f32_bf16(
                qk0[0], qk0[1], qk0[2], qk0[3], a00, a01, a02, a03, b0, b1
            )
            if cutlass.const_expr(n_hg == 2):
                a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(
                    _smem_byte(q_nope_bf16_g1_addr, a_byte)
                )
                qk1[0], qk1[1], qk1[2], qk1[3] = mma_m16n8k16_f32_bf16(
                    qk1[0], qk1[1], qk1[2], qk1[3], a10, a11, a12, a13, b0, b1
                )
    return qk0, qk1


@cute.jit
def s5_fill_sm_p_full_mg2_nvfp4(
    w_pre0,
    w_pre1,
    weight_smem_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    bi: cutlass.Constexpr,
    hpb: cutlass.Constexpr,
    sm_p_stride: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
):
    """Stage MG per-warp BF16 probabilities for the NVFP4 BF16 P.V.

    Reuses the dead W_FP8 region. The preceding S4 math barrier (and the
    previous tile's end-of-tile barrier / S0 prologue barrier) already order
    all prior readers of ``weight_smem_addr`` before these stores, so no
    leading barrier is needed. Packs each contiguous (c0, c1) pair into one
    32-bit BF16x2 shared store, followed by one barrier before S6 ldmatrix."""
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    warp_first_cand = warp_id * Int32(8)
    c0 = warp_first_cand + tid * Int32(2)
    group_stride = Int32(sm_p_stride * hpb * 2)
    sm_p_g0_addr = weight_smem_addr
    sm_p_g1_addr = weight_smem_addr + group_stride

    st_shared_bf16x2_from_f32(
        sm_p_g0_addr + (gid * Int32(sm_p_stride) + c0) * Int32(2),
        w_pre0[0],
        w_pre0[1],
    )
    st_shared_bf16x2_from_f32(
        sm_p_g0_addr + ((gid + Int32(8)) * Int32(sm_p_stride) + c0) * Int32(2),
        w_pre0[2],
        w_pre0[3],
    )
    if cutlass.const_expr(n_hg == 2):
        st_shared_bf16x2_from_f32(
            sm_p_g1_addr + (gid * Int32(sm_p_stride) + c0) * Int32(2),
            w_pre1[0],
            w_pre1[1],
        )
        st_shared_bf16x2_from_f32(
            sm_p_g1_addr + ((gid + Int32(8)) * Int32(sm_p_stride) + c0) * Int32(2),
            w_pre1[2],
            w_pre1[3],
        )
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=num_threads)


@dsl_user_op
def _unpack_dsv41_scales_4x_sm120(
    sc_word: Uint32, *, swa: bool, loc=None, ip=None
):
    """Unpack 4 packed DSV4.1 scale bytes into 4 broadcast bf16x2 factors on SM120a."""
    scale_type = "ue8m0x2" if swa else "e4m3x2"
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>"),
        [Uint32(sc_word).ir_value(loc=loc, ip=ip)],
        f"""
        {{
            .reg .b16 sf_lo, sf_hi, h0, h1, h2, h3;
            .reg .b32 p01, p23;
            mov.b32 {{sf_lo, sf_hi}}, $4;
            cvt.rn.bf16x2.{scale_type} p01, sf_lo;
            cvt.rn.bf16x2.{scale_type} p23, sf_hi;
            mov.b32 {{h0, h1}}, p01;
            mov.b32 {{h2, h3}}, p23;
            mov.b32 $0, {{h0, h0}};
            mov.b32 $1, {{h1, h1}};
            mov.b32 $2, {{h2, h2}};
            mov.b32 $3, {{h3, h3}};
        }}
        """,
        "=r,=r,=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _qk_nvfp4_prmt_prescaled_sm120(
    w0: Uint32,
    w1: Uint32,
    nv_qk_sel: Int32,
    factors: Uint32,
    *,
    loc=None,
    ip=None,
):
    """Extract lane's byte from w0 and w1 via 1 PRMT, then decode both via .B0/.B2 F2FP."""
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [
            Uint32(w0).ir_value(loc=loc, ip=ip),
            Uint32(w1).ir_value(loc=loc, ip=ip),
            Int32(nv_qk_sel).ir_value(loc=loc, ip=ip),
            Uint32(factors).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 pk, v0, v1;
            .reg .b16 h0, h1;
            .reg .b8 q0, q1;
            prmt.b32 pk, $2, $3, $4;
            mov.b32 {h0, h1}, pk;
            cvt.u8.u16 q0, h0;
            cvt.u8.u16 q1, h1;
            cvt.rn.bf16x2.e2m1x2 v0, q0;
            cvt.rn.bf16x2.e2m1x2 v1, q1;
            mul.bf16x2 $0, v0, $5;
            mul.bf16x2 $1, v1, $5;
        }
        """,
        "=r,=r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _mixed_pairs_to_bf16x2_prescaled_sm120(
    packed0: Uint32,
    packed1: Uint32,
    factors: Uint32,
    *,
    swa: bool,
    loc=None,
    ip=None,
):
    """Decode two packed DSV4.1 pairs and scale by a pre-unpacked bf16x2 factor."""
    value_type = "e4m3x2" if swa else "e2m1x2"
    source_bits = 16 if swa else 8
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [
            Uint32(packed0).ir_value(loc=loc, ip=ip),
            Uint32(packed1).ir_value(loc=loc, ip=ip),
            Uint32(factors).ir_value(loc=loc, ip=ip),
        ],
        f"""
        {{
            .reg .b{source_bits} q0, q1;
            .reg .b32 v0, v1;
            cvt.u{source_bits}.u32 q0, $2;
            cvt.u{source_bits}.u32 q1, $3;
            cvt.rn.bf16x2.{value_type} v0, q0;
            cvt.rn.bf16x2.{value_type} v1, q1;
            mul.bf16x2 $0, v0, $4;
            mul.bf16x2 $1, v1, $4;
        }}
        """,
        "=r,=r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _pv_pair08_to_bf16x2_sm120(
    p0: Uint32,
    sc0_word: Uint32,
    p8: Uint32,
    sc8_word: Uint32,
    sc_prmt_sel: Int32,
    *,
    swa: bool,
    loc=None,
    ip=None,
):
    """Decode row-0 and row-8 DSV4.1 V pairs using one fused pair scale conversion.

    ``sc_prmt_sel`` selects the warp's scale byte from hoisted ``LDS.128`` scale
    words ``sc0_word`` and ``sc8_word`` directly into the ``cvt.rn.bf16x2`` pair.
    """
    value_type = "e4m3x2" if swa else "e2m1x2"
    source_bits = 16 if swa else 8
    scale_type = "ue8m0x2" if swa else "e4m3x2"
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [
            Uint32(p0).ir_value(loc=loc, ip=ip),
            Uint32(sc0_word).ir_value(loc=loc, ip=ip),
            Uint32(p8).ir_value(loc=loc, ip=ip),
            Uint32(sc8_word).ir_value(loc=loc, ip=ip),
            Int32(sc_prmt_sel).ir_value(loc=loc, ip=ip),
        ],
        f"""
        {{
            .reg .b{source_bits} q0, q8;
            .reg .b16 sf, s0, s8;
            .reg .b32 v0, v8, sf_pair, f08, f0, f8;
            cvt.u{source_bits}.u32 q0, $2;
            cvt.u{source_bits}.u32 q8, $4;
            cvt.rn.bf16x2.{value_type} v0, q0;
            cvt.rn.bf16x2.{value_type} v8, q8;
            prmt.b32 sf_pair, $3, $5, $6;
            cvt.u16.u32 sf, sf_pair;
            cvt.rn.bf16x2.{scale_type} f08, sf;
            mov.b32 {{s0, s8}}, f08;
            mov.b32 f0, {{s0, s0}};
            mov.b32 f8, {{s8, s8}};
            mul.bf16x2 $0, v0, f0;
            mul.bf16x2 $1, v8, f8;
        }}
        """,
        "=r,=r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _unpack_pv_scale08_sm120(
    sc0_word: Uint32,
    sc8_word: Uint32,
    sc_prmt_sel: Int32,
    *,
    swa: bool,
    loc=None,
    ip=None,
):
    """Unpack row-0 and row-8 DSV4.1 PV scale bytes into broadcast bf16x2 factors once per ks."""
    scale_type = "ue8m0x2" if swa else "e4m3x2"
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [
            Uint32(sc0_word).ir_value(loc=loc, ip=ip),
            Uint32(sc8_word).ir_value(loc=loc, ip=ip),
            Int32(sc_prmt_sel).ir_value(loc=loc, ip=ip),
        ],
        f"""
        {{
            .reg .b16 sf, s0, s8;
            .reg .b32 sf_pair, f08;
            prmt.b32 sf_pair, $2, $3, $4;
            cvt.u16.u32 sf, sf_pair;
            cvt.rn.bf16x2.{scale_type} f08, sf;
            mov.b32 {{s0, s8}}, f08;
            mov.b32 $0, {{s0, s0}};
            mov.b32 $1, {{s8, s8}};
        }}
        """,
        "=r,=r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _unpack_pv_scale08_predeq_sm120(
    sc08_mine: Uint32,
    sc08_peer: Uint32,
    sc_merge_sel: Int32,
    *,
    swa: bool,
    loc=None,
    ip=None,
):
    """Unpack even/odd row scale pairs (f0, f8) after 1x offset=4 scale-word exchange."""
    scale_type = "ue8m0x2" if swa else "e4m3x2"
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [
            Uint32(sc08_mine).ir_value(loc=loc, ip=ip),
            Uint32(sc08_peer).ir_value(loc=loc, ip=ip),
            Int32(sc_merge_sel).ir_value(loc=loc, ip=ip),
        ],
        f"""
        {{
            .reg .b16 sf0, sf8;
            .reg .b32 merged;
            prmt.b32 merged, $2, $3, $4;
            mov.b32 {{sf0, sf8}}, merged;
            cvt.rn.bf16x2.{scale_type} $0, sf0;
            cvt.rn.bf16x2.{scale_type} $1, sf8;
        }}
        """,
        "=r,=r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _interleave_nvfp4_predeq_lop3_sm120(
    mine: Uint32,
    peer: Uint32,
    nv_mask: Uint32,
    nv_rot: Uint32,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """Interleave raw E2M1 nibbles in 2 PTX ops (shf.r.wrap + lop3 0xE4)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(mine).ir_value(loc=loc, ip=ip),
                Uint32(peer).ir_value(loc=loc, ip=ip),
                Uint32(nv_mask).ir_value(loc=loc, ip=ip),
                Uint32(nv_rot).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .b32 sh;
                shf.r.wrap.b32 sh, $2, $2, $4;
                lop3.b32 $0, $1, sh, $3, 0xE4;
            }""",
            "=r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _interleave_nvfp4_predeq_sm120(
    mine: Uint32,
    peer: Uint32,
    is_odd_i32: Int32,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """Interleave raw E2M1 nibbles of mine and offset=4 peer across all 4 bytes at once."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(mine).ir_value(loc=loc, ip=ip),
                Uint32(peer).ir_value(loc=loc, ip=ip),
                Int32(is_odd_i32).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .pred podd;
                .reg .b32 sh_l, sh_r, lo_s, hi_s, a, b;
                setp.ne.s32 podd, $3, 0;
                shl.b32 sh_l, $2, 4;
                shr.u32 sh_r, $2, 4;
                selp.b32 lo_s, sh_r, $1, podd;
                selp.b32 hi_s, $1, sh_l, podd;
                and.b32 a, lo_s, 0x0f0f0f0f;
                and.b32 b, hi_s, 0xf0f0f0f0;
                or.b32 $0, a, b;
            }""",
            "=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pv_pair08_prescaled_nvfp4_b_sm120(
    w0: Uint32,
    w8: Uint32,
    f0: Uint32,
    f8: Uint32,
    *,
    b2: bool,
    loc=None,
    ip=None,
):
    """Decode byte 0 (b2=False) or byte 2 (b2=True) E2M1x2 directly via SM120 .B0/.B2 (0 SHF)."""
    pick0 = "h0_hi" if b2 else "h0_lo"
    pick8 = "h8_hi" if b2 else "h8_lo"
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [
            Uint32(w0).ir_value(loc=loc, ip=ip),
            Uint32(w8).ir_value(loc=loc, ip=ip),
            Uint32(f0).ir_value(loc=loc, ip=ip),
            Uint32(f8).ir_value(loc=loc, ip=ip),
        ],
        f"""
        {{
            .reg .b16 h0_lo, h0_hi, h8_lo, h8_hi;
            .reg .b8 q0, q8;
            .reg .b32 v0, v8;
            mov.b32 {{h0_lo, h0_hi}}, $2;
            mov.b32 {{h8_lo, h8_hi}}, $3;
            cvt.u8.u16 q0, {pick0};
            cvt.u8.u16 q8, {pick8};
            cvt.rn.bf16x2.e2m1x2 v0, q0;
            cvt.rn.bf16x2.e2m1x2 v8, q8;
            mul.bf16x2 $0, v0, $4;
            mul.bf16x2 $1, v8, $5;
        }}
        """,
        "=r,=r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _pv_pair08_prescaled_swa_half_sm120(
    w0: Uint32,
    w8: Uint32,
    f0: Uint32,
    f8: Uint32,
    *,
    hi: bool,
    loc=None,
    ip=None,
):
    """Decode low or high E4M3x2 halfword directly into scaled BF16x2 (F2FP.E4M3.UNPACK_B .H1, 0 SHF)."""
    pick = "q0_hi" if hi else "q0_lo"
    pick8 = "q8_hi" if hi else "q8_lo"
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [
            Uint32(w0).ir_value(loc=loc, ip=ip),
            Uint32(w8).ir_value(loc=loc, ip=ip),
            Uint32(f0).ir_value(loc=loc, ip=ip),
            Uint32(f8).ir_value(loc=loc, ip=ip),
        ],
        f"""
        {{
            .reg .b16 q0_lo, q0_hi, q8_lo, q8_hi;
            .reg .b32 v0, v8;
            mov.b32 {{q0_lo, q0_hi}}, $2;
            mov.b32 {{q8_lo, q8_hi}}, $3;
            cvt.rn.bf16x2.e4m3x2 v0, {pick};
            cvt.rn.bf16x2.e4m3x2 v8, {pick8};
            mul.bf16x2 $0, v0, $4;
            mul.bf16x2 $1, v8, $5;
        }}
        """,
        "=r,=r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@cute.jit
def _predeq_swap_scales08_sm120(
    sc0_w: Uint32,
    sc8_w: Uint32,
    sc_sel: Int32,
    sc_merge_sel: Int32,
    *,
    swa: cutlass.Constexpr,
):
    sc08_mine = byte_perm(sc0_w, sc8_w, sc_sel)
    sc08_peer = cute.arch.shuffle_sync_bfly(sc08_mine, offset=4)
    return _unpack_pv_scale08_predeq_sm120(sc08_mine, sc08_peer, sc_merge_sel, swa=swa)


@cute.jit
def _predeq_swap_nvfp4_words_sm120(
    v0_lo: Uint32,
    v0_hi: Uint32,
    v8_lo: Uint32,
    v8_hi: Uint32,
    entry_parity: Int32,
    *,
    predeq_lop3: cutlass.Constexpr = False,
):
    p0_lo = cute.arch.shuffle_sync_bfly(v0_lo, offset=4)
    p0_hi = cute.arch.shuffle_sync_bfly(v0_hi, offset=4)
    p8_lo = cute.arch.shuffle_sync_bfly(v8_lo, offset=4)
    p8_hi = cute.arch.shuffle_sync_bfly(v8_hi, offset=4)
    if cutlass.const_expr(predeq_lop3):
        nv_mask = Uint32(0x0F0F0F0F)
        nv_rot = Uint32(28)
        if entry_parity != Int32(0):
            nv_mask = Uint32(0xF0F0F0F0)
            nv_rot = Uint32(4)
        return (
            _interleave_nvfp4_predeq_lop3_sm120(v0_lo, p0_lo, nv_mask, nv_rot),
            _interleave_nvfp4_predeq_lop3_sm120(v0_hi, p0_hi, nv_mask, nv_rot),
            _interleave_nvfp4_predeq_lop3_sm120(v8_lo, p8_lo, nv_mask, nv_rot),
            _interleave_nvfp4_predeq_lop3_sm120(v8_hi, p8_hi, nv_mask, nv_rot),
        )
    return (
        _interleave_nvfp4_predeq_sm120(v0_lo, p0_lo, entry_parity),
        _interleave_nvfp4_predeq_sm120(v0_hi, p0_hi, entry_parity),
        _interleave_nvfp4_predeq_sm120(v8_lo, p8_lo, entry_parity),
        _interleave_nvfp4_predeq_sm120(v8_hi, p8_hi, entry_parity),
    )


@cute.jit
def _predeq_swap_swa_words_sm120(
    v0_0: Uint32,
    v0_1: Uint32,
    v0_2: Uint32,
    v0_3: Uint32,
    v8_0: Uint32,
    v8_1: Uint32,
    v8_2: Uint32,
    v8_3: Uint32,
    swa_perm_sel: Int32,
):
    p0_0 = cute.arch.shuffle_sync_bfly(v0_0, offset=4)
    p0_1 = cute.arch.shuffle_sync_bfly(v0_1, offset=4)
    p0_2 = cute.arch.shuffle_sync_bfly(v0_2, offset=4)
    p0_3 = cute.arch.shuffle_sync_bfly(v0_3, offset=4)
    p8_0 = cute.arch.shuffle_sync_bfly(v8_0, offset=4)
    p8_1 = cute.arch.shuffle_sync_bfly(v8_1, offset=4)
    p8_2 = cute.arch.shuffle_sync_bfly(v8_2, offset=4)
    p8_3 = cute.arch.shuffle_sync_bfly(v8_3, offset=4)
    return (
        byte_perm(v0_0, p0_0, swa_perm_sel),
        byte_perm(v0_1, p0_1, swa_perm_sel),
        byte_perm(v0_2, p0_2, swa_perm_sel),
        byte_perm(v0_3, p0_3, swa_perm_sel),
        byte_perm(v8_0, p8_0, swa_perm_sel),
        byte_perm(v8_1, p8_1, swa_perm_sel),
        byte_perm(v8_2, p8_2, swa_perm_sel),
        byte_perm(v8_3, p8_3, swa_perm_sel),
    )


@dsl_user_op
def _pv_pair08_prescaled_sm120(
    p0: Uint32,
    p8: Uint32,
    f0: Uint32,
    f8: Uint32,
    *,
    swa: bool,
    loc=None,
    ip=None,
):
    """Decode row-0 and row-8 DSV4.1 V pairs using pre-unpacked bf16x2 factors f0, f8."""
    value_type = "e4m3x2" if swa else "e2m1x2"
    source_bits = 16 if swa else 8
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [
            Uint32(p0).ir_value(loc=loc, ip=ip),
            Uint32(p8).ir_value(loc=loc, ip=ip),
            Uint32(f0).ir_value(loc=loc, ip=ip),
            Uint32(f8).ir_value(loc=loc, ip=ip),
        ],
        f"""
        {{
            .reg .b{source_bits} q0, q8;
            .reg .b32 v0, v8;
            cvt.u{source_bits}.u32 q0, $2;
            cvt.u{source_bits}.u32 q8, $3;
            cvt.rn.bf16x2.{value_type} v0, q0;
            cvt.rn.bf16x2.{value_type} v8, q8;
            mul.bf16x2 $0, v0, $4;
            mul.bf16x2 $1, v8, $5;
        }}
        """,
        "=r,=r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@cute.jit
def s1_qk_dsv41_source_mg2(
    qk0,
    qk1,
    q_nope_bf16_g0_addr: Int32,
    q_nope_bf16_g1_addr: Int32,
    kv_base_addr: Int32,
    warp_first_cand: Int32,
    lane: Int32,
    *,
    num_scales: cutlass.Constexpr,
    quant_tile: cutlass.Constexpr,
    q_nope_bf16_stride: cutlass.Constexpr,
    swa: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    qk_prmt: cutlass.Constexpr = False,
    use_idx_u64_mask: cutlass.Constexpr = False,
    idx_mask_addr: Int32 = Int32(0),
):
    """Compile-time source-specialized BF16 QK-NoPE for DSV4.1.

    Uses batch 4-scale SM120 conversions, 1-step SMEM K-load prefetching, and a
    single warp ballot that downstream register-only S3 masking consumes without
    re-reading global indices.
    """
    kv_row_stride = cutlass.const_expr(544 if swa else 304)
    tag_off = cutlass.const_expr(528 if swa else 288)
    expected_tag = Uint32(1 if swa else 0)

    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)
    kv_gid_row = warp_first_cand + gid
    row_addr = kv_base_addr + kv_gid_row * Int32(kv_row_stride)

    if cutlass.const_expr(use_idx_u64_mask and not swa):
        mask_word = ld_shared_u32(
            idx_mask_addr + ((warp_first_cand >> Int32(5)) * Int32(4))
        )
        warp_mask8 = (
            mask_word >> (warp_first_cand & Int32(31)).to(Uint32)
        ) & Uint32(0xFF)
        all_valid = warp_mask8 == Uint32(0xFF)
        none_valid = warp_mask8 == Uint32(0)
        valid = ((warp_mask8 >> gid.to(Uint32)) & Uint32(1)) != Uint32(0)
        valid_ballot = Int32(0)
        if all_valid:
            valid_ballot = Int32(-1)
        elif none_valid:
            valid_ballot = Int32(0)
        else:
            valid_ballot = cute.arch.vote_ballot_sync(Boolean(valid))
    else:
        valid = ld_shared_u32(row_addr + Int32(tag_off)) == expected_tag
        valid_ballot = cute.arch.vote_ballot_sync(Boolean(valid))
        all_valid = valid_ballot == Uint32(0xFFFFFFFF)
        none_valid = valid_ballot == Uint32(0)

    q00, q01, q02, q03 = qk0[0], qk0[1], qk0[2], qk0[3]
    q10, q11, q12, q13 = qk1[0], qk1[1], qk1[2], qk1[3]

    if all_valid:
        if cutlass.const_expr(swa):
            sw0, sw1, sw2, sw3 = ld_shared_v4_u32(row_addr + Int32(512))
            sc_words = (sw0, sw1, sw2, sw3)
            tid_pair = (tid & Int32(2)) != Int32(0)
            tid_hi_shift = ((tid & Int32(1)) * Int32(16)).to(Uint32)
            w0, w1, w2, w3 = ld_shared_v4_u32(row_addr)
            for sw_idx in cutlass.range_constexpr(4):
                f0, f1, f2, f3 = _unpack_dsv41_scales_4x_sm120(
                    sc_words[sw_idx], swa=True
                )
                factors_list = (f0, f0, f1, f1, f2, f2, f3, f3)
                for step in cutlass.range_constexpr(8):
                    gstep = sw_idx * 8 + step
                    ko_imm = gstep * 16
                    if cutlass.const_expr(gstep + 1 < 32):
                        w0_n, w1_n, w2_n, w3_n = ld_shared_v4_u32(
                            row_addr + Int32((gstep + 1) * 16)
                        )
                    wp0 = w0
                    wp1 = w2
                    if tid_pair:
                        wp0 = w1
                        wp1 = w3
                    p0 = wp0 >> tid_hi_shift
                    p1 = wp1 >> tid_hi_shift
                    b0, b1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                        p0, p1, factors_list[step], swa=True
                    )
                    a_byte = a_row * Int32(q_nope_bf16_stride * 2) + (
                        Int32(ko_imm) + a_col
                    ) * Int32(2)
                    a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(
                        q_nope_bf16_g0_addr + a_byte
                    )
                    q00, q01, q02, q03 = mma_m16n8k16_f32_bf16(
                        q00, q01, q02, q03, a00, a01, a02, a03, b0, b1
                    )
                    if cutlass.const_expr(n_hg == 2):
                        a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(
                            q_nope_bf16_g1_addr + a_byte
                        )
                        q10, q11, q12, q13 = mma_m16n8k16_f32_bf16(
                            q10, q11, q12, q13, a10, a11, a12, a13, b0, b1
                        )
                    if cutlass.const_expr(gstep + 1 < 32):
                        w0, w1, w2, w3 = w0_n, w1_n, w2_n, w3_n
        else:
            sw0, sw1, sw2, sw3 = ld_shared_v4_u32(row_addr + Int32(256))
            sw4, sw5, sw6, sw7 = ld_shared_v4_u32(row_addr + Int32(272))
            sc_words = (sw0, sw1, sw2, sw3, sw4, sw5, sw6, sw7)
            tid_shift = (tid * Int32(8)).to(Uint32)
            nv_qk_sel = tid | ((tid + Int32(4)) << Int32(8))
            # Each bank-conflict-free LDS.128 loads 16 B (2 k-steps) broadcast
            # across the 4-lane quad, cutting QK NVFP4 LDS count 4x (64 -> 16).
            w0, w1, w2, w3 = ld_shared_v4_u32(row_addr)
            for blk in cutlass.range_constexpr(num_scales):
                f0, f1, f2, f3 = _unpack_dsv41_scales_4x_sm120(
                    sc_words[blk], swa=False
                )
                factors_pair = ((f0, f1), (f2, f3))
                for half in cutlass.range_constexpr(2):
                    h_idx = blk * 2 + half
                    if cutlass.const_expr(h_idx + 1 < 16):
                        w0_n, w1_n, w2_n, w3_n = ld_shared_v4_u32(
                            row_addr + Int32((h_idx + 1) * 16)
                        )
                    fe, fo = factors_pair[half]
                    ko0 = h_idx * 32
                    if cutlass.const_expr(qk_prmt):
                        b0, b1 = _qk_nvfp4_prmt_prescaled_sm120(
                            w0, w1, nv_qk_sel, fe
                        )
                    else:
                        b0, b1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                            w0 >> tid_shift, w1 >> tid_shift, fe, swa=False
                        )
                    a_byte0 = a_row * Int32(q_nope_bf16_stride * 2) + (
                        Int32(ko0) + a_col
                    ) * Int32(2)
                    a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(
                        q_nope_bf16_g0_addr + a_byte0
                    )
                    q00, q01, q02, q03 = mma_m16n8k16_f32_bf16(
                        q00, q01, q02, q03, a00, a01, a02, a03, b0, b1
                    )
                    if cutlass.const_expr(n_hg == 2):
                        a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(
                            q_nope_bf16_g1_addr + a_byte0
                        )
                        q10, q11, q12, q13 = mma_m16n8k16_f32_bf16(
                            q10, q11, q12, q13, a10, a11, a12, a13, b0, b1
                        )

                    ko1 = ko0 + 16
                    if cutlass.const_expr(qk_prmt):
                        b0, b1 = _qk_nvfp4_prmt_prescaled_sm120(
                            w2, w3, nv_qk_sel, fo
                        )
                    else:
                        b0, b1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                            w2 >> tid_shift, w3 >> tid_shift, fo, swa=False
                        )
                    a_byte1 = a_row * Int32(q_nope_bf16_stride * 2) + (
                        Int32(ko1) + a_col
                    ) * Int32(2)
                    a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(
                        q_nope_bf16_g0_addr + a_byte1
                    )
                    q00, q01, q02, q03 = mma_m16n8k16_f32_bf16(
                        q00, q01, q02, q03, a00, a01, a02, a03, b0, b1
                    )
                    if cutlass.const_expr(n_hg == 2):
                        a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(
                            q_nope_bf16_g1_addr + a_byte1
                        )
                        q10, q11, q12, q13 = mma_m16n8k16_f32_bf16(
                            q10, q11, q12, q13, a10, a11, a12, a13, b0, b1
                        )

                    if cutlass.const_expr(h_idx + 1 < 16):
                        w0, w1, w2, w3 = w0_n, w1_n, w2_n, w3_n
    elif not none_valid:
        if cutlass.const_expr(swa):
            sw0, sw1, sw2, sw3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            if valid:
                sw0, sw1, sw2, sw3 = ld_shared_v4_u32(row_addr + Int32(512))
            sc_words = (sw0, sw1, sw2, sw3)
            lane_data_base = row_addr + tid * Int32(2)
            for sw_idx in cutlass.range_constexpr(4):
                f0, f1, f2, f3 = _unpack_dsv41_scales_4x_sm120(
                    sc_words[sw_idx], swa=True
                )
                factors_list = (f0, f0, f1, f1, f2, f2, f3, f3)
                for step in cutlass.range_constexpr(8):
                    ko_imm = (sw_idx * 8 + step) * 16
                    b0, b1 = Uint32(0), Uint32(0)
                    if valid:
                        p0 = ld_shared_u16_offset(lane_data_base, ko_imm)
                        p1 = ld_shared_u16_offset(lane_data_base, ko_imm + 8)
                        b0, b1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                            p0, p1, factors_list[step], swa=True
                        )
                    a_byte = a_row * Int32(q_nope_bf16_stride * 2) + (
                        Int32(ko_imm) + a_col
                    ) * Int32(2)
                    a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(
                        q_nope_bf16_g0_addr + a_byte
                    )
                    q00, q01, q02, q03 = mma_m16n8k16_f32_bf16(
                        q00, q01, q02, q03, a00, a01, a02, a03, b0, b1
                    )
                    if cutlass.const_expr(n_hg == 2):
                        a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(
                            q_nope_bf16_g1_addr + a_byte
                        )
                        q10, q11, q12, q13 = mma_m16n8k16_f32_bf16(
                            q10, q11, q12, q13, a10, a11, a12, a13, b0, b1
                        )
        else:
            sw0, sw1, sw2, sw3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            sw4, sw5, sw6, sw7 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            if valid:
                sw0, sw1, sw2, sw3 = ld_shared_v4_u32(row_addr + Int32(256))
                sw4, sw5, sw6, sw7 = ld_shared_v4_u32(row_addr + Int32(272))
            sc_words = (sw0, sw1, sw2, sw3, sw4, sw5, sw6, sw7)
            lane_data_base = row_addr + tid
            for blk in cutlass.range_constexpr(num_scales):
                f0, f1, f2, f3 = _unpack_dsv41_scales_4x_sm120(
                    sc_words[blk], swa=False
                )
                factors_list = (f0, f1, f2, f3)
                for ks in cutlass.range_constexpr(quant_tile // 16):
                    ko_imm = blk * quant_tile + ks * 16
                    byte_imm = blk * 32 + ks * 8
                    b0, b1 = Uint32(0), Uint32(0)
                    if valid:
                        p0 = ld_shared_u8_offset(lane_data_base, byte_imm)
                        p1 = ld_shared_u8_offset(lane_data_base, byte_imm + 4)
                        b0, b1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                            p0, p1, factors_list[ks], swa=False
                        )
                    a_byte = a_row * Int32(q_nope_bf16_stride * 2) + (
                        Int32(ko_imm) + a_col
                    ) * Int32(2)
                    a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(
                        q_nope_bf16_g0_addr + a_byte
                    )
                    q00, q01, q02, q03 = mma_m16n8k16_f32_bf16(
                        q00, q01, q02, q03, a00, a01, a02, a03, b0, b1
                    )
                    if cutlass.const_expr(n_hg == 2):
                        a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(
                            q_nope_bf16_g1_addr + a_byte
                        )
                        q10, q11, q12, q13 = mma_m16n8k16_f32_bf16(
                            q10, q11, q12, q13, a10, a11, a12, a13, b0, b1
                        )

    qk0[0], qk0[1], qk0[2], qk0[3] = q00, q01, q02, q03
    qk1[0], qk1[1], qk1[2], qk1[3] = q10, q11, q12, q13
    return qk0, qk1, valid_ballot


@cute.jit
def s3_mask_and_scale_dsv41_mg2(
    qk0_frag: cute.Tensor,
    qk1_frag: cute.Tensor,
    valid_ballot: Uint32,
    sm_scale_log2: Float32,
    lane: Int32,
    *,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
):
    """Register-only DSV4.1 S3 masking and scaling from the QK validity ballot.

    ``valid_ballot`` carries each candidate's validity bit replicated across its
    4-lane quad (bit ``4 * k`` for warp-local candidate ``k`` in ``0..7``),
    matching the IO-written ``source_tag`` without issuing global index loads.
    """
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    q00 = qk0_frag[0]
    q01 = qk0_frag[1]
    q02 = qk0_frag[2]
    q03 = qk0_frag[3]
    q10 = qk1_frag[0]
    q11 = qk1_frag[1]
    q12 = qk1_frag[2]
    q13 = qk1_frag[3]

    if valid_ballot != Uint32(0xFFFFFFFF):
        tid = lane & Int32(3)
        c0_bit = (valid_ballot >> (tid * Int32(8)).to(Uint32)) & Uint32(1)
        c1_bit = (valid_ballot >> (tid * Int32(8) + Int32(4)).to(Uint32)) & Uint32(1)
        if c0_bit == Uint32(0):
            q00 = Float32(-1.0e30)
            if cutlass.const_expr(hi0):
                q02 = Float32(-1.0e30)
            if cutlass.const_expr(two):
                q10 = Float32(-1.0e30)
                q12 = Float32(-1.0e30)
        if c1_bit == Uint32(0):
            q01 = Float32(-1.0e30)
            if cutlass.const_expr(hi0):
                q03 = Float32(-1.0e30)
            if cutlass.const_expr(two):
                q11 = Float32(-1.0e30)
                q13 = Float32(-1.0e30)

    qk0_frag[0] = q00 * sm_scale_log2
    qk0_frag[1] = q01 * sm_scale_log2
    if cutlass.const_expr(hi0):
        qk0_frag[2] = q02 * sm_scale_log2
        qk0_frag[3] = q03 * sm_scale_log2
    else:
        qk0_frag[2] = q02
        qk0_frag[3] = q03
    if cutlass.const_expr(two):
        qk1_frag[0] = q10 * sm_scale_log2
        qk1_frag[1] = q11 * sm_scale_log2
        qk1_frag[2] = q12 * sm_scale_log2
        qk1_frag[3] = q13 * sm_scale_log2


@cute.jit
def s4_max_store_dsv41_mg2(
    qk0_frag: cute.Tensor,
    qk1_frag: cute.Tensor,
    reduce_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    hpb: cutlass.Constexpr,
    reduce_group_bytes: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
):
    """Per-warp score max reduction and SMEM publication for DSV4.1 BF16."""
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)

    lm00 = fmax_f32(qk0_frag[0], qk0_frag[1])
    if cutlass.const_expr(hi0):
        lm01 = fmax_f32(qk0_frag[2], qk0_frag[3])
    if cutlass.const_expr(two):
        lm10 = fmax_f32(qk1_frag[0], qk1_frag[1])
        lm11 = fmax_f32(qk1_frag[2], qk1_frag[3])
    lm00 = fmax_f32(lm00, cute.arch.shuffle_sync_bfly(lm00, offset=2))
    if cutlass.const_expr(hi0):
        lm01 = fmax_f32(lm01, cute.arch.shuffle_sync_bfly(lm01, offset=2))
    if cutlass.const_expr(two):
        lm10 = fmax_f32(lm10, cute.arch.shuffle_sync_bfly(lm10, offset=2))
        lm11 = fmax_f32(lm11, cute.arch.shuffle_sync_bfly(lm11, offset=2))
    lm00 = fmax_f32(lm00, cute.arch.shuffle_sync_bfly(lm00, offset=1))
    if cutlass.const_expr(hi0):
        lm01 = fmax_f32(lm01, cute.arch.shuffle_sync_bfly(lm01, offset=1))
    if cutlass.const_expr(two):
        lm10 = fmax_f32(lm10, cute.arch.shuffle_sync_bfly(lm10, offset=1))
        lm11 = fmax_f32(lm11, cute.arch.shuffle_sync_bfly(lm11, offset=1))

    reduce_warp_head_addr = reduce_addr + (warp_id * Int32(hpb) + gid) * Int32(4)
    if tid == Int32(0):
        st_shared_f32_offset(reduce_warp_head_addr, 0, lm00)
        if cutlass.const_expr(hi0):
            st_shared_f32_offset(reduce_warp_head_addr, 8 * 4, lm01)
        if cutlass.const_expr(two):
            st_shared_f32_offset(reduce_warp_head_addr, reduce_group_bytes, lm10)
            st_shared_f32_offset(
                reduce_warp_head_addr, reduce_group_bytes + 8 * 4, lm11
            )
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=num_threads)


@cute.jit
def s4_exp_rescale_pack_dsv41_mg2(
    qk0_frag: cute.Tensor,
    qk1_frag: cute.Tensor,
    acc0_frag: cute.Tensor,
    acc1_frag: cute.Tensor,
    gsum0_frag: cute.Tensor,
    gsum1_frag: cute.Tensor,
    gmax0_frag: cute.Tensor,
    gmax1_frag: cute.Tensor,
    reduce_addr: Int32,
    w_fp8_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    hpb: cutlass.Constexpr,
    n_acc_tiles: cutlass.Constexpr,
    sm_p_stride: cutlass.Constexpr,
    reduce_group_bytes: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
):
    """Fused DSV4.1 online softmax update, accumulator rescale, and BF16 P pack.

    Computes ``exp2(qk - ngm)`` before accumulator rescaling so SFU latency
    overlaps with FP32 FMA rescaling, defers the 4-lane quad row-sum reduction
    to ``s4_finalize_row_sum_mg2``, and retires ``qk0_frag``/``qk1_frag`` before
    the single barrier that publishes ``sm_p`` and frees ``reduce``.
    """
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)

    reduce_lane_head_addr = reduce_addr + gid * Int32(4)
    w_addr = reduce_lane_head_addr + tid * Int32(hpb * 4)
    bmax00 = fmax_f32(
        ld_shared_f32_offset(w_addr, 0),
        ld_shared_f32_offset(w_addr, 4 * hpb * 4),
    )
    if cutlass.const_expr(hi0):
        bmax01 = fmax_f32(
            ld_shared_f32_offset(w_addr, 8 * 4),
            ld_shared_f32_offset(w_addr, 4 * hpb * 4 + 8 * 4),
        )
    if cutlass.const_expr(two):
        bmax10 = fmax_f32(
            ld_shared_f32_offset(w_addr, reduce_group_bytes),
            ld_shared_f32_offset(w_addr, reduce_group_bytes + 4 * hpb * 4),
        )
        bmax11 = fmax_f32(
            ld_shared_f32_offset(w_addr, reduce_group_bytes + 8 * 4),
            ld_shared_f32_offset(w_addr, reduce_group_bytes + 4 * hpb * 4 + 8 * 4),
        )
    bmax00 = fmax_f32(bmax00, cute.arch.shuffle_sync_bfly(bmax00, offset=2))
    if cutlass.const_expr(hi0):
        bmax01 = fmax_f32(bmax01, cute.arch.shuffle_sync_bfly(bmax01, offset=2))
    if cutlass.const_expr(two):
        bmax10 = fmax_f32(bmax10, cute.arch.shuffle_sync_bfly(bmax10, offset=2))
        bmax11 = fmax_f32(bmax11, cute.arch.shuffle_sync_bfly(bmax11, offset=2))
    bmax00 = fmax_f32(bmax00, cute.arch.shuffle_sync_bfly(bmax00, offset=1))
    if cutlass.const_expr(hi0):
        bmax01 = fmax_f32(bmax01, cute.arch.shuffle_sync_bfly(bmax01, offset=1))
    if cutlass.const_expr(two):
        bmax10 = fmax_f32(bmax10, cute.arch.shuffle_sync_bfly(bmax10, offset=1))
        bmax11 = fmax_f32(bmax11, cute.arch.shuffle_sync_bfly(bmax11, offset=1))

    old_m00 = gmax0_frag[0]
    ngm00 = fmax_f32(old_m00, bmax00)
    alpha00 = _exp2_approx_ftz_f32(old_m00 - ngm00)
    gmax0_frag[0] = ngm00
    if cutlass.const_expr(hi0):
        old_m01 = gmax0_frag[1]
        ngm01 = fmax_f32(old_m01, bmax01)
        alpha01 = _exp2_approx_ftz_f32(old_m01 - ngm01)
        gmax0_frag[1] = ngm01
    if cutlass.const_expr(two):
        old_m10 = gmax1_frag[0]
        ngm10 = fmax_f32(old_m10, bmax10)
        alpha10 = _exp2_approx_ftz_f32(old_m10 - ngm10)
        gmax1_frag[0] = ngm10
        old_m11 = gmax1_frag[1]
        ngm11 = fmax_f32(old_m11, bmax11)
        alpha11 = _exp2_approx_ftz_f32(old_m11 - ngm11)
        gmax1_frag[1] = ngm11

    # Issue probability exp2 on the SFU before rescaling accumulators on FMA.
    p00 = _exp2_approx_ftz_f32(qk0_frag[0] - ngm00)
    p01 = _exp2_approx_ftz_f32(qk0_frag[1] - ngm00)
    if cutlass.const_expr(hi0):
        p02 = _exp2_approx_ftz_f32(qk0_frag[2] - ngm01)
        p03 = _exp2_approx_ftz_f32(qk0_frag[3] - ngm01)
    else:
        p02 = Float32(0.0)
        p03 = Float32(0.0)
    if cutlass.const_expr(two):
        p10 = _exp2_approx_ftz_f32(qk1_frag[0] - ngm10)
        p11 = _exp2_approx_ftz_f32(qk1_frag[1] - ngm10)
        p12 = _exp2_approx_ftz_f32(qk1_frag[2] - ngm11)
        p13 = _exp2_approx_ftz_f32(qk1_frag[3] - ngm11)

    if cutlass.const_expr(hi0):
        if fmin_f32(alpha00, alpha01) < Float32(1.0):
            for vc in cutlass.range_constexpr(n_acc_tiles):
                acc0_frag[vc * 4 + 0] = acc0_frag[vc * 4 + 0] * alpha00
                acc0_frag[vc * 4 + 1] = acc0_frag[vc * 4 + 1] * alpha00
                acc0_frag[vc * 4 + 2] = acc0_frag[vc * 4 + 2] * alpha01
                acc0_frag[vc * 4 + 3] = acc0_frag[vc * 4 + 3] * alpha01
            gsum0_frag[0] = gsum0_frag[0] * alpha00
            gsum0_frag[1] = gsum0_frag[1] * alpha01
    else:
        if alpha00 < Float32(1.0):
            for vc in cutlass.range_constexpr(n_acc_tiles):
                acc0_frag[vc * 4 + 0] = acc0_frag[vc * 4 + 0] * alpha00
                acc0_frag[vc * 4 + 1] = acc0_frag[vc * 4 + 1] * alpha00
            gsum0_frag[0] = gsum0_frag[0] * alpha00

    if cutlass.const_expr(two):
        if fmin_f32(alpha10, alpha11) < Float32(1.0):
            for vc in cutlass.range_constexpr(n_acc_tiles):
                acc1_frag[vc * 4 + 0] = acc1_frag[vc * 4 + 0] * alpha10
                acc1_frag[vc * 4 + 1] = acc1_frag[vc * 4 + 1] * alpha10
                acc1_frag[vc * 4 + 2] = acc1_frag[vc * 4 + 2] * alpha11
                acc1_frag[vc * 4 + 3] = acc1_frag[vc * 4 + 3] * alpha11
            gsum1_frag[0] = gsum1_frag[0] * alpha10
            gsum1_frag[1] = gsum1_frag[1] * alpha11

    gsum0_frag[0] = gsum0_frag[0] + (p00 + p01)
    if cutlass.const_expr(hi0):
        gsum0_frag[1] = gsum0_frag[1] + (p02 + p03)
    if cutlass.const_expr(two):
        gsum1_frag[0] = gsum1_frag[0] + (p10 + p11)
        gsum1_frag[1] = gsum1_frag[1] + (p12 + p13)

    c0 = warp_id * Int32(8) + tid * Int32(2)
    group_stride = Int32(sm_p_stride * hpb * 2)
    sm_p_g0_addr = w_fp8_addr
    sm_p_g1_addr = w_fp8_addr + group_stride

    st_shared_bf16x2_from_f32(
        sm_p_g0_addr + (gid * Int32(sm_p_stride) + c0) * Int32(2), p00, p01
    )
    st_shared_bf16x2_from_f32(
        sm_p_g0_addr + ((gid + Int32(8)) * Int32(sm_p_stride) + c0) * Int32(2), p02, p03
    )
    if cutlass.const_expr(two):
        st_shared_bf16x2_from_f32(
            sm_p_g1_addr + (gid * Int32(sm_p_stride) + c0) * Int32(2), p10, p11
        )
        st_shared_bf16x2_from_f32(
            sm_p_g1_addr + ((gid + Int32(8)) * Int32(sm_p_stride) + c0) * Int32(2),
            p12,
            p13,
        )
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=num_threads)


@cute.jit
def s6_xv_dsv41_source_mg2(
    acc0,
    acc1,
    sm_p_g0_addr: Int32,
    sm_p_g1_addr: Int32,
    kv_base_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    n_v_chunks: cutlass.Constexpr,
    v_chunk: cutlass.Constexpr,
    bi: cutlass.Constexpr,
    n_warps: cutlass.Constexpr,
    nt_per_warp_xv: cutlass.Constexpr,
    sm_p_stride: cutlass.Constexpr,
    swa: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    ks_start: cutlass.Constexpr = 0,
    ks_end: cutlass.Constexpr = 4,
    use_swa_valid_mask: cutlass.Constexpr = False,
    swa_valid_mask: Uint32 = Uint32(0xFFFFFFFF),
    contig_pv: cutlass.Constexpr = False,
    predeq_pv: cutlass.Constexpr = False,
    predeq_lop3: cutlass.Constexpr = False,
    nvfp4_b2: cutlass.Constexpr = False,
    use_idx_u64_mask: cutlass.Constexpr = False,
    idx_mask_addr: Int32 = Int32(0),
):
    """Compile-time source-specialized BF16 P.V for DSV4.1.

    Uses ``ks``-outer / ``vc``-inner ordering so each ``sm_p`` A-fragment is
    loaded once via ``ldmatrix`` and reused across all ``n_v_chunks`` output
    tiles, accumulates directly into ``acc0``/``acc1`` without RAW dependency
    chains, fuses row-0/row-8 scale conversions, and prefetches V loads by one
    chunk. ``ks_start..ks_end`` allows running a half-tile before waiting on
    the next tile's KV buffer. When ``use_swa_valid_mask=True`` (32-row SWA
    sub-buffers at conflict-free 528B stride), reads validity directly from the
    register ``swa_valid_mask`` without per-row shared-memory tag loads.
    """
    kv_row_stride = cutlass.const_expr(
        528 if (swa and use_swa_valid_mask) else (544 if swa else 304)
    )
    tag_off = cutlass.const_expr(528 if swa else 288)
    expected_tag = Uint32(1 if swa else 0)
    p_stride = cutlass.const_expr(sm_p_stride if sm_p_stride else bi)

    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    entry_parity = gid & Int32(1)
    pair_selector = Int32(0x5410)
    if entry_parity != Int32(0):
        pair_selector = Int32(0x3276)
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)

    base_ent = tid * Int32(2) + entry_parity
    row0_base = kv_base_addr + base_ent * Int32(kv_row_stride)

    if cutlass.const_expr(swa and use_swa_valid_mask):
        valid_mask = Uint32(0)
        for ks_off in cutlass.range_constexpr(ks_end - ks_start):
            ks_t = ks_start + ks_off
            r0_idx = base_ent + Int32(ks_t * 16)
            r8_idx = r0_idx + Int32(8)
            if ((swa_valid_mask >> r0_idx.to(Uint32)) & Uint32(1)) != Uint32(0):
                valid_mask = valid_mask | Uint32(1 << (ks_off * 2))
            if ((swa_valid_mask >> r8_idx.to(Uint32)) & Uint32(1)) != Uint32(0):
                valid_mask = valid_mask | Uint32(1 << (ks_off * 2 + 1))
        all_valid = swa_valid_mask == Uint32(0xFFFFFFFF)
        none_valid = swa_valid_mask == Uint32(0)
    elif cutlass.const_expr(not swa and use_idx_u64_mask):
        idx_lo = Uint32(0xFFFFFFFF)
        idx_hi = Uint32(0xFFFFFFFF)
        if cutlass.const_expr(ks_start < 2 and ks_end > 2):
            idx_lo, idx_hi = ld_shared_v2_u32(idx_mask_addr)
            all_valid = (idx_lo & idx_hi) == Uint32(0xFFFFFFFF)
            none_valid = (idx_lo | idx_hi) == Uint32(0)
        elif cutlass.const_expr(ks_start < 2):
            idx_lo = ld_shared_u32(idx_mask_addr)
            all_valid = idx_lo == Uint32(0xFFFFFFFF)
            none_valid = idx_lo == Uint32(0)
        else:
            idx_hi = ld_shared_u32(idx_mask_addr + Int32(4))
            all_valid = idx_hi == Uint32(0xFFFFFFFF)
            none_valid = idx_hi == Uint32(0)
        valid_mask = Uint32(0)
        for ks_off in cutlass.range_constexpr(ks_end - ks_start):
            ks_t = ks_start + ks_off
            if cutlass.const_expr(ks_t < 2):
                r0_bit = base_ent + Int32(ks_t * 16)
                r8_bit = r0_bit + Int32(8)
                if ((idx_lo >> r0_bit.to(Uint32)) & Uint32(1)) != Uint32(0):
                    valid_mask = valid_mask | Uint32(1 << (ks_off * 2))
                if ((idx_lo >> r8_bit.to(Uint32)) & Uint32(1)) != Uint32(0):
                    valid_mask = valid_mask | Uint32(1 << (ks_off * 2 + 1))
            else:
                r0_bit = base_ent + Int32((ks_t - 2) * 16)
                r8_bit = r0_bit + Int32(8)
                if ((idx_hi >> r0_bit.to(Uint32)) & Uint32(1)) != Uint32(0):
                    valid_mask = valid_mask | Uint32(1 << (ks_off * 2))
                if ((idx_hi >> r8_bit.to(Uint32)) & Uint32(1)) != Uint32(0):
                    valid_mask = valid_mask | Uint32(1 << (ks_off * 2 + 1))
    else:
        valid_mask = Uint32(0)
        full_mask = Uint32(0)
        for ks_off in cutlass.range_constexpr(ks_end - ks_start):
            ks_t = ks_start + ks_off
            full_mask = full_mask | Uint32(3 << (ks_off * 2))
            t0 = ld_shared_u32(row0_base + Int32(ks_t * 16 * kv_row_stride + tag_off))
            t8 = ld_shared_u32(
                row0_base + Int32((ks_t * 16 + 8) * kv_row_stride + tag_off)
            )
            if t0 == expected_tag:
                valid_mask = valid_mask | Uint32(1 << (ks_off * 2))
            if t8 == expected_tag:
                valid_mask = valid_mask | Uint32(1 << (ks_off * 2 + 1))

        all_valid = cute.arch.vote_all_sync(valid_mask == full_mask)
        none_valid = cute.arch.vote_all_sync(valid_mask == Uint32(0))

    if cutlass.const_expr(contig_pv):
        q = gid >> Int32(1)
        sc_merge_sel = Int32(0x5140 if entry_parity == Int32(0) else 0x1504)
        swa_perm_sel = Int32(0x6240 if entry_parity == Int32(0) else 0x3715)
        if cutlass.const_expr(swa):
            data_row_base = row0_base + warp_id * Int32(64) + q * Int32(16)
            scale_row_base = row0_base + warp_id * Int32(2)
            sc_q = gid >> Int32(2)
            sc_sel = sc_q | ((sc_q + Int32(4)) << Int32(4))
        else:
            data_row_base = row0_base + warp_id * Int32(32) + q * Int32(8)
            scale_row_base = row0_base + warp_id * Int32(4)
            sc_sel = q | ((q + Int32(4)) << Int32(4))

        if all_valid:
            for ks_off in cutlass.range_constexpr(ks_end - ks_start):
                ks = ks_start + ks_off
                r0_imm = ks * 16 * kv_row_stride
                r8_imm = (ks * 16 + 8) * kv_row_stride
                a_byte = (a_row * Int32(p_stride) + (Int32(ks * 16) + a_col)) * Int32(2)
                a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(sm_p_g0_addr + a_byte)
                if cutlass.const_expr(n_hg == 2):
                    a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(sm_p_g1_addr + a_byte)

                if cutlass.const_expr(swa):
                    v0_0, v0_1, v0_2, v0_3 = ld_shared_v4_u32(
                        data_row_base + Int32(r0_imm)
                    )
                    v8_0, v8_1, v8_2, v8_3 = ld_shared_v4_u32(
                        data_row_base + Int32(r8_imm)
                    )
                    sc0_w = Uint32(ld_shared_u16_offset(scale_row_base, r0_imm + 512))
                    sc8_w = Uint32(ld_shared_u16_offset(scale_row_base, r8_imm + 512))
                    if cutlass.const_expr(predeq_pv):
                        f0, f8 = _predeq_swap_scales08_sm120(
                            sc0_w, sc8_w, sc_sel, sc_merge_sel, swa=True
                        )
                        (
                            v0_0,
                            v0_1,
                            v0_2,
                            v0_3,
                            v8_0,
                            v8_1,
                            v8_2,
                            v8_3,
                        ) = _predeq_swap_swa_words_sm120(
                            v0_0,
                            v0_1,
                            v0_2,
                            v0_3,
                            v8_0,
                            v8_1,
                            v8_2,
                            v8_3,
                            swa_perm_sel,
                        )
                    else:
                        f0, f8 = _unpack_pv_scale08_sm120(
                            sc0_w, sc8_w, sc_sel, swa=True
                        )
                    v0_words = (v0_0, v0_1, v0_2, v0_3)
                    v8_words = (v8_0, v8_1, v8_2, v8_3)
                else:
                    v0_lo, v0_hi = ld_shared_v2_u32(data_row_base + Int32(r0_imm))
                    v8_lo, v8_hi = ld_shared_v2_u32(data_row_base + Int32(r8_imm))
                    sc0_w = ld_shared_u32(scale_row_base + Int32(r0_imm + 256))
                    sc8_w = ld_shared_u32(scale_row_base + Int32(r8_imm + 256))
                    if cutlass.const_expr(predeq_pv):
                        f0, f8 = _predeq_swap_scales08_sm120(
                            sc0_w, sc8_w, sc_sel, sc_merge_sel, swa=False
                        )
                        v0_lo, v0_hi, v8_lo, v8_hi = _predeq_swap_nvfp4_words_sm120(
                            v0_lo,
                            v0_hi,
                            v8_lo,
                            v8_hi,
                            entry_parity,
                            predeq_lop3=predeq_lop3,
                        )
                    else:
                        f0, f8 = _unpack_pv_scale08_sm120(
                            sc0_w, sc8_w, sc_sel, swa=False
                        )

                for step_at in cutlass.range_constexpr(8):
                    at = (
                        (0, 2, 1, 3, 4, 6, 5, 7)[step_at]
                        if cutlass.const_expr(
                            nvfp4_b2 and predeq_pv and not swa
                        )
                        else step_at
                    )
                    if cutlass.const_expr(predeq_pv):
                        if cutlass.const_expr(swa):
                            b0, b1 = _pv_pair08_prescaled_swa_half_sm120(
                                v0_words[at >> 1],
                                v8_words[at >> 1],
                                f0,
                                f8,
                                hi=((at & 1) != 0),
                            )
                        elif cutlass.const_expr(nvfp4_b2):
                            if cutlass.const_expr(step_at == 2):
                                v0_lo = v0_lo >> Uint32(8)
                                v8_lo = v8_lo >> Uint32(8)
                            elif cutlass.const_expr(step_at == 6):
                                v0_hi = v0_hi >> Uint32(8)
                                v8_hi = v8_hi >> Uint32(8)
                            w0 = v0_lo if cutlass.const_expr(step_at < 4) else v0_hi
                            w8 = v8_lo if cutlass.const_expr(step_at < 4) else v8_hi
                            b0, b1 = _pv_pair08_prescaled_nvfp4_b_sm120(
                                w0, w8, f0, f8, b2=((step_at & 1) != 0)
                            )
                        else:
                            w0 = v0_lo if cutlass.const_expr(at < 4) else v0_hi
                            w8 = v8_lo if cutlass.const_expr(at < 4) else v8_hi
                            sh = (at & 3) * 8
                            p0 = w0 if cutlass.const_expr(sh == 0) else (w0 >> Uint32(sh))
                            p8 = w8 if cutlass.const_expr(sh == 0) else (w8 >> Uint32(sh))
                            b0, b1 = _pv_pair08_prescaled_sm120(
                                p0, p8, f0, f8, swa=False
                            )
                    else:
                        if cutlass.const_expr(swa):
                            w0 = v0_words[at >> 1]
                            w8 = v8_words[at >> 1]
                            p0 = (
                                w0
                                if cutlass.const_expr((at & 1) == 0)
                                else (w0 >> Uint32(16))
                            )
                            p8 = (
                                w8
                                if cutlass.const_expr((at & 1) == 0)
                                else (w8 >> Uint32(16))
                            )
                        else:
                            w0 = v0_lo if cutlass.const_expr(at < 4) else v0_hi
                            w8 = v8_lo if cutlass.const_expr(at < 4) else v8_hi
                            sh = (at & 3) * 8
                            p0 = w0 if cutlass.const_expr(sh == 0) else (w0 >> Uint32(sh))
                            p8 = w8 if cutlass.const_expr(sh == 0) else (w8 >> Uint32(sh))
                        pair0, pair8 = _pv_pair08_prescaled_sm120(
                            p0, p8, f0, f8, swa=swa
                        )
                        peer0 = cute.arch.shuffle_sync_bfly(pair0, offset=4)
                        peer8 = cute.arch.shuffle_sync_bfly(pair8, offset=4)
                        b0 = byte_perm(pair0, peer0, pair_selector)
                        b1 = byte_perm(pair8, peer8, pair_selector)

                    (
                        acc0[at][0],
                        acc0[at][1],
                        acc0[at][2],
                        acc0[at][3],
                    ) = mma_m16n8k16_f32_bf16(
                        acc0[at][0],
                        acc0[at][1],
                        acc0[at][2],
                        acc0[at][3],
                        a00,
                        a01,
                        a02,
                        a03,
                        b0,
                        b1,
                    )
                    if cutlass.const_expr(n_hg == 2):
                        (
                            acc1[at][0],
                            acc1[at][1],
                            acc1[at][2],
                            acc1[at][3],
                        ) = mma_m16n8k16_f32_bf16(
                            acc1[at][0],
                            acc1[at][1],
                            acc1[at][2],
                            acc1[at][3],
                            a10,
                            a11,
                            a12,
                            a13,
                            b0,
                            b1,
                        )
        elif not none_valid:
            for ks_off in cutlass.range_constexpr(ks_end - ks_start):
                ks = ks_start + ks_off
                r0_imm = ks * 16 * kv_row_stride
                r8_imm = (ks * 16 + 8) * kv_row_stride
                a_byte = (a_row * Int32(p_stride) + (Int32(ks * 16) + a_col)) * Int32(2)
                a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(sm_p_g0_addr + a_byte)
                if cutlass.const_expr(n_hg == 2):
                    a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(sm_p_g1_addr + a_byte)
                v0_ok = (valid_mask & Uint32(1 << (ks_off * 2))) != Uint32(0)
                v8_ok = (valid_mask & Uint32(1 << (ks_off * 2 + 1))) != Uint32(0)

                if cutlass.const_expr(swa):
                    v0_0, v0_1, v0_2, v0_3 = (
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
                    v8_0, v8_1, v8_2, v8_3 = (
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
                    sc0_w = Uint32(0)
                    sc8_w = Uint32(0)
                    if v0_ok:
                        v0_0, v0_1, v0_2, v0_3 = ld_shared_v4_u32(
                            data_row_base + Int32(r0_imm)
                        )
                        sc0_w = Uint32(
                            ld_shared_u16_offset(scale_row_base, r0_imm + 512)
                        )
                    if v8_ok:
                        v8_0, v8_1, v8_2, v8_3 = ld_shared_v4_u32(
                            data_row_base + Int32(r8_imm)
                        )
                        sc8_w = Uint32(
                            ld_shared_u16_offset(scale_row_base, r8_imm + 512)
                        )
                    if cutlass.const_expr(predeq_pv):
                        f0, f8 = _predeq_swap_scales08_sm120(
                            sc0_w, sc8_w, sc_sel, sc_merge_sel, swa=True
                        )
                        (
                            v0_0,
                            v0_1,
                            v0_2,
                            v0_3,
                            v8_0,
                            v8_1,
                            v8_2,
                            v8_3,
                        ) = _predeq_swap_swa_words_sm120(
                            v0_0,
                            v0_1,
                            v0_2,
                            v0_3,
                            v8_0,
                            v8_1,
                            v8_2,
                            v8_3,
                            swa_perm_sel,
                        )
                    else:
                        f0, f8 = _unpack_pv_scale08_sm120(
                            sc0_w, sc8_w, sc_sel, swa=True
                        )
                    v0_words = (v0_0, v0_1, v0_2, v0_3)
                    v8_words = (v8_0, v8_1, v8_2, v8_3)
                else:
                    v0_lo, v0_hi = Uint32(0), Uint32(0)
                    v8_lo, v8_hi = Uint32(0), Uint32(0)
                    sc0_w = Uint32(0)
                    sc8_w = Uint32(0)
                    if v0_ok:
                        v0_lo, v0_hi = ld_shared_v2_u32(data_row_base + Int32(r0_imm))
                        sc0_w = ld_shared_u32(scale_row_base + Int32(r0_imm + 256))
                    if v8_ok:
                        v8_lo, v8_hi = ld_shared_v2_u32(data_row_base + Int32(r8_imm))
                        sc8_w = ld_shared_u32(scale_row_base + Int32(r8_imm + 256))
                    if cutlass.const_expr(predeq_pv):
                        f0, f8 = _predeq_swap_scales08_sm120(
                            sc0_w, sc8_w, sc_sel, sc_merge_sel, swa=False
                        )
                        v0_lo, v0_hi, v8_lo, v8_hi = _predeq_swap_nvfp4_words_sm120(
                            v0_lo,
                            v0_hi,
                            v8_lo,
                            v8_hi,
                            entry_parity,
                            predeq_lop3=predeq_lop3,
                        )
                    else:
                        f0, f8 = _unpack_pv_scale08_sm120(
                            sc0_w, sc8_w, sc_sel, swa=False
                        )

                for step_at in cutlass.range_constexpr(8):
                    at = (
                        (0, 2, 1, 3, 4, 6, 5, 7)[step_at]
                        if cutlass.const_expr(
                            nvfp4_b2 and predeq_pv and not swa
                        )
                        else step_at
                    )
                    if cutlass.const_expr(predeq_pv):
                        if cutlass.const_expr(swa):
                            b0, b1 = _pv_pair08_prescaled_swa_half_sm120(
                                v0_words[at >> 1],
                                v8_words[at >> 1],
                                f0,
                                f8,
                                hi=((at & 1) != 0),
                            )
                        elif cutlass.const_expr(nvfp4_b2):
                            if cutlass.const_expr(step_at == 2):
                                v0_lo = v0_lo >> Uint32(8)
                                v8_lo = v8_lo >> Uint32(8)
                            elif cutlass.const_expr(step_at == 6):
                                v0_hi = v0_hi >> Uint32(8)
                                v8_hi = v8_hi >> Uint32(8)
                            w0 = v0_lo if cutlass.const_expr(step_at < 4) else v0_hi
                            w8 = v8_lo if cutlass.const_expr(step_at < 4) else v8_hi
                            b0, b1 = _pv_pair08_prescaled_nvfp4_b_sm120(
                                w0, w8, f0, f8, b2=((step_at & 1) != 0)
                            )
                        else:
                            w0 = v0_lo if cutlass.const_expr(at < 4) else v0_hi
                            w8 = v8_lo if cutlass.const_expr(at < 4) else v8_hi
                            sh = (at & 3) * 8
                            p0 = w0 if cutlass.const_expr(sh == 0) else (w0 >> Uint32(sh))
                            p8 = w8 if cutlass.const_expr(sh == 0) else (w8 >> Uint32(sh))
                            b0, b1 = _pv_pair08_prescaled_sm120(
                                p0, p8, f0, f8, swa=False
                            )
                    else:
                        if cutlass.const_expr(swa):
                            w0 = v0_words[at >> 1]
                            w8 = v8_words[at >> 1]
                            p0 = (
                                w0
                                if cutlass.const_expr((at & 1) == 0)
                                else (w0 >> Uint32(16))
                            )
                            p8 = (
                                w8
                                if cutlass.const_expr((at & 1) == 0)
                                else (w8 >> Uint32(16))
                            )
                        else:
                            w0 = v0_lo if cutlass.const_expr(at < 4) else v0_hi
                            w8 = v8_lo if cutlass.const_expr(at < 4) else v8_hi
                            sh = (at & 3) * 8
                            p0 = w0 if cutlass.const_expr(sh == 0) else (w0 >> Uint32(sh))
                            p8 = w8 if cutlass.const_expr(sh == 0) else (w8 >> Uint32(sh))
                        pair0, pair8 = _pv_pair08_prescaled_sm120(
                            p0, p8, f0, f8, swa=swa
                        )
                        if not v0_ok:
                            pair0 = Uint32(0)
                        if not v8_ok:
                            pair8 = Uint32(0)
                        peer0 = cute.arch.shuffle_sync_bfly(pair0, offset=4)
                        peer8 = cute.arch.shuffle_sync_bfly(pair8, offset=4)
                        b0 = byte_perm(pair0, peer0, pair_selector)
                        b1 = byte_perm(pair8, peer8, pair_selector)

                    (
                        acc0[at][0],
                        acc0[at][1],
                        acc0[at][2],
                        acc0[at][3],
                    ) = mma_m16n8k16_f32_bf16(
                        acc0[at][0],
                        acc0[at][1],
                        acc0[at][2],
                        acc0[at][3],
                        a00,
                        a01,
                        a02,
                        a03,
                        b0,
                        b1,
                    )
                    if cutlass.const_expr(n_hg == 2):
                        (
                            acc1[at][0],
                            acc1[at][1],
                            acc1[at][2],
                            acc1[at][3],
                        ) = mma_m16n8k16_f32_bf16(
                            acc1[at][0],
                            acc1[at][1],
                            acc1[at][2],
                            acc1[at][3],
                            a10,
                            a11,
                            a12,
                            a13,
                            b0,
                            b1,
                        )
    else:
        if cutlass.const_expr(swa):
            data_row_base = row0_base + warp_id * Int32(8) + (gid & ~Int32(1))
            scale_row_base = row0_base + (warp_id >> Int32(2))
        else:
            data_row_base = row0_base + warp_id * Int32(4) + (gid >> Int32(1))
            scale_row_base = row0_base + (warp_id >> Int32(1))

        if all_valid:
            if cutlass.const_expr(swa):
                w_sc = warp_id >> Int32(2)
                sc_sel_even = w_sc | ((w_sc + Int32(4)) << Int32(4))
                sc_sel_odd = (w_sc + Int32(2)) | ((w_sc + Int32(6)) << Int32(4))
            else:
                w_sc = warp_id >> Int32(1)
                sc_sel_nv = w_sc | ((w_sc + Int32(4)) << Int32(4))

            for ks_off in cutlass.range_constexpr(ks_end - ks_start):
                ks = ks_start + ks_off
                r0_imm = ks * 16 * kv_row_stride
                r8_imm = (ks * 16 + 8) * kv_row_stride
                a_byte = (a_row * Int32(p_stride) + (Int32(ks * 16) + a_col)) * Int32(2)
                a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(sm_p_g0_addr + a_byte)
                if cutlass.const_expr(n_hg == 2):
                    a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(sm_p_g1_addr + a_byte)

                if cutlass.const_expr(swa):
                    # Hoist all 16 SWA UE8M0 scale bytes per row via one LDS.128.
                    r0_sw0, r0_sw1, r0_sw2, r0_sw3 = ld_shared_v4_u32(
                        row0_base + Int32(r0_imm + 512)
                    )
                    r8_sw0, r8_sw1, r8_sw2, r8_sw3 = ld_shared_v4_u32(
                        row0_base + Int32(r8_imm + 512)
                    )
                    r0_sc_words = (r0_sw0, r0_sw1, r0_sw2, r0_sw3)
                    r8_sc_words = (r8_sw0, r8_sw1, r8_sw2, r8_sw3)
                    p0 = ld_shared_u16_offset(data_row_base, r0_imm)
                    p8 = ld_shared_u16_offset(data_row_base, r8_imm)
                else:
                    p0 = ld_shared_u8_offset(data_row_base, r0_imm)
                    p8 = ld_shared_u8_offset(data_row_base, r8_imm)

                for vc in cutlass.range_constexpr(n_v_chunks):
                    if cutlass.const_expr(not swa and (vc == 0 or vc == 4)):
                        sc_off = 256 + vc * 4
                        r0_sw0, r0_sw1, r0_sw2, r0_sw3 = ld_shared_v4_u32(
                            row0_base + Int32(r0_imm + sc_off)
                        )
                        r8_sw0, r8_sw1, r8_sw2, r8_sw3 = ld_shared_v4_u32(
                            row0_base + Int32(r8_imm + sc_off)
                        )
                        r0_sc_quad = (r0_sw0, r0_sw1, r0_sw2, r0_sw3)
                        r8_sc_quad = (r8_sw0, r8_sw1, r8_sw2, r8_sw3)
                    for nt in cutlass.range_constexpr(nt_per_warp_xv):
                        at = vc * nt_per_warp_xv + nt
                        if cutlass.const_expr(at + 1 < n_v_chunks * nt_per_warp_xv):
                            n_vc = (at + 1) // nt_per_warp_xv
                            n_nt = (at + 1) % nt_per_warp_xv
                            if cutlass.const_expr(swa):
                                nd_imm = n_vc * v_chunk + n_nt * n_warps * 8
                                p0_n = ld_shared_u16_offset(
                                    data_row_base, r0_imm + nd_imm
                                )
                                p8_n = ld_shared_u16_offset(
                                    data_row_base, r8_imm + nd_imm
                                )
                            else:
                                nd_imm = (n_vc * v_chunk + n_nt * n_warps * 8) // 2
                                p0_n = ld_shared_u8_offset(
                                    data_row_base, r0_imm + nd_imm
                                )
                                p8_n = ld_shared_u8_offset(
                                    data_row_base, r8_imm + nd_imm
                                )
                        if cutlass.const_expr(swa):
                            pair0, pair8 = _pv_pair08_to_bf16x2_sm120(
                                p0,
                                r0_sc_words[vc // 2],
                                p8,
                                r8_sc_words[vc // 2],
                                sc_sel_even if (vc & 1) == 0 else sc_sel_odd,
                                swa=True,
                            )
                        else:
                            pair0, pair8 = _pv_pair08_to_bf16x2_sm120(
                                p0,
                                r0_sc_quad[vc & 3],
                                p8,
                                r8_sc_quad[vc & 3],
                                sc_sel_nv,
                                swa=False,
                            )
                        peer0 = cute.arch.shuffle_sync_bfly(pair0, offset=4)
                        peer8 = cute.arch.shuffle_sync_bfly(pair8, offset=4)
                        b0 = byte_perm(pair0, peer0, pair_selector)
                        b1 = byte_perm(pair8, peer8, pair_selector)

                        (
                            acc0[at][0],
                            acc0[at][1],
                            acc0[at][2],
                            acc0[at][3],
                        ) = mma_m16n8k16_f32_bf16(
                            acc0[at][0],
                            acc0[at][1],
                            acc0[at][2],
                            acc0[at][3],
                            a00,
                            a01,
                            a02,
                            a03,
                            b0,
                            b1,
                        )
                        if cutlass.const_expr(n_hg == 2):
                            (
                                acc1[at][0],
                                acc1[at][1],
                                acc1[at][2],
                                acc1[at][3],
                            ) = mma_m16n8k16_f32_bf16(
                                acc1[at][0],
                                acc1[at][1],
                                acc1[at][2],
                                acc1[at][3],
                                a10,
                                a11,
                                a12,
                                a13,
                                b0,
                                b1,
                            )
                        if cutlass.const_expr(at + 1 < n_v_chunks * nt_per_warp_xv):
                            p0, p8 = p0_n, p8_n
        elif not none_valid:
            for ks_off in cutlass.range_constexpr(ks_end - ks_start):
                ks = ks_start + ks_off
                r0_imm = ks * 16 * kv_row_stride
                r8_imm = (ks * 16 + 8) * kv_row_stride
                a_byte = (a_row * Int32(p_stride) + (Int32(ks * 16) + a_col)) * Int32(2)
                a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(sm_p_g0_addr + a_byte)
                if cutlass.const_expr(n_hg == 2):
                    a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(sm_p_g1_addr + a_byte)
                v0_ok = (valid_mask & Uint32(1 << (ks_off * 2))) != Uint32(0)
                v8_ok = (valid_mask & Uint32(1 << (ks_off * 2 + 1))) != Uint32(0)
                for vc in cutlass.range_constexpr(n_v_chunks):
                    for nt in cutlass.range_constexpr(nt_per_warp_xv):
                        at = vc * nt_per_warp_xv + nt
                        pair0 = Uint32(0)
                        pair8 = Uint32(0)
                        if cutlass.const_expr(swa):
                            d_imm = vc * v_chunk + nt * n_warps * 8
                            s_imm = 512 + d_imm // 32
                            if v0_ok:
                                p0 = ld_shared_u16_offset(data_row_base, r0_imm + d_imm)
                                sc0 = ld_shared_u8_offset(
                                    scale_row_base, r0_imm + s_imm
                                )
                                pair0 = mxfp8_pair_to_bf16x2_sm120(p0, sc0)
                            if v8_ok:
                                p8 = ld_shared_u16_offset(data_row_base, r8_imm + d_imm)
                                sc8 = ld_shared_u8_offset(
                                    scale_row_base, r8_imm + s_imm
                                )
                                pair8 = mxfp8_pair_to_bf16x2_sm120(p8, sc8)
                        else:
                            d_imm = (vc * v_chunk + nt * n_warps * 8) // 2
                            s_imm = 256 + (vc * v_chunk + nt * n_warps * 8) // 16
                            if v0_ok:
                                p0 = ld_shared_u8_offset(data_row_base, r0_imm + d_imm)
                                sc0 = ld_shared_u8_offset(
                                    scale_row_base, r0_imm + s_imm
                                )
                                pair0 = nvfp4_pair_to_bf16x2_sm120(p0, sc0)
                            if v8_ok:
                                p8 = ld_shared_u8_offset(data_row_base, r8_imm + d_imm)
                                sc8 = ld_shared_u8_offset(
                                    scale_row_base, r8_imm + s_imm
                                )
                                pair8 = nvfp4_pair_to_bf16x2_sm120(p8, sc8)
                        peer0 = cute.arch.shuffle_sync_bfly(pair0, offset=4)
                        peer8 = cute.arch.shuffle_sync_bfly(pair8, offset=4)
                        b0 = byte_perm(pair0, peer0, pair_selector)
                        b1 = byte_perm(pair8, peer8, pair_selector)

                        (
                            acc0[at][0],
                            acc0[at][1],
                            acc0[at][2],
                            acc0[at][3],
                        ) = mma_m16n8k16_f32_bf16(
                            acc0[at][0],
                            acc0[at][1],
                            acc0[at][2],
                            acc0[at][3],
                            a00,
                            a01,
                            a02,
                            a03,
                            b0,
                            b1,
                        )
                        if cutlass.const_expr(n_hg == 2):
                            (
                                acc1[at][0],
                                acc1[at][1],
                                acc1[at][2],
                                acc1[at][3],
                            ) = mma_m16n8k16_f32_bf16(
                                acc1[at][0],
                                acc1[at][1],
                                acc1[at][2],
                                acc1[at][3],
                                a10,
                                a11,
                                a12,
                                a13,
                                b0,
                                b1,
                            )
    return acc0, acc1


@cute.jit
def s6_s1_pv_qk_interleaved_indexed_mg2(
    acc0_frag: cute.Tensor,
    acc1_frag: cute.Tensor,
    qk0_frag: cute.Tensor,
    qk1_frag: cute.Tensor,
    sm_p_g0_addr: Int32,
    sm_p_g1_addr: Int32,
    q_nope_bf16_g0_addr: Int32,
    q_nope_bf16_g1_addr: Int32,
    kv_cur_addr: Int32,
    kv_nxt_addr: Int32,
    nxt_full_mbar_ptr,
    nxt_phase: Int32,
    warp_first_cand: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    num_scales: cutlass.Constexpr,
    quant_tile: cutlass.Constexpr,
    n_v_chunks: cutlass.Constexpr,
    nt_per_warp_xv: cutlass.Constexpr,
    n_acc_tiles: cutlass.Constexpr,
    bi: cutlass.Constexpr,
    n_warps: cutlass.Constexpr,
    q_nope_bf16_stride: cutlass.Constexpr,
    sm_p_stride: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    contig_pv: cutlass.Constexpr = False,
    predeq_pv: cutlass.Constexpr = False,
    predeq_lop3: cutlass.Constexpr = False,
    nvfp4_b2: cutlass.Constexpr = False,
    qk_prmt: cutlass.Constexpr = False,
    idx_interleave_32: cutlass.Constexpr = False,
    use_idx_u64_mask: cutlass.Constexpr = False,
    idx_mask_cur_addr: Int32 = Int32(0),
    idx_mask_nxt_addr: Int32 = Int32(0),
):
    """Fused register-recycled PV(t) + QK(t+1) for DSV4.1 indexed NVFP4 tiles.

    When ``idx_interleave_32=False``, runs ``ks_pv = 0..1`` before waiting on
    tile ``t+1`` and interleaves ``ks_pv = 2..3`` with 32 QK k-steps.
    When ``idx_interleave_32=True`` (Wave 32.1-3C), waits upfront on the
    3-stage ``nxt_full_mbar_ptr`` (launched 2 tiles earlier) and runs a unified
    32-step loop pairing 1 PV step (``ks_pv = j >> 3, vc = j & 7``) 1-to-1 with
    1 QK k-step (``k = j``), issuing both ``ldmatrix(aq0/aq1)`` ahead of the 4
    interleaved MMAs with 0 B extra SMEM and 0 extra live regs.
    """
    kv_row_stride = cutlass.const_expr(304)
    tag_off = cutlass.const_expr(288)
    expected_tag = Uint32(0)
    p_stride = cutlass.const_expr(sm_p_stride if sm_p_stride else bi)

    if cutlass.const_expr(idx_interleave_32):
        cute.arch.mbarrier_wait(nxt_full_mbar_ptr, phase=nxt_phase)

        gid = lane >> Int32(2)
        tid = lane & Int32(3)
        entry_parity = gid & Int32(1)
        pair_selector = Int32(0x5410)
        if entry_parity != Int32(0):
            pair_selector = Int32(0x3276)
        a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
        a_col = (lane >> Int32(4)) * Int32(8)

        base_ent = tid * Int32(2) + entry_parity
        pv_row0_base = kv_cur_addr + base_ent * Int32(kv_row_stride)
        qk_row_addr = kv_nxt_addr + (warp_first_cand + gid) * Int32(kv_row_stride)

        if cutlass.const_expr(use_idx_u64_mask):
            cur_lo, cur_hi = ld_shared_v2_u32(idx_mask_cur_addr)
            all_valid_pv4 = (cur_lo & cur_hi) == Uint32(0xFFFFFFFF)
            nxt_word = ld_shared_u32(
                idx_mask_nxt_addr + ((warp_first_cand >> Int32(5)) * Int32(4))
            )
            nxt_mask8 = (
                nxt_word >> (warp_first_cand & Int32(31)).to(Uint32)
            ) & Uint32(0xFF)
            all_valid_qk = nxt_mask8 == Uint32(0xFF)
            valid_ballot_qk = Int32(-1)
        else:
            valid_mask_pv4 = Uint32(0)
            for ks_t in cutlass.range_constexpr(4):
                t0 = ld_shared_u32(
                    pv_row0_base + Int32(ks_t * 16 * kv_row_stride + tag_off)
                )
                t8 = ld_shared_u32(
                    pv_row0_base + Int32((ks_t * 16 + 8) * kv_row_stride + tag_off)
                )
                if t0 == expected_tag:
                    valid_mask_pv4 = valid_mask_pv4 | Uint32(1 << (ks_t * 2))
                if t8 == expected_tag:
                    valid_mask_pv4 = valid_mask_pv4 | Uint32(1 << (ks_t * 2 + 1))

            all_valid_pv4 = cute.arch.vote_all_sync(valid_mask_pv4 == Uint32(0xFF))

            valid_qk = ld_shared_u32(qk_row_addr + Int32(tag_off)) == expected_tag
            valid_ballot_qk = cute.arch.vote_ballot_sync(Boolean(valid_qk))
            all_valid_qk = valid_ballot_qk == Uint32(0xFFFFFFFF)

        if all_valid_pv4 and all_valid_qk:
            acc0 = [
                [
                    acc0_frag[at * 4 + 0],
                    acc0_frag[at * 4 + 1],
                    acc0_frag[at * 4 + 2],
                    acc0_frag[at * 4 + 3],
                ]
                for at in range(n_acc_tiles)
            ]
            acc1 = [
                [
                    acc1_frag[at * 4 + 0],
                    acc1_frag[at * 4 + 1],
                    acc1_frag[at * 4 + 2],
                    acc1_frag[at * 4 + 3],
                ]
                for at in range(n_acc_tiles)
            ]
            q00, q01, q02, q03 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            q10, q11, q12, q13 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )

            tid_shift = (tid * Int32(8)).to(Uint32)
            nv_qk_sel = tid | ((tid + Int32(4)) << Int32(8))

            sw0, sw1, sw2, sw3 = ld_shared_v4_u32(qk_row_addr + Int32(256))
            sw4, sw5, sw6, sw7 = ld_shared_v4_u32(qk_row_addr + Int32(272))
            sc_words = (sw0, sw1, sw2, sw3, sw4, sw5, sw6, sw7)

            if cutlass.const_expr(contig_pv):
                pv_q = gid >> Int32(1)
                pv_sc_merge_sel = Int32(
                    0x5140 if entry_parity == Int32(0) else 0x1504
                )
                pv_data_base = pv_row0_base + warp_id * Int32(32) + pv_q * Int32(8)
                pv_sc_base = pv_row0_base + warp_id * Int32(4)
                pv_sc_sel = pv_q | ((pv_q + Int32(4)) << Int32(4))
                pv_v0_lo, pv_v0_hi = ld_shared_v2_u32(pv_data_base)
                pv_v8_lo, pv_v8_hi = ld_shared_v2_u32(
                    pv_data_base + Int32(8 * kv_row_stride)
                )
                pv_sc0 = ld_shared_u32(pv_sc_base + Int32(256))
                pv_sc8 = ld_shared_u32(
                    pv_sc_base + Int32(8 * kv_row_stride + 256)
                )
            else:
                pv_data_base = (
                    pv_row0_base + warp_id * Int32(4) + (gid >> Int32(1))
                )
                w_sc = warp_id >> Int32(1)
                sc_sel_nv = w_sc | ((w_sc + Int32(4)) << Int32(4))
                pv_p0 = ld_shared_u8_offset(pv_data_base, 0)
                pv_p8 = ld_shared_u8_offset(pv_data_base, 8 * kv_row_stride)
            w0, w1, w2, w3 = ld_shared_v4_u32(qk_row_addr)

            for j in cutlass.range_constexpr(32):
                ks_pv = j >> 3
                vc_step = j & 7
                vc = (
                    (0, 2, 1, 3, 4, 6, 5, 7)[vc_step]
                    if cutlass.const_expr(nvfp4_b2 and contig_pv and predeq_pv)
                    else vc_step
                )
                q_quad = j >> 1
                q_sub = j & 1
                blk = j >> 2
                half = (j >> 1) & 1

                if cutlass.const_expr(vc_step == 0):
                    ap_byte = (
                        a_row * Int32(p_stride) + (Int32(ks_pv * 16) + a_col)
                    ) * Int32(2)
                    ap00, ap01, ap02, ap03 = ldmatrix_m8n8x4_b16(
                        sm_p_g0_addr + ap_byte
                    )
                    if cutlass.const_expr(n_hg == 2):
                        ap10, ap11, ap12, ap13 = ldmatrix_m8n8x4_b16(
                            sm_p_g1_addr + ap_byte
                        )
                    if cutlass.const_expr(contig_pv):
                        if cutlass.const_expr(predeq_pv):
                            pv_f0, pv_f8 = _predeq_swap_scales08_sm120(
                                pv_sc0,
                                pv_sc8,
                                pv_sc_sel,
                                pv_sc_merge_sel,
                                swa=False,
                            )
                            (
                                pv_v0_lo,
                                pv_v0_hi,
                                pv_v8_lo,
                                pv_v8_hi,
                            ) = _predeq_swap_nvfp4_words_sm120(
                                pv_v0_lo,
                                pv_v0_hi,
                                pv_v8_lo,
                                pv_v8_hi,
                                entry_parity,
                                predeq_lop3=predeq_lop3,
                            )
                        else:
                            pv_f0, pv_f8 = _unpack_pv_scale08_sm120(
                                pv_sc0, pv_sc8, pv_sc_sel, swa=False
                            )

                if cutlass.const_expr(not contig_pv and (vc == 0 or vc == 4)):
                    r0_sc_off = ks_pv * 16 * kv_row_stride + 256 + vc * 4
                    r8_sc_off = (ks_pv * 16 + 8) * kv_row_stride + 256 + vc * 4
                    pvs0_0, pvs0_1, pvs0_2, pvs0_3 = ld_shared_v4_u32(
                        pv_row0_base + Int32(r0_sc_off)
                    )
                    pvs8_0, pvs8_1, pvs8_2, pvs8_3 = ld_shared_v4_u32(
                        pv_row0_base + Int32(r8_sc_off)
                    )
                    pv_r0_sc = (pvs0_0, pvs0_1, pvs0_2, pvs0_3)
                    pv_r8_sc = (pvs8_0, pvs8_1, pvs8_2, pvs8_3)

                if cutlass.const_expr((j & 3) == 0):
                    qf0, qf1, qf2, qf3 = _unpack_dsv41_scales_4x_sm120(
                        sc_words[blk], swa=False
                    )
                    qk_factor_pairs = ((qf0, qf1), (qf2, qf3))

                if cutlass.const_expr(not contig_pv and j + 1 < 32):
                    n_ks_pv = (j + 1) >> 3
                    n_vc = (j + 1) & 7
                    nr0_imm = n_ks_pv * 16 * kv_row_stride
                    nr8_imm = (n_ks_pv * 16 + 8) * kv_row_stride
                    nd_imm = n_vc * (quant_tile // 2)
                    pv_p0_n = ld_shared_u8_offset(pv_data_base, nr0_imm + nd_imm)
                    pv_p8_n = ld_shared_u8_offset(pv_data_base, nr8_imm + nd_imm)

                if cutlass.const_expr(contig_pv):
                    if cutlass.const_expr(nvfp4_b2 and predeq_pv):
                        if cutlass.const_expr(vc_step == 2):
                            pv_v0_lo = pv_v0_lo >> Uint32(8)
                            pv_v8_lo = pv_v8_lo >> Uint32(8)
                        elif cutlass.const_expr(vc_step == 6):
                            pv_v0_hi = pv_v0_hi >> Uint32(8)
                            pv_v8_hi = pv_v8_hi >> Uint32(8)
                        pw0 = pv_v0_lo if cutlass.const_expr(vc_step < 4) else pv_v0_hi
                        pw8 = pv_v8_lo if cutlass.const_expr(vc_step < 4) else pv_v8_hi
                        pair0, pair8 = _pv_pair08_prescaled_nvfp4_b_sm120(
                            pw0, pw8, pv_f0, pv_f8, b2=((vc_step & 1) != 0)
                        )
                    else:
                        pw0 = pv_v0_lo if cutlass.const_expr(vc < 4) else pv_v0_hi
                        pw8 = pv_v8_lo if cutlass.const_expr(vc < 4) else pv_v8_hi
                        sh = (vc & 3) * 8
                        pv_p0_c = (
                            pw0 if cutlass.const_expr(sh == 0) else (pw0 >> Uint32(sh))
                        )
                        pv_p8_c = (
                            pw8 if cutlass.const_expr(sh == 0) else (pw8 >> Uint32(sh))
                        )
                        pair0, pair8 = _pv_pair08_prescaled_sm120(
                            pv_p0_c, pv_p8_c, pv_f0, pv_f8, swa=False
                        )
                    if cutlass.const_expr(vc_step == 7 and ks_pv + 1 < 4):
                        nxt_r0_imm = (ks_pv + 1) * 16 * kv_row_stride
                        nxt_r8_imm = ((ks_pv + 1) * 16 + 8) * kv_row_stride
                        pv_v0_lo, pv_v0_hi = ld_shared_v2_u32(
                            pv_data_base + Int32(nxt_r0_imm)
                        )
                        pv_v8_lo, pv_v8_hi = ld_shared_v2_u32(
                            pv_data_base + Int32(nxt_r8_imm)
                        )
                        pv_sc0 = ld_shared_u32(
                            pv_sc_base + Int32(nxt_r0_imm + 256)
                        )
                        pv_sc8 = ld_shared_u32(
                            pv_sc_base + Int32(nxt_r8_imm + 256)
                        )
                else:
                    pair0, pair8 = _pv_pair08_to_bf16x2_sm120(
                        pv_p0,
                        pv_r0_sc[vc & 3],
                        pv_p8,
                        pv_r8_sc[vc & 3],
                        sc_sel_nv,
                        swa=False,
                    )
                if cutlass.const_expr(contig_pv and predeq_pv):
                    bpv0, bpv1 = pair0, pair8
                else:
                    peer0 = cute.arch.shuffle_sync_bfly(pair0, offset=4)
                    peer8 = cute.arch.shuffle_sync_bfly(pair8, offset=4)
                    bpv0 = byte_perm(pair0, peer0, pair_selector)
                    bpv1 = byte_perm(pair8, peer8, pair_selector)

                qfe, qfo = qk_factor_pairs[half]
                if cutlass.const_expr(q_sub == 0):
                    if cutlass.const_expr(qk_prmt):
                        bqk0, bqk1 = _qk_nvfp4_prmt_prescaled_sm120(
                            w0, w1, nv_qk_sel, qfe
                        )
                    else:
                        bqk0, bqk1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                            w0 >> tid_shift, w1 >> tid_shift, qfe, swa=False
                        )
                else:
                    if cutlass.const_expr(qk_prmt):
                        bqk0, bqk1 = _qk_nvfp4_prmt_prescaled_sm120(
                            w2, w3, nv_qk_sel, qfo
                        )
                    else:
                        bqk0, bqk1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                            w2 >> tid_shift, w3 >> tid_shift, qfo, swa=False
                        )
                    if cutlass.const_expr(q_quad + 1 < 16):
                        w0, w1, w2, w3 = ld_shared_v4_u32(
                            qk_row_addr + Int32((q_quad + 1) * 16)
                        )

                aq_byte = a_row * Int32(q_nope_bf16_stride * 2) + (
                    Int32(j * 16) + a_col
                ) * Int32(2)
                aq00, aq01, aq02, aq03 = ldmatrix_m8n8x4_b16(
                    q_nope_bf16_g0_addr + aq_byte
                )
                if cutlass.const_expr(n_hg == 2):
                    aq10, aq11, aq12, aq13 = ldmatrix_m8n8x4_b16(
                        q_nope_bf16_g1_addr + aq_byte
                    )

                (
                    acc0[vc][0],
                    acc0[vc][1],
                    acc0[vc][2],
                    acc0[vc][3],
                ) = mma_m16n8k16_f32_bf16(
                    acc0[vc][0],
                    acc0[vc][1],
                    acc0[vc][2],
                    acc0[vc][3],
                    ap00,
                    ap01,
                    ap02,
                    ap03,
                    bpv0,
                    bpv1,
                )
                q00, q01, q02, q03 = mma_m16n8k16_f32_bf16(
                    q00, q01, q02, q03, aq00, aq01, aq02, aq03, bqk0, bqk1
                )
                if cutlass.const_expr(n_hg == 2):
                    (
                        acc1[vc][0],
                        acc1[vc][1],
                        acc1[vc][2],
                        acc1[vc][3],
                    ) = mma_m16n8k16_f32_bf16(
                        acc1[vc][0],
                        acc1[vc][1],
                        acc1[vc][2],
                        acc1[vc][3],
                        ap10,
                        ap11,
                        ap12,
                        ap13,
                        bpv0,
                        bpv1,
                    )
                    q10, q11, q12, q13 = mma_m16n8k16_f32_bf16(
                        q10, q11, q12, q13, aq10, aq11, aq12, aq13, bqk0, bqk1
                    )

                if cutlass.const_expr(not contig_pv and j + 1 < 32):
                    pv_p0, pv_p8 = pv_p0_n, pv_p8_n

            for at in cutlass.range_constexpr(n_acc_tiles):
                acc0_frag[at * 4 + 0] = acc0[at][0]
                acc0_frag[at * 4 + 1] = acc0[at][1]
                acc0_frag[at * 4 + 2] = acc0[at][2]
                acc0_frag[at * 4 + 3] = acc0[at][3]
            qk0_frag[0], qk0_frag[1], qk0_frag[2], qk0_frag[3] = (
                q00,
                q01,
                q02,
                q03,
            )
            if cutlass.const_expr(n_hg == 2):
                for at in cutlass.range_constexpr(n_acc_tiles):
                    acc1_frag[at * 4 + 0] = acc1[at][0]
                    acc1_frag[at * 4 + 1] = acc1[at][1]
                    acc1_frag[at * 4 + 2] = acc1[at][2]
                    acc1_frag[at * 4 + 3] = acc1[at][3]
                qk1_frag[0], qk1_frag[1], qk1_frag[2], qk1_frag[3] = (
                    q10,
                    q11,
                    q12,
                    q13,
                )
        else:
            acc0_fb = [
                [
                    acc0_frag[at * 4 + 0],
                    acc0_frag[at * 4 + 1],
                    acc0_frag[at * 4 + 2],
                    acc0_frag[at * 4 + 3],
                ]
                for at in range(n_acc_tiles)
            ]
            acc1_fb = [
                [
                    acc1_frag[at * 4 + 0],
                    acc1_frag[at * 4 + 1],
                    acc1_frag[at * 4 + 2],
                    acc1_frag[at * 4 + 3],
                ]
                for at in range(n_acc_tiles)
            ]
            acc0_fb, acc1_fb = s6_xv_dsv41_source_mg2(
                acc0_fb,
                acc1_fb,
                sm_p_g0_addr,
                sm_p_g1_addr,
                kv_cur_addr,
                warp_id,
                lane,
                n_v_chunks=n_v_chunks,
                v_chunk=quant_tile,
                bi=bi,
                n_warps=n_warps,
                nt_per_warp_xv=nt_per_warp_xv,
                sm_p_stride=sm_p_stride,
                swa=False,
                n_hg=n_hg,
                ks_start=0,
                ks_end=4,
                contig_pv=contig_pv,
                predeq_pv=predeq_pv,
                predeq_lop3=predeq_lop3,
                nvfp4_b2=nvfp4_b2,
                use_idx_u64_mask=use_idx_u64_mask,
                idx_mask_addr=idx_mask_cur_addr,
            )
            qk0_fb = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
            qk1_fb = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
            qk0_fb, qk1_fb, valid_ballot_qk = s1_qk_dsv41_source_mg2(
                qk0_fb,
                qk1_fb,
                q_nope_bf16_g0_addr,
                q_nope_bf16_g1_addr,
                kv_nxt_addr,
                warp_first_cand,
                lane,
                num_scales=num_scales,
                quant_tile=quant_tile,
                q_nope_bf16_stride=q_nope_bf16_stride,
                swa=False,
                n_hg=n_hg,
                qk_prmt=qk_prmt,
                use_idx_u64_mask=use_idx_u64_mask,
                idx_mask_addr=idx_mask_nxt_addr,
            )
            for at in cutlass.range_constexpr(n_acc_tiles):
                acc0_frag[at * 4 + 0] = acc0_fb[at][0]
                acc0_frag[at * 4 + 1] = acc0_fb[at][1]
                acc0_frag[at * 4 + 2] = acc0_fb[at][2]
                acc0_frag[at * 4 + 3] = acc0_fb[at][3]
            qk0_frag[0] = qk0_fb[0]
            qk0_frag[1] = qk0_fb[1]
            qk0_frag[2] = qk0_fb[2]
            qk0_frag[3] = qk0_fb[3]
            if cutlass.const_expr(n_hg == 2):
                for at in cutlass.range_constexpr(n_acc_tiles):
                    acc1_frag[at * 4 + 0] = acc1_fb[at][0]
                    acc1_frag[at * 4 + 1] = acc1_fb[at][1]
                    acc1_frag[at * 4 + 2] = acc1_fb[at][2]
                    acc1_frag[at * 4 + 3] = acc1_fb[at][3]
                qk1_frag[0] = qk1_fb[0]
                qk1_frag[1] = qk1_fb[1]
                qk1_frag[2] = qk1_fb[2]
                qk1_frag[3] = qk1_fb[3]

        return valid_ballot_qk

    # Phase 1: run ks_pv = 0..1 of PV(t) BEFORE waiting on tile t+1.
    acc0_p1 = [
        [
            acc0_frag[at * 4 + 0],
            acc0_frag[at * 4 + 1],
            acc0_frag[at * 4 + 2],
            acc0_frag[at * 4 + 3],
        ]
        for at in range(n_acc_tiles)
    ]
    acc1_p1 = [
        [
            acc1_frag[at * 4 + 0],
            acc1_frag[at * 4 + 1],
            acc1_frag[at * 4 + 2],
            acc1_frag[at * 4 + 3],
        ]
        for at in range(n_acc_tiles)
    ]
    acc0_p1, acc1_p1 = s6_xv_dsv41_source_mg2(
        acc0_p1,
        acc1_p1,
        sm_p_g0_addr,
        sm_p_g1_addr,
        kv_cur_addr,
        warp_id,
        lane,
        n_v_chunks=n_v_chunks,
        v_chunk=quant_tile,
        bi=bi,
        n_warps=n_warps,
        nt_per_warp_xv=nt_per_warp_xv,
        sm_p_stride=sm_p_stride,
        swa=False,
        n_hg=n_hg,
        ks_start=0,
        ks_end=2,
        contig_pv=contig_pv,
        predeq_pv=predeq_pv,
        predeq_lop3=predeq_lop3,
        nvfp4_b2=nvfp4_b2,
        use_idx_u64_mask=use_idx_u64_mask,
        idx_mask_addr=idx_mask_cur_addr,
    )
    for at in cutlass.range_constexpr(n_acc_tiles):
        acc0_frag[at * 4 + 0] = acc0_p1[at][0]
        acc0_frag[at * 4 + 1] = acc0_p1[at][1]
        acc0_frag[at * 4 + 2] = acc0_p1[at][2]
        acc0_frag[at * 4 + 3] = acc0_p1[at][3]
    if cutlass.const_expr(n_hg == 2):
        for at in cutlass.range_constexpr(n_acc_tiles):
            acc1_frag[at * 4 + 0] = acc1_p1[at][0]
            acc1_frag[at * 4 + 1] = acc1_p1[at][1]
            acc1_frag[at * 4 + 2] = acc1_p1[at][2]
            acc1_frag[at * 4 + 3] = acc1_p1[at][3]

    # Wait for tile t+1's async bulk gather after half of PV(t) has executed.
    cute.arch.mbarrier_wait(nxt_full_mbar_ptr, phase=nxt_phase)

    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    entry_parity = gid & Int32(1)
    pair_selector = Int32(0x5410)
    if entry_parity != Int32(0):
        pair_selector = Int32(0x3276)
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)

    base_ent = tid * Int32(2) + entry_parity
    pv_row0_base = kv_cur_addr + base_ent * Int32(kv_row_stride)
    qk_row_addr = kv_nxt_addr + (warp_first_cand + gid) * Int32(kv_row_stride)

    if cutlass.const_expr(use_idx_u64_mask):
        cur_hi = ld_shared_u32(idx_mask_cur_addr + Int32(4))
        all_valid_pv2 = cur_hi == Uint32(0xFFFFFFFF)
        nxt_word = ld_shared_u32(
            idx_mask_nxt_addr + ((warp_first_cand >> Int32(5)) * Int32(4))
        )
        nxt_mask8 = (
            nxt_word >> (warp_first_cand & Int32(31)).to(Uint32)
        ) & Uint32(0xFF)
        all_valid_qk = nxt_mask8 == Uint32(0xFF)
        valid_ballot_qk = Int32(-1)
    else:
        valid_mask_pv2 = Uint32(0)
        for ks_off in cutlass.range_constexpr(2):
            ks_t = 2 + ks_off
            t0 = ld_shared_u32(
                pv_row0_base + Int32(ks_t * 16 * kv_row_stride + tag_off)
            )
            t8 = ld_shared_u32(
                pv_row0_base + Int32((ks_t * 16 + 8) * kv_row_stride + tag_off)
            )
            if t0 == expected_tag:
                valid_mask_pv2 = valid_mask_pv2 | Uint32(1 << (ks_off * 2))
            if t8 == expected_tag:
                valid_mask_pv2 = valid_mask_pv2 | Uint32(1 << (ks_off * 2 + 1))

        all_valid_pv2 = cute.arch.vote_all_sync(valid_mask_pv2 == Uint32(0x0F))

        valid_qk = ld_shared_u32(qk_row_addr + Int32(tag_off)) == expected_tag
        valid_ballot_qk = cute.arch.vote_ballot_sync(Boolean(valid_qk))
        all_valid_qk = valid_ballot_qk == Uint32(0xFFFFFFFF)

    if all_valid_pv2 and all_valid_qk:
        acc0 = [
            [
                acc0_frag[at * 4 + 0],
                acc0_frag[at * 4 + 1],
                acc0_frag[at * 4 + 2],
                acc0_frag[at * 4 + 3],
            ]
            for at in range(n_acc_tiles)
        ]
        acc1 = [
            [
                acc1_frag[at * 4 + 0],
                acc1_frag[at * 4 + 1],
                acc1_frag[at * 4 + 2],
                acc1_frag[at * 4 + 3],
            ]
            for at in range(n_acc_tiles)
        ]
        q00, q01, q02, q03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        q10, q11, q12, q13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

        tid_shift = (tid * Int32(8)).to(Uint32)
        nv_qk_sel = tid | ((tid + Int32(4)) << Int32(8))

        sw0, sw1, sw2, sw3 = ld_shared_v4_u32(qk_row_addr + Int32(256))
        sw4, sw5, sw6, sw7 = ld_shared_v4_u32(qk_row_addr + Int32(272))
        sc_words = (sw0, sw1, sw2, sw3, sw4, sw5, sw6, sw7)

        if cutlass.const_expr(contig_pv):
            pv_q = gid >> Int32(1)
            pv_sc_merge_sel = Int32(0x5140 if entry_parity == Int32(0) else 0x1504)
            pv_data_base = pv_row0_base + warp_id * Int32(32) + pv_q * Int32(8)
            pv_sc_base = pv_row0_base + warp_id * Int32(4)
            pv_sc_sel = pv_q | ((pv_q + Int32(4)) << Int32(4))
            # Prefetch ks_pv=2 (all 8 vc steps in 2 LDS.64 + 2 LDS.32) + QK LDS.128(0).
            pv_v0_lo, pv_v0_hi = ld_shared_v2_u32(
                pv_data_base + Int32(32 * kv_row_stride)
            )
            pv_v8_lo, pv_v8_hi = ld_shared_v2_u32(
                pv_data_base + Int32(40 * kv_row_stride)
            )
            pv_sc0 = ld_shared_u32(pv_sc_base + Int32(32 * kv_row_stride + 256))
            pv_sc8 = ld_shared_u32(pv_sc_base + Int32(40 * kv_row_stride + 256))
        else:
            pv_data_base = pv_row0_base + warp_id * Int32(4) + (gid >> Int32(1))
            w_sc = warp_id >> Int32(1)
            sc_sel_nv = w_sc | ((w_sc + Int32(4)) << Int32(4))
            # Prefetch step 0: PV data (ks_pv=2, vc=0) + QK LDS.128(blk=0, half=0).
            pv_p0 = ld_shared_u8_offset(pv_data_base, 32 * kv_row_stride)
            pv_p8 = ld_shared_u8_offset(pv_data_base, 40 * kv_row_stride)
        w0, w1, w2, w3 = ld_shared_v4_u32(qk_row_addr)

        for i in cutlass.range_constexpr(16):
            ks_pv = 2 + (i >> 3)
            vc_step = i & 7
            vc = (
                (0, 2, 1, 3, 4, 6, 5, 7)[vc_step]
                if cutlass.const_expr(nvfp4_b2 and contig_pv and predeq_pv)
                else vc_step
            )
            blk = i >> 1
            half = i & 1

            if cutlass.const_expr(vc_step == 0):
                ap_byte = (
                    a_row * Int32(p_stride) + (Int32(ks_pv * 16) + a_col)
                ) * Int32(2)
                ap00, ap01, ap02, ap03 = ldmatrix_m8n8x4_b16(sm_p_g0_addr + ap_byte)
                if cutlass.const_expr(n_hg == 2):
                    ap10, ap11, ap12, ap13 = ldmatrix_m8n8x4_b16(sm_p_g1_addr + ap_byte)
                if cutlass.const_expr(contig_pv):
                    if cutlass.const_expr(predeq_pv):
                        pv_f0, pv_f8 = _predeq_swap_scales08_sm120(
                            pv_sc0, pv_sc8, pv_sc_sel, pv_sc_merge_sel, swa=False
                        )
                        (
                            pv_v0_lo,
                            pv_v0_hi,
                            pv_v8_lo,
                            pv_v8_hi,
                        ) = _predeq_swap_nvfp4_words_sm120(
                            pv_v0_lo,
                            pv_v0_hi,
                            pv_v8_lo,
                            pv_v8_hi,
                            entry_parity,
                            predeq_lop3=predeq_lop3,
                        )
                    else:
                        pv_f0, pv_f8 = _unpack_pv_scale08_sm120(
                            pv_sc0, pv_sc8, pv_sc_sel, swa=False
                        )

            if cutlass.const_expr(not contig_pv and (vc == 0 or vc == 4)):
                r0_sc_off = ks_pv * 16 * kv_row_stride + 256 + vc * 4
                r8_sc_off = (ks_pv * 16 + 8) * kv_row_stride + 256 + vc * 4
                pvs0_0, pvs0_1, pvs0_2, pvs0_3 = ld_shared_v4_u32(
                    pv_row0_base + Int32(r0_sc_off)
                )
                pvs8_0, pvs8_1, pvs8_2, pvs8_3 = ld_shared_v4_u32(
                    pv_row0_base + Int32(r8_sc_off)
                )
                pv_r0_sc = (pvs0_0, pvs0_1, pvs0_2, pvs0_3)
                pv_r8_sc = (pvs8_0, pvs8_1, pvs8_2, pvs8_3)

            if cutlass.const_expr(half == 0):
                qf0, qf1, qf2, qf3 = _unpack_dsv41_scales_4x_sm120(
                    sc_words[blk], swa=False
                )
                qk_factor_pairs = ((qf0, qf1), (qf2, qf3))

            if cutlass.const_expr(i + 1 < 16):
                if cutlass.const_expr(not contig_pv):
                    n_ks_pv = 2 + ((i + 1) >> 3)
                    n_vc = (i + 1) & 7
                    nr0_imm = n_ks_pv * 16 * kv_row_stride
                    nr8_imm = (n_ks_pv * 16 + 8) * kv_row_stride
                    nd_imm = n_vc * (quant_tile // 2)
                    pv_p0_n = ld_shared_u8_offset(pv_data_base, nr0_imm + nd_imm)
                    pv_p8_n = ld_shared_u8_offset(pv_data_base, nr8_imm + nd_imm)
                w0_n, w1_n, w2_n, w3_n = ld_shared_v4_u32(
                    qk_row_addr + Int32((i + 1) * 16)
                )

            # PV(t) step i + first QK(t+1) k-step (2*i)
            if cutlass.const_expr(contig_pv):
                if cutlass.const_expr(nvfp4_b2 and predeq_pv):
                    if cutlass.const_expr(vc_step == 2):
                        pv_v0_lo = pv_v0_lo >> Uint32(8)
                        pv_v8_lo = pv_v8_lo >> Uint32(8)
                    elif cutlass.const_expr(vc_step == 6):
                        pv_v0_hi = pv_v0_hi >> Uint32(8)
                        pv_v8_hi = pv_v8_hi >> Uint32(8)
                    pw0 = pv_v0_lo if cutlass.const_expr(vc_step < 4) else pv_v0_hi
                    pw8 = pv_v8_lo if cutlass.const_expr(vc_step < 4) else pv_v8_hi
                    pair0, pair8 = _pv_pair08_prescaled_nvfp4_b_sm120(
                        pw0, pw8, pv_f0, pv_f8, b2=((vc_step & 1) != 0)
                    )
                else:
                    pw0 = pv_v0_lo if cutlass.const_expr(vc < 4) else pv_v0_hi
                    pw8 = pv_v8_lo if cutlass.const_expr(vc < 4) else pv_v8_hi
                    sh = (vc & 3) * 8
                    pv_p0_c = pw0 if cutlass.const_expr(sh == 0) else (pw0 >> Uint32(sh))
                    pv_p8_c = pw8 if cutlass.const_expr(sh == 0) else (pw8 >> Uint32(sh))
                    pair0, pair8 = _pv_pair08_prescaled_sm120(
                        pv_p0_c, pv_p8_c, pv_f0, pv_f8, swa=False
                    )
                if cutlass.const_expr(i == 7):
                    # All ks_pv=2 data & scales consumed; prefetch ks_pv=3 in-place (0 extra regs).
                    pv_v0_lo, pv_v0_hi = ld_shared_v2_u32(
                        pv_data_base + Int32(48 * kv_row_stride)
                    )
                    pv_v8_lo, pv_v8_hi = ld_shared_v2_u32(
                        pv_data_base + Int32(56 * kv_row_stride)
                    )
                    pv_sc0 = ld_shared_u32(
                        pv_sc_base + Int32(48 * kv_row_stride + 256)
                    )
                    pv_sc8 = ld_shared_u32(
                        pv_sc_base + Int32(56 * kv_row_stride + 256)
                    )
            else:
                pair0, pair8 = _pv_pair08_to_bf16x2_sm120(
                    pv_p0,
                    pv_r0_sc[vc & 3],
                    pv_p8,
                    pv_r8_sc[vc & 3],
                    sc_sel_nv,
                    swa=False,
                )
            if cutlass.const_expr(contig_pv and predeq_pv):
                bpv0, bpv1 = pair0, pair8
            else:
                peer0 = cute.arch.shuffle_sync_bfly(pair0, offset=4)
                peer8 = cute.arch.shuffle_sync_bfly(pair8, offset=4)
                bpv0 = byte_perm(pair0, peer0, pair_selector)
                bpv1 = byte_perm(pair8, peer8, pair_selector)

            qfe, qfo = qk_factor_pairs[half]
            if cutlass.const_expr(qk_prmt):
                bqk0, bqk1 = _qk_nvfp4_prmt_prescaled_sm120(
                    w0, w1, nv_qk_sel, qfe
                )
            else:
                bqk0, bqk1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                    w0 >> tid_shift, w1 >> tid_shift, qfe, swa=False
                )
            aq_byte0 = a_row * Int32(q_nope_bf16_stride * 2) + (
                Int32(i * 32) + a_col
            ) * Int32(2)
            aq00, aq01, aq02, aq03 = ldmatrix_m8n8x4_b16(q_nope_bf16_g0_addr + aq_byte0)

            (
                acc0[vc][0],
                acc0[vc][1],
                acc0[vc][2],
                acc0[vc][3],
            ) = mma_m16n8k16_f32_bf16(
                acc0[vc][0],
                acc0[vc][1],
                acc0[vc][2],
                acc0[vc][3],
                ap00,
                ap01,
                ap02,
                ap03,
                bpv0,
                bpv1,
            )
            q00, q01, q02, q03 = mma_m16n8k16_f32_bf16(
                q00, q01, q02, q03, aq00, aq01, aq02, aq03, bqk0, bqk1
            )
            if cutlass.const_expr(n_hg == 2):
                aq10, aq11, aq12, aq13 = ldmatrix_m8n8x4_b16(
                    q_nope_bf16_g1_addr + aq_byte0
                )
                (
                    acc1[vc][0],
                    acc1[vc][1],
                    acc1[vc][2],
                    acc1[vc][3],
                ) = mma_m16n8k16_f32_bf16(
                    acc1[vc][0],
                    acc1[vc][1],
                    acc1[vc][2],
                    acc1[vc][3],
                    ap10,
                    ap11,
                    ap12,
                    ap13,
                    bpv0,
                    bpv1,
                )
                q10, q11, q12, q13 = mma_m16n8k16_f32_bf16(
                    q10, q11, q12, q13, aq10, aq11, aq12, aq13, bqk0, bqk1
                )

            # Second QK(t+1) k-step (2*i + 1) from the same LDS.128 quad
            if cutlass.const_expr(qk_prmt):
                bqk0, bqk1 = _qk_nvfp4_prmt_prescaled_sm120(
                    w2, w3, nv_qk_sel, qfo
                )
            else:
                bqk0, bqk1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                    w2 >> tid_shift, w3 >> tid_shift, qfo, swa=False
                )
            aq_byte1 = a_row * Int32(q_nope_bf16_stride * 2) + (
                Int32(i * 32 + 16) + a_col
            ) * Int32(2)
            aq00, aq01, aq02, aq03 = ldmatrix_m8n8x4_b16(q_nope_bf16_g0_addr + aq_byte1)
            q00, q01, q02, q03 = mma_m16n8k16_f32_bf16(
                q00, q01, q02, q03, aq00, aq01, aq02, aq03, bqk0, bqk1
            )
            if cutlass.const_expr(n_hg == 2):
                aq10, aq11, aq12, aq13 = ldmatrix_m8n8x4_b16(
                    q_nope_bf16_g1_addr + aq_byte1
                )
                q10, q11, q12, q13 = mma_m16n8k16_f32_bf16(
                    q10, q11, q12, q13, aq10, aq11, aq12, aq13, bqk0, bqk1
                )

            if cutlass.const_expr(i + 1 < 16):
                if cutlass.const_expr(not contig_pv):
                    pv_p0, pv_p8 = pv_p0_n, pv_p8_n
                w0, w1, w2, w3 = w0_n, w1_n, w2_n, w3_n

        for at in cutlass.range_constexpr(n_acc_tiles):
            acc0_frag[at * 4 + 0] = acc0[at][0]
            acc0_frag[at * 4 + 1] = acc0[at][1]
            acc0_frag[at * 4 + 2] = acc0[at][2]
            acc0_frag[at * 4 + 3] = acc0[at][3]
        qk0_frag[0], qk0_frag[1], qk0_frag[2], qk0_frag[3] = q00, q01, q02, q03
        if cutlass.const_expr(n_hg == 2):
            for at in cutlass.range_constexpr(n_acc_tiles):
                acc1_frag[at * 4 + 0] = acc1[at][0]
                acc1_frag[at * 4 + 1] = acc1[at][1]
                acc1_frag[at * 4 + 2] = acc1[at][2]
                acc1_frag[at * 4 + 3] = acc1[at][3]
            qk1_frag[0], qk1_frag[1], qk1_frag[2], qk1_frag[3] = q10, q11, q12, q13
    else:
        acc0_fb = [
            [
                acc0_frag[at * 4 + 0],
                acc0_frag[at * 4 + 1],
                acc0_frag[at * 4 + 2],
                acc0_frag[at * 4 + 3],
            ]
            for at in range(n_acc_tiles)
        ]
        acc1_fb = [
            [
                acc1_frag[at * 4 + 0],
                acc1_frag[at * 4 + 1],
                acc1_frag[at * 4 + 2],
                acc1_frag[at * 4 + 3],
            ]
            for at in range(n_acc_tiles)
        ]
        acc0_fb, acc1_fb = s6_xv_dsv41_source_mg2(
            acc0_fb,
            acc1_fb,
            sm_p_g0_addr,
            sm_p_g1_addr,
            kv_cur_addr,
            warp_id,
            lane,
            n_v_chunks=n_v_chunks,
            v_chunk=quant_tile,
            bi=bi,
            n_warps=n_warps,
            nt_per_warp_xv=nt_per_warp_xv,
            sm_p_stride=sm_p_stride,
            swa=False,
            n_hg=n_hg,
            ks_start=2,
            ks_end=4,
            contig_pv=contig_pv,
            predeq_pv=predeq_pv,
            predeq_lop3=predeq_lop3,
            nvfp4_b2=nvfp4_b2,
            use_idx_u64_mask=use_idx_u64_mask,
            idx_mask_addr=idx_mask_cur_addr,
        )
        qk0_fb = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
        qk1_fb = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
        qk0_fb, qk1_fb, valid_ballot_qk = s1_qk_dsv41_source_mg2(
            qk0_fb,
            qk1_fb,
            q_nope_bf16_g0_addr,
            q_nope_bf16_g1_addr,
            kv_nxt_addr,
            warp_first_cand,
            lane,
            num_scales=num_scales,
            quant_tile=quant_tile,
            q_nope_bf16_stride=q_nope_bf16_stride,
            swa=False,
            n_hg=n_hg,
            qk_prmt=qk_prmt,
            use_idx_u64_mask=use_idx_u64_mask,
            idx_mask_addr=idx_mask_nxt_addr,
        )
        for at in cutlass.range_constexpr(n_acc_tiles):
            acc0_frag[at * 4 + 0] = acc0_fb[at][0]
            acc0_frag[at * 4 + 1] = acc0_fb[at][1]
            acc0_frag[at * 4 + 2] = acc0_fb[at][2]
            acc0_frag[at * 4 + 3] = acc0_fb[at][3]
        qk0_frag[0] = qk0_fb[0]
        qk0_frag[1] = qk0_fb[1]
        qk0_frag[2] = qk0_fb[2]
        qk0_frag[3] = qk0_fb[3]
        if cutlass.const_expr(n_hg == 2):
            for at in cutlass.range_constexpr(n_acc_tiles):
                acc1_frag[at * 4 + 0] = acc1_fb[at][0]
                acc1_frag[at * 4 + 1] = acc1_fb[at][1]
                acc1_frag[at * 4 + 2] = acc1_fb[at][2]
                acc1_frag[at * 4 + 3] = acc1_fb[at][3]
            qk1_frag[0] = qk1_fb[0]
            qk1_frag[1] = qk1_fb[1]
            qk1_frag[2] = qk1_fb[2]
            qk1_frag[3] = qk1_fb[3]

    return valid_ballot_qk


@cute.jit
def s6_s1_pv_qk_interleaved_swa_mg2(
    acc0_frag: cute.Tensor,
    acc1_frag: cute.Tensor,
    qk0_frag: cute.Tensor,
    qk1_frag: cute.Tensor,
    sm_p_g0_addr: Int32,
    sm_p_g1_addr: Int32,
    q_nope_bf16_g0_addr: Int32,
    q_nope_bf16_g1_addr: Int32,
    kv_cur_addr: Int32,
    kv_nxt_addr: Int32,
    nxt_full_mbar_ptr,
    nxt_phase: Int32,
    warp_first_cand: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    num_scales: cutlass.Constexpr,
    quant_tile: cutlass.Constexpr,
    n_v_chunks: cutlass.Constexpr,
    nt_per_warp_xv: cutlass.Constexpr,
    n_acc_tiles: cutlass.Constexpr,
    bi: cutlass.Constexpr,
    n_warps: cutlass.Constexpr,
    q_nope_bf16_stride: cutlass.Constexpr,
    sm_p_stride: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    contig_pv: cutlass.Constexpr = False,
    predeq_pv: cutlass.Constexpr = False,
):
    """Fused register-recycled PV(t) + QK(t+1) for DSV4.1 SWA MXFP8 tiles.

    Runs the first half of PV(t) (``ks_pv = 0..1``) before waiting on SWA tile
    ``t+1``, then reclaims ``qk0_frag``/``qk1_frag`` and interleaves the remaining
    16 PV(t) steps (``ks_pv = 2..3``, ``vc = 0..7``) with 32 QK(t+1) k-steps
    (16 pairs of 16-byte LDS.128 MXFP8 loads, sharing one UE8M0 scale per pair).
    """
    kv_row_stride = cutlass.const_expr(544)
    tag_off = cutlass.const_expr(528)
    expected_tag = Uint32(1)
    p_stride = cutlass.const_expr(sm_p_stride if sm_p_stride else bi)

    # Phase 1: run ks_pv = 0..1 of PV(t) BEFORE waiting on SWA tile t+1.
    acc0_p1 = [
        [
            acc0_frag[at * 4 + 0],
            acc0_frag[at * 4 + 1],
            acc0_frag[at * 4 + 2],
            acc0_frag[at * 4 + 3],
        ]
        for at in range(n_acc_tiles)
    ]
    acc1_p1 = [
        [
            acc1_frag[at * 4 + 0],
            acc1_frag[at * 4 + 1],
            acc1_frag[at * 4 + 2],
            acc1_frag[at * 4 + 3],
        ]
        for at in range(n_acc_tiles)
    ]
    acc0_p1, acc1_p1 = s6_xv_dsv41_source_mg2(
        acc0_p1,
        acc1_p1,
        sm_p_g0_addr,
        sm_p_g1_addr,
        kv_cur_addr,
        warp_id,
        lane,
        n_v_chunks=n_v_chunks,
        v_chunk=quant_tile,
        bi=bi,
        n_warps=n_warps,
        nt_per_warp_xv=nt_per_warp_xv,
        sm_p_stride=sm_p_stride,
        swa=True,
        n_hg=n_hg,
        ks_start=0,
        ks_end=2,
        contig_pv=contig_pv,
        predeq_pv=predeq_pv,
    )
    for at in cutlass.range_constexpr(n_acc_tiles):
        acc0_frag[at * 4 + 0] = acc0_p1[at][0]
        acc0_frag[at * 4 + 1] = acc0_p1[at][1]
        acc0_frag[at * 4 + 2] = acc0_p1[at][2]
        acc0_frag[at * 4 + 3] = acc0_p1[at][3]
    if cutlass.const_expr(n_hg == 2):
        for at in cutlass.range_constexpr(n_acc_tiles):
            acc1_frag[at * 4 + 0] = acc1_p1[at][0]
            acc1_frag[at * 4 + 1] = acc1_p1[at][1]
            acc1_frag[at * 4 + 2] = acc1_p1[at][2]
            acc1_frag[at * 4 + 3] = acc1_p1[at][3]

    # Wait for SWA tile t+1's async bulk gather after half of PV(t) has executed.
    cute.arch.mbarrier_wait(nxt_full_mbar_ptr, phase=nxt_phase)

    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    entry_parity = gid & Int32(1)
    pair_selector = Int32(0x5410)
    if entry_parity != Int32(0):
        pair_selector = Int32(0x3276)
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)

    base_ent = tid * Int32(2) + entry_parity
    pv_row0_base = kv_cur_addr + base_ent * Int32(kv_row_stride)

    valid_mask_pv2 = Uint32(0)
    for ks_off in cutlass.range_constexpr(2):
        ks_t = 2 + ks_off
        t0 = ld_shared_u32(pv_row0_base + Int32(ks_t * 16 * kv_row_stride + tag_off))
        t8 = ld_shared_u32(
            pv_row0_base + Int32((ks_t * 16 + 8) * kv_row_stride + tag_off)
        )
        if t0 == expected_tag:
            valid_mask_pv2 = valid_mask_pv2 | Uint32(1 << (ks_off * 2))
        if t8 == expected_tag:
            valid_mask_pv2 = valid_mask_pv2 | Uint32(1 << (ks_off * 2 + 1))

    all_valid_pv2 = cute.arch.vote_all_sync(valid_mask_pv2 == Uint32(0x0F))

    qk_row_addr = kv_nxt_addr + (warp_first_cand + gid) * Int32(kv_row_stride)
    valid_qk = ld_shared_u32(qk_row_addr + Int32(tag_off)) == expected_tag
    valid_ballot_qk = cute.arch.vote_ballot_sync(Boolean(valid_qk))
    all_valid_qk = valid_ballot_qk == Uint32(0xFFFFFFFF)

    if all_valid_pv2 and all_valid_qk:
        acc0 = [
            [
                acc0_frag[at * 4 + 0],
                acc0_frag[at * 4 + 1],
                acc0_frag[at * 4 + 2],
                acc0_frag[at * 4 + 3],
            ]
            for at in range(n_acc_tiles)
        ]
        acc1 = [
            [
                acc1_frag[at * 4 + 0],
                acc1_frag[at * 4 + 1],
                acc1_frag[at * 4 + 2],
                acc1_frag[at * 4 + 3],
            ]
            for at in range(n_acc_tiles)
        ]
        q00, q01, q02, q03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        q10, q11, q12, q13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

        sw0, sw1, sw2, sw3 = ld_shared_v4_u32(qk_row_addr + Int32(512))
        sc_words = (sw0, sw1, sw2, sw3)
        tid_pair = (tid & Int32(2)) != Int32(0)
        tid_hi_shift = ((tid & Int32(1)) * Int32(16)).to(Uint32)

        if cutlass.const_expr(contig_pv):
            pv_q = gid >> Int32(1)
            pv_sc_merge_sel = Int32(0x5140 if entry_parity == Int32(0) else 0x1504)
            pv_swa_perm_sel = Int32(0x6240 if entry_parity == Int32(0) else 0x3715)
            pv_data_base = pv_row0_base + warp_id * Int32(64) + pv_q * Int32(16)
            pv_sc_base = pv_row0_base + warp_id * Int32(2)
            pv_sc_q = gid >> Int32(2)
            pv_sc_sel = pv_sc_q | ((pv_sc_q + Int32(4)) << Int32(4))
            # Prefetch ks_pv=2 (all 8 vc steps in 2 LDS.128 + 2 LDS.U16) + QK LDS.128(0).
            pv_v0_0, pv_v0_1, pv_v0_2, pv_v0_3 = ld_shared_v4_u32(
                pv_data_base + Int32(32 * kv_row_stride)
            )
            pv_v8_0, pv_v8_1, pv_v8_2, pv_v8_3 = ld_shared_v4_u32(
                pv_data_base + Int32(40 * kv_row_stride)
            )
            pv_sc0 = Uint32(ld_shared_u16_offset(pv_sc_base, 32 * kv_row_stride + 512))
            pv_sc8 = Uint32(ld_shared_u16_offset(pv_sc_base, 40 * kv_row_stride + 512))
        else:
            pv_data_base = pv_row0_base + warp_id * Int32(8) + (gid & ~Int32(1))
            w_sc = warp_id >> Int32(2)
            sc_sel_even = w_sc | ((w_sc + Int32(4)) << Int32(4))
            sc_sel_odd = (w_sc + Int32(2)) | ((w_sc + Int32(6)) << Int32(4))
            # Prefetch step 0: PV data (ks_pv=2, vc=0) + QK LDS.128 (gstep=0).
            pv_p0 = ld_shared_u16_offset(pv_data_base, 32 * kv_row_stride)
            pv_p8 = ld_shared_u16_offset(pv_data_base, 40 * kv_row_stride)
        w0, w1, w2, w3 = ld_shared_v4_u32(qk_row_addr)

        for i in cutlass.range_constexpr(16):
            ks_pv = 2 + (i >> 3)
            vc = i & 7
            sw_idx = i >> 2
            sc_slot = i & 3

            if cutlass.const_expr(vc == 0):
                ap_byte = (
                    a_row * Int32(p_stride) + (Int32(ks_pv * 16) + a_col)
                ) * Int32(2)
                ap00, ap01, ap02, ap03 = ldmatrix_m8n8x4_b16(sm_p_g0_addr + ap_byte)
                if cutlass.const_expr(n_hg == 2):
                    ap10, ap11, ap12, ap13 = ldmatrix_m8n8x4_b16(sm_p_g1_addr + ap_byte)
                if cutlass.const_expr(contig_pv):
                    if cutlass.const_expr(predeq_pv):
                        pv_f0, pv_f8 = _predeq_swap_scales08_sm120(
                            pv_sc0, pv_sc8, pv_sc_sel, pv_sc_merge_sel, swa=True
                        )
                        (
                            pv_v0_0,
                            pv_v0_1,
                            pv_v0_2,
                            pv_v0_3,
                            pv_v8_0,
                            pv_v8_1,
                            pv_v8_2,
                            pv_v8_3,
                        ) = _predeq_swap_swa_words_sm120(
                            pv_v0_0,
                            pv_v0_1,
                            pv_v0_2,
                            pv_v0_3,
                            pv_v8_0,
                            pv_v8_1,
                            pv_v8_2,
                            pv_v8_3,
                            pv_swa_perm_sel,
                        )
                    else:
                        pv_f0, pv_f8 = _unpack_pv_scale08_sm120(
                            pv_sc0, pv_sc8, pv_sc_sel, swa=True
                        )
                else:
                    r0_sc_off = ks_pv * 16 * kv_row_stride + 512
                    r8_sc_off = (ks_pv * 16 + 8) * kv_row_stride + 512
                    pvs0_0, pvs0_1, pvs0_2, pvs0_3 = ld_shared_v4_u32(
                        pv_row0_base + Int32(r0_sc_off)
                    )
                    pvs8_0, pvs8_1, pvs8_2, pvs8_3 = ld_shared_v4_u32(
                        pv_row0_base + Int32(r8_sc_off)
                    )
                    pv_r0_sc = (pvs0_0, pvs0_1, pvs0_2, pvs0_3)
                    pv_r8_sc = (pvs8_0, pvs8_1, pvs8_2, pvs8_3)

            if cutlass.const_expr(sc_slot == 0):
                qf0, qf1, qf2, qf3 = _unpack_dsv41_scales_4x_sm120(
                    sc_words[sw_idx], swa=True
                )
                qk_factors = (qf0, qf1, qf2, qf3)

            w0_1, w1_1, w2_1, w3_1 = ld_shared_v4_u32(
                qk_row_addr + Int32((i * 2 + 1) * 16)
            )
            if cutlass.const_expr(not contig_pv and i + 1 < 16):
                n_ks_pv = 2 + ((i + 1) >> 3)
                n_vc = (i + 1) & 7
                nr0_imm = n_ks_pv * 16 * kv_row_stride
                nr8_imm = (n_ks_pv * 16 + 8) * kv_row_stride
                nd_imm = n_vc * quant_tile
                pv_p0_n = ld_shared_u16_offset(pv_data_base, nr0_imm + nd_imm)
                pv_p8_n = ld_shared_u16_offset(pv_data_base, nr8_imm + nd_imm)

            # PV(t) step i + first QK(t+1) k-step (2*i)
            if cutlass.const_expr(contig_pv):
                pv_v0_words = (pv_v0_0, pv_v0_1, pv_v0_2, pv_v0_3)
                pv_v8_words = (pv_v8_0, pv_v8_1, pv_v8_2, pv_v8_3)
                pw0 = pv_v0_words[vc >> 1]
                pw8 = pv_v8_words[vc >> 1]
                if cutlass.const_expr(predeq_pv):
                    pair0, pair8 = _pv_pair08_prescaled_swa_half_sm120(
                        pw0, pw8, pv_f0, pv_f8, hi=((vc & 1) != 0)
                    )
                else:
                    pv_p0_c = (
                        pw0
                        if cutlass.const_expr((vc & 1) == 0)
                        else (pw0 >> Uint32(16))
                    )
                    pv_p8_c = (
                        pw8
                        if cutlass.const_expr((vc & 1) == 0)
                        else (pw8 >> Uint32(16))
                    )
                    pair0, pair8 = _pv_pair08_prescaled_sm120(
                        pv_p0_c, pv_p8_c, pv_f0, pv_f8, swa=True
                    )
                if cutlass.const_expr(i == 7):
                    # All ks_pv=2 data & scales consumed; prefetch ks_pv=3 in-place (0 extra regs).
                    pv_v0_0, pv_v0_1, pv_v0_2, pv_v0_3 = ld_shared_v4_u32(
                        pv_data_base + Int32(48 * kv_row_stride)
                    )
                    pv_v8_0, pv_v8_1, pv_v8_2, pv_v8_3 = ld_shared_v4_u32(
                        pv_data_base + Int32(56 * kv_row_stride)
                    )
                    pv_sc0 = Uint32(
                        ld_shared_u16_offset(pv_sc_base, 48 * kv_row_stride + 512)
                    )
                    pv_sc8 = Uint32(
                        ld_shared_u16_offset(pv_sc_base, 56 * kv_row_stride + 512)
                    )
            else:
                pair0, pair8 = _pv_pair08_to_bf16x2_sm120(
                    pv_p0,
                    pv_r0_sc[vc // 2],
                    pv_p8,
                    pv_r8_sc[vc // 2],
                    sc_sel_even if (vc & 1) == 0 else sc_sel_odd,
                    swa=True,
                )
            if cutlass.const_expr(contig_pv and predeq_pv):
                bpv0, bpv1 = pair0, pair8
            else:
                peer0 = cute.arch.shuffle_sync_bfly(pair0, offset=4)
                peer8 = cute.arch.shuffle_sync_bfly(pair8, offset=4)
                bpv0 = byte_perm(pair0, peer0, pair_selector)
                bpv1 = byte_perm(pair8, peer8, pair_selector)

            wp0 = w0
            wp1 = w2
            if tid_pair:
                wp0 = w1
                wp1 = w3
            qf = qk_factors[sc_slot]
            bqk0, bqk1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                wp0 >> tid_hi_shift, wp1 >> tid_hi_shift, qf, swa=True
            )
            aq_byte0 = a_row * Int32(q_nope_bf16_stride * 2) + (
                Int32(i * 32) + a_col
            ) * Int32(2)
            aq00, aq01, aq02, aq03 = ldmatrix_m8n8x4_b16(q_nope_bf16_g0_addr + aq_byte0)

            (
                acc0[vc][0],
                acc0[vc][1],
                acc0[vc][2],
                acc0[vc][3],
            ) = mma_m16n8k16_f32_bf16(
                acc0[vc][0],
                acc0[vc][1],
                acc0[vc][2],
                acc0[vc][3],
                ap00,
                ap01,
                ap02,
                ap03,
                bpv0,
                bpv1,
            )
            q00, q01, q02, q03 = mma_m16n8k16_f32_bf16(
                q00, q01, q02, q03, aq00, aq01, aq02, aq03, bqk0, bqk1
            )
            if cutlass.const_expr(n_hg == 2):
                aq10, aq11, aq12, aq13 = ldmatrix_m8n8x4_b16(
                    q_nope_bf16_g1_addr + aq_byte0
                )
                (
                    acc1[vc][0],
                    acc1[vc][1],
                    acc1[vc][2],
                    acc1[vc][3],
                ) = mma_m16n8k16_f32_bf16(
                    acc1[vc][0],
                    acc1[vc][1],
                    acc1[vc][2],
                    acc1[vc][3],
                    ap10,
                    ap11,
                    ap12,
                    ap13,
                    bpv0,
                    bpv1,
                )
                q10, q11, q12, q13 = mma_m16n8k16_f32_bf16(
                    q10, q11, q12, q13, aq10, aq11, aq12, aq13, bqk0, bqk1
                )

            if cutlass.const_expr(i + 1 < 16):
                w0_n, w1_n, w2_n, w3_n = ld_shared_v4_u32(
                    qk_row_addr + Int32((i * 2 + 2) * 16)
                )

            # Second QK(t+1) k-step (2*i + 1) sharing the same UE8M0 scale qf
            wp0_1 = w0_1
            wp1_1 = w2_1
            if tid_pair:
                wp0_1 = w1_1
                wp1_1 = w3_1
            bqk0, bqk1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                wp0_1 >> tid_hi_shift, wp1_1 >> tid_hi_shift, qf, swa=True
            )
            aq_byte1 = a_row * Int32(q_nope_bf16_stride * 2) + (
                Int32(i * 32 + 16) + a_col
            ) * Int32(2)
            aq00, aq01, aq02, aq03 = ldmatrix_m8n8x4_b16(q_nope_bf16_g0_addr + aq_byte1)
            q00, q01, q02, q03 = mma_m16n8k16_f32_bf16(
                q00, q01, q02, q03, aq00, aq01, aq02, aq03, bqk0, bqk1
            )
            if cutlass.const_expr(n_hg == 2):
                aq10, aq11, aq12, aq13 = ldmatrix_m8n8x4_b16(
                    q_nope_bf16_g1_addr + aq_byte1
                )
                q10, q11, q12, q13 = mma_m16n8k16_f32_bf16(
                    q10, q11, q12, q13, aq10, aq11, aq12, aq13, bqk0, bqk1
                )

            if cutlass.const_expr(i + 1 < 16):
                if cutlass.const_expr(not contig_pv):
                    pv_p0, pv_p8 = pv_p0_n, pv_p8_n
                w0, w1, w2, w3 = w0_n, w1_n, w2_n, w3_n

        for at in cutlass.range_constexpr(n_acc_tiles):
            acc0_frag[at * 4 + 0] = acc0[at][0]
            acc0_frag[at * 4 + 1] = acc0[at][1]
            acc0_frag[at * 4 + 2] = acc0[at][2]
            acc0_frag[at * 4 + 3] = acc0[at][3]
        qk0_frag[0], qk0_frag[1], qk0_frag[2], qk0_frag[3] = q00, q01, q02, q03
        if cutlass.const_expr(n_hg == 2):
            for at in cutlass.range_constexpr(n_acc_tiles):
                acc1_frag[at * 4 + 0] = acc1[at][0]
                acc1_frag[at * 4 + 1] = acc1[at][1]
                acc1_frag[at * 4 + 2] = acc1[at][2]
                acc1_frag[at * 4 + 3] = acc1[at][3]
            qk1_frag[0], qk1_frag[1], qk1_frag[2], qk1_frag[3] = q10, q11, q12, q13
    else:
        acc0_fb = [
            [
                acc0_frag[at * 4 + 0],
                acc0_frag[at * 4 + 1],
                acc0_frag[at * 4 + 2],
                acc0_frag[at * 4 + 3],
            ]
            for at in range(n_acc_tiles)
        ]
        acc1_fb = [
            [
                acc1_frag[at * 4 + 0],
                acc1_frag[at * 4 + 1],
                acc1_frag[at * 4 + 2],
                acc1_frag[at * 4 + 3],
            ]
            for at in range(n_acc_tiles)
        ]
        acc0_fb, acc1_fb = s6_xv_dsv41_source_mg2(
            acc0_fb,
            acc1_fb,
            sm_p_g0_addr,
            sm_p_g1_addr,
            kv_cur_addr,
            warp_id,
            lane,
            n_v_chunks=n_v_chunks,
            v_chunk=quant_tile,
            bi=bi,
            n_warps=n_warps,
            nt_per_warp_xv=nt_per_warp_xv,
            sm_p_stride=sm_p_stride,
            swa=True,
            n_hg=n_hg,
            ks_start=2,
            ks_end=4,
            contig_pv=contig_pv,
            predeq_pv=predeq_pv,
        )
        qk0_fb = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
        qk1_fb = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
        qk0_fb, qk1_fb, _ = s1_qk_dsv41_source_mg2(
            qk0_fb,
            qk1_fb,
            q_nope_bf16_g0_addr,
            q_nope_bf16_g1_addr,
            kv_nxt_addr,
            warp_first_cand,
            lane,
            num_scales=num_scales,
            quant_tile=quant_tile,
            q_nope_bf16_stride=q_nope_bf16_stride,
            swa=True,
            n_hg=n_hg,
        )
        for at in cutlass.range_constexpr(n_acc_tiles):
            acc0_frag[at * 4 + 0] = acc0_fb[at][0]
            acc0_frag[at * 4 + 1] = acc0_fb[at][1]
            acc0_frag[at * 4 + 2] = acc0_fb[at][2]
            acc0_frag[at * 4 + 3] = acc0_fb[at][3]
        qk0_frag[0] = qk0_fb[0]
        qk0_frag[1] = qk0_fb[1]
        qk0_frag[2] = qk0_fb[2]
        qk0_frag[3] = qk0_fb[3]
        if cutlass.const_expr(n_hg == 2):
            for at in cutlass.range_constexpr(n_acc_tiles):
                acc1_frag[at * 4 + 0] = acc1_fb[at][0]
                acc1_frag[at * 4 + 1] = acc1_fb[at][1]
                acc1_frag[at * 4 + 2] = acc1_fb[at][2]
                acc1_frag[at * 4 + 3] = acc1_fb[at][3]
            qk1_frag[0] = qk1_fb[0]
            qk1_frag[1] = qk1_fb[1]
            qk1_frag[2] = qk1_fb[2]
            qk1_frag[3] = qk1_fb[3]

    return valid_ballot_qk


@cute.jit
def _run_dsv41_bf16_tile(
    q_nope_bf16_g0: Int32,
    q_nope_bf16_g1: Int32,
    kv_fp8_b: Int32,
    reduce_addr: Int32,
    w_fp8_addr: Int32,
    acc0_frag,
    acc1_frag,
    qk0_frag,
    qk1_frag,
    gsum0_frag,
    gsum1_frag,
    gmax0_frag,
    gmax1_frag,
    sm_scale_log2: Float32,
    warp_first_cand: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    num_scales: cutlass.Constexpr,
    quant_tile: cutlass.Constexpr,
    n_v_chunks: cutlass.Constexpr,
    nt_per_warp_xv: cutlass.Constexpr,
    n_acc_tiles: cutlass.Constexpr,
    bi: cutlass.Constexpr,
    hpb: cutlass.Constexpr,
    valid_hpb: cutlass.Constexpr,
    q_nope_bf16_stride: cutlass.Constexpr,
    sm_p_full_stride: cutlass.Constexpr,
    reduce_group_bytes: cutlass.Constexpr,
    math_threads: cutlass.Constexpr,
    swa: cutlass.Constexpr,
    n_hg: cutlass.Constexpr,
    contig_pv: cutlass.Constexpr = False,
    predeq_pv: cutlass.Constexpr = False,
):
    """Run one standalone DSV4.1 BF16 tile (QK -> reg-only S3 -> fused S4/S5 -> PV)."""
    qk0 = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
    qk1 = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
    qk0, qk1, valid_ballot = s1_qk_dsv41_source_mg2(
        qk0,
        qk1,
        q_nope_bf16_g0,
        q_nope_bf16_g1,
        kv_fp8_b,
        warp_first_cand,
        lane,
        num_scales=num_scales,
        quant_tile=quant_tile,
        q_nope_bf16_stride=q_nope_bf16_stride,
        swa=swa,
        n_hg=n_hg,
    )
    qk0_frag[0], qk0_frag[1], qk0_frag[2], qk0_frag[3] = (
        qk0[0],
        qk0[1],
        qk0[2],
        qk0[3],
    )
    if cutlass.const_expr(n_hg == 2):
        qk1_frag[0], qk1_frag[1], qk1_frag[2], qk1_frag[3] = (
            qk1[0],
            qk1[1],
            qk1[2],
            qk1[3],
        )
    s3_mask_and_scale_dsv41_mg2(
        qk0_frag,
        qk1_frag,
        valid_ballot,
        sm_scale_log2,
        lane,
        n_hg=n_hg,
        valid_hpb=valid_hpb,
    )
    s4_max_store_dsv41_mg2(
        qk0_frag,
        qk1_frag,
        reduce_addr,
        warp_id,
        lane,
        hpb=hpb,
        reduce_group_bytes=reduce_group_bytes,
        num_threads=math_threads,
        barrier_id=3,
        n_hg=n_hg,
        valid_hpb=valid_hpb,
    )
    s4_exp_rescale_pack_dsv41_mg2(
        qk0_frag,
        qk1_frag,
        acc0_frag,
        acc1_frag,
        gsum0_frag,
        gsum1_frag,
        gmax0_frag,
        gmax1_frag,
        reduce_addr,
        w_fp8_addr,
        warp_id,
        lane,
        hpb=hpb,
        n_acc_tiles=n_acc_tiles,
        sm_p_stride=sm_p_full_stride,
        reduce_group_bytes=reduce_group_bytes,
        num_threads=math_threads,
        barrier_id=3,
        n_hg=n_hg,
        valid_hpb=valid_hpb,
    )
    acc0 = [
        [
            acc0_frag[at * 4 + 0],
            acc0_frag[at * 4 + 1],
            acc0_frag[at * 4 + 2],
            acc0_frag[at * 4 + 3],
        ]
        for at in range(n_acc_tiles)
    ]
    acc1 = [
        [
            acc1_frag[at * 4 + 0],
            acc1_frag[at * 4 + 1],
            acc1_frag[at * 4 + 2],
            acc1_frag[at * 4 + 3],
        ]
        for at in range(n_acc_tiles)
    ]
    sm_p_g0 = w_fp8_addr
    sm_p_g1 = w_fp8_addr + Int32(sm_p_full_stride * hpb * 2)
    acc0, acc1 = s6_xv_dsv41_source_mg2(
        acc0,
        acc1,
        sm_p_g0,
        sm_p_g1,
        kv_fp8_b,
        warp_id,
        lane,
        n_v_chunks=n_v_chunks,
        v_chunk=quant_tile,
        bi=bi,
        n_warps=8,
        nt_per_warp_xv=nt_per_warp_xv,
        sm_p_stride=sm_p_full_stride,
        swa=swa,
        n_hg=n_hg,
        contig_pv=contig_pv,
        predeq_pv=predeq_pv,
    )
    for at in cutlass.range_constexpr(n_acc_tiles):
        acc0_frag[at * 4 + 0] = acc0[at][0]
        acc0_frag[at * 4 + 1] = acc0[at][1]
        acc0_frag[at * 4 + 2] = acc0[at][2]
        acc0_frag[at * 4 + 3] = acc0[at][3]
    if cutlass.const_expr(n_hg == 2):
        for at in cutlass.range_constexpr(n_acc_tiles):
            acc1_frag[at * 4 + 0] = acc1[at][0]
            acc1_frag[at * 4 + 1] = acc1[at][1]
            acc1_frag[at * 4 + 2] = acc1[at][2]
            acc1_frag[at * 4 + 3] = acc1[at][3]


@cute.jit
def s1_qk_dsv41_swa32_mg2(
    q_nope_bf16_g0_addr: Int32,
    q_nope_bf16_g1_addr: Int32,
    kv_base_addr: Int32,
    valid_mask: Uint32,
    warp_id: Int32,
    lane: Int32,
    *,
    q_nope_bf16_stride: cutlass.Constexpr,
    qk_prmt: cutlass.Constexpr = False,
    ksplit: cutlass.Constexpr = False,
    scratch_addr: Int32 = Int32(0),
    need_pre_bar: Boolean = Boolean(False),
    math_threads: cutlass.Constexpr = 256,
):
    """Conflict-free 528B-stride 32-row SWA QK-NoPE for DSV4.1 BF16 (mg_n_hg=2).

    When ``ksplit=False`` (baseline):
    - Warps 0..3 compute head group 0 x 32 candidates (8 candidates/warp).
    - Warps 4..7 compute head group 1 x 32 candidates (8 candidates/warp).

    When ``ksplit=True`` (Wave 32-3D):
    - Warps 0..3 compute K-dims [0..255] for BOTH head groups G0 & G1 (2x K-dequant
      reuse, 2 independent accumulators killing the R8->R8 RAW HMMA stall chain).
    - Warps 4..7 compute K-dims [256..511] for BOTH head groups G0 & G1.
    - Warps 0..3 and 4..7 exchange their off-group FP32 partial sums in the dead
      4 KB ``w_fp8`` region (0 B extra SMEM, 0-way bank conflict STS.128/LDS.128)
      so warps 0..3 hold final G0 and warps 4..7 hold final G1.
    """
    g_qk = warp_id >> Int32(2)
    w_in_g = warp_id & Int32(3)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)
    kv_gid_row = w_in_g * Int32(8) + gid
    row_addr = kv_base_addr + kv_gid_row * Int32(528)

    warp_mask8 = (valid_mask >> (w_in_g * Int32(8)).to(Uint32)) & Uint32(0xFF)
    all_valid = warp_mask8 == Uint32(0xFF)
    none_valid = warp_mask8 == Uint32(0)
    valid = ((warp_mask8 >> gid.to(Uint32)) & Uint32(1)) != Uint32(0)

    if cutlass.const_expr(ksplit):
        q00 = Float32(0.0)
        q01 = Float32(0.0)
        q02 = Float32(0.0)
        q03 = Float32(0.0)
        q10 = Float32(0.0)
        q11 = Float32(0.0)
        q12 = Float32(0.0)
        q13 = Float32(0.0)
        k_base_byte = g_qk * Int32(256)
        k_base_dim = g_qk * Int32(256)
        sc_base_off = Int32(512) + g_qk * Int32(8)
        k_row_ptr = row_addr + k_base_byte

        if all_valid:
            sw0, sw1 = ld_shared_v2_u32(row_addr + sc_base_off)
            sc_words = (sw0, sw1)
            swa_qk_sel = (tid << Int32(1)) | (
                ((tid << Int32(1)) + Int32(1)) << Int32(4)
            )
            tid_pair = (tid & Int32(2)) != Int32(0)
            tid_hi_shift = ((tid & Int32(1)) * Int32(16)).to(Uint32)
            w0, w1, w2, w3 = ld_shared_v4_u32(k_row_ptr)
            for sw_idx in cutlass.range_constexpr(2):
                f0, f1, f2, f3 = _unpack_dsv41_scales_4x_sm120(
                    sc_words[sw_idx], swa=True
                )
                factors_list = (f0, f0, f1, f1, f2, f2, f3, f3)
                for step in cutlass.range_constexpr(8):
                    gstep = sw_idx * 8 + step
                    ko_imm = gstep * 16
                    if cutlass.const_expr(gstep + 1 < 16):
                        w0_n, w1_n, w2_n, w3_n = ld_shared_v4_u32(
                            k_row_ptr + Int32((gstep + 1) * 16)
                        )
                    if cutlass.const_expr(qk_prmt):
                        p0 = byte_perm(w0, w1, swa_qk_sel)
                        p1 = byte_perm(w2, w3, swa_qk_sel)
                    else:
                        wp0 = w0
                        wp1 = w2
                        if tid_pair:
                            wp0 = w1
                            wp1 = w3
                        p0 = wp0 >> tid_hi_shift
                        p1 = wp1 >> tid_hi_shift
                    b0, b1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                        p0, p1, factors_list[step], swa=True
                    )
                    a_byte = a_row * Int32(q_nope_bf16_stride * 2) + (
                        k_base_dim + Int32(ko_imm) + a_col
                    ) * Int32(2)
                    a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(
                        q_nope_bf16_g0_addr + a_byte
                    )
                    a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(
                        q_nope_bf16_g1_addr + a_byte
                    )
                    q00, q01, q02, q03 = mma_m16n8k16_f32_bf16(
                        q00, q01, q02, q03, a00, a01, a02, a03, b0, b1
                    )
                    q10, q11, q12, q13 = mma_m16n8k16_f32_bf16(
                        q10, q11, q12, q13, a10, a11, a12, a13, b0, b1
                    )
                    if cutlass.const_expr(gstep + 1 < 16):
                        w0, w1, w2, w3 = w0_n, w1_n, w2_n, w3_n
        elif not none_valid:
            sw0, sw1 = Uint32(0), Uint32(0)
            if valid:
                sw0, sw1 = ld_shared_v2_u32(row_addr + sc_base_off)
            sc_words = (sw0, sw1)
            lane_data_base = k_row_ptr + tid * Int32(2)
            for sw_idx in cutlass.range_constexpr(2):
                f0, f1, f2, f3 = _unpack_dsv41_scales_4x_sm120(
                    sc_words[sw_idx], swa=True
                )
                factors_list = (f0, f0, f1, f1, f2, f2, f3, f3)
                for step in cutlass.range_constexpr(8):
                    ko_imm = (sw_idx * 8 + step) * 16
                    b0, b1 = Uint32(0), Uint32(0)
                    if valid:
                        p0 = ld_shared_u16_offset(lane_data_base, ko_imm)
                        p1 = ld_shared_u16_offset(lane_data_base, ko_imm + 8)
                        b0, b1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                            p0, p1, factors_list[step], swa=True
                        )
                    a_byte = a_row * Int32(q_nope_bf16_stride * 2) + (
                        k_base_dim + Int32(ko_imm) + a_col
                    ) * Int32(2)
                    a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(
                        q_nope_bf16_g0_addr + a_byte
                    )
                    a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(
                        q_nope_bf16_g1_addr + a_byte
                    )
                    q00, q01, q02, q03 = mma_m16n8k16_f32_bf16(
                        q00, q01, q02, q03, a00, a01, a02, a03, b0, b1
                    )
                    q10, q11, q12, q13 = mma_m16n8k16_f32_bf16(
                        q10, q11, q12, q13, a10, a11, a12, a13, b0, b1
                    )

        # Ensure prior sub-tile PV finished reading w_fp8 before staging partial sums.
        if need_pre_bar:
            cute.arch.barrier(barrier_id=3, number_of_threads=math_threads)
        send0 = q10
        send1 = q11
        send2 = q12
        send3 = q13
        keep0 = q00
        keep1 = q01
        keep2 = q02
        keep3 = q03
        if g_qk != Int32(0):
            send0 = q00
            send1 = q01
            send2 = q02
            send3 = q03
            keep0 = q10
            keep1 = q11
            keep2 = q12
            keep3 = q13
        st_addr = (
            scratch_addr
            + ((g_qk * Int32(4) + w_in_g) * Int32(32) + lane) * Int32(16)
        )
        st_shared_v4_u32(
            st_addr,
            f32_to_raw_bits(send0),
            f32_to_raw_bits(send1),
            f32_to_raw_bits(send2),
            f32_to_raw_bits(send3),
        )
        cute.arch.barrier(barrier_id=3, number_of_threads=math_threads)
        peer_half = g_qk ^ Int32(1)
        ld_addr = (
            scratch_addr
            + ((peer_half * Int32(4) + w_in_g) * Int32(32) + lane) * Int32(16)
        )
        r0, r1, r2, r3 = ld_shared_v4_u32(ld_addr)
        return (
            keep0 + u32_as_f32(r0),
            keep1 + u32_as_f32(r1),
            keep2 + u32_as_f32(r2),
            keep3 + u32_as_f32(r3),
            warp_mask8,
        )

    q_nope_g = q_nope_bf16_g0_addr
    if g_qk != Int32(0):
        q_nope_g = q_nope_bf16_g1_addr

    q00 = Float32(0.0)
    q01 = Float32(0.0)
    q02 = Float32(0.0)
    q03 = Float32(0.0)

    if all_valid:
        sw0, sw1, sw2, sw3 = ld_shared_v4_u32(row_addr + Int32(512))
        sc_words = (sw0, sw1, sw2, sw3)
        swa_qk_sel = (tid << Int32(1)) | (
            ((tid << Int32(1)) + Int32(1)) << Int32(4)
        )
        tid_pair = (tid & Int32(2)) != Int32(0)
        tid_hi_shift = ((tid & Int32(1)) * Int32(16)).to(Uint32)
        w0, w1, w2, w3 = ld_shared_v4_u32(row_addr)
        for sw_idx in cutlass.range_constexpr(4):
            f0, f1, f2, f3 = _unpack_dsv41_scales_4x_sm120(sc_words[sw_idx], swa=True)
            factors_list = (f0, f0, f1, f1, f2, f2, f3, f3)
            for step in cutlass.range_constexpr(8):
                gstep = sw_idx * 8 + step
                ko_imm = gstep * 16
                if cutlass.const_expr(gstep + 1 < 32):
                    w0_n, w1_n, w2_n, w3_n = ld_shared_v4_u32(
                        row_addr + Int32((gstep + 1) * 16)
                    )
                if cutlass.const_expr(qk_prmt):
                    p0 = byte_perm(w0, w1, swa_qk_sel)
                    p1 = byte_perm(w2, w3, swa_qk_sel)
                else:
                    wp0 = w0
                    wp1 = w2
                    if tid_pair:
                        wp0 = w1
                        wp1 = w3
                    p0 = wp0 >> tid_hi_shift
                    p1 = wp1 >> tid_hi_shift
                b0, b1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                    p0, p1, factors_list[step], swa=True
                )
                a_byte = a_row * Int32(q_nope_bf16_stride * 2) + (
                    Int32(ko_imm) + a_col
                ) * Int32(2)
                a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(q_nope_g + a_byte)
                q00, q01, q02, q03 = mma_m16n8k16_f32_bf16(
                    q00, q01, q02, q03, a00, a01, a02, a03, b0, b1
                )
                if cutlass.const_expr(gstep + 1 < 32):
                    w0, w1, w2, w3 = w0_n, w1_n, w2_n, w3_n
    elif not none_valid:
        sw0, sw1, sw2, sw3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
        if valid:
            sw0, sw1, sw2, sw3 = ld_shared_v4_u32(row_addr + Int32(512))
        sc_words = (sw0, sw1, sw2, sw3)
        lane_data_base = row_addr + tid * Int32(2)
        for sw_idx in cutlass.range_constexpr(4):
            f0, f1, f2, f3 = _unpack_dsv41_scales_4x_sm120(sc_words[sw_idx], swa=True)
            factors_list = (f0, f0, f1, f1, f2, f2, f3, f3)
            for step in cutlass.range_constexpr(8):
                ko_imm = (sw_idx * 8 + step) * 16
                b0, b1 = Uint32(0), Uint32(0)
                if valid:
                    p0 = ld_shared_u16_offset(lane_data_base, ko_imm)
                    p1 = ld_shared_u16_offset(lane_data_base, ko_imm + 8)
                    b0, b1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                        p0, p1, factors_list[step], swa=True
                    )
                a_byte = a_row * Int32(q_nope_bf16_stride * 2) + (
                    Int32(ko_imm) + a_col
                ) * Int32(2)
                a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(q_nope_g + a_byte)
                q00, q01, q02, q03 = mma_m16n8k16_f32_bf16(
                    q00, q01, q02, q03, a00, a01, a02, a03, b0, b1
                )

    return q00, q01, q02, q03, warp_mask8


@cute.jit
def s6_swa32_ks1_s1_idx0_interleaved_mg2(
    acc0_frag: cute.Tensor,
    acc1_frag: cute.Tensor,
    qk0_frag: cute.Tensor,
    qk1_frag: cute.Tensor,
    sm_p_g0_addr: Int32,
    sm_p_g1_addr: Int32,
    q_nope_bf16_g0_addr: Int32,
    q_nope_bf16_g1_addr: Int32,
    kv_swa_addr: Int32,
    valid_mask_swa: Uint32,
    kv_idx0_addr: Int32,
    idx0_full_mbar_ptr,
    idx0_phase: Int32,
    warp_first_cand: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    num_scales: cutlass.Constexpr,
    quant_tile: cutlass.Constexpr,
    n_v_chunks: cutlass.Constexpr,
    nt_per_warp_xv: cutlass.Constexpr,
    n_acc_tiles: cutlass.Constexpr,
    bi: cutlass.Constexpr,
    q_nope_bf16_stride: cutlass.Constexpr,
    sm_p_stride: cutlass.Constexpr,
    contig_pv: cutlass.Constexpr = False,
    predeq_pv: cutlass.Constexpr = False,
    qk_prmt: cutlass.Constexpr = False,
    use_idx_u64_mask: cutlass.Constexpr = False,
    idx_mask_idx0_addr: Int32 = Int32(0),
):
    """Overlap last SWA32 sub-tile PV (ks=1) with Indexed tile-0 QK (Slot 2).

    Runs SWA32 PV ``ks=0`` before waiting on ``idx0_full_mbar_ptr``, then
    interleaves SWA32 PV ``ks=1`` (8 output tiles, 528 B stride) with Indexed
    tile-0 QK (32 k-steps, 304 B stride in disjoint Slot 2 [38912..58368)).
    """
    p_stride = cutlass.const_expr(sm_p_stride if sm_p_stride else bi)
    acc0_p1 = [
        [
            acc0_frag[at * 4 + 0],
            acc0_frag[at * 4 + 1],
            acc0_frag[at * 4 + 2],
            acc0_frag[at * 4 + 3],
        ]
        for at in range(n_acc_tiles)
    ]
    acc1_p1 = [
        [
            acc1_frag[at * 4 + 0],
            acc1_frag[at * 4 + 1],
            acc1_frag[at * 4 + 2],
            acc1_frag[at * 4 + 3],
        ]
        for at in range(n_acc_tiles)
    ]
    acc0_p1, acc1_p1 = s6_xv_dsv41_source_mg2(
        acc0_p1,
        acc1_p1,
        sm_p_g0_addr,
        sm_p_g1_addr,
        kv_swa_addr,
        warp_id,
        lane,
        n_v_chunks=n_v_chunks,
        v_chunk=quant_tile,
        bi=bi,
        n_warps=8,
        nt_per_warp_xv=nt_per_warp_xv,
        sm_p_stride=sm_p_stride,
        swa=True,
        n_hg=2,
        ks_start=0,
        ks_end=1,
        use_swa_valid_mask=True,
        swa_valid_mask=valid_mask_swa,
        contig_pv=contig_pv,
        predeq_pv=predeq_pv,
    )
    for at in cutlass.range_constexpr(n_acc_tiles):
        acc0_frag[at * 4 + 0] = acc0_p1[at][0]
        acc0_frag[at * 4 + 1] = acc0_p1[at][1]
        acc0_frag[at * 4 + 2] = acc0_p1[at][2]
        acc0_frag[at * 4 + 3] = acc0_p1[at][3]
        acc1_frag[at * 4 + 0] = acc1_p1[at][0]
        acc1_frag[at * 4 + 1] = acc1_p1[at][1]
        acc1_frag[at * 4 + 2] = acc1_p1[at][2]
        acc1_frag[at * 4 + 3] = acc1_p1[at][3]

    cute.arch.mbarrier_wait(idx0_full_mbar_ptr, phase=idx0_phase)

    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    entry_parity = gid & Int32(1)
    pair_selector = Int32(0x5410)
    if entry_parity != Int32(0):
        pair_selector = Int32(0x3276)
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)

    all_valid_pv1 = (valid_mask_swa >> Uint32(16)) == Uint32(0xFFFF)
    qk_row_addr = kv_idx0_addr + (warp_first_cand + gid) * Int32(304)
    if cutlass.const_expr(use_idx_u64_mask):
        nxt_word = ld_shared_u32(
            idx_mask_idx0_addr + ((warp_first_cand >> Int32(5)) * Int32(4))
        )
        nxt_mask8 = (
            nxt_word >> (warp_first_cand & Int32(31)).to(Uint32)
        ) & Uint32(0xFF)
        all_valid_qk = nxt_mask8 == Uint32(0xFF)
        valid_ballot_qk = Int32(-1)
    else:
        valid_qk = ld_shared_u32(qk_row_addr + Int32(288)) == Uint32(0)
        valid_ballot_qk = cute.arch.vote_ballot_sync(Boolean(valid_qk))
        all_valid_qk = valid_ballot_qk == Uint32(0xFFFFFFFF)

    if cutlass.const_expr(contig_pv) and all_valid_pv1 and all_valid_qk:
        acc0 = [
            [
                acc0_frag[at * 4 + 0],
                acc0_frag[at * 4 + 1],
                acc0_frag[at * 4 + 2],
                acc0_frag[at * 4 + 3],
            ]
            for at in range(n_acc_tiles)
        ]
        acc1 = [
            [
                acc1_frag[at * 4 + 0],
                acc1_frag[at * 4 + 1],
                acc1_frag[at * 4 + 2],
                acc1_frag[at * 4 + 3],
            ]
            for at in range(n_acc_tiles)
        ]
        q00, q01, q02, q03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        q10, q11, q12, q13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

        # Load SWA32 PV ks=1 (rows 16..31 at 528B stride) + sm_p ks=1.
        base_ent = tid * Int32(2) + entry_parity
        pv_row0_base = kv_swa_addr + base_ent * Int32(528)
        pv_q = gid >> Int32(1)
        sc_merge_sel = Int32(0x5140 if entry_parity == Int32(0) else 0x1504)
        swa_perm_sel = Int32(0x6240 if entry_parity == Int32(0) else 0x3715)
        pv_data_base = pv_row0_base + warp_id * Int32(64) + pv_q * Int32(16)
        pv_sc_base = pv_row0_base + warp_id * Int32(2)
        pv_sc_q = gid >> Int32(2)
        pv_sc_sel = pv_sc_q | ((pv_sc_q + Int32(4)) << Int32(4))
        r0_imm = 16 * 528
        r8_imm = 24 * 528
        ap_byte = (a_row * Int32(p_stride) + (Int32(16) + a_col)) * Int32(2)
        ap00, ap01, ap02, ap03 = ldmatrix_m8n8x4_b16(sm_p_g0_addr + ap_byte)
        ap10, ap11, ap12, ap13 = ldmatrix_m8n8x4_b16(sm_p_g1_addr + ap_byte)
        v0_0, v0_1, v0_2, v0_3 = ld_shared_v4_u32(pv_data_base + Int32(r0_imm))
        v8_0, v8_1, v8_2, v8_3 = ld_shared_v4_u32(pv_data_base + Int32(r8_imm))
        sc0_w = Uint32(ld_shared_u16_offset(pv_sc_base, r0_imm + 512))
        sc8_w = Uint32(ld_shared_u16_offset(pv_sc_base, r8_imm + 512))
        if cutlass.const_expr(predeq_pv):
            pv_f0, pv_f8 = _predeq_swap_scales08_sm120(
                sc0_w, sc8_w, pv_sc_sel, sc_merge_sel, swa=True
            )
            (
                v0_0,
                v0_1,
                v0_2,
                v0_3,
                v8_0,
                v8_1,
                v8_2,
                v8_3,
            ) = _predeq_swap_swa_words_sm120(
                v0_0,
                v0_1,
                v0_2,
                v0_3,
                v8_0,
                v8_1,
                v8_2,
                v8_3,
                swa_perm_sel,
            )
        else:
            pv_f0, pv_f8 = _unpack_pv_scale08_sm120(
                sc0_w, sc8_w, pv_sc_sel, swa=True
            )
        v0_words = (v0_0, v0_1, v0_2, v0_3)
        v8_words = (v8_0, v8_1, v8_2, v8_3)

        # Load Indexed-0 QK scales & first LDS.128 quad.
        tid_shift = (tid * Int32(8)).to(Uint32)
        nv_qk_sel = tid | ((tid + Int32(4)) << Int32(8))
        sw0, sw1, sw2, sw3 = ld_shared_v4_u32(qk_row_addr + Int32(256))
        sw4, sw5, sw6, sw7 = ld_shared_v4_u32(qk_row_addr + Int32(272))
        sc_words = (sw0, sw1, sw2, sw3, sw4, sw5, sw6, sw7)
        w0, w1, w2, w3 = ld_shared_v4_u32(qk_row_addr)

        for i in cutlass.range_constexpr(16):
            blk = i >> 1
            half = i & 1
            if cutlass.const_expr(half == 0):
                qf0, qf1, qf2, qf3 = _unpack_dsv41_scales_4x_sm120(
                    sc_words[blk], swa=False
                )
                qk_factor_pairs = ((qf0, qf1), (qf2, qf3))
            if cutlass.const_expr(i + 1 < 16):
                w0_n, w1_n, w2_n, w3_n = ld_shared_v4_u32(
                    qk_row_addr + Int32((i + 1) * 16)
                )

            qfe, qfo = qk_factor_pairs[half]
            if cutlass.const_expr(qk_prmt):
                bqk0, bqk1 = _qk_nvfp4_prmt_prescaled_sm120(w0, w1, nv_qk_sel, qfe)
            else:
                bqk0, bqk1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                    w0 >> tid_shift, w1 >> tid_shift, qfe, swa=False
                )
            aq_byte0 = a_row * Int32(q_nope_bf16_stride * 2) + (
                Int32(i * 32) + a_col
            ) * Int32(2)
            aq00, aq01, aq02, aq03 = ldmatrix_m8n8x4_b16(
                q_nope_bf16_g0_addr + aq_byte0
            )
            aq10, aq11, aq12, aq13 = ldmatrix_m8n8x4_b16(
                q_nope_bf16_g1_addr + aq_byte0
            )

            if cutlass.const_expr(half == 0):
                at = blk
                if cutlass.const_expr(predeq_pv):
                    bpv0, bpv1 = _pv_pair08_prescaled_swa_half_sm120(
                        v0_words[at >> 1],
                        v8_words[at >> 1],
                        pv_f0,
                        pv_f8,
                        hi=((at & 1) != 0),
                    )
                else:
                    pw0 = v0_words[at >> 1]
                    pw8 = v8_words[at >> 1]
                    pp0 = pw0 if cutlass.const_expr((at & 1) == 0) else (pw0 >> Uint32(16))
                    pp8 = pw8 if cutlass.const_expr((at & 1) == 0) else (pw8 >> Uint32(16))
                    pair0, pair8 = _pv_pair08_prescaled_sm120(
                        pp0, pp8, pv_f0, pv_f8, swa=True
                    )
                    peer0 = cute.arch.shuffle_sync_bfly(pair0, offset=4)
                    peer8 = cute.arch.shuffle_sync_bfly(pair8, offset=4)
                    bpv0 = byte_perm(pair0, peer0, pair_selector)
                    bpv1 = byte_perm(pair8, peer8, pair_selector)
                (
                    acc0[at][0],
                    acc0[at][1],
                    acc0[at][2],
                    acc0[at][3],
                ) = mma_m16n8k16_f32_bf16(
                    acc0[at][0],
                    acc0[at][1],
                    acc0[at][2],
                    acc0[at][3],
                    ap00,
                    ap01,
                    ap02,
                    ap03,
                    bpv0,
                    bpv1,
                )
                q00, q01, q02, q03 = mma_m16n8k16_f32_bf16(
                    q00, q01, q02, q03, aq00, aq01, aq02, aq03, bqk0, bqk1
                )
                (
                    acc1[at][0],
                    acc1[at][1],
                    acc1[at][2],
                    acc1[at][3],
                ) = mma_m16n8k16_f32_bf16(
                    acc1[at][0],
                    acc1[at][1],
                    acc1[at][2],
                    acc1[at][3],
                    ap10,
                    ap11,
                    ap12,
                    ap13,
                    bpv0,
                    bpv1,
                )
                q10, q11, q12, q13 = mma_m16n8k16_f32_bf16(
                    q10, q11, q12, q13, aq10, aq11, aq12, aq13, bqk0, bqk1
                )
            else:
                q00, q01, q02, q03 = mma_m16n8k16_f32_bf16(
                    q00, q01, q02, q03, aq00, aq01, aq02, aq03, bqk0, bqk1
                )
                q10, q11, q12, q13 = mma_m16n8k16_f32_bf16(
                    q10, q11, q12, q13, aq10, aq11, aq12, aq13, bqk0, bqk1
                )

            # Second Indexed-0 QK k-step (2*i + 1) from same LDS.128 quad.
            if cutlass.const_expr(qk_prmt):
                bqk0, bqk1 = _qk_nvfp4_prmt_prescaled_sm120(w2, w3, nv_qk_sel, qfo)
            else:
                bqk0, bqk1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                    w2 >> tid_shift, w3 >> tid_shift, qfo, swa=False
                )
            aq_byte1 = a_row * Int32(q_nope_bf16_stride * 2) + (
                Int32(i * 32 + 16) + a_col
            ) * Int32(2)
            aq00, aq01, aq02, aq03 = ldmatrix_m8n8x4_b16(
                q_nope_bf16_g0_addr + aq_byte1
            )
            aq10, aq11, aq12, aq13 = ldmatrix_m8n8x4_b16(
                q_nope_bf16_g1_addr + aq_byte1
            )
            q00, q01, q02, q03 = mma_m16n8k16_f32_bf16(
                q00, q01, q02, q03, aq00, aq01, aq02, aq03, bqk0, bqk1
            )
            q10, q11, q12, q13 = mma_m16n8k16_f32_bf16(
                q10, q11, q12, q13, aq10, aq11, aq12, aq13, bqk0, bqk1
            )

            if cutlass.const_expr(i + 1 < 16):
                w0, w1, w2, w3 = w0_n, w1_n, w2_n, w3_n

        for at in cutlass.range_constexpr(n_acc_tiles):
            acc0_frag[at * 4 + 0] = acc0[at][0]
            acc0_frag[at * 4 + 1] = acc0[at][1]
            acc0_frag[at * 4 + 2] = acc0[at][2]
            acc0_frag[at * 4 + 3] = acc0[at][3]
            acc1_frag[at * 4 + 0] = acc1[at][0]
            acc1_frag[at * 4 + 1] = acc1[at][1]
            acc1_frag[at * 4 + 2] = acc1[at][2]
            acc1_frag[at * 4 + 3] = acc1[at][3]
        qk0_frag[0], qk0_frag[1], qk0_frag[2], qk0_frag[3] = q00, q01, q02, q03
        qk1_frag[0], qk1_frag[1], qk1_frag[2], qk1_frag[3] = q10, q11, q12, q13
    else:
        acc0_fb = [
            [
                acc0_frag[at * 4 + 0],
                acc0_frag[at * 4 + 1],
                acc0_frag[at * 4 + 2],
                acc0_frag[at * 4 + 3],
            ]
            for at in range(n_acc_tiles)
        ]
        acc1_fb = [
            [
                acc1_frag[at * 4 + 0],
                acc1_frag[at * 4 + 1],
                acc1_frag[at * 4 + 2],
                acc1_frag[at * 4 + 3],
            ]
            for at in range(n_acc_tiles)
        ]
        acc0_fb, acc1_fb = s6_xv_dsv41_source_mg2(
            acc0_fb,
            acc1_fb,
            sm_p_g0_addr,
            sm_p_g1_addr,
            kv_swa_addr,
            warp_id,
            lane,
            n_v_chunks=n_v_chunks,
            v_chunk=quant_tile,
            bi=bi,
            n_warps=8,
            nt_per_warp_xv=nt_per_warp_xv,
            sm_p_stride=sm_p_stride,
            swa=True,
            n_hg=2,
            ks_start=1,
            ks_end=2,
            use_swa_valid_mask=True,
            swa_valid_mask=valid_mask_swa,
            contig_pv=contig_pv,
            predeq_pv=predeq_pv,
        )
        for at in cutlass.range_constexpr(n_acc_tiles):
            acc0_frag[at * 4 + 0] = acc0_fb[at][0]
            acc0_frag[at * 4 + 1] = acc0_fb[at][1]
            acc0_frag[at * 4 + 2] = acc0_fb[at][2]
            acc0_frag[at * 4 + 3] = acc0_fb[at][3]
            acc1_frag[at * 4 + 0] = acc1_fb[at][0]
            acc1_frag[at * 4 + 1] = acc1_fb[at][1]
            acc1_frag[at * 4 + 2] = acc1_fb[at][2]
            acc1_frag[at * 4 + 3] = acc1_fb[at][3]
        qk0_fb = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
        qk1_fb = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
        qk0_fb, qk1_fb, valid_ballot_qk = s1_qk_dsv41_source_mg2(
            qk0_fb,
            qk1_fb,
            q_nope_bf16_g0_addr,
            q_nope_bf16_g1_addr,
            kv_idx0_addr,
            warp_first_cand,
            lane,
            num_scales=num_scales,
            quant_tile=quant_tile,
            q_nope_bf16_stride=q_nope_bf16_stride,
            swa=False,
            n_hg=2,
            qk_prmt=qk_prmt,
            use_idx_u64_mask=use_idx_u64_mask,
            idx_mask_addr=idx_mask_idx0_addr,
        )
        qk0_frag[0], qk0_frag[1], qk0_frag[2], qk0_frag[3] = (
            qk0_fb[0],
            qk0_fb[1],
            qk0_fb[2],
            qk0_fb[3],
        )
        qk1_frag[0], qk1_frag[1], qk1_frag[2], qk1_frag[3] = (
            qk1_fb[0],
            qk1_fb[1],
            qk1_fb[2],
            qk1_fb[3],
        )

    return valid_ballot_qk


@cute.jit
def _run_dsv41_bf16_swa32_subtile(
    q_nope_bf16_g0: Int32,
    q_nope_bf16_g1: Int32,
    kv_swa_addr: Int32,
    valid_mask: Uint32,
    reduce_addr: Int32,
    w_fp8_addr: Int32,
    acc0_frag: cute.Tensor,
    acc1_frag: cute.Tensor,
    gsum0_frag: cute.Tensor,
    gsum1_frag: cute.Tensor,
    gmax0_frag: cute.Tensor,
    gmax1_frag: cute.Tensor,
    sm_scale_log2: Float32,
    warp_id: Int32,
    lane: Int32,
    *,
    n_v_chunks: cutlass.Constexpr,
    quant_tile: cutlass.Constexpr,
    nt_per_warp_xv: cutlass.Constexpr,
    n_acc_tiles: cutlass.Constexpr,
    bi: cutlass.Constexpr,
    hpb: cutlass.Constexpr,
    q_nope_bf16_stride: cutlass.Constexpr,
    sm_p_full_stride: cutlass.Constexpr,
    reduce_group_bytes: cutlass.Constexpr,
    math_threads: cutlass.Constexpr,
    contig_pv: cutlass.Constexpr = False,
    predeq_pv: cutlass.Constexpr = False,
    qk_prmt: cutlass.Constexpr = False,
    swa32_ksplit: cutlass.Constexpr = False,
    need_pre_bar: Boolean = Boolean(False),
    skip_pv: cutlass.Constexpr = False,
    release_q_mbar_ptr=None,
    release_q_now: Boolean = Boolean(False),
):
    """Execute one 32-row DSV4.1 SWA MXFP8 sub-tile at 528B stride (mg_n_hg=2).

    Caller guards ``valid_mask != Uint32(0)`` (CuTe DSL disallows early return).
    When ``skip_pv=True``, runs S1-QK + S3 + S4-max + S4-exp + sm_p pack + BAR(3)
    and leaves S6-PV to the caller (e.g. for SWA32-last PV <-> Idx-0 QK interleave).
    """
    g_qk = warp_id >> Int32(2)
    w_in_g = warp_id & Int32(3)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)

    q00, q01, q02, q03, warp_mask8 = s1_qk_dsv41_swa32_mg2(
        q_nope_bf16_g0,
        q_nope_bf16_g1,
        kv_swa_addr,
        valid_mask,
        warp_id,
        lane,
        q_nope_bf16_stride=q_nope_bf16_stride,
        qk_prmt=qk_prmt,
        ksplit=swa32_ksplit,
        scratch_addr=w_fp8_addr,
        need_pre_bar=need_pre_bar,
        math_threads=math_threads,
    )
    if cutlass.const_expr(release_q_mbar_ptr is not None):
        if release_q_now:
            cute.arch.fence_view_async_shared()
            cute.arch.mbarrier_arrive(release_q_mbar_ptr)

    # S3: register-only masking from warp_mask8 + log2 scale.
    if warp_mask8 != Uint32(0xFF):
        c0_bit = (warp_mask8 >> (tid * Int32(2)).to(Uint32)) & Uint32(1)
        c1_bit = (warp_mask8 >> (tid * Int32(2) + Int32(1)).to(Uint32)) & Uint32(1)
        if c0_bit == Uint32(0):
            q00 = Float32(-1.0e30)
            q02 = Float32(-1.0e30)
        if c1_bit == Uint32(0):
            q01 = Float32(-1.0e30)
            q03 = Float32(-1.0e30)
    q00 = q00 * sm_scale_log2
    q01 = q01 * sm_scale_log2
    q02 = q02 * sm_scale_log2
    q03 = q03 * sm_scale_log2

    # S4-max: 4 warps per head group reduce and publish max to reduce[g_qk, 0..3].
    lm0 = fmax_f32(q00, q01)
    lm1 = fmax_f32(q02, q03)
    lm0 = fmax_f32(lm0, cute.arch.shuffle_sync_bfly(lm0, offset=2))
    lm1 = fmax_f32(lm1, cute.arch.shuffle_sync_bfly(lm1, offset=2))
    lm0 = fmax_f32(lm0, cute.arch.shuffle_sync_bfly(lm0, offset=1))
    lm1 = fmax_f32(lm1, cute.arch.shuffle_sync_bfly(lm1, offset=1))
    if tid == Int32(0):
        red_dst = (
            reduce_addr
            + g_qk * Int32(reduce_group_bytes)
            + (w_in_g * Int32(hpb) + gid) * Int32(4)
        )
        st_shared_f32_offset(red_dst, 0, lm0)
        st_shared_f32_offset(red_dst, 8 * 4, lm1)
    cute.arch.barrier(barrier_id=3, number_of_threads=math_threads)

    # S4-exp + rescale + BF16 P pack (cols 0..31 of sm_p[g]).
    w_addr = reduce_addr + (tid * Int32(hpb) + gid) * Int32(4)
    bmax00 = ld_shared_f32_offset(w_addr, 0)
    bmax01 = ld_shared_f32_offset(w_addr, 8 * 4)
    bmax10 = ld_shared_f32_offset(w_addr, reduce_group_bytes)
    bmax11 = ld_shared_f32_offset(w_addr, reduce_group_bytes + 8 * 4)
    bmax00 = fmax_f32(bmax00, cute.arch.shuffle_sync_bfly(bmax00, offset=2))
    bmax01 = fmax_f32(bmax01, cute.arch.shuffle_sync_bfly(bmax01, offset=2))
    bmax10 = fmax_f32(bmax10, cute.arch.shuffle_sync_bfly(bmax10, offset=2))
    bmax11 = fmax_f32(bmax11, cute.arch.shuffle_sync_bfly(bmax11, offset=2))
    bmax00 = fmax_f32(bmax00, cute.arch.shuffle_sync_bfly(bmax00, offset=1))
    bmax01 = fmax_f32(bmax01, cute.arch.shuffle_sync_bfly(bmax01, offset=1))
    bmax10 = fmax_f32(bmax10, cute.arch.shuffle_sync_bfly(bmax10, offset=1))
    bmax11 = fmax_f32(bmax11, cute.arch.shuffle_sync_bfly(bmax11, offset=1))

    old_m00 = gmax0_frag[0]
    ngm00 = fmax_f32(old_m00, bmax00)
    alpha00 = _exp2_approx_ftz_f32(old_m00 - ngm00)
    gmax0_frag[0] = ngm00
    old_m01 = gmax0_frag[1]
    ngm01 = fmax_f32(old_m01, bmax01)
    alpha01 = _exp2_approx_ftz_f32(old_m01 - ngm01)
    gmax0_frag[1] = ngm01

    old_m10 = gmax1_frag[0]
    ngm10 = fmax_f32(old_m10, bmax10)
    alpha10 = _exp2_approx_ftz_f32(old_m10 - ngm10)
    gmax1_frag[0] = ngm10
    old_m11 = gmax1_frag[1]
    ngm11 = fmax_f32(old_m11, bmax11)
    alpha11 = _exp2_approx_ftz_f32(old_m11 - ngm11)
    gmax1_frag[1] = ngm11

    ngm_a = ngm00
    ngm_b = ngm01
    if g_qk != Int32(0):
        ngm_a = ngm10
        ngm_b = ngm11
    p0 = _exp2_approx_ftz_f32(q00 - ngm_a)
    p1 = _exp2_approx_ftz_f32(q01 - ngm_a)
    p2 = _exp2_approx_ftz_f32(q02 - ngm_b)
    p3 = _exp2_approx_ftz_f32(q03 - ngm_b)

    if fmin_f32(alpha00, alpha01) < Float32(1.0):
        for vc in cutlass.range_constexpr(n_acc_tiles):
            acc0_frag[vc * 4 + 0] = acc0_frag[vc * 4 + 0] * alpha00
            acc0_frag[vc * 4 + 1] = acc0_frag[vc * 4 + 1] * alpha00
            acc0_frag[vc * 4 + 2] = acc0_frag[vc * 4 + 2] * alpha01
            acc0_frag[vc * 4 + 3] = acc0_frag[vc * 4 + 3] * alpha01
        gsum0_frag[0] = gsum0_frag[0] * alpha00
        gsum0_frag[1] = gsum0_frag[1] * alpha01

    if fmin_f32(alpha10, alpha11) < Float32(1.0):
        for vc in cutlass.range_constexpr(n_acc_tiles):
            acc1_frag[vc * 4 + 0] = acc1_frag[vc * 4 + 0] * alpha10
            acc1_frag[vc * 4 + 1] = acc1_frag[vc * 4 + 1] * alpha10
            acc1_frag[vc * 4 + 2] = acc1_frag[vc * 4 + 2] * alpha11
            acc1_frag[vc * 4 + 3] = acc1_frag[vc * 4 + 3] * alpha11
        gsum1_frag[0] = gsum1_frag[0] * alpha10
        gsum1_frag[1] = gsum1_frag[1] * alpha11

    if g_qk == Int32(0):
        gsum0_frag[0] = gsum0_frag[0] + (p0 + p1)
        gsum0_frag[1] = gsum0_frag[1] + (p2 + p3)
    else:
        gsum1_frag[0] = gsum1_frag[0] + (p0 + p1)
        gsum1_frag[1] = gsum1_frag[1] + (p2 + p3)

    c0 = w_in_g * Int32(8) + tid * Int32(2)
    group_stride = Int32(sm_p_full_stride * hpb * 2)
    sm_p_dst = w_fp8_addr + g_qk * group_stride
    st_shared_bf16x2_from_f32(
        sm_p_dst + (gid * Int32(sm_p_full_stride) + c0) * Int32(2), p0, p1
    )
    st_shared_bf16x2_from_f32(
        sm_p_dst + ((gid + Int32(8)) * Int32(sm_p_full_stride) + c0) * Int32(2), p2, p3
    )
    cute.arch.barrier(barrier_id=3, number_of_threads=math_threads)

    if cutlass.const_expr(not skip_pv):
        # S6 PV (ks = 0..1 -> rows 0..31 at 528B stride).
        acc0 = [
            [
                acc0_frag[at * 4 + 0],
                acc0_frag[at * 4 + 1],
                acc0_frag[at * 4 + 2],
                acc0_frag[at * 4 + 3],
            ]
            for at in range(n_acc_tiles)
        ]
        acc1 = [
            [
                acc1_frag[at * 4 + 0],
                acc1_frag[at * 4 + 1],
                acc1_frag[at * 4 + 2],
                acc1_frag[at * 4 + 3],
            ]
            for at in range(n_acc_tiles)
        ]
        sm_p_g0 = w_fp8_addr
        sm_p_g1 = w_fp8_addr + group_stride
        acc0, acc1 = s6_xv_dsv41_source_mg2(
            acc0,
            acc1,
            sm_p_g0,
            sm_p_g1,
            kv_swa_addr,
            warp_id,
            lane,
            n_v_chunks=n_v_chunks,
            v_chunk=quant_tile,
            bi=bi,
            n_warps=8,
            nt_per_warp_xv=nt_per_warp_xv,
            sm_p_stride=sm_p_full_stride,
            swa=True,
            n_hg=2,
            ks_start=0,
            ks_end=2,
            use_swa_valid_mask=True,
            swa_valid_mask=valid_mask,
            contig_pv=contig_pv,
            predeq_pv=predeq_pv,
        )
        for at in cutlass.range_constexpr(n_acc_tiles):
            acc0_frag[at * 4 + 0] = acc0[at][0]
            acc0_frag[at * 4 + 1] = acc0[at][1]
            acc0_frag[at * 4 + 2] = acc0[at][2]
            acc0_frag[at * 4 + 3] = acc0[at][3]
        for at in cutlass.range_constexpr(n_acc_tiles):
            acc1_frag[at * 4 + 0] = acc1[at][0]
            acc1_frag[at * 4 + 1] = acc1[at][1]
            acc1_frag[at * 4 + 2] = acc1[at][2]
            acc1_frag[at * 4 + 3] = acc1[at][3]


@cute.jit
def s3_and_s4_max_dsv41_swa32_mg2(
    qk0_frag: cute.Tensor,
    warp_mask8: Uint32,
    sm_scale_log2: Float32,
    reduce_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    hpb: cutlass.Constexpr,
    reduce_group_bytes: cutlass.Constexpr,
    math_threads: cutlass.Constexpr,
):
    """Cooperative 8-warp S3 mask/scale + S4-max publication for 32-row SWA sub-tiles."""
    g_qk = warp_id >> Int32(2)
    w_in_g = warp_id & Int32(3)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)

    q00 = qk0_frag[0]
    q01 = qk0_frag[1]
    q02 = qk0_frag[2]
    q03 = qk0_frag[3]
    if warp_mask8 != Uint32(0xFF):
        c0_bit = (warp_mask8 >> (tid * Int32(2)).to(Uint32)) & Uint32(1)
        c1_bit = (warp_mask8 >> (tid * Int32(2) + Int32(1)).to(Uint32)) & Uint32(1)
        if c0_bit == Uint32(0):
            q00 = Float32(-1.0e30)
            q02 = Float32(-1.0e30)
        if c1_bit == Uint32(0):
            q01 = Float32(-1.0e30)
            q03 = Float32(-1.0e30)
    q00 = q00 * sm_scale_log2
    q01 = q01 * sm_scale_log2
    q02 = q02 * sm_scale_log2
    q03 = q03 * sm_scale_log2
    qk0_frag[0] = q00
    qk0_frag[1] = q01
    qk0_frag[2] = q02
    qk0_frag[3] = q03

    lm0 = fmax_f32(q00, q01)
    lm1 = fmax_f32(q02, q03)
    lm0 = fmax_f32(lm0, cute.arch.shuffle_sync_bfly(lm0, offset=2))
    lm1 = fmax_f32(lm1, cute.arch.shuffle_sync_bfly(lm1, offset=2))
    lm0 = fmax_f32(lm0, cute.arch.shuffle_sync_bfly(lm0, offset=1))
    lm1 = fmax_f32(lm1, cute.arch.shuffle_sync_bfly(lm1, offset=1))
    if tid == Int32(0):
        red_dst = (
            reduce_addr
            + g_qk * Int32(reduce_group_bytes)
            + (w_in_g * Int32(hpb) + gid) * Int32(4)
        )
        st_shared_f32_offset(red_dst, 0, lm0)
        st_shared_f32_offset(red_dst, 8 * 4, lm1)
    cute.arch.barrier(barrier_id=3, number_of_threads=math_threads)


@cute.jit
def s4_exp_rescale_pack_dsv41_swa32_mg2(
    qk0_frag: cute.Tensor,
    acc0_frag: cute.Tensor,
    acc1_frag: cute.Tensor,
    gsum0_frag: cute.Tensor,
    gsum1_frag: cute.Tensor,
    gmax0_frag: cute.Tensor,
    gmax1_frag: cute.Tensor,
    reduce_addr: Int32,
    w_fp8_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    hpb: cutlass.Constexpr,
    n_acc_tiles: cutlass.Constexpr,
    sm_p_full_stride: cutlass.Constexpr,
    reduce_group_bytes: cutlass.Constexpr,
    math_threads: cutlass.Constexpr,
    skip_rescale: Boolean = Boolean(False),
):
    """Cooperative 8-warp S4 online softmax, rescale, and BF16 P pack for 32-row SWA."""
    g_qk = warp_id >> Int32(2)
    w_in_g = warp_id & Int32(3)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)

    w_addr = reduce_addr + (tid * Int32(hpb) + gid) * Int32(4)
    bmax00 = ld_shared_f32_offset(w_addr, 0)
    bmax01 = ld_shared_f32_offset(w_addr, 8 * 4)
    bmax10 = ld_shared_f32_offset(w_addr, reduce_group_bytes)
    bmax11 = ld_shared_f32_offset(w_addr, reduce_group_bytes + 8 * 4)
    bmax00 = fmax_f32(bmax00, cute.arch.shuffle_sync_bfly(bmax00, offset=2))
    bmax01 = fmax_f32(bmax01, cute.arch.shuffle_sync_bfly(bmax01, offset=2))
    bmax10 = fmax_f32(bmax10, cute.arch.shuffle_sync_bfly(bmax10, offset=2))
    bmax11 = fmax_f32(bmax11, cute.arch.shuffle_sync_bfly(bmax11, offset=2))
    bmax00 = fmax_f32(bmax00, cute.arch.shuffle_sync_bfly(bmax00, offset=1))
    bmax01 = fmax_f32(bmax01, cute.arch.shuffle_sync_bfly(bmax01, offset=1))
    bmax10 = fmax_f32(bmax10, cute.arch.shuffle_sync_bfly(bmax10, offset=1))
    bmax11 = fmax_f32(bmax11, cute.arch.shuffle_sync_bfly(bmax11, offset=1))

    old_m00 = gmax0_frag[0]
    ngm00 = fmax_f32(old_m00, bmax00)
    gmax0_frag[0] = ngm00
    old_m01 = gmax0_frag[1]
    ngm01 = fmax_f32(old_m01, bmax01)
    gmax0_frag[1] = ngm01

    old_m10 = gmax1_frag[0]
    ngm10 = fmax_f32(old_m10, bmax10)
    gmax1_frag[0] = ngm10
    old_m11 = gmax1_frag[1]
    ngm11 = fmax_f32(old_m11, bmax11)
    gmax1_frag[1] = ngm11

    ngm_a = ngm00
    ngm_b = ngm01
    if g_qk != Int32(0):
        ngm_a = ngm10
        ngm_b = ngm11
    p0 = _exp2_approx_ftz_f32(qk0_frag[0] - ngm_a)
    p1 = _exp2_approx_ftz_f32(qk0_frag[1] - ngm_a)
    p2 = _exp2_approx_ftz_f32(qk0_frag[2] - ngm_b)
    p3 = _exp2_approx_ftz_f32(qk0_frag[3] - ngm_b)

    if not skip_rescale:
        alpha00 = _exp2_approx_ftz_f32(old_m00 - ngm00)
        alpha01 = _exp2_approx_ftz_f32(old_m01 - ngm01)
        alpha10 = _exp2_approx_ftz_f32(old_m10 - ngm10)
        alpha11 = _exp2_approx_ftz_f32(old_m11 - ngm11)

        if fmin_f32(alpha00, alpha01) < Float32(1.0):
            for vc in cutlass.range_constexpr(n_acc_tiles):
                acc0_frag[vc * 4 + 0] = acc0_frag[vc * 4 + 0] * alpha00
                acc0_frag[vc * 4 + 1] = acc0_frag[vc * 4 + 1] * alpha00
                acc0_frag[vc * 4 + 2] = acc0_frag[vc * 4 + 2] * alpha01
                acc0_frag[vc * 4 + 3] = acc0_frag[vc * 4 + 3] * alpha01
            gsum0_frag[0] = gsum0_frag[0] * alpha00
            gsum0_frag[1] = gsum0_frag[1] * alpha01

        if fmin_f32(alpha10, alpha11) < Float32(1.0):
            for vc in cutlass.range_constexpr(n_acc_tiles):
                acc1_frag[vc * 4 + 0] = acc1_frag[vc * 4 + 0] * alpha10
                acc1_frag[vc * 4 + 1] = acc1_frag[vc * 4 + 1] * alpha10
                acc1_frag[vc * 4 + 2] = acc1_frag[vc * 4 + 2] * alpha11
                acc1_frag[vc * 4 + 3] = acc1_frag[vc * 4 + 3] * alpha11
            gsum1_frag[0] = gsum1_frag[0] * alpha10
            gsum1_frag[1] = gsum1_frag[1] * alpha11

    if g_qk == Int32(0):
        gsum0_frag[0] = gsum0_frag[0] + (p0 + p1)
        gsum0_frag[1] = gsum0_frag[1] + (p2 + p3)
    else:
        gsum1_frag[0] = gsum1_frag[0] + (p0 + p1)
        gsum1_frag[1] = gsum1_frag[1] + (p2 + p3)

    c0 = w_in_g * Int32(8) + tid * Int32(2)
    group_stride = Int32(sm_p_full_stride * hpb * 2)
    sm_p_dst = w_fp8_addr + g_qk * group_stride
    st_shared_bf16x2_from_f32(
        sm_p_dst + (gid * Int32(sm_p_full_stride) + c0) * Int32(2), p0, p1
    )
    st_shared_bf16x2_from_f32(
        sm_p_dst + ((gid + Int32(8)) * Int32(sm_p_full_stride) + c0) * Int32(2), p2, p3
    )
    cute.arch.barrier(barrier_id=3, number_of_threads=math_threads)


@cute.jit
def s6_s1_pv_qk_interleaved_swa32_mg2(
    acc0_frag: cute.Tensor,
    acc1_frag: cute.Tensor,
    qk0_frag: cute.Tensor,
    sm_p_g0_addr: Int32,
    sm_p_g1_addr: Int32,
    q_nope_bf16_g0_addr: Int32,
    q_nope_bf16_g1_addr: Int32,
    kv_swa_cur_addr: Int32,
    valid_mask_cur: Uint32,
    kv_swa_nxt_addr: Int32,
    valid_mask_nxt: Uint32,
    scratch_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    n_v_chunks: cutlass.Constexpr,
    quant_tile: cutlass.Constexpr,
    nt_per_warp_xv: cutlass.Constexpr,
    n_acc_tiles: cutlass.Constexpr,
    bi: cutlass.Constexpr,
    q_nope_bf16_stride: cutlass.Constexpr,
    sm_p_stride: cutlass.Constexpr,
    math_threads: cutlass.Constexpr,
    contig_pv: cutlass.Constexpr = False,
    predeq_pv: cutlass.Constexpr = False,
    qk_prmt: cutlass.Constexpr = False,
):
    """Interleave SWA32 PV(s, ks=0..1) 1-to-1 with k-split QK(s+1, k=0..15).

    Uses the disjoint 4,096 B SMEM hole ``scratch_addr = kv_fp8_addr + 34816``
    for the k-split partial exchange so ``sm_p`` stays untouched throughout
    ``QK(s+1)`` and zero pre-barriers are needed.
    """
    p_stride = cutlass.const_expr(sm_p_stride if sm_p_stride else bi)
    g_qk = warp_id >> Int32(2)
    w_in_g = warp_id & Int32(3)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    warp_mask8 = (valid_mask_nxt >> (w_in_g * Int32(8)).to(Uint32)) & Uint32(0xFF)
    # CTA-uniform validity check so all 8 math warps converge identically at BAR(3).
    all_valid_both = (valid_mask_cur == Uint32(0xFFFFFFFF)) & (
        valid_mask_nxt == Uint32(0xFFFFFFFF)
    )

    if cutlass.const_expr(contig_pv) and all_valid_both:
        entry_parity = gid & Int32(1)
        pair_selector = Int32(0x5410)
        if entry_parity != Int32(0):
            pair_selector = Int32(0x3276)
        a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
        a_col = (lane >> Int32(4)) * Int32(8)

        acc0 = [
            [
                acc0_frag[at * 4 + 0],
                acc0_frag[at * 4 + 1],
                acc0_frag[at * 4 + 2],
                acc0_frag[at * 4 + 3],
            ]
            for at in range(n_acc_tiles)
        ]
        acc1 = [
            [
                acc1_frag[at * 4 + 0],
                acc1_frag[at * 4 + 1],
                acc1_frag[at * 4 + 2],
                acc1_frag[at * 4 + 3],
            ]
            for at in range(n_acc_tiles)
        ]
        q00, q01, q02, q03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        q10, q11, q12, q13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

        # PV(s) setup (SWA32 528B stride, ks = 0..1)
        base_ent = tid * Int32(2) + entry_parity
        pv_row0_base = kv_swa_cur_addr + base_ent * Int32(528)
        pv_q = gid >> Int32(1)
        sc_merge_sel = Int32(0x5140 if entry_parity == Int32(0) else 0x1504)
        swa_perm_sel = Int32(0x6240 if entry_parity == Int32(0) else 0x3715)
        pv_data_base = pv_row0_base + warp_id * Int32(64) + pv_q * Int32(16)
        pv_sc_base = pv_row0_base + warp_id * Int32(2)
        pv_sc_q = gid >> Int32(2)
        pv_sc_sel = pv_sc_q | ((pv_sc_q + Int32(4)) << Int32(4))
        v0_0, v0_1, v0_2, v0_3 = ld_shared_v4_u32(pv_data_base)
        v8_0, v8_1, v8_2, v8_3 = ld_shared_v4_u32(pv_data_base + Int32(8 * 528))
        sc0_w = Uint32(ld_shared_u16_offset(pv_sc_base, 512))
        sc8_w = Uint32(ld_shared_u16_offset(pv_sc_base, 8 * 528 + 512))

        # QK(s+1) k-split setup (SWA32 528B stride, 16 k-steps per half)
        k_base_byte = g_qk * Int32(256)
        k_base_dim = g_qk * Int32(256)
        sc_base_off = Int32(512) + g_qk * Int32(8)
        qk_row_addr = kv_swa_nxt_addr + (w_in_g * Int32(8) + gid) * Int32(528)
        k_row_ptr = qk_row_addr + k_base_byte
        sw0, sw1 = ld_shared_v2_u32(qk_row_addr + sc_base_off)
        sc_words = (sw0, sw1)
        swa_qk_sel = (tid << Int32(1)) | (((tid << Int32(1)) + Int32(1)) << Int32(4))
        tid_pair = (tid & Int32(2)) != Int32(0)
        tid_hi_shift = ((tid & Int32(1)) * Int32(16)).to(Uint32)
        w0, w1, w2, w3 = ld_shared_v4_u32(k_row_ptr)

        for j in cutlass.range_constexpr(16):
            ks = j >> 3
            at = j & 7
            if cutlass.const_expr(at == 0):
                ap_byte = (
                    a_row * Int32(p_stride) + (Int32(ks * 16) + a_col)
                ) * Int32(2)
                ap00, ap01, ap02, ap03 = ldmatrix_m8n8x4_b16(sm_p_g0_addr + ap_byte)
                ap10, ap11, ap12, ap13 = ldmatrix_m8n8x4_b16(sm_p_g1_addr + ap_byte)
                if cutlass.const_expr(predeq_pv):
                    pv_f0, pv_f8 = _predeq_swap_scales08_sm120(
                        sc0_w, sc8_w, pv_sc_sel, sc_merge_sel, swa=True
                    )
                    (
                        v0_0,
                        v0_1,
                        v0_2,
                        v0_3,
                        v8_0,
                        v8_1,
                        v8_2,
                        v8_3,
                    ) = _predeq_swap_swa_words_sm120(
                        v0_0,
                        v0_1,
                        v0_2,
                        v0_3,
                        v8_0,
                        v8_1,
                        v8_2,
                        v8_3,
                        swa_perm_sel,
                    )
                else:
                    pv_f0, pv_f8 = _unpack_pv_scale08_sm120(
                        sc0_w, sc8_w, pv_sc_sel, swa=True
                    )
                v0_words = (v0_0, v0_1, v0_2, v0_3)
                v8_words = (v8_0, v8_1, v8_2, v8_3)

                qf0, qf1, qf2, qf3 = _unpack_dsv41_scales_4x_sm120(
                    sc_words[ks], swa=True
                )
                qk_factors = (qf0, qf0, qf1, qf1, qf2, qf2, qf3, qf3)

            # Dequant PV(s) step j
            if cutlass.const_expr(predeq_pv):
                bpv0, bpv1 = _pv_pair08_prescaled_swa_half_sm120(
                    v0_words[at >> 1],
                    v8_words[at >> 1],
                    pv_f0,
                    pv_f8,
                    hi=((at & 1) != 0),
                )
            else:
                pw0 = v0_words[at >> 1]
                pw8 = v8_words[at >> 1]
                pp0 = (
                    pw0
                    if cutlass.const_expr((at & 1) == 0)
                    else (pw0 >> Uint32(16))
                )
                pp8 = (
                    pw8
                    if cutlass.const_expr((at & 1) == 0)
                    else (pw8 >> Uint32(16))
                )
                pair0, pair8 = _pv_pair08_prescaled_sm120(
                    pp0, pp8, pv_f0, pv_f8, swa=True
                )
                peer0 = cute.arch.shuffle_sync_bfly(pair0, offset=4)
                peer8 = cute.arch.shuffle_sync_bfly(pair8, offset=4)
                bpv0 = byte_perm(pair0, peer0, pair_selector)
                bpv1 = byte_perm(pair8, peer8, pair_selector)

            if cutlass.const_expr(j == 7):
                # ks=0 PV data & scales are dead; prefetch ks=1 in-place (0 extra regs).
                v0_0, v0_1, v0_2, v0_3 = ld_shared_v4_u32(
                    pv_data_base + Int32(16 * 528)
                )
                v8_0, v8_1, v8_2, v8_3 = ld_shared_v4_u32(
                    pv_data_base + Int32(24 * 528)
                )
                sc0_w = Uint32(ld_shared_u16_offset(pv_sc_base, 16 * 528 + 512))
                sc8_w = Uint32(ld_shared_u16_offset(pv_sc_base, 24 * 528 + 512))

            # Dequant QK(s+1) k-step j
            if cutlass.const_expr(qk_prmt):
                qp0 = byte_perm(w0, w1, swa_qk_sel)
                qp1 = byte_perm(w2, w3, swa_qk_sel)
            else:
                wp0 = w0
                wp1 = w2
                if tid_pair:
                    wp0 = w1
                    wp1 = w3
                qp0 = wp0 >> tid_hi_shift
                qp1 = wp1 >> tid_hi_shift
            bqk0, bqk1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                qp0, qp1, qk_factors[at], swa=True
            )
            if cutlass.const_expr(j + 1 < 16):
                # w0..w3 are dead; prefetch next QK LDS.128 in-place (0 extra regs).
                w0, w1, w2, w3 = ld_shared_v4_u32(k_row_ptr + Int32((j + 1) * 16))

            aq_byte = a_row * Int32(q_nope_bf16_stride * 2) + (
                k_base_dim + Int32(j * 16) + a_col
            ) * Int32(2)
            aq00, aq01, aq02, aq03 = ldmatrix_m8n8x4_b16(
                q_nope_bf16_g0_addr + aq_byte
            )
            aq10, aq11, aq12, aq13 = ldmatrix_m8n8x4_b16(
                q_nope_bf16_g1_addr + aq_byte
            )

            (
                acc0[at][0],
                acc0[at][1],
                acc0[at][2],
                acc0[at][3],
            ) = mma_m16n8k16_f32_bf16(
                acc0[at][0],
                acc0[at][1],
                acc0[at][2],
                acc0[at][3],
                ap00,
                ap01,
                ap02,
                ap03,
                bpv0,
                bpv1,
            )
            q00, q01, q02, q03 = mma_m16n8k16_f32_bf16(
                q00, q01, q02, q03, aq00, aq01, aq02, aq03, bqk0, bqk1
            )
            (
                acc1[at][0],
                acc1[at][1],
                acc1[at][2],
                acc1[at][3],
            ) = mma_m16n8k16_f32_bf16(
                acc1[at][0],
                acc1[at][1],
                acc1[at][2],
                acc1[at][3],
                ap10,
                ap11,
                ap12,
                ap13,
                bpv0,
                bpv1,
            )
            q10, q11, q12, q13 = mma_m16n8k16_f32_bf16(
                q10, q11, q12, q13, aq10, aq11, aq12, aq13, bqk0, bqk1
            )

        for at in cutlass.range_constexpr(n_acc_tiles):
            acc0_frag[at * 4 + 0] = acc0[at][0]
            acc0_frag[at * 4 + 1] = acc0[at][1]
            acc0_frag[at * 4 + 2] = acc0[at][2]
            acc0_frag[at * 4 + 3] = acc0[at][3]
            acc1_frag[at * 4 + 0] = acc1[at][0]
            acc1_frag[at * 4 + 1] = acc1[at][1]
            acc1_frag[at * 4 + 2] = acc1[at][2]
            acc1_frag[at * 4 + 3] = acc1[at][3]

        # Exchange k-split halves through the disjoint 4,096 B SMEM hole.
        send0, send1, send2, send3 = q10, q11, q12, q13
        keep0, keep1, keep2, keep3 = q00, q01, q02, q03
        if g_qk != Int32(0):
            send0, send1, send2, send3 = q00, q01, q02, q03
            keep0, keep1, keep2, keep3 = q10, q11, q12, q13
        st_addr = (
            scratch_addr
            + ((g_qk * Int32(4) + w_in_g) * Int32(32) + lane) * Int32(16)
        )
        st_shared_v4_u32(
            st_addr,
            f32_to_raw_bits(send0),
            f32_to_raw_bits(send1),
            f32_to_raw_bits(send2),
            f32_to_raw_bits(send3),
        )
        cute.arch.barrier(barrier_id=3, number_of_threads=math_threads)
        peer_half = g_qk ^ Int32(1)
        ld_addr = (
            scratch_addr
            + ((peer_half * Int32(4) + w_in_g) * Int32(32) + lane) * Int32(16)
        )
        r0, r1, r2, r3 = ld_shared_v4_u32(ld_addr)
        qk0_frag[0] = keep0 + u32_as_f32(r0)
        qk0_frag[1] = keep1 + u32_as_f32(r1)
        qk0_frag[2] = keep2 + u32_as_f32(r2)
        qk0_frag[3] = keep3 + u32_as_f32(r3)
    else:
        acc0_fb = [
            [
                acc0_frag[at * 4 + 0],
                acc0_frag[at * 4 + 1],
                acc0_frag[at * 4 + 2],
                acc0_frag[at * 4 + 3],
            ]
            for at in range(n_acc_tiles)
        ]
        acc1_fb = [
            [
                acc1_frag[at * 4 + 0],
                acc1_frag[at * 4 + 1],
                acc1_frag[at * 4 + 2],
                acc1_frag[at * 4 + 3],
            ]
            for at in range(n_acc_tiles)
        ]
        acc0_fb, acc1_fb = s6_xv_dsv41_source_mg2(
            acc0_fb,
            acc1_fb,
            sm_p_g0_addr,
            sm_p_g1_addr,
            kv_swa_cur_addr,
            warp_id,
            lane,
            n_v_chunks=n_v_chunks,
            v_chunk=quant_tile,
            bi=bi,
            n_warps=8,
            nt_per_warp_xv=nt_per_warp_xv,
            sm_p_stride=sm_p_stride,
            swa=True,
            n_hg=2,
            ks_start=0,
            ks_end=2,
            use_swa_valid_mask=True,
            swa_valid_mask=valid_mask_cur,
            contig_pv=contig_pv,
            predeq_pv=predeq_pv,
        )
        for at in cutlass.range_constexpr(n_acc_tiles):
            acc0_frag[at * 4 + 0] = acc0_fb[at][0]
            acc0_frag[at * 4 + 1] = acc0_fb[at][1]
            acc0_frag[at * 4 + 2] = acc0_fb[at][2]
            acc0_frag[at * 4 + 3] = acc0_fb[at][3]
            acc1_frag[at * 4 + 0] = acc1_fb[at][0]
            acc1_frag[at * 4 + 1] = acc1_fb[at][1]
            acc1_frag[at * 4 + 2] = acc1_fb[at][2]
            acc1_frag[at * 4 + 3] = acc1_fb[at][3]
        q00, q01, q02, q03, warp_mask8 = s1_qk_dsv41_swa32_mg2(
            q_nope_bf16_g0_addr,
            q_nope_bf16_g1_addr,
            kv_swa_nxt_addr,
            valid_mask_nxt,
            warp_id,
            lane,
            q_nope_bf16_stride=q_nope_bf16_stride,
            qk_prmt=qk_prmt,
            ksplit=True,
            scratch_addr=scratch_addr,
            need_pre_bar=False,
            math_threads=math_threads,
        )
        qk0_frag[0], qk0_frag[1], qk0_frag[2], qk0_frag[3] = q00, q01, q02, q03

    return warp_mask8


@cute.jit
def _compute_epilogue_inv_g_pair(
    global_max,
    global_sum,
    attn_sink: cute.Tensor,
    head_base: Int32,
    gid: Int32,
    *,
    valid_hpb: cutlass.Constexpr,
    has_attn_sink: cutlass.Constexpr,
):
    """Compute overflow-safe reciprocal normalizers for (gid, gid+8) heads."""
    lo_valid = gid < Int32(valid_hpb) if cutlass.const_expr(valid_hpb < 8) else True
    hi_valid = (
        (gid + Int32(8)) < Int32(valid_hpb)
        if cutlass.const_expr(8 < valid_hpb < 16)
        else True
    )
    inv_g0 = Float32(0.0)
    inv_g1 = Float32(0.0)
    if cutlass.const_expr(has_attn_sink):
        if lo_valid and global_sum[0] != Float32(0.0):
            s0 = Float32(attn_sink[head_base + gid]) * Float32(LOG2_E)
            new_m0 = fmax_f32(global_max[0], s0)
            prev_s0 = _exp2_approx_ftz_f32(global_max[0] - new_m0)
            sink_s0 = _exp2_approx_ftz_f32(s0 - new_m0)
            denom0 = global_sum[0] * prev_s0 + sink_s0
            if denom0 != Float32(0.0):
                inv_g0 = prev_s0 * rcp_approx_ftz(denom0)
        if cutlass.const_expr(valid_hpb > 8):
            if hi_valid and global_sum[1] != Float32(0.0):
                s1 = Float32(attn_sink[head_base + gid + Int32(8)]) * Float32(LOG2_E)
                new_m1 = fmax_f32(global_max[1], s1)
                prev_s1 = _exp2_approx_ftz_f32(global_max[1] - new_m1)
                sink_s1 = _exp2_approx_ftz_f32(s1 - new_m1)
                denom1 = global_sum[1] * prev_s1 + sink_s1
                if denom1 != Float32(0.0):
                    inv_g1 = prev_s1 * rcp_approx_ftz(denom1)
    else:
        if global_sum[0] != Float32(0.0):
            inv_g0 = rcp_approx_ftz(global_sum[0])
        if cutlass.const_expr(valid_hpb > 8):
            if global_sum[1] != Float32(0.0):
                inv_g1 = rcp_approx_ftz(global_sum[1])
    return inv_g0, inv_g1


@cute.jit
def _write_epilogue_lse_pair(
    global_max,
    global_sum,
    attn_sink: cute.Tensor,
    out_lse: cute.Tensor,
    head_base: Int32,
    gid: Int32,
    *,
    valid_hpb: cutlass.Constexpr,
    has_attn_sink: cutlass.Constexpr,
):
    """Write base-2 LSE (with optional overflow-safe sink fold) for (gid, gid+8)."""
    lo_valid = gid < Int32(valid_hpb) if cutlass.const_expr(valid_hpb < 8) else True
    hi_valid = (
        (gid + Int32(8)) < Int32(valid_hpb)
        if cutlass.const_expr(8 < valid_hpb < 16)
        else True
    )
    lse0 = Float32(_NEG_INF)
    lse1 = Float32(_NEG_INF)
    if global_sum[0] != Float32(0.0):
        lse0 = _log2_approx_ftz_f32(global_sum[0]) + global_max[0]
    if cutlass.const_expr(valid_hpb > 8):
        if global_sum[1] != Float32(0.0):
            lse1 = _log2_approx_ftz_f32(global_sum[1]) + global_max[1]
    if cutlass.const_expr(has_attn_sink):
        if lo_valid:
            sink0 = Float32(attn_sink[head_base + gid]) * Float32(LOG2_E)
            if lse0 != Float32(_NEG_INF):
                m0 = fmax_f32(lse0, sink0)
                lse0 = m0 + _log2_approx_ftz_f32(
                    Float32(1.0) + _exp2_approx_ftz_f32(fmin_f32(lse0, sink0) - m0)
                )
            else:
                lse0 = sink0
        if cutlass.const_expr(valid_hpb > 8):
            if hi_valid:
                sink1 = Float32(attn_sink[head_base + gid + Int32(8)]) * Float32(LOG2_E)
                if lse1 != Float32(_NEG_INF):
                    m1 = fmax_f32(lse1, sink1)
                    lse1 = m1 + _log2_approx_ftz_f32(
                        Float32(1.0)
                        + _exp2_approx_ftz_f32(fmin_f32(lse1, sink1) - m1)
                    )
                else:
                    lse1 = sink1
    if lo_valid:
        out_lse[gid] = lse0
    if cutlass.const_expr(valid_hpb > 8):
        if hi_valid:
            out_lse[gid + Int32(8)] = lse1


@cute.jit
def s7_epilogue_h32(
    acc0_frag: cute.Tensor,
    acc1_frag: cute.Tensor,
    gmax0,
    gsum0,
    gmax1,
    gsum1,
    out_o: cute.Tensor,
    out_lse0: cute.Tensor,
    out_lse1: cute.Tensor,
    attn_sink: cute.Tensor,
    head_base: Int32,
    warp_id: Int32,
    lane: Int32,
    staging_base_addr: Int32,
    *,
    n_v_chunks: cutlass.Constexpr,
    v_chunk: cutlass.Constexpr,
    nt_per_warp_xv: cutlass.Constexpr,
    d_v: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    has_attn_sink: cutlass.Constexpr,
    contiguous_warp_dims: cutlass.Constexpr = False,
    dsv41_contig_pv: cutlass.Constexpr = False,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
    coalesced_output: cutlass.Constexpr = True,
):
    """Single-pass BF16 epilogue using 1 barrier instead of 3.

    Stages all active heads x 512 BF16 (<= 32,768B <= kv_fp8 region) in one
    pass, syncs once at ``barrier_id``, and emits coalesced 128-bit streaming
    stores per math thread (or direct stores when output is strided).
    """
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    inv_g00, inv_g01 = _compute_epilogue_inv_g_pair(
        gmax0,
        gsum0,
        attn_sink,
        head_base,
        gid,
        valid_hpb=valid_hpb,
        has_attn_sink=has_attn_sink,
    )
    if cutlass.const_expr(two):
        inv_g10, inv_g11 = _compute_epilogue_inv_g_pair(
            gmax1,
            gsum1,
            attn_sink,
            head_base + Int32(16),
            gid,
            valid_hpb=16,
            has_attn_sink=has_attn_sink,
        )
    lo_valid = gid < Int32(valid_hpb) if cutlass.const_expr(valid_hpb < 8) else True
    hi_valid = (
        (gid + Int32(8)) < Int32(valid_hpb)
        if cutlass.const_expr(8 < valid_hpb < 16)
        else True
    )
    g1_stage_base = staging_base_addr + Int32(16 * d_v * 2)
    _ot = out_o.element_type
    for vc in cutlass.range_constexpr(n_v_chunks):
        for nt in cutlass.range_constexpr(nt_per_warp_xv):
            at = vc * nt_per_warp_xv + nt
            if cutlass.const_expr(dsv41_contig_pv):
                d0 = warp_id * Int32(64) + tid * Int32(16) + Int32(at) * Int32(2)
            elif cutlass.const_expr(contiguous_warp_dims):
                d0 = (
                    Int32(vc) * Int32(v_chunk)
                    + (warp_id * Int32(nt_per_warp_xv) + Int32(nt)) * Int32(8)
                    + tid * Int32(2)
                )
            else:
                d0 = (
                    Int32(vc) * Int32(v_chunk)
                    + (Int32(nt) * Int32(8) + warp_id) * Int32(8)
                    + tid * Int32(2)
                )
            if cutlass.const_expr(coalesced_output):
                row_lo_off = (gid * Int32(d_v) + d0) * Int32(2)
                row_hi_off = ((gid + Int32(8)) * Int32(d_v) + d0) * Int32(2)
                if lo_valid:
                    st_shared_bf16x2_from_f32(
                        staging_base_addr + row_lo_off,
                        acc0_frag[at * 4 + 0] * inv_g00,
                        acc0_frag[at * 4 + 1] * inv_g00,
                    )
                if cutlass.const_expr(hi0):
                    if hi_valid:
                        st_shared_bf16x2_from_f32(
                            staging_base_addr + row_hi_off,
                            acc0_frag[at * 4 + 2] * inv_g01,
                            acc0_frag[at * 4 + 3] * inv_g01,
                        )
                if cutlass.const_expr(two):
                    st_shared_bf16x2_from_f32(
                        g1_stage_base + row_lo_off,
                        acc1_frag[at * 4 + 0] * inv_g10,
                        acc1_frag[at * 4 + 1] * inv_g10,
                    )
                    st_shared_bf16x2_from_f32(
                        g1_stage_base + row_hi_off,
                        acc1_frag[at * 4 + 2] * inv_g11,
                        acc1_frag[at * 4 + 3] * inv_g11,
                    )
            else:
                if lo_valid:
                    out_o[gid, d0] = (acc0_frag[at * 4 + 0] * inv_g00).to(_ot)
                    out_o[gid, d0 + Int32(1)] = (
                        acc0_frag[at * 4 + 1] * inv_g00
                    ).to(_ot)
                if cutlass.const_expr(hi0):
                    if hi_valid:
                        out_o[gid + Int32(8), d0] = (
                            acc0_frag[at * 4 + 2] * inv_g01
                        ).to(_ot)
                        out_o[gid + Int32(8), d0 + Int32(1)] = (
                            acc0_frag[at * 4 + 3] * inv_g01
                        ).to(_ot)
                if cutlass.const_expr(two):
                    out_o[gid + Int32(16), d0] = (
                        acc1_frag[at * 4 + 0] * inv_g10
                    ).to(_ot)
                    out_o[gid + Int32(16), d0 + Int32(1)] = (
                        acc1_frag[at * 4 + 1] * inv_g10
                    ).to(_ot)
                    out_o[gid + Int32(24), d0] = (
                        acc1_frag[at * 4 + 2] * inv_g11
                    ).to(_ot)
                    out_o[gid + Int32(24), d0 + Int32(1)] = (
                        acc1_frag[at * 4 + 3] * inv_g11
                    ).to(_ot)
    if cutlass.const_expr(coalesced_output):
        cute.arch.barrier(barrier_id=barrier_id, number_of_threads=num_threads)

        n_heads_ep = 32 if n_hg == 2 else int(valid_hpb)
        stores_per_head = d_v // 8
        total_stores = n_heads_ep * stores_per_head
        store_steps = (total_stores + num_threads - 1) // num_threads
        tidx = warp_id * Int32(32) + lane
        for step in cutlass.range_constexpr(store_steps):
            store_idx = Int32(step * num_threads) + tidx
            if cutlass.const_expr(
                total_stores % num_threads == 0 or step + 1 < store_steps
            ):
                h = store_idx // Int32(stores_per_head)
                d8 = (store_idx - h * Int32(stores_per_head)) * Int32(8)
                v0, v1, v2, v3 = ld_shared_v4_u32(
                    staging_base_addr + (h * Int32(d_v) + d8) * Int32(2)
                )
                st_global_cs_v4_u32(
                    get_ptr_as_int64(out_o, h.to(Int64) * Int64(d_v) + d8.to(Int64)),
                    v0,
                    v1,
                    v2,
                    v3,
                )
            elif store_idx < Int32(total_stores):
                h = store_idx // Int32(stores_per_head)
                d8 = (store_idx - h * Int32(stores_per_head)) * Int32(8)
                v0, v1, v2, v3 = ld_shared_v4_u32(
                    staging_base_addr + (h * Int32(d_v) + d8) * Int32(2)
                )
                st_global_cs_v4_u32(
                    get_ptr_as_int64(out_o, h.to(Int64) * Int64(d_v) + d8.to(Int64)),
                    v0,
                    v1,
                    v2,
                    v3,
                )

    if warp_id == Int32(0) and tid == Int32(0):
        _write_epilogue_lse_pair(
            gmax0,
            gsum0,
            attn_sink,
            out_lse0,
            head_base,
            gid,
            valid_hpb=valid_hpb,
            has_attn_sink=has_attn_sink,
        )
        if cutlass.const_expr(two):
            _write_epilogue_lse_pair(
                gmax1,
                gsum1,
                attn_sink,
                out_lse1,
                head_base + Int32(16),
                gid,
                valid_hpb=16,
                has_attn_sink=has_attn_sink,
            )


@cute.jit
def _s7_direct_head_mxfp8_mg(
    acc_frag: cute.Tensor,
    inv_g: Float32,
    head_valid,
    h_local: Int32,
    head_base: Int32,
    token_idx: Int32,
    m_tiles: Int32,
    k_tiles: Int32,
    tile_m: Int32,
    row32: Int32,
    row4: Int32,
    values_base_ptr: Int64,
    scale_mma_base_ptr: Int64,
    values_stride_t: Int64,
    values_stride_g: Int64,
    warp_id: Int32,
    tid: Int32,
    cos_vals,
    sin_vals,
    *,
    acc_pair_off: cutlass.Constexpr,
    heads_per_group: cutlass.Constexpr,
    scale_stage_addr: Int32 = Int32(0),
    stage_stride: cutlass.Constexpr = 32,
    coal_s7_scales: cutlass.Constexpr = False,
):
    """Quantize & store one head's 64 warp dims directly from registers (0 SMEM, 0 BAR.SYNC)."""
    vals = []
    max_abs = Float32(0.0)
    for at in cutlass.range_constexpr(8):
        e, o = _round_f32x2_via_bf16(
            acc_frag[at * 4 + acc_pair_off] * inv_g,
            acc_frag[at * 4 + acc_pair_off + 1] * inv_g,
        )
        if warp_id == Int32(7):
            ck = cos_vals[at]
            sk = sin_vals[at]
            re = e * ck + o * sk
            ro = o * ck - e * sk
            e, o = re, ro
        vals.append(e)
        vals.append(o)
        max_abs = fmax_f32(max_abs, fmax_f32(fabs_f32(e), fabs_f32(o)))

    # 1x SHFL(offset=1) reduces across (tid=0,1) -> block 0 and (tid=2,3) -> block 1.
    max_abs = fmax_f32(max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=1))

    # Exact FAST_B16_SCALE matching _quantize_attention_inv_rope_to_tdg_kernel.
    max_bits = f32_to_raw_bits(max_abs)
    biased_exp = Int32((max_bits >> Uint32(23)) & Uint32(0xFF))
    mantissa = max_bits & Uint32(0x7FFFFF)
    scale_exp = biased_exp - Int32(135)
    if mantissa > Uint32(0x600000):
        scale_exp = scale_exp + Int32(1)
    if scale_exp < Int32(-127):
        scale_exp = Int32(-127)
    if scale_exp > Int32(127):
        scale_exp = Int32(127)
    if not (max_abs > Float32(0.0)):
        scale_exp = Int32(0)
    inv_scale_bits = Uint32(0x00400000)
    if scale_exp != Int32(127):
        inv_scale_bits = (Int32(127) - scale_exp).to(Uint32) << Uint32(23)
    inv_scale = u32_as_f32(inv_scale_bits)
    scale_u8 = (scale_exp + Int32(127)).to(Uint32) & Uint32(0xFF)
    # Deliver block-1 scale (tid=2) to tid=0 for one non-overlapping STG.CS.U16.
    sc_hi = cute.arch.shuffle_sync_bfly(scale_u8, offset=2)

    q0 = cvt_f32x4_to_e4m3x4(
        vals[0] * inv_scale,
        vals[1] * inv_scale,
        vals[2] * inv_scale,
        vals[3] * inv_scale,
    )
    q1 = cvt_f32x4_to_e4m3x4(
        vals[4] * inv_scale,
        vals[5] * inv_scale,
        vals[6] * inv_scale,
        vals[7] * inv_scale,
    )
    q2 = cvt_f32x4_to_e4m3x4(
        vals[8] * inv_scale,
        vals[9] * inv_scale,
        vals[10] * inv_scale,
        vals[11] * inv_scale,
    )
    q3 = cvt_f32x4_to_e4m3x4(
        vals[12] * inv_scale,
        vals[13] * inv_scale,
        vals[14] * inv_scale,
        vals[15] * inv_scale,
    )

    if head_valid:
        h_global = head_base + h_local
        group = h_global // Int32(heads_per_group)
        head_in_group = h_global - group * Int32(heads_per_group)
        val_head_ptr = (
            values_base_ptr
            + group.to(Int64) * values_stride_g
            + token_idx.to(Int64) * values_stride_t
            + head_in_group.to(Int64) * Int64(512)
        )
        _st_global_cs_v4_u32(
            val_head_ptr + (warp_id * Int32(64) + tid * Int32(16)).to(Int64),
            q0,
            q1,
            q2,
            q3,
        )
        if tid == Int32(0):
            sc_u16 = (scale_u8 & Uint32(0xFF)) | ((sc_hi & Uint32(0xFF)) << Uint32(8))
            if cutlass.const_expr(coal_s7_scales):
                st_shared_u32(
                    scale_stage_addr
                    + (warp_id * Int32(stage_stride) + h_local) * Int32(4),
                    sc_u16,
                )
            else:
                tk_in_head = warp_id >> Int32(1)
                half_tk = warp_id & Int32(1)
                tile_k = head_in_group * Int32(4) + tk_in_head
                scale_off = (
                    (
                        (
                            (group.to(Int64) * m_tiles.to(Int64) + tile_m.to(Int64))
                            * k_tiles.to(Int64)
                            + tile_k.to(Int64)
                        )
                        * Int64(32)
                        + row32.to(Int64)
                    )
                    * Int64(4)
                    + row4.to(Int64)
                ) * Int64(4) + (half_tk * Int32(2)).to(Int64)
                _st_global_cs_u16(scale_mma_base_ptr + scale_off, sc_u16)


@cute.jit
def s7_epilogue_mxfp8_inv_rope_mg(
    acc0_frag: cute.Tensor,
    acc1_frag: cute.Tensor,
    gmax0,
    gsum0,
    gmax1,
    gsum1,
    out_mxfp8_values: cute.Tensor,
    out_mxfp8_scale_mma: cute.Tensor,
    inv_rope_angles_row: cute.Tensor,
    out_lse0: cute.Tensor,
    out_lse1: cute.Tensor,
    attn_sink: cute.Tensor,
    token_idx: Int32,
    head_base: Int32,
    m_tiles: Int32,
    values_stride_t: Int64,
    values_stride_g: Int64,
    warp_id: Int32,
    lane: Int32,
    staging_base_addr: Int32,
    *,
    n_hg: cutlass.Constexpr,
    valid_hpb: cutlass.Constexpr,
    n_v_chunks: cutlass.Constexpr,
    v_chunk: cutlass.Constexpr,
    nt_per_warp_xv: cutlass.Constexpr,
    d_v: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    has_attn_sink: cutlass.Constexpr,
    heads_per_group: cutlass.Constexpr,
    coherent_angles: cutlass.Constexpr = False,
    dsv41_contig_pv: cutlass.Constexpr = False,
    direct_s7: cutlass.Constexpr = False,
    reduce_stage_addr: Int32 = Int32(0),
    coal_s7_scales: cutlass.Constexpr = False,
):
    """Fused inverse-RoPE (dims [448, 512)) + block-32 MXFP8 TDG epilogue.

    Stages normalized BF16 outputs into ``kv_fp8`` (32,768B for mg2, 16,384B
    for mg1 — 0 extra SMEM), applies exact inverse RoPE on dims [448, 512)
    matching ``_quantize_attention_inv_rope_to_tdg_kernel``, computes exact
    ``FAST_B16_SCALE`` UE8M0 scales via 8-lane butterfly max, converts via
    ``cvt.rn.satfinite.e4m3x2.f32``, and writes coalesced 128B E4M3 rows +
    packed 4-byte MMA-swizzled UE8M0 scales directly to global memory.
    """
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    inv_g00, inv_g01 = _compute_epilogue_inv_g_pair(
        gmax0,
        gsum0,
        attn_sink,
        head_base,
        gid,
        valid_hpb=valid_hpb,
        has_attn_sink=has_attn_sink,
    )
    if cutlass.const_expr(n_hg == 2):
        inv_g10, inv_g11 = _compute_epilogue_inv_g_pair(
            gmax1,
            gsum1,
            attn_sink,
            head_base + Int32(16),
            gid,
            valid_hpb=16,
            has_attn_sink=has_attn_sink,
        )
    lo_valid = gid < Int32(valid_hpb) if cutlass.const_expr(valid_hpb < 8) else True
    hi_valid = (
        (gid + Int32(8)) < Int32(valid_hpb)
        if cutlass.const_expr(8 < valid_hpb < 16)
        else True
    )
    k_tiles = Int32(heads_per_group * 4)
    tile_m = token_idx >> Int32(7)
    row4 = (token_idx >> Int32(5)) & Int32(3)
    row32 = token_idx & Int32(31)
    values_base_ptr = get_ptr_as_int64(out_mxfp8_values, Int64(0))
    scale_mma_base_ptr = get_ptr_as_int64(out_mxfp8_scale_mma, Int64(0))

    if cutlass.const_expr(
        direct_s7
        and dsv41_contig_pv
        and n_v_chunks == 8
        and nt_per_warp_xv == 1
        and d_v == 512
    ):
        # Wave 30.9 PF30.9-3C: zero-SMEM direct-register MXFP8 inv-RoPE epilogue.
        # Each warp owns 64 contiguous dims (tid=0,1 -> block 0; tid=2,3 -> block 1),
        # eliminating all 32 bank-conflicted STS.32, BAR.SYNC, and 16 LDS.64.
        c0 = Float32(1.0)
        c1 = Float32(1.0)
        c2 = Float32(1.0)
        c3 = Float32(1.0)
        c4 = Float32(1.0)
        c5 = Float32(1.0)
        c6 = Float32(1.0)
        c7 = Float32(1.0)
        s0 = Float32(0.0)
        s1 = Float32(0.0)
        s2 = Float32(0.0)
        s3 = Float32(0.0)
        s4 = Float32(0.0)
        s5 = Float32(0.0)
        s6 = Float32(0.0)
        s7 = Float32(0.0)
        if warp_id == Int32(7):
            pair0 = tid * Int32(8)
            cp0 = get_ptr_as_int64(inv_rope_angles_row, pair0)
            cp1 = get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(4))
            sp0 = get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(32))
            sp1 = get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(36))
            if cutlass.const_expr(coherent_angles):
                cu0, cu1, cu2, cu3 = ld_global_v4_u32(cp0)
                cu4, cu5, cu6, cu7 = ld_global_v4_u32(cp1)
                su0, su1, su2, su3 = ld_global_v4_u32(sp0)
                su4, su5, su6, su7 = ld_global_v4_u32(sp1)
            else:
                cu0, cu1, cu2, cu3 = ld_global_nc_v4_u32(cp0)
                cu4, cu5, cu6, cu7 = ld_global_nc_v4_u32(cp1)
                su0, su1, su2, su3 = ld_global_nc_v4_u32(sp0)
                su4, su5, su6, su7 = ld_global_nc_v4_u32(sp1)
            c0, c1, c2, c3 = (
                u32_as_f32(cu0),
                u32_as_f32(cu1),
                u32_as_f32(cu2),
                u32_as_f32(cu3),
            )
            c4, c5, c6, c7 = (
                u32_as_f32(cu4),
                u32_as_f32(cu5),
                u32_as_f32(cu6),
                u32_as_f32(cu7),
            )
            s0, s1, s2, s3 = (
                u32_as_f32(su0),
                u32_as_f32(su1),
                u32_as_f32(su2),
                u32_as_f32(su3),
            )
            s4, s5, s6, s7 = (
                u32_as_f32(su4),
                u32_as_f32(su5),
                u32_as_f32(su6),
                u32_as_f32(su7),
            )
        cos_vals = (c0, c1, c2, c3, c4, c5, c6, c7)
        sin_vals = (s0, s1, s2, s3, s4, s5, s6, s7)
        s7_stage_stride = cutlass.const_expr(32 if n_hg == 2 else 16)
        _s7_direct_head_mxfp8_mg(
            acc0_frag,
            inv_g00,
            lo_valid,
            gid,
            head_base,
            token_idx,
            m_tiles,
            k_tiles,
            tile_m,
            row32,
            row4,
            values_base_ptr,
            scale_mma_base_ptr,
            values_stride_t,
            values_stride_g,
            warp_id,
            tid,
            cos_vals,
            sin_vals,
            acc_pair_off=0,
            heads_per_group=heads_per_group,
            scale_stage_addr=reduce_stage_addr,
            stage_stride=s7_stage_stride,
            coal_s7_scales=coal_s7_scales,
        )
        if cutlass.const_expr(valid_hpb > 8):
            _s7_direct_head_mxfp8_mg(
                acc0_frag,
                inv_g01,
                hi_valid,
                gid + Int32(8),
                head_base,
                token_idx,
                m_tiles,
                k_tiles,
                tile_m,
                row32,
                row4,
                values_base_ptr,
                scale_mma_base_ptr,
                values_stride_t,
                values_stride_g,
                warp_id,
                tid,
                cos_vals,
                sin_vals,
                acc_pair_off=2,
                heads_per_group=heads_per_group,
                scale_stage_addr=reduce_stage_addr,
                stage_stride=s7_stage_stride,
                coal_s7_scales=coal_s7_scales,
            )
        if cutlass.const_expr(n_hg == 2):
            _s7_direct_head_mxfp8_mg(
                acc1_frag,
                inv_g10,
                True,
                gid + Int32(16),
                head_base,
                token_idx,
                m_tiles,
                k_tiles,
                tile_m,
                row32,
                row4,
                values_base_ptr,
                scale_mma_base_ptr,
                values_stride_t,
                values_stride_g,
                warp_id,
                tid,
                cos_vals,
                sin_vals,
                acc_pair_off=0,
                heads_per_group=heads_per_group,
                scale_stage_addr=reduce_stage_addr,
                stage_stride=s7_stage_stride,
                coal_s7_scales=coal_s7_scales,
            )
            _s7_direct_head_mxfp8_mg(
                acc1_frag,
                inv_g11,
                True,
                gid + Int32(24),
                head_base,
                token_idx,
                m_tiles,
                k_tiles,
                tile_m,
                row32,
                row4,
                values_base_ptr,
                scale_mma_base_ptr,
                values_stride_t,
                values_stride_g,
                warp_id,
                tid,
                cos_vals,
                sin_vals,
                acc_pair_off=2,
                heads_per_group=heads_per_group,
                scale_stage_addr=reduce_stage_addr,
                stage_stride=s7_stage_stride,
                coal_s7_scales=coal_s7_scales,
            )
        if cutlass.const_expr(coal_s7_scales):
            # Wave 32-3D: flush 128 conflict-free 4-byte STG.CS.U32 scale_mma
            # words from dead reduce buffer (0 B extra SMEM, eliminates 16x
            # STG.CS.U16 write amplification and dual-warp RMW contention).
            cute.arch.barrier(barrier_id=barrier_id, number_of_threads=num_threads)
            if warp_id < Int32(4):
                h_loc = lane
                if cutlass.const_expr(n_hg == 2 and valid_hpb == 16):
                    h_ok = True
                elif cutlass.const_expr(n_hg == 2):
                    h_ok = (h_loc < Int32(valid_hpb)) | (h_loc >= Int32(16))
                else:
                    h_ok = h_loc < Int32(valid_hpb)
                if h_ok:
                    w_even = warp_id * Int32(2)
                    lo_u16 = ld_shared_u32(
                        reduce_stage_addr
                        + (w_even * Int32(s7_stage_stride) + h_loc) * Int32(4)
                    )
                    hi_u16 = ld_shared_u32(
                        reduce_stage_addr
                        + ((w_even + Int32(1)) * Int32(s7_stage_stride) + h_loc)
                        * Int32(4)
                    )
                    sc_u32 = (lo_u16 & Uint32(0xFFFF)) | (
                        (hi_u16 & Uint32(0xFFFF)) << Uint32(16)
                    )
                    h_global = head_base + h_loc
                    group = h_global // Int32(heads_per_group)
                    head_in_group = h_global - group * Int32(heads_per_group)
                    tile_k = head_in_group * Int32(4) + warp_id
                    scale_off = (
                        (
                            (
                                (
                                    group.to(Int64) * m_tiles.to(Int64)
                                    + tile_m.to(Int64)
                                )
                                * k_tiles.to(Int64)
                                + tile_k.to(Int64)
                            )
                            * Int64(32)
                            + row32.to(Int64)
                        )
                        * Int64(4)
                        + row4.to(Int64)
                    ) * Int64(4)
                    _st_global_cs_u32(scale_mma_base_ptr + scale_off, sc_u32)
    else:
        g1_stage_base = staging_base_addr + Int32(16 * d_v * 2)
        for vc in cutlass.range_constexpr(n_v_chunks):
            for nt in cutlass.range_constexpr(nt_per_warp_xv):
                at = vc * nt_per_warp_xv + nt
                if cutlass.const_expr(dsv41_contig_pv):
                    d0 = warp_id * Int32(64) + tid * Int32(16) + Int32(at) * Int32(2)
                else:
                    d0 = (
                        Int32(vc) * Int32(v_chunk)
                        + (Int32(nt) * Int32(8) + warp_id) * Int32(8)
                        + tid * Int32(2)
                    )
                row_lo_off = (gid * Int32(d_v) + d0) * Int32(2)
                row_hi_off = ((gid + Int32(8)) * Int32(d_v) + d0) * Int32(2)
                if lo_valid:
                    st_shared_bf16x2_from_f32(
                        staging_base_addr + row_lo_off,
                        acc0_frag[at * 4 + 0] * inv_g00,
                        acc0_frag[at * 4 + 1] * inv_g00,
                    )
                if cutlass.const_expr(valid_hpb > 8):
                    if hi_valid:
                        st_shared_bf16x2_from_f32(
                            staging_base_addr + row_hi_off,
                            acc0_frag[at * 4 + 2] * inv_g01,
                            acc0_frag[at * 4 + 3] * inv_g01,
                        )
                if cutlass.const_expr(n_hg == 2):
                    st_shared_bf16x2_from_f32(
                        g1_stage_base + row_lo_off,
                        acc1_frag[at * 4 + 0] * inv_g10,
                        acc1_frag[at * 4 + 1] * inv_g10,
                    )
                    st_shared_bf16x2_from_f32(
                        g1_stage_base + row_hi_off,
                        acc1_frag[at * 4 + 2] * inv_g11,
                        acc1_frag[at * 4 + 3] * inv_g11,
                    )
        cute.arch.barrier(barrier_id=barrier_id, number_of_threads=num_threads)

        # Preload inverse-RoPE (cos, sin) pairs once for lanes 16..31 (reused across
        # all heads owned by this warp on tile_k_in_head == 3 -> dims [448, 512)).
        cos0 = Float32(1.0)
        cos1 = Float32(1.0)
        sin0 = Float32(0.0)
        sin1 = Float32(0.0)
        is_rope_lane = lane >= Int32(16)
        if is_rope_lane:
            pair0 = (lane - Int32(16)) * Int32(2)
            c_ptr0 = get_ptr_as_int64(inv_rope_angles_row, pair0)
            c_ptr1 = get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(1))
            s_ptr0 = get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(32))
            s_ptr1 = get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(33))
            cos0 = u32_as_f32(_ld_global_u32_opt(c_ptr0, coherent_loads=coherent_angles))
            cos1 = u32_as_f32(_ld_global_u32_opt(c_ptr1, coherent_loads=coherent_angles))
            sin0 = u32_as_f32(_ld_global_u32_opt(s_ptr0, coherent_loads=coherent_angles))
            sin1 = u32_as_f32(_ld_global_u32_opt(s_ptr1, coherent_loads=coherent_angles))

        n_heads_cta = 64 if n_hg == 4 else (32 if n_hg == 2 else int(valid_hpb))
        heads_per_warp = n_heads_cta // 8

        warp_sc = Uint32(0)
        for hi in cutlass.range_constexpr(heads_per_warp):
            h_local = warp_id * Int32(heads_per_warp) + Int32(hi)
            h_global = head_base + h_local
            group = h_global // Int32(heads_per_group)
            head_in_group = h_global - group * Int32(heads_per_group)
            val_head_ptr = (
                values_base_ptr
                + group.to(Int64) * values_stride_g
                + token_idx.to(Int64) * values_stride_t
                + head_in_group.to(Int64) * Int64(512)
            )
            smem_head_addr = staging_base_addr + h_local * Int32(d_v * 2)
            for tk_in_head in cutlass.range_constexpr(4):
                # 32 lanes x 4 elements = 128 elements = 4 MXFP8 blocks (k4 = 0..3).
                v0, v1 = ld_shared_v2_u32(
                    smem_head_addr + Int32(tk_in_head * 128 * 2) + lane * Int32(8)
                )
                e0 = u32_as_f32(v0 << Uint32(16))
                o0 = u32_as_f32(v0 & Uint32(0xFFFF0000))
                e1 = u32_as_f32(v1 << Uint32(16))
                o1 = u32_as_f32(v1 & Uint32(0xFFFF0000))
                if cutlass.const_expr(tk_in_head == 3):
                    if is_rope_lane:
                        re0 = e0 * cos0 + o0 * sin0
                        ro0 = o0 * cos0 - e0 * sin0
                        re1 = e1 * cos1 + o1 * sin1
                        ro1 = o1 * cos1 - e1 * sin1
                        e0, o0, e1, o1 = re0, ro0, re1, ro1

                max_abs = fmax_f32(
                    fmax_f32(fabs_f32(e0), fabs_f32(o0)),
                    fmax_f32(fabs_f32(e1), fabs_f32(o1)),
                )
                max_abs = fmax_f32(max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=4))
                max_abs = fmax_f32(max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=2))
                max_abs = fmax_f32(max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=1))

                # Exact FAST_B16_SCALE matching _quantize_attention_inv_rope_to_tdg_kernel.
                max_bits = f32_to_raw_bits(max_abs)
                biased_exp = Int32((max_bits >> Uint32(23)) & Uint32(0xFF))
                mantissa = max_bits & Uint32(0x7FFFFF)
                scale_exp = biased_exp - Int32(135)
                if mantissa > Uint32(0x600000):
                    scale_exp = scale_exp + Int32(1)
                if scale_exp < Int32(-127):
                    scale_exp = Int32(-127)
                if scale_exp > Int32(127):
                    scale_exp = Int32(127)
                if not (max_abs > Float32(0.0)):
                    scale_exp = Int32(0)
                inv_scale_bits = Uint32(0x00400000)
                if scale_exp != Int32(127):
                    inv_scale_bits = (Int32(127) - scale_exp).to(Uint32) << Uint32(23)
                inv_scale = u32_as_f32(inv_scale_bits)
                scale_u8 = (scale_exp + Int32(127)).to(Uint32) & Uint32(0xFF)

                q_u32 = cvt_f32x4_to_e4m3x4(
                    e0 * inv_scale, o0 * inv_scale, e1 * inv_scale, o1 * inv_scale
                )
                _st_global_cs_u32(
                    val_head_ptr
                    + Int64(tk_in_head * 128)
                    + lane.to(Int64) * Int64(4),
                    q_u32,
                )

                # Pack all 4 block scales via 2 butterfly OR-shuffles and stage
                # into lane (hi * 4 + tk_in_head) for a single warp-parallel store.
                sc_b = scale_u8 << ((lane >> Int32(3)).to(Uint32) * Uint32(8))
                sc_b = sc_b | cute.arch.shuffle_sync_bfly(sc_b, offset=16)
                sc_packed = sc_b | cute.arch.shuffle_sync_bfly(sc_b, offset=8)
                if lane == Int32(hi * 4 + tk_in_head):
                    warp_sc = sc_packed

        n_scale_stores = heads_per_warp * 4
        if lane < Int32(n_scale_stores):
            hi_s = lane >> Int32(2)
            tk_s = lane & Int32(3)
            h_global_s = head_base + warp_id * Int32(heads_per_warp) + hi_s
            group_s = h_global_s // Int32(heads_per_group)
            head_in_group_s = h_global_s - group_s * Int32(heads_per_group)
            tile_k_s = head_in_group_s * Int32(4) + tk_s
            scale_off = (
                (
                    (
                        (group_s.to(Int64) * m_tiles.to(Int64) + tile_m.to(Int64))
                        * k_tiles.to(Int64)
                        + tile_k_s.to(Int64)
                    )
                    * Int64(32)
                    + row32.to(Int64)
                )
                * Int64(4)
                + row4.to(Int64)
            ) * Int64(4)
            _st_global_cs_u32(scale_mma_base_ptr + scale_off, warp_sc)

    if warp_id == Int32(0) and tid == Int32(0):
        _write_epilogue_lse_pair(
            gmax0,
            gsum0,
            attn_sink,
            out_lse0,
            head_base,
            gid,
            valid_hpb=valid_hpb,
            has_attn_sink=has_attn_sink,
        )
        if cutlass.const_expr(n_hg == 2):
            _write_epilogue_lse_pair(
                gmax1,
                gsum1,
                attn_sink,
                out_lse1,
                head_base + Int32(16),
                gid,
                valid_hpb=16,
                has_attn_sink=has_attn_sink,
            )


@cute.jit
def s7_empty_row_zero_store_mg(
    output: cute.Tensor,
    out_mxfp8_values: cute.Tensor,
    out_mxfp8_scale_mma: cute.Tensor,
    out_lse0: cute.Tensor,
    out_lse1: cute.Tensor,
    attn_sink: cute.Tensor,
    token_idx: Int32,
    head_base: Int32,
    m_tiles: Int32,
    values_stride_t: Int64,
    values_stride_g: Int64,
    warp_id: Int32,
    lane: Int32,
    *,
    n_hg: cutlass.Constexpr,
    valid_hpb: cutlass.Constexpr,
    d_v: cutlass.Constexpr,
    output_stride_row: cutlass.Constexpr,
    output_stride_head: cutlass.Constexpr,
    output_stride_dim: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    has_attn_sink: cutlass.Constexpr,
    fuse_mxfp8_out: cutlass.Constexpr,
    heads_per_group: cutlass.Constexpr,
    out_lse2=None,
    out_lse3=None,
):
    """Direct zero-store fast exit for empty rows (loop_tiles == 0).

    Skips Q loading, accumulator init, softmax finalize, and SMEM staging.
    """
    n_heads_cta = 64 if n_hg == 4 else (32 if n_hg == 2 else int(valid_hpb))
    tidx = warp_id * Int32(32) + lane
    if cutlass.const_expr(fuse_mxfp8_out):
        heads_per_warp = n_heads_cta // 8
        k_tiles = Int32(heads_per_group * 4)
        tile_m = token_idx >> Int32(7)
        row4 = (token_idx >> Int32(5)) & Int32(3)
        row32 = token_idx & Int32(31)
        values_base_ptr = get_ptr_as_int64(out_mxfp8_values, Int64(0))
        scale_mma_base_ptr = get_ptr_as_int64(out_mxfp8_scale_mma, Int64(0))
        for hi in cutlass.range_constexpr(heads_per_warp):
            h_local = warp_id * Int32(heads_per_warp) + Int32(hi)
            h_global = head_base + h_local
            group = h_global // Int32(heads_per_group)
            head_in_group = h_global - group * Int32(heads_per_group)
            val_head_ptr = (
                values_base_ptr
                + group.to(Int64) * values_stride_g
                + token_idx.to(Int64) * values_stride_t
                + head_in_group.to(Int64) * Int64(512)
            )
            for tk_in_head in cutlass.range_constexpr(4):
                _st_global_cs_u32(
                    val_head_ptr
                    + Int64(tk_in_head * 128)
                    + lane.to(Int64) * Int64(4),
                    Uint32(0),
                )
        n_scale_stores = heads_per_warp * 4
        if lane < Int32(n_scale_stores):
            hi_s = lane >> Int32(2)
            tk_s = lane & Int32(3)
            h_global_s = head_base + warp_id * Int32(heads_per_warp) + hi_s
            group_s = h_global_s // Int32(heads_per_group)
            head_in_group_s = h_global_s - group_s * Int32(heads_per_group)
            tile_k_s = head_in_group_s * Int32(4) + tk_s
            scale_off = (
                (
                    (
                        (group_s.to(Int64) * m_tiles.to(Int64) + tile_m.to(Int64))
                        * k_tiles.to(Int64)
                        + tile_k_s.to(Int64)
                    )
                    * Int64(32)
                    + row32.to(Int64)
                )
                * Int64(4)
                + row4.to(Int64)
            ) * Int64(4)
            _st_global_cs_u32(
                scale_mma_base_ptr + scale_off, Uint32(0x7F7F7F7F)
            )
    elif cutlass.const_expr(output_stride_dim == 1 and output_stride_head == d_v):
        out_base_ptr = get_ptr_as_int64(
            output,
            token_idx.to(Int64) * Int64(output_stride_row)
            + head_base.to(Int64) * Int64(output_stride_head),
        )
        stores_per_head = d_v // 8
        total_stores = n_heads_cta * stores_per_head
        store_steps = total_stores // num_threads
        for step in cutlass.range_constexpr(store_steps):
            store_idx = Int32(step * num_threads) + tidx
            st_global_cs_v4_u32(
                out_base_ptr + store_idx.to(Int64) * Int64(16),
                Uint32(0),
                Uint32(0),
                Uint32(0),
                Uint32(0),
            )
    else:
        total_elems = n_heads_cta * d_v
        idx = tidx
        while idx < Int32(total_elems):
            h = idx // Int32(d_v)
            d = idx - h * Int32(d_v)
            output[token_idx, head_base + h, d] = cutlass.BFloat16(0.0)
            idx += Int32(num_threads)

    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    if warp_id == Int32(0) and tid == Int32(0):
        zero_max = [Float32(-1e30), Float32(-1e30)]
        zero_sum = [Float32(0.0), Float32(0.0)]
        _write_epilogue_lse_pair(
            zero_max,
            zero_sum,
            attn_sink,
            out_lse0,
            head_base,
            gid,
            valid_hpb=valid_hpb,
            has_attn_sink=has_attn_sink,
        )
        if cutlass.const_expr(n_hg >= 2):
            _write_epilogue_lse_pair(
                zero_max,
                zero_sum,
                attn_sink,
                out_lse1,
                head_base + Int32(16),
                gid,
                valid_hpb=16,
                has_attn_sink=has_attn_sink,
            )
        if cutlass.const_expr(n_hg == 4):
            _write_epilogue_lse_pair(
                zero_max,
                zero_sum,
                attn_sink,
                out_lse2,
                head_base + Int32(32),
                gid,
                valid_hpb=16,
                has_attn_sink=has_attn_sink,
            )
            _write_epilogue_lse_pair(
                zero_max,
                zero_sum,
                attn_sink,
                out_lse3,
                head_base + Int32(48),
                gid,
                valid_hpb=16,
                has_attn_sink=has_attn_sink,
            )


@cute.jit
def prefetch_kv_rope_regs_dsv4(
    rope_base_ptr: Int64,
    lane: Int32,
    *,
    d_rope: cutlass.Constexpr,
    coherent_loads: cutlass.Constexpr = False,
):
    """Prefetch one candidate's KV-RoPE B operands before the NoPE MMAs."""
    tid = lane & Int32(3)
    regs = cute.make_rmem_tensor((d_rope // 16 * 2,), Uint32)
    for ks in cutlass.range_constexpr(d_rope // 16):
        ko = Int32(ks) * Int32(16)
        base = ks * 2
        regs[base + 0] = _ld_global_u32_opt(
            rope_base_ptr + Int64(ko + tid * Int32(2)) * Int64(2),
            coherent_loads=coherent_loads,
        )
        regs[base + 1] = _ld_global_u32_opt(
            rope_base_ptr + Int64(ko + Int32(8) + tid * Int32(2)) * Int64(2),
            coherent_loads=coherent_loads,
        )
    return regs


@cute.jit
def s2_qk_rope_prefetched_mg_dsv4_scalar(
    qk0,
    qk1,
    q000: Uint32,
    q001: Uint32,
    q002: Uint32,
    q003: Uint32,
    q010: Uint32,
    q011: Uint32,
    q012: Uint32,
    q013: Uint32,
    q020: Uint32,
    q021: Uint32,
    q022: Uint32,
    q023: Uint32,
    q030: Uint32,
    q031: Uint32,
    q032: Uint32,
    q033: Uint32,
    q100: Uint32,
    q101: Uint32,
    q102: Uint32,
    q103: Uint32,
    q110: Uint32,
    q111: Uint32,
    q112: Uint32,
    q113: Uint32,
    q120: Uint32,
    q121: Uint32,
    q122: Uint32,
    q123: Uint32,
    q130: Uint32,
    q131: Uint32,
    q132: Uint32,
    q133: Uint32,
    kv_rope_regs,
    *,
    n_hg: cutlass.Constexpr = 2,
):
    """DSV4 BF16 QK-RoPE with persistent Q fragments as scalar SSA values.

    The CuTe lowering makes a Q-fragment list/tensor that crosses the dynamic
    candidate loop addressable, which generates a local-memory store in the
    prologue and a local-memory reload on every tile. Keep all 32 fragments as
    explicit operands through the four fixed DSV4 RoPE MMAs instead. The MMA
    helper is inline PTX, so this is also an explicit register-allocation
    boundary for LLVM/ptxas without adding any capture-time state.
    """
    qk0[0], qk0[1], qk0[2], qk0[3] = mma_m16n8k16_f32_bf16(
        qk0[0],
        qk0[1],
        qk0[2],
        qk0[3],
        q000,
        q001,
        q002,
        q003,
        kv_rope_regs[0],
        kv_rope_regs[1],
    )
    qk0[0], qk0[1], qk0[2], qk0[3] = mma_m16n8k16_f32_bf16(
        qk0[0],
        qk0[1],
        qk0[2],
        qk0[3],
        q010,
        q011,
        q012,
        q013,
        kv_rope_regs[2],
        kv_rope_regs[3],
    )
    qk0[0], qk0[1], qk0[2], qk0[3] = mma_m16n8k16_f32_bf16(
        qk0[0],
        qk0[1],
        qk0[2],
        qk0[3],
        q020,
        q021,
        q022,
        q023,
        kv_rope_regs[4],
        kv_rope_regs[5],
    )
    qk0[0], qk0[1], qk0[2], qk0[3] = mma_m16n8k16_f32_bf16(
        qk0[0],
        qk0[1],
        qk0[2],
        qk0[3],
        q030,
        q031,
        q032,
        q033,
        kv_rope_regs[6],
        kv_rope_regs[7],
    )
    if cutlass.const_expr(n_hg == 2):
        qk1[0], qk1[1], qk1[2], qk1[3] = mma_m16n8k16_f32_bf16(
            qk1[0],
            qk1[1],
            qk1[2],
            qk1[3],
            q100,
            q101,
            q102,
            q103,
            kv_rope_regs[0],
            kv_rope_regs[1],
        )
        qk1[0], qk1[1], qk1[2], qk1[3] = mma_m16n8k16_f32_bf16(
            qk1[0],
            qk1[1],
            qk1[2],
            qk1[3],
            q110,
            q111,
            q112,
            q113,
            kv_rope_regs[2],
            kv_rope_regs[3],
        )
        qk1[0], qk1[1], qk1[2], qk1[3] = mma_m16n8k16_f32_bf16(
            qk1[0],
            qk1[1],
            qk1[2],
            qk1[3],
            q120,
            q121,
            q122,
            q123,
            kv_rope_regs[4],
            kv_rope_regs[5],
        )
        qk1[0], qk1[1], qk1[2], qk1[3] = mma_m16n8k16_f32_bf16(
            qk1[0],
            qk1[1],
            qk1[2],
            qk1[3],
            q130,
            q131,
            q132,
            q133,
            kv_rope_regs[6],
            kv_rope_regs[7],
        )
    return qk0, qk1


@cute.jit
def s2_qk_rope_shared_prefetched_mg_dsv4(
    qk0,
    qk1,
    q_rope_g0_addr: Int32,
    q_rope_g1_addr: Int32,
    kv_rope_regs,
    lane: Int32,
    *,
    d_rope: cutlass.Constexpr,
    q_rope_stride: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
):
    """BF16 QK-RoPE with persistent shared Q and prefetched KV operands."""
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)
    for ks in cutlass.range_constexpr(d_rope // 16):
        ko = Int32(ks) * Int32(16)
        a_byte = (a_row * Int32(q_rope_stride) + (ko + a_col)) * Int32(2)
        bbase = ks * 2
        a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(q_rope_g0_addr + a_byte)
        qk0[0], qk0[1], qk0[2], qk0[3] = mma_m16n8k16_f32_bf16(
            qk0[0],
            qk0[1],
            qk0[2],
            qk0[3],
            a00,
            a01,
            a02,
            a03,
            kv_rope_regs[bbase + 0],
            kv_rope_regs[bbase + 1],
        )
        if cutlass.const_expr(n_hg == 2):
            a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(q_rope_g1_addr + a_byte)
            qk1[0], qk1[1], qk1[2], qk1[3] = mma_m16n8k16_f32_bf16(
                qk1[0],
                qk1[1],
                qk1[2],
                qk1[3],
                a10,
                a11,
                a12,
                a13,
                kv_rope_regs[bbase + 0],
                kv_rope_regs[bbase + 1],
            )
    return qk0, qk1


@cute.jit
def s2_qk_rope_regs_mg_dsv4(
    qk0,
    qk1,
    q_rope_regs0,
    q_rope_regs1,
    kv_cache_u8: cute.Tensor,
    index_base_ptr: Int64,
    warp_first_cand: Int32,
    lane: Int32,
    page_block_size: Int32,
    stride_kv_block: Int64,
    *,
    d_rope: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    coherent_loads: cutlass.Constexpr = False,
):
    """Fused BF16 QK-RoPE with interleaved B loads for non-dual SWA."""
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    entry = warp_first_cand + gid
    idx = _ld_global_index_i32(index_base_ptr, entry, coherent_loads=coherent_loads)
    rope_base = _dsv4_rope_base_off(idx, page_block_size, stride_kv_block)

    for ks in cutlass.range_constexpr(d_rope // 16):
        ko = Int32(ks) * Int32(16)
        b0 = _ld_global_u32_opt(
            get_ptr_as_int64(
                kv_cache_u8,
                rope_base + Int64(ko + tid * Int32(2)) * Int64(2),
            ),
            coherent_loads=coherent_loads,
        )
        b1 = _ld_global_u32_opt(
            get_ptr_as_int64(
                kv_cache_u8,
                rope_base + Int64(ko + Int32(8) + tid * Int32(2)) * Int64(2),
            ),
            coherent_loads=coherent_loads,
        )
        base = Int32(ks) * Int32(4)
        qk0[0], qk0[1], qk0[2], qk0[3] = mma_m16n8k16_f32_bf16(
            qk0[0],
            qk0[1],
            qk0[2],
            qk0[3],
            q_rope_regs0[base + 0],
            q_rope_regs0[base + 1],
            q_rope_regs0[base + 2],
            q_rope_regs0[base + 3],
            b0,
            b1,
        )
        if cutlass.const_expr(n_hg == 2):
            qk1[0], qk1[1], qk1[2], qk1[3] = mma_m16n8k16_f32_bf16(
                qk1[0],
                qk1[1],
                qk1[2],
                qk1[3],
                q_rope_regs1[base + 0],
                q_rope_regs1[base + 1],
                q_rope_regs1[base + 2],
                q_rope_regs1[base + 3],
                b0,
                b1,
            )
    return qk0, qk1


@cute.jit
def s6b_xv_rope_global_dsv4(
    acc_rope,
    sm_p_full_addr: Int32,
    kv_cache_u8: cute.Tensor,
    index_base_ptr: Int64,
    warp_id: Int32,
    lane: Int32,
    page_block_size: Int32,
    stride_kv_block: Int64,
    *,
    bi: cutlass.Constexpr,
    d_rope: cutlass.Constexpr,
    n_warps: cutlass.Constexpr,
    coherent_loads: cutlass.Constexpr = False,
):
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    rope_dim_base = warp_id * Int32(d_rope // n_warps)
    dim_n = rope_dim_base + gid
    rope_dim_ptr = get_ptr_as_int64(
        kv_cache_u8,
        Int64(_DSV4_ROPE_GMEM_OFFSET) + Int64(dim_n) * Int64(2),
    )

    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)

    for ks in cutlass.range_constexpr(bi // 16):
        k_base = Int32(ks) * Int32(16)
        a_byte = (a_row * Int32(bi) + (k_base + a_col)) * Int32(2)
        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(sm_p_full_addr + a_byte)

        ent0 = k_base + tid * Int32(2)
        idx0 = _ld_global_index_i32(
            index_base_ptr, ent0, coherent_loads=coherent_loads
        )
        idx1 = _ld_global_index_i32(
            index_base_ptr, ent0 + Int32(1), coherent_loads=coherent_loads
        )
        idx8 = _ld_global_index_i32(
            index_base_ptr, ent0 + Int32(8), coherent_loads=coherent_loads
        )
        idx9 = _ld_global_index_i32(
            index_base_ptr, ent0 + Int32(9), coherent_loads=coherent_loads
        )
        v0 = _ld_global_dsv4_rope_b16(
            rope_dim_ptr, idx0, page_block_size, stride_kv_block
        )
        v1 = _ld_global_dsv4_rope_b16(
            rope_dim_ptr, idx1, page_block_size, stride_kv_block
        )
        v8 = _ld_global_dsv4_rope_b16(
            rope_dim_ptr, idx8, page_block_size, stride_kv_block
        )
        v9 = _ld_global_dsv4_rope_b16(
            rope_dim_ptr, idx9, page_block_size, stride_kv_block
        )
        b0 = v0 | (v1 << Uint32(16))
        b1 = v8 | (v9 << Uint32(16))
        acc_rope[0], acc_rope[1], acc_rope[2], acc_rope[3] = mma_m16n8k16_f32_bf16(
            acc_rope[0], acc_rope[1], acc_rope[2], acc_rope[3], a0, a1, a2, a3, b0, b1
        )
    return acc_rope


@cute.jit
def s6b_xv_rope_global_mg_dsv4(
    acc_rope0,
    acc_rope1,
    w_pre0,
    w_pre1,
    weight_smem_addr: Int32,
    kv_cache_u8: cute.Tensor,
    index_base_ptr: Int64,
    warp_id: Int32,
    lane: Int32,
    page_block_size: Int32,
    stride_kv_block: Int64,
    valid_count: Int32,
    *,
    bi: cutlass.Constexpr,
    sm_p_stride: cutlass.Constexpr,
    hpb: cutlass.Constexpr,
    d_rope: cutlass.Constexpr,
    n_warps: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    coherent_loads: cutlass.Constexpr = False,
):
    two = cutlass.const_expr(n_hg == 2)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    rope_dim_base = warp_id * Int32(d_rope // n_warps)
    dim_n = rope_dim_base + gid
    rope_dim_ptr = get_ptr_as_int64(
        kv_cache_u8,
        Int64(_DSV4_ROPE_GMEM_OFFSET) + Int64(dim_n) * Int64(2),
    )

    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)

    # W_FP8 is dead after XV-NoPE.  Synchronize its final readers, then stage
    # this warp's current weights into the same region for XV-RoPE.  This is the
    # native MG lifetime: no separate persistent sm_p_full allocation.
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=num_threads)
    warp_first_cand = warp_id * Int32(8)
    cand_e0 = warp_first_cand + tid * Int32(2)
    cand_e1 = cand_e0 + Int32(1)
    group_stride = Int32(sm_p_stride * hpb * 2)
    sm_p_g0_addr = weight_smem_addr
    sm_p_g1_addr = weight_smem_addr + group_stride
    st_shared_bf16_from_f32(
        sm_p_g0_addr + (gid * Int32(sm_p_stride) + cand_e0) * Int32(2), w_pre0[0]
    )
    st_shared_bf16_from_f32(
        sm_p_g0_addr + (gid * Int32(sm_p_stride) + cand_e1) * Int32(2), w_pre0[1]
    )
    st_shared_bf16_from_f32(
        sm_p_g0_addr + ((gid + Int32(8)) * Int32(sm_p_stride) + cand_e0) * Int32(2),
        w_pre0[2],
    )
    st_shared_bf16_from_f32(
        sm_p_g0_addr + ((gid + Int32(8)) * Int32(sm_p_stride) + cand_e1) * Int32(2),
        w_pre0[3],
    )
    if cutlass.const_expr(two):
        st_shared_bf16_from_f32(
            sm_p_g1_addr + (gid * Int32(sm_p_stride) + cand_e0) * Int32(2),
            w_pre1[0],
        )
        st_shared_bf16_from_f32(
            sm_p_g1_addr + (gid * Int32(sm_p_stride) + cand_e1) * Int32(2),
            w_pre1[1],
        )
        st_shared_bf16_from_f32(
            sm_p_g1_addr + ((gid + Int32(8)) * Int32(sm_p_stride) + cand_e0) * Int32(2),
            w_pre1[2],
        )
        st_shared_bf16_from_f32(
            sm_p_g1_addr + ((gid + Int32(8)) * Int32(sm_p_stride) + cand_e1) * Int32(2),
            w_pre1[3],
        )
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=num_threads)

    for ks in cutlass.range_constexpr(bi // 16):
        k_base = Int32(ks) * Int32(16)
        ent0 = k_base + tid * Int32(2)
        idx0 = _ld_valid_global_index_i32(
            index_base_ptr, ent0, valid_count, coherent_loads=coherent_loads
        )
        idx1 = _ld_valid_global_index_i32(
            index_base_ptr, ent0 + Int32(1), valid_count, coherent_loads=coherent_loads
        )
        idx8 = _ld_valid_global_index_i32(
            index_base_ptr, ent0 + Int32(8), valid_count, coherent_loads=coherent_loads
        )
        idx9 = _ld_valid_global_index_i32(
            index_base_ptr, ent0 + Int32(9), valid_count, coherent_loads=coherent_loads
        )
        v0 = _ld_global_dsv4_rope_b16(
            rope_dim_ptr, idx0, page_block_size, stride_kv_block
        )
        v1 = _ld_global_dsv4_rope_b16(
            rope_dim_ptr, idx1, page_block_size, stride_kv_block
        )
        v8 = _ld_global_dsv4_rope_b16(
            rope_dim_ptr, idx8, page_block_size, stride_kv_block
        )
        v9 = _ld_global_dsv4_rope_b16(
            rope_dim_ptr, idx9, page_block_size, stride_kv_block
        )
        b0 = v0 | (v1 << Uint32(16))
        b1 = v8 | (v9 << Uint32(16))

        a_byte = (a_row * Int32(sm_p_stride) + (k_base + a_col)) * Int32(2)
        a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(sm_p_g0_addr + a_byte)
        acc_rope0[0], acc_rope0[1], acc_rope0[2], acc_rope0[3] = mma_m16n8k16_f32_bf16(
            acc_rope0[0],
            acc_rope0[1],
            acc_rope0[2],
            acc_rope0[3],
            a00,
            a01,
            a02,
            a03,
            b0,
            b1,
        )
        if cutlass.const_expr(two):
            a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(sm_p_g1_addr + a_byte)
            acc_rope1[0], acc_rope1[1], acc_rope1[2], acc_rope1[3] = (
                mma_m16n8k16_f32_bf16(
                    acc_rope1[0],
                    acc_rope1[1],
                    acc_rope1[2],
                    acc_rope1[3],
                    a10,
                    a11,
                    a12,
                    a13,
                    b0,
                    b1,
                )
            )
    return acc_rope0, acc_rope1


@cute.jit
def s4_online_softmax_mg2(
    qk0,
    qk1,
    p0,
    p1,
    acc0,
    acc1,
    rope0,
    rope1,
    gs0,
    gs1,
    acc0_frag: cute.Tensor,
    acc1_frag: cute.Tensor,
    rope0_frag: cute.Tensor,
    rope1_frag: cute.Tensor,
    gsum0_frag: cute.Tensor,
    gsum1_frag: cute.Tensor,
    gmax0_frag: cute.Tensor,
    gmax1_frag: cute.Tensor,
    reduce_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    tid_flat: Int32,
    *,
    n_v_chunks: cutlass.Constexpr,
    hpb: cutlass.Constexpr,
    n_warps: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    n_acc_tiles: cutlass.Constexpr,
    reduce_group_bytes: cutlass.Constexpr,
    reduce_sum_off: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
    defer_quad_sum: cutlass.Constexpr = False,
):
    """S4 online softmax with FlashInfer-style deferred row sums and single-barrier
    cross-warp max reduction. Every lane folds the per-warp maxes of its own
    head rows in exact ``w = 0..n_warps-1`` order directly into register-resident
    ``gmax*_frag``, eliminating the second S4 barrier and shared broadcast round
    trip while preserving bit-identical evaluation order."""
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    bar_kw = dict(barrier_id=barrier_id, number_of_threads=num_threads)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)

    lm00 = fmax_f32(qk0[0], qk0[1])
    if cutlass.const_expr(hi0):
        lm01 = fmax_f32(qk0[2], qk0[3])
    if cutlass.const_expr(two):
        lm10 = fmax_f32(qk1[0], qk1[1])
        lm11 = fmax_f32(qk1[2], qk1[3])
    lm00 = fmax_f32(lm00, cute.arch.shuffle_sync_bfly(lm00, offset=2))
    if cutlass.const_expr(hi0):
        lm01 = fmax_f32(lm01, cute.arch.shuffle_sync_bfly(lm01, offset=2))
    if cutlass.const_expr(two):
        lm10 = fmax_f32(lm10, cute.arch.shuffle_sync_bfly(lm10, offset=2))
        lm11 = fmax_f32(lm11, cute.arch.shuffle_sync_bfly(lm11, offset=2))
    lm00 = fmax_f32(lm00, cute.arch.shuffle_sync_bfly(lm00, offset=1))
    if cutlass.const_expr(hi0):
        lm01 = fmax_f32(lm01, cute.arch.shuffle_sync_bfly(lm01, offset=1))
    if cutlass.const_expr(two):
        lm10 = fmax_f32(lm10, cute.arch.shuffle_sync_bfly(lm10, offset=1))
        lm11 = fmax_f32(lm11, cute.arch.shuffle_sync_bfly(lm11, offset=1))

    reduce_warp_head_addr = reduce_addr + (warp_id * Int32(hpb) + gid) * Int32(4)
    if tid == Int32(0):
        st_shared_f32_offset(reduce_warp_head_addr, 0, lm00)
        if cutlass.const_expr(hi0):
            st_shared_f32_offset(reduce_warp_head_addr, 8 * 4, lm01)
        if cutlass.const_expr(two):
            st_shared_f32_offset(reduce_warp_head_addr, reduce_group_bytes, lm10)
            st_shared_f32_offset(
                reduce_warp_head_addr, reduce_group_bytes + 8 * 4, lm11
            )
    cute.arch.barrier(**bar_kw)

    reduce_lane_head_addr = reduce_addr + gid * Int32(4)
    if cutlass.const_expr(n_warps == 8):
        # Each 4-lane quad (tid in 0..3) shares gid; split the 8 per-warp maxes
        # across the 4 lanes (2 LDS/head instead of 8) and butterfly-reduce.
        # IEEE-754 max.f32 is commutative/associative -> bit-identical bmax.
        w_addr = reduce_lane_head_addr + tid * Int32(hpb * 4)
        bmax00 = fmax_f32(
            ld_shared_f32_offset(w_addr, 0),
            ld_shared_f32_offset(w_addr, 4 * hpb * 4),
        )
        if cutlass.const_expr(hi0):
            bmax01 = fmax_f32(
                ld_shared_f32_offset(w_addr, 8 * 4),
                ld_shared_f32_offset(w_addr, 4 * hpb * 4 + 8 * 4),
            )
        if cutlass.const_expr(two):
            bmax10 = fmax_f32(
                ld_shared_f32_offset(w_addr, reduce_group_bytes),
                ld_shared_f32_offset(w_addr, reduce_group_bytes + 4 * hpb * 4),
            )
            bmax11 = fmax_f32(
                ld_shared_f32_offset(w_addr, reduce_group_bytes + 8 * 4),
                ld_shared_f32_offset(w_addr, reduce_group_bytes + 4 * hpb * 4 + 8 * 4),
            )
        bmax00 = fmax_f32(bmax00, cute.arch.shuffle_sync_bfly(bmax00, offset=2))
        if cutlass.const_expr(hi0):
            bmax01 = fmax_f32(bmax01, cute.arch.shuffle_sync_bfly(bmax01, offset=2))
        if cutlass.const_expr(two):
            bmax10 = fmax_f32(bmax10, cute.arch.shuffle_sync_bfly(bmax10, offset=2))
            bmax11 = fmax_f32(bmax11, cute.arch.shuffle_sync_bfly(bmax11, offset=2))
        bmax00 = fmax_f32(bmax00, cute.arch.shuffle_sync_bfly(bmax00, offset=1))
        if cutlass.const_expr(hi0):
            bmax01 = fmax_f32(bmax01, cute.arch.shuffle_sync_bfly(bmax01, offset=1))
        if cutlass.const_expr(two):
            bmax10 = fmax_f32(bmax10, cute.arch.shuffle_sync_bfly(bmax10, offset=1))
            bmax11 = fmax_f32(bmax11, cute.arch.shuffle_sync_bfly(bmax11, offset=1))
    else:
        bmax00 = Float32(-1e30)
        if cutlass.const_expr(hi0):
            bmax01 = Float32(-1e30)
        if cutlass.const_expr(two):
            bmax10 = Float32(-1e30)
            bmax11 = Float32(-1e30)
        for w in cutlass.range_constexpr(n_warps):
            w_off = w * hpb * 4
            bmax00 = fmax_f32(
                bmax00, ld_shared_f32_offset(reduce_lane_head_addr, w_off)
            )
            if cutlass.const_expr(hi0):
                bmax01 = fmax_f32(
                    bmax01, ld_shared_f32_offset(reduce_lane_head_addr, w_off + 8 * 4)
                )
            if cutlass.const_expr(two):
                bmax10 = fmax_f32(
                    bmax10,
                    ld_shared_f32_offset(
                        reduce_lane_head_addr, reduce_group_bytes + w_off
                    ),
                )
                bmax11 = fmax_f32(
                    bmax11,
                    ld_shared_f32_offset(
                        reduce_lane_head_addr, reduce_group_bytes + w_off + 8 * 4
                    ),
                )
    old_m00 = gmax0_frag[0]
    ngm00 = fmax_f32(old_m00, bmax00)
    alpha00 = _exp2_approx_ftz_f32(old_m00 - ngm00)
    gmax0_frag[0] = ngm00
    if cutlass.const_expr(hi0):
        old_m01 = gmax0_frag[1]
        ngm01 = fmax_f32(old_m01, bmax01)
        alpha01 = _exp2_approx_ftz_f32(old_m01 - ngm01)
        gmax0_frag[1] = ngm01
    if cutlass.const_expr(two):
        old_m10 = gmax1_frag[0]
        ngm10 = fmax_f32(old_m10, bmax10)
        alpha10 = _exp2_approx_ftz_f32(old_m10 - ngm10)
        gmax1_frag[0] = ngm10
        old_m11 = gmax1_frag[1]
        ngm11 = fmax_f32(old_m11, bmax11)
        alpha11 = _exp2_approx_ftz_f32(old_m11 - ngm11)
        gmax1_frag[1] = ngm11

    # Match FI's online-softmax fast path.  A row whose running maximum did
    # not change has alpha==1 exactly, so rescaling its persistent accumulators
    # is mathematically and numerically a no-op.  Write the persistent register
    # tensors inside the device branch, then rebuild the Python-list views
    # below.  Mutating a nested Python list in a dynamic CuTe branch does not
    # form loop-carried SSA results and the lowering silently dead-codes those
    # updates; register-tensor writes are represented explicitly through the
    # control-flow merge.
    if cutlass.const_expr(hi0):
        if fmin_f32(alpha00, alpha01) < Float32(1.0):
            for vc in cutlass.range_constexpr(n_acc_tiles):
                acc0_frag[vc * 4 + 0] = acc0_frag[vc * 4 + 0] * alpha00
                acc0_frag[vc * 4 + 1] = acc0_frag[vc * 4 + 1] * alpha00
                acc0_frag[vc * 4 + 2] = acc0_frag[vc * 4 + 2] * alpha01
                acc0_frag[vc * 4 + 3] = acc0_frag[vc * 4 + 3] * alpha01
            rope0_frag[0] = rope0_frag[0] * alpha00
            rope0_frag[1] = rope0_frag[1] * alpha00
            rope0_frag[2] = rope0_frag[2] * alpha01
            rope0_frag[3] = rope0_frag[3] * alpha01
            gsum0_frag[0] = gsum0_frag[0] * alpha00
            gsum0_frag[1] = gsum0_frag[1] * alpha01
    else:
        if alpha00 < Float32(1.0):
            for vc in cutlass.range_constexpr(n_acc_tiles):
                acc0_frag[vc * 4 + 0] = acc0_frag[vc * 4 + 0] * alpha00
                acc0_frag[vc * 4 + 1] = acc0_frag[vc * 4 + 1] * alpha00
            rope0_frag[0] = rope0_frag[0] * alpha00
            rope0_frag[1] = rope0_frag[1] * alpha00
            gsum0_frag[0] = gsum0_frag[0] * alpha00

    if cutlass.const_expr(two):
        if fmin_f32(alpha10, alpha11) < Float32(1.0):
            for vc in cutlass.range_constexpr(n_acc_tiles):
                acc1_frag[vc * 4 + 0] = acc1_frag[vc * 4 + 0] * alpha10
                acc1_frag[vc * 4 + 1] = acc1_frag[vc * 4 + 1] * alpha10
                acc1_frag[vc * 4 + 2] = acc1_frag[vc * 4 + 2] * alpha11
                acc1_frag[vc * 4 + 3] = acc1_frag[vc * 4 + 3] * alpha11
            rope1_frag[0] = rope1_frag[0] * alpha10
            rope1_frag[1] = rope1_frag[1] * alpha10
            rope1_frag[2] = rope1_frag[2] * alpha11
            rope1_frag[3] = rope1_frag[3] * alpha11
            gsum1_frag[0] = gsum1_frag[0] * alpha10
            gsum1_frag[1] = gsum1_frag[1] * alpha11

    for vc in cutlass.range_constexpr(n_acc_tiles):
        acc0[vc][0] = acc0_frag[vc * 4 + 0]
        acc0[vc][1] = acc0_frag[vc * 4 + 1]
        acc0[vc][2] = acc0_frag[vc * 4 + 2]
        acc0[vc][3] = acc0_frag[vc * 4 + 3]
    rope0[0] = rope0_frag[0]
    rope0[1] = rope0_frag[1]
    rope0[2] = rope0_frag[2]
    rope0[3] = rope0_frag[3]
    gs0[0] = gsum0_frag[0]
    gs0[1] = gsum0_frag[1]
    if cutlass.const_expr(two):
        for vc in cutlass.range_constexpr(n_acc_tiles):
            acc1[vc][0] = acc1_frag[vc * 4 + 0]
            acc1[vc][1] = acc1_frag[vc * 4 + 1]
            acc1[vc][2] = acc1_frag[vc * 4 + 2]
            acc1[vc][3] = acc1_frag[vc * 4 + 3]
        rope1[0] = rope1_frag[0]
        rope1[1] = rope1_frag[1]
        rope1[2] = rope1_frag[2]
        rope1[3] = rope1_frag[3]
        gs1[0] = gsum1_frag[0]
        gs1[1] = gsum1_frag[1]

    p0[0] = _exp2_approx_ftz_f32(qk0[0] - ngm00)
    p0[1] = _exp2_approx_ftz_f32(qk0[1] - ngm00)
    if cutlass.const_expr(hi0):
        p0[2] = _exp2_approx_ftz_f32(qk0[2] - ngm01)
        p0[3] = _exp2_approx_ftz_f32(qk0[3] - ngm01)
    else:
        p0[2] = Float32(0.0)
        p0[3] = Float32(0.0)
    if cutlass.const_expr(two):
        p1[0] = _exp2_approx_ftz_f32(qk1[0] - ngm10)
        p1[1] = _exp2_approx_ftz_f32(qk1[1] - ngm10)
        p1[2] = _exp2_approx_ftz_f32(qk1[2] - ngm11)
        p1[3] = _exp2_approx_ftz_f32(qk1[3] - ngm11)

    ls00 = p0[0] + p0[1]
    if cutlass.const_expr(hi0):
        ls01 = p0[2] + p0[3]
    if cutlass.const_expr(two):
        ls10 = p1[0] + p1[1]
        ls11 = p1[2] + p1[3]
    if cutlass.const_expr(not defer_quad_sum):
        ls00 = ls00 + cute.arch.shuffle_sync_bfly(ls00, offset=2)
        if cutlass.const_expr(hi0):
            ls01 = ls01 + cute.arch.shuffle_sync_bfly(ls01, offset=2)
        if cutlass.const_expr(two):
            ls10 = ls10 + cute.arch.shuffle_sync_bfly(ls10, offset=2)
            ls11 = ls11 + cute.arch.shuffle_sync_bfly(ls11, offset=2)
        ls00 = ls00 + cute.arch.shuffle_sync_bfly(ls00, offset=1)
        if cutlass.const_expr(hi0):
            ls01 = ls01 + cute.arch.shuffle_sync_bfly(ls01, offset=1)
        if cutlass.const_expr(two):
            ls10 = ls10 + cute.arch.shuffle_sync_bfly(ls10, offset=1)
            ls11 = ls11 + cute.arch.shuffle_sync_bfly(ls11, offset=1)

    gs0[0] = gs0[0] + ls00
    if cutlass.const_expr(hi0):
        gs0[1] = gs0[1] + ls01
    if cutlass.const_expr(two):
        gs1[0] = gs1[0] + ls10
        gs1[1] = gs1[1] + ls11
    return (
        p0,
        p1,
        Float32(1.0),
        Float32(1.0),
        Float32(1.0),
        Float32(1.0),
    )


@cute.jit
def s4_finalize_row_sum_mg2(
    gs0,
    gs1,
    reduce0_sum_addr: Int32,
    reduce1_sum_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    tid_flat: Int32,
    *,
    hpb: cutlass.Constexpr,
    n_warps: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
    defer_quad_sum: cutlass.Constexpr = False,
):
    """Final cross-warp row-sum reduction for deferred MG softmax. Group-1
    statements gate inline behind ``const_expr(n_hg == 2)`` (n_hg==2 trace
    unchanged); n_hg==1 reduces only group 0 (tid_flat < hpb)."""
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    reduce_heads = cutlass.const_expr(n_hg * hpb if n_hg == 2 else valid_hpb)
    bar_kw = dict(barrier_id=barrier_id, number_of_threads=num_threads)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)

    if cutlass.const_expr(defer_quad_sum):
        gs0[0] = gs0[0] + cute.arch.shuffle_sync_bfly(gs0[0], offset=2)
        gs0[0] = gs0[0] + cute.arch.shuffle_sync_bfly(gs0[0], offset=1)
        if cutlass.const_expr(hi0):
            gs0[1] = gs0[1] + cute.arch.shuffle_sync_bfly(gs0[1], offset=2)
            gs0[1] = gs0[1] + cute.arch.shuffle_sync_bfly(gs0[1], offset=1)
        if cutlass.const_expr(two):
            gs1[0] = gs1[0] + cute.arch.shuffle_sync_bfly(gs1[0], offset=2)
            gs1[0] = gs1[0] + cute.arch.shuffle_sync_bfly(gs1[0], offset=1)
            gs1[1] = gs1[1] + cute.arch.shuffle_sync_bfly(gs1[1], offset=2)
            gs1[1] = gs1[1] + cute.arch.shuffle_sync_bfly(gs1[1], offset=1)

    # Persistent online-softmax max now stays in registers (gmax*_frag), so the
    # sum scratch is untouched during the tile loop and ready for direct writes.
    if tid == Int32(0):
        st_shared_f32(
            reduce0_sum_addr + (warp_id * Int32(hpb) + gid) * Int32(4), gs0[0]
        )
        if cutlass.const_expr(hi0):
            st_shared_f32(
                reduce0_sum_addr + (warp_id * Int32(hpb) + gid + Int32(8)) * Int32(4),
                gs0[1],
            )
        if cutlass.const_expr(two):
            st_shared_f32(
                reduce1_sum_addr + (warp_id * Int32(hpb) + gid) * Int32(4), gs1[0]
            )
            st_shared_f32(
                reduce1_sum_addr + (warp_id * Int32(hpb) + gid + Int32(8)) * Int32(4),
                gs1[1],
            )
    cute.arch.barrier(**bar_kw)

    if tid_flat < Int32(reduce_heads):
        if cutlass.const_expr(two):
            group = tid_flat // Int32(hpb)
            h = tid_flat - group * Int32(hpb)
        else:
            group = Int32(0)
            h = tid_flat
        rsum = reduce0_sum_addr
        if cutlass.const_expr(two):
            if group != Int32(0):
                rsum = reduce1_sum_addr
        total = Float32(0.0)
        for w in cutlass.range_constexpr(n_warps):
            total = total + ld_shared_f32(rsum + (Int32(w) * Int32(hpb) + h) * Int32(4))
        st_shared_f32(rsum + h * Int32(4), total)
    cute.arch.barrier(**bar_kw)

    gs0[0] = ld_shared_f32(reduce0_sum_addr + gid * Int32(4))
    if cutlass.const_expr(hi0):
        gs0[1] = ld_shared_f32(reduce0_sum_addr + (gid + Int32(8)) * Int32(4))
    if cutlass.const_expr(two):
        gs1[0] = ld_shared_f32(reduce1_sum_addr + gid * Int32(4))
        gs1[1] = ld_shared_f32(reduce1_sum_addr + (gid + Int32(8)) * Int32(4))
    return gs0, gs1


@cute.jit
def s6_xv_nope_mg_dsv4(
    w_pre0,
    w_pre1,
    acc0,
    acc1,
    kv_fp8_base_addr: Int32,
    kv_sc_base_addr: Int32,
    w_head_sc_view: cute.Tensor,
    w_fp8_base_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    tid_flat: Int32,
    index_base_ptr: Int64,
    tile_length: Int32,
    *,
    n_v_chunks: cutlass.Constexpr,
    v_chunk: cutlass.Constexpr,
    hpb: cutlass.Constexpr,
    bi: cutlass.Constexpr,
    kv_smem_stride: cutlass.Constexpr,
    w_fp8_stride: cutlass.Constexpr,
    w_fp8_group_stride: cutlass.Constexpr,
    w_fp8_parity_stride: cutlass.Constexpr,
    n_warps: cutlass.Constexpr,
    scale_bytes_per_token: cutlass.Constexpr,
    nt_per_warp_xv: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    row_xor: cutlass.Constexpr = False,
    coherent_loads: cutlass.Constexpr = False,
):
    """FlashInfer-shaped DSV4 MG XV-NoPE for ``n_hg`` HPB head groups.

    V scales and V B operands are shared across the head groups. This fuses the
    decode-style S5/S6 calls used by the first correctness port while keeping the
    same DSV4 FP8 W-quantization math. Every group-1 statement gates inline behind
    ``const_expr(n_hg == 2)`` (n_hg==2 trace byte-identical); n_hg==1 elides the
    group-1 sm_p / W-quant stores + the second per-k XV MMA, so the per-CTA XV
    ldmatrix/mma count halves. The w_head_sc zero/scale loops span
    ``n_hg * n_v_chunks * hpb`` (one group's worth for n_hg==1).
    """
    two = cutlass.const_expr(n_hg == 2)
    bar_kw = dict(barrier_id=barrier_id, number_of_threads=num_threads)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    warp_first_cand = warp_id * Int32(8)
    cand_e0 = warp_first_cand + tid * Int32(2)
    i = tid_flat
    while i < Int32(n_hg * n_v_chunks * hpb):
        w_head_sc_view[i] = Float32(0.0)
        i += Int32(num_threads)
    # Zero masked V rows before MMA: a zero probability does not mask NaNs
    # copied from the unused page by the bulk gather.
    entry = tid_flat // Int32(4)
    if entry < Int32(bi):
        index = Int32(-1)
        if entry < tile_length:
            index = _ld_global_u32_opt(
                index_base_ptr + Int64(entry) * Int64(4),
                coherent_loads=coherent_loads,
            ).to(Int32)
        if index < Int32(0):
            for chunk in cutlass.range_constexpr(448 // 16):
                offset = (tid_flat % Int32(4)) * Int32(4) + Int32(chunk * 16)
                st_shared_u32(
                    kv_fp8_base_addr + entry * Int32(kv_smem_stride) + offset,
                    Uint32(0),
                )
    cute.arch.barrier(**bar_kw)

    w_head_sc_base = shared_ptr_to_u32(w_head_sc_view.iterator)
    w_head_sc_lane_base = w_head_sc_base + gid * Int32(4)
    # Match the native MG schedule: each lane owns the same two candidate
    # scales for both head groups, and those scales are reused by the absmax
    # pass and the W-quantization pass.  The dual-head-group trace keeps only
    # the four packed words live across the intervening barriers and expands
    # one scale pair at each use.  Keeping all 2*N_V_CHUNKS decoded Float32
    # values live makes CUTLASS 4.6 spill the H32 trace at the safe 232-register
    # math-warp limit.  The single-head-group trace retains the lower-work
    # decode-once schedule.
    vsc_cache0 = []
    vsc_cache1 = []
    vsc_e0_base = kv_sc_base_addr + cand_e0 * Int32(scale_bytes_per_token)
    # e0/e1 are adjacent scale rows (8 bytes each), and e0 is even, so one
    # aligned 16-byte load fetches both candidates exactly as FI's
    # ``ld.shared.v4.b32`` + ``prmt`` sequence does.
    sc0_lo, sc0_hi, sc1_lo, sc1_hi = ld_shared_v4_u32(vsc_e0_base)
    if cutlass.const_expr(n_hg == 1):
        for vc in cutlass.range_constexpr(n_v_chunks):
            if cutlass.const_expr(vc < 4):
                sc0_word = sc0_lo
                sc1_word = sc1_lo
                sc_byte = vc
            else:
                sc0_word = sc0_hi
                sc1_word = sc1_hi
                sc_byte = vc - 4
            selector = Int32(0x7770 + sc_byte)
            vsc_cache0.append(
                _ue8m0_zext_byte_to_fp32(byte_perm(sc0_word, Uint32(0), selector))
            )
            vsc_cache1.append(
                _ue8m0_zext_byte_to_fp32(byte_perm(sc1_word, Uint32(0), selector))
            )
    for vc in cutlass.range_constexpr(n_v_chunks):
        if cutlass.const_expr(n_hg == 2):
            if cutlass.const_expr(vc < 4):
                sc0_word = sc0_lo
                sc1_word = sc1_lo
                sc_byte = vc
            else:
                sc0_word = sc0_hi
                sc1_word = sc1_hi
                sc_byte = vc - 4
            selector = Int32(0x7770 + sc_byte)
            vsc0 = _ue8m0_zext_byte_to_fp32(byte_perm(sc0_word, Uint32(0), selector))
            vsc1 = _ue8m0_zext_byte_to_fp32(byte_perm(sc1_word, Uint32(0), selector))
        else:
            vsc0 = vsc_cache0[vc]
            vsc1 = vsc_cache1[vc]
        m00 = fmax_f32(w_pre0[0] * vsc0, w_pre0[1] * vsc1)
        m01 = fmax_f32(w_pre0[2] * vsc0, w_pre0[3] * vsc1)
        if cutlass.const_expr(two):
            m10 = fmax_f32(w_pre1[0] * vsc0, w_pre1[1] * vsc1)
            m11 = fmax_f32(w_pre1[2] * vsc0, w_pre1[3] * vsc1)
        atomic_max_shared_f32_offset(w_head_sc_lane_base, vc * hpb * 4, m00)
        atomic_max_shared_f32_offset(w_head_sc_lane_base, (vc * hpb + 8) * 4, m01)
        if cutlass.const_expr(two):
            atomic_max_shared_f32_offset(
                w_head_sc_lane_base,
                (n_v_chunks * hpb + vc * hpb) * 4,
                m10,
            )
            atomic_max_shared_f32_offset(
                w_head_sc_lane_base,
                (n_v_chunks * hpb + vc * hpb + 8) * 4,
                m11,
            )
    cute.arch.barrier(**bar_kw)

    i = tid_flat
    while i < Int32(n_hg * n_v_chunks * hpb):
        w_head_sc_view[i] = fmax_f32(w_head_sc_view[i], Float32(1e-10)) * Float32(
            1.0 / 448.0
        )
        i += Int32(num_threads)
    cute.arch.barrier(**bar_kw)

    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    # ldmatrix A-operand load row. FI applies the SAME row^(row>>3) swizzle on the
    # load (ldmatrix_load_A_fp8_layout<ROW_XOR>, ldmatrix_sm120.cuh:79-86) so it is
    # symmetric with the store -> numerically identity. const_expr(row_xor=False)
    # leaves a_row_eff == a_row (load address arithmetic textually unchanged).
    if cutlass.const_expr(row_xor):
        a_row_eff = _wfp8_row_xor(a_row)
    else:
        a_row_eff = a_row
    a_col = (lane >> Int32(4)) * Int32(16)
    for vc in cutlass.range_constexpr(n_v_chunks):
        w_fp8_parity_addr = w_fp8_base_addr + Int32(vc & 1) * Int32(w_fp8_parity_stride)
        w_fp8_g0 = w_fp8_parity_addr
        w_fp8_g1 = w_fp8_parity_addr + Int32(w_fp8_group_stride)

        sc00 = ld_shared_f32_offset(w_head_sc_lane_base, vc * hpb * 4)
        sc01 = ld_shared_f32_offset(w_head_sc_lane_base, (vc * hpb + 8) * 4)
        if cutlass.const_expr(two):
            sc10 = ld_shared_f32_offset(
                w_head_sc_lane_base,
                (n_v_chunks * hpb + vc * hpb) * 4,
            )
            sc11 = ld_shared_f32_offset(
                w_head_sc_lane_base,
                (n_v_chunks * hpb + vc * hpb + 8) * 4,
            )
        si00 = rcp_approx_ftz(sc00)
        si01 = rcp_approx_ftz(sc01)
        if cutlass.const_expr(two):
            si10 = rcp_approx_ftz(sc10)
            si11 = rcp_approx_ftz(sc11)

        if cutlass.const_expr(n_hg == 2):
            if cutlass.const_expr(vc < 4):
                sc0_word = sc0_lo
                sc1_word = sc1_lo
                sc_byte = vc
            else:
                sc0_word = sc0_hi
                sc1_word = sc1_hi
                sc_byte = vc - 4
            selector = Int32(0x7770 + sc_byte)
            vsc0 = _ue8m0_zext_byte_to_fp32(byte_perm(sc0_word, Uint32(0), selector))
            vsc1 = _ue8m0_zext_byte_to_fp32(byte_perm(sc1_word, Uint32(0), selector))
        else:
            vsc0 = vsc_cache0[vc]
            vsc1 = vsc_cache1[vc]

        # W (A-operand) store rows. FI stores at wrow0=gid, wrow1=gid+8 and, for
        # the dual pbs_extra==2 path, applies the bank-conflict swizzle row^(row>>3)
        # (prefill_kernel.cuh:1258-1262). const_expr(row_xor=False) -> r0/r8 are the
        # literal gid / gid+8, so the no-rowxor store address arithmetic is
        # textually identical to today (byte-identical PTX). Columns (cand_e0/e1)
        # are NEVER swizzled.
        if cutlass.const_expr(row_xor):
            r0 = _wfp8_row_xor(gid)
            r8 = _wfp8_row_xor(gid + Int32(8))
        else:
            r0 = gid
            r8 = gid + Int32(8)

        quantize_scaled_store_shared_v2_e4m3(
            w_fp8_g0 + r0 * Int32(w_fp8_stride) + cand_e0,
            w_pre0[0] * vsc0,
            w_pre0[1] * vsc1,
            si00,
        )
        quantize_scaled_store_shared_v2_e4m3(
            w_fp8_g0 + r8 * Int32(w_fp8_stride) + cand_e0,
            w_pre0[2] * vsc0,
            w_pre0[3] * vsc1,
            si01,
        )
        if cutlass.const_expr(two):
            quantize_scaled_store_shared_v2_e4m3(
                w_fp8_g1 + r0 * Int32(w_fp8_stride) + cand_e0,
                w_pre1[0] * vsc0,
                w_pre1[1] * vsc1,
                si10,
            )
            quantize_scaled_store_shared_v2_e4m3(
                w_fp8_g1 + r8 * Int32(w_fp8_stride) + cand_e0,
                w_pre1[2] * vsc0,
                w_pre1[3] * vsc1,
                si11,
            )
        cute.arch.barrier(**bar_kw)

        for nt in cutlass.range_constexpr(nt_per_warp_xv):
            at = vc * nt_per_warp_xv + nt
            dim = Int32(vc) * Int32(v_chunk) + (
                Int32(nt) * Int32(n_warps) + warp_id
            ) * Int32(8)
            xv00 = Float32(0.0)
            xv01 = Float32(0.0)
            xv02 = Float32(0.0)
            xv03 = Float32(0.0)
            if cutlass.const_expr(two):
                xv10 = Float32(0.0)
                xv11 = Float32(0.0)
                xv12 = Float32(0.0)
                xv13 = Float32(0.0)
            for kstep in cutlass.range_constexpr(bi // 32):
                ko = Int32(kstep) * Int32(32)
                b0, b1 = _d2_load_b_fp8(
                    kv_fp8_base_addr, ko, dim, lane, kv_smem_stride=kv_smem_stride
                )
                a_addr0 = w_fp8_g0 + a_row_eff * Int32(w_fp8_stride) + ko + a_col
                a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(a_addr0)
                xv00, xv01, xv02, xv03 = mma_m16n8k32_f32_e4m3(
                    xv00, xv01, xv02, xv03, a00, a01, a02, a03, b0, b1
                )
                if cutlass.const_expr(two):
                    a_addr1 = w_fp8_g1 + a_row_eff * Int32(w_fp8_stride) + ko + a_col
                    a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(a_addr1)
                    xv10, xv11, xv12, xv13 = mma_m16n8k32_f32_e4m3(
                        xv10, xv11, xv12, xv13, a10, a11, a12, a13, b0, b1
                    )

            acc0[at][0] = acc0[at][0] + xv00 * sc00
            acc0[at][1] = acc0[at][1] + xv01 * sc00
            acc0[at][2] = acc0[at][2] + xv02 * sc01
            acc0[at][3] = acc0[at][3] + xv03 * sc01
            if cutlass.const_expr(two):
                acc1[at][0] = acc1[at][0] + xv10 * sc10
                acc1[at][1] = acc1[at][1] + xv11 * sc10
                acc1[at][2] = acc1[at][2] + xv12 * sc11
                acc1[at][3] = acc1[at][3] + xv13 * sc11
    return acc0, acc1



@dsl_user_op
def _pack_f32x2_to_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    """Convert two Float32 scalars to packed BF16x2 (``lo`` in low 16 bits, ``hi`` in high 16 bits)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(lo).ir_value(loc=loc, ip=ip), Float32(hi).ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _max_bf16x2(a: Uint32, b: Uint32, *, loc=None, ip=None) -> Uint32:
    """Elementwise max of two packed BF16x2 values."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
            "max.bf16x2 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cvt_e4m3x4_to_f16x2_pair(x: Uint32, *, loc=None, ip=None):
    """Unpack 4 E4M3 bytes in ``x`` into (lo_f16x2, hi_f16x2) without explicit shift."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(x).ir_value(loc=loc, ip=ip)],
        """{
        .reg .b16 lo, hi;
        mov.b32 {lo, hi}, $2;
        cvt.rn.f16x2.e4m3x2 $0, lo;
        cvt.rn.f16x2.e4m3x2 $1, hi;
        }""",
        "=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@cute.jit
def _reduce_8warp_bf16x2_scaled(addr: Int32) -> Uint32:
    """Reduce 8 per-warp packed BF16x2 maxima (32 B), clamp to >= 1e-30, and divide by 2^15.

    In BF16, clamping both lanes to ``0x0DA3`` (~1.004e-30, exponent 27) guarantees
    that subtracting ``0x07800780`` (15 from each lane's 8-bit exponent) performs an
    exact ``* (1/32768)`` with zero cross-lane borrow and zero floating-point ops.
    """
    w0, w1, w2, w3 = ld_shared_v4_u32(addr)
    w4, w5, w6, w7 = ld_shared_v4_u32(addr + Int32(16))
    m0 = _max_bf16x2(_max_bf16x2(w0, w1), _max_bf16x2(w2, w3))
    m1 = _max_bf16x2(_max_bf16x2(w4, w5), _max_bf16x2(w6, w7))
    m = _max_bf16x2(_max_bf16x2(m0, m1), Uint32(0x0DA30DA3))
    return m - Uint32(0x07800780)


@dsl_user_op
def _cvt_f32x2_to_f16x2(a: Float32, b: Float32, *, loc=None, ip=None) -> Uint32:
    """Convert two Float32 scalars into packed FP16x2 (``a`` in low 16 bits, ``b`` in high 16 bits)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "cvt.rn.f16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mma_m16n8k16_f32_f16(
    d0: Float32,
    d1: Float32,
    d2: Float32,
    d3: Float32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b0: Uint32,
    b1: Uint32,
    *,
    loc=None,
    ip=None,
):
    """Warp MMA helper for ``mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32``."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [
            Uint32(a0).ir_value(loc=loc, ip=ip),
            Uint32(a1).ir_value(loc=loc, ip=ip),
            Uint32(a2).ir_value(loc=loc, ip=ip),
            Uint32(a3).ir_value(loc=loc, ip=ip),
            Uint32(b0).ir_value(loc=loc, ip=ip),
            Uint32(b1).ir_value(loc=loc, ip=ip),
            Float32(d0).ir_value(loc=loc, ip=ip),
            Float32(d1).ir_value(loc=loc, ip=ip),
            Float32(d2).ir_value(loc=loc, ip=ip),
            Float32(d3).ir_value(loc=loc, ip=ip),
        ],
        """
        mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {$0, $1, $2, $3},
        {$4, $5, $6, $7},
        {$8, $9},
        {$10, $11, $12, $13};
        """,
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@cute.jit
def s0_quantize_q_to_smem_glm_next_mg(
    q_token: cute.Tensor,
    q_fp8_g0_addr: Int32,
    q_fp8_g1_addr: Int32,
    q_sc_g0_view: cute.Tensor,
    q_sc_g1_view: cute.Tensor,
    head_base: Int32,
    valid_hpb: Int32,
    sm_scale_log2: Float32,
    tid: Int32,
    *,
    quant_tile: cutlass.Constexpr,
    num_scales: cutlass.Constexpr,
    hpb: cutlass.Constexpr,
    q_nope_stride: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
):
    """Vectorized streaming (.cs) Q-NoPE E4M3 quantization for GLM_NEXT (d_rope==0).

    Uses 128-bit streaming global loads and 8-lane warp shuffle reductions with
    zero shared-memory atomics, staging all ``n_hg`` head groups before one barrier.
    """
    vecs_per_lane = quant_tile // 64
    total_slots = n_hg * hpb * num_scales
    subgroups = num_threads // 8
    iters = (total_slots + subgroups - 1) // subgroups
    lane8 = tid & Int32(7)
    sub = tid >> Int32(3)

    q_words = []
    for it in cutlass.range_constexpr(iters):
        slot = sub + Int32(it * subgroups)
        g = slot // Int32(hpb * num_scales)
        rem = slot - g * Int32(hpb * num_scales)
        h = rem // Int32(num_scales)
        blk = rem - h * Int32(num_scales)
        for v in cutlass.range_constexpr(vecs_per_lane):
            d = blk * Int32(quant_tile) + Int32(v * 64) + lane8 * Int32(8)
            w0, w1, w2, w3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            if slot < Int32(total_slots):
                in_head = True if cutlass.const_expr(n_hg == 2) else (h < valid_hpb)
                if in_head:
                    q_off = cute.crd2idx(
                        (head_base + g * Int32(hpb) + h, d), q_token.layout
                    )
                    w0, w1, w2, w3 = ld_global_cs_v4_u32(
                        get_ptr_as_int64(q_token, q_off)
                    )
            q_words.append((w0, w1, w2, w3))

    for it in cutlass.range_constexpr(iters):
        slot = sub + Int32(it * subgroups)
        g = slot // Int32(hpb * num_scales)
        rem = slot - g * Int32(hpb * num_scales)
        h = rem // Int32(num_scales)
        blk = rem - h * Int32(num_scales)
        vals = []
        amax = Float32(0.0)
        for v in cutlass.range_constexpr(vecs_per_lane):
            w0, w1, w2, w3 = q_words[it * vecs_per_lane + v]
            for w in (w0, w1, w2, w3):
                lo = _u32_to_f32(w << Uint32(16))
                hi = _u32_to_f32(w & Uint32(0xFFFF0000))
                vals.append(lo)
                vals.append(hi)
                amax = fmax_f32(amax, fabs_f32(lo))
                amax = fmax_f32(amax, fabs_f32(hi))
        for offset in (1, 2, 4):
            amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=offset))
        raw = fmax_f32(amax, Float32(1e-4)) * Float32(1.0 / 448.0)
        if slot < Int32(total_slots) and lane8 == Int32(0):
            scaled_qsc = raw * sm_scale_log2
            if cutlass.const_expr(n_hg == 2):
                if g == Int32(0):
                    q_sc_g0_view[rem] = scaled_qsc
                else:
                    q_sc_g1_view[rem] = scaled_qsc
            else:
                q_sc_g0_view[rem] = scaled_qsc
        inv_scale = rcp_approx_ftz(raw)
        dst_base = q_fp8_g0_addr
        if cutlass.const_expr(n_hg == 2):
            if g != Int32(0):
                dst_base = q_fp8_g1_addr
        for v in cutlass.range_constexpr(vecs_per_lane):
            packed = []
            for pair in cutlass.range_constexpr(4):
                x0 = vals[v * 8 + pair * 2] * inv_scale
                x1 = vals[v * 8 + pair * 2 + 1] * inv_scale
                packed.append(_cvt_f32x2_to_e4m3x2(x0, x1))
            b0 = packed[0] | (packed[1] << Uint32(16))
            b1 = packed[2] | (packed[3] << Uint32(16))
            if slot < Int32(total_slots):
                d = blk * Int32(quant_tile) + Int32(v * 64) + lane8 * Int32(8)
                out_addr = dst_base + h * Int32(q_nope_stride) + d
                st_shared_u32(out_addr, b0)
                st_shared_u32(out_addr + Int32(4), b1)
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=num_threads)


@cute.jit
def s1_qk_nope_glm_next_mg2(
    qk0,
    qk1,
    q_fp8_g0_addr: Int32,
    q_fp8_g1_addr: Int32,
    kv_fp8_base_addr: Int32,
    q_sc_g0_view: cute.Tensor,
    q_sc_g1_view: cute.Tensor,
    w_head_sc_view_all: cute.Tensor,
    warp_id: Int32,
    warp_first_cand: Int32,
    lane: Int32,
    tid: Int32,
    *,
    num_scales: cutlass.Constexpr,
    quant_tile: cutlass.Constexpr,
    hpb: cutlass.Constexpr,
    q_nope_stride: cutlass.Constexpr,
    kv_smem_stride: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
    clear_w_head_sc: cutlass.Constexpr = False,
):
    """Fused MG QK-NoPE for GLM_NEXT (528B record: 512 E4M3 + 4 inline FP32 scales).

    Loads K fragments and inline FP32 scales once per candidate tile and reuses
    them across both head groups with plain FP8 MMA and exact FP32 Q/K scales.
    """
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    gid = lane >> Int32(2)
    tid4 = lane & Int32(3)
    glm_c0 = warp_first_cand + tid4 * Int32(2)
    glm_c1 = glm_c0 + Int32(1)
    glm_scale_base = Int32(num_scales * quant_tile)

    if cutlass.const_expr(clear_w_head_sc):
        if tid < Int32(n_hg * num_scales * hpb):
            w_head_sc_view_all[tid] = Float32(0.0)

    k0u0, k0u1, k0u2, k0u3 = ld_shared_v4_u32(
        kv_fp8_base_addr + glm_c0 * Int32(kv_smem_stride) + glm_scale_base
    )
    k1u0, k1u1, k1u2, k1u3 = ld_shared_v4_u32(
        kv_fp8_base_addr + glm_c1 * Int32(kv_smem_stride) + glm_scale_base
    )
    ks0_all = (
        _u32_to_f32(k0u0),
        _u32_to_f32(k0u1),
        _u32_to_f32(k0u2),
        _u32_to_f32(k0u3),
    )
    ks1_all = (
        _u32_to_f32(k1u0),
        _u32_to_f32(k1u1),
        _u32_to_f32(k1u2),
        _u32_to_f32(k1u3),
    )

    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(16)
    b_row = lane & Int32(7)
    b_col = ((lane >> Int32(3)) & Int32(1)) * Int32(16)
    kv_cand_base = (warp_first_cand + b_row) * Int32(kv_smem_stride) + b_col
    q_row_off = a_row * Int32(q_nope_stride) + a_col

    for blk in cutlass.range_constexpr(num_scales):
        qsc00 = Float32(q_sc_g0_view[gid * Int32(num_scales) + Int32(blk)])
        qsc01 = Float32(0.0)
        if cutlass.const_expr(hi0):
            qsc01 = Float32(
                q_sc_g0_view[(gid + Int32(8)) * Int32(num_scales) + Int32(blk)]
            )
        qsc10 = Float32(0.0)
        qsc11 = Float32(0.0)
        if cutlass.const_expr(two):
            qsc10 = Float32(q_sc_g1_view[gid * Int32(num_scales) + Int32(blk)])
            qsc11 = Float32(
                q_sc_g1_view[(gid + Int32(8)) * Int32(num_scales) + Int32(blk)]
            )
        t00, t01, t02, t03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        t10, t11, t12, t13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        for ks in cutlass.range_constexpr(quant_tile // 32):
            ko = Int32(blk * quant_tile + ks * 32)
            b0, b1 = ldmatrix_m8n8x2_b16(kv_fp8_base_addr + kv_cand_base + ko)
            a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(q_fp8_g0_addr + q_row_off + ko)
            t00, t01, t02, t03 = mma_m16n8k32_f32_e4m3(
                t00, t01, t02, t03, a00, a01, a02, a03, b0, b1
            )
            if cutlass.const_expr(two):
                a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(
                    q_fp8_g1_addr + q_row_off + ko
                )
                t10, t11, t12, t13 = mma_m16n8k32_f32_e4m3(
                    t10, t11, t12, t13, a10, a11, a12, a13, b0, b1
                )
        ks0 = ks0_all[blk]
        ks1 = ks1_all[blk]
        qk0[0] = qk0[0] + t00 * (ks0 * qsc00)
        qk0[1] = qk0[1] + t01 * (ks1 * qsc00)
        if cutlass.const_expr(hi0):
            qk0[2] = qk0[2] + t02 * (ks0 * qsc01)
            qk0[3] = qk0[3] + t03 * (ks1 * qsc01)
        if cutlass.const_expr(two):
            qk1[0] = qk1[0] + t10 * (ks0 * qsc10)
            qk1[1] = qk1[1] + t11 * (ks1 * qsc10)
            qk1[2] = qk1[2] + t12 * (ks0 * qsc11)
            qk1[3] = qk1[3] + t13 * (ks1 * qsc11)
    return qk0, qk1


@cute.jit
def _load_b_fp8_k16_to_f16(
    kv_fp8_base_addr: Int32,
    entry_base: Int32,
    dim: Int32,
    lane: Int32,
    *,
    kv_smem_stride: cutlass.Constexpr,
):
    """Load one K16 sub-tile (16 candidates x 8 dims of E4M3) in identity K-order
    directly into packed (b_lo, b_hi) FP16x2 HMMA B operands."""
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    d = dim + gid
    d_base = d & ~Int32(3)
    d_sel = d & Int32(3)
    sel = ((Int32(4) + d_sel) << Int32(4)) | d_sel
    c2 = entry_base + (tid << Int32(1))

    r0 = ld_shared_u32(kv_fp8_base_addr + c2 * Int32(kv_smem_stride) + d_base)
    r1 = ld_shared_u32(
        kv_fp8_base_addr + (c2 + Int32(1)) * Int32(kv_smem_stride) + d_base
    )
    r2 = ld_shared_u32(
        kv_fp8_base_addr + (c2 + Int32(8)) * Int32(kv_smem_stride) + d_base
    )
    r3 = ld_shared_u32(
        kv_fp8_base_addr + (c2 + Int32(9)) * Int32(kv_smem_stride) + d_base
    )
    return (
        _cvt_e4m3x2_to_f16x2(byte_perm(r0, r1, sel)),
        _cvt_e4m3x2_to_f16x2(byte_perm(r2, r3, sel)),
    )


@cute.jit
def s6_xv_nope_glm_next_mg2(
    w_pre0,
    w_pre1,
    acc0,
    acc1,
    kv_fp8_base_addr: Int32,
    w_fp8_base_addr: Int32,
    w_head_sc_view_all: cute.Tensor,
    warp_id: Int32,
    lane: Int32,
    *,
    n_v_chunks: cutlass.Constexpr,
    v_chunk: cutlass.Constexpr,
    hpb: cutlass.Constexpr,
    bi: cutlass.Constexpr,
    kv_smem_stride: cutlass.Constexpr,
    w_fp8_stride: cutlass.Constexpr,
    w_fp8_group_stride: cutlass.Constexpr,
    w_fp8_parity_stride: cutlass.Constexpr,
    n_warps: cutlass.Constexpr,
    nt_per_warp_xv: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
):
    """Fused MG single-pass FP16 HMMA XV-NoPE for GLM_NEXT (528B record, 4 FP32 V scales).

    Computes per-head, per-V-chunk dynamic maxima of ``|w_pre * v_scale|`` via
    lock-free packed BF16x2 reduction (with XOR-swizzled 32 B per-slot staging
    for conflict-free LDS.128) and scales each head's weights independently into
    ``[-32768, 32768]`` in FP16 with FP32 accumulation. For ``nt_per_warp_xv==2``
    (16 contiguous dims/warp), loads V directly with ``ldmatrix.m16n16.x1.trans.b8``,
    unpacks 4 E4M3 bytes per word without explicit shifts, and pipelines V loads
    across K16 steps and paired V-chunks.
    """
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    bar_kw = dict(barrier_id=barrier_id, number_of_threads=num_threads)

    gid = lane >> Int32(2)
    tid4 = lane & Int32(3)
    quad_base = gid << Int32(2)
    cand_e0 = warp_id * Int32(8) + tid4 * Int32(2)
    cand_e1 = cand_e0 + Int32(1)
    use_ldm16 = cutlass.const_expr(nt_per_warp_xv == 2)
    if cutlass.const_expr(use_ldm16):
        # Match ldmatrix.m16n16.x1.trans.b8 B-fragment K-order inside each 16-cand
        # tile: pair (c_in16, c_in16+1) lands at ((c&2)<<2) | ((c&12)>>1).
        wcol_e0 = (
            (cand_e0 & ~Int32(15))
            + ((cand_e0 & Int32(2)) << Int32(2))
            + ((cand_e0 & Int32(12)) >> Int32(1))
        )
        wcol_bytes = wcol_e0 * Int32(2)
    else:
        wcol_bytes = cand_e0 * Int32(2)

    glm_scale_base = Int32(n_v_chunks * v_chunk)
    v0u0, v0u1, v0u2, v0u3 = ld_shared_v4_u32(
        kv_fp8_base_addr + cand_e0 * Int32(kv_smem_stride) + glm_scale_base
    )
    v1u0, v1u1, v1u2, v1u3 = ld_shared_v4_u32(
        kv_fp8_base_addr + cand_e1 * Int32(kv_smem_stride) + glm_scale_base
    )
    raw_vsc0 = (
        _u32_to_f32(v0u0),
        _u32_to_f32(v0u1),
        _u32_to_f32(v0u2),
        _u32_to_f32(v0u3),
    )
    raw_vsc1 = (
        _u32_to_f32(v1u0),
        _u32_to_f32(v1u1),
        _u32_to_f32(v1u2),
        _u32_to_f32(v1u3),
    )

    pv00_0, pv00_1 = [], []
    pv01_0, pv01_1 = [], []
    pv10_0, pv10_1 = [], []
    pv11_0, pv11_1 = [], []

    w_head_sc_base = shared_ptr_to_u32(w_head_sc_view_all.iterator)
    if cutlass.const_expr(use_ldm16 and n_warps == 8):
        # Lock-free packed BF16x2-ceil absmax reduction: [g, vc, gid ^ vc, warp_id] u32.
        # Packs (h=gid, h=gid+8) into one BF16x2 word BEFORE the quad butterfly,
        # halving SHFL.BFLY, max ops, and SMEM stores while keeping 32 B per
        # (g, vc, gid) conflict-free across tid4 on LDS.128 via (gid ^ vc).
        sc_g1_bytes = n_v_chunks * 8 * 32
        for vc in cutlass.range_constexpr(n_v_chunks):
            vs0 = raw_vsc0[vc]
            vs1 = raw_vsc1[vc]
            a0 = w_pre0[0] * vs0
            a1 = w_pre0[1] * vs1
            pv00_0.append(a0)
            pv00_1.append(a1)
            m00 = fmax_f32(fabs_f32(a0), fabs_f32(a1))
            if cutlass.const_expr(hi0):
                b0 = w_pre0[2] * vs0
                b1 = w_pre0[3] * vs1
                pv01_0.append(b0)
                pv01_1.append(b1)
                m01 = fmax_f32(fabs_f32(b0), fabs_f32(b1))
            else:
                pv01_0.append(Float32(0.0))
                pv01_1.append(Float32(0.0))
                m01 = Float32(0.0)
            p0_pk = _pack_f32x2_to_bf16x2(m00, m01)
            p0_pk = _max_bf16x2(p0_pk, cute.arch.shuffle_sync_bfly(p0_pk, offset=2))
            p0_pk = _max_bf16x2(p0_pk, cute.arch.shuffle_sync_bfly(p0_pk, offset=1))
            slot_off = (Int32(vc * 8) + (gid ^ Int32(vc))) * Int32(32) + warp_id * Int32(4)
            if tid4 == Int32(0):
                st_shared_u32(w_head_sc_base + slot_off, p0_pk)
            if cutlass.const_expr(two):
                c0 = w_pre1[0] * vs0
                c1 = w_pre1[1] * vs1
                d0 = w_pre1[2] * vs0
                d1 = w_pre1[3] * vs1
                pv10_0.append(c0)
                pv10_1.append(c1)
                pv11_0.append(d0)
                pv11_1.append(d1)
                m10 = fmax_f32(fabs_f32(c0), fabs_f32(c1))
                m11 = fmax_f32(fabs_f32(d0), fabs_f32(d1))
                p1_pk = _pack_f32x2_to_bf16x2(m10, m11)
                p1_pk = _max_bf16x2(p1_pk, cute.arch.shuffle_sync_bfly(p1_pk, offset=2))
                p1_pk = _max_bf16x2(p1_pk, cute.arch.shuffle_sync_bfly(p1_pk, offset=1))
                if tid4 == Int32(0):
                    st_shared_u32(
                        w_head_sc_base + Int32(sc_g1_bytes) + slot_off, p1_pk
                    )
            else:
                pv10_0.append(Float32(0.0))
                pv10_1.append(Float32(0.0))
                pv11_0.append(Float32(0.0))
                pv11_1.append(Float32(0.0))
        cute.arch.barrier(**bar_kw)

        my_vc_addr = w_head_sc_base + (tid4 * Int32(8) + (gid ^ tid4)) * Int32(32)
        my_sc0_pk = _reduce_8warp_bf16x2_scaled(my_vc_addr)
        my_s00 = _u32_to_f32(my_sc0_pk << Uint32(16))
        my_i00 = rcp_approx_ftz(my_s00)
        my_i01 = Float32(0.0)
        if cutlass.const_expr(hi0):
            my_s01 = _u32_to_f32(my_sc0_pk & Uint32(0xFFFF0000))
            my_i01 = rcp_approx_ftz(my_s01)
        my_sc1_pk = Uint32(0)
        my_i10 = Float32(0.0)
        my_i11 = Float32(0.0)
        if cutlass.const_expr(two):
            my_sc1_pk = _reduce_8warp_bf16x2_scaled(my_vc_addr + Int32(sc_g1_bytes))
            my_i10 = rcp_approx_ftz(_u32_to_f32(my_sc1_pk << Uint32(16)))
            my_i11 = rcp_approx_ftz(_u32_to_f32(my_sc1_pk & Uint32(0xFFFF0000)))
        sc0_pk_list = [
            cute.arch.shuffle_sync(my_sc0_pk, quad_base + Int32(vc))
            for vc in range(n_v_chunks)
        ]
        sc00_list = [_u32_to_f32(sc0_pk_list[vc] << Uint32(16)) for vc in range(n_v_chunks)]
        sc01_list = [
            _u32_to_f32(sc0_pk_list[vc] & Uint32(0xFFFF0000)) if hi0 else Float32(0.0)
            for vc in range(n_v_chunks)
        ]
        sc1_pk_list = [
            cute.arch.shuffle_sync(my_sc1_pk, quad_base + Int32(vc)) if two else Uint32(0)
            for vc in range(n_v_chunks)
        ]
        sc10_list = [
            _u32_to_f32(sc1_pk_list[vc] << Uint32(16)) if two else Float32(0.0)
            for vc in range(n_v_chunks)
        ]
        sc11_list = [
            _u32_to_f32(sc1_pk_list[vc] & Uint32(0xFFFF0000)) if two else Float32(0.0)
            for vc in range(n_v_chunks)
        ]
    else:
        w_head_sc_lane_base = w_head_sc_base + gid * Int32(4)
        g1_sc_off = n_v_chunks * hpb
        for vc in cutlass.range_constexpr(n_v_chunks):
            vs0 = raw_vsc0[vc]
            vs1 = raw_vsc1[vc]
            a0 = w_pre0[0] * vs0
            a1 = w_pre0[1] * vs1
            pv00_0.append(a0)
            pv00_1.append(a1)
            m00 = fmax_f32(fabs_f32(a0), fabs_f32(a1))
            m00 = fmax_f32(m00, cute.arch.shuffle_sync_bfly(m00, offset=2))
            m00 = fmax_f32(m00, cute.arch.shuffle_sync_bfly(m00, offset=1))
            if tid4 == Int32(0):
                atomic_max_shared_f32_offset(w_head_sc_lane_base, vc * hpb * 4, m00)
            if cutlass.const_expr(hi0):
                b0 = w_pre0[2] * vs0
                b1 = w_pre0[3] * vs1
                pv01_0.append(b0)
                pv01_1.append(b1)
                m01 = fmax_f32(fabs_f32(b0), fabs_f32(b1))
                m01 = fmax_f32(m01, cute.arch.shuffle_sync_bfly(m01, offset=2))
                m01 = fmax_f32(m01, cute.arch.shuffle_sync_bfly(m01, offset=1))
                if tid4 == Int32(0):
                    atomic_max_shared_f32_offset(
                        w_head_sc_lane_base, (vc * hpb + 8) * 4, m01
                    )
            else:
                pv01_0.append(Float32(0.0))
                pv01_1.append(Float32(0.0))
            if cutlass.const_expr(two):
                c0 = w_pre1[0] * vs0
                c1 = w_pre1[1] * vs1
                d0 = w_pre1[2] * vs0
                d1 = w_pre1[3] * vs1
                pv10_0.append(c0)
                pv10_1.append(c1)
                pv11_0.append(d0)
                pv11_1.append(d1)
                m10 = fmax_f32(fabs_f32(c0), fabs_f32(c1))
                m10 = fmax_f32(m10, cute.arch.shuffle_sync_bfly(m10, offset=2))
                m10 = fmax_f32(m10, cute.arch.shuffle_sync_bfly(m10, offset=1))
                m11 = fmax_f32(fabs_f32(d0), fabs_f32(d1))
                m11 = fmax_f32(m11, cute.arch.shuffle_sync_bfly(m11, offset=2))
                m11 = fmax_f32(m11, cute.arch.shuffle_sync_bfly(m11, offset=1))
                if tid4 == Int32(0):
                    atomic_max_shared_f32_offset(
                        w_head_sc_lane_base, (g1_sc_off + vc * hpb) * 4, m10
                    )
                    atomic_max_shared_f32_offset(
                        w_head_sc_lane_base, (g1_sc_off + vc * hpb + 8) * 4, m11
                    )
            else:
                pv10_0.append(Float32(0.0))
                pv10_1.append(Float32(0.0))
                pv11_0.append(Float32(0.0))
                pv11_1.append(Float32(0.0))
        cute.arch.barrier(**bar_kw)

        inv_f16_peak = Float32(1.0 / 32768.0)
        my_vc_addr = w_head_sc_lane_base + tid4 * Int32(hpb * 4)
        my_s00 = (
            fmax_f32(ld_shared_f32_offset(my_vc_addr, 0), Float32(1e-30)) * inv_f16_peak
        )
        my_i00 = rcp_approx_ftz(my_s00)
        my_s01 = Float32(0.0)
        my_i01 = Float32(0.0)
        if cutlass.const_expr(hi0):
            my_s01 = (
                fmax_f32(ld_shared_f32_offset(my_vc_addr, 8 * 4), Float32(1e-30))
                * inv_f16_peak
            )
            my_i01 = rcp_approx_ftz(my_s01)
        my_s10 = Float32(0.0)
        my_i10 = Float32(0.0)
        my_s11 = Float32(0.0)
        my_i11 = Float32(0.0)
        if cutlass.const_expr(two):
            my_s10 = (
                fmax_f32(ld_shared_f32_offset(my_vc_addr, g1_sc_off * 4), Float32(1e-30))
                * inv_f16_peak
            )
            my_s11 = (
                fmax_f32(
                    ld_shared_f32_offset(my_vc_addr, (g1_sc_off + 8) * 4), Float32(1e-30)
                )
                * inv_f16_peak
            )
            my_i10 = rcp_approx_ftz(my_s10)
            my_i11 = rcp_approx_ftz(my_s11)
        sc00_list = [
            cute.arch.shuffle_sync(my_s00, quad_base + Int32(vc))
            for vc in range(n_v_chunks)
        ]
        sc01_list = [
            cute.arch.shuffle_sync(my_s01, quad_base + Int32(vc)) if hi0 else Float32(0.0)
            for vc in range(n_v_chunks)
        ]
        sc10_list = [
            cute.arch.shuffle_sync(my_s10, quad_base + Int32(vc)) if two else Float32(0.0)
            for vc in range(n_v_chunks)
        ]
        sc11_list = [
            cute.arch.shuffle_sync(my_s11, quad_base + Int32(vc)) if two else Float32(0.0)
            for vc in range(n_v_chunks)
        ]

    inv00_list = [
        cute.arch.shuffle_sync(my_i00, quad_base + Int32(vc))
        for vc in range(n_v_chunks)
    ]
    inv01_list = [
        cute.arch.shuffle_sync(my_i01, quad_base + Int32(vc)) if hi0 else Float32(0.0)
        for vc in range(n_v_chunks)
    ]
    inv10_list = [
        cute.arch.shuffle_sync(my_i10, quad_base + Int32(vc)) if two else Float32(0.0)
        for vc in range(n_v_chunks)
    ]
    inv11_list = [
        cute.arch.shuffle_sync(my_i11, quad_base + Int32(vc)) if two else Float32(0.0)
        for vc in range(n_v_chunks)
    ]

    # 144 B row stride = 64 FP16s (128 B) + 16 B padding -> zero ldmatrix bank conflicts.
    w16_stride = 144
    w16_group = hpb * w16_stride  # 2,304 B
    w16_vc = n_hg * w16_group  # 4,608 B (n_hg=2) or 2,304 B (n_hg=1)
    row0_off = gid * Int32(w16_stride) + wcol_bytes
    row1_off = (gid + Int32(8)) * Int32(w16_stride) + wcol_bytes
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(16)
    a_row_off = a_row * Int32(w16_stride) + a_col
    row_lane = lane & Int32(15)
    v_lane_base = kv_fp8_base_addr + row_lane * Int32(kv_smem_stride) + warp_id * Int32(16)

    for pair in cutlass.range_constexpr(n_v_chunks // 2):
        if cutlass.const_expr(pair > 0):
            cute.arch.barrier(**bar_kw)
        for sub in cutlass.range_constexpr(2):
            vc = pair * 2 + sub
            g0_base = w_fp8_base_addr + Int32(sub * w16_vc)
            g1_base = g0_base + Int32(w16_group)
            i00 = inv00_list[vc]
            st_shared_u32(
                g0_base + row0_off,
                _cvt_f32x2_to_f16x2(pv00_0[vc] * i00, pv00_1[vc] * i00),
            )
            if cutlass.const_expr(hi0):
                i01 = inv01_list[vc]
                st_shared_u32(
                    g0_base + row1_off,
                    _cvt_f32x2_to_f16x2(pv01_0[vc] * i01, pv01_1[vc] * i01),
                )
            if cutlass.const_expr(two):
                i10 = inv10_list[vc]
                i11 = inv11_list[vc]
                st_shared_u32(
                    g1_base + row0_off,
                    _cvt_f32x2_to_f16x2(pv10_0[vc] * i10, pv10_1[vc] * i10),
                )
                st_shared_u32(
                    g1_base + row1_off,
                    _cvt_f32x2_to_f16x2(pv11_0[vc] * i11, pv11_1[vc] * i11),
                )
        cute.arch.barrier(**bar_kw)

        if cutlass.const_expr(use_ldm16):
            r0_cur, r1_cur = ldmatrix_m16n16x1_trans_b8(
                v_lane_base + Int32((pair * 2) * v_chunk)
            )
            for sub in cutlass.range_constexpr(2):
                vc = pair * 2 + sub
                g0_base = w_fp8_base_addr + Int32(sub * w16_vc)
                g1_base = g0_base + Int32(w16_group)
                v_warp_base = v_lane_base + Int32(vc * v_chunk)
                xv0_0 = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                xv0_1 = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                xv1_0 = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                xv1_1 = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                for k16 in cutlass.range_constexpr(bi // 16):
                    ko = Int32(k16 * 16)
                    a_off = a_row_off + ko * Int32(2)
                    a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(g0_base + a_off)
                    b0_lo, b0_hi = _cvt_e4m3x4_to_f16x2_pair(r0_cur)
                    b1_lo, b1_hi = _cvt_e4m3x4_to_f16x2_pair(r1_cur)
                    if cutlass.const_expr(k16 + 1 < bi // 16):
                        r0_nxt, r1_nxt = ldmatrix_m16n16x1_trans_b8(
                            v_warp_base + Int32((k16 + 1) * 16 * kv_smem_stride)
                        )
                    elif cutlass.const_expr(sub == 0):
                        r0_nxt, r1_nxt = ldmatrix_m16n16x1_trans_b8(
                            v_lane_base + Int32((vc + 1) * v_chunk)
                        )
                    xv0_0[0], xv0_0[1], xv0_0[2], xv0_0[3] = _mma_m16n8k16_f32_f16(
                        xv0_0[0], xv0_0[1], xv0_0[2], xv0_0[3],
                        a00, a01, a02, a03, b0_lo, b0_hi,
                    )
                    xv0_1[0], xv0_1[1], xv0_1[2], xv0_1[3] = _mma_m16n8k16_f32_f16(
                        xv0_1[0], xv0_1[1], xv0_1[2], xv0_1[3],
                        a00, a01, a02, a03, b1_lo, b1_hi,
                    )
                    if cutlass.const_expr(two):
                        a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(g1_base + a_off)
                        xv1_0[0], xv1_0[1], xv1_0[2], xv1_0[3] = _mma_m16n8k16_f32_f16(
                            xv1_0[0], xv1_0[1], xv1_0[2], xv1_0[3],
                            a10, a11, a12, a13, b0_lo, b0_hi,
                        )
                        xv1_1[0], xv1_1[1], xv1_1[2], xv1_1[3] = _mma_m16n8k16_f32_f16(
                            xv1_1[0], xv1_1[1], xv1_1[2], xv1_1[3],
                            a10, a11, a12, a13, b1_lo, b1_hi,
                        )
                    if cutlass.const_expr(k16 + 1 < bi // 16 or sub == 0):
                        r0_cur, r1_cur = r0_nxt, r1_nxt
                sc00 = sc00_list[vc]
                sc01 = sc01_list[vc]
                sc10 = sc10_list[vc]
                sc11 = sc11_list[vc]
                at0 = vc * 2
                at1 = vc * 2 + 1
                acc0[at0][0] = acc0[at0][0] + xv0_0[0] * sc00
                acc0[at0][1] = acc0[at0][1] + xv0_0[1] * sc00
                acc0[at1][0] = acc0[at1][0] + xv0_1[0] * sc00
                acc0[at1][1] = acc0[at1][1] + xv0_1[1] * sc00
                if cutlass.const_expr(hi0):
                    acc0[at0][2] = acc0[at0][2] + xv0_0[2] * sc01
                    acc0[at0][3] = acc0[at0][3] + xv0_0[3] * sc01
                    acc0[at1][2] = acc0[at1][2] + xv0_1[2] * sc01
                    acc0[at1][3] = acc0[at1][3] + xv0_1[3] * sc01
                if cutlass.const_expr(two):
                    acc1[at0][0] = acc1[at0][0] + xv1_0[0] * sc10
                    acc1[at0][1] = acc1[at0][1] + xv1_0[1] * sc10
                    acc1[at0][2] = acc1[at0][2] + xv1_0[2] * sc11
                    acc1[at0][3] = acc1[at0][3] + xv1_0[3] * sc11
                    acc1[at1][0] = acc1[at1][0] + xv1_1[0] * sc10
                    acc1[at1][1] = acc1[at1][1] + xv1_1[1] * sc10
                    acc1[at1][2] = acc1[at1][2] + xv1_1[2] * sc11
                    acc1[at1][3] = acc1[at1][3] + xv1_1[3] * sc11
        else:
            for sub in cutlass.range_constexpr(2):
                vc = pair * 2 + sub
                g0_base = w_fp8_base_addr + Int32(sub * w16_vc)
                g1_base = g0_base + Int32(w16_group)
                xv0_all = [
                    [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                    for _ in range(nt_per_warp_xv)
                ]
                xv1_all = [
                    [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                    for _ in range(nt_per_warp_xv)
                ]
                for k16 in cutlass.range_constexpr(bi // 16):
                    ko = Int32(k16 * 16)
                    b_f16 = [
                        _load_b_fp8_k16_to_f16(
                            kv_fp8_base_addr,
                            ko,
                            Int32(vc * v_chunk)
                            + (Int32(nt * n_warps) + warp_id) * Int32(8),
                            lane,
                            kv_smem_stride=kv_smem_stride,
                        )
                        for nt in range(nt_per_warp_xv)
                    ]
                    a_off = a_row_off + ko * Int32(2)
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(g0_base + a_off)
                    for nt in cutlass.range_constexpr(nt_per_warp_xv):
                        xv0_all[nt][0], xv0_all[nt][1], xv0_all[nt][2], xv0_all[nt][3] = (
                            _mma_m16n8k16_f32_f16(
                                xv0_all[nt][0],
                                xv0_all[nt][1],
                                xv0_all[nt][2],
                                xv0_all[nt][3],
                                a0,
                                a1,
                                a2,
                                a3,
                                b_f16[nt][0],
                                b_f16[nt][1],
                            )
                        )
                    if cutlass.const_expr(two):
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(g1_base + a_off)
                        for nt in cutlass.range_constexpr(nt_per_warp_xv):
                            (
                                xv1_all[nt][0],
                                xv1_all[nt][1],
                                xv1_all[nt][2],
                                xv1_all[nt][3],
                            ) = _mma_m16n8k16_f32_f16(
                                xv1_all[nt][0],
                                xv1_all[nt][1],
                                xv1_all[nt][2],
                                xv1_all[nt][3],
                                a0,
                                a1,
                                a2,
                                a3,
                                b_f16[nt][0],
                                b_f16[nt][1],
                            )
                sc00 = sc00_list[vc]
                sc01 = sc01_list[vc]
                sc10 = sc10_list[vc]
                sc11 = sc11_list[vc]
                for nt in cutlass.range_constexpr(nt_per_warp_xv):
                    at = vc * nt_per_warp_xv + nt
                    acc0[at][0] = acc0[at][0] + xv0_all[nt][0] * sc00
                    acc0[at][1] = acc0[at][1] + xv0_all[nt][1] * sc00
                    if cutlass.const_expr(hi0):
                        acc0[at][2] = acc0[at][2] + xv0_all[nt][2] * sc01
                        acc0[at][3] = acc0[at][3] + xv0_all[nt][3] * sc01
                    if cutlass.const_expr(two):
                        acc1[at][0] = acc1[at][0] + xv1_all[nt][0] * sc10
                        acc1[at][1] = acc1[at][1] + xv1_all[nt][1] * sc10
                        acc1[at][2] = acc1[at][2] + xv1_all[nt][2] * sc11
                        acc1[at][3] = acc1[at][3] + xv1_all[nt][3] * sc11
    return acc0, acc1


@cute.jit
def _s1_qk_nope_glm_next_mg2_pipelined(
    q_fp8_g0_addr: Int32,
    q_fp8_g1_addr: Int32,
    kv_fp8_base_addr: Int32,
    qsc00_all,
    qsc01_all,
    qsc10_all,
    qsc11_all,
    warp_first_cand: Int32,
    lane: Int32,
    *,
    num_scales: cutlass.Constexpr,
    quant_tile: cutlass.Constexpr,
    q_nope_stride: cutlass.Constexpr,
    kv_smem_stride: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
):
    """Pipelined FP8 QK-NoPE for GLM_NEXT (512 E4M3 + 4 inline FP32 scales).

    Consumes register-resident Q block scales (loaded once before the tile loop),
    loads per-candidate inline K/V scales with 128-bit shared loads, pipelines
    ``ldmatrix`` across all 16 k32 steps so group-1 and next-step fragment loads
    overlap with FP8 MMA execution, and returns raw Uint32 K/V scale words for
    mask-and-reuse in XV-NoPE.
    """
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    tid4 = lane & Int32(3)
    glm_c0 = warp_first_cand + tid4 * Int32(2)
    glm_c1 = glm_c0 + Int32(1)
    glm_scale_base = Int32(num_scales * quant_tile)

    k0u0, k0u1, k0u2, k0u3 = ld_shared_v4_u32(
        kv_fp8_base_addr + glm_c0 * Int32(kv_smem_stride) + glm_scale_base
    )
    k1u0, k1u1, k1u2, k1u3 = ld_shared_v4_u32(
        kv_fp8_base_addr + glm_c1 * Int32(kv_smem_stride) + glm_scale_base
    )
    ks0_all = (
        _u32_to_f32(k0u0),
        _u32_to_f32(k0u1),
        _u32_to_f32(k0u2),
        _u32_to_f32(k0u3),
    )
    ks1_all = (
        _u32_to_f32(k1u0),
        _u32_to_f32(k1u1),
        _u32_to_f32(k1u2),
        _u32_to_f32(k1u3),
    )

    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(16)
    b_row = lane & Int32(7)
    b_col = ((lane >> Int32(3)) & Int32(1)) * Int32(16)
    kv_cand_base = (warp_first_cand + b_row) * Int32(kv_smem_stride) + b_col
    q_row_off = a_row * Int32(q_nope_stride) + a_col

    k_steps_per_blk = quant_tile // 32
    total_k_steps = num_scales * k_steps_per_blk

    b0_cur, b1_cur = ldmatrix_m8n8x2_b16(kv_fp8_base_addr + kv_cand_base)
    a00_cur, a01_cur, a02_cur, a03_cur = ldmatrix_m8n8x4_b16(
        q_fp8_g0_addr + q_row_off
    )

    qk00, qk01, qk02, qk03 = (
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
    )
    qk10, qk11, qk12, qk13 = (
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
    )

    for blk in cutlass.range_constexpr(num_scales):
        t00, t01, t02, t03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        t10, t11, t12, t13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        for ks in cutlass.range_constexpr(k_steps_per_blk):
            step = blk * k_steps_per_blk + ks
            ko = Int32(step * 32)
            if cutlass.const_expr(two):
                a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(
                    q_fp8_g1_addr + q_row_off + ko
                )
            t00, t01, t02, t03 = mma_m16n8k32_f32_e4m3(
                t00,
                t01,
                t02,
                t03,
                a00_cur,
                a01_cur,
                a02_cur,
                a03_cur,
                b0_cur,
                b1_cur,
            )
            if cutlass.const_expr(step + 1 < total_k_steps):
                ko_nxt = Int32((step + 1) * 32)
                b0_nxt, b1_nxt = ldmatrix_m8n8x2_b16(
                    kv_fp8_base_addr + kv_cand_base + ko_nxt
                )
                a00_nxt, a01_nxt, a02_nxt, a03_nxt = ldmatrix_m8n8x4_b16(
                    q_fp8_g0_addr + q_row_off + ko_nxt
                )
            if cutlass.const_expr(two):
                t10, t11, t12, t13 = mma_m16n8k32_f32_e4m3(
                    t10,
                    t11,
                    t12,
                    t13,
                    a10,
                    a11,
                    a12,
                    a13,
                    b0_cur,
                    b1_cur,
                )
            if cutlass.const_expr(step + 1 < total_k_steps):
                b0_cur, b1_cur = b0_nxt, b1_nxt
                a00_cur, a01_cur, a02_cur, a03_cur = (
                    a00_nxt,
                    a01_nxt,
                    a02_nxt,
                    a03_nxt,
                )
        ks0 = ks0_all[blk]
        ks1 = ks1_all[blk]
        if cutlass.const_expr(blk == 0):
            qk00 = t00 * (ks0 * qsc00_all[blk])
            qk01 = t01 * (ks1 * qsc00_all[blk])
            if cutlass.const_expr(hi0):
                qk02 = t02 * (ks0 * qsc01_all[blk])
                qk03 = t03 * (ks1 * qsc01_all[blk])
            if cutlass.const_expr(two):
                qk10 = t10 * (ks0 * qsc10_all[blk])
                qk11 = t11 * (ks1 * qsc10_all[blk])
                qk12 = t12 * (ks0 * qsc11_all[blk])
                qk13 = t13 * (ks1 * qsc11_all[blk])
        else:
            qk00 = qk00 + t00 * (ks0 * qsc00_all[blk])
            qk01 = qk01 + t01 * (ks1 * qsc00_all[blk])
            if cutlass.const_expr(hi0):
                qk02 = qk02 + t02 * (ks0 * qsc01_all[blk])
                qk03 = qk03 + t03 * (ks1 * qsc01_all[blk])
            if cutlass.const_expr(two):
                qk10 = qk10 + t10 * (ks0 * qsc10_all[blk])
                qk11 = qk11 + t11 * (ks1 * qsc10_all[blk])
                qk12 = qk12 + t12 * (ks0 * qsc11_all[blk])
                qk13 = qk13 + t13 * (ks1 * qsc11_all[blk])
    return (
        qk00,
        qk01,
        qk02,
        qk03,
        qk10,
        qk11,
        qk12,
        qk13,
        k0u0,
        k0u1,
        k0u2,
        k0u3,
        k1u0,
        k1u1,
        k1u2,
        k1u3,
    )


@cute.jit
def _s3_mask_glm_next_mg2_prefetched(
    qk00: Float32,
    qk01: Float32,
    qk02: Float32,
    qk03: Float32,
    qk10: Float32,
    qk11: Float32,
    qk12: Float32,
    qk13: Float32,
    k0u0: Uint32,
    k0u1: Uint32,
    k0u2: Uint32,
    k0u3: Uint32,
    k1u0: Uint32,
    k1u1: Uint32,
    k1u2: Uint32,
    k1u3: Uint32,
    idx0: Int32,
    idx1: Int32,
    kv_fp8_b: Int32,
    warp_first_cand: Int32,
    sm_scale_log2: Float32,
    lane: Int32,
    *,
    kv_smem_stride: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
    skip_scale: cutlass.Constexpr = False,
    coherent_loads: cutlass.Constexpr = False,
):
    """Mask QK scores, bitwise-zero hoisted K/V scales, and clear invalid KV rows.

    Uses pre-fetched candidate indices (``< 0`` when out-of-range or masked) so
    the global index loads overlap with prior PV/QK work. Zeroing ``k*u*`` via
    bitmask prevents non-finite values in unselected records from leaking into
    hoisted V scales.
    """
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    gid = lane >> Int32(2)
    tid4 = lane & Int32(3)
    c0 = warp_first_cand + tid4 * Int32(2)
    c1 = c0 + Int32(1)
    words_per_row = kv_smem_stride // 4

    # All warp lanes must finish QK LDSM reads of kv_fp8_b before any lane
    # overwrites an invalid candidate row in-place.
    cute.arch.sync_warp()
    m0 = Uint32(0xFFFFFFFF)
    if idx0 < Int32(0):
        qk00 = Float32(-1.0e30)
        if cutlass.const_expr(hi0):
            qk02 = Float32(-1.0e30)
        if cutlass.const_expr(two):
            qk10 = Float32(-1.0e30)
            qk12 = Float32(-1.0e30)
        m0 = Uint32(0)
        row0_dst = kv_fp8_b + c0 * Int32(kv_smem_stride)
        w = gid
        while w < Int32(words_per_row):
            st_shared_u32(row0_dst + w * Int32(4), Uint32(0))
            w += Int32(8)
    m1 = Uint32(0xFFFFFFFF)
    if idx1 < Int32(0):
        qk01 = Float32(-1.0e30)
        if cutlass.const_expr(hi0):
            qk03 = Float32(-1.0e30)
        if cutlass.const_expr(two):
            qk11 = Float32(-1.0e30)
            qk13 = Float32(-1.0e30)
        m1 = Uint32(0)
        row1_dst = kv_fp8_b + c1 * Int32(kv_smem_stride)
        w = gid
        while w < Int32(words_per_row):
            st_shared_u32(row1_dst + w * Int32(4), Uint32(0))
            w += Int32(8)

    if cutlass.const_expr(not skip_scale):
        qk00 = qk00 * sm_scale_log2
        qk01 = qk01 * sm_scale_log2
        if cutlass.const_expr(hi0):
            qk02 = qk02 * sm_scale_log2
            qk03 = qk03 * sm_scale_log2
        if cutlass.const_expr(two):
            qk10 = qk10 * sm_scale_log2
            qk11 = qk11 * sm_scale_log2
            qk12 = qk12 * sm_scale_log2
            qk13 = qk13 * sm_scale_log2

    return (
        qk00,
        qk01,
        qk02,
        qk03,
        qk10,
        qk11,
        qk12,
        qk13,
        _u32_to_f32(k0u0 & m0),
        _u32_to_f32(k0u1 & m0),
        _u32_to_f32(k0u2 & m0),
        _u32_to_f32(k0u3 & m0),
        _u32_to_f32(k1u0 & m1),
        _u32_to_f32(k1u1 & m1),
        _u32_to_f32(k1u2 & m1),
        _u32_to_f32(k1u3 & m1),
    )


@cute.jit
def _s4_store_warp_max_glm_next_mg2(
    qk00: Float32,
    qk01: Float32,
    qk02: Float32,
    qk03: Float32,
    qk10: Float32,
    qk11: Float32,
    qk12: Float32,
    qk13: Float32,
    reduce_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    hpb: cutlass.Constexpr,
    reduce_group_bytes: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
):
    """Reduce per-warp score maxima across each 4-lane quad and store to ``reduce_addr``."""
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    gid = lane >> Int32(2)
    tid4 = lane & Int32(3)

    lm00 = fmax_f32(qk00, qk01)
    lm00 = fmax_f32(lm00, cute.arch.shuffle_sync_bfly(lm00, offset=2))
    lm00 = fmax_f32(lm00, cute.arch.shuffle_sync_bfly(lm00, offset=1))
    if cutlass.const_expr(hi0):
        lm01 = fmax_f32(qk02, qk03)
        lm01 = fmax_f32(lm01, cute.arch.shuffle_sync_bfly(lm01, offset=2))
        lm01 = fmax_f32(lm01, cute.arch.shuffle_sync_bfly(lm01, offset=1))
    if cutlass.const_expr(two):
        lm10 = fmax_f32(qk10, qk11)
        lm11 = fmax_f32(qk12, qk13)
        lm10 = fmax_f32(lm10, cute.arch.shuffle_sync_bfly(lm10, offset=2))
        lm11 = fmax_f32(lm11, cute.arch.shuffle_sync_bfly(lm11, offset=2))
        lm10 = fmax_f32(lm10, cute.arch.shuffle_sync_bfly(lm10, offset=1))
        lm11 = fmax_f32(lm11, cute.arch.shuffle_sync_bfly(lm11, offset=1))

    reduce_warp_head_addr = reduce_addr + (warp_id * Int32(hpb) + gid) * Int32(4)
    if tid4 == Int32(0):
        st_shared_f32_offset(reduce_warp_head_addr, 0, lm00)
        if cutlass.const_expr(hi0):
            st_shared_f32_offset(reduce_warp_head_addr, 8 * 4, lm01)
        if cutlass.const_expr(two):
            st_shared_f32_offset(reduce_warp_head_addr, reduce_group_bytes, lm10)
            st_shared_f32_offset(
                reduce_warp_head_addr, reduce_group_bytes + 8 * 4, lm11
            )


@cute.jit
def _s4_reduce_bmax_alpha_glm_next_mg2(
    gmax0_frag: cute.Tensor,
    gmax1_frag: cute.Tensor,
    gsum0_frag: cute.Tensor,
    gsum1_frag: cute.Tensor,
    reduce_addr: Int32,
    lane: Int32,
    *,
    hpb: cutlass.Constexpr,
    reduce_group_bytes: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
    is_first_tile: cutlass.Constexpr = False,
):
    """Reduce 8 per-warp maxima into ``gmax*_frag``, rescale ``gsum*_frag``, and return ``(ngm*, alpha*)``."""
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    gid = lane >> Int32(2)
    tid4 = lane & Int32(3)

    w_addr = reduce_addr + (tid4 * Int32(hpb) + gid) * Int32(4)
    bmax00 = fmax_f32(
        ld_shared_f32_offset(w_addr, 0),
        ld_shared_f32_offset(w_addr, 4 * hpb * 4),
    )
    bmax00 = fmax_f32(bmax00, cute.arch.shuffle_sync_bfly(bmax00, offset=2))
    bmax00 = fmax_f32(bmax00, cute.arch.shuffle_sync_bfly(bmax00, offset=1))

    old_m00 = gmax0_frag[0]
    ngm00 = fmax_f32(old_m00, bmax00)
    gmax0_frag[0] = ngm00
    if cutlass.const_expr(is_first_tile):
        alpha00 = Float32(1.0)
    else:
        alpha00 = _exp2_approx_ftz_f32(old_m00 - ngm00)
        gsum0_frag[0] = gsum0_frag[0] * alpha00

    ngm01 = Float32(-1.0e30)
    alpha01 = Float32(1.0)
    if cutlass.const_expr(hi0):
        bmax01 = fmax_f32(
            ld_shared_f32_offset(w_addr, 8 * 4),
            ld_shared_f32_offset(w_addr, 4 * hpb * 4 + 8 * 4),
        )
        bmax01 = fmax_f32(bmax01, cute.arch.shuffle_sync_bfly(bmax01, offset=2))
        bmax01 = fmax_f32(bmax01, cute.arch.shuffle_sync_bfly(bmax01, offset=1))
        old_m01 = gmax0_frag[1]
        ngm01 = fmax_f32(old_m01, bmax01)
        gmax0_frag[1] = ngm01
        if cutlass.const_expr(not is_first_tile):
            alpha01 = _exp2_approx_ftz_f32(old_m01 - ngm01)
            gsum0_frag[1] = gsum0_frag[1] * alpha01

    ngm10 = Float32(-1.0e30)
    ngm11 = Float32(-1.0e30)
    alpha10 = Float32(1.0)
    alpha11 = Float32(1.0)
    if cutlass.const_expr(two):
        bmax10 = fmax_f32(
            ld_shared_f32_offset(w_addr, reduce_group_bytes),
            ld_shared_f32_offset(w_addr, reduce_group_bytes + 4 * hpb * 4),
        )
        bmax11 = fmax_f32(
            ld_shared_f32_offset(w_addr, reduce_group_bytes + 8 * 4),
            ld_shared_f32_offset(w_addr, reduce_group_bytes + 4 * hpb * 4 + 8 * 4),
        )
        bmax10 = fmax_f32(bmax10, cute.arch.shuffle_sync_bfly(bmax10, offset=2))
        bmax11 = fmax_f32(bmax11, cute.arch.shuffle_sync_bfly(bmax11, offset=2))
        bmax10 = fmax_f32(bmax10, cute.arch.shuffle_sync_bfly(bmax10, offset=1))
        bmax11 = fmax_f32(bmax11, cute.arch.shuffle_sync_bfly(bmax11, offset=1))
        old_m10 = gmax1_frag[0]
        ngm10 = fmax_f32(old_m10, bmax10)
        gmax1_frag[0] = ngm10
        old_m11 = gmax1_frag[1]
        ngm11 = fmax_f32(old_m11, bmax11)
        gmax1_frag[1] = ngm11
        if cutlass.const_expr(not is_first_tile):
            alpha10 = _exp2_approx_ftz_f32(old_m10 - ngm10)
            alpha11 = _exp2_approx_ftz_f32(old_m11 - ngm11)
            gsum1_frag[0] = gsum1_frag[0] * alpha10
            gsum1_frag[1] = gsum1_frag[1] * alpha11

    return ngm00, ngm01, ngm10, ngm11, alpha00, alpha01, alpha10, alpha11


@cute.jit
def _s6b_reduce_wsc_glm_next_mg2(
    w_head_sc_base: Int32,
    gid: Int32,
    tid4: Int32,
    *,
    sc_g1_bytes: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
):
    """Reduce 8 per-warp packed BF16x2 absmaxes per lane and compute reciprocal scales."""
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    my_vc_addr = w_head_sc_base + (tid4 * Int32(8) + (gid ^ tid4)) * Int32(32)
    my_sc0_pk = _reduce_8warp_bf16x2_scaled(my_vc_addr)
    my_i00 = rcp_approx_ftz(_u32_to_f32(my_sc0_pk << Uint32(16)))
    my_i01 = Float32(0.0)
    if cutlass.const_expr(hi0):
        my_i01 = rcp_approx_ftz(_u32_to_f32(my_sc0_pk & Uint32(0xFFFF0000)))
    my_sc1_pk = Uint32(0)
    my_i10 = Float32(0.0)
    my_i11 = Float32(0.0)
    if cutlass.const_expr(two):
        my_sc1_pk = _reduce_8warp_bf16x2_scaled(my_vc_addr + Int32(sc_g1_bytes))
        my_i10 = rcp_approx_ftz(_u32_to_f32(my_sc1_pk << Uint32(16)))
        my_i11 = rcp_approx_ftz(_u32_to_f32(my_sc1_pk & Uint32(0xFFFF0000)))
    return my_sc0_pk, my_sc1_pk, my_i00, my_i01, my_i10, my_i11


@cute.jit
def _store_w16_slot_glm_next_mg2(
    w_fp8_addr: Int32,
    row0_off: Int32,
    row1_off: Int32,
    w00: Uint32,
    w01: Uint32,
    w10: Uint32,
    w11: Uint32,
    *,
    slot: cutlass.Constexpr,
    w16_group: cutlass.Constexpr,
    w16_vc: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
):
    """Store one V-chunk's packed FP16x2 weights into slot ``slot`` of ``w_fp8``."""
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    g0_base = w_fp8_addr + Int32(slot * w16_vc)
    st_shared_u32(g0_base + row0_off, w00)
    if cutlass.const_expr(hi0):
        st_shared_u32(g0_base + row1_off, w01)
    if cutlass.const_expr(two):
        g1_base = g0_base + Int32(w16_group)
        st_shared_u32(g1_base + row0_off, w10)
        st_shared_u32(g1_base + row1_off, w11)


@cute.jit
def _pv_accum_vc_glm_next_mg2(
    acc0_frag: cute.Tensor,
    acc1_frag: cute.Tensor,
    xv0_0_0: Float32,
    xv0_0_1: Float32,
    xv0_0_2: Float32,
    xv0_0_3: Float32,
    xv0_1_0: Float32,
    xv0_1_1: Float32,
    xv0_1_2: Float32,
    xv0_1_3: Float32,
    xv1_0_0: Float32,
    xv1_0_1: Float32,
    xv1_0_2: Float32,
    xv1_0_3: Float32,
    xv1_1_0: Float32,
    xv1_1_1: Float32,
    xv1_1_2: Float32,
    xv1_1_3: Float32,
    sc0_pk: Uint32,
    sc1_pk: Uint32,
    *,
    vc: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
):
    """Unpack per-head BF16x2 scales for ``vc`` and accumulate XV tiles into ``acc*_frag``."""
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    at0 = vc * 2
    at1 = vc * 2 + 1
    sc00 = _u32_to_f32(sc0_pk << Uint32(16))
    acc0_frag[at0 * 4 + 0] = acc0_frag[at0 * 4 + 0] + xv0_0_0 * sc00
    acc0_frag[at0 * 4 + 1] = acc0_frag[at0 * 4 + 1] + xv0_0_1 * sc00
    acc0_frag[at1 * 4 + 0] = acc0_frag[at1 * 4 + 0] + xv0_1_0 * sc00
    acc0_frag[at1 * 4 + 1] = acc0_frag[at1 * 4 + 1] + xv0_1_1 * sc00
    if cutlass.const_expr(hi0):
        sc01 = _u32_to_f32(sc0_pk & Uint32(0xFFFF0000))
        acc0_frag[at0 * 4 + 2] = acc0_frag[at0 * 4 + 2] + xv0_0_2 * sc01
        acc0_frag[at0 * 4 + 3] = acc0_frag[at0 * 4 + 3] + xv0_0_3 * sc01
        acc0_frag[at1 * 4 + 2] = acc0_frag[at1 * 4 + 2] + xv0_1_2 * sc01
        acc0_frag[at1 * 4 + 3] = acc0_frag[at1 * 4 + 3] + xv0_1_3 * sc01
    if cutlass.const_expr(two):
        sc10 = _u32_to_f32(sc1_pk << Uint32(16))
        sc11 = _u32_to_f32(sc1_pk & Uint32(0xFFFF0000))
        acc1_frag[at0 * 4 + 0] = acc1_frag[at0 * 4 + 0] + xv1_0_0 * sc10
        acc1_frag[at0 * 4 + 1] = acc1_frag[at0 * 4 + 1] + xv1_0_1 * sc10
        acc1_frag[at0 * 4 + 2] = acc1_frag[at0 * 4 + 2] + xv1_0_2 * sc11
        acc1_frag[at0 * 4 + 3] = acc1_frag[at0 * 4 + 3] + xv1_0_3 * sc11
        acc1_frag[at1 * 4 + 0] = acc1_frag[at1 * 4 + 0] + xv1_1_0 * sc10
        acc1_frag[at1 * 4 + 1] = acc1_frag[at1 * 4 + 1] + xv1_1_1 * sc10
        acc1_frag[at1 * 4 + 2] = acc1_frag[at1 * 4 + 2] + xv1_1_2 * sc11
        acc1_frag[at1 * 4 + 3] = acc1_frag[at1 * 4 + 3] + xv1_1_3 * sc11


@cute.jit
def _pv_one_vc_cross_glm_next_mg2(
    acc0_frag: cute.Tensor,
    acc1_frag: cute.Tensor,
    w_fp8_addr: Int32,
    v_lane_base: Int32,
    a_row_off: Int32,
    r0_cur: Uint32,
    r1_cur: Uint32,
    sc0_pk: Uint32,
    sc1_pk: Uint32,
    empty_mbar_ptr,
    *,
    vc: cutlass.Constexpr,
    slot: cutlass.Constexpr,
    v_chunk: cutlass.Constexpr,
    w16_group: cutlass.Constexpr,
    w16_vc: cutlass.Constexpr,
    kv_smem_stride: cutlass.Constexpr,
    prefetch_next_vc: cutlass.Constexpr = False,
    arrive_empty_on_last_k16: cutlass.Constexpr = False,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
):
    """Run one V-chunk of FP16 HMMA PV with balanced LDSM/HMMA scheduling and
    cross-V-chunk V-load pipelining.

    When ``arrive_empty_on_last_k16`` is set (final V-chunk ``vc=3``), arrives
    on ``empty_mbar_ptr`` immediately after ``k16=3`` unpacks the last V words
    so IO warps begin prefetching tile ``ci+2`` ahead of the final HMMAs and
    accumulator scale-accumulate FFMAs.
    """
    two = cutlass.const_expr(n_hg == 2)
    g0_base = w_fp8_addr + Int32(slot * w16_vc)
    g1_base = g0_base + Int32(w16_group)
    v_warp_base = v_lane_base + Int32(vc * v_chunk)

    xv0_0_0, xv0_0_1, xv0_0_2, xv0_0_3 = (
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
    )
    xv0_1_0, xv0_1_1, xv0_1_2, xv0_1_3 = (
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
    )
    xv1_0_0, xv1_0_1, xv1_0_2, xv1_0_3 = (
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
    )
    xv1_1_0, xv1_1_1, xv1_1_2, xv1_1_3 = (
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
    )

    for k16 in cutlass.range_constexpr(4):
        a_off = a_row_off + Int32(k16 * 32)
        a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(g0_base + a_off)
        b0_lo, b0_hi = _cvt_e4m3x4_to_f16x2_pair(r0_cur)
        b1_lo, b1_hi = _cvt_e4m3x4_to_f16x2_pair(r1_cur)
        if cutlass.const_expr(k16 + 1 < 4):
            r0_nxt, r1_nxt = ldmatrix_m16n16x1_trans_b8(
                v_warp_base + Int32((k16 + 1) * 16 * kv_smem_stride)
            )
        elif cutlass.const_expr(prefetch_next_vc):
            r0_nxt, r1_nxt = ldmatrix_m16n16x1_trans_b8(
                v_lane_base + Int32((vc + 1) * v_chunk)
            )
        else:
            if cutlass.const_expr(arrive_empty_on_last_k16):
                cute.arch.fence_view_async_shared()
                cute.arch.mbarrier_arrive(empty_mbar_ptr)
            r0_nxt, r1_nxt = r0_cur, r1_cur
        xv0_0_0, xv0_0_1, xv0_0_2, xv0_0_3 = _mma_m16n8k16_f32_f16(
            xv0_0_0,
            xv0_0_1,
            xv0_0_2,
            xv0_0_3,
            a00,
            a01,
            a02,
            a03,
            b0_lo,
            b0_hi,
        )
        xv0_1_0, xv0_1_1, xv0_1_2, xv0_1_3 = _mma_m16n8k16_f32_f16(
            xv0_1_0,
            xv0_1_1,
            xv0_1_2,
            xv0_1_3,
            a00,
            a01,
            a02,
            a03,
            b1_lo,
            b1_hi,
        )
        if cutlass.const_expr(two):
            a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(g1_base + a_off)
            xv1_0_0, xv1_0_1, xv1_0_2, xv1_0_3 = _mma_m16n8k16_f32_f16(
                xv1_0_0,
                xv1_0_1,
                xv1_0_2,
                xv1_0_3,
                a10,
                a11,
                a12,
                a13,
                b0_lo,
                b0_hi,
            )
            xv1_1_0, xv1_1_1, xv1_1_2, xv1_1_3 = _mma_m16n8k16_f32_f16(
                xv1_1_0,
                xv1_1_1,
                xv1_1_2,
                xv1_1_3,
                a10,
                a11,
                a12,
                a13,
                b1_lo,
                b1_hi,
            )
        r0_cur, r1_cur = r0_nxt, r1_nxt

    _pv_accum_vc_glm_next_mg2(
        acc0_frag,
        acc1_frag,
        xv0_0_0,
        xv0_0_1,
        xv0_0_2,
        xv0_0_3,
        xv0_1_0,
        xv0_1_1,
        xv0_1_2,
        xv0_1_3,
        xv1_0_0,
        xv1_0_1,
        xv1_0_2,
        xv1_0_3,
        xv1_1_0,
        xv1_1_1,
        xv1_1_2,
        xv1_1_3,
        sc0_pk,
        sc1_pk,
        vc=vc,
        n_hg=n_hg,
        valid_hpb=valid_hpb,
    )
    return r0_cur, r1_cur


@cute.jit
def _run_glm_next_fp8_pipelined(
    topk_row: cute.Tensor,
    q_fp8_g0: Int32,
    q_fp8_g1: Int32,
    q_sc_g0_addr: Int32,
    q_sc_g1_addr: Int32,
    kv_fp8_addr: Int32,
    kv_fp8_buf: Int32,
    reduce_addr: Int32,
    w_fp8_addr: Int32,
    w_head_sc_base: Int32,
    mbar_base,
    acc0_frag: cute.Tensor,
    acc1_frag: cute.Tensor,
    gsum0_frag: cute.Tensor,
    gsum1_frag: cute.Tensor,
    gmax0_frag: cute.Tensor,
    gmax1_frag: cute.Tensor,
    sm_scale_log2: Float32,
    section_len: Int32,
    loop_tiles: Int32,
    warp_first_cand: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    num_scales: cutlass.Constexpr,
    quant_tile: cutlass.Constexpr,
    n_v_chunks: cutlass.Constexpr,
    hpb: cutlass.Constexpr,
    n_acc_tiles: cutlass.Constexpr,
    kv_smem_stride: cutlass.Constexpr,
    q_nope_stride: cutlass.Constexpr,
    reduce_group_bytes: cutlass.Constexpr,
    n_buf: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
    skip_scale: cutlass.Constexpr = False,
    coherent_loads: cutlass.Constexpr = False,
):
    """Register-recycled, zero-spill GLM_NEXT FP8 prefill loop.

    Stacks register recycling and latency hiding onto single-pass FP16 HMMA
    XV-NoPE while preserving a >100% tile IO prefetch window:
      - Preloads per-head Q block scales once into registers (4 LDS.128 for mg2,
        2 for mg1), eliminating 16 SMEM scale loads per tile in QK.
      - Prefetches per-lane candidate indices before QK so global/L2 index
        latency hides behind all 32 FP8 QK MMAs, and hoists inline K/V scales
        from QK through NaN-safe bitwise masking in S3 into XV-NoPE (zero V
        scale SMEM reloads).
      - Pipelines ``ldmatrix`` across all 16 k32 steps of FP8 QK.
      - Packs Pair-1 FP16x2 weights into 8 Uint32 registers before Pair-0 PV on
        mg2 (reclaiming all 32 ``pv`` and 16 ``inv`` registers before PV and
        reducing the inter-pair barrier window to 8 ``STS.32`` stores); on mg1
        stages all 4 V-chunks simultaneously in ``w_fp8`` (3 math BARs/tile and
        continuous cross-V-chunk V-load pipelining across all 4 V-chunks).
      - Releases ``empty[buf]`` immediately when ``vc=3, k16=3`` unpacks the
        final V words from ``kv_fp8[buf]`` (ahead of the final HMMAs and
        accumulator scale-accumulate FFMAs).
    """
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    all_4_w_slots = cutlass.const_expr(n_hg == 1)
    bar_kw = dict(barrier_id=barrier_id, number_of_threads=num_threads)

    gid = lane >> Int32(2)
    tid4 = lane & Int32(3)
    quad_base = gid << Int32(2)
    cand_e0 = warp_id * Int32(8) + tid4 * Int32(2)
    cand_e1 = cand_e0 + Int32(1)
    wcol_e0 = (
        (cand_e0 & ~Int32(15))
        + ((cand_e0 & Int32(2)) << Int32(2))
        + ((cand_e0 & Int32(12)) >> Int32(1))
    )
    wcol_bytes = wcol_e0 * Int32(2)

    w16_stride = 144
    w16_group = hpb * w16_stride
    w16_vc = n_hg * w16_group
    sc_g1_bytes = n_v_chunks * 8 * 32
    row0_off = gid * Int32(w16_stride) + wcol_bytes
    row1_off = (gid + Int32(8)) * Int32(w16_stride) + wcol_bytes
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(16)
    a_row_off = a_row * Int32(w16_stride) + a_col
    row_lane = lane & Int32(15)
    v_lane_off = row_lane * Int32(kv_smem_stride) + warp_id * Int32(16)

    # Preload per-head Q block scales once into registers.
    qs00_u0, qs00_u1, qs00_u2, qs00_u3 = ld_shared_v4_u32(
        q_sc_g0_addr + gid * Int32(16)
    )
    qsc00_all = (
        _u32_to_f32(qs00_u0),
        _u32_to_f32(qs00_u1),
        _u32_to_f32(qs00_u2),
        _u32_to_f32(qs00_u3),
    )
    if cutlass.const_expr(hi0):
        qs01_u0, qs01_u1, qs01_u2, qs01_u3 = ld_shared_v4_u32(
            q_sc_g0_addr + (gid + Int32(8)) * Int32(16)
        )
        qsc01_all = (
            _u32_to_f32(qs01_u0),
            _u32_to_f32(qs01_u1),
            _u32_to_f32(qs01_u2),
            _u32_to_f32(qs01_u3),
        )
    else:
        qsc01_all = (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
    if cutlass.const_expr(two):
        qs10_u0, qs10_u1, qs10_u2, qs10_u3 = ld_shared_v4_u32(
            q_sc_g1_addr + gid * Int32(16)
        )
        qs11_u0, qs11_u1, qs11_u2, qs11_u3 = ld_shared_v4_u32(
            q_sc_g1_addr + (gid + Int32(8)) * Int32(16)
        )
        qsc10_all = (
            _u32_to_f32(qs10_u0),
            _u32_to_f32(qs10_u1),
            _u32_to_f32(qs10_u2),
            _u32_to_f32(qs10_u3),
        )
        qsc11_all = (
            _u32_to_f32(qs11_u0),
            _u32_to_f32(qs11_u1),
            _u32_to_f32(qs11_u2),
            _u32_to_f32(qs11_u3),
        )
    else:
        qsc10_all = (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
        qsc11_all = (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))

    for lc in cutlass.range(loop_tiles, unroll=1):
        ci = Int32(lc)
        buf = ci & Int32(1)
        kv_fp8_b = kv_fp8_addr + buf * kv_fp8_buf
        v_lane_base = kv_fp8_b + v_lane_off

        split_start = ci * Int32(_CAND_WINDOW)
        split_end = split_start + Int32(_CAND_WINDOW)
        if split_end > section_len:
            split_end = section_len
        idx_ptr = get_ptr_as_int64(topk_row, split_start)

        # Prefetch candidate indices before QK so GMEM/L2 latency hides behind QK.
        idx0 = Int32(-1)
        if split_start + cand_e0 < split_end:
            idx0 = _ld_global_index_i32(idx_ptr, cand_e0, coherent_loads=coherent_loads)
        idx1 = Int32(-1)
        if split_start + cand_e1 < split_end:
            idx1 = _ld_global_index_i32(idx_ptr, cand_e1, coherent_loads=coherent_loads)

        # --- S1: pipelined FP8 QK-NoPE + hoisted inline K/V scales ---
        (
            qk00,
            qk01,
            qk02,
            qk03,
            qk10,
            qk11,
            qk12,
            qk13,
            k0u0,
            k0u1,
            k0u2,
            k0u3,
            k1u0,
            k1u1,
            k1u2,
            k1u3,
        ) = _s1_qk_nope_glm_next_mg2_pipelined(
            q_fp8_g0,
            q_fp8_g1,
            kv_fp8_b,
            qsc00_all,
            qsc01_all,
            qsc10_all,
            qsc11_all,
            warp_first_cand,
            lane,
            num_scales=num_scales,
            quant_tile=quant_tile,
            q_nope_stride=q_nope_stride,
            kv_smem_stride=kv_smem_stride,
            n_hg=n_hg,
            valid_hpb=valid_hpb,
        )

        # --- S3: mask QK, bitwise-zero hoisted K/V scales, zero invalid KV rows ---
        (
            qk00,
            qk01,
            qk02,
            qk03,
            qk10,
            qk11,
            qk12,
            qk13,
            vs0_0,
            vs0_1,
            vs0_2,
            vs0_3,
            vs1_0,
            vs1_1,
            vs1_2,
            vs1_3,
        ) = _s3_mask_glm_next_mg2_prefetched(
            qk00,
            qk01,
            qk02,
            qk03,
            qk10,
            qk11,
            qk12,
            qk13,
            k0u0,
            k0u1,
            k0u2,
            k0u3,
            k1u0,
            k1u1,
            k1u2,
            k1u3,
            idx0,
            idx1,
            kv_fp8_b,
            warp_first_cand,
            sm_scale_log2,
            lane,
            kv_smem_stride=kv_smem_stride,
            n_hg=n_hg,
            valid_hpb=valid_hpb,
            skip_scale=skip_scale,
        )

        # --- S4: online softmax (BAR 1) ---
        _s4_store_warp_max_glm_next_mg2(
            qk00,
            qk01,
            qk02,
            qk03,
            qk10,
            qk11,
            qk12,
            qk13,
            reduce_addr,
            warp_id,
            lane,
            hpb=hpb,
            reduce_group_bytes=reduce_group_bytes,
            n_hg=n_hg,
            valid_hpb=valid_hpb,
        )
        cute.arch.barrier(**bar_kw)

        ngm00, ngm01, ngm10, ngm11, alpha00, alpha01, alpha10, alpha11 = (
            _s4_reduce_bmax_alpha_glm_next_mg2(
                gmax0_frag,
                gmax1_frag,
                gsum0_frag,
                gsum1_frag,
                reduce_addr,
                lane,
                hpb=hpb,
                reduce_group_bytes=reduce_group_bytes,
                n_hg=n_hg,
                valid_hpb=valid_hpb,
                is_first_tile=False,
            )
        )
        if cutlass.const_expr(hi0):
            if fmin_f32(alpha00, alpha01) < Float32(1.0):
                for at in cutlass.range_constexpr(n_acc_tiles):
                    acc0_frag[at * 4 + 0] = acc0_frag[at * 4 + 0] * alpha00
                    acc0_frag[at * 4 + 1] = acc0_frag[at * 4 + 1] * alpha00
                    acc0_frag[at * 4 + 2] = acc0_frag[at * 4 + 2] * alpha01
                    acc0_frag[at * 4 + 3] = acc0_frag[at * 4 + 3] * alpha01
        else:
            if alpha00 < Float32(1.0):
                for at in cutlass.range_constexpr(n_acc_tiles):
                    acc0_frag[at * 4 + 0] = acc0_frag[at * 4 + 0] * alpha00
                    acc0_frag[at * 4 + 1] = acc0_frag[at * 4 + 1] * alpha00
        if cutlass.const_expr(two):
            if fmin_f32(alpha10, alpha11) < Float32(1.0):
                for at in cutlass.range_constexpr(n_acc_tiles):
                    acc1_frag[at * 4 + 0] = acc1_frag[at * 4 + 0] * alpha10
                    acc1_frag[at * 4 + 1] = acc1_frag[at * 4 + 1] * alpha10
                    acc1_frag[at * 4 + 2] = acc1_frag[at * 4 + 2] * alpha11
                    acc1_frag[at * 4 + 3] = acc1_frag[at * 4 + 3] * alpha11

        p00 = _exp2_approx_ftz_f32(qk00 - ngm00)
        p01 = _exp2_approx_ftz_f32(qk01 - ngm00)
        gsum0_frag[0] = gsum0_frag[0] + (p00 + p01)
        if cutlass.const_expr(hi0):
            p02 = _exp2_approx_ftz_f32(qk02 - ngm01)
            p03 = _exp2_approx_ftz_f32(qk03 - ngm01)
            gsum0_frag[1] = gsum0_frag[1] + (p02 + p03)
        else:
            p02, p03 = Float32(0.0), Float32(0.0)
        if cutlass.const_expr(two):
            p10 = _exp2_approx_ftz_f32(qk10 - ngm10)
            p11 = _exp2_approx_ftz_f32(qk11 - ngm10)
            p12 = _exp2_approx_ftz_f32(qk12 - ngm11)
            p13 = _exp2_approx_ftz_f32(qk13 - ngm11)
            gsum1_frag[0] = gsum1_frag[0] + (p10 + p11)
            gsum1_frag[1] = gsum1_frag[1] + (p12 + p13)
        else:
            p10, p11, p12, p13 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )

        # --- S6a: compute pv = p * vs once and stage packed BF16x2 absmax (BAR 2) ---
        vs0_t = (vs0_0, vs0_1, vs0_2, vs0_3)
        vs1_t = (vs1_0, vs1_1, vs1_2, vs1_3)
        pv00_0, pv00_1 = [], []
        pv01_0, pv01_1 = [], []
        pv10_0, pv10_1 = [], []
        pv11_0, pv11_1 = [], []
        for vc in cutlass.range_constexpr(n_v_chunks):
            vs0 = vs0_t[vc]
            vs1 = vs1_t[vc]
            a0 = p00 * vs0
            a1 = p01 * vs1
            pv00_0.append(a0)
            pv00_1.append(a1)
            m00 = fmax_f32(fabs_f32(a0), fabs_f32(a1))
            if cutlass.const_expr(hi0):
                b0 = p02 * vs0
                b1 = p03 * vs1
                pv01_0.append(b0)
                pv01_1.append(b1)
                m01 = fmax_f32(fabs_f32(b0), fabs_f32(b1))
            else:
                pv01_0.append(Float32(0.0))
                pv01_1.append(Float32(0.0))
                m01 = Float32(0.0)
            p0_pk = _pack_f32x2_to_bf16x2(m00, m01)
            p0_pk = _max_bf16x2(p0_pk, cute.arch.shuffle_sync_bfly(p0_pk, offset=2))
            p0_pk = _max_bf16x2(p0_pk, cute.arch.shuffle_sync_bfly(p0_pk, offset=1))
            slot_off = (Int32(vc * 8) + (gid ^ Int32(vc))) * Int32(32) + warp_id * Int32(4)
            if tid4 == Int32(0):
                st_shared_u32(w_head_sc_base + slot_off, p0_pk)
            if cutlass.const_expr(two):
                c0 = p10 * vs0
                c1 = p11 * vs1
                d0 = p12 * vs0
                d1 = p13 * vs1
                pv10_0.append(c0)
                pv10_1.append(c1)
                pv11_0.append(d0)
                pv11_1.append(d1)
                m10 = fmax_f32(fabs_f32(c0), fabs_f32(c1))
                m11 = fmax_f32(fabs_f32(d0), fabs_f32(d1))
                p1_pk = _pack_f32x2_to_bf16x2(m10, m11)
                p1_pk = _max_bf16x2(p1_pk, cute.arch.shuffle_sync_bfly(p1_pk, offset=2))
                p1_pk = _max_bf16x2(p1_pk, cute.arch.shuffle_sync_bfly(p1_pk, offset=1))
                if tid4 == Int32(0):
                    st_shared_u32(w_head_sc_base + Int32(sc_g1_bytes) + slot_off, p1_pk)
            else:
                pv10_0.append(Float32(0.0))
                pv10_1.append(Float32(0.0))
                pv11_0.append(Float32(0.0))
                pv11_1.append(Float32(0.0))
        cute.arch.barrier(**bar_kw)

        # --- S6b: reduce w_head_sc, pack all 4 V-chunks (BAR 3) ---
        my_sc0_pk, my_sc1_pk, my_i00, my_i01, my_i10, my_i11 = (
            _s6b_reduce_wsc_glm_next_mg2(
                w_head_sc_base,
                gid,
                tid4,
                sc_g1_bytes=sc_g1_bytes,
                n_hg=n_hg,
                valid_hpb=valid_hpb,
            )
        )
        sc0_pk_list = []
        sc1_pk_list = []
        w16_p1 = []
        for vc in cutlass.range_constexpr(n_v_chunks):
            src_lane = quad_base + Int32(vc)
            sc0_pk = cute.arch.shuffle_sync(my_sc0_pk, src_lane)
            sc0_pk_list.append(sc0_pk)
            i00 = cute.arch.shuffle_sync(my_i00, src_lane)
            w00 = _cvt_f32x2_to_f16x2(pv00_0[vc] * i00, pv00_1[vc] * i00)
            w01 = Uint32(0)
            if cutlass.const_expr(hi0):
                i01 = cute.arch.shuffle_sync(my_i01, src_lane)
                w01 = _cvt_f32x2_to_f16x2(pv01_0[vc] * i01, pv01_1[vc] * i01)
            sc1_pk = Uint32(0)
            w10 = Uint32(0)
            w11 = Uint32(0)
            if cutlass.const_expr(two):
                sc1_pk = cute.arch.shuffle_sync(my_sc1_pk, src_lane)
                i10 = cute.arch.shuffle_sync(my_i10, src_lane)
                i11 = cute.arch.shuffle_sync(my_i11, src_lane)
                w10 = _cvt_f32x2_to_f16x2(pv10_0[vc] * i10, pv10_1[vc] * i10)
                w11 = _cvt_f32x2_to_f16x2(pv11_0[vc] * i11, pv11_1[vc] * i11)
            sc1_pk_list.append(sc1_pk)
            if cutlass.const_expr(all_4_w_slots or vc < 2):
                _store_w16_slot_glm_next_mg2(
                    w_fp8_addr,
                    row0_off,
                    row1_off,
                    w00,
                    w01,
                    w10,
                    w11,
                    slot=vc,
                    w16_group=w16_group,
                    w16_vc=w16_vc,
                    n_hg=n_hg,
                    valid_hpb=valid_hpb,
                )
            else:
                w16_p1.append((w00, w01, w10, w11))
        cute.arch.barrier(**bar_kw)

        # --- PV: all 4 V-chunks with early empty[buf] release on vc=3, k16=3 ---
        empty_mbar_ptr = mbar_base + Int32(n_buf) + buf
        r0_cur, r1_cur = ldmatrix_m16n16x1_trans_b8(v_lane_base)
        r0_cur, r1_cur = _pv_one_vc_cross_glm_next_mg2(
            acc0_frag,
            acc1_frag,
            w_fp8_addr,
            v_lane_base,
            a_row_off,
            r0_cur,
            r1_cur,
            sc0_pk_list[0],
            sc1_pk_list[0],
            empty_mbar_ptr,
            vc=0,
            slot=0,
            v_chunk=quant_tile,
            w16_group=w16_group,
            w16_vc=w16_vc,
            kv_smem_stride=kv_smem_stride,
            prefetch_next_vc=True,
            arrive_empty_on_last_k16=False,
            n_hg=n_hg,
            valid_hpb=valid_hpb,
        )
        r0_cur, r1_cur = _pv_one_vc_cross_glm_next_mg2(
            acc0_frag,
            acc1_frag,
            w_fp8_addr,
            v_lane_base,
            a_row_off,
            r0_cur,
            r1_cur,
            sc0_pk_list[1],
            sc1_pk_list[1],
            empty_mbar_ptr,
            vc=1,
            slot=1,
            v_chunk=quant_tile,
            w16_group=w16_group,
            w16_vc=w16_vc,
            kv_smem_stride=kv_smem_stride,
            prefetch_next_vc=all_4_w_slots,
            arrive_empty_on_last_k16=False,
            n_hg=n_hg,
            valid_hpb=valid_hpb,
        )

        if cutlass.const_expr(not all_4_w_slots):
            cute.arch.barrier(**bar_kw)
            for sub in cutlass.range_constexpr(2):
                w00_s, w01_s, w10_s, w11_s = w16_p1[sub]
                _store_w16_slot_glm_next_mg2(
                    w_fp8_addr,
                    row0_off,
                    row1_off,
                    w00_s,
                    w01_s,
                    w10_s,
                    w11_s,
                    slot=sub,
                    w16_group=w16_group,
                    w16_vc=w16_vc,
                    n_hg=n_hg,
                    valid_hpb=valid_hpb,
                )
            cute.arch.barrier(**bar_kw)
            r0_cur, r1_cur = ldmatrix_m16n16x1_trans_b8(
                v_lane_base + Int32(2 * quant_tile)
            )

        slot_vc2 = cutlass.const_expr(2 if all_4_w_slots else 0)
        slot_vc3 = cutlass.const_expr(3 if all_4_w_slots else 1)
        r0_cur, r1_cur = _pv_one_vc_cross_glm_next_mg2(
            acc0_frag,
            acc1_frag,
            w_fp8_addr,
            v_lane_base,
            a_row_off,
            r0_cur,
            r1_cur,
            sc0_pk_list[2],
            sc1_pk_list[2],
            empty_mbar_ptr,
            vc=2,
            slot=slot_vc2,
            v_chunk=quant_tile,
            w16_group=w16_group,
            w16_vc=w16_vc,
            kv_smem_stride=kv_smem_stride,
            prefetch_next_vc=True,
            arrive_empty_on_last_k16=False,
            n_hg=n_hg,
            valid_hpb=valid_hpb,
        )
        _pv_one_vc_cross_glm_next_mg2(
            acc0_frag,
            acc1_frag,
            w_fp8_addr,
            v_lane_base,
            a_row_off,
            r0_cur,
            r1_cur,
            sc0_pk_list[3],
            sc1_pk_list[3],
            empty_mbar_ptr,
            vc=3,
            slot=slot_vc3,
            v_chunk=quant_tile,
            w16_group=w16_group,
            w16_vc=w16_vc,
            kv_smem_stride=kv_smem_stride,
            prefetch_next_vc=False,
            arrive_empty_on_last_k16=True,
            n_hg=n_hg,
            valid_hpb=valid_hpb,
        )

        next_lc = ci + Int32(1)
        if next_lc < loop_tiles:
            next_phase = (next_lc >> Int32(1)) & Int32(1)
            cute.arch.mbarrier_wait(
                mbar_base + (next_lc & Int32(1)), phase=next_phase
            )




@cute.jit
def s1_qk_nope_glm_mg2(
    qk0,
    qk1,
    q_fp8_g0: Int32,
    q_fp8_g1: Int32,
    kv_fp8_base_addr: Int32,
    q_sc_g0: cute.Tensor,
    q_sc_g1: cute.Tensor,
    warp_first_cand: Int32,
    lane: Int32,
    *,
    num_scales: cutlass.Constexpr,
    quant_tile: cutlass.Constexpr,
    q_nope_stride: cutlass.Constexpr,
    kv_smem_stride: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
    valid_hpb: cutlass.Constexpr = 16,
):
    """Fused GLM (ARBITRARY_FP32) MG QK-NoPE for 1 or 2 HPB head groups.

    Loads the 4 inline FP32 K-group scales once per candidate via ld.shared.v4
    (returned so s6_xv_nope_mg_glm reuses them without reloading from smem) and
    shares each ldmatrix.x2 K operand across both head groups.
    """
    two = cutlass.const_expr(n_hg == 2)
    hi0 = cutlass.const_expr(valid_hpb > 8)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    glm_c0 = warp_first_cand + tid * Int32(2)
    glm_c1 = glm_c0 + Int32(1)
    glm_scale_base = Int32(num_scales * quant_tile)

    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(16)
    b_row = lane & Int32(7)
    b_col = ((lane >> Int32(3)) & Int32(1)) * Int32(16)
    sfa_head = gid + (lane & Int32(1)) * Int32(8)

    # Hoist all 4 inline FP32 scales per candidate in two 16B vectorized loads.
    k0_u0, k0_u1, k0_u2, k0_u3 = ld_shared_v4_u32(
        kv_fp8_base_addr + glm_c0 * Int32(kv_smem_stride) + glm_scale_base
    )
    k1_u0, k1_u1, k1_u2, k1_u3 = ld_shared_v4_u32(
        kv_fp8_base_addr + glm_c1 * Int32(kv_smem_stride) + glm_scale_base
    )
    ks0 = [
        _u32_to_f32(k0_u0),
        _u32_to_f32(k0_u1),
        _u32_to_f32(k0_u2),
        _u32_to_f32(k0_u3),
    ]
    ks1 = [
        _u32_to_f32(k1_u0),
        _u32_to_f32(k1_u1),
        _u32_to_f32(k1_u2),
        _u32_to_f32(k1_u3),
    ]

    sfb = Uint32(0x7F)
    k_base = (
        kv_fp8_base_addr
        + (warp_first_cand + b_row) * Int32(kv_smem_stride)
        + b_col
    )
    q0_base = q_fp8_g0 + a_row * Int32(q_nope_stride) + a_col
    q1_base = q_fp8_g1 + a_row * Int32(q_nope_stride) + a_col

    for blk in cutlass.range_constexpr(num_scales):
        sfa0 = _fp32_to_ue8m0_byte(q_sc_g0[sfa_head * Int32(num_scales) + Int32(blk)])
        if cutlass.const_expr(two):
            sfa1 = _fp32_to_ue8m0_byte(
                q_sc_g1[sfa_head * Int32(num_scales) + Int32(blk)]
            )
        acc00 = Float32(0.0)
        acc01 = Float32(0.0)
        acc02 = Float32(0.0)
        acc03 = Float32(0.0)
        if cutlass.const_expr(two):
            acc10 = Float32(0.0)
            acc11 = Float32(0.0)
            acc12 = Float32(0.0)
            acc13 = Float32(0.0)
        for ks in cutlass.range_constexpr(quant_tile // 32):
            ko = Int32(blk * quant_tile + ks * 32)
            b0, b1 = ldmatrix_m8n8x2_b16(k_base + ko)
            a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(q0_base + ko)
            acc00, acc01, acc02, acc03 = mxfp8_mma_m16n8k32_f32_e4m3(
                acc00, acc01, acc02, acc03, a00, a01, a02, a03, b0, b1, sfa0, sfb
            )
            if cutlass.const_expr(two):
                a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(q1_base + ko)
                acc10, acc11, acc12, acc13 = mxfp8_mma_m16n8k32_f32_e4m3(
                    acc10, acc11, acc12, acc13, a10, a11, a12, a13, b0, b1, sfa1, sfb
                )
        s0 = ks0[blk]
        s1 = ks1[blk]
        qk0[0] = qk0[0] + acc00 * s0
        qk0[1] = qk0[1] + acc01 * s1
        if cutlass.const_expr(hi0):
            qk0[2] = qk0[2] + acc02 * s0
            qk0[3] = qk0[3] + acc03 * s1
        if cutlass.const_expr(two):
            qk1[0] = qk1[0] + acc10 * s0
            qk1[1] = qk1[1] + acc11 * s1
            qk1[2] = qk1[2] + acc12 * s0
            qk1[3] = qk1[3] + acc13 * s1
    return qk0, qk1, [k0_u0, k0_u1, k0_u2, k0_u3], [k1_u0, k1_u1, k1_u2, k1_u3]


@cute.jit
def s3_mask_and_scale_global_glm_mg2(
    qk0,
    qk1,
    ks0,
    ks1,
    index_base_ptr: Int64,
    warp_first_cand: Int32,
    split_cand_start: Int32,
    split_cand_end: Int32,
    section_len: Int32,
    sm_scale_log2: Float32,
    lane: Int32,
    *,
    n_hg: cutlass.Constexpr = 2,
    coherent_loads: cutlass.Constexpr = False,
):
    """Fused S3 mask/scale for 1 or 2 head groups; loads idx0/idx1 once and zeros
    hoisted ks0/ks1 scales for masked candidates so invalid rows never inject NaN.
    """
    two = cutlass.const_expr(n_hg == 2)
    tid = lane & Int32(3)
    c0 = warp_first_cand + tid * Int32(2)
    c1 = c0 + Int32(1)
    abs_c0 = c0 + split_cand_start
    abs_c1 = c1 + split_cand_start

    idx0 = Int32(-1)
    if abs_c0 < section_len:
        idx0 = _ld_global_index_i32(index_base_ptr, c0, coherent_loads=coherent_loads)
    idx1 = Int32(-1)
    if abs_c1 < section_len:
        idx1 = _ld_global_index_i32(index_base_ptr, c1, coherent_loads=coherent_loads)

    m0 = Uint32(0xFFFFFFFF)
    if abs_c0 >= split_cand_end or idx0 < Int32(0):
        qk0[0] = Float32(-1.0e30)
        qk0[2] = Float32(-1.0e30)
        if cutlass.const_expr(two):
            qk1[0] = Float32(-1.0e30)
            qk1[2] = Float32(-1.0e30)
        m0 = Uint32(0)
    m1 = Uint32(0xFFFFFFFF)
    if abs_c1 >= split_cand_end or idx1 < Int32(0):
        qk0[1] = Float32(-1.0e30)
        qk0[3] = Float32(-1.0e30)
        if cutlass.const_expr(two):
            qk1[1] = Float32(-1.0e30)
            qk1[3] = Float32(-1.0e30)
        m1 = Uint32(0)
    ks0 = [
        _u32_to_f32(ks0[0] & m0),
        _u32_to_f32(ks0[1] & m0),
        _u32_to_f32(ks0[2] & m0),
        _u32_to_f32(ks0[3] & m0),
    ]
    ks1 = [
        _u32_to_f32(ks1[0] & m1),
        _u32_to_f32(ks1[1] & m1),
        _u32_to_f32(ks1[2] & m1),
        _u32_to_f32(ks1[3] & m1),
    ]

    qk0[0] = qk0[0] * sm_scale_log2
    qk0[1] = qk0[1] * sm_scale_log2
    qk0[2] = qk0[2] * sm_scale_log2
    qk0[3] = qk0[3] * sm_scale_log2
    if cutlass.const_expr(two):
        qk1[0] = qk1[0] * sm_scale_log2
        qk1[1] = qk1[1] * sm_scale_log2
        qk1[2] = qk1[2] * sm_scale_log2
        qk1[3] = qk1[3] * sm_scale_log2
    return qk0, qk1, ks0, ks1


@cute.jit
def s6_xv_nope_mg_glm(
    w_pre0,
    w_pre1,
    acc0,
    acc1,
    ks0,
    ks1,
    kv_fp8_base_addr: Int32,
    w_head_sc_view: cute.Tensor,
    w_fp8_base_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    n_v_chunks: cutlass.Constexpr,
    v_chunk: cutlass.Constexpr,
    hpb: cutlass.Constexpr,
    bi: cutlass.Constexpr,
    kv_smem_stride: cutlass.Constexpr,
    w_fp8_stride: cutlass.Constexpr,
    n_warps: cutlass.Constexpr,
    nt_per_warp_xv: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    n_hg: cutlass.Constexpr = 2,
):
    """Fused GLM (ARBITRARY_FP32) two-pass W XV-NoPE for 1 or 2 HPB head groups.

    Assumes ``w_head_sc_view`` and negative-index ``kv_fp8`` rows were already
    zeroed before ``s4_online_softmax_mg2`` (riding on s4 CTA barriers),
    reuses hoisted ``ks0/ks1`` V-scales (zero smem loads), warp-reduces absmax
    before atomic_max (4x fewer smem atomics), skips the separate smem
    normalization pass/barrier, batches 2 V-chunks per barrier across 4 W
    staging slots, and shares each ``_d2_load_b_fp8_perm`` V fragment across
    both head groups and both HI/LO passes (4 barriers/tile vs 19).
    """
    two = cutlass.const_expr(n_hg == 2)
    bar_kw = dict(barrier_id=barrier_id, number_of_threads=num_threads)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    warp_first_cand = warp_id * Int32(8)
    cand_e0 = warp_first_cand + tid * Int32(2)
    cand_e1 = cand_e0 + Int32(1)
    wcol_e0 = _w_perm_col(cand_e0)
    wcol_e1 = _w_perm_col(cand_e1)

    # --- (1) Warp-reduced absmax of |w_pre * vsc| -> w_head_sc (1 barrier). ---
    w_head_sc_base = shared_ptr_to_u32(w_head_sc_view.iterator)
    w_head_sc_lane_base = w_head_sc_base + gid * Int32(4)
    g1_sc_bytes = n_v_chunks * hpb * 4

    for vc in cutlass.range_constexpr(n_v_chunks):
        vsc0 = ks0[vc]
        vsc1 = ks1[vc]
        m00 = fmax_f32(fabs_f32(w_pre0[0] * vsc0), fabs_f32(w_pre0[1] * vsc1))
        m01 = fmax_f32(fabs_f32(w_pre0[2] * vsc0), fabs_f32(w_pre0[3] * vsc1))
        m00 = fmax_f32(m00, cute.arch.shuffle_sync_bfly(m00, offset=2))
        m01 = fmax_f32(m01, cute.arch.shuffle_sync_bfly(m01, offset=2))
        m00 = fmax_f32(m00, cute.arch.shuffle_sync_bfly(m00, offset=1))
        m01 = fmax_f32(m01, cute.arch.shuffle_sync_bfly(m01, offset=1))
        if cutlass.const_expr(two):
            m10 = fmax_f32(fabs_f32(w_pre1[0] * vsc0), fabs_f32(w_pre1[1] * vsc1))
            m11 = fmax_f32(fabs_f32(w_pre1[2] * vsc0), fabs_f32(w_pre1[3] * vsc1))
            m10 = fmax_f32(m10, cute.arch.shuffle_sync_bfly(m10, offset=2))
            m11 = fmax_f32(m11, cute.arch.shuffle_sync_bfly(m11, offset=2))
            m10 = fmax_f32(m10, cute.arch.shuffle_sync_bfly(m10, offset=1))
            m11 = fmax_f32(m11, cute.arch.shuffle_sync_bfly(m11, offset=1))
        if tid == Int32(0):
            atomic_max_shared_f32_offset(w_head_sc_lane_base, vc * hpb * 4, m00)
            atomic_max_shared_f32_offset(w_head_sc_lane_base, (vc * hpb + 8) * 4, m01)
            if cutlass.const_expr(two):
                atomic_max_shared_f32_offset(
                    w_head_sc_lane_base, g1_sc_bytes + vc * hpb * 4, m10
                )
                atomic_max_shared_f32_offset(
                    w_head_sc_lane_base, g1_sc_bytes + (vc * hpb + 8) * 4, m11
                )
    cute.arch.barrier(**bar_kw)

    # --- (2) Batched 2-vc HI/LO W quantization + fused g0/g1 XV MMAs. ---
    w_group_bytes = Int32(hpb * w_fp8_stride)
    w_parity_bytes = Int32(n_hg * hpb * w_fp8_stride)
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(16)
    inv_fp8_max = Float32(1.0 / 448.0)
    fp8_min = Float32(-448.0)
    fp8_max = Float32(448.0)

    for pair in cutlass.range_constexpr(n_v_chunks // 2):
        if cutlass.const_expr(pair > 0):
            cute.arch.barrier(**bar_kw)
        sc00_p = []
        sc01_p = []
        sc10_p = []
        sc11_p = []
        for vc_off in cutlass.range_constexpr(2):
            vc = pair * 2 + vc_off
            hi_g0 = w_fp8_base_addr + Int32(vc_off * 2) * w_parity_bytes
            lo_g0 = hi_g0 + w_parity_bytes
            vsc0 = ks0[vc]
            vsc1 = ks1[vc]

            raw00 = ld_shared_f32_offset(w_head_sc_lane_base, vc * hpb * 4)
            raw01 = ld_shared_f32_offset(w_head_sc_lane_base, (vc * hpb + 8) * 4)
            sc00 = fmax_f32(raw00, Float32(1e-10)) * inv_fp8_max
            sc01 = fmax_f32(raw01, Float32(1e-10)) * inv_fp8_max
            si00 = rcp_approx_ftz(sc00)
            si01 = rcp_approx_ftz(sc01)
            sc00_p.append(sc00)
            sc01_p.append(sc01)

            c00 = w_pre0[0] * vsc0 * si00
            c01 = w_pre0[1] * vsc1 * si00
            fhi = _cvt_f32x2_to_e4m3x2(c00, c01)
            h00, h01 = f16x2_to_f32x2(_cvt_e4m3x2_to_f16x2(fhi))
            flo = _cvt_f32x2_to_e4m3x2(c00 - h00, c01 - h01)
            row0_off = gid * Int32(w_fp8_stride)
            st_shared_u8(hi_g0 + row0_off + wcol_e0, (fhi & Uint32(0xFF)).to(cutlass.Uint8))
            st_shared_u8(hi_g0 + row0_off + wcol_e1, ((fhi >> Uint32(8)) & Uint32(0xFF)).to(cutlass.Uint8))
            st_shared_u8(lo_g0 + row0_off + wcol_e0, (flo & Uint32(0xFF)).to(cutlass.Uint8))
            st_shared_u8(lo_g0 + row0_off + wcol_e1, ((flo >> Uint32(8)) & Uint32(0xFF)).to(cutlass.Uint8))

            c02 = w_pre0[2] * vsc0 * si01
            c03 = w_pre0[3] * vsc1 * si01
            fhi = _cvt_f32x2_to_e4m3x2(c02, c03)
            h02, h03 = f16x2_to_f32x2(_cvt_e4m3x2_to_f16x2(fhi))
            flo = _cvt_f32x2_to_e4m3x2(c02 - h02, c03 - h03)
            row1_off = (gid + Int32(8)) * Int32(w_fp8_stride)
            st_shared_u8(hi_g0 + row1_off + wcol_e0, (fhi & Uint32(0xFF)).to(cutlass.Uint8))
            st_shared_u8(hi_g0 + row1_off + wcol_e1, ((fhi >> Uint32(8)) & Uint32(0xFF)).to(cutlass.Uint8))
            st_shared_u8(lo_g0 + row1_off + wcol_e0, (flo & Uint32(0xFF)).to(cutlass.Uint8))
            st_shared_u8(lo_g0 + row1_off + wcol_e1, ((flo >> Uint32(8)) & Uint32(0xFF)).to(cutlass.Uint8))

            if cutlass.const_expr(two):
                hi_g1 = hi_g0 + w_group_bytes
                lo_g1 = lo_g0 + w_group_bytes
                raw10 = ld_shared_f32_offset(w_head_sc_lane_base, g1_sc_bytes + vc * hpb * 4)
                raw11 = ld_shared_f32_offset(w_head_sc_lane_base, g1_sc_bytes + (vc * hpb + 8) * 4)
                sc10 = fmax_f32(raw10, Float32(1e-10)) * inv_fp8_max
                sc11 = fmax_f32(raw11, Float32(1e-10)) * inv_fp8_max
                si10 = rcp_approx_ftz(sc10)
                si11 = rcp_approx_ftz(sc11)
                sc10_p.append(sc10)
                sc11_p.append(sc11)

                c10 = w_pre1[0] * vsc0 * si10
                c11 = w_pre1[1] * vsc1 * si10
                fhi = _cvt_f32x2_to_e4m3x2(c10, c11)
                h10, h11 = f16x2_to_f32x2(_cvt_e4m3x2_to_f16x2(fhi))
                flo = _cvt_f32x2_to_e4m3x2(c10 - h10, c11 - h11)
                st_shared_u8(hi_g1 + row0_off + wcol_e0, (fhi & Uint32(0xFF)).to(cutlass.Uint8))
                st_shared_u8(hi_g1 + row0_off + wcol_e1, ((fhi >> Uint32(8)) & Uint32(0xFF)).to(cutlass.Uint8))
                st_shared_u8(lo_g1 + row0_off + wcol_e0, (flo & Uint32(0xFF)).to(cutlass.Uint8))
                st_shared_u8(lo_g1 + row0_off + wcol_e1, ((flo >> Uint32(8)) & Uint32(0xFF)).to(cutlass.Uint8))

                c12 = w_pre1[2] * vsc0 * si11
                c13 = w_pre1[3] * vsc1 * si11
                fhi = _cvt_f32x2_to_e4m3x2(c12, c13)
                h12, h13 = f16x2_to_f32x2(_cvt_e4m3x2_to_f16x2(fhi))
                flo = _cvt_f32x2_to_e4m3x2(c12 - h12, c13 - h13)
                st_shared_u8(hi_g1 + row1_off + wcol_e0, (fhi & Uint32(0xFF)).to(cutlass.Uint8))
                st_shared_u8(hi_g1 + row1_off + wcol_e1, ((fhi >> Uint32(8)) & Uint32(0xFF)).to(cutlass.Uint8))
                st_shared_u8(lo_g1 + row1_off + wcol_e0, (flo & Uint32(0xFF)).to(cutlass.Uint8))
                st_shared_u8(lo_g1 + row1_off + wcol_e1, ((flo >> Uint32(8)) & Uint32(0xFF)).to(cutlass.Uint8))

        cute.arch.barrier(**bar_kw)

        for vc_off in cutlass.range_constexpr(2):
            vc = pair * 2 + vc_off
            hi_g0 = w_fp8_base_addr + Int32(vc_off * 2) * w_parity_bytes + a_row * Int32(w_fp8_stride) + a_col
            lo_g0 = hi_g0 + w_parity_bytes
            sc00 = sc00_p[vc_off]
            sc01 = sc01_p[vc_off]
            if cutlass.const_expr(two):
                hi_g1 = hi_g0 + w_group_bytes
                lo_g1 = lo_g0 + w_group_bytes
                sc10 = sc10_p[vc_off]
                sc11 = sc11_p[vc_off]
            for nt in cutlass.range_constexpr(nt_per_warp_xv):
                at = vc * nt_per_warp_xv + nt
                dim = Int32(vc * v_chunk) + (Int32(nt * n_warps) + warp_id) * Int32(8)
                xv00 = Float32(0.0)
                xv01 = Float32(0.0)
                xv02 = Float32(0.0)
                xv03 = Float32(0.0)
                if cutlass.const_expr(two):
                    xv10 = Float32(0.0)
                    xv11 = Float32(0.0)
                    xv12 = Float32(0.0)
                    xv13 = Float32(0.0)
                for kstep in cutlass.range_constexpr(bi // 32):
                    ko = Int32(kstep * 32)
                    b0, b1 = _d2_load_b_fp8_perm(
                        kv_fp8_base_addr, ko, dim, lane, kv_smem_stride=kv_smem_stride
                    )
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(hi_g0 + ko)
                    xv00, xv01, xv02, xv03 = mma_m16n8k32_f32_e4m3(
                        xv00, xv01, xv02, xv03, a0, a1, a2, a3, b0, b1
                    )
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(lo_g0 + ko)
                    xv00, xv01, xv02, xv03 = mma_m16n8k32_f32_e4m3(
                        xv00, xv01, xv02, xv03, a0, a1, a2, a3, b0, b1
                    )
                    if cutlass.const_expr(two):
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(hi_g1 + ko)
                        xv10, xv11, xv12, xv13 = mma_m16n8k32_f32_e4m3(
                            xv10, xv11, xv12, xv13, a0, a1, a2, a3, b0, b1
                        )
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(lo_g1 + ko)
                        xv10, xv11, xv12, xv13 = mma_m16n8k32_f32_e4m3(
                            xv10, xv11, xv12, xv13, a0, a1, a2, a3, b0, b1
                        )
                acc0[at][0] = acc0[at][0] + xv00 * sc00
                acc0[at][1] = acc0[at][1] + xv01 * sc00
                acc0[at][2] = acc0[at][2] + xv02 * sc01
                acc0[at][3] = acc0[at][3] + xv03 * sc01
                if cutlass.const_expr(two):
                    acc1[at][0] = acc1[at][0] + xv10 * sc10
                    acc1[at][1] = acc1[at][1] + xv11 * sc10
                    acc1[at][2] = acc1[at][2] + xv12 * sc11
                    acc1[at][3] = acc1[at][3] + xv13 * sc11
    return acc0, acc1

@cute.jit
def _apply_inplace_q_rope_dsv41_mg2(
    q_nope_bf16_g0_addr: Int32,
    q_nope_bf16_g1_addr: Int32,
    q_angles_row: cute.Tensor,
    tid: Int32,
    *,
    q_nope_bf16_stride: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    coherent_angles: cutlass.Constexpr = False,
):
    """Apply in-place BF16 RoPE to dims [448..512) of TMA-staged q_nope_bf16 (mg2).

    Exact 1-to-1 thread mapping: 256 math threads = 32 heads x 8 vectors (8 BF16
    per vector = 64 dims), executing 1 LDS.128 + 4 _rotate_bf16x2 + 1 STS.128.
    Bit-identical to ``s0_load_q_bf16_to_smem_mg`` RoPE rotation.
    """
    head_idx = tid >> Int32(3)
    g = head_idx >> Int32(4)
    h = head_idx & Int32(15)
    vec_in_rope = tid & Int32(7)
    d = Int32(448) + vec_in_rope * Int32(8)
    pair0 = vec_in_rope * Int32(4)

    c_ptr = get_ptr_as_int64(q_angles_row, pair0)
    s_ptr = get_ptr_as_int64(q_angles_row, pair0 + Int32(32))
    if cutlass.const_expr(coherent_angles):
        cu0, cu1, cu2, cu3 = ld_global_v4_u32(c_ptr)
        su0, su1, su2, su3 = ld_global_v4_u32(s_ptr)
    else:
        cu0, cu1, cu2, cu3 = ld_global_nc_v4_u32(c_ptr)
        su0, su1, su2, su3 = ld_global_nc_v4_u32(s_ptr)
    c0, c1, c2, c3 = (
        u32_as_f32(cu0),
        u32_as_f32(cu1),
        u32_as_f32(cu2),
        u32_as_f32(cu3),
    )
    s0, s1, s2, s3 = (
        u32_as_f32(su0),
        u32_as_f32(su1),
        u32_as_f32(su2),
        u32_as_f32(su3),
    )
    dst = q_nope_bf16_g0_addr
    if g != Int32(0):
        dst = q_nope_bf16_g1_addr
    smem_addr = dst + (h * Int32(q_nope_bf16_stride) + d) * Int32(2)
    v0, v1, v2, v3 = ld_shared_v4_u32(smem_addr)
    v0 = _rotate_bf16x2(v0, c0, s0)
    v1 = _rotate_bf16x2(v1, c1, s1)
    v2 = _rotate_bf16x2(v2, c2, s2)
    v3 = _rotate_bf16x2(v3, c3, s3)
    st_shared_v4_u32(smem_addr, v0, v1, v2, v3)
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=num_threads)


# ---------------------------------------------------------------------------
# Wave 32.2 Track 4A: DSV4.1 BF16 64-Head CTA (mg_n_hg == 4, grid == M)
# ---------------------------------------------------------------------------


@cute.jit
def _s0_load_q_bf16_to_smem_mg4(
    q_token: cute.Tensor,
    q_nope_bf16_addr: Int32,
    head_base: Int32,
    tid: Int32,
    q_angles_row,
    *,
    q_stride_head: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    vec_q: cutlass.Constexpr,
    fuse_rope: cutlass.Constexpr,
    coherent_angles: cutlass.Constexpr,
):
    """S0 (MG4): cooperative load of 64 x 512 BF16 Q into 65,536B SMEM with
    K_SW128 XOR swizzle (0 padding, 0 bank conflicts) and load-balanced
    split-half Q-RoPE across all 256 math threads."""
    bar_kw = dict(barrier_id=barrier_id, number_of_threads=num_threads)
    if cutlass.const_expr(vec_q):
        q_base_ptr = get_ptr_as_int64(q_token, Int64(0))
        if (q_base_ptr.to(Int32) & Int32(15)) == Int32(0):
            c0 = Float32(0.0)
            c1 = Float32(0.0)
            c2 = Float32(0.0)
            c3 = Float32(0.0)
            s0 = Float32(0.0)
            s1 = Float32(0.0)
            s2 = Float32(0.0)
            s3 = Float32(0.0)
            my_rope_step0 = Int32(7) - ((tid & Int32(63)) >> Int32(3))
            my_rope_step1 = my_rope_step0 + Int32(8)
            if cutlass.const_expr(fuse_rope):
                pair0 = (tid & Int32(7)) * Int32(4)
                c_ptr = get_ptr_as_int64(q_angles_row, pair0)
                s_ptr = get_ptr_as_int64(q_angles_row, pair0 + Int32(32))
                if cutlass.const_expr(coherent_angles):
                    cu0, cu1, cu2, cu3 = ld_global_v4_u32(c_ptr)
                    su0, su1, su2, su3 = ld_global_v4_u32(s_ptr)
                else:
                    cu0, cu1, cu2, cu3 = ld_global_nc_v4_u32(c_ptr)
                    su0, su1, su2, su3 = ld_global_nc_v4_u32(s_ptr)
                c0, c1, c2, c3 = (
                    u32_as_f32(cu0),
                    u32_as_f32(cu1),
                    u32_as_f32(cu2),
                    u32_as_f32(cu3),
                )
                s0, s1, s2, s3 = (
                    u32_as_f32(su0),
                    u32_as_f32(su1),
                    u32_as_f32(su2),
                    u32_as_f32(su3),
                )
            for step in cutlass.range_constexpr(16):
                head_idx = Int32(step * 4) + (tid >> Int32(6))
                g = head_idx >> Int32(4)
                h = head_idx & Int32(15)
                pack = (tid + Int32(step * 8)) & Int32(63)
                d = pack * Int32(8)
                v0, v1, v2, v3 = ld_global_cs_v4_u32(
                    q_base_ptr
                    + (
                        (head_base + head_idx).to(Int64) * Int64(q_stride_head)
                        + d.to(Int64)
                    )
                    * Int64(2)
                )
                if cutlass.const_expr(fuse_rope):
                    if Int32(step) == my_rope_step0 or Int32(step) == my_rope_step1:
                        v0 = _rotate_bf16x2(v0, c0, s0)
                        v1 = _rotate_bf16x2(v1, c1, s1)
                        v2 = _rotate_bf16x2(v2, c2, s2)
                        v3 = _rotate_bf16x2(v3, c3, s3)
                col_byte = pack * Int32(16)
                swiz_col = col_byte ^ ((h & Int32(7)) << Int32(4))
                dst = (
                    q_nope_bf16_addr
                    + g * Int32(16384)
                    + h * Int32(1024)
                    + swiz_col
                )
                st_shared_v4_u32(dst, v0, v1, v2, v3)
        else:
            for step in cutlass.range_constexpr(64):
                idx = Int32(step * num_threads) + tid
                head_idx = idx >> Int32(8)
                pair_d = idx & Int32(255)
                d0 = pair_d * Int32(2)
                g = head_idx >> Int32(4)
                h = head_idx & Int32(15)
                e = Float32(q_token[head_base + head_idx, d0])
                o = Float32(q_token[head_base + head_idx, d0 + Int32(1)])
                if cutlass.const_expr(fuse_rope):
                    if d0 >= Int32(448):
                        rk = (d0 - Int32(448)) >> Int32(1)
                        ck = Float32(q_angles_row[rk])
                        sk = Float32(q_angles_row[rk + Int32(32)])
                        re = e * ck - o * sk
                        ro = o * ck + e * sk
                        e, o = re, ro
                col_byte = d0 * Int32(2)
                swiz_col = col_byte ^ ((h & Int32(7)) << Int32(4))
                dst = q_nope_bf16_addr + g * Int32(16384) + h * Int32(1024) + swiz_col
                st_shared_bf16x2_from_f32(dst, e, o)
    else:
        for step in cutlass.range_constexpr(64):
            idx = Int32(step * num_threads) + tid
            head_idx = idx >> Int32(8)
            pair_d = idx & Int32(255)
            d0 = pair_d * Int32(2)
            g = head_idx >> Int32(4)
            h = head_idx & Int32(15)
            e = Float32(q_token[head_base + head_idx, d0])
            o = Float32(q_token[head_base + head_idx, d0 + Int32(1)])
            if cutlass.const_expr(fuse_rope):
                if d0 >= Int32(448):
                    rk = (d0 - Int32(448)) >> Int32(1)
                    ck = Float32(q_angles_row[rk])
                    sk = Float32(q_angles_row[rk + Int32(32)])
                    re = e * ck - o * sk
                    ro = o * ck + e * sk
                    e, o = re, ro
            col_byte = d0 * Int32(2)
            swiz_col = col_byte ^ ((h & Int32(7)) << Int32(4))
            dst = q_nope_bf16_addr + g * Int32(16384) + h * Int32(1024) + swiz_col
            st_shared_bf16x2_from_f32(dst, e, o)
    cute.arch.barrier(**bar_kw)


@cute.jit
def _s1_qk_dsv41_idx32_mg4(
    qk_a,
    qk_b,
    q_nope_bf16_addr: Int32,
    kv_base_addr: Int32,
    valid_mask_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    qk_prmt: cutlass.Constexpr = True,
):
    """S1 QK (MG4, Indexed NVFP4 bi=32): warps 0..3 score (G0, G1) on cands
    0..31; warps 4..7 score (G2, G3) on cands 0..31. Reads K_SW128 Q."""
    w_hi = warp_id >> Int32(2)
    w_c = warp_id & Int32(3)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)
    a_row_xor = (a_row & Int32(7)) << Int32(4)
    q_a_row_base = (
        q_nope_bf16_addr + (w_hi * Int32(2)) * Int32(16384) + a_row * Int32(1024)
    )
    q_b_row_base = q_a_row_base + Int32(16384)

    warp_first_cand = w_c * Int32(8)
    row_addr = kv_base_addr + (warp_first_cand + gid) * Int32(304)

    mask_word = ld_shared_u32(valid_mask_addr)
    warp_mask8 = (mask_word >> warp_first_cand.to(Uint32)) & Uint32(0xFF)
    all_valid = warp_mask8 == Uint32(0xFF)
    none_valid = warp_mask8 == Uint32(0)
    valid = ((warp_mask8 >> gid.to(Uint32)) & Uint32(1)) != Uint32(0)

    qa0, qa1, qa2, qa3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    qb0, qb1, qb2, qb3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

    if all_valid:
        sw0, sw1, sw2, sw3 = ld_shared_v4_u32(row_addr + Int32(256))
        sw4, sw5, sw6, sw7 = ld_shared_v4_u32(row_addr + Int32(272))
        sc_words = (sw0, sw1, sw2, sw3, sw4, sw5, sw6, sw7)
        tid_shift = (tid * Int32(8)).to(Uint32)
        nv_qk_sel = tid | ((tid + Int32(4)) << Int32(8))
        w0, w1, w2, w3 = ld_shared_v4_u32(row_addr)
        for blk in cutlass.range_constexpr(8):
            f0, f1, f2, f3 = _unpack_dsv41_scales_4x_sm120(sc_words[blk], swa=False)
            factors_pair = ((f0, f1), (f2, f3))
            for half in cutlass.range_constexpr(2):
                h_idx = blk * 2 + half
                if cutlass.const_expr(h_idx + 1 < 16):
                    w0_n, w1_n, w2_n, w3_n = ld_shared_v4_u32(
                        row_addr + Int32((h_idx + 1) * 16)
                    )
                fe, fo = factors_pair[half]
                ko0 = h_idx * 32
                if cutlass.const_expr(qk_prmt):
                    b0, b1 = _qk_nvfp4_prmt_prescaled_sm120(w0, w1, nv_qk_sel, fe)
                else:
                    b0, b1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                        w0 >> tid_shift, w1 >> tid_shift, fe, swa=False
                    )
                col_byte0 = (Int32(ko0) + a_col) * Int32(2)
                swiz0 = col_byte0 ^ a_row_xor
                a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(q_a_row_base + swiz0)
                qa0, qa1, qa2, qa3 = mma_m16n8k16_f32_bf16(
                    qa0, qa1, qa2, qa3, a00, a01, a02, a03, b0, b1
                )
                a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(q_b_row_base + swiz0)
                qb0, qb1, qb2, qb3 = mma_m16n8k16_f32_bf16(
                    qb0, qb1, qb2, qb3, a10, a11, a12, a13, b0, b1
                )

                ko1 = ko0 + 16
                if cutlass.const_expr(qk_prmt):
                    b0, b1 = _qk_nvfp4_prmt_prescaled_sm120(w2, w3, nv_qk_sel, fo)
                else:
                    b0, b1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                        w2 >> tid_shift, w3 >> tid_shift, fo, swa=False
                    )
                col_byte1 = (Int32(ko1) + a_col) * Int32(2)
                swiz1 = col_byte1 ^ a_row_xor
                a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(q_a_row_base + swiz1)
                qa0, qa1, qa2, qa3 = mma_m16n8k16_f32_bf16(
                    qa0, qa1, qa2, qa3, a00, a01, a02, a03, b0, b1
                )
                a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(q_b_row_base + swiz1)
                qb0, qb1, qb2, qb3 = mma_m16n8k16_f32_bf16(
                    qb0, qb1, qb2, qb3, a10, a11, a12, a13, b0, b1
                )

                if cutlass.const_expr(h_idx + 1 < 16):
                    w0, w1, w2, w3 = w0_n, w1_n, w2_n, w3_n
    elif not none_valid:
        sw0, sw1, sw2, sw3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
        sw4, sw5, sw6, sw7 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
        if valid:
            sw0, sw1, sw2, sw3 = ld_shared_v4_u32(row_addr + Int32(256))
            sw4, sw5, sw6, sw7 = ld_shared_v4_u32(row_addr + Int32(272))
        sc_words = (sw0, sw1, sw2, sw3, sw4, sw5, sw6, sw7)
        lane_data_base = row_addr + tid
        for blk in cutlass.range_constexpr(8):
            f0, f1, f2, f3 = _unpack_dsv41_scales_4x_sm120(sc_words[blk], swa=False)
            factors_list = (f0, f1, f2, f3)
            for ks in cutlass.range_constexpr(4):
                ko_imm = blk * 64 + ks * 16
                byte_imm = blk * 32 + ks * 8
                b0, b1 = Uint32(0), Uint32(0)
                if valid:
                    p0 = ld_shared_u8_offset(lane_data_base, byte_imm)
                    p1 = ld_shared_u8_offset(lane_data_base, byte_imm + 4)
                    b0, b1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                        p0, p1, factors_list[ks], swa=False
                    )
                swiz = ((Int32(ko_imm) + a_col) * Int32(2)) ^ a_row_xor
                a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(q_a_row_base + swiz)
                qa0, qa1, qa2, qa3 = mma_m16n8k16_f32_bf16(
                    qa0, qa1, qa2, qa3, a00, a01, a02, a03, b0, b1
                )
                a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(q_b_row_base + swiz)
                qb0, qb1, qb2, qb3 = mma_m16n8k16_f32_bf16(
                    qb0, qb1, qb2, qb3, a10, a11, a12, a13, b0, b1
                )

    qk_a[0], qk_a[1], qk_a[2], qk_a[3] = qa0, qa1, qa2, qa3
    qk_b[0], qk_b[1], qk_b[2], qk_b[3] = qb0, qb1, qb2, qb3
    return warp_mask8


@cute.jit
def _s1_qk_dsv41_swa16_mg4(
    qk_s,
    q_nope_bf16_addr: Int32,
    kv_base_addr: Int32,
    valid_mask_addr: Int32,
    warp_id: Int32,
    lane: Int32,
):
    """S1 QK (MG4, SWA MXFP8 bi=16): all 8 warps active (2 warps/head-group:
    g_swa = warp_id >> 1, c_swa = warp_id & 1). Reads K_SW128 Q and 528B SWA."""
    g_swa = warp_id >> Int32(1)
    c_swa = warp_id & Int32(1)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)
    a_row_xor = (a_row & Int32(7)) << Int32(4)
    q_row_base = q_nope_bf16_addr + g_swa * Int32(16384) + a_row * Int32(1024)

    warp_first_cand = c_swa * Int32(8)
    row_addr = kv_base_addr + (warp_first_cand + gid) * Int32(528)

    mask_word = ld_shared_u32(valid_mask_addr)
    warp_mask8 = (mask_word >> warp_first_cand.to(Uint32)) & Uint32(0xFF)
    all_valid = warp_mask8 == Uint32(0xFF)
    none_valid = warp_mask8 == Uint32(0)
    valid = ((warp_mask8 >> gid.to(Uint32)) & Uint32(1)) != Uint32(0)

    qs0, qs1, qs2, qs3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

    if all_valid:
        sw0, sw1, sw2, sw3 = ld_shared_v4_u32(row_addr + Int32(512))
        sc_words = (sw0, sw1, sw2, sw3)
        tid_pair = (tid & Int32(2)) != Int32(0)
        tid_hi_shift = ((tid & Int32(1)) * Int32(16)).to(Uint32)
        w0, w1, w2, w3 = ld_shared_v4_u32(row_addr)
        for sw_idx in cutlass.range_constexpr(4):
            f0, f1, f2, f3 = _unpack_dsv41_scales_4x_sm120(sc_words[sw_idx], swa=True)
            factors_list = (f0, f0, f1, f1, f2, f2, f3, f3)
            for step in cutlass.range_constexpr(8):
                gstep = sw_idx * 8 + step
                ko_imm = gstep * 16
                if cutlass.const_expr(gstep + 1 < 32):
                    w0_n, w1_n, w2_n, w3_n = ld_shared_v4_u32(
                        row_addr + Int32((gstep + 1) * 16)
                    )
                wp0 = w0
                wp1 = w2
                if tid_pair:
                    wp0 = w1
                    wp1 = w3
                p0 = wp0 >> tid_hi_shift
                p1 = wp1 >> tid_hi_shift
                b0, b1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                    p0, p1, factors_list[step], swa=True
                )
                swiz = ((Int32(ko_imm) + a_col) * Int32(2)) ^ a_row_xor
                a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(q_row_base + swiz)
                qs0, qs1, qs2, qs3 = mma_m16n8k16_f32_bf16(
                    qs0, qs1, qs2, qs3, a00, a01, a02, a03, b0, b1
                )
                if cutlass.const_expr(gstep + 1 < 32):
                    w0, w1, w2, w3 = w0_n, w1_n, w2_n, w3_n
    elif not none_valid:
        sw0, sw1, sw2, sw3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
        if valid:
            sw0, sw1, sw2, sw3 = ld_shared_v4_u32(row_addr + Int32(512))
        sc_words = (sw0, sw1, sw2, sw3)
        lane_data_base = row_addr + tid * Int32(2)
        for sw_idx in cutlass.range_constexpr(4):
            f0, f1, f2, f3 = _unpack_dsv41_scales_4x_sm120(sc_words[sw_idx], swa=True)
            factors_list = (f0, f0, f1, f1, f2, f2, f3, f3)
            for step in cutlass.range_constexpr(8):
                ko_imm = (sw_idx * 8 + step) * 16
                b0, b1 = Uint32(0), Uint32(0)
                if valid:
                    p0 = ld_shared_u16_offset(lane_data_base, ko_imm)
                    p1 = ld_shared_u16_offset(lane_data_base, ko_imm + 8)
                    b0, b1 = _mixed_pairs_to_bf16x2_prescaled_sm120(
                        p0, p1, factors_list[step], swa=True
                    )
                swiz = ((Int32(ko_imm) + a_col) * Int32(2)) ^ a_row_xor
                a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(q_row_base + swiz)
                qs0, qs1, qs2, qs3 = mma_m16n8k16_f32_bf16(
                    qs0, qs1, qs2, qs3, a00, a01, a02, a03, b0, b1
                )

    qk_s[0], qk_s[1], qk_s[2], qk_s[3] = qs0, qs1, qs2, qs3
    return warp_mask8


@cute.jit
def _rescale_acc_pair_mg4(acc_frag, alpha0: Float32, alpha1: Float32):
    if fmin_f32(alpha0, alpha1) < Float32(1.0):
        for at in cutlass.range_constexpr(8):
            acc_frag[at * 4 + 0] = acc_frag[at * 4 + 0] * alpha0
            acc_frag[at * 4 + 1] = acc_frag[at * 4 + 1] * alpha0
            acc_frag[at * 4 + 2] = acc_frag[at * 4 + 2] * alpha1
            acc_frag[at * 4 + 3] = acc_frag[at * 4 + 3] * alpha1


@cute.jit
def _s3_s4_idx32_mg4(
    qk_a,
    qk_b,
    warp_mask8: Uint32,
    sm_scale_log2: Float32,
    acc0,
    acc1,
    acc2,
    acc3,
    gmax0,
    gmax1,
    gmax2,
    gmax3,
    gsum_a,
    gsum_b,
    reduce_addr: Int32,
    sm_p_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
):
    """Fused S3 mask/scale + S4 4-group online softmax + XOR-swizzled sm_p pack
    for MG4 Indexed NVFP4 bi=32."""
    w_hi = warp_id >> Int32(2)
    w_c = warp_id & Int32(3)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)

    qa0 = qk_a[0] * sm_scale_log2
    qa1 = qk_a[1] * sm_scale_log2
    qa2 = qk_a[2] * sm_scale_log2
    qa3 = qk_a[3] * sm_scale_log2
    qb0 = qk_b[0] * sm_scale_log2
    qb1 = qk_b[1] * sm_scale_log2
    qb2 = qk_b[2] * sm_scale_log2
    qb3 = qk_b[3] * sm_scale_log2

    if warp_mask8 != Uint32(0xFF):
        c0_bit = (warp_mask8 >> (tid * Int32(2)).to(Uint32)) & Uint32(1)
        c1_bit = (warp_mask8 >> (tid * Int32(2) + Int32(1)).to(Uint32)) & Uint32(1)
        if c0_bit == Uint32(0):
            qa0 = Float32(-1.0e30)
            qa2 = Float32(-1.0e30)
            qb0 = Float32(-1.0e30)
            qb2 = Float32(-1.0e30)
        if c1_bit == Uint32(0):
            qa1 = Float32(-1.0e30)
            qa3 = Float32(-1.0e30)
            qb1 = Float32(-1.0e30)
            qb3 = Float32(-1.0e30)

    lma0 = fmax_f32(qa0, qa1)
    lma1 = fmax_f32(qa2, qa3)
    lmb0 = fmax_f32(qb0, qb1)
    lmb1 = fmax_f32(qb2, qb3)
    lma0 = fmax_f32(lma0, cute.arch.shuffle_sync_bfly(lma0, offset=2))
    lma1 = fmax_f32(lma1, cute.arch.shuffle_sync_bfly(lma1, offset=2))
    lmb0 = fmax_f32(lmb0, cute.arch.shuffle_sync_bfly(lmb0, offset=2))
    lmb1 = fmax_f32(lmb1, cute.arch.shuffle_sync_bfly(lmb1, offset=2))
    lma0 = fmax_f32(lma0, cute.arch.shuffle_sync_bfly(lma0, offset=1))
    lma1 = fmax_f32(lma1, cute.arch.shuffle_sync_bfly(lma1, offset=1))
    lmb0 = fmax_f32(lmb0, cute.arch.shuffle_sync_bfly(lmb0, offset=1))
    lmb1 = fmax_f32(lmb1, cute.arch.shuffle_sync_bfly(lmb1, offset=1))

    # Transposed reduce layout: [g, h, w_c] -> 16B per (g, h), 256B per group.
    if tid == Int32(0):
        red_a = (
            reduce_addr
            + (w_hi * Int32(2)) * Int32(256)
            + gid * Int32(16)
            + w_c * Int32(4)
        )
        st_shared_f32_offset(red_a, 0, lma0)
        st_shared_f32_offset(red_a, 8 * 16, lma1)
        st_shared_f32_offset(red_a, 256, lmb0)
        st_shared_f32_offset(red_a, 256 + 8 * 16, lmb1)
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=num_threads)

    # Read 4-warp max for all 4 head groups via 8 bank-conflict-free LDS.128.
    r_base = reduce_addr + gid * Int32(16)
    u0, u1, u2, u3 = ld_shared_v4_u32(r_base)
    bmax00 = fmax_f32(
        fmax_f32(u32_as_f32(u0), u32_as_f32(u1)),
        fmax_f32(u32_as_f32(u2), u32_as_f32(u3)),
    )
    u0, u1, u2, u3 = ld_shared_v4_u32(r_base + Int32(8 * 16))
    bmax01 = fmax_f32(
        fmax_f32(u32_as_f32(u0), u32_as_f32(u1)),
        fmax_f32(u32_as_f32(u2), u32_as_f32(u3)),
    )

    u0, u1, u2, u3 = ld_shared_v4_u32(r_base + Int32(256))
    bmax10 = fmax_f32(
        fmax_f32(u32_as_f32(u0), u32_as_f32(u1)),
        fmax_f32(u32_as_f32(u2), u32_as_f32(u3)),
    )
    u0, u1, u2, u3 = ld_shared_v4_u32(r_base + Int32(256 + 8 * 16))
    bmax11 = fmax_f32(
        fmax_f32(u32_as_f32(u0), u32_as_f32(u1)),
        fmax_f32(u32_as_f32(u2), u32_as_f32(u3)),
    )

    u0, u1, u2, u3 = ld_shared_v4_u32(r_base + Int32(512))
    bmax20 = fmax_f32(
        fmax_f32(u32_as_f32(u0), u32_as_f32(u1)),
        fmax_f32(u32_as_f32(u2), u32_as_f32(u3)),
    )
    u0, u1, u2, u3 = ld_shared_v4_u32(r_base + Int32(512 + 8 * 16))
    bmax21 = fmax_f32(
        fmax_f32(u32_as_f32(u0), u32_as_f32(u1)),
        fmax_f32(u32_as_f32(u2), u32_as_f32(u3)),
    )

    u0, u1, u2, u3 = ld_shared_v4_u32(r_base + Int32(768))
    bmax30 = fmax_f32(
        fmax_f32(u32_as_f32(u0), u32_as_f32(u1)),
        fmax_f32(u32_as_f32(u2), u32_as_f32(u3)),
    )
    u0, u1, u2, u3 = ld_shared_v4_u32(r_base + Int32(768 + 8 * 16))
    bmax31 = fmax_f32(
        fmax_f32(u32_as_f32(u0), u32_as_f32(u1)),
        fmax_f32(u32_as_f32(u2), u32_as_f32(u3)),
    )

    old_m00 = gmax0[0]
    ngm00 = fmax_f32(old_m00, bmax00)
    alpha00 = _exp2_approx_ftz_f32(old_m00 - ngm00)
    gmax0[0] = ngm00
    old_m01 = gmax0[1]
    ngm01 = fmax_f32(old_m01, bmax01)
    alpha01 = _exp2_approx_ftz_f32(old_m01 - ngm01)
    gmax0[1] = ngm01

    old_m10 = gmax1[0]
    ngm10 = fmax_f32(old_m10, bmax10)
    alpha10 = _exp2_approx_ftz_f32(old_m10 - ngm10)
    gmax1[0] = ngm10
    old_m11 = gmax1[1]
    ngm11 = fmax_f32(old_m11, bmax11)
    alpha11 = _exp2_approx_ftz_f32(old_m11 - ngm11)
    gmax1[1] = ngm11

    old_m20 = gmax2[0]
    ngm20 = fmax_f32(old_m20, bmax20)
    alpha20 = _exp2_approx_ftz_f32(old_m20 - ngm20)
    gmax2[0] = ngm20
    old_m21 = gmax2[1]
    ngm21 = fmax_f32(old_m21, bmax21)
    alpha21 = _exp2_approx_ftz_f32(old_m21 - ngm21)
    gmax2[1] = ngm21

    old_m30 = gmax3[0]
    ngm30 = fmax_f32(old_m30, bmax30)
    alpha30 = _exp2_approx_ftz_f32(old_m30 - ngm30)
    gmax3[0] = ngm30
    old_m31 = gmax3[1]
    ngm31 = fmax_f32(old_m31, bmax31)
    alpha31 = _exp2_approx_ftz_f32(old_m31 - ngm31)
    gmax3[1] = ngm31

    ngm_a0 = ngm00
    ngm_a1 = ngm01
    ngm_b0 = ngm10
    ngm_b1 = ngm11
    alpha_a0 = alpha00
    alpha_a1 = alpha01
    alpha_b0 = alpha10
    alpha_b1 = alpha11
    if w_hi != Int32(0):
        ngm_a0 = ngm20
        ngm_a1 = ngm21
        ngm_b0 = ngm30
        ngm_b1 = ngm31
        alpha_a0 = alpha20
        alpha_a1 = alpha21
        alpha_b0 = alpha30
        alpha_b1 = alpha31

    pa0 = Float32(0.0)
    pa1 = Float32(0.0)
    if ngm_a0 > Float32(-1.0e29):
        pa0 = _exp2_approx_ftz_f32(qa0 - ngm_a0)
        pa1 = _exp2_approx_ftz_f32(qa1 - ngm_a0)
    pa2 = Float32(0.0)
    pa3 = Float32(0.0)
    if ngm_a1 > Float32(-1.0e29):
        pa2 = _exp2_approx_ftz_f32(qa2 - ngm_a1)
        pa3 = _exp2_approx_ftz_f32(qa3 - ngm_a1)
    pb0 = Float32(0.0)
    pb1 = Float32(0.0)
    if ngm_b0 > Float32(-1.0e29):
        pb0 = _exp2_approx_ftz_f32(qb0 - ngm_b0)
        pb1 = _exp2_approx_ftz_f32(qb1 - ngm_b0)
    pb2 = Float32(0.0)
    pb3 = Float32(0.0)
    if ngm_b1 > Float32(-1.0e29):
        pb2 = _exp2_approx_ftz_f32(qb2 - ngm_b1)
        pb3 = _exp2_approx_ftz_f32(qb3 - ngm_b1)

    _rescale_acc_pair_mg4(acc0, alpha00, alpha01)
    _rescale_acc_pair_mg4(acc1, alpha10, alpha11)
    _rescale_acc_pair_mg4(acc2, alpha20, alpha21)
    _rescale_acc_pair_mg4(acc3, alpha30, alpha31)

    gsum_a[0] = gsum_a[0] * alpha_a0 + (pa0 + pa1)
    gsum_a[1] = gsum_a[1] * alpha_a1 + (pa2 + pa3)
    gsum_b[0] = gsum_b[0] * alpha_b0 + (pb0 + pb1)
    gsum_b[1] = gsum_b[1] * alpha_b1 + (pb2 + pb3)

    # Zero-padding conflict-free sm_p XOR swizzle:
    # addr = g * 1024 + h * 64 + ((w_c * 16) ^ (((h >> 1) & 3) << 4)) + tid * 4.
    # Note: ((gid + 8) >> 1) & 3 == (gid >> 1) & 3 (same swizzle for lo and hi!).
    swiz_c = (w_c * Int32(16)) ^ (((gid >> Int32(1)) & Int32(3)) << Int32(4))
    p_off_lo = gid * Int32(64) + swiz_c + tid * Int32(4)
    p_off_hi = (gid + Int32(8)) * Int32(64) + swiz_c + tid * Int32(4)
    sm_p_a = sm_p_addr + (w_hi * Int32(2)) * Int32(1024)
    sm_p_b = sm_p_a + Int32(1024)
    st_shared_bf16x2_from_f32(sm_p_a + p_off_lo, pa0, pa1)
    st_shared_bf16x2_from_f32(sm_p_a + p_off_hi, pa2, pa3)
    st_shared_bf16x2_from_f32(sm_p_b + p_off_lo, pb0, pb1)
    st_shared_bf16x2_from_f32(sm_p_b + p_off_hi, pb2, pb3)
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=num_threads)


@cute.jit
def _s3_s4_swa16_mg4(
    qk_s,
    warp_mask8: Uint32,
    sm_scale_log2: Float32,
    acc0,
    acc1,
    acc2,
    acc3,
    gmax0,
    gmax1,
    gmax2,
    gmax3,
    gsum_a,
    gsum_b,
    reduce_addr: Int32,
    sm_p_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
):
    """Fused S3 mask/scale + S4 4-group online softmax + XOR-swizzled sm_p pack
    for MG4 SWA MXFP8 bi=16 (2 warps per head group)."""
    g_swa = warp_id >> Int32(1)
    c_swa = warp_id & Int32(1)
    w_hi = warp_id >> Int32(2)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)

    qs0 = qk_s[0] * sm_scale_log2
    qs1 = qk_s[1] * sm_scale_log2
    qs2 = qk_s[2] * sm_scale_log2
    qs3 = qk_s[3] * sm_scale_log2

    if warp_mask8 != Uint32(0xFF):
        c0_bit = (warp_mask8 >> (tid * Int32(2)).to(Uint32)) & Uint32(1)
        c1_bit = (warp_mask8 >> (tid * Int32(2) + Int32(1)).to(Uint32)) & Uint32(1)
        if c0_bit == Uint32(0):
            qs0 = Float32(-1.0e30)
            qs2 = Float32(-1.0e30)
        if c1_bit == Uint32(0):
            qs1 = Float32(-1.0e30)
            qs3 = Float32(-1.0e30)

    lms0 = fmax_f32(qs0, qs1)
    lms1 = fmax_f32(qs2, qs3)
    lms0 = fmax_f32(lms0, cute.arch.shuffle_sync_bfly(lms0, offset=2))
    lms1 = fmax_f32(lms1, cute.arch.shuffle_sync_bfly(lms1, offset=2))
    lms0 = fmax_f32(lms0, cute.arch.shuffle_sync_bfly(lms0, offset=1))
    lms1 = fmax_f32(lms1, cute.arch.shuffle_sync_bfly(lms1, offset=1))

    if tid == Int32(0):
        red_s = reduce_addr + g_swa * Int32(256) + gid * Int32(16) + c_swa * Int32(4)
        st_shared_f32_offset(red_s, 0, lms0)
        st_shared_f32_offset(red_s, 8 * 16, lms1)
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=num_threads)

    r_base = reduce_addr + gid * Int32(16)
    u0, u1 = ld_shared_v2_u32(r_base)
    bmax00 = fmax_f32(u32_as_f32(u0), u32_as_f32(u1))
    u0, u1 = ld_shared_v2_u32(r_base + Int32(8 * 16))
    bmax01 = fmax_f32(u32_as_f32(u0), u32_as_f32(u1))

    u0, u1 = ld_shared_v2_u32(r_base + Int32(256))
    bmax10 = fmax_f32(u32_as_f32(u0), u32_as_f32(u1))
    u0, u1 = ld_shared_v2_u32(r_base + Int32(256 + 8 * 16))
    bmax11 = fmax_f32(u32_as_f32(u0), u32_as_f32(u1))

    u0, u1 = ld_shared_v2_u32(r_base + Int32(512))
    bmax20 = fmax_f32(u32_as_f32(u0), u32_as_f32(u1))
    u0, u1 = ld_shared_v2_u32(r_base + Int32(512 + 8 * 16))
    bmax21 = fmax_f32(u32_as_f32(u0), u32_as_f32(u1))

    u0, u1 = ld_shared_v2_u32(r_base + Int32(768))
    bmax30 = fmax_f32(u32_as_f32(u0), u32_as_f32(u1))
    u0, u1 = ld_shared_v2_u32(r_base + Int32(768 + 8 * 16))
    bmax31 = fmax_f32(u32_as_f32(u0), u32_as_f32(u1))

    old_m00 = gmax0[0]
    ngm00 = fmax_f32(old_m00, bmax00)
    alpha00 = _exp2_approx_ftz_f32(old_m00 - ngm00)
    gmax0[0] = ngm00
    old_m01 = gmax0[1]
    ngm01 = fmax_f32(old_m01, bmax01)
    alpha01 = _exp2_approx_ftz_f32(old_m01 - ngm01)
    gmax0[1] = ngm01

    old_m10 = gmax1[0]
    ngm10 = fmax_f32(old_m10, bmax10)
    alpha10 = _exp2_approx_ftz_f32(old_m10 - ngm10)
    gmax1[0] = ngm10
    old_m11 = gmax1[1]
    ngm11 = fmax_f32(old_m11, bmax11)
    alpha11 = _exp2_approx_ftz_f32(old_m11 - ngm11)
    gmax1[1] = ngm11

    old_m20 = gmax2[0]
    ngm20 = fmax_f32(old_m20, bmax20)
    alpha20 = _exp2_approx_ftz_f32(old_m20 - ngm20)
    gmax2[0] = ngm20
    old_m21 = gmax2[1]
    ngm21 = fmax_f32(old_m21, bmax21)
    alpha21 = _exp2_approx_ftz_f32(old_m21 - ngm21)
    gmax2[1] = ngm21

    old_m30 = gmax3[0]
    ngm30 = fmax_f32(old_m30, bmax30)
    alpha30 = _exp2_approx_ftz_f32(old_m30 - ngm30)
    gmax3[0] = ngm30
    old_m31 = gmax3[1]
    ngm31 = fmax_f32(old_m31, bmax31)
    alpha31 = _exp2_approx_ftz_f32(old_m31 - ngm31)
    gmax3[1] = ngm31

    ngm_s0 = ngm00
    ngm_s1 = ngm01
    if g_swa == Int32(1):
        ngm_s0 = ngm10
        ngm_s1 = ngm11
    elif g_swa == Int32(2):
        ngm_s0 = ngm20
        ngm_s1 = ngm21
    elif g_swa == Int32(3):
        ngm_s0 = ngm30
        ngm_s1 = ngm31

    ps0 = Float32(0.0)
    ps1 = Float32(0.0)
    if ngm_s0 > Float32(-1.0e29):
        ps0 = _exp2_approx_ftz_f32(qs0 - ngm_s0)
        ps1 = _exp2_approx_ftz_f32(qs1 - ngm_s0)
    ps2 = Float32(0.0)
    ps3 = Float32(0.0)
    if ngm_s1 > Float32(-1.0e29):
        ps2 = _exp2_approx_ftz_f32(qs2 - ngm_s1)
        ps3 = _exp2_approx_ftz_f32(qs3 - ngm_s1)

    _rescale_acc_pair_mg4(acc0, alpha00, alpha01)
    _rescale_acc_pair_mg4(acc1, alpha10, alpha11)
    _rescale_acc_pair_mg4(acc2, alpha20, alpha21)
    _rescale_acc_pair_mg4(acc3, alpha30, alpha31)

    alpha_a0 = alpha00
    alpha_a1 = alpha01
    alpha_b0 = alpha10
    alpha_b1 = alpha11
    if w_hi != Int32(0):
        alpha_a0 = alpha20
        alpha_a1 = alpha21
        alpha_b0 = alpha30
        alpha_b1 = alpha31
    gsum_a[0] = gsum_a[0] * alpha_a0
    gsum_a[1] = gsum_a[1] * alpha_a1
    gsum_b[0] = gsum_b[0] * alpha_b0
    gsum_b[1] = gsum_b[1] * alpha_b1
    if (warp_id & Int32(2)) == Int32(0):
        gsum_a[0] = gsum_a[0] + (ps0 + ps1)
        gsum_a[1] = gsum_a[1] + (ps2 + ps3)
    else:
        gsum_b[0] = gsum_b[0] + (ps0 + ps1)
        gsum_b[1] = gsum_b[1] + (ps2 + ps3)

    swiz_c = (c_swa * Int32(16)) ^ (((gid >> Int32(1)) & Int32(3)) << Int32(4))
    sm_p_g = sm_p_addr + g_swa * Int32(1024)
    st_shared_bf16x2_from_f32(
        sm_p_g + gid * Int32(64) + swiz_c + tid * Int32(4), ps0, ps1
    )
    st_shared_bf16x2_from_f32(
        sm_p_g + (gid + Int32(8)) * Int32(64) + swiz_c + tid * Int32(4), ps2, ps3
    )
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=num_threads)


@cute.jit
def _s6_xv_dsv41_mg4(
    acc0,
    acc1,
    acc2,
    acc3,
    sm_p_addr: Int32,
    kv_base_addr: Int32,
    valid_mask_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    swa: cutlass.Constexpr,
    predeq_pv: cutlass.Constexpr = True,
    predeq_lop3: cutlass.Constexpr = True,
    nvfp4_b2: cutlass.Constexpr = True,
):
    """S6 PV (MG4): all 8 warps own 64 contiguous V-cols (warp_id*64..+63),
    reusing every V-load and V-dequant across ALL 4 head groups G0..G3
    (-50% V-dequant & LDS vs mg2). Reads XOR-swizzled sm_p with 0 bank conflicts."""
    kv_row_stride = cutlass.const_expr(528 if swa else 304)
    ks_count = cutlass.const_expr(1 if swa else 2)
    full_mask_u32 = Uint32(0xFFFF if swa else 0xFFFFFFFF)

    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    entry_parity = gid & Int32(1)
    pair_selector = Int32(0x5410)
    if entry_parity != Int32(0):
        pair_selector = Int32(0x3276)
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)
    a_row_xor = ((a_row >> Int32(1)) & Int32(3)) << Int32(4)

    base_ent = tid * Int32(2) + entry_parity
    row0_base = kv_base_addr + base_ent * Int32(kv_row_stride)

    tile_mask = ld_shared_u32(valid_mask_addr)
    if cutlass.const_expr(swa):
        tile_mask = tile_mask & Uint32(0xFFFF)
    all_valid = tile_mask == full_mask_u32
    none_valid = tile_mask == Uint32(0)

    q = gid >> Int32(1)
    sc_merge_sel = Int32(0x5140)
    swa_perm_sel = Int32(0x6240)
    if entry_parity != Int32(0):
        sc_merge_sel = Int32(0x1504)
        swa_perm_sel = Int32(0x3715)
    if cutlass.const_expr(swa):
        data_row_base = row0_base + warp_id * Int32(64) + q * Int32(16)
        scale_row_base = row0_base + warp_id * Int32(2)
        sc_q = gid >> Int32(2)
        sc_sel = sc_q | ((sc_q + Int32(4)) << Int32(4))
    else:
        data_row_base = row0_base + warp_id * Int32(32) + q * Int32(8)
        scale_row_base = row0_base + warp_id * Int32(4)
        sc_sel = q | ((q + Int32(4)) << Int32(4))

    if not none_valid:
        for ks in cutlass.range_constexpr(ks_count):
            r0_imm = ks * 16 * kv_row_stride
            r8_imm = (ks * 16 + 8) * kv_row_stride
            col_byte = (Int32(ks * 16) + a_col) * Int32(2)
            a_byte = a_row * Int32(64) + (col_byte ^ a_row_xor)
            a00, a01, a02, a03 = ldmatrix_m8n8x4_b16(sm_p_addr + a_byte)
            a10, a11, a12, a13 = ldmatrix_m8n8x4_b16(sm_p_addr + Int32(1024) + a_byte)
            a20, a21, a22, a23 = ldmatrix_m8n8x4_b16(sm_p_addr + Int32(2048) + a_byte)
            a30, a31, a32, a33 = ldmatrix_m8n8x4_b16(sm_p_addr + Int32(3072) + a_byte)

            r0_idx = base_ent + Int32(ks * 16)
            r8_idx = r0_idx + Int32(8)
            v0_ok = ((tile_mask >> r0_idx.to(Uint32)) & Uint32(1)) != Uint32(0)
            v8_ok = ((tile_mask >> r8_idx.to(Uint32)) & Uint32(1)) != Uint32(0)

            if cutlass.const_expr(swa):
                v0_0, v0_1, v0_2, v0_3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                v8_0, v8_1, v8_2, v8_3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                sc0_w = Uint32(0)
                sc8_w = Uint32(0)
                if all_valid:
                    v0_0, v0_1, v0_2, v0_3 = ld_shared_v4_u32(
                        data_row_base + Int32(r0_imm)
                    )
                    v8_0, v8_1, v8_2, v8_3 = ld_shared_v4_u32(
                        data_row_base + Int32(r8_imm)
                    )
                    sc0_w = Uint32(ld_shared_u16_offset(scale_row_base, r0_imm + 512))
                    sc8_w = Uint32(ld_shared_u16_offset(scale_row_base, r8_imm + 512))
                else:
                    if v0_ok:
                        v0_0, v0_1, v0_2, v0_3 = ld_shared_v4_u32(
                            data_row_base + Int32(r0_imm)
                        )
                        sc0_w = Uint32(
                            ld_shared_u16_offset(scale_row_base, r0_imm + 512)
                        )
                    if v8_ok:
                        v8_0, v8_1, v8_2, v8_3 = ld_shared_v4_u32(
                            data_row_base + Int32(r8_imm)
                        )
                        sc8_w = Uint32(
                            ld_shared_u16_offset(scale_row_base, r8_imm + 512)
                        )
                if cutlass.const_expr(predeq_pv):
                    f0, f8 = _predeq_swap_scales08_sm120(
                        sc0_w, sc8_w, sc_sel, sc_merge_sel, swa=True
                    )
                    (
                        v0_0,
                        v0_1,
                        v0_2,
                        v0_3,
                        v8_0,
                        v8_1,
                        v8_2,
                        v8_3,
                    ) = _predeq_swap_swa_words_sm120(
                        v0_0,
                        v0_1,
                        v0_2,
                        v0_3,
                        v8_0,
                        v8_1,
                        v8_2,
                        v8_3,
                        swa_perm_sel,
                    )
                else:
                    f0, f8 = _unpack_pv_scale08_sm120(sc0_w, sc8_w, sc_sel, swa=True)
                v0_words = (v0_0, v0_1, v0_2, v0_3)
                v8_words = (v8_0, v8_1, v8_2, v8_3)
            else:
                v0_lo, v0_hi = Uint32(0), Uint32(0)
                v8_lo, v8_hi = Uint32(0), Uint32(0)
                sc0_w = Uint32(0)
                sc8_w = Uint32(0)
                if all_valid:
                    v0_lo, v0_hi = ld_shared_v2_u32(data_row_base + Int32(r0_imm))
                    v8_lo, v8_hi = ld_shared_v2_u32(data_row_base + Int32(r8_imm))
                    sc0_w = ld_shared_u32(scale_row_base + Int32(r0_imm + 256))
                    sc8_w = ld_shared_u32(scale_row_base + Int32(r8_imm + 256))
                else:
                    if v0_ok:
                        v0_lo, v0_hi = ld_shared_v2_u32(data_row_base + Int32(r0_imm))
                        sc0_w = ld_shared_u32(scale_row_base + Int32(r0_imm + 256))
                    if v8_ok:
                        v8_lo, v8_hi = ld_shared_v2_u32(data_row_base + Int32(r8_imm))
                        sc8_w = ld_shared_u32(scale_row_base + Int32(r8_imm + 256))
                if cutlass.const_expr(predeq_pv):
                    f0, f8 = _predeq_swap_scales08_sm120(
                        sc0_w, sc8_w, sc_sel, sc_merge_sel, swa=False
                    )
                    v0_lo, v0_hi, v8_lo, v8_hi = _predeq_swap_nvfp4_words_sm120(
                        v0_lo,
                        v0_hi,
                        v8_lo,
                        v8_hi,
                        entry_parity,
                        predeq_lop3=predeq_lop3,
                    )
                else:
                    f0, f8 = _unpack_pv_scale08_sm120(sc0_w, sc8_w, sc_sel, swa=False)

            for step_at in cutlass.range_constexpr(8):
                at = (
                    (0, 2, 1, 3, 4, 6, 5, 7)[step_at]
                    if cutlass.const_expr(nvfp4_b2 and predeq_pv and not swa)
                    else step_at
                )
                if cutlass.const_expr(predeq_pv):
                    if cutlass.const_expr(swa):
                        b0, b1 = _pv_pair08_prescaled_swa_half_sm120(
                            v0_words[at >> 1],
                            v8_words[at >> 1],
                            f0,
                            f8,
                            hi=((at & 1) != 0),
                        )
                    elif cutlass.const_expr(nvfp4_b2):
                        if cutlass.const_expr(step_at == 2):
                            v0_lo = v0_lo >> Uint32(8)
                            v8_lo = v8_lo >> Uint32(8)
                        elif cutlass.const_expr(step_at == 6):
                            v0_hi = v0_hi >> Uint32(8)
                            v8_hi = v8_hi >> Uint32(8)
                        w0 = v0_lo if cutlass.const_expr(step_at < 4) else v0_hi
                        w8 = v8_lo if cutlass.const_expr(step_at < 4) else v8_hi
                        b0, b1 = _pv_pair08_prescaled_nvfp4_b_sm120(
                            w0, w8, f0, f8, b2=((step_at & 1) != 0)
                        )
                    else:
                        w0 = v0_lo if cutlass.const_expr(at < 4) else v0_hi
                        w8 = v8_lo if cutlass.const_expr(at < 4) else v8_hi
                        sh = (at & 3) * 8
                        p0 = w0 if cutlass.const_expr(sh == 0) else (w0 >> Uint32(sh))
                        p8 = w8 if cutlass.const_expr(sh == 0) else (w8 >> Uint32(sh))
                        b0, b1 = _pv_pair08_prescaled_sm120(p0, p8, f0, f8, swa=False)
                else:
                    if cutlass.const_expr(swa):
                        w0 = v0_words[at >> 1]
                        w8 = v8_words[at >> 1]
                        p0 = (
                            w0
                            if cutlass.const_expr((at & 1) == 0)
                            else (w0 >> Uint32(16))
                        )
                        p8 = (
                            w8
                            if cutlass.const_expr((at & 1) == 0)
                            else (w8 >> Uint32(16))
                        )
                    else:
                        w0 = v0_lo if cutlass.const_expr(at < 4) else v0_hi
                        w8 = v8_lo if cutlass.const_expr(at < 4) else v8_hi
                        sh = (at & 3) * 8
                        p0 = w0 if cutlass.const_expr(sh == 0) else (w0 >> Uint32(sh))
                        p8 = w8 if cutlass.const_expr(sh == 0) else (w8 >> Uint32(sh))
                    pair0, pair8 = _pv_pair08_prescaled_sm120(p0, p8, f0, f8, swa=swa)
                    peer0 = cute.arch.shuffle_sync_bfly(pair0, offset=4)
                    peer8 = cute.arch.shuffle_sync_bfly(pair8, offset=4)
                    b0 = byte_perm(pair0, peer0, pair_selector)
                    b1 = byte_perm(pair8, peer8, pair_selector)

                # Reuse single dequantized (b0, b1) across ALL 4 head groups!
                (
                    acc0[at * 4 + 0],
                    acc0[at * 4 + 1],
                    acc0[at * 4 + 2],
                    acc0[at * 4 + 3],
                ) = mma_m16n8k16_f32_bf16(
                    acc0[at * 4 + 0],
                    acc0[at * 4 + 1],
                    acc0[at * 4 + 2],
                    acc0[at * 4 + 3],
                    a00,
                    a01,
                    a02,
                    a03,
                    b0,
                    b1,
                )
                (
                    acc1[at * 4 + 0],
                    acc1[at * 4 + 1],
                    acc1[at * 4 + 2],
                    acc1[at * 4 + 3],
                ) = mma_m16n8k16_f32_bf16(
                    acc1[at * 4 + 0],
                    acc1[at * 4 + 1],
                    acc1[at * 4 + 2],
                    acc1[at * 4 + 3],
                    a10,
                    a11,
                    a12,
                    a13,
                    b0,
                    b1,
                )
                (
                    acc2[at * 4 + 0],
                    acc2[at * 4 + 1],
                    acc2[at * 4 + 2],
                    acc2[at * 4 + 3],
                ) = mma_m16n8k16_f32_bf16(
                    acc2[at * 4 + 0],
                    acc2[at * 4 + 1],
                    acc2[at * 4 + 2],
                    acc2[at * 4 + 3],
                    a20,
                    a21,
                    a22,
                    a23,
                    b0,
                    b1,
                )
                (
                    acc3[at * 4 + 0],
                    acc3[at * 4 + 1],
                    acc3[at * 4 + 2],
                    acc3[at * 4 + 3],
                ) = mma_m16n8k16_f32_bf16(
                    acc3[at * 4 + 0],
                    acc3[at * 4 + 1],
                    acc3[at * 4 + 2],
                    acc3[at * 4 + 3],
                    a30,
                    a31,
                    a32,
                    a33,
                    b0,
                    b1,
                )


@cute.jit
def _s4_finalize_row_sum_mg4(
    gsum_a,
    gsum_b,
    gsum0,
    gsum1,
    gsum2,
    gsum3,
    reduce_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    num_threads: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
):
    """Reduce deferred per-lane partial row sums across the 4-lane quad and
    across the 4 warps per head-group pair via the 1,024B reduce buffer."""
    w_hi = warp_id >> Int32(2)
    w_c = warp_id & Int32(3)
    gid = lane >> Int32(2)
    tid = lane & Int32(3)

    sa0 = gsum_a[0]
    sa1 = gsum_a[1]
    sb0 = gsum_b[0]
    sb1 = gsum_b[1]
    sa0 = sa0 + cute.arch.shuffle_sync_bfly(sa0, offset=2)
    sa1 = sa1 + cute.arch.shuffle_sync_bfly(sa1, offset=2)
    sb0 = sb0 + cute.arch.shuffle_sync_bfly(sb0, offset=2)
    sb1 = sb1 + cute.arch.shuffle_sync_bfly(sb1, offset=2)
    sa0 = sa0 + cute.arch.shuffle_sync_bfly(sa0, offset=1)
    sa1 = sa1 + cute.arch.shuffle_sync_bfly(sa1, offset=1)
    sb0 = sb0 + cute.arch.shuffle_sync_bfly(sb0, offset=1)
    sb1 = sb1 + cute.arch.shuffle_sync_bfly(sb1, offset=1)

    if tid == Int32(0):
        red_a = (
            reduce_addr
            + (w_hi * Int32(2)) * Int32(256)
            + gid * Int32(16)
            + w_c * Int32(4)
        )
        st_shared_f32_offset(red_a, 0, sa0)
        st_shared_f32_offset(red_a, 8 * 16, sa1)
        st_shared_f32_offset(red_a, 256, sb0)
        st_shared_f32_offset(red_a, 256 + 8 * 16, sb1)
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=num_threads)

    r_base = reduce_addr + gid * Int32(16)
    u0, u1, u2, u3 = ld_shared_v4_u32(r_base)
    gsum0[0] = (u32_as_f32(u0) + u32_as_f32(u1)) + (u32_as_f32(u2) + u32_as_f32(u3))
    u0, u1, u2, u3 = ld_shared_v4_u32(r_base + Int32(8 * 16))
    gsum0[1] = (u32_as_f32(u0) + u32_as_f32(u1)) + (u32_as_f32(u2) + u32_as_f32(u3))

    u0, u1, u2, u3 = ld_shared_v4_u32(r_base + Int32(256))
    gsum1[0] = (u32_as_f32(u0) + u32_as_f32(u1)) + (u32_as_f32(u2) + u32_as_f32(u3))
    u0, u1, u2, u3 = ld_shared_v4_u32(r_base + Int32(256 + 8 * 16))
    gsum1[1] = (u32_as_f32(u0) + u32_as_f32(u1)) + (u32_as_f32(u2) + u32_as_f32(u3))

    u0, u1, u2, u3 = ld_shared_v4_u32(r_base + Int32(512))
    gsum2[0] = (u32_as_f32(u0) + u32_as_f32(u1)) + (u32_as_f32(u2) + u32_as_f32(u3))
    u0, u1, u2, u3 = ld_shared_v4_u32(r_base + Int32(512 + 8 * 16))
    gsum2[1] = (u32_as_f32(u0) + u32_as_f32(u1)) + (u32_as_f32(u2) + u32_as_f32(u3))

    u0, u1, u2, u3 = ld_shared_v4_u32(r_base + Int32(768))
    gsum3[0] = (u32_as_f32(u0) + u32_as_f32(u1)) + (u32_as_f32(u2) + u32_as_f32(u3))
    u0, u1, u2, u3 = ld_shared_v4_u32(r_base + Int32(768 + 8 * 16))
    gsum3[1] = (u32_as_f32(u0) + u32_as_f32(u1)) + (u32_as_f32(u2) + u32_as_f32(u3))


@cute.jit
def _s7_direct_head_bf16_mg4(
    acc_frag,
    inv_g: Float32,
    output: cute.Tensor,
    out_base_ptr: Int64,
    token_idx: Int32,
    head_global: Int32,
    warp_id: Int32,
    tid: Int32,
    *,
    output_stride_head: cutlass.Constexpr,
    output_stride_dim: cutlass.Constexpr,
    acc_pair_off: cutlass.Constexpr,
):
    """Direct-register coalesced BF16 store for one head's 64 contiguous warp
    dims (0 SMEM, 0 BAR.SYNC)."""
    if cutlass.const_expr(output_stride_dim == 1 and output_stride_head % 8 == 0):
        head_ptr = (
            out_base_ptr
            + (
                head_global.to(Int64) * Int64(output_stride_head)
                + (warp_id * Int32(64) + tid * Int32(16)).to(Int64)
            )
            * Int64(2)
        )
        p0 = pack_f32x2_to_bfloat2(
            acc_frag[0 * 4 + acc_pair_off] * inv_g,
            acc_frag[0 * 4 + acc_pair_off + 1] * inv_g,
        )
        p1 = pack_f32x2_to_bfloat2(
            acc_frag[1 * 4 + acc_pair_off] * inv_g,
            acc_frag[1 * 4 + acc_pair_off + 1] * inv_g,
        )
        p2 = pack_f32x2_to_bfloat2(
            acc_frag[2 * 4 + acc_pair_off] * inv_g,
            acc_frag[2 * 4 + acc_pair_off + 1] * inv_g,
        )
        p3 = pack_f32x2_to_bfloat2(
            acc_frag[3 * 4 + acc_pair_off] * inv_g,
            acc_frag[3 * 4 + acc_pair_off + 1] * inv_g,
        )
        _st_global_cs_v4_u32(head_ptr, p0, p1, p2, p3)
        p4 = pack_f32x2_to_bfloat2(
            acc_frag[4 * 4 + acc_pair_off] * inv_g,
            acc_frag[4 * 4 + acc_pair_off + 1] * inv_g,
        )
        p5 = pack_f32x2_to_bfloat2(
            acc_frag[5 * 4 + acc_pair_off] * inv_g,
            acc_frag[5 * 4 + acc_pair_off + 1] * inv_g,
        )
        p6 = pack_f32x2_to_bfloat2(
            acc_frag[6 * 4 + acc_pair_off] * inv_g,
            acc_frag[6 * 4 + acc_pair_off + 1] * inv_g,
        )
        p7 = pack_f32x2_to_bfloat2(
            acc_frag[7 * 4 + acc_pair_off] * inv_g,
            acc_frag[7 * 4 + acc_pair_off + 1] * inv_g,
        )
        _st_global_cs_v4_u32(head_ptr + Int64(16), p4, p5, p6, p7)
    else:
        d_base = warp_id * Int32(64) + tid * Int32(16)
        for at in cutlass.range_constexpr(8):
            output[token_idx, head_global, d_base + Int32(at * 2)] = cutlass.BFloat16(
                acc_frag[at * 4 + acc_pair_off] * inv_g
            )
            output[token_idx, head_global, d_base + Int32(at * 2 + 1)] = (
                cutlass.BFloat16(acc_frag[at * 4 + acc_pair_off + 1] * inv_g)
            )


@cute.jit
def _s7_epilogue_mg4(
    acc0,
    acc1,
    acc2,
    acc3,
    gmax0,
    gsum0,
    gmax1,
    gsum1,
    gmax2,
    gsum2,
    gmax3,
    gsum3,
    output: cute.Tensor,
    out_mxfp8_values: cute.Tensor,
    out_mxfp8_scale_mma: cute.Tensor,
    inv_rope_angles_row,
    out_lse0: cute.Tensor,
    out_lse1: cute.Tensor,
    out_lse2: cute.Tensor,
    out_lse3: cute.Tensor,
    attn_sink: cute.Tensor,
    token_idx: Int32,
    head_base: Int32,
    m_tiles: Int32,
    values_stride_t: Int64,
    values_stride_g: Int64,
    warp_id: Int32,
    lane: Int32,
    *,
    output_stride_row: cutlass.Constexpr,
    output_stride_head: cutlass.Constexpr,
    output_stride_dim: cutlass.Constexpr,
    has_attn_sink: cutlass.Constexpr,
    fuse_mxfp8_out: cutlass.Constexpr,
    heads_per_group: cutlass.Constexpr,
    coherent_angles: cutlass.Constexpr,
):
    """Zero-SMEM direct-register S7 epilogue for all 64 heads (MG4), supporting
    both fused MXFP8 inv-RoPE TDG output and coalesced BF16 output + LSE."""
    gid = lane >> Int32(2)
    tid = lane & Int32(3)

    inv_g00, inv_g01 = _compute_epilogue_inv_g_pair(
        gmax0, gsum0, attn_sink, head_base, gid, valid_hpb=16, has_attn_sink=has_attn_sink
    )
    inv_g10, inv_g11 = _compute_epilogue_inv_g_pair(
        gmax1,
        gsum1,
        attn_sink,
        head_base + Int32(16),
        gid,
        valid_hpb=16,
        has_attn_sink=has_attn_sink,
    )
    inv_g20, inv_g21 = _compute_epilogue_inv_g_pair(
        gmax2,
        gsum2,
        attn_sink,
        head_base + Int32(32),
        gid,
        valid_hpb=16,
        has_attn_sink=has_attn_sink,
    )
    inv_g30, inv_g31 = _compute_epilogue_inv_g_pair(
        gmax3,
        gsum3,
        attn_sink,
        head_base + Int32(48),
        gid,
        valid_hpb=16,
        has_attn_sink=has_attn_sink,
    )

    if cutlass.const_expr(fuse_mxfp8_out):
        k_tiles = Int32(heads_per_group * 4)
        tile_m = token_idx >> Int32(7)
        row4 = (token_idx >> Int32(5)) & Int32(3)
        row32 = token_idx & Int32(31)
        values_base_ptr = get_ptr_as_int64(out_mxfp8_values, Int64(0))
        scale_mma_base_ptr = get_ptr_as_int64(out_mxfp8_scale_mma, Int64(0))

        c0, c1, c2, c3 = Float32(1.0), Float32(1.0), Float32(1.0), Float32(1.0)
        c4, c5, c6, c7 = Float32(1.0), Float32(1.0), Float32(1.0), Float32(1.0)
        s0, s1, s2, s3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        s4, s5, s6, s7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        if warp_id == Int32(7):
            pair0 = tid * Int32(8)
            cp0 = get_ptr_as_int64(inv_rope_angles_row, pair0)
            cp1 = get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(4))
            sp0 = get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(32))
            sp1 = get_ptr_as_int64(inv_rope_angles_row, pair0 + Int32(36))
            if cutlass.const_expr(coherent_angles):
                cu0, cu1, cu2, cu3 = ld_global_v4_u32(cp0)
                cu4, cu5, cu6, cu7 = ld_global_v4_u32(cp1)
                su0, su1, su2, su3 = ld_global_v4_u32(sp0)
                su4, su5, su6, su7 = ld_global_v4_u32(sp1)
            else:
                cu0, cu1, cu2, cu3 = ld_global_nc_v4_u32(cp0)
                cu4, cu5, cu6, cu7 = ld_global_nc_v4_u32(cp1)
                su0, su1, su2, su3 = ld_global_nc_v4_u32(sp0)
                su4, su5, su6, su7 = ld_global_nc_v4_u32(sp1)
            c0, c1, c2, c3 = (
                u32_as_f32(cu0),
                u32_as_f32(cu1),
                u32_as_f32(cu2),
                u32_as_f32(cu3),
            )
            c4, c5, c6, c7 = (
                u32_as_f32(cu4),
                u32_as_f32(cu5),
                u32_as_f32(cu6),
                u32_as_f32(cu7),
            )
            s0, s1, s2, s3 = (
                u32_as_f32(su0),
                u32_as_f32(su1),
                u32_as_f32(su2),
                u32_as_f32(su3),
            )
            s4, s5, s6, s7 = (
                u32_as_f32(su4),
                u32_as_f32(su5),
                u32_as_f32(su6),
                u32_as_f32(su7),
            )
        cos_vals = (c0, c1, c2, c3, c4, c5, c6, c7)
        sin_vals = (s0, s1, s2, s3, s4, s5, s6, s7)
        accs = (acc0, acc1, acc2, acc3)
        ig_lo = (inv_g00, inv_g10, inv_g20, inv_g30)
        ig_hi = (inv_g01, inv_g11, inv_g21, inv_g31)
        for g_idx in cutlass.range_constexpr(4):
            _s7_direct_head_mxfp8_mg(
                accs[g_idx],
                ig_lo[g_idx],
                True,
                Int32(g_idx * 16) + gid,
                head_base,
                token_idx,
                m_tiles,
                k_tiles,
                tile_m,
                row32,
                row4,
                values_base_ptr,
                scale_mma_base_ptr,
                values_stride_t,
                values_stride_g,
                warp_id,
                tid,
                cos_vals,
                sin_vals,
                acc_pair_off=0,
                heads_per_group=heads_per_group,
                coal_s7_scales=False,
            )
            _s7_direct_head_mxfp8_mg(
                accs[g_idx],
                ig_hi[g_idx],
                True,
                Int32(g_idx * 16 + 8) + gid,
                head_base,
                token_idx,
                m_tiles,
                k_tiles,
                tile_m,
                row32,
                row4,
                values_base_ptr,
                scale_mma_base_ptr,
                values_stride_t,
                values_stride_g,
                warp_id,
                tid,
                cos_vals,
                sin_vals,
                acc_pair_off=2,
                heads_per_group=heads_per_group,
                coal_s7_scales=False,
            )
    else:
        out_base_ptr = get_ptr_as_int64(
            output, token_idx.to(Int64) * Int64(output_stride_row)
        )
        accs = (acc0, acc1, acc2, acc3)
        ig_lo = (inv_g00, inv_g10, inv_g20, inv_g30)
        ig_hi = (inv_g01, inv_g11, inv_g21, inv_g31)
        for g_idx in cutlass.range_constexpr(4):
            _s7_direct_head_bf16_mg4(
                accs[g_idx],
                ig_lo[g_idx],
                output,
                out_base_ptr,
                token_idx,
                head_base + Int32(g_idx * 16) + gid,
                warp_id,
                tid,
                output_stride_head=output_stride_head,
                output_stride_dim=output_stride_dim,
                acc_pair_off=0,
            )
            _s7_direct_head_bf16_mg4(
                accs[g_idx],
                ig_hi[g_idx],
                output,
                out_base_ptr,
                token_idx,
                head_base + Int32(g_idx * 16 + 8) + gid,
                warp_id,
                tid,
                output_stride_head=output_stride_head,
                output_stride_dim=output_stride_dim,
                acc_pair_off=2,
            )

    if warp_id == Int32(0) and tid == Int32(0):
        _write_epilogue_lse_pair(
            gmax0,
            gsum0,
            attn_sink,
            out_lse0,
            head_base,
            gid,
            valid_hpb=16,
            has_attn_sink=has_attn_sink,
        )
        _write_epilogue_lse_pair(
            gmax1,
            gsum1,
            attn_sink,
            out_lse1,
            head_base + Int32(16),
            gid,
            valid_hpb=16,
            has_attn_sink=has_attn_sink,
        )
        _write_epilogue_lse_pair(
            gmax2,
            gsum2,
            attn_sink,
            out_lse2,
            head_base + Int32(32),
            gid,
            valid_hpb=16,
            has_attn_sink=has_attn_sink,
        )
        _write_epilogue_lse_pair(
            gmax3,
            gsum3,
            attn_sink,
            out_lse3,
            head_base + Int32(48),
            gid,
            valid_hpb=16,
            has_attn_sink=has_attn_sink,
        )


class UnifiedPrefillMGKernel:
    def __init__(
        self,
        traits,
        layout,
        page_block_size,
        num_tiles,
        replicate_h,
        num_heads,
        q_stride,
        indices_stride0,
        output_stride,
        out_lse_stride,
        has_sink,
        topk,
        has_extra=False,
        pbs_extra=1,
        num_main_tiles=0,
        extra_topk=0,
        extra_indices_stride0=0,
        row_xor=False,
        head_offset=0,
        valid_hpb=None,
        pack_hilo_rows=False,
        swa_pipe=False,
        use_pdl=False,
        fuse_q_rope=False,
        q_angles_stride0=64,
        swa32_pipe=False,
        contig_pv=False,
        predeq_pv=False,
        direct_s7=False,
        balanced_s0=False,
        predeq_lop3=False,
        nvfp4_b2=False,
        qk_prmt=False,
        s7_coal=False,
        swa32_ksplit=False,
        swa32_interleave=False,
        idx_interleave_32=False,
        swa32_smem_hole=False,
        idx_u64_mask=False,
        persistent_cta=False,
        persistent_ctas=188,
        fuse_mxfp8_out=False,
        mxfp8_heads_per_group=0,
        inv_rope_angles_stride0=64,
    ):
        self.traits = traits
        self.layout = layout
        self.page_block_size = int(page_block_size)
        self.num_tiles = int(num_tiles)
        self.replicate_h = int(replicate_h)
        self.num_heads = int(num_heads)
        self.q_stride_row = int(q_stride[0])
        self.q_stride_head = int(q_stride[1])
        self.q_stride_dim = int(q_stride[2])
        self.indices_stride_row = int(indices_stride0)
        self.output_stride_row = int(output_stride[0])
        self.output_stride_head = int(output_stride[1])
        self.output_stride_dim = int(output_stride[2])
        self.out_lse_stride_row = int(out_lse_stride[0])
        self.out_lse_stride_head = int(out_lse_stride[1])
        self.has_sink = bool(has_sink)
        self.topk = int(topk)
        # DSV4 dual-cache (has_extra) prefill onto MG. All default to current
        # behavior apart from the shared outer-scale runtime scalar:
        # has_extra=False const_expr-elides every extra-section arm in _body,
        # row_xor=False keeps the s6_xv_nope_mg_dsv4 address arithmetic textually
        # unchanged. The union spans num_main_tiles main chunks (gathered from the
        # main cache) then ceil(extra_section_len/64) extra chunks (gathered from
        # the extra cache, page_block_size=pbs_extra).
        self.has_extra = bool(has_extra)
        self.pbs_extra = int(pbs_extra)
        self.num_main_tiles = int(num_main_tiles)
        self.extra_topk = int(extra_topk)
        self.extra_indices_stride_row = int(extra_indices_stride0)
        self.row_xor = bool(row_xor)
        self.head_offset = int(head_offset)
        self.valid_hpb = int(traits.hpb if valid_hpb is None else valid_hpb)
        self.pack_hilo_rows = bool(pack_hilo_rows)
        self.swa_pipe = bool(swa_pipe)
        self.use_pdl = bool(use_pdl)
        self.fuse_q_rope = bool(fuse_q_rope)
        self.q_angles_stride_row = int(q_angles_stride0)
        self.swa32_pipe = bool(swa32_pipe)
        self.contig_pv = bool(contig_pv)
        self.predeq_pv = bool(predeq_pv and contig_pv)
        self.direct_s7 = bool(direct_s7 and contig_pv)
        self.balanced_s0 = bool(balanced_s0)
        self.predeq_lop3 = bool(predeq_lop3 and self.predeq_pv)
        self.nvfp4_b2 = bool(nvfp4_b2 and self.predeq_pv)
        self.qk_prmt = bool(qk_prmt)
        self.s7_coal = bool(s7_coal and self.direct_s7)
        self.swa32_ksplit = bool(swa32_ksplit and self.swa32_pipe)
        self.swa32_interleave = bool(swa32_interleave and self.swa32_pipe)
        self.idx_interleave_32 = bool(idx_interleave_32 and self.contig_pv)
        self.swa32_smem_hole = bool(swa32_smem_hole and self.swa32_ksplit)
        self.idx_u64_mask = bool(
            idx_u64_mask
            and int(traits.model_type) == int(ModelType.DSV41)
            and not bool(traits.fp8_internal)
            and int(traits.bi) == 64
            and int(layout.w_head_sc_bytes) >= 24
            and int(layout.w_head_sc_off) % 8 == 0
        )
        self.persistent_cta = bool(persistent_cta)
        self.persistent_ctas = max(1, int(persistent_ctas))
        self.fuse_mxfp8_out = bool(fuse_mxfp8_out)
        self.mxfp8_heads_per_group = int(mxfp8_heads_per_group)
        self.inv_rope_angles_stride_row = int(inv_rope_angles_stride0)
        # MG head-group count (1 for heads==16, 2 for heads % 32 == 0). Derived
        # from the layout (heads_per_cta // hpb) and threaded as a compile-time
        # const so every group-1 op const_expr-elides for n_hg==1.
        self.mg_n_hg = int(layout.heads_per_cta // traits.hpb)
        self.math_threads = int(traits.math_threads)
        self.io_threads = _PREFILL_IO_THREADS
        self.block_threads = _PREFILL_BLOCK_THREADS
        self.use_persistent_dsv41 = bool(
            self.persistent_cta
            and int(traits.model_type) == int(ModelType.DSV41)
            and int(traits.compute_mode) == int(ComputeMode.BF16)
            and not bool(traits.fp8_internal)
            and self.mg_n_hg == 2
            and self.valid_hpb == 16
            and self.swa32_pipe
            and int(layout.kv_fp8_buf_bytes) < int(traits.bi) * 544
            and int(traits.d_nope) == 512
            and int(traits.d_rope) == 0
            and int(traits.d_v) == 512
            and not bool(traits.v_has_rope)
            and self.q_stride_dim == 1
            and self.q_stride_head % 8 == 0
            and self.q_stride_row % 8 == 0
            and int(layout.mbar_bytes) >= 14 * 8
        )
        # H32 register-pool policy: give the CUTLASS 4.6 DSV4 FP8 trace eight
        # more math-warp registers while returning the same amount from the IO
        # warpgroup. Keep the budget pinned to the exact topk512 specialization;
        # every other trace retains the 232/32 split.
        self.use_h32_240_24_reg_budget = bool(
            int(traits.model_type) == int(ModelType.DSV4)
            and int(traits.compute_mode) == int(ComputeMode.FP8)
            and int(traits.scale_format) == int(ScaleFormat.UE8M0_BYTE)
            and not bool(traits.fp8_rope)
            and self.num_heads == 32
            and self.mg_n_hg == 2
            and self.valid_hpb == 16
            and self.num_tiles == 8
            and self.page_block_size == 64
            and self.topk == 512
            and self.replicate_h == 1
            and self.q_stride_row == 16384
            and self.q_stride_head == 512
            and self.q_stride_dim == 1
            and self.indices_stride_row == 512
            and self.output_stride_row == 16384
            and self.output_stride_head == 512
            and self.output_stride_dim == 1
            and self.out_lse_stride_row == 32
            and self.out_lse_stride_head == 1
            and not self.has_sink
            and not self.has_extra
            and self.pbs_extra == 1
            and self.num_main_tiles == 0
            and self.extra_topk == 0
            and self.extra_indices_stride_row == 512
            and not self.row_xor
            and self.head_offset == 0
            and not self.pack_hilo_rows
        )

    @cute.jit
    def __call__(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        output: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        total_work = num_tokens * Int32(self.replicate_h)
        gx = (
            cutlass.min(total_work, Int32(self.persistent_ctas))
            if cutlass.const_expr(self.use_persistent_dsv41)
            else total_work
        )
        self.kernel(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            output,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            num_tokens,
        ).launch(
            grid=(gx, 1, 1),
            block=[self.block_threads, 1, 1],
            # This is a one-CTA/SM warp-specialized kernel.  Emit the same
            # launch bound as the native implementation so ptxas can honor the
            # IO-warp setmaxnreg.dec / math-warp setmaxnreg.inc contract instead
            # of imposing the 384-thread static ~168-register ceiling on every
            # warp.  The bound is compile-time metadata and does not affect
            # graph capture or replay state.
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_dual(
        self,
        q_all: cute.Tensor,  # (T, heads, D_QK) bf16
        kv_cache_u8: cute.Tensor,  # flat u8 MAIN cache
        indices: cute.Tensor,  # (T, topk) int32 MAIN indices
        topk_length: cute.Tensor,  # (T,) int32 per-token MAIN valid length
        attn_sink: cute.Tensor,  # (heads,) f32 (dummy 1-elem when no sink)
        output: cute.Tensor,  # (T, heads, D_V) bf16
        out_lse: cute.Tensor,  # (T, heads) f32 base-2 LSE
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,  # MAIN per-block byte stride
        extra_kv_cache_u8: cute.Tensor,  # flat u8 EXTRA cache (DSV4 dual-cache)
        extra_indices: cute.Tensor,  # (T, extra_topk) int32
        extra_topk_length: cute.Tensor,  # (T,) int32 per-token EXTRA valid length
        stride_extra_kv_block: Int64,  # EXTRA per-block byte stride
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        # DUAL-CACHE entry (DSV4 dual-cache prefill onto MG): the dispatcher selects
        # this (entry=kernel.call_dual) only when has_extra=True, so its DISTINCT
        # mangled name never collides with the single-cache __call__.
        # Launches the 14-param @cute.kernel (self.kernel_dual), which shares the
        # body via _body(has_extra=True, row_xor=self.row_xor). The extra device
        # args are appended AFTER stride_kv_block in the order:
        # extra_kv_cache_u8, extra_indices, extra_topk_length, stride_extra_kv_block.
        total_work = num_tokens * Int32(self.replicate_h)
        gx = (
            cutlass.min(total_work, Int32(self.persistent_ctas))
            if cutlass.const_expr(self.use_persistent_dsv41)
            else total_work
        )
        self.kernel_dual(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            output,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            stride_extra_kv_block,
            num_tokens,
        ).launch(
            grid=(gx, 1, 1),
            block=[self.block_threads, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_single_rope(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        output: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        q_angles: cute.Tensor,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        total_work = num_tokens * Int32(self.replicate_h)
        gx = (
            cutlass.min(total_work, Int32(self.persistent_ctas))
            if cutlass.const_expr(self.use_persistent_dsv41)
            else total_work
        )
        self.kernel_single_rope(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            output,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            q_angles,
            num_tokens,
        ).launch(
            grid=(gx, 1, 1),
            block=[self.block_threads, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_dual_rope(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        output: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        stride_extra_kv_block: Int64,
        q_angles: cute.Tensor,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        total_work = num_tokens * Int32(self.replicate_h)
        gx = (
            cutlass.min(total_work, Int32(self.persistent_ctas))
            if cutlass.const_expr(self.use_persistent_dsv41)
            else total_work
        )
        self.kernel_dual_rope(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            output,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            stride_extra_kv_block,
            q_angles,
            num_tokens,
        ).launch(
            grid=(gx, 1, 1),
            block=[self.block_threads, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_single_mxfp8(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        total_work = num_tokens * Int32(self.replicate_h)
        gx = (
            cutlass.min(total_work, Int32(self.persistent_ctas))
            if cutlass.const_expr(self.use_persistent_dsv41)
            else total_work
        )
        self.kernel_single_mxfp8(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            out_mxfp8_values,
            out_mxfp8_scale_mma,
            inv_rope_angles,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            m_tiles,
            values_stride_t,
            values_stride_g,
            num_tokens,
        ).launch(
            grid=(gx, 1, 1),
            block=[self.block_threads, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_dual_mxfp8(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        stride_extra_kv_block: Int64,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        total_work = num_tokens * Int32(self.replicate_h)
        gx = (
            cutlass.min(total_work, Int32(self.persistent_ctas))
            if cutlass.const_expr(self.use_persistent_dsv41)
            else total_work
        )
        self.kernel_dual_mxfp8(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            out_mxfp8_values,
            out_mxfp8_scale_mma,
            inv_rope_angles,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            stride_extra_kv_block,
            m_tiles,
            values_stride_t,
            values_stride_g,
            num_tokens,
        ).launch(
            grid=(gx, 1, 1),
            block=[self.block_threads, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_single_rope_mxfp8(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        q_angles: cute.Tensor,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        total_work = num_tokens * Int32(self.replicate_h)
        gx = (
            cutlass.min(total_work, Int32(self.persistent_ctas))
            if cutlass.const_expr(self.use_persistent_dsv41)
            else total_work
        )
        self.kernel_single_rope_mxfp8(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            out_mxfp8_values,
            out_mxfp8_scale_mma,
            inv_rope_angles,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            q_angles,
            m_tiles,
            values_stride_t,
            values_stride_g,
            num_tokens,
        ).launch(
            grid=(gx, 1, 1),
            block=[self.block_threads, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_dual_rope_mxfp8(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        stride_extra_kv_block: Int64,
        q_angles: cute.Tensor,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        total_work = num_tokens * Int32(self.replicate_h)
        gx = (
            cutlass.min(total_work, Int32(self.persistent_ctas))
            if cutlass.const_expr(self.use_persistent_dsv41)
            else total_work
        )
        self.kernel_dual_rope_mxfp8(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            out_mxfp8_values,
            out_mxfp8_scale_mma,
            inv_rope_angles,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            stride_extra_kv_block,
            q_angles,
            m_tiles,
            values_stride_t,
            values_stride_g,
            num_tokens,
        ).launch(
            grid=(gx, 1, 1),
            block=[self.block_threads, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        output: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        num_tokens: Int32,
    ):
        # SINGLE-CACHE @cute.kernel (10 device params): the DSV4-main /
        # DSV4-BF16 / GLM MG prefill path. Threads dummy extra args (aliased to the
        # main tensors) into the shared body with has_extra=False so the
        # extra-section code is fully const_expr-elided.
        self._body(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            output,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            kv_cache_u8,
            indices,
            topk_length,
            stride_kv_block,
            attn_sink,
            kv_cache_u8,
            kv_cache_u8,
            attn_sink,
            Int32(0),
            Int64(0),
            Int64(0),
            num_tokens,
            has_extra=False,
            row_xor=False,
            fuse_q_rope=False,
            fuse_mxfp8_out=False,
        )

    @cute.kernel
    def kernel_single_rope(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        output: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        q_angles: cute.Tensor,
        num_tokens: Int32,
    ):
        self._body(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            output,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            kv_cache_u8,
            indices,
            topk_length,
            stride_kv_block,
            q_angles,
            kv_cache_u8,
            kv_cache_u8,
            q_angles,
            Int32(0),
            Int64(0),
            Int64(0),
            num_tokens,
            has_extra=False,
            row_xor=False,
            fuse_q_rope=True,
            fuse_mxfp8_out=False,
        )

    @cute.kernel
    def kernel_dual(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        output: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        stride_extra_kv_block: Int64,
        num_tokens: Int32,
    ):
        # DUAL-CACHE @cute.kernel (14 device params): threads the real extra-section
        # args into the shared body (has_extra=True, row_xor=self.row_xor).
        self._body(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            output,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            stride_extra_kv_block,
            attn_sink,
            kv_cache_u8,
            kv_cache_u8,
            attn_sink,
            Int32(0),
            Int64(0),
            Int64(0),
            num_tokens,
            has_extra=True,
            row_xor=cutlass.const_expr(self.row_xor),
            fuse_q_rope=False,
            fuse_mxfp8_out=False,
        )

    @cute.kernel
    def kernel_dual_rope(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        output: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        stride_extra_kv_block: Int64,
        q_angles: cute.Tensor,
        num_tokens: Int32,
    ):
        self._body(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            output,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            stride_extra_kv_block,
            q_angles,
            kv_cache_u8,
            kv_cache_u8,
            q_angles,
            Int32(0),
            Int64(0),
            Int64(0),
            num_tokens,
            has_extra=True,
            row_xor=cutlass.const_expr(self.row_xor),
            fuse_q_rope=True,
            fuse_mxfp8_out=False,
        )

    @cute.kernel
    def kernel_single_mxfp8(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
        num_tokens: Int32,
    ):
        self._body(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            q_all,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            kv_cache_u8,
            indices,
            topk_length,
            stride_kv_block,
            inv_rope_angles,
            out_mxfp8_values,
            out_mxfp8_scale_mma,
            inv_rope_angles,
            m_tiles,
            values_stride_t,
            values_stride_g,
            num_tokens,
            has_extra=False,
            row_xor=False,
            fuse_q_rope=False,
            fuse_mxfp8_out=True,
        )

    @cute.kernel
    def kernel_dual_mxfp8(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        stride_extra_kv_block: Int64,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
        num_tokens: Int32,
    ):
        self._body(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            q_all,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            stride_extra_kv_block,
            inv_rope_angles,
            out_mxfp8_values,
            out_mxfp8_scale_mma,
            inv_rope_angles,
            m_tiles,
            values_stride_t,
            values_stride_g,
            num_tokens,
            has_extra=True,
            row_xor=cutlass.const_expr(self.row_xor),
            fuse_q_rope=False,
            fuse_mxfp8_out=True,
        )

    @cute.kernel
    def kernel_single_rope_mxfp8(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        q_angles: cute.Tensor,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
        num_tokens: Int32,
    ):
        self._body(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            q_all,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            kv_cache_u8,
            indices,
            topk_length,
            stride_kv_block,
            q_angles,
            out_mxfp8_values,
            out_mxfp8_scale_mma,
            inv_rope_angles,
            m_tiles,
            values_stride_t,
            values_stride_g,
            num_tokens,
            has_extra=False,
            row_xor=False,
            fuse_q_rope=True,
            fuse_mxfp8_out=True,
        )

    @cute.kernel
    def kernel_dual_rope_mxfp8(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        stride_extra_kv_block: Int64,
        q_angles: cute.Tensor,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
        num_tokens: Int32,
    ):
        self._body(
            q_all,
            kv_cache_u8,
            indices,
            topk_length,
            attn_sink,
            q_all,
            out_lse,
            sm_scale_log2,
            latent_scale,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            stride_extra_kv_block,
            q_angles,
            out_mxfp8_values,
            out_mxfp8_scale_mma,
            inv_rope_angles,
            m_tiles,
            values_stride_t,
            values_stride_g,
            num_tokens,
            has_extra=True,
            row_xor=cutlass.const_expr(self.row_xor),
            fuse_q_rope=True,
            fuse_mxfp8_out=True,
        )

    @cute.jit
    def _body_dsv41_persistent(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        output: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        stride_extra_kv_block: Int64,
        q_angles: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
        num_tokens: Int32,
        *,
        has_extra: cutlass.Constexpr = False,
        fuse_q_rope: cutlass.Constexpr = False,
        fuse_mxfp8_out: cutlass.Constexpr = False,
    ):
        """Wave 32-3E Persistent CTA DSV4.1 BF16 MG2 SWA32 kernel (0 B extra SMEM).

        Launches ``grid = min(persistent_ctas, num_tokens * replicate_h)`` CTAs
        (even ``188`` on SM120 preserves `(token, h_tile=0/1)` L2 lockstep).
        Overlaps next-token 32 KB BF16 Q TMA fetch on idle IO warps during the
        final tile's PV + S7, and overlaps next-token SWA0/1 TMA fetch during S7
        whenever ``fuse_mxfp8_out and direct_s7`` leaves ``kv_fp8`` dead in S7.
        All 13 mbarriers use exact 1-to-1 monotonic phase bitmasks (1 register
        each in IO & Math) so arbitrary partial/empty rows never deadlock or race.
        """
        t = self.traits
        L = self.layout
        tid = Int32(cute.arch.thread_idx()[0])
        lane = cute.arch.lane_idx()
        warp_id = tid >> Int32(5)
        block_x_u, _, _ = cute.arch.block_idx()
        grid_x_u, _, _ = cute.arch.grid_dim()
        block_x = Int32(block_x_u)
        grid_x = Int32(grid_x_u)
        rep_h = Int32(self.replicate_h)
        total_work = num_tokens * rep_h

        smem = cutlass_utils.SmemAllocator()
        SharedStorage = get_prefill_mg_shared_storage_cls(t, 2)
        st = smem.allocate(SharedStorage)

        q_nope_bf16_addr = shared_ptr_to_u32(st.q_nope_bf16.data_ptr())
        q_nope_bf16_g0 = q_nope_bf16_addr
        q_nope_bf16_g1 = q_nope_bf16_addr + Int32(L.q_nope_bf16_group_bytes)
        kv_fp8_addr = shared_ptr_to_u32(st.kv_fp8.data_ptr())
        reduce_addr = shared_ptr_to_u32(st.reduce.data_ptr())
        reduce_g0 = reduce_addr
        reduce_g1 = reduce_addr + Int32(L.reduce_group_bytes)
        idx_mask_base = shared_ptr_to_u32(st.w_head_sc.data_ptr())
        w_fp8_addr = shared_ptr_to_u32(st.w_fp8.data_ptr())
        sm_p_g0 = w_fp8_addr
        sm_p_g1 = w_fp8_addr + Int32(L.sm_p_full_stride * t.hpb * 2)
        mbar_base = st.mbar.data_ptr()

        dsv41_contig_pv = cutlass.const_expr(
            t.n_v_chunks == 8
            and t.nt_per_warp_xv == 1
            and t.d_v == 512
            and self.contig_pv
        )
        dsv41_predeq_pv = cutlass.const_expr(dsv41_contig_pv and self.predeq_pv)
        dsv41_predeq_lop3 = cutlass.const_expr(dsv41_predeq_pv and self.predeq_lop3)
        dsv41_nvfp4_b2 = cutlass.const_expr(dsv41_predeq_pv and self.nvfp4_b2)
        dsv41_qk_prmt = cutlass.const_expr(self.qk_prmt)
        dsv41_direct_s7 = cutlass.const_expr(dsv41_contig_pv and self.direct_s7)
        dsv41_s7_coal = cutlass.const_expr(dsv41_direct_s7 and self.s7_coal)
        dsv41_swa32_ksplit = cutlass.const_expr(self.swa32_ksplit)
        dsv41_swa32_interleave = cutlass.const_expr(self.swa32_interleave)
        dsv41_idx_interleave_32 = cutlass.const_expr(
            dsv41_contig_pv and self.idx_interleave_32
        )
        dsv41_swa32_smem_hole = cutlass.const_expr(
            dsv41_swa32_ksplit and self.swa32_smem_hole
        )
        dsv41_idx_u64_mask = cutlass.const_expr(self.idx_u64_mask)
        early_kv_release = cutlass.const_expr(bool(fuse_mxfp8_out) and dsv41_direct_s7)

        idx_arrive_count = (min(int(t.bi), int(self.io_threads)) + 31) // 32
        if tid == Int32(0):
            # [0..1]: SWA32 full (1 IO warp leader)
            for s in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(mbar_base + Int32(s), Int32(1))
            # [2..4]: Indexed NVFP4 3-stage full (2 IO warp leaders)
            # [5..7]: Indexed NVFP4 3-stage empty (math_threads)
            for s in cutlass.range_constexpr(3):
                cute.arch.mbarrier_init(
                    mbar_base + Int32(2 + s), Int32(idx_arrive_count)
                )
                cute.arch.mbarrier_init(
                    mbar_base + Int32(5 + s), Int32(self.math_threads)
                )
            # [8..9]: SWA32 2-stage empty (math_threads)
            for s in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(
                    mbar_base + Int32(8 + s), Int32(self.math_threads)
                )
            # [10]: Q full (1 IO warp leader), [11]: Q empty (math_threads),
            # [12]: KV item empty (math_threads)
            cute.arch.mbarrier_init(mbar_base + Int32(10), Int32(1))
            cute.arch.mbarrier_init(mbar_base + Int32(11), Int32(self.math_threads))
            cute.arch.mbarrier_init(mbar_base + Int32(12), Int32(self.math_threads))
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        idx_empty_bar = mbar_base + Int32(5)
        swa_empty_bar = mbar_base + Int32(8)
        q_full_bar = mbar_base + Int32(10)
        q_empty_bar = mbar_base + Int32(11)
        kv_item_empty_bar = mbar_base + Int32(12)

        idx_slot_bytes = Int32(t.bi * 304)
        swa32_buf_bytes = Int32(_DSV41_SWA32_BUF_BYTES)
        swa32_mask_base = kv_fp8_addr + Int32(_DSV41_SWA32_VALID_MASK_OFF)

        is_io = warp_id >= Int32(self.math_threads // 32)
        if is_io:
            cute.arch.setmaxregister_decrease(_IO_REGS)
            io_lane = tid - Int32(self.math_threads)
            io_phase = Uint32(0)
            work_idx = block_x
            is_first_item = Boolean(True)
            while work_idx < total_work:
                token_idx = work_idx // rep_h
                h_tile = work_idx - token_idx * rep_h
                head_base = Int32(self.head_offset) + h_tile * Int32(L.heads_per_cta)

                section_len = cute.arch.make_warp_uniform(Int32(topk_length[token_idx]))
                if section_len < Int32(0):
                    section_len = Int32(0)
                if section_len > Int32(self.topk):
                    section_len = Int32(self.topk)
                swa_sub_tiles = (section_len + Int32(31)) // Int32(32)
                is_empty_row = section_len == Int32(0)
                if cutlass.const_expr(has_extra):
                    extra_section_len = cute.arch.make_warp_uniform(
                        Int32(extra_topk_length[token_idx])
                    )
                    if extra_section_len < Int32(0):
                        extra_section_len = Int32(0)
                    if extra_section_len > Int32(self.extra_topk):
                        extra_section_len = Int32(self.extra_topk)
                    is_empty_row = is_empty_row & (extra_section_len == Int32(0))
                    num_extra_tiles = cute.arch.make_warp_uniform(
                        (extra_section_len + Int32(_CAND_WINDOW - 1))
                        // Int32(_CAND_WINDOW)
                    )
                else:
                    extra_section_len = Int32(0)
                    num_extra_tiles = Int32(0)

                q_token = cute.make_tensor(
                    q_all.iterator + token_idx.to(Int64) * Int64(self.q_stride_row),
                    cute.make_layout(
                        (self.num_heads, 512),
                        stride=(self.q_stride_head, self.q_stride_dim),
                    ),
                )
                topk_row = cute.make_tensor(
                    indices.iterator
                    + token_idx.to(Int64) * Int64(self.indices_stride_row),
                    cute.make_layout(self.topk),
                )
                if cutlass.const_expr(has_extra):
                    extra_row = cute.make_tensor(
                        extra_indices.iterator
                        + token_idx.to(Int64) * Int64(self.extra_indices_stride_row),
                        cute.make_layout(self.extra_topk),
                    )
                else:
                    extra_row = topk_row

                # Overlap next-item 32 KB BF16 Q fetch with prior item's final PV + S7.
                if not is_first_item:
                    p_qe = Int32((io_phase >> Uint32(11)) & Uint32(1))
                    cute.arch.mbarrier_wait(q_empty_bar, phase=p_qe)
                    io_phase = io_phase ^ (Uint32(1) << Uint32(11))
                if not is_empty_row:
                    io_issue_q_bf16_tma(
                        q_token,
                        q_nope_bf16_g0,
                        q_nope_bf16_g1,
                        q_full_bar,
                        head_base,
                        io_lane,
                        q_stride_head=self.q_stride_head,
                        q_nope_bf16_stride=L.q_nope_bf16_stride,
                    )

                # Wait for prior item's KV reads to finish (before prior S7 when direct_s7)
                # so SWA0/1 TMA fetch overlaps with prior item's S7 epilogue.
                if not is_first_item:
                    p_kve = Int32((io_phase >> Uint32(12)) & Uint32(1))
                    cute.arch.mbarrier_wait(kv_item_empty_bar, phase=p_kve)
                    io_phase = io_phase ^ (Uint32(1) << Uint32(12))

                idx_phys_offset = Int32(2) if (swa_sub_tiles > Int32(0)) else Int32(0)

                if swa_sub_tiles > Int32(0):
                    g_end_s0 = Int32(32)
                    if g_end_s0 > section_len:
                        g_end_s0 = section_len
                    io_issue_gather_dsv41_swa32(
                        kv_cache_u8,
                        topk_row,
                        kv_fp8_addr,
                        swa32_mask_base,
                        mbar_base,
                        Int32(0),
                        g_end_s0,
                        Int32(self.page_block_size),
                        stride_kv_block,
                        io_lane,
                        coherent_loads=self.use_pdl,
                    )
                    if swa_sub_tiles > Int32(1):
                        g_end_s1 = Int32(64)
                        if g_end_s1 > section_len:
                            g_end_s1 = section_len
                        io_issue_gather_dsv41_swa32(
                            kv_cache_u8,
                            topk_row,
                            kv_fp8_addr + swa32_buf_bytes,
                            swa32_mask_base + Int32(4),
                            mbar_base + Int32(1),
                            Int32(32),
                            g_end_s1,
                            Int32(self.page_block_size),
                            stride_kv_block,
                            io_lane,
                            coherent_loads=self.use_pdl,
                        )
                    if swa_sub_tiles > Int32(2):
                        for lc_io_s32 in cutlass.range(
                            swa_sub_tiles - Int32(2), unroll=1
                        ):
                            done_s = Int32(lc_io_s32)
                            b_s = done_s & Int32(1)
                            bit_s = (Int32(8) + b_s).to(Uint32)
                            p_s = Int32((io_phase >> bit_s) & Uint32(1))
                            cute.arch.mbarrier_wait(swa_empty_bar + b_s, phase=p_s)
                            io_phase = io_phase ^ (Uint32(1) << bit_s)
                            next_s = done_s + Int32(2)
                            g_start_s = next_s * Int32(32)
                            g_end_s = g_start_s + Int32(32)
                            if g_end_s > section_len:
                                g_end_s = section_len
                            io_issue_gather_dsv41_swa32(
                                kv_cache_u8,
                                topk_row,
                                kv_fp8_addr + b_s * swa32_buf_bytes,
                                swa32_mask_base + b_s * Int32(4),
                                mbar_base + b_s,
                                g_start_s,
                                g_end_s,
                                Int32(self.page_block_size),
                                stride_kv_block,
                                io_lane,
                                coherent_loads=self.use_pdl,
                            )
                    if cutlass.const_expr(has_extra):
                        if num_extra_tiles > Int32(0):
                            g_end_i0 = Int32(_CAND_WINDOW)
                            if g_end_i0 > extra_section_len:
                                g_end_i0 = extra_section_len
                            io_issue_gather_glm_mg(
                                extra_kv_cache_u8,
                                extra_row,
                                kv_fp8_addr + Int32(2) * idx_slot_bytes,
                                mbar_base + Int32(2),
                                Int32(0),
                                g_end_i0,
                                Int32(self.pbs_extra),
                                stride_extra_kv_block,
                                io_lane,
                                bi=t.bi,
                                kv_smem_stride=304,
                                io_threads=self.io_threads,
                                scale_format=t.scale_format,
                                fp8_rope=False,
                                has_rope=False,
                                dsv41=True,
                                dsv41_swa=False,
                                dsv41_fp8=False,
                                coherent_loads=self.use_pdl,
                                valid_mask_dst_addr=idx_mask_base + Int32(16),
                                use_u64_valid_mask=dsv41_idx_u64_mask,
                            )
                            if num_extra_tiles > Int32(1):
                                last_s = swa_sub_tiles - Int32(1)
                                b_last = last_s & Int32(1)
                                bit_last = (Int32(8) + b_last).to(Uint32)
                                p_last = Int32((io_phase >> bit_last) & Uint32(1))
                                cute.arch.mbarrier_wait(
                                    swa_empty_bar + b_last, phase=p_last
                                )
                                io_phase = io_phase ^ (Uint32(1) << bit_last)
                                if swa_sub_tiles > Int32(1):
                                    prev_s = swa_sub_tiles - Int32(2)
                                    b_prev = prev_s & Int32(1)
                                    bit_prev = (Int32(8) + b_prev).to(Uint32)
                                    p_prev = Int32((io_phase >> bit_prev) & Uint32(1))
                                    cute.arch.mbarrier_wait(
                                        swa_empty_bar + b_prev, phase=p_prev
                                    )
                                    io_phase = io_phase ^ (Uint32(1) << bit_prev)

                if cutlass.const_expr(has_extra):
                    if num_extra_tiles > Int32(0):
                        if swa_sub_tiles == Int32(0):
                            g_end_i0 = Int32(_CAND_WINDOW)
                            if g_end_i0 > extra_section_len:
                                g_end_i0 = extra_section_len
                            io_issue_gather_glm_mg(
                                extra_kv_cache_u8,
                                extra_row,
                                kv_fp8_addr,
                                mbar_base + Int32(2),
                                Int32(0),
                                g_end_i0,
                                Int32(self.pbs_extra),
                                stride_extra_kv_block,
                                io_lane,
                                bi=t.bi,
                                kv_smem_stride=304,
                                io_threads=self.io_threads,
                                scale_format=t.scale_format,
                                fp8_rope=False,
                                has_rope=False,
                                dsv41=True,
                                dsv41_swa=False,
                                dsv41_fp8=False,
                                coherent_loads=self.use_pdl,
                                valid_mask_dst_addr=idx_mask_base,
                                use_u64_valid_mask=dsv41_idx_u64_mask,
                            )
                        if num_extra_tiles > Int32(1):
                            phys1 = Int32(1) + idx_phys_offset
                            if phys1 >= Int32(3):
                                phys1 = phys1 - Int32(3)
                            g_start_i1 = Int32(_CAND_WINDOW)
                            g_end_i1 = g_start_i1 + Int32(_CAND_WINDOW)
                            if g_end_i1 > extra_section_len:
                                g_end_i1 = extra_section_len
                            io_issue_gather_glm_mg(
                                extra_kv_cache_u8,
                                extra_row,
                                kv_fp8_addr + phys1 * idx_slot_bytes,
                                mbar_base + Int32(3),
                                g_start_i1,
                                g_end_i1,
                                Int32(self.pbs_extra),
                                stride_extra_kv_block,
                                io_lane,
                                bi=t.bi,
                                kv_smem_stride=304,
                                io_threads=self.io_threads,
                                scale_format=t.scale_format,
                                fp8_rope=False,
                                has_rope=False,
                                dsv41=True,
                                dsv41_swa=False,
                                dsv41_fp8=False,
                                coherent_loads=self.use_pdl,
                                valid_mask_dst_addr=idx_mask_base + phys1 * Int32(8),
                                use_u64_valid_mask=dsv41_idx_u64_mask,
                            )
                        if num_extra_tiles > Int32(2):
                            phys2 = Int32(2) + idx_phys_offset
                            if phys2 >= Int32(3):
                                phys2 = phys2 - Int32(3)
                            g_start_i2 = Int32(2 * _CAND_WINDOW)
                            g_end_i2 = g_start_i2 + Int32(_CAND_WINDOW)
                            if g_end_i2 > extra_section_len:
                                g_end_i2 = extra_section_len
                            io_issue_gather_glm_mg(
                                extra_kv_cache_u8,
                                extra_row,
                                kv_fp8_addr + phys2 * idx_slot_bytes,
                                mbar_base + Int32(4),
                                g_start_i2,
                                g_end_i2,
                                Int32(self.pbs_extra),
                                stride_extra_kv_block,
                                io_lane,
                                bi=t.bi,
                                kv_smem_stride=304,
                                io_threads=self.io_threads,
                                scale_format=t.scale_format,
                                fp8_rope=False,
                                has_rope=False,
                                dsv41=True,
                                dsv41_swa=False,
                                dsv41_fp8=False,
                                coherent_loads=self.use_pdl,
                                valid_mask_dst_addr=idx_mask_base + phys2 * Int32(8),
                                use_u64_valid_mask=dsv41_idx_u64_mask,
                            )
                        if num_extra_tiles > Int32(3):
                            io_slot = Int32(0)
                            for lc_io_idx_rem in cutlass.range(
                                num_extra_tiles - Int32(3), unroll=1
                            ):
                                bit_ie = (Int32(5) + io_slot).to(Uint32)
                                p_ie = Int32((io_phase >> bit_ie) & Uint32(1))
                                cute.arch.mbarrier_wait(
                                    idx_empty_bar + io_slot, phase=p_ie
                                )
                                io_phase = io_phase ^ (Uint32(1) << bit_ie)
                                next_cis = Int32(lc_io_idx_rem) + Int32(3)
                                phys_s = io_slot + idx_phys_offset
                                if phys_s >= Int32(3):
                                    phys_s = phys_s - Int32(3)
                                g_start = next_cis * Int32(_CAND_WINDOW)
                                g_end = g_start + Int32(_CAND_WINDOW)
                                if g_end > extra_section_len:
                                    g_end = extra_section_len
                                io_issue_gather_glm_mg(
                                    extra_kv_cache_u8,
                                    extra_row,
                                    kv_fp8_addr + phys_s * idx_slot_bytes,
                                    mbar_base + Int32(2) + io_slot,
                                    g_start,
                                    g_end,
                                    Int32(self.pbs_extra),
                                    stride_extra_kv_block,
                                    io_lane,
                                    bi=t.bi,
                                    kv_smem_stride=304,
                                    io_threads=self.io_threads,
                                    scale_format=t.scale_format,
                                    fp8_rope=False,
                                    has_rope=False,
                                    dsv41=True,
                                    dsv41_swa=False,
                                    dsv41_fp8=False,
                                    coherent_loads=self.use_pdl,
                                    valid_mask_dst_addr=idx_mask_base
                                    + phys_s * Int32(8),
                                    use_u64_valid_mask=dsv41_idx_u64_mask,
                                )
                                io_slot = io_slot + Int32(1)
                                if io_slot == Int32(3):
                                    io_slot = Int32(0)

                is_first_item = Boolean(False)
                work_idx = work_idx + grid_x
        else:
            cute.arch.setmaxregister_increase(_MATH_REGS)
            n_acc_tiles = cutlass.const_expr(t.n_v_chunks * t.nt_per_warp_xv)
            warp_first_cand = warp_id * Int32(8)
            acc0_frag = cute.make_rmem_tensor(n_acc_tiles * 4, Float32)
            acc1_frag = cute.make_rmem_tensor(n_acc_tiles * 4, Float32)
            qk0_frag = cute.make_rmem_tensor(4, Float32)
            qk1_frag = cute.make_rmem_tensor(4, Float32)
            gsum0_frag = cute.make_rmem_tensor(2, Float32)
            gsum1_frag = cute.make_rmem_tensor(2, Float32)
            gmax0_frag = cute.make_rmem_tensor(2, Float32)
            gmax1_frag = cute.make_rmem_tensor(2, Float32)

            math_phase = Uint32(0)
            work_idx = block_x
            while work_idx < total_work:
                has_next_work = (work_idx + grid_x) < total_work
                token_idx = work_idx // rep_h
                h_tile = work_idx - token_idx * rep_h
                head_base = Int32(self.head_offset) + h_tile * Int32(L.heads_per_cta)

                section_len = cute.arch.make_warp_uniform(Int32(topk_length[token_idx]))
                if section_len < Int32(0):
                    section_len = Int32(0)
                if section_len > Int32(self.topk):
                    section_len = Int32(self.topk)
                swa_sub_tiles = (section_len + Int32(31)) // Int32(32)
                is_empty_row = section_len == Int32(0)
                if cutlass.const_expr(has_extra):
                    extra_section_len = cute.arch.make_warp_uniform(
                        Int32(extra_topk_length[token_idx])
                    )
                    if extra_section_len < Int32(0):
                        extra_section_len = Int32(0)
                    if extra_section_len > Int32(self.extra_topk):
                        extra_section_len = Int32(self.extra_topk)
                    is_empty_row = is_empty_row & (extra_section_len == Int32(0))
                    num_extra_tiles = cute.arch.make_warp_uniform(
                        (extra_section_len + Int32(_CAND_WINDOW - 1))
                        // Int32(_CAND_WINDOW)
                    )
                else:
                    extra_section_len = Int32(0)
                    num_extra_tiles = Int32(0)

                if cutlass.const_expr(fuse_q_rope):
                    q_angles_row = cute.make_tensor(
                        q_angles.iterator
                        + token_idx.to(Int64) * Int64(self.q_angles_stride_row),
                        cute.make_layout(64),
                    )
                else:
                    q_angles_row = None
                if cutlass.const_expr(fuse_mxfp8_out):
                    inv_rope_angles_row = cute.make_tensor(
                        inv_rope_angles.iterator
                        + token_idx.to(Int64) * Int64(self.inv_rope_angles_stride_row),
                        cute.make_layout(64),
                    )
                else:
                    inv_rope_angles_row = None

                out_lse0 = cute.make_tensor(
                    out_lse.iterator
                    + token_idx.to(Int64) * Int64(self.out_lse_stride_row)
                    + head_base.to(Int64) * Int64(self.out_lse_stride_head),
                    cute.make_layout((16,), stride=(self.out_lse_stride_head,)),
                )
                out_lse1 = cute.make_tensor(
                    out_lse.iterator
                    + token_idx.to(Int64) * Int64(self.out_lse_stride_row)
                    + (head_base + Int32(16)).to(Int64)
                    * Int64(self.out_lse_stride_head),
                    cute.make_layout((16,), stride=(self.out_lse_stride_head,)),
                )

                if is_empty_row:
                    if has_next_work:
                        cute.arch.fence_view_async_shared()
                        cute.arch.mbarrier_arrive(q_empty_bar)
                        cute.arch.mbarrier_arrive(kv_item_empty_bar)
                    if cutlass.const_expr(self.use_pdl):
                        if not has_next_work:
                            cute.arch.griddepcontrol_launch_dependents()
                    s7_empty_row_zero_store_mg(
                        output,
                        out_mxfp8_values,
                        out_mxfp8_scale_mma,
                        out_lse0,
                        out_lse1,
                        attn_sink,
                        token_idx,
                        head_base,
                        m_tiles,
                        values_stride_t,
                        values_stride_g,
                        warp_id,
                        lane,
                        n_hg=2,
                        valid_hpb=16,
                        d_v=512,
                        output_stride_row=self.output_stride_row,
                        output_stride_head=self.output_stride_head,
                        output_stride_dim=self.output_stride_dim,
                        num_threads=self.math_threads,
                        has_attn_sink=self.has_sink,
                        fuse_mxfp8_out=fuse_mxfp8_out,
                        heads_per_group=self.mxfp8_heads_per_group,
                    )
                else:
                    for k in cutlass.range_constexpr(n_acc_tiles * 4):
                        acc0_frag[k] = Float32(0.0)
                        acc1_frag[k] = Float32(0.0)
                    gsum0_frag[0] = Float32(0.0)
                    gsum0_frag[1] = Float32(0.0)
                    gsum1_frag[0] = Float32(0.0)
                    gsum1_frag[1] = Float32(0.0)
                    gmax0_frag[0] = Float32(-1e30)
                    gmax0_frag[1] = Float32(-1e30)
                    gmax1_frag[0] = Float32(-1e30)
                    gmax1_frag[1] = Float32(-1e30)

                    # Wait for TMA-fetched 32 KB BF16 Q (0 us wait on iter >= 1!).
                    p_qf = Int32((math_phase >> Uint32(10)) & Uint32(1))
                    cute.arch.mbarrier_wait(q_full_bar, phase=p_qf)
                    math_phase = math_phase ^ (Uint32(1) << Uint32(10))
                    if cutlass.const_expr(fuse_q_rope):
                        _apply_inplace_q_rope_dsv41_mg2(
                            q_nope_bf16_g0,
                            q_nope_bf16_g1,
                            q_angles_row,
                            tid,
                            q_nope_bf16_stride=L.q_nope_bf16_stride,
                            num_threads=self.math_threads,
                            barrier_id=2,
                            coherent_angles=self.use_pdl,
                        )

                    idx_phys_offset = (
                        Int32(2) if (swa_sub_tiles > Int32(0)) else Int32(0)
                    )
                    io_needs_swa_drain = (
                        num_extra_tiles > Int32(1)
                        if cutlass.const_expr(has_extra)
                        else Boolean(False)
                    )
                    has_extra_active = (
                        num_extra_tiles > Int32(0)
                        if cutlass.const_expr(has_extra)
                        else Boolean(False)
                    )
                    idx0_prefetched = Boolean(False)
                    valid_ballot_idx0 = Int32(0)

                    # ---- SWA32 sub-tiles ----
                    if swa_sub_tiles > Int32(0):
                        if cutlass.const_expr(dsv41_swa32_smem_hole):
                            swa32_ksplit_hole = kv_fp8_addr + Int32(
                                _DSV41_SWA32_KSPLIT_HOLE_OFF
                            )
                            p_sf0 = Int32(math_phase & Uint32(1))
                            cute.arch.mbarrier_wait(mbar_base, phase=p_sf0)
                            math_phase = math_phase ^ Uint32(1)
                            valid_mask_cur = ld_shared_u32(swa32_mask_base)
                            has_live_swa = valid_mask_cur != Uint32(0)
                            is_first_live = Boolean(True)
                            is_only_s32 = swa_sub_tiles == Int32(1)
                            release_q_s0 = (
                                has_next_work
                                & is_only_s32
                                & (not has_extra_active)
                            )
                            if has_live_swa:
                                q00, q01, q02, q03, warp_mask_cur = (
                                    s1_qk_dsv41_swa32_mg2(
                                        q_nope_bf16_g0,
                                        q_nope_bf16_g1,
                                        kv_fp8_addr,
                                        valid_mask_cur,
                                        warp_id,
                                        lane,
                                        q_nope_bf16_stride=L.q_nope_bf16_stride,
                                        qk_prmt=dsv41_qk_prmt,
                                        ksplit=True,
                                        scratch_addr=swa32_ksplit_hole,
                                        need_pre_bar=Boolean(False),
                                        math_threads=self.math_threads,
                                    )
                                )
                                qk0_frag[0], qk0_frag[1], qk0_frag[2], qk0_frag[3] = (
                                    q00,
                                    q01,
                                    q02,
                                    q03,
                                )
                                if release_q_s0:
                                    cute.arch.fence_view_async_shared()
                                    cute.arch.mbarrier_arrive(q_empty_bar)
                                s3_and_s4_max_dsv41_swa32_mg2(
                                    qk0_frag,
                                    warp_mask_cur,
                                    sm_scale_log2,
                                    reduce_addr,
                                    warp_id,
                                    lane,
                                    hpb=t.hpb,
                                    reduce_group_bytes=L.reduce_group_bytes,
                                    math_threads=self.math_threads,
                                )
                            else:
                                if release_q_s0:
                                    cute.arch.fence_view_async_shared()
                                    cute.arch.mbarrier_arrive(q_empty_bar)
                                if (Int32(2) < swa_sub_tiles) | io_needs_swa_drain:
                                    cute.arch.fence_view_async_shared()
                                    cute.arch.mbarrier_arrive(swa_empty_bar)

                            if swa_sub_tiles > Int32(1):
                                for lc_s32 in cutlass.range(
                                    swa_sub_tiles - Int32(1), unroll=1
                                ):
                                    cur_s = Int32(lc_s32)
                                    cur_buf = cur_s & Int32(1)
                                    nxt_s = cur_s + Int32(1)
                                    nxt_buf = nxt_s & Int32(1)
                                    is_last_nxt = (nxt_s + Int32(1)) == swa_sub_tiles
                                    release_q_nxt = (
                                        has_next_work
                                        & is_last_nxt
                                        & (not has_extra_active)
                                    )
                                    rel_cur_buf = (
                                        cur_s + Int32(2) < swa_sub_tiles
                                    ) | io_needs_swa_drain
                                    rel_nxt_buf = (
                                        nxt_s + Int32(2) < swa_sub_tiles
                                    ) | io_needs_swa_drain
                                    if has_live_swa:
                                        s4_exp_rescale_pack_dsv41_swa32_mg2(
                                            qk0_frag,
                                            acc0_frag,
                                            acc1_frag,
                                            gsum0_frag,
                                            gsum1_frag,
                                            gmax0_frag,
                                            gmax1_frag,
                                            reduce_addr,
                                            w_fp8_addr,
                                            warp_id,
                                            lane,
                                            hpb=t.hpb,
                                            n_acc_tiles=n_acc_tiles,
                                            sm_p_full_stride=L.sm_p_full_stride,
                                            reduce_group_bytes=L.reduce_group_bytes,
                                            math_threads=self.math_threads,
                                            skip_rescale=is_first_live,
                                        )
                                        is_first_live = Boolean(False)
                                    bit_sf = nxt_buf.to(Uint32)
                                    p_sf = Int32((math_phase >> bit_sf) & Uint32(1))
                                    cute.arch.mbarrier_wait(
                                        mbar_base + nxt_buf, phase=p_sf
                                    )
                                    math_phase = math_phase ^ (Uint32(1) << bit_sf)
                                    valid_mask_nxt = ld_shared_u32(
                                        swa32_mask_base + nxt_buf * Int32(4)
                                    )
                                    if has_live_swa:
                                        if valid_mask_nxt != Uint32(0):
                                            warp_mask_nxt = (
                                                s6_s1_pv_qk_interleaved_swa32_mg2(
                                                    acc0_frag,
                                                    acc1_frag,
                                                    qk0_frag,
                                                    sm_p_g0,
                                                    sm_p_g1,
                                                    q_nope_bf16_g0,
                                                    q_nope_bf16_g1,
                                                    kv_fp8_addr
                                                    + cur_buf * swa32_buf_bytes,
                                                    valid_mask_cur,
                                                    kv_fp8_addr
                                                    + nxt_buf * swa32_buf_bytes,
                                                    valid_mask_nxt,
                                                    swa32_ksplit_hole,
                                                    warp_id,
                                                    lane,
                                                    n_v_chunks=t.n_v_chunks,
                                                    quant_tile=t.quant_tile,
                                                    nt_per_warp_xv=t.nt_per_warp_xv,
                                                    n_acc_tiles=n_acc_tiles,
                                                    bi=t.bi,
                                                    q_nope_bf16_stride=L.q_nope_bf16_stride,
                                                    sm_p_stride=L.sm_p_full_stride,
                                                    math_threads=self.math_threads,
                                                    contig_pv=dsv41_contig_pv,
                                                    predeq_pv=dsv41_predeq_pv,
                                                    qk_prmt=dsv41_qk_prmt,
                                                )
                                            )
                                            if release_q_nxt:
                                                cute.arch.fence_view_async_shared()
                                                cute.arch.mbarrier_arrive(q_empty_bar)
                                            if rel_cur_buf:
                                                cute.arch.fence_view_async_shared()
                                                cute.arch.mbarrier_arrive(
                                                    swa_empty_bar + cur_buf
                                                )
                                            s3_and_s4_max_dsv41_swa32_mg2(
                                                qk0_frag,
                                                warp_mask_nxt,
                                                sm_scale_log2,
                                                reduce_addr,
                                                warp_id,
                                                lane,
                                                hpb=t.hpb,
                                                reduce_group_bytes=L.reduce_group_bytes,
                                                math_threads=self.math_threads,
                                            )
                                            valid_mask_cur = valid_mask_nxt
                                        else:
                                            acc0_dr = [
                                                [
                                                    acc0_frag[at * 4 + 0],
                                                    acc0_frag[at * 4 + 1],
                                                    acc0_frag[at * 4 + 2],
                                                    acc0_frag[at * 4 + 3],
                                                ]
                                                for at in range(n_acc_tiles)
                                            ]
                                            acc1_dr = [
                                                [
                                                    acc1_frag[at * 4 + 0],
                                                    acc1_frag[at * 4 + 1],
                                                    acc1_frag[at * 4 + 2],
                                                    acc1_frag[at * 4 + 3],
                                                ]
                                                for at in range(n_acc_tiles)
                                            ]
                                            acc0_dr, acc1_dr = s6_xv_dsv41_source_mg2(
                                                acc0_dr,
                                                acc1_dr,
                                                sm_p_g0,
                                                sm_p_g1,
                                                kv_fp8_addr
                                                + cur_buf * swa32_buf_bytes,
                                                warp_id,
                                                lane,
                                                n_v_chunks=t.n_v_chunks,
                                                v_chunk=t.quant_tile,
                                                bi=t.bi,
                                                n_warps=8,
                                                nt_per_warp_xv=t.nt_per_warp_xv,
                                                sm_p_stride=L.sm_p_full_stride,
                                                swa=True,
                                                n_hg=2,
                                                ks_start=0,
                                                ks_end=2,
                                                use_swa_valid_mask=True,
                                                swa_valid_mask=valid_mask_cur,
                                                contig_pv=dsv41_contig_pv,
                                                predeq_pv=dsv41_predeq_pv,
                                            )
                                            for at in cutlass.range_constexpr(
                                                n_acc_tiles
                                            ):
                                                acc0_frag[at * 4 + 0] = acc0_dr[at][0]
                                                acc0_frag[at * 4 + 1] = acc0_dr[at][1]
                                                acc0_frag[at * 4 + 2] = acc0_dr[at][2]
                                                acc0_frag[at * 4 + 3] = acc0_dr[at][3]
                                                acc1_frag[at * 4 + 0] = acc1_dr[at][0]
                                                acc1_frag[at * 4 + 1] = acc1_dr[at][1]
                                                acc1_frag[at * 4 + 2] = acc1_dr[at][2]
                                                acc1_frag[at * 4 + 3] = acc1_dr[at][3]
                                            if release_q_nxt:
                                                cute.arch.fence_view_async_shared()
                                                cute.arch.mbarrier_arrive(q_empty_bar)
                                            if rel_cur_buf:
                                                cute.arch.fence_view_async_shared()
                                                cute.arch.mbarrier_arrive(
                                                    swa_empty_bar + cur_buf
                                                )
                                            if rel_nxt_buf:
                                                cute.arch.fence_view_async_shared()
                                                cute.arch.mbarrier_arrive(
                                                    swa_empty_bar + nxt_buf
                                                )
                                            has_live_swa = Boolean(False)
                                    else:
                                        if valid_mask_nxt != Uint32(0):
                                            q00, q01, q02, q03, warp_mask_nxt = (
                                                s1_qk_dsv41_swa32_mg2(
                                                    q_nope_bf16_g0,
                                                    q_nope_bf16_g1,
                                                    kv_fp8_addr
                                                    + nxt_buf * swa32_buf_bytes,
                                                    valid_mask_nxt,
                                                    warp_id,
                                                    lane,
                                                    q_nope_bf16_stride=L.q_nope_bf16_stride,
                                                    qk_prmt=dsv41_qk_prmt,
                                                    ksplit=True,
                                                    scratch_addr=swa32_ksplit_hole,
                                                    need_pre_bar=Boolean(False),
                                                    math_threads=self.math_threads,
                                                )
                                            )
                                            (
                                                qk0_frag[0],
                                                qk0_frag[1],
                                                qk0_frag[2],
                                                qk0_frag[3],
                                            ) = (q00, q01, q02, q03)
                                            if release_q_nxt:
                                                cute.arch.fence_view_async_shared()
                                                cute.arch.mbarrier_arrive(q_empty_bar)
                                            s3_and_s4_max_dsv41_swa32_mg2(
                                                qk0_frag,
                                                warp_mask_nxt,
                                                sm_scale_log2,
                                                reduce_addr,
                                                warp_id,
                                                lane,
                                                hpb=t.hpb,
                                                reduce_group_bytes=L.reduce_group_bytes,
                                                math_threads=self.math_threads,
                                            )
                                            valid_mask_cur = valid_mask_nxt
                                            has_live_swa = Boolean(True)
                                        else:
                                            if release_q_nxt:
                                                cute.arch.fence_view_async_shared()
                                                cute.arch.mbarrier_arrive(q_empty_bar)
                                            if rel_nxt_buf:
                                                cute.arch.fence_view_async_shared()
                                                cute.arch.mbarrier_arrive(
                                                    swa_empty_bar + nxt_buf
                                                )

                            if has_live_swa:
                                last_s = swa_sub_tiles - Int32(1)
                                last_buf = last_s & Int32(1)
                                s4_exp_rescale_pack_dsv41_swa32_mg2(
                                    qk0_frag,
                                    acc0_frag,
                                    acc1_frag,
                                    gsum0_frag,
                                    gsum1_frag,
                                    gmax0_frag,
                                    gmax1_frag,
                                    reduce_addr,
                                    w_fp8_addr,
                                    warp_id,
                                    lane,
                                    hpb=t.hpb,
                                    n_acc_tiles=n_acc_tiles,
                                    sm_p_full_stride=L.sm_p_full_stride,
                                    reduce_group_bytes=L.reduce_group_bytes,
                                    math_threads=self.math_threads,
                                    skip_rescale=is_first_live,
                                )
                                if (
                                    cutlass.const_expr(
                                        has_extra and dsv41_swa32_interleave
                                    )
                                    and has_extra_active
                                ):
                                    p_i0 = Int32(
                                        (math_phase >> Uint32(2)) & Uint32(1)
                                    )
                                    valid_ballot_idx0 = (
                                        s6_swa32_ks1_s1_idx0_interleaved_mg2(
                                            acc0_frag,
                                            acc1_frag,
                                            qk0_frag,
                                            qk1_frag,
                                            sm_p_g0,
                                            sm_p_g1,
                                            q_nope_bf16_g0,
                                            q_nope_bf16_g1,
                                            kv_fp8_addr
                                            + last_buf * swa32_buf_bytes,
                                            valid_mask_cur,
                                            kv_fp8_addr
                                            + Int32(2) * idx_slot_bytes,
                                            mbar_base + Int32(2),
                                            p_i0,
                                            warp_first_cand,
                                            warp_id,
                                            lane,
                                            num_scales=t.num_scales,
                                            quant_tile=t.quant_tile,
                                            n_v_chunks=t.n_v_chunks,
                                            nt_per_warp_xv=t.nt_per_warp_xv,
                                            n_acc_tiles=n_acc_tiles,
                                            bi=t.bi,
                                            q_nope_bf16_stride=L.q_nope_bf16_stride,
                                            sm_p_stride=L.sm_p_full_stride,
                                            contig_pv=dsv41_contig_pv,
                                            predeq_pv=dsv41_predeq_pv,
                                            qk_prmt=dsv41_qk_prmt,
                                            use_idx_u64_mask=dsv41_idx_u64_mask,
                                            idx_mask_idx0_addr=idx_mask_base
                                            + Int32(16),
                                        )
                                    )
                                    math_phase = math_phase ^ (
                                        Uint32(1) << Uint32(2)
                                    )
                                    idx0_prefetched = Boolean(True)
                                else:
                                    acc0_ep_s = [
                                        [
                                            acc0_frag[at * 4 + 0],
                                            acc0_frag[at * 4 + 1],
                                            acc0_frag[at * 4 + 2],
                                            acc0_frag[at * 4 + 3],
                                        ]
                                        for at in range(n_acc_tiles)
                                    ]
                                    acc1_ep_s = [
                                        [
                                            acc1_frag[at * 4 + 0],
                                            acc1_frag[at * 4 + 1],
                                            acc1_frag[at * 4 + 2],
                                            acc1_frag[at * 4 + 3],
                                        ]
                                        for at in range(n_acc_tiles)
                                    ]
                                    acc0_ep_s, acc1_ep_s = s6_xv_dsv41_source_mg2(
                                        acc0_ep_s,
                                        acc1_ep_s,
                                        sm_p_g0,
                                        sm_p_g1,
                                        kv_fp8_addr + last_buf * swa32_buf_bytes,
                                        warp_id,
                                        lane,
                                        n_v_chunks=t.n_v_chunks,
                                        v_chunk=t.quant_tile,
                                        bi=t.bi,
                                        n_warps=8,
                                        nt_per_warp_xv=t.nt_per_warp_xv,
                                        sm_p_stride=L.sm_p_full_stride,
                                        swa=True,
                                        n_hg=2,
                                        ks_start=0,
                                        ks_end=2,
                                        use_swa_valid_mask=True,
                                        swa_valid_mask=valid_mask_cur,
                                        contig_pv=dsv41_contig_pv,
                                        predeq_pv=dsv41_predeq_pv,
                                    )
                                    for at in cutlass.range_constexpr(n_acc_tiles):
                                        acc0_frag[at * 4 + 0] = acc0_ep_s[at][0]
                                        acc0_frag[at * 4 + 1] = acc0_ep_s[at][1]
                                        acc0_frag[at * 4 + 2] = acc0_ep_s[at][2]
                                        acc0_frag[at * 4 + 3] = acc0_ep_s[at][3]
                                        acc1_frag[at * 4 + 0] = acc1_ep_s[at][0]
                                        acc1_frag[at * 4 + 1] = acc1_ep_s[at][1]
                                        acc1_frag[at * 4 + 2] = acc1_ep_s[at][2]
                                        acc1_frag[at * 4 + 3] = acc1_ep_s[at][3]
                                if (
                                    last_s + Int32(2) < swa_sub_tiles
                                ) | io_needs_swa_drain:
                                    cute.arch.fence_view_async_shared()
                                    cute.arch.mbarrier_arrive(
                                        swa_empty_bar + last_buf
                                    )
                        else:
                            has_prior_pv = Boolean(False)
                            for lc_s32 in cutlass.range(swa_sub_tiles, unroll=1):
                                ci_s32 = Int32(lc_s32)
                                buf_s32 = ci_s32 & Int32(1)
                                bit_sf = buf_s32.to(Uint32)
                                p_sf = Int32((math_phase >> bit_sf) & Uint32(1))
                                cute.arch.mbarrier_wait(
                                    mbar_base + buf_s32, phase=p_sf
                                )
                                math_phase = math_phase ^ (Uint32(1) << bit_sf)
                                valid_mask_s32 = ld_shared_u32(
                                    swa32_mask_base + buf_s32 * Int32(4)
                                )
                                is_last_s32 = (ci_s32 + Int32(1)) == swa_sub_tiles
                                release_q_swa = (
                                    has_next_work
                                    & is_last_s32
                                    & (not has_extra_active)
                                )
                                do_interleave_idx0 = (
                                    is_last_s32 & has_extra_active
                                    if cutlass.const_expr(
                                        has_extra and dsv41_swa32_interleave
                                    )
                                    else Boolean(False)
                                )
                                if valid_mask_s32 != Uint32(0):
                                    if cutlass.const_expr(
                                        has_extra and dsv41_swa32_interleave
                                    ):
                                        if do_interleave_idx0:
                                            _run_dsv41_bf16_swa32_subtile(
                                                q_nope_bf16_g0,
                                                q_nope_bf16_g1,
                                                kv_fp8_addr
                                                + buf_s32 * swa32_buf_bytes,
                                                valid_mask_s32,
                                                reduce_addr,
                                                w_fp8_addr,
                                                acc0_frag,
                                                acc1_frag,
                                                gsum0_frag,
                                                gsum1_frag,
                                                gmax0_frag,
                                                gmax1_frag,
                                                sm_scale_log2,
                                                warp_id,
                                                lane,
                                                n_v_chunks=t.n_v_chunks,
                                                quant_tile=t.quant_tile,
                                                nt_per_warp_xv=t.nt_per_warp_xv,
                                                n_acc_tiles=n_acc_tiles,
                                                bi=t.bi,
                                                hpb=t.hpb,
                                                q_nope_bf16_stride=L.q_nope_bf16_stride,
                                                sm_p_full_stride=L.sm_p_full_stride,
                                                reduce_group_bytes=L.reduce_group_bytes,
                                                math_threads=self.math_threads,
                                                contig_pv=dsv41_contig_pv,
                                                predeq_pv=dsv41_predeq_pv,
                                                qk_prmt=dsv41_qk_prmt,
                                                swa32_ksplit=dsv41_swa32_ksplit,
                                                need_pre_bar=has_prior_pv,
                                                skip_pv=True,
                                            )
                                            p_i0 = Int32(
                                                (math_phase >> Uint32(2)) & Uint32(1)
                                            )
                                            valid_ballot_idx0 = (
                                                s6_swa32_ks1_s1_idx0_interleaved_mg2(
                                                    acc0_frag,
                                                    acc1_frag,
                                                    qk0_frag,
                                                    qk1_frag,
                                                    sm_p_g0,
                                                    sm_p_g1,
                                                    q_nope_bf16_g0,
                                                    q_nope_bf16_g1,
                                                    kv_fp8_addr
                                                    + buf_s32 * swa32_buf_bytes,
                                                    valid_mask_s32,
                                                    kv_fp8_addr
                                                    + Int32(2) * idx_slot_bytes,
                                                    mbar_base + Int32(2),
                                                    p_i0,
                                                    warp_first_cand,
                                                    warp_id,
                                                    lane,
                                                    num_scales=t.num_scales,
                                                    quant_tile=t.quant_tile,
                                                    n_v_chunks=t.n_v_chunks,
                                                    nt_per_warp_xv=t.nt_per_warp_xv,
                                                    n_acc_tiles=n_acc_tiles,
                                                    bi=t.bi,
                                                    q_nope_bf16_stride=L.q_nope_bf16_stride,
                                                    sm_p_stride=L.sm_p_full_stride,
                                                    contig_pv=dsv41_contig_pv,
                                                    predeq_pv=dsv41_predeq_pv,
                                                    qk_prmt=dsv41_qk_prmt,
                                                    use_idx_u64_mask=dsv41_idx_u64_mask,
                                                    idx_mask_idx0_addr=idx_mask_base
                                                    + Int32(16),
                                                )
                                            )
                                            math_phase = math_phase ^ (
                                                Uint32(1) << Uint32(2)
                                            )
                                            idx0_prefetched = Boolean(True)
                                        else:
                                            _run_dsv41_bf16_swa32_subtile(
                                                q_nope_bf16_g0,
                                                q_nope_bf16_g1,
                                                kv_fp8_addr
                                                + buf_s32 * swa32_buf_bytes,
                                                valid_mask_s32,
                                                reduce_addr,
                                                w_fp8_addr,
                                                acc0_frag,
                                                acc1_frag,
                                                gsum0_frag,
                                                gsum1_frag,
                                                gmax0_frag,
                                                gmax1_frag,
                                                sm_scale_log2,
                                                warp_id,
                                                lane,
                                                n_v_chunks=t.n_v_chunks,
                                                quant_tile=t.quant_tile,
                                                nt_per_warp_xv=t.nt_per_warp_xv,
                                                n_acc_tiles=n_acc_tiles,
                                                bi=t.bi,
                                                hpb=t.hpb,
                                                q_nope_bf16_stride=L.q_nope_bf16_stride,
                                                sm_p_full_stride=L.sm_p_full_stride,
                                                reduce_group_bytes=L.reduce_group_bytes,
                                                math_threads=self.math_threads,
                                                contig_pv=dsv41_contig_pv,
                                                predeq_pv=dsv41_predeq_pv,
                                                qk_prmt=dsv41_qk_prmt,
                                                swa32_ksplit=dsv41_swa32_ksplit,
                                                need_pre_bar=has_prior_pv,
                                                release_q_mbar_ptr=q_empty_bar,
                                                release_q_now=release_q_swa,
                                            )
                                    else:
                                        _run_dsv41_bf16_swa32_subtile(
                                            q_nope_bf16_g0,
                                            q_nope_bf16_g1,
                                            kv_fp8_addr + buf_s32 * swa32_buf_bytes,
                                            valid_mask_s32,
                                            reduce_addr,
                                            w_fp8_addr,
                                            acc0_frag,
                                            acc1_frag,
                                            gsum0_frag,
                                            gsum1_frag,
                                            gmax0_frag,
                                            gmax1_frag,
                                            sm_scale_log2,
                                            warp_id,
                                            lane,
                                            n_v_chunks=t.n_v_chunks,
                                            quant_tile=t.quant_tile,
                                            nt_per_warp_xv=t.nt_per_warp_xv,
                                            n_acc_tiles=n_acc_tiles,
                                            bi=t.bi,
                                            hpb=t.hpb,
                                            q_nope_bf16_stride=L.q_nope_bf16_stride,
                                            sm_p_full_stride=L.sm_p_full_stride,
                                            reduce_group_bytes=L.reduce_group_bytes,
                                            math_threads=self.math_threads,
                                            contig_pv=dsv41_contig_pv,
                                            predeq_pv=dsv41_predeq_pv,
                                            qk_prmt=dsv41_qk_prmt,
                                            swa32_ksplit=dsv41_swa32_ksplit,
                                            need_pre_bar=has_prior_pv,
                                            release_q_mbar_ptr=q_empty_bar,
                                            release_q_now=release_q_swa,
                                        )
                                    has_prior_pv = Boolean(True)
                                elif release_q_swa:
                                    cute.arch.fence_view_async_shared()
                                    cute.arch.mbarrier_arrive(q_empty_bar)
                                if (
                                    ci_s32 + Int32(2) < swa_sub_tiles
                                ) | io_needs_swa_drain:
                                    cute.arch.fence_view_async_shared()
                                    cute.arch.mbarrier_arrive(
                                        swa_empty_bar + buf_s32
                                    )

                    # ---- Indexed NVFP4 3-stage register-recycled pipeline ----
                    if cutlass.const_expr(has_extra):
                        if num_extra_tiles > Int32(0):
                            cur_slot = Int32(0)
                            nxt_slot = Int32(1)
                            if not idx0_prefetched:
                                p_i0 = Int32((math_phase >> Uint32(2)) & Uint32(1))
                                cute.arch.mbarrier_wait(
                                    mbar_base + Int32(2), phase=p_i0
                                )
                                math_phase = math_phase ^ (Uint32(1) << Uint32(2))
                                kv_cur0 = kv_fp8_addr + idx_phys_offset * idx_slot_bytes
                                qk0_p = [
                                    Float32(0.0),
                                    Float32(0.0),
                                    Float32(0.0),
                                    Float32(0.0),
                                ]
                                qk1_p = [
                                    Float32(0.0),
                                    Float32(0.0),
                                    Float32(0.0),
                                    Float32(0.0),
                                ]
                                qk0_p, qk1_p, valid_ballot_idx0 = (
                                    s1_qk_dsv41_source_mg2(
                                        qk0_p,
                                        qk1_p,
                                        q_nope_bf16_g0,
                                        q_nope_bf16_g1,
                                        kv_cur0,
                                        warp_first_cand,
                                        lane,
                                        num_scales=t.num_scales,
                                        quant_tile=t.quant_tile,
                                        q_nope_bf16_stride=L.q_nope_bf16_stride,
                                        swa=False,
                                        n_hg=2,
                                        qk_prmt=dsv41_qk_prmt,
                                        use_idx_u64_mask=dsv41_idx_u64_mask,
                                        idx_mask_addr=idx_mask_base
                                        + idx_phys_offset * Int32(8),
                                    )
                                )
                                qk0_frag[0], qk0_frag[1], qk0_frag[2], qk0_frag[3] = (
                                    qk0_p[0],
                                    qk0_p[1],
                                    qk0_p[2],
                                    qk0_p[3],
                                )
                                qk1_frag[0], qk1_frag[1], qk1_frag[2], qk1_frag[3] = (
                                    qk1_p[0],
                                    qk1_p[1],
                                    qk1_p[2],
                                    qk1_p[3],
                                )
                            s3_mask_and_scale_dsv41_mg2(
                                qk0_frag,
                                qk1_frag,
                                valid_ballot_idx0,
                                sm_scale_log2,
                                lane,
                                n_hg=2,
                                valid_hpb=16,
                            )
                            s4_max_store_dsv41_mg2(
                                qk0_frag,
                                qk1_frag,
                                reduce_addr,
                                warp_id,
                                lane,
                                hpb=t.hpb,
                                reduce_group_bytes=L.reduce_group_bytes,
                                num_threads=self.math_threads,
                                barrier_id=3,
                                n_hg=2,
                                valid_hpb=16,
                            )

                            if num_extra_tiles > Int32(1):
                                for lc_idx in cutlass.range(
                                    num_extra_tiles - Int32(1), unroll=1
                                ):
                                    s4_exp_rescale_pack_dsv41_mg2(
                                        qk0_frag,
                                        qk1_frag,
                                        acc0_frag,
                                        acc1_frag,
                                        gsum0_frag,
                                        gsum1_frag,
                                        gmax0_frag,
                                        gmax1_frag,
                                        reduce_addr,
                                        w_fp8_addr,
                                        warp_id,
                                        lane,
                                        hpb=t.hpb,
                                        n_acc_tiles=n_acc_tiles,
                                        sm_p_stride=L.sm_p_full_stride,
                                        reduce_group_bytes=L.reduce_group_bytes,
                                        num_threads=self.math_threads,
                                        barrier_id=3,
                                        n_hg=2,
                                        valid_hpb=16,
                                    )
                                    phys_cur = cur_slot + idx_phys_offset
                                    if phys_cur >= Int32(3):
                                        phys_cur = phys_cur - Int32(3)
                                    phys_nxt = nxt_slot + idx_phys_offset
                                    if phys_nxt >= Int32(3):
                                        phys_nxt = phys_nxt - Int32(3)
                                    kv_cur = kv_fp8_addr + phys_cur * idx_slot_bytes
                                    kv_nxt = kv_fp8_addr + phys_nxt * idx_slot_bytes
                                    bit_nf = (Int32(2) + nxt_slot).to(Uint32)
                                    p_nf = Int32((math_phase >> bit_nf) & Uint32(1))
                                    valid_ballot_idx0 = (
                                        s6_s1_pv_qk_interleaved_indexed_mg2(
                                            acc0_frag,
                                            acc1_frag,
                                            qk0_frag,
                                            qk1_frag,
                                            sm_p_g0,
                                            sm_p_g1,
                                            q_nope_bf16_g0,
                                            q_nope_bf16_g1,
                                            kv_cur,
                                            kv_nxt,
                                            mbar_base + Int32(2) + nxt_slot,
                                            p_nf,
                                            warp_first_cand,
                                            warp_id,
                                            lane,
                                            num_scales=t.num_scales,
                                            quant_tile=t.quant_tile,
                                            n_v_chunks=t.n_v_chunks,
                                            nt_per_warp_xv=t.nt_per_warp_xv,
                                            n_acc_tiles=n_acc_tiles,
                                            bi=t.bi,
                                            n_warps=8,
                                            q_nope_bf16_stride=L.q_nope_bf16_stride,
                                            sm_p_stride=L.sm_p_full_stride,
                                            n_hg=2,
                                            contig_pv=dsv41_contig_pv,
                                            predeq_pv=dsv41_predeq_pv,
                                            predeq_lop3=dsv41_predeq_lop3,
                                            nvfp4_b2=dsv41_nvfp4_b2,
                                            qk_prmt=dsv41_qk_prmt,
                                            idx_interleave_32=dsv41_idx_interleave_32,
                                            use_idx_u64_mask=dsv41_idx_u64_mask,
                                            idx_mask_cur_addr=idx_mask_base
                                            + phys_cur * Int32(8),
                                            idx_mask_nxt_addr=idx_mask_base
                                            + phys_nxt * Int32(8),
                                        )
                                    )
                                    math_phase = math_phase ^ (Uint32(1) << bit_nf)
                                    if Int32(lc_idx) + Int32(3) < num_extra_tiles:
                                        cute.arch.fence_view_async_shared()
                                        cute.arch.mbarrier_arrive(
                                            idx_empty_bar + cur_slot
                                        )
                                    s3_mask_and_scale_dsv41_mg2(
                                        qk0_frag,
                                        qk1_frag,
                                        valid_ballot_idx0,
                                        sm_scale_log2,
                                        lane,
                                        n_hg=2,
                                        valid_hpb=16,
                                    )
                                    s4_max_store_dsv41_mg2(
                                        qk0_frag,
                                        qk1_frag,
                                        reduce_addr,
                                        warp_id,
                                        lane,
                                        hpb=t.hpb,
                                        reduce_group_bytes=L.reduce_group_bytes,
                                        num_threads=self.math_threads,
                                        barrier_id=3,
                                        n_hg=2,
                                        valid_hpb=16,
                                    )
                                    cur_slot = nxt_slot
                                    nxt_slot = nxt_slot + Int32(1)
                                    if nxt_slot == Int32(3):
                                        nxt_slot = Int32(0)

                            # q_nope_bf16 is 100% dead now! Release Q before final
                            # S4_exp + PV + S4_finalize + S7 so IO TMA-fetches next
                            # item's 32 KB Q during the ~4.15 us epilogue window.
                            if has_next_work:
                                cute.arch.fence_view_async_shared()
                                cute.arch.mbarrier_arrive(q_empty_bar)

                            # Epilogue: drain final Indexed tile (num_extra_tiles - 1).
                            s4_exp_rescale_pack_dsv41_mg2(
                                qk0_frag,
                                qk1_frag,
                                acc0_frag,
                                acc1_frag,
                                gsum0_frag,
                                gsum1_frag,
                                gmax0_frag,
                                gmax1_frag,
                                reduce_addr,
                                w_fp8_addr,
                                warp_id,
                                lane,
                                hpb=t.hpb,
                                n_acc_tiles=n_acc_tiles,
                                sm_p_stride=L.sm_p_full_stride,
                                reduce_group_bytes=L.reduce_group_bytes,
                                num_threads=self.math_threads,
                                barrier_id=3,
                                n_hg=2,
                                valid_hpb=16,
                            )
                            phys_last = cur_slot + idx_phys_offset
                            if phys_last >= Int32(3):
                                phys_last = phys_last - Int32(3)
                            kv_last = kv_fp8_addr + phys_last * idx_slot_bytes
                            acc0_ep = [
                                [
                                    acc0_frag[at * 4 + 0],
                                    acc0_frag[at * 4 + 1],
                                    acc0_frag[at * 4 + 2],
                                    acc0_frag[at * 4 + 3],
                                ]
                                for at in range(n_acc_tiles)
                            ]
                            acc1_ep = [
                                [
                                    acc1_frag[at * 4 + 0],
                                    acc1_frag[at * 4 + 1],
                                    acc1_frag[at * 4 + 2],
                                    acc1_frag[at * 4 + 3],
                                ]
                                for at in range(n_acc_tiles)
                            ]
                            acc0_ep, acc1_ep = s6_xv_dsv41_source_mg2(
                                acc0_ep,
                                acc1_ep,
                                sm_p_g0,
                                sm_p_g1,
                                kv_last,
                                warp_id,
                                lane,
                                n_v_chunks=t.n_v_chunks,
                                v_chunk=t.quant_tile,
                                bi=t.bi,
                                n_warps=8,
                                nt_per_warp_xv=t.nt_per_warp_xv,
                                sm_p_stride=L.sm_p_full_stride,
                                swa=False,
                                n_hg=2,
                                contig_pv=dsv41_contig_pv,
                                predeq_pv=dsv41_predeq_pv,
                                predeq_lop3=dsv41_predeq_lop3,
                                nvfp4_b2=dsv41_nvfp4_b2,
                                use_idx_u64_mask=dsv41_idx_u64_mask,
                                idx_mask_addr=idx_mask_base + phys_last * Int32(8),
                            )
                            for at in cutlass.range_constexpr(n_acc_tiles):
                                acc0_frag[at * 4 + 0] = acc0_ep[at][0]
                                acc0_frag[at * 4 + 1] = acc0_ep[at][1]
                                acc0_frag[at * 4 + 2] = acc0_ep[at][2]
                                acc0_frag[at * 4 + 3] = acc0_ep[at][3]
                                acc1_frag[at * 4 + 0] = acc1_ep[at][0]
                                acc1_frag[at * 4 + 1] = acc1_ep[at][1]
                                acc1_frag[at * 4 + 2] = acc1_ep[at][2]
                                acc1_frag[at * 4 + 3] = acc1_ep[at][3]

                    # Release kv_fp8 BEFORE S4_finalize + S7 when direct_s7 leaves
                    # kv_fp8 completely untouched during S7, overlapping next-token
                    # SWA0/1 TMA fetch with S7 epilogue.
                    if cutlass.const_expr(early_kv_release):
                        if has_next_work:
                            cute.arch.fence_view_async_shared()
                            cute.arch.mbarrier_arrive(kv_item_empty_bar)

                    final_gmax0 = [gmax0_frag[0], gmax0_frag[1]]
                    final_gmax1 = [gmax1_frag[0], gmax1_frag[1]]
                    final_sum0, final_sum1 = s4_finalize_row_sum_mg2(
                        [gsum0_frag[0], gsum0_frag[1]],
                        [gsum1_frag[0], gsum1_frag[1]],
                        reduce_g0 + Int32(L.reduce_warp_sum_group_off),
                        reduce_g1 + Int32(L.reduce_warp_sum_group_off),
                        warp_id,
                        lane,
                        tid,
                        hpb=t.hpb,
                        n_warps=8,
                        num_threads=self.math_threads,
                        barrier_id=3,
                        n_hg=2,
                        valid_hpb=16,
                        defer_quad_sum=True,
                    )
                    if cutlass.const_expr(self.use_pdl):
                        if not has_next_work:
                            cute.arch.griddepcontrol_launch_dependents()

                    if cutlass.const_expr(fuse_mxfp8_out):
                        s7_epilogue_mxfp8_inv_rope_mg(
                            acc0_frag,
                            acc1_frag,
                            final_gmax0,
                            [final_sum0[0], final_sum0[1]],
                            final_gmax1,
                            [final_sum1[0], final_sum1[1]],
                            out_mxfp8_values,
                            out_mxfp8_scale_mma,
                            inv_rope_angles_row,
                            out_lse0,
                            out_lse1,
                            attn_sink,
                            token_idx,
                            head_base,
                            m_tiles,
                            values_stride_t,
                            values_stride_g,
                            warp_id,
                            lane,
                            kv_fp8_addr,
                            n_hg=2,
                            valid_hpb=16,
                            n_v_chunks=t.n_v_chunks,
                            v_chunk=t.quant_tile,
                            nt_per_warp_xv=t.nt_per_warp_xv,
                            d_v=512,
                            num_threads=self.math_threads,
                            barrier_id=3,
                            has_attn_sink=self.has_sink,
                            heads_per_group=self.mxfp8_heads_per_group,
                            coherent_angles=self.use_pdl,
                            dsv41_contig_pv=dsv41_contig_pv,
                            direct_s7=dsv41_direct_s7,
                            reduce_stage_addr=reduce_addr,
                            coal_s7_scales=dsv41_s7_coal,
                        )
                    else:
                        out_o_all = cute.make_tensor(
                            output.iterator
                            + token_idx.to(Int64) * Int64(self.output_stride_row)
                            + head_base.to(Int64) * Int64(self.output_stride_head),
                            cute.make_layout(
                                (32, 512),
                                stride=(
                                    self.output_stride_head,
                                    self.output_stride_dim,
                                ),
                            ),
                        )
                        s7_epilogue_h32(
                            acc0_frag,
                            acc1_frag,
                            final_gmax0,
                            [final_sum0[0], final_sum0[1]],
                            final_gmax1,
                            [final_sum1[0], final_sum1[1]],
                            out_o_all,
                            out_lse0,
                            out_lse1,
                            attn_sink,
                            head_base,
                            warp_id,
                            lane,
                            kv_fp8_addr,
                            n_v_chunks=t.n_v_chunks,
                            v_chunk=t.quant_tile,
                            nt_per_warp_xv=t.nt_per_warp_xv,
                            d_v=512,
                            num_threads=self.math_threads,
                            barrier_id=3,
                            has_attn_sink=self.has_sink,
                            contiguous_warp_dims=False,
                            dsv41_contig_pv=dsv41_contig_pv,
                            n_hg=2,
                            valid_hpb=16,
                            coalesced_output=cutlass.const_expr(
                                self.output_stride_dim == 1
                                and self.output_stride_head == 512
                                and (L.kv_fp8_buf_bytes * L.kv_bufs >= 32 * 512 * 2)
                            ),
                        )

                    if cutlass.const_expr(not early_kv_release):
                        if has_next_work:
                            cute.arch.fence_view_async_shared()
                            cute.arch.mbarrier_arrive(kv_item_empty_bar)

                work_idx = work_idx + grid_x

    @cute.jit
    def _body_dsv41_mg4(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        output: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        stride_extra_kv_block: Int64,
        q_angles: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
        num_tokens: Int32,
        *,
        has_extra: cutlass.Constexpr = False,
        fuse_q_rope: cutlass.Constexpr = False,
        fuse_mxfp8_out: cutlass.Constexpr = False,
    ):
        """Wave 32.2 Track 4A: DSV4.1 BF16 64-Head CTA (mg_n_hg == 4, grid == M).

        Fits in 99,968B <= 101,376B SMEM with 8 math warps (232 regs) + 4 IO
        warps (24 regs) -> CTA avg 162.7 <= 168 regs (STACK == 0 B).
        Supports both dual_rope_mxfp8 (SWA16 + Idx32) and single_rope_mxfp8
        (SWA16-only), plus BF16 output and direct-register MXFP8 inv-RoPE S7.
        """
        t = self.traits
        L = self.layout
        tid = Int32(cute.arch.thread_idx()[0])
        lane = cute.arch.lane_idx()
        warp_id = tid >> Int32(5)
        block_x, _, _ = cute.arch.block_idx()
        block_x = Int32(block_x)
        rep_h = Int32(self.replicate_h)
        token_idx = block_x // rep_h
        h_tile = block_x - token_idx * rep_h
        head_base = Int32(self.head_offset) + h_tile * Int32(L.heads_per_cta)

        smem = cutlass_utils.SmemAllocator()
        SharedStorage = get_prefill_mg_shared_storage_cls(t, 4)
        st = smem.allocate(SharedStorage)

        q_nope_bf16_addr = shared_ptr_to_u32(st.q_nope_bf16.data_ptr())
        kv_fp8_addr = shared_ptr_to_u32(st.kv_fp8.data_ptr())
        reduce_addr = shared_ptr_to_u32(st.reduce.data_ptr())
        valid_mask_base = shared_ptr_to_u32(st.w_head_sc.data_ptr())
        sm_p_addr = shared_ptr_to_u32(st.w_fp8.data_ptr())
        mbar_base = st.mbar.data_ptr()

        # 10 mbarriers:
        #   [0..1]: SWA16 full (arrive count 1)
        #   [2..4]: Idx32 full (arrive count 1)
        #   [5..7]: Idx32 empty (arrive count math_threads=256)
        #   [8..9]: SWA16 empty (arrive count math_threads=256)
        if tid == Int32(0):
            for s in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(mbar_base + Int32(s), Int32(1))
            for s in cutlass.range_constexpr(3):
                cute.arch.mbarrier_init(mbar_base + Int32(2 + s), Int32(1))
                cute.arch.mbarrier_init(
                    mbar_base + Int32(5 + s), Int32(self.math_threads)
                )
            for s in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(
                    mbar_base + Int32(8 + s), Int32(self.math_threads)
                )
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        idx_empty_bar = mbar_base + Int32(5)
        swa_empty_bar = mbar_base + Int32(8)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        section_len = cute.arch.make_warp_uniform(Int32(topk_length[token_idx]))
        if section_len < Int32(0):
            section_len = Int32(0)
        if section_len > Int32(self.topk):
            section_len = Int32(self.topk)
        swa_tiles = (section_len + Int32(15)) // Int32(16)

        is_empty_row = section_len == Int32(0)
        if cutlass.const_expr(has_extra):
            extra_section_len = cute.arch.make_warp_uniform(
                Int32(extra_topk_length[token_idx])
            )
            if extra_section_len < Int32(0):
                extra_section_len = Int32(0)
            if extra_section_len > Int32(self.extra_topk):
                extra_section_len = Int32(self.extra_topk)
            is_empty_row = is_empty_row and (extra_section_len == Int32(0))
            idx_tiles = cute.arch.make_warp_uniform(
                (extra_section_len + Int32(31)) // Int32(32)
            )
        else:
            extra_section_len = Int32(0)
            idx_tiles = Int32(0)

        topk_row = cute.make_tensor(
            indices.iterator + token_idx.to(Int64) * Int64(self.indices_stride_row),
            cute.make_layout(self.topk),
        )
        if cutlass.const_expr(has_extra):
            extra_row = cute.make_tensor(
                extra_indices.iterator
                + token_idx.to(Int64) * Int64(self.extra_indices_stride_row),
                cute.make_layout(self.extra_topk),
            )
        else:
            extra_row = topk_row
        q_token = cute.make_tensor(
            q_all.iterator + token_idx.to(Int64) * Int64(self.q_stride_row),
            cute.make_layout(
                (self.num_heads, 512),
                stride=(self.q_stride_head, self.q_stride_dim),
            ),
        )
        if cutlass.const_expr(fuse_q_rope):
            q_angles_row = cute.make_tensor(
                q_angles.iterator
                + token_idx.to(Int64) * Int64(self.q_angles_stride_row),
                cute.make_layout(64),
            )
        else:
            q_angles_row = None
        if cutlass.const_expr(fuse_mxfp8_out):
            inv_rope_angles_row = cute.make_tensor(
                inv_rope_angles.iterator
                + token_idx.to(Int64) * Int64(self.inv_rope_angles_stride_row),
                cute.make_layout(64),
            )
        else:
            inv_rope_angles_row = None

        swa_buf_bytes = Int32(16 * 528)  # 8,448 B (2 slots = 16,896 B < 19,456 B Slot 2)
        idx_slot_bytes = Int32(32 * 304)  # 9,728 B (3 slots = 29,184 B)
        idx_mask_base = valid_mask_base  # [0..12) = 3 x u32
        swa_mask_base = valid_mask_base + Int32(12)  # [12..20) = 2 x u32
        idx_phys_offset = Int32(0)
        if swa_tiles > Int32(0):
            idx_phys_offset = Int32(2)

        is_io = warp_id >= Int32(self.math_threads // 32)
        if is_io:
            cute.arch.setmaxregister_decrease(_H32_IO_REGS)
            io_lane = tid - Int32(self.math_threads)
            if swa_tiles > Int32(0):
                g_end_s0 = Int32(16)
                if g_end_s0 > section_len:
                    g_end_s0 = section_len
                io_issue_gather_dsv41_swa16(
                    kv_cache_u8,
                    topk_row,
                    kv_fp8_addr,
                    swa_mask_base,
                    mbar_base,
                    Int32(0),
                    g_end_s0,
                    Int32(self.page_block_size),
                    stride_kv_block,
                    io_lane,
                    coherent_loads=self.use_pdl,
                )
                if swa_tiles > Int32(1):
                    g_end_s1 = Int32(32)
                    if g_end_s1 > section_len:
                        g_end_s1 = section_len
                    io_issue_gather_dsv41_swa16(
                        kv_cache_u8,
                        topk_row,
                        kv_fp8_addr + swa_buf_bytes,
                        swa_mask_base + Int32(4),
                        mbar_base + Int32(1),
                        Int32(16),
                        g_end_s1,
                        Int32(self.page_block_size),
                        stride_kv_block,
                        io_lane,
                        coherent_loads=self.use_pdl,
                    )
                if swa_tiles > Int32(2):
                    for lc_io_s in cutlass.range(swa_tiles - Int32(2), unroll=1):
                        done_s = Int32(lc_io_s)
                        b_s = done_s & Int32(1)
                        p_s = (done_s >> Int32(1)) & Int32(1)
                        cute.arch.mbarrier_wait(swa_empty_bar + b_s, phase=p_s)
                        next_s = done_s + Int32(2)
                        g_start_s = next_s * Int32(16)
                        g_end_s = g_start_s + Int32(16)
                        if g_end_s > section_len:
                            g_end_s = section_len
                        io_issue_gather_dsv41_swa16(
                            kv_cache_u8,
                            topk_row,
                            kv_fp8_addr + b_s * swa_buf_bytes,
                            swa_mask_base + b_s * Int32(4),
                            mbar_base + b_s,
                            g_start_s,
                            g_end_s,
                            Int32(self.page_block_size),
                            stride_kv_block,
                            io_lane,
                            coherent_loads=self.use_pdl,
                        )
            if cutlass.const_expr(has_extra):
                if idx_tiles > Int32(0):
                    # Slot 2 [19,456..29,184) is disjoint from BOTH SWA16 slots
                    # [0..16,896): prefetch Indexed tile 0 immediately!
                    g_end_i0 = Int32(32)
                    if g_end_i0 > extra_section_len:
                        g_end_i0 = extra_section_len
                    io_issue_gather_dsv41_idx32(
                        extra_kv_cache_u8,
                        extra_row,
                        kv_fp8_addr + idx_phys_offset * idx_slot_bytes,
                        idx_mask_base + idx_phys_offset * Int32(4),
                        mbar_base + Int32(2) + idx_phys_offset,
                        Int32(0),
                        g_end_i0,
                        Int32(self.pbs_extra),
                        stride_extra_kv_block,
                        io_lane,
                        coherent_loads=self.use_pdl,
                    )
                    if idx_tiles > Int32(1):
                        if swa_tiles > Int32(0):
                            last_s = swa_tiles - Int32(1)
                            cute.arch.mbarrier_wait(
                                swa_empty_bar + (last_s & Int32(1)),
                                phase=(last_s >> Int32(1)) & Int32(1),
                            )
                            if swa_tiles > Int32(1):
                                prev_s = swa_tiles - Int32(2)
                                cute.arch.mbarrier_wait(
                                    swa_empty_bar + (prev_s & Int32(1)),
                                    phase=(prev_s >> Int32(1)) & Int32(1),
                                )
                        slot1 = Int32(1)
                        if swa_tiles > Int32(0):
                            slot1 = Int32(0)
                        g_end_i1 = Int32(64)
                        if g_end_i1 > extra_section_len:
                            g_end_i1 = extra_section_len
                        io_issue_gather_dsv41_idx32(
                            extra_kv_cache_u8,
                            extra_row,
                            kv_fp8_addr + slot1 * idx_slot_bytes,
                            idx_mask_base + slot1 * Int32(4),
                            mbar_base + Int32(2) + slot1,
                            Int32(32),
                            g_end_i1,
                            Int32(self.pbs_extra),
                            stride_extra_kv_block,
                            io_lane,
                            coherent_loads=self.use_pdl,
                        )
                    if idx_tiles > Int32(2):
                        slot2 = Int32(2)
                        if swa_tiles > Int32(0):
                            slot2 = Int32(1)
                        g_end_i2 = Int32(96)
                        if g_end_i2 > extra_section_len:
                            g_end_i2 = extra_section_len
                        io_issue_gather_dsv41_idx32(
                            extra_kv_cache_u8,
                            extra_row,
                            kv_fp8_addr + slot2 * idx_slot_bytes,
                            idx_mask_base + slot2 * Int32(4),
                            mbar_base + Int32(2) + slot2,
                            Int32(64),
                            g_end_i2,
                            Int32(self.pbs_extra),
                            stride_extra_kv_block,
                            io_lane,
                            coherent_loads=self.use_pdl,
                        )
                    if idx_tiles > Int32(3):
                        for lc_io_i in cutlass.range(idx_tiles - Int32(3), unroll=1):
                            done_i = Int32(lc_io_i)
                            t_off = done_i + idx_phys_offset
                            slot_d = t_off - (t_off // Int32(3)) * Int32(3)
                            p_d = (done_i // Int32(3)) & Int32(1)
                            cute.arch.mbarrier_wait(
                                idx_empty_bar + slot_d, phase=p_d
                            )
                            next_i = done_i + Int32(3)
                            g_start_i = next_i * Int32(32)
                            g_end_i = g_start_i + Int32(32)
                            if g_end_i > extra_section_len:
                                g_end_i = extra_section_len
                            io_issue_gather_dsv41_idx32(
                                extra_kv_cache_u8,
                                extra_row,
                                kv_fp8_addr + slot_d * idx_slot_bytes,
                                idx_mask_base + slot_d * Int32(4),
                                mbar_base + Int32(2) + slot_d,
                                g_start_i,
                                g_end_i,
                                Int32(self.pbs_extra),
                                stride_extra_kv_block,
                                io_lane,
                                coherent_loads=self.use_pdl,
                            )
        else:
            # Math warpgroup (8 warps = 256 threads, _MATH_REGS = 232 -> avg 162.7 <= 168).
            cute.arch.setmaxregister_increase(_MATH_REGS)
            out_lse0 = cute.make_tensor(
                out_lse.iterator
                + token_idx.to(Int64) * Int64(self.out_lse_stride_row)
                + head_base.to(Int64) * Int64(self.out_lse_stride_head),
                cute.make_layout(16, stride=self.out_lse_stride_head),
            )
            out_lse1 = cute.make_tensor(
                out_lse.iterator
                + token_idx.to(Int64) * Int64(self.out_lse_stride_row)
                + (head_base + Int32(16)).to(Int64) * Int64(self.out_lse_stride_head),
                cute.make_layout(16, stride=self.out_lse_stride_head),
            )
            out_lse2 = cute.make_tensor(
                out_lse.iterator
                + token_idx.to(Int64) * Int64(self.out_lse_stride_row)
                + (head_base + Int32(32)).to(Int64) * Int64(self.out_lse_stride_head),
                cute.make_layout(16, stride=self.out_lse_stride_head),
            )
            out_lse3 = cute.make_tensor(
                out_lse.iterator
                + token_idx.to(Int64) * Int64(self.out_lse_stride_row)
                + (head_base + Int32(48)).to(Int64) * Int64(self.out_lse_stride_head),
                cute.make_layout(16, stride=self.out_lse_stride_head),
            )

            if is_empty_row:
                s7_empty_row_zero_store_mg(
                    output,
                    out_mxfp8_values,
                    out_mxfp8_scale_mma,
                    out_lse0,
                    out_lse1,
                    attn_sink,
                    token_idx,
                    head_base,
                    m_tiles,
                    values_stride_t,
                    values_stride_g,
                    warp_id,
                    lane,
                    n_hg=4,
                    valid_hpb=16,
                    d_v=512,
                    output_stride_row=self.output_stride_row,
                    output_stride_head=self.output_stride_head,
                    output_stride_dim=self.output_stride_dim,
                    num_threads=self.math_threads,
                    has_attn_sink=self.has_sink,
                    fuse_mxfp8_out=fuse_mxfp8_out,
                    heads_per_group=self.mxfp8_heads_per_group,
                    out_lse2=out_lse2,
                    out_lse3=out_lse3,
                )
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
            else:
                vec_q = cutlass.const_expr(
                    self.q_stride_dim == 1 and self.q_stride_head % 8 == 0
                )
                _s0_load_q_bf16_to_smem_mg4(
                    q_token,
                    q_nope_bf16_addr,
                    head_base,
                    tid,
                    q_angles_row,
                    q_stride_head=self.q_stride_head,
                    num_threads=self.math_threads,
                    barrier_id=2,
                    vec_q=vec_q,
                    fuse_rope=fuse_q_rope,
                    coherent_angles=self.use_pdl,
                )

                acc0 = cute.make_rmem_tensor(32, Float32)
                acc1 = cute.make_rmem_tensor(32, Float32)
                acc2 = cute.make_rmem_tensor(32, Float32)
                acc3 = cute.make_rmem_tensor(32, Float32)
                for k in cutlass.range_constexpr(32):
                    acc0[k] = Float32(0.0)
                    acc1[k] = Float32(0.0)
                    acc2[k] = Float32(0.0)
                    acc3[k] = Float32(0.0)
                gmax0 = cute.make_rmem_tensor(2, Float32)
                gmax1 = cute.make_rmem_tensor(2, Float32)
                gmax2 = cute.make_rmem_tensor(2, Float32)
                gmax3 = cute.make_rmem_tensor(2, Float32)
                gmax0[0] = Float32(-1.0e30)
                gmax0[1] = Float32(-1.0e30)
                gmax1[0] = Float32(-1.0e30)
                gmax1[1] = Float32(-1.0e30)
                gmax2[0] = Float32(-1.0e30)
                gmax2[1] = Float32(-1.0e30)
                gmax3[0] = Float32(-1.0e30)
                gmax3[1] = Float32(-1.0e30)
                gsum_a = cute.make_rmem_tensor(2, Float32)
                gsum_b = cute.make_rmem_tensor(2, Float32)
                gsum_a[0] = Float32(0.0)
                gsum_a[1] = Float32(0.0)
                gsum_b[0] = Float32(0.0)
                gsum_b[1] = Float32(0.0)
                qk_a = cute.make_rmem_tensor(4, Float32)
                qk_b = cute.make_rmem_tensor(4, Float32)

                dsv41_predeq_pv = cutlass.const_expr(self.predeq_pv)
                dsv41_predeq_lop3 = cutlass.const_expr(self.predeq_lop3)
                dsv41_nvfp4_b2 = cutlass.const_expr(self.nvfp4_b2)
                dsv41_qk_prmt = cutlass.const_expr(self.qk_prmt)

                # SWA MXFP8 2-stage bi=16 loop (all 8 warps active in both QK and PV).
                for lc_s in cutlass.range(swa_tiles, unroll=1):
                    b_s = Int32(lc_s) & Int32(1)
                    p_s = (Int32(lc_s) >> Int32(1)) & Int32(1)
                    cute.arch.mbarrier_wait(mbar_base + b_s, phase=p_s)
                    kv_s_addr = kv_fp8_addr + b_s * swa_buf_bytes
                    vm_s_addr = swa_mask_base + b_s * Int32(4)
                    w_mask = _s1_qk_dsv41_swa16_mg4(
                        qk_a, q_nope_bf16_addr, kv_s_addr, vm_s_addr, warp_id, lane
                    )
                    _s3_s4_swa16_mg4(
                        qk_a,
                        w_mask,
                        sm_scale_log2,
                        acc0,
                        acc1,
                        acc2,
                        acc3,
                        gmax0,
                        gmax1,
                        gmax2,
                        gmax3,
                        gsum_a,
                        gsum_b,
                        reduce_addr,
                        sm_p_addr,
                        warp_id,
                        lane,
                        num_threads=self.math_threads,
                        barrier_id=2,
                    )
                    _s6_xv_dsv41_mg4(
                        acc0,
                        acc1,
                        acc2,
                        acc3,
                        sm_p_addr,
                        kv_s_addr,
                        vm_s_addr,
                        warp_id,
                        lane,
                        swa=True,
                        predeq_pv=dsv41_predeq_pv,
                        predeq_lop3=dsv41_predeq_lop3,
                        nvfp4_b2=dsv41_nvfp4_b2,
                    )
                    cute.arch.fence_acq_rel_cta()
                    cute.arch.mbarrier_arrive(swa_empty_bar + b_s)

                # Indexed NVFP4 3-stage bi=32 loop (all 8 warps active in both QK and PV).
                if cutlass.const_expr(has_extra):
                    for lc_i in cutlass.range(idx_tiles, unroll=1):
                        i_idx = Int32(lc_i)
                        t_off = i_idx + idx_phys_offset
                        slot_i = t_off - (t_off // Int32(3)) * Int32(3)
                        p_i = (i_idx // Int32(3)) & Int32(1)
                        cute.arch.mbarrier_wait(mbar_base + Int32(2) + slot_i, phase=p_i)
                        kv_i_addr = kv_fp8_addr + slot_i * idx_slot_bytes
                        vm_i_addr = idx_mask_base + slot_i * Int32(4)
                        w_mask = _s1_qk_dsv41_idx32_mg4(
                            qk_a,
                            qk_b,
                            q_nope_bf16_addr,
                            kv_i_addr,
                            vm_i_addr,
                            warp_id,
                            lane,
                            qk_prmt=dsv41_qk_prmt,
                        )
                        _s3_s4_idx32_mg4(
                            qk_a,
                            qk_b,
                            w_mask,
                            sm_scale_log2,
                            acc0,
                            acc1,
                            acc2,
                            acc3,
                            gmax0,
                            gmax1,
                            gmax2,
                            gmax3,
                            gsum_a,
                            gsum_b,
                            reduce_addr,
                            sm_p_addr,
                            warp_id,
                            lane,
                            num_threads=self.math_threads,
                            barrier_id=2,
                        )
                        _s6_xv_dsv41_mg4(
                            acc0,
                            acc1,
                            acc2,
                            acc3,
                            sm_p_addr,
                            kv_i_addr,
                            vm_i_addr,
                            warp_id,
                            lane,
                            swa=False,
                            predeq_pv=dsv41_predeq_pv,
                            predeq_lop3=dsv41_predeq_lop3,
                            nvfp4_b2=dsv41_nvfp4_b2,
                        )
                        cute.arch.fence_acq_rel_cta()
                        cute.arch.mbarrier_arrive(idx_empty_bar + slot_i)

                gsum0 = cute.make_rmem_tensor(2, Float32)
                gsum1 = cute.make_rmem_tensor(2, Float32)
                gsum2 = cute.make_rmem_tensor(2, Float32)
                gsum3 = cute.make_rmem_tensor(2, Float32)
                _s4_finalize_row_sum_mg4(
                    gsum_a,
                    gsum_b,
                    gsum0,
                    gsum1,
                    gsum2,
                    gsum3,
                    reduce_addr,
                    warp_id,
                    lane,
                    num_threads=self.math_threads,
                    barrier_id=2,
                )

                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()

                _s7_epilogue_mg4(
                    acc0,
                    acc1,
                    acc2,
                    acc3,
                    gmax0,
                    gsum0,
                    gmax1,
                    gsum1,
                    gmax2,
                    gsum2,
                    gmax3,
                    gsum3,
                    output,
                    out_mxfp8_values,
                    out_mxfp8_scale_mma,
                    inv_rope_angles_row,
                    out_lse0,
                    out_lse1,
                    out_lse2,
                    out_lse3,
                    attn_sink,
                    token_idx,
                    head_base,
                    m_tiles,
                    values_stride_t,
                    values_stride_g,
                    warp_id,
                    lane,
                    output_stride_row=self.output_stride_row,
                    output_stride_head=self.output_stride_head,
                    output_stride_dim=self.output_stride_dim,
                    has_attn_sink=self.has_sink,
                    fuse_mxfp8_out=fuse_mxfp8_out,
                    heads_per_group=self.mxfp8_heads_per_group,
                    coherent_angles=self.use_pdl,
                )

    @cute.jit
    def _body(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        indices: cute.Tensor,
        topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        output: cute.Tensor,
        out_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        stride_extra_kv_block: Int64,
        q_angles: cute.Tensor,
        out_mxfp8_values: cute.Tensor,
        out_mxfp8_scale_mma: cute.Tensor,
        inv_rope_angles: cute.Tensor,
        m_tiles: Int32,
        values_stride_t: Int64,
        values_stride_g: Int64,
        num_tokens: Int32,
        *,
        has_extra: cutlass.Constexpr = False,
        row_xor: cutlass.Constexpr = False,
        fuse_q_rope: cutlass.Constexpr = False,
        fuse_mxfp8_out: cutlass.Constexpr = False,
    ):
        if cutlass.const_expr(self.mg_n_hg == 4):
            self._body_dsv41_mg4(
                q_all,
                kv_cache_u8,
                indices,
                topk_length,
                attn_sink,
                output,
                out_lse,
                sm_scale_log2,
                latent_scale,
                stride_kv_block,
                extra_kv_cache_u8,
                extra_indices,
                extra_topk_length,
                stride_extra_kv_block,
                q_angles,
                out_mxfp8_values,
                out_mxfp8_scale_mma,
                inv_rope_angles,
                m_tiles,
                values_stride_t,
                values_stride_g,
                num_tokens,
                has_extra=has_extra,
                fuse_q_rope=fuse_q_rope,
                fuse_mxfp8_out=fuse_mxfp8_out,
            )
            return
        if cutlass.const_expr(self.use_persistent_dsv41):
            self._body_dsv41_persistent(
                q_all,
                kv_cache_u8,
                indices,
                topk_length,
                attn_sink,
                output,
                out_lse,
                sm_scale_log2,
                latent_scale,
                stride_kv_block,
                extra_kv_cache_u8,
                extra_indices,
                extra_topk_length,
                stride_extra_kv_block,
                q_angles,
                out_mxfp8_values,
                out_mxfp8_scale_mma,
                inv_rope_angles,
                m_tiles,
                values_stride_t,
                values_stride_g,
                num_tokens,
                has_extra=has_extra,
                fuse_q_rope=fuse_q_rope,
                fuse_mxfp8_out=fuse_mxfp8_out,
            )
            return
        t = self.traits
        L = self.layout
        tid = Int32(cute.arch.thread_idx()[0])
        lane = cute.arch.lane_idx()
        warp_id = tid >> Int32(5)
        block_x, _, _ = cute.arch.block_idx()
        block_x = Int32(block_x)
        rep_h = Int32(self.replicate_h)
        token_idx = block_x // rep_h
        h_tile = block_x - token_idx * rep_h
        head_base = Int32(self.head_offset) + h_tile * Int32(L.heads_per_cta)

        bf16_qk = cutlass.const_expr(t.compute_mode == ComputeMode.BF16)
        # Keep BF16 Q-RoPE resident in registers for every MG regime, matching
        # the native kernel.  The one-CTA launch bound gives math warps the
        # intended dynamic register budget, so the old SWA/C128 shared-memory
        # restore specialization is no longer needed.  This remains a fully
        # compile-time choice with no graph-replay state or allocation.
        reload_bf16_qrope = cutlass.const_expr(False)
        # GLM (ARBITRARY_FP32) const_expr arm: post-MMA fp32 QK scale, GLM 2-pass
        # W XV, V==nope (no XV-rope), 656/528 KV geometry, KV-rope from global/L2,
        # Q-rope registerized (aliased onto W_FP8). DSV4 is the scale_format==0 /
        # has_extra arm and is byte-identical.
        is_glm = cutlass.const_expr(
            t.model_type in (ModelType.GLM_NSA, ModelType.GLM_NEXT, ModelType.DSV41)
        )
        is_dsv41 = cutlass.const_expr(t.model_type == ModelType.DSV41)
        has_rope = cutlass.const_expr(t.d_rope > 0)
        # NVFP4 (E2M1 + E4M3 group-16) GLM-family arm: BF16-QK with native
        # in-register dequant, BF16 P.V staged in the dead W_FP8 region, and
        # the 432B/288B record geometry. is_glm stays true for NVFP4 so the
        # shared GLM staging (io gather / kv_sc absence / q_rope alias) applies.
        is_nvfp4 = cutlass.const_expr(t.scale_format == ScaleFormat.NVFP4_E4M3)
        dsv41_fp8_pv = cutlass.const_expr(
            t.model_type == ModelType.DSV41 and t.fp8_internal
        )
        is_glm_next_fp8 = cutlass.const_expr(
            t.model_type == ModelType.GLM_NEXT
            and not bf16_qk
            and t.scale_format == ScaleFormat.ARBITRARY_FP32
            and t.num_scales == 4
            and t.n_v_chunks == 4
            and not self.pack_hilo_rows
            and L.w_fp8_bufs >= 4
        )
        fast_glm_arb = cutlass.const_expr(
            is_glm
            and not is_dsv41
            and not is_glm_next_fp8
            and t.scale_format == ScaleFormat.ARBITRARY_FP32
            and t.num_scales == 4
            and t.n_v_chunks == 4
            and not self.pack_hilo_rows
            and L.w_fp8_bufs >= 4
        )
        q_head_dim = cutlass.const_expr(t.d_nope + t.d_rope)
        # Compile-time head-group count: 1 (heads==16) or 2 (heads % 32 == 0). All
        # group-1 work below const_expr-elides when n_hg==1 (single-group MG).
        n_hg = cutlass.const_expr(self.mg_n_hg)

        smem = cutlass_utils.SmemAllocator()
        SharedStorage = get_prefill_mg_shared_storage_cls(t, n_hg)
        st = smem.allocate(SharedStorage)

        kv_fp8_addr = shared_ptr_to_u32(st.kv_fp8.data_ptr())
        reduce_addr = shared_ptr_to_u32(st.reduce.data_ptr())
        w_fp8_addr = shared_ptr_to_u32(st.w_fp8.data_ptr())
        # GLM has no kv_sc footer (its fp32 scales are inline), EXCEPT the
        # NVFP4 per-token latent-scale mode and V4.1 FP8 PV, which stage the
        # post-normalization DSV4-compatible UE8M0 scales.
        if cutlass.const_expr(
            is_glm and not t.latent_scale_per_token and not dsv41_fp8_pv
        ):
            kv_sc_addr = Int32(0)
        else:
            kv_sc_addr = shared_ptr_to_u32(st.kv_sc.data_ptr())
        if cutlass.const_expr(dsv41_fp8_pv):
            kv_ratio_addr = shared_ptr_to_u32(st.kv_ratio.data_ptr())
        else:
            kv_ratio_addr = Int32(0)

        if cutlass.const_expr(bf16_qk):
            # BF16 Q-RoPE scratch aliases W_FP8 and is reloaded between tiles.
            q_nope_bf16_addr = shared_ptr_to_u32(st.q_nope_bf16.data_ptr())
            q_fp8_addr = Int32(0)
            q_rope_addr = w_fp8_addr
            q_sc_view_all = None
        else:
            q_nope_bf16_addr = Int32(0)
            q_fp8_addr = shared_ptr_to_u32(st.q_fp8.data_ptr())
            # GLM FP8 registerizes Q-rope: its scratch ALIASES W_FP8 (S0-only),
            # exactly like the BF16 path. DSV4 FP8 keeps a dedicated q_rope field.
            if cutlass.const_expr(is_glm):
                q_rope_addr = w_fp8_addr
            else:
                q_rope_addr = shared_ptr_to_u32(st.q_rope.data_ptr())
            q_sc_view_all = st.q_sc.get_tensor(cute.make_layout(int(L.q_sc_bytes // 4)))

        amax_view = st.reduce.get_tensor(
            cute.make_layout(int(L.reduce_group_bytes // 4))
        )
        w_head_sc_view_all = st.w_head_sc.get_tensor(
            cute.make_layout(int(L.w_head_sc_bytes // 4))
        )
        idx_mask_base = shared_ptr_to_u32(st.w_head_sc.data_ptr())

        is_io = warp_id >= Int32(self.math_threads // 32)
        hybrid_dsv41_kv = cutlass.const_expr(
            is_dsv41 and not dsv41_fp8_pv and L.kv_fp8_buf_bytes < t.bi * 544
        )

        kv_fp8_buf = Int32(L.kv_fp8_buf_bytes)
        kv_sc_buf = Int32(L.kv_sc_buf_bytes)
        kv_ratio_buf = Int32(L.kv_ratio_buf_bytes)

        q_fp8_g0 = q_fp8_addr
        q_fp8_g1 = q_fp8_addr + Int32(L.q_fp8_group_bytes)
        q_rope_g0 = q_rope_addr
        q_rope_g1 = q_rope_addr + Int32(L.q_rope_group_bytes)
        q_nope_bf16_g0 = q_nope_bf16_addr
        q_nope_bf16_g1 = q_nope_bf16_addr + Int32(L.q_nope_bf16_group_bytes)
        reduce_g0 = reduce_addr
        reduce_g1 = reduce_addr + Int32(L.reduce_group_bytes)
        # GLM calls the per-group decode s6_xv_nope, which expects a CONTIGUOUS
        # per-group W_FP8 double-buffer [parity0(hpb)][parity1(hpb)] addressed by
        # ``(vc&1)*hpb*w_fp8_stride``. So each GLM group gets its own
        # 2*w_fp8_group_bytes slab (the total is identical to the DSV4 MG
        # [par0:g0,g1][par1:g0,g1] interleave; only the per-group base differs).
        glm_w_fp8_g0 = w_fp8_addr
        glm_w_fp8_g1 = w_fp8_addr + Int32(2 * L.w_fp8_group_bytes)

        if cutlass.const_expr(not bf16_qk):
            q_sc_g0 = cute.make_tensor(
                q_sc_view_all.iterator, cute.make_layout(int(L.q_sc_group_bytes // 4))
            )
            q_sc_g1 = cute.make_tensor(
                q_sc_view_all.iterator + Int32(L.q_sc_group_bytes // 4),
                cute.make_layout(int(L.q_sc_group_bytes // 4)),
            )
        w_head_sc_g0 = cute.make_tensor(
            w_head_sc_view_all.iterator,
            cute.make_layout(int(L.w_head_sc_group_bytes // 4)),
        )
        w_head_sc_g1 = cute.make_tensor(
            w_head_sc_view_all.iterator + Int32(L.w_head_sc_group_bytes // 4),
            cute.make_layout(int(L.w_head_sc_group_bytes // 4)),
        )

        mbar_base = st.mbar.data_ptr()
        n_buf = int(L.kv_bufs)
        use_swa32_pipe = cutlass.const_expr(
            is_dsv41
            and not dsv41_fp8_pv
            and hybrid_dsv41_kv
            and n_hg == 2
            and self.swa32_pipe
        )
        dsv41_contig_pv = cutlass.const_expr(
            is_dsv41
            and not dsv41_fp8_pv
            and t.n_v_chunks == 8
            and t.nt_per_warp_xv == 1
            and t.d_v == 512
            and self.contig_pv
        )
        dsv41_predeq_pv = cutlass.const_expr(dsv41_contig_pv and self.predeq_pv)
        dsv41_predeq_lop3 = cutlass.const_expr(dsv41_predeq_pv and self.predeq_lop3)
        dsv41_nvfp4_b2 = cutlass.const_expr(dsv41_predeq_pv and self.nvfp4_b2)
        dsv41_qk_prmt = cutlass.const_expr(self.qk_prmt)
        dsv41_direct_s7 = cutlass.const_expr(dsv41_contig_pv and self.direct_s7)
        dsv41_s7_coal = cutlass.const_expr(dsv41_direct_s7 and self.s7_coal)
        dsv41_swa32_ksplit = cutlass.const_expr(use_swa32_pipe and self.swa32_ksplit)
        dsv41_swa32_interleave = cutlass.const_expr(
            use_swa32_pipe and self.swa32_interleave
        )
        dsv41_idx_interleave_32 = cutlass.const_expr(
            dsv41_contig_pv and self.idx_interleave_32
        )
        dsv41_swa32_smem_hole = cutlass.const_expr(
            dsv41_swa32_ksplit and self.swa32_smem_hole
        )
        dsv41_idx_u64_mask = cutlass.const_expr(
            is_dsv41 and not dsv41_fp8_pv and self.idx_u64_mask
        )
        dsv41_balanced_s0 = cutlass.const_expr(self.balanced_s0)
        mbar_arrive_count = (
            (min(int(t.bi), int(self.io_threads)) + 31) // 32
            if (is_dsv41 and not dsv41_fp8_pv)
            else 1
        )
        swa_full_arrive_count = 1 if use_swa32_pipe else mbar_arrive_count
        if tid == Int32(0):
            if cutlass.const_expr(is_dsv41 and not dsv41_fp8_pv):
                # Dedicated mbarriers for DSV4.1 BF16:
                #   [0..1]: SWA full (1 warp leader for swa32_pipe, else 2 warp leaders)
                #   [2..4]: Indexed NVFP4 3-stage full (2 warp leaders)
                #   [5..7]: Indexed NVFP4 3-stage empty (math_threads)
                #   [8..9]: SWA 2-stage empty (math_threads)
                for s in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(mbar_base + s, Int32(swa_full_arrive_count))
                for s in cutlass.range_constexpr(3):
                    cute.arch.mbarrier_init(
                        mbar_base + Int32(2 + s), Int32(mbar_arrive_count)
                    )
                    cute.arch.mbarrier_init(
                        mbar_base + Int32(5 + s), Int32(self.math_threads)
                    )
                for s in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(
                        mbar_base + Int32(8 + s), Int32(self.math_threads)
                    )
            else:
                for s in cutlass.range_constexpr(n_buf):
                    cute.arch.mbarrier_init(mbar_base + s, Int32(mbar_arrive_count))
                    if cutlass.const_expr(is_glm_next_fp8):
                        cute.arch.mbarrier_init(
                            mbar_base + n_buf + s, Int32(self.math_threads)
                        )
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        idx_empty_bar = mbar_base + Int32(5)
        swa_empty_bar = mbar_base + Int32(8)

        # Consumer-side SM120 PDL wait: SMEM allocation, pointer setup, and
        # mbarrier initialization above overlap with the prior grid; synchronize
        # before reading any dependent global tensors (lengths, Q, indices, KV).
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        section_len = Int32(topk_length[token_idx])
        if cutlass.const_expr(is_dsv41 and not dsv41_fp8_pv):
            section_len = cute.arch.make_warp_uniform(section_len)
        if section_len < Int32(0):
            section_len = Int32(0)
        if section_len > Int32(self.topk):
            section_len = Int32(self.topk)
        is_empty_row = section_len == Int32(0)
        actual_tiles = (section_len + Int32(_CAND_WINDOW - 1)) // Int32(_CAND_WINDOW)
        swa_sub_tiles = (section_len + Int32(31)) // Int32(32)

        # Dual-cache (has_extra) union: run only the exact valid tiles for both
        # sections (active_main_tiles = ceil(section_len/64), num_extra_tiles =
        # ceil(extra_section_len/64)) so short/causal rows (Chunk 0, empty rows)
        # exit immediately after valid tiles instead of executing padded tiles.
        active_main_tiles = actual_tiles
        if cutlass.const_expr(has_extra):
            extra_total = Int32(self.extra_topk)
            extra_section_len = Int32(extra_topk_length[token_idx])
            if cutlass.const_expr(is_dsv41 and not dsv41_fp8_pv):
                extra_section_len = cute.arch.make_warp_uniform(extra_section_len)
            if extra_section_len < Int32(0):
                extra_section_len = Int32(0)
            if extra_section_len > extra_total:
                extra_section_len = extra_total
            is_empty_row = is_empty_row and (extra_section_len == Int32(0))
            num_extra_tiles = (extra_section_len + Int32(_CAND_WINDOW - 1)) // Int32(
                _CAND_WINDOW
            )
            if cutlass.const_expr(is_dsv41 and not dsv41_fp8_pv):
                num_extra_tiles = cute.arch.make_warp_uniform(num_extra_tiles)
            loop_tiles = active_main_tiles + num_extra_tiles
        else:
            extra_section_len = section_len
            num_extra_tiles = Int32(0)
            loop_tiles = actual_tiles

        topk_row = cute.make_tensor(
            indices.iterator + token_idx.to(Int64) * Int64(self.indices_stride_row),
            cute.make_layout(self.topk),
        )
        # extra_indices for THIS token row (DSV4 dual-cache). Built ONLY when
        # has_extra; const_expr-elided so the no-extra trace never references it.
        if cutlass.const_expr(has_extra):
            extra_row = cute.make_tensor(
                extra_indices.iterator
                + token_idx.to(Int64) * Int64(self.extra_indices_stride_row),
                cute.make_layout(self.extra_topk),
            )
        else:
            extra_row = topk_row
        q_token = cute.make_tensor(
            q_all.iterator + token_idx.to(Int64) * Int64(self.q_stride_row),
            cute.make_layout(
                (self.num_heads, q_head_dim),
                stride=(self.q_stride_head, self.q_stride_dim),
            ),
        )
        if cutlass.const_expr(fuse_q_rope):
            q_angles_row = cute.make_tensor(
                q_angles.iterator
                + token_idx.to(Int64) * Int64(self.q_angles_stride_row),
                cute.make_layout(64),
            )
        else:
            q_angles_row = None
        if cutlass.const_expr(fuse_mxfp8_out):
            inv_rope_angles_row = cute.make_tensor(
                inv_rope_angles.iterator
                + token_idx.to(Int64) * Int64(self.inv_rope_angles_stride_row),
                cute.make_layout(64),
            )
        else:
            inv_rope_angles_row = None
        warp_first_cand = warp_id * Int32(8)
        use_240_24_reg_budget = cutlass.const_expr(
            self.use_h32_240_24_reg_budget
            or (is_glm_next_fp8 and t.nt_per_warp_xv == 2 and not has_extra)
        )

        if is_io:
            if cutlass.const_expr(use_240_24_reg_budget):
                cute.arch.setmaxregister_decrease(_H32_IO_REGS)
            else:
                cute.arch.setmaxregister_decrease(_IO_REGS)
            io_lane = tid - Int32(self.math_threads)

            # PROLOGUE: gather tile 0. When has_extra and active_main_tiles==0
            # (empty SWA section with active indexed keys), tile 0 comes from
            # the EXTRA cache; otherwise it comes from MAIN. DSV4.1 BF16 owns
            # its full SWA + 3-stage indexed pipeline below.
            if cutlass.const_expr(not (is_dsv41 and not dsv41_fp8_pv)):
                if loop_tiles > Int32(0):
                    if cutlass.const_expr(has_extra) and active_main_tiles == Int32(0):
                        g_end0 = Int32(_CAND_WINDOW)
                        if g_end0 > extra_section_len:
                            g_end0 = extra_section_len
                        if cutlass.const_expr(is_dsv41):
                            io_issue_gather_glm_mg(
                                extra_kv_cache_u8,
                                extra_row,
                                kv_fp8_addr,
                                mbar_base,
                                Int32(0),
                                g_end0,
                                Int32(self.pbs_extra),
                                stride_extra_kv_block,
                                io_lane,
                                bi=t.bi,
                                kv_smem_stride=(L.kv_smem_stride if dsv41_fp8_pv else 304),
                                io_threads=_PREFILL_IO_THREADS,
                                scale_format=t.scale_format,
                                fp8_rope=t.fp8_rope,
                                has_rope=has_rope,
                                kv_sc_dst_addr=kv_sc_addr,
                                dsv41=True,
                                dsv41_swa=False,
                                dsv41_fp8=dsv41_fp8_pv,
                                ratio_dst_addr=kv_ratio_addr,
                                ratio_stride=L.kv_ratio_stride,
                                coherent_loads=self.use_pdl,
                            )
                        else:
                            io_issue_gather_dsv4_nope(
                                extra_kv_cache_u8,
                                extra_row,
                                kv_fp8_addr,
                                kv_sc_addr,
                                mbar_base,
                                Int32(0),
                                g_end0,
                                Int32(self.pbs_extra),
                                stride_extra_kv_block,
                                io_lane,
                                bi=t.bi,
                                kv_smem_stride=L.kv_smem_stride,
                                io_threads=_PREFILL_IO_THREADS,
                                coherent_loads=self.use_pdl,
                            )
                    else:
                        g_end0 = Int32(_CAND_WINDOW)
                        if g_end0 > section_len:
                            g_end0 = section_len
                        if cutlass.const_expr(is_glm or is_dsv41):
                            io_issue_gather_glm_mg(
                                kv_cache_u8,
                                topk_row,
                                kv_fp8_addr,
                                mbar_base,
                                Int32(0),
                                g_end0,
                                Int32(self.page_block_size),
                                stride_kv_block,
                                io_lane,
                                bi=t.bi,
                                kv_smem_stride=(544 if is_dsv41 else L.kv_smem_stride),
                                io_threads=_PREFILL_IO_THREADS,
                                scale_format=t.scale_format,
                                fp8_rope=t.fp8_rope,
                                has_rope=has_rope,
                                per_token_latent_scale=t.latent_scale_per_token,
                                kv_sc_dst_addr=kv_sc_addr,
                                dsv41=t.model_type == ModelType.DSV41,
                                dsv41_fp8=dsv41_fp8_pv,
                                ratio_dst_addr=kv_ratio_addr,
                                ratio_stride=L.kv_ratio_stride,
                                coherent_loads=self.use_pdl,
                            )
                        else:
                            io_issue_gather_dsv4_nope(
                                kv_cache_u8,
                                topk_row,
                                kv_fp8_addr,
                                kv_sc_addr,
                                mbar_base,
                                Int32(0),
                                g_end0,
                                Int32(self.page_block_size),
                                stride_kv_block,
                                io_lane,
                                bi=t.bi,
                                kv_smem_stride=L.kv_smem_stride,
                                io_threads=_PREFILL_IO_THREADS,
                                coherent_loads=self.use_pdl,
                            )

            if cutlass.const_expr(is_glm_next_fp8):
                # True double-buffered IO pipeline: prefetch tile 1 into buf 1
                # immediately after tile 0, then wait on math empty mbarriers
                # instead of blocking all 384 threads at barrier_id=1.
                if loop_tiles > Int32(1):
                    g_start1 = Int32(_CAND_WINDOW)
                    g_end1 = g_start1 + Int32(_CAND_WINDOW)
                    if g_end1 > section_len:
                        g_end1 = section_len
                    io_issue_gather_glm_mg(
                        kv_cache_u8,
                        topk_row,
                        kv_fp8_addr + kv_fp8_buf,
                        mbar_base + Int32(1),
                        g_start1,
                        g_end1,
                        Int32(self.page_block_size),
                        stride_kv_block,
                        io_lane,
                        bi=t.bi,
                        kv_smem_stride=L.kv_smem_stride,
                        io_threads=_PREFILL_IO_THREADS,
                        scale_format=t.scale_format,
                        fp8_rope=False,
                        has_rope=False,
                        per_token_latent_scale=False,
                        kv_sc_dst_addr=kv_sc_addr,
                        dsv41=False,
                        dsv41_fp8=False,
                        ratio_dst_addr=kv_ratio_addr,
                        ratio_stride=L.kv_ratio_stride,
                        coherent_loads=self.use_pdl,
                    )
                for lc in cutlass.range(loop_tiles, unroll=1):
                    ci_done = Int32(lc)
                    buf_done = ci_done & Int32(1)
                    phase_done = (ci_done >> Int32(1)) & Int32(1)
                    cute.arch.mbarrier_wait(
                        mbar_base + Int32(n_buf) + buf_done, phase=phase_done
                    )
                    next_lc = ci_done + Int32(2)
                    if next_lc < loop_tiles:
                        g_start = next_lc * Int32(_CAND_WINDOW)
                        g_end = g_start + Int32(_CAND_WINDOW)
                        if g_end > section_len:
                            g_end = section_len
                        io_issue_gather_glm_mg(
                            kv_cache_u8,
                            topk_row,
                            kv_fp8_addr + buf_done * kv_fp8_buf,
                            mbar_base + buf_done,
                            g_start,
                            g_end,
                            Int32(self.page_block_size),
                            stride_kv_block,
                            io_lane,
                            bi=t.bi,
                            kv_smem_stride=L.kv_smem_stride,
                            io_threads=_PREFILL_IO_THREADS,
                            scale_format=t.scale_format,
                            fp8_rope=False,
                            has_rope=False,
                            per_token_latent_scale=False,
                            kv_sc_dst_addr=kv_sc_addr,
                            dsv41=False,
                            dsv41_fp8=False,
                            ratio_dst_addr=kv_ratio_addr,
                            ratio_stride=L.kv_ratio_stride,
                            coherent_loads=self.use_pdl,
                        )
            elif cutlass.const_expr(is_dsv41 and not dsv41_fp8_pv):
                idx_slot_bytes = Int32(t.bi * 304)
                swa_slot_bytes = Int32(t.bi * 544)
                swa32_buf_bytes = Int32(_DSV41_SWA32_BUF_BYTES)
                swa32_mask_base = kv_fp8_addr + Int32(_DSV41_SWA32_VALID_MASK_OFF)
                idx_phys_offset = Int32(0)
                if active_main_tiles > Int32(0):
                    if cutlass.const_expr(hybrid_dsv41_kv):
                        idx_phys_offset = Int32(2)
                    else:
                        last_swa_buf = (active_main_tiles - Int32(1)) & Int32(1)
                        if last_swa_buf == Int32(0):
                            idx_phys_offset = Int32(2)

                if cutlass.const_expr(use_swa32_pipe):
                    if swa_sub_tiles > Int32(0):
                        # Lock-free 2x32 conflict-free 528B SWA sub-buffer pipeline:
                        # buf 0 [0..16896), buf 1 [16896..33792), masks [33792..33800),
                        # completely disjoint from Indexed Slot 2 [38912..58368).
                        g_end_s0 = Int32(32)
                        if g_end_s0 > section_len:
                            g_end_s0 = section_len
                        io_issue_gather_dsv41_swa32(
                            kv_cache_u8,
                            topk_row,
                            kv_fp8_addr,
                            swa32_mask_base,
                            mbar_base,
                            Int32(0),
                            g_end_s0,
                            Int32(self.page_block_size),
                            stride_kv_block,
                            io_lane,
                            coherent_loads=self.use_pdl,
                        )
                        if swa_sub_tiles > Int32(1):
                            g_end_s1 = Int32(64)
                            if g_end_s1 > section_len:
                                g_end_s1 = section_len
                            io_issue_gather_dsv41_swa32(
                                kv_cache_u8,
                                topk_row,
                                kv_fp8_addr + swa32_buf_bytes,
                                swa32_mask_base + Int32(4),
                                mbar_base + Int32(1),
                                Int32(32),
                                g_end_s1,
                                Int32(self.page_block_size),
                                stride_kv_block,
                                io_lane,
                                coherent_loads=self.use_pdl,
                            )
                        if swa_sub_tiles > Int32(2):
                            for lc_io_s32 in cutlass.range(
                                swa_sub_tiles - Int32(2), unroll=1
                            ):
                                done_s = Int32(lc_io_s32)
                                b_s = done_s & Int32(1)
                                p_s = (done_s >> Int32(1)) & Int32(1)
                                cute.arch.mbarrier_wait(
                                    swa_empty_bar + b_s, phase=p_s
                                )
                                next_s = done_s + Int32(2)
                                g_start_s = next_s * Int32(32)
                                g_end_s = g_start_s + Int32(32)
                                if g_end_s > section_len:
                                    g_end_s = section_len
                                io_issue_gather_dsv41_swa32(
                                    kv_cache_u8,
                                    topk_row,
                                    kv_fp8_addr + b_s * swa32_buf_bytes,
                                    swa32_mask_base + b_s * Int32(4),
                                    mbar_base + b_s,
                                    g_start_s,
                                    g_end_s,
                                    Int32(self.page_block_size),
                                    stride_kv_block,
                                    io_lane,
                                    coherent_loads=self.use_pdl,
                                )
                        if cutlass.const_expr(has_extra):
                            if num_extra_tiles > Int32(0):
                                # Slot 2 [38912..58368) is disjoint from BOTH SWA32
                                # buffers [0..33800): prefetch Indexed tile 0 immediately!
                                g_end_i0 = Int32(_CAND_WINDOW)
                                if g_end_i0 > extra_section_len:
                                    g_end_i0 = extra_section_len
                                io_issue_gather_glm_mg(
                                    extra_kv_cache_u8,
                                    extra_row,
                                    kv_fp8_addr + Int32(2) * idx_slot_bytes,
                                    mbar_base + Int32(2),
                                    Int32(0),
                                    g_end_i0,
                                    Int32(self.pbs_extra),
                                    stride_extra_kv_block,
                                    io_lane,
                                    bi=t.bi,
                                    kv_smem_stride=304,
                                    io_threads=self.io_threads,
                                    scale_format=t.scale_format,
                                    fp8_rope=False,
                                    has_rope=False,
                                    dsv41=True,
                                    dsv41_swa=False,
                                    dsv41_fp8=False,
                                    coherent_loads=self.use_pdl,
                                    valid_mask_dst_addr=idx_mask_base + Int32(16),
                                    use_u64_valid_mask=dsv41_idx_u64_mask,
                                )
                                if num_extra_tiles > Int32(1):
                                    # Wait for the live SWA32 buffers to be released
                                    # (math fenced generic reads before arriving) so
                                    # Indexed slots 0..1 [0..38912) can be refilled
                                    # without any CTA-wide barrier(1).
                                    last_s = swa_sub_tiles - Int32(1)
                                    cute.arch.mbarrier_wait(
                                        swa_empty_bar + (last_s & Int32(1)),
                                        phase=(last_s >> Int32(1)) & Int32(1),
                                    )
                                    if swa_sub_tiles > Int32(1):
                                        prev_s = swa_sub_tiles - Int32(2)
                                        cute.arch.mbarrier_wait(
                                            swa_empty_bar + (prev_s & Int32(1)),
                                            phase=(prev_s >> Int32(1)) & Int32(1),
                                        )
                elif active_main_tiles > Int32(0):
                    g_end0 = Int32(_CAND_WINDOW)
                    if g_end0 > section_len:
                        g_end0 = section_len
                    io_issue_gather_glm_mg(
                        kv_cache_u8,
                        topk_row,
                        kv_fp8_addr,
                        mbar_base,
                        Int32(0),
                        g_end0,
                        Int32(self.page_block_size),
                        stride_kv_block,
                        io_lane,
                        bi=t.bi,
                        kv_smem_stride=544,
                        io_threads=self.io_threads,
                        scale_format=t.scale_format,
                        fp8_rope=False,
                        has_rope=False,
                        dsv41=True,
                        dsv41_swa=True,
                        dsv41_fp8=False,
                        coherent_loads=self.use_pdl,
                    )
                    if cutlass.const_expr(hybrid_dsv41_kv):
                        for lc_io_swa in cutlass.range(active_main_tiles, unroll=1):
                            next_swa = Int32(lc_io_swa) + Int32(1)
                            if cutlass.const_expr(has_extra):
                                if (
                                    next_swa == active_main_tiles
                                    and num_extra_tiles > Int32(0)
                                ):
                                    # Slot 2 [38912..58368) is disjoint from SWA
                                    # [0..34816), overlapping Indexed tile 0 with
                                    # the final SWA tile.
                                    g_end_i0 = Int32(_CAND_WINDOW)
                                    if g_end_i0 > extra_section_len:
                                        g_end_i0 = extra_section_len
                                    io_issue_gather_glm_mg(
                                        extra_kv_cache_u8,
                                        extra_row,
                                        kv_fp8_addr + Int32(2) * idx_slot_bytes,
                                        mbar_base + Int32(2),
                                        Int32(0),
                                        g_end_i0,
                                        Int32(self.pbs_extra),
                                        stride_extra_kv_block,
                                        io_lane,
                                        bi=t.bi,
                                        kv_smem_stride=304,
                                        io_threads=self.io_threads,
                                        scale_format=t.scale_format,
                                        fp8_rope=False,
                                        has_rope=False,
                                        dsv41=True,
                                        dsv41_swa=False,
                                        dsv41_fp8=False,
                                        coherent_loads=self.use_pdl,
                                        valid_mask_dst_addr=idx_mask_base + Int32(16),
                                        use_u64_valid_mask=dsv41_idx_u64_mask,
                                    )
                            cute.arch.barrier(
                                barrier_id=1, number_of_threads=self.block_threads
                            )
                            if next_swa < active_main_tiles:
                                mbar_slot = next_swa & Int32(1)
                                g_start = next_swa * Int32(_CAND_WINDOW)
                                g_end = g_start + Int32(_CAND_WINDOW)
                                if g_end > section_len:
                                    g_end = section_len
                                io_issue_gather_glm_mg(
                                    kv_cache_u8,
                                    topk_row,
                                    kv_fp8_addr,
                                    mbar_base + mbar_slot,
                                    g_start,
                                    g_end,
                                    Int32(self.page_block_size),
                                    stride_kv_block,
                                    io_lane,
                                    bi=t.bi,
                                    kv_smem_stride=544,
                                    io_threads=self.io_threads,
                                    scale_format=t.scale_format,
                                    fp8_rope=False,
                                    has_rope=False,
                                    dsv41=True,
                                    dsv41_swa=True,
                                    dsv41_fp8=False,
                                    coherent_loads=self.use_pdl,
                                )
                    else:
                        if active_main_tiles > Int32(1):
                            g_start1 = Int32(_CAND_WINDOW)
                            g_end1 = g_start1 + Int32(_CAND_WINDOW)
                            if g_end1 > section_len:
                                g_end1 = section_len
                            io_issue_gather_glm_mg(
                                kv_cache_u8,
                                topk_row,
                                kv_fp8_addr + swa_slot_bytes,
                                mbar_base + Int32(1),
                                g_start1,
                                g_end1,
                                Int32(self.page_block_size),
                                stride_kv_block,
                                io_lane,
                                bi=t.bi,
                                kv_smem_stride=544,
                                io_threads=self.io_threads,
                                scale_format=t.scale_format,
                                fp8_rope=False,
                                has_rope=False,
                                dsv41=True,
                                dsv41_swa=True,
                                dsv41_fp8=False,
                                coherent_loads=self.use_pdl,
                            )
                        if active_main_tiles > Int32(2):
                            for lc_io_swa_rem in cutlass.range(
                                active_main_tiles - Int32(2), unroll=1
                            ):
                                done_swa = Int32(lc_io_swa_rem)
                                b_swa = done_swa & Int32(1)
                                p_swa = (done_swa >> Int32(1)) & Int32(1)
                                cute.arch.mbarrier_wait(
                                    swa_empty_bar + b_swa, phase=p_swa
                                )
                                next_swa = done_swa + Int32(2)
                                g_start = next_swa * Int32(_CAND_WINDOW)
                                g_end = g_start + Int32(_CAND_WINDOW)
                                if g_end > section_len:
                                    g_end = section_len
                                io_issue_gather_glm_mg(
                                    kv_cache_u8,
                                    topk_row,
                                    kv_fp8_addr + b_swa * swa_slot_bytes,
                                    mbar_base + b_swa,
                                    g_start,
                                    g_end,
                                    Int32(self.page_block_size),
                                    stride_kv_block,
                                    io_lane,
                                    bi=t.bi,
                                    kv_smem_stride=544,
                                    io_threads=self.io_threads,
                                    scale_format=t.scale_format,
                                    fp8_rope=False,
                                    has_rope=False,
                                    dsv41=True,
                                    dsv41_swa=True,
                                    dsv41_fp8=False,
                                    coherent_loads=self.use_pdl,
                                )
                        if cutlass.const_expr(has_extra):
                            if num_extra_tiles > Int32(0):
                                if active_main_tiles > Int32(1):
                                    prev_swa = active_main_tiles - Int32(2)
                                    pb_swa = prev_swa & Int32(1)
                                    pp_swa = (prev_swa >> Int32(1)) & Int32(1)
                                    cute.arch.mbarrier_wait(
                                        swa_empty_bar + pb_swa, phase=pp_swa
                                    )
                                g_end_i0 = Int32(_CAND_WINDOW)
                                if g_end_i0 > extra_section_len:
                                    g_end_i0 = extra_section_len
                                io_issue_gather_glm_mg(
                                    extra_kv_cache_u8,
                                    extra_row,
                                    kv_fp8_addr + idx_phys_offset * idx_slot_bytes,
                                    mbar_base + Int32(2),
                                    Int32(0),
                                    g_end_i0,
                                    Int32(self.pbs_extra),
                                    stride_extra_kv_block,
                                    io_lane,
                                    bi=t.bi,
                                    kv_smem_stride=304,
                                    io_threads=self.io_threads,
                                    scale_format=t.scale_format,
                                    fp8_rope=False,
                                    has_rope=False,
                                    dsv41=True,
                                    dsv41_swa=False,
                                    dsv41_fp8=False,
                                    coherent_loads=self.use_pdl,
                                    valid_mask_dst_addr=idx_mask_base
                                    + idx_phys_offset * Int32(8),
                                    use_u64_valid_mask=dsv41_idx_u64_mask,
                                )
                                cute.arch.barrier(
                                    barrier_id=1,
                                    number_of_threads=self.block_threads,
                                )

                if cutlass.const_expr(has_extra):
                    if num_extra_tiles > Int32(0):
                        if active_main_tiles == Int32(0):
                            g_end_i0 = Int32(_CAND_WINDOW)
                            if g_end_i0 > extra_section_len:
                                g_end_i0 = extra_section_len
                            io_issue_gather_glm_mg(
                                extra_kv_cache_u8,
                                extra_row,
                                kv_fp8_addr,
                                mbar_base + Int32(2),
                                Int32(0),
                                g_end_i0,
                                Int32(self.pbs_extra),
                                stride_extra_kv_block,
                                io_lane,
                                bi=t.bi,
                                kv_smem_stride=304,
                                io_threads=self.io_threads,
                                scale_format=t.scale_format,
                                fp8_rope=False,
                                has_rope=False,
                                dsv41=True,
                                dsv41_swa=False,
                                dsv41_fp8=False,
                                coherent_loads=self.use_pdl,
                                valid_mask_dst_addr=idx_mask_base,
                                use_u64_valid_mask=dsv41_idx_u64_mask,
                            )
                        if num_extra_tiles > Int32(1):
                            phys1 = Int32(1) + idx_phys_offset
                            if phys1 >= Int32(3):
                                phys1 = phys1 - Int32(3)
                            g_start_i1 = Int32(_CAND_WINDOW)
                            g_end_i1 = g_start_i1 + Int32(_CAND_WINDOW)
                            if g_end_i1 > extra_section_len:
                                g_end_i1 = extra_section_len
                            io_issue_gather_glm_mg(
                                extra_kv_cache_u8,
                                extra_row,
                                kv_fp8_addr + phys1 * idx_slot_bytes,
                                mbar_base + Int32(3),
                                g_start_i1,
                                g_end_i1,
                                Int32(self.pbs_extra),
                                stride_extra_kv_block,
                                io_lane,
                                bi=t.bi,
                                kv_smem_stride=304,
                                io_threads=self.io_threads,
                                scale_format=t.scale_format,
                                fp8_rope=False,
                                has_rope=False,
                                dsv41=True,
                                dsv41_swa=False,
                                dsv41_fp8=False,
                                coherent_loads=self.use_pdl,
                                valid_mask_dst_addr=idx_mask_base + phys1 * Int32(8),
                                use_u64_valid_mask=dsv41_idx_u64_mask,
                            )
                        if num_extra_tiles > Int32(2):
                            phys2 = Int32(2) + idx_phys_offset
                            if phys2 >= Int32(3):
                                phys2 = phys2 - Int32(3)
                            g_start_i2 = Int32(2 * _CAND_WINDOW)
                            g_end_i2 = g_start_i2 + Int32(_CAND_WINDOW)
                            if g_end_i2 > extra_section_len:
                                g_end_i2 = extra_section_len
                            io_issue_gather_glm_mg(
                                extra_kv_cache_u8,
                                extra_row,
                                kv_fp8_addr + phys2 * idx_slot_bytes,
                                mbar_base + Int32(4),
                                g_start_i2,
                                g_end_i2,
                                Int32(self.pbs_extra),
                                stride_extra_kv_block,
                                io_lane,
                                bi=t.bi,
                                kv_smem_stride=304,
                                io_threads=self.io_threads,
                                scale_format=t.scale_format,
                                fp8_rope=False,
                                has_rope=False,
                                dsv41=True,
                                dsv41_swa=False,
                                dsv41_fp8=False,
                                coherent_loads=self.use_pdl,
                                valid_mask_dst_addr=idx_mask_base + phys2 * Int32(8),
                                use_u64_valid_mask=dsv41_idx_u64_mask,
                            )
                        if num_extra_tiles > Int32(3):
                            io_slot = Int32(0)
                            io_phase = Int32(0)
                            for lc_io_idx_rem in cutlass.range(
                                num_extra_tiles - Int32(3), unroll=1
                            ):
                                cute.arch.mbarrier_wait(
                                    idx_empty_bar + io_slot, phase=io_phase
                                )
                                next_cis = Int32(lc_io_idx_rem) + Int32(3)
                                phys_s = io_slot + idx_phys_offset
                                if phys_s >= Int32(3):
                                    phys_s = phys_s - Int32(3)
                                g_start = next_cis * Int32(_CAND_WINDOW)
                                g_end = g_start + Int32(_CAND_WINDOW)
                                if g_end > extra_section_len:
                                    g_end = extra_section_len
                                io_issue_gather_glm_mg(
                                    extra_kv_cache_u8,
                                    extra_row,
                                    kv_fp8_addr + phys_s * idx_slot_bytes,
                                    mbar_base + Int32(2) + io_slot,
                                    g_start,
                                    g_end,
                                    Int32(self.pbs_extra),
                                    stride_extra_kv_block,
                                    io_lane,
                                    bi=t.bi,
                                    kv_smem_stride=304,
                                    io_threads=self.io_threads,
                                    scale_format=t.scale_format,
                                    fp8_rope=False,
                                    has_rope=False,
                                    dsv41=True,
                                    dsv41_swa=False,
                                    dsv41_fp8=False,
                                    coherent_loads=self.use_pdl,
                                    valid_mask_dst_addr=idx_mask_base
                                    + phys_s * Int32(8),
                                    use_u64_valid_mask=dsv41_idx_u64_mask,
                                )
                                io_slot = io_slot + Int32(1)
                                if io_slot == Int32(3):
                                    io_slot = Int32(0)
                                    io_phase = io_phase ^ Int32(1)
            else:
                for lc in cutlass.range(loop_tiles, unroll=1):
                    next_lc = Int32(lc) + Int32(1)
                    if next_lc < loop_tiles:
                        buf = next_lc & Int32(1)
                        if cutlass.const_expr(has_extra):
                            if next_lc >= active_main_tiles:
                                cis = next_lc - active_main_tiles
                                g_start = cis * Int32(_CAND_WINDOW)
                                g_end = g_start + Int32(_CAND_WINDOW)
                                if g_end > extra_section_len:
                                    g_end = extra_section_len
                                if cutlass.const_expr(is_dsv41):
                                    io_issue_gather_glm_mg(
                                        extra_kv_cache_u8,
                                        extra_row,
                                        kv_fp8_addr + buf * kv_fp8_buf,
                                        mbar_base + buf,
                                        g_start,
                                        g_end,
                                        Int32(self.pbs_extra),
                                        stride_extra_kv_block,
                                        io_lane,
                                        bi=t.bi,
                                        kv_smem_stride=(
                                            L.kv_smem_stride if dsv41_fp8_pv else 304
                                        ),
                                        io_threads=_PREFILL_IO_THREADS,
                                        scale_format=t.scale_format,
                                        fp8_rope=t.fp8_rope,
                                        has_rope=has_rope,
                                        kv_sc_dst_addr=kv_sc_addr + buf * kv_sc_buf,
                                        dsv41=True,
                                        dsv41_swa=False,
                                        dsv41_fp8=dsv41_fp8_pv,
                                        ratio_dst_addr=kv_ratio_addr
                                        + buf * kv_ratio_buf,
                                        ratio_stride=L.kv_ratio_stride,
                                        coherent_loads=self.use_pdl,
                                    )
                                else:
                                    io_issue_gather_dsv4_nope(
                                        extra_kv_cache_u8,
                                        extra_row,
                                        kv_fp8_addr + buf * kv_fp8_buf,
                                        kv_sc_addr + buf * kv_sc_buf,
                                        mbar_base + buf,
                                        g_start,
                                        g_end,
                                        Int32(self.pbs_extra),
                                        stride_extra_kv_block,
                                        io_lane,
                                        bi=t.bi,
                                        kv_smem_stride=L.kv_smem_stride,
                                        io_threads=_PREFILL_IO_THREADS,
                                        coherent_loads=self.use_pdl,
                                    )
                            else:
                                g_start = next_lc * Int32(_CAND_WINDOW)
                                g_end = g_start + Int32(_CAND_WINDOW)
                                if g_end > section_len:
                                    g_end = section_len
                                if cutlass.const_expr(is_dsv41):
                                    io_issue_gather_glm_mg(
                                        kv_cache_u8,
                                        topk_row,
                                        kv_fp8_addr + buf * kv_fp8_buf,
                                        mbar_base + buf,
                                        g_start,
                                        g_end,
                                        Int32(self.page_block_size),
                                        stride_kv_block,
                                        io_lane,
                                        bi=t.bi,
                                        kv_smem_stride=544,
                                        io_threads=_PREFILL_IO_THREADS,
                                        scale_format=t.scale_format,
                                        fp8_rope=t.fp8_rope,
                                        has_rope=has_rope,
                                        kv_sc_dst_addr=kv_sc_addr + buf * kv_sc_buf,
                                        dsv41=True,
                                        dsv41_swa=True,
                                        dsv41_fp8=dsv41_fp8_pv,
                                        ratio_dst_addr=kv_ratio_addr
                                        + buf * kv_ratio_buf,
                                        ratio_stride=L.kv_ratio_stride,
                                        coherent_loads=self.use_pdl,
                                    )
                                else:
                                    io_issue_gather_dsv4_nope(
                                        kv_cache_u8,
                                        topk_row,
                                        kv_fp8_addr + buf * kv_fp8_buf,
                                        kv_sc_addr + buf * kv_sc_buf,
                                        mbar_base + buf,
                                        g_start,
                                        g_end,
                                        Int32(self.page_block_size),
                                        stride_kv_block,
                                        io_lane,
                                        bi=t.bi,
                                        kv_smem_stride=L.kv_smem_stride,
                                        io_threads=_PREFILL_IO_THREADS,
                                        coherent_loads=self.use_pdl,
                                    )
                        else:
                            g_start = next_lc * Int32(_CAND_WINDOW)
                            g_end = g_start + Int32(_CAND_WINDOW)
                            if g_end > section_len:
                                g_end = section_len
                            if cutlass.const_expr(is_glm):
                                io_issue_gather_glm_mg(
                                    kv_cache_u8,
                                    topk_row,
                                    kv_fp8_addr + buf * kv_fp8_buf,
                                    mbar_base + buf,
                                    g_start,
                                    g_end,
                                    Int32(self.page_block_size),
                                    stride_kv_block,
                                    io_lane,
                                    bi=t.bi,
                                    kv_smem_stride=(
                                        544 if is_dsv41 else L.kv_smem_stride
                                    ),
                                    io_threads=_PREFILL_IO_THREADS,
                                    scale_format=t.scale_format,
                                    fp8_rope=t.fp8_rope,
                                    has_rope=has_rope,
                                    per_token_latent_scale=t.latent_scale_per_token,
                                    kv_sc_dst_addr=kv_sc_addr + buf * kv_sc_buf,
                                    dsv41=t.model_type == ModelType.DSV41,
                                    dsv41_fp8=dsv41_fp8_pv,
                                    ratio_dst_addr=kv_ratio_addr + buf * kv_ratio_buf,
                                    ratio_stride=L.kv_ratio_stride,
                                    coherent_loads=self.use_pdl,
                                )
                            else:
                                io_issue_gather_dsv4_nope(
                                    kv_cache_u8,
                                    topk_row,
                                    kv_fp8_addr + buf * kv_fp8_buf,
                                    kv_sc_addr + buf * kv_sc_buf,
                                    mbar_base + buf,
                                    g_start,
                                    g_end,
                                    Int32(self.page_block_size),
                                    stride_kv_block,
                                    io_lane,
                                    bi=t.bi,
                                    kv_smem_stride=L.kv_smem_stride,
                                    io_threads=_PREFILL_IO_THREADS,
                                    coherent_loads=self.use_pdl,
                                )
                    cute.arch.barrier(
                        barrier_id=1, number_of_threads=self.block_threads
                    )

        else:
            if cutlass.const_expr(use_240_24_reg_budget):
                cute.arch.setmaxregister_increase(_H32_MATH_REGS)
            else:
                cute.arch.setmaxregister_increase(_MATH_REGS)
            n_acc_tiles = int(t.n_v_chunks) * int(t.nt_per_warp_xv)
            if cutlass.const_expr(bf16_qk):
                vec_q = cutlass.const_expr(
                    self.q_stride_dim == 1
                    and self.q_stride_head % 8 == 0
                    and t.d_nope % 8 == 0
                    and t.d_rope % 8 == 0
                )
                # S0 (BF16): stage Q-NoPE and Q-RoPE in shared memory using
                # streaming (.cs) 128-bit vector loads when aligned. For
                # RoPE-free DSV4.1, skip loading Q altogether on empty rows.
                if cutlass.const_expr(not has_rope):
                    if loop_tiles > Int32(0):
                        s0_load_q_bf16_to_smem_mg(
                            q_token,
                            q_nope_bf16_g0,
                            q_nope_bf16_g1,
                            q_rope_g0,
                            q_rope_g1,
                            head_base,
                            tid,
                            q_angles_row,
                            d_nope=t.d_nope,
                            d_rope=t.d_rope,
                            hpb=t.hpb,
                            q_nope_bf16_stride=L.q_nope_bf16_stride,
                            q_rope_stride=L.q_rope_stride,
                            num_threads=self.math_threads,
                            barrier_id=2,
                            n_hg=n_hg,
                            valid_hpb=self.valid_hpb,
                            vec_q=vec_q,
                            q_stride_head=self.q_stride_head,
                            fuse_rope=fuse_q_rope,
                            coherent_angles=self.use_pdl,
                            balanced_s0=dsv41_balanced_s0,
                        )
                else:
                    s0_load_q_bf16_to_smem_mg(
                        q_token,
                        q_nope_bf16_g0,
                        q_nope_bf16_g1,
                        q_rope_g0,
                        q_rope_g1,
                        head_base,
                        tid,
                        q_angles_row,
                        d_nope=t.d_nope,
                        d_rope=t.d_rope,
                        hpb=t.hpb,
                        q_nope_bf16_stride=L.q_nope_bf16_stride,
                        q_rope_stride=L.q_rope_stride,
                        num_threads=self.math_threads,
                        barrier_id=2,
                        n_hg=n_hg,
                        valid_hpb=self.valid_hpb,
                        vec_q=vec_q,
                        q_stride_head=self.q_stride_head,
                        fuse_rope=fuse_q_rope,
                        coherent_angles=self.use_pdl,
                        balanced_s0=dsv41_balanced_s0,
                    )
                if cutlass.const_expr(is_nvfp4 and has_rope):
                    # NVFP4 QK-RoPE uses the GLM B-operand packing, so keep the
                    # Q-rope A operands as the GLM-style register ARRAYS (not
                    # the DSV4 scalar snapshot). W_FP8 is then free for the
                    # BF16 P staging in S5/S6.
                    q_rope_regs0 = preload_q_rope_regs_mg(
                        q_rope_g0,
                        lane,
                        d_rope=t.d_rope,
                        q_rope_stride=L.q_rope_stride,
                    )
                    if cutlass.const_expr(n_hg == 2):
                        q_rope_regs1 = preload_q_rope_regs_mg(
                            q_rope_g1,
                            lane,
                            d_rope=t.d_rope,
                            q_rope_stride=L.q_rope_stride,
                        )
                    else:
                        q_rope_regs1 = q_rope_regs0  # never read when n_hg==1.
                    cute.arch.barrier(barrier_id=2, number_of_threads=self.math_threads)
                elif cutlass.const_expr(not is_nvfp4 and not reload_bf16_qrope):
                    (
                        q000,
                        q001,
                        q002,
                        q003,
                        q010,
                        q011,
                        q012,
                        q013,
                        q020,
                        q021,
                        q022,
                        q023,
                        q030,
                        q031,
                        q032,
                        q033,
                    ) = preload_q_rope_regs_mg(
                        q_rope_g0,
                        lane,
                        d_rope=t.d_rope,
                        q_rope_stride=L.q_rope_stride,
                    )
                    if cutlass.const_expr(n_hg == 2):
                        (
                            q100,
                            q101,
                            q102,
                            q103,
                            q110,
                            q111,
                            q112,
                            q113,
                            q120,
                            q121,
                            q122,
                            q123,
                            q130,
                            q131,
                            q132,
                            q133,
                        ) = preload_q_rope_regs_mg(
                            q_rope_g1,
                            lane,
                            d_rope=t.d_rope,
                            q_rope_stride=L.q_rope_stride,
                        )
                    else:
                        # Group 1 is const-expr elided, but bind its scalar
                        # operands so both specializations trace one function.
                        q100, q101, q102, q103 = q000, q001, q002, q003
                        q110, q111, q112, q113 = q010, q011, q012, q013
                        q120, q121, q122, q123 = q020, q021, q022, q023
                        q130, q131, q132, q133 = q030, q031, q032, q033
                    cute.arch.barrier(barrier_id=2, number_of_threads=self.math_threads)
            else:
                if cutlass.const_expr(
                    is_glm_next_fp8
                    and self.q_stride_dim == 1
                    and self.q_stride_head % 8 == 0
                ):
                    s0_quantize_q_to_smem_glm_next_mg(
                        q_token,
                        q_fp8_g0,
                        q_fp8_g1,
                        q_sc_g0,
                        q_sc_g1,
                        head_base,
                        Int32(self.valid_hpb),
                        sm_scale_log2,
                        tid,
                        quant_tile=t.quant_tile,
                        num_scales=t.num_scales,
                        hpb=t.hpb,
                        q_nope_stride=t.q_nope_stride,
                        num_threads=self.math_threads,
                        barrier_id=2,
                        n_hg=n_hg,
                    )
                else:
                    s0_quantize_q_to_smem(
                        q_token,
                        q_fp8_g0,
                        q_sc_g0,
                        q_rope_g0,
                        amax_view,
                        head_base,
                        Int32(self.valid_hpb),
                        tid,
                        d_nope=t.d_nope,
                        d_rope=t.d_rope,
                        d_qk=t.d_nope + t.d_rope,
                        quant_tile=t.quant_tile,
                        num_scales=t.num_scales,
                        hpb=t.hpb,
                        q_nope_stride=t.q_nope_stride,
                        q_rope_stride=L.q_rope_stride,
                        num_threads=self.math_threads,
                        barrier_id=2,
                        fused_subgroup_quant=fast_glm_arb,
                        coherent_q_loads=self.use_pdl,
                    )
                    if cutlass.const_expr(n_hg == 2):
                        s0_quantize_q_to_smem(
                            q_token,
                            q_fp8_g1,
                            q_sc_g1,
                            q_rope_g1,
                            amax_view,
                            head_base + Int32(t.hpb),
                            Int32(t.hpb),
                            tid,
                            d_nope=t.d_nope,
                            d_rope=t.d_rope,
                            d_qk=t.d_nope + t.d_rope,
                            quant_tile=t.quant_tile,
                            num_scales=t.num_scales,
                            hpb=t.hpb,
                            q_nope_stride=t.q_nope_stride,
                            q_rope_stride=L.q_rope_stride,
                            num_threads=self.math_threads,
                            barrier_id=2,
                            fused_subgroup_quant=fast_glm_arb,
                            coherent_q_loads=self.use_pdl,
                        )
                if cutlass.const_expr(is_glm and has_rope):
                    # GLM FP8 registerizes Q-rope (the smem scratch aliases W_FP8,
                    # only live in S0/XV-free): preload the bf16 Q-rope A operands
                    # to registers, then sync so W_FP8 is free for S6 -- exactly
                    # like the BF16 path. DSV4 FP8 keeps Q-rope in smem (no preload).
                    q_rope_regs0 = preload_q_rope_regs_mg(
                        q_rope_g0,
                        lane,
                        d_rope=t.d_rope,
                        q_rope_stride=L.q_rope_stride,
                    )
                    if cutlass.const_expr(n_hg == 2):
                        q_rope_regs1 = preload_q_rope_regs_mg(
                            q_rope_g1,
                            lane,
                            d_rope=t.d_rope,
                            q_rope_stride=L.q_rope_stride,
                        )
                    else:
                        q_rope_regs1 = q_rope_regs0  # never read when n_hg==1.
                    cute.arch.barrier(barrier_id=2, number_of_threads=self.math_threads)

            acc0_frag = cute.make_rmem_tensor(n_acc_tiles * 4, Float32)
            acc1_frag = cute.make_rmem_tensor(n_acc_tiles * 4, Float32)
            rope0_frag = cute.make_rmem_tensor(4, Float32)
            rope1_frag = cute.make_rmem_tensor(4, Float32)
            gsum0_frag = cute.make_rmem_tensor(2, Float32)
            gsum1_frag = cute.make_rmem_tensor(2, Float32)
            gmax0_frag = cute.make_rmem_tensor(2, Float32)
            gmax1_frag = cute.make_rmem_tensor(2, Float32)
            for k in cutlass.range_constexpr(n_acc_tiles * 4):
                acc0_frag[k] = Float32(0.0)
                acc1_frag[k] = Float32(0.0)
            for k in cutlass.range_constexpr(4):
                rope0_frag[k] = Float32(0.0)
                rope1_frag[k] = Float32(0.0)
            gsum0_frag[0] = Float32(0.0)
            gsum0_frag[1] = Float32(0.0)
            gsum1_frag[0] = Float32(0.0)
            gsum1_frag[1] = Float32(0.0)
            gmax0_frag[0] = Float32(-1e30)
            gmax0_frag[1] = Float32(-1e30)
            gmax1_frag[0] = Float32(-1e30)
            gmax1_frag[1] = Float32(-1e30)

            if cutlass.const_expr(not (is_dsv41 and not dsv41_fp8_pv)):
                if loop_tiles > Int32(0):
                    cute.arch.mbarrier_wait(mbar_base, phase=0)

            if cutlass.const_expr(is_dsv41 and not dsv41_fp8_pv):
                qk0_frag = cute.make_rmem_tensor(4, Float32)
                qk1_frag = cute.make_rmem_tensor(4, Float32)
                idx_slot_bytes = Int32(t.bi * 304)
                swa_slot_bytes = Int32(t.bi * 544)
                sm_p_g0 = w_fp8_addr
                sm_p_g1 = w_fp8_addr + Int32(L.sm_p_full_stride * t.hpb * 2)

                idx_phys_offset = Int32(0)
                if active_main_tiles > Int32(0):
                    if cutlass.const_expr(hybrid_dsv41_kv):
                        idx_phys_offset = Int32(2)
                    else:
                        last_swa_buf = (active_main_tiles - Int32(1)) & Int32(1)
                        if last_swa_buf == Int32(0):
                            idx_phys_offset = Int32(2)

                # ---- SWA tiles ----
                idx0_prefetched = Boolean(False)
                valid_ballot_idx0 = Int32(0)
                if cutlass.const_expr(use_swa32_pipe):
                    if swa_sub_tiles > Int32(0):
                        swa32_buf_bytes = Int32(_DSV41_SWA32_BUF_BYTES)
                        swa32_mask_base = kv_fp8_addr + Int32(
                            _DSV41_SWA32_VALID_MASK_OFF
                        )
                        if cutlass.const_expr(dsv41_swa32_smem_hole):
                            swa32_ksplit_hole = kv_fp8_addr + Int32(
                                _DSV41_SWA32_KSPLIT_HOLE_OFF
                            )
                            cute.arch.mbarrier_wait(mbar_base, phase=0)
                            valid_mask_cur = ld_shared_u32(swa32_mask_base)
                            has_live_swa = valid_mask_cur != Uint32(0)
                            is_first_live = Boolean(True)
                            if has_live_swa:
                                q00, q01, q02, q03, warp_mask_cur = (
                                    s1_qk_dsv41_swa32_mg2(
                                        q_nope_bf16_g0,
                                        q_nope_bf16_g1,
                                        kv_fp8_addr,
                                        valid_mask_cur,
                                        warp_id,
                                        lane,
                                        q_nope_bf16_stride=L.q_nope_bf16_stride,
                                        qk_prmt=dsv41_qk_prmt,
                                        ksplit=True,
                                        scratch_addr=swa32_ksplit_hole,
                                        need_pre_bar=Boolean(False),
                                        math_threads=self.math_threads,
                                    )
                                )
                                qk0_frag[0], qk0_frag[1], qk0_frag[2], qk0_frag[3] = (
                                    q00,
                                    q01,
                                    q02,
                                    q03,
                                )
                                s3_and_s4_max_dsv41_swa32_mg2(
                                    qk0_frag,
                                    warp_mask_cur,
                                    sm_scale_log2,
                                    reduce_addr,
                                    warp_id,
                                    lane,
                                    hpb=t.hpb,
                                    reduce_group_bytes=L.reduce_group_bytes,
                                    math_threads=self.math_threads,
                                )
                            else:
                                cute.arch.fence_view_async_shared()
                                cute.arch.mbarrier_arrive(swa_empty_bar)

                            if swa_sub_tiles > Int32(1):
                                for lc_s32 in cutlass.range(
                                    swa_sub_tiles - Int32(1), unroll=1
                                ):
                                    cur_s = Int32(lc_s32)
                                    cur_buf = cur_s & Int32(1)
                                    nxt_s = cur_s + Int32(1)
                                    nxt_buf = nxt_s & Int32(1)
                                    nxt_phase = (nxt_s >> Int32(1)) & Int32(1)
                                    if has_live_swa:
                                        s4_exp_rescale_pack_dsv41_swa32_mg2(
                                            qk0_frag,
                                            acc0_frag,
                                            acc1_frag,
                                            gsum0_frag,
                                            gsum1_frag,
                                            gmax0_frag,
                                            gmax1_frag,
                                            reduce_addr,
                                            w_fp8_addr,
                                            warp_id,
                                            lane,
                                            hpb=t.hpb,
                                            n_acc_tiles=n_acc_tiles,
                                            sm_p_full_stride=L.sm_p_full_stride,
                                            reduce_group_bytes=L.reduce_group_bytes,
                                            math_threads=self.math_threads,
                                            skip_rescale=is_first_live,
                                        )
                                        is_first_live = Boolean(False)
                                    cute.arch.mbarrier_wait(
                                        mbar_base + nxt_buf, phase=nxt_phase
                                    )
                                    valid_mask_nxt = ld_shared_u32(
                                        swa32_mask_base + nxt_buf * Int32(4)
                                    )
                                    if has_live_swa:
                                        if valid_mask_nxt != Uint32(0):
                                            warp_mask_nxt = (
                                                s6_s1_pv_qk_interleaved_swa32_mg2(
                                                    acc0_frag,
                                                    acc1_frag,
                                                    qk0_frag,
                                                    sm_p_g0,
                                                    sm_p_g1,
                                                    q_nope_bf16_g0,
                                                    q_nope_bf16_g1,
                                                    kv_fp8_addr
                                                    + cur_buf * swa32_buf_bytes,
                                                    valid_mask_cur,
                                                    kv_fp8_addr
                                                    + nxt_buf * swa32_buf_bytes,
                                                    valid_mask_nxt,
                                                    swa32_ksplit_hole,
                                                    warp_id,
                                                    lane,
                                                    n_v_chunks=t.n_v_chunks,
                                                    quant_tile=t.quant_tile,
                                                    nt_per_warp_xv=t.nt_per_warp_xv,
                                                    n_acc_tiles=n_acc_tiles,
                                                    bi=t.bi,
                                                    q_nope_bf16_stride=L.q_nope_bf16_stride,
                                                    sm_p_stride=L.sm_p_full_stride,
                                                    math_threads=self.math_threads,
                                                    contig_pv=dsv41_contig_pv,
                                                    predeq_pv=dsv41_predeq_pv,
                                                    qk_prmt=dsv41_qk_prmt,
                                                )
                                            )
                                            cute.arch.fence_view_async_shared()
                                            cute.arch.mbarrier_arrive(
                                                swa_empty_bar + cur_buf
                                            )
                                            s3_and_s4_max_dsv41_swa32_mg2(
                                                qk0_frag,
                                                warp_mask_nxt,
                                                sm_scale_log2,
                                                reduce_addr,
                                                warp_id,
                                                lane,
                                                hpb=t.hpb,
                                                reduce_group_bytes=L.reduce_group_bytes,
                                                math_threads=self.math_threads,
                                            )
                                            valid_mask_cur = valid_mask_nxt
                                        else:
                                            acc0_dr = [
                                                [
                                                    acc0_frag[at * 4 + 0],
                                                    acc0_frag[at * 4 + 1],
                                                    acc0_frag[at * 4 + 2],
                                                    acc0_frag[at * 4 + 3],
                                                ]
                                                for at in range(n_acc_tiles)
                                            ]
                                            acc1_dr = [
                                                [
                                                    acc1_frag[at * 4 + 0],
                                                    acc1_frag[at * 4 + 1],
                                                    acc1_frag[at * 4 + 2],
                                                    acc1_frag[at * 4 + 3],
                                                ]
                                                for at in range(n_acc_tiles)
                                            ]
                                            acc0_dr, acc1_dr = s6_xv_dsv41_source_mg2(
                                                acc0_dr,
                                                acc1_dr,
                                                sm_p_g0,
                                                sm_p_g1,
                                                kv_fp8_addr
                                                + cur_buf * swa32_buf_bytes,
                                                warp_id,
                                                lane,
                                                n_v_chunks=t.n_v_chunks,
                                                v_chunk=t.quant_tile,
                                                bi=t.bi,
                                                n_warps=8,
                                                nt_per_warp_xv=t.nt_per_warp_xv,
                                                sm_p_stride=L.sm_p_full_stride,
                                                swa=True,
                                                n_hg=2,
                                                ks_start=0,
                                                ks_end=2,
                                                use_swa_valid_mask=True,
                                                swa_valid_mask=valid_mask_cur,
                                                contig_pv=dsv41_contig_pv,
                                                predeq_pv=dsv41_predeq_pv,
                                            )
                                            for at in cutlass.range_constexpr(
                                                n_acc_tiles
                                            ):
                                                acc0_frag[at * 4 + 0] = acc0_dr[at][0]
                                                acc0_frag[at * 4 + 1] = acc0_dr[at][1]
                                                acc0_frag[at * 4 + 2] = acc0_dr[at][2]
                                                acc0_frag[at * 4 + 3] = acc0_dr[at][3]
                                                acc1_frag[at * 4 + 0] = acc1_dr[at][0]
                                                acc1_frag[at * 4 + 1] = acc1_dr[at][1]
                                                acc1_frag[at * 4 + 2] = acc1_dr[at][2]
                                                acc1_frag[at * 4 + 3] = acc1_dr[at][3]
                                            cute.arch.fence_view_async_shared()
                                            cute.arch.mbarrier_arrive(
                                                swa_empty_bar + cur_buf
                                            )
                                            cute.arch.mbarrier_arrive(
                                                swa_empty_bar + nxt_buf
                                            )
                                            has_live_swa = Boolean(False)
                                    else:
                                        if valid_mask_nxt != Uint32(0):
                                            q00, q01, q02, q03, warp_mask_nxt = (
                                                s1_qk_dsv41_swa32_mg2(
                                                    q_nope_bf16_g0,
                                                    q_nope_bf16_g1,
                                                    kv_fp8_addr
                                                    + nxt_buf * swa32_buf_bytes,
                                                    valid_mask_nxt,
                                                    warp_id,
                                                    lane,
                                                    q_nope_bf16_stride=L.q_nope_bf16_stride,
                                                    qk_prmt=dsv41_qk_prmt,
                                                    ksplit=True,
                                                    scratch_addr=swa32_ksplit_hole,
                                                    need_pre_bar=Boolean(False),
                                                    math_threads=self.math_threads,
                                                )
                                            )
                                            (
                                                qk0_frag[0],
                                                qk0_frag[1],
                                                qk0_frag[2],
                                                qk0_frag[3],
                                            ) = (q00, q01, q02, q03)
                                            s3_and_s4_max_dsv41_swa32_mg2(
                                                qk0_frag,
                                                warp_mask_nxt,
                                                sm_scale_log2,
                                                reduce_addr,
                                                warp_id,
                                                lane,
                                                hpb=t.hpb,
                                                reduce_group_bytes=L.reduce_group_bytes,
                                                math_threads=self.math_threads,
                                            )
                                            valid_mask_cur = valid_mask_nxt
                                            has_live_swa = Boolean(True)
                                        else:
                                            cute.arch.fence_view_async_shared()
                                            cute.arch.mbarrier_arrive(
                                                swa_empty_bar + nxt_buf
                                            )

                            if has_live_swa:
                                last_s = swa_sub_tiles - Int32(1)
                                last_buf = last_s & Int32(1)
                                s4_exp_rescale_pack_dsv41_swa32_mg2(
                                    qk0_frag,
                                    acc0_frag,
                                    acc1_frag,
                                    gsum0_frag,
                                    gsum1_frag,
                                    gmax0_frag,
                                    gmax1_frag,
                                    reduce_addr,
                                    w_fp8_addr,
                                    warp_id,
                                    lane,
                                    hpb=t.hpb,
                                    n_acc_tiles=n_acc_tiles,
                                    sm_p_full_stride=L.sm_p_full_stride,
                                    reduce_group_bytes=L.reduce_group_bytes,
                                    math_threads=self.math_threads,
                                    skip_rescale=is_first_live,
                                )
                                if (
                                    cutlass.const_expr(
                                        has_extra and dsv41_swa32_interleave
                                    )
                                    and num_extra_tiles > Int32(0)
                                ):
                                    valid_ballot_idx0 = (
                                        s6_swa32_ks1_s1_idx0_interleaved_mg2(
                                            acc0_frag,
                                            acc1_frag,
                                            qk0_frag,
                                            qk1_frag,
                                            sm_p_g0,
                                            sm_p_g1,
                                            q_nope_bf16_g0,
                                            q_nope_bf16_g1,
                                            kv_fp8_addr
                                            + last_buf * swa32_buf_bytes,
                                            valid_mask_cur,
                                            kv_fp8_addr
                                            + Int32(2) * idx_slot_bytes,
                                            mbar_base + Int32(2),
                                            Int32(0),
                                            warp_first_cand,
                                            warp_id,
                                            lane,
                                            num_scales=t.num_scales,
                                            quant_tile=t.quant_tile,
                                            n_v_chunks=t.n_v_chunks,
                                            nt_per_warp_xv=t.nt_per_warp_xv,
                                            n_acc_tiles=n_acc_tiles,
                                            bi=t.bi,
                                            q_nope_bf16_stride=L.q_nope_bf16_stride,
                                            sm_p_stride=L.sm_p_full_stride,
                                            contig_pv=dsv41_contig_pv,
                                            predeq_pv=dsv41_predeq_pv,
                                            qk_prmt=dsv41_qk_prmt,
                                            use_idx_u64_mask=dsv41_idx_u64_mask,
                                            idx_mask_idx0_addr=idx_mask_base
                                            + Int32(16),
                                        )
                                    )
                                    idx0_prefetched = Boolean(True)
                                else:
                                    acc0_ep_s = [
                                        [
                                            acc0_frag[at * 4 + 0],
                                            acc0_frag[at * 4 + 1],
                                            acc0_frag[at * 4 + 2],
                                            acc0_frag[at * 4 + 3],
                                        ]
                                        for at in range(n_acc_tiles)
                                    ]
                                    acc1_ep_s = [
                                        [
                                            acc1_frag[at * 4 + 0],
                                            acc1_frag[at * 4 + 1],
                                            acc1_frag[at * 4 + 2],
                                            acc1_frag[at * 4 + 3],
                                        ]
                                        for at in range(n_acc_tiles)
                                    ]
                                    acc0_ep_s, acc1_ep_s = s6_xv_dsv41_source_mg2(
                                        acc0_ep_s,
                                        acc1_ep_s,
                                        sm_p_g0,
                                        sm_p_g1,
                                        kv_fp8_addr + last_buf * swa32_buf_bytes,
                                        warp_id,
                                        lane,
                                        n_v_chunks=t.n_v_chunks,
                                        v_chunk=t.quant_tile,
                                        bi=t.bi,
                                        n_warps=8,
                                        nt_per_warp_xv=t.nt_per_warp_xv,
                                        sm_p_stride=L.sm_p_full_stride,
                                        swa=True,
                                        n_hg=2,
                                        ks_start=0,
                                        ks_end=2,
                                        use_swa_valid_mask=True,
                                        swa_valid_mask=valid_mask_cur,
                                        contig_pv=dsv41_contig_pv,
                                        predeq_pv=dsv41_predeq_pv,
                                    )
                                    for at in cutlass.range_constexpr(n_acc_tiles):
                                        acc0_frag[at * 4 + 0] = acc0_ep_s[at][0]
                                        acc0_frag[at * 4 + 1] = acc0_ep_s[at][1]
                                        acc0_frag[at * 4 + 2] = acc0_ep_s[at][2]
                                        acc0_frag[at * 4 + 3] = acc0_ep_s[at][3]
                                        acc1_frag[at * 4 + 0] = acc1_ep_s[at][0]
                                        acc1_frag[at * 4 + 1] = acc1_ep_s[at][1]
                                        acc1_frag[at * 4 + 2] = acc1_ep_s[at][2]
                                        acc1_frag[at * 4 + 3] = acc1_ep_s[at][3]
                                cute.arch.fence_view_async_shared()
                                cute.arch.mbarrier_arrive(swa_empty_bar + last_buf)
                        else:
                            has_prior_pv = Boolean(False)
                            for lc_s32 in cutlass.range(swa_sub_tiles, unroll=1):
                                ci_s32 = Int32(lc_s32)
                                buf_s32 = ci_s32 & Int32(1)
                                phase_s32 = (ci_s32 >> Int32(1)) & Int32(1)
                                cute.arch.mbarrier_wait(
                                    mbar_base + buf_s32, phase=phase_s32
                                )
                                valid_mask_s32 = ld_shared_u32(
                                    swa32_mask_base + buf_s32 * Int32(4)
                                )
                                if valid_mask_s32 != Uint32(0):
                                    if cutlass.const_expr(
                                        has_extra and dsv41_swa32_interleave
                                    ):
                                        do_interleave_idx0 = (
                                            (ci_s32 + Int32(1)) == swa_sub_tiles
                                        ) & (num_extra_tiles > Int32(0))
                                        if do_interleave_idx0:
                                            _run_dsv41_bf16_swa32_subtile(
                                                q_nope_bf16_g0,
                                                q_nope_bf16_g1,
                                                kv_fp8_addr
                                                + buf_s32 * swa32_buf_bytes,
                                                valid_mask_s32,
                                                reduce_addr,
                                                w_fp8_addr,
                                                acc0_frag,
                                                acc1_frag,
                                                gsum0_frag,
                                                gsum1_frag,
                                                gmax0_frag,
                                                gmax1_frag,
                                                sm_scale_log2,
                                                warp_id,
                                                lane,
                                                n_v_chunks=t.n_v_chunks,
                                                quant_tile=t.quant_tile,
                                                nt_per_warp_xv=t.nt_per_warp_xv,
                                                n_acc_tiles=n_acc_tiles,
                                                bi=t.bi,
                                                hpb=t.hpb,
                                                q_nope_bf16_stride=L.q_nope_bf16_stride,
                                                sm_p_full_stride=L.sm_p_full_stride,
                                                reduce_group_bytes=L.reduce_group_bytes,
                                                math_threads=self.math_threads,
                                                contig_pv=dsv41_contig_pv,
                                                predeq_pv=dsv41_predeq_pv,
                                                qk_prmt=dsv41_qk_prmt,
                                                swa32_ksplit=dsv41_swa32_ksplit,
                                                need_pre_bar=has_prior_pv,
                                                skip_pv=True,
                                            )
                                            valid_ballot_idx0 = (
                                                s6_swa32_ks1_s1_idx0_interleaved_mg2(
                                                    acc0_frag,
                                                    acc1_frag,
                                                    qk0_frag,
                                                    qk1_frag,
                                                    sm_p_g0,
                                                    sm_p_g1,
                                                    q_nope_bf16_g0,
                                                    q_nope_bf16_g1,
                                                    kv_fp8_addr
                                                    + buf_s32 * swa32_buf_bytes,
                                                    valid_mask_s32,
                                                    kv_fp8_addr
                                                    + Int32(2) * idx_slot_bytes,
                                                    mbar_base + Int32(2),
                                                    Int32(0),
                                                    warp_first_cand,
                                                    warp_id,
                                                    lane,
                                                    num_scales=t.num_scales,
                                                    quant_tile=t.quant_tile,
                                                    n_v_chunks=t.n_v_chunks,
                                                    nt_per_warp_xv=t.nt_per_warp_xv,
                                                    n_acc_tiles=n_acc_tiles,
                                                    bi=t.bi,
                                                    q_nope_bf16_stride=L.q_nope_bf16_stride,
                                                    sm_p_stride=L.sm_p_full_stride,
                                                    contig_pv=dsv41_contig_pv,
                                                    predeq_pv=dsv41_predeq_pv,
                                                    qk_prmt=dsv41_qk_prmt,
                                                    use_idx_u64_mask=dsv41_idx_u64_mask,
                                                    idx_mask_idx0_addr=idx_mask_base
                                                    + Int32(16),
                                                )
                                            )
                                            idx0_prefetched = Boolean(True)
                                        else:
                                            _run_dsv41_bf16_swa32_subtile(
                                                q_nope_bf16_g0,
                                                q_nope_bf16_g1,
                                                kv_fp8_addr
                                                + buf_s32 * swa32_buf_bytes,
                                                valid_mask_s32,
                                                reduce_addr,
                                                w_fp8_addr,
                                                acc0_frag,
                                                acc1_frag,
                                                gsum0_frag,
                                                gsum1_frag,
                                                gmax0_frag,
                                                gmax1_frag,
                                                sm_scale_log2,
                                                warp_id,
                                                lane,
                                                n_v_chunks=t.n_v_chunks,
                                                quant_tile=t.quant_tile,
                                                nt_per_warp_xv=t.nt_per_warp_xv,
                                                n_acc_tiles=n_acc_tiles,
                                                bi=t.bi,
                                                hpb=t.hpb,
                                                q_nope_bf16_stride=L.q_nope_bf16_stride,
                                                sm_p_full_stride=L.sm_p_full_stride,
                                                reduce_group_bytes=L.reduce_group_bytes,
                                                math_threads=self.math_threads,
                                                contig_pv=dsv41_contig_pv,
                                                predeq_pv=dsv41_predeq_pv,
                                                qk_prmt=dsv41_qk_prmt,
                                                swa32_ksplit=dsv41_swa32_ksplit,
                                                need_pre_bar=has_prior_pv,
                                            )
                                    else:
                                        _run_dsv41_bf16_swa32_subtile(
                                            q_nope_bf16_g0,
                                            q_nope_bf16_g1,
                                            kv_fp8_addr + buf_s32 * swa32_buf_bytes,
                                            valid_mask_s32,
                                            reduce_addr,
                                            w_fp8_addr,
                                            acc0_frag,
                                            acc1_frag,
                                            gsum0_frag,
                                            gsum1_frag,
                                            gmax0_frag,
                                            gmax1_frag,
                                            sm_scale_log2,
                                            warp_id,
                                            lane,
                                            n_v_chunks=t.n_v_chunks,
                                            quant_tile=t.quant_tile,
                                            nt_per_warp_xv=t.nt_per_warp_xv,
                                            n_acc_tiles=n_acc_tiles,
                                            bi=t.bi,
                                            hpb=t.hpb,
                                            q_nope_bf16_stride=L.q_nope_bf16_stride,
                                            sm_p_full_stride=L.sm_p_full_stride,
                                            reduce_group_bytes=L.reduce_group_bytes,
                                            math_threads=self.math_threads,
                                            contig_pv=dsv41_contig_pv,
                                            predeq_pv=dsv41_predeq_pv,
                                            qk_prmt=dsv41_qk_prmt,
                                            swa32_ksplit=dsv41_swa32_ksplit,
                                            need_pre_bar=has_prior_pv,
                                        )
                                    has_prior_pv = Boolean(True)
                                # #200 WAR fence: ensure generic SMEM reads complete
                                # before async TMA reuse of SWA sub-buffer or Indexed slots.
                                cute.arch.fence_view_async_shared()
                                cute.arch.mbarrier_arrive(swa_empty_bar + buf_s32)
                elif active_main_tiles > Int32(0):
                    if cutlass.const_expr(not hybrid_dsv41_kv and self.swa_pipe):
                        # 2-stage register-recycled SWA MXFP8 pipeline:
                        # Prologue: wait(buf 0, phase 0) -> QK(0) -> S3(0) -> S4_max(0) + BAR(3).
                        cute.arch.mbarrier_wait(mbar_base, phase=0)
                        qk0_ps = [
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        ]
                        qk1_ps = [
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        ]
                        qk0_ps, qk1_ps, valid_ballot_swa = s1_qk_dsv41_source_mg2(
                            qk0_ps,
                            qk1_ps,
                            q_nope_bf16_g0,
                            q_nope_bf16_g1,
                            kv_fp8_addr,
                            warp_first_cand,
                            lane,
                            num_scales=t.num_scales,
                            quant_tile=t.quant_tile,
                            q_nope_bf16_stride=L.q_nope_bf16_stride,
                            swa=True,
                            n_hg=n_hg,
                        )
                        qk0_frag[0], qk0_frag[1], qk0_frag[2], qk0_frag[3] = (
                            qk0_ps[0],
                            qk0_ps[1],
                            qk0_ps[2],
                            qk0_ps[3],
                        )
                        if cutlass.const_expr(n_hg == 2):
                            qk1_frag[0], qk1_frag[1], qk1_frag[2], qk1_frag[3] = (
                                qk1_ps[0],
                                qk1_ps[1],
                                qk1_ps[2],
                                qk1_ps[3],
                            )
                        s3_mask_and_scale_dsv41_mg2(
                            qk0_frag,
                            qk1_frag,
                            valid_ballot_swa,
                            sm_scale_log2,
                            lane,
                            n_hg=n_hg,
                            valid_hpb=self.valid_hpb,
                        )
                        s4_max_store_dsv41_mg2(
                            qk0_frag,
                            qk1_frag,
                            reduce_addr,
                            warp_id,
                            lane,
                            hpb=t.hpb,
                            reduce_group_bytes=L.reduce_group_bytes,
                            num_threads=self.math_threads,
                            barrier_id=3,
                            n_hg=n_hg,
                            valid_hpb=self.valid_hpb,
                        )

                        # Steady state: S4_exp_pack(t) -> BAR(3) ->
                        # [PV(t, ks=0..1) -> wait(t+1) -> interleaved PV(t, ks=2..3)+QK(t+1)]
                        # -> arrive(empty[t & 1]) -> S3(t+1) -> S4_max(t+1) -> BAR(3).
                        if active_main_tiles > Int32(1):
                            for lc_swa in cutlass.range(
                                active_main_tiles - Int32(1), unroll=1
                            ):
                                ci_swa = Int32(lc_swa)
                                cur_swa_buf = ci_swa & Int32(1)
                                nxt_swa = ci_swa + Int32(1)
                                nxt_swa_buf = nxt_swa & Int32(1)
                                nxt_swa_phase = (nxt_swa >> Int32(1)) & Int32(1)
                                s4_exp_rescale_pack_dsv41_mg2(
                                    qk0_frag,
                                    qk1_frag,
                                    acc0_frag,
                                    acc1_frag,
                                    gsum0_frag,
                                    gsum1_frag,
                                    gmax0_frag,
                                    gmax1_frag,
                                    reduce_addr,
                                    w_fp8_addr,
                                    warp_id,
                                    lane,
                                    hpb=t.hpb,
                                    n_acc_tiles=n_acc_tiles,
                                    sm_p_stride=L.sm_p_full_stride,
                                    reduce_group_bytes=L.reduce_group_bytes,
                                    num_threads=self.math_threads,
                                    barrier_id=3,
                                    n_hg=n_hg,
                                    valid_hpb=self.valid_hpb,
                                )
                                kv_swa_cur = kv_fp8_addr + cur_swa_buf * swa_slot_bytes
                                kv_swa_nxt = kv_fp8_addr + nxt_swa_buf * swa_slot_bytes
                                valid_ballot_swa = s6_s1_pv_qk_interleaved_swa_mg2(
                                    acc0_frag,
                                    acc1_frag,
                                    qk0_frag,
                                    qk1_frag,
                                    sm_p_g0,
                                    sm_p_g1,
                                    q_nope_bf16_g0,
                                    q_nope_bf16_g1,
                                    kv_swa_cur,
                                    kv_swa_nxt,
                                    mbar_base + nxt_swa_buf,
                                    nxt_swa_phase,
                                    warp_first_cand,
                                    warp_id,
                                    lane,
                                    num_scales=t.num_scales,
                                    quant_tile=t.quant_tile,
                                    n_v_chunks=t.n_v_chunks,
                                    nt_per_warp_xv=t.nt_per_warp_xv,
                                    n_acc_tiles=n_acc_tiles,
                                    bi=t.bi,
                                    n_warps=8,
                                    q_nope_bf16_stride=L.q_nope_bf16_stride,
                                    sm_p_stride=L.sm_p_full_stride,
                                    n_hg=n_hg,
                                    contig_pv=dsv41_contig_pv,
                                    predeq_pv=dsv41_predeq_pv,
                                )
                                # Release cur_swa_buf immediately for IO tile t+2 / indexed handoff.
                                # #198 WAR fence: ensure generic SMEM reads complete before async TMA reuse.
                                cute.arch.fence_view_async_shared()
                                cute.arch.mbarrier_arrive(
                                    swa_empty_bar + cur_swa_buf
                                )
                                s3_mask_and_scale_dsv41_mg2(
                                    qk0_frag,
                                    qk1_frag,
                                    valid_ballot_swa,
                                    sm_scale_log2,
                                    lane,
                                    n_hg=n_hg,
                                    valid_hpb=self.valid_hpb,
                                )
                                s4_max_store_dsv41_mg2(
                                    qk0_frag,
                                    qk1_frag,
                                    reduce_addr,
                                    warp_id,
                                    lane,
                                    hpb=t.hpb,
                                    reduce_group_bytes=L.reduce_group_bytes,
                                    num_threads=self.math_threads,
                                    barrier_id=3,
                                    n_hg=n_hg,
                                    valid_hpb=self.valid_hpb,
                                )

                        # Epilogue: drain final SWA tile (active_main_tiles - 1).
                        s4_exp_rescale_pack_dsv41_mg2(
                            qk0_frag,
                            qk1_frag,
                            acc0_frag,
                            acc1_frag,
                            gsum0_frag,
                            gsum1_frag,
                            gmax0_frag,
                            gmax1_frag,
                            reduce_addr,
                            w_fp8_addr,
                            warp_id,
                            lane,
                            hpb=t.hpb,
                            n_acc_tiles=n_acc_tiles,
                            sm_p_stride=L.sm_p_full_stride,
                            reduce_group_bytes=L.reduce_group_bytes,
                            num_threads=self.math_threads,
                            barrier_id=3,
                            n_hg=n_hg,
                            valid_hpb=self.valid_hpb,
                        )
                        last_swa_buf_ep = (active_main_tiles - Int32(1)) & Int32(1)
                        kv_swa_last = kv_fp8_addr + last_swa_buf_ep * swa_slot_bytes
                        acc0_swa_ep = [
                            [
                                acc0_frag[at * 4 + 0],
                                acc0_frag[at * 4 + 1],
                                acc0_frag[at * 4 + 2],
                                acc0_frag[at * 4 + 3],
                            ]
                            for at in range(n_acc_tiles)
                        ]
                        acc1_swa_ep = [
                            [
                                acc1_frag[at * 4 + 0],
                                acc1_frag[at * 4 + 1],
                                acc1_frag[at * 4 + 2],
                                acc1_frag[at * 4 + 3],
                            ]
                            for at in range(n_acc_tiles)
                        ]
                        acc0_swa_ep, acc1_swa_ep = s6_xv_dsv41_source_mg2(
                            acc0_swa_ep,
                            acc1_swa_ep,
                            sm_p_g0,
                            sm_p_g1,
                            kv_swa_last,
                            warp_id,
                            lane,
                            n_v_chunks=t.n_v_chunks,
                            v_chunk=t.quant_tile,
                            bi=t.bi,
                            n_warps=8,
                            nt_per_warp_xv=t.nt_per_warp_xv,
                            sm_p_stride=L.sm_p_full_stride,
                            swa=True,
                            n_hg=n_hg,
                            ks_start=0,
                            ks_end=4,
                            contig_pv=dsv41_contig_pv,
                            predeq_pv=dsv41_predeq_pv,
                        )
                        for at in cutlass.range_constexpr(n_acc_tiles):
                            acc0_frag[at * 4 + 0] = acc0_swa_ep[at][0]
                            acc0_frag[at * 4 + 1] = acc0_swa_ep[at][1]
                            acc0_frag[at * 4 + 2] = acc0_swa_ep[at][2]
                            acc0_frag[at * 4 + 3] = acc0_swa_ep[at][3]
                        if cutlass.const_expr(n_hg == 2):
                            for at in cutlass.range_constexpr(n_acc_tiles):
                                acc1_frag[at * 4 + 0] = acc1_swa_ep[at][0]
                                acc1_frag[at * 4 + 1] = acc1_swa_ep[at][1]
                                acc1_frag[at * 4 + 2] = acc1_swa_ep[at][2]
                                acc1_frag[at * 4 + 3] = acc1_swa_ep[at][3]
                        cute.arch.fence_view_async_shared()
                        cute.arch.mbarrier_arrive(swa_empty_bar + last_swa_buf_ep)
                    else:
                        for lc_swa in cutlass.range(active_main_tiles, unroll=1):
                            ci_swa = Int32(lc_swa)
                            buf_swa = ci_swa & Int32(1)
                            phase_swa = (ci_swa >> Int32(1)) & Int32(1)
                            cute.arch.mbarrier_wait(
                                mbar_base + buf_swa, phase=phase_swa
                            )
                            if cutlass.const_expr(hybrid_dsv41_kv):
                                kv_swa_b = kv_fp8_addr
                            else:
                                kv_swa_b = kv_fp8_addr + buf_swa * swa_slot_bytes
                            _run_dsv41_bf16_tile(
                                q_nope_bf16_g0,
                                q_nope_bf16_g1,
                                kv_swa_b,
                                reduce_addr,
                                w_fp8_addr,
                                acc0_frag,
                                acc1_frag,
                                qk0_frag,
                                qk1_frag,
                                gsum0_frag,
                                gsum1_frag,
                                gmax0_frag,
                                gmax1_frag,
                                sm_scale_log2,
                                warp_first_cand,
                                warp_id,
                                lane,
                                num_scales=t.num_scales,
                                quant_tile=t.quant_tile,
                                n_v_chunks=t.n_v_chunks,
                                nt_per_warp_xv=t.nt_per_warp_xv,
                                n_acc_tiles=n_acc_tiles,
                                bi=t.bi,
                                hpb=t.hpb,
                                valid_hpb=self.valid_hpb,
                                q_nope_bf16_stride=L.q_nope_bf16_stride,
                                sm_p_full_stride=L.sm_p_full_stride,
                                reduce_group_bytes=L.reduce_group_bytes,
                                math_threads=self.math_threads,
                                swa=True,
                                n_hg=n_hg,
                                contig_pv=dsv41_contig_pv,
                                predeq_pv=dsv41_predeq_pv,
                            )
                            cute.arch.fence_view_async_shared()
                            if cutlass.const_expr(hybrid_dsv41_kv):
                                cute.arch.barrier(
                                    barrier_id=1, number_of_threads=self.block_threads
                                )
                            else:
                                cute.arch.mbarrier_arrive(swa_empty_bar + buf_swa)
                    if cutlass.const_expr(not hybrid_dsv41_kv and has_extra):
                        if num_extra_tiles > Int32(0):
                            cute.arch.fence_view_async_shared()
                            cute.arch.barrier(
                                barrier_id=1, number_of_threads=self.block_threads
                            )

                # ---- Indexed NVFP4 3-stage register-recycled pipeline ----
                if cutlass.const_expr(has_extra):
                    if num_extra_tiles > Int32(0):
                        cur_slot = Int32(0)
                        cur_phase = Int32(0)
                        nxt_slot = Int32(1)
                        nxt_phase = Int32(0)

                        # Prologue: QK(0) -> reg-only S3(0) -> S4_max(0) + BAR(3).
                        valid_ballot = valid_ballot_idx0
                        if not idx0_prefetched:
                            cute.arch.mbarrier_wait(mbar_base + Int32(2), phase=0)
                            kv_cur0 = kv_fp8_addr + idx_phys_offset * idx_slot_bytes
                            qk0_p = [
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                            ]
                            qk1_p = [
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                            ]
                            qk0_p, qk1_p, valid_ballot = s1_qk_dsv41_source_mg2(
                                qk0_p,
                                qk1_p,
                                q_nope_bf16_g0,
                                q_nope_bf16_g1,
                                kv_cur0,
                                warp_first_cand,
                                lane,
                                num_scales=t.num_scales,
                                quant_tile=t.quant_tile,
                                q_nope_bf16_stride=L.q_nope_bf16_stride,
                                swa=False,
                                n_hg=n_hg,
                                qk_prmt=dsv41_qk_prmt,
                                use_idx_u64_mask=dsv41_idx_u64_mask,
                                idx_mask_addr=idx_mask_base
                                + idx_phys_offset * Int32(8),
                            )
                            qk0_frag[0], qk0_frag[1], qk0_frag[2], qk0_frag[3] = (
                                qk0_p[0],
                                qk0_p[1],
                                qk0_p[2],
                                qk0_p[3],
                            )
                            if cutlass.const_expr(n_hg == 2):
                                qk1_frag[0], qk1_frag[1], qk1_frag[2], qk1_frag[3] = (
                                    qk1_p[0],
                                    qk1_p[1],
                                    qk1_p[2],
                                    qk1_p[3],
                                )
                        s3_mask_and_scale_dsv41_mg2(
                            qk0_frag,
                            qk1_frag,
                            valid_ballot,
                            sm_scale_log2,
                            lane,
                            n_hg=n_hg,
                            valid_hpb=self.valid_hpb,
                        )
                        s4_max_store_dsv41_mg2(
                            qk0_frag,
                            qk1_frag,
                            reduce_addr,
                            warp_id,
                            lane,
                            hpb=t.hpb,
                            reduce_group_bytes=L.reduce_group_bytes,
                            num_threads=self.math_threads,
                            barrier_id=3,
                            n_hg=n_hg,
                            valid_hpb=self.valid_hpb,
                        )

                        # Steady state: S4_exp_pack(t) -> BAR(3) ->
                        # [PV(t, ks=0..1) -> wait(t+1) -> interleaved PV(t, ks=2..3)+QK(t+1)]
                        # -> arrive(empty[t]) -> S3(t+1) -> S4_max(t+1) -> BAR(3).
                        if num_extra_tiles > Int32(1):
                            for lc_idx in cutlass.range(
                                num_extra_tiles - Int32(1), unroll=1
                            ):
                                s4_exp_rescale_pack_dsv41_mg2(
                                    qk0_frag,
                                    qk1_frag,
                                    acc0_frag,
                                    acc1_frag,
                                    gsum0_frag,
                                    gsum1_frag,
                                    gmax0_frag,
                                    gmax1_frag,
                                    reduce_addr,
                                    w_fp8_addr,
                                    warp_id,
                                    lane,
                                    hpb=t.hpb,
                                    n_acc_tiles=n_acc_tiles,
                                    sm_p_stride=L.sm_p_full_stride,
                                    reduce_group_bytes=L.reduce_group_bytes,
                                    num_threads=self.math_threads,
                                    barrier_id=3,
                                    n_hg=n_hg,
                                    valid_hpb=self.valid_hpb,
                                )
                                phys_cur = cur_slot + idx_phys_offset
                                if phys_cur >= Int32(3):
                                    phys_cur = phys_cur - Int32(3)
                                phys_nxt = nxt_slot + idx_phys_offset
                                if phys_nxt >= Int32(3):
                                    phys_nxt = phys_nxt - Int32(3)
                                kv_cur = kv_fp8_addr + phys_cur * idx_slot_bytes
                                kv_nxt = kv_fp8_addr + phys_nxt * idx_slot_bytes

                                valid_ballot = s6_s1_pv_qk_interleaved_indexed_mg2(
                                    acc0_frag,
                                    acc1_frag,
                                    qk0_frag,
                                    qk1_frag,
                                    sm_p_g0,
                                    sm_p_g1,
                                    q_nope_bf16_g0,
                                    q_nope_bf16_g1,
                                    kv_cur,
                                    kv_nxt,
                                    mbar_base + Int32(2) + nxt_slot,
                                    nxt_phase,
                                    warp_first_cand,
                                    warp_id,
                                    lane,
                                    num_scales=t.num_scales,
                                    quant_tile=t.quant_tile,
                                    n_v_chunks=t.n_v_chunks,
                                    nt_per_warp_xv=t.nt_per_warp_xv,
                                    n_acc_tiles=n_acc_tiles,
                                    bi=t.bi,
                                    n_warps=8,
                                    q_nope_bf16_stride=L.q_nope_bf16_stride,
                                    sm_p_stride=L.sm_p_full_stride,
                                    n_hg=n_hg,
                                    contig_pv=dsv41_contig_pv,
                                    predeq_pv=dsv41_predeq_pv,
                                    predeq_lop3=dsv41_predeq_lop3,
                                    nvfp4_b2=dsv41_nvfp4_b2,
                                    qk_prmt=dsv41_qk_prmt,
                                    idx_interleave_32=dsv41_idx_interleave_32,
                                    use_idx_u64_mask=dsv41_idx_u64_mask,
                                    idx_mask_cur_addr=idx_mask_base
                                    + phys_cur * Int32(8),
                                    idx_mask_nxt_addr=idx_mask_base
                                    + phys_nxt * Int32(8),
                                )
                                # Release cur_slot immediately for IO tile t+3.
                                # #198 WAR fence: ensure generic SMEM reads complete before async TMA reuse.
                                cute.arch.fence_view_async_shared()
                                cute.arch.mbarrier_arrive(idx_empty_bar + cur_slot)
                                s3_mask_and_scale_dsv41_mg2(
                                    qk0_frag,
                                    qk1_frag,
                                    valid_ballot,
                                    sm_scale_log2,
                                    lane,
                                    n_hg=n_hg,
                                    valid_hpb=self.valid_hpb,
                                )
                                s4_max_store_dsv41_mg2(
                                    qk0_frag,
                                    qk1_frag,
                                    reduce_addr,
                                    warp_id,
                                    lane,
                                    hpb=t.hpb,
                                    reduce_group_bytes=L.reduce_group_bytes,
                                    num_threads=self.math_threads,
                                    barrier_id=3,
                                    n_hg=n_hg,
                                    valid_hpb=self.valid_hpb,
                                )
                                cur_slot = nxt_slot
                                cur_phase = nxt_phase
                                nxt_slot = nxt_slot + Int32(1)
                                if nxt_slot == Int32(3):
                                    nxt_slot = Int32(0)
                                    nxt_phase = nxt_phase ^ Int32(1)

                        # Epilogue: drain final Indexed tile (num_extra_tiles - 1).
                        s4_exp_rescale_pack_dsv41_mg2(
                            qk0_frag,
                            qk1_frag,
                            acc0_frag,
                            acc1_frag,
                            gsum0_frag,
                            gsum1_frag,
                            gmax0_frag,
                            gmax1_frag,
                            reduce_addr,
                            w_fp8_addr,
                            warp_id,
                            lane,
                            hpb=t.hpb,
                            n_acc_tiles=n_acc_tiles,
                            sm_p_stride=L.sm_p_full_stride,
                            reduce_group_bytes=L.reduce_group_bytes,
                            num_threads=self.math_threads,
                            barrier_id=3,
                            n_hg=n_hg,
                            valid_hpb=self.valid_hpb,
                        )
                        phys_last = cur_slot + idx_phys_offset
                        if phys_last >= Int32(3):
                            phys_last = phys_last - Int32(3)
                        kv_last = kv_fp8_addr + phys_last * idx_slot_bytes
                        acc0_ep = [
                            [
                                acc0_frag[at * 4 + 0],
                                acc0_frag[at * 4 + 1],
                                acc0_frag[at * 4 + 2],
                                acc0_frag[at * 4 + 3],
                            ]
                            for at in range(n_acc_tiles)
                        ]
                        acc1_ep = [
                            [
                                acc1_frag[at * 4 + 0],
                                acc1_frag[at * 4 + 1],
                                acc1_frag[at * 4 + 2],
                                acc1_frag[at * 4 + 3],
                            ]
                            for at in range(n_acc_tiles)
                        ]
                        acc0_ep, acc1_ep = s6_xv_dsv41_source_mg2(
                            acc0_ep,
                            acc1_ep,
                            sm_p_g0,
                            sm_p_g1,
                            kv_last,
                            warp_id,
                            lane,
                            n_v_chunks=t.n_v_chunks,
                            v_chunk=t.quant_tile,
                            bi=t.bi,
                            n_warps=8,
                            nt_per_warp_xv=t.nt_per_warp_xv,
                            sm_p_stride=L.sm_p_full_stride,
                            swa=False,
                            n_hg=n_hg,
                            contig_pv=dsv41_contig_pv,
                            predeq_pv=dsv41_predeq_pv,
                            predeq_lop3=dsv41_predeq_lop3,
                            nvfp4_b2=dsv41_nvfp4_b2,
                            use_idx_u64_mask=dsv41_idx_u64_mask,
                            idx_mask_addr=idx_mask_base + phys_last * Int32(8),
                        )
                        for at in cutlass.range_constexpr(n_acc_tiles):
                            acc0_frag[at * 4 + 0] = acc0_ep[at][0]
                            acc0_frag[at * 4 + 1] = acc0_ep[at][1]
                            acc0_frag[at * 4 + 2] = acc0_ep[at][2]
                            acc0_frag[at * 4 + 3] = acc0_ep[at][3]
                        if cutlass.const_expr(n_hg == 2):
                            for at in cutlass.range_constexpr(n_acc_tiles):
                                acc1_frag[at * 4 + 0] = acc1_ep[at][0]
                                acc1_frag[at * 4 + 1] = acc1_ep[at][1]
                                acc1_frag[at * 4 + 2] = acc1_ep[at][2]
                                acc1_frag[at * 4 + 3] = acc1_ep[at][3]
            elif cutlass.const_expr(
                is_glm_next_fp8 and t.nt_per_warp_xv == 2 and not has_extra
            ):
                if loop_tiles > Int32(0):
                    q_sc_g0_addr = shared_ptr_to_u32(q_sc_g0.iterator)
                    q_sc_g1_addr = shared_ptr_to_u32(q_sc_g1.iterator)
                    w_head_sc_base = shared_ptr_to_u32(w_head_sc_view_all.iterator)
                    _run_glm_next_fp8_pipelined(
                        topk_row,
                        q_fp8_g0,
                        q_fp8_g1,
                        q_sc_g0_addr,
                        q_sc_g1_addr,
                        kv_fp8_addr,
                        kv_fp8_buf,
                        reduce_addr,
                        w_fp8_addr,
                        w_head_sc_base,
                        mbar_base,
                        acc0_frag,
                        acc1_frag,
                        gsum0_frag,
                        gsum1_frag,
                        gmax0_frag,
                        gmax1_frag,
                        sm_scale_log2,
                        section_len,
                        loop_tiles,
                        warp_first_cand,
                        warp_id,
                        lane,
                        num_scales=t.num_scales,
                        quant_tile=t.quant_tile,
                        n_v_chunks=t.n_v_chunks,
                        hpb=t.hpb,
                        n_acc_tiles=n_acc_tiles,
                        kv_smem_stride=L.kv_smem_stride,
                        q_nope_stride=t.q_nope_stride,
                        reduce_group_bytes=L.reduce_group_bytes,
                        n_buf=n_buf,
                        num_threads=self.math_threads,
                        barrier_id=3,
                        n_hg=n_hg,
                        valid_hpb=self.valid_hpb,
                        skip_scale=cutlass.const_expr(
                            self.q_stride_dim == 1 and self.q_stride_head % 8 == 0
                        ),
                        coherent_loads=self.use_pdl,
                    )
            else:
                for lc in cutlass.range(loop_tiles, unroll=1):
                    ci = Int32(lc)
                    split_cand_start = ci * Int32(_CAND_WINDOW)
                    sec_len_now = section_len
                    if cutlass.const_expr(has_extra):
                        if ci >= active_main_tiles:
                            cis = ci - active_main_tiles
                            split_cand_start = cis * Int32(_CAND_WINDOW)
                            sec_len_now = extra_section_len
                    split_cand_end = split_cand_start + Int32(_CAND_WINDOW)
                    if split_cand_end > sec_len_now:
                        split_cand_end = sec_len_now
                    buf = ci & Int32(1)
                    kv_fp8_b = kv_fp8_addr + buf * kv_fp8_buf
                    kv_sc_b = kv_sc_addr + buf * kv_sc_buf
                    index_base_ptr = get_ptr_as_int64(topk_row, split_cand_start)
                    if cutlass.const_expr(has_extra):
                        if ci >= active_main_tiles:
                            index_base_ptr = get_ptr_as_int64(
                                extra_row, split_cand_start
                            )

                    if cutlass.const_expr(
                        is_glm
                        and not is_dsv41
                        and not fast_glm_arb
                        and not is_glm_next_fp8
                    ):
                        zero_end = split_cand_end
                        if sec_len_now < zero_end:
                            zero_end = sec_len_now
                        entry = tid // Int32(4)
                        if entry < Int32(t.bi):
                            index = _ld_valid_global_index_i32(
                                index_base_ptr,
                                entry,
                                zero_end - split_cand_start,
                                coherent_loads=self.use_pdl,
                            )
                            if index < Int32(0):
                                for chunk in cutlass.range_constexpr(
                                    L.kv_smem_stride // 16
                                ):
                                    offset = (tid % Int32(4)) * Int32(4) + Int32(
                                        chunk * 16
                                    )
                                    st_shared_u32(
                                        kv_fp8_b
                                        + entry * Int32(L.kv_smem_stride)
                                        + offset,
                                        Uint32(0),
                                    )
                        cute.arch.barrier(
                            barrier_id=3, number_of_threads=self.math_threads
                        )

                    rope_cache = kv_cache_u8
                    rope_pbs = Int32(self.page_block_size)
                    rope_stride = stride_kv_block
                    rope_delta = Int64(0)
                    if cutlass.const_expr(has_extra):
                        if ci >= active_main_tiles:
                            rope_pbs = Int32(self.pbs_extra)
                            rope_stride = stride_extra_kv_block
                            rope_delta = get_ptr_as_int64(
                                extra_kv_cache_u8, Int64(0)
                            ) - get_ptr_as_int64(kv_cache_u8, Int64(0))

                    acc0 = [
                        [
                            acc0_frag[at * 4 + 0],
                            acc0_frag[at * 4 + 1],
                            acc0_frag[at * 4 + 2],
                            acc0_frag[at * 4 + 3],
                        ]
                        for at in range(n_acc_tiles)
                    ]
                    rope0 = [rope0_frag[0], rope0_frag[1], rope0_frag[2], rope0_frag[3]]
                    gs0 = [gsum0_frag[0], gsum0_frag[1]]
                    qk0 = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                    acc1 = [
                        [
                            acc1_frag[at * 4 + 0],
                            acc1_frag[at * 4 + 1],
                            acc1_frag[at * 4 + 2],
                            acc1_frag[at * 4 + 3],
                        ]
                        for at in range(n_acc_tiles)
                    ]
                    rope1 = [rope1_frag[0], rope1_frag[1], rope1_frag[2], rope1_frag[3]]
                    gs1 = [gsum1_frag[0], gsum1_frag[1]]
                    qk1 = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]

                    if cutlass.const_expr(dsv41_fp8_pv):
                        s0_normalize_dsv41_kv_to_fp8(
                            kv_fp8_b,
                            kv_ratio_addr + buf * kv_ratio_buf,
                            warp_id,
                            lane,
                            bi=t.bi,
                            kv_smem_stride=L.kv_smem_stride,
                            ratio_smem_stride=L.kv_ratio_stride,
                            math_warps=8,
                        )
                        cute.arch.barrier(
                            barrier_id=3, number_of_threads=self.math_threads
                        )
                        qk0, qk1 = s1_qk_nope_bf16_mg2(
                            qk0,
                            qk1,
                            q_nope_bf16_g0,
                            q_nope_bf16_g1,
                            kv_fp8_b,
                            kv_sc_b,
                            warp_first_cand,
                            lane,
                            num_scales=t.num_scales,
                            quant_tile=t.quant_tile,
                            q_nope_bf16_stride=L.q_nope_bf16_stride,
                            kv_smem_stride=L.kv_smem_stride,
                            scale_bytes_per_token=8,
                            n_hg=n_hg,
                        )
                    elif cutlass.const_expr(is_nvfp4):
                        qk0, qk1 = s1_qk_nope_nvfp4_bf16_mg2(
                            qk0,
                            qk1,
                            q_nope_bf16_g0,
                            q_nope_bf16_g1,
                            kv_fp8_b,
                            warp_first_cand,
                            lane,
                            latent_scale,
                            num_scales=t.num_scales,
                            quant_tile=t.quant_tile,
                            q_nope_bf16_stride=L.q_nope_bf16_stride,
                            kv_smem_stride=L.kv_smem_stride,
                            n_hg=n_hg,
                            latent_scale_per_token=t.latent_scale_per_token,
                            kv_sc_base_addr=kv_sc_b,
                        )
                        if cutlass.const_expr(has_rope):
                            qk0, qk1 = s2_qk_rope_regs_mg_glm(
                                qk0,
                                qk1,
                                q_rope_regs0,
                                q_rope_regs1,
                                rope_cache,
                                index_base_ptr,
                                warp_first_cand,
                                lane,
                                rope_pbs,
                                rope_stride,
                                d_rope=t.d_rope,
                                n_hg=n_hg,
                                valid_hpb=self.valid_hpb,
                                scale_format=t.scale_format,
                                fp8_rope=t.fp8_rope,
                                coherent_loads=self.use_pdl,
                            )
                    elif cutlass.const_expr(bf16_qk):
                        if cutlass.const_expr(reload_bf16_qrope):
                            if ci > Int32(0):
                                reload_q_rope_bf16_to_smem_mg(
                                    q_token,
                                    q_rope_g0,
                                    q_rope_g1,
                                    head_base,
                                    tid,
                                    d_nope=t.d_nope,
                                    d_rope=t.d_rope,
                                    q_rope_stride=L.q_rope_stride,
                                    hpb=t.hpb,
                                    num_threads=self.math_threads,
                                    barrier_id=2,
                                    n_hg=n_hg,
                                    valid_hpb=self.valid_hpb,
                                )
                        rope_entry = warp_first_cand + (lane >> Int32(2))
                        rope_idx = _ld_valid_global_index_i32(
                            index_base_ptr,
                            rope_entry,
                            split_cand_end - split_cand_start,
                            coherent_loads=self.use_pdl,
                        )
                        rope_base = _dsv4_rope_base_off(
                            rope_idx, Int32(self.page_block_size), stride_kv_block
                        )
                        rope_base_ptr = get_ptr_as_int64(kv_cache_u8, rope_base)
                        if cutlass.const_expr(has_extra):
                            if ci >= active_main_tiles:
                                rope_base = _dsv4_rope_base_off(
                                    rope_idx,
                                    Int32(self.pbs_extra),
                                    stride_extra_kv_block,
                                )
                                rope_base_ptr = get_ptr_as_int64(
                                    extra_kv_cache_u8, rope_base
                                )
                        kv_rope_regs = prefetch_kv_rope_regs_dsv4(
                            rope_base_ptr,
                            lane,
                            d_rope=t.d_rope,
                            coherent_loads=self.use_pdl,
                        )
                        qk0, qk1 = s1_qk_nope_bf16_mg2(
                            qk0,
                            qk1,
                            q_nope_bf16_g0,
                            q_nope_bf16_g1,
                            kv_fp8_b,
                            kv_sc_b,
                            warp_first_cand,
                            lane,
                            num_scales=t.num_scales,
                            quant_tile=t.quant_tile,
                            q_nope_bf16_stride=L.q_nope_bf16_stride,
                            kv_smem_stride=L.kv_smem_stride,
                            scale_bytes_per_token=8,
                            n_hg=n_hg,
                        )
                        if cutlass.const_expr(reload_bf16_qrope):
                            qk0, qk1 = s2_qk_rope_shared_prefetched_mg_dsv4(
                                qk0,
                                qk1,
                                q_rope_g0,
                                q_rope_g1,
                                kv_rope_regs,
                                lane,
                                d_rope=t.d_rope,
                                q_rope_stride=L.q_rope_stride,
                                n_hg=n_hg,
                            )
                        else:
                            qk0, qk1 = s2_qk_rope_prefetched_mg_dsv4_scalar(
                                qk0,
                                qk1,
                                q000,
                                q001,
                                q002,
                                q003,
                                q010,
                                q011,
                                q012,
                                q013,
                                q020,
                                q021,
                                q022,
                                q023,
                                q030,
                                q031,
                                q032,
                                q033,
                                q100,
                                q101,
                                q102,
                                q103,
                                q110,
                                q111,
                                q112,
                                q113,
                                q120,
                                q121,
                                q122,
                                q123,
                                q130,
                                q131,
                                q132,
                                q133,
                                kv_rope_regs,
                                n_hg=n_hg,
                            )
                    elif cutlass.const_expr(is_glm_next_fp8):
                        qk0, qk1 = s1_qk_nope_glm_next_mg2(
                            qk0,
                            qk1,
                            q_fp8_g0,
                            q_fp8_g1,
                            kv_fp8_b,
                            q_sc_g0,
                            q_sc_g1,
                            w_head_sc_view_all,
                            warp_id,
                            warp_first_cand,
                            lane,
                            tid,
                            num_scales=t.num_scales,
                            quant_tile=t.quant_tile,
                            hpb=t.hpb,
                            q_nope_stride=t.q_nope_stride,
                            kv_smem_stride=L.kv_smem_stride,
                            n_hg=n_hg,
                            valid_hpb=self.valid_hpb,
                            clear_w_head_sc=cutlass.const_expr(t.nt_per_warp_xv != 2),
                        )
                    elif cutlass.const_expr(fast_glm_arb):
                        qk0, qk1, glm_ks0, glm_ks1 = s1_qk_nope_glm_mg2(
                            qk0,
                            qk1,
                            q_fp8_g0,
                            q_fp8_g1,
                            kv_fp8_b,
                            q_sc_g0,
                            q_sc_g1,
                            warp_first_cand,
                            lane,
                            num_scales=t.num_scales,
                            quant_tile=t.quant_tile,
                            q_nope_stride=t.q_nope_stride,
                            kv_smem_stride=L.kv_smem_stride,
                            n_hg=n_hg,
                            valid_hpb=self.valid_hpb,
                        )
                        if cutlass.const_expr(has_rope):
                            qk0, qk1 = s2_qk_rope_regs_mg_glm(
                                qk0,
                                qk1,
                                q_rope_regs0,
                                q_rope_regs1,
                                rope_cache,
                                index_base_ptr,
                                warp_first_cand,
                                lane,
                                rope_pbs,
                                rope_stride,
                                d_rope=t.d_rope,
                                n_hg=n_hg,
                                valid_hpb=self.valid_hpb,
                                scale_format=t.scale_format,
                                fp8_rope=t.fp8_rope,
                                coherent_loads=self.use_pdl,
                            )
                    else:
                        qk0 = s1_qk_nope_block_scaled(
                            qk0,
                            q_fp8_g0,
                            kv_fp8_b,
                            q_sc_g0,
                            kv_sc_b,
                            warp_first_cand,
                            lane,
                            latent_scale,
                            num_scales=t.num_scales,
                            quant_tile=t.quant_tile,
                            q_nope_stride=t.q_nope_stride,
                            kv_smem_stride=L.kv_smem_stride,
                            scale_bytes_per_token=8,
                            scale_format=t.scale_format,
                            valid_hpb=self.valid_hpb,
                        )
                        if cutlass.const_expr(n_hg == 2):
                            qk1 = s1_qk_nope_block_scaled(
                                qk1,
                                q_fp8_g1,
                                kv_fp8_b,
                                q_sc_g1,
                                kv_sc_b,
                                warp_first_cand,
                                lane,
                                latent_scale,
                                num_scales=t.num_scales,
                                quant_tile=t.quant_tile,
                                q_nope_stride=t.q_nope_stride,
                                kv_smem_stride=L.kv_smem_stride,
                                scale_bytes_per_token=8,
                                scale_format=t.scale_format,
                                valid_hpb=t.hpb,
                            )
                        if cutlass.const_expr(is_glm and has_rope):
                            qk0, qk1 = s2_qk_rope_regs_mg_glm(
                                qk0,
                                qk1,
                                q_rope_regs0,
                                q_rope_regs1,
                                rope_cache,
                                index_base_ptr,
                                warp_first_cand,
                                lane,
                                rope_pbs,
                                rope_stride,
                                d_rope=t.d_rope,
                                n_hg=n_hg,
                                valid_hpb=self.valid_hpb,
                                scale_format=t.scale_format,
                                fp8_rope=t.fp8_rope,
                                coherent_loads=self.use_pdl,
                            )
                        elif cutlass.const_expr(not is_glm):
                            qk0, qk1 = s2_qk_rope_global_mg_dsv4(
                                qk0,
                                qk1,
                                q_rope_g0,
                                q_rope_g1,
                                rope_cache,
                                index_base_ptr,
                                warp_first_cand,
                                lane,
                                rope_pbs,
                                rope_stride,
                                rope_delta,
                                split_cand_end - split_cand_start,
                                d_rope=t.d_rope,
                                q_rope_stride=L.q_rope_stride,
                                n_hg=n_hg,
                                valid_hpb=self.valid_hpb,
                                coherent_loads=self.use_pdl,
                            )
                    if cutlass.const_expr(is_glm_next_fp8):
                        qk0, qk1 = s3_mask_and_scale_global_mg2(
                            qk0,
                            qk1,
                            kv_fp8_b,
                            index_base_ptr,
                            warp_first_cand,
                            split_cand_start,
                            split_cand_end,
                            sec_len_now,
                            sm_scale_log2,
                            lane,
                            kv_smem_stride=L.kv_smem_stride,
                            n_hg=n_hg,
                            valid_hpb=self.valid_hpb,
                            skip_scale=cutlass.const_expr(
                                self.q_stride_dim == 1 and self.q_stride_head % 8 == 0
                            ),
                            coherent_loads=self.use_pdl,
                        )
                    elif cutlass.const_expr(fast_glm_arb):
                        qk0, qk1, glm_ks0, glm_ks1 = s3_mask_and_scale_global_glm_mg2(
                            qk0,
                            qk1,
                            glm_ks0,
                            glm_ks1,
                            index_base_ptr,
                            warp_first_cand,
                            split_cand_start,
                            split_cand_end,
                            sec_len_now,
                            sm_scale_log2,
                            lane,
                            n_hg=n_hg,
                            coherent_loads=self.use_pdl,
                        )
                        if tid < Int32(n_hg * t.n_v_chunks * t.hpb):
                            w_head_sc_view_all[tid] = Float32(0.0)
                        # Guard against intra-warp WAR hazard between S1 LDSM
                        # reads of kv_fp8_b and in-place zeroing of invalid rows.
                        cute.arch.sync_warp()
                        entry = tid // Int32(4)
                        if entry < Int32(t.bi):
                            index = _ld_valid_global_index_i32(
                                index_base_ptr,
                                entry,
                                split_cand_end - split_cand_start,
                                coherent_loads=self.use_pdl,
                            )
                            if index < Int32(0):
                                for chunk in cutlass.range_constexpr(
                                    L.kv_smem_stride // 16
                                ):
                                    offset = (tid % Int32(4)) * Int32(4) + Int32(
                                        chunk * 16
                                    )
                                    st_shared_u32(
                                        kv_fp8_b
                                        + entry * Int32(L.kv_smem_stride)
                                        + offset,
                                        Uint32(0),
                                    )
                    else:
                        qk0 = s3_mask_and_scale_global(
                            qk0,
                            index_base_ptr,
                            warp_first_cand,
                            split_cand_start,
                            split_cand_end,
                            sec_len_now,
                            sm_scale_log2,
                            lane,
                            coherent_loads=self.use_pdl,
                        )
                        if cutlass.const_expr(n_hg == 2):
                            qk1 = s3_mask_and_scale_global(
                                qk1,
                                index_base_ptr,
                                warp_first_cand,
                                split_cand_start,
                                split_cand_end,
                                sec_len_now,
                                sm_scale_log2,
                                lane,
                                coherent_loads=self.use_pdl,
                            )
                    p0 = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                    p1 = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                    p0, p1, wr00, wr01, wr10, wr11 = s4_online_softmax_mg2(
                        qk0,
                        qk1,
                        p0,
                        p1,
                        acc0,
                        acc1,
                        rope0,
                        rope1,
                        gs0,
                        gs1,
                        acc0_frag,
                        acc1_frag,
                        rope0_frag,
                        rope1_frag,
                        gsum0_frag,
                        gsum1_frag,
                        gmax0_frag,
                        gmax1_frag,
                        reduce_addr,
                        warp_id,
                        lane,
                        tid,
                        n_v_chunks=t.n_v_chunks,
                        hpb=t.hpb,
                        n_warps=8,
                        num_threads=self.math_threads,
                        barrier_id=3,
                        n_acc_tiles=n_acc_tiles,
                        reduce_group_bytes=L.reduce_group_bytes,
                        reduce_sum_off=L.reduce_warp_sum_group_off,
                        n_hg=n_hg,
                        valid_hpb=self.valid_hpb,
                        defer_quad_sum=cutlass.const_expr(is_glm_next_fp8),
                    )
                    w_pre0 = [p0[0] * wr00, p0[1] * wr00, p0[2] * wr01, p0[3] * wr01]
                    w_pre1 = [p1[0] * wr10, p1[1] * wr10, p1[2] * wr11, p1[3] * wr11]

                    if cutlass.const_expr(dsv41_fp8_pv):
                        acc0, acc1 = s6_xv_nope_mg_dsv4(
                            w_pre0,
                            w_pre1,
                            acc0,
                            acc1,
                            kv_fp8_b,
                            kv_sc_b,
                            w_head_sc_view_all,
                            w_fp8_addr,
                            warp_id,
                            lane,
                            tid,
                            index_base_ptr,
                            split_cand_end - split_cand_start,
                            n_v_chunks=t.n_v_chunks,
                            v_chunk=t.quant_tile,
                            hpb=t.hpb,
                            bi=t.bi,
                            kv_smem_stride=L.kv_smem_stride,
                            w_fp8_stride=t.bi + 16,
                            w_fp8_group_stride=L.w_fp8_group_bytes,
                            w_fp8_parity_stride=L.w_fp8_parity_bytes,
                            n_warps=8,
                            scale_bytes_per_token=8,
                            nt_per_warp_xv=t.nt_per_warp_xv,
                            num_threads=self.math_threads,
                            barrier_id=3,
                            n_hg=n_hg,
                            row_xor=False,
                            coherent_loads=self.use_pdl,
                        )
                    elif cutlass.const_expr(is_nvfp4):
                        s5_fill_sm_p_full_mg2_nvfp4(
                            w_pre0,
                            w_pre1,
                            w_fp8_addr,
                            warp_id,
                            lane,
                            bi=t.bi,
                            hpb=t.hpb,
                            sm_p_stride=L.sm_p_full_stride,
                            num_threads=self.math_threads,
                            barrier_id=3,
                            n_hg=n_hg,
                        )
                        sm_p_g0 = w_fp8_addr
                        sm_p_g1 = w_fp8_addr + Int32(L.sm_p_full_stride * t.hpb * 2)
                        acc0 = s6_xv_nope(
                            w_pre0,
                            acc0,
                            kv_fp8_b,
                            kv_sc_b,
                            w_head_sc_g0,
                            glm_w_fp8_g0,
                            warp_id,
                            lane,
                            tid,
                            latent_scale,
                            n_v_chunks=t.n_v_chunks,
                            v_chunk=t.quant_tile,
                            hpb=t.hpb,
                            bi=t.bi,
                            kv_smem_stride=L.kv_smem_stride,
                            w_fp8_stride=t.bi + 16,
                            n_warps=8,
                            scale_bytes_per_token=8,
                            nt_per_warp_xv=t.nt_per_warp_xv,
                            scale_format=t.scale_format,
                            num_threads=self.math_threads,
                            barrier_id=3,
                            sm_p_full_addr=sm_p_g0,
                            sm_p_stride=L.sm_p_full_stride,
                            latent_scale_per_token=t.latent_scale_per_token,
                        )
                        if cutlass.const_expr(n_hg == 2):
                            acc1 = s6_xv_nope(
                                w_pre1,
                                acc1,
                                kv_fp8_b,
                                kv_sc_b,
                                w_head_sc_g1,
                                glm_w_fp8_g1,
                                warp_id,
                                lane,
                                tid,
                                latent_scale,
                                n_v_chunks=t.n_v_chunks,
                                v_chunk=t.quant_tile,
                                hpb=t.hpb,
                                bi=t.bi,
                                kv_smem_stride=L.kv_smem_stride,
                                w_fp8_stride=t.bi + 16,
                                n_warps=8,
                                scale_bytes_per_token=8,
                                nt_per_warp_xv=t.nt_per_warp_xv,
                                scale_format=t.scale_format,
                                num_threads=self.math_threads,
                                barrier_id=3,
                                sm_p_full_addr=sm_p_g1,
                                sm_p_stride=L.sm_p_full_stride,
                                latent_scale_per_token=t.latent_scale_per_token,
                            )
                    elif cutlass.const_expr(is_glm_next_fp8):
                        acc0, acc1 = s6_xv_nope_glm_next_mg2(
                            w_pre0,
                            w_pre1,
                            acc0,
                            acc1,
                            kv_fp8_b,
                            w_fp8_addr,
                            w_head_sc_view_all,
                            warp_id,
                            lane,
                            n_v_chunks=t.n_v_chunks,
                            v_chunk=t.quant_tile,
                            hpb=t.hpb,
                            bi=t.bi,
                            kv_smem_stride=L.kv_smem_stride,
                            w_fp8_stride=t.bi + 16,
                            w_fp8_group_stride=L.w_fp8_group_bytes,
                            w_fp8_parity_stride=L.w_fp8_parity_bytes,
                            n_warps=8,
                            nt_per_warp_xv=t.nt_per_warp_xv,
                            num_threads=self.math_threads,
                            barrier_id=3,
                            n_hg=n_hg,
                            valid_hpb=self.valid_hpb,
                        )
                    elif cutlass.const_expr(fast_glm_arb):
                        acc0, acc1 = s6_xv_nope_mg_glm(
                            w_pre0,
                            w_pre1,
                            acc0,
                            acc1,
                            glm_ks0,
                            glm_ks1,
                            kv_fp8_b,
                            w_head_sc_view_all,
                            w_fp8_addr,
                            warp_id,
                            lane,
                            n_v_chunks=t.n_v_chunks,
                            v_chunk=t.quant_tile,
                            hpb=t.hpb,
                            bi=t.bi,
                            kv_smem_stride=L.kv_smem_stride,
                            w_fp8_stride=t.bi + 16,
                            n_warps=8,
                            nt_per_warp_xv=t.nt_per_warp_xv,
                            num_threads=self.math_threads,
                            barrier_id=3,
                            n_hg=n_hg,
                        )
                    elif cutlass.const_expr(is_glm):
                        i_hs = tid
                        while i_hs < Int32(n_hg * t.n_v_chunks * self.valid_hpb):
                            group_span = Int32(t.n_v_chunks * self.valid_hpb)
                            g_hs = i_hs // group_span
                            rem_hs = i_hs - g_hs * group_span
                            vc_hs = rem_hs // Int32(self.valid_hpb)
                            h_hs = rem_hs - vc_hs * Int32(self.valid_hpb)
                            slot_hs = (
                                g_hs * Int32(t.n_v_chunks * t.hpb)
                                + vc_hs * Int32(t.hpb)
                                + h_hs
                            )
                            w_head_sc_view_all[slot_hs] = Float32(0.0)
                            i_hs += Int32(self.math_threads)
                        cute.arch.barrier(
                            barrier_id=3, number_of_threads=self.math_threads
                        )
                        acc0 = s6_xv_nope(
                            w_pre0,
                            acc0,
                            kv_fp8_b,
                            kv_sc_b,
                            w_head_sc_g0,
                            glm_w_fp8_g0,
                            warp_id,
                            lane,
                            tid,
                            latent_scale,
                            n_v_chunks=t.n_v_chunks,
                            v_chunk=t.quant_tile,
                            hpb=t.hpb,
                            bi=t.bi,
                            kv_smem_stride=L.kv_smem_stride,
                            w_fp8_stride=t.bi + 16,
                            n_warps=8,
                            scale_bytes_per_token=8,
                            nt_per_warp_xv=t.nt_per_warp_xv,
                            scale_format=t.scale_format,
                            num_threads=self.math_threads,
                            barrier_id=3,
                            valid_hpb=self.valid_hpb,
                            pack_hilo_rows=self.pack_hilo_rows,
                        )
                        if cutlass.const_expr(n_hg == 2):
                            acc1 = s6_xv_nope(
                                w_pre1,
                                acc1,
                                kv_fp8_b,
                                kv_sc_b,
                                w_head_sc_g1,
                                glm_w_fp8_g1,
                                warp_id,
                                lane,
                                tid,
                                latent_scale,
                                n_v_chunks=t.n_v_chunks,
                                v_chunk=t.quant_tile,
                                hpb=t.hpb,
                                bi=t.bi,
                                kv_smem_stride=L.kv_smem_stride,
                                w_fp8_stride=t.bi + 16,
                                n_warps=8,
                                scale_bytes_per_token=8,
                                nt_per_warp_xv=t.nt_per_warp_xv,
                                scale_format=t.scale_format,
                                num_threads=self.math_threads,
                                barrier_id=3,
                                valid_hpb=t.hpb,
                            )
                    else:
                        acc0, acc1 = s6_xv_nope_mg_dsv4(
                            w_pre0,
                            w_pre1,
                            acc0,
                            acc1,
                            kv_fp8_b,
                            kv_sc_b,
                            w_head_sc_view_all,
                            w_fp8_addr,
                            warp_id,
                            lane,
                            tid,
                            index_base_ptr,
                            split_cand_end - split_cand_start,
                            n_v_chunks=t.n_v_chunks,
                            v_chunk=t.quant_tile,
                            hpb=t.hpb,
                            bi=t.bi,
                            kv_smem_stride=L.kv_smem_stride,
                            w_fp8_stride=t.bi + 16,
                            w_fp8_group_stride=L.w_fp8_group_bytes,
                            w_fp8_parity_stride=L.w_fp8_parity_bytes,
                            n_warps=8,
                            scale_bytes_per_token=8,
                            nt_per_warp_xv=t.nt_per_warp_xv,
                            num_threads=self.math_threads,
                            barrier_id=3,
                            n_hg=n_hg,
                            row_xor=cutlass.const_expr(row_xor),
                            coherent_loads=self.use_pdl,
                        )
                        if cutlass.const_expr(has_extra):
                            if ci >= active_main_tiles:
                                rope0, rope1 = s6b_xv_rope_global_mg_dsv4(
                                    rope0,
                                    rope1,
                                    w_pre0,
                                    w_pre1,
                                    w_fp8_addr,
                                    extra_kv_cache_u8,
                                    index_base_ptr,
                                    warp_id,
                                    lane,
                                    Int32(self.pbs_extra),
                                    stride_extra_kv_block,
                                    split_cand_end - split_cand_start,
                                    bi=t.bi,
                                    sm_p_stride=L.sm_p_full_stride,
                                    hpb=t.hpb,
                                    d_rope=t.d_rope,
                                    n_warps=8,
                                    num_threads=self.math_threads,
                                    barrier_id=3,
                                    n_hg=n_hg,
                                    coherent_loads=self.use_pdl,
                                )
                            else:
                                rope0, rope1 = s6b_xv_rope_global_mg_dsv4(
                                    rope0,
                                    rope1,
                                    w_pre0,
                                    w_pre1,
                                    w_fp8_addr,
                                    kv_cache_u8,
                                    index_base_ptr,
                                    warp_id,
                                    lane,
                                    Int32(self.page_block_size),
                                    stride_kv_block,
                                    split_cand_end - split_cand_start,
                                    bi=t.bi,
                                    sm_p_stride=L.sm_p_full_stride,
                                    hpb=t.hpb,
                                    d_rope=t.d_rope,
                                    n_warps=8,
                                    num_threads=self.math_threads,
                                    barrier_id=3,
                                    n_hg=n_hg,
                                    coherent_loads=self.use_pdl,
                                )
                        else:
                            rope0, rope1 = s6b_xv_rope_global_mg_dsv4(
                                rope0,
                                rope1,
                                w_pre0,
                                w_pre1,
                                w_fp8_addr,
                                rope_cache,
                                index_base_ptr,
                                warp_id,
                                lane,
                                rope_pbs,
                                rope_stride,
                                split_cand_end - split_cand_start,
                                bi=t.bi,
                                sm_p_stride=L.sm_p_full_stride,
                                hpb=t.hpb,
                                d_rope=t.d_rope,
                                n_warps=8,
                                num_threads=self.math_threads,
                                barrier_id=3,
                                n_hg=n_hg,
                                coherent_loads=self.use_pdl,
                            )
                    for at in cutlass.range_constexpr(n_acc_tiles):
                        acc0_frag[at * 4 + 0] = acc0[at][0]
                        acc0_frag[at * 4 + 1] = acc0[at][1]
                        acc0_frag[at * 4 + 2] = acc0[at][2]
                        acc0_frag[at * 4 + 3] = acc0[at][3]
                    rope0_frag[0] = rope0[0]
                    rope0_frag[1] = rope0[1]
                    rope0_frag[2] = rope0[2]
                    rope0_frag[3] = rope0[3]
                    gsum0_frag[0] = gs0[0]
                    gsum0_frag[1] = gs0[1]
                    if cutlass.const_expr(n_hg == 2):
                        for at in cutlass.range_constexpr(n_acc_tiles):
                            acc1_frag[at * 4 + 0] = acc1[at][0]
                            acc1_frag[at * 4 + 1] = acc1[at][1]
                            acc1_frag[at * 4 + 2] = acc1[at][2]
                            acc1_frag[at * 4 + 3] = acc1[at][3]
                        rope1_frag[0] = rope1[0]
                        rope1_frag[1] = rope1[1]
                        rope1_frag[2] = rope1[2]
                        rope1_frag[3] = rope1[3]
                        gsum1_frag[0] = gs1[0]
                        gsum1_frag[1] = gs1[1]

                    cute.arch.fence_view_async_shared()
                    if cutlass.const_expr(is_glm_next_fp8):
                        cute.arch.mbarrier_arrive(mbar_base + Int32(n_buf) + buf)
                    else:
                        cute.arch.barrier(
                            barrier_id=1, number_of_threads=self.block_threads
                        )
                    next_lc = ci + Int32(1)
                    if next_lc < loop_tiles:
                        next_phase = (next_lc >> Int32(1)) & Int32(1)
                        cute.arch.mbarrier_wait(
                            mbar_base + (next_lc & Int32(1)), phase=next_phase
                        )

            out_lse0 = cute.make_tensor(
                out_lse.iterator
                + token_idx.to(Int64) * Int64(self.out_lse_stride_row)
                + head_base.to(Int64) * Int64(self.out_lse_stride_head),
                cute.make_layout((self.valid_hpb,), stride=(self.out_lse_stride_head,)),
            )
            head_base1 = head_base + Int32(t.hpb)
            out_lse1 = cute.make_tensor(
                out_lse.iterator
                + token_idx.to(Int64) * Int64(self.out_lse_stride_row)
                + head_base1.to(Int64) * Int64(self.out_lse_stride_head),
                cute.make_layout((t.hpb,), stride=(self.out_lse_stride_head,)),
            )

            use_fast_empty_exit = cutlass.const_expr(
                is_dsv41 and not dsv41_fp8_pv and not t.v_has_rope
            )
            use_single_pass_h32 = cutlass.const_expr(
                (not fuse_mxfp8_out)
                and (not t.v_has_rope)
                and t.d_v == 512
                and (
                    (
                        n_hg == 2
                        and self.valid_hpb == 16
                        and self.output_stride_dim == 1
                        and self.output_stride_head == t.d_v
                        and (L.kv_fp8_buf_bytes * L.kv_bufs >= 32 * 512 * 2)
                    )
                    or dsv41_contig_pv
                )
            )

            if cutlass.const_expr(use_fast_empty_exit) and is_empty_row:
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                s7_empty_row_zero_store_mg(
                    output,
                    out_mxfp8_values,
                    out_mxfp8_scale_mma,
                    out_lse0,
                    out_lse1,
                    attn_sink,
                    token_idx,
                    head_base,
                    m_tiles,
                    values_stride_t,
                    values_stride_g,
                    warp_id,
                    lane,
                    n_hg=n_hg,
                    valid_hpb=self.valid_hpb,
                    d_v=t.d_v,
                    output_stride_row=self.output_stride_row,
                    output_stride_head=self.output_stride_head,
                    output_stride_dim=self.output_stride_dim,
                    num_threads=self.math_threads,
                    has_attn_sink=self.has_sink,
                    fuse_mxfp8_out=fuse_mxfp8_out,
                    heads_per_group=self.mxfp8_heads_per_group,
                )
            else:
                final_gmax0 = [gmax0_frag[0], gmax0_frag[1]]
                final_gmax1 = [gmax1_frag[0], gmax1_frag[1]]

                if is_empty_row:
                    gsum0_frag[0] = Float32(0.0)
                    gsum0_frag[1] = Float32(0.0)
                    if cutlass.const_expr(n_hg == 2):
                        gsum1_frag[0] = Float32(0.0)
                        gsum1_frag[1] = Float32(0.0)

                final_sum0 = [gsum0_frag[0], gsum0_frag[1]]
                final_sum1 = [gsum1_frag[0], gsum1_frag[1]]
                final_sum0, final_sum1 = s4_finalize_row_sum_mg2(
                    final_sum0,
                    final_sum1,
                    reduce_g0 + Int32(L.reduce_warp_sum_group_off),
                    reduce_g1 + Int32(L.reduce_warp_sum_group_off),
                    warp_id,
                    lane,
                    tid,
                    hpb=t.hpb,
                    n_warps=8,
                    num_threads=self.math_threads,
                    barrier_id=3,
                    n_hg=n_hg,
                    valid_hpb=self.valid_hpb,
                    defer_quad_sum=cutlass.const_expr(
                        is_glm_next_fp8 or (is_dsv41 and not dsv41_fp8_pv)
                    ),
                )
                gsum0_frag[0] = final_sum0[0]
                gsum0_frag[1] = final_sum0[1]
                if cutlass.const_expr(n_hg == 2):
                    gsum1_frag[0] = final_sum1[0]
                    gsum1_frag[1] = final_sum1[1]

                # Hoist PDL dependent-grid launch right before epilogue global stores
                # so the next grid can launch and run its prologue in parallel while
                # stalling at its griddepcontrol_wait() until our stores complete.
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()

                if cutlass.const_expr(fuse_mxfp8_out):
                    s7_epilogue_mxfp8_inv_rope_mg(
                        acc0_frag,
                        acc1_frag,
                        final_gmax0,
                        [gsum0_frag[0], gsum0_frag[1]],
                        final_gmax1,
                        [gsum1_frag[0], gsum1_frag[1]],
                        out_mxfp8_values,
                        out_mxfp8_scale_mma,
                        inv_rope_angles_row,
                        out_lse0,
                        out_lse1,
                        attn_sink,
                        token_idx,
                        head_base,
                        m_tiles,
                        values_stride_t,
                        values_stride_g,
                        warp_id,
                        lane,
                        kv_fp8_addr,
                        n_hg=n_hg,
                        valid_hpb=self.valid_hpb,
                        n_v_chunks=t.n_v_chunks,
                        v_chunk=t.quant_tile,
                        nt_per_warp_xv=t.nt_per_warp_xv,
                        d_v=t.d_v,
                        num_threads=self.math_threads,
                        barrier_id=3,
                        has_attn_sink=self.has_sink,
                        heads_per_group=self.mxfp8_heads_per_group,
                        coherent_angles=self.use_pdl,
                        dsv41_contig_pv=dsv41_contig_pv,
                        direct_s7=dsv41_direct_s7,
                        reduce_stage_addr=reduce_addr,
                        coal_s7_scales=dsv41_s7_coal,
                    )
                elif cutlass.const_expr(use_single_pass_h32):
                    out_o_all = cute.make_tensor(
                        output.iterator
                        + token_idx.to(Int64) * Int64(self.output_stride_row)
                        + head_base.to(Int64) * Int64(self.output_stride_head),
                        cute.make_layout(
                            (32 if n_hg == 2 else self.valid_hpb, t.d_v),
                            stride=(self.output_stride_head, self.output_stride_dim),
                        ),
                    )
                    s7_epilogue_h32(
                        acc0_frag,
                        acc1_frag,
                        final_gmax0,
                        [gsum0_frag[0], gsum0_frag[1]],
                        final_gmax1,
                        [gsum1_frag[0], gsum1_frag[1]],
                        out_o_all,
                        out_lse0,
                        out_lse1,
                        attn_sink,
                        head_base,
                        warp_id,
                        lane,
                        kv_fp8_addr,
                        n_v_chunks=t.n_v_chunks,
                        v_chunk=t.quant_tile,
                        nt_per_warp_xv=t.nt_per_warp_xv,
                        d_v=t.d_v,
                        num_threads=self.math_threads,
                        barrier_id=3,
                        has_attn_sink=self.has_sink,
                        contiguous_warp_dims=cutlass.const_expr(
                            is_glm_next_fp8 and t.nt_per_warp_xv == 2
                        ),
                        dsv41_contig_pv=dsv41_contig_pv,
                        n_hg=n_hg,
                        valid_hpb=self.valid_hpb,
                        coalesced_output=cutlass.const_expr(
                            self.output_stride_dim == 1
                            and self.output_stride_head == t.d_v
                            and (
                                L.kv_fp8_buf_bytes * L.kv_bufs
                                >= (32 if n_hg == 2 else int(self.valid_hpb)) * 512 * 2
                            )
                        ),
                    )
                else:
                    fin0 = [
                        [
                            acc0_frag[at * 4 + 0],
                            acc0_frag[at * 4 + 1],
                            acc0_frag[at * 4 + 2],
                            acc0_frag[at * 4 + 3],
                        ]
                        for at in range(n_acc_tiles)
                    ]
                    rope0 = [
                        rope0_frag[0],
                        rope0_frag[1],
                        rope0_frag[2],
                        rope0_frag[3],
                    ]
                    out_o0 = cute.make_tensor(
                        output.iterator
                        + token_idx.to(Int64) * Int64(self.output_stride_row)
                        + head_base.to(Int64) * Int64(self.output_stride_head),
                        cute.make_layout(
                            (self.valid_hpb, t.d_v),
                            stride=(self.output_stride_head, self.output_stride_dim),
                        ),
                    )
                    s7_epilogue(
                        fin0,
                        rope0,
                        final_gmax0,
                        [gsum0_frag[0], gsum0_frag[1]],
                        out_o0,
                        out_lse0,
                        warp_id,
                        lane,
                        n_v_chunks=t.n_v_chunks,
                        v_chunk=t.quant_tile,
                        d_nope=t.d_nope,
                        d_rope=t.d_rope,
                        n_warps=8,
                        valid_hpb=self.valid_hpb,
                        nt_per_warp_xv=t.nt_per_warp_xv,
                        v_has_rope=t.v_has_rope,
                        epilogue_mode=EPILOGUE_FINAL_BF16,
                        has_attn_sink=self.has_sink,
                        attn_sink=attn_sink,
                        head_base=head_base,
                        fast_rcp=True,
                        staging_base_addr=kv_fp8_addr,
                        d_v=t.d_v,
                        num_threads=self.math_threads,
                        barrier_id=3,
                        coalesced_output=cutlass.const_expr(
                            self.output_stride_dim == 1
                            and self.output_stride_head == t.d_v
                        ),
                        streaming_output=True,
                        contiguous_warp_dims=cutlass.const_expr(
                            is_glm_next_fp8 and t.nt_per_warp_xv == 2
                        ),
                    )

                    # Group-1 epilogue: const_expr-elided for n_hg==1 (single-group MG ->
                    # only group-0 output). The inter-group barrier (group-0 epilogue reads
                    # smem the group-1 path reuses) is part of the gated block, so n_hg==1
                    # emits neither it nor any group-1 instruction.
                    if cutlass.const_expr(n_hg == 2):
                        cute.arch.barrier(
                            barrier_id=3, number_of_threads=self.math_threads
                        )

                        fin1 = [
                            [
                                acc1_frag[at * 4 + 0],
                                acc1_frag[at * 4 + 1],
                                acc1_frag[at * 4 + 2],
                                acc1_frag[at * 4 + 3],
                            ]
                            for at in range(n_acc_tiles)
                        ]
                        rope1 = [
                            rope1_frag[0],
                            rope1_frag[1],
                            rope1_frag[2],
                            rope1_frag[3],
                        ]
                        out_o1 = cute.make_tensor(
                            output.iterator
                            + token_idx.to(Int64) * Int64(self.output_stride_row)
                            + head_base1.to(Int64) * Int64(self.output_stride_head),
                            cute.make_layout(
                                (t.hpb, t.d_v),
                                stride=(
                                    self.output_stride_head,
                                    self.output_stride_dim,
                                ),
                            ),
                        )
                        s7_epilogue(
                            fin1,
                            rope1,
                            final_gmax1,
                            [gsum1_frag[0], gsum1_frag[1]],
                            out_o1,
                            out_lse1,
                            warp_id,
                            lane,
                            n_v_chunks=t.n_v_chunks,
                            v_chunk=t.quant_tile,
                            d_nope=t.d_nope,
                            d_rope=t.d_rope,
                            n_warps=8,
                            valid_hpb=t.hpb,
                            nt_per_warp_xv=t.nt_per_warp_xv,
                            v_has_rope=t.v_has_rope,
                            epilogue_mode=EPILOGUE_FINAL_BF16,
                            has_attn_sink=self.has_sink,
                            attn_sink=attn_sink,
                            head_base=head_base1,
                            fast_rcp=True,
                            staging_base_addr=kv_fp8_addr,
                            d_v=t.d_v,
                            num_threads=self.math_threads,
                            barrier_id=3,
                            coalesced_output=cutlass.const_expr(
                                self.output_stride_dim == 1
                                and self.output_stride_head == t.d_v
                            ),
                            streaming_output=True,
                            contiguous_warp_dims=cutlass.const_expr(
                                is_glm_next_fp8 and t.nt_per_warp_xv == 2
                            ),
                        )


def _mla_opt3d_flag(sub_env: str, *, default_on: bool = False) -> bool:
    """Resolve Wave 32-3D sub-flag.

    Gate 2 SM120 lock: B12X_MLA_SWA32_KSPLIT defaults ON (+0.3% to +1.9% across all
    7 MLA shapes, sc_match=1.0); B12X_MLA_S7_COAL and B12X_MLA_SWA32_INTERLEAVE default OFF.
    Explicit sub_env or explicit B12X_MLA_PREFILL_OPT_3D overrides defaults.
    """
    raw = os.environ.get(sub_env)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "off", "no")
    master = os.environ.get("B12X_MLA_PREFILL_OPT_3D")
    if master is not None and master.strip() != "":
        return master.strip().lower() not in ("0", "false", "off", "no")
    return default_on


def _mla_persistent_enabled() -> bool:
    return os.environ.get("B12X_MLA_PREFILL_PERSISTENT", "0").strip().lower() not in (
        "0",
        "false",
        "off",
        "no",
    )


def _mla_mg4_enabled() -> bool:
    """Wave 32.2 Track 4A: opt-in 64-head CTA (mg_n_hg=4, grid=M) for DSV4.1 BF16."""
    return os.environ.get("B12X_MLA_PREFILL_MG4", "0").strip().lower() not in (
        "0",
        "false",
        "off",
        "no",
        "",
    )


def _mla_persistent_cta_count(device: torch.device, replicate_h: int) -> int:
    raw = os.environ.get("B12X_MLA_PERSISTENT_CTAS", "").strip()
    if raw:
        try:
            ctas = int(raw)
        except ValueError:
            ctas = 188
    elif device.type == "cuda":
        try:
            ctas = int(torch.cuda.get_device_properties(device).multi_processor_count)
        except Exception:
            ctas = 188
    else:
        ctas = 188
    rep = max(1, int(replicate_h))
    ctas = max(rep, (ctas // rep) * rep)
    return ctas


def _normalize_q_angles(
    q_angles: torch.Tensor, *, num_tokens: int, device: torch.device
) -> torch.Tensor:
    if q_angles.ndim == 3 and tuple(q_angles.shape[1:]) == (2, 32):
        q_angles = q_angles.reshape(int(q_angles.shape[0]), 64)
    if q_angles.ndim != 2 or int(q_angles.shape[1]) != 64:
        raise ValueError(
            f"SM120 sparse MLA MG q_angles must have shape (T, 64) or (T, 2, 32), got {tuple(q_angles.shape)}"
        )
    if int(q_angles.shape[0]) != int(num_tokens):
        raise ValueError(
            f"SM120 sparse MLA MG q_angles rows ({int(q_angles.shape[0])}) != num_tokens ({int(num_tokens)})"
        )
    if q_angles.dtype != torch.float32:
        raise TypeError(
            f"SM120 sparse MLA MG q_angles must be float32, got {q_angles.dtype}"
        )
    if q_angles.device != device:
        raise ValueError(
            f"SM120 sparse MLA MG q_angles device {q_angles.device} != q device {device}"
        )
    if int(q_angles.stride(1)) != 1 or int(q_angles.stride(0)) % 4 != 0:
        q_angles = q_angles.contiguous()
    return q_angles


def _sparse_mla_prefill_mg_flat_launch(
    q: torch.Tensor,
    kv_flat: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_length: torch.Tensor,
    attn_sink_t: torch.Tensor,
    output: torch.Tensor | None,
    lse_out: torch.Tensor,
    extra_kv_flat: torch.Tensor,
    extra_indices_t: torch.Tensor,
    extra_len_t: torch.Tensor,
    sm_scale: float,
    latent_scale: float,
    page_block_size: int,
    topk: int,
    num_tiles: int,
    stride_kv_block: int,
    has_sink: bool,
    compute_mode: int,
    mg_n_hg: int,
    model_type: int,
    scale_format: int,
    fp8_rope: bool,
    has_extra: bool,
    extra_topk: int,
    num_main_tiles: int,
    pbs_extra: int,
    stride_extra_kv_block: int,
    row_xor: bool,
    *,
    active_heads: int | None = None,
    head_offset: int = 0,
    latent_scale_per_token: bool = False,
    fp8_internal: bool = False,
    prepared: object | None = None,
    use_pdl_override: bool | None = None,
    q_angles: torch.Tensor | None = None,
    out_mxfp8_values: torch.Tensor | None = None,
    out_mxfp8_scale_mma: torch.Tensor | None = None,
    inv_rope_angles: torch.Tensor | None = None,
    mxfp8_heads_per_group: int | None = None,
) -> None:
    traits = make_unified_traits(
        int(model_type),
        compute_mode,
        int(scale_format),
        fp8_rope=bool(fp8_rope),
        latent_scale_per_token=bool(latent_scale_per_token),
    )
    traits = replace(traits, fp8_internal=bool(fp8_internal))
    layout = make_smem_layout_mg(traits, int(mg_n_hg))
    q_head_dim = int(q.shape[2])
    total_heads = int(q.shape[1])
    if active_heads is None:
        active_heads = total_heads
    active_heads = int(active_heads)
    head_offset = int(head_offset)
    heads_per_cta = int(layout.heads_per_cta)
    if active_heads <= 0:
        raise ValueError(
            f"SM120 sparse MLA MG prefill requires active_heads>0, got {active_heads}"
        )
    if head_offset < 0 or head_offset + active_heads > total_heads:
        raise ValueError(
            "SM120 sparse MLA MG prefill head range out of bounds: "
            f"head_offset={head_offset}, active_heads={active_heads}, total_heads={total_heads}"
        )
    if active_heads % heads_per_cta == 0:
        valid_hpb = int(traits.hpb)
        replicate_h = active_heads // heads_per_cta
    elif int(mg_n_hg) == 1 and active_heads == int(traits.hpb) // 2:
        valid_hpb = active_heads
        replicate_h = 1
    else:
        raise ValueError(
            "SM120 sparse MLA MG prefill active head range must be divisible by "
            f"heads_per_cta={heads_per_cta} (or active_heads==hpb//2 with "
            f"mg_n_hg==1 for the 8-head shard); got active_heads={active_heads}"
        )
    pack_hilo_rows = (
        is_glm_model_type(model_type)
        and int(scale_format) == int(ScaleFormat.ARBITRARY_FP32)
        and int(mg_n_hg) == 1
        and valid_hpb == 8
        and os.environ.get("B12X_MLA_SM120_PREFILL_PACK_HILO_ROWS", "1")
        not in ("0", "false", "False", "off")
    )
    is_dsv41_bf16 = int(model_type) == int(ModelType.DSV41) and not bool(
        traits.fp8_internal
    )
    is_mg4 = int(mg_n_hg) == 4
    swa_pipe = bool(
        is_dsv41_bf16
        and not is_mg4
        and os.environ.get("B12X_MLA_PREFILL_SWA_PIPE", "1")
        not in ("0", "false", "False", "off")
    )
    swa32_pipe = bool(
        is_dsv41_bf16
        and int(mg_n_hg) == 2
        and layout.kv_fp8_buf_bytes < int(traits.bi) * 544
        and os.environ.get("B12X_MLA_PREFILL_SWA32_PIPE", "0")
        not in ("0", "false", "False", "off")
    )
    contig_pv = bool(
        is_dsv41_bf16
        and int(traits.n_v_chunks) == 8
        and int(traits.nt_per_warp_xv) == 1
        and int(traits.d_v) == 512
        and os.environ.get("B12X_MLA_PREFILL_CONTIG_PV", "1")
        not in ("0", "false", "False", "off")
    )
    predeq_pv = bool(
        contig_pv
        and os.environ.get("B12X_MLA_PREFILL_PREDEQ_PV", "1")
        not in ("0", "false", "False", "off")
    )
    predeq_lop3 = bool(
        predeq_pv
        and os.environ.get("B12X_MLA_PREFILL_PREDEQ_LOP3", "1")
        not in ("0", "false", "False", "off")
    )
    nvfp4_b2 = bool(
        predeq_pv
        and os.environ.get("B12X_MLA_PREFILL_NVFP4_B2", "1")
        not in ("0", "false", "False", "off")
    )
    qk_prmt = bool(
        is_dsv41_bf16
        and os.environ.get("B12X_MLA_PREFILL_QK_PRMT", "1")
        not in ("0", "false", "False", "off")
    )
    direct_s7 = bool(
        contig_pv
        and os.environ.get("B12X_MLA_PREFILL_DIRECT_S7", "1")
        not in ("0", "false", "False", "off")
    )
    s7_coal = bool(
        direct_s7
        and not is_mg4
        and _mla_opt3d_flag("B12X_MLA_S7_COAL", default_on=False)
    )
    swa32_ksplit = bool(swa32_pipe and _mla_opt3d_flag("B12X_MLA_SWA32_KSPLIT", default_on=True))
    swa32_interleave = bool(swa32_pipe and _mla_opt3d_flag("B12X_MLA_SWA32_INTERLEAVE", default_on=False))
    idx_interleave_32 = bool(
        is_dsv41_bf16
        and not is_mg4
        and contig_pv
        and os.environ.get("B12X_MLA_IDX_INTERLEAVE_32", "0").strip().lower()
        not in ("0", "false", "off", "no")
    )
    swa32_smem_hole = bool(
        swa32_pipe
        and swa32_ksplit
        and os.environ.get("B12X_MLA_SWA32_SMEM_HOLE", "0").strip().lower()
        not in ("0", "false", "off", "no")
    )
    idx_u64_mask = bool(
        is_dsv41_bf16
        and not is_mg4
        and int(traits.bi) == 64
        and int(layout.w_head_sc_bytes) >= 24
        and int(layout.w_head_sc_off) % 8 == 0
        and os.environ.get("B12X_MLA_IDX_U64_MASK", "0").strip().lower()
        not in ("0", "false", "off", "no")
    )
    q_tma_aligned = (
        int(q.stride(2)) == 1
        and int(q.stride(1)) % 8 == 0
        and int(q.stride(0)) % 8 == 0
        and (
            q.device.type == "meta"
            or hasattr(q, "fake_mode")
            or int(q.data_ptr()) % 16 == 0
        )
    )
    persistent_cta = bool(
        is_dsv41_bf16
        and swa32_pipe
        and int(mg_n_hg) == 2
        and int(valid_hpb) == 16
        and q_tma_aligned
        and _mla_persistent_enabled()
    )
    persistent_ctas = (
        _mla_persistent_cta_count(q.device, replicate_h) if persistent_cta else 0
    )
    balanced_s0 = bool(
        is_dsv41_bf16
        and int(traits.d_nope) == 512
        and int(traits.d_rope) == 0
        and os.environ.get("B12X_MLA_PREFILL_BALANCED_S0", "1")
        not in ("0", "false", "False", "off")
    )
    # DSV4 dual-cache MG: the union puts tile 0 in the MAIN section, so
    # num_main_tiles MUST be >= 1 (topk==128 => 2). All-extra (num_main_tiles==0)
    # has no extra-prologue arm and is forbidden.
    if bool(has_extra) and int(num_main_tiles) < 1:
        raise ValueError(
            "SM120 sparse MLA MG dual-cache prefill requires num_main_tiles>=1 "
            f"(topk>=1); got num_main_tiles={num_main_tiles}"
        )
    fuse_q_rope = q_angles is not None
    q_angles_2d: torch.Tensor | None = None
    if fuse_q_rope:
        if int(traits.compute_mode) != int(ComputeMode.BF16) or bool(
            traits.fp8_internal
        ):
            raise ValueError(
                "SM120 sparse MLA MG fused Q-RoPE (q_angles) requires BF16 compute mode"
            )
        if not (
            (int(traits.d_nope) == 512 and int(traits.d_rope) == 0)
            or int(traits.d_rope) == 64
        ):
            raise ValueError(
                "SM120 sparse MLA MG fused Q-RoPE requires 64 RoPE dims "
                f"(got d_nope={traits.d_nope}, d_rope={traits.d_rope})"
            )
        q_angles_2d = _normalize_q_angles(
            q_angles, num_tokens=int(q.shape[0]), device=q.device
        )

    fuse_mxfp8_out = (
        out_mxfp8_values is not None or out_mxfp8_scale_mma is not None
    )
    mxfp8_val_flat: torch.Tensor | None = None
    mxfp8_sc_flat: torch.Tensor | None = None
    inv_rope_angles_2d: torch.Tensor | None = None
    mxfp8_hpg = 0
    mxfp8_m_tiles = 0
    mxfp8_val_stride_t = 0
    mxfp8_val_stride_g = 0
    if fuse_mxfp8_out:
        if output is not None:
            raise ValueError(
                "output and out_mxfp8_values/out_mxfp8_scale_mma are mutually exclusive; "
                "pass output=None when using fused MLA->MXFP8 output"
            )
        if out_mxfp8_values is None or out_mxfp8_scale_mma is None:
            raise ValueError(
                "SM120 sparse MLA MG MXFP8 output requires out_mxfp8_values and out_mxfp8_scale_mma together"
            )
        if (
            out_mxfp8_values.device != q.device
            or out_mxfp8_scale_mma.device != q.device
        ):
            raise ValueError(
                f"out_mxfp8 buffers must reside on q.device ({q.device}), got "
                f"values={out_mxfp8_values.device}, scale_mma={out_mxfp8_scale_mma.device}"
            )
        if out_mxfp8_values.dtype != torch.float8_e4m3fn:
            raise ValueError(
                f"out_mxfp8_values must have dtype torch.float8_e4m3fn, got {out_mxfp8_values.dtype}"
            )
        if out_mxfp8_scale_mma.dtype not in (torch.float8_e8m0fnu, torch.uint8):
            raise ValueError(
                "out_mxfp8_scale_mma must have dtype float8_e8m0fnu or uint8, "
                f"got {out_mxfp8_scale_mma.dtype}"
            )
        for _buf_name, _buf in (
            ("out_mxfp8_values", out_mxfp8_values),
            ("out_mxfp8_scale_mma", out_mxfp8_scale_mma),
        ):
            if (
                _buf.device.type != "meta"
                and not hasattr(_buf, "fake_mode")
                and int(_buf.data_ptr()) % 4 != 0
            ):
                raise ValueError(f"{_buf_name} base pointer must be 4-byte aligned")
        if not is_dsv41_bf16 or int(traits.d_v) != 512 or bool(traits.v_has_rope):
            raise ValueError(
                "SM120 sparse MLA MG fused MXFP8 inv-RoPE epilogue requires DSV4.1 BF16 (d_v=512)"
            )
        if inv_rope_angles is None:
            inv_rope_angles = q_angles
        if inv_rope_angles is None:
            raise ValueError(
                "SM120 sparse MLA MG fused MXFP8 inv-RoPE epilogue requires inv_rope_angles (or q_angles)"
            )
        num_tok = int(q.shape[0])
        inv_rope_angles_2d = _normalize_q_angles(
            inv_rope_angles, num_tokens=num_tok, device=q.device
        )
        mxfp8_m_tiles = (num_tok + 127) // 128
        if out_mxfp8_values.ndim == 2:
            if int(out_mxfp8_values.shape[0]) != num_tok:
                raise ValueError(
                    f"out_mxfp8_values rows ({out_mxfp8_values.shape[0]}) != num_tokens ({num_tok})"
                )
            groups = 1
            group_width = int(out_mxfp8_values.shape[1])
            if int(out_mxfp8_values.stride(1)) != 1:
                raise ValueError("out_mxfp8_values must be contiguous along group_width")
            mxfp8_val_stride_t = int(out_mxfp8_values.stride(0))
            if mxfp8_val_stride_t < group_width:
                raise ValueError(
                    f"out_mxfp8_values row stride ({mxfp8_val_stride_t}) < group_width ({group_width})"
                )
            mxfp8_val_stride_g = 0
            u8_vals = out_mxfp8_values.view(torch.uint8)
            if u8_vals.is_contiguous():
                mxfp8_val_flat = u8_vals.view(-1)
            else:
                if mxfp8_val_stride_t % 16 != 0:
                    raise ValueError(
                        f"strided 2D out_mxfp8_values row stride ({mxfp8_val_stride_t}) must be 16-byte aligned"
                    )
                span = (
                    (num_tok - 1) * mxfp8_val_stride_t + group_width
                    if num_tok > 0
                    else 0
                )
                # Build a zero-copy 1D byte view spanning the strided backing
                # storage so the kernel writes directly into out_mxfp8_values
                # without allocating a smaller contiguous temp copy.
                mxfp8_val_flat = u8_vals.as_strided((span,), (1,))
        elif out_mxfp8_values.ndim == 3:
            # Accept either dense-GEMM MNL view [T, group_width, groups] with stride
            # (group_width, 1, T * group_width) or physical [groups, T, group_width].
            if (
                int(out_mxfp8_values.shape[0]) == num_tok
                and int(out_mxfp8_values.stride(1)) == 1
            ):
                group_width = int(out_mxfp8_values.shape[1])
                groups = int(out_mxfp8_values.shape[2])
                mxfp8_val_stride_t = int(out_mxfp8_values.stride(0))
                mxfp8_val_stride_g = int(out_mxfp8_values.stride(2))
                # Physical contiguous base [groups, T, group_width]
                if mxfp8_val_stride_t != group_width or mxfp8_val_stride_g != num_tok * group_width:
                    raise ValueError(
                        "out_mxfp8_values [T, group_width, groups] view must be backed by physical [groups, T, group_width] storage"
                    )
                mxfp8_val_flat = (
                    out_mxfp8_values.permute(2, 0, 1)
                    .view(torch.uint8)
                    .reshape(-1)
                )
            elif (
                int(out_mxfp8_values.shape[1]) == num_tok
                and out_mxfp8_values.is_contiguous()
            ):
                groups = int(out_mxfp8_values.shape[0])
                group_width = int(out_mxfp8_values.shape[2])
                mxfp8_val_stride_t = int(out_mxfp8_values.stride(1))
                mxfp8_val_stride_g = int(out_mxfp8_values.stride(0))
                mxfp8_val_flat = out_mxfp8_values.view(torch.uint8).reshape(-1)
            else:
                raise ValueError(
                    f"out_mxfp8_values must be [T, group_width, groups] MNL view or contiguous [groups, T, group_width], got shape={tuple(out_mxfp8_values.shape)} stride={tuple(out_mxfp8_values.stride())}"
                )
        else:
            raise ValueError(
                f"out_mxfp8_values must be 2D or 3D, got {out_mxfp8_values.ndim}D"
            )
        if mxfp8_heads_per_group is None:
            if group_width % 512 != 0:
                raise ValueError(
                    f"out_mxfp8_values group_width ({group_width}) must be a multiple of 512"
                )
            mxfp8_hpg = group_width // 512
        else:
            mxfp8_hpg = int(mxfp8_heads_per_group)
        if mxfp8_hpg <= 0 or mxfp8_hpg * 512 != group_width or groups * mxfp8_hpg != total_heads:
            raise ValueError(
                f"out_mxfp8_values geometry mismatch: groups={groups}, heads_per_group={mxfp8_hpg}, group_width={group_width}, total_heads={total_heads}"
            )
        k_tiles_expected = mxfp8_hpg * 4
        expected_phys_shape = (groups, mxfp8_m_tiles, k_tiles_expected, 32, 4, 4)
        expected_perm_shape = (32, 4, mxfp8_m_tiles, 4, k_tiles_expected, groups)
        sc_u8 = out_mxfp8_scale_mma.view(torch.uint8)
        if tuple(sc_u8.shape) == expected_phys_shape and sc_u8.is_contiguous():
            mxfp8_sc_flat = sc_u8.reshape(-1)
        elif tuple(sc_u8.shape) == expected_perm_shape:
            sc_phys = sc_u8.permute(5, 2, 4, 0, 1, 3)
            if not sc_phys.is_contiguous():
                raise ValueError(
                    "out_mxfp8_scale_mma permuted view must be backed by contiguous physical [groups, m_tiles, k_tiles, 32, 4, 4] storage"
                )
            mxfp8_sc_flat = sc_phys.reshape(-1)
        else:
            raise ValueError(
                f"out_mxfp8_scale_mma shape must be {expected_phys_shape} or {expected_perm_shape}, got {tuple(sc_u8.shape)}"
            )
    elif output is None:
        raise ValueError("output must not be None when out_mxfp8_values is None")

    use_pdl = (
        bool(use_pdl_override)
        if use_pdl_override is not None
        else sm120_consumer_pdl_enabled(
            q.device, env_var="B12X_MLA_PREFILL_PDL", default=True
        )
    )
    kernel = UnifiedPrefillMGKernel(
        traits,
        layout,
        int(page_block_size),
        int(num_tiles),
        replicate_h=replicate_h,
        num_heads=total_heads,
        q_stride=tuple(q.stride()),
        indices_stride0=int(topk_indices.stride(0)),
        output_stride=(0, 0, 1) if fuse_mxfp8_out else tuple(output.stride()),
        out_lse_stride=tuple(lse_out.stride()),
        has_sink=bool(has_sink),
        topk=int(topk),
        has_extra=bool(has_extra),
        pbs_extra=int(pbs_extra),
        num_main_tiles=int(num_main_tiles),
        extra_topk=int(extra_topk),
        extra_indices_stride0=int(extra_indices_t.stride(0)),
        row_xor=bool(row_xor),
        head_offset=head_offset,
        valid_hpb=valid_hpb,
        pack_hilo_rows=pack_hilo_rows,
        swa_pipe=swa_pipe,
        use_pdl=use_pdl,
        fuse_q_rope=fuse_q_rope,
        q_angles_stride0=int(q_angles_2d.stride(0)) if fuse_q_rope else 64,
        swa32_pipe=swa32_pipe,
        contig_pv=contig_pv,
        predeq_pv=predeq_pv,
        direct_s7=direct_s7,
        balanced_s0=balanced_s0,
        predeq_lop3=predeq_lop3,
        nvfp4_b2=nvfp4_b2,
        qk_prmt=qk_prmt,
        s7_coal=s7_coal,
        swa32_ksplit=swa32_ksplit,
        swa32_interleave=swa32_interleave,
        idx_interleave_32=idx_interleave_32,
        swa32_smem_hole=swa32_smem_hole,
        idx_u64_mask=idx_u64_mask,
        persistent_cta=persistent_cta,
        persistent_ctas=persistent_ctas if persistent_cta else 188,
        fuse_mxfp8_out=fuse_mxfp8_out,
        mxfp8_heads_per_group=mxfp8_hpg,
        inv_rope_angles_stride0=int(inv_rope_angles_2d.stride(0))
        if fuse_mxfp8_out
        else 64,
    )
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    if fuse_mxfp8_out:
        base_args = (
            _to_cute(q, cutlass.BFloat16, dynamic_layout=True),
            _to_cute(kv_flat, cutlass.Uint8, align=16),
            _to_cute(topk_indices, cutlass.Int32, align=4, dynamic_layout=True),
            _to_cute(topk_length, cutlass.Int32, align=4, dynamic_layout=True),
            _to_cute(attn_sink_t, cutlass.Float32, align=4),
            _to_cute(mxfp8_val_flat, cutlass.Uint8, align=16, dynamic_layout=True),
            _to_cute(mxfp8_sc_flat, cutlass.Uint8, align=4, dynamic_layout=True),
            _to_cute(
                inv_rope_angles_2d, cutlass.Float32, align=16, dynamic_layout=True
            ),
            _to_cute(lse_out, cutlass.Float32, align=4, dynamic_layout=True),
            Float32(float(sm_scale) * LOG2_E),
            Float32(float(latent_scale)),
            Int64(stride_kv_block),
        )
    else:
        base_args = (
            _to_cute(q, cutlass.BFloat16, dynamic_layout=True),
            _to_cute(kv_flat, cutlass.Uint8, align=16),
            _to_cute(topk_indices, cutlass.Int32, align=4, dynamic_layout=True),
            _to_cute(topk_length, cutlass.Int32, align=4, dynamic_layout=True),
            _to_cute(attn_sink_t, cutlass.Float32, align=4),
            _to_cute(output, cutlass.BFloat16, align=16, dynamic_layout=True),
            _to_cute(lse_out, cutlass.Float32, align=4, dynamic_layout=True),
            Float32(float(sm_scale) * LOG2_E),
            Float32(float(latent_scale)),
            Int64(stride_kv_block),
        )
    if has_extra:
        args = base_args + (
            _to_cute(extra_kv_flat, cutlass.Uint8, align=16),
            _to_cute(extra_indices_t, cutlass.Int32, align=4, dynamic_layout=True),
            _to_cute(extra_len_t, cutlass.Int32, align=4, dynamic_layout=True),
            Int64(stride_extra_kv_block),
        )
    else:
        args = base_args
    if fuse_q_rope:
        args = args + (
            _to_cute(q_angles_2d, cutlass.Float32, align=16, dynamic_layout=True),
        )
    if fuse_mxfp8_out:
        args = args + (
            Int32(mxfp8_m_tiles),
            Int64(mxfp8_val_stride_t),
            Int64(mxfp8_val_stride_g),
        )
    args = args + (Int32(int(q.shape[0])), stream)
    spec_fields = [
        key_field("model_type", int(model_type)),
        key_field("compute_mode", int(compute_mode)),
        key_field("scale_format", int(scale_format)),
        key_field("fp8_rope", int(traits.fp8_rope)),
        key_field("latent_scale_per_token", int(traits.latent_scale_per_token)),
        key_field("fp8_internal", int(traits.fp8_internal)),
        key_field("num_heads", total_heads),
        key_field("heads_per_cta", heads_per_cta),
        key_field("mg_n_hg", int(mg_n_hg)),
        key_field("valid_hpb", int(valid_hpb)),
        key_field("pack_hilo_rows", int(pack_hilo_rows)),
        key_field("swa_pipe", int(swa_pipe)),
        key_field("swa32_pipe", int(swa32_pipe)),
        key_field("contig_pv", int(contig_pv)),
        key_field("predeq_pv", int(predeq_pv)),
        key_field("predeq_lop3", int(predeq_lop3)),
        key_field("nvfp4_b2", int(nvfp4_b2)),
        key_field("qk_prmt", int(qk_prmt)),
        key_field("direct_s7", int(direct_s7 and fuse_mxfp8_out)),
        key_field("s7_coal", int(s7_coal and fuse_mxfp8_out)),
        key_field("swa32_ksplit", int(swa32_ksplit)),
        key_field("swa32_interleave", int(swa32_interleave and has_extra)),
        key_field("idx_interleave_32", int(idx_interleave_32 and has_extra)),
        key_field("swa32_smem_hole", int(swa32_smem_hole)),
        key_field("idx_u64_mask", int(idx_u64_mask and has_extra)),
        key_field("persistent_cta", int(kernel.use_persistent_dsv41)),
        key_field(
            "persistent_ctas",
            int(kernel.persistent_ctas) if kernel.use_persistent_dsv41 else 0,
        ),
        key_field("balanced_s0", int(balanced_s0 and fuse_q_rope)),
        key_field("use_pdl", int(use_pdl)),
        key_field("num_tiles", int(num_tiles)),
        key_field("page_block_size", int(page_block_size)),
        key_field("topk_bucket", _topk_bucket(topk)),
        key_field("has_sink", int(has_sink)),
        tensor_key(
            "q",
            q,
            dims=(
                DimKey.dynamic(),
                DimKey.exact(total_heads),
                DimKey.exact(q_head_dim),
            ),
        ),
        tensor_key(
            "topk_indices", topk_indices, dims=(DimKey.dynamic(), DimKey.bucket(topk))
        ),
    ]
    if fuse_mxfp8_out:
        spec_fields.extend(
            [
                key_field("fuse_mxfp8_out", 1),
                key_field("mxfp8_heads_per_group", int(mxfp8_hpg)),
                tensor_key(
                    "inv_rope_angles",
                    inv_rope_angles_2d,
                    dims=(DimKey.dynamic(), DimKey.exact(64)),
                ),
            ]
        )
    else:
        spec_fields.append(
            tensor_key(
                "output",
                output,
                dims=(
                    DimKey.dynamic(),
                    DimKey.exact(total_heads),
                    DimKey.exact(512),
                ),
            )
        )
    spec_fields.append(
        tensor_key(
            "out_lse", lse_out, dims=(DimKey.dynamic(), DimKey.exact(total_heads))
        )
    )
    if active_heads != total_heads or head_offset != 0:
        spec_fields.extend(
            [
                key_field("active_heads", active_heads),
                key_field("head_offset", head_offset),
            ]
        )
    if has_extra:
        # The dual key_fields are appended ONLY for has_extra so the single-cache
        # shape key remains free of dual-only fields. The explicit v2 version
        # below deliberately invalidates the old device ABI.
        spec_fields.extend(
            [
                key_field("has_extra", int(has_extra)),
                key_field("num_main_tiles", int(num_main_tiles)),
                key_field("pbs_extra", int(pbs_extra)),
                key_field("extra_topk_bucket", _topk_bucket(extra_topk)),
                key_field("row_xor", int(row_xor)),
                tensor_key(
                    "extra_indices",
                    extra_indices_t,
                    dims=(DimKey.dynamic(), DimKey.bucket(max(extra_topk, 1))),
                ),
            ]
        )
    if fuse_q_rope:
        spec_fields.extend(
            [
                key_field("fuse_q_rope", 1),
                tensor_key(
                    "q_angles",
                    q_angles_2d,
                    dims=(DimKey.dynamic(), DimKey.exact(64)),
                ),
            ]
        )
    compile_spec = KernelCompileSpec.from_fields(
        "attention.mla.sm120.prefill_mg",
        # v4: latent_scale == 1.0 is folded out at trace time, producing a
        # cubin without the outer-scale multiply; the identity and dynamic
        # variants must not share a cache entry.
        # v5: latent_scale_per_token joins the key (per-candidate fp32 scale
        # read from kv_sc smem). In that mode the launch scalar is dead, so the
        # identity fold is forced ON -- no per-scalar variants get compiled.
        # Version 6: GLM_NEXT FP8 path uses contiguous warp output dims (16 dims/warp
        # via ldmatrix.m16n16.x1.trans.b8), lock-free BF16x2 absmax staging in
        # w_head_sc, deferred quad row-sum reduction, and S0 sm_scale_log2 folding.
        # Version 7: DSV4.1 BF16 path uses 3-stage indexed NVFP4 KV staging with
        # lock-free empty-mbarrier pipelining, mid-PV next-tile wait, register-
        # recycled interleaved PV(t)+QK(t+1), LDS.128 vectorized QK loads, batch
        # 4-scale and fused pair08 scale unpacking, ks-outer/vc-inner direct-acc
        # PV, register-only ballot S3 masking, and deferred quad row-sum.
        # Version 8: extend register-recycled interleaved PV(t)+QK(t+1) + mid-PV
        # mbarrier_wait to 2-buffer SWA MXFP8 tiles (gated by B12X_MLA_PREFILL_SWA_PIPE).
        # Version 9: SM120 PDL (use_pdl + griddepcontrol_wait/launch_dependents +
        # coherent global loads, gated by B12X_MLA_PREFILL_PDL).
        # Version 10: fused Q-RoPE (q_angles) in s0_load_q_bf16_to_smem_mg +
        # coherent_loads=self.use_pdl on all DSV4.1 BF16 IO gather paths.
        # Version 11: P7 io_mg single-load topk_indices, <0 sentinel TMA skip with
        # exact mbarrier_expect_tx, TMA-before-tag overlap, 2 warp-leader arrives,
        # and #198 fence_view_async_shared on consumer empty release.
        # Version 12 (Wave 22B P6): PR #175 GLM_NEXT pipelined staging + #200 WAR
        # fences before every consumer release (both mbarrier_arrive and barrier(1)),
        # lock-free 2x32 conflict-free 528B SWA double-buffering on DSV4.1 mg2,
        # blk=320 (2 IO warps), direct is_empty_row zero-store exit, single-pass
        # s7_epilogue_h32, and opt-in fused inv-RoPE + MXFP8 TDG epilogue.
        # Version 13 (Wave 23 P2): default B12X_MLA_PREFILL_SWA32_PIPE=0 and
        # warp-parallel coalesced MXFP8 scale stores in s7_epilogue_mxfp8_inv_rope_mg
        # (and s7_empty_row_zero_store_mg) via 2x butterfly OR-shuffles (128->8 STG/CTA).
        # Version 14 (Wave 30.8 PF30.8-3A/3C): contiguous-warp-dims PV (B12X_MLA_PREFILL_CONTIG_PV=1,
        # 0-way LDS.64 NVFP4 / LDS.128 MXFP8 + 8x fewer scale unpacks) and cooperative 8-warp
        # pipelined interleaved 32-row SWA double-buffering + zero-drain SWA->Indexed handoff
        # (B12X_MLA_PREFILL_SWA_DBUF=1).
        # Version 15 (Wave 30.9 PF30.9-3B/3C): pre-dequant raw nibble/byte PV transpose
        # (B12X_MLA_PREFILL_PREDEQ_PV=1), zero-SMEM direct-register S7 MXFP8 inv-RoPE epilogue
        # (B12X_MLA_PREFILL_DIRECT_S7=1), and 8x load-balanced S0 Q-RoPE
        # (B12X_MLA_PREFILL_BALANCED_S0=1).
        # Version 16 (Wave 31): emit cute.arch.mbarrier_init_fence() before CTA barrier
        # after mbarrier_init (#254) and guard balanced_s0 on steps_nope <= 8.
        # Version 17 (Wave 31.2): 2-inst shf.r.wrap + lop3 NVFP4 predeq interleave
        # (B12X_MLA_PREFILL_PREDEQ_LOP3=1), SM120 .B0/.B2 NVFP4 PV unpack
        # (B12X_MLA_PREFILL_NVFP4_B2=1), and 1-PRMT+.B0/.B2 / 2-PRMT QK unpack
        # (B12X_MLA_PREFILL_QK_PRMT=1).
        # Version 18 (Wave 32-3D/3E): S7 coalesced STG.CS.U32 scale_mma via dead
        # reduce buffer (B12X_MLA_S7_COAL=1), SWA32 K-split QK (B12X_MLA_SWA32_KSPLIT=1),
        # SWA32-last PV <-> Idx-0 QK interleave (B12X_MLA_SWA32_INTERLEAVE=1), and
        # persistent 188-CTA loop with dead-Q + SWA0/1 TMA prefetch
        # (B12X_MLA_PREFILL_PERSISTENT=1, +0 B SMEM).
        # Version 19 (Wave 32.1-3C/3D/3E): unified 32-step Indexed PV+QK interleave
        # (B12X_MLA_IDX_INTERLEAVE_32=1), SWA32 ksplit SMEM-hole [34816..38912) +
        # tile-0 rescale skip + SWA32 PV(s)<->QK(s+1) interleave
        # (B12X_MLA_SWA32_SMEM_HOLE=1), and Indexed u64 ballot mask in unused
        # w_head_sc (B12X_MLA_IDX_U64_MASK=1).
        19,
        key_field(
            "latent_scale_identity",
            int(float(latent_scale) == 1.0 or bool(latent_scale_per_token)),
        ),
        *spec_fields,
    )
    if fuse_mxfp8_out:
        if fuse_q_rope:
            entry = (
                kernel.call_dual_rope_mxfp8
                if has_extra
                else kernel.call_single_rope_mxfp8
            )
        else:
            entry = (
                kernel.call_dual_mxfp8 if has_extra else kernel.call_single_mxfp8
            )
    elif fuse_q_rope:
        entry = kernel.call_dual_rope if has_extra else kernel.call_single_rope
    else:
        entry = kernel.call_dual if has_extra else kernel
    if prepared is not None:
        return run_compiled(prepared, args)
    return b12x_launch(
        entry, compile_spec=compile_spec, compile_args=args, runtime_args=args
    )


@torch.library.custom_op(
    "b12x::sparse_mla_sm120_prefill_mg",
    mutates_args=("output", "lse_out"),
)
def _sparse_mla_prefill_mg_op(
    q: torch.Tensor,
    kv_flat: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_length: torch.Tensor,
    attn_sink_t: torch.Tensor,
    output: torch.Tensor,
    lse_out: torch.Tensor,
    sm_scale: float,
    latent_scale: float,
    page_block_size: int,
    topk: int,
    num_tiles: int,
    stride_kv_block: int,
    has_sink: bool,
    compute_mode: int,
    mg_n_hg: int,
    model_type: int,
    scale_format: int,
    fp8_rope: bool,
    latent_scale_per_token: bool = False,
) -> None:
    # SINGLE-CACHE op (DSV4 main / DSV4-BF16 / GLM MG). It carries the new
    # latent_scale runtime scalar and passes has_extra=False with extra device
    # args aliased to the main tensors (never read under const_expr(False)).
    _sparse_mla_prefill_mg_flat_launch(
        q,
        kv_flat,
        topk_indices,
        topk_length,
        attn_sink_t,
        output,
        lse_out,
        kv_flat,  # extra_kv_flat alias (never read)
        topk_indices,  # extra_indices alias (never read)
        topk_length,  # extra_len alias (never read)
        sm_scale,
        latent_scale,
        page_block_size,
        topk,
        num_tiles,
        stride_kv_block,
        has_sink,
        compute_mode,
        mg_n_hg,
        model_type,
        scale_format,
        fp8_rope,
        False,  # has_extra
        0,  # extra_topk
        0,  # num_main_tiles
        1,  # pbs_extra
        0,  # stride_extra_kv_block
        False,  # row_xor
        latent_scale_per_token=latent_scale_per_token,
    )


@_sparse_mla_prefill_mg_op.register_fake
def _sparse_mla_prefill_mg_fake(
    q: torch.Tensor,
    kv_flat: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_length: torch.Tensor,
    attn_sink_t: torch.Tensor,
    output: torch.Tensor,
    lse_out: torch.Tensor,
    sm_scale: float,
    latent_scale: float,
    page_block_size: int,
    topk: int,
    num_tiles: int,
    stride_kv_block: int,
    has_sink: bool,
    compute_mode: int,
    mg_n_hg: int,
    model_type: int,
    scale_format: int,
    fp8_rope: bool,
    latent_scale_per_token: bool = False,
) -> None:
    return None


@torch.library.custom_op(
    "b12x::sparse_mla_sm120_prefill_mg_dual",
    mutates_args=("output", "lse_out"),
)
def _sparse_mla_prefill_mg_dual_op(
    q: torch.Tensor,
    kv_flat: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_length: torch.Tensor,
    attn_sink_t: torch.Tensor,
    output: torch.Tensor,
    lse_out: torch.Tensor,
    extra_kv_flat: torch.Tensor,
    extra_indices_t: torch.Tensor,
    extra_len_t: torch.Tensor,
    sm_scale: float,
    latent_scale: float,
    page_block_size: int,
    topk: int,
    num_tiles: int,
    stride_kv_block: int,
    has_sink: bool,
    compute_mode: int,
    mg_n_hg: int,
    model_type: int,
    scale_format: int,
    extra_topk: int,
    num_main_tiles: int,
    pbs_extra: int,
    stride_extra_kv_block: int,
    row_xor: bool,
) -> None:
    # DUAL-CACHE op (DSV4 has_extra union -> MG). Separate from the single-cache
    # op; both carry the same outer-scale runtime scalar. has_extra is implicitly
    # True here.
    _sparse_mla_prefill_mg_flat_launch(
        q,
        kv_flat,
        topk_indices,
        topk_length,
        attn_sink_t,
        output,
        lse_out,
        extra_kv_flat,
        extra_indices_t,
        extra_len_t,
        sm_scale,
        latent_scale,
        page_block_size,
        topk,
        num_tiles,
        stride_kv_block,
        has_sink,
        compute_mode,
        mg_n_hg,
        model_type,
        scale_format,
        False,  # fp8_rope (dual cache is DSV4-only)
        True,  # has_extra
        extra_topk,
        num_main_tiles,
        pbs_extra,
        stride_extra_kv_block,
        row_xor,
    )


@_sparse_mla_prefill_mg_dual_op.register_fake
def _sparse_mla_prefill_mg_dual_fake(
    q: torch.Tensor,
    kv_flat: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_length: torch.Tensor,
    attn_sink_t: torch.Tensor,
    output: torch.Tensor,
    lse_out: torch.Tensor,
    extra_kv_flat: torch.Tensor,
    extra_indices_t: torch.Tensor,
    extra_len_t: torch.Tensor,
    sm_scale: float,
    latent_scale: float,
    page_block_size: int,
    topk: int,
    num_tiles: int,
    stride_kv_block: int,
    has_sink: bool,
    compute_mode: int,
    mg_n_hg: int,
    model_type: int,
    scale_format: int,
    extra_topk: int,
    num_main_tiles: int,
    pbs_extra: int,
    stride_extra_kv_block: int,
    row_xor: bool,
) -> None:
    return None


def run_unified_prefill_mg(
    *,
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    sm_scale: float,
    page_block_size: int,
    topk_length: torch.Tensor | None = None,
    attn_sink: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    lse_out: torch.Tensor | None = None,
    stride_kv_block: int | None = None,
    compute_mode: int = ComputeMode.FP8,
    mg_n_hg: int = 2,
    model_type: int = ModelType.DSV4,
    scale_format: int | None = None,
    latent_scale: float = 1.0,
    fp8_rope: bool | None = None,
    latent_scale_per_token: bool = False,
    extra_kv_cache: torch.Tensor | None = None,
    extra_indices: torch.Tensor | None = None,
    extra_topk_length: torch.Tensor | None = None,
    extra_page_block_size: int | None = None,
    stride_extra_kv_block: int | None = None,
    active_heads: int | None = None,
    head_offset: int = 0,
    traits_override: UnifiedMLATraits | None = None,
    prepared: object | None = None,
    q_angles: torch.Tensor | None = None,
    out_mxfp8_values: torch.Tensor | None = None,
    out_mxfp8_scale_mma: torch.Tensor | None = None,
    inv_rope_angles: torch.Tensor | None = None,
    mxfp8_heads_per_group: int | None = None,
):
    if traits_override is not None:
        model_type = int(traits_override.model_type)
    else:
        model_type = int(model_type)
    is_glm = is_glm_model_type(model_type)
    # DSV4 dual-cache (has_extra) union. all-or-none + DSV4-only (GLM has no extra
    # section). Forced BF16-QK by the caller (FI ships dual-cache as BF16 only).
    has_extra = extra_kv_cache is not None
    if has_extra:
        if extra_indices is None or extra_page_block_size is None:
            raise ValueError(
                "SM120 sparse MLA MG dual-cache prefill requires extra_kv_cache, "
                "extra_indices, and extra_page_block_size together"
            )
        if is_glm:
            raise ValueError(
                "SM120 sparse MLA MG dual-cache prefill is DSV4-only "
                "(q_head_dim==512); GLM/DSV3.2 has no extra cache"
            )
    if traits_override is not None:
        traits = traits_override
        compute_mode = int(traits.compute_mode)
        scale_format = int(traits.scale_format)
        fp8_rope = bool(traits.fp8_rope)
        latent_scale_per_token = bool(traits.latent_scale_per_token)
    else:
        if scale_format is None:
            scale_format = (
                ScaleFormat.ARBITRARY_FP32 if is_glm else ScaleFormat.UE8M0_BYTE
            )
        scale_format = int(scale_format)
        traits = resolve_unplanned_traits(
            int(q.shape[-1]),
            kv_cache.dtype,
            int(kv_cache.shape[-1]),
            model_type=model_type,
            scale_format=scale_format,
            fp8_rope=fp8_rope,
            latent_scale_per_token=bool(latent_scale_per_token),
        )
        compute_mode = int(traits.compute_mode)
        fp8_rope = bool(traits.fp8_rope)
        latent_scale_per_token = bool(traits.latent_scale_per_token)
    expected_qdim = {
        ModelType.DSV4: _DSV4_HEAD_DIM,
        ModelType.GLM_NSA: _GLM_HEAD_DIM,
        ModelType.GLM_NEXT: _GLM_NEXT_HEAD_DIM,
        ModelType.DSV41: 512,
    }.get(model_type)
    if expected_qdim is None:
        raise ValueError(f"unsupported sparse MLA model_type={model_type}")
    if int(q.shape[-1]) != expected_qdim:
        raise ValueError(
            f"SM120 sparse MLA MG prefill ({'GLM' if is_glm else 'DSV4'}) expects "
            f"q_head_dim={expected_qdim}, got {int(q.shape[-1])}"
        )
    if int(mg_n_hg) not in (1, 2, 4):
        raise ValueError(
            f"SM120 sparse MLA MG prefill supports mg_n_hg in {{1, 2, 4}}, got {mg_n_hg}"
        )
    num_tokens, heads, _ = q.shape
    total_heads = int(heads)
    if active_heads is None:
        active_heads = total_heads
    active_heads = int(active_heads)
    head_offset = int(head_offset)
    if active_heads <= 0:
        raise ValueError(
            f"SM120 sparse MLA MG prefill requires active_heads>0, got {active_heads}"
        )
    if head_offset < 0 or head_offset + active_heads > total_heads:
        raise ValueError(
            "SM120 sparse MLA MG prefill head range out of bounds: "
            f"head_offset={head_offset}, active_heads={active_heads}, total_heads={total_heads}"
        )
    # Wave 32.2 Track 4A: auto-promote mg_n_hg=2 -> 4 (64 heads/CTA, grid=M) on
    # DSV4.1 BF16 when B12X_MLA_PREFILL_MG4=1 (default 0) and active_heads % 64 == 0.
    if (
        int(mg_n_hg) == 2
        and _mla_mg4_enabled()
        and model_type == ModelType.DSV41
        and compute_mode == ComputeMode.BF16
        and not bool(traits.fp8_internal)
        and active_heads % (4 * int(traits.hpb)) == 0
    ):
        mg_n_hg = 4
    # heads_per_cta = mg_n_hg * HPB. mg_n_hg==2 covers paired head groups; mg_n_hg==1
    # covers a single-group launch, including 16-head tails and the heads==8
    # valid_hpb shard. The caller picks mg_n_hg and active head range.
    heads_per_cta = int(mg_n_hg) * int(traits.hpb)
    full_head_tile = active_heads % heads_per_cta == 0
    valid_hpb_shard = int(mg_n_hg) == 1 and active_heads == int(traits.hpb) // 2
    if not full_head_tile and not valid_hpb_shard:
        raise ValueError(
            f"SM120 sparse MLA MG prefill (mg_n_hg={mg_n_hg}) requires heads divisible "
            f"by {heads_per_cta} (or active_heads==hpb//2 with mg_n_hg==1 for the "
            f"8-head shard), got active_heads={active_heads}"
        )

    topk = int(topk_indices.shape[1])
    num_main_tiles = (topk + _CAND_WINDOW - 1) // _CAND_WINDOW
    device = q.device
    if topk_length is None:
        topk_length = torch.full((num_tokens,), topk, dtype=torch.int32, device=device)
    else:
        topk_length = topk_length.to(device=device, dtype=torch.int32).contiguous()

    has_sink = attn_sink is not None
    if has_sink:
        attn_sink_t = attn_sink.to(device=device, dtype=torch.float32).contiguous()
    else:
        # ``has_sink=False`` const-expr-elides every device read of this
        # argument. Reuse one caller-owned int32 length word as an f32-typed
        # placeholder instead of allocating a CUDA tensor on every serving
        # launch (including during graph capture).
        attn_sink_t = topk_length.view(torch.float32).as_strided((1,), (1,))

    if stride_kv_block is None:
        if model_type == ModelType.DSV41:
            stride_kv_block = int(kv_cache.stride(0)) * kv_cache.element_size()
        else:
            stride_kv_block = _cache_block_stride_bytes(
                kv_cache,
                page_size=int(page_block_size),
                is_glm=bool(is_glm),
                record_bytes=int(traits.kv_gmem_stride),
            )

    q = q.contiguous()
    topk_indices = topk_indices.contiguous()
    fuse_mxfp8_out = (
        out_mxfp8_values is not None or out_mxfp8_scale_mma is not None
    )
    if fuse_mxfp8_out and output is not None:
        raise ValueError(
            "output and out_mxfp8_values/out_mxfp8_scale_mma are mutually exclusive; "
            "pass output=None when using fused MLA->MXFP8 output"
        )
    if output is None and not fuse_mxfp8_out:
        output = torch.empty(
            (num_tokens, heads, int(traits.d_v)),
            dtype=torch.bfloat16,
            device=device,
        )
    if lse_out is None:
        lse_out = torch.empty((num_tokens, heads), dtype=torch.float32, device=device)

    if has_extra:
        # DSV4 dual-cache union -> the separate dual op. num_main_tiles main chunks
        # then ceil(extra_topk/64) extra chunks; the kernel masks each section by
        # its per-token length. row_xor = (pbs_extra == 2) (FI USE_WFP8_ROW_XOR).
        pbs_extra = int(extra_page_block_size)
        if stride_extra_kv_block is None:
            if model_type == ModelType.DSV41:
                stride_extra_kv_block = (
                    int(extra_kv_cache.stride(0)) * extra_kv_cache.element_size()
                )
            else:
                stride_extra_kv_block = _cache_block_stride_bytes(
                    extra_kv_cache,
                    page_size=pbs_extra,
                    is_glm=False,
                )
        extra_topk = int(extra_indices.shape[1])
        num_extra_tiles = (extra_topk + _CAND_WINDOW - 1) // _CAND_WINDOW
        num_tiles = num_main_tiles + num_extra_tiles
        row_xor = pbs_extra == 2
        extra_indices_t = extra_indices.contiguous()
        if extra_topk_length is None:
            extra_len_t = torch.full(
                (num_tokens,), extra_topk, dtype=torch.int32, device=device
            )
        else:
            extra_len_t = extra_topk_length.to(
                device=device, dtype=torch.int32
            ).contiguous()
        if (
            full_head_tile
            and active_heads == total_heads
            and head_offset == 0
            and not traits.fp8_internal
            and q_angles is None
            and not fuse_mxfp8_out
            and prepared is None
            and not compile_only_launches_enabled()
        ):
            torch.ops.b12x.sparse_mla_sm120_prefill_mg_dual(
                q,
                _cache_base_tensor(kv_cache),
                topk_indices,
                topk_length,
                attn_sink_t,
                output,
                lse_out,
                _cache_base_tensor(extra_kv_cache),
                extra_indices_t,
                extra_len_t,
                float(sm_scale),
                float(latent_scale),
                int(page_block_size),
                int(topk),
                int(num_tiles),
                int(stride_kv_block),
                bool(has_sink),
                int(compute_mode),
                int(mg_n_hg),
                model_type,
                scale_format,
                int(extra_topk),
                int(num_main_tiles),
                int(pbs_extra),
                int(stride_extra_kv_block),
                bool(row_xor),
            )
        else:
            result = _sparse_mla_prefill_mg_flat_launch(
                q,
                _cache_base_tensor(kv_cache),
                topk_indices,
                topk_length,
                attn_sink_t,
                output,
                lse_out,
                _cache_base_tensor(extra_kv_cache),
                extra_indices_t,
                extra_len_t,
                float(sm_scale),
                float(latent_scale),
                int(page_block_size),
                int(topk),
                int(num_tiles),
                int(stride_kv_block),
                bool(has_sink),
                int(compute_mode),
                int(mg_n_hg),
                model_type,
                scale_format,
                False,
                True,
                int(extra_topk),
                int(num_main_tiles),
                int(pbs_extra),
                int(stride_extra_kv_block),
                bool(row_xor),
                active_heads=active_heads,
                head_offset=head_offset,
                fp8_internal=bool(traits.fp8_internal),
                prepared=prepared,
                q_angles=q_angles,
                out_mxfp8_values=out_mxfp8_values,
                out_mxfp8_scale_mma=out_mxfp8_scale_mma,
                inv_rope_angles=inv_rope_angles,
                mxfp8_heads_per_group=mxfp8_heads_per_group,
            )
            if compile_only_launches_enabled():
                return result
        return (
            (out_mxfp8_values, out_mxfp8_scale_mma, lse_out)
            if fuse_mxfp8_out
            else (output, lse_out)
        )

    if (
        full_head_tile
        and active_heads == total_heads
        and head_offset == 0
        and not traits.fp8_internal
        and q_angles is None
        and not fuse_mxfp8_out
        and prepared is None
        and not compile_only_launches_enabled()
    ):
        torch.ops.b12x.sparse_mla_sm120_prefill_mg(
            q,
            _cache_base_tensor(kv_cache),
            topk_indices,
            topk_length,
            attn_sink_t,
            output,
            lse_out,
            float(sm_scale),
            float(latent_scale),
            int(page_block_size),
            int(topk),
            int(num_main_tiles),
            int(stride_kv_block),
            bool(has_sink),
            int(compute_mode),
            int(mg_n_hg),
            model_type,
            scale_format,
            bool(traits.fp8_rope),
            bool(latent_scale_per_token),
        )
    else:
        result = _sparse_mla_prefill_mg_flat_launch(
            q,
            _cache_base_tensor(kv_cache),
            topk_indices,
            topk_length,
            attn_sink_t,
            output,
            lse_out,
            _cache_base_tensor(kv_cache),  # extra_kv_flat alias (never read)
            topk_indices,  # extra_indices alias (never read)
            topk_length,  # extra_len alias (never read)
            float(sm_scale),
            float(latent_scale),
            int(page_block_size),
            int(topk),
            int(num_main_tiles),
            int(stride_kv_block),
            bool(has_sink),
            int(compute_mode),
            int(mg_n_hg),
            model_type,
            scale_format,
            bool(traits.fp8_rope),
            False,  # has_extra
            0,  # extra_topk
            0,  # num_main_tiles
            1,  # pbs_extra
            0,  # stride_extra_kv_block
            False,  # row_xor
            active_heads=active_heads,
            head_offset=head_offset,
            latent_scale_per_token=bool(latent_scale_per_token),
            fp8_internal=bool(traits.fp8_internal),
            prepared=prepared,
            q_angles=q_angles,
            out_mxfp8_values=out_mxfp8_values,
            out_mxfp8_scale_mma=out_mxfp8_scale_mma,
            inv_rope_angles=inv_rope_angles,
            mxfp8_heads_per_group=mxfp8_heads_per_group,
        )
        if compile_only_launches_enabled():
            return result
    return (
        (out_mxfp8_values, out_mxfp8_scale_mma, lse_out)
        if fuse_mxfp8_out
        else (output, lse_out)
    )
