# Copyright (c) 2026 by the b12x authors.
# Licensed under the Apache License, Version 2.0.

"""Fused 4-MMA SM120 QMMA helpers dedicated to W4A8 Phase 1 & Phase 2 kernels.

Kept isolated from ``b12x._lib.intrinsics.mma`` so unrelated GEMM/decode kernels
do not see a source-dependency hash change when W4A8 prefill intrinsics evolve.
"""

import os
from typing import Tuple

from cutlass import Float32, Int32, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op


def w4a8_fused_ldsm_mma4x_enabled() -> bool:
    """Fuse next-M-block ``ldmatrix.m8n8.x4`` inside the 4-MMA inline asm block (W32.1-1A).

    Guarded by ``B12X_W4A8_FUSED_LDSM_MMA4X`` (default ``"0"``). Emits
    ``ldmatrix.sync.aligned.m8n8.x4.shared.b16`` inside the same
    ``has_side_effects=True`` ``inline_asm`` block as the 4 QMMAs so ptxas
    cannot hoist all 7 subsequent ``LDSM``s ahead of Q0, keeping live A
    registers at 8 instead of 32 with exact 32 ``LDSM``s/K128.
    """
    return os.getenv("B12X_W4A8_FUSED_LDSM_MMA4X", "0").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def w4a8_mma_side_effects_enabled() -> bool:
    """Keep fused 4-MMA inline asm ordered against ``ldmatrix`` (PF30.8-1C).

    Guarded by ``B12X_W4A8_MMA_SIDE_EFFECTS`` (default ``"1"`` ->
    ``has_side_effects=True``). Prevents LLVM/ptxas from hoisting all 8
    ``LDSM`` loads across M-blocks ahead of the fused QMMA blocks and causing
    124-153 R->R MOV quad-fragmentation thrash.
    """
    return os.getenv("B12X_W4A8_MMA_SIDE_EFFECTS", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def w4a8_mma_split2x_enabled() -> bool:
    """Split fused 4-MMA inline asm into 2x 2-MMA blocks with lazy B unpack (W32-1C).

    Guarded by ``B12X_W4A8_MMA_SPLIT2X`` (default ``"1"``). Replaces the
    16-output/33-input ``mma_4x`` asm block with two 8-output/19-input
    ``mma_2x`` blocks, lazy B-pair unpack (4 live B regs instead of 8), and
    fenced 2-M-block ``LDSM`` double-buffering across ``kb=0->1`` to eliminate
    the 71-134 MOV/K128 accumulator-quad fragmentation storm.
    """
    return os.getenv("B12X_W4A8_MMA_SPLIT2X", "0").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def w4a8_ldsm_warp_fence_enabled() -> bool:
    """Insert a PTX ``bar.warp.sync 0xffffffff;`` scheduling barrier every 2 M-blocks (PF30.9-2A).

    Guarded by ``B12X_W4A8_LDSM_WARP_FENCE`` (default ``"1"``). Caps ptxas
    ``LDSM`` hoisting across M-blocks inside ``compute_m >= 64`` K64 loops so
    live A registers drop from 32 to <= 8, breaking the 141-181 MOV/K64
    accumulator quad-fragmentation storm and freeing SM registers for co-residency.
    """
    return os.getenv("B12X_W4A8_LDSM_WARP_FENCE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _parse_break_mov_storm_env(env_name: str) -> int:
    raw = os.getenv(env_name, "0").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return 0
    if raw in ("1", "true", "yes", "on"):
        return 1
    if raw == "2":
        return 2
    try:
        val = int(raw)
    except ValueError:
        return 0
    return val if val in (0, 1, 2) else 0


def w4a8_p1_break_mov_storm() -> int:
    """Break the 79-MOV LDSM-hoisting storm on Phase 1 ``m_blocks == 8`` (W32.2-3A).

    Guarded by ``B12X_W4A8_P1_BREAK_MOV_STORM`` (default ``"0"``):
      - ``0``: disabled (baseline 8-block ping-pong).
      - ``1``: single halfway ``w4a8_warp_sched_fence()`` after ``blk == 3``
        (caps live hoisted A regs from 32 -> 16 so accumulators stay quad-aligned).
      - ``2``: 2-iteration ``unroll=1`` loop over 4-M-block halves (0 ``WARPSYNC``,
        caps live hoisted A regs <= 16 across the loop boundary, STACK == 0 B).
    """
    return _parse_break_mov_storm_env("B12X_W4A8_P1_BREAK_MOV_STORM")


def w4a8_p2_break_mov_storm() -> int:
    """Break the 104-MOV LDSM-hoisting storm on Phase 2 ``m_blocks == 8`` (W32.2-3A).

    Guarded by ``B12X_W4A8_P2_BREAK_MOV_STORM`` (default ``"0"``):
      - ``0``: disabled (baseline 8-block ping-pong).
      - ``1``: single halfway ``w4a8_warp_sched_fence()`` after ``blk == 3``.
      - ``2``: 2-iteration ``unroll=1`` loop over 4-M-block halves (0 ``WARPSYNC``,
        STACK == 0 B).
    """
    return _parse_break_mov_storm_env("B12X_W4A8_P2_BREAK_MOV_STORM")


@dsl_user_op
def w4a8_warp_sched_fence(*, loc=None, ip=None) -> None:
    """Emit a PTX-level ``bar.warp.sync 0xffffffff;`` scheduling barrier (PF30.9-2A).

    All 32 warp lanes are already converged at ``ldmatrix.sync.aligned`` /
    ``mma.sync.aligned`` boundaries. This barrier prevents ptxas's latency-hiding
    scheduler from hoisting later M-blocks' ``LDSM`` loads across earlier QMMAs.
    """
    llvm.inline_asm(
        None,
        [],
        "bar.warp.sync 0xffffffff;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _mxfp8_mma_4x_m16n8k32_f32_e2m1_impl(
    d_vals: Tuple[Float32, ...],
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b_pairs: Tuple[Tuple[Uint32, Uint32], ...],
    sfa: Uint32,
    sfb_vals: Tuple[Uint32, ...],
    bid_a: int,
    tid_a: int,
    bid_b: int,
    tid_b: int,
    side_effects: bool | None = None,
    *,
    loc=None,
    ip=None,
) -> Tuple[Float32, ...]:
    """Emit four back-to-back SM120 block-scaled QMMAs sharing (a0..a3, sfa).

    Operand layout inside a single ``llvm.inline_asm`` block:
      - ``$0..$15``:  16 FP32 accumulator outputs (4 groups of 4), tied via
        constraints ``0..15`` to the corresponding input accumulators.
      - ``$16..$19``: shared E4M3 activation fragment ``(a0, a1, a2, a3)``.
      - ``$20..$27``: four E2M1 weight fragment pairs ``(b_i0, b_i1)``.
      - ``$28``:      shared UE8M0 activation scale word ``sfa``.
      - ``$29..$32``: four UE8M0 weight scale words ``sfb0..sfb3``.
    """
    ba = int(bid_a)
    ta = int(tid_a)
    bb = int(bid_b)
    tb = int(tid_b)
    asm = f"""
        mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0
        {{$0, $1, $2, $3}},
        {{$16, $17, $18, $19}},
        {{$20, $21}},
        {{$0, $1, $2, $3}},
        {{$28}}, {{{ba}, {ta}}},
        {{$29}}, {{{bb}, {tb}}};
        mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0
        {{$4, $5, $6, $7}},
        {{$16, $17, $18, $19}},
        {{$22, $23}},
        {{$4, $5, $6, $7}},
        {{$28}}, {{{ba}, {ta}}},
        {{$30}}, {{{bb}, {tb}}};
        mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0
        {{$8, $9, $10, $11}},
        {{$16, $17, $18, $19}},
        {{$24, $25}},
        {{$8, $9, $10, $11}},
        {{$28}}, {{{ba}, {ta}}},
        {{$31}}, {{{bb}, {tb}}};
        mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0
        {{$12, $13, $14, $15}},
        {{$16, $17, $18, $19}},
        {{$26, $27}},
        {{$12, $13, $14, $15}},
        {{$28}}, {{{ba}, {ta}}},
        {{$32}}, {{{bb}, {tb}}};
        """
    constraints = (
        "=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,"
        "r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,"
        "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15"
    )
    operands = [
        Uint32(v).ir_value(loc=loc, ip=ip)
        for v in (
            a0,
            a1,
            a2,
            a3,
            b_pairs[0][0],
            b_pairs[0][1],
            b_pairs[1][0],
            b_pairs[1][1],
            b_pairs[2][0],
            b_pairs[2][1],
            b_pairs[3][0],
            b_pairs[3][1],
            sfa,
            sfb_vals[0],
            sfb_vals[1],
            sfb_vals[2],
            sfb_vals[3],
        )
    ] + [Float32(v).ir_value(loc=loc, ip=ip) for v in d_vals]
    use_side_effects = (
        w4a8_mma_side_effects_enabled()
        if side_effects is None
        else bool(side_effects)
    )
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 16),
        operands,
        asm,
        constraints,
        has_side_effects=use_side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip))
        for i in range(16)
    )


@dsl_user_op
def mxfp8_mma_m16n16k32_gate_up_e2m1(
    g00: Float32,
    g01: Float32,
    g02: Float32,
    g03: Float32,
    u00: Float32,
    u01: Float32,
    u02: Float32,
    u03: Float32,
    g10: Float32,
    g11: Float32,
    g12: Float32,
    g13: Float32,
    u10: Float32,
    u11: Float32,
    u12: Float32,
    u13: Float32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    gb00: Uint32,
    gb01: Uint32,
    ub00: Uint32,
    ub01: Uint32,
    gb10: Uint32,
    gb11: Uint32,
    ub10: Uint32,
    ub11: Uint32,
    sfa: Uint32,
    gsfb0: Uint32,
    usfb0: Uint32,
    gsfb1: Uint32,
    usfb1: Uint32,
    bid_a: int = 0,
    tid_a: int = 0,
    bid_b: int = 0,
    tid_b: int = 0,
    side_effects: bool | None = None,
    *,
    loc=None,
    ip=None,
) -> Tuple[Float32, ...]:
    """Fused 4-MMA SM120 QMMA for gated FC1 (gate[0], up[0], gate[1], up[1])."""
    return _mxfp8_mma_4x_m16n8k32_f32_e2m1_impl(
        (
            g00, g01, g02, g03,
            u00, u01, u02, u03,
            g10, g11, g12, g13,
            u10, u11, u12, u13,
        ),
        a0,
        a1,
        a2,
        a3,
        ((gb00, gb01), (ub00, ub01), (gb10, gb11), (ub10, ub11)),
        sfa,
        (gsfb0, usfb0, gsfb1, usfb1),
        bid_a,
        tid_a,
        bid_b,
        tid_b,
        side_effects=side_effects,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mxfp8_mma_m16n32k32_e2m1(
    d00: Float32,
    d01: Float32,
    d02: Float32,
    d03: Float32,
    d10: Float32,
    d11: Float32,
    d12: Float32,
    d13: Float32,
    d20: Float32,
    d21: Float32,
    d22: Float32,
    d23: Float32,
    d30: Float32,
    d31: Float32,
    d32: Float32,
    d33: Float32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b00: Uint32,
    b01: Uint32,
    b10: Uint32,
    b11: Uint32,
    b20: Uint32,
    b21: Uint32,
    b30: Uint32,
    b31: Uint32,
    sfa: Uint32,
    sfb0: Uint32,
    sfb1: Uint32,
    sfb2: Uint32,
    sfb3: Uint32,
    bid_a: int = 0,
    tid_a: int = 0,
    bid_b: int = 0,
    tid_b: int = 0,
    side_effects: bool | None = None,
    *,
    loc=None,
    ip=None,
) -> Tuple[Float32, ...]:
    """Fused 4-MMA SM120 QMMA for FC2 ``m16n32k32`` (nt = 0, 1, 2, 3)."""
    return _mxfp8_mma_4x_m16n8k32_f32_e2m1_impl(
        (
            d00, d01, d02, d03,
            d10, d11, d12, d13,
            d20, d21, d22, d23,
            d30, d31, d32, d33,
        ),
        a0,
        a1,
        a2,
        a3,
        ((b00, b01), (b10, b11), (b20, b21), (b30, b31)),
        sfa,
        (sfb0, sfb1, sfb2, sfb3),
        bid_a,
        tid_a,
        bid_b,
        tid_b,
        side_effects=side_effects,
        loc=loc,
        ip=ip,
    )


def _mxfp8_mma_2x_m16n8k32_f32_e2m1_impl(
    d_vals: Tuple[Float32, ...],
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b00: Uint32,
    b01: Uint32,
    b10: Uint32,
    b11: Uint32,
    sfa: Uint32,
    sfb0: Uint32,
    sfb1: Uint32,
    bid_a: int,
    tid_a: int,
    bid_b: int,
    tid_b: int,
    side_effects: bool | None = None,
    *,
    loc=None,
    ip=None,
) -> Tuple[Float32, ...]:
    """Emit two back-to-back SM120 block-scaled QMMAs sharing (a0..a3, sfa).

    Operand layout inside ``llvm.inline_asm`` (8 outputs / 19 inputs vs 16/33
    for ``mma_4x``):
      - ``$0..$7``:   8 FP32 accumulator outputs (2 quads), tied via ``0..7``.
      - ``$8..$11``:  shared E4M3 activation fragment ``(a0, a1, a2, a3)``.
      - ``$12..$15``: two E2M1 weight fragment pairs ``(b00, b01), (b10, b11)``.
      - ``$16``:      shared UE8M0 activation scale word ``sfa``.
      - ``$17..$18``: two UE8M0 weight scale words ``(sfb0, sfb1)``.
    """
    ba = int(bid_a)
    ta = int(tid_a)
    bb = int(bid_b)
    tb = int(tid_b)
    asm = f"""
        mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0
        {{$0, $1, $2, $3}},
        {{$8, $9, $10, $11}},
        {{$12, $13}},
        {{$0, $1, $2, $3}},
        {{$16}}, {{{ba}, {ta}}},
        {{$17}}, {{{bb}, {tb}}};
        mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0
        {{$4, $5, $6, $7}},
        {{$8, $9, $10, $11}},
        {{$14, $15}},
        {{$4, $5, $6, $7}},
        {{$16}}, {{{ba}, {ta}}},
        {{$18}}, {{{bb}, {tb}}};
        """
    constraints = (
        "=f,=f,=f,=f,=f,=f,=f,=f,"
        "r,r,r,r,r,r,r,r,r,r,r,"
        "0,1,2,3,4,5,6,7"
    )
    operands = [
        Uint32(v).ir_value(loc=loc, ip=ip)
        for v in (
            a0,
            a1,
            a2,
            a3,
            b00,
            b01,
            b10,
            b11,
            sfa,
            sfb0,
            sfb1,
        )
    ] + [Float32(v).ir_value(loc=loc, ip=ip) for v in d_vals]
    use_side_effects = (
        w4a8_mma_side_effects_enabled()
        if side_effects is None
        else bool(side_effects)
    )
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 8),
        operands,
        asm,
        constraints,
        has_side_effects=use_side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip))
        for i in range(8)
    )


@dsl_user_op
def mxfp8_mma_m16n8k32_2x_e2m1(
    d00: Float32,
    d01: Float32,
    d02: Float32,
    d03: Float32,
    d10: Float32,
    d11: Float32,
    d12: Float32,
    d13: Float32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b00: Uint32,
    b01: Uint32,
    b10: Uint32,
    b11: Uint32,
    sfa: Uint32,
    sfb0: Uint32,
    sfb1: Uint32,
    bid_a: int = 0,
    tid_a: int = 0,
    bid_b: int = 0,
    tid_b: int = 0,
    side_effects: bool | None = None,
    *,
    loc=None,
    ip=None,
) -> Tuple[Float32, ...]:
    """Fused 2-MMA SM120 QMMA sharing (a0..a3, sfa) for W32-1C (FC1 gate+up or FC2 N-pair)."""
    return _mxfp8_mma_2x_m16n8k32_f32_e2m1_impl(
        (d00, d01, d02, d03, d10, d11, d12, d13),
        a0,
        a1,
        a2,
        a3,
        b00,
        b01,
        b10,
        b11,
        sfa,
        sfb0,
        sfb1,
        bid_a,
        tid_a,
        bid_b,
        tid_b,
        side_effects=side_effects,
        loc=loc,
        ip=ip,
    )


def _mxfp8_mma_4x_m16n8k32_with_ldsm_impl(
    d_vals: Tuple[Float32, ...],
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b_pairs: Tuple[Tuple[Uint32, Uint32], ...],
    sfa: Uint32,
    sfb_vals: Tuple[Uint32, ...],
    next_a_smem: Int32,
    bid_a: int,
    tid_a: int,
    bid_b: int,
    tid_b: int,
    *,
    loc=None,
    ip=None,
) -> Tuple[object, ...]:
    """Emit next-M-block ``ldmatrix.m8n8.x4`` fused inside four back-to-back SM120 QMMAs (W32.1-1A).

    Operand layout inside a single ``has_side_effects=True`` ``llvm.inline_asm`` block:
      - ``$0..$15``:  16 FP32 accumulator outputs (4 quads), tied via ``0..15``.
      - ``$16..$19``: 4 Uint32 early-clobber outputs ``(na0, na1, na2, na3)`` for
        the next M-block's E4M3 activation fragment loaded via ``ldmatrix``.
      - ``$20..$23``: current E4M3 activation fragment ``(a0, a1, a2, a3)``.
      - ``$24..$31``: four E2M1 weight fragment pairs ``(b_i0, b_i1)``.
      - ``$32``:      shared UE8M0 activation scale word ``sfa``.
      - ``$33..$36``: four UE8M0 weight scale words ``sfb0..sfb3``.
      - ``$37``:      shared-memory byte address ``next_a_smem`` for next M-block.
    """
    ba = int(bid_a)
    ta = int(tid_a)
    bb = int(bid_b)
    tb = int(tid_b)
    asm = f"""
        ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{$16, $17, $18, $19}}, [$37];
        mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0
        {{$0, $1, $2, $3}},
        {{$20, $21, $22, $23}},
        {{$24, $25}},
        {{$0, $1, $2, $3}},
        {{$32}}, {{{ba}, {ta}}},
        {{$33}}, {{{bb}, {tb}}};
        mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0
        {{$4, $5, $6, $7}},
        {{$20, $21, $22, $23}},
        {{$26, $27}},
        {{$4, $5, $6, $7}},
        {{$32}}, {{{ba}, {ta}}},
        {{$34}}, {{{bb}, {tb}}};
        mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0
        {{$8, $9, $10, $11}},
        {{$20, $21, $22, $23}},
        {{$28, $29}},
        {{$8, $9, $10, $11}},
        {{$32}}, {{{ba}, {ta}}},
        {{$35}}, {{{bb}, {tb}}};
        mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0
        {{$12, $13, $14, $15}},
        {{$20, $21, $22, $23}},
        {{$30, $31}},
        {{$12, $13, $14, $15}},
        {{$32}}, {{{ba}, {ta}}},
        {{$36}}, {{{bb}, {tb}}};
        """
    constraints = (
        "=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,"
        "=&r,=&r,=&r,=&r,"
        "r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,"
        "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15"
    )
    operands = (
        [
            Uint32(v).ir_value(loc=loc, ip=ip)
            for v in (
                a0,
                a1,
                a2,
                a3,
                b_pairs[0][0],
                b_pairs[0][1],
                b_pairs[1][0],
                b_pairs[1][1],
                b_pairs[2][0],
                b_pairs[2][1],
                b_pairs[3][0],
                b_pairs[3][1],
                sfa,
                sfb_vals[0],
                sfb_vals[1],
                sfb_vals[2],
                sfb_vals[3],
            )
        ]
        + [Int32(next_a_smem).ir_value(loc=loc, ip=ip)]
        + [Float32(v).ir_value(loc=loc, ip=ip) for v in d_vals]
    )
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 16 + [T.i32()] * 4),
        operands,
        asm,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip))
        for i in range(16)
    ) + tuple(
        Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip))
        for i in range(16, 20)
    )


@dsl_user_op
def mxfp8_mma_m16n16k32_gate_up_e2m1_with_ldsm(
    g00: Float32,
    g01: Float32,
    g02: Float32,
    g03: Float32,
    u00: Float32,
    u01: Float32,
    u02: Float32,
    u03: Float32,
    g10: Float32,
    g11: Float32,
    g12: Float32,
    g13: Float32,
    u10: Float32,
    u11: Float32,
    u12: Float32,
    u13: Float32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    gb00: Uint32,
    gb01: Uint32,
    ub00: Uint32,
    ub01: Uint32,
    gb10: Uint32,
    gb11: Uint32,
    ub10: Uint32,
    ub11: Uint32,
    sfa: Uint32,
    gsfb0: Uint32,
    usfb0: Uint32,
    gsfb1: Uint32,
    usfb1: Uint32,
    next_a_smem: Int32,
    bid_a: int = 0,
    tid_a: int = 0,
    bid_b: int = 0,
    tid_b: int = 0,
    *,
    loc=None,
    ip=None,
) -> Tuple[object, ...]:
    """Fused LDSM(blk+1) + 4-MMA SM120 QMMA for gated FC1 (W32.1-1A)."""
    return _mxfp8_mma_4x_m16n8k32_with_ldsm_impl(
        (
            g00, g01, g02, g03,
            u00, u01, u02, u03,
            g10, g11, g12, g13,
            u10, u11, u12, u13,
        ),
        a0,
        a1,
        a2,
        a3,
        ((gb00, gb01), (ub00, ub01), (gb10, gb11), (ub10, ub11)),
        sfa,
        (gsfb0, usfb0, gsfb1, usfb1),
        next_a_smem,
        bid_a,
        tid_a,
        bid_b,
        tid_b,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mxfp8_mma_m16n32k32_e2m1_with_ldsm(
    d00: Float32,
    d01: Float32,
    d02: Float32,
    d03: Float32,
    d10: Float32,
    d11: Float32,
    d12: Float32,
    d13: Float32,
    d20: Float32,
    d21: Float32,
    d22: Float32,
    d23: Float32,
    d30: Float32,
    d31: Float32,
    d32: Float32,
    d33: Float32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b00: Uint32,
    b01: Uint32,
    b10: Uint32,
    b11: Uint32,
    b20: Uint32,
    b21: Uint32,
    b30: Uint32,
    b31: Uint32,
    sfa: Uint32,
    sfb0: Uint32,
    sfb1: Uint32,
    sfb2: Uint32,
    sfb3: Uint32,
    next_a_smem: Int32,
    bid_a: int = 0,
    tid_a: int = 0,
    bid_b: int = 0,
    tid_b: int = 0,
    *,
    loc=None,
    ip=None,
) -> Tuple[object, ...]:
    """Fused LDSM(blk+1) + 4-MMA SM120 QMMA for FC2 ``m16n32k32`` (W32.1-1A)."""
    return _mxfp8_mma_4x_m16n8k32_with_ldsm_impl(
        (
            d00, d01, d02, d03,
            d10, d11, d12, d13,
            d20, d21, d22, d23,
            d30, d31, d32, d33,
        ),
        a0,
        a1,
        a2,
        a3,
        ((b00, b01), (b10, b11), (b20, b21), (b30, b31)),
        sfa,
        (sfb0, sfb1, sfb2, sfb3),
        next_a_smem,
        bid_a,
        tid_a,
        bid_b,
        tid_b,
        loc=loc,
        ip=ip,
    )


__all__ = [
    "mxfp8_mma_m16n8k32_2x_e2m1",
    "mxfp8_mma_m16n16k32_gate_up_e2m1",
    "mxfp8_mma_m16n16k32_gate_up_e2m1_with_ldsm",
    "mxfp8_mma_m16n32k32_e2m1",
    "mxfp8_mma_m16n32k32_e2m1_with_ldsm",
    "w4a8_fused_ldsm_mma4x_enabled",
    "w4a8_ldsm_warp_fence_enabled",
    "w4a8_mma_side_effects_enabled",
    "w4a8_mma_split2x_enabled",
    "w4a8_p1_break_mov_storm",
    "w4a8_p2_break_mov_storm",
    "w4a8_warp_sched_fence",
]
