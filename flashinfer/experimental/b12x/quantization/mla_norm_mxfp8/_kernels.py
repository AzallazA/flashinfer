# SPDX-License-Identifier: Apache-2.0
"""Split RMSNorm with a BF16 query seam before floored MXFP8 encoding."""

import triton
import triton.language as tl
from b12x.gemm.blockscaled._quantize import _scale_offset


@triton.jit(do_not_specialize=["COS_STRIDE", "SIN_STRIDE"])
def mla_norm_mxfp8_kernel(
    X,
    QW,
    KW,
    QBF,
    KV,
    Q8,
    ROWS,
    S,
    Q_FEATURES: tl.constexpr,
    KV_FEATURES: tl.constexpr,
    EPSILON: tl.constexpr,
    MIN_AMAX: tl.constexpr,
    INCOMING_PDL: tl.constexpr,
    RELEASE_DEPENDENTS: tl.constexpr,
    ANGLES=None,
    FUSE_KV_ROPE: tl.constexpr = False,
    SPLIT_ANGLES: tl.constexpr = False,
    WRITE_QBF: tl.constexpr = True,
    WRITE_SCALE_ROWS: tl.constexpr = True,
    COS=None,
    SIN=None,
    COS_STRIDE=0,
    SIN_STRIDE=0,
    KV_ROPE_DIM: tl.constexpr = 0,
    KV_SWA_OUT=None,
    QUANTIZE_SWA_KV: tl.constexpr = False,
    WRITE_KV_BF16: tl.constexpr = True,
):
    row = tl.program_id(0).to(tl.int64)
    task = tl.program_id(1)
    if RELEASE_DEPENDENTS:
        # The dependent GEMM may load its immutable RHS now; it waits before
        # consuming Q8 and S, which are written below.
        tl.extra.cuda.gdc_launch_dependents()
    if task == 0:
        c = tl.arange(0, 2048)
        w = tl.load(QW + c, c < Q_FEATURES, 0).to(tl.float32)
        if INCOMING_PDL:
            tl.extra.cuda.gdc_wait()
        x = tl.load(X + row * (Q_FEATURES + KV_FEATURES) + c, c < Q_FEATURES, 0).to(
            tl.float32
        )
        variance = tl.sum(x * x, 0) / Q_FEATURES
        y = (x * tl.rsqrt(variance + EPSILON) * w).to(QBF.dtype.element_ty)
        if WRITE_QBF:
            tl.store(QBF + row * Q_FEATURES + c, y, c < Q_FEATURES)
        grouped = tl.reshape(y.to(tl.float32), (64, 32))
        amax = tl.maximum(tl.max(tl.abs(grouped), 1), MIN_AMAX)
        bits = (amax * (1.0 / 448.0)).to(tl.uint32, bitcast=True)
        exponent = (
            ((bits >> 23) & 255).to(tl.int32)
            - 127
            + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        )
        exponent = tl.minimum(tl.maximum(exponent, -127), 127)
        inv_scale_bits = tl.where(
            exponent == 127,
            bits * 0 + 0x00400000,
            (127 - exponent).to(tl.uint32) << 23,
        )
        inv_scale = inv_scale_bits.to(tl.float32, bitcast=True)
        quant = tl.minimum(
            tl.maximum(grouped * inv_scale[:, None], -448.0), 448.0
        ).to(tl.float8e4nv)
        tl.store(Q8 + row * Q_FEATURES + c, tl.reshape(quant, (2048,)), c < Q_FEATURES)
        group = tl.arange(0, 64)
        byte = (exponent + 127).to(tl.uint8)
        groups: tl.constexpr = Q_FEATURES // 32
        if WRITE_SCALE_ROWS:
            tl.store(ROWS + row * groups + group, byte, group < groups)
        tl.store(S + _scale_offset(row, group, groups), byte, group < groups)
    else:
        kc = tl.arange(0, 512)
        kw = tl.load(KW + kc).to(tl.float32)
        if INCOMING_PDL:
            tl.extra.cuda.gdc_wait()
        kx = tl.load(X + row * (Q_FEATURES + KV_FEATURES) + Q_FEATURES + kc).to(
            tl.float32
        )
        inv_rms = tl.rsqrt(tl.sum(kx * kx, 0) / KV_FEATURES + EPSILON)
        if KV_ROPE_DIM > 0 and not QUANTIZE_SWA_KV:
            NOPE_DIM: tl.constexpr = KV_FEATURES - KV_ROPE_DIM
            HALF_ROPE: tl.constexpr = KV_ROPE_DIM // 2
            tl.store(
                KV + row * KV_FEATURES + kc,
                (kx * inv_rms * kw).to(KV.dtype.element_ty),
                kc < NOPE_DIM,
            )
            pair = tl.arange(0, HALF_ROPE)
            xa = tl.load(
                X + row * (Q_FEATURES + KV_FEATURES) + Q_FEATURES + NOPE_DIM + 2 * pair
            ).to(tl.float32)
            xb = tl.load(
                X
                + row * (Q_FEATURES + KV_FEATURES)
                + Q_FEATURES
                + NOPE_DIM
                + 2 * pair
                + 1
            ).to(tl.float32)
            wa = tl.load(KW + NOPE_DIM + 2 * pair).to(tl.float32)
            wb = tl.load(KW + NOPE_DIM + 2 * pair + 1).to(tl.float32)
            a = (xa * inv_rms * wa).to(KV.dtype.element_ty).to(tl.float32)
            b = (xb * inv_rms * wb).to(KV.dtype.element_ty).to(tl.float32)
            cos = tl.load(COS + row * COS_STRIDE + pair).to(tl.float32)
            sin = tl.load(SIN + row * SIN_STRIDE + pair).to(tl.float32)
            tl.store(
                KV + row * KV_FEATURES + NOPE_DIM + 2 * pair,
                (a * cos - b * sin).to(KV.dtype.element_ty),
            )
            tl.store(
                KV + row * KV_FEATURES + NOPE_DIM + 2 * pair + 1,
                (a * sin + b * cos).to(KV.dtype.element_ty),
            )
        elif KV_ROPE_DIM > 0:
            # Wave 30.9 PF30.9-3E: fused KV RMSNorm + split-cos/sin RoPE + block-32 SWA MXFP8 quant.
            ky = (kx * inv_rms * kw).to(X.dtype.element_ty)
            ev, od = tl.split(tl.reshape(ky, (256, 2)))
            pair_idx = tl.arange(0, 256)
            NOPE_PAIRS: tl.constexpr = (KV_FEATURES - KV_ROPE_DIM) // 2
            is_rope = pair_idx >= NOPE_PAIRS
            rp = pair_idx - NOPE_PAIRS
            cos = tl.load(COS + row * COS_STRIDE + rp, mask=is_rope, other=1.0).to(
                tl.float32
            )
            sin = tl.load(SIN + row * SIN_STRIDE + rp, mask=is_rope, other=0.0).to(
                tl.float32
            )
            a = ev.to(tl.float32)
            b = od.to(tl.float32)
            out_ev = tl.where(is_rope, (a * cos - b * sin).to(X.dtype.element_ty), ev)
            out_od = tl.where(is_rope, (a * sin + b * cos).to(X.dtype.element_ty), od)
            ky_out = tl.reshape(tl.join(out_ev, out_od), (512,))
            if WRITE_KV_BF16:
                tl.store(KV + row * KV_FEATURES + kc, ky_out)
            kv_grouped = tl.reshape(ky_out.to(tl.float32), (16, 32))
            kv_amax = tl.maximum(tl.max(tl.abs(kv_grouped), 1), MIN_AMAX)
            kv_bits = (kv_amax * (1.0 / 448.0)).to(tl.uint32, bitcast=True)
            kv_exp = (
                ((kv_bits >> 23) & 255).to(tl.int32)
                - 127
                + ((kv_bits & 0x7FFFFF) != 0).to(tl.int32)
            )
            kv_exp = tl.minimum(tl.maximum(kv_exp, -127), 127)
            kv_inv_bits = tl.where(
                kv_exp == 127,
                kv_bits * 0 + 0x00400000,
                (127 - kv_exp).to(tl.uint32) << 23,
            )
            kv_inv = kv_inv_bits.to(tl.float32, bitcast=True)
            kv_q = tl.minimum(
                tl.maximum(kv_grouped * kv_inv[:, None], -448.0), 448.0
            ).to(tl.float8e4nv)
            tl.store(
                KV_SWA_OUT + row * 528 + kc,
                tl.reshape(kv_q.to(tl.uint8, bitcast=True), (512,)),
            )
            kv_g = tl.arange(0, 16)
            tl.store(KV_SWA_OUT + row * 528 + 512 + kv_g, (kv_exp + 127).to(tl.uint8))
        elif FUSE_KV_ROPE:
            ky = (kx * inv_rms * kw).to(X.dtype.element_ty)
            ev, od = tl.split(tl.reshape(ky, (256, 2)))
            pair_idx = tl.arange(0, 256)
            is_rope = pair_idx >= (KV_FEATURES - 64) // 2
            rp = pair_idx - (KV_FEATURES - 64) // 2
            if SPLIT_ANGLES:
                cos = tl.load(ANGLES + row * 64 + rp, mask=is_rope, other=1.0)
                sin = tl.load(ANGLES + row * 64 + 32 + rp, mask=is_rope, other=0.0)
            else:
                cos = tl.load(ANGLES + row * 64 + 2 * rp, mask=is_rope, other=1.0)
                sin = tl.load(ANGLES + row * 64 + 2 * rp + 1, mask=is_rope, other=0.0)
            a = ev.to(tl.float32)
            b = od.to(tl.float32)
            out_ev = tl.where(is_rope, (a * cos - b * sin).to(X.dtype.element_ty), ev)
            out_od = tl.where(is_rope, (a * sin + b * cos).to(X.dtype.element_ty), od)
            ky_out = tl.reshape(tl.join(out_ev, out_od), (512,))
            if WRITE_KV_BF16:
                tl.store(KV + row * KV_FEATURES + kc, ky_out)
            if QUANTIZE_SWA_KV:
                kv_grouped = tl.reshape(ky_out.to(tl.float32), (16, 32))
                kv_amax = tl.maximum(tl.max(tl.abs(kv_grouped), 1), MIN_AMAX)
                kv_bits = (kv_amax * (1.0 / 448.0)).to(tl.uint32, bitcast=True)
                kv_exp = (
                    ((kv_bits >> 23) & 255).to(tl.int32)
                    - 127
                    + ((kv_bits & 0x7FFFFF) != 0).to(tl.int32)
                )
                kv_exp = tl.minimum(tl.maximum(kv_exp, -127), 127)
                kv_inv_bits = tl.where(
                    kv_exp == 127,
                    kv_bits * 0 + 0x00400000,
                    (127 - kv_exp).to(tl.uint32) << 23,
                )
                kv_inv = kv_inv_bits.to(tl.float32, bitcast=True)
                kv_q = tl.minimum(
                    tl.maximum(kv_grouped * kv_inv[:, None], -448.0), 448.0
                ).to(tl.float8e4nv)
                tl.store(
                    KV_SWA_OUT + row * 528 + kc,
                    tl.reshape(kv_q.to(tl.uint8, bitcast=True), (512,)),
                )
                kv_g = tl.arange(0, 16)
                tl.store(
                    KV_SWA_OUT + row * 528 + 512 + kv_g, (kv_exp + 127).to(tl.uint8)
                )
        else:
            ky = (kx * inv_rms * kw).to(X.dtype.element_ty)
            if WRITE_KV_BF16:
                tl.store(KV + row * KV_FEATURES + kc, ky)
            if QUANTIZE_SWA_KV:
                kv_grouped = tl.reshape(ky.to(tl.float32), (16, 32))
                kv_amax = tl.maximum(tl.max(tl.abs(kv_grouped), 1), MIN_AMAX)
                kv_bits = (kv_amax * (1.0 / 448.0)).to(tl.uint32, bitcast=True)
                kv_exp = (
                    ((kv_bits >> 23) & 255).to(tl.int32)
                    - 127
                    + ((kv_bits & 0x7FFFFF) != 0).to(tl.int32)
                )
                kv_exp = tl.minimum(tl.maximum(kv_exp, -127), 127)
                kv_inv_bits = tl.where(
                    kv_exp == 127,
                    kv_bits * 0 + 0x00400000,
                    (127 - kv_exp).to(tl.uint32) << 23,
                )
                kv_inv = kv_inv_bits.to(tl.float32, bitcast=True)
                kv_q = tl.minimum(
                    tl.maximum(kv_grouped * kv_inv[:, None], -448.0), 448.0
                ).to(tl.float8e4nv)
                tl.store(
                    KV_SWA_OUT + row * 528 + kc,
                    tl.reshape(kv_q.to(tl.uint8, bitcast=True), (512,)),
                )
                kv_g = tl.arange(0, 16)
                tl.store(
                    KV_SWA_OUT + row * 528 + 512 + kv_g, (kv_exp + 127).to(tl.uint8)
                )
