"""Permuted FP8 operand loads shared by attention kernels."""

import cutlass
import cutlass.cute as cute
from cutlass import Int32

from b12x._lib.intrinsics.atomics import ld_shared_u32
from b12x._lib.intrinsics.packed import byte_perm


@cute.jit
def load_b_fp8_perm(
    kv_fp8_base_addr: Int32,
    entry_base: Int32,
    dim: Int32,
    lane: Int32,
    *,
    kv_smem_stride: cutlass.Constexpr,
):
    """B-operand synthesizer with a candidate-permuted K axis.

    Use 8 LDS.32 and 6 prmt instructions per fragment. MMA
    K index ``4*tid + j`` maps to candidate ``4*j + tid`` within each 16-wide
    K block (and ``16 +`` the same for K in [16, 32)). At any one load, the
    four lanes with equal ``j`` then read four consecutive candidate rows, so
    the row-stride bank rotation places them in distinct banks; the identity
    mapping read rows 0/4/8/12 and paid a 2-way conflict on every load. The W
    (A operand) columns must be staged with the matching permutation.
    """
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    d = dim + gid
    d_base = d & ~Int32(3)
    d_sel = d & Int32(3)
    sel = ((Int32(4) + d_sel) << Int32(4)) | d_sel

    r0 = ld_shared_u32(
        kv_fp8_base_addr + (entry_base + tid) * Int32(kv_smem_stride) + d_base
    )
    r1 = ld_shared_u32(
        kv_fp8_base_addr
        + (entry_base + Int32(4) + tid) * Int32(kv_smem_stride)
        + d_base
    )
    r2 = ld_shared_u32(
        kv_fp8_base_addr
        + (entry_base + Int32(8) + tid) * Int32(kv_smem_stride)
        + d_base
    )
    r3 = ld_shared_u32(
        kv_fp8_base_addr
        + (entry_base + Int32(12) + tid) * Int32(kv_smem_stride)
        + d_base
    )
    t01 = byte_perm(r0, r1, sel)
    t23 = byte_perm(r2, r3, sel)
    b0 = byte_perm(t01, t23, Int32(0x5410))

    r0 = ld_shared_u32(
        kv_fp8_base_addr
        + (entry_base + Int32(16) + tid) * Int32(kv_smem_stride)
        + d_base
    )
    r1 = ld_shared_u32(
        kv_fp8_base_addr
        + (entry_base + Int32(20) + tid) * Int32(kv_smem_stride)
        + d_base
    )
    r2 = ld_shared_u32(
        kv_fp8_base_addr
        + (entry_base + Int32(24) + tid) * Int32(kv_smem_stride)
        + d_base
    )
    r3 = ld_shared_u32(
        kv_fp8_base_addr
        + (entry_base + Int32(28) + tid) * Int32(kv_smem_stride)
        + d_base
    )
    t01 = byte_perm(r0, r1, sel)
    t23 = byte_perm(r2, r3, sel)
    b1 = byte_perm(t01, t23, Int32(0x5410))
    return b0, b1
