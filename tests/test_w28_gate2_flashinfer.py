"""Wave 28 Option B FlashInfer b12x CPU contracts & Gate 2 GPU verification suite.

Run CPU-only contract tests (safe on GPU-free / live-serving hosts):
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=. pytest -q tests/test_w28_gate2_flashinfer.py

Run full Gate 2 GPU parity + cubin stack/register + latency checks on SM120:
    PYTHONPATH=. pytest -q -s tests/test_w28_gate2_flashinfer.py
"""

from __future__ import annotations

import ast
import inspect
import os
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

_GPU_SKIP = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires CUDA GPU (Gate 2 verification)",
)


def _sm120_dev(sm_count: int = 188):
    from b12x.preparation import DeviceIdentity

    return DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 0),
        sm_count=sm_count,
        product_name="RTX PRO 6000",
    )


def _inspect_program_attrs(obj) -> dict[str, int]:
    """Return max {local_bytes, num_regs, shared_bytes} across all kernels in a compiled b12x program/plan."""
    from cuda.bindings import driver, runtime
    from b12x._lib.program_cache import CompiledCuTeProgram

    def _check(res):
        if isinstance(res, tuple):
            err = res[0]
            val = res[1] if len(res) == 2 else res[1:]
        else:
            err, val = res, None
        if int(err) != 0:
            raise RuntimeError(f"CUDA driver error {err}")
        return val

    def _collect_executables(root, seen=None):
        from collections.abc import Mapping
        from functools import partial as _partial

        if seen is None:
            seen = set()
        if root is None or id(root) in seen:
            return []
        seen.add(id(root))
        out = []
        if isinstance(root, CompiledCuTeProgram):
            out.append(root._executable)
        elif hasattr(root, "jit_module"):
            out.append(root)
        if isinstance(root, Mapping):
            for v in root.values():
                out.extend(_collect_executables(v, seen))
            return out
        if isinstance(root, (tuple, list, set, frozenset)):
            for v in root:
                out.extend(_collect_executables(v, seen))
            return out
        if isinstance(root, _partial):
            out.extend(_collect_executables(root.func, seen))
            out.extend(_collect_executables(root.args, seen))
            out.extend(_collect_executables(root.keywords, seen))
        for attr in (
            "__b12x_programs__",
            "__b12x_dependencies__",
            "_state",
            "state",
            "launchers",
            "programs",
            "fused",
            "local",
            "merge",
            "kernel",
            "_executable",
            "_prepared",
            "runtime",
            "dense_plan",
            "fn",
            "run",
        ):
            sub = getattr(root, attr, None)
            if sub is not None and id(sub) not in seen and not isinstance(
                sub, (int, float, str, bytes, bool)
            ):
                out.extend(_collect_executables(sub, seen))
        if hasattr(root, "_load") and callable(root._load):
            out.extend(_collect_executables(root._load(), seen))
        return out

    device = driver.CUdevice(_check(runtime.cudaGetDevice()))
    attrs = {
        "local_bytes": driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
        "num_regs": driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS,
        "shared_bytes": driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
    }
    stats = {"local_bytes": 0, "num_regs": 0, "shared_bytes": 0}
    for exe in _collect_executables(obj):
        module = getattr(exe, "jit_module", None)
        if module is None:
            continue
        kernels = [entry.kernel for entry in getattr(module, "cuda_modules", ())]
        for lib in getattr(module, "cuda_library", ()):
            cnt = _check(runtime.cudaLibraryGetKernelCount(lib))
            kernels.extend(_check(runtime.cudaLibraryEnumerateKernels(cnt, lib)))
        for k in kernels:
            ck = driver.CUkernel(int(k))
            for key, attr in attrs.items():
                val = int(_check(driver.cuKernelGetAttribute(attr, ck, device)))
                stats[key] = max(stats[key], val)
    return stats


def _time_cuda_us(fn, *, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / iters


# ===========================================================================
# 1. UP28-1 / UP28-2 / UP28-3 — Upstream Ports (#229, #217, #211, #137)
# ===========================================================================


def test_up28_1_varlen_pr229_register_budget_cpu() -> None:
    from b12x.attention.varlen import _tuning as vl_t

    q = vl_t.VarlenAttentionQuery(
        variant="mla",
        dtype="bfloat16",
        causal=False,
        batch_size=1,
        q_heads=32,
        kv_heads=8,
        q_head_dim=128,
        v_head_dim=128,
        query_rows=9216,
        kv_rows=9216,
        max_seqlen_q=9216,
        max_seqlen_k=9216,
        math_mode="fast",
        q_row_stride=32 * 128,
        k_row_stride=8 * 128,
        v_row_stride=8 * 128,
        block_sparse=False,
        per_segment_tiles=False,
        block_tile_m=0,
        block_tile_n=0,
    )
    cands = list(vl_t.TUNING.parameters(q, _sm120_dev()).configurations())
    assert cands
    for c in cands:
        assert c["tile_m"] * (c["tile_n"] + q.v_head_dim) <= 256 * 128, c


def test_up28_2_pr217_cooperative_reserve_sms_cpu(monkeypatch) -> None:
    from b12x._lib.utils import device as dev_u
    from b12x.moe.fused_moe import _impl as moe_impl

    dev0 = torch.device("cuda:0")
    monkeypatch.setattr(dev_u, "get_active_sm_count", lambda d, **kw: 188)
    assert dev_u.effective_cooperative_sms(dev0, reserve_sms=0) == 188
    assert dev_u.effective_cooperative_sms(dev0, reserve_sms=8) == 180
    monkeypatch.setattr(dev_u, "get_active_sm_count", lambda d, **kw: 48)
    assert dev_u.effective_cooperative_sms(dev0, reserve_sms=8) == 40
    # Ensure moe_reserve_sms=0 remains completely unaffected (0 reserved SMs).
    monkeypatch.delenv("B12X_MOE_DYNAMIC_RESERVE_SMS", raising=False)
    assert moe_impl._resolve_dynamic_reserve_sms(0) == 0
    assert (
        moe_impl._apply_dynamic_reserve_sms(
            376, num_sm=188, blocks_per_sm=2, reserve_sms=0
        )
        == 376
    )
    assert (
        moe_impl._apply_dynamic_reserve_sms(
            376, num_sm=188, blocks_per_sm=2, reserve_sms=8
        )
        == 80
    )
    monkeypatch.setattr(dev_u, "get_active_sm_count", lambda d, **kw: 188)
    assert (
        moe_impl._apply_dynamic_reserve_sms(
            376, num_sm=188, blocks_per_sm=2, reserve_sms=8
        )
        == 360
    )


def test_up28_3_pr211_low_sm_guard_and_pr137_fp32_weight_cpu() -> None:
    from b12x.gemm.bf16_gemv import _tuning as bf_t
    from b12x.norm.hyperconnection import _cute as hc_cute

    q = bf_t.GemvQuery(
        max_rows=12,
        in_features=5120,
        out_features=128,
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        output_dtype="bfloat16",
        bias_dtype=None,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        output_contiguous=True,
        output_aligned=True,
    )
    low_dev = _sm120_dev(sm_count=48)
    splits_low = bf_t._tc_split_k_candidates(q, low_dev)
    n_blocks = (q.out_features + 15) // 16
    assert all(n_blocks * sk <= max(96, 2 * 48) for sk in splits_low)
    dc = bf_t.TUNING.default_config(q, low_dev)
    assert dc.backend == "tc" and dc.split_k == splits_low[0]

    sig = inspect.signature(hc_cute._GroupedRmsNorm.__init__)
    assert "fp32_weight" in sig.parameters


# ===========================================================================
# 2. PF28-1 — Register-Lean 3-N-Warp TMA Fused mHC (Gram + Proj, pre & post_pre)
# ===========================================================================


def test_pf28_1_mhc_gram_proj_contract_cpu(monkeypatch) -> None:
    from b12x.norm import mhc
    from b12x.norm.mhc import (
        _kernels as mhc_k,
        _preparation as mhc_p,
        _tuning as mhc_t,
    )
    from b12x.preparation import FrozenMapping

    assert "B12X_MHC_PREFILL_FUSE_PROJ" in mhc_p._CONTROL_NAMES
    for tile_m, exp_warps, exp_max_smem in ((32, 7, 24576), (64, 13, 32768)):
        k = mhc_k.MHCPostPrePrefillGramProjKernel(
            hidden_size=5120,
            tile_m=tile_m,
            lagged_mix=True,
            fuse_norm=True,
            pre_only=False,
        )
        assert k.num_n_warps == 3
        assert k.num_warps == exp_warps
        assert k.num_threads == exp_warps * 32
        assert k.smem_bytes_for_tile_m(tile_m) <= exp_max_smem

    k_pre = mhc_k.MHCPostPrePrefillGramProjKernel(
        hidden_size=5120, tile_m=32, lagged_mix=True, fuse_norm=True, pre_only=True
    )
    assert k_pre.pre_only is True

    # AST hygiene: zero make_rmem_tensor (0 B local stack) and streaming .cs stores
    src = inspect.getsource(mhc_k.MHCPostPrePrefillGramProjKernel)
    assert "make_rmem_tensor" not in src
    assert "_tf32_residual_bits" in src
    assert "st_global_cs" in src or "st.global.cs" in src

    dev = _sm120_dev()
    for op in ("pre", "post_pre"):
        base_q = mhc_t.MhcQuery(
            dtype="bfloat16",
            max_tokens=3072,
            hidden_size=5120,
            split_k=80,
            operation=op,
            has_norm_weight=True,
            norm_weight_dtype="bfloat16",
            has_fn_bf16=False,
            collapse_weighted=False,
            lagged_mix=True,
            expanded_residual=True,
            bf16x2_eligible=True,
            output_mode="provided",
            rms_eps=1e-6,
            hc_eps=1e-6,
            sinkhorn_iters=20,
            norm_eps=1e-6,
            block_k=64,
            block_h=64,
            smem_limit=101376,
            controls=FrozenMapping(),
            codegen=FrozenMapping(),
        )
        # Default / unset ("auto"): tf32_tma default, tf32_gram_proj raced (tile_m=32, 64)
        dc = mhc_t.TUNING.default_config(base_q, dev)
        assert dc.backend == "tf32_tma"
        cands = list(mhc_t.TUNING.parameters(base_q, dev).configurations())
        gp_cands = [c for c in cands if c["backend"] == "tf32_gram_proj"]
        assert sorted({c["gram_proj_tile_m"] for c in gp_cands}) == [32, 64]

        # B12X_MHC_PREFILL_FUSE_PROJ=0: excludes tf32_gram_proj
        q_off = replace(
            base_q, controls=FrozenMapping({"B12X_MHC_PREFILL_FUSE_PROJ": "0"})
        )
        cands_off = list(mhc_t.TUNING.parameters(q_off, dev).configurations())
        assert not any(c["backend"] == "tf32_gram_proj" for c in cands_off)

        # B12X_MHC_PREFILL_FUSE_PROJ=1: selects tf32_gram_proj as default
        q_on = replace(
            base_q, controls=FrozenMapping({"B12X_MHC_PREFILL_FUSE_PROJ": "1"})
        )
        dc_on = mhc_t.TUNING.default_config(q_on, dev)
        assert dc_on.backend == "tf32_gram_proj"
        assert dc_on.projection_num_n_warps == 3

        # Verify plan_mhc captures B12X_MHC_PREFILL_FUSE_PROJ from os.environ
        caps_cpu = mhc.Caps(
            device=torch.device("cpu"),
            max_tokens=3072,
            hidden_size=5120,
            dtype=torch.bfloat16,
        )
        inv = {
            "operation": op,
            "has_norm_weight": True,
            "lagged_mix": True,
            "expanded_residual": True,
            "output_mode": "functional",
            "rms_eps": 1e-6,
            "hc_eps": 1e-6,
            "sinkhorn_iters": 20,
            "norm_eps": 1e-6,
        }
        monkeypatch.setenv("B12X_MHC_PREFILL_FUSE_PROJ", "0")
        p_off = mhc.plan(caps_cpu, invocation=inv)
        assert p_off.query.controls.get("B12X_MHC_PREFILL_FUSE_PROJ") == "0"
        monkeypatch.setenv("B12X_MHC_PREFILL_FUSE_PROJ", "1")
        p_on = mhc.plan(caps_cpu, invocation=inv)
        assert p_on.query.controls.get("B12X_MHC_PREFILL_FUSE_PROJ") == "1"


@_GPU_SKIP
def test_pf28_1_mhc_gram_proj_gpu() -> None:
    from b12x.norm import mhc
    from b12x.norm.mhc import _tuning as mhc_t
    from b12x.preparation import PreparationSession, PreparedCall

    device = torch.device("cuda:0")
    tokens, hidden = 3072, 5120
    torch.manual_seed(42)
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * 0.1
    residual = torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=device) * 0.1
    fn = torch.randn(24, 4 * hidden, dtype=torch.float32, device=device) * 0.02
    norm_w = torch.randn(hidden, dtype=torch.bfloat16, device=device) * 0.5 + 1.0
    prev_post = torch.rand(tokens, 4, dtype=torch.float32, device=device)
    prev_comb = torch.rand(tokens, 16, dtype=torch.float32, device=device)
    pre_mix = torch.rand(tokens, 4, dtype=torch.float32, device=device)
    hc_scale = torch.ones(24, dtype=torch.float32, device=device) * 0.05
    hc_base = torch.zeros(24, dtype=torch.float32, device=device)
    caps = mhc.Caps(
        device=device,
        max_tokens=tokens,
        hidden_size=hidden,
        dtype=torch.bfloat16,
    )

    for op in ("post_pre", "pre"):
        inv = {
            "operation": op,
            "has_norm_weight": True,
            "norm_weight_dtype": "bfloat16",
            "lagged_mix": True,
            "expanded_residual": (op == "pre"),
            "output_mode": "functional",
            "rms_eps": 1e-6,
            "hc_eps": 1e-6,
            "sinkhorn_iters": 20,
            "norm_eps": 1e-6,
        }
        base_plan = mhc.plan(caps, invocation=inv)
        gp_plans = {
            tm: mhc.plan(caps, invocation=inv, override=mhc_t._gram_proj_config(tm))
            for tm in (32, 64)
        }
        all_plans = [("tf32_tma", base_plan)] + [
            (f"gp_{tm}", p) for tm, p in gp_plans.items()
        ]
        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as session:
            session.prepare(
                tuple(
                    p.request(name=f"{op}_{name}", prepare_call=lambda s: PreparedCall(run=lambda: None))
                    for name, p in all_plans
                )
            )

            def _run(plan_obj):
                pre_out = torch.empty(tokens, 4, dtype=torch.float32, device=device)
                if op == "post_pre":
                    res = mhc.run_post_pre(
                        x,
                        residual,
                        prev_post,
                        prev_comb,
                        fn,
                        hc_scale,
                        hc_base,
                        rms_eps=1e-6,
                        hc_eps=1e-6,
                        sinkhorn_iters=20,
                        plan=plan_obj,
                        pre_mix=pre_mix,
                        pre_out=pre_out,
                        norm_weight=norm_w,
                        norm_eps=1e-6,
                    )
                    return (*res, pre_out)
                res = mhc.run_pre(
                    residual,
                    fn,
                    hc_scale,
                    hc_base,
                    rms_eps=1e-6,
                    hc_eps=1e-6,
                    sinkhorn_iters=20,
                    plan=plan_obj,
                    pre_mix=pre_mix,
                    pre_out=pre_out,
                    norm_weight=norm_w,
                    norm_eps=1e-6,
                )
                return (*res, pre_out)

            ref_outs = _run(base_plan)
            us_ref = _time_cuda_us(lambda: _run(base_plan))
            for tm, gp_plan in gp_plans.items():
                attrs = _inspect_program_attrs(gp_plan)
                gp_outs = _run(gp_plan)
                torch.cuda.synchronize()
                us_gp = _time_cuda_us(lambda: _run(gp_plan))
                print(
                    f"[PF28-1 op={op} tile_m={tm}] attrs={attrs} ref={us_ref:.1f}us gp={us_gp:.1f}us"
                )
                assert attrs["local_bytes"] <= 32, f"STACK > 32 B: {attrs}"
                for got, want in zip(gp_outs, ref_outs, strict=True):
                    tol = 1e-2 if got.dtype == torch.bfloat16 else 1e-3
                    assert torch.allclose(got.float(), want.float(), atol=tol, rtol=tol)


# ===========================================================================
# 3. PF28-3 — Native CuTe 4-Block _EngramMix (engram_mix_blocks4)
# ===========================================================================


def test_pf28_3_engram_mix_blocks4_contract_cpu() -> None:
    from b12x.norm import hyperconnection as hc
    from b12x.norm.hyperconnection import _cute as hc_cute, reference as hc_ref

    assert hc.supports_engram_mix_blocks4() is True
    assert hasattr(hc, "engram_mix_blocks4")
    assert hasattr(hc, "run_engram_mix_blocks4")
    assert hasattr(torch.ops.b12x, "hyperconnection_engram_mix_blocks4")

    # Reference oracle parity: 4 separate blocks of width (5*H)//4 vs state [T, 4*H]
    torch.manual_seed(7)
    T, H = 16, 256
    block_w = (5 * H) // 4
    state = torch.randn(T, 4 * H, dtype=torch.bfloat16)
    b0, b1, b2, b3 = [torch.randn(T, block_w, dtype=torch.bfloat16) for _ in range(4)]
    w = torch.randn(4 * H, dtype=torch.float32)
    mask = torch.tensor([1, 0] * (T // 2), dtype=torch.bool)
    ref_b4 = hc_ref.engram_mix_blocks4(
        state, b0, b1, b2, b3, w, eps=1e-6, token_mask=mask
    )
    assert ref_b4.shape == state.shape and ref_b4.dtype == state.dtype
    # Masked-out rows remain equal to input state (unmodified)
    assert torch.equal(ref_b4[~mask], state[~mask])
    assert not torch.equal(ref_b4[mask], state[mask])

    plan_cpu = hc.plan(
        hc.Caps(device=torch.device("cpu"), max_tokens=3072, hidden_size=5120),
        invocation={"operation": "engram_mix_blocks4", "eps": 1e-6, "token_mask": True},
    )
    assert plan_cpu.query.operation == "engram_mix_blocks4"
    assert plan_cpu.query.token_mask is True

    src = inspect.getsource(hc_cute._EngramMixBlocks4)
    assert "ld_global_v4_u32" in src
    assert "st_global_v4_u32" in src


@_GPU_SKIP
def test_pf28_3_engram_mix_blocks4_gpu() -> None:
    from b12x.norm import hyperconnection as hc
    from b12x.norm.hyperconnection import reference as hc_ref
    from b12x.preparation import PreparationSession, PreparedCall

    device = torch.device("cuda:0")
    T, H = 3072, 5120
    block_w = (5 * H) // 4  # 6400
    torch.manual_seed(123)
    state = torch.randn(T, 4 * H, dtype=torch.bfloat16, device=device) * 0.25
    b0, b1, b2, b3 = [
        torch.randn(T, block_w, dtype=torch.bfloat16, device=device) * 0.25
        for _ in range(4)
    ]
    w = torch.randn(4 * H, dtype=torch.float32, device=device) * 0.5 + 1.0
    mask = (torch.arange(T, device=device) % 3) != 0

    plan_mask = hc.plan(
        hc.Caps(device=device, max_tokens=T, hidden_size=H),
        invocation={"operation": "engram_mix_blocks4", "eps": 1e-6, "token_mask": True},
    )
    out_b4 = torch.empty_like(state)
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (plan_mask.request(name="pf28_3_b4", prepare_call=lambda s: PreparedCall(run=lambda: None)),)
        )
        attrs = _inspect_program_attrs(plan_mask)
        print(f"[PF28-3 engram_mix_blocks4 T={T} H={H}] attrs={attrs}")
        assert attrs["local_bytes"] == 0, f"expected 0 B stack, got {attrs}"
        hc.engram_mix_blocks4(
            state, b0, b1, b2, b3, w, eps=1e-6, out=out_b4, token_mask=mask, plan=plan_mask
        )
        out_ref = hc_ref.engram_mix_blocks4(
            state, b0, b1, b2, b3, w, eps=1e-6, token_mask=mask
        )
        torch.cuda.synchronize()
        assert torch.allclose(out_b4.float(), out_ref.float(), atol=2e-2, rtol=1e-2)
        assert torch.equal(out_b4[~mask], state[~mask])

        us_b4 = _time_cuda_us(
            lambda: hc.engram_mix_blocks4(
                state, b0, b1, b2, b3, w, eps=1e-6, out=out_b4, token_mask=mask, plan=plan_mask
            )
        )
        print(f"[PF28-3 engram_mix_blocks4 T={T} H={H}] {us_b4:.1f} us")

    out_nomask = hc.engram_mix_blocks4(state, b0, b1, b2, b3, w, eps=1e-6)
    out_ref_nomask = hc_ref.engram_mix_blocks4(state, b0, b1, b2, b3, w, eps=1e-6)
    torch.cuda.synchronize()
    assert torch.allclose(
        out_nomask.float(), out_ref_nomask.float(), atol=2e-2, rtol=1e-2
    )


# ===========================================================================
# 4. PF28-4 — Two-Segment dma_copy AllGather in pcie_dma.py
# ===========================================================================


def test_pf28_4_segmented_dma_copy_contract_cpu() -> None:
    from b12x.comm import pcie as pcie_pkg
    from b12x.comm.pcie import pcie_dma

    assert pcie_dma.supports_segmented_all_gather() is True
    assert pcie_pkg.supports_segmented_all_gather() is True
    assert pcie_dma.PCIeDmaAllReduce.supports_segmented_all_gather(None) is True

    # Verify _normalize_source_segments & _emit_segmented_dma_copy straddling splits
    s0 = torch.arange(0, 64, dtype=torch.uint8)
    s1 = torch.arange(100, 148, dtype=torch.uint8)
    segs = pcie_dma._normalize_source_segments(
        (s0, s1), device=s0.device, local_bytes=112, shard_bytes=128
    )
    assert segs is not None and len(segs) == 2

    dst = torch.zeros(112, dtype=torch.uint8)
    calls: list[tuple[int, int, int]] = []

    def fake_copy_fn(dst_ptr: int, src_ptr: int, nbytes: int) -> None:
        calls.append((dst_ptr, src_ptr, nbytes))
        d_off = dst_ptr - dst.data_ptr()
        for t in (s0, s1):
            base = t.data_ptr()
            if base <= src_ptr < base + t.numel():
                s_off = src_ptr - base
                dst[d_off : d_off + nbytes].copy_(t[s_off : s_off + nbytes])
                return
        raise AssertionError(f"unexpected src_ptr {src_ptr}")

    # Issue 3 chunks straddling the 64-byte boundary: [0..40), [40..80), [80..112)
    for off, nbytes in ((0, 40), (40, 40), (80, 32)):
        pcie_dma._emit_segmented_dma_copy(
            fake_copy_fn, dst.data_ptr() + off, segs, off, nbytes
        )
    assert len(calls) == 4  # chunk [40..80) splits across seg0[40..64) + seg1[0..16)
    assert torch.equal(dst, torch.cat([s0, s1]))


@_GPU_SKIP
def test_pf28_4_segmented_dma_copy_gpu() -> None:
    from b12x.comm.pcie import pcie_dma

    device = torch.device("cuda:0")
    s0 = torch.randint(0, 255, (16384,), dtype=torch.uint8, device=device)
    s1 = torch.randint(0, 255, (4096,), dtype=torch.uint8, device=device)
    total = s0.numel() + s1.numel()
    dst = torch.zeros(total, dtype=torch.uint8, device=device)
    segs = pcie_dma._normalize_source_segments(
        (s0, s1), device=device, local_bytes=total, shard_bytes=total
    )
    assert segs is not None and len(segs) == 2
    stream = torch.cuda.current_stream(device).cuda_stream
    pcie_dma._emit_segmented_dma_copy(
        lambda d, s, n: pcie_dma._kernels().dma_copy(d, s, n, stream) if hasattr(pcie_dma, "_kernels") else torch.cuda.cudart().cudaMemcpyAsync(d, s, n, 3, stream),
        dst.data_ptr(),
        segs,
        0,
        total,
    )
    torch.cuda.synchronize()
    assert torch.equal(dst, torch.cat([s0, s1]))


# ===========================================================================
# 5. PF28-7 — DenseGemm Short-K o768 (reg=157 -> 130) & W4A8 Micro-Arch Polish
# ===========================================================================


def test_pf28_7_dense_gemm_o768_and_w4a8_group_n_cpu(monkeypatch) -> None:
    import cutlass
    from b12x._lib.dense_gemm import config as dg_cfg
    from b12x.gemm import _tuning as gemm_t
    from b12x.moe._shared.kernels import w4a8_phase1, w4a8_phase2
    from b12x.moe._shared.kernels.dynamic.kernel import MoEDynamicKernelBackend

    monkeypatch.delenv("B12X_DENSE_GEMM_BK64_MIN_K", raising=False)
    assert dg_cfg._dense_gemm_bk64_min_k() == 768
    pol = dg_cfg._dense_gemm_policy_for(
        m=3072,
        n=5120,
        k=768,
        l=1,
        ab_dtype=cutlass.Float8E4M3FN,
        c_dtype=cutlass.BFloat16,
        mma_tiler_mn=(128, 128),
        cluster_shape_mn=(1, 1),
        tile_k=64,
        sm_count=188,
        generalize_mxfp8_split_k=True,
        expected_m=3072,
    )
    assert pol.large_m_unroll is True

    monkeypatch.setenv("B12X_DENSE_GEMM_BK64_MIN_K", "1280")
    pol_old = dg_cfg._dense_gemm_policy_for(
        m=3072,
        n=5120,
        k=768,
        l=1,
        ab_dtype=cutlass.Float8E4M3FN,
        c_dtype=cutlass.BFloat16,
        mma_tiler_mn=(128, 128),
        cluster_shape_mn=(1, 1),
        tile_k=64,
        sm_count=188,
        generalize_mxfp8_split_k=True,
        expected_m=3072,
    )
    assert pol_old.large_m_unroll is False
    monkeypatch.delenv("B12X_DENSE_GEMM_BK64_MIN_K", raising=False)

    q_dg = gemm_t.DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.blockscaled.mm",
        weight_storage="packed",
        output_dtype="bfloat16",
        batch=1,
        max_rows=3072,
        in_features=768,
        out_features=5120,
        expected_m=3072,
    )
    bk64_cands = [
        c
        for c in gemm_t.TUNING.parameters(q_dg, _sm120_dev()).configurations()
        if c["tile_m"] == 128
        and c["tile_n"] == 128
        and c["tile_k"] == 64
        and not c["swap_ab"]
    ]
    assert bk64_cands and all(c["large_m_unroll"] is True for c in bk64_cands)

    for gn in (4, 6, 12):
        assert w4a8_phase1.W4A8MaterializedPhase1Kernel(p1_group_n=gn).p1_group_n == gn
    for gn in (4, 8, 10, 20, 40):
        assert w4a8_phase2.W4A8MaterializedPhase2Kernel(p2_group_n=gn).p2_group_n == gn
    dyn = MoEDynamicKernelBackend(
        sf_vec_size=32,
        mma_tiler_mn=(128, 128),
        quant_recipe="w4a8_mx",
        w4a8_repacked=True,
        materialize_intermediate=True,
        share_input_across_experts=True,
        prequantized_input=True,
        w4a8_p1_group_n=12,
        w4a8_p2_group_n=20,
        num_topk=8,
    )
    assert dyn.materialized_phase1_kernel.p1_group_n == 12
    assert dyn.materialized_phase2_kernel.p2_group_n == 20


@_GPU_SKIP
def test_pf28_7_dense_gemm_o768_reg_gpu() -> None:
    from b12x.gemm import _tuning as gemm_t
    from b12x.gemm.blockscaled import api as bs_api
    from b12x.preparation import FrozenMapping, PreparationSession, PreparedCall

    device = torch.device("cuda:0")
    M, N, K = 3072, 5120, 768
    torch.manual_seed(0)
    x = torch.randn(M, K, dtype=torch.bfloat16, device=device) * 0.2
    w_vals = (torch.randn(N, K, device=device) * 2).to(torch.float8_e4m3fn)
    w_exp = torch.randint(120, 133, (N, K // 32), device=device, dtype=torch.uint8)
    w_packed = bs_api.pack_weight(w_vals, w_exp)
    q = bs_api.query_from_call(x, w_packed, activation_mode="quantized", expected_m=M)
    dense_cfg = gemm_t.DenseGemmConfig(
        backend="cutedsl",
        tile_m=128,
        tile_n=128,
        tile_k=64,
        load_path="tma",
        swap_ab=False,
        split_k_slices=1,
        large_m_unroll=True,
        target_occupancy=None,
    )
    plan_u = bs_api.plan(
        q,
        override=bs_api.BlockscaledConfig(
            mode="quantized",
            dense_config=FrozenMapping(gemm_t.TUNING.encode_config(dense_cfg)),
        ),
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (plan_u.request(name="pf28_7_o768", prepare_call=lambda s: PreparedCall(run=lambda: None)),)
        )
        attrs = _inspect_program_attrs(plan_u)
        print(f"[PF28-7 DenseGemm o768 M={M} N={N} K={K}] attrs={attrs}")
        assert attrs["local_bytes"] <= 32
        assert attrs["num_regs"] <= 144, f"expected reg~130 (<=144), got {attrs}"
        y = bs_api.mm(x, w_packed, plan=plan_u)
        torch.cuda.synchronize()
        assert y.shape == (M, N) and torch.isfinite(y).all()


# ===========================================================================
# 6. PF28-8 — Long-Context MultiQueryFusedMXFP4 q_tile=12..14 & Specialization
# ===========================================================================


def test_pf28_8_multiquery_mxfp4_wide_prefill_and_spec_cpu(monkeypatch) -> None:
    from b12x.attention.dsa_indexer import (
        _mxfp4_preparation as mq_p,
        _mxfp4_tuning as mq_t,
        _tuning as dsa_t,
        mxfp4,
    )
    from b12x.preparation import FrozenMapping

    monkeypatch.delenv("B12X_DSA_INDEXER_RACE_WIDE_QTILE", raising=False)
    monkeypatch.delenv("B12X_DSA_INDEXER_MQ_SPECIALIZE", raising=False)
    monkeypatch.delenv("B12X_DSA_INDEXER_MQ_HOIST_QS", raising=False)

    dev = _sm120_dev()
    q_dsa = dsa_t.DsaIndexerQuery(
        source_layout="paged",
        mode="prefill",
        dtype="bfloat16",
        kv_dtype="uint8",
        num_q_heads=32,
        num_idx_heads=32,
        max_q_rows=3072,
        max_k_rows=131072,
        top_k=512,
        page_size=64,
        score_mode="relu",
        shared_page_table=True,
        max_page_table_width=2048,
        route="auto",
        output_physical_slots=False,
        supertile_k=512,
        prefill_block_k=512,
        reserve_paged_logits=False,
        paged_logits_k_rows=0,
        cache_format="mxfp4",
        operands=FrozenMapping(
            {
                "q_mxfp4": FrozenMapping({"shape": (3072, 32, 64), "alignment": 16}),
                "q_scales": FrozenMapping({"shape": (3072, 32, 4), "alignment": 16}),
                "index_k_cache": FrozenMapping(
                    {"shape": (2048, 4352), "strides": (4352, 1), "alignment": 256}
                ),
                "page_table": FrozenMapping(
                    {"shape": (1, 2048), "strides": (2048, 1), "alignment": 16}
                ),
                "output_indices": FrozenMapping({"shape": (3072, 512), "alignment": 16}),
                "output_scores": FrozenMapping({"shape": (3072, 512), "alignment": 16}),
            }
        ),
    )
    cands = list(dsa_t.TUNING.parameters(q_dsa, dev).configurations())
    assert sorted({c["mxfp4"]["mxfp4_mq_q_tile"] for c in cands}) == [0, 12, 13, 14]
    assert mq_p._query_shared_page_table_compile_eligible(q_dsa) is True
    assert mq_p._query_pool_vec_aligned(q_dsa) is True
    assert mxfp4.dsa_mq_specialize_enabled() is True
    assert mxfp4.dsa_mq_hoist_qs_enabled() is True

    for qt in (12, 13, 14):
        obj = mxfp4.MultiQueryFusedMXFP4(
            32,
            64,
            ctas=2,
            q_tile=qt,
            specialize_shared_page_table=True,
            specialize_pool_vec_aligned=True,
            hoist_qs_scales=True,
        )
        assert obj.threads == 512
        assert obj.specialize_shared_page_table is True
        assert obj.specialize_pool_vec_aligned is True
        assert obj.hoist_qs_scales is True


@_GPU_SKIP
def test_pf28_8_multiquery_mxfp4_q12_q14_spec_gpu() -> None:
    from b12x.attention.dsa_indexer import (
        _tuning as dsa_t,
        api as dsa_api,
    )
    from b12x.preparation import PreparationSession, PreparedCall

    device = torch.device("cuda:0")
    rows, heads, page_size, width = 3072, 32, 64, 32768
    num_pages = width // page_size
    torch.manual_seed(9)
    q_bf16 = torch.randn(rows, heads, 128, dtype=torch.bfloat16, device=device)
    k_bf16 = torch.randn(width, 128, dtype=torch.bfloat16, device=device)
    q_weights = torch.rand(rows, heads, dtype=torch.bfloat16, device=device)
    q_mxfp4 = torch.empty(rows, heads, 64, dtype=torch.uint8, device=device)
    q_scales = torch.empty(rows, heads, 4, dtype=torch.uint8, device=device)
    k_cache = torch.empty(num_pages, page_size * 68, dtype=torch.uint8, device=device)
    slots = torch.arange(width, dtype=torch.int64, device=device)
    page_table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
    cache_lengths = torch.full((rows,), width, dtype=torch.int32, device=device)
    active_width = torch.tensor([width], dtype=torch.int32, device=device)

    caps = dsa_api.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=num_pages,
        topk=512,
        mode="prefill",
        page_size=page_size,
        cache_format="mxfp4",
    )
    out_ref = torch.empty(rows, 512, dtype=torch.int32, device=device)
    inv = dsa_api.invocation_from_tensors(
        caps,
        q_mxfp4=q_mxfp4,
        q_scales=q_scales,
        query_weights=q_weights,
        index_k_cache=k_cache,
        page_table=page_table,
        cache_lengths=cache_lengths,
        active_width=active_width,
        output_indices=out_ref,
    )
    plan_ref = dsa_api.plan(caps, invocation=inv)
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (plan_ref.request(name="pf28_8_ref", prepare_call=lambda s: PreparedCall(run=lambda: None)),)
        )
        dsa_api.quantize_q_mxfp4(plan_ref, q_bf16, q_mxfp4=q_mxfp4, q_scales=q_scales)
        dsa_api.quantize_write_index_k_mxfp4(
            plan_ref, k_bf16, index_k_cache=k_cache, slot_mapping=slots
        )
        scratch_ref = torch.empty(
            dsa_api.scratch_specs(plan_ref, device=device)[0].shape,
            dtype=torch.uint8,
            device=device,
        )
        bind_ref = dsa_api.bind(
            plan_ref,
            scratch=scratch_ref,
            q_mxfp4=q_mxfp4,
            q_scales=q_scales,
            query_weights=q_weights,
            index_k_cache=k_cache,
            page_table=page_table,
            cache_lengths=cache_lengths,
            active_width=active_width,
            output_indices=out_ref,
        )
        dsa_api.run(bind_ref)
        torch.cuda.synchronize()

        base_cfg = plan_ref.selection.config
        for qt in (12, 13, 14):
            cfg_qt = replace(
                base_cfg, mxfp4=replace(base_cfg.mxfp4, mxfp4_mq_q_tile=qt)
            )
            plan_qt = dsa_api.plan(caps, invocation=inv, override=cfg_qt)
            session.prepare(
                (plan_qt.request(name=f"pf28_8_q{qt}", prepare_call=lambda s: PreparedCall(run=lambda: None)),)
            )
            attrs = _inspect_program_attrs(plan_qt)
            print(f"[PF28-8 MultiQueryFusedMXFP4 q_tile={qt}] attrs={attrs}")
            assert attrs["local_bytes"] <= 24, f"STACK > 24 B: {attrs}"
            out_qt = torch.empty_like(out_ref)
            scratch_qt = torch.empty(
                dsa_api.scratch_specs(plan_qt, device=device)[0].shape,
                dtype=torch.uint8,
                device=device,
            )
            bind_qt = dsa_api.bind(
                plan_qt,
                scratch=scratch_qt,
                q_mxfp4=q_mxfp4,
                q_scales=q_scales,
                query_weights=q_weights,
                index_k_cache=k_cache,
                page_table=page_table,
                cache_lengths=cache_lengths,
                active_width=active_width,
                output_indices=out_qt,
            )
            dsa_api.run(bind_qt)
            torch.cuda.synchronize()
            assert torch.equal(out_qt.sort(dim=-1).values, out_ref.sort(dim=-1).values)


# ===========================================================================
# 7. DN28-1 — Draft LM Head A16 Fix (M_dft=48..80, N>=32768)
# ===========================================================================


def test_dn28_1_draft_lm_head_a16_tile64_fallback_cpu() -> None:
    from b12x.gemm.blockscaled import _nvfp4_tc_gemv, _tuning as bs_t

    assert _nvfp4_tc_gemv.NVFP4_TC_GEMV_MAX_ROWS >= 80
    dev = _sm120_dev()
    for m in (48, 60, 64, 80):
        q = bs_t.BlockscaledQuery(
            recipe="nvfp4",
            activation_mode="a16",
            output_mode="provided",
            workspace_form="provided",
            global_scale_kind="reciprocal",
            activation_scale_available=False,
            num_tokens=m,
            in_features=5120,
            padded_in_features=5120,
            out_features=43136,
            source_contiguous=True,
            source_aligned=True,
        )
        a16_def = bs_t._a16_default_config(q, dev)
        assert a16_def.tile_m == 64 and a16_def.tile_n == 128, (m, a16_def)
        tc_def = bs_t.TUNING.default_config(q, dev)
        assert tc_def.a16_backend == "tc_gemv" and tc_def.tile_n == 64, (m, tc_def)
        cands = list(bs_t.TUNING.parameters(q, dev).configurations())
        assert any(
            c["a16_backend"] == "tc_gemv" and c["tile_n"] == 64 for c in cands
        )
        assert any(
            c["a16_backend"] == "auto" and c["tile_m"] == 64 and c["tile_n"] == 128
            for c in cands
        )


@_GPU_SKIP
def test_dn28_1_draft_lm_head_a16_m60_m80_gpu() -> None:
    from b12x._lib.intrinsics.reference import swizzle_block_scale
    from b12x.gemm.blockscaled import api as bs_api
    from b12x.preparation import PreparationSession, PreparedCall

    device = torch.device("cuda:0")
    N, K = 43136, 5120
    torch.manual_seed(11)
    codes = torch.randint(0, 16, (N, K), dtype=torch.uint8, device=device)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    scales = (torch.rand(N, K // 16, device=device) * 2 + 0.0625).to(torch.float8_e4m3fn)
    storage = swizzle_block_scale(scales)
    gscale = torch.tensor([0.125], dtype=torch.float32, device=device)
    w_nvfp4 = bs_api.pack_weight(packed, storage, recipe="nvfp4", global_scale=gscale)

    for m in (60, 80):
        x = torch.randn(m, K, dtype=torch.bfloat16, device=device) * 0.2
        q = bs_api.query_from_call(x, w_nvfp4, activation_mode="a16", expected_m=m)
        plan_tc = bs_api.plan(q)  # default: NVFP4MultiRowTCGemvKernel
        plan_t64 = bs_api.plan(
            q,
            override=bs_api.BlockscaledConfig(
                mode="a16",
                tile_m=64,
                tile_n=128,
                tile_k=64,
                split_k=1,
                a16_backend="auto",
            ),
        )
        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as session:
            session.prepare(
                (
                    plan_tc.request(name=f"dn28_1_tc_{m}", prepare_call=lambda s: PreparedCall(run=lambda: None)),
                    plan_t64.request(name=f"dn28_1_t64_{m}", prepare_call=lambda s: PreparedCall(run=lambda: None)),
                )
            )
            y_tc = bs_api.mm(x, w_nvfp4, plan=plan_tc)
            y_t64 = bs_api.mm(x, w_nvfp4, plan=plan_t64)
            torch.cuda.synchronize()
            assert torch.allclose(y_tc.float(), y_t64.float(), atol=5e-2, rtol=2e-2)
            us_tc = _time_cuda_us(lambda: bs_api.mm(x, w_nvfp4, plan=plan_tc))
            us_t64 = _time_cuda_us(lambda: bs_api.mm(x, w_nvfp4, plan=plan_t64))
            print(f"[DN28-1 Draft LM A16 M={m} N={N} K={K}] tc_gemv={us_tc:.1f} us, tile64={us_t64:.1f} us")


# ===========================================================================
# 8. DN28-2 — Restore DSAFusedIndexerKernel Compact SMEM (50,176 -> 31,104 B)
# ===========================================================================


def test_dn28_2_dsa_fused_indexer_compact_smem_cpu(monkeypatch) -> None:
    from b12x.attention.dsa_indexer import _tuning as dsa_t, fused_indexer as fi

    monkeypatch.delenv("B12X_DSA_FUSED_INDEXER_COMPACT_SMEM", raising=False)
    assert fi.dsa_fused_indexer_compact_smem_enabled() is True
    assert dsa_t._BACKEND == "native"

    k_v2 = fi.DSAFusedIndexerKernel(
        num_heads_static=32,
        topk=512,
        ctas_per_group=4,
        num_sms=188,
        merge_threshold=0,
        max_seq_capacity=32768,
        mxfp4=True,
        page_size=64,
        score_width=32768,
        mxfp4_threads=512,
        mxfp4_compact_shared=True,
        mxfp4_coop_residency=2,
        mxfp4_score_passes=2,
    )
    k_v1 = fi.DSAFusedIndexerKernel(
        num_heads_static=32,
        topk=512,
        ctas_per_group=4,
        num_sms=188,
        merge_threshold=0,
        max_seq_capacity=32768,
        mxfp4=True,
        page_size=64,
        score_width=32768,
        mxfp4_threads=512,
        mxfp4_compact_shared=True,
        mxfp4_coop_residency=2,
        mxfp4_score_passes=2,
        mxfp4_compact_smem_v2=False,
    )
    assert k_v1._get_shared_storage_cls().size_in_bytes() == 50176
    assert k_v2._get_shared_storage_cls().size_in_bytes() == 31104
    assert "if cutlass.const_expr(not self.mxfp4):" in inspect.getsource(
        fi.DSAFusedIndexerKernel
    )


@_GPU_SKIP
def test_dn28_2_dsa_fused_indexer_compact_smem_gpu(monkeypatch) -> None:
    from b12x.attention.dsa_indexer import (
        _mxfp4_tuning as mq_t,
        _tuning as dsa_t,
        api as dsa_api,
    )
    from b12x.preparation import PreparationSession, PreparedCall

    device = torch.device("cuda:0")
    rows, heads, page_size, width = 47, 32, 64, 32768
    num_pages = width // page_size
    torch.manual_seed(17)
    q_bf16 = torch.randn(rows, heads, 128, dtype=torch.bfloat16, device=device)
    k_bf16 = torch.randn(width, 128, dtype=torch.bfloat16, device=device)
    q_weights = torch.rand(rows, heads, dtype=torch.bfloat16, device=device)
    q_mxfp4 = torch.empty(rows, heads, 64, dtype=torch.uint8, device=device)
    q_scales = torch.empty(rows, heads, 4, dtype=torch.uint8, device=device)
    k_cache = torch.empty(num_pages, page_size * 68, dtype=torch.uint8, device=device)
    slots = torch.arange(width, dtype=torch.int64, device=device)
    page_table = (
        torch.arange(num_pages, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(rows, num_pages)
        .contiguous()
    )
    cache_lengths = torch.full((rows,), width, dtype=torch.int32, device=device)
    active_width = torch.tensor([width], dtype=torch.int32, device=device)

    caps = dsa_api.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=num_pages,
        topk=512,
        mode="decode",
        page_size=page_size,
        cache_format="mxfp4",
    )
    # VALID DsaIndexerConfig backend is "native" (dsa_t._BACKEND)!
    cfg_compact = dsa_t.DsaIndexerConfig(
        backend="native",
        fused_merge="auto",
        mxfp4=mq_t.FusedMXFP4Config(
            ctas_per_row=4,
            mxfp4_threads=512,
            mxfp4_compact_shared=True,
            mxfp4_coop_residency=2,
            mxfp4_score_passes=2,
            mxfp4_serial_state_words=8968,
            mxfp4_aligned_q=True,
        ),
    )
    out_v2 = torch.empty(rows, 512, dtype=torch.int32, device=device)
    inv = dsa_api.invocation_from_tensors(
        caps,
        q_mxfp4=q_mxfp4,
        q_scales=q_scales,
        query_weights=q_weights,
        index_k_cache=k_cache,
        page_table=page_table,
        cache_lengths=cache_lengths,
        active_width=active_width,
        output_indices=out_v2,
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        monkeypatch.setenv("B12X_DSA_FUSED_INDEXER_COMPACT_SMEM", "1")
        plan_v2 = dsa_api.plan(caps, invocation=inv, override=cfg_compact)
        session.prepare(
            (plan_v2.request(name="dn28_2_v2", prepare_call=lambda s: PreparedCall(run=lambda: None)),)
        )
        dsa_api.quantize_q_mxfp4(plan_v2, q_bf16, q_mxfp4=q_mxfp4, q_scales=q_scales)
        dsa_api.quantize_write_index_k_mxfp4(
            plan_v2, k_bf16, index_k_cache=k_cache, slot_mapping=slots
        )
        attrs_v2 = _inspect_program_attrs(plan_v2)
        print(f"[DN28-2 DSAFusedIndexerKernel compact v2 M={rows}] attrs={attrs_v2}")
        assert attrs_v2["local_bytes"] == 0, f"expected 0 B stack, got {attrs_v2}"
        assert attrs_v2["shared_bytes"] <= 32768, f"expected <=32KB SMEM, got {attrs_v2}"

        scratch_v2 = torch.empty(
            dsa_api.scratch_specs(plan_v2, device=device)[0].shape,
            dtype=torch.uint8,
            device=device,
        )
        bind_v2 = dsa_api.bind(
            plan_v2,
            scratch=scratch_v2,
            q_mxfp4=q_mxfp4,
            q_scales=q_scales,
            query_weights=q_weights,
            index_k_cache=k_cache,
            page_table=page_table,
            cache_lengths=cache_lengths,
            active_width=active_width,
            output_indices=out_v2,
        )
        dsa_api.run(bind_v2)

        monkeypatch.setenv("B12X_DSA_FUSED_INDEXER_COMPACT_SMEM", "0")
        plan_v1 = dsa_api.plan(caps, invocation=inv, override=cfg_compact)
        session.prepare(
            (plan_v1.request(name="dn28_2_v1", prepare_call=lambda s: PreparedCall(run=lambda: None)),)
        )
        out_v1 = torch.empty_like(out_v2)
        scratch_v1 = torch.empty(
            dsa_api.scratch_specs(plan_v1, device=device)[0].shape,
            dtype=torch.uint8,
            device=device,
        )
        bind_v1 = dsa_api.bind(
            plan_v1,
            scratch=scratch_v1,
            q_mxfp4=q_mxfp4,
            q_scales=q_scales,
            query_weights=q_weights,
            index_k_cache=k_cache,
            page_table=page_table,
            cache_lengths=cache_lengths,
            active_width=active_width,
            output_indices=out_v1,
        )
        dsa_api.run(bind_v1)
        torch.cuda.synchronize()
        assert torch.equal(out_v2.sort(dim=-1).values, out_v1.sort(dim=-1).values)


# ===========================================================================
# 9. DN28-3 — mHC ReadOnlyFnPartial k_steps=2 for M > 8 (320 -> 160 CTAs)
# ===========================================================================


def test_dn28_3_mhc_readonly_fn_partial_k_steps_cpu(monkeypatch) -> None:
    from b12x.norm.mhc import _split_lagged as sl

    monkeypatch.delenv("B12X_MHC_RO_K_STEPS", raising=False)
    monkeypatch.delenv("B12X_MHC_POST_YNORM_CLUSTER2_MAX_M", raising=False)
    assert sl.mhc_post_ynorm_cluster2_max_m() == 64
    assert sl.mhc_ro_k_steps(5120) == 2
    assert sl.split_lagged_partials_shape(47, 5120) == (47, 80, 32)
    p2 = sl.ReadOnlyFnPartial(5120, use_pdl=True, k_steps=2)
    assert p2.splits == 80
    # At M=47: ceil(47/32)=2 -> 2 * 80 = 160 CTAs (1 wave on 188-SM SM120)
    assert ((47 + 31) // 32) * p2.splits == 160
    ksrc = inspect.getsource(sl.ReadOnlyFnPartial.kernel)
    assert "make_rmem_tensor" not in ksrc
    assert ksrc.index("griddepcontrol_wait()") < ksrc.index("residual_out[")

    monkeypatch.setenv("B12X_MHC_RO_K_STEPS", "1")
    assert sl.mhc_ro_k_steps(5120) == 1
    assert sl.split_lagged_partials_shape(47, 5120) == (47, 160, 32)


@_GPU_SKIP
def test_dn28_3_mhc_readonly_fn_partial_k_steps_gpu() -> None:
    from b12x.norm.mhc import _split_lagged as sl

    device = torch.device("cuda:0")
    tokens, hidden = 47, 5120
    torch.manual_seed(23)
    res_out = torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=device) * 0.2
    fn = torch.randn(24, 4 * hidden, dtype=torch.float32, device=device) * 0.02
    scale = torch.ones(24, dtype=torch.float32, device=device) * 0.05
    bias = torch.zeros(24, dtype=torch.float32, device=device)

    run1 = sl.compile_readonly_fn_sinkhorn(0, hidden, 1e-6, 1e-6, 20, max_tokens=tokens, ro_k_steps=1)
    run2 = sl.compile_readonly_fn_sinkhorn(0, hidden, 1e-6, 1e-6, 20, max_tokens=tokens, ro_k_steps=2)
    attrs2 = _inspect_program_attrs(run2)
    print(f"[DN28-3 ReadOnlyFnPartial k_steps=2 M={tokens}] attrs={attrs2}")
    assert attrs2["local_bytes"] <= 24, f"STACK > 24 B: {attrs2}"

    p1 = torch.empty(sl.split_lagged_partials_shape(tokens, hidden, k_steps=1), dtype=torch.float32, device=device)
    p2 = torch.empty(sl.split_lagged_partials_shape(tokens, hidden, k_steps=2), dtype=torch.float32, device=device)
    pre1, post1, comb1 = (
        torch.empty(tokens, 4, dtype=torch.float32, device=device),
        torch.empty(tokens, 4, dtype=torch.float32, device=device),
        torch.empty(tokens, 16, dtype=torch.float32, device=device),
    )
    pre2, post2, comb2 = (
        torch.empty_like(pre1),
        torch.empty_like(post1),
        torch.empty_like(comb1),
    )
    run1(res_out, fn, scale, bias, p1, pre1, post1, comb1)
    run2(res_out, fn, scale, bias, p2, pre2, post2, comb2)
    torch.cuda.synchronize()
    assert torch.allclose(pre2, pre1, atol=1e-5, rtol=1e-5)
    assert torch.allclose(post2, post1, atol=1e-5, rtol=1e-5)
    assert torch.allclose(comb2, comb1, atol=1e-5, rtol=1e-5)
    us1 = _time_cuda_us(lambda: run1(res_out, fn, scale, bias, p1, pre1, post1, comb1))
    us2 = _time_cuda_us(lambda: run2(res_out, fn, scale, bias, p2, pre2, post2, comb2))
    print(f"[DN28-3 ReadOnlyFnPartial M={tokens}] k_steps=1: {us1:.1f} us, k_steps=2: {us2:.1f} us")


# ===========================================================================
# 10. DN28-5 — BF16 Small-N Single-Launch TC-GEMV for M=33..64
# ===========================================================================


def test_dn28_5_bf16_tc_gemv_m33_64_cpu(monkeypatch) -> None:
    from b12x.gemm.bf16_gemv import _tensor_core as bf_tc, _tuning as bf_t

    monkeypatch.delenv("B12X_BF16_TC_GEMV_MAX_ROWS", raising=False)
    assert bf_tc.TC_MAX_ROWS == 64
    assert bf_tc.bf16_tc_gemv_max_rows() == 64

    dev = _sm120_dev()
    for m in (33, 47, 64):
        for n in (64, 128):
            q = bf_t.GemvQuery(
                max_rows=m,
                in_features=5120,
                out_features=n,
                source_dtype="bfloat16",
                weight_dtype="bfloat16",
                output_dtype="bfloat16",
                bias_dtype=None,
                source_contiguous=True,
                source_aligned=True,
                weight_contiguous=True,
                weight_aligned=True,
                output_contiguous=True,
                output_aligned=True,
            )
            assert bf_t._tc_eligible(q) is True
            assert bf_t._small_n_excludes_torch(q, bf_t._weight_bytes(q)) is True
            dc = bf_t.TUNING.default_config(q, dev)
            assert dc.backend == "tc" and dc.split_k > 1
            cands = list(bf_t.TUNING.parameters(q, dev).configurations())
            assert not any(c["backend"] == "torch" for c in cands)
            k = bf_tc.TensorCoreGemvKernel(n, 5120, max_rows=m, split_k=dc.split_k)
            assert k.max_m_tiles == (m + 7) // 8


@_GPU_SKIP
def test_dn28_5_bf16_tc_gemv_m47_m64_gpu() -> None:
    from b12x.gemm.bf16_gemv import _tensor_core as bf_tc, _tuning as bf_t

    device = torch.device("cuda:0")
    K = 5120
    dev = _sm120_dev()
    torch.manual_seed(31)
    for m in (47, 64):
        for n in (64, 128):
            x = torch.randn(m, K, dtype=torch.bfloat16, device=device) * 0.2
            w = torch.randn(n, K, dtype=torch.bfloat16, device=device) * 0.2
            q = bf_t.GemvQuery(
                max_rows=m,
                in_features=K,
                out_features=n,
                source_dtype="bfloat16",
                weight_dtype="bfloat16",
                output_dtype="bfloat16",
                bias_dtype=None,
                source_contiguous=True,
                source_aligned=True,
                weight_contiguous=True,
                weight_aligned=True,
                output_contiguous=True,
                output_aligned=True,
            )
            dc = bf_t.TUNING.default_config(q, dev)
            runner = bf_tc.compile_tc_projection(0, m, dc.split_k, n, K, "bfloat16")
            attrs = _inspect_program_attrs(runner)
            print(f"[DN28-5 BF16 TC-GEMV M={m} N={n} sk={dc.split_k}] attrs={attrs}")
            assert attrs["local_bytes"] <= 16, f"STACK > 16 B: {attrs}"
            ws_bytes = bf_tc.tc_splitk_workspace_bytes(m, n, dc.split_k)
            ws = torch.empty(max(ws_bytes, 256), dtype=torch.uint8, device=device)
            out = torch.empty(m, n, dtype=torch.bfloat16, device=device)
            runner(x, w, out, scratch=ws)
            ref = torch.matmul(x.float(), w.float().t()).to(torch.bfloat16)
            torch.cuda.synchronize()
            assert torch.allclose(out.float(), ref.float(), atol=5e-2, rtol=2e-2)


# ===========================================================================
# 11. DN28-6 — Unlock C=1 128K HierPrefilter CTA Cap (64 -> 188)
# ===========================================================================


def test_dn28_6_hier_prefilter_128k_cta_uncap_cpu(monkeypatch) -> None:
    from b12x.attention.dsa_indexer import (
        _mxfp4_preparation as mq_p,
        _tuning as dsa_t,
        mxfp4,
    )
    from b12x.preparation import FrozenMapping

    monkeypatch.delenv("B12X_DSA_SMALL_GROUP_LONG_CTX_UNCAP", raising=False)
    assert mxfp4.dsa_small_group_long_ctx_uncap_enabled() is True
    # <= 32K stays capped at 64 so 32K C=1 never regresses
    assert mxfp4.compute_multiquery_eff_ctas(188, 32768, num_groups=1) == 64
    # >= 64K / 128K relaxes cap from 64 -> 188
    assert mxfp4.compute_multiquery_eff_ctas(188, 65536, num_groups=1) == 128
    assert mxfp4.compute_multiquery_eff_ctas(188, 131072, num_groups=1) == 188

    dev = _sm120_dev()
    for width, expected_ctas in ((32768, 64), (131072, 188)):
        q_h = dsa_t.DsaIndexerQuery(
            source_layout="paged",
            mode="decode",
            dtype="bfloat16",
            kv_dtype="uint8",
            num_q_heads=32,
            num_idx_heads=32,
            max_q_rows=6,
            max_k_rows=width,
            top_k=512,
            page_size=64,
            score_mode="relu",
            shared_page_table=True,
            max_page_table_width=width // 64,
            route="auto",
            output_physical_slots=False,
            supertile_k=512,
            prefill_block_k=512,
            reserve_paged_logits=False,
            paged_logits_k_rows=0,
            cache_format="mxfp4",
            candidate_topk_blocks=2048,
            operands=FrozenMapping(
                {
                    "q_mxfp4": FrozenMapping({"shape": (6, 32, 64), "alignment": 16}),
                    "q_scales": FrozenMapping({"shape": (6, 32, 4), "alignment": 16}),
                    "page_table": FrozenMapping(
                        {
                            "shape": (1, width // 64),
                            "strides": (width // 64, 1),
                            "alignment": 16,
                        }
                    ),
                    "query_start_loc": FrozenMapping({"shape": (2,), "alignment": 16}),
                }
            ),
        )
        eff_ctas, _, _, _ = mq_p._multiquery_dispatch_plan(
            q_h, SimpleNamespace(identity=dev), 6, 188, hierarchical=True
        )
        assert eff_ctas == expected_ctas

    monkeypatch.setenv("B12X_DSA_SMALL_GROUP_LONG_CTX_UNCAP", "0")
    assert mxfp4.compute_multiquery_eff_ctas(188, 131072, num_groups=1) == 64


@_GPU_SKIP
def test_dn28_6_hier_prefilter_128k_gpu(monkeypatch) -> None:
    from b12x.attention.dsa_indexer import api as dsa_api
    from b12x.preparation import PreparationSession, PreparedCall

    device = torch.device("cuda:0")
    rows, heads, page_size, width = 6, 32, 64, 131072
    num_pages = width // page_size
    torch.manual_seed(41)
    q_bf16 = torch.randn(rows, heads, 128, dtype=torch.bfloat16, device=device)
    k_bf16 = torch.randn(width, 128, dtype=torch.bfloat16, device=device)
    q_weights = torch.rand(rows, heads, dtype=torch.bfloat16, device=device)
    q_mxfp4 = torch.empty(rows, heads, 64, dtype=torch.uint8, device=device)
    q_scales = torch.empty(rows, heads, 4, dtype=torch.uint8, device=device)
    k_cache = torch.empty(num_pages, page_size * 68, dtype=torch.uint8, device=device)
    slots = torch.arange(width, dtype=torch.int64, device=device)
    page_table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
    cache_lengths = torch.full((rows,), width, dtype=torch.int32, device=device)
    active_width = torch.tensor([width], dtype=torch.int32, device=device)
    qsl = torch.tensor([0, rows], dtype=torch.int32, device=device)

    caps = dsa_api.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=num_pages,
        topk=512,
        mode="decode",
        page_size=page_size,
        cache_format="mxfp4",
        candidate_topk_blocks=2048,
    )
    out_uncap = torch.empty(rows, 512, dtype=torch.int32, device=device)
    cand_out = torch.empty(rows, 2048 * 8, dtype=torch.int32, device=device)
    cand_len = torch.empty(rows, dtype=torch.int32, device=device)
    inv = dsa_api.invocation_from_tensors(
        caps,
        q_mxfp4=q_mxfp4,
        q_scales=q_scales,
        query_weights=q_weights,
        index_k_cache=k_cache,
        page_table=page_table,
        cache_lengths=cache_lengths,
        active_width=active_width,
        output_indices=out_uncap,
        query_start_loc=qsl,
        candidate_output=cand_out,
        candidate_output_lengths=cand_len,
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        monkeypatch.setenv("B12X_DSA_SMALL_GROUP_LONG_CTX_UNCAP", "1")
        plan_u = dsa_api.plan(caps, invocation=inv)
        session.prepare(
            (plan_u.request(name="dn28_6_uncap", prepare_call=lambda s: PreparedCall(run=lambda: None)),)
        )
        dsa_api.quantize_q_mxfp4(plan_u, q_bf16, q_mxfp4=q_mxfp4, q_scales=q_scales)
        dsa_api.quantize_write_index_k_mxfp4(
            plan_u, k_bf16, index_k_cache=k_cache, slot_mapping=slots
        )
        scratch_u = torch.empty(
            dsa_api.scratch_specs(plan_u, device=device)[0].shape,
            dtype=torch.uint8,
            device=device,
        )
        bind_u = dsa_api.bind(
            plan_u,
            scratch=scratch_u,
            q_mxfp4=q_mxfp4,
            q_scales=q_scales,
            query_weights=q_weights,
            index_k_cache=k_cache,
            page_table=page_table,
            cache_lengths=cache_lengths,
            active_width=active_width,
            output_indices=out_uncap,
            query_start_loc=qsl,
            candidate_output=cand_out,
            candidate_output_lengths=cand_len,
        )
        dsa_api.run(bind_u)

        monkeypatch.setenv("B12X_DSA_SMALL_GROUP_LONG_CTX_UNCAP", "0")
        plan_c = dsa_api.plan(caps, invocation=inv)
        session.prepare(
            (plan_c.request(name="dn28_6_cap", prepare_call=lambda s: PreparedCall(run=lambda: None)),)
        )
        out_cap = torch.empty_like(out_uncap)
        cand_out_c = torch.empty_like(cand_out)
        cand_len_c = torch.empty_like(cand_len)
        scratch_c = torch.empty(
            dsa_api.scratch_specs(plan_c, device=device)[0].shape,
            dtype=torch.uint8,
            device=device,
        )
        bind_c = dsa_api.bind(
            plan_c,
            scratch=scratch_c,
            q_mxfp4=q_mxfp4,
            q_scales=q_scales,
            query_weights=q_weights,
            index_k_cache=k_cache,
            page_table=page_table,
            cache_lengths=cache_lengths,
            active_width=active_width,
            output_indices=out_cap,
            query_start_loc=qsl,
            candidate_output=cand_out_c,
            candidate_output_lengths=cand_len_c,
        )
        dsa_api.run(bind_c)
        torch.cuda.synchronize()
        assert torch.equal(out_uncap.sort(dim=-1).values, out_cap.sort(dim=-1).values)
        us_u = _time_cuda_us(lambda: dsa_api.run(bind_u))
        us_c = _time_cuda_us(lambda: dsa_api.run(bind_c))
        print(f"[DN28-6 HierPrefilter 128K C=1] cap=64: {us_c:.1f} us, uncap=188: {us_u:.1f} us")
