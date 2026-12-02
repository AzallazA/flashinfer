"""CPU unit and contract tests for Wave 20 flashinfer/b12x optimizations.

Covers:
1. U1: flashinfer#191 W4A8 inline 1-bit CSF zero-STS staging + register-direct
   decode while preserving Wave 16.4/17 local enhancements and DS41 N256 support.
2. U5: SM120 hunks of #193 (v8.b32 TC-GEMV, wo_a_split_k=4, NVFP4 16 MiB
   evict_first), #194 defect fixes, #196 per-experts immutable weight view cache,
   and 15945f89 split-lagged mHC PDL guard.
3. V9: PreparationSession.release_example_owners / release_transient_owners.
4. V5+P6: WOProjectionArenaLayout aliasing + no-tmp/no-scale_rows + vectorized
   quantize_c sC SMEM load + SM120 dense autotuning.
5. P2: PCIeDmaAllReduce world=3 1-hop dual-peer push + fused dma_add3 and
   2-slot RS/AG-only scratch mode.
6. P5+D5: dsa_indexer MultiQueryFusedMXFP4 & MultiQueryHierarchicalMXFP4
   dynamic eff_ctas, evict-first K loads > 16384, (q_tile=11, ctas=2) at
   rows=3072/sms=188, reverse LPT dispatch, Uint16 hist/out_slots, and
   16-warp q_tile=14 variant.
"""

from __future__ import annotations

from contextlib import nullcontext
import inspect
import random
from types import SimpleNamespace

import pytest
import torch


# ---------------------------------------------------------------------------
# Deliverable 1 (U1): #191 W4A8 inline 1-bit CSF zero-STS + register-direct
# ---------------------------------------------------------------------------


def test_u1_pr191_csf_inline_zero_sts_and_local_guards_cpu():
    from b12x._lib.quant import csf_inline
    from b12x.moe._shared.kernels import (
        w4a8_compact_micro,
        w4a8_compact_projection,
        w4a8_phase1,
        w4a8_phase2,
    )
    from b12x.moe.fused_moe import _impl as moe_impl, _tuning as moe_tuning

    # Zero-STS cp.async staging + register-direct decode methods exist on
    # CsfInlineReader and accept destination in (2, 3) for DS41 TP3 N256 (n=512).
    assert csf_inline.COMPACT_1BIT_SLOT_BYTES == 256
    for method_name in (
        "stage_compact_1bit",
        "stage_compact_1bit_codes",
        "stage_compact_1bit_exceptions",
        "decode_compact_1bit_words",
        "decode_compact_1bit_pair_words",
    ):
        assert hasattr(csf_inline.CsfInlineReader, method_name), (
            f"missing CsfInlineReader.{method_name}"
        )
    csf_src = inspect.getsource(csf_inline)
    assert csf_src.count("self.plane.destination in (2, 3)") >= 6

    # Phase 1: unified 128-thread gate+up bounds prefetch, register-direct decode,
    # and preserved local features (use_pdl, p1_n128, n256_tma_b).
    p1_src = inspect.getsource(w4a8_phase1)
    assert "stage_compact_1bit" in p1_src
    assert "decode_compact_1bit_" in p1_src
    assert "use_pdl" in p1_src
    assert "p1_n128" in p1_src
    assert "n256_tma_b" in p1_src

    # Phase 2: bounds packed in unused half of SFB buffer, register-direct decode,
    # and preserved local features (use_pdl).
    p2_src = inspect.getsource(w4a8_phase2)
    assert "stage_compact_1bit" in p2_src
    assert "decode_compact_1bit_" in p2_src
    assert "use_pdl" in p2_src

    # Compact projection: zero-STS register-direct decode + PDL preserved.
    proj_src = inspect.getsource(w4a8_compact_projection)
    assert "stage_compact_1bit" in proj_src
    assert "decode_compact_1bit_" in proj_src
    assert "use_pdl" in proj_src

    # Dynamic kernel local Wave 16.4/17 enhancements preserved.
    from b12x.moe._shared.kernels.dynamic import kernel as dyn_kernel

    dyn_src = inspect.getsource(dyn_kernel)
    assert "skip_zero_scatter" in dyn_src
    assert "reserve_sms" in dyn_src

    # Compile spec and tuning contract bumps (#191 + Wave 21 P4/#197).
    import re

    assert re.search(r'"moe\.w4a8\.compact_micro[^"]*",\s*43', inspect.getsource(w4a8_compact_micro)) or "43" in inspect.getsource(w4a8_compact_micro)
    dyn_m = re.search(r'"integration\.tp_moe\.dynamic",\s*(\d+)', inspect.getsource(moe_impl))
    assert dyn_m is not None and int(dyn_m.group(1)) >= 32
    assert moe_tuning.TUNING.candidate_contract_version >= 79


# ---------------------------------------------------------------------------
# Deliverable 2 (U5): #193 SM120 + #194 defect fixes + #196 + 15945f89 guard
# ---------------------------------------------------------------------------


def test_u5_pr193_tc_gemv_v8_splitk4_and_nvfp4_16mib_cpu():
    from b12x.gemm.blockscaled import _mxfp8_tc_gemv, _nvfp4_tc_gemv, _tuning as bs_tuning
    from b12x.gemm.wo_projection import _tc_gemv as wo_tc, _tuning as wo_tuning

    # #193: 256-bit ld.global[.nc].L2::evict_first.v8.b32 paired K=128 loads
    mxfp8_src = inspect.getsource(_mxfp8_tc_gemv)
    assert "v8.b32" in mxfp8_src
    assert "L2::evict_first" in mxfp8_src
    assert '"gemm.blockscaled.mxfp8_tc_gemv", 14' in mxfp8_src
    assert '"gemm.blockscaled.mxfp8_tc_gemv_rope", 8' in mxfp8_src

    wo_tc_src = inspect.getsource(wo_tc)
    assert "_load_weight_v8_u32" in wo_tc_src
    assert '"gemm.wo_projection.grouped_woa_tc_gemv", 10' in wo_tc_src

    # #193: wo_a_split_k includes 4
    wo_tuning_src = inspect.getsource(wo_tuning)
    assert "(1, 2, 4)" in wo_tuning_src

    # #193: NVFP4 evict_first threshold >= 16 MiB (16 * 1024 * 1024 bytes)
    # n=4096, k=5120 -> 10 MiB < 16 MiB -> False
    # n=6400, k=5120 -> 15.625 MiB < 16 MiB -> False
    # n=8192, k=5120 -> 20 MiB >= 16 MiB -> True
    small = _nvfp4_tc_gemv.NVFP4MultiRowTCGemvKernel(
        n=4096, in_features=5120, padded_k=5120, max_m_tiles=1, split_k=1, warps=4, n_per_cta=64
    )
    just_under = _nvfp4_tc_gemv.NVFP4MultiRowTCGemvKernel(
        n=6400, in_features=5120, padded_k=5120, max_m_tiles=1, split_k=1, warps=4, n_per_cta=64
    )
    medium = _nvfp4_tc_gemv.NVFP4MultiRowTCGemvKernel(
        n=8192, in_features=5120, padded_k=5120, max_m_tiles=1, split_k=1, warps=4, n_per_cta=64
    )
    assert small.evict_first is False
    assert just_under.evict_first is False
    assert medium.evict_first is True
    assert '"gemm.blockscaled.nvfp4_tc_gemv", 8' in inspect.getsource(
        _nvfp4_tc_gemv._compile_nvfp4_tc_gemv_cached
    )
    assert bs_tuning.TUNING.candidate_contract_version == 68


def test_u5_pr194_defect_fixes_pr196_cache_and_15945f89_guard_cpu():
    from b12x._lib import compile_plan
    from b12x.moe.fused_moe import (
        _binding_ops as moe_binding,
        _impl as moe_impl,
        _preparation as moe_prep,
    )
    from b12x.norm.mhc import _split_lagged as split_lagged
    from b12x.preparation import _discovery

    # #194: clear_tp_moe_caches() clears _W13_NORMALIZED_STORAGES
    sentinel = (object(),)
    moe_impl._W13_NORMALIZED_STORAGES[sentinel] = "dummy"
    moe_impl.clear_tp_moe_caches()
    assert sentinel not in moe_impl._W13_NORMALIZED_STORAGES

    # #194: _discovery._compiler_context includes Triton libdevice cache key
    disc_src = inspect.getsource(_discovery._compiler_context)
    assert "libdevice" in disc_src or "_active_triton_libdevice" in disc_src

    # #194: compile_plan uses ContextVar for thread-safe JITFunction.compile
    cp_src = inspect.getsource(compile_plan)
    assert "ContextVar" in cp_src
    assert "_TRITON_HOOK" in cp_src

    # #196 (final upstream a739c4cf): per-experts immutable _weight_views_cache
    # when scale_buffers is empty, cleared in release_weight_views, and capture guard.
    assert "_weight_views_cache" in inspect.getsource(moe_binding)
    assert "release_weight_views" in inspect.getsource(moe_binding)
    assert "is_current_stream_capturing" in inspect.getsource(moe_impl)

    # 15945f89 guard: ReadOnlyFnPartialM8 & ReadOnlyFnPartial keep griddepcontrol_wait()
    # before residual_out load, spec v3 untouched.
    for cls in (split_lagged.ReadOnlyFnPartialM8, split_lagged.ReadOnlyFnPartial):
        ksrc = inspect.getsource(cls.kernel)
        assert "griddepcontrol_wait()" in ksrc
        assert ksrc.index("griddepcontrol_wait()") < ksrc.index("residual_out[")
    split_compile_src = inspect.getsource(split_lagged.compile_readonly_fn_sinkhorn)
    assert '"norm.mhc.readonly_fn_partial_m8", 3' in split_compile_src
    assert '"norm.mhc.readonly_fn_partial", 3' in split_compile_src


# ---------------------------------------------------------------------------
# Deliverable 3 (V9): PreparationSession.release_example_owners
# ---------------------------------------------------------------------------


def test_v9_release_example_owners_strips_pool_tensors_preserves_weights_cpu():
    from b12x.preparation.session import PreparationSession

    assert hasattr(PreparationSession, "release_example_owners")
    assert hasattr(PreparationSession, "release_transient_owners")

    pool_buf = torch.empty(4096, dtype=torch.uint8)
    pool_slice = pool_buf[:1024]
    persistent_weight = torch.randn(64, 64)
    persistent_meta = {"kernel": "compiled"}

    class _DummyPrepared:
        def __init__(self, owners):
            self.owners = owners
            self.closed = False
            self.variants = ()
            self.called = 0

        def __call__(self):
            self.called += 1
            return self.called

    class _DummyPlan:
        def __init__(self, owners):
            self._prepared = _DummyPrepared(owners)
            self.owners = owners

        def run(self):
            return self._prepared()

    session = PreparationSession()
    plan_a = _DummyPlan((pool_slice, persistent_weight, persistent_meta))
    plan_b = _DummyPlan([pool_buf, persistent_weight])
    session._shared["k_a"] = plan_a
    session._shared["k_b"] = plan_b

    dropped = session.release_example_owners(pool_tensors=[pool_buf])
    assert dropped >= 2

    # Pool tensors (including storage-aliased slice) dropped; persistent weight/meta retained.
    assert all(o is not pool_slice for o in plan_a._prepared.owners)
    assert all(o is not pool_buf for o in plan_b._prepared.owners)
    assert any(o is persistent_weight for o in plan_a._prepared.owners)
    assert any(o is persistent_meta for o in plan_a._prepared.owners)
    assert any(o is persistent_weight for o in plan_b._prepared.owners)

    # Compiled/functional plans remain callable after releasing example owners.
    assert plan_a.run() == 1
    assert plan_b.run() == 1


# ---------------------------------------------------------------------------
# Deliverable 4 (V5+P6): WOProjectionArenaLayout + vectorized quantize_c + tuning
# ---------------------------------------------------------------------------


def test_v5_p6_wo_projection_arena_layout_and_aliasing_cpu():
    from b12x._lib.scratch_layout import layout_wo_projection

    for tokens in (3072, 12288, 18432):
        full = layout_wo_projection(
            offset_bytes=0,
            tokens=tokens,
            groups=1,
            group_width=4096,
            rank=1024,
            hidden=5120,
            quantize_c=False,
            include_scale_rows=True,
        )
        # When quantize_c=False: tmp_q aliases over dead x_q (same offset)
        assert full.tmp_q_values_offset_bytes == full.x_q_values_offset_bytes

        fused = layout_wo_projection(
            offset_bytes=0,
            tokens=tokens,
            groups=1,
            group_width=4096,
            rank=1024,
            hidden=5120,
            quantize_c=True,
            include_scale_rows=False,
        )
        # When quantize_c=True & include_scale_rows=False:
        # - dead BF16 tmp is omitted, dead scale_rows omitted
        # - x_q and tmp_q remain strictly disjoint (both live during stage-1 fused quant)
        # - total nbytes strictly smaller than non-quantize_c layout
        assert fused.nbytes < full.nbytes
        assert fused.tmp_q_values_offset_bytes != fused.x_q_values_offset_bytes
        assert fused.tmp_q_values_offset_bytes >= fused.x_q_values_offset_bytes + tokens * 4096
        assert (full.nbytes - fused.nbytes) > 0


def test_v5_p6_dense_gemm_vectorized_sc_and_wo_autotuning_cpu(monkeypatch):
    from b12x._lib.dense_gemm import (
        compile as dg_compile,
        execution as dg_exec,
        kernel as dg_kernel,
        preparation as dg_prep,
    )
    from b12x.gemm._shared import wo_mxfp8
    from b12x.gemm.wo_projection import _tuning as wo_tuning

    # Vectorized 128-bit ld_shared_v4_u32 + bfloat2 ops + quantize_c_write_scale_rows guard
    ksrc = inspect.getsource(dg_kernel)
    assert "ld_shared_v4_u32" in ksrc
    assert "quantize_c_write_scale_rows" in ksrc
    assert "bfloat2_habs2" in ksrc
    assert "bfloat2_hmax2" in ksrc

    # Non-quantize_c compile_key stays untouched (Wave 22A spec v13), quantize_c appends quantize_c_v2
    csrc = inspect.getsource(dg_compile)
    assert "quantize_c_v2" in csrc
    assert '"gemm.dense", 13' in csrc

    # wo_mxfp8 uses no-scale_rows path when quantize_c=True
    wo_src = inspect.getsource(wo_mxfp8)
    assert "include_scale_rows" in wo_src or "inv_rope_no_scale_rows" in wo_src

    # SM120 dense autotuning search space (B12X_WO_DENSE_AUTOTUNE default=1, Wave 21 v12)
    assert wo_tuning.TUNING.candidate_contract_version == 12
    device = SimpleNamespace(compute_capability=(12, 0), sm_count=188)

    monkeypatch.delenv("B12X_WO_DENSE_AUTOTUNE", raising=False)
    q_default = wo_tuning.WoProjectionQuery(
        dtype="bfloat16",
        max_tokens=3072,
        groups=1,
        group_width=4096,
        rank=1024,
        hidden=5120,
        autotune_effort="default",
    )
    cands_default = [cfg for _, cfg in wo_tuning.TUNING.choices(q_default, device)]
    assert len(cands_default) > 1
    # Verify PDL programmatic_serialization is only paired with tile_k=128
    for c in cands_default:
        if c.programmatic_serialization:
            assert c.wo_a_tile_k in (None, 128)
            assert c.wo_b_tile_k in (None, 128)

    q_audit = wo_tuning.WoProjectionQuery(
        dtype="bfloat16",
        max_tokens=3072,
        groups=1,
        group_width=4096,
        rank=1024,
        hidden=5120,
        autotune_effort="audit",
    )
    cands_audit = [cfg for _, cfg in wo_tuning.TUNING.choices(q_audit, device)]
    assert len(cands_audit) >= len(cands_default)

    # Disabling via B12X_WO_DENSE_AUTOTUNE=0 collapses to single default config
    monkeypatch.setenv("B12X_WO_DENSE_AUTOTUNE", "0")
    cands_off = [cfg for _, cfg in wo_tuning.TUNING.choices(q_default, device)]
    assert len(cands_off) == 1

    # Ensure preparation/execution modules accept quantize_c_write_scale_rows
    assert "quantize_c_write_scale_rows" in inspect.getsource(dg_prep)
    assert "quantize_c_write_scale_rows" in inspect.getsource(dg_exec)


# ---------------------------------------------------------------------------
# Deliverable 5 (P2): World=3 1-hop dual-peer push + fused dma_add3 + 2-slot mode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_memop", [False, True])
@pytest.mark.parametrize("tokens", [192, 768, 3072])
def test_p2_pcie_dma_world3_1hop_reduce_scatter_cpu_simulation(
    monkeypatch, use_memop: bool, tokens: int
):
    from b12x.comm.pcie import pcie_dma

    assert pcie_dma.PCIE_DMA_RS_SUPPORTS_1HOP is True
    assert pcie_dma.PCIE_DMA_SUPPORTS_RS_AG_SLOTS is True
    monkeypatch.setenv("B12X_PCIE_DMA_RS_1HOP", "1")

    world = 3
    hidden = 64
    shard_rows = tokens // world
    shard_elems = shard_rows * hidden
    shard_bytes = shard_elems * 2

    torch.manual_seed(100 + tokens + int(use_memop))
    inputs = [torch.randn(tokens, hidden, dtype=torch.bfloat16) for _ in range(world)]
    outputs = [torch.empty(shard_rows, hidden, dtype=torch.bfloat16) for _ in range(world)]

    # 2-slot RS/AG-only scratch per rank (slots 0 and 1 ONLY!)
    slot_bytes = shard_bytes
    scratches = [torch.zeros(2 * slot_bytes, dtype=torch.uint8) for _ in range(world)]
    flags = [torch.zeros(pcie_dma.FLAG_SLOTS, dtype=torch.int32) for _ in range(world)]
    const_one = torch.ones(1, dtype=torch.int32)

    mem_map: dict[int, torch.Tensor] = {}

    def _register(buf: torch.Tensor) -> int:
        base = buf.data_ptr()
        mem_map[base] = buf.view(torch.uint8).reshape(-1)
        return base

    for buf in (*inputs, *outputs, *scratches, *flags, const_one):
        _register(buf)

    def _slice(ptr: int, nbytes: int) -> torch.Tensor:
        for base, arr in mem_map.items():
            if base <= ptr and ptr + nbytes <= base + arr.numel():
                off = ptr - base
                return arr[off : off + nbytes]
        raise AssertionError(f"unmapped ptr {ptr:#x} len {nbytes}")

    class _FakeEvent:
        def record(self, stream=None):
            pass

    class _FakeStream:
        def wait_event(self, ev):
            pass

        def wait_stream(self, other):
            pass

    monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: _FakeStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: nullcontext())

    rank_ops: list[list[tuple]] = [[] for _ in range(world)]

    class _FakeKernels:
        def __init__(self, r: int):
            self.r = r

        def dma_copy(self, dst, src, nbytes):
            rank_ops[self.r].append(("copy", dst, src, nbytes))

        def dma_set_flag(self, dst_flag, counter_ptr):
            rank_ops[self.r].append(("set_flag", dst_flag, counter_ptr))

        def dma_wait_flag(self, flag_ptr, counter_ptr):
            rank_ops[self.r].append(("wait_flag", flag_ptr, counter_ptr))

        def dma_memop_barrier_sys(self):
            rank_ops[self.r].append(("memop_barrier",))

        def dma_memop_wait_reset(self, ptrs):
            rank_ops[self.r].append(("memop_wait_reset", tuple(ptrs)))

        def dma_add3(self, dst, a, b, c, elems, dtype_code):
            rank_ops[self.r].append(("add3", dst, a, b, c, elems, dtype_code))

        def dma_add(self, *args, **kwargs):
            raise AssertionError("2-hop dma_add must not be called in world=3 1-hop RS!")

    class _DummyState:
        def require_runtime(self, rt):
            pass

    for r in range(world):
        comm = object.__new__(pcie_dma.PCIeDmaAllReduce)
        comm.rank = r
        comm.world_size = world
        comm.device = torch.device("cpu")
        comm.max_bytes = tokens * hidden * 2
        comm._all_reduce_capable = False
        comm._scratch_slots = 2
        comm._slot_bytes = slot_bytes
        comm._use_memop_sync = use_memop
        comm._use_rs_1hop = True
        comm._const_one = const_one
        comm._kernels = _FakeKernels(r)
        comm._copy_stream = _FakeStream()
        comm._flag_stream = _FakeStream()
        comm._input_ready = _FakeEvent()
        comm._ag_ready = _FakeEvent()
        comm._piece_events = [_FakeEvent() for _ in range(pcie_dma.MAX_PIECES)]
        comm._copied_events = [_FakeEvent() for _ in range(pcie_dma.FLAG_SLOTS)]
        comm._send_counters = torch.zeros(pcie_dma.FLAG_SLOTS, dtype=torch.int32)
        comm._wait_counters = torch.zeros(pcie_dma.FLAG_SLOTS, dtype=torch.int32)
        comm._scratch_ptr = lambda owner, slot, _s=scratches, _sb=slot_bytes: (
            (_ for _ in ()).throw(AssertionError(f"out-of-range scratch slot {slot}"))
            if slot >= 2
            else _s[owner].data_ptr() + slot * _sb
        )
        comm._flag_ptr = lambda owner, slot, _f=flags: _f[owner].data_ptr() + slot * 4
        comm._counter_ptr = lambda arr, slot: arr.data_ptr() + slot * 4
        comm._wait_flags = lambda slots, um, _r=r: rank_ops[_r].append(
            ("wait_flags", tuple(slots), um)
        )
        comm._finish_done_barrier = lambda *args, **kwargs: None
        comm.should_reduce_scatter = lambda t: True
        comm._pick_pieces = lambda elems, nb: 4 if elems % 4 == 0 else 1

        ret = comm._run_prepared_reduce_scatter(
            inputs[r], out=outputs[r], state=_DummyState()
        )
        assert ret is outputs[r]

    # Execute all copies (excluding 4-byte flag writes) across all 3 ranks, then all dma_add3 ops
    flag_bases = {f.data_ptr() for f in flags}
    add3_count = 0
    for r in range(world):
        for op in rank_ops[r]:
            if op[0] == "copy":
                _, dst, src, nb = op
                if nb == 4 and any(fb <= dst < fb + pcie_dma.FLAG_SLOTS * 4 for fb in flag_bases):
                    continue
                _slice(dst, nb).copy_(_slice(src, nb))
    for r in range(world):
        for op in rank_ops[r]:
            if op[0] == "add3":
                add3_count += 1
                _, dst, a, b, c, elems, _dtype_code = op
                nb = elems * 2
                ta = _slice(a, nb).view(torch.bfloat16).float()
                tb = _slice(b, nb).view(torch.bfloat16).float()
                tc = _slice(c, nb).view(torch.bfloat16).float()
                res = ((ta + tb) + tc).to(torch.bfloat16).view(torch.uint8)
                _slice(dst, nb).copy_(res)

    assert add3_count == world * 4

    # Verify bit-exact parity with canonical FP32 (r0 + r1) + r2 -> BF16 across all 3 ranks!
    for r in range(world):
        r0 = inputs[0][r * shard_rows : (r + 1) * shard_rows].float()
        r1 = inputs[1][r * shard_rows : (r + 1) * shard_rows].float()
        r2 = inputs[2][r * shard_rows : (r + 1) * shard_rows].float()
        ref = ((r0 + r1) + r2).to(torch.bfloat16)
        assert torch.equal(outputs[r], ref), f"rank {r} mismatch!"


def test_p2_two_slot_rs_ag_mode_contracts_cpu():
    from b12x.comm.pcie import _dma_preparation, pcie_dma

    src = inspect.getsource(pcie_dma.PCIeDmaAllReduce)
    assert "all_reduce_capable: bool = True" in src
    assert "scratch_slots: Optional[int] = None" in src
    assert "B12X_PCIE_DMA_RS_1HOP" in src

    prep_src = inspect.getsource(_dma_preparation)
    assert "all_reduce_capable" in prep_src or "_scratch_slots" in prep_src


# ---------------------------------------------------------------------------
# Deliverable 6 (P5+D5): dsa_indexer prefill & decode overhaul
# ---------------------------------------------------------------------------


def test_p5_d5_dsa_indexer_tuning_smem_and_eff_ctas_cpu(monkeypatch):
    from b12x.attention.dsa_indexer import (
        _mxfp4_preparation as prep,
        _mxfp4_tuning as tuning,
        hierarchical_fused,
        mxfp4,
    )

    # P5: (q_tile=11, ctas=2) at rows=3072, sms=188 for both dense & hierarchical
    monkeypatch.delenv("B12X_DSA_INDEXER_Q14", raising=False)
    for hier in (False, True):
        qt = tuning.multiquery_q_tile(3072, 32, width=131072, hierarchical=hier, sms=188)
        ct = tuning.multiquery_ctas(3072, 131072, 188, qt, hierarchical=hier)
        assert (qt, ct) == (11, 2)
        assert ((3072 + qt - 1) // qt) * ct == 560

    # Preserves rows=2560 -> (q_tile=7, ctas=1)
    assert tuning.multiquery_q_tile(2560, 32, width=131072, hierarchical=False, sms=188) == 7
    assert tuning.multiquery_ctas(2560, 131072, 188, 7, hierarchical=False) == 1

    # B12X_DSA_INDEXER_Q14=1 enables 16-warp q_tile=14 variant
    monkeypatch.setenv("B12X_DSA_INDEXER_Q14", "1")
    assert tuning.multiquery_q_tile(3072, 32, width=131072, hierarchical=False, sms=188) == 14
    assert tuning.multiquery_q_tile(3072, 32, width=131072, hierarchical=True, sms=188) == 14
    monkeypatch.delenv("B12X_DSA_INDEXER_Q14", raising=False)

    # SMEM <= 101,376 B across all valid q_tile (2..14) on dense & hierarchical
    for qt in (2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14):
        d = mxfp4.MultiQueryFusedMXFP4(32, 64, ctas=2, q_tile=qt)
        h = hierarchical_fused.MultiQueryHierarchicalMXFP4(32, 64, ctas=2, q_tile=qt)
        assert d.threads == (512 if qt >= 12 else 1024)
        assert h.threads == (512 if qt >= 12 else 1024)
        sd = mxfp4._multiquery_dense_smem_bytes(32, qt, d.threads)
        sh = hierarchical_fused._multiquery_hierarchical_smem_bytes(32, qt, h.threads)
        assert sd <= mxfp4._MULTIQUERY_MAX_SMEM_BYTES
        assert sh <= hierarchical_fused._MULTIQUERY_MAX_SMEM_BYTES
        assert qt * h.tile_blocks <= h.threads

    # Kernel source contracts: dynamic eff_ctas, L2-aware evict_k (Wave 21 P1),
    # reverse LPT group dispatch, Uint16 hist/out_slots, head_tile unrolling.
    for cls in (mxfp4.MultiQueryFusedMXFP4, hierarchical_fused.MultiQueryHierarchicalMXFP4):
        lsrc = inspect.getsource(cls.local_kernel)
        assert "group = num_groups - Int32(1) - (block // Int32(self.ctas))" in lsrc
        assert "eff_ctas = cutlass.max(" in lsrc
        assert "if partition >= eff_ctas:" in lsrc
        assert "evict_k =" in lsrc and "num_groups <= Int32(2)" in lsrc
        assert "for head_tile in cutlass.range_constexpr(num_ht):" in lsrc
        assert "Uint16, cute.make_layout((1025,))" in lsrc
        assert "Uint16, cute.make_layout((512,))" in lsrc
        assert "eff_ctas << Int32(16)" in lsrc

    # merge_kernel uses Uint16 hist/out_slots + eff_ctas; merge_expand keeps Int32 for Phase 2
    msrc = inspect.getsource(mxfp4.MultiQueryFusedMXFP4.merge_kernel)
    assert "Uint16, cute.make_layout((1025,))" in msrc
    assert "(eff_ctas + Int32(1)) // Int32(2)" in msrc

    mesrc = inspect.getsource(hierarchical_fused.MultiQueryHierarchicalMXFP4.merge_expand_kernel)
    assert "Int32, cute.make_layout((1025,))" in mesrc
    assert "(eff_ctas + Int32(1)) // Int32(2)" in mesrc

    # _load_k_token_v4 uses ld_global_cs_v4_u32
    assert "ld_global_cs_v4_u32" in inspect.getsource(mxfp4._load_k_token_v4)

    # Compile spec bumps: local 12->13 (Wave 21), merge/merge_expand 9
    psrc = inspect.getsource(prep)
    assert '"attention.indexer.mxfp4_multiquery_local", 13' in psrc
    assert '"attention.indexer.mxfp4_multiquery_merge", 9' in psrc
    assert '"attention.indexer.mxfp4_mq_hier_local", 14' in psrc
    assert '"attention.indexer.mxfp4_mq_hier_merge_expand", 9' in psrc

    # Exhaustive eff_ctas partition tiling & packed red.shared.add.u32 arithmetic
    for ctas in (2, 3, 4, 8, 16, 48):
        for ext in (0, 1, 512, 2048, 2049, 8192, 16384, 16385, 32768, 131072):
            eff = max(1, min(ctas, (ext + 2047) // 2048))
            t16 = (ext + 15) // 16
            prev_end = 0
            for p in range(eff):
                b = (t16 * p // eff) * 16
                e = min(ext, (t16 * (p + 1) // eff) * 16)
                assert b == prev_end and b % 16 == 0
                prev_end = e
            assert prev_end == ext

    rng = random.Random(20)
    words = [0] * 128
    ref_bins = [0] * 256
    for _ in range(2048):
        idx = rng.randrange(256)
        ref_bins[idx] += 1
        words[idx >> 1] += 1 << ((idx & 1) << 4)
    for idx in range(256):
        assert ((words[idx >> 1] >> ((idx & 1) << 4)) & 0xFFFF) == ref_bins[idx]
