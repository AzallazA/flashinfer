"""Wave 19 FlashInfer & b12x kernel regression tests (CPU contracts + SM120 GPU parity).

Covers:
1. PR #176 review fixes (FLAG_SLOTS=272, B12X_PCIE_DMA_MEMOP_SYNC=0 default,
   mHC Gram sy2>=0 clamp, bf16_gemv .cs streaming + PDL), PR #189 (lagged mHC
   TMA threshold=256 + split-lagged SM120 PDL), and SM120 hunks of PR #188
   (decoupled .cs loads in MXFP8/WO TC-GEMV, NVFP4 evict_first N>=16384,
   WO quant chunks_per_program=64 for prefill).
2. PCIe DMA all_gather SM local copy (`dma_sm_copy`), world=3 1-hop direct
   dual-peer push (`B12X_PCIE_DMA_AG_1HOP=1` default, `=0` 2-hop ring fallback),
   both MEMOP_SYNC=0 and MEMOP_SYNC=1, and optional asymmetric `shard_bytes_per_rank`.
3. DCP `all_gather_heads` fused `rank_major_out=True` transpose (spec v17) +
   `DCP_GATHER_PULL_SUPPORTS_RANK_MAJOR_OUT = True`.
4. Strictly scoped `strided_a=True`-only `DenseGemmKernel` (spec v8, static 0
   mode-2 stride) leaving all contiguous GEMMs on untouched spec v6, plus
   bit-exact SM120 test at (M=6144, K=5120, N=1536, stride=5312).
5. `MultiQueryFusedMXFP4` 1024-thread 2-partition `merge_kernel` (spec v8) and
   `actual_q`-bounded SMEM staging & inner `ql` loops in both dense and
   hierarchical `local_kernel` (spec v11).
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch

from .conftest import require_b12x


# ---------------------------------------------------------------------------
# Deliverable 1: #176 review fixes + #189 + SM120 #188 hunks
# ---------------------------------------------------------------------------


def test_pr176_189_188_contracts_cpu(monkeypatch):
    import b12x._lib.compiler as b12x_compiler
    from b12x.comm.pcie import pcie_dma
    from b12x.gemm._shared.wo_mxfp8 import _wo_quant_chunks_per_program
    from b12x.gemm.bf16_gemv import _tensor_core as bf16_tc
    from b12x.gemm.blockscaled import _mxfp8_tc_gemv, _nvfp4_tc_gemv
    from b12x.gemm.wo_projection import _tc_gemv as wo_tc
    from b12x.norm.mhc import (
        _kernels as mhc_kernels,
        _split_lagged as split_lagged,
        _tuning as mhc_tuning,
    )

    # #176: FLAG_SLOTS=272 and B12X_PCIE_DMA_MEMOP_SYNC=0 default
    assert pcie_dma.FLAG_SLOTS == 272
    monkeypatch.delenv("B12X_PCIE_DMA_MEMOP_SYNC", raising=False)
    assert pcie_dma._env_memop_sync(0) is False

    # #176: mHC Gram sy2 >= 0 clamp at all 3 sites + spec v10
    mhc_src = inspect.getsource(mhc_kernels)
    assert mhc_src.count("sy2_clamped = sy2 if sy2 > Float32(0.0) else Float32(0.0)") == 3
    assert "KernelCompileSpec.from_key(compile_name, 10, compile_key)" in mhc_src

    # #176: bf16_gemv .cs weight streaming + producer PDL + spec v7
    bf16_src = inspect.getsource(bf16_tc.TensorCoreGemvKernel.kernel)
    assert "ld_global_cs_v4_u32" in bf16_src
    assert "griddepcontrol_launch_dependents()" in bf16_src
    bf16_compile_src = inspect.getsource(bf16_tc._compile_tc_projection_cached)
    assert '"gemm.bf16_projection.tc_multirow", 7' in bf16_compile_src

    # #189: lagged mHC TMA min tokens=256 + contract bump + split-lagged SM120+ PDL
    assert mhc_tuning._LAGGED_TMA_MIN_TOKENS == 256
    assert mhc_tuning.TUNING.candidate_contract_version == 38

    monkeypatch.setattr(
        b12x_compiler, "_device_arch_key", lambda _ord: ("sm_120a", (12, 0))
    )
    assert split_lagged._split_pdl_enabled(0) is True
    monkeypatch.setattr(
        b12x_compiler, "_device_arch_key", lambda _ord: ("sm_121a", (12, 1))
    )
    assert split_lagged._split_pdl_enabled(0) is True
    monkeypatch.setattr(
        b12x_compiler, "_device_arch_key", lambda _ord: ("sm_100a", (10, 0))
    )
    assert split_lagged._split_pdl_enabled(0) is False
    monkeypatch.setattr(b12x_compiler, "_device_arch_key", lambda _ord: None)
    monkeypatch.setattr(split_lagged, "get_sm_version", lambda _ord: 120)
    assert split_lagged._split_pdl_enabled(0) is True
    monkeypatch.setattr(split_lagged, "get_sm_version", lambda _ord: 90)
    assert split_lagged._split_pdl_enabled(0) is False

    p_m8 = split_lagged.ReadOnlyFnPartialM8(5120, use_pdl=True)
    p_wide = split_lagged.ReadOnlyFnPartial(5120, use_pdl=True)
    fin = split_lagged._SplitFinalize(5120, 1e-6, 1e-6, 20, use_pdl=True)
    assert p_m8.use_pdl and p_wide.use_pdl and fin.use_pdl
    for cls in (split_lagged.ReadOnlyFnPartialM8, split_lagged.ReadOnlyFnPartial):
        ksrc = inspect.getsource(cls.kernel)
        assert "griddepcontrol_wait()" in ksrc
        assert ksrc.index("griddepcontrol_wait()") < ksrc.index("residual_out[")
    split_compile_src = inspect.getsource(split_lagged.compile_readonly_fn_sinkhorn)
    assert '"norm.mhc.readonly_fn_partial_m8", 3' in split_compile_src
    assert '"norm.mhc.readonly_fn_partial", 3' in split_compile_src
    assert '"norm.mhc.split_finalize",\n                2,' in split_compile_src

    # #188 + #193 SM120 hunks: decoupled .cs / 256-bit v8 weight loads, NVFP4 evict_first >= 16 MiB, WO chunks=64
    assert "ld_global_cs_v4_u32(" in inspect.getsource(
        _mxfp8_tc_gemv.MXFP8MultiRowTCGemvKernel.kernel
    )
    assert '"gemm.blockscaled.mxfp8_tc_gemv", 14' in inspect.getsource(
        _mxfp8_tc_gemv._compile_mxfp8_tc_gemv_cached
    )
    assert '"gemm.blockscaled.mxfp8_tc_gemv_rope", 8' in inspect.getsource(
        _mxfp8_tc_gemv._compile_mxfp8_tc_gemv_rope_cached
    )
    assert "ld_global_cs_v4_u32(" in inspect.getsource(
        wo_tc.GroupedWoaTCGemvKernel.kernel
    )
    assert '"gemm.wo_projection.grouped_woa_tc_gemv", 10' in inspect.getsource(
        wo_tc._compile_grouped_woa_tc_gemv_cached
    )

    wide = _nvfp4_tc_gemv.NVFP4MultiRowTCGemvKernel(
        n=32320, in_features=5120, padded_k=5120, max_m_tiles=1, split_k=1, warps=4, n_per_cta=64
    )
    narrow = _nvfp4_tc_gemv.NVFP4MultiRowTCGemvKernel(
        n=4096, in_features=5120, padded_k=5120, max_m_tiles=1, split_k=1, warps=4, n_per_cta=64
    )
    assert wide.evict_first is True
    assert narrow.evict_first is False
    assert '"gemm.blockscaled.nvfp4_tc_gemv", 8' in inspect.getsource(
        _nvfp4_tc_gemv._compile_nvfp4_tc_gemv_cached
    )

    assert _wo_quant_chunks_per_program(4096, maximum=64) == 64
    assert _wo_quant_chunks_per_program(5120, maximum=64) == 32
    assert _wo_quant_chunks_per_program(512, maximum=64) == 16
    with pytest.raises(ValueError, match="chunk limit"):
        _wo_quant_chunks_per_program(5120, maximum=128)


# ---------------------------------------------------------------------------
# Deliverable 2: PCIe DMA all_gather SM local copy + 1-hop World=3 + asymmetric
# ---------------------------------------------------------------------------


def _make_ag_stub_runtime(*, rank: int, world_size: int, use_memop: bool, use_1hop: bool):
    from b12x.comm.pcie import pcie_dma

    events: list[tuple[object, ...]] = []
    active_stream = ["main"]

    class _FakeStream:
        def __init__(self, name: str) -> None:
            self.name = name

        def __enter__(self):
            self._prev = active_stream[0]
            active_stream[0] = self.name
            events.append(("enter", self.name))
            return self

        def __exit__(self, *args):
            events.append(("exit", self.name))
            active_stream[0] = self._prev

        def wait_event(self, ev) -> None:
            events.append(("wait_event", self.name, ev.name))

        def wait_stream(self, other) -> None:
            events.append(("wait_stream", self.name, other.name))

    class _FakeEvent:
        def __init__(self, name: str) -> None:
            self.name = name

        def record(self, stream) -> None:
            events.append(("record", self.name, stream.name))

    class _FakeKernels:
        def dma_copy(self, dst: int, src: int, nbytes: int) -> None:
            events.append(("dma_copy", active_stream[0], dst, src, nbytes))

        def dma_sm_copy(self, dst: int, src: int, nbytes: int) -> None:
            events.append(("dma_sm_copy", active_stream[0], dst, src, nbytes))

        def dma_set_flag(self, flag_ptr: int, counter_ptr: int) -> None:
            events.append(("dma_set_flag", active_stream[0], flag_ptr, counter_ptr))

        def dma_wait_flag(self, flag_ptr: int, counter_ptr: int) -> None:
            events.append(("dma_wait_flag", active_stream[0], flag_ptr, counter_ptr))

        def dma_memop_wait_reset(self, flag_ptrs) -> None:
            events.append(("dma_memop_wait_reset", active_stream[0], tuple(flag_ptrs)))

        def dma_memop_barrier_sys(self) -> None:
            events.append(("dma_memop_barrier_sys", active_stream[0]))

    runtime = object.__new__(pcie_dma.PCIeDmaAllReduce)
    runtime.device = torch.device("cpu")
    runtime.world_size = world_size
    runtime.rank = rank
    runtime.max_bytes = 64 << 20
    runtime.min_bytes = 0
    runtime.shard_capacity = 16 << 20
    runtime._closed = False
    runtime._fp8 = ""
    runtime._fp8_stage = None
    runtime._fp8_stage_stride = 0
    runtime._eager_replays = {}
    runtime._pieces_override = 2
    runtime._use_memop_sync = use_memop
    runtime._use_ag_1hop = use_1hop
    runtime._const_one = torch.ones(1, dtype=torch.int32)
    runtime._kernels = _FakeKernels()
    runtime._copy_stream = _FakeStream("copy")
    runtime._flag_stream = _FakeStream("flag")
    runtime._ag_copy_stream = _FakeStream("ag_copy")
    runtime._ag_flag_stream = _FakeStream("ag_flag")
    runtime._input_ready = _FakeEvent("input_ready")
    runtime._ag_ready = _FakeEvent("ag_ready")
    runtime._piece_events = [_FakeEvent(f"add_done_{i}") for i in range(8)]
    runtime._copied_events = [_FakeEvent(f"copied_{i}") for i in range(64)]
    runtime._scratch_base = [0x1000_0000 * (r + 1) for r in range(world_size)]
    runtime._flags_base = [0x9000_0000 + 0x10000 * r for r in range(world_size)]
    runtime._send_counters = torch.zeros(pcie_dma.FLAG_SLOTS, dtype=torch.int32)
    runtime._wait_counters = torch.zeros(pcie_dma.FLAG_SLOTS, dtype=torch.int32)
    runtime._wait_done = torch.zeros(pcie_dma.FLAG_SLOTS, dtype=torch.int32)
    return runtime, _FakeStream("main"), events


@pytest.mark.parametrize("use_memop", [False, True])
@pytest.mark.parametrize("use_1hop", [True, False])
def test_pcie_dma_ag_world3_sm_local_copy_and_1hop_protocol_cpu(
    monkeypatch, use_memop: bool, use_1hop: bool
):
    from b12x.comm.pcie import pcie_dma

    assert pcie_dma.PCIE_DMA_AG_SUPPORTS_1HOP is True
    assert pcie_dma.PCIE_DMA_AG_SUPPORTS_ASYMMETRIC_SHARDS is True
    monkeypatch.delenv("B12X_PCIE_DMA_AG_1HOP", raising=False)
    assert pcie_dma._env_ag_1hop() is True
    monkeypatch.setenv("B12X_PCIE_DMA_AG_1HOP", "0")
    assert pcie_dma._env_ag_1hop() is False
    monkeypatch.delenv("B12X_PCIE_DMA_AG_1HOP", raising=False)

    # 2 MiB per rank -> pieces=2 (1 MiB per piece)
    shard_rows, shard_cols = 1024, 1024
    shard_bytes = shard_rows * shard_cols * 2
    piece_bytes = shard_bytes // 2

    all_events = {}
    inps = {}
    outs = {}
    for rank in range(3):
        rt, main_stream, events = _make_ag_stub_runtime(
            rank=rank, world_size=3, use_memop=use_memop, use_1hop=use_1hop
        )
        monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None, m=main_stream: m)
        monkeypatch.setattr(torch.cuda, "stream", lambda s: s)
        inp = torch.empty((shard_rows, shard_cols), dtype=torch.bfloat16)
        out = torch.empty((3, shard_rows, shard_cols), dtype=torch.bfloat16)
        state = SimpleNamespace(require_runtime=lambda _r: None)
        rt._run_prepared_all_gather(inp, out=out, state=state)
        all_events[rank] = (rt, events)
        inps[rank] = inp
        outs[rank] = out

    for rank in range(3):
        rt, events = all_events[rank]
        in_base = inps[rank].data_ptr()
        out_base = outs[rank].data_ptr()
        const_one_ptr = rt._const_one.data_ptr()

        # Local D2D copies MUST use dma_sm_copy on ag_copy stream (zero CE dma_copy on ag_copy).
        local_ce = [ev for ev in events if ev[0] == "dma_copy" and ev[1] == "ag_copy"]
        assert local_ce == []
        local_sm = [ev for ev in events if ev[0] == "dma_sm_copy" and ev[1] == "ag_copy"]
        assert len(local_sm) == 1 + 2 * 2  # own shard + 2 peers * 2 pieces
        assert local_sm[0][2:] == (out_base + rank * shard_bytes, in_base, shard_bytes)

        # Payload CE copies on copy stream.
        payload_ce = [
            ev
            for ev in events
            if ev[0] == "dma_copy"
            and ev[1] == "copy"
            and not (ev[3] == const_one_ptr and ev[4] == 4)
        ]
        assert len(payload_ce) == 4  # 2 steps * 2 pieces
        if use_1hop:
            # 1-hop: EVERY payload CE copy reads directly from inp (never scratch!),
            # pushing to both peer1=(rank+1)%3 (step 0) and peer2=(rank+2)%3 (step 1),
            # with ZERO wait_event(add_done_*) stalls on copy_stream!
            assert not any(
                ev[0] == "wait_event" and ev[1] == "copy" and str(ev[2]).startswith("add_done_")
                for ev in events
            )
            expected_dsts = {
                rt._scratch_ptr((rank + 1) % 3, 0),
                rt._scratch_ptr((rank + 1) % 3, 0) + piece_bytes,
                rt._scratch_ptr((rank + 2) % 3, 1),
                rt._scratch_ptr((rank + 2) % 3, 1) + piece_bytes,
            }
            assert {ev[2] for ev in payload_ce} == expected_dsts
            assert {ev[3] for ev in payload_ce} == {in_base, in_base + piece_bytes}
            assert all(ev[4] == piece_bytes for ev in payload_ce)
        else:
            # 2-hop ring: step 0 reads inp, step 1 reads own scratch step 0, all sent to nxt.
            nxt = (rank + 1) % 3
            expected_dsts = {
                rt._scratch_ptr(nxt, 0),
                rt._scratch_ptr(nxt, 0) + piece_bytes,
                rt._scratch_ptr(nxt, 1),
                rt._scratch_ptr(nxt, 1) + piece_bytes,
            }
            assert {ev[2] for ev in payload_ce} == expected_dsts
            assert any(ev[3] == rt._scratch_ptr(rank, 0) for ev in payload_ce)

        if use_memop:
            assert not any(ev[0] in ("dma_set_flag", "dma_wait_flag") for ev in events)
            assert not any(ev[0] == "enter" and ev[1] == "flag" for ev in events)
        else:
            assert not any(
                ev[0] in ("dma_memop_wait_reset", "dma_memop_barrier_sys") for ev in events
            )

    # Verify flag bijection across all 3 ranks: every flag written to rank R is waited on by rank R!
    if not use_memop:
        sets_per_ptr: dict[int, int] = {}
        waits_per_ptr: dict[int, int] = {}
        for rank in range(3):
            _, events = all_events[rank]
            for ev in events:
                if ev[0] == "dma_set_flag":
                    sets_per_ptr[ev[2]] = sets_per_ptr.get(ev[2], 0) + 1
                elif ev[0] == "dma_wait_flag":
                    waits_per_ptr[ev[2]] = waits_per_ptr.get(ev[2], 0) + 1
        assert sets_per_ptr == waits_per_ptr
    else:
        writes_per_ptr: dict[int, int] = {}
        waits_per_ptr: dict[int, int] = {}
        for rank in range(3):
            rt, events = all_events[rank]
            c1 = rt._const_one.data_ptr()
            for ev in events:
                if ev[0] == "dma_copy" and ev[3] == c1 and ev[4] == 4:
                    writes_per_ptr[ev[2]] = writes_per_ptr.get(ev[2], 0) + 1
                elif ev[0] == "dma_memop_wait_reset":
                    for p in ev[2]:
                        waits_per_ptr[p] = waits_per_ptr.get(p, 0) + 1
        assert writes_per_ptr == waits_per_ptr


@pytest.mark.parametrize("use_1hop", [True, False])
@pytest.mark.parametrize("use_memop", [False, True])
def test_pcie_dma_ag_asymmetric_shard_bytes_per_rank_cpu(
    monkeypatch, use_1hop: bool, use_memop: bool
):
    shard_rows, shard_cols = 1024, 1024
    shard_bytes = shard_rows * shard_cols * 2  # 2 MiB
    piece_bytes = shard_bytes // 2  # 1 MiB
    # Rank 2 sends 2/3 of a shard (16B-aligned), avoiding ~682 KiB zero-padding transfer!
    r2_bytes = ((shard_bytes * 2) // 3) & ~15
    asym = (shard_bytes, shard_bytes, r2_bytes)

    for rank in range(3):
        rt, main_stream, events = _make_ag_stub_runtime(
            rank=rank, world_size=3, use_memop=use_memop, use_1hop=use_1hop
        )
        monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None, m=main_stream: m)
        monkeypatch.setattr(torch.cuda, "stream", lambda s: s)
        inp = torch.empty((shard_rows, shard_cols), dtype=torch.bfloat16)
        out = torch.empty((3, shard_rows, shard_cols), dtype=torch.bfloat16)
        state = SimpleNamespace(require_runtime=lambda _r: None)
        rt._run_prepared_all_gather(inp, out=out, state=state, shard_bytes_per_rank=asym)

        const_one_ptr = rt._const_one.data_ptr()
        payload_ce = [
            ev
            for ev in events
            if ev[0] == "dma_copy"
            and ev[1] == "copy"
            and not (ev[3] == const_one_ptr and ev[4] == 4)
        ]
        local_sm = [ev for ev in events if ev[0] == "dma_sm_copy" and ev[1] == "ag_copy"]
        # Total SM copy bytes across all 3 shards MUST equal sum(asym) (never padded tail!)
        assert sum(ev[4] for ev in local_sm) == sum(asym)
        if use_1hop:
            # Rank `rank` pushes `asym[rank]` to each of 2 peers.
            assert sum(ev[4] for ev in payload_ce) == 2 * asym[rank]
            if rank == 2:
                assert sorted(ev[4] for ev in payload_ce) == [
                    r2_bytes - piece_bytes,
                    r2_bytes - piece_bytes,
                    piece_bytes,
                    piece_bytes,
                ]
        else:
            # Ring rank `rank` forwards chunk `rank` (hop 0) and chunk `(rank-1)%3` (hop 1).
            assert sum(ev[4] for ev in payload_ce) == asym[rank] + asym[(rank - 1) % 3]

    # Invalid asymmetric specs raise cleanly.
    rt, main_stream, _ = _make_ag_stub_runtime(
        rank=0, world_size=3, use_memop=False, use_1hop=True
    )
    monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: main_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: s)
    inp = torch.empty((shard_rows, shard_cols), dtype=torch.bfloat16)
    out = torch.empty((3, shard_rows, shard_cols), dtype=torch.bfloat16)
    state = SimpleNamespace(require_runtime=lambda _r: None)
    with pytest.raises(ValueError, match="length 3"):
        rt._run_prepared_all_gather(inp, out=out, state=state, shard_bytes_per_rank=(shard_bytes, shard_bytes))
    with pytest.raises(ValueError, match="16-byte aligned"):
        rt._run_prepared_all_gather(inp, out=out, state=state, shard_bytes_per_rank=(shard_bytes, shard_bytes, 24))


# ---------------------------------------------------------------------------
# Deliverable 3: DCP all_gather_heads rank_major_out=True
# ---------------------------------------------------------------------------


def test_dcp_gather_rank_major_out_contracts_cpu():
    import b12x.comm.pcie as pcie
    from b12x.comm.pcie import (
        _dcp_a2a_cute as dcp_cute,
        _dcp_preparation as dcp_prep,
        _preparation as pcie_prep,
        _tuning as pcie_tuning,
        pcie_dcp_a2a,
    )

    assert pcie.DCP_GATHER_PULL_SUPPORTS_RANK_MAJOR_OUT is True
    assert pcie_dcp_a2a.DCP_GATHER_PULL_SUPPORTS_RANK_MAJOR_OUT is True
    assert dcp_cute.DCP_GATHER_PULL_SUPPORTS_RANK_MAJOR_OUT is True

    k_default = dcp_cute._gather_launcher_key(3, 0, 256, False, has_gate=False)
    k_rank_major = dcp_cute._gather_launcher_key(
        3, 0, 256, False, has_gate=False, rank_major_out=True
    )
    assert k_default != k_rank_major
    assert k_default[-1] is False and k_rank_major[-1] is True

    # All three data planes support rank_major_out cleanly.
    for fn in (
        dcp_cute._AllGatherHeadsLaunch._gather_pull_generic,
        dcp_cute._AllGatherHeadsLaunch._gather_push_tp2,
        dcp_cute._AllGatherHeadsLaunch._gather_push_generic,
    ):
        assert "self._rank_major_out" in inspect.getsource(fn)

    # Compile spec bumped cleanly to v18 (Wave 21 FIX-1 coherence) with rank_major_out label.
    comp_src = inspect.getsource(dcp_cute._get_compiled_all_gather_heads)
    assert '"comm.pcie.dcp_a2a.all_gather_heads",\n            19,' in comp_src
    assert '"rank_major_out"' in comp_src

    # Preparation query_from_runtime + validation + selected/word_exchange guard.
    fake_rt = SimpleNamespace(
        device=torch.device("cpu"),
        world_size=3,
        rank=0,
        max_batch_size=128,
        total_heads=3,
        heads_per_rank=1,
        head_dim=512,
        query_head_dim=512,
        _slot_bytes=65536,
        _signal_ptrs=(1, 2, 3),
        _threads_override=0,
        _block_limit_override=0,
        _resolve_launch_config=lambda *, threads, block_limit, max_threads=512: (
            min(threads, max_threads),
            block_limit,
        ),
    )
    inp = torch.empty((16, 1, 512), dtype=torch.bfloat16)
    out = torch.empty((3, 16, 1, 512), dtype=torch.bfloat16)

    q_default = dcp_prep.query_from_runtime(
        fake_rt,
        surface="DcpAllToAll.all_gather_heads",
        call={"local_input": inp, "out": out.view(16, 3, 512)},
    )
    assert "rank_major_out" not in q_default.call
    pcie_tuning.TUNING.validate_query(q_default, None)

    q_rm = dcp_prep.query_from_runtime(
        fake_rt,
        surface="DcpAllToAll.all_gather_heads",
        call={"local_input": inp, "out": out, "rank_major_out": True},
    )
    assert q_rm.call["rank_major_out"] is True
    pcie_tuning.TUNING.validate_query(q_rm, None)
    assert pcie_prep._selected_gather_query(q_rm, "selected_ring", (128, 256)) is None

    with pytest.raises(ValueError, match="barrier transport"):
        dcp_prep.query_from_runtime(
            fake_rt,
            surface="DcpAllToAll.all_gather_heads",
            call={
                "local_input": inp,
                "out": out,
                "gather_transport": "word_exchange",
                "rank_major_out": True,
            },
        )


# ---------------------------------------------------------------------------
# Deliverable 4: Strictly scoped strided_a=True DenseGemmKernel (v8 vs v6)
# ---------------------------------------------------------------------------


def test_dense_gemm_contiguous_spec_v6_and_strided_a_spec_v8_cpu(monkeypatch):
    import cutlass
    from b12x import gemm
    from b12x._lib.dense_gemm import compile as dg_compile
    from b12x._lib.dense_gemm.config import _DenseGemmPolicy
    from b12x.gemm._tuning import DenseGemmQuery, TUNING as DENSE_TUNING
    from b12x.preparation.types import DeviceIdentity

    assert gemm.MXFP8_MM_BASES_SUPPORTS_STRIDED_A is True

    # Verify contiguous vs strided_a compile specs via mocked b12x_compile (zero GPU touch).
    captured: list[tuple[object, object, int]] = []

    def fake_compile(launch, *args, compile_spec):
        captured.append((launch, compile_spec, len(args)))

        def _raw(*_a):
            return None

        _raw.__b12x_programs__ = ()
        return _raw

    monkeypatch.setattr(dg_compile, "b12x_compile", fake_compile)
    monkeypatch.setattr(dg_compile, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(dg_compile, "raise_if_kernel_resolution_frozen", lambda *a, **k: None)

    common = dict(
        n=1536,
        k=5120,
        l=1,
        c_l=1,
        a_major="k",
        b_major="k",
        c_major="n",
        ab_dtype=cutlass.Float8E4M3FN,
        sf_dtype=cutlass.Float8E8M0FNU,
        c_dtype=cutlass.BFloat16,
        alpha_dtype=cutlass.Float32,
        sf_vec_size=32,
        mma_k=32,
        tile_k=128,
        mma_tiler_mn=(128, 128),
        cluster_shape_mn=(1, 1),
        policy=_DenseGemmPolicy(
            single_work_tile_per_cta=False,
            direct_one_m_tile_scheduler=False,
            use_m1_non_tma=False,
            split_k_slices=1,
            split_k_atomic_bf16=False,
            large_m_unroll=False,
        ),
        sm_count=188,
        sm_version="sm_120",
        load_path="tma",
        swap_ab=False,
        sfb_k_reuse=False,
        b_tile_major=False,
        alpha_is_one=True,
    )

    dg_compile._get_compiled_dense_gemm(**common, strided_a=False)
    dg_compile._get_compiled_dense_gemm(**common, strided_a=True)
    assert len(captured) == 2

    launch_c, spec_c, nargs_c = captured[0]
    launch_s, spec_s, nargs_s = captured[1]
    assert type(launch_c) is dg_compile._DenseGemmLaunch
    assert type(launch_s) is dg_compile._StridedADenseGemmLaunch
    assert spec_c.kernel_id == "gemm.dense" and spec_c.version == 13
    assert spec_s.kernel_id == "gemm.dense" and spec_s.version == 14
    assert nargs_s == nargs_c + 1  # extra a_row_stride Int32 arg ONLY on strided_a=True!

    # Static 0 mode-2 stride on _StridedADenseGemmLaunch; untouched make_ordered_layout on _DenseGemmLaunch.
    assert "make_ordered_layout" in inspect.getsource(dg_compile._DenseGemmLaunch.__call__)
    assert "a_row_stride" not in inspect.getsource(dg_compile._DenseGemmLaunch.__call__)
    strided_src = inspect.getsource(dg_compile._StridedADenseGemmLaunch.__call__)
    assert "stride=(cute.assume(a_row_stride, divby=16), 1, 0)" in strided_src

    # Strict scope enforcement on _validate_strided_a.
    bad_cases = [
        {"l": 2},
        {"a_major": "m"},
        {"ab_dtype": cutlass.Float4E2M1FN},
        {"swap_ab": True},
        {"programmatic_serialization": True},
        {"quantize_c": True},
        {"weight_only": "nvfp4"},
        {"block_fp8": True},
        {"plain_fp8": True},
    ]
    base_kw = dict(
        l=1,
        a_major="k",
        ab_dtype=cutlass.Float8E4M3FN,
        swap_ab=False,
        programmatic_serialization=False,
        quantize_c=False,
        weight_only=None,
        block_fp8=False,
        plain_fp8=False,
    )
    for patch in bad_cases:
        kw = {**base_kw, **patch}
        with pytest.raises(ValueError, match="strided_a=True"):
            dg_compile._validate_strided_a(**kw)

    # DenseGemmQuery tuning constraints for strided_a=True.
    rtx = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
    q_s = DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=6144,
        in_features=5120,
        out_features=1536,
        output_mode="provided",
        alpha_mode="unit",
        workspace_form="provided",
        strided_a=True,
    )
    DENSE_TUNING.validate_query(q_s, rtx)
    default_s = DENSE_TUNING.default_config(q_s, rtx)
    assert default_s.swap_ab is False and default_s.programmatic_serialization is False
    choices_s = DENSE_TUNING.choices(q_s, rtx)
    assert choices_s and all(
        (not cfg.swap_ab and not cfg.programmatic_serialization) for _, cfg in choices_s
    )

    with pytest.raises(ValueError, match="strided_a=True"):
        DENSE_TUNING.validate_query(
            DenseGemmQuery(
                recipe="nvfp4",
                entry_point="gemm.mm",
                weight_storage="native",
                output_dtype="bfloat16",
                batch=1,
                max_rows=64,
                in_features=5120,
                out_features=1536,
                strided_a=True,
            ),
            rtx,
        )


@torch.inference_mode()
def test_dense_gemm_strided_a_m6144_k5120_n1536_stride5312_bitexact_gpu():
    device = require_b12x()
    from b12x import gemm
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.quantization import mxfp8

    torch.manual_seed(19)
    M, K, N, STRIDE_K = 6144, 5120, 1536, 5312

    x_bf16 = (torch.randn((M, K), device=device, dtype=torch.bfloat16) * 0.25).contiguous()
    w_bf16 = (torch.randn((N, K), device=device, dtype=torch.bfloat16) * 0.25).contiguous()

    a_shapes = mxfp8.dense_rows_storage_shapes(M, K)
    a_vals = torch.empty(a_shapes[0], device=device, dtype=torch.float8_e4m3fn)
    a_srows = torch.empty(a_shapes[1], device=device, dtype=torch.uint8)
    a_smma = torch.full(a_shapes[2], 127, device=device, dtype=torch.uint8)
    a_rows = mxfp8.dense_rows_from_bases(a_vals, a_srows, a_smma)

    b_shapes = mxfp8.dense_rows_storage_shapes(N, K)
    b_vals = torch.empty(b_shapes[0], device=device, dtype=torch.float8_e4m3fn)
    b_srows = torch.empty(b_shapes[1], device=device, dtype=torch.uint8)
    b_smma = torch.full(b_shapes[2], 127, device=device, dtype=torch.uint8)
    b_rows = mxfp8.dense_rows_from_bases(b_vals, b_srows, b_smma)

    q_a_plan = mxfp8.plan(
        mxfp8.query_from_call(x_bf16, a_rows.values, a_rows.scale_rows, a_rows.scale_mma)
    )
    q_b_plan = mxfp8.plan(
        mxfp8.query_from_call(w_bf16, b_rows.values, b_rows.scale_rows, b_rows.scale_mma)
    )

    # Create a padded (M, STRIDE_K) buffer and take strided [M, K] view (stride=(5312, 1)).
    padded_a = torch.full(
        (M, STRIDE_K), 0.0, device=device, dtype=torch.bfloat16
    ).to(torch.float8_e4m3fn)
    # Fill padding tail with non-zero sentinel bytes to catch any misaddressed TMA reads!
    padded_a[:, K:].fill_(1.5)
    a_strided = padded_a[:, :K]
    assert a_strided.shape == (M, K) and a_strided.stride() == (STRIDE_K, 1)
    assert not a_strided.is_contiguous()

    a_scale_mma = mxfp8.dense_scale_storage(a_rows.scale_mma)
    b_scale_mma = mxfp8.dense_scale_storage(b_rows.scale_mma)
    out_contig = torch.empty((M, N), device=device, dtype=torch.bfloat16)
    out_strided = torch.empty((M, N), device=device, dtype=torch.bfloat16)
    workspace = torch.empty((64 << 20,), device=device, dtype=torch.uint8)

    q_contig = gemm.DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=M,
        in_features=K,
        out_features=N,
        output_mode="provided",
        alpha_mode="unit",
        workspace_form="provided",
        strided_a=False,
    )
    q_strided = gemm.DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=M,
        in_features=K,
        out_features=N,
        output_mode="provided",
        alpha_mode="unit",
        workspace_form="provided",
        strided_a=True,
    )
    p_contig = gemm.plan(q_contig)
    p_strided = gemm.plan(q_strided)

    with PreparationSession(device=device, autotune=False, compile_workers=2) as session:
        session.prepare(
            (
                q_a_plan.request(
                    name="wave19.quant_a",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(x_bf16, a_rows.values, a_rows.scale_rows, a_rows.scale_mma),
                        owners=(a_vals, a_srows, a_smma),
                    ),
                ),
                q_b_plan.request(
                    name="wave19.quant_b",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(w_bf16, b_rows.values, b_rows.scale_rows, b_rows.scale_mma),
                        owners=(b_vals, b_srows, b_smma),
                    ),
                ),
                p_contig.request(
                    name="wave19.contig",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            a_vals.view(M, K, 1),
                            a_rows.scale_mma,
                            b_vals.view(N, K, 1),
                            b_rows.scale_mma,
                            None,
                            out_contig.view(M, N, 1),
                            workspace.view(torch.float32),
                            torch.bfloat16,
                            None,
                        ),
                        owners=(a_vals, a_smma, b_vals, b_smma, out_contig, workspace),
                    ),
                ),
                p_strided.request(
                    name="wave19.strided",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            a_strided.unsqueeze(-1),
                            a_rows.scale_mma,
                            b_vals.view(N, K, 1),
                            b_rows.scale_mma,
                            None,
                            out_strided.view(M, N, 1),
                            workspace.view(torch.float32),
                            torch.bfloat16,
                            None,
                        ),
                        owners=(padded_a, a_smma, b_vals, b_smma, out_strided, workspace),
                    ),
                ),
            )
        )

        mxfp8.quantize_dense_rows(x_bf16, a_vals, a_srows, a_smma, plan=q_a_plan)
        mxfp8.quantize_dense_rows(w_bf16, b_vals, b_srows, b_smma, plan=q_b_plan)
        padded_a[:, :K].copy_(a_vals)
        padded_a[:, K:].fill_(1.5)

        out_contig.zero_()
        out_strided.zero_()
        gemm.mxfp8_mm_bases(
            a_vals, a_scale_mma, b_vals, b_scale_mma, out_contig, workspace, plan=p_contig
        )
        gemm.mxfp8_mm_bases(
            a_strided, a_scale_mma, b_vals, b_scale_mma, out_strided, workspace, plan=p_strided
        )
        torch.cuda.synchronize()
        max_abs = (out_strided.float() - out_contig.float()).abs().max().item()
        assert max_abs == 0.0
        assert torch.equal(out_strided, out_contig)

        # Also verify strided_a=True under CUDA graph capture + replay + frozen session.
        out_graph = torch.zeros_like(out_strided)
        graph = torch.cuda.CUDAGraph()
        with session.capture():
            with torch.cuda.graph(graph):
                gemm.mxfp8_mm_bases(
                    a_strided, a_scale_mma, b_vals, b_scale_mma, out_graph, workspace, plan=p_strided
                )
        session.freeze()
        out_graph.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_graph, out_contig)


# ---------------------------------------------------------------------------
# Deliverable 5: MultiQueryFusedMXFP4 1024t merge + actual_q-bounded loops
# ---------------------------------------------------------------------------


def test_multiquery_mxfp4_1024t_merge_and_actual_q_contracts_cpu():
    from b12x.attention.dsa_indexer import (
        _mxfp4_preparation as prep,
        hierarchical_fused,
        mxfp4,
    )

    merge_launch_src = inspect.getsource(mxfp4.MultiQueryFusedMXFP4.merge)
    assert "block=(1024, 1, 1)" in merge_launch_src

    merge_kernel_src = inspect.getsource(mxfp4.MultiQueryFusedMXFP4.merge_kernel)
    assert "(eff_ctas + Int32(1)) // Int32(2)" in merge_kernel_src
    assert "half = tx >> Int32(9)" in merge_kernel_src
    assert "threads=1024" in merge_kernel_src
    assert "threads=512" not in merge_kernel_src

    for cls in (
        mxfp4.MultiQueryFusedMXFP4,
        hierarchical_fused.MultiQueryHierarchicalMXFP4,
    ):
        local_src = inspect.getsource(cls.local_kernel)
        assert "actual_q = row_end - row_base" in local_src
        assert "total_q_words = actual_q * Int32(num_ht * 128)" in local_src
        assert "total_qs_words = actual_q * Int32(num_ht * 8)" in local_src
        assert "total_w_words = actual_q * Int32(weight_pairs_per_row)" in local_src
        assert "for ql in cutlass.range(actual_q, unroll=1):" in local_src
        assert "for ql in cutlass.range(self.q_tile, unroll=1):" not in local_src

    prep_src = inspect.getsource(prep)
    assert '"attention.indexer.mxfp4_multiquery_local", 13' in prep_src
    assert '"attention.indexer.mxfp4_multiquery_merge", 9' in prep_src
    assert '"attention.indexer.mxfp4_mq_hier_local", 14' in prep_src


@pytest.mark.parametrize("ctas", [1, 2, 3, 4, 8, 16])
@torch.inference_mode()
def test_multiquery_mxfp4_1024t_merge_and_actual_q_gpu(ctas: int):
    device = require_b12x()
    import cuda.bindings.driver as cuda
    from cutlass import BFloat16, Float32, Int32, Int64, Uint16, Uint8
    from cutlass.cute import AddressSpace
    from cutlass.cute.runtime import make_ptr
    from b12x.attention.dsa_indexer.mxfp4 import (
        MultiQueryFusedMXFP4,
        multiquery_scratch_shapes,
    )

    torch.manual_seed(29 + ctas)
    heads, page_size, topk = 32, 128, 512
    # Variable widths including actual_q < q_tile (1, 2, 3, 5) and empty (0) + >q_tile (9).
    widths = [1, 2, 3, 5, 6, 0, 9, 1, 4, 2]
    B = len(widths)
    M = sum(widths)
    ctx_pages = 32
    num_pages = B * ctx_pages

    q = torch.randint(0, 256, (M, heads, 64), device=device, dtype=torch.uint8)
    qs = torch.full((M, heads, 4), 127, device=device, dtype=torch.uint8)
    w = (torch.rand((M, heads), device=device, dtype=torch.float32) * 0.5 + 0.1).to(torch.bfloat16)
    k_cache = torch.randint(0, 256, (num_pages, page_size * 68), device=device, dtype=torch.uint8)
    k_cache[:, page_size * 64 :] = 127
    pt = torch.arange(num_pages, device=device, dtype=torch.int32).reshape(B, ctx_pages).contiguous()
    req_lens = torch.randint(768, ctx_pages * page_size, (B,), device=device, dtype=torch.int32)
    lengths = torch.cat([req_lens[i].expand(widths[i]) for i in range(B)]).contiguous()
    active = torch.tensor([ctx_pages * page_size], device=device, dtype=torch.int32)
    qsl = torch.tensor(
        [0] + list(torch.tensor(widths).cumsum(0).tolist()),
        device=device,
        dtype=torch.int32,
    )

    def _p(t, dtype):
        return make_ptr(dtype, t.data_ptr(), AddressSpace.gmem, assumed_align=16)

    def _run(q_tile: int, n_ctas: int):
        kernel = MultiQueryFusedMXFP4(heads=heads, page_size=page_size, ctas=n_ctas, q_tile=q_tile)
        shapes = multiquery_scratch_shapes(M, n_ctas)
        out_idx = torch.full((M, topk), -1, device=device, dtype=torch.int32)
        out_val = torch.empty((M, topk), device=device, dtype=torch.float32)
        pi = torch.empty(shapes["partial_indices"][1], dtype=shapes["partial_indices"][0], device=device)
        pv = torch.empty(shapes["partial_values"][1], dtype=shapes["partial_values"][0], device=device)
        pc = torch.empty(shapes["partial_counts"][1], dtype=shapes["partial_counts"][0], device=device)
        ms = torch.zeros(shapes["merge_state"][1], dtype=shapes["merge_state"][0], device=device)
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        kernel.local(
            _p(q, Uint8),
            _p(qs, Uint8),
            _p(w, BFloat16),
            _p(k_cache, Uint8),
            _p(pt, Int32),
            _p(qsl, Int32),
            _p(lengths, Int32),
            _p(active, Int32),
            _p(out_idx, Int32),
            _p(out_val, Float32),
            _p(pi, Int32),
            _p(pv, Uint16),
            _p(pc, Int32),
            _p(ms, Int32),
            Int32(M),
            Int32(ctx_pages * page_size),
            Int32(ctx_pages),
            Int64(pt.stride(0)),
            Int64(k_cache.stride(0)),
            Int64(k_cache.shape[0]),
            Int32(2),
            Int32(B),
            stream,
        )
        if n_ctas > 1:
            kernel.merge(
                _p(out_idx, Int32),
                _p(out_val, Float32),
                _p(pi, Int32),
                _p(pv, Uint16),
                _p(pc, Int32),
                Int32(M),
                stream,
            )
        return out_idx, out_val

    ref_idx, ref_val = _run(q_tile=2, n_ctas=1)
    got_idx, got_val = _run(q_tile=6, n_ctas=ctas)
    torch.cuda.synchronize()
    assert torch.equal(
        got_val.sort(dim=1, descending=True).values,
        ref_val.sort(dim=1, descending=True).values,
    )
    assert torch.all(got_idx[:, 1:] > got_idx[:, :-1])


@torch.inference_mode()
def test_multiquery_hierarchical_actual_q_tail_gpu():
    device = require_b12x()
    import cuda.bindings.driver as cuda
    from cutlass import BFloat16, Float32, Int32, Int64, Uint16, Uint8
    from cutlass.cute import AddressSpace
    from cutlass.cute.runtime import make_ptr
    from b12x.attention.dsa_indexer.hierarchical_fused import (
        MultiQueryHierarchicalMXFP4,
        multiquery_hierarchical_scratch_shapes,
    )

    torch.manual_seed(37)
    heads, page_size, topk = 32, 128, 512
    # Tail CTA has actual_q = 2 (< q_tile=11)
    M = 24
    ctx_pages = 16
    extent = ctx_pages * page_size

    q = torch.randint(0, 256, (M, heads, 64), device=device, dtype=torch.uint8)
    qs = torch.full((M, heads, 4), 127, device=device, dtype=torch.uint8)
    w = (torch.rand((M, heads), device=device, dtype=torch.float32) * 0.5 + 0.1).to(torch.bfloat16)
    k_cache = torch.randint(0, 256, (ctx_pages, page_size * 68), device=device, dtype=torch.uint8)
    k_cache[:, page_size * 64 :] = 127
    pt = torch.arange(ctx_pages, device=device, dtype=torch.int32).unsqueeze(0).contiguous()
    lengths = torch.full((M,), extent, device=device, dtype=torch.int32)
    active = torch.tensor([extent], device=device, dtype=torch.int32)
    qsl = torch.tensor([0, M], device=device, dtype=torch.int32)

    def _p(t, dtype):
        return make_ptr(dtype, t.data_ptr(), AddressSpace.gmem, assumed_align=16)

    def _run(q_tile: int, ctas: int):
        num_blocks = (extent + 7) // 8
        shapes = multiquery_hierarchical_scratch_shapes(M, ctas, num_blocks)
        bv_width = shapes["block_values_u16"][1][1]
        out_idx = torch.full((M, topk), -1, device=device, dtype=torch.int32)
        out_val = torch.empty((M, topk), device=device, dtype=torch.float32)
        pi = torch.empty(shapes["partial_indices"][1], dtype=shapes["partial_indices"][0], device=device)
        pv = torch.empty(shapes["partial_values"][1], dtype=shapes["partial_values"][0], device=device)
        pc = torch.empty(shapes["partial_counts"][1], dtype=shapes["partial_counts"][0], device=device)
        bvals = torch.zeros(shapes["block_values_u16"][1], dtype=shapes["block_values_u16"][0], device=device)
        st = torch.zeros(shapes["state"][1], dtype=shapes["state"][0], device=device)
        cand_out = torch.full((M, 16384), -1, device=device, dtype=torch.int32)
        cand_lens = torch.zeros((M,), device=device, dtype=torch.int32)
        kernel = MultiQueryHierarchicalMXFP4(heads=heads, page_size=page_size, ctas=ctas, q_tile=q_tile)
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        kernel.local(
            _p(q, Uint8),
            _p(qs, Uint8),
            _p(w, BFloat16),
            _p(k_cache, Uint8),
            _p(pt, Int32),
            _p(qsl, Int32),
            _p(lengths, Int32),
            _p(active, Int32),
            _p(out_idx, Int32),
            _p(out_val, Float32),
            _p(pi, Int32),
            _p(pv, Uint16),
            _p(pc, Int32),
            _p(bvals, Uint16),
            _p(st, Int32),
            Int32(M),
            Int32(extent),
            Int32(ctx_pages),
            Int64(0),
            Int64(k_cache.stride(0)),
            Int64(k_cache.shape[0]),
            Int64(bv_width),
            Int32(0),
            Int32(1),
            stream,
        )
        kernel.merge_expand(
            _p(lengths, Int32),
            _p(active, Int32),
            _p(out_idx, Int32),
            _p(out_val, Float32),
            _p(pi, Int32),
            _p(pv, Uint16),
            _p(pc, Int32),
            _p(bvals, Uint16),
            _p(cand_out, Int32),
            _p(cand_lens, Int32),
            Int32(M),
            Int32(extent),
            Int64(bv_width),
            stream,
        )
        return out_idx, out_val, cand_out, cand_lens

    r_idx, r_val, r_cand, r_clen = _run(q_tile=2, ctas=1)
    g_idx, g_val, g_cand, g_clen = _run(q_tile=11, ctas=3)
    torch.cuda.synchronize()
    assert torch.equal(
        g_val.sort(dim=1, descending=True).values,
        r_val.sort(dim=1, descending=True).values,
    )
    assert torch.equal(g_clen, r_clen)
    assert torch.equal(g_cand, r_cand)


@torch.inference_mode()
def test_split_lagged_pdl_and_bf16_tc_gemv_cs_gpu():
    device = require_b12x()
    from b12x.gemm.bf16_gemv import _tensor_core as bf16_tc
    from b12x.norm.mhc._split_lagged import compile_readonly_fn_sinkhorn

    torch.manual_seed(41)
    # 1. BF16 TC-GEMV with .cs weight loads + producer PDL
    M, K, N = 8, 5120, 64
    x = (torch.randn((M, K), device=device, dtype=torch.bfloat16) * 0.2).contiguous()
    w = (torch.randn((N, K), device=device, dtype=torch.bfloat16) * 0.2).contiguous()
    out = torch.empty((M, N), device=device, dtype=torch.bfloat16)
    scratch = torch.zeros(bf16_tc.tc_splitk_workspace_bytes(M, N, 4), device=device, dtype=torch.uint8)
    run_gemv = bf16_tc._compile_tc_projection_cached(
        0, M, 4, N, K, "bfloat16", False, True, False
    )
    run_gemv(x, w, out, scratch=scratch)
    torch.cuda.synchronize()
    torch.testing.assert_close(out.float(), x.float() @ w.float().T, atol=5e-2, rtol=1e-2)

    # 2. Split-lagged mHC ReadOnlyFnPartial + _SplitFinalize with SM120 PDL
    hidden = 5120
    run_split = compile_readonly_fn_sinkhorn(0, hidden, 1e-6, 1e-6, 20)
    for tokens in (4, 32):
        res = (torch.randn((tokens, 4, hidden), device=device, dtype=torch.bfloat16) * 0.2).contiguous()
        fn = (torch.randn((24, 4 * hidden), device=device, dtype=torch.float32) * 0.05).contiguous()
        scale = torch.ones((24,), device=device, dtype=torch.float32)
        bias = torch.zeros((24,), device=device, dtype=torch.float32)
        partials = torch.empty((tokens, hidden // 32, 28), device=device, dtype=torch.float32)
        pre = torch.empty((tokens, 4), device=device, dtype=torch.float32)
        post = torch.empty((tokens, 4), device=device, dtype=torch.float32)
        comb = torch.empty((tokens, 4, 4), device=device, dtype=torch.float32)
        run_split(res, fn, scale, bias, partials, pre, post, comb)
        torch.cuda.synchronize()
        assert torch.isfinite(pre).all() and torch.isfinite(post).all() and torch.isfinite(comb).all()
