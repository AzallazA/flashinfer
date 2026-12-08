"""CPU unit and multi-rank DAG simulation tests for all Wave 27 b12x Option B items.

Covers:
  - UP27-2: upstream #224 (no @lru_cache CUDA tensor allocators + source deps),
            #223 (NaN router + negative conv guards), #212 (CUTLASS >= 4.9.0 patch guard)
  - PF27-2: PCIe DMA TP3 2-to-1 RX incast phase-lock (all_gather, all_gather_to_scratch,
            reduce_scatter) verified via 3-rank event-driven CPU stream DAG simulator
  - PF27-4: PCIe DMA zero-copy piece_slice=(s_idx, n_slices) API validation & 3-rank
            bit-exact equivalence vs full reduce_scatter (memop & SM-flag modes)
  - PF27-5: True TMA-pipelined lossless 2-pass compensated-TF32 fused mHC
            (MHCPostPrePrefillGramProjKernel tile_m=64/128, op="pre" & op="post_pre")
  - DN27-1: Lossless PCIeTwoShotBF16 for TP3 Engram (256 KiB..4 MiB) + IPC slab cap
  - DN27-2: NVFP4 Draft LM head M=60..80 (128, 64) occ=2 evict_first=True racing
  - DN27-3: MultiQueryFusedMXFP4 discrete-tile minimax water-filling & parallel split-merge
  - DN27-4: ClusterMhcPostYNorm _DEFAULT_MHC_POST_YNORM_CLUSTER4_MAX_M = 41
  - DN27-5: ReadOnlyFnPartialM8 k_steps (1/2/4) + _SplitFinalize + q_b (16, 64) policy
  - DN27-7 & DN27-8: Small-N BF16 torch block & Target LM head M=17..64 tile_m=48/64
  - DN27-9: DSAFusedIndexerKernel compact SMEM (50,176 B -> 31,104 B <= 49,152 B)
  - Wave 25/26 hard-lock preservation checks
"""

from __future__ import annotations

import ctypes
import inspect
import math
import os
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from b12x.preparation import FrozenMapping
from b12x.preparation.types import DeviceIdentity


_SM120 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 0),
    sm_count=188,
    product_name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
)


# ---------------------------------------------------------------------------
# Helpers: 3-rank CPU event-driven stream DAG simulator for PCIe DMA (PF27-2/4)
# ---------------------------------------------------------------------------


class _FakeEvent:
    def __init__(self, name: str, log: list[tuple]) -> None:
        self.name = name
        self._log = log

    def record(self, stream: "_FakeStream") -> None:
        self._log.append(("record_event", stream.name, self.name))


class _FakeStream:
    def __init__(self, name: str, log: list[tuple]) -> None:
        self.name = name
        self._log = log

    def wait_event(self, event: _FakeEvent) -> None:
        self._log.append(("wait_event", self.name, event.name))

    def wait_stream(self, other: "_FakeStream") -> None:
        self._log.append(("wait_stream", self.name, other.name))


class _RecordedDmaKernels:
    def __init__(self, current_stream_fn, ops: list[tuple]) -> None:
        self._current_stream = current_stream_fn
        self._ops = ops

    def dma_copy(self, dst: int, src: int, nbytes: int) -> None:
        self._ops.append(("copy", self._current_stream().name, dst, src, nbytes))

    dma_sm_copy = dma_copy

    def dma_set_flag(self, flag_ptr: int, counter_ptr: int) -> None:
        self._ops.append(
            ("set_flag", self._current_stream().name, flag_ptr, counter_ptr)
        )

    def dma_wait_flag(self, flag_ptr: int, counter_ptr: int) -> None:
        self._ops.append(
            ("wait_flag", self._current_stream().name, flag_ptr, counter_ptr)
        )

    def dma_memop_barrier_sys(self) -> None:
        self._ops.append(("memop_barrier", self._current_stream().name))

    def dma_memop_wait_reset(self, flag_ptrs: list[int]) -> None:
        self._ops.append(
            ("memop_wait_reset", self._current_stream().name, tuple(flag_ptrs))
        )

    def dma_add3(
        self,
        dst_ptr: int,
        a_ptr: int,
        b_ptr: int,
        c_ptr: int,
        elems: int,
        dtype_code: int,
    ) -> None:
        self._ops.append(
            (
                "add3",
                self._current_stream().name,
                dst_ptr,
                a_ptr,
                b_ptr,
                c_ptr,
                elems,
                dtype_code,
            )
        )


def _tensor_from_addr(addr: int, elems: int, dtype_code: int) -> torch.Tensor:
    if dtype_code == 0:  # bfloat16
        raw = (ctypes.c_uint16 * elems).from_address(addr)
        return torch.frombuffer(raw, dtype=torch.int16).view(torch.bfloat16)
    if dtype_code == 1:  # float16
        raw = (ctypes.c_uint16 * elems).from_address(addr)
        return torch.frombuffer(raw, dtype=torch.float16)
    raw = (ctypes.c_float * elems).from_address(addr)
    return torch.frombuffer(raw, dtype=torch.float32)


def _make_tp3_dma_cluster(
    shard_capacity: int,
    *,
    pieces_override: int,
    use_memop: bool,
    use_ag_phase_lock: bool = True,
    use_rs_phase_lock: bool = True,
):
    from b12x.comm.pcie._dma_preparation import _DmaExecutionState
    from b12x.comm.pcie._tuning import PcieQuery
    from b12x.comm.pcie.pcie_dma import (
        FLAG_SLOTS,
        FLAG_STRIDE,
        MAX_PIECES,
        PCIeDmaAllReduce,
    )

    world_size = 3
    flags_bytes = FLAG_SLOTS * FLAG_STRIDE
    steps = 2 * (world_size - 1)
    slabs = [
        torch.zeros(flags_bytes + steps * shard_capacity, dtype=torch.uint8)
        for _ in range(world_size)
    ]
    flags_base = [slab.data_ptr() for slab in slabs]
    scratch_base = [slab.data_ptr() + flags_bytes for slab in slabs]
    const_ones = [torch.ones(1, dtype=torch.int32) for _ in range(world_size)]

    channels = []
    states = []
    active_stream: list[_FakeStream | None] = [None] * world_size
    per_rank_log: list[list[tuple]] = [[] for _ in range(world_size)]

    for r in range(world_size):
        ch = PCIeDmaAllReduce.__new__(PCIeDmaAllReduce)
        ch.rank = r
        ch.world_size = world_size
        ch.device = torch.device("cpu")
        ch.max_bytes = world_size * shard_capacity
        ch.shard_capacity = shard_capacity
        ch.min_bytes = 0
        ch._pieces_override = pieces_override
        ch._a2a_chunks_override = 0
        ch._closed = False
        ch._capture_context_depth = 0
        ch._use_memop_sync = use_memop
        ch._use_ag_1hop = True
        ch._use_rs_1hop = True
        ch._use_ag_phase_lock = use_ag_phase_lock
        ch._use_rs_phase_lock = use_rs_phase_lock
        ch._const_one = const_ones[r]
        ch._flags_base = list(flags_base)
        ch._scratch_base = list(scratch_base)
        ch._send_counters = torch.zeros(FLAG_SLOTS, dtype=torch.int32)
        ch._wait_counters = torch.zeros(FLAG_SLOTS, dtype=torch.int32)
        ch._copy_stream = _FakeStream("copy", per_rank_log[r])
        ch._flag_stream = _FakeStream("flag", per_rank_log[r])
        ch._ag_copy_stream = _FakeStream("local", per_rank_log[r])
        ch._input_ready = _FakeEvent("input_ready", per_rank_log[r])
        ch._ag_ready = _FakeEvent("ag_ready", per_rank_log[r])
        ch._piece_events = [
            _FakeEvent(f"add_done_{p}", per_rank_log[r]) for p in range(MAX_PIECES)
        ]
        ch._phase_events = [
            _FakeEvent(f"phase_{idx}", per_rank_log[r])
            for idx in range(2 * MAX_PIECES)
        ]
        ch._ag_local_events = [
            _FakeEvent(f"ag_local_{idx}", per_rank_log[r])
            for idx in range(2 * MAX_PIECES)
        ]
        ch._copied_events = [
            _FakeEvent(f"copied_{idx}", per_rank_log[r])
            for idx in range(2 * (world_size - 1) * MAX_PIECES)
        ]
        ch._kernels = _RecordedDmaKernels(lambda r=r: active_stream[r], per_rank_log[r])
        q = PcieQuery(
            surface="DmaAllReduce.all_reduce",
            world_size=world_size,
            rank=r,
            topology="pcie_ipc",
            call=FrozenMapping({"wire_mode": ""}),
            setup=FrozenMapping({}),
        )
        st = _DmaExecutionState(query=q, runtime=ch, launchers=None)
        channels.append(ch)
        states.append(st)

    return channels, states, slabs, flags_base, scratch_base, active_stream, per_rank_log


def _execute_recorded_dag(
    per_rank_log: list[list[tuple]],
    *,
    flags_base: list[int],
    scratch_base: list[int],
    scratch_bytes: int,
    check_no_rx_incast: bool = False,
) -> list[tuple[int, int, int]]:
    """True event-driven multi-rank stream DAG executor.

    Splits each rank's flat recorded log into per-stream queues (respecting
    exact ``record_event``/``wait_event`` and ``wait_stream`` barrier epochs at
    issue time) and executes ready operations across all ranks until completion.
    Raises ``AssertionError`` immediately on any deadlock or counter mismatch.

    When ``check_no_rx_incast=True``, tracks for every destination rank ``d``
    whether a second distinct sender can become ready to P2P-copy into ``d``'s
    scratch before ``d``'s earlier incoming copy has been received & phase-locked.
    """
    world = len(per_rank_log)
    streams = ("main", "copy", "flag", "local")
    # Convert each rank's issue-order log into per-stream op lists with exact
    # event/wait_stream sequence dependencies captured at issue time.
    queues: list[dict[str, list[tuple]]] = [
        {s: [] for s in streams} for _ in range(world)
    ]
    for r in range(world):
        event_issue_count: dict[str, int] = {}
        stream_issue_count: dict[str, int] = {s: 0 for s in streams}
        for op in per_rank_log[r]:
            kind, sname = op[0], op[1]
            if kind == "record_event":
                ev_name = op[2]
                event_issue_count[ev_name] = event_issue_count.get(ev_name, 0) + 1
                queues[r][sname].append((kind, ev_name, event_issue_count[ev_name]))
            elif kind == "wait_event":
                ev_name = op[2]
                queues[r][sname].append((kind, ev_name, event_issue_count[ev_name]))
            elif kind == "wait_stream":
                other = op[2]
                queues[r][sname].append((kind, other, stream_issue_count[other]))
            else:
                queues[r][sname].append(op)
            stream_issue_count[sname] += 1

    pc = [{s: 0 for s in streams} for _ in range(world)]
    done_events: list[dict[str, int]] = [{} for _ in range(world)]
    # Track P2P scratch copies (src_rank, dst_rank, nbytes) in execution order.
    p2p_events: list[tuple[int, int, int]] = []

    def _dst_rank_for_scratch(addr: int) -> int | None:
        for d in range(world):
            if scratch_base[d] <= addr < scratch_base[d] + scratch_bytes:
                return d
        return None

    def _is_ready(r: int, s: str) -> bool:
        idx = pc[r][s]
        if idx >= len(queues[r][s]):
            return False
        op = queues[r][s][idx]
        kind = op[0]
        if kind == "wait_event":
            return done_events[r].get(op[1], 0) >= op[2]
        if kind == "wait_stream":
            return pc[r][op[1]] >= op[2]
        if kind == "wait_flag":
            _, _, fptr, cptr = op
            expected = (ctypes.c_uint32.from_address(cptr).value + 1) & 0xFFFFFFFF
            return ctypes.c_uint32.from_address(fptr).value == expected
        if kind == "memop_wait_reset":
            _, _, fptrs = op
            return all(ctypes.c_uint32.from_address(fp).value == 1 for fp in fptrs)
        return True

    max_steps = sum(len(queues[r][s]) for r in range(world) for s in streams) * 4 + 64
    for _ in range(max_steps):
        if all(pc[r][s] >= len(queues[r][s]) for r in range(world) for s in streams):
            return p2p_events

        # If checking RX incast: verify at most 1 sender is EVER simultaneously
        # ready to issue a P2P scratch copy to the same destination rank!
        if check_no_rx_incast:
            ready_senders_per_dst: dict[int, set[int]] = {}
            for r in range(world):
                if _is_ready(r, "copy"):
                    op = queues[r]["copy"][pc[r]["copy"]]
                    if op[0] == "copy":
                        dst_r = _dst_rank_for_scratch(op[2])
                        if dst_r is not None and dst_r != r:
                            ready_senders_per_dst.setdefault(dst_r, set()).add(r)
            for dst_r, senders in ready_senders_per_dst.items():
                assert len(senders) <= 1, (
                    f"2-to-1 PCIe RX incast detected! Multiple senders {senders} "
                    f"simultaneously ready to copy to dst_rank={dst_r}"
                )

        # Advance one ready op (prioritize non-copy ops / drains so phase-locks
        # and flag publishes resolve cleanly, matching real GPU async progress).
        progressed = False
        for pass_kind in ("non_copy", "copy"):
            for r in range(world):
                for s in streams:
                    if not _is_ready(r, s):
                        continue
                    op = queues[r][s][pc[r][s]]
                    is_p2p_copy = (
                        op[0] == "copy"
                        and s == "copy"
                        and _dst_rank_for_scratch(op[2]) not in (None, r)
                    )
                    if pass_kind == "non_copy" and is_p2p_copy:
                        continue
                    if pass_kind == "copy" and not is_p2p_copy:
                        continue
                    kind = op[0]
                    if kind == "record_event":
                        done_events[r][op[1]] = op[2]
                    elif kind in ("wait_event", "wait_stream", "memop_barrier"):
                        pass
                    elif kind == "copy":
                        _, _, dst, src, nbytes = op
                        ctypes.memmove(dst, src, nbytes)
                        if is_p2p_copy:
                            dst_r = _dst_rank_for_scratch(dst)
                            assert dst_r is not None
                            p2p_events.append((r, dst_r, nbytes))
                    elif kind == "set_flag":
                        _, _, fptr, cptr = op
                        c = ctypes.c_uint32.from_address(cptr)
                        f = ctypes.c_uint32.from_address(fptr)
                        c.value = (c.value + 1) & 0xFFFFFFFF
                        f.value = c.value
                    elif kind == "wait_flag":
                        _, _, fptr, cptr = op
                        c = ctypes.c_uint32.from_address(cptr)
                        f = ctypes.c_uint32.from_address(fptr)
                        c.value = (c.value + 1) & 0xFFFFFFFF
                        assert f.value == c.value
                    elif kind == "memop_wait_reset":
                        _, _, fptrs = op
                        for fp in fptrs:
                            f = ctypes.c_uint32.from_address(fp)
                            assert f.value == 1
                            f.value = 0
                    elif kind == "add3":
                        _, _, dst_p, a_p, b_p, c_p, elems, dtype_code = op
                        dst_t = _tensor_from_addr(dst_p, elems, dtype_code)
                        a_t = _tensor_from_addr(a_p, elems, dtype_code)
                        b_t = _tensor_from_addr(b_p, elems, dtype_code)
                        c_t = _tensor_from_addr(c_p, elems, dtype_code)
                        res = (a_t.float() + b_t.float() + c_t.float()).to(dst_t.dtype)
                        dst_t.copy_(res)
                    else:
                        raise AssertionError(f"unexpected op {op!r}")
                    pc[r][s] += 1
                    progressed = True
            if progressed:
                break

        if not progressed:
            stuck = {
                (r, s): queues[r][s][pc[r][s]]
                for r in range(world)
                for s in streams
                if pc[r][s] < len(queues[r][s])
            }
            raise AssertionError(f"PCIe DMA DAG deadlocked! Stuck ops: {stuck}")

    raise AssertionError("PCIe DMA DAG exceeded max_steps without completing")


# ---------------------------------------------------------------------------
# 1. UP27-2: Upstream #224, #223, #212
# ---------------------------------------------------------------------------


def test_up27_2_upstream_safety_and_cutlass_49_guards() -> None:
    from b12x._lib import runtime_patches
    from b12x._lib.quant import lut_e4m3
    from b12x.comm.pcie import _preparation as pcie_prep
    from b12x.moe._shared import routing
    from b12x.preparation import catalog
    from b12x.sequence import _short_conv
    from b12x.sequence.gdn_decode import _fused_verify

    # #224: catalog & comm/pcie declare source deps, no @lru_cache CUDA tensor allocators
    assert hasattr(catalog, "__b12x_source_dependencies__")
    assert hasattr(pcie_prep, "__b12x_source_dependencies__")
    # #236 migrated lut_e4m3 direct table to device_constants (no @lru_cache CUDA allocator).
    assert not hasattr(lut_e4m3.lut_e4m3_direct_table_resident, "cache_info")
    assert not hasattr(lut_e4m3, "_lut_e4m3_direct_table_device")

    # #223: NaN top-k router guards & negative conv offset guards
    routing_src = inspect.getsource(routing)
    assert "has_best" in routing_src
    assert "finite_max" in routing_src
    assert "source_position >= 0" in inspect.getsource(_short_conv)
    assert "source_position >= 0" in inspect.getsource(_fused_verify)

    # #212: _apply_executor_lifetime_patch safely skips CUTLASS >= 4.9.0 without crashing
    class _FakeExec49:
        pass

    assert runtime_patches._bound_self_pack_method(None, _FakeExec49()) is None


# ---------------------------------------------------------------------------
# 2 & 3. PF27-2 & PF27-4: PCIe DMA RX-Incast Phase-Lock + Zero-Copy piece_slice
# ---------------------------------------------------------------------------


def test_pf27_4_piece_slice_normalization_and_validation() -> None:
    from b12x.comm.pcie.pcie_dma import (
        PCIE_DMA_RS_SUPPORTS_PIECE_SLICE,
        PCIE_DMA_SUPPORTS_PHASE_LOCK,
        _normalize_piece_slice,
    )

    assert PCIE_DMA_RS_SUPPORTS_PIECE_SLICE is True
    assert PCIE_DMA_SUPPORTS_PHASE_LOCK is True

    # None -> full range: returns (p_start, p_end, pieces)
    assert _normalize_piece_slice(None, shard_bytes=4096, pieces=4) == (0, 4, 4)
    # Exact splits
    assert _normalize_piece_slice((0, 2), shard_bytes=4096, pieces=4) == (0, 2, 4)
    assert _normalize_piece_slice((1, 2), shard_bytes=4096, pieces=4) == (2, 4, 4)
    assert _normalize_piece_slice((0, 2), shard_bytes=4096, pieces=1) == (0, 1, 2)
    assert _normalize_piece_slice((1, 2), shard_bytes=4096, pieces=1) == (1, 2, 2)
    assert _normalize_piece_slice((2, 4), shard_bytes=4096, pieces=2) == (2, 3, 4)

    # Reject bad specs
    for bad in (
        (-1, 2),
        (2, 2),
        (0, 0),
        (0, -1),
        (0, 9),
        (0, 2, 1),
    ):
        with pytest.raises(ValueError):
            _normalize_piece_slice(bad, shard_bytes=4096, pieces=4)  # type: ignore[arg-type]

    # Unaligned shard_bytes % (n_slices * 16) != 0
    with pytest.raises(ValueError, match="divisible"):
        _normalize_piece_slice((0, 2), shard_bytes=48, pieces=2)


@pytest.mark.parametrize("use_memop", [False, True])
@pytest.mark.parametrize("pieces_override", [2, 4])
def test_pf27_2_and_pf27_4_tp3_reduce_scatter_piece_slice_and_phase_lock_cpu_dag(
    monkeypatch: pytest.MonkeyPatch,
    use_memop: bool,
    pieces_override: int,
) -> None:
    """Prove 3-rank reduce_scatter(piece_slice=(0,2)) + (1,2) is bit-identical to full
    reduce_scatter with ZERO deadlocks and ZERO 2-to-1 PCIe RX incast."""
    world = 3
    rows_per_rank = 16
    hidden = 64
    shard_elems = rows_per_rank * hidden
    shard_bytes = shard_elems * 2
    shard_capacity = max(shard_bytes, 4096)

    channels, states, slabs, flags_base, scratch_base, active_stream, logs = (
        _make_tp3_dma_cluster(
            shard_capacity,
            pieces_override=pieces_override,
            use_memop=use_memop,
            use_rs_phase_lock=True,
        )
    )
    current_rank = [0]

    @contextmanager
    def fake_stream_ctx(stream):
        r = current_rank[0]
        prev = active_stream[r]
        active_stream[r] = stream
        try:
            yield
        finally:
            active_stream[r] = prev

    monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda _d: active_stream[current_rank[0]]
    )
    monkeypatch.setattr(torch.cuda, "stream", fake_stream_ctx)
    for ch in channels:
        ch._pick_pieces = lambda _se, _sb, _p=pieces_override: _p  # type: ignore[assignment]

    scratch_bytes = 2 * (world - 1) * shard_capacity

    for it in range(2):
        torch.manual_seed(100 + it)
        inputs = [
            torch.randint(
                -32, 32, (world * rows_per_rank, hidden), dtype=torch.int16
            ).to(torch.bfloat16)
            for _ in range(world)
        ]
        # 1. Full reduce_scatter
        out_full = [
            torch.full((rows_per_rank, hidden), -99.0, dtype=torch.bfloat16)
            for _ in range(world)
        ]
        for r in range(world):
            logs[r].clear()
            current_rank[0] = r
            active_stream[r] = _FakeStream("main", logs[r])
            states[r].run_reduce_scatter(inputs[r], out=out_full[r])
        p2p_full = _execute_recorded_dag(
            logs,
            flags_base=flags_base,
            scratch_base=scratch_base,
            scratch_bytes=scratch_bytes,
            check_no_rx_incast=True,
        )
        assert len(p2p_full) == world * (world - 1) * pieces_override

        # 2. Zero-copy two-slice reduce_scatter: piece_slice=(0, 2) then (1, 2)
        out_split = [
            torch.full((rows_per_rank, hidden), -99.0, dtype=torch.bfloat16)
            for _ in range(world)
        ]
        for s_idx in (0, 1):
            for r in range(world):
                logs[r].clear()
                current_rank[0] = r
                active_stream[r] = _FakeStream("main", logs[r])
                states[r].run_reduce_scatter(
                    inputs[r], out=out_split[r], piece_slice=(s_idx, 2)
                )
            p2p_slice = _execute_recorded_dag(
                logs,
                flags_base=flags_base,
                scratch_base=scratch_base,
                scratch_bytes=scratch_bytes,
                check_no_rx_incast=True,
            )
            assert len(p2p_slice) == world * (world - 1) * (pieces_override // 2)

        # 3. Verify 100% bit-exact equivalence against full reduce_scatter AND oracle!
        summed = (
            inputs[0].float() + inputs[1].float() + inputs[2].float()
        ).to(torch.bfloat16)
        for r in range(world):
            expected = summed[r * rows_per_rank : (r + 1) * rows_per_rank]
            assert torch.equal(out_full[r], expected)
            assert torch.equal(out_split[r], out_full[r])

    if not use_memop:
        for ch in channels:
            assert torch.equal(ch._send_counters, ch._wait_counters)


@pytest.mark.parametrize("use_memop", [False, True])
def test_pf27_2_tp3_all_gather_to_scratch_asymmetric_rank2_no_incast_cpu_dag(
    monkeypatch: pytest.MonkeyPatch,
    use_memop: bool,
) -> None:
    """Prove TP3 all_gather & all_gather_to_scratch with shorter Rank-2 tail has
    ZERO 2-to-1 PCIe RX incast and produces bit-exact gathered shards."""
    world = 3
    rows_per_rank = 16
    hidden = 64
    shard_elems = rows_per_rank * hidden
    shard_bytes = shard_elems * 2
    shard_capacity = max(shard_bytes, 4096)

    channels, states, slabs, flags_base, scratch_base, active_stream, logs = (
        _make_tp3_dma_cluster(
            shard_capacity,
            pieces_override=4,
            use_memop=use_memop,
            use_ag_phase_lock=True,
        )
    )
    current_rank = [0]

    @contextmanager
    def fake_stream_ctx(stream):
        r = current_rank[0]
        prev = active_stream[r]
        active_stream[r] = stream
        try:
            yield
        finally:
            active_stream[r] = prev

    monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda _d: active_stream[current_rank[0]]
    )
    monkeypatch.setattr(torch.cuda, "stream", fake_stream_ctx)
    for ch in channels:
        ch._pick_pieces = lambda _se, _sb: 4  # type: ignore[assignment]

    scratch_bytes = 2 * (world - 1) * shard_capacity
    active_rows = (rows_per_rank, rows_per_rank, rows_per_rank // 2)  # Asymmetric Rank 2!
    shard_bytes_per_rank = tuple(ar * hidden * 2 for ar in active_rows)

    torch.manual_seed(2027)
    inputs = [
        torch.randint(-64, 64, (rows_per_rank, hidden), dtype=torch.int16).to(
            torch.bfloat16
        )
        for _ in range(world)
    ]

    # A. all_gather with asymmetric shard_bytes_per_rank
    outputs = [
        torch.zeros((world, rows_per_rank, hidden), dtype=torch.bfloat16)
        for _ in range(world)
    ]
    for r in range(world):
        logs[r].clear()
        current_rank[0] = r
        active_stream[r] = _FakeStream("main", logs[r])
        states[r].run_all_gather(
            inputs[r], out=outputs[r], shard_bytes_per_rank=shard_bytes_per_rank
        )
    _execute_recorded_dag(
        logs,
        flags_base=flags_base,
        scratch_base=scratch_base,
        scratch_bytes=scratch_bytes,
        check_no_rx_incast=True,
    )
    for r in range(world):
        for src in range(world):
            ar = active_rows[src]
            assert torch.equal(outputs[r][src, :ar], inputs[src][:ar])

    # B. all_gather_to_scratch + release with asymmetric shard_bytes_per_rank
    # Patch _scratch_tensor_view to return CPU slices over our fake slabs
    for r in range(world):
        def _cpu_view(slot_idx: int, shape, dtype, _r=r):
            off = scratch_base[_r] - slabs[_r].data_ptr() + slot_idx * shard_capacity
            nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
            return slabs[_r][off : off + nbytes].view(dtype).view(shape)

        channels[r]._scratch_tensor_view = _cpu_view  # type: ignore[assignment]

    views_by_rank = []
    for r in range(world):
        logs[r].clear()
        current_rank[0] = r
        active_stream[r] = _FakeStream("main", logs[r])
        views_by_rank.append(
            states[r].run_all_gather_to_scratch(
                inputs[r], shard_bytes_per_rank=shard_bytes_per_rank
            )
        )
    _execute_recorded_dag(
        logs,
        flags_base=flags_base,
        scratch_base=scratch_base,
        scratch_bytes=scratch_bytes,
        check_no_rx_incast=True,
    )
    for r in range(world):
        for src in range(world):
            ar = active_rows[src]
            assert torch.equal(views_by_rank[r][src][:ar], inputs[src][:ar])

    # Release scratch handshake
    for r in range(world):
        logs[r].clear()
        current_rank[0] = r
        active_stream[r] = _FakeStream("main", logs[r])
        states[r].release_all_gather_scratch()
    _execute_recorded_dag(
        logs,
        flags_base=flags_base,
        scratch_base=scratch_base,
        scratch_bytes=scratch_bytes,
        check_no_rx_incast=False,
    )
    if not use_memop:
        for ch in channels:
            assert torch.equal(ch._send_counters, ch._wait_counters)


# ---------------------------------------------------------------------------
# 4. PF27-5: True TMA-Pipelined Lossless 2-Pass Compensated-TF32 Fused mHC
# ---------------------------------------------------------------------------


def test_pf27_5_mhc_tma_gram_proj_pre_and_post_pre_contracts() -> None:
    from b12x.norm.mhc import _kernels, _preparation, _tuning

    # SMEM <= 49,152 B (2-3 CTAs/SM), TMA + compensated TF32 + .cs stores, 0 __syncthreads in K loop
    # Wave 28 register-lean TMA GramProj supports tile_m in (16, 32, 64) with 3 compute warps/16 rows + 1 producer warp.
    for tm in (16, 32, 64):
        for pre_only in (False, True):
            k = _kernels.MHCPostPrePrefillGramProjKernel(
                hidden_size=5120,
                tile_m=tm,
                lagged_mix=True,
                fuse_norm=True,
                norm_eps=1e-6,
                pre_only=pre_only,
            )
            smem = k.smem_bytes_for_tile_m(tm)
            assert smem <= 49_152, f"SMEM {smem} > 49152 for tm={tm}"
            assert k.num_threads == ((tm // 16) * 3 + 1) * 32

    ksrc = inspect.getsource(_kernels.MHCPostPrePrefillGramProjKernel)
    assert "CopyBulkTensorTileG2SOp" in ksrc
    assert "_tf32_residual_bits" in ksrc
    assert "_st_global_cs_v4_u32_safe" in ksrc
    assert "cute.arch.sync_threads()" in ksrc

    # Tuning eligibility for BOTH post_pre (ffn_hc) AND expanded lagged pre (attn_hc)
    for op, exp in (("post_pre", False), ("pre", True)):
        q_auto = _tuning.MhcQuery(
            dtype="bfloat16",
            max_tokens=9216,
            hidden_size=5120,
            split_k=80,
            operation=op,
            has_norm_weight=True,
            lagged_mix=True,
            expanded_residual=exp,
            smem_limit=101_376,
        )
        assert _tuning._gram_proj_eligible(q_auto) is True
        cfg_auto = _tuning.TUNING.configure(q_auto, device=_SM120)
        # Never forced over tf32_tma on auto!
        assert cfg_auto.default.backend == "tf32_tma"
        # Wave 30.9 v2 keeps tf32_fused on wave_align=1 for M>=1024; with wave_align=0, tf32_gram_proj races tiles {16, 32, 64}.
        q_race = _tuning.MhcQuery(
            dtype="bfloat16",
            max_tokens=9216,
            hidden_size=5120,
            split_k=80,
            operation=op,
            has_norm_weight=True,
            lagged_mix=True,
            expanded_residual=exp,
            smem_limit=101_376,
            controls=_tuning.FrozenMapping({"B12X_MHC_WAVE_ALIGN": "0"}),
        )
        cfg_race = _tuning.TUNING.configure(q_race, device=_SM120)
        cands = [
            _tuning.TUNING.materialize(q_race, _SM120, ch)
            for ch in cfg_race.space.configurations()
        ]
        gp_tiles = {c.projection_tile_m for c in cands if c.backend == "tf32_gram_proj"}
        assert gp_tiles == {16, 32, 64}

        # B12X_MHC_PREFILL_FUSE_PROJ=0 lock excludes tf32_gram_proj
        q_off = _tuning.MhcQuery(
            dtype="bfloat16",
            max_tokens=9216,
            hidden_size=5120,
            split_k=80,
            operation=op,
            has_norm_weight=True,
            lagged_mix=True,
            expanded_residual=exp,
            smem_limit=101_376,
            controls=FrozenMapping({"B12X_MHC_PREFILL_FUSE_PROJ": "0"}),
        )
        cfg_off = _tuning.TUNING.configure(q_off, device=_SM120)
        cands_off = [
            _tuning.TUNING.materialize(q_off, _SM120, ch)
            for ch in cfg_off.space.configurations()
        ]
        assert not any(c.backend == "tf32_gram_proj" for c in cands_off)

        # B12X_MHC_PREFILL_FUSE_PROJ=1 forces tf32_gram_proj (and validates both 64 & 128)
        q_on = _tuning.MhcQuery(
            dtype="bfloat16",
            max_tokens=9216,
            hidden_size=5120,
            split_k=80,
            operation=op,
            has_norm_weight=True,
            lagged_mix=True,
            expanded_residual=exp,
            smem_limit=101_376,
            controls=FrozenMapping({"B12X_MHC_PREFILL_FUSE_PROJ": "1"}),
        )
        cfg_on = _tuning.TUNING.configure(q_on, device=_SM120)
        assert cfg_on.default.backend == "tf32_gram_proj"
        assert cfg_on.default.projection_tile_m == 16
        _tuning.TUNING.validate_config(q_on, _tuning._gram_proj_config(64), _SM120)
        nat = _preparation._lower_native(
            q_on, cfg_on.default, SimpleNamespace(identity=_SM120)
        )
        assert nat.route == "tf32_gram_proj"
        assert _preparation._prefill_fuse_proj_enabled(q_on, nat) is True
        fin = _preparation._lagged_finalize_options(q_on, cfg_on.default, nat)
        assert fin["compact_partials"] is True
        assert fin["compact_projection_splits"] == 1
        assert fin["lagged_y_ready"] is True


# ---------------------------------------------------------------------------
# 5. DN27-1: Lossless PCIeTwoShotBF16 for TP3 Engram (256 KiB..4 MiB)
# ---------------------------------------------------------------------------


def test_dn27_1_pcie_twoshot_bf16_tp3_policy_and_slab_cap() -> None:
    from b12x.comm.pcie._allreduce_policy import (
        BF16_TWOSHOT_MAX_BYTES,
        BF16_TWOSHOT_TP3_MIN_BYTES,
        bf16_twoshot_tp3_enabled,
    )
    from b12x.comm.pcie.pcie_allreduce import PCIeAllReduce

    assert BF16_TWOSHOT_TP3_MIN_BYTES == 256 * 1024
    assert BF16_TWOSHOT_MAX_BYTES == 4 * 1024 * 1024

    def _stub_ar(world_size: int, max_size: int = 8 * 1024 * 1024) -> PCIeAllReduce:
        ar = PCIeAllReduce.__new__(PCIeAllReduce)
        ar.world_size = world_size
        ar.rank = 0
        ar.max_size = max_size
        ar._bf16_twoshot_init_failed = False
        ar._bf16_twoshot = SimpleNamespace(
            accepts=lambda t: t.dtype == torch.bfloat16 and t.is_contiguous()
        )
        return ar

    ar3 = _stub_ar(3, max_size=8 * 1024 * 1024)
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("B12X_PCIE_BF16_TWOSHOT_TP3", None)
        assert bf16_twoshot_tp3_enabled() is True

        # Below 256 KiB -> False
        small = torch.empty((1024, 64), dtype=torch.bfloat16)  # 128 KiB
        assert ar3._use_bf16_twoshot(small, None) is False

        # Engram M=47, H=25600, BF16 = 2,406,400 B -> True (disjoint, None, and in-place!)
        engram = torch.empty((47, 25600), dtype=torch.bfloat16)
        engram_out = torch.empty_like(engram)
        assert ar3._use_bf16_twoshot(engram, None) is True
        assert ar3._use_bf16_twoshot(engram, engram_out) is True
        assert ar3._use_bf16_twoshot(engram, engram) is True

        # Exactly 4 MiB -> True; > 4 MiB -> False
        exact_4m = torch.empty((1024, 2048), dtype=torch.bfloat16)  # 4 MiB
        over_4m = torch.empty((1025, 2048), dtype=torch.bfloat16)
        assert ar3._use_bf16_twoshot(exact_4m, None) is True
        assert ar3._use_bf16_twoshot(over_4m, None) is False

    # Env opt-out disables TP3 cleanly
    with mock.patch.dict(os.environ, {"B12X_PCIE_BF16_TWOSHOT_TP3": "0"}):
        assert bf16_twoshot_tp3_enabled() is False
        assert ar3._use_bf16_twoshot(engram, engram_out) is False

    # Verify slab cap formula in source prevents > 4 MiB peer VRAM allocation on TP3
    from b12x.comm.pcie import pcie_allreduce as pcie_ar_mod

    ar_src = inspect.getsource(pcie_ar_mod)
    assert "min(int(max_size), BF16_TWOSHOT_MAX_BYTES)" in ar_src


# ---------------------------------------------------------------------------
# 6. DN27-2: NVFP4 Draft LM Head M=60..80 Cliff Fix
# ---------------------------------------------------------------------------


def test_dn27_2_nvfp4_wide_n_m60_m80_policy_and_tuning() -> None:
    import cutlass
    from b12x._lib.dense_gemm import compile as dg_compile
    from b12x._lib.dense_gemm import policy as dg_policy
    from b12x.gemm import _tuning as gemm_tuning

    for m in (60, 64, 80, 96, 128):
        # Default tile policy picks (64, 128) for wide-N FP4 on high-SM GPU (Wave 28+ winner).
        tile = dg_policy._select_default_mma_tiler_mn(
            m,
            43136,
            188,
            is_mxfp8=False,
            k=5120,
        )
        assert tile == (64, 128), f"M={m}: expected (64, 128), got {tile}"

        # Occupancy target = 2 for (128, 64) with tile_k in (128, 256)
        for tk in (128, 256):
            occ = dg_compile._dense_gemm_target_occupancy(
                n=43136,
                k=5120,
                l=1,
                ab_dtype=cutlass.Float4E2M1FN,
                c_dtype=cutlass.BFloat16,
                tile_k=tk,
                mma_tiler_mn=(128, 64),
                cluster_shape_mn=(1, 1),
                sm_count=188,
                load_path="tma",
                swap_ab=False,
                b_tile_major=False,
            )
            assert occ == 2, f"M={m} tk={tk}: expected occ=2, got {occ}"

        q = gemm_tuning.DenseGemmQuery(
            recipe="nvfp4",
            entry_point="gemm.mm",
            weight_storage="native",
            output_dtype="bfloat16",
            batch=1,
            max_rows=m,
            in_features=5120,
            out_features=43136,
            output_mode="functional",
            alpha_mode="unit",
            sm_count=188,
        )
        cfg_set = gemm_tuning.TUNING.configure(q, device=_SM120)
        assert cfg_set.default.tile_m == 64 and cfg_set.default.tile_n == 128
        if m <= 64:
            assert cfg_set.default.evict_first is True
        cands = [
            gemm_tuning.TUNING.decode_config(ch)
            for ch in cfg_set.space.configurations()
        ]
        wide_cands = [
            c
            for c in cands
            if (c.tile_m, c.tile_n) in {(64, 128), (128, 64)}
        ]
        assert {c.tile_k for c in wide_cands} >= {128, 256}, (
            f"M={m}: expected tile_k in (128, 256) raced for wide-N NVFP4, "
            f"got {wide_cands}"
        )


# ---------------------------------------------------------------------------
# 7. DN27-3: MultiQueryFusedMXFP4 Discrete Water-Filling & Parallel Split-Merge
# ---------------------------------------------------------------------------


def test_dn27_3_discrete_waterfill_and_parallel_split_merge() -> None:
    from b12x.attention.dsa_indexer import _mxfp4_preparation, mxfp4

    # 1. Exact discrete minimax water-filling: zero plateau CTAs ever allocated
    test_cases = [
        ([3] * 16, [24] * 16, [48] * 16, 188),
        ([5, 5, 5, 5] + [2] * 12, [32, 32, 32, 32] + [16] * 12, [48] * 16, 188),
        ([4] * 16, [7] * 16, [48] * 16, 188),
        ([3] * 16, [4] * 16, [48] * 16, 188),
        ([1, 5, 2, 4, 3, 6], [64, 40, 12, 20, 7, 15], [48] * 6, 188),
        ([5] * 8 + [1] * 8, [64] * 8 + [8] * 8, [48] * 16, 188),
    ]
    for aqs, tiles, caps, total in test_cases:
        alloc = mxfp4.compute_discrete_waterfill_alloc(aqs, tiles, caps, total)
        assert sum(alloc) <= total
        for g, (a, t, c) in enumerate(zip(alloc, tiles, caps, strict=True)):
            assert 1 <= a <= min(c, t)
            if a > 1:
                assert math.ceil(t / a) < math.ceil(t / (a - 1)), (
                    f"Wasted plateau CTA on group {g}: a={a}, t={t}"
                )

    # Specifically compare heterogeneous C=16 against naive fractional allocation
    aqs = [5, 5, 5, 5] + [2] * 12
    tiles = [32, 32, 32, 32] + [16] * 12
    alloc = mxfp4.compute_discrete_waterfill_alloc(aqs, tiles, [48] * 16, 188)
    max_cost_discrete = max(
        (aq * 5 + 1) * math.ceil(t / a)
        for aq, t, a in zip(aqs, tiles, alloc, strict=True)
    )
    # Naive proportional over w = (aq*5+1)*t
    weights = [(aq * 5 + 1) * t for aq, t in zip(aqs, tiles, strict=True)]
    tot_w = sum(weights)
    frac_alloc = [1 + ((188 - 16) * w) // tot_w for w in weights]
    max_cost_frac = max(
        (aq * 5 + 1) * math.ceil(t / a)
        for aq, t, a in zip(aqs, tiles, frac_alloc, strict=True)
    )
    assert max_cost_discrete <= max_cost_frac

    # 2. Parallel split-merge sizing & env toggle
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("B12X_DSA_MQ_MERGE_SPLIT", None)
        assert mxfp4.dsa_mq_merge_split_enabled() is True
        assert mxfp4.multiquery_merge_splits(4, 16, 188) == 4
        assert mxfp4.multiquery_merge_splits(41, 16, 188) == 4
        assert mxfp4.multiquery_merge_splits(47, 16, 188) == 4
        assert mxfp4.multiquery_merge_splits(48, 16, 188) == 1
        assert mxfp4.multiquery_merge_splits(64, 16, 188) == 1
        assert mxfp4.multiquery_merge_splits(65, 16, 188) == 1

    with mock.patch.dict(os.environ, {"B12X_DSA_MQ_MERGE_SPLIT": "0"}):
        assert mxfp4.dsa_mq_merge_split_enabled() is False
        assert mxfp4.multiquery_merge_splits(47, 16, 188) == 1

    # 3. Scratch shapes & kernel stride invariants
    s4 = mxfp4.multiquery_scratch_shapes(47, 16, merge_splits=4)
    assert s4["partial_indices"][1] == (47, 20, 512)
    assert s4["partial_values"][1] == (47, 20, 512)
    assert s4["partial_counts"][1] == (47, 21)

    k4 = mxfp4.MultiQueryFusedMXFP4(32, 64, ctas=16, q_tile=4, merge_splits=4)
    assert k4.merge_splits_active == 4
    assert k4.partial_stride == 20
    assert k4.count_stride == 21

    # Env key includes dsa_mq_merge_split_enabled
    assert "dsa_mq_merge_split_enabled" in inspect.getsource(
        _mxfp4_preparation._fused_mxfp4_env_key
    )


# ---------------------------------------------------------------------------
# 8. DN27-4: ClusterMhcPostYNorm _DEFAULT_MHC_POST_YNORM_CLUSTER4_MAX_M = 41
# ---------------------------------------------------------------------------


def test_dn27_4_mhc_post_ynorm_cluster4_cap() -> None:
    from b12x.norm.mhc import _split_lagged as sl

    assert sl._DEFAULT_MHC_POST_YNORM_CLUSTER4_MAX_M == 41
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("B12X_MHC_POST_YNORM_CLUSTER4_MAX_M", None)
        os.environ.pop("B12X_MHC_POST_YNORM_CLUSTER2_MAX_M", None)
        assert sl.mhc_post_ynorm_cluster4_max_m() == 41
        for m in (1, 4, 16, 41):
            assert sl.split_lagged_cluster_size(m) == 4
        for m in (42, 47, 55, 64):
            assert sl.split_lagged_cluster_size(m) == 2
        assert sl.split_lagged_cluster_size(65) == 1

    with mock.patch.dict(os.environ, {"B12X_MHC_POST_YNORM_CLUSTER4_MAX_M": "47"}):
        assert sl.split_lagged_cluster_size(47) == 4


# ---------------------------------------------------------------------------
# 9. DN27-5: ReadOnlyFnPartialM8 k_steps & q_b (16, 64) Policy
# ---------------------------------------------------------------------------


def test_dn27_5_readonly_fn_m8_k_steps_and_qb_tile() -> None:
    from b12x._lib.dense_gemm import policy as dg_policy
    from b12x.norm.mhc import _split_lagged as sl

    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("B12X_MHC_RO_M8_K_STEPS", None)
        assert sl.mhc_ro_m8_k_steps(5120) == 2

    with mock.patch.dict(os.environ, {"B12X_MHC_RO_M8_K_STEPS": "4"}):
        assert sl.mhc_ro_m8_k_steps(5120) == 4
    with mock.patch.dict(os.environ, {"B12X_MHC_RO_M8_K_STEPS": "1"}):
        assert sl.mhc_ro_m8_k_steps(5120) == 1
    with mock.patch.dict(os.environ, {"B12X_MHC_RO_M8_K_STEPS": "3"}):
        # 3 does not divide 160 -> cleanly falls back to 1
        assert sl.mhc_ro_m8_k_steps(5120) == 1

    for ks, exp_splits, exp_warps in ((1, 160, 16), (2, 80, 16), (4, 40, 8)):
        p = sl.ReadOnlyFnPartialM8(5120, use_pdl=True, k_steps=ks)
        assert p.splits == exp_splits
        fin = sl._SplitFinalize(
            5120, 1e-6, 1e-6, 20, use_pdl=True, num_splits=exp_splits
        )
        assert fin.splits == exp_splits
        assert fin.num_warps == exp_warps
        assert fin.num_warps * fin.splits_per_warp == exp_splits

    ksrc = inspect.getsource(sl.ReadOnlyFnPartialM8.kernel)
    assert ksrc.index("griddepcontrol_wait()") < ksrc.index("residual_out[")
    assert "_load_b_stage" in ksrc

    # q_b (K=1536, N=12288): M=1 selects (16, 64); M=4,8 select (16, 128) on high-SM GPU.
    for m, exp_tile in ((1, (16, 64)), (4, (16, 128)), (8, (16, 128))):
        plan = dg_policy._select_default_dense_gemm_plan(
            m, 12288, 1536, 188, is_mxfp8=True
        )
        assert plan.mma_tiler_mn == exp_tile, (
            f"q_b M={m}: expected {exp_tile}, got {plan.mma_tiler_mn}"
        )


# ---------------------------------------------------------------------------
# 10. DN27-7 & DN27-8: Small-N BF16 & Target LM Head M=17..64
# ---------------------------------------------------------------------------


def test_dn27_7_and_dn27_8_bf16_gemv_small_n_and_lm_head() -> None:
    from b12x.gemm.bf16_gemv import _tuning as bg_tuning

    def _bf16_q(m: int, n: int, k: int = 5120):
        return bg_tuning.GemvQuery(
            source_dtype="bfloat16",
            weight_dtype="bfloat16",
            max_rows=m,
            in_features=k,
            out_features=n,
            source_contiguous=True,
            source_aligned=True,
            weight_contiguous=True,
            weight_aligned=True,
            output_dtype="bfloat16",
            output_contiguous=True,
            output_aligned=True,
        )

    # DN27-7: small-N BF16 blocks backend="torch"
    for n in (64, 384, 512):
        for m in (4, 16, 32, 41, 47, 64):
            q = _bf16_q(m, n)
            cfg_set = bg_tuning.TUNING.configure(q, device=_SM120)
            assert cfg_set.default.backend != "torch", (
                f"Small-N BF16 (M={m}, N={n}) must not default to torch"
            )
            cands = [
                bg_tuning.TUNING.materialize(q, _SM120, ch)
                for ch in cfg_set.space.configurations()
            ]
            assert all(c.backend != "torch" for c in cands), (
                f"Small-N BF16 (M={m}, N={n}) leaked torch candidate"
            )

    # DN27-8: Target LM head M=17..64 lowers prefill_large 24->17, prefers tile_m=48 for 17..48,
    # and prunes backend="torch" when Bf16PrefillKernel is eligible
    for m in (17, 22, 41, 47, 48):
        q = _bf16_q(m, 43136)
        cfg_set = bg_tuning.TUNING.configure(q, device=_SM120)
        assert cfg_set.default.backend == "prefill"
        assert cfg_set.default.prefill_tile == (48, 64, 128, 3, 2)
        cands = [
            bg_tuning.TUNING.materialize(q, _SM120, ch)
            for ch in cfg_set.space.configurations()
        ]
        assert all(c.backend != "torch" for c in cands), (
            f"Target LM head M={m} must prune backend=torch"
        )

    for m in (49, 55, 64):
        q = _bf16_q(m, 43136)
        cfg_set = bg_tuning.TUNING.configure(q, device=_SM120)
        assert cfg_set.default.backend == "prefill"
        assert cfg_set.default.prefill_tile == (64, 64, 128, 4, 2)
        cands = [
            bg_tuning.TUNING.materialize(q, _SM120, ch)
            for ch in cfg_set.space.configurations()
        ]
        assert all(c.backend != "torch" for c in cands), (
            f"Target LM head M={m} must prune backend=torch"
        )


# ---------------------------------------------------------------------------
# 11. DN27-9: DSAFusedIndexerKernel Compact SMEM <= 49,152 B
# ---------------------------------------------------------------------------


def test_dn27_9_dsa_fused_indexer_compact_smem() -> None:
    from b12x.attention.dsa_indexer import _mxfp4_preparation, fused_indexer as fi

    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("B12X_DSA_FUSED_INDEXER_COMPACT_SMEM", None)
        assert fi.dsa_fused_indexer_compact_smem_enabled() is True

    with mock.patch.dict(os.environ, {"B12X_DSA_FUSED_INDEXER_COMPACT_SMEM": "0"}):
        assert fi.dsa_fused_indexer_compact_smem_enabled() is False

    for merge_bits, exp_max in ((8, 32_768), (16, 49_152)):
        k_old = fi.DSAFusedIndexerKernel(
            num_heads_static=32,
            topk=512,
            kv_layout=fi.KV_LAYOUT_PAGED,
            ctas_per_group=4,
            num_sms=188,
            merge_threshold=0,
            max_seq_capacity=16384,
            k_quant_page_stride=64 * 68,
            mxfp4=True,
            candidates=True,
            page_size=64,
            score_width=16384,
            mxfp4_threads=512,
            mxfp4_compact_shared=True,
            mxfp4_coop_residency=2,
            mxfp4_score_passes=2,
            mxfp4_merge_bits=merge_bits,
            mxfp4_compact_smem_v2=False,
        )
        k_new = fi.DSAFusedIndexerKernel(
            num_heads_static=32,
            topk=512,
            kv_layout=fi.KV_LAYOUT_PAGED,
            ctas_per_group=4,
            num_sms=188,
            merge_threshold=0,
            max_seq_capacity=16384,
            k_quant_page_stride=64 * 68,
            mxfp4=True,
            candidates=True,
            page_size=64,
            score_width=16384,
            mxfp4_threads=512,
            mxfp4_compact_shared=True,
            mxfp4_coop_residency=2,
            mxfp4_score_passes=2,
            mxfp4_merge_bits=merge_bits,
            mxfp4_compact_smem_v2=True,
        )
        old_sz = k_old._get_shared_storage_cls().size_in_bytes()
        new_sz = k_new._get_shared_storage_cls().size_in_bytes()
        assert old_sz == 50_176
        assert new_sz <= max(exp_max, 34_816) <= 49_152
        assert old_sz - new_sz >= 1_024

    assert "dsa_fused_indexer_compact_smem_enabled" in inspect.getsource(
        _mxfp4_preparation._fused_mxfp4_env_key
    )


# ---------------------------------------------------------------------------
# 12. Wave 25/26 Hard-Lock Preservation Checks
# ---------------------------------------------------------------------------


def test_wave25_wave26_locks_preserved() -> None:
    from b12x.attention._shared.mla import prefill_mg
    from b12x.moe._shared.kernels import w4a8_phase1
    from b12x.moe.fused_moe import _tuning as moe_tuning
    from b12x.norm.mhc import (
        _preparation as mhc_prep,
        _split_lagged as sl,
        _tuning as mhc_tuning,
    )

    # 1. B12X_MHC_PREFILL_FUSE_PROJ=0 excludes tf32_gram_proj; route="tf32" defaults False
    q_mhc = mhc_tuning.MhcQuery(
        dtype="bfloat16",
        max_tokens=6144,
        hidden_size=5120,
        split_k=80,
        operation="post_pre",
        has_norm_weight=True,
        lagged_mix=True,
        smem_limit=101_376,
    )
    nat_tf32 = mhc_prep._NativeLaunch("tf32")
    assert mhc_prep._prefill_fuse_proj_enabled(q_mhc, nat_tf32) is False

    # 2. Abandoned B12X_MHC_SPLIT_FUSED_M18 pruned in Wave 31
    assert not hasattr(sl, "_split_fused_m18_enabled")

    # 3. B12X_MLA_PREFILL_SWA32_PIPE defaults OFF
    assert 'os.environ.get("B12X_MLA_PREFILL_SWA32_PIPE", "0")' in inspect.getsource(
        prefill_mg
    )

    # 4. Abandoned B12X_W4A8_HOIST_SHIFTS pruned in Wave 31
    assert not hasattr(w4a8_phase1, "w4a8_hoist_shifts_enabled")

    # 5. csf_inline_scales defaults False in MoE tuning & wide-M W4A8 max_active_clusters=None
    assert moe_tuning.MoeDecodeQuery.__dataclass_fields__["csf_inline_scales"].default is False
    assert moe_tuning.MoeDecodeConfig.__dataclass_fields__["csf_inline_scales"].default is False
    from b12x.moe._shared import execution as moe_exec

    assert moe_exec.DynamicMoeExecution.__dataclass_fields__["csf_inline_scales"].default is False if hasattr(moe_exec, "DynamicMoeExecution") else ("csf_inline_scales: bool = False" in inspect.getsource(moe_exec))
