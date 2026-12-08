"""CPU unit tests for Wave 31.1 b12x export & tuning speed optimizations.

Covers:
- Pillar A1: Tight-VRAM adaptive reclaim threshold (`_maybe_reclaim_device_pressure`)
  and stack-limit no-op guard (`program_cache.reclaim_device_memory`).
- Pillar A2: 2-stage `comm.pcie` candidate grid (coarse + neighbor refinement +
  dense polish, `FLARE_B12X_COLLECTIVE_FULL_GRID=1` escape hatch) and tightened
  `COLLECTIVE_MAX_ROUNDS = 8` (`FLARE_B12X_COLLECTIVE_MAX_ROUNDS`).
- Pillar C5: Warm `b12x` tuning fast-paths:
  - C5a: Shared-FS cache digest sync skipping full JSON Gloo broadcast (+ fallback).
  - C5b: Cache-before-enumeration warm fast-path in `candidate_memory_envelope` &
    `_configure`, plus session enumeration memo and exact scratch-interval checks.
  - C5c: `_compiler_context` / `_static_compiler_context` / `_discovery_header` memo.
  - C5d: External-package AST source closure fingerprinting and zero `CompilePool`
    spawns on warm cache hits (and small uncached external factories).
  - C5e: Batched cached `comm.pcie` collective synchronization (2 exchanges vs 2*N).
  - C5f: `progress.sqlite3` hygiene (warm fast open, WAL pragmas, bounded ledger
    retention, post-flush `races_v1` checkpoint cleanup, dirty-only WAL checkpoint).
"""

from __future__ import annotations

import gc
import importlib
import inspect
import json
import sqlite3
import sys
import types
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
import torch

from b12x._lib import compile_plan, program_cache
from b12x._lib.compile_pool import CompilationPlan, CompileJob
from b12x._lib.scratch import scratch_buffer_spec
from b12x.comm.pcie import _collective_tuning
from b12x.preparation import (
    CollectiveRequirement,
    CollectiveTuningRequirement,
    DetectedDevice,
    DeviceIdentity,
    FrozenMapping,
    Knob,
    MemoryRequirements,
    ParameterSpace,
    Plan,
    PreparationSession,
    PreparedCall,
    Selection,
    TuningCacheRequirement,
    TuningContract,
    autotune_effort,
)
from b12x.preparation import _collective, _discovery, _measurement, _race_cache, session as session_module
from b12x.preparation._cache import SelectionCache, cache_identity
from b12x.preparation._measurement import COLLECTIVE_MAX_ROUNDS, measure_race_steps
from b12x.preparation._race_cache import RaceCache, RaceCheckpoint
from b12x.preparation.tuning import CollectiveBucket, CollectiveGrid


# ---------------------------------------------------------------------------
# Shared CPU-only helpers
# ---------------------------------------------------------------------------

_MIB = 1 << 20
_GIB = 1 << 30


@dataclass(frozen=True)
class _SyntheticQuery:
    rows: int = 8
    tag: str = "default"


@dataclass(frozen=True)
class _SyntheticConfig:
    width: int = 2
    scratch_bytes: int = 0


def _fake_cuda_device(ordinal: int = 0) -> DetectedDevice:
    return DetectedDevice(
        ordinal=ordinal,
        identity=DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Test"),
        uuid=f"GPU-wave31-1-test-{ordinal}",
        max_shared_memory_per_block=101376,
        max_shared_memory_per_multiprocessor=102400,
    )


def _cpu_cache_identity(namespace: dict[str, object], cache_policy: str = "cold") -> dict[str, object]:
    return {
        "schema_version": 23,
        "tuning_cache_version": 1,
        "measurement": (
            "stream_gated_events_v3"
            if cache_policy == "cold"
            else "stream_gated_events_v3_warm"
        ),
        "namespace": dict(namespace),
        "compute_capability": [12, 0],
        "sm_count": 188,
    }


def _cpu_session(
    cache_dir: Path,
    *,
    autotune: bool = True,
    cache_only: bool = False,
    compile_workers: int = 0,
    ordinal: int | None = None,
    device: DetectedDevice | None = None,
    tuning_rank: int = 0,
    tuning_ranks: tuple[int, ...] = (0,),
    rounds: int | None = None,
    samples: int = 2,
    race_batch: int = 32,
) -> PreparationSession:
    kwargs = dict(
        cache_dir=cache_dir,
        namespace={"suite": "wave31_1_speed"},
        compile_workers=compile_workers,
        samples=samples,
        autotune=autotune,
        cache_only=cache_only,
        race_batch=race_batch,
    )
    if rounds is not None:
        kwargs["rounds"] = rounds
    eng = PreparationSession(**kwargs)
    if device is not None:
        eng.device = device
    elif ordinal is not None:
        eng.device = _fake_cuda_device(ordinal)
    else:
        eng.device = DetectedDevice(
            None, DeviceIdentity("nvidia", (12, 0), 188, "CPU Test"), "host-cpu"
        )
    eng._cache = SelectionCache(
        cache_dir,
        _cpu_cache_identity(eng.namespace.to_dict(), eng.cache_policy),
    )
    if eng.device.ordinal is not None:
        eng._gpu_scope = lambda: nullcontext()
        eng._synchronize = lambda: None
    eng._tuning_rank = tuning_rank
    eng._tuning_ranks = tuning_ranks
    return eng


def _make_contract(
    *,
    component_id: str = "test.wave31_1",
    widths: tuple[int, ...] = (1, 2, 4, 8),
    default: int = 1,
    scratch_map: dict[int, int] | None = None,
    iterate_counter: list[int] | None = None,
    collective_signature=None,
    collective_bucket=None,
) -> TuningContract:
    scratch_map = scratch_map or {w: w * 1024 for w in widths}

    def lower(query, device, assignment):
        w = int(assignment["width"])
        return _SyntheticConfig(width=w, scratch_bytes=scratch_map.get(w, 0))

    contract = TuningContract(
        component_id=component_id,
        query_schema_version=1,
        config_schema_version=1,
        query_fields=frozenset({"rows", "tag"}),
        config_fields=frozenset({"width"}),
        encode_query=lambda query: {"rows": query.rows, "tag": query.tag},
        encode_config=lambda cfg: {"width": cfg.width},
        decode_config=lambda payload: _SyntheticConfig(
            width=int(payload["width"]),
            scratch_bytes=scratch_map.get(int(payload["width"]), 0),
        ),
        validate_query=lambda query, device: None,
        validate_config=lambda query, cfg, device: None,
        default_config=lambda query, device: _SyntheticConfig(
            width=default, scratch_bytes=scratch_map.get(default, 0)
        ),
        knobs=(Knob(name="width", values=widths),),
        parameters=lambda query, device: ParameterSpace(
            knobs=(Knob(name="width", values=widths),)
        ),
        materialize=lower,
        collective_signature=collective_signature,
        collective_bucket=collective_bucket,
    )
    if iterate_counter is not None:
        orig_iterate = contract.iterate

        def counted_iterate(configuration):
            iterate_counter.append(1)
            return orig_iterate(configuration)

        object.__setattr__(contract, "iterate", counted_iterate)
    return contract


def _make_plan(
    contract: TuningContract,
    *,
    query: _SyntheticQuery = _SyntheticQuery(),
    compile_jobs=None,
    materialize=None,
    memory_fn=None,
) -> Plan:
    def default_memory(cfg, device):
        scratch_bytes = getattr(cfg, "scratch_bytes", 0)
        if scratch_bytes <= 0:
            return MemoryRequirements()
        return MemoryRequirements(
            scratch=(
                scratch_buffer_spec(
                    f"scratch_{getattr(cfg, 'width', 'cfg')}",
                    nbytes=scratch_bytes,
                    device=torch.device("cpu"),
                ),
            )
        )

    return Plan(
        contract=contract,
        query=query,
        _compile_jobs=compile_jobs or (lambda config, device: ()),
        _memory_requirements=memory_fn or default_memory,
        _materialize=materialize or (lambda selection, device: selection.config),
    )


def _install_host_timer(monkeypatch, latency_fn):
    """Patch `_measurement` to measure CPU calls with a deterministic latency_fn."""

    def _prepare(calls, **kwargs):
        yield
        return types.SimpleNamespace(
            calls=tuple(calls),
            close=lambda: None,
            completed_rounds=0,
            planned_rounds=0,
            active_count=len(calls),
            latest_round_us=(),
        )

    def _measure(
        race,
        *,
        device_ordinal=None,
        rounds=15,
        compilation_active=None,
        eliminate=False,
        champion=False,
        sample_observer=None,
        adaptive_repeats=True,
        adaptive_collective_pair=False,
        sample_exchange=None,
        launch_exchange=None,
        confirmation_margin=1.0,
    ):
        calls = list(race.calls)
        if adaptive_collective_pair:
            rounds = min(rounds, _measurement.collective_max_rounds())
            eliminate = False
        values = [[] for _ in calls]
        indices = tuple(range(len(calls)))
        for rnd in range(rounds):
            if launch_exchange is not None:
                yield from launch_exchange(indices, rnd, 0, 0)
            sample_groups = tuple(
                (float(latency_fn(call.run(), rnd)),) for call in calls
            )
            if sample_exchange is not None:
                sample_groups = yield from sample_exchange(
                    indices, rnd, 0, sample_groups
                )
            for idx, group in enumerate(sample_groups):
                values[idx].append(group[0])
            if adaptive_collective_pair and _measurement._collective_pair_separated(
                values
            ):
                break
        medians = tuple(sorted(v)[len(v) // 2] for v in values)
        race.completed_rounds = len(values[0])
        yield
        return _measurement.RaceMeasurements(medians, 0)

    monkeypatch.setattr(_measurement, "_l2_flush_fn", lambda *a, **kw: None)
    monkeypatch.setattr(_measurement, "prepare_race_steps", _prepare)
    monkeypatch.setattr(_measurement, "measure_race_steps", _measure)
    monkeypatch.setattr(
        _collective, "capture_benchmark_call", lambda call, **kwargs: call
    )


def _drive_multirank(jobs, *, on_cache=None, on_collective_tuning=None):
    """Synchronously step a tuple of PreparationJob instances across ranks."""
    n = len(jobs)
    states = [job.advance() for job in jobs]
    while not all(st.done for st in states):
        progressed = False
        # 1. TuningCacheRequirement sync
        if all(st.ready_cache is not None for st in states):
            reqs = tuple(st.ready_cache for st in states)
            if on_cache is not None:
                on_cache(reqs)
            states = [job.advance(cache=reqs) for job in jobs]
            progressed = True
            continue
        # 2. CollectiveTuningRequirement sync
        if all(st.ready_collective_tuning is not None for st in states):
            reqs = tuple(st.ready_collective_tuning for st in states)
            if on_collective_tuning is not None:
                on_collective_tuning(reqs)
            states = [job.advance(collective_tuning=reqs) for job in jobs]
            progressed = True
            continue
        # 3. CollectiveRequirement barrier
        if all(st.ready_collectives for st in states):
            key = states[0].ready_collectives[0].key
            assert all(st.ready_collectives[0].key == key for st in states)
            states = [job.advance(collective_key=key) for job in jobs]
            progressed = True
            continue
        # 4. TuningRequirement consolidation
        if all(st.ready_tuning for st in states):
            by_key = {}
            for st in states:
                for req in st.ready_tuning:
                    by_key.setdefault(req.key, []).append(req)
            winners = []
            for key, items in by_key.items():
                best = min(items, key=lambda r: (r.latency_us, r.candidate_index or 0))
                winners.append(best)
            states = [job.advance(tuning=tuple(winners)) for job in jobs]
            progressed = True
            continue
        # 5. Advance any non-blocked, non-done rank
        for i, (job, st) in enumerate(zip(jobs, states)):
            if (
                not st.done
                and st.ready_cache is None
                and st.ready_collective_tuning is None
                and not st.ready_collectives
                and not st.ready_tuning
            ):
                states[i] = job.advance()
                progressed = True
        if not progressed:
            raise AssertionError(f"Deadlocked multirank jobs: {states}")
    return [job.result() for job in jobs]


# ===========================================================================
# Pillar A1: Tight-VRAM Adaptive Reclaim & Program Cache Stack-Limit Guard
# ===========================================================================


def test_a1_tight_vram_1407mib_baseline_does_not_thrash_reclaim(tmp_path, monkeypatch):
    """DS41 TP3 HOT=384 starts at 1,407 MiB free on 96 GiB; must NOT thrash reclaim."""
    total = 96 * _GIB
    free_state = {"free": 1407 * _MIB}

    monkeypatch.setattr(program_cache, "stack_limit_bytes", lambda: 1024)
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda ordinal=None: (free_state["free"], total),
    )
    monkeypatch.delenv("FLARE_B12X_RECLAIM_THRESHOLD_MIB", raising=False)

    reclaim_calls = []
    eng = _cpu_session(tmp_path, ordinal=0)
    plan = _make_plan(_make_contract())
    item = plan.request(name="op", prepare_call=lambda s: PreparedCall(run=lambda: s))
    job = eng.begin((item,))
    try:
        job._benchmarked = 1
        monkeypatch.setattr(
            job,
            "_reclaim_device_pressure",
            lambda **kw: reclaim_calls.append(kw),
        )
        assert job._baseline_free_bytes == 1407 * _MIB

        # Steady 1,407 MiB and moderate jitter down to 1,200 MiB (drop=207 MiB <= 256 MiB,
        # free=1,200 MiB > adaptive floor min(384 MiB, 1407//2)=384 MiB): ZERO reclaims.
        for free_mib in (1407, 1380, 1300, 1207, 1152):
            job._capture_race_watermark()
            free_state["free"] = free_mib * _MIB
            assert job._maybe_reclaim_device_pressure() is False
        assert reclaim_calls == []

        # One-time L2 flush buffer allocation (e.g. 256 MiB) shifts baseline/watermark
        # cleanly so subsequent steady races still do NOT thrash.
        job._capture_race_watermark()
        assert job._race_free_watermark == 1152 * _MIB
        free_state["free"] = (1152 - 256) * _MIB  # 896 MiB after 256 MiB L2 flush alloc
        # Simulate the watermark adjustment done in `_measure()` on first L2 alloc:
        delta = 256 * _MIB
        job._race_free_watermark = max(0, job._race_free_watermark - delta)
        job._baseline_free_bytes = max(0, job._baseline_free_bytes - delta)
        assert job._maybe_reclaim_device_pressure() is False
        assert reclaim_calls == []
    finally:
        job.close()
        eng.close()


def test_a1_critical_low_vram_adaptive_floor_and_large_drop_still_reclaim(
    tmp_path, monkeypatch
):
    """Reclaim MUST fire on critical <256 MiB, below adaptive floor, or >256 MiB drop."""
    total = 96 * _GIB
    free_state = {"free": 1407 * _MIB}

    monkeypatch.setattr(program_cache, "stack_limit_bytes", lambda: 1024)
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda ordinal=None: (free_state["free"], total),
    )
    monkeypatch.delenv("FLARE_B12X_RECLAIM_THRESHOLD_MIB", raising=False)

    reclaim_calls = []
    eng = _cpu_session(tmp_path, ordinal=0)
    plan = _make_plan(_make_contract())
    item = plan.request(name="op", prepare_call=lambda s: PreparedCall(run=lambda: s))
    job = eng.begin((item,))
    try:
        job._benchmarked = 1

        def fake_reclaim(**kw):
            reclaim_calls.append((free_state["free"] // _MIB, kw))
            # Simulate freeing 128 MiB back after reclaim
            free_state["free"] += 128 * _MIB

        monkeypatch.setattr(job, "_reclaim_device_pressure", fake_reclaim)

        # Case 1: Drop > 256 MiB below pre-race watermark under tight VRAM (< 2 GiB)
        job._capture_race_watermark()  # 1,407 MiB
        free_state["free"] = 1100 * _MIB  # dropped 307 MiB > 256 MiB
        assert job._maybe_reclaim_device_pressure() is True
        assert len(reclaim_calls) == 1
        # Watermark cleared post-reclaim, so steady state at 1,228 MiB does NOT re-fire
        assert job._maybe_reclaim_device_pressure() is False
        assert len(reclaim_calls) == 1

        # Case 2: Below adaptive floor min(384 MiB, baseline//2) = 384 MiB
        free_state["free"] = 350 * _MIB
        job._race_free_watermark = 360 * _MIB  # small drop, but below adaptive floor
        assert job._maybe_reclaim_device_pressure() is True
        assert len(reclaim_calls) == 2

        # Case 3: Critical low VRAM < 256 MiB (even if baseline was tiny, e.g. 400 MiB)
        job._baseline_free_bytes = 400 * _MIB  # adaptive floor = min(384, 200) = 200 MiB
        job._race_free_watermark = 240 * _MIB
        free_state["free"] = 220 * _MIB  # >= 200 MiB adaptive floor, but < 256 MiB critical!
        assert job._maybe_reclaim_device_pressure() is True
        assert len(reclaim_calls) == 3

        # Case 4: Ample VRAM (>= 2 GiB): a 500 MiB drop from 40 GiB to 39.5 GiB must NOT fire
        job._baseline_free_bytes = 40 * _GIB
        job._race_free_watermark = 40 * _GIB
        free_state["free"] = 40 * _GIB - 500 * _MIB
        assert job._maybe_reclaim_device_pressure() is False
        assert len(reclaim_calls) == 3
    finally:
        job.close()
        eng.close()


def test_a1_reclaim_threshold_env_override_and_oom_recovery(tmp_path, monkeypatch):
    """FLARE_B12X_RECLAIM_THRESHOLD_MIB controls proactive reclaim; OOM still reclaims."""
    total = 96 * _GIB
    free_state = {"free": 1407 * _MIB}
    monkeypatch.setattr(program_cache, "stack_limit_bytes", lambda: 1024)
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda ordinal=None: (free_state["free"], total),
    )

    eng = _cpu_session(tmp_path, ordinal=0)
    attempts = []

    def oom_once(selection, device):
        attempts.append(selection.config.width)
        if len(attempts) == 1:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return selection.config

    plan = _make_plan(_make_contract(widths=(2,), default=2), materialize=oom_once)
    item = plan.request(name="oom_op", prepare_call=lambda s: PreparedCall(run=lambda: s))
    job = eng.begin((item,))
    try:
        job._benchmarked = 1
        reclaims = []
        monkeypatch.setattr(
            job,
            "_reclaim_device_pressure",
            lambda **kw: reclaims.append(kw),
        )

        # Explicit 512 MiB override: 600 MiB skips, 400 MiB fires.
        monkeypatch.setenv("FLARE_B12X_RECLAIM_THRESHOLD_MIB", "512")
        free_state["free"] = 600 * _MIB
        job._maybe_reclaim_device_pressure()
        assert reclaims == []
        free_state["free"] = 400 * _MIB
        job._maybe_reclaim_device_pressure()
        assert len(reclaims) == 1

        # Override = 0 disables proactive reclaim even at 64 MiB.
        monkeypatch.setenv("FLARE_B12X_RECLAIM_THRESHOLD_MIB", "0")
        free_state["free"] = 64 * _MIB
        job._maybe_reclaim_device_pressure()
        assert len(reclaims) == 1

        # Invalid env values raise ValueError.
        for bad in ("-1", "notanint"):
            monkeypatch.setenv("FLARE_B12X_RECLAIM_THRESHOLD_MIB", bad)
            with pytest.raises(ValueError, match="FLARE_B12X_RECLAIM_THRESHOLD_MIB"):
                job._maybe_reclaim_device_pressure()

        # OOM retry in _instantiate MUST still reclaim with force_gc=True even when override=0!
        monkeypatch.setenv("FLARE_B12X_RECLAIM_THRESHOLD_MIB", "0")
        selection = Selection(
            plan.component_id,
            plan.contract.encode_query(plan.query),
            _SyntheticConfig(width=2, scratch_bytes=0),
            "default",
        )
        state, call, guard, retained = job._instantiate(
            item,
            selection,
            item.prepare_call,
            frozenset(),
            compile_directly=False,
            prime=False,
        )
        assert state.width == 2
        assert attempts == [2, 2]
        assert len(reclaims) == 2
        assert reclaims[-1].get("force_gc") is True
        guard.finish()
        job._temporaries.remove(guard.finish)
        del retained
    finally:
        job.close()
        eng.close()


def test_a1_program_cache_skips_gc_and_stack_reset_when_stack_unchanged(monkeypatch):
    """reclaim_device_memory skips gc.collect + attr scan + SetLimit when stack didn't grow."""
    fake_state = {"current_limit": 1024, "set_calls": [], "gc_calls": 0, "attr_calls": 0}

    class _FakeCudaLimit:
        cudaLimitStackSize = 0

    fake_runtime = types.SimpleNamespace(
        cudaLimit=_FakeCudaLimit,
        cudaDeviceGetLimit=lambda lim: (0, fake_state["current_limit"]),
        cudaDeviceSetLimit=lambda lim, val: (
            fake_state["set_calls"].append(val) or 0,
        ),
    )
    fake_bindings = types.SimpleNamespace(runtime=fake_runtime)
    fake_cuda_pkg = types.SimpleNamespace(bindings=fake_bindings)
    monkeypatch.setitem(sys.modules, "cuda", fake_cuda_pkg)
    monkeypatch.setitem(sys.modules, "cuda.bindings", fake_bindings)
    monkeypatch.setitem(sys.modules, "cuda.bindings.runtime", fake_runtime)

    real_gc = gc.collect
    monkeypatch.setattr(
        gc, "collect", lambda *a, **kw: fake_state.__setitem__("gc_calls", fake_state["gc_calls"] + 1) or 0
    )
    monkeypatch.setattr(
        program_cache,
        "_local_memory_bytes",
        lambda exe: fake_state.__setitem__("attr_calls", fake_state["attr_calls"] + 1) or 2048,
    )
    class _DummyExec:
        pass

    dummy_exec = _DummyExec()
    dummy_key = compile_plan.ProgramKey("cute", "wave31_1_stack_test_prog")
    monkeypatch.setitem(compile_plan._RESIDENT_PROGRAMS, dummy_key, dummy_exec)

    # 1. Stack limit unchanged (current == 1024 == stack_limit): skip GC, attr scan, SetLimit!
    program_cache.reclaim_device_memory(frozenset({dummy_key}), stack_limit=1024)
    assert fake_state["gc_calls"] == 0
    assert fake_state["attr_calls"] == 0
    assert fake_state["set_calls"] == []

    # 2. Stack grew (current == 8192 > stack_limit == 1024), retained needs 2048 < 8192:
    #    MUST run GC, attr scan, and reset SetLimit(0), SetLimit(2048).
    fake_state["current_limit"] = 8192
    program_cache.reclaim_device_memory(frozenset({dummy_key}), stack_limit=1024)
    assert fake_state["gc_calls"] == 1
    assert fake_state["attr_calls"] >= 1
    assert fake_state["set_calls"] == [0, 2048]

    # 3. Stack grew (current == 2048 > stack_limit == 1024), retained itself needs 2048 >= current:
    #    GC + attr scan run to inspect, but SetLimit reset is skipped (no-op)!
    fake_state["set_calls"].clear()
    fake_state["current_limit"] = 2048
    program_cache.reclaim_device_memory(frozenset({dummy_key}), stack_limit=1024)
    assert fake_state["gc_calls"] == 2
    assert fake_state["set_calls"] == []

    # Restore gc before teardown
    monkeypatch.setattr(gc, "collect", real_gc)


# ===========================================================================
# Pillar A2: 2-Stage `comm.pcie` Candidate Grid & Round Cap
# ===========================================================================


def test_a2_coarse_active_blocks_anchors_and_tp3_coverage():
    """coarse_active_blocks covers boundary, fractional, pow2, and TP3 anchors compactly."""
    for blocks in (16, 36, 48, 64):
        anchors = _collective_tuning.coarse_active_blocks(blocks, default_active=12)
        assert anchors == tuple(sorted(set(anchors)))
        assert all(1 <= b <= blocks for b in anchors)
        for required in (1, 2, 4, blocks // 4, blocks // 2, (3 * blocks) // 4, blocks - 1, blocks):
            if 1 <= required <= blocks:
                assert required in anchors
        # TP3 anchors within range are present
        for tp3 in (3, 6, 12, 18, 24, 36):
            if tp3 <= blocks:
                assert tp3 in anchors
        # Much smaller than dense 1..blocks for large grids
        if blocks >= 36:
            assert len(anchors) <= blocks // 2


def test_a2_two_stage_grid_reduces_candidates_and_finds_optimum(tmp_path, monkeypatch):
    """2-stage coarse + refinement cuts comm.pcie candidates (~45 vs 164-384) and finds exact optimum."""
    from b12x.comm.pcie._collective_tuning import CollectiveConfig

    # Build two realistic catalogs:
    # (A) TP3 OneshotAllReduce-like multi-protocol catalog (~168 candidates)
    # (B) Dense active_blocks 1..64 x 6 thread counts (384 candidates)
    threads_list = (128, 192, 256, 384, 512, 768)

    # Case A: Realistic TP3 OneshotAllReduce catalog (blocks=36, 1..36 x 6 threads = 216
    # candidates), optimum at non-coarse interior point: active_blocks=17, threads=384.
    catalog_a = []
    for thr in threads_list:
        for ab in range(1, 37):
            cfg = CollectiveConfig(
                implementation="oneshot_ll",
                threads=thr,
                blocks=36,
                active_blocks=ab,
            )
            catalog_a.append(
                (
                    FrozenMapping(
                        {
                            "implementation": "oneshot_ll",
                            "threads": thr,
                            "blocks": 36,
                            "active_blocks": ab,
                        }
                    ),
                    cfg,
                )
            )
    assert len(catalog_a) == 216

    target_a = ("oneshot_ll", 384, 17)
    assert 17 not in _collective_tuning.coarse_active_blocks(36)

    def latency_a(cfg: CollectiveConfig) -> float:
        impl_pen = 0.0 if cfg.implementation == target_a[0] else 8.0
        t_idx = threads_list.index(cfg.threads)
        t_opt = threads_list.index(target_a[1])
        return (
            10.0
            + impl_pen
            + 0.9 * (t_idx - t_opt) ** 2
            + 0.12 * (cfg.active_blocks - target_a[2]) ** 2
        )

    coarse_a = _collective_tuning.select_collective_coarse_indices(catalog_a)
    assert coarse_a is not None
    assert len(coarse_a) < len(catalog_a) // 4
    meas_a = {i: latency_a(catalog_a[i][1]) for i in coarse_a}
    refine_a = _collective_tuning.select_collective_refinement_indices(catalog_a, meas_a)
    for i in refine_a:
        meas_a[i] = latency_a(catalog_a[i][1])
    polish_a = _collective_tuning.select_collective_polish_indices(
        catalog_a, meas_a, stage1_indices=frozenset(coarse_a)
    )
    for i in polish_a:
        meas_a[i] = latency_a(catalog_a[i][1])

    best_idx_a = min(meas_a, key=meas_a.get)
    best_cfg_a = catalog_a[best_idx_a][1]
    assert (best_cfg_a.implementation, best_cfg_a.threads, best_cfg_a.active_blocks) == target_a
    assert len(meas_a) <= 55  # ~45 vs 216 (>4x reduction!)

    # Case B: Dense 1..64 x 6 threads = 384 candidates, interior optimum at active_blocks=23, threads=512
    catalog_b = [
        (
            FrozenMapping(
                {
                    "implementation": "oneshot",
                    "threads": thr,
                    "blocks": 64,
                    "active_blocks": ab,
                }
            ),
            CollectiveConfig(
                implementation="oneshot", threads=thr, blocks=64, active_blocks=ab
            ),
        )
        for thr in threads_list
        for ab in range(1, 65)
    ]
    assert len(catalog_b) == 384
    assert 23 not in _collective_tuning.coarse_active_blocks(64)

    def latency_b(cfg: CollectiveConfig) -> float:
        t_idx = threads_list.index(cfg.threads)
        t_opt = threads_list.index(512)
        return 12.0 + 1.5 * (t_idx - t_opt) ** 2 + 0.08 * (cfg.active_blocks - 23) ** 2

    coarse_b = _collective_tuning.select_collective_coarse_indices(catalog_b)
    assert coarse_b is not None
    meas_b = {i: latency_b(catalog_b[i][1]) for i in coarse_b}
    refine_b = _collective_tuning.select_collective_refinement_indices(catalog_b, meas_b)
    for i in refine_b:
        meas_b[i] = latency_b(catalog_b[i][1])
    polish_b = _collective_tuning.select_collective_polish_indices(
        catalog_b, meas_b, stage1_indices=frozenset(coarse_b)
    )
    for i in polish_b:
        meas_b[i] = latency_b(catalog_b[i][1])

    best_idx_b = min(meas_b, key=meas_b.get)
    best_cfg_b = catalog_b[best_idx_b][1]
    assert (best_cfg_b.threads, best_cfg_b.active_blocks) == (512, 23)
    assert len(meas_b) <= 55  # ~45-55 vs 384 (>7x reduction!)

    # End-to-end multi-rank race through _collective.select() + race() verifying
    # 2-stage vs FLARE_B12X_COLLECTIVE_FULL_GRID=1 escape hatch & rank agreement!
    _install_host_timer(monkeypatch, lambda cfg, rnd: latency_a(cfg))

    def _make_pcie_contract():
        knobs = (
            Knob(name="implementation", values=("oneshot_ll",)),
            Knob(name="threads", values=threads_list),
            Knob(name="active_blocks", values=tuple(range(1, 37))),
        )
        return TuningContract(
            component_id="comm.pcie",
            query_schema_version=1,
            config_schema_version=1,
            query_fields=frozenset({"rows", "tag"}),
            config_fields=frozenset(
                {"implementation", "threads", "blocks", "active_blocks"}
            ),
            encode_query=lambda q: {"rows": q.rows, "tag": q.tag},
            encode_config=lambda c: {
                "implementation": c.implementation,
                "threads": c.threads,
                "blocks": c.blocks,
                "active_blocks": c.active_blocks,
            },
            decode_config=lambda p: CollectiveConfig(
                implementation=p["implementation"],
                threads=int(p["threads"]),
                blocks=int(p["blocks"]),
                active_blocks=int(p["active_blocks"]),
            ),
            validate_query=lambda q, d: None,
            validate_config=lambda q, c, d: None,
            default_config=lambda q, d: CollectiveConfig(
                implementation="oneshot_ll", threads=256, blocks=36, active_blocks=36
            ),
            knobs=knobs,
            parameters=lambda q, d: ParameterSpace(knobs=knobs),
            materialize=lambda q, d, a: CollectiveConfig(
                implementation=a["implementation"],
                threads=int(a["threads"]),
                blocks=36,
                active_blocks=int(a["active_blocks"]),
            ),
            collective_signature=lambda q: {"rows": q.rows, "tag": q.tag},
        )

    def _run_pcie_race(cache_subdir: Path, full_grid: str):
        monkeypatch.setenv("FLARE_B12X_COLLECTIVE_FULL_GRID", full_grid)
        measured_cfgs = set()
        contract = _make_pcie_contract()

        def bench(cfg):
            def run():
                measured_cfgs.add((cfg.implementation, cfg.threads, cfg.active_blocks))
                return cfg

            return PreparedCall(run=run, produce=lambda: None)

        sessions = [
            _cpu_session(cache_subdir / f"r{r}", tuning_rank=r, tuning_ranks=(0, 1))
            for r in (0, 1)
        ]
        jobs = []
        try:
            for r, eng in enumerate(sessions):
                plan = _make_plan(contract, query=_SyntheticQuery(rows=32, tag=f"fg{full_grid}"))
                req = plan.request(
                    name="pcie_ar",
                    prepare_call=lambda s: PreparedCall(run=lambda: s),
                    benchmark_call=bench,
                    collective=CollectiveRequirement("comm.pcie/ar", (0, 1)),
                )
                jobs.append(eng.begin((req,)))
            results = _drive_multirank(jobs)
            sel = results[0].selections["pcie_ar"].config
            assert sel == results[1].selections["pcie_ar"].config
            return sel, len(measured_cfgs)
        finally:
            for eng in sessions:
                eng.close()

    sel_2stage, count_2stage = _run_pcie_race(tmp_path / "two_stage", "0")
    sel_full, count_full = _run_pcie_race(tmp_path / "full_grid", "1")
    assert (sel_2stage.implementation, sel_2stage.threads, sel_2stage.active_blocks) == target_a
    assert sel_2stage == sel_full
    assert count_full == 216
    assert count_2stage <= 55

    # Rank disagreement on FLARE_B12X_COLLECTIVE_FULL_GRID must raise ValueError at catalog!
    contract = _make_pcie_contract()
    eng = _cpu_session(tmp_path / "disagree", tuning_rank=0, tuning_ranks=(0, 1))
    try:
        plan = _make_plan(contract, query=_SyntheticQuery(rows=32, tag="disagree"))
        req = plan.request(
            name="pcie_disagree",
            prepare_call=lambda s: PreparedCall(run=lambda: s),
            benchmark_call=lambda s: PreparedCall(run=lambda: s, produce=lambda: None),
            collective=CollectiveRequirement("comm.pcie/disagree", (0, 1)),
        )
        job = eng.begin((req,))
        monkeypatch.setenv("FLARE_B12X_COLLECTIVE_FULL_GRID", "0")
        st = job.advance()
        while not st.done and st.ready_collective_tuning is None:
            if st.ready_cache is not None:
                st = job.advance(cache=(st.ready_cache, st.ready_cache))
            else:
                st = job.advance()
        local_cat = st.ready_collective_tuning
        assert local_cat.step == "catalog"
        assert local_cat.payload["full_grid"] is False
        remote_cat = replace(
            local_cat, payload=FrozenMapping({**local_cat.payload, "full_grid": True})
        )
        with pytest.raises(ValueError, match="full_grid"):
            job.advance(collective_tuning=(local_cat, remote_cat))
    finally:
        eng.close()


def test_a2_collective_max_rounds_cap_and_statistical_stopping(monkeypatch):
    """COLLECTIVE_MAX_ROUNDS == 8 caps tied pairs while preserving early stopping & session.rounds == 15."""
    monkeypatch.delenv("FLARE_B12X_COLLECTIVE_MAX_ROUNDS", raising=False)
    assert COLLECTIVE_MAX_ROUNDS == 8
    assert _measurement.collective_max_rounds() == 8
    # Session default rounds stays 15 for Wave 31 cache-key stability!
    default_session = PreparationSession()
    try:
        assert default_session.rounds == 15
    finally:
        default_session.close()

    def _run_pair(series_a, series_b, *, rounds=15):
        class _SeqTimer:
            repetitions = 1

            def __init__(self, series):
                self._it = iter(series)

            def samples(self):
                return (next(self._it),)

        monkeypatch.setattr(_measurement, "_replay_timers", lambda *a, **kw: 0)
        race = types.SimpleNamespace(
            timers=(_SeqTimer(series_a), _SeqTimer(series_b)),
            sample_count=1,
            planned_rounds=0,
            active_count=2,
            completed_rounds=0,
            latest_round_us=(),
            close=lambda: None,
        )

        def _identity_exchange(indices, turn, rep, sample_groups):
            if False:
                yield
            return sample_groups

        gen = measure_race_steps(
            race,
            device_ordinal=None,
            rounds=rounds,
            eliminate=True,
            champion=True,
            adaptive_repeats=False,
            adaptive_collective_pair=True,
            sample_exchange=_identity_exchange,
        )
        try:
            while True:
                next(gen)
        except StopIteration as done:
            return done.value, race.completed_rounds

    # 1. Tied pair stops at 8 rounds by default (down from 15)
    _, tied_rounds = _run_pair([10.0] * 15, [10.0] * 15)
    assert tied_rounds == 8

    # 2. Override FLARE_B12X_COLLECTIVE_MAX_ROUNDS=15 restores 15 rounds
    monkeypatch.setenv("FLARE_B12X_COLLECTIVE_MAX_ROUNDS", "15")
    _, tied_15_rounds = _run_pair([10.0] * 15, [10.0] * 15)
    assert tied_15_rounds == 15

    # 3. Override = 5 caps at 5
    monkeypatch.setenv("FLARE_B12X_COLLECTIVE_MAX_ROUNDS", "5")
    _, tied_5_rounds = _run_pair([10.0] * 15, [10.0] * 15)
    assert tied_5_rounds == 5

    # 4. Invalid override raises ValueError
    for bad in ("0", "-3", "nope"):
        monkeypatch.setenv("FLARE_B12X_COLLECTIVE_MAX_ROUNDS", bad)
        with pytest.raises(ValueError, match="FLARE_B12X_COLLECTIVE_MAX_ROUNDS"):
            _measurement.collective_max_rounds()

    # 5. Clear separation stops early at look 3; moderate separation stops at look 5 or 6
    monkeypatch.delenv("FLARE_B12X_COLLECTIVE_MAX_ROUNDS", raising=False)
    _, clear_rounds = _run_pair(
        [10.0, 10.1, 9.9, 10.0, 10.1, 9.9, 10.0, 10.0],
        [20.0, 20.1, 19.9, 20.0, 20.1, 19.9, 20.0, 20.0],
    )
    assert clear_rounds == 3

    # Moderate gap with controlled variance: t at n=3 < 9.925, t at n=5 or 6 > critical
    _, moderate_rounds = _run_pair(
        [10.0, 11.2, 9.5, 10.4, 10.1, 10.2, 10.0, 10.1],
        [13.0, 13.5, 12.8, 13.2, 13.1, 13.2, 13.0, 13.1],
    )
    assert 5 <= moderate_rounds <= 6


# ===========================================================================
# Pillar C5a: Shared-FS Cache Digest Skip (+ Mismatch Fallback)
# ===========================================================================


def test_c5a_shared_fs_digest_skip_and_mismatch_fallback(tmp_path, monkeypatch):
    """Shared-FS matching digest skips full JSON broadcast; mismatch falls back cleanly."""
    monkeypatch.delenv("FLARE_B12X_CACHE_DIGEST_SYNC", raising=False)
    _install_host_timer(monkeypatch, lambda cfg, rnd: abs(cfg.width - 4) + 1.0)
    contract = _make_contract()

    # Seed shared cache on disk via single-rank tune
    shared_dir = tmp_path / "shared_cache"
    with _cpu_session(shared_dir) as seed_eng:
        plan = _make_plan(contract)
        req = plan.request(
            name="op",
            prepare_call=lambda s: PreparedCall(run=lambda: s),
            benchmark_call=lambda s: PreparedCall(run=lambda: s, produce=lambda: None),
        )
        res = seed_eng.prepare((req,))
        assert res.selections["op"].config.width == 4

    # 1. Shared-FS warm 2-rank run: ONLY 1 TuningCacheRequirement exchange with records={} and digest!
    exchanges = []
    sessions = [
        _cpu_session(shared_dir, tuning_rank=r, tuning_ranks=(0, 1)) for r in (0, 1)
    ]
    try:
        jobs = [
            eng.begin(
                (
                    _make_plan(contract).request(
                        name="op",
                        prepare_call=lambda s: PreparedCall(run=lambda: s),
                        benchmark_call=lambda s: PreparedCall(
                            run=lambda: s, produce=lambda: None
                        ),
                    ),
                )
            )
            for eng in sessions
        ]
        results = _drive_multirank(jobs, on_cache=exchanges.append)
        assert len(exchanges) == 1
        r0_req, r1_req = exchanges[0]
        assert len(r0_req.records) == 0 and len(r1_req.records) == 0
        assert r0_req.digest is not None and r1_req.digest is not None
        assert r0_req.digest["sha256"] == r1_req.digest["sha256"]
        assert r0_req.digest["record_count"] >= 1
        assert all(res.selections["op"].source == "cached" for res in results)
        assert all(res.selections["op"].config.width == 4 for res in results)
    finally:
        for eng in sessions:
            eng.close()

    # 2. Mismatched local caches (rank 0 has shared_dir, rank 1 has empty dir):
    #    digest exchange detects mismatch -> falls back to 2nd full-records exchange -> rank 1 gets cache!
    exchanges.clear()
    empty_dir = tmp_path / "empty_rank1"
    sessions = [
        _cpu_session(shared_dir, tuning_rank=0, tuning_ranks=(0, 1)),
        _cpu_session(empty_dir, tuning_rank=1, tuning_ranks=(0, 1)),
    ]
    try:
        jobs = [
            eng.begin(
                (
                    _make_plan(contract).request(
                        name="op",
                        prepare_call=lambda s: PreparedCall(run=lambda: s),
                        benchmark_call=lambda s: PreparedCall(
                            run=lambda: s, produce=lambda: None
                        ),
                    ),
                )
            )
            for eng in sessions
        ]
        results = _drive_multirank(jobs, on_cache=exchanges.append)
        assert len(exchanges) == 2
        assert len(exchanges[0][0].records) == 0  # digest probe
        assert len(exchanges[1][0].records) >= 1  # full fallback broadcast
        assert all(res.selections["op"].source == "cached" for res in results)
        assert all(res.selections["op"].config.width == 4 for res in results)
    finally:
        for eng in sessions:
            eng.close()

    # 3. Identity mismatch raises ValueError even on digest probe
    c0 = SelectionCache(shared_dir, _cpu_cache_identity({"suite": "a"}))
    c1 = SelectionCache(shared_dir, _cpu_cache_identity({"suite": "b"}))
    snap0 = TuningCacheRequirement((0, 1), c0.identity, {}, digest=c0.snapshot_digest())
    snap1 = TuningCacheRequirement((0, 1), c1.identity, {}, digest=c1.snapshot_digest())
    with pytest.raises(ValueError, match="identities differ"):
        c0.reconcile_if_matching_digests((snap0, snap1))

    # 4. FLARE_B12X_CACHE_DIGEST_SYNC=0 forces direct full broadcast on exchange 1
    monkeypatch.setenv("FLARE_B12X_CACHE_DIGEST_SYNC", "0")
    exchanges.clear()
    sessions = [
        _cpu_session(shared_dir, tuning_rank=r, tuning_ranks=(0, 1)) for r in (0, 1)
    ]
    try:
        jobs = [
            eng.begin(
                (
                    _make_plan(contract).request(
                        name="op",
                        prepare_call=lambda s: PreparedCall(run=lambda: s),
                        benchmark_call=lambda s: PreparedCall(
                            run=lambda: s, produce=lambda: None
                        ),
                    ),
                )
            )
            for eng in sessions
        ]
        _drive_multirank(jobs, on_cache=exchanges.append)
        assert len(exchanges) == 1
        assert exchanges[0][0].digest is None
        assert len(exchanges[0][0].records) >= 1
    finally:
        for eng in sessions:
            eng.close()


# ===========================================================================
# Pillar C5b: Cache-Before-Enumeration & Exact Scratch Sizing
# ===========================================================================


def test_c5b_warm_fast_path_skips_enumeration_and_preserves_exact_scratch(
    tmp_path, monkeypatch
):
    """Warm runs skip iterate() in both candidate_memory_envelope and _configure safely."""
    monkeypatch.delenv("FLARE_B12X_WARM_FAST_PATH", raising=False)
    # Candidate widths & scratch: 1->1KiB, 2->4KiB (winner), 4->16KiB, 8->64KiB
    scratch_map = {1: 1024, 2: 4096, 4: 16384, 8: 65536}
    _install_host_timer(monkeypatch, lambda cfg, rnd: abs(cfg.width - 2) + 1.0)

    def _run_cycle(cache_dir: Path, *, scratch_limit: int | None):
        iter_calls = []
        contract = _make_contract(
            widths=(1, 2, 4, 8),
            default=1,
            scratch_map=scratch_map,
            iterate_counter=iter_calls,
        )
        plan = _make_plan(contract)
        req = plan.request(
            name="op",
            prepare_call=lambda s: PreparedCall(run=lambda: s),
            benchmark_call=lambda s: PreparedCall(run=lambda: s, produce=lambda: None),
        )
        with _cpu_session(cache_dir) as eng:
            if scratch_limit is not None:
                eng.configure_scratch_limit(scratch_limit)
            env = eng.candidate_memory_envelope((req,))
            res = eng.prepare((req,))
            return len(iter_calls), env.scratch_nbytes, res.selections["op"]

    # 1. Cold unfiltered run: session _enumeration_cache avoids double enumeration (1 call total!)
    cdir = tmp_path / "unfiltered"
    iters, env_bytes, sel = _run_cycle(cdir, scratch_limit=None)
    assert iters == 1
    assert env_bytes == 65536
    assert sel.source == "tuned" and sel.config.width == 2

    # 2. Warm unfiltered run: ZERO iterate() calls across candidate_memory_envelope + _configure!
    iters2, env_bytes2, sel2 = _run_cycle(cdir, scratch_limit=None)
    assert iters2 == 0
    assert env_bytes2 == 65536  # exact unfiltered max scratch preserved!
    assert sel2.source == "cached" and sel2.config.width == 2

    # 3. Cold run under scratch_limit=20 KiB -> eligible widths {1, 2, 4}, interval [16 KiB, 64 KiB)
    ldir = tmp_path / "limited"
    iters_l1, env_l1, sel_l1 = _run_cycle(ldir, scratch_limit=20 * 1024)
    assert iters_l1 == 1
    assert env_l1 == 16384  # max eligible scratch <= 20 KiB
    assert sel_l1.source == "tuned" and sel_l1.config.width == 2

    # 4. Warm run with jittered scratch_limit=28 KiB (still inside [16 KiB, 64 KiB)):
    #    ZERO iterate() calls AND exact 16 KiB candidate envelope preserved!
    iters_l2, env_l2, sel_l2 = _run_cycle(ldir, scratch_limit=28 * 1024)
    assert iters_l2 == 0
    assert env_l2 == 16384
    assert sel_l2.source == "cached" and sel_l2.config.width == 2

    # 5. Tighter scratch_limit=8 KiB (< 16 KiB interval): MUST invalidate warm shortcut & re-enumerate!
    iters_l3, env_l3, sel_l3 = _run_cycle(ldir, scratch_limit=8 * 1024)
    assert iters_l3 == 1
    assert env_l3 == 4096
    assert sel_l3.config.width == 2

    # 6. Escape hatch FLARE_B12X_WARM_FAST_PATH=0 forces enumeration
    monkeypatch.setenv("FLARE_B12X_WARM_FAST_PATH", "0")
    iters_off, env_off, sel_off = _run_cycle(cdir, scratch_limit=None)
    assert iters_off == 1
    assert env_off == 65536
    assert sel_off.source == "cached"


# ===========================================================================
# Pillar C5c: `_compiler_context` Memoization
# ===========================================================================


def test_c5c_compiler_context_memoized_and_preserves_libdevice_source(monkeypatch):
    """_static_compiler_context & _discovery_header memoize while _compiler_context tracks live env."""
    src = inspect.getsource(_discovery._compiler_context)
    assert "_active_triton_libdevice" in src or "libdevice" in src
    assert not hasattr(_discovery._compiler_context, "cache_info")

    _discovery._static_compiler_context.cache_clear()
    _discovery._discovery_header.cache_clear()

    static_calls = []
    orig_triton_backend = _discovery._static_triton_backend

    def spy_triton_backend(cc):
        static_calls.append(cc)
        return (
            "triton_key",
            types.SimpleNamespace(parse_options=lambda opts: types.SimpleNamespace(hash=lambda: "opts_hash")),
            "backend_hash",
        )

    monkeypatch.setattr(_discovery, "_static_triton_backend", spy_triton_backend)
    try:
        first = _discovery._compiler_context((12, 0))
        for _ in range(49):
            assert _discovery._compiler_context((12, 0)) == first
            _discovery._discovery_header(("nvidia", (12, 0), 188, 1, 1), first, "src", ())
        assert static_calls == [(12, 0)]
        static_info = _discovery._static_compiler_context.cache_info()
        assert static_info.hits >= 49
        assert static_info.misses == 1
        header_info = _discovery._discovery_header.cache_info()
        assert header_info.hits >= 48
        assert header_info.misses == 1

        # Changing TRITON_LIBDEVICE_PATH updates _compiler_context immediately.
        monkeypatch.setenv("TRITON_LIBDEVICE_PATH", "/tmp/custom_libdevice.bc")
        changed = _discovery._compiler_context((12, 0))
        assert changed != first
    finally:
        monkeypatch.setattr(_discovery, "_static_triton_backend", orig_triton_backend)
        _discovery._static_compiler_context.cache_clear()
        _discovery._discovery_header.cache_clear()


# ===========================================================================
# Pillar C5d: External Factory Closure Fingerprinting & Zero Worker Pool Spawn
# ===========================================================================


def test_c5d_external_factory_closure_fingerprinting_and_zero_pool_on_warm_hit(
    tmp_path, monkeypatch
):
    """External factories (like hyperflare_recipes epilogues) fingerprint cleanly and spawn 0 workers."""
    # 1. Temp external package with helper dependency + dynamic-import fail-closed check
    pkg_root = tmp_path / "ext_pkg_root"
    pkg_dir = pkg_root / "ext_wave31_pkg"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text("")
    helper_py = pkg_dir / "helper.py"
    helper_py.write_text("SCALE = 1\n")
    epilogue_py = pkg_dir / "epilogue.py"
    epilogue_py.write_text(
        "from ext_wave31_pkg.helper import SCALE\n"
        "def compile_kernel(width):\n"
        "    return width * SCALE\n"
    )
    dynamic_py = pkg_dir / "dynamic_mod.py"
    dynamic_py.write_text(
        "import importlib\n"
        "def compile_dyn(name):\n"
        "    return importlib.import_module(name)\n"
    )

    monkeypatch.syspath_prepend(str(pkg_root))
    importlib.invalidate_caches()
    _discovery._factory_sources.cache_clear()

    try:
        fp1 = _discovery._factory_sources(("ext_wave31_pkg.epilogue:compile_kernel",))
        assert isinstance(fp1, str) and len(fp1) == 64

        # Editing imported helper invalidates external closure fingerprint!
        helper_py.write_text("SCALE = 2\n")
        _discovery._factory_sources.cache_clear()
        fp2 = _discovery._factory_sources(("ext_wave31_pkg.epilogue:compile_kernel",))
        assert isinstance(fp2, str) and fp2 != fp1

        # Undeclared dynamic import in external module fails closed (None).
        _discovery._factory_sources.cache_clear()
        assert _discovery._factory_sources(("ext_wave31_pkg.dynamic_mod:compile_dyn",)) is None

        # Real hyperflare_recipes external epilogue factories (if importable in PYTHONPATH)
        # MUST resolve to valid fingerprints rather than None!
        if importlib.util.find_spec("hyperflare_recipes") is not None:
            for factory in (
                "hyperflare_recipes.components.dense_epilogues:compile_fused_swiglu_down",
                "hyperflare_recipes.components.dense_epilogues:compile_fused_swiglu_up_quant",
            ):
                _discovery._factory_sources.cache_clear()
                fp = _discovery._factory_sources((factory,))
                assert isinstance(fp, str) and len(fp) == 64, factory

        # 2. Warm session with external factory MUST NOT spawn CompilePool!
        monkeypatch.setattr(program_cache, "stack_limit_bytes", lambda: 1024)
        monkeypatch.setattr(
            program_cache, "reclaim_device_memory", lambda keep, *, stack_limit: None
        )
        monkeypatch.setattr(
            torch.cuda,
            "mem_get_info",
            lambda ordinal=None: (80 * _GIB, 96 * _GIB),
        )
        _install_host_timer(monkeypatch, lambda cfg, rnd: abs(cfg.width - 4) + 1.0)
        prog_key = compile_plan.ProgramKey("triton", "ext_wave31_cached_prog", "k")

        monkeypatch.setattr(
            session_module,
            "describe_compilation",
            lambda job: CompilationPlan(job, (prog_key,)),
        )
        monkeypatch.setattr(
            session_module,
            "compiled_program_available",
            lambda prog: prog == prog_key,
        )

        contract = _make_contract(component_id="flare.b12x.swiglu_mxfp8_down")
        cdir = tmp_path / "ext_warm_cache"

        def ext_jobs(cfg, device):
            return (CompileJob.create("ext_wave31_pkg.epilogue:compile_kernel", cfg.width),)

        # Cold run populates selections.json + progress.sqlite3 (discoveries_v1 + warm_declarations_v1)
        with _cpu_session(cdir, ordinal=0, compile_workers=0) as cold:
            plan = _make_plan(contract, compile_jobs=ext_jobs)
            req = plan.request(
                name="swiglu_down",
                prepare_call=lambda s: PreparedCall(run=lambda: s),
                benchmark_call=lambda s: PreparedCall(run=lambda: s, produce=lambda: None),
            )
            res_cold = cold.prepare((req,))
            assert res_cold.selections["swiglu_down"].config.width == 4

        # Warm run with compile_workers=8: forbid _compiler() pool spawn completely!
        with _cpu_session(cdir, ordinal=0, compile_workers=8) as warm:
            monkeypatch.setattr(
                warm,
                "_compiler",
                lambda: pytest.fail("CompilePool must not spawn on warm external factory hit"),
            )
            plan = _make_plan(contract, compile_jobs=ext_jobs)
            req = plan.request(
                name="swiglu_down",
                prepare_call=lambda s: PreparedCall(run=lambda: s),
                benchmark_call=lambda s: PreparedCall(run=lambda: s, produce=lambda: None),
            )
            res_warm = warm.prepare((req,))
            assert res_warm.selections["swiglu_down"].source == "cached"
            assert res_warm.selections["swiglu_down"].config.width == 4

        # 3. Even a small uncached dynamic external factory (state.key is None, <= 16 jobs)
        #    on a warm session discovers in-process WITHOUT spawning CompilePool!
        def dyn_jobs(cfg, device):
            return (CompileJob.create("ext_wave31_pkg.dynamic_mod:compile_dyn", cfg.width),)

        dyn_contract = _make_contract(
            component_id="flare.b12x.dyn_ext", widths=(2, 4), default=2
        )
        with _cpu_session(cdir, ordinal=0, compile_workers=8) as warm2:
            monkeypatch.setattr(
                warm2,
                "_compiler",
                lambda: pytest.fail("CompilePool must not spawn for small uncached external factory"),
            )
            plan = _make_plan(dyn_contract, compile_jobs=dyn_jobs)
            req = plan.request(
                name="dyn_op",
                prepare_call=lambda s: PreparedCall(run=lambda: s),
                benchmark_call=lambda s: PreparedCall(run=lambda: s, produce=lambda: None),
            )
            res_dyn = warm2.prepare((req,))
            assert res_dyn.selections["dyn_op"].config.width == 4
    finally:
        _discovery._factory_sources.cache_clear()


# ===========================================================================
# Pillar C5e: Batched Cached `comm.pcie` Collective Synchronization
# ===========================================================================


def test_c5e_batched_cached_collective_sync_and_fallback(tmp_path, monkeypatch):
    """Cached comm.pcie collectives batch into 2 exchanges instead of 2*N; misses fall back."""
    monkeypatch.delenv("FLARE_B12X_COLLECTIVE_BATCH_SYNC", raising=False)
    monkeypatch.delenv("FLARE_B12X_COLLECTIVE_FULL_GRID", raising=False)
    _install_host_timer(monkeypatch, lambda cfg, rnd: abs(cfg.width - 4) + 1.0)

    def make_bucket(query):
        size_bytes = query.rows * 16
        band_bounds = (1024, 4096, 16384)
        band = next(
            (idx for idx, upper in enumerate(band_bounds) if size_bytes <= upper),
            len(band_bounds) - 1,
        )
        return CollectiveBucket(
            identity=FrozenMapping(
                {
                    "family": "pcie_test",
                    "parameters": FrozenMapping({"op": "ar"}),
                    "eligible": tuple(
                        FrozenMapping({"width": w}) for w in (1, 2, 4, 8)
                    ),
                }
            ),
            size_bytes=size_bytes,
            grid=CollectiveGrid(upper_bytes=size_bytes, band=band),
            limit=2,
        )

    contract = _make_contract(
        component_id="comm.pcie",
        widths=(1, 2, 4, 8),
        default=1,
        collective_signature=lambda q: {"rows": q.rows, "tag": q.tag},
        collective_bucket=make_bucket,
    )
    # 12 obligations spanning full, refined, and reused grid buckets
    row_sizes = (32, 48, 64, 96, 128, 160, 192, 256, 384, 512, 768, 1024)
    builtin_bench = lambda s: PreparedCall(run=lambda: s, produce=lambda: None)

    def make_requests():
        return tuple(
            replace(
                _make_plan(contract, query=_SyntheticQuery(rows=r, tag=f"r{r}")),
                _benchmark_call=builtin_bench,
            ).request(
                name=f"ar_{r}",
                prepare_call=lambda s: PreparedCall(run=lambda: s),
                collective=CollectiveRequirement(f"comm.pcie/ar_{r}", (0, 1)),
            )
            for r in row_sizes
        )

    shared_dir = tmp_path / "pcie_batch_cache"

    # Cold run tunes and caches all 12 obligations across 2 ranks
    sessions = [
        _cpu_session(shared_dir, tuning_rank=r, tuning_ranks=(0, 1)) for r in (0, 1)
    ]
    try:
        jobs = [eng.begin(make_requests()) for eng in sessions]
        cold_results = _drive_multirank(jobs)
        for r in row_sizes:
            assert cold_results[0].selections[f"ar_{r}"].config.width == 4
            assert cold_results[1].selections[f"ar_{r}"].config.width == 4
    finally:
        for eng in sessions:
            eng.close()

    # 1. Warm run: ONLY 2 batched CollectiveTuningRequirement exchanges (batch_catalog + batch_cache)!
    steps_seen = []
    sessions = [
        _cpu_session(shared_dir, tuning_rank=r, tuning_ranks=(0, 1)) for r in (0, 1)
    ]
    try:
        jobs = [eng.begin(make_requests()) for eng in sessions]
        warm_results = _drive_multirank(
            jobs,
            on_collective_tuning=lambda reqs: steps_seen.append((reqs[0].key, reqs[0].step)),
        )
        assert [step for _, step in steps_seen] == ["batch_catalog", "batch_cache"]
        roles = set()
        for r in row_sizes:
            assert warm_results[0].selections[f"ar_{r}"].source == "cached"
            assert warm_results[0].selections[f"ar_{r}"].config.width == 4
            assert warm_results[1].selections[f"ar_{r}"].config.width == 4
            ct_rec = warm_results[0].plans[f"ar_{r}"].prepared.collective_tuning
            assert ct_rec is not None
            roles.add(ct_rec.role)
        assert {"full", "refined"} <= roles
        # Pick a non-parent leaf obligation (role != "full") so only it misses.
        leaf_name = next(
            f"ar_{r}"
            for r in row_sizes
            if warm_results[0].plans[f"ar_{r}"].prepared.collective_tuning.role != "full"
        )
        target_leaf_key = warm_results[0].plans[leaf_name].prepared.collective_tuning.key
    finally:
        for eng in sessions:
            eng.close()

    # 2. Partial miss (remove 1 leaf obligation from selections.json):
    #    other 11 still resolve in the 2 batched exchanges; ONLY the 1 miss falls back!
    cache_files = list(shared_dir.glob("*.json"))
    assert len(cache_files) == 1
    payload = json.loads(cache_files[0].read_text())
    del payload["records"][target_leaf_key]
    cache_files[0].write_text(json.dumps(payload))

    steps_seen.clear()
    sessions = [
        _cpu_session(shared_dir, tuning_rank=r, tuning_ranks=(0, 1)) for r in (0, 1)
    ]
    try:
        jobs = [eng.begin(make_requests()) for eng in sessions]
        partial_results = _drive_multirank(
            jobs,
            on_collective_tuning=lambda reqs: steps_seen.append((reqs[0].key, reqs[0].step)),
        )
        batch_steps = [s for _, s in steps_seen if s.startswith("batch_")]
        per_ob_catalog_keys = [k for k, s in steps_seen if s == "catalog"]
        assert batch_steps == ["batch_catalog", "batch_cache"]
        assert per_ob_catalog_keys == [f"comm.pcie/{leaf_name}"]
        assert partial_results[0].selections[leaf_name].config.width == 4
        assert partial_results[0].selections["ar_32"].source == "cached"
    finally:
        for eng in sessions:
            eng.close()

    # 3. Catalog disagreement on 1 obligation in batch_catalog raises ValueError
    with _cpu_session(shared_dir, tuning_rank=0, tuning_ranks=(0, 1)) as eng:
        job = eng.begin(make_requests())
        st = job.advance()
        while not st.done and st.ready_collective_tuning is None:
            if st.ready_cache is not None:
                st = job.advance(cache=(st.ready_cache, st.ready_cache))
            else:
                st = job.advance()
        local_batch = st.ready_collective_tuning
        assert local_batch.step == "batch_catalog"
        tampered_items = list(local_batch.payload["items"])
        tampered_items[0] = ("different-catalog-digest", tampered_items[0][1])
        remote_batch = replace(
            local_batch,
            payload=FrozenMapping(
                {**local_batch.payload, "items": tuple(tampered_items)}
            ),
        )
        with pytest.raises(ValueError, match="disagree on catalog"):
            job.advance(collective_tuning=(local_batch, remote_batch))

    # 4. Escape hatch FLARE_B12X_COLLECTIVE_BATCH_SYNC=0 restores per-obligation sync (24 exchanges)
    monkeypatch.setenv("FLARE_B12X_COLLECTIVE_BATCH_SYNC", "0")
    steps_seen.clear()
    sessions = [
        _cpu_session(shared_dir, tuning_rank=r, tuning_ranks=(0, 1)) for r in (0, 1)
    ]
    try:
        jobs = [eng.begin(make_requests()) for eng in sessions]
        _drive_multirank(
            jobs,
            on_collective_tuning=lambda reqs: steps_seen.append((reqs[0].key, reqs[0].step)),
        )
        assert not any(s.startswith("batch_") for _, s in steps_seen)
        assert len(steps_seen) == 24  # 12 obligations x (catalog + cache)
    finally:
        for eng in sessions:
            eng.close()


# ===========================================================================
# Pillar C5f: `progress.sqlite3` Hygiene (WAL, Warm Open, Pruning, Checkpoints)
# ===========================================================================


def test_c5f_progress_sqlite_hygiene_wal_pruning_and_checkpoint_cleanup(
    tmp_path, monkeypatch
):
    """RaceCache warm open skips FileLock+DDL, bounds ledger_v1, and cleans completed checkpoints."""
    db_path = tmp_path / "progress.sqlite3"

    # 1. Initial open sets WAL pragmas and creates all 4 required tables
    cache = RaceCache(db_path)
    try:
        assert cache.connection.execute("PRAGMA busy_timeout").fetchone()[0] == 30000
        assert cache.connection.execute("PRAGMA synchronous").fetchone()[0] == 1  # NORMAL
        assert str(cache.connection.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
        assert cache.connection.execute("PRAGMA journal_size_limit").fetchone()[0] == (64 << 20)
        tables = {
            row[0]
            for row in cache.connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert {"races_v1", "discoveries_v1", "ledger_v1", "warm_declarations_v1"} <= tables
    finally:
        cache.close()

    # 2. Warm open skips FileLock completely (zero lock contention on warm start!)
    monkeypatch.setattr(
        _race_cache,
        "FileLock",
        lambda *a, **kw: pytest.fail("Warm RaceCache open must skip FileLock"),
    )
    warm_cache = RaceCache(db_path)
    try:
        assert warm_cache._wrote is False
        # Verify warm_declarations_v1 round-trip
        warm_cache.save_warm_declaration("wk1", {"schema": 1, "winner_config": {"width": 4}})
        assert warm_cache._wrote is True
        assert warm_cache.load_warm_declaration("wk1") == {
            "schema": 1,
            "winner_config": {"width": 4},
        }

        # 3. Bounded ledger_v1 retention (default FLARE_B12X_LEDGER_MAX_PER_KEY == 4)
        monkeypatch.delenv("FLARE_B12X_LEDGER_MAX_PER_KEY", raising=False)
        monkeypatch.delenv("FLARE_B12X_LEDGER_DISABLE", raising=False)
        for i in range(12):
            warm_cache.append_ledger(
                "race-k1", shard_index=0, shard_count=1, session=f"s{i}", record={"i": i}
            )
        rows = warm_cache.ledger_records("race-k1")
        assert len(rows) == 4
        assert [r["record"]["i"] for r in rows] == [8, 9, 10, 11]

        # Custom retention bound = 2
        monkeypatch.setenv("FLARE_B12X_LEDGER_MAX_PER_KEY", "2")
        warm_cache.append_ledger(
            "race-k1", shard_index=0, shard_count=1, session="s12", record={"i": 12}
        )
        rows = warm_cache.ledger_records("race-k1")
        assert len(rows) == 2
        assert [r["record"]["i"] for r in rows] == [11, 12]

        # FLARE_B12X_LEDGER_DISABLE=1 skips inserts completely
        monkeypatch.setenv("FLARE_B12X_LEDGER_DISABLE", "1")
        warm_cache.append_ledger(
            "race-k1", shard_index=0, shard_count=1, session="s13", record={"i": 13}
        )
        assert len(warm_cache.ledger_records("race-k1")) == 2

        # Explicit passive checkpoint works
        res = warm_cache.checkpoint("PASSIVE")
        assert res is not None and len(res) == 3
    finally:
        warm_cache.close()

    # 4. End-to-end session tune deletes completed races_v1 checkpoints ONLY after SelectionCache.flush()!
    monkeypatch.delenv("FLARE_B12X_LEDGER_MAX_PER_KEY", raising=False)
    monkeypatch.delenv("FLARE_B12X_LEDGER_DISABLE", raising=False)
    monkeypatch.undo()  # restore FileLock for fresh DB creation
    _install_host_timer(monkeypatch, lambda cfg, rnd: abs(cfg.width - 4) + 1.0)

    cdir = tmp_path / "ckpt_cleanup"
    contract = _make_contract()
    flush_order = []

    with _cpu_session(cdir) as eng:
        orig_flush = eng._selection_cache().flush
        race_cache = eng._race_progress_cache()
        orig_delete = race_cache.delete

        def spy_flush():
            # Before flush completes, races_v1 checkpoint must NOT yet be deleted!
            count = race_cache.connection.execute("SELECT COUNT(*) FROM races_v1").fetchone()[0]
            flush_order.append(("flush", count))
            return orig_flush()

        def spy_delete(key):
            flush_order.append(("delete", key))
            return orig_delete(key)

        monkeypatch.setattr(eng._selection_cache(), "flush", spy_flush)
        monkeypatch.setattr(race_cache, "delete", spy_delete)

        plan = _make_plan(contract)
        req = plan.request(
            name="ckpt_op",
            prepare_call=lambda s: PreparedCall(run=lambda: s),
            benchmark_call=lambda s: PreparedCall(run=lambda: s, produce=lambda: None),
        )
        res = eng.prepare((req,))
        assert res.selections["ckpt_op"].config.width == 4
        # Delete happened strictly AFTER flush, leaving races_v1 empty!
        events = [ev for ev, _ in flush_order]
        assert "flush" in events and "delete" in events
        assert events.index("flush") < events.index("delete")
        remaining = race_cache.connection.execute("SELECT COUNT(*) FROM races_v1").fetchone()[0]
        assert remaining == 0
