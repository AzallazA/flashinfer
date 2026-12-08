"""Wave 31.4 Track D CPU unit tests for b12x preparation, cache keys, compile_pool, and hygiene.

All tests are 100% CPU-safe (run with CUDA_VISIBLE_DEVICES="") and never touch GPUs.
"""

from __future__ import annotations

import importlib
import inspect
import os
import subprocess
import sys
import types
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
import torch

from b12x._lib import compile_plan, compile_pool
from b12x._lib.compile_pool import CompilationPlan, CompileJob
from b12x._lib.scratch import scratch_buffer_spec
from b12x.preparation import (
    CollectiveRequirement,
    DetectedDevice,
    DeviceIdentity,
    FrozenMapping,
    Knob,
    MemoryRequirements,
    ParameterSpace,
    PersistentMemory,
    Plan,
    PreparationSession,
    PreparedCall,
    TuningContract,
    _collective,
    _discovery,
    _measurement,
    session as session_module,
)
from b12x.preparation._cache import SelectionCache

REPO_ROOT = Path(__file__).resolve().parents[2]
B12X_ROOT = REPO_ROOT / "flashinfer" / "experimental" / "b12x"


@dataclass(frozen=True)
class _Query:
    rows: int = 8
    tag: str = "default"


@dataclass(frozen=True)
class _Config:
    width: int = 2
    scratch_bytes: int = 0


def _fake_device(ordinal: int = 0) -> DetectedDevice:
    return DetectedDevice(
        ordinal=ordinal,
        identity=DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Test"),
        uuid=f"GPU-wave31-4-test-{ordinal}",
        max_shared_memory_per_block=101376,
        max_shared_memory_per_multiprocessor=102400,
    )


def _cpu_cache_identity(namespace: dict[str, object]) -> dict[str, object]:
    return {
        "schema_version": 23,
        "tuning_cache_version": 1,
        "measurement": "stream_gated_events_v3",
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
    tuning_rank: int = 0,
    tuning_ranks: tuple[int, ...] = (0,),
) -> PreparationSession:
    eng = PreparationSession(
        cache_dir=cache_dir,
        namespace={"suite": "wave31_4_track_d"},
        compile_workers=compile_workers,
        samples=2,
        autotune=autotune,
        cache_only=cache_only,
    )
    if ordinal is not None:
        eng.device = _fake_device(ordinal)
        eng._gpu_scope = lambda: nullcontext()
        eng._synchronize = lambda: None
    else:
        eng.device = DetectedDevice(
            None, DeviceIdentity("nvidia", (12, 0), 188, "CPU Test"), "host-cpu"
        )
    eng._cache = SelectionCache(cache_dir, _cpu_cache_identity(eng.namespace.to_dict()))
    eng._tuning_rank = tuning_rank
    eng._tuning_ranks = tuning_ranks
    return eng


def _make_contract(
    *,
    component_id: str = "test.wave31_4",
    widths: tuple[int, ...] = (1, 2, 4, 8),
    default: int = 1,
    scratch_map: dict[int, int] | None = None,
    iterate_counter: list[int] | None = None,
    collective_signature=None,
) -> TuningContract:
    scratch_map = scratch_map or {w: w * 1024 for w in widths}

    def lower(query, device, assignment):
        w = int(assignment["width"])
        return _Config(width=w, scratch_bytes=scratch_map.get(w, 0))

    contract = TuningContract(
        component_id=component_id,
        query_schema_version=1,
        config_schema_version=1,
        query_fields=frozenset({"rows", "tag"}),
        config_fields=frozenset({"width"}),
        encode_query=lambda q: {"rows": q.rows, "tag": q.tag},
        encode_config=lambda c: {"width": c.width},
        decode_config=lambda p: _Config(
            width=int(p["width"]), scratch_bytes=scratch_map.get(int(p["width"]), 0)
        ),
        validate_query=lambda q, d: None,
        validate_config=lambda q, c, d: None,
        default_config=lambda q, d: _Config(
            width=default, scratch_bytes=scratch_map.get(default, 0)
        ),
        knobs=(Knob(name="width", values=widths),),
        parameters=lambda q, d: ParameterSpace(knobs=(Knob(name="width", values=widths),)),
        materialize=lower,
        collective_signature=collective_signature,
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
    query: _Query = _Query(),
    compile_jobs=None,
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
        _materialize=lambda selection, device: selection.config,
    )


def _install_host_timer(monkeypatch, latency_fn):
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
        values = [[] for _ in calls]
        indices = tuple(range(len(calls)))
        for rnd in range(min(rounds, 3)):
            if launch_exchange is not None:
                yield from launch_exchange(indices, rnd, 0, 0)
            sample_groups = tuple((float(latency_fn(call.run(), rnd)),) for call in calls)
            if sample_exchange is not None:
                sample_groups = yield from sample_exchange(indices, rnd, 0, sample_groups)
            for idx, group in enumerate(sample_groups):
                values[idx].append(group[0])
        medians = tuple(sorted(v)[len(v) // 2] for v in values)
        race.completed_rounds = len(values[0])
        yield
        return _measurement.RaceMeasurements(medians, 0)

    monkeypatch.setattr(_measurement, "_l2_flush_fn", lambda *a, **kw: None)
    monkeypatch.setattr(_measurement, "prepare_race_steps", _prepare)
    monkeypatch.setattr(_measurement, "measure_race_steps", _measure)
    monkeypatch.setattr(_collective, "capture_benchmark_call", lambda call, **kw: call)


def _drive_multirank(jobs, *, on_collective_tuning=None):
    states = [job.advance() for job in jobs]
    while not all(st.done for st in states):
        progressed = False
        if all(st.ready_cache is not None for st in states):
            reqs = tuple(st.ready_cache for st in states)
            states = [job.advance(cache=reqs) for job in jobs]
            progressed = True
            continue
        if all(st.ready_collective_tuning is not None for st in states):
            reqs = tuple(st.ready_collective_tuning for st in states)
            if on_collective_tuning is not None:
                on_collective_tuning(reqs)
            states = [job.advance(collective_tuning=reqs) for job in jobs]
            progressed = True
            continue
        if all(st.ready_collectives for st in states):
            key = states[0].ready_collectives[0].key
            assert all(st.ready_collectives[0].key == key for st in states)
            states = [job.advance(collective_key=key) for job in jobs]
            progressed = True
            continue
        if all(st.ready_tuning for st in states):
            by_key = {}
            for st in states:
                for req in st.ready_tuning:
                    by_key.setdefault(req.key, []).append(req)
            winners = [
                min(items, key=lambda r: (r.latency_us, r.candidate_index or 0))
                for items in by_key.values()
            ]
            states = [job.advance(tuning=tuple(winners)) for job in jobs]
            progressed = True
            continue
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


# ---------------------------------------------------------------------------
# D-P0-1: Asymmetric cancellation entering batch_select_cached must not deadlock
# ---------------------------------------------------------------------------


def test_d_p0_1_asymmetric_cancellation_in_batch_select_cached_no_deadlock(
    tmp_path, monkeypatch
):
    """Rank 0 cancelled during prior non-collective op still syncs batch_catalog symmetrically."""
    monkeypatch.delenv("FLARE_B12X_COLLECTIVE_BATCH_SYNC", raising=False)
    _install_host_timer(monkeypatch, lambda cfg, rnd: abs(cfg.width - 4) + 1.0)

    local_contract = _make_contract(component_id="test.local_pre_collective", widths=(1, 2, 4))
    pcie_contract = _make_contract(
        component_id="comm.pcie",
        widths=(1, 2, 4),
        default=1,
        collective_signature=lambda q: {"rows": q.rows, "tag": q.tag},
    )

    def make_requests(cancel_hook=None):
        def local_prepare(state):
            if cancel_hook is not None:
                cancel_hook()
            return PreparedCall(run=lambda: state)

        local_req = _make_plan(local_contract, query=_Query(rows=16, tag="local")).request(
            name="local_op",
            prepare_call=local_prepare,
            benchmark_call=lambda s: PreparedCall(run=lambda: s, produce=lambda: None),
        )
        coll_reqs = tuple(
            _make_plan(pcie_contract, query=_Query(rows=r, tag=f"r{r}")).request(
                name=f"ar_{r}",
                prepare_call=lambda s: PreparedCall(run=lambda: s),
                benchmark_call=lambda s: PreparedCall(run=lambda: s, produce=lambda: None),
                collective=CollectiveRequirement(f"comm.pcie/ar_{r}", (0, 1)),
            )
            for r in (32, 64, 128)
        )
        return (local_req, *coll_reqs)

    shared_dir = tmp_path / "asym_cancel"
    sessions = [_cpu_session(shared_dir, tuning_rank=r, tuning_ranks=(0, 1)) for r in (0, 1)]
    steps_seen = []
    try:
        # Rank 0 sets _stop when finishing the preceding non-collective obligation,
        # while Rank 1 remains uncancelled as both enter terminal_collectives.
        jobs = [
            sessions[0].begin(make_requests(cancel_hook=sessions[0]._stop.set)),
            sessions[1].begin(make_requests()),
        ]
        results = _drive_multirank(
            jobs,
            on_collective_tuning=lambda reqs: steps_seen.append(
                (reqs[0].step, tuple(r.payload.get("cancel") for r in reqs))
            ),
        )
        assert ("batch_catalog", (True, False)) in steps_seen
        for r in (32, 64, 128):
            assert results[0].selections[f"ar_{r}"].source == "default"
            assert results[1].selections[f"ar_{r}"].source == "default"
            assert results[0].selections[f"ar_{r}"].config.width == 1
            assert results[1].selections[f"ar_{r}"].config.width == 1
    finally:
        for eng in sessions:
            eng.close()


# ---------------------------------------------------------------------------
# D-P0-2: warm_declarations_v1 / discovery_key env-var & winner_jobs_digest safety
# ---------------------------------------------------------------------------


def test_d_p0_2_b12x_codegen_env_snapshot_in_discovery_and_warm_keys(tmp_path, monkeypatch):
    """Codegen B12X_* env toggles invalidate discovery_key & _warm_declaration_key; runtime/log/dir vars do not."""
    monkeypatch.setattr(_discovery, "_compiler_context", lambda cc: ("toolchain", cc))
    monkeypatch.setattr(_discovery, "_factory_sources", lambda factories: "src_fp")
    _discovery._discovery_header.cache_clear()

    dev = _fake_device(0)
    payload = FrozenMapping({"width": 4})
    cands = [(payload, payload, (CompileJob.create("b12x.norm.vision:_compile", 4),))]
    contract = _make_contract()
    plan = _make_plan(contract)
    encoded_q = FrozenMapping(contract.encode_query(plan.query))

    with _cpu_session(tmp_path) as eng:
        # Clean baseline
        for k in (
            "B12X_MLA_PREFILL_PREDEQ_LOP3",
            "B12X_CACHE_DIR",
            "B12X_TUNING_CACHE_DIR",
            "B12X_COMPILE_CACHE_DIR",
            "B12X_LOG_CUTE_COMPILES",
            "B12X_ENGINE_STARTED",
            "B12X_TIMING",
        ):
            monkeypatch.delenv(k, raising=False)

        d0 = _discovery.discovery_key(cands, dev)
        w0 = eng._warm_declaration_key(plan, encoded_q)
        assert d0 is not None and w0 is not None

        # Purely runtime/cache-dir/logging vars MUST NOT cause cache misses!
        monkeypatch.setenv("B12X_CACHE_DIR", "/tmp/a")
        monkeypatch.setenv("B12X_TUNING_CACHE_DIR", "/tmp/b")
        monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", "/tmp/c")
        monkeypatch.setenv("B12X_LOG_CUTE_COMPILES", "1")
        monkeypatch.setenv("B12X_ENGINE_STARTED", "1")
        monkeypatch.setenv("B12X_TIMING", "1")
        assert _discovery.discovery_key(cands, dev) == d0
        assert eng._warm_declaration_key(plan, encoded_q) == w0

        # Codegen env switch MUST invalidate both discovery_key and _warm_declaration_key!
        monkeypatch.setenv("B12X_MLA_PREFILL_PREDEQ_LOP3", "0")
        d1 = _discovery.discovery_key(cands, dev)
        w1 = eng._warm_declaration_key(plan, encoded_q)
        assert d1 != d0
        assert w1 != w0

        # Unchanged env stays 100% stable (warm hit).
        assert _discovery.discovery_key(cands, dev) == d1
        assert eng._warm_declaration_key(plan, encoded_q) == w1


def test_d_p0_2_winner_jobs_digest_verified_before_accepting_cached_programs(
    tmp_path, monkeypatch
):
    """Changing winner_jobs args/factory rejects cached winner_programs and re-describes cleanly."""
    from b12x._lib import program_cache

    monkeypatch.setattr(program_cache, "stack_limit_bytes", lambda: 1024)
    monkeypatch.setattr(
        program_cache, "reclaim_device_memory", lambda keep, *, stack_limit: None
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda ordinal=None: (80 << 30, 96 << 30))
    _install_host_timer(monkeypatch, lambda cfg, rnd: abs(cfg.width - 4) + 1.0)

    described_jobs = []
    prog_v1 = compile_plan.ProgramKey("triton", "prog_v1", "k1")
    prog_v2 = compile_plan.ProgramKey("triton", "prog_v2", "k2")

    def fake_describe(job):
        described_jobs.append(job)
        key = prog_v1 if job.args[0] == "v1" else prog_v2
        return CompilationPlan(job, (key,))

    monkeypatch.setattr(session_module, "describe_compilation", fake_describe)
    monkeypatch.setattr(
        session_module,
        "compiled_program_available",
        lambda prog: prog in (prog_v1, prog_v2),
    )
    monkeypatch.setattr(_discovery, "_factory_sources", lambda factories: "fixed_sources")
    monkeypatch.setattr(session_module, "_factory_sources", lambda factories: "fixed_sources")

    contract = _make_contract(component_id="test.winner_jobs_digest")
    cdir = tmp_path / "winner_digest"

    def jobs_v1(cfg, device):
        return (CompileJob.create("b12x.norm.vision:_compile", "v1", cfg.width),)

    def jobs_v2(cfg, device):
        return (CompileJob.create("b12x.norm.vision:_compile", "v2", cfg.width),)

    # 1. Cold run populates warm_declarations_v1 with winner_jobs_digest for v1.
    with _cpu_session(cdir, ordinal=0) as cold:
        plan = _make_plan(contract, compile_jobs=jobs_v1)
        req = plan.request(
            name="op",
            prepare_call=lambda s: PreparedCall(run=lambda: s),
            benchmark_call=lambda s: PreparedCall(run=lambda: s, produce=lambda: None),
        )
        res = cold.prepare((req,))
        assert res.selections["op"].config.width == 4
        assert prog_v1 in res.plans["op"].prepared.programs

    # 2. Warm run with identical winner_jobs (v1) skips describe_compilation completely!
    described_jobs.clear()
    with _cpu_session(cdir, ordinal=0) as warm_same:
        plan = _make_plan(contract, compile_jobs=jobs_v1)
        req = plan.request(
            name="op",
            prepare_call=lambda s: PreparedCall(run=lambda: s),
            benchmark_call=lambda s: PreparedCall(run=lambda: s, produce=lambda: None),
        )
        res = warm_same.prepare((req,))
        assert res.selections["op"].source == "cached"
        assert described_jobs == []
        assert prog_v1 in res.plans["op"].prepared.programs

    # 3. Warm run with DIFFERENT winner_jobs (v2, same len==1) MUST reject cached winner_programs
    #    and re-describe v2!
    described_jobs.clear()
    with _cpu_session(cdir, ordinal=0) as warm_diff:
        plan = _make_plan(contract, compile_jobs=jobs_v2)
        req = plan.request(
            name="op",
            prepare_call=lambda s: PreparedCall(run=lambda: s),
            benchmark_call=lambda s: PreparedCall(run=lambda: s, produce=lambda: None),
        )
        res = warm_diff.prepare((req,))
        assert res.selections["op"].source == "cached"
        assert len(described_jobs) == 1
        assert described_jobs[0].args == ("v2", 4)
        assert prog_v2 in res.plans["op"].prepared.programs


# ---------------------------------------------------------------------------
# D-SemLeak: CompilePool.close() leaves zero leaked POSIX semaphores on os._exit(0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("terminate", [False, True])
def test_d_semleak_compile_pool_close_zero_leaked_semaphores(terminate):
    """CompilePool.close() releases _activity so os._exit(0) reports zero leaked semaphores."""
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        PYTHONPATH=f"{REPO_ROOT}:{REPO_ROOT / 'flashinfer' / 'experimental'}",
    )
    script = f"""
import os
from b12x._lib.compile_pool import CompilePool
pool = CompilePool(
    workers=2,
    device_ordinal=0,
    compute_capability=(12, 0),
    device_uuid="gpu-semleak-test",
    product_name="test",
    sm_count=188,
    max_shared_memory_per_block=101376,
    max_shared_memory_per_multiprocessor=102400,
)
pool.close(terminate={terminate})
assert pool._activity is None
assert pool._workers == ()
assert pool.active_compilations == 0
summary = pool.summary()
assert summary.peak_parallel_cute_compilations == 0
os._exit(0)
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "leaked semaphore" not in proc.stderr, proc.stderr


# ---------------------------------------------------------------------------
# D-P1-1..P1-6: Complete env-var cache keys across W4A8, DenseGEMM, MLA, DSA
# ---------------------------------------------------------------------------


def test_d_p1_1_w4a8_env_key_tracks_dynamic_tile_m_128_below_128_tokens(monkeypatch):
    """D-P1-1: _fused_moe_env_key includes w309_w4a8/w312_w4a8 when dynamic_tile_m==128 even if num_tokens<128."""
    from b12x.moe.fused_moe import _preparation as moe_prep

    q = {"quant_mode": "w4a8_mx", "num_tokens": 32}
    cfg = {"backend": "dynamic", "dynamic_tile_m": 128}

    monkeypatch.setenv("B12X_W4A8_K128_BID_MIN_M", "64")
    k0 = moe_prep._fused_moe_env_key(q, cfg, 0)
    monkeypatch.setenv("B12X_W4A8_K128_BID_MIN_M", "128")
    k1 = moe_prep._fused_moe_env_key(q, cfg, 0)
    assert k0 != k1

    monkeypatch.setenv("B12X_W4A8_LDSM_PINGPONG", "0")
    k2 = moe_prep._fused_moe_env_key(q, cfg, 0)
    monkeypatch.setenv("B12X_W4A8_LDSM_PINGPONG", "1")
    k3 = moe_prep._fused_moe_env_key(q, cfg, 0)
    assert k2 != k3


def test_d_p1_2_w4a8_ldmatrix_fused_mma_cache_key_compat(monkeypatch):
    """D-P1-2: _get_dynamic_kernel keys w4a8_ldmatrix_fused_mma only when disabled (preserves default cubins)."""
    src = (B12X_ROOT / "moe/fused_moe/_impl.py").read_text(encoding="utf-8")
    assert "w4a8_ldmatrix_fused_mma_disabled" in src
    assert 'is_w4a8 and not w4a8_ldmatrix_fused_mma_enabled()' in src
    assert '("w4a8_ldmatrix_fused_mma", False)' in src


def test_d_p1_3_dense_gemm_and_blockscaled_env_context_keys(monkeypatch):
    """D-P1-3: _packed_pdl_key tracks V1_QC; dense GEMM @program_cache functions share _dense_gemm_env_context_key."""
    from b12x._lib.dense_gemm import compile as dg_compile
    from b12x._lib.dense_gemm import config as dg_config
    from b12x._lib.dense_gemm import preparation as dg_prep
    from b12x.gemm.blockscaled import _preparation as bs_prep

    # blockscaled _packed_pdl_key includes _prefill_128x256_v1_qc_enabled()
    monkeypatch.setenv("B12X_MXFP8_PREFILL128X256_V1_QC", "0")
    b0 = bs_prep._packed_pdl_key({}, {}, {}, {}, 0, 188, (12, 0))
    monkeypatch.setenv("B12X_MXFP8_PREFILL128X256_V1_QC", "1")
    b1 = bs_prep._packed_pdl_key({}, {}, {}, {}, 0, 188, (12, 0))
    assert b0 != b1

    # Shared context_key attached to dense GEMM program caches
    assert dg_compile._get_compiled_dense_gemm._context_key is dg_config._dense_gemm_env_context_key
    assert dg_prep._compile_dense_lowering._context_key is dg_config._dense_gemm_env_context_key

    for env_var, v0, v1 in (
        ("B12X_MXFP8_PREFILL128X256_V1_QC", "0", "1"),
        ("B12X_MXFP8_PREFILL128X256_QUANTIZE_C", "0", "1"),
        ("B12X_DENSE_GEMM_EXACT_SWIZZLE", "0", "1"),
        ("B12X_DENSE_GEMM_OOB_TILE_SKIP", "0", "1"),
        ("B12X_DENSE_GEMM_BK64_MIN_K", "512", "1024"),
    ):
        monkeypatch.setenv(env_var, v0)
        c0 = dg_config._dense_gemm_env_context_key()
        monkeypatch.setenv(env_var, v1)
        c1 = dg_config._dense_gemm_env_context_key()
        assert c0 != c1, env_var


def test_d_p1_4_mla_prefill_w312_env_key(monkeypatch):
    """D-P1-4: _compressed_sparse_mla_pdl_key tracks w312_mla flags on prefill/extend/verify/draft_extend."""
    from b12x.attention.compressed_sparse_mla import _preparation as mla_prep

    for mode in ("prefill", "extend", "verify", "draft_extend"):
        for env_var in (
            "B12X_MLA_PREFILL_PREDEQ_LOP3",
            "B12X_MLA_PREFILL_NVFP4_B2",
            "B12X_MLA_PREFILL_QK_PRMT",
        ):
            monkeypatch.setenv(env_var, "0")
            k0 = mla_prep._compressed_sparse_mla_pdl_key({"mode": mode}, {}, 0)
            monkeypatch.setenv(env_var, "1")
            k1 = mla_prep._compressed_sparse_mla_pdl_key({"mode": mode}, {}, 0)
            assert k0 != k1, (mode, env_var)

    # Decode mode omits w312_mla
    monkeypatch.setenv("B12X_MLA_PREFILL_PREDEQ_LOP3", "0")
    kd0 = mla_prep._compressed_sparse_mla_pdl_key({"mode": "decode"}, {}, 0)
    monkeypatch.setenv("B12X_MLA_PREFILL_PREDEQ_LOP3", "1")
    kd1 = mla_prep._compressed_sparse_mla_pdl_key({"mode": "decode"}, {}, 0)
    assert kd0 == kd1


def test_d_p1_5_and_p1_6_dsa_mxfp4_prefill_threshold_and_sm_override(monkeypatch):
    """D-P1-5: is_prefill_mq triggers at max_q_rows>=8; D-P1-6: B12X_DSA_MXFP4_SM_COUNT overrides eff_sms."""
    from b12x.attention.dsa_indexer import _mxfp4_preparation as dsa_mprep
    from b12x.attention.dsa_indexer import mxfp4 as dsa_mxfp4

    # D-P1-5: max_q_rows == 8 includes w312_mq flags
    monkeypatch.setenv("B12X_DSA_MQ_NAT_ALIGN", "0")
    k0 = dsa_mprep._fused_mxfp4_env_key({"max_q_rows": 8}, {}, 0)
    monkeypatch.setenv("B12X_DSA_MQ_NAT_ALIGN", "1")
    k1 = dsa_mprep._fused_mxfp4_env_key({"max_q_rows": 8}, {}, 0)
    assert k0 != k1

    # D-P1-6: _compile_multiquery_dense honors B12X_DSA_MXFP4_SM_COUNT when set,
    # and passes sm_count=eff_sms when unset.
    captured_sm_counts = []
    orig_cls = dsa_mxfp4.MultiQueryFusedMXFP4

    class _StopCompile(Exception):
        pass

    def spy_ctor(*args, **kwargs):
        obj = orig_cls(*args, **kwargs)
        captured_sm_counts.append((kwargs.get("sm_count"), obj.sm_count))
        raise _StopCompile()

    monkeypatch.setattr(dsa_mxfp4, "MultiQueryFusedMXFP4", spy_ctor)
    query = types.SimpleNamespace(num_q_heads=32, page_size=64)

    monkeypatch.delenv("B12X_DSA_MXFP4_SM_COUNT", raising=False)
    with pytest.raises(_StopCompile):
        dsa_mprep._compile_multiquery_dense(query, 8, 64, {"effective_sms": 170})
    assert captured_sm_counts[-1] == (170, 170)

    monkeypatch.setenv("B12X_DSA_MXFP4_SM_COUNT", "144")
    with pytest.raises(_StopCompile):
        dsa_mprep._compile_multiquery_dense(query, 8, 64, {"effective_sms": 170})
    assert captured_sm_counts[-1] == (None, 144)


# ---------------------------------------------------------------------------
# D-P1-7..P1-11: Preparation engine hardening
# ---------------------------------------------------------------------------


def test_d_p1_7_per_job_autotune_false_honored_over_warm_declaration(tmp_path, monkeypatch):
    """D-P1-7: Per-job autotune=False skips warm declaration lookup and uses default."""
    _install_host_timer(monkeypatch, lambda cfg, rnd: abs(cfg.width - 4) + 1.0)
    contract = _make_contract(widths=(1, 2, 4, 8), default=1)
    cdir = tmp_path / "per_job_autotune"

    # Seed cache with winner width=4
    with _cpu_session(cdir, autotune=True, cache_only=False) as seed:
        plan = _make_plan(contract)
        req = plan.request(
            name="op",
            prepare_call=lambda s: PreparedCall(run=lambda: s),
            benchmark_call=lambda s: PreparedCall(run=lambda: s, produce=lambda: None),
        )
        res = seed.prepare((req,))
        assert res.selections["op"].config.width == 4

    # New session with autotune=True, cache_only=False, calling prepare(..., autotune=False)
    with _cpu_session(cdir, autotune=True, cache_only=False) as eng:
        plan = _make_plan(contract)
        req = plan.request(
            name="op",
            prepare_call=lambda s: PreparedCall(run=lambda: s),
            benchmark_call=lambda s: PreparedCall(run=lambda: s, produce=lambda: None),
        )
        res = eng.prepare((req,), autotune=False)
        assert res.selections["op"].source == "default"
        assert res.selections["op"].config.width == 1


def test_d_p1_8_save_warm_declaration_extracts_factories_from_compiled(tmp_path, monkeypatch):
    """D-P1-8: _save_warm_declaration gets factories from obligation.compiled when obligation.jobs is empty."""
    contract = _make_contract(widths=(1, 2), default=1)
    plan = _make_plan(contract)
    req = plan.request(name="op", prepare_call=lambda s: PreparedCall(run=lambda: s))
    saved = []

    with _cpu_session(tmp_path) as eng:
        job = eng.begin((req,))
        try:
            config = plan.contract.default_config(plan.query, eng.device.identity)
            configuration = plan.contract.configure(plan.query, device=eng.device.identity)
            ob = session_module._Obligation(req, configuration, requests=(req,))
            ob.candidates = [(FrozenMapping({"width": 1}), config)]
            ob.candidate_program_identity = "cand_id"
            payload = job._payload(ob, config)
            prog = compile_plan.ProgramKey("triton", "k1", "n1")
            cj = CompileJob.create("b12x.norm.vision:_compile", 1)
            # Simulate _described_candidates hit: compiled & programs populated, jobs EMPTY!
            ob.compiled[payload] = (CompilationPlan(cj, (prog,)),)
            ob.programs[payload] = frozenset({prog})
            ob.jobs.clear()

            monkeypatch.setattr(
                eng._race_progress_cache(),
                "save_warm_declaration",
                lambda key, rec: saved.append((key, rec)),
            )
            monkeypatch.setattr(session_module, "_factory_sources", lambda f: f"fp:{f}")
            monkeypatch.setattr(_discovery, "_compiler_context", lambda cc: ("tc", cc))

            sel = job._selection(ob, config, "tuned", FrozenMapping({"width": 1}))
            job._save_warm_declaration(ob, sel)
            assert len(saved) == 1
            assert saved[0][1]["factories"] == ["b12x.norm.vision:_compile"]
            assert saved[0][1]["winner_jobs_digest"] is not None

            # Fail closed: if compiled & jobs are empty while programs is non-empty, MUST NOT save!
            saved.clear()
            ob.compiled.clear()
            ob.jobs.clear()
            job._save_warm_declaration(ob, sel)
            assert saved == []
        finally:
            job.close()


def test_d_p1_9_persistent_envelope_exact_gates_warm_memory_envelope(tmp_path, monkeypatch):
    """D-P1-9: Uncovered persistent memory sets persistent_envelope_exact=False and falls back to full enumeration."""
    _install_host_timer(monkeypatch, lambda cfg, rnd: abs(cfg.width - 2) + 1.0)
    scratch_map = {1: 1024, 2: 4096, 4: 16384, 8: 65536}

    def run_case(cdir: Path, persist_by_width: dict[int, int]):
        def mem_fn(cfg, device):
            p = (
                (PersistentMemory("extra_buf", persist_by_width[cfg.width]),)
                if cfg.width in persist_by_width
                else ()
            )
            return MemoryRequirements(
                scratch=(
                    scratch_buffer_spec(
                        f"s_{cfg.width}", nbytes=cfg.scratch_bytes, device=torch.device("cpu")
                    ),
                ),
                persistent=p,
            )

        # Cold run
        c_cold = _make_contract(widths=(1, 2, 4, 8), default=1, scratch_map=scratch_map)
        p_cold = _make_plan(c_cold, memory_fn=mem_fn)
        r_cold = p_cold.request(
            name="op",
            prepare_call=lambda s: PreparedCall(run=lambda: s),
            benchmark_call=lambda s: PreparedCall(run=lambda: s, produce=lambda: None),
        )
        with _cpu_session(cdir) as eng:
            env_cold = eng.candidate_memory_envelope((r_cold,))
            eng.prepare((r_cold,))

        # Warm run
        iters = []
        c_warm = _make_contract(
            widths=(1, 2, 4, 8),
            default=1,
            scratch_map=scratch_map,
            iterate_counter=iters,
        )
        p_warm = _make_plan(c_warm, memory_fn=mem_fn)
        r_warm = p_warm.request(
            name="op",
            prepare_call=lambda s: PreparedCall(run=lambda: s),
            benchmark_call=lambda s: PreparedCall(run=lambda: s, produce=lambda: None),
        )
        with _cpu_session(cdir) as eng:
            env_warm = eng.candidate_memory_envelope((r_warm,))
            return env_cold, env_warm, len(iters)

    # Case 1: Width 4 (neither winner=2 nor max_assign=8) has persistent memory -> must fall back!
    cold1, warm1, iters1 = run_case(tmp_path / "uncovered", {4: 8192})
    assert cold1.pending_persistent_nbytes == 8192
    assert warm1.pending_persistent_nbytes == 8192
    assert warm1.scratch_nbytes == 65536
    assert iters1 == 1

    # Case 2: Winner=2 covers all persistent memory (width 4 has <= width 2) -> warm fast path hits!
    cold2, warm2, iters2 = run_case(tmp_path / "covered", {2: 8192, 4: 4096})
    assert cold2.pending_persistent_nbytes == 8192
    assert warm2.pending_persistent_nbytes == 8192
    assert warm2.scratch_nbytes == 65536
    assert iters2 == 0


def test_d_p1_11_external_closure_resolves_literal_and_rejects_unresolvable_dynamic_imports(
    tmp_path, monkeypatch
):
    """D-P1-11: _external_closure hashes literal dynamic import targets and fails closed on relative non-literal ones."""
    pkg_root = tmp_path / "ext_root"
    pkg_dir = pkg_root / "ext_dyn_w314"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text("")
    abs_target = pkg_dir / "abs_target.py"
    abs_target.write_text("VAL = 1\n")
    rel_target = pkg_dir / "rel_target.py"
    rel_target.write_text("VAL = 10\n")
    (pkg_dir / "abs_caller.py").write_text(
        "import importlib\n"
        "def compile_fn():\n"
        "    return importlib.import_module('ext_dyn_w314.abs_target')\n"
    )
    (pkg_dir / "rel_literal_caller.py").write_text(
        "import importlib\n"
        "def compile_fn():\n"
        "    return importlib.import_module('.rel_target', 'ext_dyn_w314')\n"
    )
    (pkg_dir / "rel_dynamic_caller.py").write_text(
        "import importlib\n"
        "def compile_fn():\n"
        "    return importlib.import_module('.rel_target', __package__)\n"
    )

    monkeypatch.syspath_prepend(str(pkg_root))
    importlib.invalidate_caches()
    _discovery._factory_sources.cache_clear()
    try:
        # 1. Literal absolute dynamic import target IS hashed in closure
        fp1 = _discovery._factory_sources(("ext_dyn_w314.abs_caller:compile_fn",))
        assert isinstance(fp1, str) and len(fp1) == 64
        abs_target.write_text("VAL = 2\n")
        _discovery._factory_sources.cache_clear()
        fp2 = _discovery._factory_sources(("ext_dyn_w314.abs_caller:compile_fn",))
        assert isinstance(fp2, str) and fp2 != fp1

        # 2. Literal relative dynamic import with literal package IS resolved & hashed
        _discovery._factory_sources.cache_clear()
        rfp1 = _discovery._factory_sources(("ext_dyn_w314.rel_literal_caller:compile_fn",))
        assert isinstance(rfp1, str) and len(rfp1) == 64
        rel_target.write_text("VAL = 20\n")
        _discovery._factory_sources.cache_clear()
        rfp2 = _discovery._factory_sources(("ext_dyn_w314.rel_literal_caller:compile_fn",))
        assert isinstance(rfp2, str) and rfp2 != rfp1

        # 3. Unresolvable relative dynamic import (non-literal package) fails closed (None)
        _discovery._factory_sources.cache_clear()
        assert (
            _discovery._factory_sources(("ext_dyn_w314.rel_dynamic_caller:compile_fn",))
            is None
        )
    finally:
        _discovery._factory_sources.cache_clear()


# ---------------------------------------------------------------------------
# P1-12 invariant & D-P2 cleanup checks
# ---------------------------------------------------------------------------


def test_p1_12_maybe_reclaim_fast_path_keeps_force_gc_false():
    """P1-12 constraint: _maybe_reclaim_device_pressure fast path must not pass force_gc=True."""
    src = inspect.getsource(session_module.PreparationJob._maybe_reclaim_device_pressure)
    assert "force_gc=True" not in src


def test_d_p2_1_mla_merge_flat_launch_zero_rows_guard():
    """D-P2-1: _sparse_mla_split_decode_merge_flat_launch returns None safely for 0-row output."""
    from b12x.attention._shared.mla import merge as mla_merge

    tmp_output = torch.empty((0, 16, 2, 512), dtype=torch.bfloat16)
    tmp_lse = torch.empty((0, 16, 2), dtype=torch.float32)
    num_chunks = torch.zeros((1,), dtype=torch.int32)
    output = torch.empty((0, 16, 512), dtype=torch.bfloat16)
    res = mla_merge._sparse_mla_split_decode_merge_flat_launch(
        tmp_output,
        tmp_lse,
        num_chunks,
        output,
        tmp_lse,
        tmp_output,
        tmp_lse,
        output,
        2,
        False,
    )
    assert res is None


def test_d_p2_2_to_4_hygiene_checks():
    """D-P2-2..4: dead SWA params/branches, stale W4A8 comments, and leftover EOF banner cleaned."""
    from b12x.attention._shared.mla import prefill_mg

    swa_sig = inspect.signature(prefill_mg.s6_s1_pv_qk_interleaved_swa_mg2)
    assert "predeq_lop3" not in swa_sig.parameters
    assert "nvfp4_b2" not in swa_sig.parameters

    s1_src = inspect.getsource(prefill_mg.s1_qk_dsv41_source_mg2)
    assert "swa_qk_sel" not in s1_src

    p1_src = (B12X_ROOT / "moe/_shared/kernels/w4a8_phase1.py").read_text(encoding="utf-8")
    p2_src = (B12X_ROOT / "moe/_shared/kernels/w4a8_phase2.py").read_text(encoding="utf-8")
    assert "compute_m == 128" not in p1_src
    assert "compute_m == 128" not in p2_src
    assert "compute_m >= k128_bid_min_m" in p1_src
    assert "compute_m >= k128_bid_min_m" in p2_src

    pf_src = (B12X_ROOT / "_lib/dense_gemm/_prefill_128x256.py").read_text(encoding="utf-8")
    assert "PF30.9-4C" not in pf_src
