"""CPU-only regression tests for Wave 15.2 audit bugfixes and hardening."""

from __future__ import annotations

import gc
import inspect
import threading
from contextlib import nullcontext
from dataclasses import replace
from types import MappingProxyType, SimpleNamespace

import pytest
import torch

from b12x.preparation import FrozenMapping


# ---------------------------------------------------------------------------
# P0-1 & P1-6: split-K stream slot isolation, locking, LRU capture map,
# device.index handling, and GroupedWoaTCGemvKernel 4-slot flags.
# ---------------------------------------------------------------------------


def test_select_tc_splitk_stream_slot_concurrent_captures_lru_and_threads(monkeypatch):
    import cuda.bindings.driver as cuda

    from b12x.gemm.bf16_gemv import _tensor_core as tc

    tc._TC_CAPTURE_STREAMS.clear()
    tc._TC_EAGER_STREAMS.clear()

    stream_caps: dict[int, int | None] = {}

    def fake_capture_info(stream_handle):
        ptr = int(stream_handle)
        cap_id = stream_caps.get(ptr)
        if cap_id is None:
            return (
                cuda.CUresult.CUDA_SUCCESS,
                cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE,
                0,
            )
        return (
            cuda.CUresult.CUDA_SUCCESS,
            cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE,
            cap_id,
        )

    monkeypatch.setattr(tc.cuda, "cuStreamGetCaptureInfo", fake_capture_info)

    # Interleaved concurrent captures on the same device must not clobber each other.
    stream_caps[1001] = 10
    stream_caps[1002] = 10
    stream_caps[2001] = 20
    stream_caps[2002] = 20
    assert tc.select_tc_splitk_stream_slot(0, 1001) == 0
    assert tc.select_tc_splitk_stream_slot(0, 2001) == 0
    assert tc.select_tc_splitk_stream_slot(0, 1002) == 1
    assert tc.select_tc_splitk_stream_slot(0, 2002) == 1
    assert tc.select_tc_splitk_stream_slot(0, 1001) == 0
    assert tc.select_tc_splitk_stream_slot(0, 1002) == 1
    assert tc.select_tc_splitk_stream_slot(0, 2002) == 1

    # Exceeding 4 streams inside one capture raises cleanly.
    for extra in (1003, 1004):
        stream_caps[extra] = 10
    assert tc.select_tc_splitk_stream_slot(0, 1003) == 2
    assert tc.select_tc_splitk_stream_slot(0, 1004) == 3
    stream_caps[1005] = 10
    with pytest.raises(RuntimeError, match="split-K stream pool exhausted"):
        tc.select_tc_splitk_stream_slot(0, 1005)

    # Bounded LRU eviction caps _TC_CAPTURE_STREAMS at _TC_CAPTURE_STREAMS_MAX_ENTRIES.
    for i in range(tc._TC_CAPTURE_STREAMS_MAX_ENTRIES + 20):
        ptr = 5000 + i
        stream_caps[ptr] = 1000 + i
        assert tc.select_tc_splitk_stream_slot(0, ptr) == 0
    assert len(tc._TC_CAPTURE_STREAMS) == tc._TC_CAPTURE_STREAMS_MAX_ENTRIES

    # Multi-threaded eager and capture slot selection stays consistent.
    errors: list[BaseException] = []

    def worker(tid: int):
        try:
            cap_id = 9000 + tid
            for s in range(4):
                ptr = 100_000 + tid * 10 + s
                stream_caps[ptr] = cap_id
                assert tc.select_tc_splitk_stream_slot(0, ptr) == s
            for s in range(4):
                assert tc.select_tc_splitk_stream_slot(0, 200_000 + tid * 10 + s) in range(
                    tc._TC_SPLITK_MAX_STREAMS
                )
        except BaseException as exc:  # pragma: no cover - error collector
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []


def test_tc_splitk_device_ordinal_resolves_current_cuda_device(monkeypatch):
    from b12x.gemm.bf16_gemv._tensor_core import _tc_splitk_device_ordinal

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    assert _tc_splitk_device_ordinal(torch.device("cuda")) == 3
    assert _tc_splitk_device_ordinal(torch.device("cuda:1")) == 1
    assert _tc_splitk_device_ordinal(torch.device("cuda:0")) == 0
    assert _tc_splitk_device_ordinal(torch.device("cpu")) == 0


def test_woa_tc_gemv_flags_4slot_isolation_and_device_key(monkeypatch):
    import cuda.bindings.driver as cuda

    from b12x.gemm.bf16_gemv import _tensor_core as tc
    from b12x.gemm.wo_projection import _tc_gemv as woa

    woa._WOA_FLAGS_CACHE.clear()
    tc._TC_CAPTURE_STREAMS.clear()
    tc._TC_EAGER_STREAMS.clear()

    assert woa.wo_a16_tc_gemv_flags_bytes(2, 1024, split_k=1) == 0
    assert woa.wo_a16_tc_gemv_flags_bytes(2, 1024, split_k=2) == 4 * 128 * 4

    with torch.inference_mode():
        flags = woa.cached_wo_a16_tc_gemv_flags(torch.device("cpu"), 2, 1024, 4096, 2)
    assert flags.shape == (4, 128)
    assert flags.dtype == torch.uint32
    assert not flags.is_inference()
    assert int(flags.sum().item()) == 0
    assert woa.cached_wo_a16_tc_gemv_flags(torch.device("cpu"), 2, 1024, 4096, 2) is flags

    # Verify _resolve_woa_flags picks disjoint rows for concurrent streams.
    monkeypatch.setattr(
        tc.cuda,
        "cuStreamGetCaptureInfo",
        lambda _s: (
            cuda.CUresult.CUDA_SUCCESS,
            cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE,
            777,
        ),
    )
    row0 = woa._resolve_woa_flags(0, flags, 0x1110)
    row1 = woa._resolve_woa_flags(0, flags, 0x2220)
    assert row0.shape == (128,)
    assert row1.shape == (128,)
    assert row0.data_ptr() == flags[0].data_ptr()
    assert row1.data_ptr() == flags[1].data_ptr()
    assert row0.data_ptr() != row1.data_ptr()

    # 1D direct tensor passes through untouched.
    direct = torch.zeros((128,), dtype=torch.uint32)
    assert woa._resolve_woa_flags(0, direct, 0x1110) is direct

    # Device index None on CUDA keys by torch.cuda.current_device(), not 0.
    from b12x.gemm.blockscaled import _mxfp8_tc_gemv as mxfp8_tc
    from b12x.gemm.blockscaled import _nvfp4_tc_gemv as nvfp4_tc

    real_zeros = torch.zeros
    real_empty = torch.empty
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda shape, *a, dtype=None, device=None, **kw: real_zeros(
            shape, *a, dtype=dtype, device="cpu", **kw
        ),
    )
    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, *a, dtype=None, device=None, **kw: real_empty(
            shape, *a, dtype=dtype, device="cpu", **kw
        ),
    )
    woa._WOA_FLAGS_CACHE.clear()
    mxfp8_tc._FLAGS_CACHE.clear()
    nvfp4_tc._FLAGS_CACHE.clear()
    tc._TC_SPLITK_BUFFERS.clear()
    tc._TC_SPLITK_SCRATCH_POOLS.clear()
    tc._TC_SPLITK_FLAGS_POOLS.clear()

    _ = woa.cached_wo_a16_tc_gemv_flags(torch.device("cuda"), 2, 1024, 4096, 4)
    assert (2, 2, 1024, 4096, 4) in woa._WOA_FLAGS_CACHE
    assert (0, 2, 1024, 4096, 4) not in woa._WOA_FLAGS_CACHE

    _ = mxfp8_tc.cached_mxfp8_tc_gemv_flags(torch.device("cuda"), 256, 512, 2, 16)
    assert (2, 256, 512, 2, 16) in mxfp8_tc._FLAGS_CACHE
    assert (0, 256, 512, 2, 16) not in mxfp8_tc._FLAGS_CACHE

    _ = nvfp4_tc.cached_nvfp4_tc_gemv_flags(torch.device("cuda"), 256, 512, 2, 16)
    assert (2, 256, 512, 2, 16) in nvfp4_tc._FLAGS_CACHE
    assert (0, 256, 512, 2, 16) not in nvfp4_tc._FLAGS_CACHE

    _ = tc.tc_splitk_buffers(torch.device("cuda"), 8, 256, 512, 2)
    assert (2, 256, 512, 1, 2) in tc._TC_SPLITK_BUFFERS
    assert (0, 256, 512, 1, 2) not in tc._TC_SPLITK_BUFFERS


# ---------------------------------------------------------------------------
# P0-2: Lazy PCIeTwoShotBF16 capture guard, materialize() retention,
# finalist cleanup, and cross-rank consensus before release_storage().
# ---------------------------------------------------------------------------


def test_lazy_twoshot_capture_guard_materialize_retention_and_consensus(monkeypatch):
    from b12x.comm.pcie import _twoshot_preparation as ts_prep
    from b12x.comm.pcie import pcie_twoshot_bf16 as twoshot_mod
    from b12x.comm.pcie.pcie_twoshot_bf16 import PCIeTwoShotBF16, _make_layout
    from b12x.preparation import _collective as collective
    from b12x.preparation.session import _Trial
    from b12x.preparation.types import CollectiveRequirement, FinalistPolicy
    from tests.experimental.b12x.comm.test_pcie_twoshot_lazy import _make_lazy_runtime

    runtime, _, _, _, close_calls = _make_lazy_runtime(monkeypatch, max_rows=1024)
    runtime.ensure_allocated()

    # 1) release_storage() refuses to run inside capture context.
    runtime._capture_context_depth = 1
    with pytest.raises(RuntimeError, match="during capture"):
        runtime.release_storage()
    runtime._capture_context_depth = 0
    assert runtime._allocated
    assert close_calls == []

    # 2) materialize() registers the created _TwoShotExecutionState in _retained_states.
    inp = torch.empty(1024, dtype=torch.bfloat16)
    query = ts_prep.query_from_runtime(
        runtime,
        surface="PCIeTwoShotBF16.all_reduce",
        call={"inp": inp, "transport": "push"},
    )
    plan = ts_prep.plan(query, runtime=runtime)
    monkeypatch.setattr(ts_prep, "compile_twoshot_surface", lambda *_a, **_k: {})
    monkeypatch.setattr(ts_prep, "load_programs", lambda _x: {"reduce_scatter": lambda: None})
    state = plan._materialize(None, SimpleNamespace(ordinal=0))
    assert id(state) in runtime._retained_states
    assert runtime._retained_states[id(state)] is state

    # While another session holds `state`, collective race must report local_releasable=False.
    def _run_race(*, peer_releasable: bool, with_finalists: bool = False):
        twoshot_rt, _, _, _, _ = _make_lazy_runtime(monkeypatch, max_rows=1024)
        if not with_finalists:
            # Attach external retained state only when requested via closure below.
            pass
        oneshot_rt = SimpleNamespace(_lazy=False)
        released = []
        orig_release = twoshot_rt.release_storage

        def track_release():
            released.append(True)
            orig_release()

        twoshot_rt.release_storage = track_release

        class _FakeLedger:
            def __init__(self, *a, **k):
                pass

            def prepared(self, *a, **k):
                pass

            def observer(self, *a, **k):
                return None

            def batch(self, *a, **k):
                pass

            def commit(self, *a, **k):
                pass

        monkeypatch.setattr(collective, "RaceLedger", _FakeLedger)

        def fake_prepare_trial(job, obligation, index, assignment, config, live, **kwargs):
            if False:
                yield
            rt = oneshot_rt if index == 0 else twoshot_rt
            if index == 1:
                twoshot_rt.ensure_allocated()
            st = ts_prep._TwoShotExecutionState(
                query, rt, MappingProxyType({})
            ) if index == 1 else SimpleNamespace(runtime=rt)
            if index == 1:
                twoshot_rt._retained_states[id(st)] = st
            call = SimpleNamespace(benchmark_repetitions=1)
            guard = SimpleNamespace(finish=lambda: None)
            trial = _Trial(index, assignment, config, call, guard, (), st)
            live.append(trial)
            return trial

        monkeypatch.setattr(collective, "_prepare_trial", fake_prepare_trial)

        def fake_measure(trials, **kwargs):
            if False:
                yield
            latencies = tuple(10.0 if item.index == 0 else 20.0 for item in trials)
            return SimpleNamespace(latencies_us=latencies)

        session = SimpleNamespace(
            _synchronize=lambda: None,
            _plans=(),
            _race_progress_cache=None,
            _stop=SimpleNamespace(is_set=lambda: False),
        )
        job = SimpleNamespace(
            session=session,
            _candidate_sharded=False,
            _candidate_count=0,
            _candidates_prepared=0,
            _batch_index=0,
            _batch_candidates=0,
            _benchmarked=0,
            _timing=SimpleNamespace(record=lambda *a, **k: None),
            _measure=fake_measure,
            _validate_finalists=lambda ob, records: records,
            _selection=lambda ob, cfg, src, asgn: SimpleNamespace(
                config=cfg, source=src, assignment=asgn
            ),
        )
        policy = (
            FinalistPolicy(family_fields=("impl",), per_family=1, max_total=2)
            if with_finalists
            else None
        )
        obligation = SimpleNamespace(
            request=SimpleNamespace(
                name="ar",
                collective=CollectiveRequirement(key="ar", ranks=(0, 1)),
                finalist_policy=policy,
                plan=SimpleNamespace(contract=SimpleNamespace()),
            ),
            candidates=[
                (FrozenMapping({"impl": "oneshot"}), "cfg_oneshot"),
                (FrozenMapping({"impl": "twoshot"}), "cfg_twoshot"),
            ],
            coverage={},
            key=None,
            cache_pending=False,
        )

        gen = collective.race(job, obligation)
        req = next(gen)
        assert req.step == "selected"
        req = gen.send(
            (SimpleNamespace(payload=req.payload), SimpleNamespace(payload=req.payload))
        )
        assert req.step == "release_lazy"
        local_flag = req.payload["releasable"]
        with pytest.raises(StopIteration):
            gen.send(
                (
                    SimpleNamespace(payload=req.payload),
                    SimpleNamespace(payload=FrozenMapping({"releasable": peer_releasable})),
                )
            )
        return local_flag, bool(released), twoshot_rt._allocated

    # 3) Cross-rank disagreement (rank 0 releasable=True, rank 1 releasable=False) skips release.
    local_flag, was_released, still_alloc = _run_race(peer_releasable=False)
    assert local_flag is True
    assert was_released is False
    assert still_alloc is True

    # 4) Finalist policy drops finalist trial refs & GCs so losing twoshot is reclaimed cleanly.
    local_flag, was_released, still_alloc = _run_race(
        peer_releasable=True, with_finalists=True
    )
    assert local_flag is True
    assert was_released is True
    assert still_alloc is False

    # Dropping cross-session state clears WeakValueDictionary after GC.
    del state
    gc.collect()
    assert len(runtime._retained_states) == 0


# ---------------------------------------------------------------------------
# P0-3: supports_cluster_allreduce_post_y_norm residency guard
# ---------------------------------------------------------------------------


def test_supports_cluster_allreduce_post_y_norm_static_and_compiled_residency(monkeypatch):
    import cuda.bindings.driver as cuda

    from b12x.norm.mhc import _split_lagged as sl

    dev = torch.device("cuda", 0)
    monkeypatch.setattr(sl.torch.cuda, "get_device_capability", lambda _d: (12, 0))

    def set_sms(count: int):
        monkeypatch.setattr(
            sl.torch.cuda,
            "get_device_properties",
            lambda _d: SimpleNamespace(multi_processor_count=count),
        )

    # Static pre-compile heuristic must reject M=128, cs=8 (grid=1024) on 128/170/188 SMs.
    for sms in (128, 170, 188):
        set_sms(sms)
        assert not sl.supports_cluster_allreduce_post_y_norm(
            dev, 128, 5120, torch.bfloat16, 4, cluster_size=8
        )

    # Small GPU (48 SMs): default 4/1 sizing admits M=4 (cs=4, 16 CTAs) and M=48 (cs=1, 48 CTAs),
    # while rejecting M=8 cs=8 (64 CTAs > 48) and M=49 default (49 CTAs > 48).
    set_sms(48)
    assert sl.supports_cluster_allreduce_post_y_norm(dev, 4, 5120, torch.bfloat16, 4)
    assert sl.supports_cluster_allreduce_post_y_norm(dev, 8, 5120, torch.bfloat16, 4)
    assert sl.supports_cluster_allreduce_post_y_norm(dev, 48, 5120, torch.bfloat16, 4)
    assert not sl.supports_cluster_allreduce_post_y_norm(
        dev, 8, 5120, torch.bfloat16, 4, cluster_size=8
    )
    assert not sl.supports_cluster_allreduce_post_y_norm(dev, 49, 5120, torch.bfloat16, 4)

    # 170 SMs: default 4/1 sizing admits M=16, M=32, M=48, M=128 (cs=1, <=128 CTAs),
    # while explicit M=48 cs=4 (192 CTAs > 170) is rejected statically without proven occupancy.
    set_sms(170)
    assert sl.supports_cluster_allreduce_post_y_norm(dev, 16, 5120, torch.bfloat16, 4)
    assert sl.supports_cluster_allreduce_post_y_norm(dev, 32, 5120, torch.bfloat16, 4)
    assert sl.supports_cluster_allreduce_post_y_norm(dev, 48, 5120, torch.bfloat16, 4)
    assert sl.supports_cluster_allreduce_post_y_norm(dev, 128, 5120, torch.bfloat16, 4)
    assert not sl.supports_cluster_allreduce_post_y_norm(
        dev, 48, 5120, torch.bfloat16, 4, cluster_size=4
    )

    # With a compiled kernel proving occupancy via CUDA driver queries, explicit cs=4 at M=48
    # (and default M=48 / M=128) pass iff proven active_clusters / blocks_per_sm cover every regime.
    fake_exec = SimpleNamespace(library=1234, kernel_info=("k0",))
    fake_raw = SimpleNamespace(_executable=fake_exec)
    monkeypatch.setattr(sl.cuda, "CUlibrary", lambda ptr: ptr)
    monkeypatch.setattr(
        sl.cuda, "cuLibraryGetKernel", lambda _lib, _name: (cuda.CUresult.CUDA_SUCCESS, 1)
    )
    monkeypatch.setattr(
        sl.cuda, "cuKernelGetFunction", lambda _k: (cuda.CUresult.CUDA_SUCCESS, 2)
    )
    monkeypatch.setattr(
        sl.cuda,
        "cuOccupancyMaxPotentialClusterSize",
        lambda _fn, cfg: (cuda.CUresult.CUDA_SUCCESS, cfg.attrs[0].value.clusterDim.x),
    )
    monkeypatch.setattr(
        sl.cuda,
        "cuOccupancyMaxActiveClusters",
        lambda _fn, cfg: (
            cuda.CUresult.CUDA_SUCCESS,
            84 if cfg.attrs[0].value.clusterDim.x == 4 else 40,
        ),
    )
    monkeypatch.setattr(
        sl.cuda,
        "cuOccupancyMaxActiveBlocksPerMultiprocessor",
        lambda _fn, _threads, _smem: (cuda.CUresult.CUDA_SUCCESS, 1),
    )

    assert sl.supports_cluster_allreduce_post_y_norm(
        dev, 48, 5120, torch.bfloat16, 4, cluster_size=4, compiled_kernel=fake_raw
    )
    assert sl.supports_cluster_allreduce_post_y_norm(
        dev, 48, 5120, torch.bfloat16, 4, compiled_kernel=fake_raw
    )
    assert sl.supports_cluster_allreduce_post_y_norm(
        dev, 128, 5120, torch.bfloat16, 4, compiled_kernel=fake_raw
    )
    # Explicit cs=8 with M=128 needs 128 clusters, but occupancy only proves 40 -> rejected!
    assert not sl.supports_cluster_allreduce_post_y_norm(
        dev, 128, 5120, torch.bfloat16, 4, cluster_size=8, compiled_kernel=fake_raw
    )


# ---------------------------------------------------------------------------
# P1-4: dynamic reserve_sms precedence, 2-CTA/SM scaling, and >= mac clamping
# ---------------------------------------------------------------------------


def test_dynamic_reserve_sms_precedence_scaling_and_clamping(monkeypatch):
    from b12x.moe._shared.kernels.dynamic.kernel import (
        _compute_dynamic_frontend_clusters,
        _dynamic_reserve_ctas_per_sm,
    )
    from b12x.moe.fused_moe import _impl as impl

    # Explicit value must beat B12X_DYNAMIC_RESERVE_SMS and skip env lookup.
    monkeypatch.setenv("B12X_DYNAMIC_RESERVE_SMS", "4")
    assert impl._resolve_dynamic_reserve_sms(0) == 0
    assert impl._resolve_dynamic_reserve_sms(2) == 2
    assert impl._resolve_dynamic_reserve_sms(None) == 4

    # Even if env is invalid, explicit value does not touch os.environ.
    monkeypatch.setenv("B12X_DYNAMIC_RESERVE_SMS", "not-an-int")
    assert impl._resolve_dynamic_reserve_sms(3) == 3
    monkeypatch.delenv("B12X_DYNAMIC_RESERVE_SMS")
    assert impl._resolve_dynamic_reserve_sms(None) == impl._DYNAMIC_DEFAULT_RESERVE_SMS

    with pytest.raises(ValueError):
        impl._resolve_dynamic_reserve_sms(-1)
    with pytest.raises(ValueError):
        impl._resolve_dynamic_reserve_sms(True)

    # 1-CTA/SM scaling and clamping when reserve_sms >= max_active_clusters.
    assert _dynamic_reserve_ctas_per_sm(w4a8_repacked=False, w4a8_n64_repacked=False, tile_m=128) == 1
    assert _dynamic_reserve_ctas_per_sm(w4a8_repacked=True, w4a8_n64_repacked=True, tile_m=16) == 1
    assert _compute_dynamic_frontend_clusters(188, 8) == 180
    assert _compute_dynamic_frontend_clusters(188, 0) == 188
    assert _compute_dynamic_frontend_clusters(8, 8) == 1
    assert _compute_dynamic_frontend_clusters(8, 20) == 1
    assert _compute_dynamic_frontend_clusters(4, None) == 1

    # 2-CTA/SM repacked W4A8 decode scales reserve_sms by 2.
    assert _dynamic_reserve_ctas_per_sm(w4a8_repacked=True, w4a8_n64_repacked=False, tile_m=16) == 2
    assert _dynamic_reserve_ctas_per_sm(w4a8_repacked=True, w4a8_n64_repacked=False, tile_m=32) == 2
    assert _dynamic_reserve_ctas_per_sm(w4a8_repacked=True, w4a8_n64_repacked=False, tile_m=64) == 1
    assert (
        _compute_dynamic_frontend_clusters(
            376, 8, w4a8_repacked=True, w4a8_n64_repacked=False, tile_m=16
        )
        == 360
    )
    assert (
        _compute_dynamic_frontend_clusters(
            376, None, w4a8_repacked=True, w4a8_n64_repacked=False, tile_m=32
        )
        == 360
    )
    assert (
        _compute_dynamic_frontend_clusters(
            12, 8, w4a8_repacked=True, w4a8_n64_repacked=False, tile_m=16
        )
        == 1
    )

    # _lower_caps resolves concrete reserve_sms (query > controls > default) during preparation.
    from b12x.moe import fused_moe as moe
    from b12x.moe.fused_moe import _preparation as moe_prep
    from b12x.moe.fused_moe._tuning import TUNING
    from tests.experimental.b12x.preparation.test_precision_choices import (
        DEVICE,
        _nvfp4_query,
    )

    weight_plan = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=moe.ActivationSpec(
            mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(num_experts=32, hidden_size=512, intermediate_size=512),
    )._impl
    q_base = replace(
        _nvfp4_query(),
        quant_mode="w4a16",
        quant_modes=("w4a16",),
        weight_layouts=tuple(layout.value for layout in weight_plan.weight_layouts),
        w4a16_weight_layout=weight_plan.w4a16_weight_layout,
        w4a16_scale_format=weight_plan.w4a16_scale_format,
    )
    cfg = TUNING.configure(q_base, device=DEVICE, search=False).default
    caps_default = moe_prep._lower_caps(q_base, cfg, weight_plan, torch.device("cuda", 0))
    assert caps_default.reserve_sms == impl._DYNAMIC_DEFAULT_RESERVE_SMS
    caps_ctrl = moe_prep._lower_caps(
        replace(q_base, controls=FrozenMapping({"dynamic_reserve_sms": 5})),
        cfg,
        weight_plan,
        torch.device("cuda", 0),
    )
    assert caps_ctrl.reserve_sms == 5
    caps_explicit = moe_prep._lower_caps(
        replace(q_base, reserve_sms=0, controls=FrozenMapping({"dynamic_reserve_sms": 5})),
        cfg,
        weight_plan,
        torch.device("cuda", 0),
    )
    assert caps_explicit.reserve_sms == 0


# ---------------------------------------------------------------------------
# P1-5: _csf_inline_eligible prerequisite checks for W4A8 M64/M128
# ---------------------------------------------------------------------------


def test_csf_inline_eligible_enforces_w4a8_m64_m128_prerequisites(monkeypatch):
    from b12x.moe.fused_moe._tuning import MoeDecodeConfig, _csf_inline_eligible
    from tests.experimental.b12x.preparation.test_precision_choices import _nvfp4_query

    monkeypatch.delenv("B12X_DYNAMIC_W4A8_REPACKED", raising=False)
    monkeypatch.delenv("B12X_DYNAMIC_W4A8_SHARE_INPUT", raising=False)
    monkeypatch.delenv("B12X_DYNAMIC_W4A8_MATERIALIZED", raising=False)

    base_query = replace(
        _nvfp4_query(),
        quant_mode="w4a8_mx",
        quant_modes=("w4a8_mx",),
        source_format="fp4_e8m0_k32",
        weight_layouts=("qmma_repacked",),
        hidden_size=512,
        intermediate_size=512,
        csf_inline_scales=True,
    )
    cfg_m64 = MoeDecodeConfig(
        backend="dynamic",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=64,
        dynamic_route_mode="grouped",
        csf_inline_scales=True,
    )
    cfg_m128 = replace(cfg_m64, dynamic_tile_m=128)

    assert _csf_inline_eligible(base_query, cfg_m64)
    assert _csf_inline_eligible(base_query, cfg_m128)

    # Missing QMMA_REPACKED weight layout -> rejected.
    assert not _csf_inline_eligible(
        replace(base_query, weight_layouts=("mma_view",)), cfg_m64
    )
    # Disabled via query.controls -> rejected.
    assert not _csf_inline_eligible(
        replace(base_query, controls=FrozenMapping({"dynamic_w4a8_materialized": False})),
        cfg_m64,
    )
    assert not _csf_inline_eligible(
        replace(base_query, controls=FrozenMapping({"dynamic_w4a8_share_input": False})),
        cfg_m128,
    )
    assert not _csf_inline_eligible(
        replace(base_query, controls=FrozenMapping({"dynamic_w4a8_repacked": False})),
        cfg_m128,
    )
    # Non-128 tile_n -> rejected.
    assert not _csf_inline_eligible(
        replace(base_query, controls=FrozenMapping({"dynamic_tile_mn": (64, 64)})),
        cfg_m64,
    )
    # Disabled via env -> rejected.
    monkeypatch.setenv("B12X_DYNAMIC_W4A8_MATERIALIZED", "0")
    assert not _csf_inline_eligible(base_query, cfg_m64)
    monkeypatch.delenv("B12X_DYNAMIC_W4A8_MATERIALIZED")
    monkeypatch.setenv("B12X_DYNAMIC_W4A8_SHARE_INPUT", "0")
    assert not _csf_inline_eligible(base_query, cfg_m128)


# ---------------------------------------------------------------------------
# P1-7: plain_graph_epoch_arrive PTX ordering + Lamport epoch isolation
# ---------------------------------------------------------------------------


def test_plain_graph_epoch_ptx_ordering_and_lamport_isolation():
    from b12x.comm.pcie import _cute_intrinsics as ci
    from b12x.comm.pcie import _oneshot_cute as oc
    from b12x.norm.mhc import _split_lagged as sl

    sync_src = inspect.getsource(ci.sync_threads_after_u32)
    assert "bar.red.and.pred" in sync_src

    src = inspect.getsource(ci.plain_graph_epoch_arrive)
    assert src.count("atom.release.gpu.global.inc.u32") == 1
    assert "fence.acquire.gpu;" in src
    assert "st.relaxed.gpu.global.u32 [$0]," in src
    assert "atom.relaxed.gpu.global.inc.u32" not in src
    assert "st.global.u32" not in src
    assert (
        src.index("@not_last bra")
        < src.index("fence.acquire.gpu;")
        < src.index("st.relaxed.gpu.global.u32")
    )

    # Disjoint epoch/arrived slots all within the first 128B padded peer-flag record.
    offsets = {
        oc._GRAPH_EPOCH_OFFSET,
        oc._GRAPH_ARRIVED_OFFSET,
        oc._PLAIN_GRAPH_EPOCH_OFFSET,
        oc._PLAIN_GRAPH_ARRIVED_OFFSET,
        oc._LAMPORT_GRAPH_EPOCH_OFFSET,
        oc._LAMPORT_GRAPH_ARRIVED_OFFSET,
    }
    assert len(offsets) == 6
    record_start = oc._SELF_COUNTER_BYTES
    record_end = record_start + oc._FLAG_STRIDE * 4
    assert all(record_start + 4 <= off <= record_end - 4 for off in offsets)

    # Lamport kernels retain dedicated _LAMPORT_GRAPH_* counters alongside PR #154 ordering.
    for kernel_fn in (
        oc._OneshotLaunch.kernel,
        oc._FusedOneshotLaunch.kernel,
        sl.ClusterMhcAllReducePostYNorm.kernel,
    ):
        ksrc = inspect.getsource(kernel_fn)
        assert "_LAMPORT_GRAPH_EPOCH_OFFSET" in ksrc
        assert "_LAMPORT_GRAPH_ARRIVED_OFFSET" in ksrc
        assert "sync_threads_after_u32(generation)" in ksrc


# ---------------------------------------------------------------------------
# P1-8: pcie_oneshot._write_table mutation order & init_custom_ar min size
# ---------------------------------------------------------------------------


def test_pcie_oneshot_write_table_no_mutation_on_overflow_and_min_rank_data():
    from b12x.comm.pcie.pcie_oneshot import (
        _POINTER_TABLE_BYTES,
        _CuTeOneshotBackend,
        _CuTeOneshotState,
    )

    rank_data = torch.zeros(2 * _POINTER_TABLE_BYTES, dtype=torch.uint8)
    state = _CuTeOneshotState(
        rank=0,
        world_size=2,
        signal_ptrs=(0x1000, 0x2000),
        rank_data=rank_data,
        signal_table_address=int(rank_data.data_ptr()),
        next_table_offset=2 * _POINTER_TABLE_BYTES,
        registered_tables={},
    )
    with pytest.raises(RuntimeError, match="rank data buffer overflow"):
        _CuTeOneshotBackend._write_table(state, (0x3000, 0x4000))
    # next_table_offset must remain unchanged after failed write.
    assert state.next_table_offset == 2 * _POINTER_TABLE_BYTES

    # Valid write advances next_table_offset cleanly.
    state.next_table_offset = _POINTER_TABLE_BYTES
    addr = _CuTeOneshotBackend._write_table(state, (0x3000, 0x4000))
    assert addr == int(rank_data.data_ptr()) + _POINTER_TABLE_BYTES
    assert state.next_table_offset == 2 * _POINTER_TABLE_BYTES

    # init_custom_ar requires at least 3 * _POINTER_TABLE_BYTES (signal + 2 eager tables).
    backend = _CuTeOneshotBackend()

    class _FakeCudaRankData:
        def __init__(self, nbytes: int):
            self._buf = torch.zeros(nbytes, dtype=torch.uint8)
            self.device = SimpleNamespace(type="cuda")
            self.dtype = torch.uint8

        def numel(self):
            return self._buf.numel()

    with pytest.raises(ValueError, match="too small"):
        backend.init_custom_ar((0x1000, 0x2000), _FakeCudaRankData(2 * _POINTER_TABLE_BYTES), 0)


# ---------------------------------------------------------------------------
# P1-9: _oneshot_cute cache key resolves wait_nanosleep_ns outside @program_cache
# ---------------------------------------------------------------------------


def test_oneshot_cute_launcher_cache_tracks_live_nanosleep_env(monkeypatch):
    from b12x.comm.pcie import _oneshot_cute as oc

    compiled_nanosleeps: list[int] = []

    def fake_compile(launch, *args, **kwargs):
        compiled_nanosleeps.append(launch._wait_nanosleep_ns)
        return SimpleNamespace(__b12x_programs__=(), __b12x_dependencies__=())

    monkeypatch.setattr(oc, "b12x_compile", fake_compile)
    monkeypatch.setattr(oc, "make_ptr", lambda _dt, addr, *a, **k: addr)
    monkeypatch.setattr(oc, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(oc, "raise_if_kernel_resolution_frozen", lambda *a, **k: None)

    oc.get_oneshot_launcher.cache_clear()
    oc.get_fused_oneshot_launcher.cache_clear()
    try:
        monkeypatch.setenv("B12X_PCIE_ONESHOT_NANOSLEEP_NS", "0")
        fn0_env = oc.get_oneshot_launcher(
            "bfloat16", 3, 0, True, True, 0, "remote_push_full", 256, 0
        )
        fn0_exp = oc.get_oneshot_launcher(
            "bfloat16",
            3,
            0,
            True,
            True,
            0,
            "remote_push_full",
            256,
            0,
            wait_nanosleep_ns=0,
        )
        assert fn0_env is fn0_exp
        assert compiled_nanosleeps == [0]

        monkeypatch.setenv("B12X_PCIE_ONESHOT_NANOSLEEP_NS", "64")
        fn64_env = oc.get_oneshot_launcher(
            "bfloat16", 3, 0, True, True, 0, "remote_push_full", 256, 0
        )
        assert fn64_env is not fn0_env
        assert compiled_nanosleeps == [0, 64]

        # Same check for get_fused_oneshot_launcher.
        compiled_nanosleeps.clear()
        monkeypatch.setenv("B12X_PCIE_ONESHOT_NANOSLEEP_NS", "0")
        f0 = oc.get_fused_oneshot_launcher(
            "bfloat16", 4, 0, "stage_bf16_sentinel", False, False, True, 0, 256, 0
        )
        f0_exp = oc.get_fused_oneshot_launcher(
            "bfloat16",
            4,
            0,
            "stage_bf16_sentinel",
            False,
            False,
            True,
            0,
            256,
            0,
            wait_nanosleep_ns=0,
        )
        assert f0 is f0_exp
        monkeypatch.setenv("B12X_PCIE_ONESHOT_NANOSLEEP_NS", "32")
        f32 = oc.get_fused_oneshot_launcher(
            "bfloat16", 4, 0, "stage_bf16_sentinel", False, False, True, 0, 256, 0
        )
        assert f0 is not f32
        assert compiled_nanosleeps == [0, 32]
    finally:
        oc.get_oneshot_launcher.cache_clear()
        oc.get_fused_oneshot_launcher.cache_clear()


# ---------------------------------------------------------------------------
# P2-10: routing.py softmax RENORMALIZE non-finite max_val guard
# ---------------------------------------------------------------------------


def test_routing_renormalize_guards_nonfinite_max_val():
    from b12x.moe._shared import routing

    src = routing._route_topk_values.src
    assert "finite_max" in src
    assert "safe_max" in src
    assert "safe_denom" in src

    # Mirror the exact guarded softmax math in PyTorch on CPU.
    def guarded_softmax(logits: torch.Tensor, filled: torch.Tensor) -> torch.Tensor:
        masked = torch.where(filled, logits, torch.tensor(float("-inf")))
        max_val = masked.max()
        finite_max = (max_val - max_val) == 0.0
        safe_max = torch.where(finite_max, max_val, torch.tensor(0.0))
        shifted = masked - safe_max
        exp_logits = torch.where(filled & finite_max, torch.exp(shifted), torch.tensor(0.0))
        denom = exp_logits.sum()
        safe_denom = torch.where(denom > 0.0, denom, torch.tensor(1.0))
        return torch.where(denom > 0.0, exp_logits / safe_denom, torch.tensor(0.0))

    # All -inf filled logits -> 0.0 weights (no NaN).
    w_neginf = guarded_softmax(
        torch.tensor([float("-inf"), float("-inf")]), torch.tensor([True, True])
    )
    assert torch.equal(w_neginf, torch.zeros(2))

    # All unfilled -> 0.0 weights (no NaN).
    w_unfilled = guarded_softmax(
        torch.tensor([float("nan"), float("nan")]), torch.tensor([False, False])
    )
    assert torch.equal(w_unfilled, torch.zeros(2))

    # Normal finite logits match torch.softmax exactly.
    fin = torch.tensor([1.5, -0.5, float("nan")])
    filled = torch.tensor([True, True, False])
    w_fin = guarded_softmax(fin, filled)
    expected = torch.cat([torch.softmax(fin[:2], dim=0), torch.tensor([0.0])])
    assert torch.allclose(w_fin, expected)


# ---------------------------------------------------------------------------
# P2-11: pcie_dma stream release GC suppression & close() capture guard
# ---------------------------------------------------------------------------


def test_pcie_dma_stream_release_suppresses_destroyed_context_and_close_guards_capture(
    monkeypatch,
):
    import cuda.bindings.driver as cuda

    from b12x.comm.pcie import pcie_dma

    # Simulate stream creation on CPU via mocks, then trigger context-destroyed error in release.
    class _FakeExternalStream:
        def __init__(self, handle, device=None):
            self.cuda_stream = handle
            self.device = device

    monkeypatch.setattr(pcie_dma.torch.cuda, "device", lambda _d: nullcontext())
    monkeypatch.setattr(pcie_dma.torch.cuda, "current_stream", lambda _d: None)
    monkeypatch.setattr(pcie_dma.torch.cuda, "ExternalStream", _FakeExternalStream)
    monkeypatch.setattr(
        pcie_dma.cuda,
        "cuCtxGetStreamPriorityRange",
        lambda: (cuda.CUresult.CUDA_SUCCESS, 0, -5),
    )
    monkeypatch.setattr(
        pcie_dma.cuda,
        "cuStreamCreateWithPriority",
        lambda _flags, _prio: (cuda.CUresult.CUDA_SUCCESS, 0xCAFE),
    )

    stream = pcie_dma._create_high_priority_stream(torch.device("cpu"))

    # Case A: cuStreamDestroy returns CUDA_ERROR_CONTEXT_IS_DESTROYED -> suppressed cleanly.
    monkeypatch.setattr(
        pcie_dma.cuda,
        "cuStreamDestroy",
        lambda _h: (cuda.CUresult.CUDA_ERROR_CONTEXT_IS_DESTROYED,),
    )
    stream._b12x_release()

    # Case B: torch.cuda.device raises RuntimeError during GC -> suppressed cleanly.
    stream2 = pcie_dma._create_high_priority_stream(torch.device("cpu"))

    def broken_device(_d):
        raise RuntimeError("CUDA context is destroyed")

    monkeypatch.setattr(pcie_dma.torch.cuda, "device", broken_device)
    stream2._b12x_release()

    # close() rejects active capture context.
    dma = object.__new__(pcie_dma.PCIeDmaAllReduce)
    dma._closed = False
    dma._capture_context_depth = 1
    with pytest.raises(RuntimeError, match="during capture"):
        dma.close()


# ---------------------------------------------------------------------------
# P2-12: MultiQueryFusedMXFP4 & MultiQueryHierarchicalMXFP4 SMEM <= 101,376 B
# ---------------------------------------------------------------------------


def test_multiquery_mxfp4_enforces_smem_limit_in_init():
    from b12x.attention.dsa_indexer.hierarchical_fused import (
        MultiQueryHierarchicalMXFP4,
    )
    from b12x.attention.dsa_indexer.mxfp4 import MultiQueryFusedMXFP4

    with pytest.raises(ValueError, match="101376"):
        MultiQueryFusedMXFP4(heads=64, page_size=64, ctas=1, q_tile=8)
    with pytest.raises(ValueError, match="101376"):
        MultiQueryHierarchicalMXFP4(heads=64, page_size=64, ctas=1, q_tile=8)

    # Valid geometries within 101,376 B succeed.
    for heads, q_tile in ((64, 4), (64, 2), (32, 8), (16, 8)):
        obj_dense = MultiQueryFusedMXFP4(heads=heads, page_size=64, ctas=1, q_tile=q_tile)
        assert obj_dense.heads == heads and obj_dense.q_tile == q_tile
        obj_hier = MultiQueryHierarchicalMXFP4(
            heads=heads, page_size=64, ctas=1, q_tile=q_tile
        )
        assert obj_hier.heads == heads and obj_hier.q_tile == q_tile
