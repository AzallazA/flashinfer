"""CPU-only dispatch tests for the CuTe PCIe-DMA kernel facade."""

from __future__ import annotations

import pytest

from b12x.comm.pcie import _dma_kernels as dma_kernels
from b12x.comm.pcie import pcie_dma


@pytest.mark.parametrize("world_size", [1, 5, 7, 9, 11, 12, 14])
def test_dma_rejects_unreviewed_world_sizes_before_backend_setup(
    monkeypatch: pytest.MonkeyPatch,
    world_size: int,
) -> None:
    monkeypatch.setattr(pcie_dma.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(pcie_dma.dist, "get_world_size", lambda group: world_size)

    def unexpected_backend_setup(*_args, **_kwargs):
        raise AssertionError("backend setup must not run for an unreviewed world size")

    monkeypatch.setattr(pcie_dma, "_load_kernels", unexpected_backend_setup)

    with pytest.raises(ValueError, match="reviewed world sizes"):
        pcie_dma.PCIeDmaAllReduce(
            exchange_group=object(),
            device="cuda:0",
            max_bytes=4096,
        )


def test_dma_reviewed_world_sizes_match_tp10_accumulator_limit() -> None:
    assert pcie_dma.SUPPORTED_WORLD_SIZES == (2, 3, 4, 6, 8, 10, 16)
    ring_fp8_worlds = tuple(w for w in pcie_dma.SUPPORTED_WORLD_SIZES if w != 16)
    assert max(ring_fp8_worlds) - 1 == 9


def test_dequant_accum_nine_sources_uses_a_separate_abi(monkeypatch) -> None:
    compiled: list[tuple[str, tuple[object, ...], object, tuple[object, ...]]] = []

    def fake_compile(kernel_id, key, launch, *args):
        compiled.append((kernel_id, key, launch, args))
        return object()

    monkeypatch.setattr(dma_kernels, "_compile", fake_compile)
    dma_kernels._compiled_dequant_accum.cache_clear()
    try:
        dma_kernels._compiled_dequant_accum("e4m3", 8)
        dma_kernels._compiled_dequant_accum("e4m3", 9)
    finally:
        dma_kernels._compiled_dequant_accum.cache_clear()

    legacy_id, legacy_key, legacy_launch, legacy_args = compiled[0]
    tp10_id, tp10_key, tp10_launch, tp10_args = compiled[1]
    assert legacy_id == tp10_id == "comm.pcie_dma.dequant_accum"
    assert legacy_key == ("e4m3", 8)
    assert tp10_key == ("e4m3", 9)
    assert type(legacy_launch) is dma_kernels._DequantAccumLaunch
    assert type(tp10_launch) is dma_kernels._DequantAccum9Launch
    # out + input + N payloads + N scales + blocks + grid_x
    assert len(legacy_args) == 20
    assert len(tp10_args) == 22


def test_dequant_accum_dispatch_preserves_legacy_padding_and_accepts_nine(
    monkeypatch,
) -> None:
    launches: list[tuple[str, int, tuple[object, ...]]] = []

    def fake_legacy(*args):
        launches.append(("e4m3", 7, args))

    def fake_tp10(*args):
        launches.append(("mx", 9, args))

    monkeypatch.setattr(
        dma_kernels, "_ptr", lambda _dtype, address, _align: int(address)
    )
    monkeypatch.setattr(dma_kernels, "current_cuda_stream", lambda: 99)
    legacy = dma_kernels.DmaKernels(ipc=None)
    legacy.install(
        dma_kernels.DmaLaunchers(
            set_flag=object(),
            wait_flag=object(),
            add=(),
            wait_add=(),
            dequant_accum=fake_legacy,
        )
    )
    tp10 = dma_kernels.DmaKernels(ipc=None)
    tp10.install(
        dma_kernels.DmaLaunchers(
            set_flag=object(),
            wait_flag=object(),
            add=(),
            wait_add=(),
            dequant_accum=fake_tp10,
        )
    )
    legacy._dequant_accum(
        "e4m3",
        1,
        2,
        list(range(100, 107)),
        list(range(200, 207)),
        256,
    )
    tp10._dequant_accum(
        "mx",
        3,
        4,
        list(range(300, 309)),
        list(range(400, 409)),
        256,
    )

    legacy_codec, legacy_nsrc, legacy_args = launches[0]
    assert (legacy_codec, legacy_nsrc) == ("e4m3", 7)
    assert legacy_args[2:10] == (*range(100, 107), 100)
    assert legacy_args[10:18] == (*range(200, 207), 200)
    assert legacy_args[18:] == (2, 1, 99)

    tp10_codec, tp10_nsrc, tp10_args = launches[1]
    assert (tp10_codec, tp10_nsrc) == ("mx", 9)
    assert tp10_args[2:11] == tuple(range(300, 309))
    assert tp10_args[11:20] == tuple(range(400, 409))
    assert tp10_args[20:] == (2, 1, 99)


@pytest.mark.parametrize("nsrc", [0, 10])
def test_dequant_accum_rejects_source_counts_outside_tp10(nsrc: int) -> None:
    payloads = list(range(100, 100 + nsrc))
    scales = list(range(200, 200 + nsrc))
    with pytest.raises(ValueError, match="requires 1..9 sources"):
        dma_kernels.DmaKernels(ipc=None)._dequant_accum(
            "e4m3", 1, 2, payloads, scales, 128
        )


def test_dequant_accum_rejects_mismatched_pointer_counts() -> None:
    with pytest.raises(ValueError, match="source counts must match"):
        dma_kernels.DmaKernels(ipc=None)._dequant_accum(
            "e4m3", 1, 2, [100] * 9, [200] * 8, 128
        )


def test_dma_sm_copy_dispatches_aligned_and_falls_back_unaligned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sm_calls: list[tuple[object, ...]] = []
    ce_calls: list[tuple[int, int, int, int]] = []

    class FakeIpc:
        def cudaMemcpyAsync(self, dst: int, src: int, nbytes: int, stream: int) -> None:
            ce_calls.append((dst, src, nbytes, stream))

    monkeypatch.setattr(
        dma_kernels, "_ptr", lambda _dtype, address, _align: int(address)
    )
    monkeypatch.setattr(dma_kernels, "current_cuda_stream", lambda: 77)

    kernels = dma_kernels.DmaKernels(ipc=FakeIpc())
    kernels.install(
        dma_kernels.DmaLaunchers(
            set_flag=object(),
            wait_flag=object(),
            add=(),
            wait_add=(),
            sm_copy=lambda *args: sm_calls.append(args),
        )
    )

    # 16-byte aligned pointers & size dispatch to the SM copy launcher.
    kernels.dma_sm_copy(0x1000, 0x2000, 65536)
    assert len(sm_calls) == 1
    assert sm_calls[0] == (0x1000, 0x2000, 4096, 16, 77)
    assert not ce_calls

    # Unaligned size or pointer falls back transparently to cudaMemcpyAsync.
    kernels.dma_sm_copy(0x1000, 0x2000, 24)
    kernels.dma_sm_copy(0x1008, 0x2000, 64)
    assert ce_calls == [(0x1000, 0x2000, 24, 77), (0x1008, 0x2000, 64, 77)]

    # Missing sm_copy launcher also falls back cleanly.
    fallback = dma_kernels.DmaKernels(ipc=FakeIpc())
    fallback.install(
        dma_kernels.DmaLaunchers(
            set_flag=object(),
            wait_flag=object(),
            add=(),
            wait_add=(),
        )
    )
    fallback.dma_sm_copy(0x3000, 0x4000, 128)
    assert ce_calls[-1] == (0x3000, 0x4000, 128, 77)


def test_add3_streaming_cs_and_grid_defaults(monkeypatch) -> None:
    """Add3 defaults to streaming .cs loads/stores and DMA_COPY_MAX_GRID=128."""
    import inspect

    assert not hasattr(dma_kernels, "pcie_add3_load_cs_enabled")
    assert not hasattr(dma_kernels, "pcie_add3_store_cs_enabled")
    assert dma_kernels.DMA_COPY_MAX_GRID == 128
    assert dma_kernels.DEFAULT_ADD3_LOAD_CS is True
    assert dma_kernels.DEFAULT_ADD3_STORE_CS is True

    launch_default = dma_kernels._Add3Launch("bf16")
    assert launch_default._load_cs is True
    assert launch_default._store_cs is True
    assert dma_kernels._add3_compile_key("bf16") == ("bf16", "load_cs", "store_cs")
    assert dma_kernels._add3_compile_key("bf16", False, False) == ("bf16",)

    compiled: list[tuple[str, tuple[object, ...], object]] = []

    def fake_compile(kernel_id, key, launch, *_args):
        compiled.append((kernel_id, key, launch))
        return (kernel_id, key)

    monkeypatch.setattr(dma_kernels, "_compile", fake_compile)
    dma_kernels._compiled_add3.cache_clear()
    try:
        dma_kernels._compiled_add3("bf16")
        dma_kernels._compiled_add3("fp32", False, False)
    finally:
        dma_kernels._compiled_add3.cache_clear()

    assert compiled[0][0] == "comm.pcie_dma.add3"
    assert compiled[0][1] == ("bf16", "load_cs", "store_cs")
    assert compiled[0][2]._load_cs is True and compiled[0][2]._store_cs is True
    assert compiled[1][1] == ("fp32",)
    assert compiled[1][2]._load_cs is False and compiled[1][2]._store_cs is False

    sig = inspect.signature(dma_kernels.compile_launchers)
    assert sig.parameters["add3_load_cs"].default is True
    assert sig.parameters["add3_store_cs"].default is True

    # Native st.global.cs.v4.f32 intrinsic lives in b12x._lib.intrinsics.memory and
    # is wired into _Add3Launch fp32 store_cs path without f32_to_raw_bits bitcasts.
    from b12x._lib.intrinsics import memory as intrinsics_memory

    assert hasattr(intrinsics_memory, "st_global_cs_v4_f32")
    assert dma_kernels._st_global_cs_v4_f32 is intrinsics_memory.st_global_cs_v4_f32
    add3_src = inspect.getsource(dma_kernels._Add3Launch.kernel)
    assert "_st_global_cs_v4_f32" in add3_src
    assert "f32_to_raw_bits" not in add3_src


def test_dma_preparation_propagates_add3_cs_defaults_and_overrides_cpu(
    monkeypatch,
) -> None:
    """Prepared DMA surface defaults add3_load_cs/add3_store_cs to True and honors explicit overrides."""
    import contextlib
    from types import SimpleNamespace
    import torch

    from b12x.comm.pcie import _dma_preparation as dma_prep
    from b12x.comm.pcie._tuning import TUNING
    from b12x.preparation import FrozenMapping

    runtime = SimpleNamespace(
        max_bytes=4096,
        _fp8="",
        _pieces_override=0,
        _a2a_chunks_override=0,
        world_size=3,
        rank=0,
        shard_capacity=2048,
        _flag_slots=272,
        _scratch_slots=4,
        _fp8_stage=None,
        _fp8_stage_stride=0,
    )

    q_default = dma_prep.query_from_runtime(
        runtime,
        surface="DmaAllReduce.all_reduce",
        call=FrozenMapping({}),
    )
    assert q_default.call["add3_load_cs"] is True
    assert q_default.call["add3_store_cs"] is True

    q_optout = dma_prep.query_from_runtime(
        runtime,
        surface="DmaAllReduce.all_reduce",
        call=FrozenMapping({"add3_load_cs": False, "add3_store_cs": False}),
    )
    assert q_optout.call["add3_load_cs"] is False
    assert q_optout.call["add3_store_cs"] is False

    seen: list[dict[str, object]] = []
    monkeypatch.setattr(torch.cuda, "device", lambda _ordinal: contextlib.nullcontext())
    monkeypatch.setattr(
        dma_prep,
        "compile_launchers",
        lambda **kwargs: seen.append(kwargs) or kwargs,
    )
    dma_prep.compile_dma_surface.cache_clear()
    try:
        # 1. Default query propagates True/True.
        dma_prep.compile_dma_surface(TUNING.encode_query(q_default), 0)
        # 2. Explicit False override propagates False/False.
        dma_prep.compile_dma_surface(TUNING.encode_query(q_optout), 0)
        # 3. Legacy query payload without explicit add3_* keys defaults to True/True.
        legacy_payload = dict(TUNING.encode_query(q_default))
        legacy_call = dict(legacy_payload["call"])
        legacy_call.pop("add3_load_cs")
        legacy_call.pop("add3_store_cs")
        legacy_payload["call"] = FrozenMapping(legacy_call)
        dma_prep.compile_dma_surface(FrozenMapping(legacy_payload), 0)
    finally:
        dma_prep.compile_dma_surface.cache_clear()

    assert seen == [
        {
            "world_size": 3,
            "wire_mode": "",
            "add3_load_cs": True,
            "add3_store_cs": True,
        },
        {
            "world_size": 3,
            "wire_mode": "",
            "add3_load_cs": False,
            "add3_store_cs": False,
        },
        {
            "world_size": 3,
            "wire_mode": "",
            "add3_load_cs": True,
            "add3_store_cs": True,
        },
    ]


@pytest.mark.parametrize("flag_name", ["add3_load_cs", "add3_store_cs"])
@pytest.mark.parametrize("bad_value", [None, 0, 1, "0", "false", "true"])
def test_dma_preparation_rejects_non_bool_add3_cs_cpu(
    monkeypatch, flag_name: str, bad_value: object
) -> None:
    """Strict bool validation rejects None, int, and string values for add3_*_cs."""
    import contextlib
    from types import SimpleNamespace
    import torch

    from b12x.comm.pcie import _dma_preparation as dma_prep
    from b12x.comm.pcie._tuning import TUNING
    from b12x.preparation import FrozenMapping

    runtime = SimpleNamespace(
        max_bytes=4096,
        _fp8="",
        _pieces_override=0,
        _a2a_chunks_override=0,
        world_size=3,
        rank=0,
        shard_capacity=2048,
        _flag_slots=272,
        _scratch_slots=4,
        _fp8_stage=None,
        _fp8_stage_stride=0,
    )

    with pytest.raises(TypeError, match=flag_name):
        dma_prep.query_from_runtime(
            runtime,
            surface="DmaAllReduce.all_reduce",
            call=FrozenMapping({flag_name: bad_value}),
        )

    valid_query = dma_prep.query_from_runtime(
        runtime,
        surface="DmaAllReduce.all_reduce",
        call=FrozenMapping({}),
    )
    bad_payload = dict(TUNING.encode_query(valid_query))
    bad_call = dict(bad_payload["call"])
    bad_call[flag_name] = bad_value
    bad_payload["call"] = FrozenMapping(bad_call)

    monkeypatch.setattr(torch.cuda, "device", lambda _ordinal: contextlib.nullcontext())
    dma_prep.compile_dma_surface.cache_clear()
    try:
        with pytest.raises(TypeError, match=flag_name):
            dma_prep.compile_dma_surface(FrozenMapping(bad_payload), 0)
    finally:
        dma_prep.compile_dma_surface.cache_clear()


def test_pcie_dma_direct_dst_targets_and_data_done_event_contract() -> None:
    """CPU-only verification of SUPPORTS_DIRECT_DST_TARGETS / SUPPORTS_DATA_DONE_EVENT and helpers."""
    import inspect
    import types
    import torch
    from b12x.comm import pcie

    assert pcie.SUPPORTS_DIRECT_DST_TARGETS is True
    assert pcie.SUPPORTS_DATA_DONE_EVENT is True
    assert pcie.DmaAllReduce.SUPPORTS_DIRECT_DST_TARGETS is True
    assert pcie.DmaAllReduce.SUPPORTS_DATA_DONE_EVENT is True
    assert pcie_dma.SUPPORTS_DIRECT_DST_TARGETS is True
    assert pcie_dma.SUPPORTS_DATA_DONE_EVENT is True
    assert pcie_dma.PCIE_DMA_AG_SUPPORTS_DIRECT_DST_TARGETS is True
    assert pcie_dma.PCIE_DMA_AG_SUPPORTS_DATA_DONE_EVENT is True

    # Preserve upstream constructor kwargs intact.
    init_params = inspect.signature(pcie_dma.PCIeDmaAllReduce.__init__).parameters
    assert {
        "use_memop_sync",
        "use_ag_1hop",
        "use_rs_1hop",
        "use_halfslot_direct_dst",
        "sym_ag_fast_mode",
    } <= init_params.keys()

    ag_params = inspect.signature(pcie_dma.PCIeDmaAllReduce.all_gather).parameters
    assert {"dst_targets", "data_done_event"} <= ag_params.keys()
    assert (
        "data_done_event"
        in inspect.signature(pcie_dma.PCIeDmaAllReduce.all_gather_to_dst).parameters
    )
    assert {"dst_targets", "data_done_event"} <= inspect.signature(
        pcie_dma.PCIeDmaAllReduce.all_gather_to_dst_targets
    ).parameters.keys()

    cpu = torch.device("cpu")
    src = torch.empty(128, dtype=torch.uint8, device=cpu)
    dst_vals = torch.empty(192, dtype=torch.uint8, device=cpu)
    dst_scales = torch.empty(96, dtype=torch.uint8, device=cpu)
    targets = pcie_dma._normalize_dst_targets(
        (
            (dst_vals, (0, 0, 0), (0, 64, 128), (64, 64, 64)),
            (dst_scales, (64, 64, 64), (0, 32, 64), (32, 32, 32)),
        ),
        device=cpu,
        world_size=3,
        active_bytes=(96, 96, 96),
        src_ranges=((int(src.data_ptr()), 128),),
    )
    assert len(targets) == 2

    # Overlapping target and source must be rejected.
    with pytest.raises(ValueError, match="overlaps source storage"):
        pcie_dma._normalize_dst_targets(
            ((src, (0, 0, 0), (0, 32, 64), (32, 32, 32)),),
            device=cpu,
            world_size=3,
            active_bytes=(96, 96, 96),
            src_ranges=((int(src.data_ptr()), 128),),
        )

    # Overlapping destination slices within one target across ranks must be rejected.
    with pytest.raises(ValueError, match="overlapping destination slices"):
        pcie_dma._normalize_dst_targets(
            ((dst_vals, (0, 0, 0), (0, 0, 128), (64, 64, 64)),),
            device=cpu,
            world_size=3,
            active_bytes=(96, 96, 96),
            src_ranges=((int(src.data_ptr()), 128),),
        )

    # Overlapping destination slices across two distinct target entries must be rejected.
    with pytest.raises(ValueError, match="overlapping destination slices"):
        pcie_dma._normalize_dst_targets(
            (
                (dst_vals, (0, 0, 0), (0, 64, 128), (64, 64, 64)),
                (dst_vals[:64], (64, 64, 64), (32, 0, 0), (32, 0, 0)),
            ),
            device=cpu,
            world_size=3,
            active_bytes=(96, 96, 96),
            src_ranges=((int(src.data_ptr()), 128),),
        )

    # inp=None must reject closed channels, invalid dtypes, and unaligned byte sizes.
    dummy_state = types.SimpleNamespace(require_runtime=lambda _self: None)
    dummy_chan = types.SimpleNamespace(
        device=cpu,
        _closed=True,
        shard_capacity=4096,
        world_size=3,
        rank=0,
    )
    orig_set_device = torch.cuda.set_device
    torch.cuda.set_device = lambda _dev: None
    try:
        with pytest.raises(ValueError, match="closed"):
            pcie_dma.PCIeDmaAllReduce._run_prepared_all_gather(
                dummy_chan,
                None,
                out=None,
                state=dummy_state,
                segments=(src,),
                dst_targets=((dst_vals, (0, 0, 0), (0, 64, 128), (64, 64, 64)),),
                shard_shape=(64,),
                dtype=torch.uint8,
            )
        dummy_chan._closed = False
        with pytest.raises(ValueError, match="unsupported DMA all_gather dtype"):
            pcie_dma.PCIeDmaAllReduce._run_prepared_all_gather(
                dummy_chan,
                None,
                out=None,
                state=dummy_state,
                segments=(src,),
                dst_targets=((dst_vals, (0, 0, 0), (0, 64, 128), (64, 64, 64)),),
                shard_shape=(16,),
                dtype=torch.int32,
            )
        with pytest.raises(ValueError, match="16-byte aligned"):
            pcie_dma.PCIeDmaAllReduce._run_prepared_all_gather(
                dummy_chan,
                None,
                out=None,
                state=dummy_state,
                segments=(src,),
                dst_targets=((dst_vals, (0, 0, 0), (0, 64, 128), (64, 64, 64)),),
                shard_shape=(8,),
                dtype=torch.uint8,
            )
    finally:
        torch.cuda.set_device = orig_set_device

    # Piece clipping splits a 48-byte piece straddling vals [0,64) and scales [64,96).
    copies: list[tuple[int, int, int]] = []
    pcie_dma._emit_piece_to_targets(
        lambda dst_p, src_p, n: copies.append((dst_p, src_p, n)),
        piece_scratch_ptr=0x5000,
        piece_off=48,
        piece_len=48,
        rank_idx=1,
        targets=targets,
    )
    assert copies == [
        (int(dst_vals.data_ptr()) + 64 + 48, 0x5000, 16),
        (int(dst_scales.data_ptr()) + 32, 0x5000 + 16, 32),
    ]


@pytest.mark.parametrize(
    ("dtype_name", "torch_dtype"),
    [
        ("bf16", None),
        ("fp16", None),
        ("fp32", None),
    ],
)
def test_dma_add3_cs_and_wait_add_gpu_parity(dtype_name: str, torch_dtype) -> None:
    """GPU parity for Add3 (.cs vs cached loads/stores) and wait_add system-scope fence/load."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pytest.importorskip("cutlass")

    dtype_map = {
        "bf16": (torch.bfloat16, 0),
        "fp16": (torch.float16, 1),
        "fp32": (torch.float32, 2),
    }
    tdtype, dtype_code = dtype_map[dtype_name]
    device = torch.device("cuda")
    numel = 4096
    gen = torch.Generator(device=device).manual_seed(4761 + dtype_code)
    a = torch.randn((numel,), generator=gen, device=device, dtype=tdtype)
    b = torch.randn((numel,), generator=gen, device=device, dtype=tdtype)
    c = torch.randn((numel,), generator=gen, device=device, dtype=tdtype)

    out_cached = torch.empty_like(a)
    out_cs = torch.empty_like(a)
    launchers_cached = dma_kernels.compile_launchers(
        world_size=3, wire_mode="", add3_load_cs=False, add3_store_cs=False
    )
    launchers_cs = dma_kernels.compile_launchers(
        world_size=3, wire_mode="", add3_load_cs=True, add3_store_cs=True
    )
    k_cached = dma_kernels.DmaKernels(ipc=None)
    k_cached.install(launchers_cached)
    k_cs = dma_kernels.DmaKernels(ipc=None)
    k_cs.install(launchers_cs)

    k_cached.dma_add3(
        out_cached.data_ptr(),
        a.data_ptr(),
        b.data_ptr(),
        c.data_ptr(),
        numel,
        dtype_code,
    )
    k_cs.dma_add3(
        out_cs.data_ptr(), a.data_ptr(), b.data_ptr(), c.data_ptr(), numel, dtype_code
    )
    torch.cuda.synchronize(device)
    assert torch.equal(out_cs, out_cached)
    ref3 = ((a.float() + b.float()) + c.float()).to(tdtype)
    assert torch.equal(out_cs, ref3)

    # Verify wait_add system-scope acquire + ld.relaxed.sys matches plain add.
    out_wait = torch.empty_like(a)
    flag = torch.tensor([1], dtype=torch.int32, device=device)
    counter = torch.tensor([0], dtype=torch.int32, device=device)
    done = torch.tensor([0], dtype=torch.int32, device=device)
    k_cached.dma_add(
        out_wait.data_ptr(),
        a.data_ptr(),
        b.data_ptr(),
        numel,
        dtype_code,
        wait=(flag.data_ptr(), counter.data_ptr(), done.data_ptr()),
    )
    torch.cuda.synchronize(device)
    assert int(counter.item()) == 1
    ref2 = (a.float() + b.float()).to(tdtype)
    assert torch.equal(out_wait, ref2)
