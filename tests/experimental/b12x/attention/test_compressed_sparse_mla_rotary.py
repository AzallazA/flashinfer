"""CPU contract tests and CUDA/SM120 parity & PDL tests for compressed sparse MLA rotary,
deepseek_v41 indexed cache-writer alignments, and the rotary -> mla_compress -> kv_cache PDL chain.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile

from cuda.bindings import runtime as cudart
import pytest
import torch
import triton
import triton.language as tl

from b12x._lib.compiler import clear_compile_cache
from b12x._lib.utils import pdl as pdl_mod
from b12x.attention import compressed_sparse_mla as mla
from b12x.attention import mla_compress
from b12x.attention._shared.mla import kv_cache as kv_mod
from b12x.attention.compressed_sparse_mla import cache_writer as cw_mod
from b12x.attention.compressed_sparse_mla import rotary
from b12x.attention.mla_compress import _cute as mc_cute
from b12x.preparation import PreparationSession, PreparedCall
from b12x.testing.reference.helpers import require_b12x


def _require_sm120() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    major, _ = torch.cuda.get_device_capability()
    if major < 12:
        pytest.skip(f"SM120+ required, found SM{major}x")
    return torch.device("cuda", torch.cuda.current_device())


def _rotary_reference(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    rope_dim: int,
    inverse: bool,
    ratio: int,
) -> torch.Tensor:
    orig_2d = x.ndim == 2
    x3 = x.unsqueeze(1) if orig_2d else x
    rows, heads, dim = x3.shape
    nope_dim = dim - rope_dim
    rope_pairs = rope_dim // 2
    out = torch.zeros_like(x3)
    pos_eff = (positions // ratio) * ratio if ratio > 1 else positions
    valid = pos_eff >= 0
    if valid.any():
        idx = pos_eff[valid]
        cs = cos_sin_cache[idx].float()
        cos = cs[:, :rope_pairs].unsqueeze(1)
        sin = cs[:, rope_pairs : 2 * rope_pairs].unsqueeze(1)
        xv = x3[valid]
        out_v = torch.empty_like(xv)
        if nope_dim > 0:
            out_v[..., :nope_dim] = xv[..., :nope_dim]
        rope = xv[..., nope_dim:].float()
        v_even = rope[..., 0::2]
        v_odd = rope[..., 1::2]
        if inverse:
            o_even = v_even * cos + v_odd * sin
            o_odd = v_odd * cos - v_even * sin
        else:
            o_even = v_even * cos - v_odd * sin
            o_odd = v_odd * cos + v_even * sin
        out_rope = torch.stack(
            (o_even.to(torch.bfloat16), o_odd.to(torch.bfloat16)), dim=-1
        )
        out_v[..., nope_dim:] = out_rope.reshape(xv.shape[0], heads, rope_dim)
        out[valid] = out_v
    return out.squeeze(1) if orig_2d else out


def _make_cos_sin(
    max_pos: int, rope_dim: int, dtype: torch.dtype, device: torch.device, seed: int
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    angles = torch.randn((max_pos, rope_dim // 2), generator=gen, dtype=torch.float32)
    return torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1).to(
        device=device, dtype=dtype
    )


def _run_prepared_rotary(
    query: rotary.Query,
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    device = x.device
    plan = rotary.plan(query, device=device)
    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        res = sess.prepare(
            (
                plan.request(
                    name="rotary",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(x, positions, cos_sin_cache, out=out)
                    ),
                ),
            )
        )
        prepared_plan = res.plans["rotary"]
        sess.freeze()
        out.fill_(float("nan"))
        rotary.rotate(x, positions, cos_sin_cache, out=out, plan=prepared_plan)
        torch.cuda.synchronize(device)
    return out


# =============================================================================
# CPU contract tests (no GPU required)
# =============================================================================


def test_rotation_pdl_key_and_compile_spec_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _rotation_pdl_key gating (<=256 vs >256, env=0/1, non-SM120) and spec version 2."""
    monkeypatch.setattr(pdl_mod, "get_sm_version", lambda _dev: 120)

    def _payload(max_rows: int) -> dict[str, object]:
        return dict(
            rotary.TUNING.encode_query(
                rotary.Query(max_rows=max_rows, heads=1, dim=512, rope_dim=64)
            )
        )

    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    assert rotary._rotation_pdl_key(_payload(1), 0) == (True,)
    assert rotary._rotation_pdl_key(_payload(256), 0) == (True,)
    assert rotary._rotation_pdl_key(_payload(257), 0) == (False,)

    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
    assert rotary._rotation_pdl_key(_payload(1), 0) == (False,)
    assert rotary._rotation_pdl_key(_payload(256), 0) == (False,)
    assert rotary._rotation_pdl_key(_payload(257), 0) == (False,)

    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    monkeypatch.setattr(pdl_mod, "get_sm_version", lambda _dev: 90)
    assert rotary._rotation_pdl_key(_payload(16), 0) == (False,)

    # Verify compile_rotation emits KernelCompileSpec version 2 and folds use_pdl into hash_key.
    monkeypatch.setattr(pdl_mod, "get_sm_version", lambda _dev: 120)
    captured: list[tuple[rotary._Rotate, object]] = []

    def _fake_compile_cute(entry, *_args, compile_spec):
        captured.append((entry, compile_spec))
        return compile_spec

    monkeypatch.setattr(rotary, "compile_cute", _fake_compile_cute)
    monkeypatch.setattr(rotary, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(torch.cuda, "device", lambda _ord: nullcontext())
    rotary.compile_rotation.cache_clear()
    try:
        monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
        spec_on = rotary.compile_rotation(_payload(16), 0)
        spec_large = rotary.compile_rotation(_payload(257), 0)
        monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
        spec_off = rotary.compile_rotation(_payload(16), 0)
    finally:
        rotary.compile_rotation.cache_clear()

    assert len(captured) == 3
    entry_on, _ = captured[0]
    entry_large, _ = captured[1]
    entry_off, _ = captured[2]
    assert entry_on.use_pdl is True
    assert entry_large.use_pdl is False
    assert entry_off.use_pdl is False
    assert spec_on.kernel_id == "attention.compressed_sparse_mla.rotate"
    assert spec_on.version == 2
    assert spec_large.version == 2
    assert spec_off.version == 2
    assert spec_on.hash_key != spec_off.hash_key
    assert spec_large.hash_key == spec_off.hash_key


# =============================================================================
# CUDA numerical parity tests for rotary.plan / rotary.rotate
# =============================================================================


@pytest.mark.parametrize(
    ("dim", "rope_dim", "heads", "inverse", "ratio", "cos_sin_dtype"),
    [
        # split_warps hot path (dim=512, rope_dim=64 -> nope_dim=448, 56 v4 vecs + 32 pairs)
        (512, 64, 1, False, 1, "float32"),
        (512, 64, 4, True, 1, "bfloat16"),
        (512, 64, 2, False, 2, "float32"),
        # general path: nope_dim == 0
        (64, 64, 2, False, 1, "float32"),
        (64, 64, 2, True, 2, "bfloat16"),
        # general path: nope_dim % 8 != 0 (nope_dim = 6)
        (70, 64, 2, False, 1, "float32"),
        (70, 64, 2, True, 2, "bfloat16"),
        # general path: nope_dim // 8 > 64 (nope_dim = 576 -> 72 vecs > 64)
        (640, 64, 2, False, 1, "float32"),
        (640, 64, 2, True, 3, "bfloat16"),
    ],
)
@torch.inference_mode()
def test_rotary_parity_split_warps_and_general_paths(
    dim: int,
    rope_dim: int,
    heads: int,
    inverse: bool,
    ratio: int,
    cos_sin_dtype: str,
) -> None:
    device = require_b12x()
    rows = 8
    gen = torch.Generator(device="cpu").manual_seed(100 + dim + heads + ratio)
    shape = (rows, dim) if heads == 1 else (rows, heads, dim)
    x = (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.5).to(
        device=device, dtype=torch.bfloat16
    )
    positions = torch.tensor(
        [0, 1, 2, -1, 5, 7, -3, 10], dtype=torch.int64, device=device
    )
    cs_dtype = getattr(torch, cos_sin_dtype)
    cos_sin = _make_cos_sin(32, rope_dim, cs_dtype, device, seed=200 + dim)
    out = torch.empty_like(x)

    query = rotary.Query(
        max_rows=rows,
        heads=heads,
        dim=dim,
        rope_dim=rope_dim,
        inverse=inverse,
        ratio=ratio,
        cos_sin_dtype=cos_sin_dtype,
    )
    _run_prepared_rotary(query, x, positions, cos_sin, out)
    ref = _rotary_reference(
        x, positions, cos_sin, rope_dim=rope_dim, inverse=inverse, ratio=ratio
    )

    nope_dim = dim - rope_dim
    # Negative positions must be exact zeros.
    neg_mask = positions < 0
    assert torch.equal(out[neg_mask], torch.zeros_like(out[neg_mask]))
    # NoPE slice must be bitwise identical.
    if nope_dim > 0:
        assert torch.equal(out[..., :nope_dim], ref[..., :nope_dim])
    # RoPE slice must match reference within BF16 rounding (FMA vs mul-add).
    torch.testing.assert_close(
        out[..., nope_dim:], ref[..., nope_dim:], rtol=1e-2, atol=2e-2
    )


@pytest.mark.parametrize(
    ("dim", "rope_dim", "align_mode"),
    [
        # split_warps: 16B aligned vs misaligned x vs misaligned out
        (512, 64, "aligned"),
        (512, 64, "misaligned_x"),
        (512, 64, "misaligned_out"),
        # general nope_dim // 8 > 64: aligned vs misaligned x & out
        (640, 64, "aligned"),
        (640, 64, "misaligned_x"),
        (640, 64, "misaligned_out"),
        # general nope_dim % 8 != 0: exercises pair_aligned=False and dim % 8 != 0 zero-fill
        (70, 64, "misaligned_x"),
        (70, 64, "misaligned_out"),
    ],
)
@torch.inference_mode()
def test_rotary_alignment_fallbacks_and_negative_position_zero_fill(
    dim: int, rope_dim: int, align_mode: str
) -> None:
    device = require_b12x()
    rows, heads = 6, 2
    numel = rows * heads * dim
    gen = torch.Generator(device="cpu").manual_seed(300 + dim)
    src = (
        torch.randn((rows, heads, dim), generator=gen, dtype=torch.float32) * 0.5
    ).to(device=device, dtype=torch.bfloat16)
    x_buf = torch.empty((numel + 8,), dtype=torch.bfloat16, device=device)
    out_buf = torch.empty((numel + 8,), dtype=torch.bfloat16, device=device)
    x_off = 1 if align_mode == "misaligned_x" else 0
    out_off = 1 if align_mode == "misaligned_out" else 0
    x = x_buf[x_off : x_off + numel].view(rows, heads, dim)
    out = out_buf[out_off : out_off + numel].view(rows, heads, dim)
    x.copy_(src)
    if align_mode == "misaligned_x":
        assert (x.data_ptr() & 15) == 2
    if align_mode == "misaligned_out":
        assert (out.data_ptr() & 15) == 2

    positions = torch.tensor([-1, 0, 3, -5, 4, 9], dtype=torch.int64, device=device)
    cos_sin = _make_cos_sin(32, rope_dim, torch.float32, device, seed=400 + dim)
    query = rotary.Query(
        max_rows=rows,
        heads=heads,
        dim=dim,
        rope_dim=rope_dim,
        inverse=False,
        ratio=1,
        cos_sin_dtype="float32",
    )
    _run_prepared_rotary(query, x, positions, cos_sin, out)
    ref = _rotary_reference(
        x, positions, cos_sin, rope_dim=rope_dim, inverse=False, ratio=1
    )

    nope_dim = dim - rope_dim
    assert torch.equal(out[positions < 0], torch.zeros_like(out[positions < 0]))
    if nope_dim > 0:
        assert torch.equal(out[..., :nope_dim], ref[..., :nope_dim])
    torch.testing.assert_close(
        out[..., nope_dim:], ref[..., nope_dim:], rtol=1e-2, atol=2e-2
    )


# =============================================================================
# CUDA parity for 32B / 16B / 4B aligned rows in deepseek_v41 indexed kv_cache
# =============================================================================


@pytest.mark.parametrize("pdl_env", ["0", "1"])
@torch.inference_mode()
def test_dsv41_indexed_cache_writer_alignment_parity(
    pdl_env: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """32B (v8), 16B (v4), and 4B (u32) aligned rows produce bitwise identical DSV4.1 indexed caches."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", pdl_env)

    rows = 7  # exercises 4-token/CTA full CTA + 3-token partial tail CTA
    page_size = 16
    num_pages = 3
    page_bytes = mla.page_nbytes(
        page_size, cache_kind="indexed", cache_format="deepseek_v41"
    )
    gen = torch.Generator(device="cpu").manual_seed(505)
    base_kv = (torch.randn((rows, 512), generator=gen, dtype=torch.float32) * 0.75).to(
        device=device, dtype=torch.bfloat16
    )
    base_kv[2].zero_()
    slots = torch.tensor(
        [0, 5, -1, page_size + 3, 2 * page_size + 15, num_pages * page_size, 11],
        dtype=torch.int64,
        device=device,
    )

    # Build 32B-aligned, 16B-only-aligned, and 4B-only-aligned BF16 views of identical values.
    buf = torch.empty((rows * 512 + 32,), dtype=torch.bfloat16, device=device)
    base32 = ((-int(buf.data_ptr())) % 32) // 2
    kv_views = {
        "32B": buf[base32 : base32 + rows * 512].view(rows, 512),
        "16B": buf[base32 + 8 : base32 + 8 + rows * 512].view(rows, 512),
        "4B": buf[base32 + 2 : base32 + 2 + rows * 512].view(rows, 512),
    }
    assert (kv_views["32B"].data_ptr() & 31) == 0
    assert (kv_views["16B"].data_ptr() & 31) == 16
    assert (kv_views["4B"].data_ptr() & 15) == 4

    outputs: dict[str, torch.Tensor] = {}
    plan = mla.plan_cache_writer(
        mla.CacheWriterQuery(
            max_rows=rows,
            page_size=page_size,
            cache_kind="indexed",
            cache_format="deepseek_v41",
            slot_dtype="int64",
        ),
        device=device,
    )
    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        primer_cache = torch.full(
            (num_pages, page_bytes), 0xA5, dtype=torch.uint8, device=device
        )
        kv_views["32B"].copy_(base_kv)
        res = sess.prepare(
            (
                plan.request(
                    name="dsv41-indexed",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(kv_views["32B"], primer_cache, slots)
                    ),
                ),
            )
        )
        prepared_plan = res.plans["dsv41-indexed"]
        sess.freeze()
        for label, kv_view in kv_views.items():
            kv_view.copy_(base_kv)
            cache = torch.full(
                (num_pages, page_bytes), 0xA5, dtype=torch.uint8, device=device
            )
            mla.write_cache(kv_view, cache, slots, plan=prepared_plan)
            torch.cuda.synchronize(device)
            outputs[label] = cache

    assert torch.equal(outputs["32B"], outputs["16B"])
    assert torch.equal(outputs["32B"], outputs["4B"])
    # Verify an unwritten slot retained the 0xA5 sentinel.
    assert (outputs["32B"][0, 288 : 2 * 288] == 0xA5).all()


# =============================================================================
# SM120 delayed-producer CUDA-graph PDL replay + SASS audit
# =============================================================================


@triton.jit
def _pdl_timer():
    return tl.inline_asm_elementwise(
        "mov.u64 $0, %globaltimer;",
        constraints="=l",
        args=[],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _delayed_copy_u8(src_ptr, dst_ptr, COUNT: tl.constexpr, DELAY_NS: tl.constexpr):
    tl.extra.cuda.gdc_launch_dependents()
    started = _pdl_timer()
    now = started
    while now - started < DELAY_NS:
        now = _pdl_timer()
    offsets = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    mask = offsets < COUNT
    tl.store(
        dst_ptr + offsets, tl.load(src_ptr + offsets, mask=mask, other=0), mask=mask
    )


@triton.jit
def _delayed_copy_pair_u8(
    src_a,
    dst_a,
    COUNT_A: tl.constexpr,
    src_b,
    dst_b,
    COUNT_B: tl.constexpr,
    DELAY_NS: tl.constexpr,
):
    tl.extra.cuda.gdc_launch_dependents()
    started = _pdl_timer()
    now = started
    while now - started < DELAY_NS:
        now = _pdl_timer()
    offsets = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    mask_a = offsets < COUNT_A
    tl.store(
        dst_a + offsets, tl.load(src_a + offsets, mask=mask_a, other=0), mask=mask_a
    )
    mask_b = offsets < COUNT_B
    tl.store(
        dst_b + offsets, tl.load(src_b + offsets, mask=mask_b, other=0), mask=mask_b
    )


def _programmatic_edges(graph: torch.cuda.CUDAGraph) -> int:
    status, _, _, _, count = cudart.cudaGraphGetEdges(graph.raw_cuda_graph())
    assert status == cudart.cudaError_t.cudaSuccess
    status, _, _, data, returned = cudart.cudaGraphGetEdges(
        graph.raw_cuda_graph(), count
    )
    assert status == cudart.cudaError_t.cudaSuccess and returned == count
    return sum(
        int(edge.from_port) == 1 and int(edge.type) == 1 for edge in data[:returned]
    )


def _find_cuobjdump() -> str | None:
    found = shutil.which("cuobjdump")
    if found:
        return found
    for candidate in ("/usr/local/cuda/bin/cuobjdump",):
        if Path(candidate).is_file():
            return candidate
    cand = Path(triton.__file__).resolve().parent / "backends/nvidia/bin/cuobjdump"
    if cand.is_file():
        return str(cand)
    return None


def _extract_em_cuda_cubins(path: Path) -> list[bytes]:
    data = path.read_bytes()
    cubins: list[bytes] = []
    pos = 1
    while True:
        idx = data.find(b"\x7fELF", pos)
        if idx < 0:
            break
        pos = idx + 4
        if idx + 64 <= len(data) and struct.unpack_from("<H", data, idx + 18)[0] == 190:
            e_phoff, e_shoff = struct.unpack_from("<QQ", data, idx + 32)
            e_phentsize, e_phnum, e_shentsize, e_shnum = struct.unpack_from(
                "<HHHH", data, idx + 54
            )
            size = 64
            if e_shoff and e_shnum:
                size = max(size, e_shoff + e_shentsize * e_shnum)
                for s in range(e_shnum):
                    off = idx + e_shoff + s * e_shentsize
                    if off + 40 <= len(data):
                        sh_type = struct.unpack_from("<I", data, off + 4)[0]
                        sh_off, sh_sz = struct.unpack_from("<QQ", data, off + 24)
                        if sh_type != 8:
                            size = max(size, sh_off + sh_sz)
            if e_phoff and e_phnum:
                size = max(size, e_phoff + e_phentsize * e_phnum)
                for p in range(e_phnum):
                    off = idx + e_phoff + p * e_phentsize
                    if off + 40 <= len(data):
                        p_off, _, _, p_filesz = struct.unpack_from(
                            "<QQQQ", data, off + 8
                        )
                        size = max(size, p_off + p_filesz)
            end = min(len(data), idx + size)
            cubins.append(data[idx:end])
            pos = end
    return cubins


@torch.inference_mode()
def test_sm120_pdl_delayed_producer_rotary_compress_kv_cache_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Delayed-producer CUDA-graph PDL replay across rotary -> kv_cache and mla_compress -> kv_cache."""
    device = _require_sm120()
    rows = 4
    page_size = 16
    page_bytes = mla.page_nbytes(
        page_size, cache_kind="indexed", cache_format="deepseek_v41"
    )
    gen = torch.Generator(device="cpu").manual_seed(909)

    # Two distinct non-zero input patterns alternated across replays to expose any stale .nc cache line.
    x_patterns = [
        (torch.randn((rows, 512), generator=gen) * 0.5 + (0.25 * (i + 1))).to(
            device=device, dtype=torch.bfloat16
        )
        for i in range(2)
    ]
    comp_val_patterns = [
        (torch.randn((rows, 512), generator=gen) * 0.5 + (0.3 * (i + 1))).to(
            device=device, dtype=torch.float32
        )
        for i in range(2)
    ]
    comp_gate_patterns = [
        (torch.randn((rows, 512), generator=gen) * 2.0).to(
            device=device, dtype=torch.float32
        )
        for i in range(2)
    ]
    pending_val_init = [
        (torch.randn((4, 512), generator=gen) * 0.4).to(
            device=device, dtype=torch.float32
        )
        for _ in range(2)
    ]
    pending_gate_init = [
        (torch.randn((4, 512), generator=gen) * 1.5).to(
            device=device, dtype=torch.float32
        )
        for _ in range(2)
    ]

    x_src = x_patterns[0].clone()
    x_in = torch.zeros_like(x_src)
    rot_out = torch.empty_like(x_src)
    positions = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=device)
    cos_sin = _make_cos_sin(16, 64, torch.float32, device, seed=910)
    slots = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=device)
    cache_from_rot = torch.full((1, page_bytes), 0xA5, dtype=torch.uint8, device=device)
    cache_from_comp = torch.full(
        (1, page_bytes), 0xA5, dtype=torch.uint8, device=device
    )

    comp_val_src = comp_val_patterns[0].clone()
    comp_gate_src = comp_gate_patterns[0].clone()
    comp_owned = dict(
        values=torch.zeros_like(comp_val_src),
        gates=torch.zeros_like(comp_gate_src),
        weight=torch.linspace(-0.8, 1.2, 512, device=device),
        # Request 0: tokens [0, 3) starting at pos 1 -> token 0 reads pending state 0,
        # token 2 is even pos 3? Wait: start_pos=1 -> pos [1, 2, 3]: token 0 (pos 1) uses pending_position==0,
        # token 2 (pos 3) uses token 1 (pos 2); request 1: token [3, 4) at pos 0 -> commit() saves carry!
        query_start_loc=torch.tensor([0, 3, 4], dtype=torch.int32, device=device),
        positions=torch.tensor([1, 0], dtype=torch.int64, device=device),
        state_ids=torch.tensor([0, 1], dtype=torch.int64, device=device),
        destination_slots=slots.clone(),
        live_counts=torch.tensor([4, 2], dtype=torch.int32, device=device),
        pending_values=pending_val_init[0].clone(),
        pending_gates=pending_gate_init[0].clone(),
        pending_position=torch.tensor(
            [0, -1, -1, -1], dtype=torch.int64, device=device
        ),
        out=torch.empty((rows, 512), dtype=torch.bfloat16, device=device),
        emitted=torch.empty((rows,), dtype=torch.bool, device=device),
        emitted_slots=torch.empty((rows,), dtype=torch.int64, device=device),
    )

    rot_q = rotary.Query(
        max_rows=rows, heads=1, dim=512, rope_dim=64, cos_sin_dtype="float32"
    )
    comp_caps = mla_compress.Caps(
        device=device, max_tokens=rows, max_requests=2, max_states=4, ratio=2
    )
    cw_q = mla.CacheWriterQuery(
        max_rows=rows,
        page_size=page_size,
        cache_kind="indexed",
        cache_format="deepseek_v41",
        slot_dtype="int64",
    )

    def _run_eager_reference(pat_idx: int):
        monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
        rot_plan = rotary.plan(rot_q, device=device)
        comp_plan = mla_compress.plan(comp_caps)
        cw_plan = mla.plan_cache_writer(cw_q, device=device)
        ref_rot = torch.empty_like(x_src)
        ref_cache_rot = torch.full_like(cache_from_rot, 0xA5)
        ref_cache_comp = torch.full_like(cache_from_comp, 0xA5)
        ref_comp = {k: v.clone() for k, v in comp_owned.items()}
        ref_comp["values"].copy_(comp_val_patterns[pat_idx])
        ref_comp["gates"].copy_(comp_gate_patterns[pat_idx])
        ref_comp["pending_values"].copy_(pending_val_init[pat_idx])
        ref_comp["pending_gates"].copy_(pending_gate_init[pat_idx])
        ref_comp["pending_position"].copy_(
            torch.tensor([0, -1, -1, -1], dtype=torch.int64, device=device)
        )
        with PreparationSession(
            device=device, autotune=False, compile_workers=1
        ) as sess:
            res = sess.prepare(
                (
                    rot_plan.request(
                        name="rot-ref",
                        prepare_call=lambda st: PreparedCall(
                            run=lambda: st.run(
                                x_patterns[pat_idx], positions, cos_sin, out=ref_rot
                            )
                        ),
                    ),
                    comp_plan.request(
                        name="comp-ref",
                        prepare_call=lambda st: PreparedCall(
                            run=lambda: st.run(st.bind(**ref_comp))
                        ),
                    ),
                    cw_plan.request(
                        name="cw-ref",
                        prepare_call=lambda st: PreparedCall(
                            run=lambda: st.run(ref_rot, ref_cache_rot, slots)
                        ),
                    ),
                )
            )
            p_rot = res.plans["rot-ref"]
            p_comp = res.plans["comp-ref"]
            p_cw = res.plans["cw-ref"]
            sess.freeze()
            ref_comp["pending_values"].copy_(pending_val_init[pat_idx])
            ref_comp["pending_gates"].copy_(pending_gate_init[pat_idx])
            ref_comp["pending_position"].copy_(
                torch.tensor([0, -1, -1, -1], dtype=torch.int64, device=device)
            )
            ref_rot.zero_()
            ref_cache_rot.fill_(0xA5)
            ref_cache_comp.fill_(0xA5)
            rotary.rotate(
                x_patterns[pat_idx], positions, cos_sin, out=ref_rot, plan=p_rot
            )
            mla.write_cache(ref_rot, ref_cache_rot, slots, plan=p_cw)
            binding = mla_compress.bind(p_comp, **ref_comp)
            mla_compress.run(binding)
            mla.write_cache(
                ref_comp["out"],
                ref_cache_comp,
                ref_comp["emitted_slots"],
                plan=p_cw,
            )
            torch.cuda.synchronize(device)
        return (
            ref_rot.clone(),
            ref_cache_rot.clone(),
            ref_comp["out"].clone(),
            ref_comp["pending_values"].clone(),
            ref_comp["pending_gates"].clone(),
            ref_cache_comp.clone(),
        )

    refs = [_run_eager_reference(0), _run_eager_reference(1)]

    # Now capture the delayed-producer -> rotary -> kv_cache and
    # delayed-producer -> mla_compress -> kv_cache chain with consumer PDL enabled.
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    rot_plan = rotary.plan(rot_q, device=device)
    comp_plan = mla_compress.plan(comp_caps)
    cw_plan = mla.plan_cache_writer(cw_q, device=device)

    x_bytes = x_in.numel() * x_in.element_size()
    v_bytes = comp_owned["values"].numel() * comp_owned["values"].element_size()
    g_bytes = comp_owned["gates"].numel() * comp_owned["gates"].element_size()
    delay_ns = 500_000

    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        res = sess.prepare(
            (
                rot_plan.request(
                    name="rot-pdl",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(x_in, positions, cos_sin, out=rot_out)
                    ),
                ),
                comp_plan.request(
                    name="comp-pdl",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(st.bind(**comp_owned))
                    ),
                ),
                cw_plan.request(
                    name="cw-pdl",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(rot_out, cache_from_rot, slots)
                    ),
                ),
            )
        )
        p_rot = res.plans["rot-pdl"]
        p_comp = res.plans["comp-pdl"]
        p_cw = res.plans["cw-pdl"]
        comp_binding = mla_compress.bind(p_comp, **comp_owned)

        def _chain_body():
            _delayed_copy_u8[(triton.cdiv(x_bytes, 1024),)](
                x_src.view(torch.uint8).reshape(-1),
                x_in.view(torch.uint8).reshape(-1),
                COUNT=x_bytes,
                DELAY_NS=delay_ns,
                launch_pdl=True,
            )
            rotary.rotate(x_in, positions, cos_sin, out=rot_out, plan=p_rot)
            mla.write_cache(rot_out, cache_from_rot, slots, plan=p_cw)

            _delayed_copy_pair_u8[(triton.cdiv(max(v_bytes, g_bytes), 1024),)](
                comp_val_src.view(torch.uint8).reshape(-1),
                comp_owned["values"].view(torch.uint8).reshape(-1),
                v_bytes,
                comp_gate_src.view(torch.uint8).reshape(-1),
                comp_owned["gates"].view(torch.uint8).reshape(-1),
                g_bytes,
                DELAY_NS=delay_ns,
                launch_pdl=True,
            )
            mla_compress.run(comp_binding)
            mla.write_cache(
                comp_owned["out"],
                cache_from_comp,
                comp_owned["emitted_slots"],
                plan=p_cw,
            )

        # Warm up Triton producer + graph chain before capture (outside session.capture()).
        _chain_body()
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph(keep_graph=True)
        try:
            with sess.capture(), torch.cuda.graph(graph):
                _chain_body()
            graph.instantiate()
            edges = _programmatic_edges(graph)
            assert edges >= 4, (
                f"expected >= 4 programmatic PDL graph edges across chain, got {edges}"
            )
            for trial in range(10):
                pat = trial & 1
                x_src.copy_(x_patterns[pat])
                comp_val_src.copy_(comp_val_patterns[pat])
                comp_gate_src.copy_(comp_gate_patterns[pat])
                # Poison consumer inputs and outputs before replay.
                x_in.zero_()
                rot_out.fill_(float("nan"))
                comp_owned["values"].zero_()
                comp_owned["gates"].zero_()
                comp_owned["out"].fill_(float("nan"))
                comp_owned["pending_values"].copy_(pending_val_init[pat])
                comp_owned["pending_gates"].copy_(pending_gate_init[pat])
                comp_owned["pending_position"].copy_(
                    torch.tensor([0, -1, -1, -1], dtype=torch.int64, device=device)
                )
                cache_from_rot.fill_(0xA5)
                cache_from_comp.fill_(0xA5)
                torch.cuda.synchronize(device)

                graph.replay()
                torch.cuda.synchronize(device)

                (
                    ref_rot,
                    ref_cache_rot,
                    ref_comp_out,
                    ref_pv,
                    ref_pg,
                    ref_cache_comp,
                ) = refs[pat]
                assert torch.equal(
                    rot_out.view(torch.uint16), ref_rot.view(torch.uint16)
                ), f"trial {trial}: rotary PDL mismatch"
                assert torch.equal(cache_from_rot, ref_cache_rot), (
                    f"trial {trial}: rotary -> kv_cache PDL mismatch"
                )
                assert torch.equal(
                    comp_owned["out"].view(torch.uint16),
                    ref_comp_out.view(torch.uint16),
                ), f"trial {trial}: mla_compress PDL mismatch"
                assert torch.equal(comp_owned["pending_values"], ref_pv), (
                    f"trial {trial}: mla_compress commit pending_values PDL mismatch"
                )
                assert torch.equal(comp_owned["pending_gates"], ref_pg), (
                    f"trial {trial}: mla_compress commit pending_gates PDL mismatch"
                )
                assert torch.equal(cache_from_comp, ref_cache_comp), (
                    f"trial {trial}: mla_compress -> kv_cache PDL mismatch"
                )
        finally:
            graph.reset()


@torch.inference_mode()
def test_sm120_pdl_sass_rotary_compress_kv_cache_coherent_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify via cuobjdump -sass that consumer-PDL kernels emit ACQBULK before LDGs and zero LDG.E.CONSTANT."""
    device = _require_sm120()
    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not available")
    ordinal = int(device.index or 0)

    cache_dir = tmp_path / "pdl_sass_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")

    clear_compile_cache()
    rotary.compile_rotation.cache_clear()
    mc_cute.compile_compress.cache_clear()
    mc_cute._compile_compress_no_commit.cache_clear()
    cw_mod.compile_cache_writer.cache_clear()
    kv_mod.clear_nvfp4_mla_fp8_rope_kv_cache_kernel_cache()
    try:
        rot_payload = rotary.TUNING.encode_query(
            rotary.Query(max_rows=16, heads=1, dim=512, rope_dim=64)
        )
        rotary.compile_rotation(rot_payload, ordinal)
        mc_cute.compile_compress(2, 16, 4, 4, ordinal)
        cw_mod.compile_cache_writer(
            mla.CacheWriterQuery(
                max_rows=16,
                page_size=64,
                cache_kind="indexed",
                cache_format="deepseek_v41",
                slot_dtype="int64",
            ).to_dict(),
            ordinal,
        )
        kv_c = torch.empty((16, 512), dtype=torch.bfloat16, device=device)
        kv_cache_304 = torch.empty((2, 64, 304), dtype=torch.uint8, device=device)
        slots = torch.arange(16, dtype=torch.int64, device=device)
        kv_mod._compile_nvfp4_mla_writer(
            kv_c, kv_c, kv_cache_304, slots, True, False, max_tokens=16
        )
    finally:
        clear_compile_cache()
        rotary.compile_rotation.cache_clear()
        mc_cute.compile_compress.cache_clear()
        mc_cute._compile_compress_no_commit.cache_clear()
        cw_mod.compile_cache_writer.cache_clear()
        kv_mod.clear_nvfp4_mla_fp8_rope_kv_cache_kernel_cache()

    objs = sorted(cache_dir.rglob("*.o"))
    assert len(objs) >= 4, f"expected >= 4 compiled PDL objects, found {len(objs)}"
    ldg_re = re.compile(r"\b(LDG|UTMALDG|LDGSTS)\b")
    audited_funcs = 0
    for obj in objs:
        cubins = _extract_em_cuda_cubins(obj)
        assert cubins, f"no embedded EM_CUDA cubin found in {obj}"
        for cubin in cubins:
            with tempfile.NamedTemporaryFile(suffix=".cubin") as tf:
                tf.write(cubin)
                tf.flush()
                sass = subprocess.check_output([cuobjdump, "-sass", tf.name], text=True)
            for block in re.split(r"(?=Function\s*:\s*)", sass):
                m_fn = re.search(r"Function\s*:\s*(\S+)", block)
                if not m_fn:
                    continue
                audited_funcs += 1
                fname = m_fn.group(1)
                acq_seen = False
                before_acq: list[str] = []
                ldg_const: list[str] = []
                for line in block.splitlines():
                    if "ACQBULK" in line:
                        acq_seen = True
                    if ldg_re.search(line):
                        if not acq_seen:
                            before_acq.append(line.strip())
                        if "CONSTANT" in line:
                            ldg_const.append(line.strip())
                assert acq_seen, f"{fname}: missing ACQBULK in SASS"
                assert not before_acq, (
                    f"{fname}: ptxas hoisted {len(before_acq)} LDG(s) above ACQBULK: "
                    f"{before_acq[:3]}"
                )
                assert not ldg_const, (
                    f"{fname}: non-coherent LDG.E.CONSTANT found in consumer-PDL SASS: "
                    f"{ldg_const[:3]}"
                )
    assert audited_funcs >= 5
