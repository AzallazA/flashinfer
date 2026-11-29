"""CPU contract and SM120 parity tests for consumer PDL."""

from __future__ import annotations

import ast

import inspect

from pathlib import Path


import pytest

import torch


from b12x._lib.program_cache import PreparationProgramCache
from b12x._lib.utils.pdl import parse_pdl_env, sm120_consumer_pdl_enabled

from b12x.attention._shared.mla import kernel as mla_kernel

from b12x.attention._shared.mla.compressed_reference import (
    COMPRESSED_SPARSE_MLA_HEAD_DIM,
    COMPRESSED_SPARSE_MLA_NOPE_DIM,
    COMPRESSED_SPARSE_MLA_ROPE_DIM,
    pack_compressed_sparse_mla_kv_cache_reference,
)

from b12x.attention.compressed_sparse_mla._scratch import (
    B12XCompressedSparseMLAScratchCaps,
    _compressed_sparse_mla_scratch_layout,
    _materialize_compressed_sparse_mla_scratch,
)


from b12x.gemm.bf16_gemv._dual_tc import (
    compile_dual_tc_projection,
    dual_tc_flags_numel,
    dual_tc_scratch_numel,
)

from b12x.gemm.bf16_gemv._tensor_core import (
    compile_tc_projection,
    tc_splitk_flags_bytes,
    tc_splitk_scratch_bytes,
)


from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
    compile_mxfp8_tc_gemv,
    compile_mxfp8_tc_gemv_rope,
    mxfp8_tc_gemv_flags_bytes,
    mxfp8_tc_gemv_workspace_bytes,
)

from b12x.gemm.blockscaled._nvfp4_tc_gemv import (
    compile_nvfp4_tc_gemv,
    nvfp4_tc_gemv_flags_bytes,
    nvfp4_tc_gemv_workspace_bytes,
)

from b12x.gemm.wo_projection._tc_gemv import (
    compile_grouped_woa_tc_gemv,
    wo_a16_tc_gemv_flags_bytes,
    wo_a16_tc_gemv_splitk_bytes,
)

from b12x.moe._shared.kernels.w4a8_compact_micro import (
    launch_w4a8_compact_micro,
    micro_scratch_nbytes,
)


def _require_sm120() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    major, _ = torch.cuda.get_device_capability()
    if major < 12:
        pytest.skip(f"SM120+ required, found SM{major}x")
    return torch.device("cuda", torch.cuda.current_device())


def _make_mxfp8_weight(
    n: int, k: int, device: torch.device, *, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build finite E4M3 weight bytes [n, k] and F8_128x4 UE8M0 scale bytes."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mag = torch.randint(0, 120, (n, k), generator=gen, dtype=torch.uint8)
    sign = torch.randint(0, 2, (n, k), generator=gen, dtype=torch.uint8) << 7
    vals = (mag | sign).to(device)
    n_tiles = (n + 127) // 128
    k_blocks4 = ((k // 32) + 3) // 4
    scales = torch.randint(
        122, 127, (n_tiles * k_blocks4 * 512,), generator=gen, dtype=torch.uint8
    ).to(device)
    return vals, scales


def _make_nvfp4_weight(
    n: int, k: int, device: torch.device, *, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build packed E2M1 weight bytes [n, k//2] and F8_128x4 E4M3 scales."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    vals = torch.randint(0, 256, (n, k // 2), generator=gen, dtype=torch.uint8).to(
        device
    )
    n_tiles = (n + 127) // 128
    k_blocks4 = ((k // 16) + 3) // 4
    scales = torch.randint(
        0x28, 0x44, (n_tiles * k_blocks4 * 512,), generator=gen, dtype=torch.uint8
    ).to(device)
    gscale = torch.tensor([0.5], dtype=torch.float32, device=device)
    return vals, scales, gscale


def _make_mla_workspace(
    *, rows: int, heads: int, width: int, max_chunks: int, device: torch.device
):
    caps = B12XCompressedSparseMLAScratchCaps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_width=width,
        head_dim=COMPRESSED_SPARSE_MLA_HEAD_DIM,
        v_head_dim=COMPRESSED_SPARSE_MLA_HEAD_DIM,
        max_chunks_per_row=max_chunks,
        page_size=64,
    )
    layout = _compressed_sparse_mla_scratch_layout(caps)
    storage = torch.zeros(layout.nbytes, dtype=torch.uint8, device=device)
    return _materialize_compressed_sparse_mla_scratch(caps, storage, layout, None)


def _make_dsv4_mla_case(
    *,
    rows: int,
    heads: int,
    main_width: int,
    extra_width: int,
    device: torch.device,
    seed: int = 42,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    q = torch.empty(
        (rows, heads, COMPRESSED_SPARSE_MLA_HEAD_DIM),
        dtype=torch.bfloat16,
        device=device,
    ).normal_(0.0, 0.25, generator=gen)

    def _pack(tokens: int):
        kn = torch.empty(
            (tokens, COMPRESSED_SPARSE_MLA_NOPE_DIM), dtype=torch.float32, device=device
        ).normal_(0.0, 0.3, generator=gen)
        kr = torch.empty(
            (tokens, COMPRESSED_SPARSE_MLA_ROPE_DIM), dtype=torch.float32, device=device
        ).normal_(0.0, 0.3, generator=gen)
        return pack_compressed_sparse_mla_kv_cache_reference(kn, kr, page_size=64)

    main_cache = _pack(max(main_width, 64))
    main_indices = torch.arange(main_width, dtype=torch.int32, device=device).repeat(
        rows, 1
    )
    extra_cache = _pack(max(extra_width, 64)) if extra_width > 0 else None
    extra_indices = (
        torch.arange(extra_width, dtype=torch.int32, device=device).repeat(rows, 1)
        if extra_width > 0
        else None
    )
    return q, main_cache, main_indices, extra_cache, extra_indices


def test_pdl_helper_gating_and_env_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    assert parse_pdl_env(None) is None
    assert parse_pdl_env("1") is True
    assert parse_pdl_env("true") is True
    assert parse_pdl_env("0") is False
    assert parse_pdl_env("off") is False
    with pytest.raises(ValueError, match="Invalid boolean PDL toggle"):
        parse_pdl_env("garbage")

    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    assert sm120_consumer_pdl_enabled(torch.device("cpu")) is False
    assert sm120_consumer_pdl_enabled("cpu") is False

    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 90)
    assert sm120_consumer_pdl_enabled(0) is False

    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 120)
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
    monkeypatch.delenv("B12X_TEST_OP_PDL", raising=False)
    assert sm120_consumer_pdl_enabled(0, env_var="B12X_TEST_OP_PDL") is True

    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
    assert sm120_consumer_pdl_enabled(0, env_var="B12X_TEST_OP_PDL") is False

    monkeypatch.setenv("B12X_TEST_OP_PDL", "1")
    assert sm120_consumer_pdl_enabled(0, env_var="B12X_TEST_OP_PDL") is True


def test_preparation_program_cache_isolates_pdl_env_toggles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Toggling PDL env vars produces distinct outer @program_cache(scope='preparation') entries."""
    from b12x.attention.compressed_sparse_mla._preparation import (
        compile_compressed_sparse_mla,
    )
    from b12x.attention.sparse_mla._preparation import compile_sparse_mla
    from b12x.gemm.bf16_gemv._preparation import compile_gemv
    from b12x.gemm.blockscaled._preparation import compile_packed
    from b12x.gemm.hyperconnection_gate._preparation import compile_gate
    from b12x.moe.fused_moe._preparation import compile_fused_moe

    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 120)
    for var in (
        "B12X_SM120_CONSUMER_PDL",
        "B12X_MXFP8_TC_GEMV_PDL",
        "B12X_NVFP4_TC_GEMV_PDL",
        "B12X_BF16_GEMV_PDL",
        "B12X_MLA_DECODE_PDL",
        "B12X_MLA_MERGE_PDL",
        "B12X_MLA_PREFILL_PDL",
        "B12X_W4A8_COMPACT_PDL",
    ):
        monkeypatch.delenv(var, raising=False)

    cases = [
        (
            "blockscaled_mxfp8",
            compile_packed,
            ({"q": 1}, {"c": 1}, None, None, 0, 188, (12, 0)),
            "B12X_MXFP8_TC_GEMV_PDL",
            True,
        ),
        (
            "blockscaled_nvfp4",
            compile_packed,
            ({"q": 2}, {"c": 2}, None, None, 0, 188, (12, 0)),
            "B12X_NVFP4_TC_GEMV_PDL",
            True,
        ),
        (
            "bf16_gemv",
            compile_gemv,
            ({"q": 1}, {"c": 1}, 0),
            "B12X_BF16_GEMV_PDL",
            False,
        ),
        (
            "hyperconnection_gate",
            compile_gate,
            ({"q": 1}, {"c": 1}, 0),
            "B12X_BF16_GEMV_PDL",
            False,
        ),
        (
            "compressed_sparse_mla_decode",
            compile_compressed_sparse_mla,
            ({"q": 1}, {"c": 1}, 0),
            "B12X_MLA_DECODE_PDL",
            True,
        ),
        (
            "compressed_sparse_mla_merge",
            compile_compressed_sparse_mla,
            ({"q": 2}, {"c": 2}, 0),
            "B12X_MLA_MERGE_PDL",
            True,
        ),
        (
            "compressed_sparse_mla_prefill",
            compile_compressed_sparse_mla,
            ({"q": 3}, {"c": 3}, 0),
            "B12X_MLA_PREFILL_PDL",
            True,
        ),
        (
            "sparse_mla_decode",
            compile_sparse_mla,
            ("fake_caps", 0, True),
            "B12X_MLA_DECODE_PDL",
            True,
        ),
        (
            "sparse_mla_merge",
            compile_sparse_mla,
            ("fake_caps_2", 0, True),
            "B12X_MLA_MERGE_PDL",
            True,
        ),
        (
            "sparse_mla_prefill",
            compile_sparse_mla,
            ("fake_caps_3", 0, True),
            "B12X_MLA_PREFILL_PDL",
            True,
        ),
        (
            "fused_moe",
            compile_fused_moe,
            ({"q": 1}, {"c": 1}, {"w": 1}, (1, 1), 0),
            "B12X_W4A8_COMPACT_PDL",
            True,
        ),
    ]

    for label, factory, args, env_var, multi_key in cases:
        calls: list[object] = []

        def _stub(*_args, _calls=calls):
            token = object()
            _calls.append(token)
            return token

        with monkeypatch.context() as mp:
            mp.setattr(factory, "_function", _stub)
            with PreparationProgramCache().activate():
                mp.setenv("B12X_SM120_CONSUMER_PDL", "0")
                mp.setenv(env_var, "0")
                entry_off = factory(*args)
                assert factory(*args) is entry_off, (
                    f"{label}: expected cache hit for PDL=0"
                )
                assert len(calls) == 1

                mp.setenv(env_var, "1")
                entry_on = factory(*args)
                assert entry_on is not entry_off, (
                    f"{label}: toggling {env_var} served stale cached preparation"
                )
                assert factory(*args) is entry_on, (
                    f"{label}: expected cache hit for PDL=1"
                )
                assert len(calls) == 2

                mp.setenv(env_var, "0")
                assert factory(*args) is entry_off, (
                    f"{label}: toggling back to PDL=0 should reuse original entry"
                )
                assert len(calls) == 2

                # Verify global B12X_SM120_CONSUMER_PDL toggle also isolates entries.
                mp.delenv(env_var, raising=False)
                mp.setenv("B12X_SM120_CONSUMER_PDL", "0")
                entry_global_off = factory(*args)
                assert entry_global_off is entry_off, (
                    f"{label}: global B12X_SM120_CONSUMER_PDL=0 should match all-off entry"
                )
                mp.setenv("B12X_SM120_CONSUMER_PDL", "1")
                entry_global_on = factory(*args)
                assert entry_global_on is not entry_off, (
                    f"{label}: global B12X_SM120_CONSUMER_PDL=1 served stale PDL=0 entry"
                )
                assert factory(*args) is entry_global_on
                if multi_key:
                    assert entry_global_on is not entry_on, (
                        f"{label}: global PDL=1 should be distinct from single-op PDL=1"
                    )
                    assert len(calls) == 3
                else:
                    assert entry_global_on is entry_on
                    assert len(calls) == 2


def test_prefill_mg_sm120_pdl_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """UnifiedPrefillMGKernel wires SM120 PDL gated by B12X_MLA_PREFILL_PDL (default ON)."""
    from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
    from b12x.attention._shared.mla import io_mg, prefill_mg

    monkeypatch.delenv("B12X_MLA_PREFILL_PDL", raising=False)
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 120)
    assert sm120_consumer_pdl_enabled(0, env_var="B12X_MLA_PREFILL_PDL", default=True)
    monkeypatch.setenv("B12X_MLA_PREFILL_PDL", "0")
    assert not sm120_consumer_pdl_enabled(
        0, env_var="B12X_MLA_PREFILL_PDL", default=True
    )
    monkeypatch.delenv("B12X_MLA_PREFILL_PDL", raising=False)
    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 89)
    assert not sm120_consumer_pdl_enabled(
        0, env_var="B12X_MLA_PREFILL_PDL", default=True
    )

    call_src = inspect.getsource(prefill_mg.UnifiedPrefillMGKernel.__call__)
    dual_src = inspect.getsource(prefill_mg.UnifiedPrefillMGKernel.call_dual)
    body_src = inspect.getsource(prefill_mg.UnifiedPrefillMGKernel._body)
    launch_src = inspect.getsource(prefill_mg._sparse_mla_prefill_mg_flat_launch)
    io_src = inspect.getsource(io_mg)

    assert "use_pdl=self.use_pdl" in call_src
    assert "use_pdl=self.use_pdl" in dual_src
    wait_idx = body_src.index("cute.arch.griddepcontrol_wait()")
    len_idx = body_src.index("section_len = Int32(topk_length[token_idx])")
    dep_idx = body_src.index("cute.arch.griddepcontrol_launch_dependents()")
    epilogue_idx = body_src.index("s7_epilogue(")
    assert wait_idx < len_idx < dep_idx < epilogue_idx
    assert "coherent_q_loads=self.use_pdl" in body_src
    assert "coherent_loads=self.use_pdl" in body_src
    assert "ld_global_v2_u32" in io_src
    assert 'env_var="B12X_MLA_PREFILL_PDL"' in launch_src
    assert 'key_field("use_pdl", int(use_pdl))' in launch_src


def test_pdl_ast_contract_all_decode_kernels() -> None:
    """Every consumer-PDL decode kernel file must wire use_pdl= and griddepcontrol_wait."""
    b12x_root = Path(inspect.getfile(mla_kernel)).parents[3]
    targets = [
        b12x_root / "gemm" / "blockscaled" / "_mxfp8_tc_gemv.py",
        b12x_root / "gemm" / "blockscaled" / "_nvfp4_tc_gemv.py",
        b12x_root / "gemm" / "wo_projection" / "_tc_gemv.py",
        b12x_root / "gemm" / "bf16_gemv" / "_tensor_core.py",
        b12x_root / "gemm" / "bf16_gemv" / "_dual_tc.py",
        b12x_root / "gemm" / "bf16_gemv" / "_kernel.py",
        b12x_root / "attention" / "_shared" / "mla" / "kernel.py",
        b12x_root / "attention" / "_shared" / "mla" / "merge.py",
        b12x_root / "attention" / "dsa_indexer" / "mxfp4.py",
        b12x_root / "attention" / "dsa_indexer" / "hierarchical_fused.py",
        b12x_root / "norm" / "mhc" / "_split_lagged.py",
        b12x_root / "moe" / "_shared" / "kernels" / "w4a8_compact_projection.py",
    ]
    for path in targets:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        has_use_pdl_kw = any(
            isinstance(node, ast.keyword) and node.arg == "use_pdl"
            for node in ast.walk(tree)
        )
        has_gdc_wait = any(
            isinstance(node, ast.Attribute) and node.attr == "griddepcontrol_wait"
            for node in ast.walk(tree)
        )
        assert has_use_pdl_kw, f"{path.name}: missing use_pdl= launch keyword"
        assert has_gdc_wait, f"{path.name}: missing griddepcontrol_wait()"

    # Verify D1 producer-bridge kernels emit griddepcontrol_launch_dependents().
    producer_targets = [
        b12x_root / "attention" / "_shared" / "mla" / "merge.py",
        b12x_root / "attention" / "dsa_indexer" / "mxfp4.py",
        b12x_root / "attention" / "dsa_indexer" / "hierarchical_fused.py",
        b12x_root / "_lib" / "dense_gemm" / "kernel.py",
        b12x_root / "norm" / "mhc" / "_split_lagged.py",
    ]
    for path in producer_targets:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        has_gdc_launch = any(
            isinstance(node, ast.Attribute)
            and node.attr == "griddepcontrol_launch_dependents"
            for node in ast.walk(tree)
        )
        assert has_gdc_launch, f"{path.name}: missing griddepcontrol_launch_dependents()"


@torch.inference_mode()
def test_pdl_0ulp_parity_decode_gemm_kernels() -> None:
    """Every consumer-PDL decode GEMM kernel is 0-ULP bit-exact with use_pdl=True vs False."""
    device = _require_sm120()
    ordinal = int(device.index or 0)
    gen = torch.Generator(device="cpu").manual_seed(2026)

    # 1. MXFP8MultiRowTCGemvKernel (split_k=1 and split_k=2)
    for n, k, sk in ((5120, 2048, 1), (2112, 5120, 2)):
        m = 8
        x = (torch.randn((m, k), generator=gen) * 0.2).to(
            device=device, dtype=torch.bfloat16
        )
        w, s = _make_mxfp8_weight(n, k, device, seed=10 + sk)
        sc = (
            torch.empty(
                mxfp8_tc_gemv_workspace_bytes(m, n, sk) // 4,
                dtype=torch.float32,
                device=device,
            )
            if sk > 1
            else None
        )
        fl = (
            torch.zeros(
                mxfp8_tc_gemv_flags_bytes(n, sk) // 4,
                dtype=torch.uint32,
                device=device,
            )
            if sk > 1
            else None
        )
        out_off = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        out_on = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        compile_mxfp8_tc_gemv(ordinal, n, k, k, m, sk, 4, use_pdl=False)(
            x, w, s, out_off, sc, fl, None
        )
        compile_mxfp8_tc_gemv(ordinal, n, k, k, m, sk, 4, use_pdl=True)(
            x, w, s, out_on, sc, fl, None
        )
        torch.cuda.synchronize(device)
        assert torch.equal(out_on.view(torch.uint16), out_off.view(torch.uint16))

    # 2. MXFP8MultiRowTCGemvKernel fused RoPE
    m, n, k, sk = 8, 1024, 5120, 2
    x = (torch.randn((m, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    w, s = _make_mxfp8_weight(n, k, device, seed=19)
    cos_sin = torch.randn((m, 64), generator=gen, dtype=torch.float32).to(device)
    sc = torch.empty(
        mxfp8_tc_gemv_workspace_bytes(m, n, sk) // 4, dtype=torch.float32, device=device
    )
    fl = torch.zeros(
        mxfp8_tc_gemv_flags_bytes(n, sk) // 4, dtype=torch.uint32, device=device
    )
    out_off = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    out_on = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    compile_mxfp8_tc_gemv_rope(ordinal, n, k, k, m, sk, 4, use_pdl=False)(
        x, w, s, out_off, cos_sin, sc, fl, None
    )
    compile_mxfp8_tc_gemv_rope(ordinal, n, k, k, m, sk, 4, use_pdl=True)(
        x, w, s, out_on, cos_sin, sc, fl, None
    )
    torch.cuda.synchronize(device)
    assert torch.equal(out_on.view(torch.uint16), out_off.view(torch.uint16))

    # 3. NVFP4MultiRowTCGemvKernel
    m, n, k, sk = 8, 2048, 5120, 2
    x = (torch.randn((m, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    w, s, gs = _make_nvfp4_weight(n, k, device, seed=21)
    sc = torch.empty(
        nvfp4_tc_gemv_workspace_bytes(m, n, sk) // 4, dtype=torch.float32, device=device
    )
    fl = torch.zeros(
        nvfp4_tc_gemv_flags_bytes(n, sk) // 4, dtype=torch.uint32, device=device
    )
    out_off = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    out_on = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    compile_nvfp4_tc_gemv(ordinal, n, k, k, m, sk, 4, use_pdl=False)(
        x, w, s, gs, out_off, sc, fl, None
    )
    compile_nvfp4_tc_gemv(ordinal, n, k, k, m, sk, 4, use_pdl=True)(
        x, w, s, gs, out_on, sc, fl, None
    )
    torch.cuda.synchronize(device)
    assert torch.equal(out_on.view(torch.uint16), out_off.view(torch.uint16))

    # 4. GroupedWoaTCGemvKernel (plain + inv-RoPE)
    m, groups, rank, width, sk = 8, 2, 1024, 4096, 2
    src = (torch.randn((m, groups, width), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    wa, sa = _make_mxfp8_weight(groups * rank, width, device, seed=25)
    pos = torch.arange(m, dtype=torch.int64, device=device)
    cs_cache = torch.randn((16, 64), generator=gen, dtype=torch.float32).to(device)
    sc = torch.empty(
        wo_a16_tc_gemv_splitk_bytes(m, groups, rank, sk) // 4,
        dtype=torch.float32,
        device=device,
    )
    fl = torch.zeros(
        wo_a16_tc_gemv_flags_bytes(groups, rank, sk) // 4,
        dtype=torch.uint32,
        device=device,
    )
    for inv_rope in (False, True):
        out_off = torch.empty((m, groups * rank), dtype=torch.bfloat16, device=device)
        out_on = torch.empty((m, groups * rank), dtype=torch.bfloat16, device=device)
        compile_grouped_woa_tc_gemv(
            ordinal,
            groups,
            rank,
            width,
            m,
            sk,
            4,
            fuse_inv_rope=inv_rope,
            use_pdl=False,
        )(src, pos, cs_cache, wa, sa, out_off, sc, fl, None)
        compile_grouped_woa_tc_gemv(
            ordinal,
            groups,
            rank,
            width,
            m,
            sk,
            4,
            fuse_inv_rope=inv_rope,
            use_pdl=True,
        )(src, pos, cs_cache, wa, sa, out_on, sc, fl, None)
        torch.cuda.synchronize(device)
        assert torch.equal(out_on.view(torch.uint16), out_off.view(torch.uint16))

    # 5. TensorCoreGemvKernel + DualBf16TCGemvKernel
    m, n, k, sk = 8, 384, 5120, 4
    x = (torch.randn((m, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    wb = (torch.randn((n, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    sc = torch.empty(
        tc_splitk_scratch_bytes(m, n, sk) // 4, dtype=torch.float32, device=device
    )
    fl = torch.zeros(
        tc_splitk_flags_bytes(n, sk) // 4, dtype=torch.uint32, device=device
    )
    out_off = torch.empty((m, n), dtype=torch.float32, device=device)
    out_on = torch.empty((m, n), dtype=torch.float32, device=device)
    compile_tc_projection(ordinal, m, sk, n, k, "float32", use_pdl=False)(
        x, wb, out_off, scratch=sc, flags=fl
    )
    compile_tc_projection(ordinal, m, sk, n, k, "float32", use_pdl=True)(
        x, wb, out_on, scratch=sc, flags=fl
    )
    torch.cuda.synchronize(device)
    assert torch.equal(out_on.view(torch.uint32), out_off.view(torch.uint32))

    n_a, n_b = 512, 384
    w_a = (torch.randn((n_a, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    w_b = (torch.randn((n_b, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    sc_d = torch.empty(
        dual_tc_scratch_numel(n_a, n_b, m, sk), dtype=torch.float32, device=device
    )
    fl_d = torch.zeros(dual_tc_flags_numel(n_a, n_b), dtype=torch.uint32, device=device)
    oa_off = torch.empty((m, n_a), dtype=torch.bfloat16, device=device)
    ob_off = torch.empty((m, n_b), dtype=torch.float32, device=device)
    oa_on, ob_on = torch.empty_like(oa_off), torch.empty_like(ob_off)
    compile_dual_tc_projection(ordinal, m, sk, n_a, n_b, k, use_pdl=False)(
        x, w_a, w_b, oa_off, ob_off, scratch=sc_d, flags=fl_d
    )
    compile_dual_tc_projection(ordinal, m, sk, n_a, n_b, k, use_pdl=True)(
        x, w_a, w_b, oa_on, ob_on, scratch=sc_d, flags=fl_d
    )
    torch.cuda.synchronize(device)
    assert torch.equal(oa_on.view(torch.uint16), oa_off.view(torch.uint16))
    assert torch.equal(ob_on.view(torch.uint32), ob_off.view(torch.uint32))


@torch.inference_mode()
def test_pdl_0ulp_parity_mla_and_w4a8_moe(monkeypatch: pytest.MonkeyPatch) -> None:
    """UnifiedDecodeKernel + Merge and W4A8CompactMicro are 0-ULP bit-exact with PDL ON vs OFF."""
    device = _require_sm120()
    rows, heads = 4, 16
    q, mc, mi, ec, ei = _make_dsv4_mla_case(
        rows=rows, heads=heads, main_width=128, extra_width=256, device=device, seed=31
    )
    ml = torch.tensor([128, 96, 64, 128], dtype=torch.int32, device=device)
    el = torch.tensor([256, 128, 64, 192], dtype=torch.int32, device=device)
    ws = _make_mla_workspace(
        rows=rows, heads=heads, width=384, max_chunks=8, device=device
    )
    out_off = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device=device)
    out_on = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device=device)

    monkeypatch.setenv("B12X_MLA_DECODE_PDL", "0")
    monkeypatch.setenv("B12X_MLA_MERGE_PDL", "0")
    mla_kernel.run_unified_decode(
        q_all=q,
        swa_k_cache=mc,
        swa_indices=mi,
        swa_topk_lengths=ml,
        indexed_k_cache=ec,
        indexed_indices=ei,
        indexed_topk_lengths=el,
        indexed_page_size=64,
        workspace=ws,
        sm_scale=512**-0.5,
        swa_page_size=64,
        forced_num_splits=4,
        out=out_off,
    )

    monkeypatch.setenv("B12X_MLA_DECODE_PDL", "1")
    monkeypatch.setenv("B12X_MLA_MERGE_PDL", "1")
    mla_kernel.run_unified_decode(
        q_all=q,
        swa_k_cache=mc,
        swa_indices=mi,
        swa_topk_lengths=ml,
        indexed_k_cache=ec,
        indexed_indices=ei,
        indexed_topk_lengths=el,
        indexed_page_size=64,
        workspace=ws,
        sm_scale=512**-0.5,
        swa_page_size=64,
        forced_num_splits=4,
        out=out_on,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(out_on.view(torch.uint16), out_off.view(torch.uint16))

    from tests.experimental.b12x.moe.test_w4a8_compact_coalesced import _make_experts

    m, k, n, top_k, num_experts = 8, 5120, 576, 6, 32
    experts, *_ = _make_experts(
        device,
        num_experts=num_experts,
        hidden_size=k,
        intermediate_size=n,
        csf=False,
        seed=44,
    )
    impl = experts._impl
    rep = impl.representation.value
    gen = torch.Generator(device="cpu").manual_seed(45)
    a = (torch.randn((m, k), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    ids = torch.randint(
        0, num_experts, (m, top_k), generator=gen, dtype=torch.int32
    ).to(device)
    ids[-1, :] = -1
    weights = torch.softmax(torch.randn((m, top_k), generator=gen), dim=-1).to(
        device=device, dtype=torch.float32
    )
    scratch = torch.empty(
        micro_scratch_nbytes(m, k, n, top_k), dtype=torch.uint8, device=device
    )
    moe_off = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    moe_on = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    common = dict(
        scratch=scratch,
        a=a,
        topk_ids=ids,
        topk_weights=weights,
        w13=rep.w13_rp,
        w13_scales=rep.w13_sfb,
        w2=rep.w2_rp,
        w2_scales=rep.w2_sfb,
        alpha1=impl.w1_alphas,
        alpha2=impl.w2_alphas,
        input_scale=impl.a1_gscale,
        down_scale=impl.a2_gscale,
        max_tokens=m,
        num_topk=top_k,
        swiglu_limit=10.0,
        fast_math=True,
        coalesced=True,
    )
    launch_w4a8_compact_micro(**common, output=moe_off, use_pdl=False)
    launch_w4a8_compact_micro(**common, output=moe_on, use_pdl=True)
    torch.cuda.synchronize(device)
    assert torch.equal(moe_on.view(torch.uint16), moe_off.view(torch.uint16))
