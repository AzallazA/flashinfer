"""SM120 CUDA-Graph A/B benchmark for ``b12x.quantization.mla_norm_mxfp8``.

Compares raw Triton (``compile_norm(..., fused_grid=False)``, grid ``(M, 2, 1)``),
raw CuTe DSL (``compile_norm(..., fused_grid=True)``, grid ``(M, 1, 1)``), and
public prepared ``mla_norm_mxfp8.plan()`` / ``mla_norm_mxfp8.run()`` on the
prepared ``(q_features=1280, kv_features=512)`` contract shape across:

  1. ``isolated`` / ``prepared``:
     Single-launch-per-graph (``--inner 1`` default) via ``b12x``'s stream-gated
     balanced race sampler (``b12x.testing.benchmark.measure_calls``) under both
     warm L2 and cold L2. Stream-gated ``--inner 1`` replay prevents back-to-back
     PDL self-overlap; pass ``--inner N`` (e.g. ``100``) to inspect multi-launch
     self-overlap explicitly.
  2. ``pdl_chain``:
     Realistic 3-kernel production MLA sequence captured in one CUDA graph:
       ``qkv_a`` (MXFP8 GEMM ``(M, 1280) -> (M, 1792)`` BF16)
       -> ``mla_norm_mxfp8`` (Triton vs CuTe vs prepared)
       -> ``q_b`` (MXFP8 GEMM ``(M, 1280) -> (M, 512)`` BF16)
     For ``M <= 96`` (the decode regime where ``b12x.gemm`` qualifies
     ``programmatic_serialization=True``), ``pdl=True`` exercises real
     producer->middle->consumer PDL handoffs without artificial self-overlap.

Run ``--dry-run`` on CPU to validate the full contract matrix without GPUs.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
import math
import statistics
import subprocess
from types import SimpleNamespace

import torch

from b12x import gemm
from b12x._lib.compile_plan import load_programs
from b12x.gemm import DenseGemmConfig, DenseGemmQuery
from b12x.gemm._tuning import (
    default_config as default_dense_gemm_config,
    validate_config as validate_dense_gemm_config,
    validate_query as validate_dense_gemm_query,
)
from b12x.preparation import PreparationSession, PreparedCall
from b12x.quantization import mla_norm_mxfp8, mxfp8
from b12x.quantization.mla_norm_mxfp8 import Config, Query
from b12x.quantization.mla_norm_mxfp8 import _preparation as mla_prep
from b12x.quantization.mla_norm_mxfp8._tuning import (
    TUNING as MLA_TUNING,
    validate_config as validate_mla_config,
    validate_query as validate_mla_query,
)
from b12x.testing.benchmark import measure_calls

try:
    from benchmarks.experimental.b12x.common import (
        make_l2_flush_fn,
        nvidia_smi_gpu_mode_snapshot,
    )
except ImportError:
    from common import make_l2_flush_fn, nvidia_smi_gpu_mode_snapshot

Q_FEATURES = 1280
KV_FEATURES = 512
PROJ_FEATURES = Q_FEATURES + KV_FEATURES
SWA_ROW_BYTES = 528
DEFAULT_ROWS: tuple[int, ...] = (1, 8, 64, 128, 512, 2048, 8448, 16896)
ALL_MODES: tuple[str, ...] = ("isolated", "prepared", "pdl_chain")
GEMM_PDL_MAX_ROWS = 96


@dataclass(frozen=True)
class BenchContext:
    device: torch.device
    ordinal: int
    device_info: object
    capture_stream: torch.cuda.Stream
    l2_flush_fn: object
    l2_modes: tuple[str, ...]
    inner: int
    warmup: int
    samples: int
    rounds: int
    kv_rope_dim: int
    producer_k: int
    consumer_n: int


@dataclass(frozen=True)
class BenchRecord:
    mode: str
    l2_mode: str
    rows: int
    pdl: bool
    release_dependents: bool
    quantize_swa_kv: bool
    kv_rope_dim: int
    inner: int
    gemm_pdl: bool
    triton_us: float
    cute_us: float | None
    prepared_us: float | None
    cute_vs_triton: float | None
    prepared_vs_triton: float | None
    parity_ok: bool
    prepared_bit_exact: bool | None
    chain_cosine: float | None = None
    pdl_exact_triton: bool | None = None
    pdl_exact_cute: bool | None = None


def _noop() -> None:
    pass


def _parse_int_csv(text: str) -> tuple[int, ...]:
    vals = tuple(int(p.strip()) for p in text.split(",") if p.strip())
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"Expected positive comma-separated ints, got {text!r}")
    return vals


def _parse_bool_choice(choice: str) -> tuple[bool, ...]:
    return {"both": (False, True), "false": (False,), "true": (True,)}[choice]


def _parse_l2_choice(choice: str) -> tuple[str, ...]:
    return ("warm", "cold") if choice == "both" else (choice,)


def _parse_modes(text: str) -> tuple[str, ...]:
    modes = tuple(dict.fromkeys(p.strip() for p in text.split(",") if p.strip()))
    if not modes or any(m not in ALL_MODES for m in modes):
        raise ValueError(f"Modes must be a subset of {ALL_MODES}, got {text!r}")
    return modes


def _resolve_release_dependents(policy: str, pdl: bool) -> bool:
    return bool(pdl) if policy == "auto" else (policy == "true")


def _git_head_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short=9", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_norm_query(
    rows: int, *, release_dependents: bool, quantize_swa_kv: bool, kv_rope_dim: int = 0
) -> Query:
    return Query(
        rows=int(rows),
        query_weight_dtype="bfloat16",
        kv_weight_dtype="bfloat16",
        query_features=Q_FEATURES,
        kv_features=KV_FEATURES,
        affine_prefetch_ready=True,
        release_dependents=bool(release_dependents),
        kv_rope_dim=int(kv_rope_dim),
        quantize_swa_kv=bool(quantize_swa_kv),
        write_kv_bf16=True,
    )


def build_chain_gemm_spec(
    rows: int,
    *,
    in_features: int,
    out_features: int,
    pdl: bool,
    device_info: object,
) -> tuple[DenseGemmQuery, DenseGemmConfig, bool]:
    """Build a valid SM120 MXFP8 dense GEMM spec with matched tile geometry across PDL."""
    decode_pdl_ok = rows <= GEMM_PDL_MAX_ROWS
    gemm_pdl = bool(pdl and decode_pdl_ok)
    q = DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=int(rows),
        in_features=int(in_features),
        out_features=int(out_features),
        output_mode="provided",
        alpha_mode="unit",
        workspace_form="provided",
        workspace_nbytes=0,
        rhs_prefetch_ready=decode_pdl_ok,
    )
    validate_dense_gemm_query(q)
    cfg = default_dense_gemm_config(q, device_info)
    if gemm_pdl:
        cfg = replace(
            cfg,
            programmatic_serialization=True,
            swap_ab=False,
            tile_k=128,
            split_k_slices=1,
            evict_first=False,
        )
    elif cfg.split_k_slices not in (None, 1):
        cfg = replace(cfg, split_k_slices=1)
    validate_dense_gemm_config(q, cfg, device_info)
    return q, cfg, gemm_pdl


def _compile_norm_state(
    norm_query: Query,
    payload: dict[str, object],
    pdl: bool,
    ctx: BenchContext,
    *,
    fused_grid: bool,
) -> mla_prep.State:
    prog = mla_prep.compile_norm(payload, pdl, ctx.ordinal, fused_grid=fused_grid)
    load_programs(prog)
    return mla_prep.State(norm_query, ctx.device, pdl, prog, fused_grid=fused_grid)


def _call_norm(
    bufs: dict[str, torch.Tensor | None],
    *,
    state: mla_prep.State | None = None,
    plan=None,
) -> None:
    args = (
        bufs["projected"],
        bufs["qw"],
        bufs["kw"],
        bufs["q_out"],
        bufs["kv_out"],
        bufs["values_base"],
        bufs["scale_rows_base"],
        bufs["scale_mma_base"],
    )
    kwargs = {"cos": bufs["cos"], "sin": bufs["sin"], "kv_swa_out": bufs["kv_swa_out"]}
    if state is not None:
        state.run(*args, **kwargs)
    else:
        mla_norm_mxfp8.run(*args, plan=plan, **kwargs)


def _make_mxfp8_bases(
    rows: int, cols: int, device: torch.device, *, seed: int, fill: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    v_shape, r_shape, m_shape = mxfp8.dense_rows_storage_shapes(rows, cols)
    values = torch.empty(v_shape, dtype=torch.float8_e4m3fn, device=device)
    scale_rows = torch.empty(r_shape, dtype=torch.uint8, device=device)
    scale_mma = torch.empty(m_shape, dtype=torch.uint8, device=device)
    if fill:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        raw = (
            torch.randn((rows, cols), generator=gen, dtype=torch.float32) * 0.125
        ).to(torch.float8_e4m3fn)
        values.copy_(raw.to(device))
    else:
        values.view(torch.uint8).zero_()
    scale_rows.fill_(127)
    scale_mma.fill_(127)
    return values, scale_rows, scale_mma


def _make_norm_buffers(
    rows: int,
    *,
    quantize_swa_kv: bool,
    kv_rope_dim: int,
    device: torch.device,
    seed: int,
) -> dict[str, torch.Tensor | None]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    projected = (
        torch.randn((rows, PROJ_FEATURES), generator=gen, dtype=torch.float32) * 0.25
    ).to(device=device, dtype=torch.bfloat16)
    values_base, scale_rows_base, scale_mma_base = _make_mxfp8_bases(
        rows, Q_FEATURES, device, seed=seed + 1, fill=False
    )
    cos = sin = None
    if kv_rope_dim > 0:
        ang = torch.randn((rows, kv_rope_dim // 2), generator=gen, dtype=torch.float32)
        cos = torch.cos(ang).to(device=device, dtype=torch.float32).contiguous()
        sin = torch.sin(ang).to(device=device, dtype=torch.float32).contiguous()
    return {
        "projected": projected,
        "qw": torch.linspace(0.5, 1.5, Q_FEATURES, dtype=torch.bfloat16, device=device),
        "kw": torch.linspace(
            0.25, 1.25, KV_FEATURES, dtype=torch.bfloat16, device=device
        ),
        "q_out": torch.empty((rows, Q_FEATURES), dtype=torch.bfloat16, device=device),
        "kv_out": torch.empty((rows, KV_FEATURES), dtype=torch.bfloat16, device=device),
        "values_base": values_base,
        "scale_rows_base": scale_rows_base,
        "scale_mma_base": scale_mma_base,
        "kv_swa_out": (
            torch.empty((rows, SWA_ROW_BYTES), dtype=torch.uint8, device=device)
            if quantize_swa_kv
            else None
        ),
        "cos": cos,
        "sin": sin,
    }


def _poison_norm_outputs(bufs: dict[str, torch.Tensor | None]) -> None:
    bufs["q_out"].fill_(float("nan"))
    bufs["kv_out"].fill_(float("nan"))
    bufs["values_base"].view(torch.uint8).fill_(255)
    bufs["scale_rows_base"].fill_(255)
    bufs["scale_mma_base"].fill_(255)
    if bufs["kv_swa_out"] is not None:
        bufs["kv_swa_out"].fill_(255)


def _snapshot_norm_outputs(
    bufs: dict[str, torch.Tensor | None],
) -> tuple[torch.Tensor | None, ...]:
    return (
        bufs["q_out"].clone(),
        bufs["kv_out"].clone(),
        bufs["values_base"].view(torch.uint8).clone(),
        bufs["scale_rows_base"].clone(),
        bufs["scale_mma_base"].clone(),
        bufs["kv_swa_out"].clone() if bufs["kv_swa_out"] is not None else None,
    )


def _snapshots_bit_exact(
    left: tuple[torch.Tensor | None, ...], right: tuple[torch.Tensor | None, ...]
) -> bool:
    for a, b in zip(left, right, strict=True):
        if a is None or b is None:
            if a is not b:
                return False
            continue
        if a.dtype == torch.bfloat16:
            ok = torch.equal(a.view(torch.uint16), b.view(torch.uint16))
        elif a.dtype == torch.float32:
            ok = torch.equal(a.view(torch.uint32), b.view(torch.uint32))
        else:
            ok = torch.equal(a, b)
        if not ok:
            return False
    return True


def _check_norm_parity(
    rows: int,
    triton_snap: tuple[torch.Tensor | None, ...],
    cute_snap: tuple[torch.Tensor | None, ...],
) -> bool:
    q_t, kv_t, v_t, sr_t, _sm_t, swa_t = triton_snap
    q_c, kv_c, v_c, sr_c, _sm_c, swa_c = cute_snap
    if not all(torch.isfinite(t).all().item() for t in (q_c, kv_c, q_t, kv_t)):
        return False
    if not (
        torch.allclose(q_c, q_t, rtol=1e-2, atol=1e-2)
        and torch.allclose(kv_c, kv_t, rtol=1e-2, atol=1e-2)
        and (sr_c[:rows] == sr_t[:rows]).float().mean().item() >= 0.999
        and (v_c[:rows] == v_t[:rows]).float().mean().item() >= 0.995
    ):
        return False
    if swa_t is not None or swa_c is not None:
        if swa_t is None or swa_c is None:
            return False
        if (swa_c[:, 512:] == swa_t[:, 512:]).float().mean().item() < 0.999:
            return False
        if (swa_c[:, :512] == swa_t[:, :512]).float().mean().item() < 0.995:
            return False
    return True


def _cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    denom = float(af.norm().item() * bf.norm().item())
    if denom == 0.0:
        return 1.0 if torch.equal(af, bf) else 0.0
    return float(torch.dot(af, bf).item() / denom)


def _capture_graph(
    fn, *, inner: int, stream: torch.cuda.Stream, capture_ctx=None
) -> torch.cuda.CUDAGraph:
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    if capture_ctx is not None:
        with capture_ctx(), torch.cuda.graph(graph, stream=stream):
            for _ in range(inner):
                fn()
    else:
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(inner):
                fn()
    stream.synchronize()
    return graph


def _time_graphs(
    graphs: dict[str, torch.cuda.CUDAGraph],
    owners: tuple[object, ...],
    ctx: BenchContext,
    *,
    mode: str,
    rows: int,
    pdl: bool,
    release_dependents: bool,
    quantize_swa_kv: bool,
    gemm_pdl: bool,
    parity_ok: bool,
    prepared_bit_exact: bool | None,
    chain_cosine: float | None = None,
    pdl_exact_triton: bool | None = None,
    pdl_exact_cute: bool | None = None,
) -> list[BenchRecord]:
    calls = {
        name: PreparedCall(run=g.replay, produce=_noop, owners=(g, *owners))
        for name, g in graphs.items()
    }
    out: list[BenchRecord] = []
    for l2_mode in ctx.l2_modes:
        eviction = ctx.l2_flush_fn if l2_mode == "cold" else _noop
        measured = measure_calls(
            calls,
            device=ctx.ordinal,
            warmup=ctx.warmup,
            samples=ctx.samples,
            rounds=ctx.rounds,
            eviction=eviction,
            adaptive_repeats=False,
        )
        tri = measured.latencies_us["triton"] / ctx.inner
        cute = (
            measured.latencies_us["cute"] / ctx.inner
            if "cute" in measured.latencies_us
            else None
        )
        prep = (
            measured.latencies_us["prepared"] / ctx.inner
            if "prepared" in measured.latencies_us
            else None
        )
        out.append(
            BenchRecord(
                mode=mode,
                l2_mode=l2_mode,
                rows=rows,
                pdl=pdl,
                release_dependents=release_dependents,
                quantize_swa_kv=quantize_swa_kv,
                kv_rope_dim=ctx.kv_rope_dim,
                inner=ctx.inner,
                gemm_pdl=gemm_pdl,
                triton_us=tri,
                cute_us=cute,
                prepared_us=prep,
                cute_vs_triton=(tri / cute) if (cute and cute > 0.0) else None,
                prepared_vs_triton=(tri / prep) if (prep and prep > 0.0) else None,
                parity_ok=parity_ok,
                prepared_bit_exact=prepared_bit_exact,
                chain_cosine=chain_cosine,
                pdl_exact_triton=pdl_exact_triton,
                pdl_exact_cute=pdl_exact_cute,
            )
        )
    return out


def _run_isolated_and_prepared(
    ctx: BenchContext,
    *,
    rows: int,
    pdl: bool,
    release_dependents: bool,
    quantize_swa_kv: bool,
    run_isolated: bool,
    run_prepared: bool,
) -> list[BenchRecord]:
    norm_q = build_norm_query(
        rows,
        release_dependents=release_dependents,
        quantize_swa_kv=quantize_swa_kv,
        kv_rope_dim=ctx.kv_rope_dim,
    )
    payload = MLA_TUNING.encode_query(norm_q)
    bufs = _make_norm_buffers(
        rows,
        quantize_swa_kv=quantize_swa_kv,
        kv_rope_dim=ctx.kv_rope_dim,
        device=ctx.device,
        seed=1000 + rows * 7 + int(pdl) * 3 + int(quantize_swa_kv),
    )
    owners = tuple(v for v in bufs.values() if v is not None)
    triton_st = _compile_norm_state(norm_q, payload, pdl, ctx, fused_grid=False)
    cute_st = (
        _compile_norm_state(norm_q, payload, pdl, ctx, fused_grid=True)
        if run_isolated
        else None
    )
    graphs: dict[str, torch.cuda.CUDAGraph] = {}

    def _measure(*, norm_plan=None, session: PreparationSession | None = None):
        def _eval_once(fn):
            _poison_norm_outputs(bufs)
            fn()
            torch.cuda.synchronize(ctx.device)
            return _snapshot_norm_outputs(bufs)

        tri_snap = _eval_once(lambda: _call_norm(bufs, state=triton_st))
        cute_snap = (
            _eval_once(lambda: _call_norm(bufs, state=cute_st))
            if cute_st is not None
            else None
        )
        prep_snap = (
            _eval_once(lambda: _call_norm(bufs, plan=norm_plan))
            if norm_plan is not None
            else None
        )
        ref_cute = cute_snap if cute_snap is not None else prep_snap
        assert ref_cute is not None
        parity_ok = _check_norm_parity(rows, tri_snap, ref_cute)
        prep_exact = (
            _snapshots_bit_exact(cute_snap, prep_snap)
            if (cute_snap is not None and prep_snap is not None)
            else None
        )

        graphs["triton"] = _capture_graph(
            lambda: _call_norm(bufs, state=triton_st),
            inner=ctx.inner,
            stream=ctx.capture_stream,
        )
        if cute_st is not None:
            graphs["cute"] = _capture_graph(
                lambda: _call_norm(bufs, state=cute_st),
                inner=ctx.inner,
                stream=ctx.capture_stream,
            )
        if norm_plan is not None:
            assert session is not None
            graphs["prepared"] = _capture_graph(
                lambda: _call_norm(bufs, plan=norm_plan),
                inner=ctx.inner,
                stream=ctx.capture_stream,
                capture_ctx=session.capture,
            )
            session.freeze()

        mode = (
            "isolated+prepared"
            if (run_isolated and run_prepared)
            else ("isolated" if run_isolated else "prepared")
        )
        return _time_graphs(
            graphs,
            owners,
            ctx,
            mode=mode,
            rows=rows,
            pdl=pdl,
            release_dependents=release_dependents,
            quantize_swa_kv=quantize_swa_kv,
            gemm_pdl=False,
            parity_ok=parity_ok,
            prepared_bit_exact=prep_exact,
        )

    try:
        if not run_prepared:
            return _measure()
        norm_plan = mla_norm_mxfp8.plan(
            norm_q, override=Config(programmatic_serialization=pdl)
        )
        with PreparationSession(
            device=ctx.device,
            autotune=False,
            compile_workers=1,
            reclaim_programs=False,
        ) as session:
            session.prepare(
                (
                    norm_plan.request(
                        name=f"mla-norm-m{rows}-pdl{int(pdl)}-swa{int(quantize_swa_kv)}",
                        prepare_call=lambda st: PreparedCall(
                            run=lambda: _call_norm(bufs, state=st), owners=owners
                        ),
                    ),
                )
            )
            try:
                return _measure(norm_plan=norm_plan, session=session)
            finally:
                for g in graphs.values():
                    g.reset()
                graphs.clear()
    finally:
        for g in graphs.values():
            g.reset()
        graphs.clear()


def _run_pdl_chain(
    ctx: BenchContext,
    *,
    rows: int,
    pdl: bool,
    release_dependents: bool,
    quantize_swa_kv: bool,
    include_prepared: bool,
    pdl_ref_cache: dict[tuple[int, bool], dict[str, torch.Tensor]],
) -> list[BenchRecord]:
    norm_q = build_norm_query(
        rows,
        release_dependents=release_dependents,
        quantize_swa_kv=quantize_swa_kv,
        kv_rope_dim=ctx.kv_rope_dim,
    )
    payload = MLA_TUNING.encode_query(norm_q)
    seed_base = 5000 + rows * 13 + int(quantize_swa_kv) * 7
    bufs = _make_norm_buffers(
        rows,
        quantize_swa_kv=quantize_swa_kv,
        kv_rope_dim=ctx.kv_rope_dim,
        device=ctx.device,
        seed=seed_base,
    )
    prod_lhs_b = _make_mxfp8_bases(
        rows, ctx.producer_k, ctx.device, seed=seed_base + 11, fill=True
    )
    prod_rhs_b = _make_mxfp8_bases(
        PROJ_FEATURES, ctx.producer_k, ctx.device, seed=seed_base + 12, fill=True
    )
    cons_rhs_b = _make_mxfp8_bases(
        ctx.consumer_n, Q_FEATURES, ctx.device, seed=seed_base + 13, fill=True
    )
    prod_lhs = mxfp8.dense_rows_from_bases(*prod_lhs_b)
    prod_rhs = mxfp8.dense_rows_from_bases(*prod_rhs_b)
    cons_lhs = mxfp8.dense_rows_from_bases(
        bufs["values_base"], bufs["scale_rows_base"], bufs["scale_mma_base"]
    )
    cons_rhs = mxfp8.dense_rows_from_bases(*cons_rhs_b)
    consumer_out = torch.empty(
        (rows, ctx.consumer_n), dtype=torch.bfloat16, device=ctx.device
    )
    workspace = torch.empty((0,), dtype=torch.uint8, device=ctx.device)
    projected = bufs["projected"]

    prod_q, prod_cfg, gemm_pdl = build_chain_gemm_spec(
        rows,
        in_features=ctx.producer_k,
        out_features=PROJ_FEATURES,
        pdl=pdl,
        device_info=ctx.device_info,
    )
    cons_q, cons_cfg, _ = build_chain_gemm_spec(
        rows,
        in_features=Q_FEATURES,
        out_features=ctx.consumer_n,
        pdl=pdl,
        device_info=ctx.device_info,
    )

    triton_st = _compile_norm_state(norm_q, payload, pdl, ctx, fused_grid=False)
    cute_st = _compile_norm_state(norm_q, payload, pdl, ctx, fused_grid=True)
    prod_plan = gemm.plan(prod_q, override=prod_cfg)
    cons_plan = gemm.plan(cons_q, override=cons_cfg)
    norm_plan = (
        mla_norm_mxfp8.plan(norm_q, override=Config(programmatic_serialization=pdl))
        if include_prepared
        else None
    )
    norm_owners = tuple(v for v in bufs.values() if v is not None)

    def _run_step(mid_fn) -> None:
        gemm.mxfp8_mm_bases(
            prod_lhs_b[0],
            prod_lhs_b[2],
            prod_rhs_b[0],
            prod_rhs_b[2],
            projected,
            workspace,
            plan=prod_plan,
        )
        mid_fn()
        gemm.mxfp8_mm_bases(
            bufs["values_base"],
            bufs["scale_mma_base"],
            cons_rhs_b[0],
            cons_rhs_b[2],
            consumer_out,
            workspace,
            plan=cons_plan,
        )

    requests = [
        prod_plan.request(
            name=f"qkv-a-m{rows}-pdl{int(gemm_pdl)}",
            prepare_call=lambda st: PreparedCall(
                run=lambda: st.run(
                    prod_lhs.values.view(rows, ctx.producer_k, 1),
                    prod_lhs.scale_mma,
                    prod_rhs.values.view(PROJ_FEATURES, ctx.producer_k, 1),
                    prod_rhs.scale_mma,
                    None,
                    projected.view(rows, PROJ_FEATURES, 1),
                    workspace.view(torch.float32),
                    torch.bfloat16,
                    None,
                ),
                owners=(prod_lhs, prod_rhs, projected, workspace),
            ),
        ),
        cons_plan.request(
            name=f"q-b-m{rows}-pdl{int(gemm_pdl)}",
            prepare_call=lambda st: PreparedCall(
                run=lambda: st.run(
                    cons_lhs.values.view(rows, Q_FEATURES, 1),
                    cons_lhs.scale_mma,
                    cons_rhs.values.view(ctx.consumer_n, Q_FEATURES, 1),
                    cons_rhs.scale_mma,
                    None,
                    consumer_out.view(rows, ctx.consumer_n, 1),
                    workspace.view(torch.float32),
                    torch.bfloat16,
                    None,
                ),
                owners=(cons_lhs, cons_rhs, consumer_out, workspace),
            ),
        ),
    ]
    if norm_plan is not None:
        requests.append(
            norm_plan.request(
                name=f"mla-norm-chain-m{rows}-pdl{int(pdl)}-swa{int(quantize_swa_kv)}",
                prepare_call=lambda st: PreparedCall(
                    run=lambda: _call_norm(bufs, state=st), owners=norm_owners
                ),
            )
        )

    arm_fns = {
        "triton": lambda: _run_step(lambda: _call_norm(bufs, state=triton_st)),
        "cute": lambda: _run_step(lambda: _call_norm(bufs, state=cute_st)),
    }
    if norm_plan is not None:
        arm_fns["prepared"] = lambda: _run_step(
            lambda: _call_norm(bufs, plan=norm_plan)
        )

    val_graphs: dict[str, torch.cuda.CUDAGraph] = {}
    graphs: dict[str, torch.cuda.CUDAGraph] = {}
    with PreparationSession(
        device=ctx.device, autotune=False, compile_workers=1, reclaim_programs=False
    ) as session:
        session.prepare(tuple(requests))
        try:
            for name, fn in arm_fns.items():
                val_graphs[name] = _capture_graph(
                    fn, inner=1, stream=ctx.capture_stream, capture_ctx=session.capture
                )
            if ctx.inner == 1:
                graphs = dict(val_graphs)
            else:
                for name, fn in arm_fns.items():
                    graphs[name] = _capture_graph(
                        fn,
                        inner=ctx.inner,
                        stream=ctx.capture_stream,
                        capture_ctx=session.capture,
                    )
            session.freeze()

            def _replay_poisoned(graph: torch.cuda.CUDAGraph) -> torch.Tensor:
                projected.fill_(float("nan"))
                _poison_norm_outputs(bufs)
                consumer_out.fill_(float("nan"))
                torch.cuda.synchronize(ctx.device)
                graph.replay()
                torch.cuda.synchronize(ctx.device)
                return consumer_out.clone()

            tri_out = _replay_poisoned(val_graphs["triton"])
            cute_out = _replay_poisoned(val_graphs["cute"])
            prep_exact = None
            if "prepared" in val_graphs:
                prep_out = _replay_poisoned(val_graphs["prepared"])
                prep_exact = bool(
                    torch.equal(
                        cute_out.view(torch.uint16), prep_out.view(torch.uint16)
                    )
                )

            finite_ok = bool(
                torch.isfinite(tri_out).all().item()
                and torch.isfinite(cute_out).all().item()
            )
            cosine = _cosine_similarity(tri_out, cute_out) if finite_ok else 0.0
            parity_ok = finite_ok and cosine >= 0.9995

            key = (rows, quantize_swa_kv)
            pdl_exact_tri = pdl_exact_cute = None
            if not pdl:
                pdl_ref_cache[key] = {"triton": tri_out.cpu(), "cute": cute_out.cpu()}
            elif key in pdl_ref_cache:
                ref = pdl_ref_cache[key]
                pdl_exact_tri = bool(
                    torch.equal(
                        tri_out.cpu().view(torch.uint16),
                        ref["triton"].view(torch.uint16),
                    )
                )
                pdl_exact_cute = bool(
                    torch.equal(
                        cute_out.cpu().view(torch.uint16),
                        ref["cute"].view(torch.uint16),
                    )
                )

            all_owners = (
                *norm_owners,
                *prod_lhs_b,
                *prod_rhs_b,
                *cons_rhs_b,
                consumer_out,
                workspace,
            )
            return _time_graphs(
                graphs,
                all_owners,
                ctx,
                mode="pdl_chain",
                rows=rows,
                pdl=pdl,
                release_dependents=release_dependents,
                quantize_swa_kv=quantize_swa_kv,
                gemm_pdl=gemm_pdl,
                parity_ok=parity_ok,
                prepared_bit_exact=prep_exact,
                chain_cosine=cosine,
                pdl_exact_triton=pdl_exact_tri,
                pdl_exact_cute=pdl_exact_cute,
            )
        finally:
            seen: set[int] = set()
            for g in (*graphs.values(), *val_graphs.values()):
                if id(g) not in seen:
                    seen.add(id(g))
                    g.reset()


def _run_dry_run(
    *,
    rows_list: tuple[int, ...],
    pdl_list: tuple[bool, ...],
    swa_list: tuple[bool, ...],
    release_policy: str,
    kv_rope_dim: int,
    modes: tuple[str, ...],
    producer_k: int,
    consumer_n: int,
) -> None:
    dev = SimpleNamespace(compute_capability=(12, 0), sm_count=188)
    print(
        "[dry-run] Validating mla_norm_mxfp8 + DenseGemm contracts "
        f"(default_fused_grid={mla_prep._DEFAULT_FUSED_GRID}, "
        f"q={Q_FEATURES}, kv={KV_FEATURES}, modes={','.join(modes)})"
    )
    count = 0
    for rows in rows_list:
        for pdl in pdl_list:
            rel_dep = _resolve_release_dependents(release_policy, pdl)
            for swa in swa_list:
                q = build_norm_query(
                    rows,
                    release_dependents=rel_dep,
                    quantize_swa_kv=swa,
                    kv_rope_dim=kv_rope_dim,
                )
                validate_mla_query(q, dev)
                validate_mla_config(q, Config(programmatic_serialization=pdl), dev)
                note = ""
                if "pdl_chain" in modes:
                    _, p_cfg, gpdl = build_chain_gemm_spec(
                        rows,
                        in_features=producer_k,
                        out_features=PROJ_FEATURES,
                        pdl=pdl,
                        device_info=dev,
                    )
                    _, c_cfg, _ = build_chain_gemm_spec(
                        rows,
                        in_features=Q_FEATURES,
                        out_features=consumer_n,
                        pdl=pdl,
                        device_info=dev,
                    )
                    note = (
                        f" | chain gemm_pdl={int(gpdl)} "
                        f"qkv_a=({p_cfg.tile_m},{p_cfg.tile_n},{p_cfg.tile_k}) "
                        f"q_b=({c_cfg.tile_m},{c_cfg.tile_n},{c_cfg.tile_k})"
                    )
                print(
                    f"  [OK] M={rows:5d} pdl={int(pdl)} rel_dep={int(rel_dep)} "
                    f"swa={int(swa)} rope={kv_rope_dim}{note}"
                )
                count += 1
    print(f"[dry-run] Validated {count} configurations cleanly.")


def _fmt_opt(value: float | None, fmt: str) -> str:
    return fmt.format(value) if value is not None else "n/a"


def _print_table(title: str, records: list[BenchRecord]) -> None:
    if not records:
        return
    is_chain = records[0].mode == "pdl_chain"
    print(f"\n=== {title} ===")
    if is_chain:
        print(
            f"{'l2':4s} {'M':>5s} {'pdl':>3s} {'rel':>3s} {'gpdl':>4s} {'swa':>3s} "
            f"{'triton_us':>10s} {'cute_us':>10s} {'prep_us':>10s} {'delta_us':>9s} "
            f"{'cute/tri':>8s} {'cos':>8s} {'ok':>3s} {'p_eq':>4s} {'pdl_eq':>6s}"
        )
    else:
        print(
            f"{'l2':4s} {'M':>5s} {'pdl':>3s} {'rel':>3s} {'swa':>3s} "
            f"{'triton_us':>10s} {'cute_us':>10s} {'prep_us':>10s} "
            f"{'cute/tri':>8s} {'prep/tri':>8s} {'ok':>3s} {'p_eq':>4s}"
        )
    for rec in records:
        p_eq = (
            "n/a"
            if rec.prepared_bit_exact is None
            else ("yes" if rec.prepared_bit_exact else "NO")
        )
        ok_s = "OK" if rec.parity_ok else "ERR"
        if is_chain:
            delta = rec.triton_us - rec.cute_us if rec.cute_us is not None else math.nan
            pdl_eq = (
                "-"
                if (rec.pdl_exact_triton is None and rec.pdl_exact_cute is None)
                else f"T:{int(bool(rec.pdl_exact_triton))}/C:{int(bool(rec.pdl_exact_cute))}"
            )
            print(
                f"{rec.l2_mode:4s} {rec.rows:5d} {int(rec.pdl):3d} "
                f"{int(rec.release_dependents):3d} {int(rec.gemm_pdl):4d} "
                f"{int(rec.quantize_swa_kv):3d} {rec.triton_us:10.3f} "
                f"{_fmt_opt(rec.cute_us, '{:10.3f}'):>10s} "
                f"{_fmt_opt(rec.prepared_us, '{:10.3f}'):>10s} {delta:+9.3f} "
                f"{_fmt_opt(rec.cute_vs_triton, '{:7.3f}x'):>8s} "
                f"{_fmt_opt(rec.chain_cosine, '{:8.5f}'):>8s} "
                f"{ok_s:>3s} {p_eq:>4s} {pdl_eq:>6s}"
            )
        else:
            print(
                f"{rec.l2_mode:4s} {rec.rows:5d} {int(rec.pdl):3d} "
                f"{int(rec.release_dependents):3d} {int(rec.quantize_swa_kv):3d} "
                f"{rec.triton_us:10.3f} "
                f"{_fmt_opt(rec.cute_us, '{:10.3f}'):>10s} "
                f"{_fmt_opt(rec.prepared_us, '{:10.3f}'):>10s} "
                f"{_fmt_opt(rec.cute_vs_triton, '{:7.3f}x'):>8s} "
                f"{_fmt_opt(rec.prepared_vs_triton, '{:7.3f}x'):>8s} "
                f"{ok_s:>3s} {p_eq:>4s}"
            )


def _print_pdl_delta_summary(title: str, records: list[BenchRecord]) -> None:
    by_key: dict[tuple[str, int, bool], dict[bool, BenchRecord]] = {}
    for rec in records:
        by_key.setdefault((rec.l2_mode, rec.rows, rec.quantize_swa_kv), {})[rec.pdl] = (
            rec
        )
    paired = [
        (key, pair[False], pair[True])
        for key, pair in by_key.items()
        if False in pair and True in pair
    ]
    if not paired:
        return
    print(f"\n=== {title} (PDL off -> on summary) ===")
    print(
        f"{'l2':4s} {'M':>5s} {'swa':>3s} {'gpdl':>4s} "
        f"{'tri_off':>8s} {'tri_on':>8s} {'tri_gain':>8s} "
        f"{'cute_off':>8s} {'cute_on':>8s} {'cute_gain':>9s}"
    )
    for (l2_mode, rows, swa), off_r, on_r in paired:
        tri_gain = off_r.triton_us / on_r.triton_us if on_r.triton_us > 0 else 0.0
        c_off = off_r.cute_us if off_r.cute_us is not None else off_r.prepared_us
        c_on = on_r.cute_us if on_r.cute_us is not None else on_r.prepared_us
        if c_off is None or c_on is None:
            continue
        c_gain = c_off / c_on if c_on > 0 else 0.0
        print(
            f"{l2_mode:4s} {rows:5d} {int(swa):3d} {int(on_r.gemm_pdl):4d} "
            f"{off_r.triton_us:8.3f} {on_r.triton_us:8.3f} {tri_gain:7.3f}x "
            f"{c_off:8.3f} {c_on:8.3f} {c_gain:8.3f}x"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "SM120 CUDA-Graph A/B benchmark for b12x.quantization.mla_norm_mxfp8 "
            "(Triton fused_grid=False vs CuTe fused_grid=True vs prepared plan()/run())."
        )
    )
    p.add_argument("--rows", default=",".join(str(r) for r in DEFAULT_ROWS))
    p.add_argument("--pdl", choices=("both", "false", "true"), default="both")
    p.add_argument("--swa", choices=("both", "false", "true"), default="both")
    p.add_argument(
        "--release-dependents",
        choices=("auto", "false", "true"),
        default="auto",
        help="Query.release_dependents policy ('auto' matches pdl).",
    )
    p.add_argument(
        "--modes",
        default="isolated,prepared,pdl_chain",
        help="Comma-separated subset of: isolated,prepared,pdl_chain.",
    )
    p.add_argument("--l2", choices=("both", "warm", "cold"), default="both")
    p.add_argument(
        "--inner",
        type=int,
        default=1,
        help="Launches per CUDA graph (default: 1, avoiding back-to-back self-overlap).",
    )
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--producer-k", type=int, default=1280)
    p.add_argument("--consumer-n", type=int, default=512)
    p.add_argument("--kv-rope-dim", type=int, choices=(0, 64), default=0)
    p.add_argument("--json", type=str, default=None)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    rows_list = _parse_int_csv(args.rows)
    pdl_list = _parse_bool_choice(args.pdl)
    swa_list = _parse_bool_choice(args.swa)
    l2_modes = _parse_l2_choice(args.l2)
    modes = _parse_modes(args.modes)

    if args.inner < 1 or args.warmup < 0 or args.samples < 1 or args.rounds < 1:
        raise ValueError("Require --inner >= 1, --warmup >= 0, --samples/rounds >= 1")
    if args.producer_k <= 0 or args.producer_k % 128 != 0:
        raise ValueError(
            f"--producer-k must be positive multiple of 128, got {args.producer_k}"
        )
    if args.consumer_n <= 0 or args.consumer_n % 128 != 0:
        raise ValueError(
            f"--consumer-n must be positive multiple of 128, got {args.consumer_n}"
        )

    if args.dry_run:
        _run_dry_run(
            rows_list=rows_list,
            pdl_list=pdl_list,
            swa_list=swa_list,
            release_policy=args.release_dependents,
            kv_rope_dim=args.kv_rope_dim,
            modes=modes,
            producer_k=args.producer_k,
            consumer_n=args.consumer_n,
        )
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required unless --dry-run is specified")

    ordinal = torch.cuda.current_device()
    device = torch.device("cuda", ordinal)
    major, minor = torch.cuda.get_device_capability(device)
    props = torch.cuda.get_device_properties(device)
    gpu_snapshot = nvidia_smi_gpu_mode_snapshot()
    head_sha = _git_head_sha()

    print(
        f"Device: {props.name} (sm_{major}{minor}, {props.multi_processor_count} SMs, "
        f"L2={props.L2_cache_size // (1024 * 1024)} MiB) | HEAD={head_sha}"
    )
    print(
        f"Contract: q={Q_FEATURES}, kv={KV_FEATURES}, "
        f"_DEFAULT_FUSED_GRID={mla_prep._DEFAULT_FUSED_GRID} | "
        f"modes={','.join(modes)} | l2={','.join(l2_modes)} | inner={args.inner} | "
        f"release_dependents={args.release_dependents} | kv_rope_dim={args.kv_rope_dim} | "
        f"warmup={args.warmup}, samples={args.samples}, rounds={args.rounds}"
    )
    if gpu_snapshot.get("available"):
        f = gpu_snapshot["fields"]
        print(
            f"GPU mode: pstate={f.get('pstate')} sm_clk={f.get('clocks.current.sm')}MHz "
            f"mem_clk={f.get('clocks.current.memory')}MHz temp={f.get('temperature.gpu')}C "
            f"throttle={f.get('clocks_throttle_reasons.active')}"
        )

    l2_flush_fn = make_l2_flush_fn(True) if "cold" in l2_modes else None
    if l2_flush_fn is not None:
        l2_flush_fn()
        torch.cuda.synchronize(device)

    ctx = BenchContext(
        device=device,
        ordinal=ordinal,
        device_info=SimpleNamespace(
            compute_capability=(major, minor), sm_count=int(props.multi_processor_count)
        ),
        capture_stream=torch.cuda.Stream(device=device),
        l2_flush_fn=l2_flush_fn,
        l2_modes=l2_modes,
        inner=args.inner,
        warmup=args.warmup,
        samples=args.samples,
        rounds=args.rounds,
        kv_rope_dim=args.kv_rope_dim,
        producer_k=args.producer_k,
        consumer_n=args.consumer_n,
    )

    run_iso, run_prep, run_chain = (
        "isolated" in modes,
        "prepared" in modes,
        "pdl_chain" in modes,
    )
    iso_records: list[BenchRecord] = []
    if run_iso or run_prep:
        for rows in rows_list:
            for pdl in pdl_list:
                rel_dep = _resolve_release_dependents(args.release_dependents, pdl)
                for swa in swa_list:
                    iso_records.extend(
                        _run_isolated_and_prepared(
                            ctx,
                            rows=rows,
                            pdl=pdl,
                            release_dependents=rel_dep,
                            quantize_swa_kv=swa,
                            run_isolated=run_iso,
                            run_prepared=run_prep,
                        )
                    )
        _print_table(
            f"Isolated / Prepared mla_norm_mxfp8 (inner={args.inner})", iso_records
        )
        _print_pdl_delta_summary(
            f"Isolated / Prepared mla_norm_mxfp8 (inner={args.inner})", iso_records
        )

    chain_records: list[BenchRecord] = []
    if run_chain:
        for rows in rows_list:
            pdl_ref_cache: dict[tuple[int, bool], dict[str, torch.Tensor]] = {}
            for pdl in pdl_list:
                rel_dep = _resolve_release_dependents(args.release_dependents, pdl)
                for swa in swa_list:
                    chain_records.extend(
                        _run_pdl_chain(
                            ctx,
                            rows=rows,
                            pdl=pdl,
                            release_dependents=rel_dep,
                            quantize_swa_kv=swa,
                            include_prepared=run_prep,
                            pdl_ref_cache=pdl_ref_cache,
                        )
                    )
        _print_table(
            f"3-Kernel MLA Chain: qkv_a(M,{args.producer_k}->{PROJ_FEATURES}) -> "
            f"mla_norm_mxfp8 -> q_b(M,{Q_FEATURES}->{args.consumer_n}) (inner={args.inner})",
            chain_records,
        )
        _print_pdl_delta_summary(
            f"3-Kernel MLA Chain (inner={args.inner})", chain_records
        )

    geomeans: dict[str, float] = {}
    for label, group in (("isolated", iso_records), ("pdl_chain", chain_records)):
        ratios = [
            r.cute_vs_triton if r.cute_vs_triton is not None else r.prepared_vs_triton
            for r in group
        ]
        valid = [r for r in ratios if r is not None and r > 0.0]
        if valid:
            geomeans[label] = math.exp(statistics.fmean(math.log(r) for r in valid))
            print(
                f"\nSummary [{label}]: geomean CuTe/Triton = {geomeans[label]:.3f}x "
                f"(n={len(valid)}, all_parity_ok={all(r.parity_ok for r in group)})"
            )

    if args.json is not None:
        payload = {
            "device": {
                "name": props.name,
                "compute_capability": [major, minor],
                "sm_count": int(props.multi_processor_count),
                "l2_cache_bytes": int(props.L2_cache_size),
            },
            "gpu_mode": gpu_snapshot,
            "git_head": head_sha,
            "default_fused_grid": bool(mla_prep._DEFAULT_FUSED_GRID),
            "args": vars(args),
            "geomeans": geomeans,
            "records": [asdict(r) for r in (*iso_records, *chain_records)],
        }
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        print(f"Wrote JSON report to {args.json}")


if __name__ == "__main__":
    main()
