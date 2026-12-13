"""SM121 (GB10, 48-SM) wave-packed g_steps=4 mHC tuning defaults, reachability, and GPU parity."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x.norm import mhc
from b12x.norm.mhc import _ops as mhc_ops
from b12x.norm.mhc import _tuning
from b12x.norm.mhc._tuning import MhcConfig, MhcQuery, TUNING
from b12x.preparation import DeviceIdentity, FrozenMapping, PreparationSession
from b12x.preparation.types import require_prepared
from b12x.testing.mhc import make_inputs, post_reference, pre_reference

from ..conftest import require_b12x
from ._mhc import bind, prepare
from .test_mhc_lagged import _lagged_reference

_SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
_SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
_SM103 = DeviceIdentity("nvidia", (10, 3), 148, "B300")
_SM89 = DeviceIdentity("nvidia", (8, 9), 128, "L40S")


def _query(
    *,
    tokens: int,
    hidden: int,
    lagged_mix: bool = True,
    operation: str = "post_pre",
    has_norm_weight: bool = True,
    norm_weight_dtype: str = "bfloat16",
    effort: str = "default",
    pin: bool | None = None,
) -> MhcQuery:
    controls = {"B12X_AUTOTUNE_EFFORT": effort}
    if pin is not None:
        controls["B12X_MHC_PREFILL_TF32_MMA"] = "1" if pin else "0"
    return MhcQuery(
        dtype="bfloat16",
        max_tokens=tokens,
        hidden_size=hidden,
        split_k=hidden // 64,
        operation=operation,
        expanded_residual=(operation == "pre"),
        has_norm_weight=has_norm_weight,
        norm_weight_dtype=norm_weight_dtype,
        lagged_mix=lagged_mix,
        rms_eps=1e-6,
        norm_eps=1e-6 if has_norm_weight else 0.0,
        smem_limit=99 << 10,
        controls=FrozenMapping(controls),
    )


def _fused_m64(k_splits: int) -> MhcConfig:
    return MhcConfig(
        backend="tf32_fused",
        projection_tile_m=64,
        projection_tile_n=24,
        projection_tile_k=128,
        projection_num_stages=2,
        projection_num_m_warps=4,
        projection_num_n_warps=3,
        projection_k_splits=k_splits,
        lagged_prepare=False,
        partials_per_cta=4,
    )


def _native_default() -> MhcConfig:
    return MhcConfig(
        backend="native",
        projection_tile_m=16,
        projection_tile_n=8,
        projection_tile_k=256,
        projection_num_stages=1,
        projection_num_m_warps=1,
        projection_num_n_warps=1,
        projection_k_splits=1,
        lagged_prepare=False,
        partials_per_cta=4,
    )


def _require_sm121() -> torch.device:
    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121 (GB10) hardware required")
    return device


def test_candidate_contract_version():
    assert TUNING.candidate_contract_version == 46


@pytest.mark.parametrize(
    ("hidden", "tokens", "expected_ks"),
    [
        # H=4096 (total_steps=128, g4_units=32 -> g4_splits=(4, 8, 16, 32))
        (4096, 1, 32),
        (4096, 7, 32),
        (4096, 8, 32),
        (4096, 16, 32),
        (4096, 32, 32),
        (4096, 63, 32),
        (4096, 64, 32),
        (4096, 65, 16),
        (4096, 96, 16),
        (4096, 128, 16),
        (4096, 192, 16),
        (4096, 193, 8),
        (4096, 256, 8),
        (4096, 384, 8),
        (4096, 385, 4),
        (4096, 512, 4),
        (4096, 768, 4),
        (4096, 769, 8),
        (4096, 1024, 8),
        (4096, 4096, 8),
        # H=5120 (total_steps=160, g4_units=40 -> g4_splits=(4, 5, 8, 10, 20, 40))
        (5120, 1, 40),
        (5120, 7, 40),
        (5120, 8, 40),
        (5120, 16, 40),
        (5120, 48, 40),
        (5120, 64, 40),
        (5120, 65, 20),
        (5120, 128, 20),
        (5120, 129, 10),
        (5120, 256, 10),
        (5120, 257, 8),
        (5120, 384, 8),
        (5120, 385, 5),
        (5120, 512, 5),
        (5120, 576, 5),
        (5120, 577, 4),
        (5120, 768, 4),
        (5120, 769, 8),
        (5120, 1024, 8),
        (5120, 4096, 8),
        # H=7168 (total_steps=224, g4_units=56 -> g4_splits=(4, 7, 8, 14, 28, 56))
        (7168, 1, 28),
        (7168, 7, 28),
        (7168, 8, 28),
        (7168, 32, 28),
        (7168, 64, 28),
        (7168, 65, 14),
        (7168, 128, 14),
        (7168, 192, 14),
        (7168, 193, 8),
        (7168, 256, 8),
        (7168, 384, 8),
        (7168, 385, 4),
        (7168, 512, 4),
        (7168, 768, 4),
        (7168, 769, 8),
        (7168, 1024, 8),
        (7168, 4096, 8),
    ],
)
@pytest.mark.parametrize("operation", ["post_pre", "pre"])
@pytest.mark.parametrize("has_norm_weight", [True, False])
def test_sm121_lagged_wave_packed_defaults(
    hidden, tokens, expected_ks, operation, has_norm_weight
):
    q = _query(
        tokens=tokens,
        hidden=hidden,
        lagged_mix=True,
        operation=operation,
        has_norm_weight=has_norm_weight,
    )
    assert TUNING.default_config(q, _SM121) == _fused_m64(expected_ks)


@pytest.mark.parametrize(
    ("hidden", "tokens", "expected"),
    [
        (4096, 1, _native_default()),
        (4096, 4, _native_default()),
        (4096, 7, _native_default()),
        (4096, 8, _fused_m64(32)),
        (4096, 64, _fused_m64(32)),
        (4096, 96, _fused_m64(16)),
        (4096, 512, _fused_m64(4)),
        (4096, 1024, _fused_m64(8)),
        (5120, 1, _native_default()),
        (5120, 4, _native_default()),
        (5120, 7, _native_default()),
        (5120, 8, _fused_m64(40)),
        (5120, 64, _fused_m64(40)),
        (5120, 128, _fused_m64(20)),
        (5120, 256, _fused_m64(10)),
        (5120, 512, _fused_m64(5)),
        (5120, 768, _fused_m64(4)),
        (5120, 769, _fused_m64(8)),
        (7168, 1, _native_default()),
        (7168, 7, _native_default()),
        (7168, 8, _fused_m64(28)),
        (7168, 64, _fused_m64(28)),
        (7168, 128, _fused_m64(14)),
        (7168, 256, _fused_m64(8)),
        (7168, 512, _fused_m64(4)),
        (7168, 1024, _fused_m64(8)),
    ],
)
@pytest.mark.parametrize("norm_weight_dtype", ["bfloat16", "float32"])
def test_sm121_nonlagged_defaults_and_norm_dtypes(
    hidden, tokens, expected, norm_weight_dtype
):
    q = _query(
        tokens=tokens,
        hidden=hidden,
        lagged_mix=False,
        norm_weight_dtype=norm_weight_dtype,
    )
    assert TUNING.default_config(q, _SM121) == expected


def test_sm121_controls_and_defensive_sm_count():
    # Explicit TF32 pins bypass SM121 fused defaults.
    assert (
        TUNING.default_config(_query(tokens=64, hidden=5120, pin=False), _SM121).backend
        == "native"
    )
    assert (
        TUNING.default_config(_query(tokens=64, hidden=5120, pin=True), _SM121).backend
        == "tf32_tma"
    )

    # Defensive sm_count handling: missing, zero, bool, or varied SM counts stay valid and reachable.
    q = _query(tokens=64, hidden=7168, lagged_mix=True)
    for bad_dev in (
        SimpleNamespace(compute_capability=(12, 1)),
        SimpleNamespace(compute_capability=(12, 1), sm_count=0),
        SimpleNamespace(compute_capability=(12, 1), sm_count=None),
        SimpleNamespace(compute_capability=(12, 1), sm_count=True),
    ):
        cfg = TUNING.default_config(q, bad_dev)
        assert cfg == _fused_m64(8)
        TUNING.validate_config(q, cfg, bad_dev)

    sm121_16 = DeviceIdentity("nvidia", (12, 1), 16, "synthetic SM121-16")
    sm121_64 = DeviceIdentity("nvidia", (12, 1), 64, "synthetic SM121-64")
    assert TUNING.default_config(q, sm121_16) == _fused_m64(14)
    assert TUNING.default_config(q, sm121_64) == _fused_m64(56)
    for dev in (sm121_16, sm121_64):
        cfg = TUNING.default_config(q, dev)
        assert cfg in {c for _, c in TUNING.choices(q, dev)}


@pytest.mark.parametrize("device", [_SM120, _SM103, _SM89, None])
def test_non_sm121_defaults_and_choices_unchanged(device):
    # Non-lagged decode stays native below M=52 and never exposes tf32_fused below M=52.
    for tokens in (4, 8, 12, 32, 48):
        q = _query(tokens=tokens, hidden=5120, lagged_mix=False)
        assert TUNING.default_config(q, device) == _native_default()
        assert "tf32_fused" not in {c.backend for _, c in TUNING.choices(q, device)}

    # Non-lagged M=64 keeps tile_m=16, k_splits=total_steps and does not expose tile_m=64 or g4 k_splits.
    q64 = _query(tokens=64, hidden=5120, lagged_mix=False)
    assert TUNING.default_config(q64, device) == MhcConfig(
        backend="tf32_fused",
        projection_tile_m=16,
        projection_tile_n=24,
        projection_tile_k=128,
        projection_num_stages=1,
        projection_num_m_warps=1,
        projection_num_n_warps=3,
        projection_k_splits=160,
    )
    fused_64 = [c for _, c in TUNING.choices(q64, device) if c.backend == "tf32_fused"]
    assert {c.projection_tile_m for c in fused_64} == {16}
    assert {c.projection_k_splits for c in fused_64} == {160}

    # Lagged M=512 keeps tf32_tma on non-SM121 targets.
    q512_lag = _query(tokens=512, hidden=5120, lagged_mix=True)
    assert TUNING.default_config(q512_lag, device).backend == "tf32_tma"


def _assignment(config: MhcConfig) -> dict[str, object]:
    values = {k: v for k, v in config.to_dict().items() if k != "projection_tile_m"}
    values["fused_tile_m"] = (
        config.projection_tile_m if config.backend == "tf32_fused" else 16
    )
    values["fused_k_splits"] = (
        config.projection_k_splits if config.backend == "tf32_fused" else 16
    )
    values["gram_proj_tile_m"] = (
        config.projection_tile_m if config.backend == "tf32_gram_proj" else 16
    )
    values["gram_proj_k_splits"] = (
        config.projection_k_splits if config.backend == "tf32_gram_proj" else 1
    )
    for knob in TUNING.knobs:
        if not knob.active(values):
            values[knob.name] = knob.otherwise
    return values


def test_sm121_autotuner_reachability_and_cpu_fuzz_sweep():
    expected_g4 = {
        4096: {4, 8, 16, 32},
        5120: {4, 5, 8, 10, 20, 40},
        7168: {4, 7, 8, 14, 28, 56},
    }
    for hidden in (4096, 5120, 7168):
        total_steps = hidden // 32
        for tokens in (
            1,
            3,
            4,
            7,
            8,
            12,
            16,
            32,
            64,
            65,
            128,
            256,
            384,
            512,
            768,
            769,
            1024,
            2048,
        ):
            for lagged_mix in (False, True):
                for operation in ("post_pre", "pre"):
                    for has_norm in (True, False):
                        for effort in ("off", "default", "audit"):
                            q = _query(
                                tokens=tokens,
                                hidden=hidden,
                                lagged_mix=lagged_mix,
                                operation=operation,
                                has_norm_weight=has_norm,
                                effort=effort,
                            )
                            cfg = TUNING.default_config(q, _SM121)
                            TUNING.validate_config(q, cfg, _SM121)
                            if effort == "off":
                                conf = TUNING.configure(q, device=_SM121)
                                [(choice, yielded)] = list(TUNING.iterate(conf))
                                assert yielded == cfg
                                assert TUNING.lower(q, _SM121, choice) == cfg
                            else:
                                space = TUNING.parameter_space(q, _SM121)
                                space.validate(_assignment(cfg))
                                if lagged_mix or tokens >= 4:
                                    knobs = {k.name: set(k.values) for k in space.knobs}
                                    assert "tf32_fused" in knobs["backend"]
                                    assert knobs["fused_tile_m"] == {16, 32, 64}
                                    if tokens < 1024:
                                        assert (
                                            expected_g4[hidden]
                                            <= knobs["fused_k_splits"]
                                        )
                                    else:
                                        assert 8 in knobs["fused_k_splits"]
                                        assert 4 not in knobs["fused_k_splits"]
                                    if tokens < 1024:
                                        assert total_steps in knobs["fused_k_splits"]
                                if (
                                    effort == "default"
                                    and operation == "post_pre"
                                    and has_norm
                                ):
                                    choices = [c for _, c in TUNING.choices(q, _SM121)]
                                    assert cfg in choices


def _base_sm121_config(query: MhcQuery) -> MhcConfig:
    """Exact pre-change SM121 default config (for live GPU parity comparisons)."""
    total_steps = query.hidden_size // 32
    if not query.lagged_mix and query.max_tokens < 12:
        return _native_default()
    if query.max_tokens >= 256 and total_steps % 8 == 0:
        return _tuning._fused_config(query, tile_m=64, k_splits=8)
    if query.max_tokens >= 64:
        tile_m = 64 if query.max_tokens >= 128 else 32
        default_ks = 10 if total_steps % 10 == 0 else 16
        return _tuning._fused_config(query, tile_m=tile_m, k_splits=default_ks)
    return _tuning._fused_config(query, tile_m=16, k_splits=total_steps)


@pytest.mark.parametrize(
    ("hidden", "phase", "lagged_mix", "rows", "expected_ks"),
    [
        (4096, "post_pre", True, 1, 32),
        (4096, "post_pre", False, 8, 32),
        (4096, "post_pre", True, 33, 32),
        (4096, "post_pre", True, 512, 4),
        (5120, "post_pre", True, 17, 40),
        (5120, "post_pre", False, 8, 40),
        (5120, "post_pre", True, 64, 40),
        (5120, "post_pre", False, 128, 20),
        (5120, "post_pre", True, 512, 5),
        (5120, "pre", True, 16, 40),
        (7168, "post_pre", True, 1, 28),
        (7168, "post_pre", False, 8, 28),
        (7168, "post_pre", True, 65, 14),
        (7168, "post_pre", True, 512, 4),
        (7168, "pre", False, 32, 28),
    ],
)
def test_sm121_live_plan_parity_against_fp32_and_base_override(
    hidden, phase, lagged_mix, rows, expected_ks
):
    device = _require_sm121()
    residual, x, fn, scale, bias = make_inputs(
        tokens=rows, hidden_size=hidden, seed=9411, device=device
    )
    incoming = (
        torch.tensor([0.75, -0.5, 0.25, 0.125], device=device)
        .expand(rows, -1)
        .contiguous()
    )
    norm = torch.linspace(0.5, 1.5, hidden, device=device).bfloat16()
    options = dict(
        norm_weight=norm,
        norm_eps=1e-6,
        rms_eps=1e-6,
        hc_eps=1e-6,
        sinkhorn_iters=20,
    )
    if lagged_mix:
        options["pre_mix"] = incoming
    _, prev_post, prev_comb = pre_reference(
        residual, fn, scale, bias, rms_eps=1e-6, hc_eps=1e-6, sinkhorn_iters=20
    )
    args = (
        (residual, fn, scale, bias)
        if phase == "pre"
        else (
            x,
            residual,
            prev_post.contiguous(),
            prev_comb.contiguous(),
            fn,
            scale,
            bias,
        )
    )
    run = getattr(mhc, "run_" + phase)
    with PreparationSession(
        device=device, autotune=False, compile_workers=4
    ) as session:
        # Live unmocked default plan
        default_plan = prepare(session, phase, args, options)
        assert default_plan.prepared.selection.config == _fused_m64(expected_ks)
        state = require_prepared(default_plan, "norm.mhc")
        assert mhc.supports_inplace_post_pre(state) is True
        if lagged_mix:
            assert mhc.supports_fused_finalize_mxfp8(state) is True

        # Exact base config via override
        base_cfg = _base_sm121_config(default_plan.query)
        base_decl = mhc.plan(
            mhc.Caps(device=device, max_tokens=rows, hidden_size=hidden),
            invocation=FrozenMapping(
                {
                    "operation": phase,
                    "output_mode": "provided",
                    "expanded_residual": phase == "pre",
                    "lagged_mix": lagged_mix,
                    "has_norm_weight": True,
                    "norm_weight_dtype": "bfloat16",
                    "has_fn_bf16": False,
                    "rms_eps": 1e-6,
                    "hc_eps": 1e-6,
                    "sinkhorn_iters": 20,
                    "norm_eps": 1e-6,
                }
            ),
            override=base_cfg,
        )
        base_plan = prepare(session, phase, args, options, plan=base_decl)
        session.freeze()

        pre_def = torch.full_like(incoming, float("nan")) if lagged_mix else None
        pre_base = torch.full_like(incoming, float("nan")) if lagged_mix else None
        b_def = bind(default_plan, pre_out=pre_def)
        b_base = bind(base_plan, pre_out=pre_base)

        # Poison scratch and outputs with NaN/0xFF before execution
        for b in (b_def, b_base):
            b.partials.fill_(float("nan"))
            b.out.fill_(float("nan"))
            b.y.fill_(float("nan"))
            b.post_buffer.fill_(float("nan"))
            b.comb_buffer.fill_(float("nan"))

        actual_def = run(*args, binding=b_def, **options)
        actual_base = run(*args, binding=b_base, **options)
        torch.cuda.synchronize(device)

        # Independent FP32 reference check + parity against base override
        expected_residual = (
            residual
            if phase == "pre"
            else post_reference(x, residual, prev_post, prev_comb)
        )
        torch.testing.assert_close(actual_def[0], expected_residual, rtol=0, atol=8e-3)
        torch.testing.assert_close(actual_def[0], actual_base[0], rtol=0, atol=8e-3)
        if lagged_mix:
            post_ref, comb_ref, y_ref, pre_ref = _lagged_reference(
                actual_def[0], fn, scale, bias, incoming, norm
            )
            for got, ref in (
                (actual_def[1], post_ref),
                (actual_def[2], comb_ref),
                (pre_def, pre_ref),
            ):
                torch.testing.assert_close(got, ref, rtol=2e-5, atol=4e-5)
            torch.testing.assert_close(actual_def[3], y_ref, rtol=1e-2, atol=8e-3)
            torch.testing.assert_close(
                actual_def[3], actual_base[3], rtol=1e-2, atol=8e-3
            )
        else:
            mixed, post_ref, comb_ref = pre_reference(
                actual_def[0],
                fn,
                scale,
                bias,
                rms_eps=1e-6,
                hc_eps=1e-6,
                sinkhorn_iters=20,
            )
            for got, ref in ((actual_def[1], post_ref), (actual_def[2], comb_ref)):
                torch.testing.assert_close(got, ref, rtol=2e-5, atol=4e-5)
            inv_rms = torch.rsqrt(
                mixed.float().square().mean(dim=-1, keepdim=True) + 1e-6
            )
            y_ref = (mixed.float() * inv_rms * norm.float()).to(torch.bfloat16)
            torch.testing.assert_close(actual_def[3], y_ref, rtol=1e-2, atol=8e-3)
            torch.testing.assert_close(
                actual_def[3], actual_base[3], rtol=1e-2, atol=8e-3
            )

        # Frozen CUDAGraph replay under live-mutated inputs with NaN-refilled outputs
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual_graph = run(*args, binding=b_def, **options)
        for scale_factor in (0.75, 1.25):
            residual.mul_(scale_factor)
            if phase == "post_pre":
                x.mul_(scale_factor)
            b_def.partials.fill_(float("nan"))
            b_def.out.fill_(float("nan"))
            b_def.y.fill_(float("nan"))
            b_def.post_buffer.fill_(float("nan"))
            b_def.comb_buffer.fill_(float("nan"))
            if pre_def is not None:
                pre_def.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(device)
            exp_res = (
                residual
                if phase == "pre"
                else post_reference(x, residual, prev_post, prev_comb)
            )
            torch.testing.assert_close(actual_graph[0], exp_res, rtol=0, atol=8e-3)
            if lagged_mix:
                post_ref, comb_ref, y_ref, pre_ref = _lagged_reference(
                    actual_graph[0], fn, scale, bias, incoming, norm
                )
                torch.testing.assert_close(
                    actual_graph[1], post_ref, rtol=2e-5, atol=4e-5
                )
                torch.testing.assert_close(
                    actual_graph[2], comb_ref, rtol=2e-5, atol=4e-5
                )
                torch.testing.assert_close(pre_def, pre_ref, rtol=2e-5, atol=4e-5)
                torch.testing.assert_close(actual_graph[3], y_ref, rtol=1e-2, atol=8e-3)
            else:
                mixed, post_ref, comb_ref = pre_reference(
                    actual_graph[0],
                    fn,
                    scale,
                    bias,
                    rms_eps=1e-6,
                    hc_eps=1e-6,
                    sinkhorn_iters=20,
                )
                torch.testing.assert_close(
                    actual_graph[1], post_ref, rtol=2e-5, atol=4e-5
                )
                torch.testing.assert_close(
                    actual_graph[2], comb_ref, rtol=2e-5, atol=4e-5
                )
                inv_rms = torch.rsqrt(
                    mixed.float().square().mean(dim=-1, keepdim=True) + 1e-6
                )
                y_ref = (mixed.float() * inv_rms * norm.float()).to(torch.bfloat16)
                torch.testing.assert_close(actual_graph[3], y_ref, rtol=1e-2, atol=8e-3)


@pytest.mark.parametrize(
    ("hidden", "rows", "expected_ks"),
    [
        (5120, 16, 40),
        (5120, 64, 40),
        (5120, 512, 5),
        (7168, 16, 28),
        (7168, 512, 4),
    ],
)
def test_sm121_default_plan_fused_finalize_mxfp8_parity(hidden, rows, expected_ks):
    device = _require_sm121()
    residual, x, fn, scale, bias = make_inputs(
        tokens=rows, hidden_size=hidden, seed=9427, device=device
    )
    incoming = (
        torch.tensor([0.5, 0.25, 0.15, 0.1], device=device)
        .expand(rows, -1)
        .contiguous()
    )
    norm = torch.linspace(0.5, 1.5, hidden, device=device).bfloat16()
    options = dict(
        norm_weight=norm,
        norm_eps=1e-6,
        rms_eps=1e-6,
        hc_eps=1e-6,
        sinkhorn_iters=20,
        pre_mix=incoming,
    )
    _, prev_post, prev_comb = pre_reference(
        residual, fn, scale, bias, rms_eps=1e-6, hc_eps=1e-6, sinkhorn_iters=20
    )
    args = (
        x,
        residual,
        prev_post.contiguous(),
        prev_comb.contiguous(),
        fn,
        scale,
        bias,
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=4
    ) as session:
        plan = prepare(session, "post_pre", args, options)
        assert plan.prepared.selection.config == _fused_m64(expected_ks)
        state = require_prepared(plan, "norm.mhc")
        assert mhc.supports_inplace_post_pre(state) is True
        assert mhc.supports_fused_finalize_mxfp8(state) is True
        session.freeze()

        pre_mx = torch.full_like(incoming, float("nan"))
        binding = bind(plan, pre_out=pre_mx)
        binding.partials.fill_(float("nan"))
        binding.y.fill_(float("nan"))
        binding.post_buffer.fill_(float("nan"))
        binding.comb_buffer.fill_(float("nan"))
        res_mx = residual.clone()
        fp8_vals = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=device)
        scale_mma_bytes = ((rows + 127) // 128) * (((hidden // 32) + 3) // 4) * 512
        fp8_scale_mma = torch.full(
            (scale_mma_bytes,), 0xFF, dtype=torch.uint8, device=device
        )

        mhc_ops.post_pre_lagged_inplace_mxfp8(
            x,
            res_mx,
            prev_post.contiguous(),
            prev_comb.contiguous(),
            fn,
            scale,
            bias,
            None,
            incoming,
            norm,
            binding.partials,
            binding.y,
            binding.post_buffer,
            binding.comb_buffer,
            pre_mx,
            fp8_vals,
            fp8_scale_mma,
            True,
            1e-4,
            plan.handle,
            rows,
            1e-6,
            1e-6,
            20,
            1e-6,
        )
        torch.cuda.synchronize(device)
        exp_res = post_reference(x, residual, prev_post, prev_comb)
        post_ref, comb_ref, y_ref, pre_ref = _lagged_reference(
            res_mx, fn, scale, bias, incoming, norm
        )
        torch.testing.assert_close(res_mx, exp_res, rtol=0, atol=8e-3)
        torch.testing.assert_close(binding.y[:rows], y_ref, rtol=1e-2, atol=8e-3)
        torch.testing.assert_close(
            binding.post_buffer[:rows], post_ref, rtol=2e-5, atol=4e-5
        )
        torch.testing.assert_close(
            binding.comb_buffer[:rows], comb_ref, rtol=2e-5, atol=4e-5
        )
        torch.testing.assert_close(pre_mx, pre_ref, rtol=2e-5, atol=4e-5)
        assert torch.isfinite(fp8_vals.float()).all()
