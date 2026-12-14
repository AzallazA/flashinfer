"""CPU contract and frozen CUDA-graph parity tests for low-SM FP4 dense GEMM defaults."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x import gemm
from b12x._lib.dense_gemm.policy import (
    _select_default_dense_gemm_plan,
    _select_fp4_tile_k,
)
from b12x._lib.intrinsics.reference import swizzle_block_scale
from b12x.gemm._tuning import TUNING
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall

from ..conftest import require_b12x

GB10 = DeviceIdentity("nvidia", (12, 1), 48, "GB10")
SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")


def _fp4_query(
    m: int,
    n: int,
    k: int,
    *,
    recipe: str = "nvfp4",
    expected_m: int | None = None,
    overrides: dict | None = None,
) -> gemm.DenseGemmQuery:
    return gemm.DenseGemmQuery(
        recipe=recipe,
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=m,
        in_features=k,
        out_features=n,
        output_mode="provided",
        alpha_mode="tensor" if recipe == "nvfp4" else "unit",
        expected_m=expected_m,
        workspace_form="provided",
        workspace_nbytes=0,
        overrides=overrides or {},
    )


def _assert_tuning_contract(
    query: gemm.DenseGemmQuery,
    device: DeviceIdentity,
) -> gemm.DenseGemmConfig:
    cfg = TUNING.default_config(query, device)
    TUNING.validate_config(query, cfg, device)
    TUNING.parameter_space(query, device).validate(TUNING.config_payload(cfg))
    eligible = TUNING.eligible_plan(replace(query, autotune_effort="off"), device)
    assert [candidate for _, candidate in eligible.candidates] == [cfg]
    assert cfg in (candidate for _, candidate in TUNING.choices(query, device))
    return cfg


@pytest.mark.parametrize(
    ("m", "n", "k", "expected_tile", "expected_k", "expected_swap", "expected_evict"),
    [
        # Unchanged M=1 tiny-N swapped decode path
        (1, 256, 4096, (64, 32), 256, True, False),
        # Removed regressive 48..64 swapped override -> unswapped TMA + evict_first
        (48, 5120, 5120, (64, 128), 256, False, True),
        (64, 5120, 5120, (64, 128), 256, False, True),
        (64, 17408, 5120, (64, 64), 256, False, True),
        # Single covering 128-row M tile for 65..128 rows -> evict_first enabled
        (80, 512, 2560, (128, 64), 256, False, True),
        (96, 1024, 2560, (128, 64), 256, False, True),
        (96, 1280, 2560, (128, 128), 256, False, True),
        (128, 2560, 2560, (128, 128), 256, False, True),
        # Broadened low-SM BK256 for short/medium K and M<=256
        (32, 2560, 2560, (64, 128), 256, False, True),
        (16, 1024, 512, (64, 64), 256, False, True),
        (192, 2560, 1024, (128, 128), 256, False, False),
        (256, 5120, 2560, (128, 128), 256, False, False),
        # Prefill beyond M=256 and non-BK256-divisible K remain BK128
        (512, 2560, 2560, (128, 128), 128, False, False),
        (2048, 5120, 5120, (128, 128), 128, False, False),
        (64, 5120, 2176, (64, 128), 128, False, True),
    ],
)
def test_sm121_fp4_default_config_and_parameter_space_eligibility(
    m: int,
    n: int,
    k: int,
    expected_tile: tuple[int, int],
    expected_k: int,
    expected_swap: bool,
    expected_evict: bool,
) -> None:
    query = _fp4_query(m, n, k)
    cfg = _assert_tuning_contract(query, GB10)
    assert (cfg.tile_m, cfg.tile_n) == expected_tile
    assert cfg.tile_k == expected_k
    assert cfg.swap_ab is expected_swap
    assert cfg.evict_first is expected_evict

    if not expected_swap and k % 256 == 0:
        mx_query = _fp4_query(m, n, k, recipe="mxfp4")
        mx_cfg = _assert_tuning_contract(mx_query, GB10)
        assert (mx_cfg.tile_m, mx_cfg.tile_n, mx_cfg.tile_k) == (
            expected_tile[0],
            expected_tile[1],
            expected_k,
        )


def test_sm121_fp4_expected_m_128_regime_invariance_and_eligibility() -> None:
    for n, expected_tile in (
        (512, (128, 64)),
        (1024, (128, 64)),
        (1280, (128, 128)),
        (2560, (128, 128)),
    ):
        tiles = set()
        for live_m in (1, 16, 48, 64, 96, 128):
            plan = _select_default_dense_gemm_plan(
                live_m, n, 2560, 48, is_mxfp8=False, expected_m=128
            )
            tiles.add(plan.mma_tiler_mn)
            for recipe in ("nvfp4", "mxfp4"):
                query = _fp4_query(live_m, n, 2560, recipe=recipe, expected_m=128)
                cfg = _assert_tuning_contract(query, GB10)
                assert (cfg.tile_m, cfg.tile_n) == expected_tile
                assert cfg.tile_k == 256
                assert cfg.evict_first
        assert tiles == {expected_tile}


def test_sm120_fp4_defaults_remain_unchanged() -> None:
    assert _select_fp4_tile_k(32, 2560, 2560, 32, 188, (64, 128)) == 128
    assert _select_fp4_tile_k(192, 5120, 5120, 192, 188, (128, 128)) == 128
    q = _fp4_query(96, 2560, 2560, expected_m=96)
    cfg = _assert_tuning_contract(q, SM120)
    assert (cfg.tile_m, cfg.tile_n, cfg.tile_k, cfg.evict_first) == (
        64,
        128,
        128,
        False,
    )


@pytest.mark.parametrize(
    ("recipe", "m", "n", "k", "prior_overrides", "expected_sm121"),
    [
        # NVFP4 Regime 1: removed stale 48..64 swapped narrow tile
        (
            "nvfp4",
            64,
            5120,
            5120,
            {"mma_tiler_mn": (64, 32), "_tile_k_override": 256, "swap_ab": True},
            ((64, 128), 256, False, True),
        ),
        # NVFP4 Regime 2: single covering 128-row M tile (N > 1024 and N <= 1024)
        (
            "nvfp4",
            96,
            2560,
            2560,
            {"mma_tiler_mn": (64, 128), "_tile_k_override": 128, "swap_ab": False},
            ((128, 128), 256, False, True),
        ),
        (
            "nvfp4",
            128,
            1024,
            2560,
            {"mma_tiler_mn": (64, 64), "_tile_k_override": 128, "swap_ab": False},
            ((128, 64), 256, False, True),
        ),
        # NVFP4 Regime 3: broadened low-SM BK256 (medium K and M=192)
        (
            "nvfp4",
            32,
            2560,
            2560,
            {"mma_tiler_mn": (64, 128), "_tile_k_override": 128, "swap_ab": False},
            ((64, 128), 256, False, True),
        ),
        (
            "nvfp4",
            192,
            2560,
            2560,
            {"mma_tiler_mn": (128, 128), "_tile_k_override": 128, "swap_ab": False},
            ((128, 128), 256, False, False),
        ),
        # MXFP4 across all three regimes with random non-uniform UE8M0 scales
        (
            "mxfp4",
            64,
            5120,
            5120,
            {"mma_tiler_mn": (64, 64), "_tile_k_override": 256, "swap_ab": False},
            ((64, 128), 256, False, True),
        ),
        (
            "mxfp4",
            96,
            2560,
            2560,
            {"mma_tiler_mn": (64, 128), "_tile_k_override": 128, "swap_ab": False},
            ((128, 128), 256, False, True),
        ),
        (
            "mxfp4",
            128,
            1024,
            2560,
            {"mma_tiler_mn": (64, 64), "_tile_k_override": 128, "swap_ab": False},
            ((128, 64), 256, False, True),
        ),
        (
            "mxfp4",
            192,
            2560,
            2560,
            {"mma_tiler_mn": (128, 128), "_tile_k_override": 128, "swap_ab": False},
            ((128, 128), 256, False, False),
        ),
    ],
)
def test_sm121_fp4_default_matches_prior_config_under_frozen_graph(
    recipe: str,
    m: int,
    n: int,
    k: int,
    prior_overrides: dict,
    expected_sm121: tuple[tuple[int, int], int, bool, bool],
) -> None:
    device = require_b12x()
    torch.manual_seed(42 + m + n + (1000 if recipe == "mxfp4" else 0))
    a = torch.randint(0, 256, (m, k // 2), device=device, dtype=torch.uint8)
    b = torch.randint(0, 256, (n, k // 2), device=device, dtype=torch.uint8)
    if recipe == "nvfp4":
        sa = swizzle_block_scale(
            (torch.rand((m, k // 16), device=device) * 1.5 + 0.25).to(
                torch.float8_e4m3fn
            )
        )
        sb = swizzle_block_scale(
            (torch.rand((n, k // 16), device=device) * 1.5 + 0.25).to(
                torch.float8_e4m3fn
            )
        )
        alpha = torch.tensor([0.0625], device=device, dtype=torch.float32)
        owners_extra = (alpha,)
    else:
        sa = swizzle_block_scale(
            torch.randint(
                124, 128, (m, k // 32), device=device, dtype=torch.uint8
            ).view(torch.float8_e8m0fnu)
        )
        sb = swizzle_block_scale(
            torch.randint(
                124, 128, (n, k // 32), device=device, dtype=torch.uint8
            ).view(torch.float8_e8m0fnu)
        )
        alpha = None
        owners_extra = ()
    ws = torch.empty((0,), device=device, dtype=torch.float32)

    out_default = torch.full(
        (m, n, 1), float("nan"), device=device, dtype=torch.bfloat16
    )
    out_prior = torch.full((m, n, 1), float("nan"), device=device, dtype=torch.bfloat16)

    q_default = _fp4_query(m, n, k, recipe=recipe)
    q_prior = _fp4_query(m, n, k, recipe=recipe, overrides=prior_overrides)
    plan_default = gemm.plan(q_default)
    plan_prior = gemm.plan(q_prior)

    def make_req(plan, out, name):
        return plan.request(
            name=name,
            prepare_call=lambda state: PreparedCall(
                run=lambda: state.run(
                    a.view(m, k // 2, 1),
                    sa,
                    b.view(n, k // 2, 1),
                    sb,
                    alpha,
                    out,
                    ws,
                    torch.bfloat16,
                    None,
                ),
                owners=(a, sa, b, sb, *owners_extra, out, ws),
            ),
        )

    with PreparationSession(device=device, autotune=False) as sess:
        sess.prepare(
            (
                make_req(plan_default, out_default, "default"),
                make_req(plan_prior, out_prior, "prior"),
            )
        )
        selected_cfg = plan_default.selection.config
        sess.freeze()

        def run_both():
            mm_kwargs = {"alpha": alpha} if alpha is not None else {}
            gemm.mm(
                (a.view(m, k // 2, 1), sa),
                (b.view(n, k // 2, 1), sb),
                out=out_default,
                workspace=ws,
                plan=plan_default,
                **mm_kwargs,
            )
            gemm.mm(
                (a.view(m, k // 2, 1), sa),
                (b.view(n, k // 2, 1), sb),
                out=out_prior,
                workspace=ws,
                plan=plan_prior,
                **mm_kwargs,
            )

        run_both()
        torch.cuda.synchronize()
        out_default.fill_(float("nan"))
        out_prior.fill_(float("nan"))

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_both()
        graph.replay()
        torch.cuda.synchronize()
        graph.reset()

    if torch.cuda.get_device_properties(device).multi_processor_count <= 64:
        assert (
            (selected_cfg.tile_m, selected_cfg.tile_n),
            selected_cfg.tile_k,
            selected_cfg.swap_ab,
            selected_cfg.evict_first,
        ) == expected_sm121

    assert torch.isfinite(out_default).all()
    assert torch.isfinite(out_prior).all()
    torch.testing.assert_close(out_default, out_prior, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("device", "m", "n", "k", "want_tile"),
    [
        (GB10, 32, 5121, 5120, (128, 64)),
        (GB10, 64, 5121, 5120, (128, 64)),
        (GB10, 128, 5121, 5120, (128, 128)),
        (SM120, 32, 5121, 5120, (128, 64)),
        (SM120, 64, 5121, 5120, (64, 64)),
        (SM120, 128, 5121, 5120, (64, 64)),
        (DeviceIdentity("nvidia", (10, 3), 148, "SM103"), 64, 5121, 5120, (64, 64)),
        (DeviceIdentity("nvidia", (10, 3), 148, "SM103"), 128, 5121, 5120, (64, 64)),
    ],
)
def test_nvfp4_unaligned_output_selects_swapped_storage(
    device: DeviceIdentity,
    m: int,
    n: int,
    k: int,
    want_tile: tuple[int, int],
) -> None:
    query = _fp4_query(m, n, k)
    cfg = _assert_tuning_contract(query, device)
    assert cfg.swap_ab is True
    assert (cfg.tile_m, cfg.tile_n) == want_tile


@pytest.mark.parametrize("device", (GB10, SM120))
@pytest.mark.parametrize(
    ("m", "n", "overrides", "want_swap"),
    [
        (64, 5120, {"mma_tiler_mn": (64, 32)}, True),
        (64, 5120, {"mma_tiler_mn": (64, 16)}, True),
        (64, 5120, {"mma_tiler_mn": (128, 32)}, True),
        (64, 5121, {"mma_tiler_mn": (64, 64)}, True),
        (
            16,
            5120,
            {"mma_tiler_mn": (16, 32), "load_path": "tma", "_tile_k_override": 1024},
            False,
        ),
    ],
)
def test_nvfp4_explicit_tile_override_infers_required_swap_ab(
    device: DeviceIdentity,
    m: int,
    n: int,
    overrides: dict,
    want_swap: bool,
) -> None:
    query = _fp4_query(m, n, 5120, overrides=overrides)
    cfg = _assert_tuning_contract(query, device)
    assert (cfg.tile_m, cfg.tile_n) == overrides["mma_tiler_mn"]
    assert cfg.swap_ab is want_swap


@pytest.mark.parametrize(
    ("m", "n", "k", "overrides", "want_tile_sm121"),
    [
        (64, 5121, 5120, {}, (128, 64)),
        (64, 5120, 5120, {"mma_tiler_mn": (64, 32)}, (64, 32)),
    ],
)
def test_sm121_nvfp4_swapped_contract_cuda_graph_parity(
    m: int,
    n: int,
    k: int,
    overrides: dict,
    want_tile_sm121: tuple[int, int],
) -> None:
    from .test_gemm_stack import _make_quantized_operand, nvfp4_gemm_reference

    device = require_b12x()
    torch.manual_seed(32300 + n)
    lhs, lhs_s = _make_quantized_operand((1, m, k), dtype=torch.bfloat16)
    rhs, rhs_s = _make_quantized_operand((1, n, k), dtype=torch.bfloat16)
    alpha = (1.0 / (lhs_s[0] * rhs_s[0])).view(1)
    out = torch.full((m, n, 1), float("nan"), device=device, dtype=torch.bfloat16)
    ws = torch.empty((0,), device=device, dtype=torch.float32)

    query = _fp4_query(m, n, k, overrides=overrides)
    plan = gemm.plan(query)
    with PreparationSession(device=device, autotune=False) as sess:
        sess.prepare(
            (
                plan.request(
                    name="nvfp4_swapped_contract",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(
                            lhs[0],
                            lhs[1],
                            rhs[0],
                            rhs[1],
                            alpha,
                            out,
                            ws,
                            torch.bfloat16,
                            None,
                        ),
                        owners=(lhs[0], lhs[1], rhs[0], rhs[1], alpha, out, ws),
                    ),
                ),
            )
        )
        cfg = plan.selection.config
        if torch.cuda.get_device_properties(device).multi_processor_count <= 64:
            assert (cfg.tile_m, cfg.tile_n) == want_tile_sm121
        assert cfg.swap_ab is True
        sess.freeze()

        gemm.mm(lhs, rhs, alpha=alpha, out=out, workspace=ws, plan=plan)
        torch.cuda.synchronize()
        out.fill_(float("nan"))

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gemm.mm(lhs, rhs, alpha=alpha, out=out, workspace=ws, plan=plan)
        graph.replay()
        torch.cuda.synchronize()
        graph.reset()

    oracle = nvfp4_gemm_reference(lhs, rhs, lhs_s, rhs_s, k=k, dtype=torch.bfloat16)[0]
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out[:, :, 0], oracle, rtol=0, atol=0)
