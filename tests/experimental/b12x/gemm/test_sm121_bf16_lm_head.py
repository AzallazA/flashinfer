"""SM121 (GB10) wide LM head default selection contracts and frozen CUDA-graph parity."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.gemm import bf16_gemv
from b12x.gemm.bf16_gemv._tuning import TUNING, GemvConfig, GemvQuery
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall
from b12x.testing.reference.helpers import require_b12x

SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")


def _lm_query(**changes) -> GemvQuery:
    base = GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=32,
        in_features=4096,
        out_features=32768,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        output_dtype="bfloat16",
        output_contiguous=True,
        output_aligned=True,
        bias_dtype=None,
        autotune_effort="default",
    )
    return replace(base, **changes)


def _assert_contract_invariants(
    query: GemvQuery, device: DeviceIdentity | None
) -> GemvConfig:
    cfg = TUNING.default_config(query, device)
    TUNING.validate_config(query, cfg, device)
    payload = TUNING.config_payload(cfg)
    TUNING.parameter_space(query, device).validate(payload)
    choices = [c for _, c in TUNING.choices(query, device)]
    assert cfg in choices
    off_cands = [
        c
        for _, c in TUNING.eligible_plan(
            replace(query, autotune_effort="off"), device
        ).candidates
    ]
    assert off_cands == [cfg]
    return cfg


def test_sm121_wide_lm_head_defaults_and_boundaries():
    for output_dtype in ("bfloat16", "float32"):
        for n in (32768, 43136, 151936, 248320):
            for k in (1024, 2048, 4096, 5120):
                for rows, expected_tile in (
                    (17, (48, 64, 128, 3, 2)),
                    (48, (48, 64, 128, 3, 2)),
                    (49, (64, 64, 128, 4, 2)),
                    (128, (64, 64, 128, 4, 2)),
                    (129, (128, 64, 128, 4, 2)),
                    (256, (128, 64, 128, 4, 2)),
                ):
                    q = _lm_query(
                        max_rows=rows,
                        out_features=n,
                        in_features=k,
                        output_dtype=output_dtype,
                    )
                    cfg_121 = _assert_contract_invariants(q, SM121)
                    assert cfg_121 == GemvConfig(
                        backend="prefill", prefill_tile=expected_tile
                    )
                    # SM121 keeps backend="torch" unpruned for autotuning.
                    choices_121 = {c for _, c in TUNING.choices(q, SM121)}
                    assert GemvConfig(backend="torch") in choices_121

    # Boundary exclusions stay on torch (or pre-existing defaults).
    for overrides in (
        {"max_rows": 16},
        {"max_rows": 257},
        {"max_rows": 512},
        {"out_features": 512},
        {"in_features": 512},
        {"in_features": 1088},  # K % 128 != 0 with weight >= 32 MiB
        {"bias_dtype": "bfloat16"},
    ):
        q = _lm_query(**overrides)
        cfg = _assert_contract_invariants(q, SM121)
        assert cfg == GemvConfig(backend="torch")

    # SM120 and device=None defaults are unchanged.
    q_m128 = _lm_query(max_rows=128, out_features=151936, in_features=4096)
    assert _assert_contract_invariants(q_m128, SM120) == GemvConfig(backend="torch")
    assert _assert_contract_invariants(q_m128, None) == GemvConfig(backend="torch")

    q_m48 = _lm_query(max_rows=48, out_features=43136, in_features=5120)
    assert _assert_contract_invariants(q_m48, SM120) == GemvConfig(
        backend="prefill", prefill_tile=(48, 64, 128, 3, 2)
    )
    assert _assert_contract_invariants(q_m48, None) == GemvConfig(backend="torch")


@pytest.mark.parametrize(
    "rows,n,k,out_dtype,expected_tile",
    [
        (24, 32768, 1024, torch.bfloat16, (48, 64, 128, 3, 2)),
        (64, 32768, 4096, torch.bfloat16, (64, 64, 128, 4, 2)),
        (160, 32768, 2048, torch.bfloat16, (128, 64, 128, 4, 2)),
        (32, 32768, 2048, torch.float32, (48, 64, 128, 3, 2)),
        (96, 32768, 2048, torch.float32, (64, 64, 128, 4, 2)),
    ],
)
def test_sm121_wide_lm_head_default_cuda_graph_parity(
    rows: int,
    n: int,
    k: int,
    out_dtype: torch.dtype,
    expected_tile: tuple[int, int, int, int, int],
):
    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121 default-path GPU parity test")
    torch.manual_seed(8100 + rows + n + k)
    x = torch.randn(rows, k, device=device, dtype=torch.bfloat16) * 0.25
    w = torch.randn(n, k, device=device, dtype=torch.bfloat16) * 0.25
    out = torch.full((rows, n), float("nan"), device=device, dtype=out_dtype)
    query = bf16_gemv.query_from_call(x, w, out=out)
    plan = bf16_gemv.plan(query)

    with PreparationSession(device=device, autotune=False, compile_workers=2) as sess:
        sess.prepare(
            (
                plan.request(
                    name="lm_head",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(x, w, out=out)
                    ),
                ),
            )
        )
        cfg = plan.selection.config
        assert cfg == GemvConfig(backend="prefill", prefill_tile=expected_tile)
        sess.freeze()

        graph = torch.cuda.CUDAGraph()
        with kernel_resolution_guard("sm121 wide lm head capture"):
            with torch.cuda.graph(graph):
                bf16_gemv.mm(x, w, out=out, plan=plan)
            try:
                for _ in range(3):
                    x.normal_(std=0.25)
                    out.fill_(float("nan"))
                    graph.replay()
                    torch.cuda.synchronize()
                    assert torch.isfinite(out).all()
                    ref = (x.float() @ w.float().T).to(out_dtype)
                    if out_dtype == torch.bfloat16:
                        torch.testing.assert_close(out, ref, rtol=1e-2, atol=2e-2)
                    else:
                        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-3)
            finally:
                graph.reset()
