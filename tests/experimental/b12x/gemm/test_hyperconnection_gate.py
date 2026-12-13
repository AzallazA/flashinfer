"""Projection rounding, capacity, aliasing, and captured stream-gate execution."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.gemm import hyperconnection_gate as gate
from b12x.preparation import PreparationSession, PreparedCall
from b12x._lib.runtime_control import kernel_resolution_guard
from ..conftest import require_b12x


def operands(rows, hidden=2560, streams=4, rank=320, capacity=None):
    require_b12x()
    torch.manual_seed(2153)
    options = dict(device="cuda", dtype=torch.bfloat16)
    return (
        torch.randn(rows, rank, **options) * 0.125,
        torch.randn(streams * hidden, rank, **options) * 0.125,
        torch.randn(rows, streams * hidden, **options),
        torch.empty(rows, hidden, **options),
        torch.empty(capacity or rows, streams * hidden, **options),
    )


def prepared(session, tensors, config):
    x, w, v, out, workspace = tensors
    plan = gate.plan(
        gate.Query(
            max_rows=x.shape[0],
            hidden_size=out.shape[1],
            streams=v.shape[1] // out.shape[1],
            rank=x.shape[1],
        ),
        override=config,
    )
    session.prepare(
        (
            plan.request(
                name="gate",
                prepare_call=lambda state: PreparedCall(
                    run=lambda: state.run(x, w, v, out, workspace)
                ),
            ),
        )
    )
    return plan


@pytest.mark.parametrize(
    "shape",
    [
        (1, 17, 1, 32),
        (6, 33, 2, 48),
        (48, 64, 8, 32),
        (129, 2560, 4, 320),
        (4096, 2560, 4, 320),
    ],
)
def test_fused_projection_matches_bf16_rounding_and_stream_tails(shape):
    tensors = operands(*shape)
    x, w, v, out, workspace = tensors
    with PreparationSession(
        device="cuda", autotune=False, compile_workers=0
    ) as session:
        plan = prepared(session, tensors, gate.Config())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gate.run(x, w, v, out=out, workspace=workspace, plan=plan)
        for scale in (0.01, 0.125, 1, 4):
            x.normal_(std=scale)
            v.normal_(std=scale)
            v[0].zero_()
            reference = gate.reference(x, w, v, streams=shape[2])
            out.fill_(float("nan"))
            workspace.fill_(float("nan"))
            before = torch.cuda.memory_allocated()
            with kernel_resolution_guard("captured hyperconnection gate"):
                graph.replay()
                torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() == before
            torch.testing.assert_close(out, reference, rtol=0.008, atol=0.002)
            assert not out[0].count_nonzero()


@pytest.mark.parametrize("implementation", ["torch", "mma", "simt", "tc"])
def test_existing_projection_paths_reuse_the_same_contract(implementation):
    tensors = operands(6)
    x, w, v, out, workspace = tensors
    with PreparationSession(
        device="cuda", autotune=False, compile_workers=0
    ) as session:
        plan = prepared(session, tensors, gate.Config(implementation=implementation))
        torch.testing.assert_close(
            out, gate.reference(x, w, v, streams=4), rtol=0.008, atol=0.002
        )
        assert plan.selection.config.implementation == implementation


def test_live_prefix_reuses_compiled_program_and_preserves_workspace_tail():
    x, w, v, out, workspace = tensors = operands(17, capacity=32)
    with PreparationSession(
        device="cuda", autotune=False, compile_workers=0
    ) as session:
        plan = prepared(session, tensors, gate.Config())
        for rows in (1, 6, 0, 17, 3):
            workspace.fill_(19)
            with kernel_resolution_guard("live gate prefix"):
                gate.run(
                    x[:rows],
                    w,
                    v[:rows],
                    out=out[:rows],
                    workspace=workspace,
                    plan=plan,
                )
            torch.testing.assert_close(
                out[:rows],
                gate.reference(x[:rows], w, v[:rows], streams=4),
                rtol=0.008,
                atol=0.002,
            )
            assert torch.all(workspace == 19)


def test_gate_rejects_aliases_and_mismatched_geometry():
    x, w, v, out, workspace = tensors = operands(6)
    with PreparationSession(
        device="cuda", autotune=False, compile_workers=0
    ) as session:
        plan = prepared(session, tensors, gate.Config())
        with pytest.raises(ValueError, match="overlap"):
            gate.run(x, w, v, out=out, workspace=v, plan=plan)
        with pytest.raises(ValueError, match="prepared shapes"):
            gate.run(x[:, :16], w, v, out=out, workspace=workspace, plan=plan)
        with pytest.raises(ValueError, match="workspace"):
            gate.run(x, w, v, out=out, workspace=workspace[:3], plan=plan)


def test_complete_gate_tuning_includes_fusion_and_eligible_projection_plans():
    from b12x.gemm.hyperconnection_gate._tuning import TUNING

    query = gate.Query(max_rows=6, hidden_size=2560, streams=4, rank=320)
    choices = tuple(TUNING.parameter_space(query, None).configurations())
    assert {c["implementation"] for c in choices} == {
        "fused",
        "simt",
        "mma",
        "tc",
        "torch",
    }
    for choice in choices:
        TUNING.validate_config(query, gate.Config(**dict(choice)), None)
    with pytest.raises(ValueError, match="streams"):
        TUNING.validate_query(replace(query, streams=3), None)
    with pytest.raises(ValueError, match="multiple of 16"):
        TUNING.validate_query(replace(query, rank=17), None)
    for field, value in (("hidden_size", 65537), ("max_rows", 2**31), ("rank", 2**31)):
        with pytest.raises(ValueError, match="supported indexing"):
            TUNING.validate_query(replace(query, **{field: value}), None)


def test_other_architectures_retain_existing_projection_candidates():
    from b12x.gemm.hyperconnection_gate._tuning import TUNING

    device = SimpleNamespace(compute_capability=(10, 3))
    query = gate.Query(max_rows=6, hidden_size=2560, streams=4, rank=320)
    choices = tuple(TUNING.parameter_space(query, device).configurations())
    assert {c["implementation"] for c in choices} == {"simt", "mma", "tc", "torch"}
    assert TUNING.default_config(query, device).implementation != "fused"
    with pytest.raises(ValueError, match="SM120 or SM121"):
        TUNING.validate_config(query, gate.Config(), device)


def test_custom_op_survives_fullgraph_compilation():
    x, w, v, out, workspace = tensors = operands(6)
    with PreparationSession(
        device="cuda", autotune=False, compile_workers=0
    ) as session:
        plan = prepared(session, tensors, gate.Config())

        def run(x, v):
            return gate.run(x, w, v, out=out, workspace=workspace, plan=plan)

        compiled = torch.compile(run, fullgraph=True)
        for _ in range(2):
            x.normal_(std=0.125)
            v.normal_()
            torch.testing.assert_close(
                compiled(x, v),
                gate.reference(x, w, v, streams=4),
                rtol=0.008,
                atol=0.002,
            )


@pytest.mark.parametrize("implementation", ["fused", "simt"])
def test_compilation_does_not_copy_logit_workspace_capacity(implementation):
    tensors = operands(6, capacity=4096)
    x, w, v, out, workspace = tensors
    with PreparationSession(
        device="cuda", autotune=False, compile_workers=0
    ) as session:
        plan = prepared(session, tensors, gate.Config(implementation=implementation))

        def run(x, v):
            return gate.run(x, w, v, out=out, workspace=workspace, plan=plan)

        compiled = torch.compile(run, fullgraph=True)
        compiled(x, v)
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as profiler:
            compiled(x, v)
            torch.cuda.synchronize()
        kernels = [
            event.name
            for event in profiler.events()
            if event.device_type == torch.autograd.DeviceType.CUDA
        ]
        assert len(kernels) == (1 if implementation == "fused" else 2), kernels
        if implementation == "fused":
            assert "projection_gate" in kernels[0]


@pytest.mark.parametrize(
    ("query", "expected_cfg"),
    [
        # Decode M=1..2, rank 96..176 (M=1) / 128..176 (M=2), S>=2, S*H>=4096 -> SIMT r=2
        (
            gate.Query(max_rows=1, hidden_size=2560, streams=4, rank=96),
            gate.Config(
                implementation="simt",
                rows_per_tile=2,
                block_threads=128,
                gate_block=256,
            ),
        ),
        (
            gate.Query(max_rows=1, hidden_size=4096, streams=4, rank=128),
            gate.Config(
                implementation="simt",
                rows_per_tile=2,
                block_threads=128,
                gate_block=256,
            ),
        ),
        (
            gate.Query(max_rows=1, hidden_size=2048, streams=2, rank=128),
            gate.Config(
                implementation="simt",
                rows_per_tile=2,
                block_threads=128,
                gate_block=256,
            ),
        ),
        (
            gate.Query(max_rows=2, hidden_size=4096, streams=4, rank=128),
            gate.Config(
                implementation="simt",
                rows_per_tile=2,
                block_threads=128,
                gate_block=256,
            ),
        ),
        (
            gate.Query(max_rows=2, hidden_size=4096, streams=2, rank=128),
            gate.Config(
                implementation="simt",
                rows_per_tile=2,
                block_threads=128,
                gate_block=256,
            ),
        ),
        # Decode M=1..4, high-rank >= 192 -> SIMT r=4 (S>=4 S*H>=4096, or S=2 M<=2 S*H>=4096 / M<=4 S*H>=8192)
        (
            gate.Query(max_rows=1, hidden_size=2560, streams=4, rank=320),
            gate.Config(
                implementation="simt",
                rows_per_tile=4,
                block_threads=128,
                gate_block=256,
            ),
        ),
        (
            gate.Query(max_rows=1, hidden_size=4096, streams=2, rank=256),
            gate.Config(
                implementation="simt",
                rows_per_tile=4,
                block_threads=128,
                gate_block=256,
            ),
        ),
        (
            gate.Query(max_rows=2, hidden_size=2560, streams=8, rank=320),
            gate.Config(
                implementation="simt",
                rows_per_tile=4,
                block_threads=128,
                gate_block=256,
            ),
        ),
        (
            gate.Query(max_rows=4, hidden_size=2560, streams=4, rank=192),
            gate.Config(
                implementation="simt",
                rows_per_tile=4,
                block_threads=128,
                gate_block=256,
            ),
        ),
        (
            gate.Query(max_rows=4, hidden_size=4096, streams=2, rank=256),
            gate.Config(
                implementation="simt",
                rows_per_tile=4,
                block_threads=128,
                gate_block=256,
            ),
        ),
        # Small-M low-rank multi-stream decode (M<=4, S>=4, H>=512, R<=64) -> fused 16x16x64 st=2
        (
            gate.Query(max_rows=1, hidden_size=512, streams=4, rank=32),
            gate.Config(tile_m=16, tile_h=16, tile_k=64, num_stages=2),
        ),
        (
            gate.Query(max_rows=1, hidden_size=4096, streams=4, rank=16),
            gate.Config(tile_m=16, tile_h=16, tile_k=64, num_stages=2),
        ),
        (
            gate.Query(max_rows=1, hidden_size=2560, streams=4, rank=64),
            gate.Config(tile_m=16, tile_h=16, tile_k=64, num_stages=2),
        ),
        (
            gate.Query(max_rows=1, hidden_size=2048, streams=8, rank=32),
            gate.Config(tile_m=16, tile_h=16, tile_k=64, num_stages=2),
        ),
        (
            gate.Query(max_rows=4, hidden_size=4096, streams=4, rank=32),
            gate.Config(tile_m=16, tile_h=16, tile_k=64, num_stages=2),
        ),
        # M=8..64 wide high-rank (S>=4, S*H>=16384, R>=192, R%32==0) -> TC GEMV + gate mean
        (
            gate.Query(max_rows=8, hidden_size=4096, streams=4, rank=192),
            gate.Config(implementation="tc", gate_block=256),
        ),
        (
            gate.Query(max_rows=8, hidden_size=7168, streams=4, rank=256),
            gate.Config(implementation="tc", gate_block=256),
        ),
        (
            gate.Query(max_rows=16, hidden_size=2048, streams=8, rank=256),
            gate.Config(implementation="tc", gate_block=256),
        ),
        (
            gate.Query(max_rows=32, hidden_size=5120, streams=4, rank=256),
            gate.Config(implementation="tc", gate_block=256),
        ),
        (
            gate.Query(max_rows=64, hidden_size=4096, streams=4, rank=320),
            gate.Config(implementation="tc", gate_block=256),
        ),
        # Large-M high-rank S<=2 prefill (M>=512, H>=1024, R>=256) -> fused 64x64x32 st=3
        (
            gate.Query(max_rows=512, hidden_size=4096, streams=1, rank=256),
            gate.Config(tile_m=64, tile_h=64, tile_k=32, num_stages=3),
        ),
        (
            gate.Query(max_rows=512, hidden_size=2048, streams=2, rank=256),
            gate.Config(tile_m=64, tile_h=64, tile_k=32, num_stages=3),
        ),
        (
            gate.Query(max_rows=1024, hidden_size=1024, streams=2, rank=256),
            gate.Config(tile_m=64, tile_h=64, tile_k=32, num_stages=3),
        ),
        (
            gate.Query(max_rows=1024, hidden_size=2560, streams=2, rank=320),
            gate.Config(tile_m=64, tile_h=64, tile_k=32, num_stages=3),
        ),
        (
            gate.Query(max_rows=2048, hidden_size=4096, streams=2, rank=256),
            gate.Config(tile_m=64, tile_h=64, tile_k=32, num_stages=3),
        ),
        # Large-M high-rank S==4 prefill (M>=1024 or M>=512 & S*H>=16384) -> fused 64x32x32 st=3
        (
            gate.Query(max_rows=512, hidden_size=4096, streams=4, rank=256),
            gate.Config(tile_m=64, tile_h=32, tile_k=32, num_stages=3),
        ),
        (
            gate.Query(max_rows=1024, hidden_size=2560, streams=4, rank=256),
            gate.Config(tile_m=64, tile_h=32, tile_k=32, num_stages=3),
        ),
        (
            gate.Query(max_rows=2048, hidden_size=2560, streams=4, rank=320),
            gate.Config(tile_m=64, tile_h=32, tile_k=32, num_stages=3),
        ),
        (
            gate.Query(max_rows=1024, hidden_size=512, streams=2, rank=256),
            gate.Config(tile_m=64, tile_h=32, tile_k=32, num_stages=3),
        ),
        # Large-M mid-rank prefill (M>=1024, S<=4, H>=2048, 128<=R<256) -> fused 32x64x32 st=2
        (
            gate.Query(max_rows=1024, hidden_size=2048, streams=4, rank=128),
            gate.Config(tile_m=32, tile_h=64, tile_k=32, num_stages=2),
        ),
        (
            gate.Query(max_rows=1024, hidden_size=2560, streams=4, rank=128),
            gate.Config(tile_m=32, tile_h=64, tile_k=32, num_stages=2),
        ),
        (
            gate.Query(max_rows=1024, hidden_size=4096, streams=4, rank=224),
            gate.Config(tile_m=32, tile_h=64, tile_k=32, num_stages=2),
        ),
        (
            gate.Query(max_rows=2048, hidden_size=4096, streams=4, rank=128),
            gate.Config(tile_m=32, tile_h=64, tile_k=32, num_stages=2),
        ),
        # Unchanged boundaries retain fused 32x32x64 st=3
        (gate.Query(max_rows=1, hidden_size=256, streams=4, rank=32), gate.Config()),
        (gate.Query(max_rows=1, hidden_size=4096, streams=2, rank=64), gate.Config()),
        (gate.Query(max_rows=1, hidden_size=512, streams=4, rank=320), gate.Config()),
        (gate.Query(max_rows=4, hidden_size=2048, streams=2, rank=256), gate.Config()),
        (gate.Query(max_rows=4, hidden_size=2560, streams=4, rank=128), gate.Config()),
        (gate.Query(max_rows=8, hidden_size=2560, streams=4, rank=320), gate.Config()),
        (gate.Query(max_rows=8, hidden_size=4096, streams=4, rank=208), gate.Config()),
        (
            gate.Query(max_rows=128, hidden_size=4096, streams=4, rank=256),
            gate.Config(),
        ),
        (
            gate.Query(max_rows=512, hidden_size=2560, streams=4, rank=320),
            gate.Config(),
        ),
        (
            gate.Query(max_rows=1024, hidden_size=2560, streams=8, rank=320),
            gate.Config(),
        ),
        (
            gate.Query(max_rows=1024, hidden_size=1024, streams=4, rank=128),
            gate.Config(),
        ),
        (
            gate.Query(max_rows=1024, hidden_size=4096, streams=4, rank=64),
            gate.Config(),
        ),
    ],
)
def test_sm121_default_config_tunes_decode_and_prefill_and_preserves_non_sm121(
    query, expected_cfg
):
    from b12x.gemm.hyperconnection_gate._tuning import Config, TUNING
    from b12x.preparation import DeviceIdentity

    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    rtx_5090 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090")
    sm103 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA SM103")
    sm89 = DeviceIdentity("nvidia", (8, 9), 128, "NVIDIA SM89")

    cfg = TUNING.default_config(query, gb10)
    assert cfg == expected_cfg
    TUNING.validate_config(query, cfg, gb10)
    plan = TUNING.eligible_plan(query, gb10)
    choice_cfgs = {c for _, c in plan.candidates}
    assert cfg in choice_cfgs
    assert Config() in choice_cfgs

    for other in (rtx_5090, None):
        assert TUNING.default_config(query, other) == Config()
    for non_fused in (sm103, sm89):
        other_cfg = TUNING.default_config(query, non_fused)
        assert other_cfg.implementation != "fused"
        TUNING.validate_config(query, other_cfg, non_fused)


def test_sm121_hyperconnection_gate_tuning_fuzz_and_defensive_sm_count():
    from b12x.gemm.hyperconnection_gate._tuning import Config, TUNING
    from b12x.preparation import DeviceIdentity

    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    rtx_5090 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090")
    bad_sm = SimpleNamespace(compute_capability=(12, 1), sm_count=None)

    for max_rows in (1, 2, 3, 4, 8, 16, 32, 64, 128, 512, 1024, 2048):
        for hidden_size in (256, 512, 1024, 2048, 2560, 4096, 7168):
            for streams in (1, 2, 4, 8):
                for rank in (16, 32, 64, 96, 128, 176, 192, 208, 256, 320):
                    q = gate.Query(
                        max_rows=max_rows,
                        hidden_size=hidden_size,
                        streams=streams,
                        rank=rank,
                    )
                    cfg = TUNING.default_config(q, gb10)
                    TUNING.validate_config(q, cfg, gb10)
                    assert cfg in {c for _, c in TUNING.choices(q, gb10)}
                    assert TUNING.default_config(q, bad_sm) == Config()
                    assert TUNING.default_config(q, rtx_5090) == Config()
                    assert TUNING.default_config(q, None) == Config()


@pytest.mark.parametrize(
    ("rows", "hidden", "streams", "rank", "expected_cfg", "legacy_cfg"),
    [
        (
            1,
            4096,
            4,
            128,
            gate.Config(
                implementation="simt",
                rows_per_tile=2,
                block_threads=128,
                gate_block=256,
            ),
            gate.Config(
                implementation="simt",
                rows_per_tile=4,
                block_threads=128,
                gate_block=256,
            ),
        ),
        (
            1,
            4096,
            2,
            256,
            gate.Config(
                implementation="simt",
                rows_per_tile=4,
                block_threads=128,
                gate_block=256,
            ),
            gate.Config(),
        ),
        (
            2,
            4096,
            4,
            128,
            gate.Config(
                implementation="simt",
                rows_per_tile=2,
                block_threads=128,
                gate_block=256,
            ),
            gate.Config(),
        ),
        (
            1,
            4096,
            4,
            32,
            gate.Config(tile_m=16, tile_h=16, tile_k=64, num_stages=2),
            gate.Config(),
        ),
        (
            16,
            4096,
            4,
            256,
            gate.Config(implementation="tc", gate_block=256),
            gate.Config(),
        ),
        (
            512,
            4096,
            4,
            256,
            gate.Config(tile_m=64, tile_h=32, tile_k=32, num_stages=3),
            gate.Config(),
        ),
        (
            1024,
            4096,
            2,
            256,
            gate.Config(tile_m=64, tile_h=64, tile_k=32, num_stages=3),
            gate.Config(tile_m=64, tile_h=32, tile_k=32, num_stages=3),
        ),
        (
            1024,
            4096,
            4,
            128,
            gate.Config(tile_m=32, tile_h=64, tile_k=32, num_stages=2),
            gate.Config(),
        ),
    ],
)
def test_sm121_promoted_defaults_match_reference_and_mutated_replay(
    rows, hidden, streams, rank, expected_cfg, legacy_cfg
):
    device = require_b12x()
    is_sm121 = torch.cuda.get_device_capability(device) == (12, 1)
    torch.manual_seed(20261213 + rows + hidden + streams + rank)
    x = torch.randn((rows, rank), dtype=torch.bfloat16, device=device) * 0.125
    w = (
        torch.randn((streams * hidden, rank), dtype=torch.bfloat16, device=device)
        * 0.125
    )
    v = torch.randn((rows, streams * hidden), dtype=torch.bfloat16, device=device)
    x2 = torch.randn((rows, rank), dtype=torch.bfloat16, device=device) * 0.125
    w2 = (
        torch.randn((streams * hidden, rank), dtype=torch.bfloat16, device=device)
        * 0.125
    )
    v2 = torch.randn((rows, streams * hidden), dtype=torch.bfloat16, device=device)
    out = torch.full((rows, hidden), float("nan"), dtype=torch.bfloat16, device=device)
    out_legacy = torch.full(
        (rows, hidden), float("nan"), dtype=torch.bfloat16, device=device
    )
    workspace = torch.full(
        (rows, streams * hidden), float("nan"), dtype=torch.bfloat16, device=device
    )
    workspace_legacy = torch.full(
        (rows, streams * hidden), float("nan"), dtype=torch.bfloat16, device=device
    )
    query = gate.Query(max_rows=rows, hidden_size=hidden, streams=streams, rank=rank)
    plan_default = gate.plan(query, override=None if is_sm121 else expected_cfg)
    plan_legacy = gate.plan(query, override=legacy_cfg)
    with PreparationSession(
        device=device, autotune=False, compile_workers=4
    ) as session:
        captured = {}

        def prep_def(state):
            captured["def"] = lambda: state.run(x, w, v, out, workspace)
            return PreparedCall(run=captured["def"])

        def prep_leg(state):
            captured["leg"] = lambda: state.run(x, w, v, out_legacy, workspace_legacy)
            return PreparedCall(run=captured["leg"])

        with session.prepare(
            (
                plan_default.request(name="hc_def", prepare_call=prep_def),
                plan_legacy.request(name="hc_leg", prepare_call=prep_leg),
            )
        ):
            if is_sm121:
                assert plan_default.selection.config == expected_cfg
            assert plan_legacy.selection.config == legacy_cfg
            session.freeze()
            g_def = torch.cuda.CUDAGraph()
            g_leg = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(g_def):
                    captured["def"]()
                with torch.cuda.graph(g_leg):
                    captured["leg"]()

                out.fill_(float("nan"))
                out_legacy.fill_(float("nan"))
                workspace.fill_(float("nan"))
                workspace_legacy.fill_(float("nan"))
                g_def.replay()
                g_leg.replay()
                torch.cuda.synchronize(device)
                assert torch.isfinite(out).all()
                torch.testing.assert_close(
                    out,
                    gate.reference(x, w, v, streams=streams),
                    rtol=0.008,
                    atol=0.002,
                )
                torch.testing.assert_close(out, out_legacy, rtol=0.008, atol=0.002)

                # Mutate inputs in place and replay the frozen graphs.
                x.copy_(x2)
                w.copy_(w2)
                v.copy_(v2)
                out.fill_(float("nan"))
                out_legacy.fill_(float("nan"))
                workspace.fill_(float("nan"))
                workspace_legacy.fill_(float("nan"))
                g_def.replay()
                g_leg.replay()
                torch.cuda.synchronize(device)
                assert torch.isfinite(out).all()
                torch.testing.assert_close(
                    out,
                    gate.reference(x, w, v, streams=streams),
                    rtol=0.008,
                    atol=0.002,
                )
                torch.testing.assert_close(out, out_legacy, rtol=0.008, atol=0.002)
            finally:
                g_def.reset()
                g_leg.reset()
