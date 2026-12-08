"""Check peer staging arithmetic without importing CUDA or compiling kernels.

The arithmetic coverage includes wider rank counts; GPU synchronization and
native replay require separate multi-GPU tests.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest


_KERNEL = (
    Path(__file__).resolve().parents[4]
    / "flashinfer/experimental/b12x/comm/pcie/_dcp_a2a_cute.py"
)


def _staging_expressions():
    tree = ast.parse(_KERNEL.read_text())
    launch = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "_AllGatherHeadsLaunch"
    )
    push_fn = next(
        node
        for node in launch.body
        if isinstance(node, ast.FunctionDef) and node.name == "_gather_push_generic"
    )
    expressions = [
        node.value
        for node in ast.walk(push_fn)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "staged_pack"
            for target in node.targets
        )
    ]
    incoming_exprs = [
        node.value
        for node in ast.walk(push_fn)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "incoming"
            for target in node.targets
        )
    ]
    assert len(expressions) == 2
    assert len(incoming_exprs) == 1
    return (
        compile(ast.Expression(expressions[0]), str(_KERNEL), "eval"),
        compile(ast.Expression(incoming_exprs[0]), str(_KERNEL), "eval"),
        compile(ast.Expression(expressions[1]), str(_KERNEL), "eval"),
    )


@pytest.mark.parametrize("world", (2, 3, 4, 8, 9, 10, 12, 16))
def test_push_staging_addresses_match_rank_order_and_capacity(world):
    write, incoming_expr, read = _staging_expressions()
    for batches in (1, 2, 13, 24, 32, 40, 49, 64, 192):
        for local_packs in (4, 8, 24, 32, 33, 72, 1560, 4040):
            for receiver in range(world):
                sources = [rank for rank in range(world) if rank != receiver]
                for slot, source in enumerate(sources):
                    for batch in sorted({0, batches - 1}):
                        for pack in sorted(
                            {
                                0,
                                local_packs - 1,
                                min(31, local_packs - 1),
                                min(32, local_packs - 1),
                            }
                        ):
                            common = dict(
                                Int64=int,
                                batch_index=batch,
                                peers=world - 1,
                                local_packs=local_packs,
                                pack=pack,
                            )
                            written = eval(
                                write,
                                {},
                                dict(
                                    common,
                                    self=SimpleNamespace(_rank=source),
                                    peer=receiver,
                                ),
                            )
                            recv_env = dict(
                                common,
                                self=SimpleNamespace(_rank=receiver),
                                source=source,
                            )
                            recv_env["incoming"] = eval(incoming_expr, {}, recv_env)
                            consumed = eval(read, {}, recv_env)
                            expected = (batch * (world - 1) + slot) * local_packs + pack
                            assert written == consumed == expected
                            assert 0 <= written < batches * (world - 1) * local_packs
                            # The caller's allocation covers every rank, including self.
                            assert (
                                batches * (world - 1) * local_packs
                                < batches * world * local_packs
                            )
                            if world == 2:
                                assert written == batch * local_packs + pack


def test_compile_dcp_surface_context_key_and_capture_pinning(monkeypatch):
    from b12x.comm.pcie import _dcp_a2a_cute as cute
    from b12x.comm.pcie import _dcp_preparation as dcp_prep

    monkeypatch.delenv("B12X_PCIE_DCP_GATHER_PULL", raising=False)
    monkeypatch.delenv("B12X_PCIE_DCP_GATHER_PULL_MIN_BYTES", raising=False)
    # Wave 31.5 preserves TP=3 gather_pull default True.
    assert cute._gather_pull_enabled(3) is True
    assert cute._gather_pull_enabled(2) is False
    assert cute._gather_pull_enabled(4) is False

    # Explicit gather_pull in PcieQuery.call pins both compile_dcp_surface cache key
    # and is_all_gather_heads_prepared, independent of later os.environ mutations.
    payload_pull = (
        ("surface", "DcpAllToAll.all_gather_heads"),
        ("world_size", 3),
        ("call", (("threads", 256), ("gather_pull", True))),
    )
    payload_push = (
        ("surface", "DcpAllToAll.all_gather_heads"),
        ("world_size", 3),
        ("call", (("threads", 256), ("gather_pull", False))),
    )
    payload_unpinned = (
        ("surface", "DcpAllToAll.all_gather_heads"),
        ("world_size", 3),
        ("call", (("threads", 256),)),
    )

    monkeypatch.setenv("B12X_PCIE_DCP_GATHER_PULL", "0")
    assert dcp_prep._compile_dcp_surface_context_key(payload_pull, 0) == (True, 4096)
    assert dcp_prep._compile_dcp_surface_context_key(payload_push, 0) == (False, 0)
    assert dcp_prep._compile_dcp_surface_context_key(payload_unpinned, 0) == (False, 0)

    monkeypatch.setenv("B12X_PCIE_DCP_GATHER_PULL", "1")
    assert dcp_prep._compile_dcp_surface_context_key(payload_unpinned, 0) == (
        True,
        4096,
    )

    # Explicit gather_pull passed to is_all_gather_heads_prepared does not re-read env.
    key = cute._gather_launcher_key(3, 0, 256, True, has_gate=False, gather_pull=True)
    monkeypatch.setattr(cute, "_PREPARED_GATHER_LAUNCHERS", {key})
    monkeypatch.setenv("B12X_PCIE_DCP_GATHER_PULL", "0")
    assert cute.is_all_gather_heads_prepared(3, 0, 256, True, gather_pull=True) is True
    assert (
        cute.is_all_gather_heads_prepared(3, 0, 256, True, gather_pull=False) is False
    )
