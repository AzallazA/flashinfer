"""CPU contract tests for Prefill128x256 Stream-K lock-zeroing PDL wiring and workspace bounds."""

from __future__ import annotations

import inspect

import pytest


def test_prefill_128x256_streamk_lock_pdl_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    from b12x._lib.dense_gemm import _prefill_128x256 as p128
    from b12x._lib.dense_gemm import compile as dense_compile
    from b12x._lib.dense_gemm._prefill_128x256 import (
        STREAMK_LOCKS_BYTES,
        STREAMK_SLOT_BYTES,
        Prefill128x256Mxfp8Kernel,
        Prefill128x256SwiGLUQuantKernel,
        _zero_streamk_locks_kernel,
        split_streamk_workspace,
        streamk_rem_tiles,
        streamk_should_auto_enable,
    )

    zero_src = inspect.getsource(_zero_streamk_locks_kernel)
    assert "griddepcontrol_launch_dependents()" in zero_src
    assert "if cutlass.const_expr(use_pdl):" in zero_src

    for cls, kname in (
        (Prefill128x256Mxfp8Kernel, "kernel_v15"),
        (Prefill128x256SwiGLUQuantKernel, "kernel_swiglu"),
    ):
        call_src = inspect.getsource(cls.__call__)
        assert "use_pdl=self.use_pdl" in call_src
        k_src = inspect.getsource(getattr(cls, kname))
        assert "if cutlass.const_expr(self.use_pdl):" in k_src
        wait_idx = k_src.index("griddepcontrol_wait()")
        alpha_idx = k_src.index("alpha[0]")
        assert wait_idx < alpha_idx

    # Respect sm120_consumer_pdl_enabled(...) on both Prefill128x256 kernels and compile keys.
    monkeypatch.setattr(p128, "sm120_consumer_pdl_enabled", lambda *a, **k: True)
    monkeypatch.setattr(
        dense_compile, "sm120_consumer_pdl_enabled", lambda *a, **k: True
    )
    assert Prefill128x256Mxfp8Kernel(use_streamk=True).use_pdl is True
    assert Prefill128x256Mxfp8Kernel(use_streamk=False).use_pdl is False
    assert Prefill128x256SwiGLUQuantKernel(use_streamk=True).use_pdl is True
    key_pdl_on = dense_compile._Prefill128x256SwiGLUQuantLaunch(
        n_half=1024, k=5120, sm_count=188, use_streamk=True
    ).compile_key()

    monkeypatch.setattr(p128, "sm120_consumer_pdl_enabled", lambda *a, **k: False)
    monkeypatch.setattr(
        dense_compile, "sm120_consumer_pdl_enabled", lambda *a, **k: False
    )
    assert Prefill128x256Mxfp8Kernel(use_streamk=True).use_pdl is False
    assert Prefill128x256SwiGLUQuantKernel(use_streamk=True).use_pdl is False
    key_pdl_off = dense_compile._Prefill128x256SwiGLUQuantLaunch(
        n_half=1024, k=5120, sm_count=188, use_streamk=True
    ).compile_key()
    assert key_pdl_on != key_pdl_off

    # split_streamk_workspace must cap max_sk_slots by rem_tiles so sk_partials
    # can never alias sk_locks inside an oversized ScratchArena.
    oversized_ws = torch.empty(
        64 * STREAMK_SLOT_BYTES + STREAMK_LOCKS_BYTES, dtype=torch.uint8
    )
    sk_partials, sk_locks, max_sk_slots = split_streamk_workspace(oversized_ws, 16)
    assert sk_partials is not None and sk_locks is not None
    assert max_sk_slots == 16
    assert sk_partials.numel() * sk_partials.element_size() == 16 * STREAMK_SLOT_BYTES
    assert (
        sk_locks.data_ptr()
        == sk_partials.data_ptr() + max_sk_slots * STREAMK_SLOT_BYTES
    )

    # 168-tile 1-wave shape (M=3072, N=1792, K=5120) stays eligible for 1-wave SK.
    assert streamk_rem_tiles(3072, 1792, 1, 5120, 188) == 168
    assert streamk_should_auto_enable(3072, 1792, 1, 5120, 188) is True
