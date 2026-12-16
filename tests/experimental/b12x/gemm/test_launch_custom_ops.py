from __future__ import annotations

import os
from types import SimpleNamespace

from b12x.norm.mhc._preparation import _CONTROL_NAMES, _lower_native
from b12x.norm.mhc._tuning import MhcConfig, MhcQuery
from b12x.preparation.types import DeviceIdentity, FrozenMapping


def _lower_mhc_decode(
    *,
    num_tokens: int,
    hidden_size: int,
    compute_capability: tuple[int, int],
) -> object:
    controls = FrozenMapping(
        {
            name: os.environ[name]
            for name in _CONTROL_NAMES
            if name in os.environ and os.environ[name] != ""
        }
    )
    query = MhcQuery(
        operation="post_pre",
        max_tokens=num_tokens,
        hidden_size=hidden_size,
        split_k=16,
        dtype="bfloat16",
        has_norm_weight=True,
        has_fn_bf16=False,
        expanded_residual=False,
        lagged_mix=False,
        controls=controls,
    )
    sm_count = 48 if compute_capability == (12, 1) else 188
    device = SimpleNamespace(
        identity=DeviceIdentity(
            vendor="nvidia",
            compute_capability=compute_capability,
            sm_count=sm_count,
            product_name="test-gpu",
        )
    )
    config = MhcConfig(
        backend="native",
        projection_tile_m=16,
        projection_tile_n=8,
        projection_tile_k=256,
        projection_num_stages=1,
        projection_num_m_warps=1,
        projection_num_n_warps=1,
        projection_k_splits=1,
    )
    return _lower_native(query, config, device)


def test_mhc_decode_split_n_environment_override(monkeypatch) -> None:
    monkeypatch.setenv("B12X_MHC_DECODE_SPLITS", "4")
    monkeypatch.setenv("B12X_MHC_DECODE_TILE_N", "3")
    launch = _lower_mhc_decode(
        num_tokens=16,
        hidden_size=4096,
        compute_capability=(12, 1),
    )
    assert (launch.source_splits, launch.decode_tile_n) == (4, 3)


def test_mhc_sm121_decode_split_n_policy(monkeypatch) -> None:
    monkeypatch.delenv("B12X_MHC_DECODE_SPLITS", raising=False)
    monkeypatch.delenv("B12X_MHC_DECODE_TILE_N", raising=False)

    def select(num_tokens: int, hidden_size: int, compute_capability: tuple[int, int]):
        launch = _lower_mhc_decode(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            compute_capability=compute_capability,
        )
        return (launch.source_splits, launch.decode_tile_n)

    assert select(num_tokens=4, hidden_size=4096, compute_capability=(12, 1)) == (0, 0)
    assert select(num_tokens=8, hidden_size=4096, compute_capability=(12, 1)) == (4, 6)
    assert select(num_tokens=16, hidden_size=4096, compute_capability=(12, 1)) == (8, 6)
    assert select(num_tokens=16, hidden_size=4096, compute_capability=(12, 0)) == (0, 0)
    assert select(num_tokens=16, hidden_size=7168, compute_capability=(12, 1)) == (0, 0)


def test_mhc_decode_finalize_threads_environment_override(monkeypatch) -> None:
    monkeypatch.setenv("B12X_MHC_DECODE_FINALIZE_THREADS", "128")
    launch = _lower_mhc_decode(
        num_tokens=16,
        hidden_size=4096,
        compute_capability=(12, 1),
    )
    assert launch.finalize_threads == 128


def test_mhc_sm121_decode_finalize_policy(monkeypatch) -> None:
    monkeypatch.delenv("B12X_MHC_DECODE_FINALIZE_THREADS", raising=False)

    def select(num_tokens: int, hidden_size: int, compute_capability: tuple[int, int]):
        return _lower_mhc_decode(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            compute_capability=compute_capability,
        ).finalize_threads

    assert select(num_tokens=4, hidden_size=4096, compute_capability=(12, 1)) == 0
    assert select(num_tokens=8, hidden_size=4096, compute_capability=(12, 1)) == 512
    assert select(num_tokens=16, hidden_size=4096, compute_capability=(12, 1)) == 128
    assert select(num_tokens=16, hidden_size=4096, compute_capability=(12, 0)) == 0
    assert select(num_tokens=16, hidden_size=7168, compute_capability=(12, 1)) == 0


def test_mhc_sm121_decode_partial_group_policy(monkeypatch) -> None:
    monkeypatch.delenv("B12X_MHC_PARTIALS_PER_CTA", raising=False)

    def select(num_tokens: int, hidden_size: int, compute_capability: tuple[int, int]):
        return _lower_mhc_decode(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            compute_capability=compute_capability,
        ).partials_per_cta

    assert select(num_tokens=2, hidden_size=4096, compute_capability=(12, 1)) == 4
    assert select(num_tokens=4, hidden_size=4096, compute_capability=(12, 1)) == 9
    assert select(num_tokens=8, hidden_size=4096, compute_capability=(12, 1)) == 25
    assert select(num_tokens=16, hidden_size=4096, compute_capability=(12, 1)) == 25


def test_mhc_decode_partial_group_policy_preserves_sm120(monkeypatch) -> None:
    monkeypatch.delenv("B12X_MHC_PARTIALS_PER_CTA", raising=False)

    def select(num_tokens: int, hidden_size: int, compute_capability: tuple[int, int]):
        return _lower_mhc_decode(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            compute_capability=compute_capability,
        ).partials_per_cta

    assert select(num_tokens=16, hidden_size=4096, compute_capability=(12, 0)) == 4
    assert select(num_tokens=16, hidden_size=7168, compute_capability=(12, 1)) == 4


def test_mhc_decode_partial_group_environment_override(monkeypatch) -> None:
    monkeypatch.setenv("B12X_MHC_PARTIALS_PER_CTA", "7")
    launch = _lower_mhc_decode(
        num_tokens=16,
        hidden_size=4096,
        compute_capability=(12, 1),
    )
    assert launch.partials_per_cta == 7
