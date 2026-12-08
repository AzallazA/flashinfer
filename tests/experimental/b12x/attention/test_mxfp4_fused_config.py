"""Typed constructor choices and their explicit compilation facts."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from b12x.attention.dsa_indexer._mxfp4_tuning import FusedMXFP4Config, default_ctas
from b12x.attention.dsa_indexer.fused_indexer import DSAFusedIndexerKernel
from b12x.preparation import FrozenMapping


@pytest.mark.parametrize("keyword", ["request_ids", "query_start_loc"])
@pytest.mark.parametrize("cache_format", ["fp8", "mxfp4"])
def test_public_bind_request_metadata(keyword, cache_format, monkeypatch):
    from b12x.attention.dsa_indexer import api

    tensor = torch.zeros(1, dtype=torch.int32)
    metadata = torch.tensor([0, 1], dtype=torch.int32)
    plan = Mock(spec=api.Plan)
    state = Mock(spec=api.MXFP4PreparedState) if cache_format == "mxfp4" else Mock()
    monkeypatch.setattr(api, "require_prepared", Mock(return_value=state))

    args = dict(
        scratch=tensor,
        query_weights=tensor,
        index_k_cache=tensor,
        page_table=tensor,
        cache_lengths=tensor,
        active_width=tensor,
        output_indices=tensor,
    )
    if cache_format == "fp8":
        with pytest.raises(ValueError, match="request grouping metadata requires"):
            api.bind(plan, q_fp8=tensor, **args, **{keyword: metadata})
        state.bind.assert_not_called()
    else:
        binding = api.bind(
            plan, q_mxfp4=tensor, q_scales=tensor, **args, **{keyword: metadata}
        )
        assert state.bind.call_args.kwargs[keyword] is metadata
        assert binding.runtime is state.bind.return_value


def test_config_codec_preserves_each_concrete_choice():
    config = FusedMXFP4Config(
        ctas_per_row=8,
        tile_schedule="cyclic",
        grid_layout="slice_major",
        state_reset_pdl=True,
        mxfp4_warp_weights=True,
        mxfp4_aligned_q=True,
        mxfp4_query_offset_mode=2,
        mxfp4_unsigned_candidate_pages=True,
        mxfp4_merge_bits=16,
        mxfp4_histogram_count_bits=32,
        mxfp4_threads=512,
        mxfp4_score_passes=4,
        mxfp4_coop_residency=2,
        mxfp4_compact_shared=True,
    )
    assert FusedMXFP4Config.from_config(FrozenMapping(config.to_dict())) == config
    with pytest.raises(ValueError, match="fields"):
        FusedMXFP4Config.from_config({**config.to_dict(), "unknown": True})


@pytest.mark.parametrize(
    "field,value",
    (
        ("ctas_per_row", False),
        ("grid_layout", "unknown"),
        ("tile_schedule", "unknown"),
        ("ordered_output", 1),
        ("mxfp4_query_offset_mode", True),
        ("mxfp4_merge_bits", 12),
    ),
)
def test_invalid_constructor_choices_are_rejected(field, value):
    with pytest.raises((TypeError, ValueError)):
        FusedMXFP4Config(**{**dict(ctas_per_row=1), field: value})


def test_constructor_facts_include_resolved_geometry_and_load_policy():
    base = FusedMXFP4Config(ctas_per_row=2)
    values = []
    for config in (
        base,
        replace(base, mxfp4_warp_weights=True),
        replace(base, grid_layout="slice_major"),
        replace(
            base, mxfp4_threads=512, mxfp4_score_passes=4, mxfp4_compact_shared=True
        ),
        replace(
            base,
            mxfp4_partition_count=4,
            mxfp4_score_batch_tiles=2,
            mxfp4_cutoff_strategy="shared_compact",
        ),
    ):
        kernel = DSAFusedIndexerKernel(
            num_heads_static=32,
            topk=512,
            num_sms=188,
            max_seq_capacity=32768,
            mxfp4=True,
            page_size=128,
            score_width=32768,
            **config.constructor_options(),
        )
        facts = dict(kernel.constructor_config)
        for name, value in config.constructor_options().items():
            assert facts[name] == value
        values.append(kernel.constructor_config)
    assert len(set(values)) == 5


def test_wave_backup_preserves_four_and_eight_tile_partitions():
    assert default_ctas(64, 32768, 188) == 8
    assert default_ctas(128, 32768, 188) == 16
    assert default_ctas(128, 16384, 188) == 4


@pytest.mark.parametrize("pt_rows,uses_multiquery", [(1, False), (2, True), (8, False)])
def test_speculative_decode_multiquery_requires_compact_request_rows(
    pt_rows, uses_multiquery
):
    from b12x.attention.dsa_indexer._mxfp4_preparation import _multiquery_dense_spec
    from b12x.attention.dsa_indexer._tuning import TUNING

    device = SimpleNamespace(sm_count=188)
    query = SimpleNamespace(
        max_q_rows=8,
        max_page_table_width=512,
        page_size=128,
        num_q_heads=64,
        cache_format="mxfp4",
        candidate_topk_blocks=0,
        max_candidates=0,
        operands=FrozenMapping({"page_table": {"shape": (pt_rows, 512)}}),
    )
    config = TUNING.default_config(query, device)
    spec = _multiquery_dense_spec(query, config, SimpleNamespace(identity=device))
    assert (spec is not None) is uses_multiquery


@pytest.mark.parametrize("page_columns", [448, 896])
def test_dense_multiquery_splits_2048_rows_across_two_ctas(page_columns):
    from b12x.attention.dsa_indexer._mxfp4_preparation import _multiquery_dense_spec
    from b12x.attention.dsa_indexer._tuning import TUNING

    device = SimpleNamespace(sm_count=188)
    query = SimpleNamespace(
        max_q_rows=2048,
        max_page_table_width=page_columns,
        page_size=128,
        num_q_heads=32,
        cache_format="mxfp4",
        candidate_topk_blocks=0,
        max_candidates=0,
        operands=FrozenMapping({"page_table": {"shape": (4, page_columns)}}),
    )
    config = TUNING.default_config(query, device)
    assert _multiquery_dense_spec(query, config, SimpleNamespace(identity=device)) == (
        11,
        1,
    )


def test_dense_multiquery_search_retains_four_ctas_at_512_rows():
    from b12x.attention.dsa_indexer._tuning import TUNING

    device = SimpleNamespace(sm_count=188)
    query = SimpleNamespace(
        max_q_rows=512,
        max_page_table_width=128,
        page_size=128,
        num_q_heads=32,
        cache_format="mxfp4",
        candidate_topk_blocks=0,
        max_candidates=0,
        operands=FrozenMapping({"page_table": {"shape": (4, 128)}}),
        autotune_effort="default",
    )
    space = TUNING.parameters(query, device)
    fused = next(knob for knob in space.knobs if knob.name == "mxfp4")
    assert {choice["ctas_per_row"] for choice in fused.values} == {1, 4}


def test_pinned_cta_backup_resolves_state_for_the_same_geometry():
    from types import SimpleNamespace
    from b12x.attention.dsa_indexer._mxfp4_tuning import default_fused_config

    query = SimpleNamespace(
        max_candidates=0,
        max_page_table_width=256,
        page_size=128,
        max_q_rows=64,
        operands=FrozenMapping(),
    )
    device = SimpleNamespace(sm_count=188)
    serial = default_fused_config(query, device, ctas_per_row=8)
    resident = default_fused_config(query, device, ctas_per_row=2)
    assert serial.mxfp4_serial_state_words == 2
    assert resident.mxfp4_serial_state_words == 8968
    assert not resident.mxfp4_aligned_q


def test_large_row_capacity_uses_an_eligible_grid_dimension():
    from types import SimpleNamespace
    from b12x.attention.dsa_indexer._mxfp4_tuning import default_fused_config
    from b12x.attention.dsa_indexer._tuning import DsaIndexerConfig, _validate_config

    query = SimpleNamespace(
        num_q_heads=32,
        cache_format="mxfp4",
        max_candidates=0,
        max_page_table_width=256,
        page_size=128,
        max_q_rows=65536,
        max_k_rows=32768,
        candidate_topk_blocks=0,
        operands=FrozenMapping(),
    )
    device = SimpleNamespace(sm_count=188)
    fused = default_fused_config(query, device)
    assert fused.grid_layout == "slice_major"
    _validate_config(query, DsaIndexerConfig(backend="native", mxfp4=fused), device)
    with pytest.raises(ValueError, match="dimension"):
        _validate_config(
            query,
            DsaIndexerConfig(
                backend="native", mxfp4=replace(fused, grid_layout="row_major")
            ),
            device,
        )


def test_inactive_cooperative_histogram_pins_are_rejected():
    from types import SimpleNamespace
    from b12x.attention.dsa_indexer._tuning import DsaIndexerConfig, _validate_config

    query = SimpleNamespace(
        num_q_heads=32,
        cache_format="mxfp4",
        max_candidates=0,
        max_page_table_width=256,
        page_size=128,
        max_q_rows=4,
        max_k_rows=32768,
        candidate_topk_blocks=0,
        operands=FrozenMapping(),
    )
    device = SimpleNamespace(sm_count=188)
    for fused in (
        FusedMXFP4Config(ctas_per_row=1, mxfp4_merge_bits=16),
        FusedMXFP4Config(ctas_per_row=2, mxfp4_histogram_count_bits=32),
    ):
        with pytest.raises(ValueError, match="requires|require"):
            _validate_config(
                query, DsaIndexerConfig(backend="native", mxfp4=fused), device
            )


@pytest.mark.parametrize("invocation_page_size", (64, 128))
def test_mxfp4_page_geometry_matches_the_binding_capacity(invocation_page_size):
    from b12x.attention import dsa_indexer

    caps = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=32,
        max_q_rows=1,
        max_page_table_width=4,
        topk=512,
        page_size=64,
        cache_format="mxfp4",
    )
    invocation = FrozenMapping({"page_size": invocation_page_size})
    if invocation_page_size != caps.page_size:
        with pytest.raises(ValueError, match="page_size must match Caps.page_size"):
            dsa_indexer.plan(caps, invocation=invocation)
    else:
        assert (
            dsa_indexer.plan(caps, invocation=invocation).query.page_size
            == caps.page_size
        )


@pytest.mark.parametrize("width", (256, 512))
def test_small_output_candidates_record_only_executed_options(width):
    from b12x.attention import dsa_indexer
    from b12x.attention.dsa_indexer._mxfp4_tuning import small_output_config
    from b12x.attention.dsa_indexer._tuning import TUNING
    from b12x.preparation import DeviceIdentity

    query = dsa_indexer.plan(
        dsa_indexer.Caps(
            device="cpu",
            num_q_heads=32,
            max_q_rows=4,
            max_page_table_width=width // 64,
            topk=512,
            page_size=64,
            cache_format="mxfp4",
        )
    ).query
    device = DeviceIdentity("nvidia", (12, 0), 188, "Blackwell")
    small = [
        config
        for _, config in TUNING.eligible_plan(query, device).candidates
        if config.mxfp4.mxfp4_small_output
    ]
    assert len(small) == 1
    assert small[0].mxfp4 == small_output_config(width)
    assert small[0].mxfp4.mxfp4_threads == (512 if width == 512 else 1024)
    for name, value in (
        ("mxfp4_threads", 1024 if width == 512 else 512),
        ("grid_layout", "row_major"),
        ("vector_output_pairs", True),
        ("mxfp4_warp_weights", True),
        ("mxfp4_query_offset_mode", 1),
        ("mxfp4_unsigned_candidate_pages", True),
        ("state_reset_pdl", True),
        ("mxfp4_score_passes", 2),
        ("mxfp4_compact_shared", True),
    ):
        invalid = replace(small[0], mxfp4=replace(small[0].mxfp4, **{name: value}))
        with pytest.raises(ValueError, match="canonical fixed geometry"):
            TUNING.configure(query, device=device, override=invalid)
    sorted_composition = replace(
        small[0], mxfp4=replace(small[0].mxfp4, ordered_output=False)
    )
    assert (
        TUNING.configure(query, device=device, override=sorted_composition).pinned
        == sorted_composition
    )


@pytest.mark.parametrize(
    "route", ("auto", "paged_fused", "paged_tiled", "packed_contiguous")
)
def test_mxfp4_plan_rejects_split_routes_and_preserves_fp8_routes(route):
    from b12x.attention import dsa_indexer
    from b12x.attention.dsa_indexer._tuning import _validate_query

    capacities = dict(
        device="cpu",
        num_q_heads=32,
        max_q_rows=1,
        max_page_table_width=4,
        topk=512,
        page_size=64,
    )
    caps = dsa_indexer.Caps(**capacities, cache_format="mxfp4")
    query = dsa_indexer.plan(caps).query
    if route in ("auto", "paged_fused"):
        declared = dsa_indexer.plan(
            dsa_indexer.Caps(**capacities, cache_format="mxfp4", route=route)
        )
        assert declared.query.route == route
        invoked = dsa_indexer.plan(caps, invocation=FrozenMapping({"route": route}))
        assert invoked.query.route == route
        _validate_query(replace(query, route=route), None)
    else:
        with pytest.raises(ValueError, match="MXFP4 route"):
            dsa_indexer.Caps(**capacities, cache_format="mxfp4", route=route)
        with pytest.raises(ValueError, match="MXFP4 route"):
            dsa_indexer.plan(caps, invocation=FrozenMapping({"route": route}))
        with pytest.raises(ValueError, match="MXFP4 route"):
            _validate_query(replace(query, route=route), None)
    assert (
        dsa_indexer.Caps(**capacities, cache_format="fp8", route=route).route == route
    )
    _validate_query(replace(query, cache_format="fp8", route=route), None)


def test_multiquery_hierarchical_1m_capacity_spec_and_scratch_budget():
    from types import SimpleNamespace
    import torch
    from b12x.attention import dsa_indexer
    from b12x.attention.dsa_indexer._mxfp4_preparation import (
        _multiquery_hierarchical_spec,
        workspace_layout,
    )
    from b12x.attention.dsa_indexer._mxfp4_tuning import default_fused_config
    from b12x.attention.dsa_indexer._tuning import DsaIndexerConfig
    from b12x.preparation import DeviceIdentity

    device = SimpleNamespace(
        identity=DeviceIdentity("nvidia", (12, 0), 188, "Blackwell")
    )
    # DS41 1M context (page_size=128, max_page_table_width=8192 -> max_blocks=131072).
    expected_block_mib = {
        8: 2.0,
        16: 4.0,
        64: 16.0,
        96: 24.0,
        128: 32.0,
        512: 128.0,
    }
    for rows, block_mib in expected_block_mib.items():
        caps = dsa_indexer.Caps(
            device="cpu",
            num_q_heads=32,
            max_q_rows=rows,
            max_page_table_width=8192,
            topk=512,
            page_size=128,
            cache_format="mxfp4",
            candidate_topk_blocks=2048,
        )
        query = dsa_indexer.plan(caps).query
        config = DsaIndexerConfig(
            backend="native", mxfp4=default_fused_config(query, device.identity)
        )
        spec = _multiquery_hierarchical_spec(query, config, device)
        assert spec is not None
        q_tile, ctas, max_blocks = spec
        assert q_tile == (8 if rows >= 48 else 4)
        assert max_blocks == 131072
        assert ctas >= 1
        layout = workspace_layout(caps, query, config, device)
        block_view = next(v for v in layout.views if v[0] == "block_values_u16")
        assert block_view[1] == (rows, 131072)
        assert block_view[2] == torch.int16
        assert block_view[4] == int(block_mib * 1024 * 1024)
        # Total transient scratch stays strictly bounded inside DS41's arena.
        assert layout.nbytes < (block_mib + 5.0) * 1024 * 1024

    # P=1, >1M context, and >128 MiB uint16 block-max buffers fall back cleanly.
    for rows, pt_width in ((1, 8192), (8, 8193), (1024, 8192)):
        caps = dsa_indexer.Caps(
            device="cpu",
            num_q_heads=32,
            max_q_rows=rows,
            max_page_table_width=pt_width,
            topk=512,
            page_size=128,
            cache_format="mxfp4",
            candidate_topk_blocks=2048,
        )
        query = dsa_indexer.plan(caps).query
        config = DsaIndexerConfig(
            backend="native", mxfp4=default_fused_config(query, device.identity)
        )
        assert _multiquery_hierarchical_spec(query, config, device) is None


def test_multiquery_dense_small_p_and_optional_request_operands():
    import inspect
    from types import SimpleNamespace
    import torch
    from b12x.attention import dsa_indexer
    from b12x.attention.dsa_indexer._mxfp4_preparation import _multiquery_dense_spec
    from b12x.attention.dsa_indexer._mxfp4_tuning import default_fused_config
    from b12x.attention.dsa_indexer._tuning import DsaIndexerConfig
    from b12x.preparation import DeviceIdentity

    bind_params = inspect.signature(dsa_indexer.bind).parameters
    assert "request_ids" in bind_params
    assert "query_start_loc" in bind_params

    device = SimpleNamespace(
        identity=DeviceIdentity("nvidia", (12, 0), 188, "Blackwell")
    )
    pt_width = 16  # width = 2048 > 512

    def _plan_spec(
        rows,
        page_table,
        *,
        request_ids=None,
        query_start_loc=None,
        mode="decode",
        max_candidates=0,
    ):
        caps = dsa_indexer.Caps(
            device="cpu",
            num_q_heads=32,
            max_q_rows=rows,
            max_page_table_width=pt_width,
            topk=512,
            page_size=128,
            cache_format="mxfp4",
            mode=mode,
            max_candidates=max_candidates,
        )
        tensors = dict(
            q_mxfp4=torch.empty((rows, 32, 64), dtype=torch.uint8),
            q_scales=torch.empty((rows, 32, 4), dtype=torch.uint8),
            query_weights=torch.empty((rows, 32), dtype=torch.bfloat16),
            index_k_cache=torch.empty((1, 128 * 68), dtype=torch.uint8),
            page_table=page_table,
            cache_lengths=torch.empty((rows,), dtype=torch.int32),
            active_width=torch.empty((1,), dtype=torch.int32),
            output_indices=torch.empty((rows, 512), dtype=torch.int32),
        )
        if request_ids is not None:
            tensors["request_ids"] = request_ids
        if query_start_loc is not None:
            tensors["query_start_loc"] = query_start_loc
        inv = dsa_indexer.invocation_from_tensors(caps, **tensors)
        query = dsa_indexer.plan(caps, invocation=inv).query
        config = DsaIndexerConfig(
            backend="native", mxfp4=default_fused_config(query, device.identity)
        )
        return inv, _multiquery_dense_spec(query, config, device)

    # Without request_ids / query_start_loc, operand keys stay unchanged (0 cache churn).
    inv_plain, spec_plain = _plan_spec(8, torch.zeros((8, pt_width), dtype=torch.int32))
    assert "request_ids" not in inv_plain["operands"]
    assert "query_start_loc" not in inv_plain["operands"]
    assert spec_plain is None  # ungrouped P=8 per-row table stays on fused kernel

    # Single-request C1 verify (P=8, shared [1, W] or broadcast [8, W]) without
    # explicit request metadata stays on the single-query fused indexer (faster at C1).
    _, spec_c1_shared = _plan_spec(8, torch.zeros((1, pt_width), dtype=torch.int32))
    assert spec_c1_shared is None
    _, spec_c1_bcast = _plan_spec(
        8, torch.zeros((1, pt_width), dtype=torch.int32).expand(8, -1)
    )
    assert spec_c1_bcast is None

    # Explicit request_ids / query_start_loc unlock P<16 regardless of B vs P!
    inv_req, spec_c1_req = _plan_spec(
        8,
        torch.zeros((1, pt_width), dtype=torch.int32),
        request_ids=torch.zeros((8,), dtype=torch.int32),
    )
    assert inv_req["operands"]["request_ids"]["shape"] == (8,)
    assert "query_start_loc" not in inv_req["operands"]
    assert spec_c1_req is not None

    inv_qsl, spec_c4_qsl = _plan_spec(
        4,
        torch.zeros((4, pt_width), dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32),
    )
    assert inv_qsl["operands"]["query_start_loc"]["shape"] == (5,)
    assert "request_ids" not in inv_qsl["operands"]
    assert spec_c4_qsl is not None

    # Compact [B, W] page table at P=8, B=4 (C4 verify) unlocks even if request_ids
    # is only supplied at bind time.
    _, spec_c4_verify = _plan_spec(8, torch.zeros((4, pt_width), dtype=torch.int32))
    assert spec_c4_verify is not None

    # P=1 decode and candidate reindex never activate multi-query dense.
    _, spec_p1 = _plan_spec(
        1,
        torch.zeros((1, pt_width), dtype=torch.int32),
        request_ids=torch.zeros((1,), dtype=torch.int32),
    )
    assert spec_p1 is None
    _, spec_cand = _plan_spec(
        8,
        torch.zeros((1, pt_width), dtype=torch.int32),
        max_candidates=1024,
    )
    assert spec_cand is None
    # Prefill mode with explicit query_start_loc works cleanly too.
    _, spec_prefill = _plan_spec(
        8,
        torch.zeros((1, pt_width), dtype=torch.int32),
        query_start_loc=torch.tensor([0, 8], dtype=torch.int32),
        mode="prefill",
    )
    assert spec_prefill is not None


def test_multiquery_dense_tuning_space_stays_on_multiquery_path():
    from types import SimpleNamespace
    import torch
    from b12x.attention import dsa_indexer
    from b12x.attention.dsa_indexer._mxfp4_preparation import _multiquery_dense_spec
    from b12x.attention.dsa_indexer._tuning import TUNING, DsaIndexerConfig
    from b12x.preparation import DeviceIdentity

    device_id = DeviceIdentity("nvidia", (12, 0), 188, "Blackwell")
    device = SimpleNamespace(identity=device_id)
    rows, reqs, pt_width = 96, 16, 4096
    caps = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=32,
        max_q_rows=rows,
        max_page_table_width=pt_width,
        topk=512,
        page_size=128,
        cache_format="mxfp4",
        mode="decode",
    )
    inv = dsa_indexer.invocation_from_tensors(
        caps,
        q_mxfp4=torch.empty((rows, 32, 64), dtype=torch.uint8),
        q_scales=torch.empty((rows, 32, 4), dtype=torch.uint8),
        query_weights=torch.empty((rows, 32), dtype=torch.bfloat16),
        index_k_cache=torch.empty((1, 128 * 68), dtype=torch.uint8),
        page_table=torch.empty((reqs, pt_width), dtype=torch.int32),
        cache_lengths=torch.empty((rows,), dtype=torch.int32),
        active_width=torch.empty((1,), dtype=torch.int32),
        output_indices=torch.empty((rows, 512), dtype=torch.int32),
        query_start_loc=torch.empty((reqs + 1,), dtype=torch.int32),
    )
    query = dsa_indexer.plan(caps, invocation=inv).query
    cfg_space = TUNING.configure(query, device=device_id, search=True)
    candidates = [cfg_space.default, *(cfg for _, cfg in TUNING.iterate(cfg_space))]
    assert len(candidates) >= 2
    for cfg in candidates:
        TUNING.validate_config(query, cfg, device_id)
        assert _multiquery_dense_spec(query, cfg, device) is not None

    # Single-query schedule variant (cyclic on serial grid) must be rejected.
    bad_mxfp4 = replace(cfg_space.default.mxfp4, ctas_per_row=3, tile_schedule="cyclic", mxfp4_serial_state_words=2)
    with pytest.raises(ValueError, match="canonical multi-query CTA"):
        TUNING.validate_config(query, DsaIndexerConfig(backend="native", mxfp4=bad_mxfp4), device_id)


def test_wave16_1_v6_d4a_p5_mxfp4_tuning_and_non_pow2_q_tiles():
    from b12x.attention.dsa_indexer._mxfp4_tuning import (
        configuration_values,
        multiquery_ctas,
        multiquery_q_tile,
    )
    from b12x.attention.dsa_indexer.hierarchical_fused import (
        MultiQueryHierarchicalMXFP4,
    )
    from b12x.attention.dsa_indexer.mxfp4 import MultiQueryFusedMXFP4

    device = SimpleNamespace(sm_count=188)
    # V6: rows=768 at 1M static capacity must never explore 128/256/512 CTAs/row.
    q768 = SimpleNamespace(
        max_candidates=0,
        max_page_table_width=8192,
        page_size=128,
        max_q_rows=768,
    )
    cta_vals = configuration_values(q768, device)
    assert max(cta_vals) <= 8
    assert cta_vals == (1, 2)

    # D4a: multi-request packed verify (C4..C12, M=16..32) keeps hierarchical q_tile=4;
    # single-request C1 verify (rows=5..8) gets 1 balanced group; prefill4608 gets ctas=2.
    assert multiquery_q_tile(16, 32, width=1_048_576, hierarchical=True, sms=188, num_requests=4) == 4
    assert multiquery_q_tile(32, 32, width=1_048_576, hierarchical=True, sms=188, num_requests=8) == 4
    assert multiquery_q_tile(16, 32, width=1_048_576, hierarchical=True, sms=188, num_requests=1) == 8
    for r in (5, 6, 7, 8):
        assert multiquery_q_tile(r, 32, width=1_048_576, hierarchical=True, sms=188, num_requests=1) == r
    assert multiquery_ctas(768, 1_048_576, 188, 8) == 2

    # P5 + Wave 18: single-wave / 2-wave non-power-of-2 q_tile (up to 11) for prefill on 188 SMs.
    assert multiquery_q_tile(768, 32, width=1_048_576, sms=188) == 5
    assert multiquery_q_tile(1024, 32, width=1_048_576, sms=188) == 6
    assert multiquery_q_tile(1280, 32, width=1_048_576, sms=188) == 7
    assert multiquery_q_tile(1536, 32, width=1_048_576, sms=188) == 9
    assert multiquery_q_tile(2048, 32, width=1_048_576, sms=188) == 11
    assert multiquery_ctas(2048, 1_048_576, 188, 11) == 1
    assert multiquery_q_tile(2560, 32, width=1_048_576, sms=188) == 7
    assert multiquery_ctas(2560, 1_048_576, 188, 7) == 1

    # Wave 18: request-aligned multi-query grouping (1 group = 1 request, max_width <= 6).
    assert (
        multiquery_q_tile(
            62, 32, width=1_048_576, hierarchical=True, sms=188, num_requests=16, request_aligned=True
        )
        == 6
    )
    assert (
        multiquery_q_tile(
            6, 32, width=1_048_576, hierarchical=True, sms=188, num_requests=1, request_aligned=True
        )
        == 6
    )
    assert (
        multiquery_q_tile(
            96, 32, width=1_048_576, hierarchical=False, sms=188, num_requests=16, request_aligned=True
        )
        == 6
    )

    # Non-power-of-2 q_tile in (2, 4, 5, 6, 7, 8, 9, 10, 11) + use_pdl=True construct cleanly.
    for qt in (2, 4, 5, 6, 7, 8, 9, 10, 11):
        dense = MultiQueryFusedMXFP4(heads=32, page_size=128, ctas=2, q_tile=qt, use_pdl=True)
        hier = MultiQueryHierarchicalMXFP4(heads=32, page_size=128, ctas=2, q_tile=qt, use_pdl=True)
        assert dense.q_tile == qt and dense.use_pdl is True
        assert hier.q_tile == qt and hier.use_pdl is True

    # Wave 16.2 S6: layer20.index0 (q=128, k=1M, candidate_topk_blocks>0) is NOT capped to ctas<=4.
    q128_hier = SimpleNamespace(
        max_candidates=0,
        max_page_table_width=8192,
        page_size=128,
        max_q_rows=128,
        candidate_topk_blocks=2048,
    )
    assert max(configuration_values(q128_hier, device)) > 4


@pytest.mark.parametrize("hierarchical", [False, True])
@pytest.mark.parametrize(
    "pt_shape,pt_strides,uses_multiquery",
    [
        ((1, 512), (512, 1), False),
        ((1, 512), None, False),
        ((8, 512), (0, 1), False),
        ((2, 512), (0, 1), False),
        ((2, 512), (512, 1), True),
    ],
)
def test_one_row_and_broadcast_page_tables_stay_on_fused_decode_path(
    hierarchical, pt_shape, pt_strides, uses_multiquery
):
    from b12x.attention.dsa_indexer._mxfp4_preparation import (
        _multiquery_dense_spec,
        _multiquery_hierarchical_spec,
    )
    from b12x.attention.dsa_indexer._tuning import TUNING

    device = SimpleNamespace(sm_count=188)
    pt_desc = {"shape": pt_shape}
    if pt_strides is not None:
        pt_desc["strides"] = pt_strides
    query = SimpleNamespace(
        max_q_rows=8,
        max_page_table_width=512,
        page_size=128,
        num_q_heads=64,
        cache_format="mxfp4",
        candidate_topk_blocks=2048 if hierarchical else 0,
        max_candidates=0,
        operands=FrozenMapping({"page_table": pt_desc}),
    )
    config = TUNING.default_config(query, device)
    spec = (
        _multiquery_hierarchical_spec(query, config, SimpleNamespace(identity=device))
        if hierarchical
        else _multiquery_dense_spec(query, config, SimpleNamespace(identity=device))
    )
    assert (spec is not None) is uses_multiquery


@pytest.mark.parametrize("width_k", [256, 1024])
@pytest.mark.parametrize("hierarchical", [False, True])
@pytest.mark.parametrize("pt_rows", [1, 2048])
@pytest.mark.parametrize("effort", ["default", "audit"])
def test_m2048_prefill_tuning_bounds_scratch_at_256k_and_1m_context(
    width_k, hierarchical, pt_rows, effort
):
    from b12x.attention import dsa_indexer
    from b12x.attention.dsa_indexer._mxfp4_preparation import workspace_layout
    from b12x.attention.dsa_indexer._tuning import TUNING
    from b12x.preparation import DeviceIdentity

    pages = (width_k * 1024) // 128
    caps = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=32,
        max_q_rows=2048,
        max_page_table_width=pages,
        topk=512,
        mode="prefill",
        page_size=128,
        cache_format="mxfp4",
        candidate_topk_blocks=2048 if hierarchical else 0,
    )
    inv = dsa_indexer.invocation_from_descriptors(
        caps,
        operands={
            "page_table": {
                "shape": (pt_rows, pages),
                "strides": (pages, 1),
                "dtype": "int32",
                "alignment": 16,
            }
        },
    )
    query = replace(
        dsa_indexer.plan(caps, invocation=inv).query, autotune_effort=effort
    )
    device = DeviceIdentity("nvidia", (12, 0), 188, "Blackwell")
    candidates = [
        config for _, config in TUNING.eligible_plan(query, device).candidates
    ]
    ctas_set = {config.mxfp4.ctas_per_row for config in candidates}
    if hierarchical and width_k == 1024:
        assert ctas_set == {1, 2}
    else:
        assert ctas_set == {1, 2, 4, 8}

    max_scratch = max(
        workspace_layout(caps, query, config, SimpleNamespace(identity=device)).nbytes
        for config in candidates
    )
    if not hierarchical:
        assert max_scratch <= 70 * 1024 * 1024
    elif width_k == 256:
        assert max_scratch <= 185 * 1024 * 1024
    else:
        assert max_scratch <= 120 * 1024 * 1024


@pytest.mark.parametrize("width_k", [32, 128])
@pytest.mark.parametrize("hierarchical", [False, True])
def test_wave16_3_d1_c1_m6_and_c16_m64_multiquery_candidates(
    width_k: int, hierarchical: bool
):
    """Verify D1: B=1,M=6 uses MultiQuery* with 188-SM cap; B=16,M=64 aligns q_tile=4."""
    import torch
    from b12x.attention import dsa_indexer
    from b12x.attention.dsa_indexer._mxfp4_preparation import (
        _multiquery_dense_spec,
        _multiquery_hierarchical_spec,
        workspace_layout,
    )
    from b12x.attention.dsa_indexer._tuning import TUNING
    from b12x.preparation import DeviceIdentity

    pages = (width_k * 1024) // 128
    device_id = DeviceIdentity("nvidia", (12, 0), 188, "Blackwell")
    device = SimpleNamespace(identity=device_id)

    # 1. C1 speculative verify: B=1, M=6 with single-row page_table + query_start_loc.
    caps_c1 = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=32,
        max_q_rows=6,
        max_page_table_width=pages,
        topk=512,
        page_size=128,
        cache_format="mxfp4",
        mode="decode",
        candidate_topk_blocks=2048 if hierarchical else 0,
    )
    inv_c1 = dsa_indexer.invocation_from_tensors(
        caps_c1,
        q_mxfp4=torch.empty((6, 32, 64), dtype=torch.uint8),
        q_scales=torch.empty((6, 32, 4), dtype=torch.uint8),
        query_weights=torch.empty((6, 32), dtype=torch.bfloat16),
        index_k_cache=torch.empty((1, 128 * 68), dtype=torch.uint8),
        page_table=torch.empty((1, pages), dtype=torch.int32),
        cache_lengths=torch.empty((6,), dtype=torch.int32),
        active_width=torch.empty((1,), dtype=torch.int32),
        output_indices=torch.empty((6, 512), dtype=torch.int32),
        query_start_loc=torch.tensor([0, 6], dtype=torch.int32),
    )
    query_c1 = dsa_indexer.plan(caps_c1, invocation=inv_c1).query
    cfg_c1 = TUNING.default_config(query_c1, device_id)
    expected_ctas_c1 = 64 if width_k == 32 else 188
    if hierarchical:
        spec_c1 = _multiquery_hierarchical_spec(query_c1, cfg_c1, device)
        assert spec_c1 is not None
        assert spec_c1[:2] == (6, expected_ctas_c1)
    else:
        spec_c1 = _multiquery_dense_spec(query_c1, cfg_c1, device)
        assert spec_c1 == (6, expected_ctas_c1)
    # Scratch remains tiny even at 188 CTAs (~3.5 MiB partial + block_values_u16).
    assert workspace_layout(caps_c1, query_c1, cfg_c1, device).nbytes <= 8 * 1024 * 1024

    # 2. C16 speculative verify: B=16, M=64 aligns 1 req/group with request-aligned q_tile=6 (handles variable widths 1..6 in 1 pass, 16x11=176 CTAs).
    caps_c16 = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=32,
        max_q_rows=64,
        max_page_table_width=pages,
        topk=512,
        page_size=128,
        cache_format="mxfp4",
        mode="decode",
        candidate_topk_blocks=2048 if hierarchical else 0,
    )
    inv_c16 = dsa_indexer.invocation_from_tensors(
        caps_c16,
        q_mxfp4=torch.empty((64, 32, 64), dtype=torch.uint8),
        q_scales=torch.empty((64, 32, 4), dtype=torch.uint8),
        query_weights=torch.empty((64, 32), dtype=torch.bfloat16),
        index_k_cache=torch.empty((1, 128 * 68), dtype=torch.uint8),
        page_table=torch.empty((16, pages), dtype=torch.int32),
        cache_lengths=torch.empty((64,), dtype=torch.int32),
        active_width=torch.empty((1,), dtype=torch.int32),
        output_indices=torch.empty((64, 512), dtype=torch.int32),
        query_start_loc=torch.arange(0, 65, 4, dtype=torch.int32),
    )
    query_c16 = dsa_indexer.plan(caps_c16, invocation=inv_c16).query
    cfg_c16 = TUNING.default_config(query_c16, device_id)
    if hierarchical:
        spec_c16 = _multiquery_hierarchical_spec(query_c16, cfg_c16, device)
        assert spec_c16 is not None
        assert spec_c16[:2] == (6, 11)
    else:
        spec_c16 = _multiquery_dense_spec(query_c16, cfg_c16, device)
        assert spec_c16 == (6, 11)
    # Candidate generation produces valid configs on the multiquery path.
    candidates = [cfg for _, cfg in TUNING.eligible_plan(query_c16, device_id).candidates]
    assert len(candidates) >= 1


def test_compile_indexer_context_key_and_merge_splits_mismatch_guard(monkeypatch):
    from b12x.attention.dsa_indexer import _mxfp4_preparation as mxfp4_prep
    from b12x.attention.dsa_indexer import _preparation as dsa_prep

    monkeypatch.delenv("B12X_DSA_HIER_PREFILTER", raising=False)
    monkeypatch.delenv("B12X_DSA_MQ_MERGE_SPLIT", raising=False)

    mxfp4_payload = (("cache_format", "mxfp4"), ("max_q_rows", 32))
    fp8_payload = (("cache_format", "fp8"), ("max_q_rows", 32))
    assert dsa_prep._compile_indexer_context_key(fp8_payload, (), 0) == ()
    key_default = dsa_prep._compile_indexer_context_key(mxfp4_payload, (), 0)
    assert key_default == mxfp4_prep._fused_mxfp4_env_key(mxfp4_payload, (), 0)

    monkeypatch.setenv("B12X_DSA_MQ_MERGE_SPLIT", "0")
    key_no_split = dsa_prep._compile_indexer_context_key(mxfp4_payload, (), 0)
    assert key_no_split != key_default

    monkeypatch.setenv("B12X_DSA_HIER_PREFILTER", "0")
    key_no_prefilter = dsa_prep._compile_indexer_context_key(mxfp4_payload, (), 0)
    assert key_no_prefilter != key_no_split

    # Verify MXFP4PreparedState rejects stale merge_splits facts rather than sizing
    # a smaller scratch buffer than the compiled kernel expects.
    caps = SimpleNamespace(
        device=torch.device("cpu"),
        max_q_rows=32,
        candidate_topk_blocks=0,
    )
    query = SimpleNamespace(max_q_rows=32, reserve_sms=0, active_sm_count=188)
    device = SimpleNamespace(identity=SimpleNamespace(sm_count=188))
    stale_programs = SimpleNamespace(
        facts=FrozenMapping(
            {
                "effective_sms": 188,
                "multiquery_dense": (8, 16),
                "multiquery_hierarchical": None,
                "multiquery_merge_splits": 4,
            }
        )
    )
    monkeypatch.setenv("B12X_DSA_MQ_MERGE_SPLIT", "0")
    with pytest.raises(ValueError, match="merge_splits"):
        mxfp4_prep.MXFP4PreparedState(caps, query, None, device, stale_programs)
