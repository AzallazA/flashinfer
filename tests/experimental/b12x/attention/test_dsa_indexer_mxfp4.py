"""Prepared MXFP4 DSA numerical contracts."""

from __future__ import annotations

from contextlib import contextmanager

import pytest
import torch

from b12x.attention import dsa_indexer
from b12x.preparation import PreparationSession, PreparedCall


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="native prepared MXFP4 DSA requires SM12x",
)


def _oracle_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    groups = x.float().reshape(*x.shape[:-1], 4, 32)
    amax = groups.abs().amax(-1).clamp_min(6 * 2.0**-126)
    bits = (amax / 6).contiguous().view(torch.int32)
    scales = ((bits >> 23) + ((bits & 0x7FFFFF) != 0)).to(torch.uint8)
    scale = (scales.int() << 23).view(torch.float32)
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=x.device)
    order = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7], device=x.device)
    pick = (groups.div(scale[..., None]).abs()[..., None] - lut[order]).abs().argmin(-1)
    code = order[pick].to(torch.uint8) | (torch.signbit(groups).to(torch.uint8) << 3)
    return (
        code.reshape(*x.shape[:-1], 128)[..., ::2]
        | (code.reshape(*x.shape[:-1], 128)[..., 1::2] << 4),
        scales,
        (
            lut[(code & 7).long()]
            * torch.where((code & 8) != 0, -1, 1)
            * scale[..., None]
        )
        .bfloat16()
        .reshape_as(x),
    )


@contextmanager
def _prepared(caps: dsa_indexer.Caps, *, q, keys, slots, lengths, weights):
    page_bytes = dsa_indexer.index_mxfp4_page_bytes(caps.page_size)
    pool = torch.empty(
        (max(1, int(slots.max().item()) // caps.page_size + 1), page_bytes),
        dtype=torch.uint8,
        device=q.device,
    )
    packed = torch.empty((*q.shape[:-1], 64), dtype=torch.uint8, device=q.device)
    scales = torch.empty((*q.shape[:-1], 4), dtype=torch.uint8, device=q.device)
    output = torch.empty((q.shape[0], caps.topk), dtype=torch.int32, device=q.device)
    values = torch.empty((q.shape[0], caps.topk), dtype=torch.float32, device=q.device)
    page_table = (slots[:: caps.page_size] // caps.page_size).int()[None]
    declaration = dsa_indexer.plan(caps)

    def prime(state):
        state.write_index_keys(keys, index_k_cache=pool, slot_mapping=slots)
        state.quantize_query(q, q_mxfp4=packed, q_scales=scales)
        (spec,) = state.layout.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=q.device)
        binding = state.bind(
            scratch=scratch,
            q_mxfp4=packed,
            q_scales=scales,
            query_weights=weights,
            index_k_cache=pool,
            page_table=page_table,
            cache_lengths=lengths,
            active_width=torch.tensor(
                [keys.shape[0]], dtype=torch.int32, device=q.device
            ),
            output_indices=output,
            output_scores=values,
        )
        return PreparedCall(
            run=lambda: state.run(binding),
            owners=(pool, packed, scales, scratch, binding),
        )

    request = declaration.request(name="mxfp4", prepare_call=prime)
    with PreparationSession(
        device=q.device, autotune=False, compile_workers=2
    ) as session:
        session.prepare((request,))
        yield declaration, pool, packed, scales, page_table, output, values


def test_prepared_quantizers_preserve_adversarial_e2m1_and_writer_layout() -> None:
    device = torch.device("cuda")
    q = torch.zeros((1, 4, 128), dtype=torch.bfloat16, device=device)
    q[0, 0, :8] = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 6], device=device)
    keys = torch.randn((128, 128), dtype=torch.bfloat16, device=device)
    slots = torch.arange(128, dtype=torch.int64, device=device) + 64
    lengths = torch.tensor([128], dtype=torch.int32, device=device)
    weights = torch.ones((1, 4), dtype=torch.bfloat16, device=device) / 64
    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=4,
        max_q_rows=1,
        max_page_table_width=2,
        topk=512,
        cache_format="mxfp4",
    )
    with _prepared(
        caps, q=q, keys=keys, slots=slots, lengths=lengths, weights=weights
    ) as (plan, pool, packed, scales, _, _, _):
        expected_packed, expected_scales, _ = _oracle_quant(q)
        torch.testing.assert_close(packed, expected_packed)
        torch.testing.assert_close(scales, expected_scales)
        expected_k, expected_ks, _ = _oracle_quant(keys)
        page = slots // 64
        token = slots % 64
        torch.testing.assert_close(
            pool[page[:, None], token[:, None] * 64 + torch.arange(64, device=device)],
            expected_k,
        )
        torch.testing.assert_close(
            pool[
                page[:, None],
                64 * 64 + token[:, None] * 4 + torch.arange(4, device=device),
            ],
            expected_ks,
        )
        with pytest.raises(TypeError, match="session-prepared"):
            dsa_indexer.quantize_q_mxfp4(caps, q, q_mxfp4=packed, q_scales=scales)
        assert plan.component_id == "attention.dsa_indexer"


def test_prepared_run_preserves_bf16_scores_and_logical_indices() -> None:
    torch.manual_seed(555)
    device = torch.device("cuda")
    q = torch.randn((2, 4, 128), dtype=torch.bfloat16, device=device)
    keys = torch.randn((128, 128), dtype=torch.bfloat16, device=device)
    slots = torch.arange(128, dtype=torch.int64, device=device) + 64
    lengths = torch.tensor([128, 91], dtype=torch.int32, device=device)
    weights = torch.randn((2, 4), dtype=torch.bfloat16, device=device) / 64
    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=4,
        max_q_rows=2,
        max_page_table_width=2,
        topk=512,
        mode="prefill",
        cache_format="mxfp4",
    )
    with _prepared(
        caps, q=q, keys=keys, slots=slots, lengths=lengths, weights=weights
    ) as (plan, pool, packed, scales, pages, output, values):
        (spec,) = dsa_indexer.scratch_specs(plan, device=q.device)
        binding = dsa_indexer.bind(
            plan,
            scratch=torch.empty(spec.shape, dtype=spec.dtype, device=device),
            q_mxfp4=packed,
            q_scales=scales,
            query_weights=weights,
            index_k_cache=pool,
            page_table=pages,
            cache_lengths=lengths,
            active_width=torch.tensor([128], dtype=torch.int32, device=device),
            output_indices=output,
            output_scores=values,
        )
        _, _, dq = _oracle_quant(q)
        _, _, dk = _oracle_quant(keys)
        dots = torch.einsum("rhd,kd->rhk", dq.double(), dk.double()).bfloat16()
        products = (dots.relu() * weights[..., None]).float()
        totals = torch.zeros((2, 128), dtype=torch.float32, device=device)
        for head in range(caps.num_q_heads):
            totals += products[:, head]
        scores = totals.bfloat16()
        dsa_indexer.run(binding)
        for row, length in enumerate(lengths.tolist()):
            expected = (
                scores[row, :length]
                .float()
                .topk(min(512, length))
                .indices.sort()
                .values
            ).int()
            torch.testing.assert_close(output[row, : expected.numel()], expected)
            assert output[row, expected.numel() :].eq(-1).all()
            torch.testing.assert_close(
                values[row, :length], scores[row, :length].float(), rtol=0, atol=0
            )
            assert values[row, length:].isneginf().all()


def test_prepared_writer_requires_int64_physical_slot_mapping() -> None:
    device = torch.device("cuda")
    q = torch.ones((1, 1, 128), dtype=torch.bfloat16, device=device)
    keys = torch.ones((64, 128), dtype=torch.bfloat16, device=device)
    slots = torch.arange(64, dtype=torch.int64, device=device) + 64
    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=1,
        max_q_rows=1,
        max_page_table_width=1,
        topk=512,
        cache_format="mxfp4",
    )
    with _prepared(
        caps,
        q=q,
        keys=keys,
        slots=slots,
        lengths=torch.tensor([64], dtype=torch.int32, device=device),
        weights=torch.ones((1, 1), dtype=torch.bfloat16, device=device),
    ) as (plan, pool, _, _, _, _, _):
        with pytest.raises(TypeError, match="int64"):
            dsa_indexer.quantize_write_index_k_mxfp4(
                plan, keys, index_k_cache=pool, slot_mapping=slots.int()
            )


@pytest.mark.parametrize(
    ("rows", "width", "expected_qt", "candidate_topk_blocks"),
    [
        (896, 16384, 10, 0),
        (1024, 32768, 11, 0),
        (3072, 32768, 10, 0),
        (1024, 131072, 11, 0),
        (1024, 65536, 9, 2048),
    ],
)
def test_sm121_multiwave_default_q_tile_parity_and_cuda_graph(
    rows: int,
    width: int,
    expected_qt: int,
    candidate_topk_blocks: int,
) -> None:
    if torch.cuda.get_device_capability() != (12, 1):
        pytest.skip("SM121 multi-wave default q_tile parity check requires SM121")
    from dataclasses import replace

    from b12x.attention.dsa_indexer import _tuning as dt
    from b12x.preparation.device import detect_device

    device = torch.device("cuda", 0)
    heads = 32
    topk = 512
    page_size = 64
    num_pages = width // page_size
    page_bytes = dsa_indexer.index_mxfp4_page_bytes(page_size)

    gen = torch.Generator(device=device)
    gen.manual_seed(1234 + rows + width + candidate_topk_blocks)
    pool = torch.empty((num_pages, page_bytes), dtype=torch.uint8, device=device)
    pool[:, : page_size * 64].random_(0, 256, generator=gen)
    pool[:, page_size * 64 :].random_(120, 132, generator=gen)
    packed = torch.randint(
        0, 256, (rows, heads, 64), generator=gen, dtype=torch.uint8, device=device
    )
    scales = torch.randint(
        120, 132, (rows, heads, 4), generator=gen, dtype=torch.uint8, device=device
    )
    weights = (
        torch.randn((rows, heads), generator=gen, dtype=torch.bfloat16, device=device)
        * 0.1
    )
    page_table = torch.arange(num_pages, dtype=torch.int32, device=device)[None]
    lengths = torch.full((rows,), width, dtype=torch.int32, device=device)
    active_width = torch.tensor([width], dtype=torch.int32, device=device)

    caps = dsa_indexer.Caps(
        device=device,
        mode="prefill",
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=num_pages,
        topk=topk,
        cache_format="mxfp4",
        candidate_topk_blocks=candidate_topk_blocks,
    )
    default_plan = dsa_indexer.plan(caps)
    ident = detect_device(device).identity
    default_cfg = dt.TUNING.default_config(default_plan.query, ident)
    ref_cfg = replace(default_cfg, mxfp4=replace(default_cfg.mxfp4, mxfp4_mq_q_tile=9))
    ref_plan = dsa_indexer.plan(caps, override=ref_cfg)

    out_idx = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
    out_val = torch.full((rows, topk), float("nan"), dtype=torch.float32, device=device)
    ref_idx = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
    ref_val = torch.full((rows, topk), float("nan"), dtype=torch.float32, device=device)
    extra_def = {}
    extra_ref = {}
    if candidate_topk_blocks:
        extra_def = {
            "candidate_output": torch.full(
                (rows, candidate_topk_blocks * 8), -1, dtype=torch.int32, device=device
            ),
            "candidate_output_lengths": torch.zeros(
                (rows,), dtype=torch.int32, device=device
            ),
        }
        extra_ref = {
            "candidate_output": torch.full(
                (rows, candidate_topk_blocks * 8), -1, dtype=torch.int32, device=device
            ),
            "candidate_output_lengths": torch.zeros(
                (rows,), dtype=torch.int32, device=device
            ),
        }

    owned = {}

    def _make(st, idx, val, extra, tag):
        (spec,) = st.layout.scratch_specs()
        scr = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        b = st.bind(
            scratch=scr,
            q_mxfp4=packed,
            q_scales=scales,
            query_weights=weights,
            index_k_cache=pool,
            page_table=page_table,
            cache_lengths=lengths,
            active_width=active_width,
            output_indices=idx,
            output_scores=val,
            **extra,
        )
        owned[tag] = (st, scr, b)
        return PreparedCall(run=lambda st=st, b=b: st.run(b))

    with PreparationSession(device=device, autotune=False, compile_workers=2) as sess:
        sess.prepare(
            (
                default_plan.request(
                    name="def",
                    prepare_call=lambda st: _make(
                        st, out_idx, out_val, extra_def, "def"
                    ),
                ),
                ref_plan.request(
                    name="ref",
                    prepare_call=lambda st: _make(
                        st, ref_idx, ref_val, extra_ref, "ref"
                    ),
                ),
            )
        )
        sess.freeze()
        def_st, _, def_b = owned["def"]
        ref_st, _, ref_b = owned["ref"]
        active_spec = (
            def_st.multiquery_hierarchical
            if candidate_topk_blocks
            else def_st.multiquery_dense
        )
        assert active_spec is not None and active_spec[0] == expected_qt

        def _assert_parity() -> None:
            if candidate_topk_blocks:
                torch.testing.assert_close(
                    extra_def["candidate_output_lengths"],
                    extra_ref["candidate_output_lengths"],
                )
                torch.testing.assert_close(
                    extra_def["candidate_output"].sort(dim=-1).values,
                    extra_ref["candidate_output"].sort(dim=-1).values,
                )
                return
            assert torch.all((out_idx >= 0) & (out_idx < width))
            assert torch.all(out_idx[:, 1:] > out_idx[:, :-1])
            got_sorted_v = out_val.sort(dim=-1).values
            ref_sorted_v = ref_val.sort(dim=-1).values
            assert torch.equal(
                got_sorted_v.view(torch.int32), ref_sorted_v.view(torch.int32)
            )
            # Every strictly-above-cutoff index must match; ties only occur at the
            # exact row minimum (BF16 cutoff score).
            cutoff = ref_sorted_v[:, :1]
            got_above = torch.where(out_val > cutoff, out_idx, -1)
            ref_above = torch.where(ref_val > cutoff, ref_idx, -1)
            torch.testing.assert_close(
                got_above.sort(dim=-1).values, ref_above.sort(dim=-1).values
            )

        def_st.run(def_b)
        ref_st.run(ref_b)
        torch.cuda.synchronize()
        _assert_parity()

        # Capture, mutate live query weights, and replay under CUDAGraph.
        graph = torch.cuda.CUDAGraph()
        out_idx.fill_(-1)
        out_val.fill_(float("nan"))
        if candidate_topk_blocks:
            extra_def["candidate_output"].fill_(-1)
            extra_def["candidate_output_lengths"].zero_()
        with torch.cuda.graph(graph):
            def_st.run(def_b)
        torch.cuda.synchronize()

        weights.neg_()
        out_idx.fill_(-1)
        out_val.fill_(float("nan"))
        if candidate_topk_blocks:
            extra_def["candidate_output"].fill_(-1)
            extra_def["candidate_output_lengths"].zero_()
        graph.replay()
        ref_st.run(ref_b)
        torch.cuda.synchronize()
        _assert_parity()


@pytest.mark.parametrize(
    "rows,width,page_size,max_candidates,expected_ctas,expected_sp,reserve_sms",
    [
        (4, 65536, 128, 16384, 24, 1, 0),
        (32, 65536, 128, 16384, 3, 1, 0),
        (64, 65536, 128, 16384, 1, 2, 0),
        (256, 65536, 128, 16384, 1, 2, 0),
        (8, 32768, 64, 0, 12, 1, 0),
        (16, 65536, 128, 16384, 4, 1, 16),
    ],
)
def test_sm121_fused_coop2_default_parity_and_cuda_graph(
    rows: int,
    width: int,
    page_size: int,
    max_candidates: int,
    expected_ctas: int,
    expected_sp: int,
    reserve_sms: int,
) -> None:
    if torch.cuda.get_device_capability() != (12, 1):
        pytest.skip("SM121 fused coop2 parity check requires SM121")
    from b12x.attention.dsa_indexer import _mxfp4_tuning as mt
    from b12x.attention.dsa_indexer import _tuning as dt
    from b12x.preparation.device import detect_device

    device = torch.device("cuda", 0)
    heads = 32
    topk = 512
    num_pages = width // page_size
    page_bytes = dsa_indexer.index_mxfp4_page_bytes(page_size)

    gen = torch.Generator(device=device)
    gen.manual_seed(4321 + rows + width + max_candidates + reserve_sms)
    pool = torch.empty((num_pages, page_bytes), dtype=torch.uint8, device=device)
    pool[:, : page_size * 64].random_(0, 256, generator=gen)
    pool[:, page_size * 64 :].random_(120, 132, generator=gen)
    packed = torch.randint(
        0, 256, (rows, heads, 64), generator=gen, dtype=torch.uint8, device=device
    )
    scales = torch.randint(
        120, 132, (rows, heads, 4), generator=gen, dtype=torch.uint8, device=device
    )
    weights = (
        torch.randn((rows, heads), generator=gen, dtype=torch.bfloat16, device=device)
        * 0.1
    )
    page_table = (
        torch.arange(num_pages, dtype=torch.int32, device=device)[None]
        .expand(rows, -1)
        .contiguous()
    )
    lengths = torch.full((rows,), width, dtype=torch.int32, device=device)
    active_width = torch.tensor([width], dtype=torch.int32, device=device)
    extra_args = {}
    if max_candidates:
        cand = (
            torch.arange(max_candidates, dtype=torch.int32, device=device)[None]
            .expand(rows, -1)
            .contiguous()
        )
        cand_len = torch.full((rows,), max_candidates, dtype=torch.int32, device=device)
        extra_args["candidate_indices"] = cand
        extra_args["candidate_lengths"] = cand_len

    out_idx = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
    out_val = torch.full((rows, topk), float("nan"), dtype=torch.float32, device=device)
    ref_idx = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
    ref_val = torch.full((rows, topk), float("nan"), dtype=torch.float32, device=device)

    caps = dsa_indexer.Caps(
        device=device,
        mode="decode" if rows <= 64 else "prefill",
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=num_pages,
        topk=topk,
        page_size=page_size,
        cache_format="mxfp4",
        max_candidates=max_candidates,
        reserve_sms=reserve_sms,
    )
    inv = dsa_indexer.invocation_from_tensors(
        caps,
        q_mxfp4=packed,
        q_scales=scales,
        query_weights=weights,
        index_k_cache=pool,
        page_table=page_table,
        cache_lengths=lengths,
        active_width=active_width,
        output_indices=out_idx,
        output_scores=out_val,
        **extra_args,
    )
    default_plan = dsa_indexer.plan(caps, invocation=inv)
    ident = detect_device(device).identity
    default_cfg = dt.TUNING.default_config(default_plan.query, ident)
    assert default_cfg.mxfp4.mxfp4_threads == 512
    assert default_cfg.mxfp4.mxfp4_compact_shared is True
    assert default_cfg.mxfp4.mxfp4_coop_residency == 2
    assert default_cfg.mxfp4.ctas_per_row == expected_ctas
    assert default_cfg.mxfp4.mxfp4_score_passes == expected_sp

    eff_sms = mt.effective_device_sms(default_plan.query, ident)
    w = max_candidates or width
    ref_cfg = dt.DsaIndexerConfig(
        backend="native",
        mxfp4=mt.default_fused_config(
            default_plan.query,
            ident,
            ctas_per_row=mt.default_ctas(rows, w, eff_sms),
            sms=eff_sms,
        ),
    )
    ref_plan = dsa_indexer.plan(caps, invocation=inv, override=ref_cfg)

    owned = {}

    def _make(st, idx, val, tag):
        (spec,) = st.layout.scratch_specs()
        scr = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        b = st.bind(
            scratch=scr,
            q_mxfp4=packed,
            q_scales=scales,
            query_weights=weights,
            index_k_cache=pool,
            page_table=page_table,
            cache_lengths=lengths,
            active_width=active_width,
            output_indices=idx,
            output_scores=val,
            **extra_args,
        )
        owned[tag] = (st, scr, b)
        return PreparedCall(run=lambda st=st, b=b: st.run(b))

    with PreparationSession(device=device, autotune=False, compile_workers=2) as sess:
        sess.prepare(
            (
                default_plan.request(
                    name="def",
                    prepare_call=lambda st: _make(st, out_idx, out_val, "def"),
                ),
                ref_plan.request(
                    name="ref",
                    prepare_call=lambda st: _make(st, ref_idx, ref_val, "ref"),
                ),
            )
        )
        sess.freeze()
        def_st, _, def_b = owned["def"]
        ref_st, _, ref_b = owned["ref"]

        def _assert_parity(active_bound: int) -> None:
            assert torch.all((out_idx >= 0) & (out_idx < active_bound))
            assert torch.all(out_idx[:, 1:] > out_idx[:, :-1])
            got_sorted_v = out_val.sort(dim=-1).values
            ref_sorted_v = ref_val.sort(dim=-1).values
            assert torch.equal(
                got_sorted_v.view(torch.int32), ref_sorted_v.view(torch.int32)
            )
            cutoff = ref_sorted_v[:, :1]
            got_above = torch.where(out_val > cutoff, out_idx, -1)
            ref_above = torch.where(ref_val > cutoff, ref_idx, -1)
            torch.testing.assert_close(
                got_above.sort(dim=-1).values, ref_above.sort(dim=-1).values
            )

        def_st.run(def_b)
        ref_st.run(ref_b)
        torch.cuda.synchronize()
        _assert_parity(w)

        # Capture, mutate live query weights, and replay under CUDAGraph.
        graph = torch.cuda.CUDAGraph()
        out_idx.fill_(-1)
        out_val.fill_(float("nan"))
        with torch.cuda.graph(graph):
            def_st.run(def_b)
        torch.cuda.synchronize()

        weights.neg_()
        out_idx.fill_(-1)
        out_val.fill_(float("nan"))
        ref_idx.fill_(-1)
        ref_val.fill_(float("nan"))
        graph.replay()
        ref_st.run(ref_b)
        torch.cuda.synchronize()
        _assert_parity(w)

        # Mutate live length to short partial-live (2048) and replay captured CUDAGraph.
        short_len = 2048
        lengths.fill_(short_len)
        active_width.fill_(short_len)
        if max_candidates:
            extra_args["candidate_lengths"].fill_(short_len)
        out_idx.fill_(-1)
        out_val.fill_(float("nan"))
        ref_idx.fill_(-1)
        ref_val.fill_(float("nan"))
        graph.replay()
        ref_st.run(ref_b)
        torch.cuda.synchronize()
        _assert_parity(short_len)
