"""Startup selection for W_o projection launch geometry."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os

from b12x.preparation import (
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)
from b12x.preparation._efficiency import (
    AutotuneEffort,
    capture_autotune_effort,
)


@dataclass(frozen=True, kw_only=True)
class WoProjectionQuery:
    dtype: str
    max_tokens: int
    dynamic_tokens: bool = False
    groups: int
    group_width: int
    rank: int
    hidden: int
    codegen: FrozenMapping = FrozenMapping()
    operation: str = "plain"
    heads_per_group: int | None = None
    nope_dim: int | None = None
    rope_dim: int | None = None
    return_3d: bool = False
    positions_dtype: str = "int64"
    cos_sin_dtype: str = "bfloat16"
    sfb_k_replicated: bool = False
    wo_a_tiled: bool = False
    wo_b_tiled: bool = False
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    def __post_init__(self) -> None:
        object.__setattr__(self, "codegen", FrozenMapping(self.codegen))
        object.__setattr__(
            self, "autotune_effort", AutotuneEffort(self.autotune_effort).value
        )


@dataclass(frozen=True, kw_only=True)
class WoProjectionConfig:
    backend: str = "mxfp8"
    decode_tile_n: int = 0
    wo_a_split_k: int = 1
    wo_a_warps: int = 4
    wo_b_warps: int = 4
    wo_a_tile_k: int | None = None
    wo_b_tile_k: int | None = None
    wo_a_evict_first: bool = False
    wo_b_evict_first: bool = False
    wo_a_large_m_unroll: bool | None = None
    wo_b_large_m_unroll: bool | None = None
    programmatic_serialization: bool = False


def _wo_dense_autotune_enabled() -> bool:
    return os.environ.get("B12X_WO_DENSE_AUTOTUNE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _dense_autotune_geometry(query, device):
    """Return dense autotuning metadata for SM120 prefill WO, or None if ineligible."""
    if not (
        _wo_dense_autotune_enabled()
        and device is not None
        and device.compute_capability == (12, 0)
        and query.dtype == "bfloat16"
        and query.max_tokens >= 64
        and not query.wo_a_tiled
        and not query.wo_b_tiled
        and not query.sfb_k_replicated
        and query.group_width % 128 == 0
        and (query.groups * query.rank) % 128 == 0
        and query.rank >= 64
        and query.hidden >= 64
    ):
        return None
    import cutlass
    from b12x._lib.dense_gemm.config import _dense_gemm_policy_for
    from b12x._lib.dense_gemm.policy import (
        _select_default_dense_gemm_plan,
        _select_mxfp8_tile_k,
    )

    sm_count = device.sm_count
    m = query.max_tokens
    plan_a = _select_default_dense_gemm_plan(
        m,
        query.rank,
        query.group_width,
        sm_count,
        is_mxfp8=True,
        expected_m=m,
        batch=query.groups,
    )
    plan_b = _select_default_dense_gemm_plan(
        m,
        query.hidden,
        query.groups * query.rank,
        sm_count,
        is_mxfp8=True,
        expected_m=m,
        batch=1,
    )
    if (
        plan_a.load_path != "tma"
        or plan_a.swap_ab
        or plan_b.load_path != "tma"
        or plan_b.swap_ab
    ):
        return None
    def_a_tk = _select_mxfp8_tile_k(
        m, query.rank, query.group_width, m, sm_count, batch=query.groups
    )
    if plan_a.mma_tiler_mn[0] != 128 and query.group_width % 128 == 0:
        def_a_tk = 128
    def_b_tk = _select_mxfp8_tile_k(
        m, query.hidden, query.groups * query.rank, m, sm_count, batch=1
    )
    if plan_b.mma_tiler_mn[0] != 128 and (query.groups * query.rank) % 128 == 0:
        def_b_tk = 128
    policy_a = _dense_gemm_policy_for(
        m=m,
        n=query.rank,
        k=query.group_width,
        l=query.groups,
        ab_dtype=cutlass.Float8E4M3FN,
        c_dtype=cutlass.BFloat16,
        mma_tiler_mn=plan_a.mma_tiler_mn,
        cluster_shape_mn=(1, 1),
        sm_count=sm_count,
        tile_k=def_a_tk,
        expected_m=m,
        generalize_mxfp8_split_k=True,
    )
    policy_b = _dense_gemm_policy_for(
        m=m,
        n=query.hidden,
        k=query.groups * query.rank,
        l=1,
        ab_dtype=cutlass.Float8E4M3FN,
        c_dtype=cutlass.BFloat16,
        mma_tiler_mn=plan_b.mma_tiler_mn,
        cluster_shape_mn=(1, 1),
        sm_count=sm_count,
        tile_k=def_b_tk,
        expected_m=m,
        generalize_mxfp8_split_k=True,
    )
    if policy_a.split_k_slices != 1 or policy_b.split_k_slices != 1:
        return None
    a_tile_ks = (64, 128) if plan_a.mma_tiler_mn[0] == 128 else (128,)
    b_tile_ks = (64, 128) if plan_b.mma_tiler_mn[0] == 128 else (128,)
    return {
        "a_tile_ks": a_tile_ks,
        "b_tile_ks": b_tile_ks,
        "def_a_tk": def_a_tk,
        "def_b_tk": def_b_tk,
        "def_a_unroll": bool(policy_a.large_m_unroll),
        "def_b_unroll": bool(policy_b.large_m_unroll),
    }


def _a16_tc_gemv_eligible(query, device):
    return (
        device is not None
        and device.compute_capability in ((12, 0), (12, 1))
        and query.dtype == "bfloat16"
        and not query.wo_a_tiled
        and not query.wo_b_tiled
        and not query.sfb_k_replicated
        and 1 <= query.max_tokens <= 32
        and query.group_width % 64 == 0
        and (query.groups * query.rank) % 64 == 0
        and query.rank % 16 == 0
        and query.hidden % 8 == 0
        and (
            query.operation == "plain"
            or (
                query.nope_dim % 16 == 0
                and query.rope_dim % 16 == 0
                and query.cos_sin_dtype == "float32"
            )
        )
    )


def _decode_domain(query):
    return (
        not query.dynamic_tokens
        and query.dtype == "bfloat16"
        and 1 <= query.max_tokens <= 8
        and query.groups * query.rank % 128 == 0
        and (query.groups == 1 or query.rank % 32 == 0)
    )


def _decode_tuning_geometry(query):
    return _decode_domain(query) and (
        query.groups,
        query.group_width,
        query.rank,
        query.hidden,
    ) == (2, 4096, 1024, 5120)


def _validate_query(query, device):
    if not isinstance(query, WoProjectionQuery):
        raise TypeError("WO query must be WoProjectionQuery")
    if query.dtype not in ("bfloat16", "float16"):
        raise TypeError("WO input must be BF16 or FP16")
    if any(
        type(value) is not int or value <= 0
        for value in (
            query.max_tokens,
            query.groups,
            query.group_width,
            query.rank,
            query.hidden,
        )
    ):
        raise ValueError("WO geometry must contain positive integer dimensions")
    if type(query.dynamic_tokens) is not bool:
        raise TypeError("WO dynamic_tokens must be a boolean")
    if any(
        type(value) is not bool
        for value in (query.sfb_k_replicated, query.wo_a_tiled, query.wo_b_tiled)
    ):
        raise TypeError("WO packed-weight contracts must be boolean")
    if query.wo_a_tiled and (query.groups, query.rank, query.group_width) != (
        4,
        1024,
        4096,
    ):
        raise ValueError("tiled WO-A requires four packed 1024-by-4096 weight groups")
    if query.wo_b_tiled and (query.hidden, query.groups * query.rank) != (4096, 4096):
        raise ValueError("tiled WO-B requires the packed 4096-by-4096 weight layout")
    if query.operation not in ("plain", "inv_rope"):
        raise ValueError("WO operation must be plain or inv_rope")
    if query.operation == "inv_rope" and (
        any(
            type(value) is not int or value <= 0
            for value in (query.heads_per_group, query.nope_dim, query.rope_dim)
        )
        or query.heads_per_group * (query.nope_dim + query.rope_dim)
        != query.group_width
        or query.rope_dim % 2
        or query.positions_dtype not in ("int32", "int64")
        or query.cos_sin_dtype not in ("bfloat16", "float16", "float32")
    ):
        raise ValueError("inverse-RoPE WO geometry or pointer dtypes are invalid")


def _validate(query, config, device):
    if not isinstance(config, WoProjectionConfig) or config.backend not in (
        "mxfp8",
        "a16_tc_gemv",
    ):
        raise ValueError("WO projection requires an MXFP8 or A16 TC-GEMV configuration")
    if config.backend == "a16_tc_gemv":
        if not _a16_tc_gemv_eligible(query, device):
            raise ValueError("WO A16 TC-GEMV backend is ineligible for this query")
        if (
            type(config.decode_tile_n) is not int
            or config.decode_tile_n not in (16, 32)
            or type(config.wo_a_split_k) is not int
            or config.wo_a_split_k not in (1, 2, 4)
            or (query.group_width // 64) % config.wo_a_split_k != 0
            or type(config.wo_a_warps) is not int
            or config.wo_a_warps not in (4, 8)
            or type(config.wo_b_warps) is not int
            or config.wo_b_warps not in (4, 8)
            or config.wo_a_tile_k is not None
            or config.wo_b_tile_k is not None
            or config.wo_a_evict_first
            or config.wo_b_evict_first
            or config.wo_a_large_m_unroll is not None
            or config.wo_b_large_m_unroll is not None
            or config.programmatic_serialization
        ):
            raise ValueError("invalid WO A16 TC-GEMV configuration")
        return
    if config.wo_a_split_k != 1 or config.wo_a_warps != 4 or config.wo_b_warps != 4:
        raise ValueError("WO A16 TC-GEMV knobs require backend='a16_tc_gemv'")
    if type(config.decode_tile_n) is not int or config.decode_tile_n not in (
        0,
        64,
        128,
    ):
        raise ValueError("WO decode_tile_n must be 0, 64 or 128")
    if config.decode_tile_n and not _decode_domain(query):
        raise ValueError("WO decode tile requires static BF16 M1..8 and aligned K/span")
    override = query.codegen.get("wo_b_fused_tile", "")
    if override and config.decode_tile_n not in (0, int(override.split("x")[1])):
        raise ValueError("WO decode tile conflicts with the captured tile control")
    has_dense_override = (
        config.wo_a_tile_k is not None
        or config.wo_b_tile_k is not None
        or config.wo_a_evict_first
        or config.wo_b_evict_first
        or config.wo_a_large_m_unroll is not None
        or config.wo_b_large_m_unroll is not None
        or config.programmatic_serialization
    )
    if (
        type(config.wo_a_evict_first) is not bool
        or type(config.wo_b_evict_first) is not bool
        or type(config.programmatic_serialization) is not bool
        or (
            config.wo_a_large_m_unroll is not None
            and type(config.wo_a_large_m_unroll) is not bool
        )
        or (
            config.wo_b_large_m_unroll is not None
            and type(config.wo_b_large_m_unroll) is not bool
        )
    ):
        raise ValueError("WO dense launch flags must be booleans or None")
    if has_dense_override:
        dense_geo = _dense_autotune_geometry(query, device)
        if dense_geo is None:
            raise ValueError(
                "WO dense launch overrides require SM120 BF16 prefill (max_tokens >= 64)"
            )
        if config.wo_a_tile_k is not None and (
            type(config.wo_a_tile_k) is not int
            or config.wo_a_tile_k not in dense_geo["a_tile_ks"]
        ):
            raise ValueError("invalid wo_a_tile_k for WO dense configuration")
        if config.wo_b_tile_k is not None and (
            type(config.wo_b_tile_k) is not int
            or config.wo_b_tile_k not in dense_geo["b_tile_ks"]
        ):
            raise ValueError("invalid wo_b_tile_k for WO dense configuration")
        eff_a_tk = (
            dense_geo["def_a_tk"]
            if config.wo_a_tile_k is None
            else config.wo_a_tile_k
        )
        eff_b_tk = (
            dense_geo["def_b_tk"]
            if config.wo_b_tile_k is None
            else config.wo_b_tile_k
        )
        if config.programmatic_serialization and (eff_a_tk != 128 or eff_b_tk != 128):
            raise ValueError(
                "WO programmatic_serialization requires tile_k=128 on both wo_a and wo_b"
            )


def _default(query, device):
    if (
        _a16_tc_gemv_eligible(query, device)
        and not query.dynamic_tokens
        and query.operation == "inv_rope"
        and query.cos_sin_dtype == "float32"
    ):
        wo_b_tn = 32 if query.max_tokens >= 25 else 16
        warps = 8 if query.max_tokens <= 8 else 4
        return WoProjectionConfig(
            backend="a16_tc_gemv",
            decode_tile_n=wo_b_tn,
            wo_a_split_k=1,
            wo_a_warps=warps,
            wo_b_warps=warps,
        )
    dense_geo = _dense_autotune_geometry(query, device)
    if dense_geo is not None:
        return WoProjectionConfig(
            wo_a_tile_k=dense_geo["def_a_tk"],
            wo_b_tile_k=dense_geo["def_b_tk"],
            wo_a_evict_first=False,
            wo_b_evict_first=False,
            wo_a_large_m_unroll=dense_geo["def_a_unroll"],
            wo_b_large_m_unroll=dense_geo["def_b_unroll"],
            programmatic_serialization=False,
        )
    if not _decode_tuning_geometry(query):
        return WoProjectionConfig()
    override = query.codegen.get("wo_b_fused_tile", "")
    tile_n = (
        int(override.split("x")[1])
        if override
        else (64 if query.max_tokens == 1 else 128)
    )
    return WoProjectionConfig(decode_tile_n=tile_n)


def _parameters(query, device):
    override = query.codegen.get("wo_b_fused_tile", "")
    mxfp8_tiles = (0, int(override.split("x")[1])) if override else (0, 64, 128)
    mxfp8_tiles = mxfp8_tiles if _decode_domain(query) else (0,)
    a16_ok = (
        _a16_tc_gemv_eligible(query, device)
        and query.operation == "inv_rope"
        and query.cos_sin_dtype == "float32"
    )
    dense_geo = _dense_autotune_geometry(query, device)
    a16_tiles = (16, 32) if query.max_tokens >= 17 else (16,)
    a16_splits = [1]
    if a16_ok and query.groups * ((query.rank + 15) // 16) <= 192:
        for sk in (2, 4):
            if (query.group_width // 64) % sk == 0:
                a16_splits.append(sk)
    a16_splits = tuple(a16_splits)
    backends = ("mxfp8", "a16_tc_gemv") if a16_ok else ("mxfp8",)
    all_tiles = tuple(dict.fromkeys((*mxfp8_tiles, *(a16_tiles if a16_ok else ()))))

    def eligible(choice):
        if choice["backend"] == "mxfp8":
            base_ok = (
                choice["decode_tile_n"] in mxfp8_tiles
                and choice["wo_a_split_k"] == 1
                and choice["wo_a_warps"] == 4
                and choice["wo_b_warps"] == 4
            )
            if not base_ok:
                return False
            if dense_geo is None:
                return (
                    choice["wo_a_tile_k"] is None
                    and choice["wo_b_tile_k"] is None
                    and not choice["wo_a_evict_first"]
                    and not choice["wo_b_evict_first"]
                    and choice["wo_a_large_m_unroll"] is None
                    and choice["wo_b_large_m_unroll"] is None
                    and not choice["programmatic_serialization"]
                )
            if choice["programmatic_serialization"] and (
                choice["wo_a_tile_k"] != 128 or choice["wo_b_tile_k"] != 128
            ):
                return False
            return True
        return (
            a16_ok
            and choice["decode_tile_n"] in a16_tiles
            and choice["wo_a_split_k"] in a16_splits
            and choice["wo_a_warps"] in (4, 8)
            and choice["wo_b_warps"] in (4, 8)
            and choice["wo_a_tile_k"] is None
            and choice["wo_b_tile_k"] is None
            and not choice["wo_a_evict_first"]
            and not choice["wo_b_evict_first"]
            and choice["wo_a_large_m_unroll"] is None
            and choice["wo_b_large_m_unroll"] is None
            and not choice["programmatic_serialization"]
        )

    def prefer_a16(choice):
        # Single-launch grouped A16 TC-GEMV streams WO-A and WO-B once from DRAM
        # without activation quantization, consistently beating MXFP8 DenseGemm
        # in cold DRAM for M <= 32 even when hot-L2 single-layer tuning prefers MXFP8.
        return not a16_ok or query.dynamic_tokens or choice["backend"] == "a16_tc_gemv"

    def compact_dense_search(choice):
        if dense_geo is None or choice["backend"] != "mxfp8":
            return True
        if choice["wo_a_evict_first"] != choice["wo_b_evict_first"]:
            return False
        if choice["wo_a_large_m_unroll"] != choice["wo_b_large_m_unroll"] and not (
            choice["wo_a_large_m_unroll"] == dense_geo["def_a_unroll"]
            and choice["wo_b_large_m_unroll"] == dense_geo["def_b_unroll"]
        ):
            return False
        return True

    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "backend": backends,
            "decode_tile_n": all_tiles,
            "wo_a_split_k": a16_splits if a16_ok else (1,),
            "wo_a_warps": (4, 8) if a16_ok else (4,),
            "wo_b_warps": (4, 8) if a16_ok else (4,),
            "wo_a_tile_k": dense_geo["a_tile_ks"] if dense_geo is not None else (None,),
            "wo_b_tile_k": dense_geo["b_tile_ks"] if dense_geo is not None else (None,),
            "wo_a_evict_first": (False, True) if dense_geo is not None else (False,),
            "wo_b_evict_first": (False, True) if dense_geo is not None else (False,),
            "wo_a_large_m_unroll": (False, True) if dense_geo is not None else (None,),
            "wo_b_large_m_unroll": (False, True) if dense_geo is not None else (None,),
            "programmatic_serialization": (
                (False, True) if dense_geo is not None else (False,)
            ),
        },
        predicates=(eligible,),
        efficiency_predicates=(prefer_a16, compact_dense_search),
        autotune_effort=query.autotune_effort,
    )


TUNING = TuningContract(
    component_id="gemm.wo_projection",
    query_schema_version=23,
    config_schema_version=24,
    query_fields=frozenset(WoProjectionQuery.__dataclass_fields__),
    config_fields=frozenset(WoProjectionConfig.__dataclass_fields__),
    encode_query=lambda query: {
        name: getattr(query, name) for name in query.__dataclass_fields__
    },
    encode_config=asdict,
    decode_config=lambda payload: WoProjectionConfig(**dict(payload)),
    validate_query=_validate_query,
    validate_config=_validate,
    default_config=_default,
    knobs=(
        Knob(
            name="backend",
            values=("mxfp8", "a16_tc_gemv"),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(name="decode_tile_n", values=None, binding=ParameterBinding.COMPILE),
        Knob(name="wo_a_split_k", values=(1, 2, 4), binding=ParameterBinding.COMPILE),
        Knob(name="wo_a_warps", values=(4, 8), binding=ParameterBinding.COMPILE),
        Knob(name="wo_b_warps", values=(4, 8), binding=ParameterBinding.COMPILE),
        Knob(
            name="wo_a_tile_k",
            values=(None, 64, 128),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_b_tile_k",
            values=(None, 64, 128),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_a_evict_first",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_b_evict_first",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_a_large_m_unroll",
            values=(None, False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_b_large_m_unroll",
            values=(None, False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="programmatic_serialization",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
        ),
    ),
    candidate_contract_version=11,
    parameters=_parameters,
    materialize=lambda query, device, choice: WoProjectionConfig(**dict(choice)),
)


__all__ = ["TUNING", "WoProjectionConfig", "WoProjectionQuery"]
