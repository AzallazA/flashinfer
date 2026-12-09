"""Startup selection for unquantized BF16 and FP32 projections."""

import math
import os
from dataclasses import asdict, dataclass, field, fields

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
class GemvQuery:
    source_dtype: str
    weight_dtype: str
    max_rows: int
    in_features: int
    out_features: int
    source_contiguous: bool
    source_aligned: bool
    weight_contiguous: bool
    weight_aligned: bool
    output_dtype: str = "bfloat16"
    output_contiguous: bool = True
    output_aligned: bool = True
    bias_dtype: str | None = None
    alpha: float = 1.0
    codegen: FrozenMapping | None = None
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    def __post_init__(self):
        object.__setattr__(
            self, "autotune_effort", AutotuneEffort(self.autotune_effort).value
        )
        if type(self.alpha) in (int, float):
            object.__setattr__(self, "alpha", float(self.alpha))
        object.__setattr__(
            self,
            "codegen",
            _codegen_snapshot()
            if self.codegen is None
            else FrozenMapping(self.codegen),
        )


_PREFILL_TK128_TILES = (
    (16, 64, 128, 1, 2),
    (48, 64, 128, 3, 2),
    (64, 64, 128, 4, 2),
    (128, 64, 128, 4, 2),
)

_PREFILL_ROUTER_TILES = (
    (64, 64, 64, 2, 2),
    (64, 64, 64, 4, 2),
    (64, 128, 64, 4, 2),
    (64, 128, 64, 2, 4),
    (48, 64, 64, 3, 2),
    (48, 64, 128, 3, 2),
    (64, 64, 128, 4, 2),
    (128, 64, 128, 4, 2),
)

_PREFILL_VALID_TILES = tuple(dict.fromkeys((*_PREFILL_TK128_TILES, *_PREFILL_ROUTER_TILES)))


@dataclass(frozen=True, kw_only=True)
class GemvConfig:
    backend: str
    rows_per_tile: int = 8
    block_threads: int = 128
    split_k: int = 1
    prefill_tile: tuple[int, int, int, int, int] | None = None

    def __post_init__(self):
        if self.prefill_tile is not None and not isinstance(self.prefill_tile, tuple):
            object.__setattr__(
                self, "prefill_tile", tuple(int(v) for v in self.prefill_tile)
            )


def validate_query(query):
    if not isinstance(query, GemvQuery):
        raise TypeError("projection query must be GemvQuery")
    if any(
        dtype not in ("bfloat16", "float32")
        for dtype in (
            query.source_dtype,
            query.weight_dtype,
            query.output_dtype,
        )
    ) or query.bias_dtype not in (None, "bfloat16", "float32"):
        raise ValueError("unquantized projection requires BF16 or FP32 operands")
    if (
        not 0 < query.max_rows < 2**31
        or min(query.in_features, query.out_features) <= 0
    ):
        raise ValueError(
            "projection geometry must be positive and row capacity fit Int32"
        )
    for name in (
        "source_contiguous",
        "source_aligned",
        "weight_contiguous",
        "weight_aligned",
        "output_contiguous",
        "output_aligned",
    ):
        if type(getattr(query, name)) is not bool:
            raise TypeError(f"projection {name} must be a boolean")
    if type(query.alpha) is not float or not math.isfinite(query.alpha):
        raise ValueError("projection alpha must be a finite float")
    if query.codegen != _codegen_snapshot():
        raise ValueError(
            "projection declaration code-generation controls differ from the loaded environment"
        )


def _mma_eligible(query):
    return query.source_dtype == query.weight_dtype == "bfloat16"


def _mma_preferred(query):
    return query.out_features >= 256 and query.in_features >= 16


def _tc_eligible(query):
    from ._tensor_core import TC_K_MULTIPLE, bf16_tc_gemv_max_rows

    return (
        query.source_dtype == query.weight_dtype == "bfloat16"
        and query.output_dtype in ("bfloat16", "float32")
        and query.bias_dtype is None
        and query.max_rows <= bf16_tc_gemv_max_rows()
        and query.in_features % TC_K_MULTIPLE == 0
        and query.source_contiguous
        and query.source_aligned
        and query.weight_contiguous
        and query.weight_aligned
        and query.output_contiguous
    )


def _torch_eligible(query):
    if query.source_dtype != "bfloat16" or query.weight_dtype != "bfloat16":
        return False
    if query.output_dtype == "bfloat16":
        return query.bias_dtype in (None, "bfloat16")
    import torch

    return (
        query.output_dtype == "float32"
        and query.bias_dtype is None
        and hasattr(torch.ops.aten.mm, "dtype_out")
    )


def _prefill_eligible(query):
    return (
        query.bias_dtype is None
        and query.source_dtype == query.weight_dtype == "bfloat16"
        and query.in_features % 64 == 0
        and query.source_contiguous
        and query.source_aligned
        and query.weight_contiguous
        and query.weight_aligned
        and query.output_contiguous
        and query.output_aligned
    )


def _device_sm_count(device) -> int | None:
    if device is None:
        return None
    sm_count = getattr(device, "sm_count", None)
    if sm_count is None:
        identity = getattr(device, "identity", None)
        sm_count = getattr(identity, "sm_count", None)
    if isinstance(sm_count, bool) or not isinstance(sm_count, int) or sm_count <= 0:
        return None
    return sm_count


_BF16_GEMV_LARGE_M_OPT_ENV = "B12X_BF16_GEMV_LARGE_M_OPT"
_BF16_PREFILL_ROUTER_RACE_ENV = "B12X_BF16_PREFILL_ROUTER_RACE"
_BF16_GEMV_SMALLN_PREFER_TC_M4_ENV = "B12X_BF16_GEMV_SMALLN_PREFER_TC_M4"
_BF16_SMALLN_PREFER_TC_MAX_M_ENV = "B12X_BF16_SMALLN_PREFER_TC_MAX_M"


def bf16_smalln_prefer_tc_max_m() -> int:
    """Return max_rows threshold for small-N TC-GEMV preference (env B12X_BF16_SMALLN_PREFER_TC_MAX_M, default 4)."""
    raw = os.environ.get(_BF16_SMALLN_PREFER_TC_MAX_M_ENV)
    if raw is None or not raw.strip():
        return 4
    try:
        value = int(raw.strip(), 0)
    except ValueError:
        return 4
    return max(0, value)


def _codegen_snapshot() -> FrozenMapping:
    snap: dict[str, object] = {}
    max_m = bf16_smalln_prefer_tc_max_m()
    if max_m != 4:
        snap["smalln_prefer_tc_max_m"] = max_m
    return FrozenMapping(snap)


def bf16_gemv_smalln_prefer_tc_m4_enabled() -> bool:
    """Exclude SIMT for M=4, K>=4096, N<=64 BF16 shapes (e.g. attention.index_weight) so 32-CTA tc wins (W30.10 S4.5)."""
    return os.environ.get(_BF16_GEMV_SMALLN_PREFER_TC_M4_ENV, "1").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


def bf16_gemv_large_m_opt_enabled() -> bool:
    """Opt-in SM120 Bf16PrefillKernel default for non-16-aligned large-N M>=24."""
    return os.environ.get(_BF16_GEMV_LARGE_M_OPT_ENV, "0").strip().lower() in (
        "1",
        "true",
        "on",
        "yes",
    )


def bf16_prefill_router_race_enabled() -> bool:
    """SM120 Bf16PrefillKernel race for prefill router & compress shapes (Gate 2: nvjet won 3/3 -> default OFF)."""
    return os.environ.get(_BF16_PREFILL_ROUTER_RACE_ENV, "0").strip().lower() not in (
        "",
        "0",
        "false",
        "off",
        "no",
    )


def _weight_bytes(query) -> int:
    elem_bytes = 4 if query.weight_dtype == "float32" else 2
    return query.in_features * query.out_features * elem_bytes


def _small_n_excludes_torch(query, weight_bytes: int) -> bool:
    """Block cuBLASLt 2-kernel split-K on small-N BF16 shapes where single-launch tc is eligible (M<=64, DN28-5)."""
    from ._tensor_core import bf16_tc_gemv_max_rows

    return (
        _tc_eligible(query)
        and query.source_dtype == query.weight_dtype == "bfloat16"
        and query.out_features <= 512
        and query.max_rows <= bf16_tc_gemv_max_rows()
        and weight_bytes <= (16 << 20)
    )


def _wide_lm_head_excludes_torch(query) -> bool:
    """Prune cuBLASLt Kernel2 for wide-N LM head M=17..64 when Bf16PrefillKernel is eligible (DN27-8)."""
    return (
        _prefill_eligible(query)
        and query.out_features >= 32768
        and 17 <= query.max_rows <= 64
        and query.in_features >= 1024
    )


def default_config(query, device):
    sm_count = _device_sm_count(device)
    weight_bytes = _weight_bytes(query)
    small_n_no_torch = _small_n_excludes_torch(query, weight_bytes)
    wide_lm_no_torch = _wide_lm_head_excludes_torch(query)
    tc_excludes_torch = _tc_eligible(query) and (
        (query.max_rows <= 16 and weight_bytes <= (128 << 20)) or small_n_no_torch
    )
    if tc_excludes_torch:
        n_blocks = (query.out_features + 15) // 16
        tc_splits = _tc_split_k_candidates(query, device)
        if (
            sm_count is not None
            and sm_count >= 96
            and n_blocks < sm_count // 2
            and any(sk > 1 for sk in tc_splits)
        ):
            dram_floor = (
                96
                if (
                    weight_bytes >= (1 << 20)
                    and any(n_blocks * sk >= 96 for sk in tc_splits if sk > 1)
                )
                else 0
            )
            sparse_wave2_max_ctas = (
                (sm_count * 5) // 4
                if (
                    sm_count >= 128
                    and any(
                        dram_floor <= n_blocks * sk <= sm_count
                        for sk in tc_splits
                    )
                )
                else 0
            )
            eligible_splits = tuple(
                sk
                for sk in tc_splits
                if not (n_blocks >= 96 and sk > 1)
                and not (sk > 1 and dram_floor > 0 and n_blocks * sk < dram_floor)
                and not (
                    sparse_wave2_max_ctas > 0
                    and sm_count < n_blocks * sk < sparse_wave2_max_ctas
                )
            )
            target_ctas = max(min(96, sm_count // 2), dram_floor)
            if eligible_splits:
                best_sk = next(
                    (sk for sk in eligible_splits if n_blocks * sk >= target_ctas),
                    eligible_splits[-1],
                )
                return GemvConfig(backend="tc", split_k=best_sk)
        if query.max_rows > 8:
            # efficiency_predicates prunes backend="torch" whenever
            # tc_excludes_torch holds regardless of sm_count.
            # _tc_split_k_candidates returns a non-empty ascending tuple with 1
            # first whenever present (out_features >= 497 / n_blocks >= 32 or no
            # legal split_k > 1), so tc_splits[0] yields split_k=1 when legal and
            # otherwise the smallest legal split_k > 1 (e.g., out_features <= 496
            # on <96-SM / device=None).
            return GemvConfig(backend="tc", split_k=tc_splits[0])
    if wide_lm_no_torch:
        if query.in_features % 128 == 0:
            opt_tile = (
                (48, 64, 128, 3, 2) if query.max_rows <= 48 else (64, 64, 128, 4, 2)
            )
            return GemvConfig(backend="prefill", prefill_tile=opt_tile)
        return GemvConfig(backend="prefill", prefill_tile=None)
    if (
        bf16_gemv_large_m_opt_enabled()
        and _prefill_eligible(query)
        and query.max_rows >= 17
        and query.max_rows % 16 != 0
        and query.out_features >= 8192
        and query.in_features >= 1024
        and query.in_features % 128 == 0
    ):
        opt_tile = (
            (48, 64, 128, 3, 2) if query.max_rows <= 48 else (64, 64, 128, 4, 2)
        )
        return GemvConfig(backend="prefill", prefill_tile=opt_tile)
    if (
        _torch_eligible(query)
        and query.max_rows > 8
        and not tc_excludes_torch
        and not small_n_no_torch
    ):
        return GemvConfig(backend="torch")
    n_tiles = (query.out_features + 63) // 64
    minimum_mma_rows = 24 if n_tiles >= 64 else ((64 + n_tiles - 1) // n_tiles) * 32
    if (
        _mma_eligible(query)
        and _mma_preferred(query)
        and query.max_rows >= minimum_mma_rows
    ):
        return GemvConfig(backend="mma")
    rows_per_tile = 8
    if (
        query.source_dtype == query.weight_dtype == "bfloat16"
        and query.in_features == 5120
        and query.out_features in (32, 384, 512)
        and query.max_rows <= 8
        and query.source_contiguous
        and query.source_aligned
        and query.weight_contiguous
        and query.weight_aligned
    ):
        rows_per_tile = 2 if query.out_features == 32 else 4
    return GemvConfig(backend="simt", rows_per_tile=rows_per_tile)


def _tc_split_k_candidates(query, device=None):
    from ._tensor_core import TC_SPLIT_K_VALUES, tc_chunk_k

    sm_count = _device_sm_count(device)
    n_blocks = (query.out_features + 15) // 16
    chunks = query.in_features // tc_chunk_k(query.in_features)
    max_ctas = (
        max(96, 2 * int(sm_count))
        if (sm_count is not None and sm_count <= 64)
        else 1024
    )
    cands = []
    if n_blocks >= 32:
        cands.append(1)
    min_ctas = 16 if n_blocks < 8 else 32
    if n_blocks <= 256:
        for sk in TC_SPLIT_K_VALUES:
            if sk == 1:
                continue
            if chunks % sk == 0 and min_ctas <= n_blocks * sk <= max_ctas:
                cands.append(sk)
    if not cands:
        cands.append(1)
    return tuple(cands)


def _validate_query(query, device):
    validate_query(query)


def validate_config(query, config, device):
    from ._tensor_core import TC_SPLIT_K_VALUES, tc_chunk_k

    if not isinstance(config, GemvConfig):
        raise TypeError("projection config must be GemvConfig")
    if config.backend != "prefill" and config.prefill_tile is not None:
        raise ValueError("prefill_tile only configures prefill projection")
    if config.backend in ("simt", "mixed_vector"):
        if config.backend == "mixed_vector" and not (
            query.source_dtype == "bfloat16" and query.weight_dtype == "float32"
        ):
            raise ValueError(
                "mixed vector projection requires BF16 source and FP32 weights"
            )
        if type(config.rows_per_tile) is not int or config.rows_per_tile not in (
            1,
            2,
            4,
            8,
        ):
            raise ValueError("SIMT projection rows_per_tile must be 1, 2, 4 or 8")
        if type(config.block_threads) is not int or config.block_threads not in (
            128,
            256,
        ):
            raise ValueError("SIMT projection block_threads must be 128 or 256")
        if config.split_k != 1:
            raise ValueError("split_k only configures tensor-core projection")
        return
    if config.rows_per_tile != 8:
        raise ValueError("rows_per_tile only configures SIMT projection")
    if config.block_threads != 128:
        raise ValueError("block_threads only configures SIMT projection")
    if config.backend == "tc":
        if not _tc_eligible(query):
            raise ValueError("projection backend 'tc' is ineligible for this query")
        chunks = query.in_features // tc_chunk_k(query.in_features)
        if (
            type(config.split_k) is not int
            or config.split_k not in TC_SPLIT_K_VALUES
            or chunks % config.split_k != 0
        ):
            raise ValueError("invalid split_k for tensor-core projection")
        return
    if config.split_k != 1:
        raise ValueError("split_k only configures tensor-core projection")
    if config.backend == "mma" and _mma_eligible(query):
        return
    if config.backend == "torch" and _torch_eligible(query):
        return
    if config.backend == "prefill" and _prefill_eligible(query):
        if config.prefill_tile is not None and (
            config.prefill_tile not in _PREFILL_VALID_TILES
            or query.in_features % config.prefill_tile[2] != 0
        ):
            raise ValueError("invalid prefill_tile for BF16 prefill projection")
        return
    raise ValueError(
        f"projection backend {config.backend!r} is ineligible for this query"
    )


def _parameters(query, device):
    backends = ["simt"]
    if query.source_dtype == "bfloat16" and query.weight_dtype == "float32":
        backends.append("mixed_vector")
    if _mma_eligible(query):
        backends.append("mma")
    tc_splits = (1,)
    if _tc_eligible(query):
        backends.append("tc")
        tc_splits = _tc_split_k_candidates(query, device)
    if _prefill_eligible(query):
        backends.append("prefill")
    if _torch_eligible(query):
        backends.append("torch")
    split_values = tuple(dict.fromkeys((1, *tc_splits)))

    def eligible(choice):
        if choice["backend"] in ("simt", "mixed_vector"):
            return choice["split_k"] == 1
        if choice["backend"] == "tc":
            return (
                choice["rows_per_tile"] == 8
                and choice["block_threads"] == 128
                and choice["split_k"] in tc_splits
            )
        return (
            choice["rows_per_tile"] == 8
            and choice["block_threads"] == 128
            and choice["split_k"] == 1
        )

    sm_count = _device_sm_count(device)
    n_blocks = (query.out_features + 15) // 16
    weight_bytes = _weight_bytes(query)
    min_dram_ctas = (
        96
        if (
            sm_count is not None
            and sm_count >= 96
            and weight_bytes >= (1 << 20)
            and any(n_blocks * sk >= 96 for sk in tc_splits if sk > 1)
        )
        else 0
    )
    # On high-SM GPUs (>=128 SMs), a split_k whose grid barely spills past one
    # full SM wave (e.g., 24 * 8 = 192 CTAs on 188 SMs -> 4-CTA wave-2 tail)
    # suffers tail-wave latency and lower warp utilization when a clean 1-wave
    # split_k (e.g., 24 * 5 = 120 CTAs, 8 warps/CTA) is available.
    sparse_wave2_max_ctas = (
        (sm_count * 5) // 4
        if (
            sm_count is not None
            and sm_count >= 128
            and any(
                min_dram_ctas <= n_blocks * sk <= sm_count
                for sk in tc_splits
            )
        )
        else 0
    )

    small_n_no_torch = _small_n_excludes_torch(query, weight_bytes)
    wide_lm_no_torch = _wide_lm_head_excludes_torch(query)
    smalln_prefer_tc_m4 = (
        bf16_gemv_smalln_prefer_tc_m4_enabled()
        and _tc_eligible(query)
        and 4 <= query.max_rows <= bf16_smalln_prefer_tc_max_m()
        and query.in_features >= 4096
        and query.out_features <= 64
        and any(sk > 1 for sk in tc_splits)
    )
    from ._tensor_core import bf16_tc_gemv_max_rows

    small_n_mid_m_tc_fallback = (
        small_n_no_torch and query.max_rows > bf16_tc_gemv_max_rows()
    )
    prefill_large = (
        query.max_rows >= 17
        and query.out_features >= 8192
        and query.in_features >= 1024
    )
    prefill_router = (
        bf16_prefill_router_race_enabled()
        and query.max_rows >= 256
        and 128 <= query.out_features < 8192
        and query.in_features >= 1024
        and query.in_features % 128 == 0
    )
    prefill_tiles = (
        (None, *_PREFILL_TK128_TILES)
        if (prefill_large and query.in_features % 128 == 0)
        else (None, *_PREFILL_ROUTER_TILES)
        if prefill_router
        else (None,)
    )

    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "backend": tuple(backends),
            "split_k": split_values,
            "prefill_tile": prefill_tiles,
        },
        predicates=(eligible,),
        # Large-N prefill projections (M >= 17, N >= 8192, K >= 1024) expose
        # compact tk=128 TMA configs alongside torch; smaller shapes prune the
        # legacy tk=64 prefill kernel outside audit (except small-N M=33..64
        # where cuBLASLt split-K is blocked and tc_gemv max_rows=32 is exceeded).
        # Likewise, for small-M decode shapes (M <= 16, weight_bytes <= 128 MiB L2)
        # where single-launch TC-GEMV is eligible, hot-L2 benchmarking over-favors
        # cuBLASLt two-kernel split-K which is slower in cold DRAM across
        # model layers. Small-N shapes (N <= 512, M <= 64, weight <= 16 MiB) also
        # block cuBLASLt 2-kernel split-K (DN27-7). For wide LM head shapes
        # (N >= 32768, 17 <= M <= 64) when Bf16PrefillKernel is eligible, cuBLASLt
        # Kernel2 is pruned (DN27-8).
        efficiency_predicates=(
            lambda choice: (
                (
                    choice["backend"] != "mma"
                    or _mma_preferred(query)
                    or small_n_mid_m_tc_fallback
                )
                and (
                    choice["backend"] != "prefill"
                    or (
                        prefill_large
                        and (
                            choice["prefill_tile"] is not None
                            if query.in_features % 128 == 0
                            else choice["prefill_tile"] is None
                        )
                    )
                    or (prefill_router and choice["prefill_tile"] is not None)
                    or (small_n_mid_m_tc_fallback and choice["prefill_tile"] is None)
                )
                and not (
                    smalln_prefer_tc_m4 and choice["backend"] == "simt"
                )
                and not (
                    choice["backend"] == "torch"
                    and (
                        (
                            _tc_eligible(query)
                            and query.max_rows <= 16
                            and weight_bytes <= (128 << 20)
                        )
                        or small_n_no_torch
                        or wide_lm_no_torch
                    )
                )
                and not (
                    choice["backend"] == "tc"
                    and n_blocks >= 96
                    and choice["split_k"] > 1
                )
                and not (
                    choice["backend"] == "tc"
                    and choice["split_k"] > 1
                    and min_dram_ctas > 0
                    and n_blocks * choice["split_k"] < min_dram_ctas
                )
                and not (
                    choice["backend"] == "tc"
                    and sparse_wave2_max_ctas > 0
                    and sm_count
                    < n_blocks * choice["split_k"]
                    < sparse_wave2_max_ctas
                )
            ),
        ),
        autotune_effort=query.autotune_effort,
    )


def _encode_query(query: GemvQuery) -> dict[str, object]:
    payload: dict[str, object] = {}
    for item in fields(query):
        val = getattr(query, item.name)
        payload[item.name] = dict(val) if isinstance(val, FrozenMapping) else val
    return payload


TUNING = TuningContract(
    component_id="gemm.bf16_gemv",
    query_schema_version=25,
    config_schema_version=25,
    query_fields=frozenset(field.name for field in fields(GemvQuery)),
    config_fields=frozenset(field.name for field in fields(GemvConfig)),
    encode_query=_encode_query,
    encode_config=asdict,
    decode_config=lambda payload: GemvConfig(**dict(payload)),
    validate_query=_validate_query,
    validate_config=validate_config,
    default_config=default_config,
    knobs=(
        Knob(name="backend", values=None, binding=ParameterBinding.COMPILE),
        Knob(
            name="rows_per_tile", values=(1, 2, 4, 8), binding=ParameterBinding.COMPILE
        ),
        Knob(name="block_threads", values=(128, 256), binding=ParameterBinding.COMPILE),
        Knob(
            name="split_k",
            values=(1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 28, 40, 56, 80),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="prefill_tile",
            values=(None,),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "prefill"}),
        ),
    ),
    candidate_contract_version=32,
    parameters=_parameters,
    materialize=lambda query, device, choice: GemvConfig(**dict(choice)),
)
