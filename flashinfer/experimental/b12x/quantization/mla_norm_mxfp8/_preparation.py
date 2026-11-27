"""Compile jobs and caller-owned bindings for split normalization."""

from dataclasses import dataclass
import torch
from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan
from b12x.preparation.types import plan_from_handle, require_prepared
from ._tuning import Query, Config, TUNING


@program_cache(scope="preparation")
def compile_norm(payload, pdl, ordinal):
    from ._kernels import mla_norm_mxfp8_kernel

    query = Query(**dict(payload))
    q_weight_dtype = getattr(torch, query.query_weight_dtype)
    kv_weight_dtype = getattr(torch, query.kv_weight_dtype)
    rope_args = (
        (
            torch.float32,
            torch.float32,
            query.kv_rope_dim // 2,
            query.kv_rope_dim // 2,
            query.kv_rope_dim,
        )
        if query.kv_rope_dim > 0
        else (None, None, 0, 0, 0)
    )
    with torch.cuda.device(ordinal):
        return mla_norm_mxfp8_kernel.warmup(
            torch.bfloat16,
            q_weight_dtype,
            kv_weight_dtype,
            torch.bfloat16,
            torch.bfloat16,
            torch.float8_e4m3fn,
            torch.uint8,
            torch.uint8,
            query.query_features,
            query.kv_features,
            query.epsilon,
            query.min_amax,
            pdl,
            query.release_dependents,
            torch.float32 if query.fuse_kv_rope else torch.bfloat16,
            query.fuse_kv_rope,
            query.split_angles,
            query.write_qbf,
            query.write_scale_rows,
            *rope_args,
            grid=(query.rows, 2, 1),
            num_warps=8,
            enable_fp_fusion=False,
            launch_pdl=pdl,
        )


@dataclass(frozen=True)
class State:
    query: Query
    device: torch.device
    programmatic_serialization: bool
    program: object

    def run(
        self,
        projected,
        qw,
        kw,
        query,
        kv,
        values_base,
        scale_rows_base,
        scale_mma_base,
        *,
        angles=None,
        cos=None,
        sin=None,
    ):
        q = self.query
        from b12x.quantization import mxfp8

        values_shape, rows_shape, mma_shape = mxfp8.dense_rows_storage_shapes(
            q.rows, q.query_features
        )
        facts = [
            (projected, (q.rows, q.query_features + q.kv_features), torch.bfloat16),
            (qw, (q.query_features,), getattr(torch, q.query_weight_dtype)),
            (kw, (q.kv_features,), getattr(torch, q.kv_weight_dtype)),
            (kv, (q.rows, q.kv_features), torch.bfloat16),
            (values_base, values_shape, torch.float8_e4m3fn),
            (scale_mma_base, mma_shape, torch.uint8),
        ]
        if q.write_qbf or query is not None:
            if query is None:
                raise ValueError("MLA normalization with write_qbf=True requires query")
            facts.append((query, (q.rows, q.query_features), torch.bfloat16))
        if q.write_scale_rows or scale_rows_base is not None:
            if scale_rows_base is None:
                raise ValueError(
                    "MLA normalization with write_scale_rows=True requires scale_rows_base"
                )
            facts.append((scale_rows_base, rows_shape, torch.uint8))
        if q.fuse_kv_rope:
            if angles is None:
                raise ValueError(
                    "MLA normalization with fuse_kv_rope=True requires angles"
                )
            angles_shape = (q.rows, 64) if q.split_angles else (q.rows, 32, 2)
            facts.append((angles, angles_shape, torch.float32))
        elif angles is not None:
            raise ValueError("MLA normalization angles require fuse_kv_rope=True")
        for tensor, shape, dtype in facts:
            if (
                tensor.device != self.device
                or tensor.dtype != dtype
                or tuple(tensor.shape) != shape
                or not tensor.is_contiguous()
                or tensor.data_ptr() % 16
            ):
                raise ValueError(
                    "MLA normalization operand differs from its declared device, dtype, shape or alignment"
                )
        for position, (left, _, _) in enumerate(facts):
            for index, (right, _, _) in enumerate(facts[position + 1 :], position + 1):
                a, b = left.data_ptr(), right.data_ptr()
                if (
                    a < b + right.numel() * right.element_size()
                    and b < a + left.numel() * left.element_size()
                ):
                    raise ValueError(
                        "MLA normalization requires disjoint projected input, affine weights and outputs"
                    )
        if q.kv_rope_dim > 0:
            if cos is None or sin is None:
                raise ValueError(
                    "MLA normalization with kv_rope_dim > 0 requires cos and sin tensors"
                )
            half_rope = q.kv_rope_dim // 2
            for angle in (cos, sin):
                if (
                    angle.device != self.device
                    or angle.dtype != torch.float32
                    or tuple(angle.shape) != (q.rows, half_rope)
                    or angle.stride(1) != 1
                    or angle.data_ptr() % 16
                    or (angle.stride(0) * angle.element_size()) % 16
                ):
                    raise ValueError(
                        "MLA normalization KV RoPE cos/sin must be 16-byte aligned FP32 [rows, kv_rope_dim/2] tensors"
                    )
                angle_start = angle.data_ptr()
                angle_span = (
                    (q.rows - 1) * angle.stride(0) + half_rope
                ) * angle.element_size()
                for output_tensor, _, _ in facts[3:]:
                    out_start = output_tensor.data_ptr()
                    out_end = (
                        out_start + output_tensor.numel() * output_tensor.element_size()
                    )
                    if angle_start < out_end and out_start < angle_start + angle_span:
                        raise ValueError(
                            "MLA normalization KV RoPE angles must not overlap outputs"
                        )
            cos_stride, sin_stride = int(cos.stride(0)), int(sin.stride(0))
        else:
            if cos is not None or sin is not None:
                raise ValueError(
                    "MLA normalization cos/sin requires kv_rope_dim > 0 in Query"
                )
            cos_stride = sin_stride = 0
        self.program[(q.rows, 2, 1)](
            projected,
            qw,
            kw,
            query if query is not None else projected,
            kv,
            values_base,
            scale_rows_base if scale_rows_base is not None else scale_mma_base,
            scale_mma_base,
            q.query_features,
            q.kv_features,
            q.epsilon,
            q.min_amax,
            self.programmatic_serialization,
            q.release_dependents,
            angles if q.fuse_kv_rope else projected,
            q.fuse_kv_rope,
            q.split_angles,
            q.write_qbf,
            q.write_scale_rows,
            cos,
            sin,
            cos_stride,
            sin_stride,
            q.kv_rope_dim,
        )


def plan(query, *, invocation=FrozenMapping(), override=None):
    if not isinstance(query, Query):
        raise TypeError("MLA normalization requires Query")
    if invocation:
        raise ValueError("MLA normalization semantics belong in Query")

    def materialize(selection, device):
        program = compile_norm(
            TUNING.encode_query(query),
            selection.config.programmatic_serialization,
            device.ordinal,
        )
        load_programs(program)
        return attach_programs(
            State(
                query,
                torch.device("cuda", device.ordinal),
                selection.config.programmatic_serialization,
                program,
            ),
            program,
        )

    return Plan(
        contract=TUNING,
        query=query,
        invocation=FrozenMapping(),
        override=override,
        shared=True,
        _compile_jobs=lambda config, device: (
            CompileJob.create(
                "b12x.quantization.mla_norm_mxfp8._preparation:compile_norm",
                TUNING.encode_query(query),
                config.programmatic_serialization,
                CompileJob.DEVICE_ORDINAL,
            ),
        ),
        _memory_requirements=lambda c, d: MemoryRequirements(),
        _materialize=materialize,
    )


@torch.library.custom_op(
    "b12x::mla_norm_mxfp8_prepared",
    mutates_args=("query", "kv", "values_base", "scale_rows_base", "scale_mma_base"),
)
def _execute(
    projected: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    query: torch.Tensor,
    kv: torch.Tensor,
    values_base: torch.Tensor,
    scale_rows_base: torch.Tensor,
    scale_mma_base: torch.Tensor,
    handle: int,
    angles: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
) -> None:
    state = require_prepared(
        plan_from_handle(handle), "quantization.mla_norm_mxfp8", projected.device
    )
    state.run(
        projected,
        qw,
        kw,
        query,
        kv,
        values_base,
        scale_rows_base,
        scale_mma_base,
        angles=angles,
        cos=cos,
        sin=sin,
    )


@_execute.register_fake
def _fake(
    projected,
    qw,
    kw,
    query,
    kv,
    values_base,
    scale_rows_base,
    scale_mma_base,
    handle,
    angles=None,
    cos=None,
    sin=None,
):
    pass


@torch.library.custom_op(
    "b12x::mla_norm_mxfp8_prepared_no_qbf",
    mutates_args=("kv", "values_base", "scale_rows_base", "scale_mma_base"),
)
def _execute_no_qbf(
    projected: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    kv: torch.Tensor,
    values_base: torch.Tensor,
    scale_rows_base: torch.Tensor,
    scale_mma_base: torch.Tensor,
    handle: int,
    angles: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
) -> None:
    state = require_prepared(
        plan_from_handle(handle), "quantization.mla_norm_mxfp8", projected.device
    )
    state.run(
        projected,
        qw,
        kw,
        None,
        kv,
        values_base,
        scale_rows_base,
        scale_mma_base,
        angles=angles,
        cos=cos,
        sin=sin,
    )


@_execute_no_qbf.register_fake
def _fake_no_qbf(
    projected,
    qw,
    kw,
    kv,
    values_base,
    scale_rows_base,
    scale_mma_base,
    handle,
    angles=None,
    cos=None,
    sin=None,
):
    pass


@torch.library.custom_op(
    "b12x::mla_norm_mxfp8_prepared_no_scale_rows",
    mutates_args=("query", "kv", "values_base", "scale_mma_base"),
)
def _execute_no_scale_rows(
    projected: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    query: torch.Tensor,
    kv: torch.Tensor,
    values_base: torch.Tensor,
    scale_mma_base: torch.Tensor,
    handle: int,
    angles: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
) -> None:
    state = require_prepared(
        plan_from_handle(handle), "quantization.mla_norm_mxfp8", projected.device
    )
    state.run(
        projected,
        qw,
        kw,
        query,
        kv,
        values_base,
        None,
        scale_mma_base,
        angles=angles,
        cos=cos,
        sin=sin,
    )


@_execute_no_scale_rows.register_fake
def _fake_no_scale_rows(
    projected,
    qw,
    kw,
    query,
    kv,
    values_base,
    scale_mma_base,
    handle,
    angles=None,
    cos=None,
    sin=None,
):
    pass


@torch.library.custom_op(
    "b12x::mla_norm_mxfp8_prepared_opt",
    mutates_args=("kv", "values_base", "scale_mma_base"),
)
def _execute_opt(
    projected: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    kv: torch.Tensor,
    values_base: torch.Tensor,
    scale_mma_base: torch.Tensor,
    handle: int,
    angles: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
) -> None:
    state = require_prepared(
        plan_from_handle(handle), "quantization.mla_norm_mxfp8", projected.device
    )
    state.run(
        projected,
        qw,
        kw,
        None,
        kv,
        values_base,
        None,
        scale_mma_base,
        angles=angles,
        cos=cos,
        sin=sin,
    )


@_execute_opt.register_fake
def _fake_opt(
    projected,
    qw,
    kw,
    kv,
    values_base,
    scale_mma_base,
    handle,
    angles=None,
    cos=None,
    sin=None,
):
    pass


def run(
    projected,
    qw,
    kw,
    query,
    kv,
    values_base,
    scale_rows_base,
    scale_mma_base,
    *,
    plan,
    angles=None,
    cos=None,
    sin=None,
):
    if query is None and scale_rows_base is None:
        _execute_opt(
            projected,
            qw,
            kw,
            kv,
            values_base,
            scale_mma_base,
            plan.handle,
            angles,
            cos,
            sin,
        )
        return
    if query is None:
        _execute_no_qbf(
            projected,
            qw,
            kw,
            kv,
            values_base,
            scale_rows_base,
            scale_mma_base,
            plan.handle,
            angles,
            cos,
            sin,
        )
        return
    if scale_rows_base is None:
        _execute_no_scale_rows(
            projected,
            qw,
            kw,
            query,
            kv,
            values_base,
            scale_mma_base,
            plan.handle,
            angles,
            cos,
            sin,
        )
        return
    _execute(
        projected,
        qw,
        kw,
        query,
        kv,
        values_base,
        scale_rows_base,
        scale_mma_base,
        plan.handle,
        angles,
        cos,
        sin,
    )
