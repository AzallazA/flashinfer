"""Allocation-free logical-to-physical V4.1 indexed-cache mapping."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64
from cutlass.cute.runtime import from_dlpack

from b12x._lib.compiler import KernelCompileSpec, launch
from b12x._lib.utils.device import current_cuda_stream


@cute.kernel
def _map_indexed_pages_kernel(
    indices: cute.Tensor,
    lengths: cute.Tensor,
    page_table: cute.Tensor,
    request_ids: cute.Tensor,
    output: cute.Tensor,
    rows: Int32,
    width: Int32,
    table_rows: Int32,
    table_width: Int32,
    table_stride: Int64,
    page_size: Int64,
    num_pages: Int64,
    use_request_ids: Int32,
):
    block, _, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    linear = Int64(block) * Int64(256) + Int64(thread)
    if linear < Int64(rows) * Int64(width):
        row = linear // Int64(width)
        column = linear - row * Int64(width)
        physical = Int32(-1)
        logical = Int64(indices[linear])
        if (column < Int64(lengths[row])) & (logical >= Int64(0)):
            page = logical // page_size
            if page < Int64(table_width):
                table_row = row
                if use_request_ids != Int32(0):
                    table_row = Int64(request_ids[row])
                if (table_row >= Int64(0)) & (table_row < Int64(table_rows)):
                    pid = Int64(page_table[table_row * table_stride + page])
                    if (pid >= Int64(0)) & (pid < num_pages):
                        slot = pid * page_size + logical % page_size
                        if slot <= Int64(2147483647):
                            physical = Int32(slot)
        output[linear] = physical


@cute.jit
def _map_indexed_pages_launch(
    indices: cute.Tensor,
    lengths: cute.Tensor,
    page_table: cute.Tensor,
    request_ids: cute.Tensor,
    output: cute.Tensor,
    rows: Int32,
    width: Int32,
    table_rows: Int32,
    table_width: Int32,
    table_stride: Int64,
    page_size: Int64,
    num_pages: Int64,
    use_request_ids: Int32,
    stream: cuda.CUstream,
):
    _map_indexed_pages_kernel(
        indices,
        lengths,
        page_table,
        request_ids,
        output,
        rows,
        width,
        table_rows,
        table_width,
        table_stride,
        page_size,
        num_pages,
        use_request_ids,
    ).launch(
        grid=((Int64(rows) * Int64(width) + Int64(255)) // Int64(256), 1, 1),
        block=(256, 1, 1),
        stream=stream,
    )


def _map_indexed_pages_args(
    indices: torch.Tensor,
    lengths: torch.Tensor,
    page_table: torch.Tensor,
    storage: torch.Tensor,
    *,
    page_size: int,
    num_pages: int,
    request_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, tuple[object, ...]]:
    rows, width = map(int, indices.shape)
    if storage.numel() < rows * width:
        raise ValueError("prepared indexed mapping storage is too small")
    if page_table.ndim != 2 or page_table.dtype != torch.int32:
        raise ValueError(
            f"page_table must be rank-2 int32, got shape={tuple(page_table.shape)} dtype={page_table.dtype}"
        )
    if request_ids is not None:
        if request_ids.shape != (rows,):
            raise ValueError(
                f"request_ids must have shape ({rows},), got {tuple(request_ids.shape)}"
            )
        if request_ids.dtype != torch.int32:
            raise TypeError(
                f"request_ids must have dtype torch.int32, got {request_ids.dtype}"
            )
        if not request_ids.is_contiguous():
            raise ValueError("request_ids must be contiguous")
        if request_ids.device != indices.device:
            raise ValueError("request_ids must be on the same device as indices")
        request_ids_tensor = request_ids
        use_request_ids = Int32(1)
    else:
        if int(page_table.shape[0]) != rows:
            raise ValueError(
                f"page_table rows {int(page_table.shape[0])} do not match indices rows {rows}"
            )
        request_ids_tensor = lengths
        use_request_ids = Int32(0)

    output = storage.as_strided((rows, width), (width, 1))
    if page_table.stride(0) == 0:
        table_flat = page_table.as_strided((page_table.shape[1],), (1,))
    elif page_table.is_contiguous():
        table_flat = page_table.view(-1)
    elif page_table.stride(1) == 1 and page_table.stride(0) >= page_table.shape[1]:
        span = (
            (int(page_table.shape[0]) - 1) * int(page_table.stride(0))
            + int(page_table.shape[1])
            if page_table.shape[0] > 0 and page_table.shape[1] > 0
            else 0
        )
        table_flat = page_table.as_strided((span,), (1,))
    else:
        raise ValueError("page_table must be contiguous or have unit inner stride")

    def tensor_arg(tensor: torch.Tensor):
        if hasattr(tensor, "fake_mode"):
            from cutlass.cute.runtime import make_fake_tensor

            return make_fake_tensor(
                Int32,
                (cute.sym_int(32),),
                (1,),
                assumed_align=4,
            )
        return from_dlpack(tensor, assumed_align=4).mark_layout_dynamic(leading_dim=0)

    tensors = (
        indices.view(-1),
        lengths,
        table_flat,
        request_ids_tensor,
        output.view(-1),
    )
    args = tuple(tensor_arg(tensor) for tensor in tensors) + (
        Int32(rows),
        Int32(width),
        Int32(page_table.shape[0]),
        Int32(page_table.shape[1]),
        Int64(page_table.stride(0)),
        Int64(page_size),
        Int64(num_pages),
        use_request_ids,
        current_cuda_stream(),
    )
    return output, args


def map_indexed_pages(
    indices: torch.Tensor,
    lengths: torch.Tensor,
    page_table: torch.Tensor,
    storage: torch.Tensor,
    *,
    page_size: int,
    num_pages: int,
    request_ids: torch.Tensor | None = None,
    launcher: object | None = None,
) -> torch.Tensor:
    """Map logical indexed slots into prepared storage; invalid entries are -1."""
    output, args = _map_indexed_pages_args(
        indices,
        lengths,
        page_table,
        storage,
        page_size=page_size,
        num_pages=num_pages,
        request_ids=request_ids,
    )
    if output.numel() == 0:
        return output
    spec = KernelCompileSpec.from_key(
        "attention.compressed_sparse_mla.map_indexed_pages", 2, ()
    )
    if launcher is None:
        launch(
            _map_indexed_pages_launch,
            compile_args=args,
            runtime_args=args,
            compile_spec=spec,
        )
    else:
        from b12x._lib.compiler import run_compiled

        run_compiled(launcher, args)
    return output
