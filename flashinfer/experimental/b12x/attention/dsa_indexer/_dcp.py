"""Pure-PyTorch DCP coordinate mapping and block filter/expand helpers for DSA indexing."""

from __future__ import annotations

import torch


def _validate_dcp_geometry(
    rank: int,
    world_size: int,
    group_size: int,
    *,
    group_name: str,
) -> tuple[int, int, int]:
    rank = int(rank)
    world_size = int(world_size)
    group_size = int(group_size)
    if world_size < 1:
        raise ValueError(f"world_size must be positive, got {world_size}")
    if not 0 <= rank < world_size:
        raise ValueError(f"rank {rank} out of range for world_size={world_size}")
    if group_size < 1:
        raise ValueError(f"{group_name} must be positive, got {group_size}")
    return rank, world_size, group_size


def _global_to_local_dcp_index_unchecked(
    global_indices: torch.Tensor,
    rank: int,
    world_size: int,
    group_records: int,
) -> torch.Tensor:
    valid = global_indices >= 0
    safe = torch.where(
        valid,
        global_indices.to(torch.int64),
        torch.zeros_like(global_indices, dtype=torch.int64),
    )
    global_group = torch.div(safe, group_records, rounding_mode="trunc")
    owned = valid & ((global_group % world_size) == rank)
    cycle = torch.div(global_group, world_size, rounding_mode="trunc")
    rem = safe - global_group * group_records
    local_idx = cycle * group_records + rem
    return torch.where(
        owned,
        local_idx.to(global_indices.dtype),
        torch.full_like(global_indices, -1),
    )


def local_to_global_dcp_index(
    local_indices: torch.Tensor,
    rank: int,
    world_size: int,
    group_records: int,
) -> torch.Tensor:
    """Map rank-local record/block indices to global DCP indices (preserving < 0 as -1).

    Under intra-superpage interleaving with chunk size ``group_records``, rank ``r``
    owns global groups ``g`` satisfying ``g % world_size == r``. Local index ``i``
    maps to
    ``((i // group_records) * world_size + rank) * group_records + (i % group_records)``.

    Output preserves ``local_indices.dtype``; ``int32`` inputs assume mapped global
    indices fit in signed ``int32`` (pass ``int64`` otherwise).
    """
    rank, world_size, group_records = _validate_dcp_geometry(
        rank, world_size, group_records, group_name="group_records"
    )
    if local_indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(
            f"local_indices must be int32 or int64, got {local_indices.dtype}"
        )
    valid = local_indices >= 0
    safe = torch.where(
        valid,
        local_indices.to(torch.int64),
        torch.zeros_like(local_indices, dtype=torch.int64),
    )
    group = torch.div(safe, group_records, rounding_mode="trunc")
    rem = safe - group * group_records
    global_idx = (group * world_size + rank) * group_records + rem
    return torch.where(
        valid,
        global_idx.to(local_indices.dtype),
        torch.full_like(local_indices, -1),
    )


def global_to_local_dcp_index(
    global_indices: torch.Tensor,
    rank: int,
    world_size: int,
    group_records: int,
) -> torch.Tensor:
    """Filter global DCP indices to ``rank`` and map to rank-local indices (-1 if unowned/invalid)."""
    rank, world_size, group_records = _validate_dcp_geometry(
        rank, world_size, group_records, group_name="group_records"
    )
    if global_indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(
            f"global_indices must be int32 or int64, got {global_indices.dtype}"
        )
    return _global_to_local_dcp_index_unchecked(
        global_indices, rank, world_size, group_records
    )


def filter_expand_dcp_blocks(
    global_block_indices: torch.Tensor,
    rank: int,
    world_size: int,
    group_blocks: int = 2,
    *,
    block_size: int = 8,
    local_lengths: torch.Tensor | None = None,
    compact: bool = True,
    out_indices: torch.Tensor | None = None,
    out_lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Filter global block IDs by ``(b // group_blocks) % world_size == rank`` and expand ``block_size``x.

    Designed for DeepSeek-V4.1 DCP=3 Layer-20 -> Layer-24/28/32/36 candidate routing:
    with ``GROUP_TOKENS=16``, ``ratio=1``, and ``block_size=8``, each rank chunk
    contains ``group_blocks=2`` contiguous 8-record blocks.

    All operations are static-shape, host-sync-free, and CUDA-graph capture safe.
    When ``compact=True`` (default), valid owned local record indices are packed
    densely into ``out_indices[r, :out_lengths[r]]`` with ``-1`` trailing padding.
    When ``compact=False``, each block slot ``j`` expands at output positions
    ``[j * block_size .. (j + 1) * block_size - 1]`` to
    ``local_block * block_size + (0 .. block_size - 1)`` (or ``-1`` for
    unowned/invalid slots). Expanded outputs are ``int32`` and assume valid
    expanded local record indices fit in signed ``int32``.
    """
    rank, world_size, group_blocks = _validate_dcp_geometry(
        rank, world_size, group_blocks, group_name="group_blocks"
    )
    block_size = int(block_size)
    if block_size < 1:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if global_block_indices.ndim != 2:
        raise ValueError(
            f"global_block_indices must be 2D [rows, num_blocks], got shape {tuple(global_block_indices.shape)}"
        )
    if global_block_indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(
            f"global_block_indices must be int32 or int64, got {global_block_indices.dtype}"
        )

    rows, num_blocks = (int(v) for v in global_block_indices.shape)
    out_width = num_blocks * block_size
    device = global_block_indices.device

    if local_lengths is not None:
        if (
            local_lengths.ndim != 1
            or int(local_lengths.shape[0]) != rows
            or local_lengths.device != device
            or local_lengths.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(
                f"local_lengths must be 1D int32/int64 ({rows},) on {device}"
            )
    if out_indices is not None:
        if (
            tuple(out_indices.shape) != (rows, out_width)
            or out_indices.dtype != torch.int32
            or out_indices.device != device
            or not out_indices.is_contiguous()
        ):
            raise ValueError(
                f"out_indices must be contiguous int32 ({rows}, {out_width}) on {device}"
            )
    if out_lengths is not None:
        if (
            tuple(out_lengths.shape) != (rows,)
            or out_lengths.dtype != torch.int32
            or out_lengths.device != device
            or not out_lengths.is_contiguous()
        ):
            raise ValueError(
                f"out_lengths must be contiguous int32 ({rows},) on {device}"
            )

    local_blocks = _global_to_local_dcp_index_unchecked(
        global_block_indices.to(torch.int64),
        rank=rank,
        world_size=world_size,
        group_records=group_blocks,
    )
    valid_block = local_blocks >= 0
    offsets = torch.arange(block_size, device=device, dtype=torch.int64).view(
        1, 1, block_size
    )
    expanded = (local_blocks.unsqueeze(-1) * block_size + offsets).reshape(
        rows, out_width
    )
    valid_rec = (
        valid_block.unsqueeze(-1)
        .expand(rows, num_blocks, block_size)
        .reshape(rows, out_width)
    )
    if local_lengths is not None:
        valid_rec = valid_rec & (expanded < local_lengths.to(torch.int64).unsqueeze(1))

    neg_one = torch.full((1, 1), -1, dtype=torch.int32, device=device)
    expanded_i32 = torch.where(valid_rec, expanded.to(torch.int32), neg_one)
    counts = valid_rec.sum(dim=1, dtype=torch.int32)

    if out_lengths is None:
        result_lengths = counts
    else:
        out_lengths.copy_(counts)
        result_lengths = out_lengths

    if not compact:
        if out_indices is None:
            return expanded_i32, result_lengths
        out_indices.copy_(expanded_i32)
        return out_indices, result_lengths

    if out_indices is None:
        if rows > 0 and out_width > 0:
            result_indices = torch.empty(
                (rows, out_width), dtype=torch.int32, device=device
            )
        else:
            result_indices = torch.full(
                (rows, out_width), -1, dtype=torch.int32, device=device
            )
    else:
        result_indices = out_indices

    if out_width > 0 and rows > 0:
        # Static-shape, host-sync-free permutation compaction: valid records map
        # bijectively to [0..counts[r]-1] and invalid (-1) slots map bijectively
        # to [counts[r]..out_width-1] (zero scatter collisions).
        valid_pos = torch.cumsum(valid_rec.to(torch.int64), dim=1) - 1
        invalid_pos = (
            counts.to(torch.int64).unsqueeze(1)
            + torch.cumsum((~valid_rec).to(torch.int64), dim=1)
            - 1
        )
        dst_pos = torch.where(valid_rec, valid_pos, invalid_pos)
        result_indices.scatter_(1, dst_pos, expanded_i32)
    else:
        result_indices.fill_(-1)
    return result_indices, result_lengths
