"""SM-P2P PCIe ``all_gather_to_dst`` runtime (zero ``cudaMemcpyAsync`` / zero ``Node::Copy``).

Provides a drop-in ``all_gather_to_dst(src, *, plan=None, out=None)`` transport
for callers (such as Architecture B DCP Active-KV prefill reconstruction under
``tiered_moe_offload``) that cannot emit ``Node::Copy(Memory::Peer)`` alongside
asynchronous expert transfers.

All peer data movement uses CuTe DSL SM posted 128-bit PCIe stores and
``block_pair_barrier`` system-scope release/acquire fences over a single
symmetric ``Memory::Peer`` staging slab of size
``signal_bytes + (world_size - 1) * shard_capacity``.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Optional, Sequence

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from b12x._lib.utils.device import get_visible_sm_count

from ._cuda_ipc import CudaRTLibrary
from ._dcp_cute_common import signal_bytes
from ._sm_allgather_cute import _MAX_BLOCKS, _get_compiled_sm_p2p_all_gather
from .pcie_dcp_topk import _IPCChannel, _release_failed_allocations
from .pcie_oneshot import (
    IPC_SLAB_ALIGNMENT,
    PCIeOneshotAllReduce,
    _align_up,
    _device_guard,
    _normalize_device,
    _OwnedSharedBuffer,
)


SUPPORTED_WORLD_SIZES = (2, 3, 4, 6, 8, 16)
DEFAULT_THREADS = 256
DEFAULT_BLOCK_LIMIT = 128
SCRATCH_ALIGN = IPC_SLAB_ALIGNMENT
_SIGNAL_BYTES = signal_bytes(_MAX_BLOCKS)


def _validate_launch_config(
    *, threads: int, blocks: int, world_size: int
) -> None:
    if threads < world_size or threads < 32 or threads > 512 or threads % 32 != 0:
        raise ValueError("threads must be a multiple of 32 in [32, 512]")
    if blocks <= 0 or blocks > _MAX_BLOCKS:
        raise ValueError(f"blocks must be in [1, {_MAX_BLOCKS}]")


@dataclass(frozen=True)
class _SmAllGatherLayout:
    signal_bytes: int
    staging_offset: int
    shard_capacity: int
    staging_bytes: int
    slab_bytes: int


def _sm_allgather_layout(
    *,
    max_bytes: int,
    world_size: int,
    signal_bytes: int = _SIGNAL_BYTES,
) -> _SmAllGatherLayout:
    """Compute aligned ``Memory::Peer`` slab layout for SM-P2P AllGather."""
    if signal_bytes <= 0:
        raise ValueError("signal_bytes must be positive")
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"SM-P2P AllGather supports world sizes {SUPPORTED_WORLD_SIZES}, got {world_size}"
        )
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")

    shard_capacity = _align_up(
        (int(max_bytes) + int(world_size) - 1) // int(world_size),
        SCRATCH_ALIGN,
    )
    staging_offset = _align_up(int(signal_bytes), SCRATCH_ALIGN)
    staging_bytes = (int(world_size) - 1) * shard_capacity
    return _SmAllGatherLayout(
        signal_bytes=int(signal_bytes),
        staging_offset=staging_offset,
        shard_capacity=shard_capacity,
        staging_bytes=staging_bytes,
        slab_bytes=staging_offset + staging_bytes,
    )


def sm_all_gather_reference(
    rank_inputs: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Pure-PyTorch reference matching ``PCIeSmP2PAllGather.all_gather_to_dst`` byte-for-byte."""
    world_size = len(rank_inputs)
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"SM-P2P AllGather supports world sizes {SUPPORTED_WORLD_SIZES}, got {world_size}"
        )
    first = rank_inputs[0]
    if not first.is_contiguous():
        raise ValueError("rank inputs must be contiguous")
    shard_bytes = int(first.numel()) * int(first.element_size())
    if shard_bytes <= 0 or shard_bytes % 16 != 0:
        raise ValueError(
            f"shard byte size ({shard_bytes}) must be a positive multiple of 16"
        )
    for idx, tensor in enumerate(rank_inputs[1:], start=1):
        if tensor.shape != first.shape or tensor.dtype != first.dtype:
            raise ValueError(
                f"rank {idx} input shape/dtype ({tuple(tensor.shape)}, {tensor.dtype}) "
                f"does not match rank 0 ({tuple(first.shape)}, {first.dtype})"
            )
        if not tensor.is_contiguous():
            raise ValueError(f"rank {idx} input must be contiguous")
    return torch.stack(list(rank_inputs), dim=0).contiguous()


class PCIeSmP2PAllGather(_IPCChannel):
    """Barrier-safe SM-P2P ``all_gather_to_dst`` channel over ``Memory::Peer`` staging.

    Uses zero ``dma_copy`` / ``cudaMemcpyAsync`` transfers and zero auxiliary
    streams, making it compatible with Helios ``Execution.async_transfers``
    (``tiered_moe_offload``) and CUDA graph capture/replay.
    """

    SM_P2P_ALL_GATHER = True
    USES_DMA_COPY = False

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        device: torch.device | int | str,
        max_bytes: int,
        signal_ptrs: Sequence[int],
        staging_ptrs: Sequence[int],
        exchange_group: Optional[ProcessGroup] = None,
        ipc: Optional[CudaRTLibrary] = None,
        owned_buffers: Optional[Sequence[_OwnedSharedBuffer]] = None,
        threads: int = DEFAULT_THREADS,
        blocks: int | None = None,
        stream_affine: bool = False,
    ) -> None:
        if world_size not in SUPPORTED_WORLD_SIZES:
            raise ValueError(
                f"SM-P2P AllGather supports world sizes {SUPPORTED_WORLD_SIZES}, got {world_size}"
            )
        if not 0 <= rank < world_size:
            raise ValueError(f"invalid rank {rank} for world size {world_size}")
        layout = _sm_allgather_layout(
            max_bytes=max_bytes,
            world_size=world_size,
            signal_bytes=_SIGNAL_BYTES,
        )
        if len(signal_ptrs) != world_size or len(staging_ptrs) != world_size:
            raise ValueError("signal and staging pointers must match world size")

        self._init_channel(
            device=device,
            exchange_group=exchange_group,
            ipc=ipc,
            owned_buffers=owned_buffers,
            stream_affine=stream_affine,
        )
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.max_bytes = int(max_bytes)
        self._layout = layout
        self._signal_ptrs = tuple(int(ptr) for ptr in signal_ptrs)
        self._staging_ptrs = tuple(int(ptr) for ptr in staging_ptrs)
        self._threads = int(threads)
        if blocks is None:
            if self.device.type == "cuda":
                resolved_blocks = min(
                    DEFAULT_BLOCK_LIMIT,
                    max(1, int(get_visible_sm_count(self.device))),
                )
            else:
                resolved_blocks = DEFAULT_BLOCK_LIMIT
        else:
            resolved_blocks = int(blocks)
        _validate_launch_config(
            threads=self._threads,
            blocks=resolved_blocks,
            world_size=self.world_size,
        )
        self._blocks = resolved_blocks
        self._capture_context_depth = 0
        self._prepared_launcher = None

    @property
    def group(self) -> Optional[ProcessGroup]:
        """ProcessGroup alias matching ``PCIeDmaAllReduce.group``."""
        return self.exchange_group

    @property
    def shard_capacity(self) -> int:
        """Maximum aligned per-rank shard byte capacity."""
        return self._layout.shard_capacity

    @property
    def slab_bytes(self) -> int:
        """Total ``Memory::Peer`` slab bytes including signal header and staging."""
        return self._layout.slab_bytes

    @property
    def blocks(self) -> int:
        """Fixed rank-invariant CTA grid size for race-free per-CTA barriers."""
        return self._blocks

    @property
    def threads(self) -> int:
        """Threads per CTA."""
        return self._threads

    @classmethod
    def from_exchange_group(
        cls,
        *,
        exchange_group: ProcessGroup,
        device: torch.device | int | str,
        max_bytes: int,
        ipc=None,
        threads: int = DEFAULT_THREADS,
        block_limit: int | None = None,
        stream_affine: bool = False,
    ) -> "PCIeSmP2PAllGather":
        """Allocate symmetric ``Memory::Peer`` staging via ``ipc`` recording allocator."""
        rank = dist.get_rank(group=exchange_group)
        world_size = dist.get_world_size(group=exchange_group)
        device_obj = _normalize_device(device)
        if device_obj.type != "cuda":
            raise ValueError("SM-P2P AllGather requires a CUDA device")
        ipc = CudaRTLibrary() if ipc is None else ipc
        ipc.cudaSetDevice(device_obj.index or 0)

        local_sms = int(get_visible_sm_count(device_obj))
        gathered_sms = [0] * world_size
        dist.all_gather_object(gathered_sms, local_sms, group=exchange_group)
        cap = DEFAULT_BLOCK_LIMIT if block_limit is None else int(block_limit)
        fixed_blocks = min(_MAX_BLOCKS, cap, max(1, min(gathered_sms)))
        _validate_launch_config(
            threads=int(threads),
            blocks=fixed_blocks,
            world_size=world_size,
        )
        layout = _sm_allgather_layout(
            max_bytes=max_bytes,
            world_size=world_size,
            signal_bytes=_SIGNAL_BYTES,
        )
        owned: list[_OwnedSharedBuffer] = []
        try:
            slab = PCIeOneshotAllReduce._allocate_shared_buffer(
                exchange_group,
                layout.slab_bytes,
                zero_fill=True,
                ipc=ipc,
            )
            owned.append(slab)
            return cls(
                rank=rank,
                world_size=world_size,
                device=device_obj,
                max_bytes=max_bytes,
                signal_ptrs=slab.peer_ptrs,
                staging_ptrs=tuple(
                    ptr + layout.staging_offset for ptr in slab.peer_ptrs
                ),
                exchange_group=exchange_group,
                ipc=ipc,
                owned_buffers=owned,
                threads=threads,
                blocks=fixed_blocks,
                stream_affine=stream_affine,
            )
        except Exception:
            _release_failed_allocations(owned, ipc)
            raise

    @classmethod
    def from_process_group(
        cls,
        *,
        process_group: ProcessGroup,
        device: torch.device | int | str,
        max_bytes: int,
        ipc=None,
        threads: int = DEFAULT_THREADS,
        block_limit: int | None = None,
        stream_affine: bool = False,
    ) -> "PCIeSmP2PAllGather":
        return cls.from_exchange_group(
            exchange_group=process_group,
            device=device,
            max_bytes=max_bytes,
            ipc=ipc,
            threads=threads,
            block_limit=block_limit,
            stream_affine=stream_affine,
        )

    def prepare_kernel(self) -> None:
        """Eagerly compile and retain the CuTe DSL kernel across program-cache eviction."""
        if self._closed or self.device.type != "cuda":
            return
        with _device_guard(self.device):
            self._prepared_launcher = _get_compiled_sm_p2p_all_gather(
                world_size=self.world_size,
                rank=self.rank,
                threads=self._threads,
            )

    @contextmanager
    def capture(self, stream: object = None):
        """Retain the SM-P2P channel while recording a CUDA graph."""
        if self._closed:
            raise RuntimeError("PCIeSmP2PAllGather is closed")
        if self._capture_context_depth:
            raise RuntimeError(
                "overlapping PCIeSmP2PAllGather capture contexts are not allowed"
            )
        if stream is not None and getattr(stream, "device", None) is not None:
            if _normalize_device(stream.device) != self.device:
                raise ValueError(
                    "PCIeSmP2PAllGather capture stream must belong to the channel device"
                )
        self._capture_context_depth = 1
        try:
            yield self
        finally:
            self._capture_context_depth = 0

    def should_all_gather(self, inp: torch.Tensor) -> bool:
        """Return True if ``inp`` satisfies SM-P2P all-gather alignment and capacity bounds."""
        if inp.device != self.device or not inp.is_contiguous():
            return False
        shard_bytes = int(inp.numel()) * int(inp.element_size())
        return (
            shard_bytes > 0
            and shard_bytes % 16 == 0
            and shard_bytes <= self.shard_capacity
        )

    def all_gather_to_dst(
        self,
        inp: torch.Tensor,
        *,
        plan: object = None,
        out: Optional[torch.Tensor] = None,
        launcher=None,
    ) -> torch.Tensor:
        """All-gather ``inp`` across all ranks directly into ``out`` using SM-P2P stores.

        Produces identical byte-for-byte results to ``PCIeDmaAllReduce.all_gather_to_dst``
        (``out[r] == rank_r.inp`` for ``r in [0, world_size)``) with zero ``dma_copy``
        or ``cudaMemcpyAsync`` calls.
        """
        del plan
        if self._closed:
            raise RuntimeError("PCIeSmP2PAllGather is closed")
        if inp.device != self.device:
            raise ValueError(
                f"input device {inp.device} does not match channel device {self.device}"
            )
        if not inp.is_contiguous():
            raise ValueError("SM-P2P all_gather_to_dst requires contiguous input")
        shard_bytes = int(inp.numel()) * int(inp.element_size())
        if shard_bytes <= 0 or shard_bytes % 16 != 0:
            raise ValueError(
                f"SM-P2P all_gather_to_dst requires positive 16-byte aligned shard bytes, got {shard_bytes}"
            )
        if shard_bytes > self.shard_capacity:
            raise ValueError(
                f"input shard bytes ({shard_bytes}) exceeds channel shard_capacity ({self.shard_capacity})"
            )

        expected_shape = (self.world_size, *inp.shape)
        if out is None:
            out = torch.empty(expected_shape, dtype=inp.dtype, device=inp.device)
        else:
            if out.device != self.device:
                raise ValueError(
                    f"output device {out.device} does not match channel device {self.device}"
                )
            if not out.is_contiguous():
                raise ValueError("SM-P2P all_gather_to_dst requires contiguous output")
            if out.dtype != inp.dtype:
                raise ValueError(
                    f"output dtype {out.dtype} does not match input dtype {inp.dtype}"
                )
            if tuple(out.shape) != expected_shape:
                raise ValueError(
                    f"output shape {tuple(out.shape)} does not match expected {expected_shape}"
                )

        if not hasattr(inp, "fake_mode") and not hasattr(out, "fake_mode"):
            src_ptr = int(inp.data_ptr())
            dst_ptr = int(out.data_ptr())
            out_bytes = self.world_size * shard_bytes
            if src_ptr < dst_ptr + out_bytes and dst_ptr < src_ptr + shard_bytes:
                raise ValueError("SM-P2P all_gather_to_dst output overlaps input storage")
            if self.device.type == "cuda":
                if src_ptr % 16 != 0 or dst_ptr % 16 != 0:
                    raise ValueError(
                        "SM-P2P all_gather_to_dst requires 16-byte aligned src and dst pointers"
                    )
        else:
            src_ptr = int(inp.data_ptr())
            dst_ptr = int(out.data_ptr())

        self._bind_stream()

        if launcher is None:
            if self.device.type != "cuda":
                raise RuntimeError("SM-P2P all_gather_to_dst launch requires a CUDA device")
            if self._prepared_launcher is None:
                self.prepare_kernel()
            launcher = self._prepared_launcher

        with _device_guard(self.device):
            launcher(
                src_ptr,
                dst_ptr,
                self._staging_ptrs,
                self._signal_ptrs,
                shard_bytes=shard_bytes,
                shard_capacity=self._layout.shard_capacity,
                blocks=self._blocks,
            )
        return out


__all__ = [
    "DEFAULT_BLOCK_LIMIT",
    "DEFAULT_THREADS",
    "PCIeSmP2PAllGather",
    "SCRATCH_ALIGN",
    "SUPPORTED_WORLD_SIZES",
    "sm_all_gather_reference",
]
