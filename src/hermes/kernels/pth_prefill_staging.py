"""Exact, bounded KV staging for the host-backed prefill experiment.

The caller owns the pinned checkpoint and must keep it immutable while DMA uses it.
Only this request's known pages are staged. The scheduler and block allocator are
deliberately external to this primitive.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from hermes.kernels.seg_fa2 import gather_dequant


@dataclass
class StagingSlot:
    tensors: tuple[torch.Tensor, ...]
    ready: torch.cuda.Event
    consumed: torch.cuda.Event
    used: bool = False


class PinnedPthPrefill:
    """Stage logical pages from CPU with a two-slot DMA pipeline.

    K and V are contiguous int8 [pages, heads, slots, dim]. Their scales are
    float32 [pages, slots, heads]. A GPU suffix, when supplied, starts at a page
    boundary and can serve segments whose entire contents are already resident.
    This experimental source is used from one compute stream and outside graphs.
    """

    def __init__(self, pinned, *, device, max_segment_tokens: int, resident_suffix=None, suffix_page: int = 0):
        self.pinned = tuple(pinned)
        k, v, ks, vs = self.pinned
        count, heads, self.page, dim = k.shape
        if (k.shape != v.shape or ks.shape != vs.shape or ks.shape != (count, self.page, heads)
                or k.dtype != torch.int8 or v.dtype != torch.int8
                or ks.dtype != torch.float32 or vs.dtype != torch.float32
                or any(t.device.type != "cpu" or not t.is_contiguous() or not t.is_pinned() for t in self.pinned)):
            raise ValueError("expected contiguous pinned INT8 KV and FP32 scale pages")
        if max_segment_tokens <= 0:
            raise ValueError("segment capacity must be positive")
        self.max_pages = (max_segment_tokens + 2 * self.page - 2) // self.page
        self.copy_stream = torch.cuda.Stream(device=device)
        self.compute_stream = torch.cuda.current_stream(device)
        self.slots = [
            StagingSlot(tuple(torch.empty((self.max_pages, *t.shape[1:]), dtype=t.dtype, device=device)
                              for t in self.pinned), torch.cuda.Event(), torch.cuda.Event())
            for _ in range(2)
        ]
        for slot in self.slots:
            for tensor in slot.tensors:
                tensor.record_stream(self.copy_stream)
        self.page_ids = torch.arange(self.max_pages, device=device, dtype=torch.int32)
        if resident_suffix is not None:
            if (not 0 <= suffix_page < count or len(resident_suffix) != len(self.pinned)
                    or any(t.device != self.page_ids.device or t.dtype != ref.dtype
                           or t.shape != (count - suffix_page, *ref.shape[1:])
                           for t, ref in zip(resident_suffix, self.pinned, strict=True))):
                raise ValueError("expected GPU KV and scale tensors for the entire resident suffix")
        self.resident_suffix = resident_suffix
        self.suffix_origin = suffix_page * self.page
        self.suffix_ids = (torch.arange(resident_suffix[0].shape[0], device=device, dtype=torch.int32)
                           if resident_suffix is not None else None)
        self.page_bytes = 2 * self.page * heads * (dim + 4)
        self.bytes_transferred = 0
        self.plan = []
        self.next_cpu = 0

    @property
    def staging_bytes(self):
        return 2 * self.max_pages * self.page_bytes

    def begin(self, bounds):
        if torch.cuda.current_stream(self.page_ids.device) != self.compute_stream:
            raise RuntimeError("the staging source must run on its owning compute stream")
        if self.next_cpu != len(self.plan):
            raise RuntimeError("previous prefill still has unconsumed segments")
        self.plan = [(start, end - start) for start, end, _ in bounds
                     if self.resident_suffix is None or start < self.suffix_origin]
        self.next_cpu = 0
        for index in range(min(len(self.plan), len(self.slots))):
            self._stage(index)

    def _stage(self, index):
        start, length = self.plan[index]
        first = start // self.page
        stop = (start + length + self.page - 1) // self.page
        count = stop - first
        if start < 0 or stop > self.pinned[0].shape[0] or not 0 < count <= self.max_pages:
            raise ValueError("KV page range exceeds the pinned checkpoint or the staging capacity")
        slot = self.slots[index % len(self.slots)]
        with torch.cuda.stream(self.copy_stream):
            if slot.used:
                self.copy_stream.wait_event(slot.consumed)
            for dst, src in zip(slot.tensors, self.pinned, strict=True):
                dst[:count].copy_(src[first:stop], non_blocking=True)
            slot.ready.record(self.copy_stream)
        self.bytes_transferred += count * self.page_bytes

    def gather(self, start, length, k_out, v_out):
        if self.resident_suffix is not None and start >= self.suffix_origin:
            return self._dequant(self.resident_suffix, self.suffix_ids, start - self.suffix_origin, length,
                                 k_out, v_out)
        index = self.next_cpu
        if self.plan[index] != (start, length):
            raise ValueError("segments must be consumed in the declared order")
        slot = self.slots[index % len(self.slots)]
        self.compute_stream.wait_event(slot.ready)
        pair = self._dequant(slot.tensors, self.page_ids, start % self.page, length, k_out, v_out)
        slot.consumed.record(self.compute_stream)
        slot.used = True
        self.next_cpu += 1
        if index + len(self.slots) < len(self.plan):
            self._stage(index + len(self.slots))
        return pair

    @staticmethod
    def _dequant(tensors, ids, start, length, k_out, v_out):
        k, v, ks, vs = tensors
        return (gather_dequant(k, ids, start, length, ks, k_out),
                gather_dequant(v, ids, start, length, vs, v_out))
