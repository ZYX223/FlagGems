# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Row-grouped FP32 scatter accumulation for wide, non-overlapping feature rows."""

import os
import threading
import weakref
from collections import OrderedDict

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

# Opt in only for immutable graph topology. External writes through raw
# storage or .data bypass PyTorch's version counter and cannot be detected.
_STATIC = os.getenv("S5000_STATIC_INDICES") == "1"
_plans = threading.local()


def _cached(index, rows, build):
    if not (
        _STATIC
        and index.ndim == 1
        and index.is_contiguous()
        and index.dtype in (torch.int32, torch.int64)
        and index.device.type == "musa"
        and not index.is_inference()
        and not index.is_neg()
    ):
        return build(index, rows)
    base = index._base if index._base is not None else index
    if base.is_inference():
        return build(index, rows)
    # Chunk views are recreated during recomputation. Verify the owner as
    # well as the exact view, version and stream before reusing device data.
    stream = torch_device_fn.current_stream(index.device)
    key = (
        build,
        rows,
        id(base),
        index._version,
        index.data_ptr(),
        index.numel(),
        index.dtype,
        index.device,
        stream,
    )
    cache = getattr(_plans, "entries", None)
    if cache is None:
        cache = _plans.entries = OrderedDict()
    hit = cache.get(key)
    if hit is not None and hit[0]() is base:
        cache.move_to_end(key)
        return hit[1]
    value = build(index, rows)
    cache[key] = (weakref.ref(base), value)
    if len(cache) > 256:
        cache.popitem(last=False)
    return value


def _bounds(index, rows):
    lo, hi = torch.aminmax(index)
    return lo.item(), hi.item()


def index_bounds(index, *, separate=False):
    if separate and not _STATIC:
        return index.min().item(), index.max().item()
    return _cached(index, None, _bounds)


def _groups(index, rows):
    sorted_keys, order = torch.sort(index, stable=True)
    bounds = torch.arange(1, rows + 1, device=index.device, dtype=index.dtype)
    ends = torch.searchsorted(sorted_keys, bounds, out_int32=True)
    counts = torch.diff(ends, prepend=ends.new_zeros(1))
    # Avoid a long serial loop on other tensors with the same dimensions.
    return (order, ends) if counts.max().item() <= 256 else None


@libentry()
@triton.jit
def _grouped_index_accumulate_kernel(
    dst,
    src,
    order,
    group_ends,
    src_stride,
    FEATURES: tl.constexpr,
    EDGE_BLOCK: tl.constexpr,
):
    # One program owns each destination row, so repeated indices need no atomics.
    row = tl.program_id(0)
    end = tl.load(group_ends + row)
    start = tl.load(group_ends + row - 1, mask=row > 0, other=0)
    if end > start:
        cols = tl.arange(0, FEATURES)
        dst_offset = row.to(tl.int64) * FEATURES + cols
        total = tl.load(dst + dst_offset)
        while start < end:
            entries = start + tl.arange(0, EDGE_BLOCK)
            live = entries < end
            edges = tl.load(order + entries, mask=live, other=0).to(tl.int64)
            offsets = edges[:, None] * src_stride + cols[None, :]
            values = tl.load(src + offsets, mask=live[:, None], other=0.0)
            total += tl.sum(values, axis=0)
            start += EDGE_BLOCK
        tl.store(dst + dst_offset, total)


def _vendor_out_is_available():
    # Check the current binding each time because registrations can change.
    entries = torch._C._dispatch_dump("aten::index_add.out").splitlines()
    entries = [s for s in entries if s.startswith("PrivateUse1: ")]
    return (
        len(entries) == 1 and "torch_musa_codegen/ATen/RegisterMUSA.cpp:" in entries[0]
    )


def grouped_index_accumulate(dst, index, values, *, dim):
    """Try row accumulation for index_add_ (dim 1) or index backward (dim 0)."""
    if (
        dst.ndim != 3
        or values.ndim != 3
        or index.ndim != 1
        or dst.device.type != "musa"
        or not (dst.device == index.device == values.device)
        or dst.dtype != torch.float32
        or values.dtype != torch.float32
        or index.dtype != torch.int64
        or not index.is_contiguous()
        or torch.are_deterministic_algorithms_enabled()
        or any(t.layout != torch.strided or t.is_neg() for t in (dst, index, values))
        or torch._C._is_alias_of(dst, values)
        or torch._C._is_alias_of(dst, index)
    ):
        return False
    allow_negative = dim == 0
    singleton = 1 - dim
    rows, length, width = dst.size(dim), index.numel(), dst.size(2)
    if (
        dst.size(singleton) != 1
        or values.size(singleton) != 1
        or values.size(dim) != length
        or values.size(2) != width
        or width != 512
        or dst.stride(dim) != width
        or dst.stride(2) != 1
        or values.stride(2) != 1
    ):
        return False
    if torch.is_grad_enabled() and dst.requires_grad:
        base = dst._base
        if dst.is_leaf or (base is not None and base.requires_grad and base.is_leaf):
            return False
    row_stride = values.stride(dim)
    mesh = (rows, length, row_stride) == (
        40962,
        327660,
        1536 if allow_negative else 512,
    )
    native_signatures = _PUT_NATIVE if allow_negative else _ADD_NATIVE
    # Share the explicit hybrid switch with MM/AddMM. Default dispatch stays in Gems.
    hybrid = os.getenv("S5000_HYBRID_NATIVE_MATRIX") == "1"
    if not mesh and (not hybrid or (rows, length, row_stride) not in native_signatures):
        return False
    with torch_device_fn.device(dst.device):
        if triton.runtime.driver.active.get_current_target().arch != "ph1":
            return False
        if allow_negative:
            lo, hi = index_bounds(index)
            if lo < 0 or hi >= rows:
                # Keep the original advanced-index negative and unsafe-bounds handling.
                return False
        if mesh:
            plan = _cached(index, rows, _groups)
            if plan is not None:
                order, ends = plan
                _grouped_index_accumulate_kernel[(rows,)](
                    dst,
                    values,
                    order,
                    ends,
                    row_stride,
                    FEATURES=width,
                    EDGE_BLOCK=8,
                )
                return True
        if not hybrid or not _vendor_out_is_available():
            return False
        # The in-place row accumulation is equivalent for these validated
        # layouts and non-negative indices. The unregistered .out sibling is
        # bound to TorchMUSA; its device work is attributed to Native.
        target = dst.squeeze(singleton)
        torch.ops.aten.index_add.out(
            target, 0, index, values.squeeze(singleton), out=target
        )
        return True


# Measured S5000 cases keyed by destination rows, index length and source row stride.
_ADD_NATIVE = {
    (1038240, 131072, 512),
    (40962, 131072, 512),
    (40962, 45881, 512),
    (1038240, 100064, 512),
}
_PUT_NATIVE = {
    (1038240, 524288, 512),
    (40962, 524288, 512),
    (1038240, 493280, 512),
    (40962, 493280, 512),
    (40962, 45881, 1536),
    (1038240, 45881, 1536),
}
