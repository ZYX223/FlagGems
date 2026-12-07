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

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry


@libentry()
@triton.jit
def _grouped_index_accumulate_kernel(
    dst,
    src,
    order,
    offsets,
    src_stride,
    FEATURES: tl.constexpr,
    EDGE_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    start = tl.load(offsets + row).to(tl.int64)
    end = tl.load(offsets + row + 1).to(tl.int64)
    if end > start:
        cols = tl.arange(0, FEATURES)
        dst_offset = row.to(tl.int64) * FEATURES + cols
        total = tl.load(dst + dst_offset)
        while start < end:
            entries = start + tl.arange(0, EDGE_BLOCK)
            live = entries < end
            edges = tl.load(order + entries, mask=live, other=0).to(tl.int64)
            src_offsets = edges[:, None] * src_stride + cols[None, :]
            values = tl.load(src + src_offsets, mask=live[:, None], other=0.0)
            total += tl.sum(values, axis=0)
            start += EDGE_BLOCK
        tl.store(dst + dst_offset, total)


def grouped_index_accumulate(dst, index, values, *, dim):
    """Reduce high-reuse FP32 feature rows in stable index order, eight at a time."""
    if not (
        dst.ndim == values.ndim == 3
        and index.ndim == 1
        and dst.device == index.device == values.device
        and dst.dtype == values.dtype == torch.float32
        and index.dtype == torch.int64
        and dst.is_contiguous()
        and index.is_contiguous()
        and dst.size(1 - dim) == values.size(1 - dim) == 1
        and dst.size(2) == values.size(2) == 512
        and values.stride(2) == 1
        and values.size(dim) == index.numel()
        and 2 * dst.size(dim) <= index.numel() < 2**31
        and dst.size(dim) > 0
        and index.numel() >= 65536
        and not torch.are_deterministic_algorithms_enabled()  # allow-torch-compute (read-only policy query)
        and all(
            t.layout == torch.strided and not t.is_neg() for t in (dst, index, values)
        )
        and not torch._C._is_alias_of(dst, values)
        and not torch._C._is_alias_of(dst, index)
    ):
        return False
    import flag_gems as gems

    rows = dst.size(dim)
    with torch_device_fn.device(dst.device):
        capturing = getattr(torch_device_fn, "is_current_stream_capturing", None)
        if capturing is not None and capturing():
            return False
        keys, order = gems.sort_stable(index, stable=True)
        # IndexAdd was validated by its caller. Keep negative IndexPut on its
        # original path so Python-style wrapping and unsafe handling stay intact.
        if dim == 0 and (keys[0].item() < 0 or keys[-1].item() >= rows):
            return False
        bounds = gems.arange(rows + 1, device=dst.device, dtype=index.dtype)
        offsets = gems.searchsorted(keys, bounds, out_int32=True)
        if gems.max(gems.sub(offsets[1:], offsets[:-1])).item() > 256:
            return False
        _grouped_index_accumulate_kernel[(rows,)](
            dst,
            values,
            order,
            offsets,
            values.stride(dim),
            FEATURES=512,
            EDGE_BLOCK=8,
        )
        return True
