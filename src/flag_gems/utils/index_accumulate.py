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

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext


@libentry()
@triton.jit
def _check_triples(index, invalid, count, BLOCK: tl.constexpr):
    i = ext.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < count
    v = tl.load(index + i, valid, other=0)
    prev = tl.load(index + tl.maximum(i - 1, 0), valid, other=0)
    bad = valid & (i > 0) & tl.where(i % 3 == 0, v <= prev, v != prev)
    tl.atomic_or(invalid, tl.max(bad.to(tl.int32), axis=0))


@libentry()
@triton.jit
def _add_triples(out, index, src, count, rows, width, BLOCK: tl.constexpr):
    groups = tl.cdiv(count, 3)
    pid = ext.program_id(0)
    batch = pid // groups
    i = (pid % groups) * 3
    cols = ext.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    row = tl.load(index + i).to(tl.int64)
    mask = (cols < width) & (row >= 0) & (row < rows)
    x = src + (batch * count + i) * width + cols
    dst = out + (batch * rows + row) * width + cols
    total = tl.load(x, mask, other=0.0)
    total += tl.load(x + width, mask & (i + 1 < count), other=0.0)
    total += tl.load(x + 2 * width, mask & (i + 2 < count), other=0.0)
    tl.store(dst, tl.load(dst, mask, other=0.0) + total, mask)


def try_add_triples(out, index, src, rows, width):
    """Call after index bounds validation. Recheck each view before non-atomic writes."""
    count = index.numel()
    if not (
        src.dtype == out.dtype == torch.float32
        and count >= 65536
        and 64 <= width <= 2048
        and rows >= triton.cdiv(count, 3)
        and all(t.is_contiguous() and not t.is_neg() for t in (out, index, src))
        and not torch.are_deterministic_algorithms_enabled()
        and not torch._C._is_alias_of(out, src)
        and not torch._C._is_alias_of(out, index)
    ):
        return False
    with torch_device_fn.device(out.device):
        capturing = getattr(torch_device_fn, "is_current_stream_capturing", None)
        if capturing is not None and capturing():
            return False
        invalid = torch.zeros((), device=index.device, dtype=torch.int32)
        _check_triples[(triton.cdiv(count, 1024),)](index, invalid, count, BLOCK=1024)
        if invalid.item():
            return False
        batch = src.numel() // (count * width)
        block = min(512, triton.next_power_of_2(width))
        grid = (batch * triton.cdiv(count, 3), triton.cdiv(width, block))
        _add_triples[grid](out, index, src, count, rows, width, BLOCK=block)
        return True
