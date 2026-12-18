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

import math

import torch
import triton
import triton.language as tl

from flag_gems.ops.copy import copy_
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from ._pointwise import eligible
from .fill import fill_scalar_


@libentry()
@triton.jit
def _slice_interval(
    G, OUT, N, START: tl.constexpr, COUNT: tl.constexpr, BLOCK: tl.constexpr
):
    for base in range(tl.program_id(0) * BLOCK, N, tl.num_programs(0) * BLOCK):
        offsets = base.to(tl.int64) + tl.arange(0, BLOCK).to(tl.int64)
        if COUNT == 0:
            value = tl.full((BLOCK,), 0.0, tl.float32)
        elif COUNT == 1:
            value = tl.where(
                (offsets >= START) & (offsets < START + COUNT), tl.load(G), 0.0
            )
        else:
            if (base + BLOCK <= START) | (base >= START + COUNT):
                value = tl.full((BLOCK,), 0.0, tl.float32)
            elif (base >= START) & (base + BLOCK <= START + COUNT):
                value = tl.load(G + offsets - START)
            else:
                selected = offsets - START
                safe = tl.maximum(0, tl.minimum(selected, COUNT - 1))
                value = tl.load(
                    G + safe,
                    (selected >= 0) & (selected < COUNT) & (offsets < N),
                    other=0.0,
                )
        tl.store(OUT + offsets, value, offsets < N)


def _can_prefix_slice(grad, sizes, dim, start, end, step):
    if (
        not eligible(grad)
        or not 1 <= len(sizes) <= 4
        or len(sizes) != grad.ndim
        or step != 1
        or not -len(sizes) <= dim < len(sizes)
        or any(n < 0 for n in sizes)
    ):
        return False
    dim %= len(sizes)
    start, stop, step = slice(start, end, step).indices(sizes[dim])
    expected = list(sizes)
    expected[dim] = max(stop - start, 0)
    return (
        start == 0
        and math.prod(sizes[:dim]) == 1
        and tuple(expected) == tuple(grad.shape)
    )


def _prefix_slice(grad, sizes):
    n = math.prod(sizes)
    out = torch.empty(sizes, dtype=grad.dtype, device=grad.device)
    if n:
        block = min(1024, triton.next_power_of_2(n))
        grid = min(triton.cdiv(n, block), 48)
        with torch_device_fn.device(grad.device):
            _slice_interval[(grid,)](
                grad, out, n, 0, grad.numel(), block, num_warps=4, multibuffer=False
            )
    return out


def slice_backward(grad_output, input_sizes, dim, start, end, step):
    if step <= 0:
        raise RuntimeError("slice step must be positive")
    if _can_prefix_slice(grad_output, input_sizes, dim, start, end, step):
        return _prefix_slice(grad_output, input_sizes)

    out = torch.empty(input_sizes, dtype=grad_output.dtype, device=grad_output.device)
    if out.numel():
        fill_scalar_(out, 0)
    if grad_output.numel():
        slices = [slice(None)] * len(input_sizes)
        slices[dim] = slice(start, end, step)
        copy_(out[tuple(slices)], grad_output)
    return out
