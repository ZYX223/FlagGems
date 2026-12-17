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

from flag_gems.ops.index_put import _index_put_impl_ as _common_index_put_impl_
from flag_gems.ops.index_put import index_put_ as _common_index_put_
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as tle


@libentry()
@triton.jit
def _index_put_accumulate_prefix_kernel(
    output,
    index,
    values,
    total,
    suffix_size,
    index_stride,
    shape: tl.constexpr,
    output_strides: tl.constexpr,
    value_strides: tl.constexpr,
    SCALAR_VALUE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
):
    program = tle.program_id(0).to(tl.int64)
    # Ascend may execute padded programs with id zero when the grid exceeds
    # the core count. As in index_add, reserve zero for a masked no-op.
    for block in range(BLOCKS_PER_PROGRAM):
        offset = ((program - 1) * BLOCKS_PER_PROGRAM + block) * BLOCK_SIZE
        offset = offset + tl.arange(0, BLOCK_SIZE)
        active = (program > 0) & (offset < total)
        # Ascend may issue memory transfers for masked atomic/load tiles.
        # Keep inactive lanes inside the allocation, including reserved program
        # zero whose raw offsets are negative, and the final partial block.
        offset = tl.where(active, offset, 0)
        row = offset // suffix_size
        column = offset % suffix_size
        destination = tl.load(index + row * index_stride, active, other=0).to(tl.int64)
        destination = tl.where(destination < 0, destination + shape[0], destination)
        valid = active & (destination >= 0) & (destination < shape[0])
        destination = tl.where(valid, destination, 0)
        output_offset = destination * output_strides[0]
        value_offset = row * value_strides[0]
        for axis in tl.static_range(len(shape) - 1, 0, -1):
            coordinate = column % shape[axis]
            column = column // shape[axis]
            output_offset += coordinate * output_strides[axis]
            value_offset += coordinate * value_strides[axis]
        # A masked vector load of a single repeated address cannot be lowered
        # by the Ascend backend. Broadcast the loaded value instead.
        if SCALAR_VALUE:
            value = tl.load(values)
        else:
            value = tl.load(values + value_offset, valid, other=0.0)
        tl.atomic_add(output + output_offset, value, valid, sem="relaxed")


@libentry()
@triton.jit
def _index_put_accumulate_rows_kernel(
    output,
    index,
    values,
    rows,
    index_stride,
    OUTPUT_ROWS: tl.constexpr,
    FEATURES: tl.constexpr,
    OUTPUT_ROW_STRIDE: tl.constexpr,
    VALUE_ROW_STRIDE: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
):
    program = tle.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK_COLS).to(tl.int64)
    column_active = columns < FEATURES
    # Keep tail columns in the allocation even if masked transfers are issued.
    if FEATURES < BLOCK_COLS:
        columns = tl.where(column_active, columns, 0)
    for block in range(ROWS_PER_PROGRAM):
        row = (program - 1) * ROWS_PER_PROGRAM + block
        active = (program > 0) & (row < rows)
        row = tl.where(active, row, 0)
        destination = tl.load(index + row * index_stride, active, other=0).to(tl.int64)
        destination = tl.where(destination < 0, destination + OUTPUT_ROWS, destination)
        valid = active & (destination >= 0) & (destination < OUTPUT_ROWS)
        destination = tl.where(valid, destination, 0)
        mask = valid & column_active
        # One scalar destination per contiguous feature row avoids a vector of
        # unrelated pointers, while preserving atomic accumulation of repeats.
        value = tl.load(values + row * VALUE_ROW_STRIDE + columns, mask, other=0.0)
        tl.atomic_add(
            output + destination * OUTPUT_ROW_STRIDE + columns,
            value,
            mask,
            sem="relaxed",
        )


def _can_accumulate_rows(inp, indices, values):
    return (
        not torch.are_deterministic_algorithms_enabled()
        and not inp.is_neg()
        and not values.is_neg()
        and inp.ndim > 0
        and inp.dtype == values.dtype == torch.float32
        and len(indices) == 1
        and isinstance(indices[0], torch.Tensor)
        and not indices[0].is_neg()
        and indices[0].ndim == 1
        and indices[0].dtype in (torch.int32, torch.int64)
        and inp.device == values.device == indices[0].device
        and not torch._C._overlaps(inp, values)
        and not torch._C._overlaps(inp, indices[0])
    )


def _accumulate_rows(inp, index, values, unsafe):
    if not unsafe and index.numel():
        lo, hi = torch.aminmax(index)
        if lo.item() < -inp.size(0) or hi.item() >= inp.size(0):
            raise IndexError("index_put index out of bounds")
    values = values.expand((index.numel(),) + tuple(inp.shape[1:]))
    total = values.numel()
    if total == 0:
        return inp
    # The one-column case needs the prefix kernel rather than the row kernel.
    if (
        inp.numel() > 0
        and inp.ndim == 3
        and inp.shape[1] == 1
        and 2 <= inp.shape[2] <= 4096
        and inp.stride(2) == values.stride(2) == 1
        and values.stride(0) > 0
        and inp.stride(0) >= inp.shape[2]
    ):
        rows_per_program = triton.cdiv(index.numel(), 65534)
        grid = (triton.cdiv(index.numel(), rows_per_program) + 1,)
        with torch_device_fn.device(inp.device):
            _index_put_accumulate_rows_kernel[grid](
                inp,
                index,
                values,
                index.numel(),
                index.stride(0),
                OUTPUT_ROWS=inp.shape[0],
                FEATURES=inp.shape[2],
                OUTPUT_ROW_STRIDE=inp.stride(0),
                VALUE_ROW_STRIDE=values.stride(0),
                BLOCK_COLS=triton.next_power_of_2(inp.shape[2]),
                ROWS_PER_PROGRAM=rows_per_program,
            )
        return inp
    suffix_size = 1
    for size in inp.shape[1:]:
        suffix_size *= size
    block_size = 128
    blocks = triton.cdiv(total, block_size)
    blocks_per_program = triton.cdiv(blocks, 65534)
    grid = (triton.cdiv(blocks, blocks_per_program) + 1,)
    with torch_device_fn.device(inp.device):
        _index_put_accumulate_prefix_kernel[grid](
            inp,
            index,
            values,
            total,
            suffix_size,
            index.stride(0),
            tuple(inp.shape),
            tuple(inp.stride()),
            tuple(values.stride()),
            SCALAR_VALUE=not any(values.stride()),
            BLOCK_SIZE=block_size,
            BLOCKS_PER_PROGRAM=blocks_per_program,
        )
    return inp


def _index_put_impl_(inp, indices, values, accumulate=False, unsafe=False):
    if accumulate and _can_accumulate_rows(inp, indices, values):
        return _accumulate_rows(inp, indices[0], values, unsafe)
    return _common_index_put_impl_(inp, indices, values, accumulate, unsafe)


def index_put_(inp, indices, values, accumulate=False):
    if accumulate and _can_accumulate_rows(inp, indices, values):
        return _accumulate_rows(inp, indices[0], values, unsafe=False)
    return _common_index_put_(inp, indices, values, accumulate)


def index_put(inp, indices, values, accumulate=False):
    return index_put_(inp.clone(), indices, values, accumulate)
