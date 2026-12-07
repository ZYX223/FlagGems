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

"""Ascend TensorView override for index_put / index_put_.

Only the narrow case of a single dim-0 integer index into a 2-D (or
row-collapsible) contiguous tensor is handled here. ``torch.index_put_``
accepts far more than that -- bool masks, several index tensors, broadcasting,
None placeholders -- and all of it routes to the generic implementation in
``flag_gems.ops.index_put``.
"""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.ops.index_put import _index_put_impl_ as _common_index_put_impl_
from flag_gems.ops.index_put import index_put as _index_put_generic
from flag_gems.ops.index_put import index_put_ as _index_put__generic
from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend.tensorview import (
    HAS_TENSORVIEW,
    has_no_duplicates,
    tensorview_call,
    tile_fits_ub,
    tile_rows_for_ub,
)
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as tle

logger = logging.getLogger(__name__)

if HAS_TENSORVIEW:
    import triton.experimental.tle as tle_exp
    from triton.experimental.tle import tile_load, tile_store

TV_BLOCK_T = 32

# Smallest row the accumulate kernel can read-modify-write without disturbing
# the neighbouring row, which shares the granule below this size.
_SCATTER_GRANULE_BYTES = 32

if HAS_TENSORVIEW:

    @triton.jit
    def index_put_tv_kernel(
        dst,
        values,
        index,
        num_indices,
        num_rows,
        WIDTH: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_WIDTH: tl.constexpr,
    ):
        tile = tl.program_id(0)
        offsets = tile * BLOCK_T + tl.arange(0, BLOCK_T)
        rows = tl.load(index + offsets, mask=offsets < num_indices, other=-1).to(
            tl.int32
        )

        values_view = tle_exp.make_partition_view(
            values,
            shape=[num_indices, WIDTH],
            strides=[WIDTH, 1],
            tile=[BLOCK_T, BLOCK_WIDTH],
        )
        tile_values = tile_load(
            values_view, index=(tile, 0), dst_space=tle_exp.language.dsa.ascend.UB
        )

        dst_view = tle_exp.make_gather_scatter_view(
            dst,
            shape=[num_rows, WIDTH],
            strides=[WIDTH, 1],
            tile=[BLOCK_T, BLOCK_WIDTH],
            sparse_dim=[0],
            bounds_check=True,
        )
        tile_store(
            dst_view,
            value=tile_values,
            index=(rows, 0),
            src_space=tle_exp.language.dsa.ascend.UB,
        )

    @triton.jit
    def index_put_accumulate_tv_kernel(
        dst,
        values,
        index,
        num_indices,
        num_rows,
        WIDTH: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_WIDTH: tl.constexpr,
    ):
        tile = tl.program_id(0)
        offsets = tile * BLOCK_T + tl.arange(0, BLOCK_T)
        rows = tl.load(index + offsets, mask=offsets < num_indices, other=-1).to(
            tl.int32
        )

        values_view = tle_exp.make_partition_view(
            values,
            shape=[num_indices, WIDTH],
            strides=[WIDTH, 1],
            tile=[BLOCK_T, BLOCK_WIDTH],
        )
        tile_values = tile_load(
            values_view, index=(tile, 0), dst_space=tle_exp.language.dsa.ascend.UB
        )

        dst_view = tle_exp.make_gather_scatter_view(
            dst,
            shape=[num_rows, WIDTH],
            strides=[WIDTH, 1],
            tile=[BLOCK_T, BLOCK_WIDTH],
            sparse_dim=[0],
            bounds_check=True,
        )
        current = tile_load(
            dst_view, index=(rows, 0), dst_space=tle_exp.language.dsa.ascend.UB
        )
        tile_store(
            dst_view,
            value=current + tile_values,
            index=(rows, 0),
            src_space=tle_exp.language.dsa.ascend.UB,
        )

    def _launch_index_put_tv(out, index, values, accumulate, block_t=None):
        num_rows = out.shape[0]
        # Trailing dimensions collapse into one contiguous row.
        width = math.prod(out.shape[1:]) if out.dim() > 1 else 1
        if block_t is None:
            # Accumulating also keeps the destination tile live.
            block_t = tile_rows_for_ub(
                triton.next_power_of_2(width) * out.element_size(),
                2 if accumulate else 1,
                TV_BLOCK_T,
            )
        num_indices = index.numel()
        # The values PartitionView is addressed by tile index over
        # ``[num_indices, WIDTH]``, so there has to be one real row per index
        # already in memory. The eligibility check requires that shape, which
        # is why no broadcast happens here: expanding a single row to
        # num_indices rows would be a PyTorch copy in a host function, and
        # those shapes go to the generic path instead.
        values = values.reshape(num_indices, width).contiguous()
        grid = (triton.cdiv(num_indices, block_t),)
        kernel = index_put_accumulate_tv_kernel if accumulate else index_put_tv_kernel
        with torch_device_fn.device(out.device):
            kernel[grid](
                out,
                values,
                index,
                num_indices,
                num_rows,
                WIDTH=width,
                BLOCK_T=block_t,
                BLOCK_WIDTH=triton.next_power_of_2(width),
            )
        return out

    def _index_put_tensorview(inp, indices, values, accumulate=False):
        logger.debug("GEMS_ASCEND INDEX_PUT(TENSORVIEW)")
        out = inp.contiguous().clone()
        return _launch_index_put_tv(out, indices[0].contiguous(), values, accumulate)

    def _index_put__tensorview(inp, indices, values, accumulate=False):
        logger.debug("GEMS_ASCEND INDEX_PUT_(TENSORVIEW)")
        index = indices[0].contiguous()
        if inp.is_contiguous():
            return _launch_index_put_tv(inp, index, values, accumulate)
        work = inp.contiguous()
        _launch_index_put_tv(work, index, values, accumulate)
        inp.copy_(work)
        return inp

    def _tv_eligible(inp, indices, values, accumulate):
        indices = list(indices)
        if len(indices) != 1:
            return False
        index = indices[0]
        if index is None or not torch.is_tensor(index):
            return False
        # Bool/byte masks expand into a different number of indices; leave the
        # whole preprocessing pipeline to the generic path.
        if index.dtype not in (torch.int32, torch.int64):
            return False
        if index.ndim != 1 or index.numel() == 0:
            return False
        if inp.ndim < 2 or inp.numel() == 0:
            return False
        if not torch.is_tensor(values) or values.dtype != inp.dtype:
            return False
        # The row width must match, and there has to be one row per index
        # already materialized: the kernel reads values through a
        # PartitionView over [num_indices, WIDTH], and broadcasting a single
        # row up to num_indices rows would mean a PyTorch copy in the host
        # function. A values tensor that needs that broadcast goes to the
        # generic path, which handles it.
        row_shape = tuple(inp.shape[1:])
        if tuple(values.shape[-len(row_shape) :]) != row_shape:
            return False
        if values.numel() != index.numel() * math.prod(row_shape):
            return False
        # A wide collapsed row overflows UB, which is a compile error. Same
        # row_bytes and live_tiles the launch uses.
        if not tile_fits_ub(
            triton.next_power_of_2(math.prod(row_shape)) * inp.element_size(),
            2 if accumulate else 1,
        ):
            return False
        if accumulate:
            # The accumulate kernel is a read-modify-write, so it needs the two
            # restrictions a pure scatter does not.
            #
            # A row narrower than one write granule shares that granule with the
            # next row, and the read-modify-write then loses one of two updates
            # to neighbouring destinations. Measured on this part: 16 B rows
            # lose an update, 24 B and wider do not. A pure scatter is unaffected
            # at every width, which is why this sits inside the accumulate
            # branch.
            if math.prod(row_shape) * inp.element_size() < _SCATTER_GRANULE_BYTES:
                return False
            # This check reads the index values, so a captured graph could
            # replay with indices that repeat a row the capture saw as unique,
            # and has_no_duplicates would have to synchronize, which capture
            # does not allow. The generic path stays correct across replays.
            if inp.device.type != "cpu":
                with torch_device_fn.device(inp.device):
                    if torch_device_fn.is_current_stream_capturing():
                        return False
            # Concurrent tiles read the destination row before either writes it,
            # so a repeated index would drop one of the accumulates.
            if not has_no_duplicates(index, inp.shape[0]):
                return False
        return True

    def index_put(inp, indices, values, accumulate=False):
        if not _tv_eligible(inp, indices, values, accumulate):
            return _index_put_generic(inp, indices, values, accumulate)
        return tensorview_call(
            "INDEX_PUT",
            _index_put_tensorview,
            _index_put_generic,
            inp,
            indices,
            values,
            accumulate,
        )

    def index_put_(inp, indices, values, accumulate=False):
        if not _tv_eligible(inp, indices, values, accumulate):
            return _index_put__generic(inp, indices, values, accumulate)
        return tensorview_call(
            "INDEX_PUT_",
            _index_put__tensorview,
            _index_put__generic,
            inp,
            indices,
            values,
            accumulate,
        )

else:
    index_put = _index_put_generic
    index_put_ = _index_put__generic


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


def _index_put_impl_(inp, indices, values, accumulate=False, unsafe=False):
    from flag_gems import aminmax

    if not (
        accumulate
        and not torch.are_deterministic_algorithms_enabled()  # allow-torch-compute (read-only policy query)
        and not inp.is_neg()
        and not values.is_neg()
        and inp.ndim > 0
        and inp.dtype == values.dtype == torch.float32
        and len(indices) == 1
        and indices[0] is not None
        and not indices[0].is_neg()
        and indices[0].ndim == 1
        and indices[0].dtype in (torch.int32, torch.int64)
        and inp.device == values.device == indices[0].device
        and not torch._C._overlaps(inp, values)
        and not torch._C._overlaps(inp, indices[0])
    ):
        return _common_index_put_impl_(inp, indices, values, accumulate, unsafe)

    index = indices[0]
    with torch_device_fn.device(inp.device):
        if torch_device_fn.is_current_stream_capturing():
            return _common_index_put_impl_(inp, indices, values, accumulate, unsafe)
    if index.numel():
        lo, hi = aminmax(index)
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
            BLOCK_SIZE=block_size,
            BLOCKS_PER_PROGRAM=blocks_per_program,
        )
    return inp
