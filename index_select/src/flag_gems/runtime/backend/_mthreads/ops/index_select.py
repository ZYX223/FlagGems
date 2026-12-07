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

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.index_select import index_select as default_index_select
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def index_select_dim0_1d_kernel(
    inp_ptr,
    out_ptr,
    index_ptr,
    inp_row_stride,
    out_row_stride,
    row_size,
    num_indices,
    BLOCK_SIZE: tl.constexpr,
):
    """Kernel for dim=0 index_select - each program handles one row."""
    pid = ext.program_id(axis=0)

    # Load the index for this row
    row_index = tl.load(index_ptr + pid)

    # Calculate input and output row offsets
    inp_row_offset = row_index * inp_row_stride
    out_row_offset = pid * out_row_stride

    # Process row in chunks
    for offset in range(0, row_size, BLOCK_SIZE):
        cols = offset + tl.arange(0, BLOCK_SIZE)
        mask = cols < row_size

        # Load from input and store to output
        data = tl.load(inp_ptr + inp_row_offset + cols, mask=mask, other=0.0)
        tl.store(out_ptr + out_row_offset + cols, data, mask=mask)


@libentry()
@triton.jit
def index_select_dim0_split_kernel(
    inp_ptr,
    out_ptr,
    index_ptr,
    inp_row_stride,
    out_row_stride,
    row_size,
    num_indices,
    BLOCK_SIZE: tl.constexpr,
):
    """Kernel for dim=0 index_select - 2D grid for large row_size.
    First dimension: indices, Second dimension: column chunks.
    """
    pid_idx = ext.program_id(axis=0)
    pid_col = ext.program_id(axis=1)

    # Load the index for this row
    row_index = tl.load(index_ptr + pid_idx)

    # Calculate input and output row offsets
    inp_row_offset = row_index * inp_row_stride
    out_row_offset = pid_idx * out_row_stride

    # Calculate column offset for this program
    col_offset = pid_col * BLOCK_SIZE
    cols = col_offset + tl.arange(0, BLOCK_SIZE)
    mask = cols < row_size

    # Load from input and store to output
    data = tl.load(inp_ptr + inp_row_offset + cols, mask=mask, other=0.0)
    tl.store(out_ptr + out_row_offset + cols, data, mask=mask)


@libentry()
@triton.jit
def index_select_dim1_kernel(
    inp_ptr,
    out_ptr,
    index_ptr,
    num_rows,
    inp_row_stride,
    out_row_stride,
    num_indices,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Optimized kernel for dim=1 index_select on 2D tensors.
    Each program handles a tile of rows x indices.
    """
    pid_m = ext.program_id(axis=0)
    pid_n = ext.program_id(axis=1)

    row_start = pid_m * BLOCK_M
    idx_start = pid_n * BLOCK_N

    rows = row_start + tl.arange(0, BLOCK_M)[:, None]
    idx_offsets = idx_start + tl.arange(0, BLOCK_N)[None, :]

    rows_mask = rows < num_rows
    idx_mask = idx_offsets < num_indices
    mask = rows_mask & idx_mask

    # Load indices
    indices = tl.load(index_ptr + idx_offsets, mask=idx_mask, other=0)

    # Calculate offsets
    inp_offsets = rows * inp_row_stride + indices
    out_offsets = rows * out_row_stride + idx_offsets

    # Load and store
    data = tl.load(inp_ptr + inp_offsets, mask=mask, other=0.0)
    tl.store(out_ptr + out_offsets, data, mask=mask)


def _get_num_warps(total_elements):
    """Get optimal num_warps based on workload size."""
    if total_elements < 1024:
        return 2
    elif total_elements < 4096:
        return 4
    elif total_elements < 16384:
        return 8
    else:
        return 16


@libentry()
@triton.jit
def _index_select_direct_rows_kernel(
    inp,
    out,
    index,
    row_count,
    index_len,
    inp_rows,
    inp_batch_stride,
    inp_row_stride,
    FEATURES: tl.constexpr,
    BATCHED: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_FEATURES: tl.constexpr,
):
    rows = (
        ext.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)[:, None]
    )
    cols = ext.program_id(1) * BLOCK_FEATURES + tl.arange(0, BLOCK_FEATURES)[None, :]
    if BATCHED:
        batch = rows // index_len
        edge = rows % index_len
    else:
        batch = 0
        edge = rows
    row_mask = rows < row_count
    selected = tl.load(index + edge, mask=row_mask, other=0).to(tl.int64)
    mask = row_mask & (selected >= 0) & (selected < inp_rows) & (cols < FEATURES)
    src_offsets = batch * inp_batch_stride + selected * inp_row_stride + cols
    values = tl.load(inp + src_offsets, mask=mask, other=0.0)
    tl.store(out + rows * FEATURES + cols, values, mask=mask)


def _can_select_direct_rows(inp, dim, index):
    if (
        inp.ndim != 3
        or dim != 1
        or inp.device.type != "musa"
        or inp.device != index.device
        or inp.dtype != torch.float32
        or index.dtype not in (torch.int32, torch.int64)
        or inp.layout != torch.strided
        or index.layout != torch.strided
        or inp.is_neg()
    ):
        return False
    # Checking the bounds flag requires a host read.
    capturing = getattr(torch_device_fn, "is_current_stream_capturing", None)
    if capturing is not None and capturing():
        return False
    batches, rows, features = inp.shape
    batch_stride, row_stride, feature_stride = inp.stride()
    return (
        1 < features <= 2048
        and feature_stride == 1
        and row_stride >= features
        and batch_stride > 0
        and (batches == 1 or batch_stride >= (rows - 1) * row_stride + features)
    )


def _select_direct_rows(inp, out, index, index_len):
    logger.debug("GEMS_MTHREADS INDEX_SELECT_DIRECT_ROWS")
    batches, rows, features = inp.shape
    row_count = batches * index_len
    block_rows = 4
    block_features = min(512, triton.next_power_of_2(features))
    grid = (triton.cdiv(row_count, block_rows), triton.cdiv(features, block_features))
    with torch_device_fn.device(inp.device):
        _index_select_direct_rows_kernel[grid](
            inp,
            out,
            index,
            row_count,
            index_len,
            rows,
            inp.stride(0),
            inp.stride(1),
            FEATURES=features,
            BATCHED=batches != 1,
            BLOCK_ROWS=block_rows,
            BLOCK_FEATURES=block_features,
            num_warps=_get_num_warps(block_rows * block_features),
        )
    return out


def index_select(inp, dim, index):
    logger.debug("GEMS_MTHREADS INDEX_SELECT")
    assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
    assert index.ndim <= 1, "Index should have dimension 1 or 0"

    if index.ndim == 0:
        index = index.unsqueeze(0)

    dim = dim % inp.ndim
    index_len = index.numel()

    # Create output shape
    out_shape = list(inp.shape)
    out_shape[dim] = index_len
    out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)

    if _can_select_direct_rows(inp, dim, index):
        from flag_gems.ops.index_select import _validated_row_indices

        index = _validated_row_indices(index, inp.shape[1])
        if out.numel() == 0:
            return out
        return _select_direct_rows(inp, out, index, index_len)

    if inp.numel() == 0 or index_len == 0:
        return out

    # Both the 2D kernels and the generic fallback use flat index offsets.
    index = index.resolve_neg().contiguous()

    # Optimized path for 2D tensors with dim=0
    if inp.ndim == 2 and dim == 0 and inp.is_contiguous():
        num_rows, row_size = inp.shape
        inp_row_stride = inp.stride(0)
        out_row_stride = out.stride(0)

        # For large row_size, use 2D grid (indices x column_chunks) for more parallelism
        if row_size >= 16384:
            BLOCK_SIZE = 1024
            num_col_chunks = triton.cdiv(row_size, BLOCK_SIZE)
            grid = (index_len, num_col_chunks)
            num_warps = _get_num_warps(BLOCK_SIZE)

            with torch_device_fn.device(inp.device):
                index_select_dim0_split_kernel[grid](
                    inp,
                    out,
                    index,
                    inp_row_stride,
                    out_row_stride,
                    row_size,
                    index_len,
                    BLOCK_SIZE=BLOCK_SIZE,
                    num_warps=num_warps,
                )
            return out
        else:
            # Use 1D kernel - each program handles one complete row
            BLOCK_SIZE = min(triton.next_power_of_2(row_size), 2048)
            num_warps = _get_num_warps(BLOCK_SIZE)

            with torch_device_fn.device(inp.device):
                index_select_dim0_1d_kernel[(index_len,)](
                    inp,
                    out,
                    index,
                    inp_row_stride,
                    out_row_stride,
                    row_size,
                    index_len,
                    BLOCK_SIZE=BLOCK_SIZE,
                    num_warps=num_warps,
                )
            return out

    # Optimized path for 2D tensors with dim=1
    if inp.ndim == 2 and dim == 1 and inp.is_contiguous():
        num_rows, num_cols = inp.shape
        inp_row_stride = inp.stride(0)
        out_row_stride = out.stride(0)

        BLOCK_M = min(triton.next_power_of_2(num_rows), 64)
        BLOCK_N = min(triton.next_power_of_2(index_len), 128)

        grid = (triton.cdiv(num_rows, BLOCK_M), triton.cdiv(index_len, BLOCK_N))
        num_warps = _get_num_warps(BLOCK_M * BLOCK_N)

        with torch_device_fn.device(inp.device):
            index_select_dim1_kernel[grid](
                inp,
                out,
                index,
                num_rows,
                inp_row_stride,
                out_row_stride,
                index_len,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                num_warps=num_warps,
            )
        return out

    # Fall back to default implementation for other cases
    return default_index_select(inp, dim, index)
