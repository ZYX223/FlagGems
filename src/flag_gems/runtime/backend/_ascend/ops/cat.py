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
from typing import List, Tuple, Union

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry


@libentry()
@triton.jit
def _cat_copy_flat_kernel(
    input_ptr,
    output_ptr,
    n_elements,
    OUTPUT_OFFSET: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    values = tl.load(
        input_ptr + offsets,
        mask=mask,
    )

    tl.store(
        output_ptr + OUTPUT_OFFSET + offsets,
        values,
        mask=mask,
    )


@libentry()
@triton.jit
def _cat_copy_strided_kernel(
    input_ptr,
    output_ptr,
    n_elements,
    INNER_SIZE: tl.constexpr,
    INPUT_CAT_SIZE: tl.constexpr,
    OUTPUT_CAT_SIZE: tl.constexpr,
    CAT_OFFSET: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    inner_idx = offsets % INNER_SIZE
    tmp = offsets // INNER_SIZE

    cat_idx = tmp % INPUT_CAT_SIZE
    outer_idx = tmp // INPUT_CAT_SIZE

    output_offsets = (
        outer_idx * OUTPUT_CAT_SIZE + CAT_OFFSET + cat_idx
    ) * INNER_SIZE + inner_idx

    values = tl.load(
        input_ptr + offsets,
        mask=mask,
    )

    tl.store(
        output_ptr + output_offsets,
        values,
        mask=mask,
    )


@libentry()
@triton.jit
def _cat_copy_rectangular_kernel(
    input_ptr,
    output_ptr,
    outer_size,
    INPUT_SPAN: tl.constexpr,
    OUTPUT_SPAN: tl.constexpr,
    CAT_OFFSET: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    # Expose contiguous row slices to the Ascend compiler. Flattened div/rem
    # addressing otherwise lowers the output copy to per-element stores.
    rows = tl.program_id(1).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tl.program_id(0).to(tl.int64) * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    mask = (rows[:, None] < outer_size) & (cols[None, :] < INPUT_SPAN)
    input_offsets = rows[:, None] * INPUT_SPAN + cols[None, :]
    output_offsets = rows[:, None] * OUTPUT_SPAN + CAT_OFFSET + cols[None, :]
    values = tl.load(
        input_ptr + input_offsets,
        mask=mask,
    )

    tl.store(
        output_ptr + output_offsets,
        values,
        mask=mask,
    )


def _prepare_cat_inputs(A, dim):
    if len(A) == 0:
        raise RuntimeError("torch.cat(): expected a non-empty list of Tensors")

    device = A[0].device
    dtype = A[0].dtype

    A = list(A)

    for i in range(len(A) - 1, -1, -1):
        if A[i].shape == torch.Size([0]):
            A.pop(i)

    if len(A) == 0:
        return A, dim, device, dtype, [0]

    ndim = A[0].ndim

    if not (-ndim <= dim < ndim):
        raise IndexError(
            f"Dimension out of range " f"(expected [-{ndim}, {ndim - 1}], got {dim})"
        )

    dim %= ndim

    shapes = [list(t.shape) for t in A]
    base = shapes[0]

    for tensor_idx, shape in enumerate(shapes):
        if len(shape) != len(base):
            raise RuntimeError("Tensors must have same number of dimensions")

        for axis, (expected, actual) in enumerate(zip(base, shape)):
            if axis == dim:
                continue

            if expected != actual:
                raise RuntimeError(
                    "Sizes of tensors must match except "
                    f"in dimension {dim}: expected {expected}, "
                    f"got {actual} for tensor {tensor_idx}"
                )

    out_shape = list(base)
    out_shape[dim] = sum(s[dim] for s in shapes)

    return A, dim, device, dtype, out_shape


@libentry()
@triton.jit
def _cat_last_dim_multi_kernel(
    A0,
    A1,
    A2,
    A3,
    Out,
    ROWS: tl.constexpr,
    WIDTHS: tl.constexpr,
    COLUMN_BLOCKS: tl.constexpr,
    GRID: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    output_width: tl.constexpr = WIDTHS[0] + WIDTHS[1] + WIDTHS[2] + WIDTHS[3]
    starts: tl.constexpr = (
        0,
        WIDTHS[0],
        WIDTHS[0] + WIDTHS[1],
        WIDTHS[0] + WIDTHS[1] + WIDTHS[2],
    )
    for work in range(tl.program_id(0), tl.cdiv(ROWS, BR) * COLUMN_BLOCKS, GRID):
        rows = (work // COLUMN_BLOCKS).to(tl.int64) * BR + tl.arange(0, BR)
        cols = (work % COLUMN_BLOCKS).to(tl.int64) * BC + tl.arange(0, BC)
        for input_id in tl.static_range(4):
            if WIDTHS[input_id] > 0:
                if input_id == 0:
                    source = A0
                elif input_id == 1:
                    source = A1
                elif input_id == 2:
                    source = A2
                else:
                    source = A3
                mask = (rows[:, None] < ROWS) & (cols[None, :] < WIDTHS[input_id])
                values = tl.load(
                    source + rows[:, None] * WIDTHS[input_id] + cols[None, :],
                    mask,
                    other=0,
                )
                tl.store(
                    Out
                    + rows[:, None] * output_width
                    + starts[input_id]
                    + cols[None, :],
                    values,
                    mask,
                )


def _try_cat_last_dim(out, inputs, dim):
    if not (
        2 <= len(inputs) <= 4
        and dim == out.ndim - 1
        and out.dtype == torch.float32
        and out.is_contiguous()
        and all(x.dtype == torch.float32 and x.is_contiguous() for x in inputs)
    ):
        return False
    widths = tuple(x.shape[-1] for x in inputs) + (0,) * (4 - len(inputs))
    rows = math.prod(out.shape[:-1])
    bc = 128 if max(widths) <= 128 else 512
    br, cap = 8, 65535
    size = out.numel()
    if ((size >= 1048576 and max(widths) <= 128) or size >= 268435456) and all(
        not x.is_neg() and not x.is_conj() for x in inputs
    ):
        br, bc, cap = 16, 512, 48
    blocks = triton.cdiv(max(widths), bc)
    grid = min(cap, triton.cdiv(rows, br) * blocks)
    pointers = list(inputs) + [inputs[0]] * (4 - len(inputs))
    with torch_device_fn.device(out.device):
        _cat_last_dim_multi_kernel[(grid,)](
            *pointers,
            out,
            rows,
            widths,
            blocks,
            grid,
            br,
            bc,
            num_warps=4,
            multibuffer=False,
        )
    return True


def _cat_fill_triton(out, A, dim):
    if len(A) == 0 or out.numel() == 0:
        return

    if _try_cat_last_dim(out, A, dim):
        return

    BLOCK_SIZE = 256

    output_cat_size = out.shape[dim]
    inner_size = math.prod(out.shape[dim + 1 :])

    cat_offset = 0

    with torch_device_fn.device(out.device):
        for a in A:
            input_cat_size = a.shape[dim]

            if a.numel() == 0:
                cat_offset += input_cat_size
                continue

            if not a.is_contiguous():
                a = a.contiguous()

            n_elements = a.numel()

            grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

            if dim == 0:
                output_offset = cat_offset * inner_size

                _cat_copy_flat_kernel[grid](
                    a,
                    out,
                    n_elements,
                    OUTPUT_OFFSET=output_offset,
                    BLOCK_SIZE=BLOCK_SIZE,
                )

            elif a.dtype == torch.float32 and out.dtype == torch.float32:
                input_span = input_cat_size * inner_size
                output_span = output_cat_size * inner_size
                outer_size = n_elements // input_span
                block_cols = min(4096, triton.next_power_of_2(input_span))
                block_rows = max(1, 4096 // block_cols)
                grid = (
                    triton.cdiv(input_span, block_cols),
                    triton.cdiv(outer_size, block_rows),
                )
                _cat_copy_rectangular_kernel[grid](
                    a,
                    out,
                    outer_size,
                    INPUT_SPAN=input_span,
                    OUTPUT_SPAN=output_span,
                    CAT_OFFSET=cat_offset * inner_size,
                    BLOCK_ROWS=block_rows,
                    BLOCK_COLS=block_cols,
                )

            else:
                _cat_copy_strided_kernel[grid](
                    a,
                    out,
                    n_elements,
                    INNER_SIZE=inner_size,
                    INPUT_CAT_SIZE=input_cat_size,
                    OUTPUT_CAT_SIZE=output_cat_size,
                    CAT_OFFSET=cat_offset,
                    BLOCK_SIZE=BLOCK_SIZE,
                )

            cat_offset += input_cat_size


def cat(
    A: Union[
        Tuple[torch.Tensor, ...],
        List[torch.Tensor],
    ],
    dim: int = 0,
):
    A, dim, device, dtype, out_shape = _prepare_cat_inputs(A, dim)

    if len(A) == 0:
        return torch.empty(
            out_shape,
            device=device,
            dtype=dtype,
        )

    if len(A) == 1:
        return A[0]

    out = torch.empty(
        out_shape,
        dtype=dtype,
        device=device,
    )

    _cat_fill_triton(out, A, dim)

    return out


def cat_out(
    A: Union[
        Tuple[torch.Tensor, ...],
        List[torch.Tensor],
    ],
    dim: int = 0,
    *,
    out: torch.Tensor,
):
    A, dim, device, dtype, out_shape = _prepare_cat_inputs(A, dim)

    out.resize_(out_shape)

    if len(A) == 0:
        return out

    if len(A) == 1:
        out.copy_(A[0])
        return out

    if out.is_contiguous():
        _cat_fill_triton(out, A, dim)
    else:
        tmp = torch.empty(
            out_shape,
            dtype=out.dtype,
            device=out.device,
        )

        _cat_fill_triton(tmp, A, dim)
        out.copy_(tmp)

    return out
