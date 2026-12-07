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
from typing import List, Tuple, Union

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


def _is_float8_e8m0fnu(dtype: torch.dtype) -> bool:
    return str(dtype) == "torch.float8_e8m0fnu"


def _should_use_uint8_view_path(
    A: Union[Tuple[torch.Tensor, ...], List[torch.Tensor]],
) -> bool:
    if len(A) == 0:
        return False
    first_dtype = A[0].dtype
    if not _is_float8_e8m0fnu(first_dtype):
        return False
    if A[0].element_size() != 1:
        return False
    for tensor in A[1:]:
        if tensor.dtype != first_dtype or tensor.element_size() != 1:
            return False
    return True


def _cat_build_working_list_uint8_view(
    A: Union[Tuple[torch.Tensor, ...], List[torch.Tensor]],
    dim: int,
):
    original_dtype = A[0].dtype
    A_u8 = [tensor.view(torch.uint8) for tensor in A]
    mode, payload = _cat_build_working_list(A_u8, dim)
    return mode, payload, original_dtype


@triton.jit
def cat_copy_func_kernel_4(
    out_ptr,
    in_ptr_a,
    in_ptr_b,
    in_ptr_c,
    in_ptr_d,
    dim_size_in_a,
    dim_size_in_b,
    dim_size_in_c,
    dim_size_in_d,
    dim_size_out,
    dim_prod_post,
    dim_offset_a: tl.int64,
    dim_offset_b: tl.int64,
    dim_offset_c: tl.int64,
    dim_offset_d: tl.int64,
    total_elements_a,
    total_elements_b,
    total_elements_c,
    total_elements_d,
    BLOCK_X: tl.constexpr,
):
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)

    if pid_y == 0:
        in_ptr = in_ptr_a
        dim_size_in = tl.cast(dim_size_in_a, tl.int64)
        dim_offset = tl.cast(dim_offset_a, tl.int64)
        total_elements = tl.cast(total_elements_a, tl.int64)
    elif pid_y == 1:
        in_ptr = in_ptr_b
        dim_size_in = tl.cast(dim_size_in_b, tl.int64)
        dim_offset = tl.cast(dim_offset_b, tl.int64)
        total_elements = tl.cast(total_elements_b, tl.int64)
    elif pid_y == 2:
        in_ptr = in_ptr_c
        dim_size_in = tl.cast(dim_size_in_c, tl.int64)
        dim_offset = tl.cast(dim_offset_c, tl.int64)
        total_elements = tl.cast(total_elements_c, tl.int64)
    else:
        in_ptr = in_ptr_d
        dim_size_in = tl.cast(dim_size_in_d, tl.int64)
        dim_offset = tl.cast(dim_offset_d, tl.int64)
        total_elements = tl.cast(total_elements_d, tl.int64)

    block_start = pid_x * BLOCK_X
    offsets = tl.arange(0, BLOCK_X)
    mask = block_start + offsets < total_elements

    idx = block_start + offsets

    pre_idx = idx // (dim_size_in * dim_prod_post)
    dim_idx = (idx // dim_prod_post) % dim_size_in
    post_idx = idx % dim_prod_post

    out_idx = (
        pre_idx * dim_size_out * dim_prod_post
        + (dim_idx + dim_offset) * dim_prod_post
        + post_idx
    )

    data = tl.load(in_ptr + idx, mask=mask)
    tl.store(out_ptr + out_idx, data, mask=mask)


def _cat_run_kernel(
    A: List[torch.Tensor],
    dim: int,
    out_shape: List[int],
    out: torch.Tensor,
):
    BLOCK = 1024
    dim_offset = 0
    i = 0
    while i < len(A):
        tensors_in_batch = A[i : i + 4]
        num_tensors_in_batch = len(tensors_in_batch)

        args = []
        total_elements_list = []
        current_dim_offset = dim_offset

        for j in range(4):
            if j < num_tensors_in_batch:
                tensor = tensors_in_batch[j].contiguous()
                shape = tensor.shape
                total_elements = tensor.numel()
                dim_size_in = shape[dim]

                args.extend([tensor, dim_size_in, current_dim_offset, total_elements])
                total_elements_list.append(total_elements)
                current_dim_offset += dim_size_in
            else:
                args.extend([tensors_in_batch[0], 0, 0, 0])
                total_elements_list.append(0)

        dim_size_out = out_shape[dim]
        dim_prod_post = 1
        for d in range(dim + 1, A[0].ndim):
            dim_prod_post *= A[0].shape[d]

        grid_y = num_tensors_in_batch
        max_elements_in_batch = max(total_elements_list) if total_elements_list else 0
        grid = (triton.cdiv(max_elements_in_batch, BLOCK), grid_y)

        (
            tensor_a,
            dim_size_in_a,
            dim_offset_a,
            total_elements_a,
            tensor_b,
            dim_size_in_b,
            dim_offset_b,
            total_elements_b,
            tensor_c,
            dim_size_in_c,
            dim_offset_c,
            total_elements_c,
            tensor_d,
            dim_size_in_d,
            dim_offset_d,
            total_elements_d,
        ) = args

        cat_copy_func_kernel_4[grid](
            out,
            tensor_a,
            tensor_b,
            tensor_c,
            tensor_d,
            dim_size_in_a,
            dim_size_in_b,
            dim_size_in_c,
            dim_size_in_d,
            dim_size_out,
            dim_prod_post,
            dim_offset_a,
            dim_offset_b,
            dim_offset_c,
            dim_offset_d,
            total_elements_a,
            total_elements_b,
            total_elements_c,
            total_elements_d,
            BLOCK_X=BLOCK,
        )

        dim_offset = current_dim_offset
        i += num_tensors_in_batch


def _cat_build_working_list(
    A: Union[Tuple[torch.Tensor, ...], List[torch.Tensor]], dim: int
):
    """Returns (mode, payload) where mode is 'single'|'empty'|'multi'."""
    if len(A) == 0:
        raise RuntimeError("torch.cat(): expected a non-empty list of Tensors")
    if len(A) == 1:
        return "single", A[0]

    device = A[0].device
    dtype = A[0].dtype
    A = list(A)
    for i in range(len(A) - 1, -1, -1):
        if A[i].shape == torch.Size([0]):
            A.pop(i)
    if len(A) == 0:
        return "empty", torch.tensor([], device=device, dtype=dtype)
    if len(A) == 1:
        return "single", A[0]

    assert dim >= -A[0].ndim and dim < A[0].ndim, f"Invalid dim: {dim}"
    dim %= A[0].ndim

    inp_shapes = [list(_.shape) for _ in A]
    inp0_shape = inp_shapes[0]
    for s in inp_shapes[1:]:
        if len(s) != len(inp0_shape):
            raise RuntimeError(
                f"Tensors must have same number of dimensions: got {len(inp0_shape)} and {len(s)}"
            )
    for tensor_idx, inp_shape in enumerate(inp_shapes):
        for idx, (common_length, length) in enumerate(zip(inp0_shape, inp_shape)):
            if idx != dim and length != common_length:
                raise RuntimeError(
                    f"Sizes of tensors must match except in dimension {dim}. "
                    f"Expected size {common_length} but got size {length} for tensor number "
                    f"{tensor_idx} in the list"
                )

    dtypes = [t.dtype for t in A]
    dtype = dtypes[0]
    for dt in dtypes[1:]:
        dtype = torch.promote_types(dtype, dt)
    A = [t.to(dtype) if t.dtype != dtype else t for t in A]

    shapes = [t.shape for t in A]
    cat_dim_sizes = [s[dim] for s in shapes]
    out_shape = list(shapes[0])
    out_shape[dim] = sum(cat_dim_sizes)
    return "multi", (A, dim, out_shape, dtype, A[0].device)


def cat_out(
    A: Union[Tuple[torch.Tensor, ...], List[torch.Tensor]],
    dim: int = 0,
    *,
    out: torch.Tensor,
) -> torch.Tensor:
    logger.debug("GEMS CAT_OUT")
    A = list(A)
    if _should_use_uint8_view_path(A):
        mode, payload, original_dtype = _cat_build_working_list_uint8_view(A, dim)
        if mode == "single":
            t = payload.view(original_dtype)
            out.resize_(t.shape)
            if out.dtype != t.dtype:
                out.copy_(t.to(out.dtype))
            else:
                out.copy_(t)
            return out
        if mode == "empty":
            t = payload.view(original_dtype)
            out.resize_(t.shape)
            out.copy_(t)
            return out

        A_u8, dim, out_shape, _, _ = payload
        if out.dtype != original_dtype:
            raise RuntimeError(
                f"cat.out: expected out dtype {original_dtype}, got {out.dtype}"
            )
        if list(out.shape) != out_shape:
            out.resize_(out_shape)
        out_u8 = out.view(torch.uint8)
        _cat_run_kernel(A_u8, dim, out_shape, out_u8)
        return out

    mode, payload = _cat_build_working_list(A, dim)
    if mode == "single":
        t = payload
        out.resize_(t.shape)
        if out.dtype != t.dtype:
            out.copy_(t.to(out.dtype))
        else:
            out.copy_(t)
        return out
    if mode == "empty":
        t = payload
        out.resize_(t.shape)
        out.copy_(t)
        return out

    A, dim, out_shape, dtype, device = payload
    if out.dtype != dtype:
        raise RuntimeError(f"cat.out: expected out dtype {dtype}, got {out.dtype}")
    if list(out.shape) != out_shape:
        out.resize_(out_shape)
    _cat_run_kernel(A, dim, out_shape, out)
    return out


@triton.jit
def _cat_direct_rows_kernel(
    out,
    inputs,
    row_counts,
    row_strides,
    row_offsets,
    column_offsets,
    block_starts,
    WIDTHS: tl.constexpr,
    OUT_WIDTH: tl.constexpr,
    TILE_FEATURES: tl.constexpr,
    TILE_ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    for i in tl.static_range(len(WIDTHS)):
        if (pid >= block_starts[i]) & (pid < block_starts[i + 1]):
            tile = pid - block_starts[i]
            feature_blocks: tl.constexpr = (WIDTHS[i] + TILE_FEATURES[i] - 1) // TILE_FEATURES[i]
            rows = ((tile // feature_blocks) * TILE_ROWS[i] + tl.arange(0, TILE_ROWS[i])).to(tl.int64)
            cols = (tile % feature_blocks) * TILE_FEATURES[i] + tl.arange(0, TILE_FEATURES[i])
            mask = (rows < row_counts[i])[:, None] & (cols < WIDTHS[i])[None, :]
            source = rows[:, None] * row_strides[i] + cols[None, :]
            target = (rows[:, None] + row_offsets[i]) * OUT_WIDTH + cols[None, :] + column_offsets[i]
            data = tl.load(inputs[i] + source, mask=mask, other=0)
            tl.store(out + target, data, mask=mask)


def _can_use_cat_direct_rows(tensors, dim):
    if dim not in (1, 2) or not 2 <= len(tensors) <= 4:
        return False
    device = tensors[0].device
    return device.type == "musa" and all(
        t.device == device
        and t.layout == torch.strided
        and t.dtype == torch.float32
        and not t.is_neg()
        and t.ndim == 3
        and t.shape[0] == 1
        and t.shape[1] > 0
        and 0 < t.shape[2] <= 2048
        and t.stride(2) == 1
        and t.stride(1) >= t.shape[2]
        for t in tensors
    )


def _cat_direct_rows(tensors, dim, out):
    logger.debug("GEMS CAT_DIRECT_ROWS")
    widths = tuple(t.shape[2] for t in tensors)
    row_counts = tuple(t.shape[1] for t in tensors)
    row_strides = tuple(t.stride(1) for t in tensors)
    tile_features = tuple(min(512, triton.next_power_of_2(w)) for w in widths)
    tile_rows = tuple(2048 // b for b in tile_features)
    block_starts = [0]
    row_offsets = [0]
    column_offsets = [0]
    for rows, width, tr, tf in zip(row_counts, widths, tile_rows, tile_features):
        block_starts.append(block_starts[-1] + triton.cdiv(rows, tr) * triton.cdiv(width, tf))
        row_offsets.append(row_offsets[-1] + (rows if dim == 1 else 0))
        column_offsets.append(column_offsets[-1] + (width if dim == 2 else 0))
    with torch_device_fn.device(out.device):
        _cat_direct_rows_kernel[(block_starts[-1],)](
            out,
            tuple(tensors),
            row_counts,
            row_strides,
            tuple(row_offsets[:-1]),
            tuple(column_offsets[:-1]),
            tuple(block_starts),
            WIDTHS=widths,
            OUT_WIDTH=out.shape[2],
            TILE_FEATURES=tile_features,
            TILE_ROWS=tile_rows,
        )
    return out


def cat(
    A: Union[Tuple[torch.Tensor, ...], List[torch.Tensor]], dim: int = 0
) -> torch.Tensor:
    logger.debug("GEMS CAT")
    A = list(A)
    if _should_use_uint8_view_path(A):
        mode, payload, original_dtype = _cat_build_working_list_uint8_view(A, dim)
        if mode == "single":
            return payload.view(original_dtype)
        if mode == "empty":
            return payload.view(original_dtype)

        A_u8, dim, out_shape, _, device = payload
        out_u8 = torch.empty(out_shape, dtype=torch.uint8, device=device)
        _cat_run_kernel(A_u8, dim, out_shape, out_u8)
        return out_u8.view(original_dtype)

    mode, payload = _cat_build_working_list(A, dim)
    if mode == "single":
        return payload
    if mode == "empty":
        return payload

    tensors, dim, out_shape, dtype, device = payload
    out = torch.empty(out_shape, dtype=dtype, device=device)
    if _can_use_cat_direct_rows(A, dim):
        return _cat_direct_rows(tensors, dim, out)
    _cat_run_kernel(tensors, dim, out_shape, out)
    return out
