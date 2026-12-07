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

from flag_gems import runtime
from flag_gems.utils import dim_compress, libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


@libentry()
@triton.heuristics(runtime.get_heuristic_config("index_select"))
@triton.jit
def index_select_kernel(
    inp, out, M, N, index, index_len, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
):
    pid_x = ext.program_id(axis=0)
    pid_y = ext.program_id(axis=1)
    rows_offsets = pid_x * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    rows_mask = rows_offsets < M
    cols_offsets = pid_y * BLOCK_N + tl.arange(0, BLOCK_N)

    out_mask = rows_mask and (cols_offsets < index_len)

    indices = tl.load(index + cols_offsets, mask=(cols_offsets < index_len), other=0)
    valid_lower_bound = indices >= 0
    valid_upper_bound = indices < N
    index_valid_mask = valid_lower_bound & valid_upper_bound

    inp_off = rows_offsets * N + indices[None, :]
    out_off = rows_offsets * index_len + cols_offsets[None, :]

    final_mask = out_mask & index_valid_mask
    selected = tl.load(inp + inp_off, mask=final_mask, other=0.0)
    tl.store(out + out_off, selected, mask=final_mask)


@libentry()
@triton.jit
def index_select_feature_rows_kernel(
    inp,
    out,
    index,
    total,
    index_len,
    FEATURES: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    PREFIX_SHAPE: tl.constexpr,
    PREFIX_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Output-contiguous lanes read the feature suffix directly, without layout copies.
    start = ext.program_id(0).to(tl.int64) * BLOCK
    step = ext.num_programs(0).to(tl.int64) * BLOCK
    for base in range(start, total, step):
        pos = base + tl.arange(0, BLOCK).to(tl.int64)
        active = pos < total
        feature = pos % FEATURES
        row = (pos // FEATURES) % index_len
        prefix = pos // (FEATURES * index_len)
        offset = tl.full((BLOCK,), 0, tl.int64)
        for axis in tl.static_range(len(PREFIX_SHAPE) - 1, -1, -1):
            coordinate = prefix % PREFIX_SHAPE[axis]
            prefix = prefix // PREFIX_SHAPE[axis]
            offset += coordinate * PREFIX_STRIDE[axis]
        selected = tl.load(index + row, mask=active, other=0).to(tl.int64)
        values = tl.load(
            inp + offset + selected * ROW_STRIDE + feature, mask=active, other=0
        )
        tl.store(out + pos, values, mask=active)


@libentry()
@triton.jit
def _check_feature_row_indices(index, length, rows, invalid, BLOCK: tl.constexpr):
    pos = ext.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    active = pos < length
    selected = tl.load(index + pos, mask=active, other=0).to(tl.int64)
    bad = active & ((selected < 0) | (selected >= rows))
    if tl.max(bad.to(tl.int32), axis=0) != 0:
        tl.atomic_or(invalid, 1)


def _validated_row_indices(index, rows):
    length = index.numel()
    # Validate before using indices as offsets. The kernel reads a flat index array.
    index = index.resolve_neg().contiguous()
    block = 1024
    if length:
        invalid = torch.zeros((), device=index.device, dtype=torch.int32)
        with runtime.torch_device_fn.device(index.device):
            _check_feature_row_indices[(triton.cdiv(length, block),)](
                index, length, rows, invalid, BLOCK=block
            )
        if invalid.item():
            raise IndexError("index_select index out of range")
    return index


def _try_select_feature_rows(inp, dim, index):
    """Return contiguous feature rows, or None to use the original layout path."""
    if not (
        inp.ndim >= 2
        and dim == inp.ndim - 2
        and inp.shape[-1] > 0
        and inp.layout == torch.strided
        and index.layout == torch.strided
        and inp.stride(-1) == 1
        and not inp.is_neg()
        and not inp.is_conj()
        and inp.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and index.dtype in (torch.int32, torch.int64)
        and index.device == inp.device
    ):
        return None

    length = index.numel()
    index = _validated_row_indices(index, inp.shape[dim])
    block = 1024
    out = inp.new_empty((*inp.shape[:-2], length, inp.shape[-1]))
    if out.numel() == 0:
        return out

    grid = (min(triton.cdiv(out.numel(), block), 65535),)
    with runtime.torch_device_fn.device(inp.device):
        index_select_feature_rows_kernel[grid](
            inp,
            out,
            index,
            out.numel(),
            length,
            FEATURES=inp.shape[-1],
            ROW_STRIDE=inp.stride(-2),
            PREFIX_SHAPE=tuple(inp.shape[:-2]),
            PREFIX_STRIDE=tuple(inp.stride()[:-2]),
            BLOCK=block,
            num_warps=4,
        )
    return out


def index_select(inp, dim, index):
    logger.debug("GEMS INDEX_SELECT")
    assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
    assert index.ndim <= 1, "Index should have dimension 1 or 0"

    if index.ndim == 0:
        index = index.unsqueeze(0)
    dim = dim % inp.ndim
    if runtime.device.vendor_name in ("hygon", "thead"):
        rows = _try_select_feature_rows(inp, dim, index)
        if rows is not None:
            return rows
    inp_shape = list(inp.shape)
    index_len = index.numel()

    # with dim_compress
    inp = dim_compress(inp, dim)
    N = inp_shape[dim]
    M = inp.numel() // N
    out_shape = list(inp.shape)
    out_shape[inp.ndim - 1] = index_len
    out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)

    grid = lambda meta: (
        triton.cdiv(M, meta["BLOCK_M"]),
        triton.cdiv(index_len, meta["BLOCK_N"]),
    )
    index_select_kernel[grid](inp, out, M, N, index, index_len)
    if dim != out.ndim - 1:
        order = [i for i in range(out.ndim - 1)]
        order.insert(dim, out.ndim - 1)
        out = out.permute(order).contiguous()
        return out.reshape(out.shape)
    else:
        return out
