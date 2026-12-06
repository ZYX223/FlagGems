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

import flag_gems.runtime as runtime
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
    inp_off = rows_offsets * N + indices[None, :]
    out_off = rows_offsets * index_len + cols_offsets[None, :]

    selected = tl.load(inp + inp_off, mask=rows_mask, other=0.0)
    tl.store(out + out_off, selected, mask=out_mask)


@libentry()
@triton.jit
def index_select_2d_opt_kernel(inp, out, M, N, index, BLOCK_SIZE: tl.constexpr):
    pid = ext.program_id(axis=0)

    row_index = tl.load(index + pid)
    row_offset = row_index * M
    rows_mask = row_index < N

    for m in range(0, tl.cdiv(M, BLOCK_SIZE)):
        cols_offsets = m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        cols_mask = cols_offsets < M
        block_mask = rows_mask and cols_mask
        cur_inp = tl.load(inp + row_offset + cols_offsets, mask=block_mask, other=0.0)
        out_offset = pid * M + cols_offsets
        tl.store(out + out_offset, cur_inp, mask=block_mask)


# Swap two dimensions of a 2D tensor to for better memory access pattern
def dim_transpose(inp):
    return torch.transpose(inp, 0, 1).contiguous()


@libentry()
@triton.jit
def index_select_feature_rows_kernel(
    inp, out, index, total, index_len, FEATURES: tl.constexpr,
    ROW_STRIDE: tl.constexpr, PREFIX_SHAPE: tl.constexpr,
    PREFIX_STRIDE: tl.constexpr, BLOCK: tl.constexpr,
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
        values = tl.load(inp + offset + selected * ROW_STRIDE + feature,
                         mask=active, other=0)
        tl.store(out + pos, values, mask=active)

def _index_select_feature_rows(inp, dim, index):
    shape = list(inp.shape)
    length = index.numel()
    shape[dim] = length
    if length and ((index < 0) | (index >= inp.shape[dim])).any().item():
        raise IndexError("index_select index out of range")
    out = torch.empty(shape, dtype=inp.dtype, device=inp.device)
    if out.numel() == 0:
        return out
    index = index.contiguous()
    index_select_feature_rows_kernel[(min(triton.cdiv(out.numel(), 1024), 65535),)](
        inp, out, index, out.numel(), length,
        FEATURES=inp.shape[-1], ROW_STRIDE=inp.stride(-2),
        PREFIX_SHAPE=tuple(inp.shape[:-2]), PREFIX_STRIDE=tuple(inp.stride()[:-2]),
        BLOCK=1024, num_warps=4,
    )
    return out


def index_select(inp, dim, index):
    logger.debug("GEMS_METAX INDEX_SELECT")
    assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
    assert index.ndim <= 1, "Index should have dimension 1 or 0"

    if index.ndim == 0:
        index = index.unsqueeze(0)
    dim = dim % inp.ndim
    # Gather a unit-stride feature suffix directly, preserving other paths.
    if (
        inp.ndim >= 3 and dim == inp.ndim - 2 and inp.shape[-1] > 0
        and inp.stride(-1) == 1 and not inp.is_neg() and not inp.is_conj()
        and inp.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and index.dtype in (torch.int32, torch.int64) and index.device == inp.device
    ):
        return _index_select_feature_rows(inp, dim, index)
    index_len = index.numel()
    inp_shape = list(inp.shape)
    N = inp_shape[dim]
    M = inp.numel() // N
    out_shape = list(inp.shape)
    out_shape[dim] = index_len
    out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)

    if inp.ndim == 2 and dim == 0:
        BLOCK_SIZE = min(triton.next_power_of_2(M), 4096)
        if dim == 0:
            index_select_2d_opt_kernel[(index_len,)](
                inp, out, M, N, index, BLOCK_SIZE=BLOCK_SIZE
            )

            return out
    else:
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
            return out.permute(order).contiguous()
        else:
            return out
