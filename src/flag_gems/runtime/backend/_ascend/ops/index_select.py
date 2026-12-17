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

from flag_gems.runtime.backend._ascend import heuristics_config_utils as _hcu
from flag_gems.utils import dim_compress, libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


@libentry()
@triton.heuristics(_hcu.HEURISTICS_CONFIGS["index_select"])
@triton.jit
def index_select_kernel(
    inp, out, M, N, index, index_len, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
):
    pid_x = ext.program_id(axis=0)
    pid_y = ext.program_id(axis=1)
    num_pid_x = ext.num_programs(axis=0)
    loop_count = tl.cdiv(M, num_pid_x)
    for loop in range(0, loop_count):
        rows_offsets = (pid_x * loop_count + loop) * BLOCK_M + tl.arange(0, BLOCK_M)[
            :, None
        ]
        rows_mask = rows_offsets < M
        cols_offsets = pid_y * BLOCK_N + tl.arange(0, BLOCK_N)

        out_mask = rows_mask and (cols_offsets < index_len)

        indices = tl.load(
            index + cols_offsets, mask=(cols_offsets < index_len), other=0
        )
        inp_off = rows_offsets * N + indices[None, :]
        out_off = rows_offsets * index_len + cols_offsets[None, :]

        selected = tl.load(inp + inp_off, mask=rows_mask, other=0.0)
        tl.store(out + out_off, selected, mask=out_mask)


@libentry()
@triton.jit
def index_select_rows_kernel(
    inp,
    out,
    index,
    index_len,
    ROW_STRIDE: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
):
    program = ext.program_id(axis=0).to(tl.int64)
    features = tl.arange(0, 512).to(tl.int64)
    for block in range(ROWS_PER_PROGRAM):
        row = program * ROWS_PER_PROGRAM + block
        active = row < index_len
        # Tail pointers stay inside both allocations even if masked lowering
        # materializes an address. Index validation precedes every launch.
        safe_row = tl.where(active, row, 0)
        node = tl.load(index + safe_row, mask=active, other=0).to(tl.int64)
        values = tl.load(inp + node * ROW_STRIDE + features, mask=active, other=0.0)
        tl.store(out + safe_row * 512 + features, values, mask=active)


def index_select(inp, dim, index):
    logger.debug("GEMS_ASCEND INDEX_SELECT")
    assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
    assert index.ndim <= 1, "Index should have dimension 1 or 0"
    if index.dtype not in (torch.int32, torch.int64):
        raise TypeError("index_select requires an int32 or int64 index")
    if index.device != inp.device:
        raise ValueError("index_select input and index must be on the same device")

    if index.ndim == 0:
        index = index.unsqueeze(0)
    dim = dim % inp.ndim
    inp_shape = list(inp.shape)
    index_len = index.numel()
    N = inp_shape[dim]

    # A generator assertion neither checks bounds nor avoids Tensor iteration.
    # Reject invalid indices before the gather can form input addresses.
    if index_len and ((index < 0) | (index >= N)).any().item():
        raise IndexError("index_select index out of range")
    if index_len == 0 or inp.numel() == 0:
        out_shape = list(inp_shape)
        out_shape[dim] = index_len
        return torch.empty(out_shape, dtype=inp.dtype, device=inp.device)
    index = index.resolve_neg().contiguous()

    # Read whole feature rows directly, including views into padded storage.
    if (
        inp.dtype == torch.float32
        and not inp.is_neg()
        and inp.ndim == 3
        and inp.shape[0] == 1
        and dim == 1
        and inp.shape[2] == 512
        and inp.stride(2) == 1
        and inp.stride(1) >= 512
    ):
        out = torch.empty((1, index_len, 512), dtype=inp.dtype, device=inp.device)
        rows_per_program = triton.cdiv(index_len, 65535)
        grid = (triton.cdiv(index_len, rows_per_program),)
        index_select_rows_kernel[grid](
            inp,
            out,
            index,
            index_len,
            ROW_STRIDE=inp.stride(1),
            ROWS_PER_PROGRAM=rows_per_program,
        )
        return out

    # with dim_compress
    inp = dim_compress(inp, dim)
    M = inp.numel() // N
    out_shape = list(inp.shape)
    out_shape[inp.ndim - 1] = index_len
    out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)

    def grid(meta):
        dim0 = triton.cdiv(M, meta["BLOCK_M"])
        dim1 = triton.cdiv(index_len, meta["BLOCK_N"]) if index_len > 0 else 1
        while dim0 * dim1 >= 65536:
            dim0 = triton.cdiv(dim0, 2)
        return (
            dim0,
            dim1,
        )

    index_select_kernel[grid](inp, out, M, N, index, index_len)
    if dim != out.ndim - 1:
        order = [i for i in range(out.ndim - 1)]
        order.insert(dim, out.ndim - 1)
        return out.permute(order).contiguous()
    else:
        return out
