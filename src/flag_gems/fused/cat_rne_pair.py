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
from flag_gems.utils.matmul_precision import round_tf32_rne


@libentry()
@triton.jit
def _cat_rne_pair_kernel(
    a,
    b,
    c,
    out,
    rounded,
    rows,
    stride_a,
    stride_b,
    stride_c,
    PARTS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    j = tl.arange(0, WIDTH)
    offset = i[:, None] * (PARTS * WIDTH) + j[None, :]
    mask = i[:, None] < rows
    x = tl.load(a + i[:, None] * stride_a + j[None, :], mask, other=0.0)
    y = tl.load(b + i[:, None] * stride_b + j[None, :], mask, other=0.0)
    tl.store(out + offset, x, mask)
    tl.store(rounded + offset, round_tf32_rne(x), mask)
    tl.store(out + offset + WIDTH, y, mask)
    tl.store(rounded + offset + WIDTH, round_tf32_rne(y), mask)
    if PARTS == 3:
        z = tl.load(c + i[:, None] * stride_c + j[None, :], mask, other=0.0)
        tl.store(out + offset + 2 * WIDTH, z, mask)
        tl.store(rounded + offset + 2 * WIDTH, round_tf32_rne(z), mask)


def cat_rne_pair(tensors):
    """Concatenate two or three equal FP32 matrices and also return their TF32 values."""
    if len(tensors) not in (2, 3):
        raise ValueError("expected two or three inputs")
    a = tensors[0]
    if a.ndim != 2 or any(
        t.shape != a.shape
        or t.device != a.device
        or t.dtype != torch.float32
        or t.stride(1) != 1
        or t.is_neg()
        for t in tensors
    ):
        raise ValueError(
            "expected two or three matching FP32 matrices with unit column stride"
        )
    rows, width = a.shape
    if width < 1 or width & (width - 1):
        raise ValueError("column count must be a power of two")
    b, c = tensors[1], tensors[-1]
    out = a.new_empty((rows, len(tensors) * width))
    rounded = torch.empty_like(out)
    if rows:
        with torch_device_fn.device(a.device):
            _cat_rne_pair_kernel[(triton.cdiv(rows, 2),)](
                a,
                b,
                c,
                out,
                rounded,
                rows,
                a.stride(0),
                b.stride(0),
                c.stride(0),
                len(tensors),
                width,
                2,
                num_warps=4,
            )
    return out, rounded
