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

"""Ascend zero creation: allocation metadata plus contiguous Triton stores."""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend.utils import CORE_NUM
from flag_gems.utils import libentry


@libentry()
@triton.jit
def zero_creation_kernel(
    OUT,
    N,
    BLOCK: tl.constexpr,
    SEGMENTED: tl.constexpr,
    ALIGNED: tl.constexpr,
    I64: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK)
    if I64:
        N = N.to(tl.int64)
        offsets = offsets.to(tl.int64)
    if SEGMENTED:
        tiles = tl.cdiv(N, BLOCK)
        per = tl.cdiv(tiles, tl.num_programs(0))
        start = tl.program_id(0) * per * BLOCK
        stop = tl.minimum(start + per * BLOCK, N)
        step = BLOCK
    else:
        start = tl.program_id(0) * BLOCK
        stop = N
        step = tl.num_programs(0) * BLOCK
    for base in range(start, stop, step):
        indexes = base + offsets
        if ALIGNED:
            tl.store(OUT + indexes, 0)
        else:
            tl.store(OUT + indexes, 0, indexes < N)


def fill_created(out):
    if out.layout != torch.strided or out.device.type != "npu":
        raise NotImplementedError("Ascend zero creation requires a strided NPU output")
    if out.dtype not in (
        torch.float32,
        torch.float16,
        torch.bfloat16,
        torch.int64,
        torch.int32,
        torch.int16,
        torch.int8,
        torch.uint8,
        torch.bool,
    ):
        raise NotImplementedError("unqualified Ascend zero creation dtype")
    n = out.numel()
    if n:
        # empty_like returns dense storage, including requested dense formats.
        # Write every storage element; zero is independent of logical strides.
        segmented = n >= 2**26
        block = 8192 if segmented and n < 2**31 else 4096
        cap = CORE_NUM if segmented else 2 * CORE_NUM
        with torch_device_fn.device(out.device):
            grid = min(triton.cdiv(n, block), cap)
            # Include ceil-div and the padded final segment in the width proof.
            extent = triton.cdiv(triton.cdiv(n, block), grid) * grid * block
            zero_creation_kernel[(grid,)](
                out,
                n,
                block,
                segmented,
                n % block == 0,
                extent >= 2**31,
                num_warps=4,
                multibuffer=False,
            )
    return out


def zeros(size, *, dtype=None, layout=None, device=None, pin_memory=None):
    if device is None:
        device = torch.device("npu")
    out = torch.empty(
        size, dtype=dtype, layout=layout, device=device, pin_memory=pin_memory
    )
    return fill_created(out)
