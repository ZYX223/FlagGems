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
from flag_gems.utils.triton_lang_extension import div_rn


@libentry()
@triton.jit(do_not_specialize=["alpha"])
def _pointwise(X, Y, OUT, N, alpha, OP: tl.constexpr, BLOCK: tl.constexpr):
    for base in range(tl.program_id(0) * BLOCK, N, tl.num_programs(0) * BLOCK):
        offsets = base.to(tl.int64) + tl.arange(0, BLOCK).to(tl.int64)
        x = tl.load(X + offsets, offsets < N, other=0)
        if OP == 0:
            y = tl.load(Y + offsets, offsets < N, other=0)
            out = x + y * alpha
        elif OP == 1:
            out = tl.fdiv(x, 1.0 + tl.exp(-x))
        else:
            dy = tl.load(Y + offsets, offsets < N, other=0)
            sigma = div_rn(1.0, 1.0 + tl.exp(-x))
            out = dy * sigma * (1.0 + x * (1.0 - sigma))
        tl.store(OUT + offsets, out, offsets < N)


def eligible(x):
    return (
        isinstance(x, torch.Tensor)
        and x.device.type == "npu"
        and x.dtype == torch.float32
        and x.layout == torch.strided
        and x.is_contiguous()
        and not x.is_conj()
        and not x.is_neg()
    )


def equal_contiguous(x, y):
    return eligible(x) and eligible(y) and x.shape == y.shape and x.device == y.device


def run_pointwise(x, y, kind, alpha=1.0):
    out = torch.empty_like(x)
    n = x.numel()
    if n:
        block = min(4096, triton.next_power_of_2(n))
        grid = min(triton.cdiv(n, block), 48)
        with torch_device_fn.device(x.device):
            _pointwise[(grid,)](
                x, y, out, n, alpha, kind, block, num_warps=4, multibuffer=False
            )
    return out
