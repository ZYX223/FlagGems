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

from flag_gems.ops.pow import pow_func_tensor_scalar
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _pow_small_integer_kernel(x, out, n, SQUARE: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(x + offsets, mask=offsets < n, other=0.0)
    result = values * values if SQUARE else values
    tl.store(out + offsets, result, mask=offsets < n)


def pow_tensor_scalar(A, exponent):
    logger.debug("GEMS POW_TENSOR_SCALAR")
    if (
        A.device.type == "musa"
        and A.dtype == torch.float32
        and A.is_contiguous()
        and type(exponent) in (int, float)
        and exponent in (1, 2)
        and not A.is_neg()
    ):
        out = torch.empty_like(A)
        n = A.numel()
        if n:
            with torch_device_fn.device(A.device):
                _pow_small_integer_kernel[(triton.cdiv(n, 1024),)](
                    A,
                    out,
                    n,
                    SQUARE=exponent == 2,
                    BLOCK=1024,
                    num_warps=4,
                )
        return out
    return pow_func_tensor_scalar(A, exponent)
