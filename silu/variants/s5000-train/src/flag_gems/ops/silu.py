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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, pointwise_dynamic
from flag_gems.utils.triton_lang_extension import div_rn

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")])
@triton.jit
def silu_forward(x):
    x_fp32 = x.to(tl.float32)
    y = tl.fdiv(x_fp32, (1.0 + tl.exp(-x_fp32)))
    return y


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")])
@triton.jit
def silu_backward_kernel(x, dy):
    dy_fp32 = dy.to(tl.float32)
    x_fp32 = x.to(tl.float32)
    sigma = div_rn(1.0, 1.0 + tl.exp(-x_fp32))
    dx = dy_fp32 * sigma * (1.0 + x_fp32 * (1.0 - sigma))
    return dx


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")])
@triton.jit
def silu_backward_musa_fast(x, dy):
    dy_fp32 = dy.to(tl.float32)
    x_fp32 = x.to(tl.float32)
    denominator = 1.0 + tl.exp(-x_fp32)
    sigma = tl.fdiv(1.0, denominator)
    # Preserve the exact sigmoid endpoints, including when exp overflows.
    sigma = tl.where(denominator == 1.0, 1.0, sigma)
    sigma = tl.where(denominator == float("inf"), 0.0, sigma)
    dx = dy_fp32 * sigma * (1.0 + x_fp32 * (1.0 - sigma))
    return dx


@libentry()
@triton.jit
def _silu_contiguous_kernel(x, out, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(x + offsets, mask=offsets < n, other=0.)
    result = tl.fdiv(values, 1.0 + tl.exp(-values))
    tl.store(out + offsets, result, mask=offsets < n)


def silu(self):
    logger.debug("GEMS SILU FORWARD")
    if (self.device.type == "musa" and self.dtype == torch.float32
            and self.is_contiguous() and not self.is_neg()):
        output = torch.empty_like(self)
        n = self.numel()
        if n:
            with torch_device_fn.device(self.device):
                _silu_contiguous_kernel[(triton.cdiv(n, 1024),)](self, output, n, BLOCK=1024, num_warps=4)
        return output
    output = silu_forward(self)
    return output


def silu_backward(grad_output, self):
    logger.debug("GEMS SILU BACKWARD")
    if (
        self.device.type == "musa"
        and self.device == grad_output.device
        and self.dtype == grad_output.dtype == torch.float32
        and self.shape == grad_output.shape
        and self.is_contiguous()
        and grad_output.is_contiguous()
        and not (self.is_neg() or grad_output.is_neg())
    ):
        logger.debug("GEMS SILU_BACKWARD_FAST_DIV")
        return silu_backward_musa_fast(self, grad_output)
    grad_input = silu_backward_kernel(self, grad_output)
    return grad_input


def silu_(A):
    logger.debug("GEMS SILU_ FORWARD")
    out = silu_forward(A, out0=A)
    return out
