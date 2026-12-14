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

from flag_gems.ops.silu import silu_backward_kernel, silu_forward
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, pointwise_dynamic

from . import _matrix

_FUSE_SILU = _matrix._ENABLED and _matrix._MATRIX90

logger = logging.getLogger(__name__)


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
def _silu_contiguous_kernel(x, out, rounded, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(x + offsets, mask=offsets < n, other=0.0)
    result = tl.fdiv(values, 1.0 + tl.exp(-values))
    tl.store(out + offsets, result, mask=offsets < n)
    if rounded is not None:
        tl.store(rounded + offsets, _matrix.round_tf32_rne(result), mask=offsets < n)


def silu(self):
    logger.debug("GEMS SILU FORWARD")
    if (
        self.device.type == "musa"
        and self.dtype == torch.float32
        and self.is_contiguous()
        and not self.is_neg()
    ):
        output = torch.empty_like(self)
        n = self.numel()
        rounded = None
        if (
            _FUSE_SILU and self.shape in ((1, 131072, 512), (1, 327660, 512))
            and not torch.is_inference_mode_enabled() and _matrix.s5000_tf32(self, self)
        ):
            rounded = torch.empty_like(self)
        if n:
            with torch_device_fn.device(self.device):
                _silu_contiguous_kernel[(triton.cdiv(n, 1024),)](
                    self, output, rounded, n, BLOCK=1024, num_warps=4
                )
        if rounded is not None:
            _matrix.offer_edge(output, rounded)
        return output
    return silu_forward(self)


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
    return silu_backward_kernel(self, grad_output)
