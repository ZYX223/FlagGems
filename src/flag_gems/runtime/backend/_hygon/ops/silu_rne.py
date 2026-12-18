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
from flag_gems.utils import libentry
from flag_gems.utils.matmul_precision import round_tf32_rne

from .addmm import addmm_rne
from .addmm.kernels import _canonicalize_prerounded_tf32
from .mm import _launch_mm, _preround_dense

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _silu_rne_kernel(x, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(x + i, mask=i < n, other=0.0)
    y = tl.fdiv(value, 1.0 + tl.exp(-value))
    tl.store(out + i, _canonicalize_prerounded_tf32(round_tf32_rne(y)), mask=i < n)


def silu_rne(x):
    """Compute SiLU in FP32 and return its rounded XF32 operand in FP32 storage."""
    logger.debug("GEMS_HYGON SILU_RNE")
    if x.dtype != torch.float32 or not x.is_contiguous() or x.is_neg():
        raise ValueError("silu_rne expects a contiguous FP32 tensor")
    out = torch.empty_like(x)
    if x.numel():
        with torch_device_fn.device(x.device):
            _silu_rne_kernel[(triton.cdiv(x.numel(), 1024),)](
                x, out, x.numel(), BLOCK=1024, num_warps=4
            )
    return out


def silu_addmm_rne_forward(x, weight, bias):
    """Return the projection and its two canonical XF32 operands for backward."""
    with torch_device_fn.device(x.device):
        rx = silu_rne(x)
        rw = _preround_dense(weight)
        return addmm_rne(bias, rx, rw.T, b_rne=True), rx, rw


def silu_addmm_rne_backward(grad, x, rx, rw):
    """Reuse the forward operands, with a separate rounded gradient per product."""
    g = grad.contiguous().view(-1, rw.size(0))
    with torch_device_fn.device(g.device):
        da = _launch_mm(_preround_dense(g), rw, "tf32", pre_rounded=True)
        dw = _launch_mm(_preround_dense(g).T, rx, "tf32", pre_rounded=True)
        dx = torch.ops.aten.silu_backward.default(da.view_as(x), x)
        return dx, dw, g.sum(0)
