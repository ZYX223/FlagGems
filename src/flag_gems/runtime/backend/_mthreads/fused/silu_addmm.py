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

from flag_gems.ops.silu import silu
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from ..ops.addmm import _can_project_tf32, _project_tf32, addmm
from ..ops.gemm_common import round_tf32_rne

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _silu_to_tf32_kernel(
    input,
    output,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    value = tl.load(input + offsets, mask=mask, other=0.0).to(tl.float32)
    activated = tl.fdiv(value, 1.0 + tl.exp(-value))
    packed = round_tf32_rne(activated)
    tl.store(output + offsets, packed, mask=mask)


def _eligible(x, bias, mat2, *inputs, beta=1, alpha=1):
    return (
        x.ndim == mat2.ndim == 2
        and x.size(1) == mat2.size(0)
        and x.is_contiguous()
        and all(
            t.device == x.device and t.dtype == x.dtype and t.is_contiguous()
            for t in inputs
        )
        and _can_project_tf32(
            bias,
            x,
            mat2,
            None,
            torch.is_grad_enabled()
            and any(t.requires_grad for t in (x, bias, mat2, *inputs)),
            beta,
            alpha,
        )
    )


def _activate(kernel, x, *residuals):
    activation = torch.empty_like(x)
    grid = (triton.cdiv(x.numel(), 1024),)
    with torch_device_fn.device(x.device):
        kernel[grid](x, *residuals, activation, x.numel(), BLOCK_SIZE=1024)
    return activation


def silu_addmm(input, bias, mat2, *, beta=1, alpha=1):
    logger.debug("GEMS_MTHREADS SILU_ADDMM")
    if _eligible(input, bias, mat2, beta=beta, alpha=alpha):
        return _project_tf32(_activate(_silu_to_tf32_kernel, input), mat2, bias)
    return addmm(bias, silu(input), mat2, beta=beta, alpha=alpha)
