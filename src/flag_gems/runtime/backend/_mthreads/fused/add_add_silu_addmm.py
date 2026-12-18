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

import triton
import triton.language as tl

from flag_gems.ops.add import add
from flag_gems.utils import libentry

from ..ops.addmm import _project_tf32
from ..ops.gemm_common import round_tf32_rne
from .silu_addmm import _activate, _eligible, silu_addmm

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _add_add_silu_to_tf32_kernel(
    addend,
    residual_a,
    residual_b,
    output,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    value = tl.load(addend + offsets, mask=mask, other=0.0)
    value = value + tl.load(residual_a + offsets, mask=mask, other=0.0)
    value = value + tl.load(residual_b + offsets, mask=mask, other=0.0)
    value = value.to(tl.float32)
    activated = tl.fdiv(value, 1.0 + tl.exp(-value))
    packed = round_tf32_rne(activated)
    tl.store(output + offsets, packed, mask=mask)


def add_add_silu_addmm(addend, residual_a, residual_b, bias, mat2, *, beta=1, alpha=1):
    logger.debug("GEMS_MTHREADS ADD_ADD_SILU_ADDMM")
    if addend.shape == residual_a.shape == residual_b.shape and _eligible(
        addend, bias, mat2, residual_a, residual_b, beta=beta, alpha=alpha
    ):
        return _project_tf32(
            _activate(_add_add_silu_to_tf32_kernel, addend, residual_a, residual_b),
            mat2,
            bias,
        )
    return silu_addmm(
        add(add(addend, residual_a), residual_b), bias, mat2, beta=beta, alpha=alpha
    )
