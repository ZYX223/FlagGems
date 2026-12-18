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

from flag_gems.runtime import torch_device_fn

from ..ops.addmm import _project_tf32, addmm
from ..ops.gemm_common import round_tf32_rne
from .silu_addmm import _eligible, silu_addmm

logger = logging.getLogger(__name__)


@triton.jit
def _lanes4(a, size: tl.constexpr):
    even, odd = tl.split(tl.reshape(a, (size, 2, 2)))
    x0, x2 = tl.split(even)
    x1, x3 = tl.split(odd)
    return x0, x1, x2, x3


@triton.jit
def _addmm_silu_tf32_kernel(
    X,
    W,
    Bias,
    Out,
    M,
    WIDTH: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    p = tl.program_id(0)
    i = p // (WIDTH // BN) * BM + tl.arange(0, BM)
    j = p % (WIDTH // BN) * BN + tl.arange(0, BN)
    f = tl.arange(0, 4)
    xs = _lanes4(tl.load(X + i[:, None] * 4 + f[None, :], i[:, None] < M, 0.0), BM)
    ws = _lanes4(tl.load(W + j[:, None] * 4 + f[None, :]), BN)
    # Keep the four terms in the FP32 K=4 projection's original order.
    z = xs[0][:, None] * ws[0][None, :]
    for a in tl.static_range(1, 4):
        z += xs[a][:, None] * ws[a][None, :]
    z += tl.load(Bias + j)[None, :]
    z = tl.fdiv(z, 1.0 + tl.exp(-z))
    tl.store(
        Out + i[:, None] * WIDTH + j[None, :], round_tf32_rne(z), mask=i[:, None] < M
    )


def addmm_silu_addmm(bias, mat1, mat2, out_bias, weight):
    """Fuse a four-column projection and SiLU into the next TF32 input."""
    logger.debug("GEMS_MTHREADS ADDMM_SILU_ADDMM")
    m = mat1.size(0)
    if (
        mat1.shape == (m, 4)
        and mat2.shape == (4, 512)
        and bias.shape == (512,)
        and weight.shape == (512, 512)
        and mat2.T.is_contiguous()
        and m >= 4096
    ):
        activation = mat1.new_empty((m, 512))
        if _eligible(activation, out_bias, weight, mat1, mat2.T, bias):
            with torch_device_fn.device(mat1.device):
                _addmm_silu_tf32_kernel[(triton.cdiv(m, 32) * 4,)](
                    mat1, mat2.T, bias, activation, m, 512, 32, 128, num_warps=8
                )
            return _project_tf32(activation, weight, out_bias)
    return silu_addmm(addmm(bias, mat1, mat2), out_bias, weight)
