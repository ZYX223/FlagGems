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

from flag_gems import runtime
from flag_gems.ops.addmm import (
    _addmm_dtype_impl,
    _addmm_impl,
    _empty_output,
    addmm_kernel,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner

logger = logging.getLogger(__name__)

# Reuse the same kernel with a two-stage pipeline on large T-Head TF32 grids.
_pipeline_stage2_kernel = libentry()(
    libtuner(
        configs=runtime.get_tuned_config("addmm_tf32"),
        key=["M", "N", "K", "stride_am", "stride_bk"],
        strategy=["align32", "align32", "align32", "align32", "align32"],
        warmup=5,
        rep=10,
    )(addmm_kernel.jit_function)
)


_addmm_rne_kernel = libentry()(addmm_kernel.jit_function)


def addmm_rne(bias, a, b, *, b_rne):
    """Vector bias, rounded FP32 left operand and column-major right operand."""
    m, k = a.shape
    n = b.size(1)
    out = a.new_empty((m, n))
    grid = (triton.cdiv(m, 128), triton.cdiv(n, 128))
    with torch_device_fn.device(a.device):
        _addmm_rne_kernel[grid](
            a,
            b,
            bias,
            out,
            1,
            1,
            m,
            n,
            k,
            *a.stride(),
            *b.stride(),
            0,
            1,
            *out.stride(),
            BLOCK_SIZE_M=128,
            BLOCK_SIZE_N=128,
            BLOCK_SIZE_K=32,
            BIAS_IS_VECTOR=True,
            BIAS_IS_SCALAR=False,
            HAS_K=True,
            IS_FP64=False,
            FLOAT32_PRECISION="tf32",
            A_RNE=True,
            B_RNE=b_rne,
            num_warps=4,
            num_stages=2,
        )
    return out


def _select_kernel(a, b, out, precision):
    # Keep narrow/underfilled output grids on the original tuner.
    if (
        a.dtype == b.dtype == out.dtype == torch.float32
        and precision == "tf32"
        and a.shape[0] > 0
        and a.shape[1] > 0
        and a.shape[1] % 32 == 0
        and b.shape[1] >= 128
        and b.shape[1] % 128 == 0
        and ((a.shape[0] + 127) // 128) * ((b.shape[1] + 127) // 128) >= 64
        and a.stride(1) == 1
        and b.stride(0) == 1
    ):
        return _pipeline_stage2_kernel
    return addmm_kernel


def addmm(bias, mat1, mat2, *, beta=1, alpha=1):
    logger.debug("GEMS_THEAD ADDMM")
    return _addmm_impl(
        bias, mat1, mat2, None, beta, alpha, select_kernel=_select_kernel
    )


def addmm_out(bias, mat1, mat2, *, beta=1, alpha=1, out=None):
    logger.debug("GEMS_THEAD ADDMM_OUT")
    return _addmm_impl(bias, mat1, mat2, out, beta, alpha, select_kernel=_select_kernel)


def addmm_dtype(bias, mat1, mat2, out_dtype, *, beta=1, alpha=1):
    logger.debug("GEMS_THEAD ADDMM_DTYPE")
    out = _empty_output(mat1, mat2, out_dtype)
    return _addmm_dtype_impl(
        bias, mat1, mat2, out_dtype, beta, alpha, out=out, select_kernel=_select_kernel
    )


def addmm_dtype_out(bias, mat1, mat2, out_dtype, *, beta=1, alpha=1, out):
    logger.debug("GEMS_THEAD ADDMM_DTYPE_OUT")
    return _addmm_dtype_impl(
        bias, mat1, mat2, out_dtype, beta, alpha, out=out, select_kernel=_select_kernel
    )


__all__ = ["addmm", "addmm_dtype", "addmm_dtype_out", "addmm_out"]
