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
from functools import lru_cache
from numbers import Number

import torch
import triton
from triton.compiler.compiler import make_backend
from triton.runtime import driver

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import broadcastable_to
from flag_gems.utils.matmul_precision import float32_dot_precision

from .kernels import (
    _round_dense_kernel,
    dense_addmm,
    grouped_addmm,
    short_k_addmm,
    tiled_addmm,
)

logger = logging.getLogger(__name__)


@lru_cache(None)
def _supports_tf32(target):
    return "tf32" in make_backend(target).parse_options({}).allowed_dot_input_precisions


def _legacy_input_precision(k, b):
    # Legacy HIP fast FP32 uses reduced inputs only for a contiguous K=512 RHS.
    if k == 512 and 1 in b.stride():
        return "fp16"
    return "ieee"


def _can_preround(bias, a, b, out, precision, alpha, beta):
    if precision != "tf32" or out is not None or alpha != 1 or beta != 1:
        return False
    if bias.dtype != torch.float32 or any(
        x.is_neg() or x.is_conj() for x in (a, b, bias)
    ):
        return False
    # The rounded buffers occupy at most 2 GiB, even for a padded RHS.
    return (a.numel() + b.numel()) * a.element_size() <= 2**31


def _use_tiled_kernel(pre_rounded, a, b):
    # Keep the original route for small matrices and other input layouts.
    m, k = a.shape
    n = b.shape[1]
    return (
        pre_rounded
        and m >= 512
        and n >= 256
        and k >= 128
        and n % 256 == 0
        and k % 32 == 0
        and m * k * n >= 2**31
        and a.stride(1) == 1
        and a.stride(0) == k
        and b.stride(0) == 1
        and b.stride(1) >= k
    )


def _preround(x, canonical):
    # Pack a sliced column-major RHS as we round it, without a separate copy.
    pack = canonical and x.stride(0) == 1 and x.stride(1) > x.size(0)
    stride = (1, x.size(0)) if pack else x.stride()
    out = torch.empty_strided(x.shape, stride, dtype=x.dtype, device=x.device)
    _round_dense_kernel[(triton.cdiv(x.numel(), 4096),)](
        x,
        out,
        x.numel(),
        CANONICAL=canonical,
        BLOCK=4096,
        WIDTH=x.size(0) if pack else 0,
        PITCH=x.stride(1) if pack else 0,
        num_warps=4,
    )
    return out


def _scalar_eq(value, target):
    return isinstance(value, Number) and value == target


def _validate_addmm_shapes(bias, mat1, mat2):
    assert mat1.shape[1] == mat2.shape[0], "Incompatible dimensions"
    assert broadcastable_to(
        bias.shape, (mat1.shape[0], mat2.shape[1])
    ), "Incompatible input shape"


def _finish_bias_only(out, bias, beta):
    bias = bias.broadcast_to(out.shape)
    if _scalar_eq(beta, 0):
        return out.zero_()
    if _scalar_eq(beta, 1):
        return out.copy_(bias)
    return torch.mul(bias, beta, out=out)


def _addmm_impl(
    bias,
    mat1,
    mat2,
    out,
    beta,
    alpha,
    *,
    canonical_a=None,
    canonical_b=None,
    fuse_silu=False,
):
    _validate_addmm_shapes(bias, mat1, mat2)
    m, k = mat1.shape
    n = mat2.shape[1]
    if out is not None:
        assert out.shape == (m, n), "Incompatible output shape"
    with torch_device_fn.device(mat1.device):
        supports_tf32 = _supports_tf32(driver.active.get_current_target())
        precision = float32_dot_precision(mat1.dtype, mat2.dtype, mat1.device.type)
        eligible = supports_tf32 and _can_preround(
            bias, mat1, mat2, out, precision, alpha, beta
        )
        tiled = _use_tiled_kernel(eligible, mat1, mat2)
        pre = tiled or (
            eligible
            and all(x.is_contiguous() or x.t().is_contiguous() for x in (mat1, mat2))
        )
        if out is None:
            out = mat1.new_empty((m, n))
        if not m or not n:
            return out
        if not k or _scalar_eq(alpha, 0):
            _finish_bias_only(out, bias, beta)
            return torch.nn.functional.silu(out) if fuse_silu else out
        for source, rounded in ((mat1, canonical_a), (mat2, canonical_b)):
            if rounded is not None:
                assert (
                    tiled
                    and rounded.shape == source.shape
                    and rounded.stride() == source.stride()
                )
                assert rounded.dtype == source.dtype and rounded.device == source.device
        if pre:
            mat1 = canonical_a if canonical_a is not None else _preround(mat1, tiled)
            mat2 = canonical_b if canonical_b is not None else _preround(mat2, tiled)
        else:
            if min(mat1.stride()) > 1:
                mat1 = mat1.contiguous()
            if min(mat2.stride()) > 1:
                mat2 = mat2.contiguous()
            if not supports_tf32 and precision == "tf32":
                precision = _legacy_input_precision(k, mat2)
        vector = bias.ndim == 1 and bias.shape[0] == n
        scalar = not vector and bias.numel() == 1
        if vector:
            sm, sn = 0, bias.stride(0)
        elif scalar:
            sm, sn = 0, 0
        else:
            sm, sn = bias.broadcast_to(out.shape).stride()

        def grid(meta):
            gm, gn = triton.cdiv(m, meta["BLOCK_SIZE_M"]), triton.cdiv(
                n, meta["BLOCK_SIZE_N"]
            )
            if not supports_tf32:
                return (gm * gn,)
            if tiled and meta["GROUP_SIZE_M"] == 1:
                return gn, gm
            return gm, gn

        short_k = not supports_tf32 and k < 16
        if supports_tf32:
            kernel = tiled_addmm if tiled else dense_addmm
        else:
            kernel = short_k_addmm if short_k else grouped_addmm
        kernel[grid](
            mat1,
            mat2,
            bias,
            out,
            alpha,
            beta,
            m,
            n,
            k,
            mat1.stride(0),
            mat1.stride(1),
            mat2.stride(0),
            mat2.stride(1),
            sm,
            sn,
            out.stride(0),
            out.stride(1),
            INPUT_PRECISION=precision,
            PRE_ROUNDED=pre,
            TILED=tiled,
            GROUPED=not supports_tf32,
            FUSE_SILU=fuse_silu,
            SHORT_K=short_k,
            BETA_IS_ZERO=beta == 0,
            BIAS_IS_VECTOR=vector,
            BIAS_IS_SCALAR=scalar,
            IS_FP64=mat1.dtype == torch.float64,
        )
    return out


def can_addmm_rne(bias, a, b, *, beta=1, alpha=1):
    """Whether tiled AddMM can consume an already rounded left operand."""
    return (
        _use_tiled_kernel(True, a, b)
        and _supports_tf32(driver.active.get_current_target())
        and _can_preround(
            bias,
            a,
            b,
            None,
            float32_dot_precision(a.dtype, b.dtype, a.device.type),
            alpha,
            beta,
        )
    )


def addmm_rne(bias, a, b, *, b_rne=False):
    """Use the canonical XF32 left operand and optionally a pre-rounded RHS."""
    return _addmm_impl(
        bias, a, b, None, 1, 1, canonical_a=a, canonical_b=b if b_rne else None
    )


def addmm(bias, mat1, mat2, *, beta=1, alpha=1):
    logger.debug("GEMS_HYGON ADDMM")
    return _addmm_impl(bias, mat1, mat2, None, beta, alpha)


def addmm_out(bias, mat1, mat2, *, beta=1, alpha=1, out=None):
    logger.debug("GEMS_HYGON ADDMM_OUT")
    return _addmm_impl(bias, mat1, mat2, out, beta, alpha)


def addmm_dtype(bias, mat1, mat2, out_dtype, *, beta=1, alpha=1):
    logger.debug("GEMS ADDMM_DTYPE")
    out = torch.empty(
        (mat1.shape[0], mat2.shape[1]),
        device=mat1.device,
        dtype=out_dtype,
    )
    return addmm_dtype_out(bias, mat1, mat2, out_dtype, beta=beta, alpha=alpha, out=out)


def addmm_dtype_out(bias, mat1, mat2, out_dtype, *, beta=1, alpha=1, out):
    logger.debug("GEMS ADDMM_DTYPE_OUT")
    if mat1.dtype != mat2.dtype:
        raise RuntimeError(
            f"mat1 and mat2 must have the same dtype, but got {mat1.dtype} and {mat2.dtype}"
        )
    if out.dtype != out_dtype:
        raise RuntimeError(
            "out_dtype must be the same as the dtype of the provided out tensor"
        )
    if not (
        out_dtype == mat1.dtype
        or (
            out_dtype == torch.float32 and mat1.dtype in (torch.float16, torch.bfloat16)
        )
    ):
        raise RuntimeError(
            "out_dtype must be the same as input dtype or fp32 for fp16/bf16 inputs"
        )
    if bias.dtype != out_dtype and bias.dtype != mat1.dtype:
        raise RuntimeError("self dtype must match either out_dtype or mat1 dtype")

    bias_c = bias if _scalar_eq(beta, 0) else bias.to(out_dtype)
    return addmm_out(bias_c, mat1, mat2, beta=beta, alpha=alpha, out=out)
