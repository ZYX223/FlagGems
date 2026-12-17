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
import os

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import broadcastable_to, libentry, libtuner
from flag_gems.utils import triton_lang_extension as ext

from .gemm_common import _tf32_trunc, dot_precision, s5000_tf32, unit_scalars

logger = logging.getLogger(__name__)


EXPAND_CONFIG_FILENAME = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "addmm_mthreads_expand.yaml")
)


def _prune_fma_configs(configs, nargs, **meta):
    precision = meta.get("FLOAT32_PRECISION", nargs.get("FLOAT32_PRECISION", "ieee"))
    if precision != "tf32":
        return configs
    # This SQMMA configuration corrupts FP32 TF32 output on MUSA. It remains
    # valid for IEEE; do not let a timing winner override numerical legality.
    return [
        config
        for config in configs
        if not (config.kwargs["BLOCK_SIZE_K"] == 32 and config.num_warps == 4)
    ]


@triton.jit(do_not_specialize=["alpha", "beta"])
def addmm_rne_kernel(
    a_ptr,
    b_ptr,
    i_ptr,
    c_ptr,
    alpha,
    beta,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_im,
    stride_in,
    stride_cm,
    stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BIAS_IS_VECTOR: tl.constexpr,
    BIAS_IS_SCALAR: tl.constexpr,
    IS_FP64: tl.constexpr = False,
    FLOAT32_PRECISION: tl.constexpr = "ieee",
):
    pid_m = ext.program_id(0)
    pid_n = ext.program_id(1)
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    if IS_FP64:
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float64)
    else:
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(
            a_ptrs,
            mask=(offs_m[:, None] < M) & (offs_k[None, :] < K - k * BLOCK_SIZE_K),
            other=0.0,
        )
        b = tl.load(
            b_ptrs,
            mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K) & (offs_n[None, :] < N),
            other=0.0,
        )
        if IS_FP64:
            a = a.to(tl.float32)
            b = b.to(tl.float32)
        accumulator += tl.dot(a, b, input_precision=FLOAT32_PRECISION)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    if BIAS_IS_VECTOR:
        bias = tl.load(
            i_ptr + stride_in * offs_cn,
            mask=offs_cn < N,
            other=0.0,
        )[None, :]
    elif BIAS_IS_SCALAR:
        bias = tl.load(i_ptr)
    else:
        i_ptrs = i_ptr + stride_im * offs_cm[:, None] + stride_in * offs_cn[None, :]
        bias = tl.load(i_ptrs, mask=c_mask, other=0.0)

    accumulator = accumulator * alpha + bias * beta
    c = accumulator.to(c_ptr.dtype.element_ty)
    tl.store(c_ptrs, c, mask=c_mask)


_addmm_raw_kernel = addmm_rne_kernel
addmm_kernel = libentry()(
    libtuner(
        configs=[
            triton.Config(
                {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 16},
                num_stages=1,
                num_warps=8,
            ),
            triton.Config(
                {"BLOCK_SIZE_M": 256, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 16},
                num_stages=1,
                num_warps=16,
            ),
            triton.Config(
                {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32},
                num_stages=1,
                num_warps=4,
            ),
        ],
        key=["M", "N", "K", "FLOAT32_PRECISION"],
        prune_configs_by={"early_config_prune": _prune_fma_configs},
        warmup=5,
        rep=5,
    )(_addmm_raw_kernel)
)


def addmm_fma(bias, mat1, mat2, *, beta=1, alpha=1, out=None):
    logger.debug("GEMS_MTHREADS ADDMM_FMA")
    assert mat1.shape[1] == mat2.shape[0], "Incompatible dimensions"
    assert broadcastable_to(
        bias.shape, (mat1.shape[0], mat2.shape[1])
    ), "Incompatible input shape"
    M, K = mat1.shape
    _, N = mat2.shape

    if mat1.stride(0) > 1 and mat1.stride(1) > 1:
        mat1 = mat1.contiguous()
    mat2_k_contiguous = mat2.stride(0) == 1 and mat2.stride(1) > 1
    # Direct K-contiguous loads win for small M. With more than eight 128-row
    # tiles, a coalesced copy is amortized across enough reuse of the B matrix.
    if (mat2_k_contiguous and M > 8 * 128) or (
        mat2.stride(0) > 1 and mat2.stride(1) > 1
    ):
        mat2 = mat2.contiguous()
    if out is None:
        out = torch.empty((M, N), device=mat1.device, dtype=mat1.dtype)
    else:
        assert out.shape == (M, N), "Incompatible output shape"
    bias_is_vector = bias.ndim == 1 and bias.shape[0] == N
    bias_is_scalar = not bias_is_vector and bias.numel() == 1
    if bias_is_vector:
        bias_stride_m = 0
        bias_stride_n = bias.stride(0)
    elif bias_is_scalar:
        bias_stride_m = 0
        bias_stride_n = 0
    else:
        bias = bias.broadcast_to(out.shape).contiguous()
        bias_stride_m = bias.stride(0)
        bias_stride_n = bias.stride(1)

    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_SIZE_M"]),
        triton.cdiv(N, META["BLOCK_SIZE_N"]),
    )
    with torch_device_fn.device(mat1.device):
        addmm_kernel[grid](
            mat1,
            mat2,
            bias,
            out,
            alpha,
            beta,
            M,
            N,
            K,
            mat1.stride(0),
            mat1.stride(1),
            mat2.stride(0),
            mat2.stride(1),
            bias_stride_m,
            bias_stride_n,
            out.stride(0),
            out.stride(1),
            BIAS_IS_VECTOR=bias_is_vector,
            BIAS_IS_SCALAR=bias_is_scalar,
            IS_FP64=mat1.dtype == torch.float64,
            FLOAT32_PRECISION=dot_precision(mat1, mat2),
        )
    return out


@libentry()
@triton.jit
def _four_feature_addmm(
    A,
    B,
    Bias,
    Out,
    M: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.float32)
    for k in tl.static_range(4):
        a = _tf32_trunc(tl.load(A + rows * 4 + k, rows < M, other=0.0))
        b = _tf32_trunc(tl.load(B + cols * 4 + k, cols < N, other=0.0))
        acc = tl.fma(a[:, None], b[None, :], acc)
    bias = tl.load(Bias + cols, cols < N, other=0.0)
    tl.store(
        Out + rows[:, None] * N + cols[None, :],
        acc + bias[None, :],
        (rows[:, None] < M) & (cols[None, :] < N),
    )


def _four_feature_addmm_impl(bias, a, b, beta, alpha):
    if a.ndim != 2 or a.shape[1] != 4:
        return None
    if (
        b.shape != (4, 512)
        or a.stride() != (4, 1)
        or b.stride() != (1, 4)
        or bias.shape != (512,)
        or bias.stride() != (1,)
        or not unit_scalars(beta, alpha)
    ):
        return None
    if not s5000_tf32(a, b, bias):
        return None
    with torch_device_fn.device(a.device):
        m, n = a.shape[0], b.shape[1]
        out = torch.empty((m, n), device=a.device, dtype=a.dtype)
        _four_feature_addmm[(triton.cdiv(m, 16), triton.cdiv(n, 256))](
            a, b, bias, out, m, n, 16, 256, num_warps=4
        )
    return out


def _can_use_addmm_fp32_tall(bias, mat1, mat2, beta, alpha):
    if (
        not unit_scalars(beta, alpha)
        or mat1.ndim != 2
        or mat2.ndim != 2
        or bias.ndim != 1
    ):
        return False
    M, K = mat1.shape
    K2, N = mat2.shape
    # Bound the fast path to the benchmarked N/K, aspect ratio, and output size.
    if N != 512 or K not in (512, 1536) or K != K2 or not 32 * N <= M <= 327660:
        return False
    if (
        any(
            t.layout != torch.strided or t.storage_offset() != 0
            for t in (bias, mat1, mat2)
        )
        or bias.shape != (N,)
        or bias.stride() != (1,)
        or mat1.stride() != (K, 1)
        or mat2.stride() != (1, K)
    ):
        return False
    return s5000_tf32(mat1, mat2, bias)


def _addmm_fp32_tall(bias, mat1, mat2):
    logger.debug("GEMS_MTHREADS ADDMM_FP32_TALL")
    M, K = mat1.shape
    _, N = mat2.shape
    with torch_device_fn.device(mat1.device):
        packed = mat2.contiguous()
        out = torch.empty((M, N), device=mat1.device, dtype=torch.float32)
        grid = (triton.cdiv(M, 64), triton.cdiv(N, 64))
        _addmm_raw_kernel[grid](
            mat1,
            packed,
            bias,
            out,
            1,
            1,
            M,
            N,
            K,
            *mat1.stride(),
            *packed.stride(),
            0,
            1,
            *out.stride(),
            BLOCK_SIZE_M=64,
            BLOCK_SIZE_N=64,
            BLOCK_SIZE_K=32,
            BIAS_IS_VECTOR=True,
            BIAS_IS_SCALAR=False,
            IS_FP64=False,
            FLOAT32_PRECISION="tf32",
            num_warps=8,
            num_stages=2,
        )
    return out


def addmm_rne(bias, mat1, mat2, *, beta=1, alpha=1):
    """Compute with operands already rounded to the requested precision."""
    logger.debug("GEMS_MTHREADS ADDMM")
    if _can_use_addmm_fp32_tall(bias, mat1, mat2, beta, alpha):
        return _addmm_fp32_tall(bias, mat1, mat2)
    return addmm_fma(bias, mat1, mat2, beta=beta, alpha=alpha)
