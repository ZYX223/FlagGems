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


import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend import heuristics_config_utils as _hcu
from flag_gems.utils import broadcastable_to, libentry, libtuner


def classify_addmm_layout(
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
):
    if stride_ak == 1:
        a_layout = "a_row"
    elif stride_am == 1:
        a_layout = "a_column"
    else:
        return "general"

    if stride_bn == 1:
        b_layout = "b_row"
    elif stride_bk == 1 and stride_bn == K:
        b_layout = "b_k_contiguous"
    elif stride_bk == 1 and stride_bn > K:
        b_layout = "b_k_padded"
    else:
        return "general"
    return f"{a_layout}_{b_layout}"


def select_ascend_input_precision(M, N, K, fp32_operands, fast_enabled):
    hf32_safe_shape = M >= 4096 and N % 16 == 0 and K >= 16
    return "hf32" if fp32_operands and fast_enabled and hf32_safe_shape else "ieee"


_LAYOUT_IDS = {
    "general": 0,
    "a_row_b_row": 1,
    "a_row_b_k_contiguous": 2,
    "a_row_b_k_padded": 3,
    "a_column_b_row": 4,
    "a_column_b_k_contiguous": 5,
    "a_column_b_k_padded": 6,
}


def prune_ascend_addmm_configs(configs, named_args, **kwargs):
    del kwargs
    fp32_operands = (
        named_args["A"].dtype == torch.float32
        and named_args["B"].dtype == torch.float32
    )
    if fp32_operands and named_args["M"] >= 4096:
        return configs
    return [
        config
        for config in configs
        if config.kwargs["BLOCK_M"] <= 128 and config.kwargs["BLOCK_N"] <= 128
    ]


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("addmm_grouped"),
    key=["M", "N", "K", "RHS_LAYOUT", "INPUT_PRECISION"],
    prune_configs_by={
        "early_config_prune": prune_ascend_addmm_configs,
    },
)
@triton.heuristics(_hcu.HEURISTICS_CONFIGS["mm"])
@triton.jit(do_not_specialize=["alpha", "beta"])
def addmm_grouped_kernel(
    A,
    B,
    bias,
    C,
    alpha,
    beta,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_im: tl.constexpr,
    stride_in: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    dot_out_dtype: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    BIAS_IS_VECTOR: tl.constexpr,
    BIAS_IS_SCALAR: tl.constexpr,
    BETA_IS_ZERO: tl.constexpr,
    FUSE_SILU: tl.constexpr,
    RHS_LAYOUT: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_z = tl.program_id(1)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    # Visit neighboring M tiles before advancing N to improve B-tile reuse.
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    ram = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rbn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = pid_z * BLOCK_K + tl.arange(0, BLOCK_K)
    A += ram[:, None] * stride_am + rk[None, :] * stride_ak
    B += rk[:, None] * stride_bk + rbn[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=dot_out_dtype)
    for k in range(0, tl.cdiv(K, BLOCK_K * SPLIT_K)):
        if EVEN_K:
            a = tl.load(A, mask=(ram < M)[:, None], other=0.0)
            b = tl.load(B, mask=(rbn < N)[None, :], other=0.0)
        else:
            k_remaining = K - k * (BLOCK_K * SPLIT_K)
            a = tl.load(
                A,
                mask=(ram < M)[:, None] & (rk < k_remaining)[None, :],
                other=0.0,
            )
            b = tl.load(
                B,
                mask=(rk < k_remaining)[:, None] & (rbn < N)[None, :],
                other=0.0,
            )
        acc += tl.dot(
            a,
            b,
            out_dtype=dot_out_dtype,
            input_precision=INPUT_PRECISION,
        )
        A += BLOCK_K * SPLIT_K * stride_ak
        B += BLOCK_K * SPLIT_K * stride_bk

    C += ram[:, None] * stride_cm + rbn[None, :] * stride_cn
    mask = (ram < M)[:, None] & (rbn < N)[None, :]
    if BETA_IS_ZERO:
        result = acc * alpha
    else:
        if BIAS_IS_VECTOR:
            # Load a 1-D bias once per output-column tile.
            bias_tile = tl.load(
                bias + stride_in * rbn,
                mask=rbn < N,
                other=0.0,
            )[None, :]
        elif BIAS_IS_SCALAR:
            bias_tile = tl.load(bias)
        else:
            bias += stride_im * ram[:, None] + stride_in * rbn[None, :]
            bias_tile = tl.load(bias, mask=mask, other=0.0)
        result = acc * alpha + bias_tile.to(acc.dtype) * beta
    if FUSE_SILU:
        # Preserve the materialized AddMM dtype boundary before applying SiLU.
        value = result.to(C.dtype.element_ty).to(tl.float32)
        result = value / (1.0 + tl.exp(-value))
    tl.store(C, result.to(C.dtype.element_ty), mask=mask)


def launch_grouped(bias, mat1, mat2, alpha, beta, *, fuse_silu=False):
    M, K = mat1.shape
    _, N = mat2.shape
    assert K == mat2.shape[0], "Incompatible dimensions"
    assert broadcastable_to(bias.shape, (M, N)), "Incompatible input shape"
    out = torch.empty((M, N), device=mat1.device, dtype=mat1.dtype)
    if not M or not N:
        return out
    # No dot product for an empty reduction or zero alpha. Do not read ignored NaNs.
    if not K or alpha == 0:
        if beta == 0:
            return out.zero_()
        torch.mul(bias.expand(M, N), beta, out=out)
        return torch.nn.functional.silu(out) if fuse_silu else out
    # Keep row- or column-contiguous views and materialize only general strides.
    if mat1.stride(0) > 1 and mat1.stride(1) > 1:
        mat1 = mat1.contiguous()
    if mat2.stride(0) > 1 and mat2.stride(1) > 1:
        mat2 = mat2.contiguous()

    # Keep vector/scalar bias compact; broadcast strides cover other valid shapes.
    bias_is_vector = bias.ndim == 1 and bias.shape[0] == N
    bias_is_scalar = not bias_is_vector and bias.numel() == 1
    if bias_is_vector:
        bias_stride_m = 0
        bias_stride_n = bias.stride(0)
    elif bias_is_scalar:
        bias_stride_m = 0
        bias_stride_n = 0
    else:
        bias = bias.broadcast_to(out.shape)
        bias_stride_m = bias.stride(0)
        bias_stride_n = bias.stride(1)
    layout = classify_addmm_layout(
        K,
        mat1.stride(0),
        mat1.stride(1),
        mat2.stride(0),
        mat2.stride(1),
    )
    rhs_layout = _LAYOUT_IDS[layout]
    beta_is_zero = beta == 0
    dot_out_dtype = tl.float32

    def grid(META):
        return (
            triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
            META.get("SPLIT_K", 1),
        )

    with torch_device_fn.device(mat1.device):
        addmm_grouped_kernel[grid](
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
            dot_out_dtype=dot_out_dtype,
            BIAS_IS_VECTOR=bias_is_vector,
            BIAS_IS_SCALAR=bias_is_scalar,
            BETA_IS_ZERO=beta_is_zero,
            FUSE_SILU=fuse_silu,
            RHS_LAYOUT=rhs_layout,
            INPUT_PRECISION=select_ascend_input_precision(
                M,
                N,
                K,
                mat1.dtype == torch.float32 and mat2.dtype == torch.float32,
                torch_device_fn.matmul.allow_hf32,
            ),
        )
    return out
